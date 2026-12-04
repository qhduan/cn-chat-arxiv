# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [Learning to Learn Experiential Knowledge](https://arxiv.org/abs/2612.06319) | 提出NoteTaker方法，通过两阶段训练（监督微调+强化学习）让模型学会将先前的任务经验提炼为可复用的笔记本知识，从而显著提升模型在后续任务上的表现。 |
| [^2] | [Sphere Encoders for One-Step Text-to-Image Generation](https://arxiv.org/abs/2612.06311) | 本文将球面编码器方法扩展到文本到图像生成任务，通过引入新的自压缩损失实现从头训练，使模型无需引导即可在单次前向传播中于 GenEval 上达到 0.82 的成绩，并支持零样本图像编辑。 |
| [^3] | [Low-entanglement tensor-network reservoir computing with memory provided by width](https://arxiv.org/abs/2612.06309) | 该论文提出将小键维数的矩阵乘积密度算符模拟本身视为独立的张量网络储备池计算机（TNRC），并创新性地引入锥形截断方法恢复了其回声态性质，使记忆容量随系统宽度增长。 |
| [^4] | [Introspective Features for Failure Prediction in Vision-Language-Action Models](https://arxiv.org/abs/2612.06308) | 提出一组涵盖世界敏感性、注意力-归因一致性、内部协调性和时间一致性四类别的WAIT内省特征，通过学习模型内部信号的时序模式，实现对视觉-语言-动作模型失败的更早、更准确预测。 |
| [^5] | [Multi-circuit learning of a differentiable noise model and its identifiability from Fisher information](https://arxiv.org/abs/2612.06305) | 该论文提出从多个结构不同的电路计数中端到端学习通用设备级马尔可夫噪声模型的方法，并通过Fisher信息分析确定保证模型可辨识性所需的电路族设计，在谷歌量子虚拟机上验证其预测精度比单电路模型高出7至16倍。 |
| [^6] | [What Extra Euler Steps Reveal About Residual Networks: Feature Dynamics in Weight-Tied and Untied Stages](https://arxiv.org/abs/2612.06303) | 该研究在推理阶段将每个训练好的残差块以步长 1/R 重复应用 R 次来增加欧拉步数，发现残差网络的每个阶段是“逐块一个 ODE”的序列而非权重随深度平滑变化的单一 ODE——128 倍步长细化仅损失不到 1 个百分点的 ImageNet top-1 精度，而改变积分区间或插值相邻块权重会导致精度大幅下降。 |
| [^7] | [Self-Reinforcing Creativity in Diffusion Generative Models](https://arxiv.org/abs/2612.06302) | 该论文提出一种无需任何外部监督的自强化微调方法，利用模型自身导出的感知距离函数奖励生成与原始输出差异较大的图像，并结合KL惩罚保持与预训练分布的接近，从而使扩散模型在保持图像质量的同时生成高度新颖且富有创造性的样本。 |
| [^8] | [DDMD-V: Distilling Uniform Discrete Diffusion Models into a One-Step Video Generator](https://arxiv.org/abs/2612.06298) | DDMD-V是首个针对均匀离散扩散视频生成的单步蒸馏框架，通过在策略分布匹配与FSQ嵌入空间中的时空对抗正则化，将多步离散扩散视频生成压缩为单次前向传播，实现低延迟视频生成。 |
| [^9] | [SuGA: Surgical Gradient Alignment for Multi-Task Robot Learning](https://arxiv.org/abs/2612.06289) | 该论文发现多任务机器人后训练中的跨任务迁移效应会随去噪噪声水平和模态模块而变化甚至翻转符号，并提出SuGA框架，通过精准梯度对齐在零推理开销下消除任务冲突、实现多任务操作策略的正向迁移。 |
| [^10] | [A dynamical systems theory of reward-modulated learning in linear recurrent networks](https://arxiv.org/abs/2612.06281) | 该论文建立了线性循环网络中奖励调制学习的动力系统理论，证明循环引入的时间相关性决定了稀疏奖励下的奖励概率与平台期逃逸动力学。 |
| [^11] | [Not Every Token Deserves Softmax](https://arxiv.org/abs/2612.06276) | 提出Attention Routing Kernels（Ark）架构，通过可学习的路由器为每个Token动态分配指数核（保留在KV缓存）或线性核（压缩进固定大小的循环状态），使注意力机制能够根据输入内容自适应地平衡计算成本与记忆能力。 |
| [^12] | [GlimpseBC: Learning Saccadic Visual Policies from Global View Demonstrations](https://arxiv.org/abs/2612.06251) | GlimpseBC提出了一种行为克隆算法，通过训练时的可微裁剪从全局视角轨迹中联合学习注视位置和动作，推理时仅依赖小区域观测即可达到与全帧策略相当的性能，并显著降低训练与推理的计算成本。 |
| [^13] | [Take It with a Grain of Salt: When Watermarking Undermines Uncertainty Quantification for LLMs](https://arxiv.org/abs/2612.06243) | 本文揭示了为大语言模型添加水印会显著削弱不确定性量化方法的性能——在SynthID和GumbelSoft下，基于词元概率和自洽性的评分器平均AUROC分别下降0.05–0.09和0.10–0.15。 |
| [^14] | [Multi-View Representation Learning for Regional Opportunity Spaces and Industrial Path Development](https://arxiv.org/abs/2612.06239) | 该论文提出了一个多视图表示学习框架，整合人口流动、生产和企业所有权等异构数据源，利用图扩散捕捉产业间的直接与间接联系，将不同时期的瑞典产业映射到统一潜在空间，从而为区域产业发展机会提供了可操作的度量方法。 |
| [^15] | [CADRoom3D: One Image, Shared Geometry, Structured Rooms](https://arxiv.org/abs/2612.06233) | CADRoom3D 提出一种前馈式框架，通过共享全场景几何特征从单张图像中同时恢复 CAD 对象与房间结构，融合无 CAD 与 CAD 条件位姿假设，在 ScanNet 上将检索感知对齐精度与平面检测性能大幅提升至新的最先进水平，并具备零样本泛化能力。 |
| [^16] | [HeadStart: Verifier-Guided Parallel Drafting for Speculative Decoding](https://arxiv.org/abs/2612.06227) | HEADSTART 通过轻量级探针预测投机解码的验证结果并让冻结的草稿生成器预先准备条件化后续内容，从而将草稿生成与验证重叠并行执行，在不改变输出结果的前提下加速解码。 |
| [^17] | [GLANCE: Global-Local Alignment of Neural and Contextual Embeddings for Brain-Language Sentence Retrieval](https://arxiv.org/abs/2612.06225) | 提出GLANCE框架，通过全局-局部双路径将神经活动与上下文语言嵌入对齐，在无需词级时间监督的情况下实现了基于sEEG的句子检索。 |
| [^18] | [Scaling Laws for End-to-End LeVJEPA Pretraining: Compute- and Data-Efficient Representation Learning](https://arxiv.org/abs/2612.06223) | 首次系统研究了JEPA预训练的缩放定律，在5.5M至1.01B参数规模和约17万小时视频数据上推导出LeVJEPA的缩放规律，并证明测试损失与图像识别、视频理解、机器人操作等下游任务性能强相关。 |
| [^19] | [Diffusion-Based View Synthesis Revisited](https://arxiv.org/abs/2612.06207) | 该论文提出一种新架构，通过保留冻结视频扩散主干已有能力、仅训练其所欠缺的精确相机控制，并将条件信号准确路由至目标帧，使单一模型能够同时完成稀疏视角与连续轨迹的新视角合成。 |
| [^20] | [What a Full Patch Can Tell Us About a Sparse Transcoder: Native readout responses from local slopes to donor replacement](https://arxiv.org/abs/2612.06206) | 该论文系统评估了稀疏转码器预测激活补丁效果的能力，发现其在小幅编辑和供体端点处优于泰勒一阶近似，但原生雅可比矩阵的四点评估（IG4）在所有测量的单元中误差更低，表明原生模型计算在预测补丁响应方面更为可靠。 |
| [^21] | [Rescaling shapes the geometry and dynamics of learning in ReLU networks](https://arxiv.org/abs/2612.06200) | 本文从函数、拓扑与动力学三个互补视角，刻画了ReLU网络中由重标度对称性产生的不同不变集（对应不同初始化）之间的关系与权衡，并证明平衡不变集 $\mathcal{H}(0)$ 是最具可辨识性的不变集，即参数空间在重标度作用下的范畴商。 |
| [^22] | [Differentiable 3D Quantum Transport Beyond Potentials](https://arxiv.org/abs/2612.06186) | 该论文开发了一种可精确求导的三维有限体积NEGF量子输运求解器，能够针对有效质量场、几何结构、界面位置和引线参数等材料与几何设计变量计算梯度，其递归伴随方法比自动微分节省16倍内存。 |
| [^23] | [DarijaEEG: An EEG Corpus of Imagined and Articulated Speech in Moroccan Darija, with a Reproducible Decoding Benchmark](https://arxiv.org/abs/2612.06184) | 该论文发布了首个摩洛哥达里贾语想象语音与发音语音脑电语料库DarijaEEG，并提供了包含预定义跨会话划分、可检测性上限报告及多种模型参考结果的可复现解码基准。 |
| [^24] | [Class-Conditional Coverage from Label Proportions: PAC Calibration without Instance Labels](https://arxiv.org/abs/2612.06183) | 本文提出CP-LLP方法，通过对校准包的预测集包含频率与已知标签比例进行回归来估计类条件覆盖，在无需个体实例标签的LLP场景下实现具有有限样本PAC保证的同时多类别覆盖校准。 |
| [^25] | [Wind2Damage: Physics-Informed Dual-Task Learning for Pre-Landfall Prediction of Hurricane Wind-Induced Building Damage](https://arxiv.org/abs/2612.06178) | Wind2Damage是一个轻量级物理信息双任务框架，通过共享风-损伤物理骨干网络结合绝对损伤估计（残差学习）和相对严重程度排序（成对优化）两个任务头，实现了飓风登陆前的建筑风致损伤预测，在飓风Ida评估中将偏差降低14.1%-27.7%。 |
| [^26] | [Preference-guided Pareto enhancement for complementary low-light object detection](https://arxiv.org/abs/2612.06155) | 该论文提出一种检测器感知的多目标框架，将轻量级零参考增强网络表述为六目标问题，通过偏好引导的帕累托探索为同一低光照图像生成多种互补表示，从而提升低光照目标检测性能。 |
| [^27] | [Revisiting Machine Learning for Koopman Operator Methods](https://arxiv.org/abs/2612.06148) | 该论文揭示了Koopman算子学习方法中矩阵传播与状态重投影两种预测协议的本质区别，证明仅靠低预测误差不足以确立有用的有限维Koopman表示，并形式化地分离了状态映射回归与可观测空间封闭性在标准训练目标中的不同作用。 |
| [^28] | [RAPID: How to distill models in-domain (fast)](https://arxiv.org/abs/2612.06138) | 该论文提出了一种结合渐进式分辨率缩放、token丢弃和多层特征蒸馏的简单快速小数据域内蒸馏方法，能以少5倍的计算量超越现有最先进的蒸馏模型。 |
| [^29] | [Drift Monitor: Calling a Smarter Model Only When a Cheaper Agent Drifts](https://arxiv.org/abs/2612.06122) | 提出Drift Monitor方法，通过微调3.35B开源模型从外部监控廉价智能体会话的漂移程度并给出0-100评分，仅在超过阈值时才调用更强的模型介入，将漂移检测AUROC从0.552提升至0.960，同时把对正常步骤的误报率从100%降至5.4%。 |
| [^30] | [Emergent Symbols or Reasoning Shortcuts?](https://arxiv.org/abs/2612.06114) | 该论文证明了在ABA/ABB模式续写任务中，大语言模型表面上“涌现”的符号可能只是利用词元身份这一推理捷径形成的错误解，且现有的角色交换测试、语义损失等干预手段都无法完全将其排除。 |
| [^31] | [StyleWarp: Phase-Aligned Gait Models for Stylized, Velocity-Controllable Robot Locomotion](https://arxiv.org/abs/2612.06111) | StyleWarp提出一种两阶段框架，通过学习相位扭曲将稀疏的步态周期与触地时序对齐并合成运动学参考，再结合强化学习策略，在保留艺术风格的同时实现对多种机器人形态的精细速度控制。 |
| [^32] | [Nonconvex Singular-Value Shrinkage for Low-Rank Image Denoising: Global Linear Convergence and Oracle Error Bounds](https://arxiv.org/abs/2612.06100) | 本文首次证明了带折叠凹惩罚的自适应加权核范数最小化在惩罚最大凹度小于1时具有与维度无关的全局线性收敛速率，并收敛到唯一的全局最小值点。 |
| [^33] | [Can Registry Revision Histories Improve Point-in-Time Forecasts of Clinical Trial Progression?](https://arxiv.org/abs/2612.06081) | 本研究证明，将临床试验注册库的修订历史作为额外特征纳入模型，能显著提升对试验完成或提前终止的时点预测准确度，使高风险试验中提前终止报告的捕获率从12.8%提高到14.0%。 |
| [^34] | [HealthOpsBench: Administrative Work in Outpatient Neurology](https://arxiv.org/abs/2612.06078) | 本文推出HealthOpsBench基准，基于真实门诊神经科记录构建了40项行政任务（事先授权、理赔决定、转诊接收），评估显示即使是最好的前沿模型Gemini 4 Neon的综合完成率也仅为46.7%，表明智能体在医疗行政工作中仍有很大提升空间。 |
| [^35] | [MMD-DRO Bridges Distributional and Contamination Robustness](https://arxiv.org/abs/2612.06064) | 该论文证明只需用一个显式的、依赖于具体设置的常数放大半径，单一的 MMD-DRO 公式即可同时应对多种数据污染模型与分布偏移，并给出了理论最优的超额风险界。 |
| [^36] | [Diffusion Adaptation Under Distribution Shifts via Distributionally Robust Optimization](https://arxiv.org/abs/2612.06059) | 该论文提出了群体分布鲁棒生成优化（GDRGO），通过精确重构将其分解为轻量级的群体权重优化和单次微调运行，使扩散模型在群体比例分布偏移下最大化最坏情况期望奖励，避免了交替进行模型评估与更新的开销。 |
| [^37] | [A unified pairwise distribution matching framework for graph domain adaptation under structure shift](https://arxiv.org/abs/2612.06033) | 提出了一个统一的成对分布匹配框架来缓解图域自适应中的条件结构偏移问题，该框架将现有方法统一为矩匹配形式，并提出了一种基于相连节点对上校准概率预测器的全新似然方法。 |
| [^38] | [Flow-based Slice Sampling](https://arxiv.org/abs/2612.06030) | 该论文提出基于流的切片采样（FB-SS），利用条件流匹配学习切片分布族并从中采样，训练后每次转移仅需一次似然评估，并通过马尔可夫链扰动理论界定了近似偏差对不变测度的影响。 |
| [^39] | [A Pareto Front of Control Targets for the Learning Dynamics of Recurrent Neural Networks](https://arxiv.org/abs/2612.06026) | 该论文提出了一个理论框架，将循环神经网络学习动力学的控制目标选择转化为多目标优化问题，并给出在时间可达性与时间尺度谱稳定性之间显式权衡的帕累托前沿，量化了提升时间可达性所需牺牲的稳定性。 |
| [^40] | [Laplacian Flows for Policy Learning](https://arxiv.org/abs/2612.06006) | 本文提出策略拉普拉斯迹（PLT），通过将历史策略建模为Wasserstein空间中的局部低维流形，并利用历史策略间的几何关系（图狄利克雷能量）对策略更新施加拉普拉斯型正则化，从而在提升当前任务性能的同时防止遗忘先前习得的行为。 |
| [^41] | [RLVR Makes Agents Win More, but Not Necessarily Reason More Reliably](https://arxiv.org/abs/2612.06002) | RLVR虽然能显著提升智能体的任务成功率，但任务性能的提升并不等同于推理轨迹可靠性的提升，后者需要从观察接地性、推理-动作连贯性和时间一致性三个维度单独评估。 |
| [^42] | [Curriculum Learning-Based Agent for Approximate Quantum State Preparation](https://arxiv.org/abs/2612.05973) | 该论文提出了一种结合课程学习与强化学习（基于PPO和演员-评论家架构）的量子架构搜索框架，用于解决近似量子态制备问题，能在最小化门数量的同时将逼近误差控制在 $10^{-2}$ 以内。 |
| [^43] | [On the Optimality of Neural Compression for Structured Stationary Sources](https://arxiv.org/abs/2612.05961) | 该论文针对一维结构化平稳信源系统研究了神经压缩的率失真性能，证明了当信源的信息维数严格小于一时，标准神经压缩算法在高码率下存在固有的次优性，其性能在高分辨率下饱和并与最优率失真函数产生不断扩大的差距。 |
| [^44] | [Tracing Perceptual Transfer in Vision-Language Models via Model Merging](https://arxiv.org/abs/2612.05958) | 本文以冻结语言模型为前提，将模型合并应用于VLM的视觉感知模块，揭示了感知迁移在视觉层级中的发生位置，并证明感知能力无需修改LLM即可迁移，从而提升视觉数学推理性能。 |
| [^45] | [HypOC: Hypothetical Output Conditioned Prompting for Ranking-Based Classification](https://arxiv.org/abs/2612.05954) | HypOC 通过让 LLM 分别以各候选输出为条件独立运行并结合简单的外部分类模型与排序机制，实现了可解释、抗谄媚的文本选择与分类，在 AI 会议论文筛选等任务中表现优异。 |
| [^46] | [Similarity-covariant SimGaussDerResNets for joint generalization over scales and image orientations](https://arxiv.org/abs/2612.05922) | 本文提出可证明相似性协变的高斯导数残差网络，通过对多尺度多方向通道进行池化获得不变响应，从而实现对未见过的尺度和图像方向的泛化。 |
| [^47] | [On the role of Learning Rate in a Mixture-of-Experts ResNets](https://arxiv.org/abs/2612.05919) | 该研究发现较大的学习率能诱导专家混合ResNets模型的路由独立性，从而提升模型的泛化能力与鲁棒性，尤其在分布偏移场景下效果显著。 |
| [^48] | [Beyond Eigenfunctions: Divergence Principal Functions for Representation Learning](https://arxiv.org/abs/2612.05914) | 本文提出“散度主函数”作为特征函数的损失一致推广，揭示了不同统计散度损失不仅是对同一亲和度的替代估计，还会为低秩表示提取诱导不同的局部几何结构，而特征函数只是平方误差几何下的特例。 |
| [^49] | [How Much of a Weight-Space Edit's Gain Does an Inference Configuration Recover? A Preregistered Check on Qwen3.5-0.8B](https://arxiv.org/abs/2612.05890) | 本文通过预注册实验复现检验发现，未编辑的 Qwen3.5-0.8B 在默认关闭思考模式下即可挽回所谓“免训练权重编辑”所宣称准确率提升的 82%，且关闭思考时编辑与否统计上无显著差异，说明该编辑收益很大程度依赖于开启思考模式带来的额外推理开销。 |
| [^50] | [What Does My Plan Change? Learning Plan-Conditioned Agent Responses from Matched Interventions](https://arxiv.org/abs/2612.05887) | 该论文发现现有运动预测器对自车计划的变化几乎无响应，提出通过匹配干预（从同一仿真状态执行两个计划各两次）生成可靠的监督数据，并设计AARI小模块让冻结的MTR模型关注自车计划，从而显著提升预测器对计划变化的敏感性。 |
| [^51] | [Who Stole My Gravity? Probing Frontier Models Beyond Conventional Play](https://arxiv.org/abs/2612.05882) | 本文提出CounterPlay交互基准，通过108款游戏中的615个任务区分前沿模型的策略复用与真正的交互适应能力，发现即使最强的模型在反事实适应、快速反应和长期记忆方面仍远逊于人类。 |
| [^52] | [HAFAR: Hallucination-Aware Filtering and Augmentation Refinement for LLM-Augmented Recommender Systems](https://arxiv.org/abs/2612.05834) | 提出HAFAR预训练过滤器，通过四类声明分类法、用户级H分数和三重门控机制，在LLM生成的合成用户画像进入推荐系统训练图之前，依据用户真实交互历史逐条审计其可信度，从而抑制模型幻觉并缓解增强带来的流行度偏差与长尾覆盖下降。 |
| [^53] | [Prediction-to-Pathway Tracing: Explainable Pan-Cancer Classification and Biological Interpretation of Transcriptomic Profiles](https://arxiv.org/abs/2612.05830) | 该研究提出“预测到通路追踪”验证框架，用覆盖全部基因特征的卷积-注意力模型实现33种肿瘤93.1%准确率的可解释泛癌症分类，并通过功能富集、随机化对照等多重验证证明梯度归因结果具有真实的生物学意义。 |
| [^54] | [Flow Neural Processes: Efficient Probabilistic Inference via Amortized Probability Flows](https://arxiv.org/abs/2612.05828) | 本文提出流神经过程框架，利用流匹配在任意上下文与目标集上学习条件概率流以实现连贯的后验采样与似然估计，并进一步提出通过自洽性目标摊销积分步长的直接流神经过程，在保持最先进性能的同时降低推断成本。 |
| [^55] | [Fewer Messages or Coarser Messages? An Equal-Bit Comparison Between Recurrent Modules](https://arxiv.org/abs/2612.05825) | 该研究在固定比特预算下比较循环模块间的三种消息传递策略，发现仅当消息变化超过阈值时才发送4比特消息的“变化触发”方案，在准确性上优于每帧均匀发送2比特和预先固定的4比特定时发送。 |
| [^56] | [Enhancing global subseasonal forecasts with the multi-clock generative model Rescene-S2S](https://arxiv.org/abs/2612.05767) | 我们开发了多时钟生成模型Rescene-S2S，通过慢时钟在地球物理自编码器潜空间生成周均值、快时钟在网格上推进完整大气状态，在全球第3至6周次季节预报中全面显著超越ECMWF延伸期集合预报。 |
| [^57] | [When Does Separable Structure Pay? Restriction Cost and a Predicted Crossing Size in Noise-Weighted Reconstruction](https://arxiv.org/abs/2612.05764) | 该论文在噪声白化多通道脉冲重构中，将可分离（通道×时间乘积）子空间相对于无限制子空间的风险差距精确分解为近似代价与两个估计项，给出可在拟合前计算的代价下界，并推导出预测乘积子空间在小训练规模下更优的交叉规模 N*。 |
| [^58] | [CARAT: Contrast-Aware Token-Normalized Rollout Allocation for Efficient Group-Relative Policy Optimization](https://arxiv.org/abs/2612.05757) | 提出CARAT方法，通过基于组内梯度对比度的令牌归一化多波滚动分配策略，减少GRPO训练中浪费在零梯度组上的令牌开销，从而显著提升强化学习训练效率。 |
| [^59] | [Synthetic Corruptions Understate Class-Wise Conformal Failures under Real Shift](https://arxiv.org/abs/2612.05740) | 该论文发现基于合成损坏的检验无法预测真实偏移下逐类共形预测的失效（部分类别覆盖率崩溃且混淆模式随新场景内容改变），并提出用其他真实域加约二十个有标注目标样本进行校准即可修复。 |
| [^60] | [Beyond the Decision Boundary: Explaining Anomaly Detectors through Counterfactuals](https://arxiv.org/abs/2612.05739) | NACRE框架通过从正常数据构建局部图表来重建反事实提议，使异常检测器的反事实解释不仅跨越决策边界，还与正常数据的几何结构保持一致，在20个数据集上实现了完全有效性和最佳整体评分。 |
| [^61] | [Think Less, Act Better: Adaptive Reasoning for Vision-Language-Action Models](https://arxiv.org/abs/2612.05733) | 提出AWARE方法，通过自蒸馏教会视觉-语言-动作模型在每个控制步骤自适应地决定是否推理、推理什么内容及推理量多少，在保持动作性能的同时大幅减少推理基元、降低推理延迟。 |
| [^62] | [SiblingAttention: Efficient Prefill-Decode Attention Parallelism via Tensor-Vector Specialization](https://arxiv.org/abs/2612.05716) | 提出SiblingAttention内核，通过将持久CTA中的warpgroup分别特化处理预填充和解码注意力，并把计算分别映射到GPU的张量单元和向量单元，避免了张量单元争用，实现了SM内高效的预填充-解码并行。 |
| [^63] | [Adaptive Feature Selection in CNNs through a Novel Feedback Mechanism](https://arxiv.org/abs/2612.05712) | 提出了一种名为“图像特定特征选择（ISFS）”的新颖反馈机制，通过两次前向传递和二值门控信号，使CNN能够针对每张图像自适应地选择相关的特征子集进行预测。 |
| [^64] | [Remove, Compensate, Fold or Factorize? Benchmarking FFN Neuron Pruning in LLMs](https://arxiv.org/abs/2612.05711) | 该论文对28种FFN神经元剪枝方法进行了统一基准测试，发现最小二乘重新拟合补偿能将各选择方法之间的性能差距减半，而宽度剪枝只有在配合CUDA graphs时才能降低批量1解码延迟。 |
| [^65] | [A Measure of Cross-Modal Deviation: Quantifying Adherence to Cross-Modal Patterns in the Comparison of Multimodal Datasets](https://arxiv.org/abs/2612.05705) | 该论文提出了基于典型相关分析（CCA）的跨模态偏差（XMD）度量，通过比较参考数据集与查询数据集在共享投影下的相关性结构，首次实现了数据集间跨模态相似性的通用量化。 |
| [^66] | [A Survey for LLM Agent Trajectory Analysis: From Failure Attribution to Enhancement](https://arxiv.org/abs/2612.05702) | 本综述系统梳理了2025年至2026年间的55篇文献，从失败分类、失败归因、系统增强与优化、轨迹监控分析工具以及数据集基准五个维度总结了LLM智能体轨迹分析领域从简单提示到因果推断与动态干预的演进，并指出步骤级归因准确性与基准测试仍存在不足。 |
| [^67] | [SVIPE: Sequentially Verified Prior Elicitation for Guaranteed Knowledge-Driven Bayesian Inference](https://arxiv.org/abs/2612.05696) | 提出SVIPE智能体闭环框架，通过查询、专家、验证三个智能体的交互与校准证据阈值把关，从大语言模型中安全引导先验，并理论证明其有限步收敛、单调改进、降低标注样本复杂度且对错误输入鲁棒。 |
| [^68] | [Search Pathology Diagnosis for Automated Discovery](https://arxiv.org/abs/2612.05687) | 本文提出“溯源超图”这一系统无关的抽象来分析自动发现系统的搜索轨迹，定义了检测冗余再发现（探索失败）和缺乏依据的后续步骤（利用失败）这两种搜索病理的检测器，并发布了元评估数据集与开源工具nanodiscover。 |
| [^69] | [DREP: Diffusion Response and Evolution Profiles for Multivariate Time Series Anomaly Detection](https://arxiv.org/abs/2612.05681) | 提出DREP框架，通过DDIM反演构建确定性扩散轨迹，并提取跨多个扩散中间状态的噪声响应剖面与演化剖面，利用中间状态的响应变化信息进行多元时间序列异常检测，突破了传统方法仅依赖最终重构误差的局限。 |
| [^70] | [Spiked-Wishart Predictive QDA with Empirical-Bayes Prototype Projection for Exemplar-Free Class-Incremental Learning](https://arxiv.org/abs/2612.05668) | 提出SW-EBP，一种结合经验贝叶斯原型投影和尖峰-威沙特预测QDA的单阶段无回放解析式类增量学习分类器，克服了现有方法忽略类别协方差几何结构和稀有类别范数偏差的局限。 |
| [^71] | [Thor2: Force-Aware Humanoid Whole-Body Control from Aligned Motion-Force Priors](https://arxiv.org/abs/2612.05666) | 提出了力感知人形全身控制框架Thor2，通过便携式系统采集时空对齐的运动-力演示数据，结合四阶段渐进式训练与有界残差分支，使机器人能在承受外部负载的同时保持运动跟踪精度与全身平衡。 |
| [^72] | [HarnessTax: How Much Does the Harness Matter for Coding Agents?](https://arxiv.org/abs/2612.05657) | 本文首次系统量化了编程智能体运行框架的影响，发现框架选择几乎不影响模型成功率，却会显著推高成本（即“框架税”）——例如 Claude Code 的成本是 Pi 的 2.1 倍而成功率无显著差异，且仅有四个工具的 Pi 在所有基准上都处于成本-成功率帕累托前沿。 |
| [^73] | [TensorLean: Formal Verification of Production GPU Kernels](https://arxiv.org/abs/2612.05654) | TensorLean 是首个对生产级 GPU 内核进行形式化验证的框架，它通过在符号 happens-before 图上将编译后的 PTX 与可跨内核共享的张量级规约进行核验，保证内核在所有输入、启动配置和并发调度下的正确性。 |
| [^74] | [Unimodal, Calibrated, and Order-Aware: A Deep Architecture for Reliable Ordinal Regression](https://arxiv.org/abs/2612.05653) | 该论文提出 UnicornNet，首次在序数回归中同时实现顺序感知、良好的概率校准与保证输出分布单峰性这三大关键特性。 |
| [^75] | [Biomedical Self-Supervised Learning using Sequential and Action-Conditioned Prediction: A Proof of Concept in Histopathology](https://arxiv.org/abs/2612.05651) | 该论文提出将序列化的动作条件预测（seq-JEPA 及其变体 seq-JEPA-dense）作为生物医学成像自监督预训练的替代目标，通过在动作空间中加入缩放操作，在组织病理学图像上提升了组织分类准确率。 |
| [^76] | [When Does a Small VLA Pay Off? A Controlled Study of SmolVLA and Diffusion Policy on PushT](https://arxiv.org/abs/2612.05650) | 该受控研究表明，小型预训练VLA模型（SmolVLA）在单一狭窄任务上的价值取决于配置方式——相同训练步数下它优于从零训练的扩散策略且更省数据，但默认冻结视觉编码器的方案在噪声下脆弱且无法在相同计算量下胜过扩散策略，只有微调视觉编码器才能发挥其最大精度优势。 |
| [^77] | [One Memory, Three Interfaces: Aligned Latent Codes for Shared World Memory and the Capacity-Interference Limit](https://arxiv.org/abs/2612.05638) | 提出BindGram对齐潜在表示，使一份共享世界记忆可被生成、语言查询与动作三个接口共同读写（骨干网络保持冻结），并证明容量-干扰下界：低于临界编码预算时接口间干扰无法彻底消除。 |
| [^78] | [FirePFN: Fast In-Context Representation Encoding For Scaling Tabular PFNs](https://arxiv.org/abs/2612.05628) | FirePFN是首个在训练数据规模上线性扩展的最先进开源表格基础模型，仅通过合成数据预训练即可在与现有方案性能相当的情况下实现最低的端到端推理时间，并支持高达4.5亿行训练数据。 |
| [^79] | [Tensor Train Importance Sampling for Unbiased Estimation of Rare Event Probabilities for Stochastic Reaction Networks](https://arxiv.org/abs/2612.05598) | 该论文将稀有事件估计的方差缩减转化为随机最优控制问题，借助Kolmogorov后向方程与低秩张量列车近似构建近乎最优的重要性采样倾向速率，在保证估计量无偏的前提下高效估计随机反应网络的稀有事件概率。 |
| [^80] | [Tuning the Tuner: The Hyper-Hyperparameter Sensitivity of AutoRL](https://arxiv.org/abs/2612.05591) | 该研究首次实证发现AutoRL算法本身也存在超-超参数敏感性：SMAC3结合Hyperband调优PPO虽然降低了超参数敏感性，但付出巨大计算成本，且性能甚至不及64个随机PPO配置中的最优者。 |
| [^81] | [CaliPath: Causally Calibrated Shared and Routed Pathways for Continual Learning](https://arxiv.org/abs/2612.05589) | 提出CaliPath框架，通过因果不变知识校准在背景交换下校准协方差并严格保持判别子空间的统计性质（零协方差膨胀与Fisher比率保持），结合冻结统计记忆与路由路径，实现持续视觉识别中的知识保留与域适应。 |
| [^82] | [Diffusion Representation Learning for Semi-Supervised Nonparametric Estimation and Inference](https://arxiv.org/abs/2612.05571) | 提出一种半监督扩散表示学习框架，将表示学习与条件响应建模分离，并建立了非渐近误差界，支持条件均值、分布与分位数估计以及预测区间构建。 |
| [^83] | [Online Active Testing: Adaptive Importance Sampling for Unbiased Risk Estimation in Data Streams](https://arxiv.org/abs/2612.05567) | 提出在线主动测试（OAT）框架，通过自适应重要性采样在无法存储数据的流式环境中实现无偏的模型风险在线估计，并建立了偏差界与一致性等新理论保证。 |
| [^84] | [Insertable Tensor Representations for Trees in PyTorch](https://arxiv.org/abs/2612.05561) | 该论文提出了ITTR——一种用PyTorch张量表示一阶公式（树结构）的方法，开发了无需Python循环的专属API，并展示了其在基于饱和的定理证明中的应用。 |
| [^85] | [Trading Width for Depth: Exact and Approximate Serialization of Shallow Neural Networks into Deep Narrow Networks, with an Extension to Convolutional Architectures](https://arxiv.org/abs/2612.05557) | 该论文提出了一种串行化构造方法，可将训练好的宽浅神经网络精确（ReLU 情形下在全空间等价、宽度为 ⌈N/L⌉+2d+2K）或以误差 ε 近似地转换为更深更窄且计算相同函数的网络，并将该理论推广到卷积网络，给出了常数与图像分辨率无关的定量定理。 |
| [^86] | [Reading Orientation from Quantum Subspace Encodings](https://arxiv.org/abs/2612.05547) | 本文证明量子子空间编码（Plücker坐标编码）天然丢失子空间的方向信息，并系统刻画了哪些读取方法可以恢复方向——仅使用反演偶特征（包括所有成对Plücker坐标和可测量概率）的分类器期望准确率恰好为1/2（随机水平）。 |
| [^87] | [Implementation Variability Makes Sepsis-3 an Inconsistent Measuring Model for Early AI Prediction on Clinical Data](https://arxiv.org/abs/2612.05538) | 论文揭示了Sepsis-3脓毒症共识定义中疑似感染、器官功能障碍和发病时间等衍生测量函数存在的实现变异性，导致基于该定义标签训练的AI早期预测模型显著劣于专家标签训练的模型（最多相差18个AUROC和13个F1点）。 |
| [^88] | [Language Model Circuits Use Fewer Neurons at Higher Learning Rates](https://arxiv.org/abs/2612.05505) | 更高的学习率会使语言模型电路更小——完成语法任务所需的必要且充分的MLP神经元数量大致与学习率成反比，在1.53亿参数模型中学习率提高16倍使每条规则所需神经元从154个降至6个，且在达到相同损失时更高的学习率仍给出小2.7倍的电路。 |
| [^89] | [Understanding the Role of Dropout in Deep Echo State Networks](https://arxiv.org/abs/2612.05500) | 该论文首次为深度回声状态网络形式化了Dropout框架，推导出兼具特征预处理与自适应方差惩罚功能的闭式读出解，并探索了从固定比率到基于冗余度指标动态校准的多种Dropout策略。 |
| [^90] | [Contributions to solving optimization and optimal control problems subject to stochastic disturbances using neural networks](https://arxiv.org/abs/2612.05493) | 该论文提出利用神经动力学递归神经网络和物理信息神经网络求解不确定性条件下的优化与最优控制问题，并提供了全局收敛到最优解的理论保证。 |
| [^91] | [Similar yet Better Apart: Learning Routable and Specialized CLIP Experts for General Continual Learning](https://arxiv.org/abs/2612.05488) | 该论文揭示了通用持续学习中组织专家时存在的内在“可路由性-专业化”权衡困境（相似类别易路由难专业化、多样化类别易专业化难路由），并提出MOSAIC方法，通过类别亲和度对专业化的CLIP专家进行映射与组织，以同时实现专家的可路由性与专业化。 |
| [^92] | [The Price of a Vocabulary: Finite-Sample Laws for Time-Series Tokenization](https://arxiv.org/abs/2612.05476) | 该论文建立了时间序列标记化的有限样本理论，证明最优词表大小应随样本量按 B* ≍ n^{1/(d+2)} 缩放（其中 d 为上下文流的占用维度），并将输入分辨率与输出分辨率的代价分开定价。 |
| [^93] | [Reading Point Tracks from Frozen Video Diffusion Transformers](https://arxiv.org/abs/2612.05472) | 该论文提出一种无需训练的读取头设计，通过融合置信度加权注意力、双线性采样、局部位置解码与可见性估计，直接从冻结的视频扩散Transformer中读取点轨迹，在TAP-Vid基准上大幅超越HeFT等方法的跟踪性能。 |
| [^94] | [Minimax-Optimal Kernel Two-sample Testing in Sub-quadratic Time](https://arxiv.org/abs/2612.05470) | 该论文提出了一种亚二次时间的近似MMD两样本检验方法，借助快速核密度估计与指数收敛梯形法则将全对核求和转化为树状数组前缀和查询，在最少的分布假设下实现极小化极大率最优的检验功效。 |
| [^95] | [Observable-Aligned Learning: Estimation Under Distributional and Dynamical Constraints](https://arxiv.org/abs/2612.05448) | 提出可观测对齐学习（OAL）框架，通过在代理状态律或过程律下评估可观测量来选择描述子，并给出在分布与动力学约束下认证改进优于历史目标估计的条件。 |
| [^96] | [Gate-Level Implementation of the Quantum Pathwise Lasso](https://arxiv.org/abs/2612.05447) | 本文首次实现了量子路径Lasso中量子选择器的门级电路，通过高效算术技术将Toffoli门数量最多减少74倍，证明了有限精度下保持加入决策的充分条件及其必要性，并量化出每次预言机调用需Θ(D)个门、总搜索成本为Θ(D^{3/2})个门。 |
| [^97] | [Source-Free Cross-Domain Continual Learning via Orthogonal Sharpness-Aware Vision Language Models](https://arxiv.org/abs/2612.05443) | 本文提出正交锐度感知视觉语言模型（OSA-VLM），通过在冻结CLIP主干上为每个任务学习相互隔离的差分LoRA专家，并结合朝向平坦极小值的锐度感知优化策略，在无标签、保护源数据隐私的条件下实现无源跨域持续学习，避免灾难性干扰并缓解域偏移。 |
| [^98] | [Weights2Fix: Training-free maintenance of infrastructure segmentation networks by an LLM agent that edits their weights](https://arxiv.org/abs/2612.05434) | 本文提出Weights2Fix框架，让LLM智能体在免梯度、可审计的沙盒环境中直接编辑分割网络权重，无需重新训练即可恢复受损的基础设施检测网络并适应新成像条件，效果显著优于规则修复、免训练量化剪枝和随机搜索等基线方法。 |
| [^99] | [UnitFL: Low-Latency Heterogeneous Federated Learning across the Edge-Cloud Continuum](https://arxiv.org/abs/2612.05426) | UnitFL提出了一种基于滚动窗口单元分发的神经网络分割与资源感知预先任务分发算法，以更低的运行时开销保证结构化训练的均衡性，从而实现跨边缘-云连续体的低延迟异构联邦学习。 |
| [^100] | [When Action History Overrides Vision: Understanding and Mitigating Late-Layer Copying in Multimodal Game Agents](https://arxiv.org/abs/2612.05412) | 该论文揭示了多模态游戏智能体中少数晚层Softmax注意力头导致过时动作压倒当前视觉的“复制”现象，并通过通道掩码反事实损失训练的LoRA适配器有效抑制了这一问题。 |
| [^101] | [A Blockwise Probability Loss Function for Multiclass Classification Learning](https://arxiv.org/abs/2612.05403) | 该论文提出了一种新的分块概率损失函数，它不可分解为二元子问题，能够在训练中利用输出各分量之间的关联信息，从而克服了softmax交叉熵和二元交叉熵在类别可分性与算法收敛性方面的限制。 |
| [^102] | [Improving Randomized Smoothing Certificates Through Guiding Diffusion-based Denoisers](https://arxiv.org/abs/2612.05402) | 本文提出熵引导的扩散去噪平滑方法，利用分类器信息引导扩散去噪过程，在不指定目标类别的情况下提升随机平滑的认证鲁棒性证书。 |
| [^103] | [What Do Code Judges Add Beyond Public Tests and Generator Priors?](https://arxiv.org/abs/2612.05399) | 该研究通过固定候选程序池、仅更换选择器的对照实验，量化了语言模型评审器在公开测试与生成器先验之外的增益：DeepSeek评审可将隐藏测试上的接受率从约74%提升至78%，并在正确与错误程序混杂时以87%-97%的准确率选中正确程序，远高于均匀随机选择的56%-67%。 |
| [^104] | [HGAT: Addressing Node Integration Skewness in Graph Neural Networks Using Hop-Wise Attention](https://arxiv.org/abs/2612.05389) | 该论文发现导致GNN随层数加深性能退化的新因素——K-偏斜遍历问题，并提出逐跳图注意力网络HGAT，通过跨跳数的均匀聚合消除该偏斜，再利用逐跳注意力自适应地加权不同跳数距离，从而提升深层图神经网络的性能。 |
| [^105] | [Privacy-Preserving Classification of German Thoracic CT Reports Under Resource Constraints Using Large Language Models and Fine-Tuned Encoders](https://arxiv.org/abs/2612.05382) | 本研究评估了在资源受限的医院环境中，利用本地大语言模型与微调的ModernBERT编码器对德语胸部CT报告进行隐私保护分类，并通过英语外部数据验证了其跨语言泛化能力。 |
| [^106] | [Whose Taste Is It Anyway? How Visual Preference Models Represent Individuals](https://arxiv.org/abs/2612.05377) | 该研究表明个人视觉偏好模型相比群体参考模型能显著提升成对预测准确率（PAMELA提升5.2个百分点、TASTE提升2.3个百分点），书面品味画像中蕴含可用于预测的个人特定信息，但短期判断历史难以预测个体实际受益程度。 |
| [^107] | [Move and Reweight: Robust Accuracy under Joint Distribution Shifts Reduces to Margins](https://arxiv.org/abs/2612.05369) | 该论文证明，在同时包含图像扰动与类别权重变化的联合分布偏移（HK球与KL-OT球）下，分类器最坏情况的鲁棒精度仅由每样本到决策边界的间隔通过一个一维凸问题决定，无需代理损失或分离假设。 |
| [^108] | [Don't Roll the DiCE: Diffusion Certificates for Error Detection in Single-Shot Fringe Projection Profilometry](https://arxiv.org/abs/2612.05368) | 该论文发现混合式单帧条纹投影轮廓术中的信任掩码无法检测连贯区域内的相位错误极小值（约7.4%受信像素偏差超5mm），并提出基于扩散模型的证书方法（DiCE）来检测这些隐蔽误差。 |
| [^109] | [GPCRproc: Predicting ligand-dependent activation transition-state structures of G-Protein-Coupled-Receptors](https://arxiv.org/abs/2612.05361) | 该研究提出GPCRproc方法，通过将小规模过渡态参考结构与预训练生成模型相结合，首次实现了对G蛋白偶联受体配体依赖性激活过渡态结构的预测与排序，突破了传统结构预测只能针对稳定状态的局限。 |
| [^110] | [UADT: Uplift-Aware Decision Transformer for Budget-Constrained Sequential Marketing Incentive Allocation](https://arxiv.org/abs/2612.05359) | 提出UADT框架，通过构建序列因果增益模型来估计干预带来的增量收益并避免与用户固有价值混淆，结合决策Transformer实现预算约束下的序列化营销激励分配。 |
| [^111] | [Mean-Reverting Neural Controlled Stochastic Differential Equations for Financial Volatility Forecasting](https://arxiv.org/abs/2612.05357) | 提出均值回归神经控制随机微分方程（ReC-SDE），通过将潜在漂移分解为可学习的均值回归项与观测路径控制的神经项，并引入方差增强扩散机制的异方差扩展（HReC-SDE），实现对金融波动率的高精度预测。 |
| [^112] | [Spectral Parameterization Reveals a Dissociation Between Chronological Age Prediction and Clinical Discrimination in EEG Brain-Age Modeling](https://arxiv.org/abs/2612.05334) | 该研究通过对EEG信号进行谱参数化（分离非周期1/f背景活动与周期振荡峰），发现年龄预测误差最低的原始波形深度网络其临床判别能力接近随机水平，而基于谱参数特征的模型虽年龄预测精度较低却保留了更强的病例-对照判别能力，揭示了脑龄建模中实足年龄预测精度与临床判别效用的分离。 |
| [^113] | [Look Again, Then Trust: Question-Conditioned Zooming for Low-Resolution VLM Inference](https://arxiv.org/abs/2612.05322) | 提出一种无需训练的问题条件化视觉缩放方法，让低分辨率VLM推理利用问题-图像注意力选择关键区域并将该区域的高分辨率token追加到同一KV缓存（成本约为全图的0.45倍），并发现“答案是否在缩放后保持不变”的二次查看稳定性比置信度更能可靠地预测答案质量。 |
| [^114] | [Pass-Critic: A Phase-Semantic Critic with Online-to-Offline Memory for Deployed Vision-Language-Action Policies](https://arxiv.org/abs/2612.05317) | 提出Pass-Critic，一种阶段语义评论家框架，将候选动作块基于任务进度分类为推进中、过早、冗余或不可行四种状态，并结合在线到离线记忆复用过往判断经验，实现对VLA策略动作块的闭环语义验证与可靠执行。 |
| [^115] | [Amortized Mesh Adaptation on Surfaces using Graph Neural Diffusion](https://arxiv.org/abs/2612.05316) | 本文提出一种基于图神经扩散的摊销式表面网格自适应算法，通过注意力加权扩散移动网格节点并以投影-回缩方案保证节点贴附于水平集表面，同时利用伴随法计算得到的有限元误差直接训练网络，从而高效平衡表面有限元模拟的计算成本与精度。 |
| [^116] | [Non-negative DAG Learning from Streaming Data](https://arxiv.org/abs/2612.05287) | 该论文在非负边权重假设下提出了一种在线投影梯度下降算法，能够从流式观测数据中学习有向无环图，并适应随时间变化的图拓扑结构。 |
| [^117] | [Learning a Unified Policy for Flexible Job-Shop Scheduling With Composable Timing Rules](https://arxiv.org/abs/2612.05285) | 提出PACT统一框架，利用约束描述符使单一深度强化学习策略能够适用于16种可组合时序约束下的柔性作业车间调度，并以可证明的完工时间下界估计器支持训练。 |
| [^118] | [Continual Concept Erasure and Restoration of Diffusion Models](https://arxiv.org/abs/2612.05275) | 该论文首次正式定义了扩散模型的“持续概念擦除”与“概念恢复”任务，并提出了一个标准化的基准协议，以便在统一的概念序列、提示词集合和评估指标下公平比较各种持续擦除方法及其恢复能力。 |
| [^119] | [Understanding Gradient Dynamics of Restricted Boltzmann Machines for Variational Inference](https://arxiv.org/abs/2612.05267) | 本文分析了RBM在自旋分布变分推断中的梯度动力学，证明对于包括Curie-Weiss模型在内的一类自然自旋模型，一步梯度下降即可学习到该分布，且自然梯度下降能够拟合更一般的高温分布。 |
| [^120] | [ETHOS-flex: Autoregressive Generation of Irregular, Mixed-Type Clinical Event Sequences](https://arxiv.org/abs/2612.05255) | ETHOS-flex通过以连续值形式处理事件时间与数值测量，并将每个事件的代码、时间和数值融合到单一序列位置，在仅使用约五分之二推理计算量的情况下，于零样本结局预测和实验室任务上超越了ETHOS。 |
| [^121] | [Thoughtful Prediction for Data-Efficient Pretraining](https://arxiv.org/abs/2612.05253) | 提出TRIP（深思强化预训练）方法，通过先用持续预训练热启动文本预测奖励模型，稳定地将思维链推理引入预训练过程，从而提升语言模型预训练的数据效率。 |
| [^122] | [Belay That Token: Free Spatial Priors for Semi-Supervised Hierarchical Multi-Label Classification](https://arxiv.org/abs/2612.05239) | 该论文发现半监督层级多标签分类中视觉 Transformer 的类别 token 注意力会坍缩为同一张图，并提出利用免训练的开放词汇分割器生成无需标注的空间先验来锚定各类别 token 的注意力，推理零额外开销且通过约束层保证预测与标签层级一致。 |
| [^123] | [MedScope: Structured Clinical Optimization through Preference Estimation](https://arxiv.org/abs/2612.05235) | MedScope通过将偏好监督精准定位到医疗回复中缺失的关键可操作属性（如诊断检查、转诊、规避建议），结合槽位加权监督与缺口定位损失，在骨科病例测试集上的覆盖度评分显著优于DPO和SparsePO。 |
| [^124] | [When Does Fine-Tuning Overtake Prompting? An Accuracy and Cost Analysis of Small Language Models on Narrow Tasks](https://arxiv.org/abs/2612.05231) | 该研究首次在相同条件下系统比较了上下文学习、LoRA微调和自动提示优化三类适配方法，发现约50个标注样本即可让微调在小语言模型的窄任务上超越所有ICL策略，且模型规模越小这一交叉点出现越早。 |
| [^125] | [SpecWAM: Unlocking Real-Time World Action Models in One GPU-Hour with Draft-and-Correct Decoding](https://arxiv.org/abs/2612.05210) | SpecWAM提出草拟-校正解码框架，通过缓存感知的草稿学生模型与冻结教师模型协同生成动作块，并利用批内检查-重绘机制同时校正被接受的草稿和重绘被拒绝的草稿，仅用一GPU小时训练即实现世界动作模型的实时推理。 |
| [^126] | [Synthesis of Integrated Bragg Gratings via Deep Learning](https://arxiv.org/abs/2612.05209) | 本文提出一种基于卷积神经网络的深度学习框架，能够直接从目标光谱响应（含反射率和相位）快速预测SOI平台集成布拉格光栅的物理参数，为传统迭代综合方法提供了高效的补充手段。 |
| [^127] | [GraphDDR: Divide-Distill-Route Framework for Large-Scale Graphs](https://arxiv.org/abs/2612.05204) | GraphDDR提出了一种“划分-蒸馏-路由”的模块化框架，通过结构感知分区、多教师知识蒸馏与稀疏路由，解决了大规模异构图中GNN训练的可扩展性问题。 |
| [^128] | [DLL: Deep Latent Learning via Layer-Wise Latent Supervision](https://arxiv.org/abs/2612.05195) | 该论文提出深度潜在学习（DLL），在传统自回归仅预测可观测目标的基础上，增加对深层逐层潜在表示的监督，使模型同时预测下一个目标及其深层表示，并通过自我净化模块将潜在目标锚定到可观测值以防止表示坍塌，从而在三个领域的基准上取得稳健提升。 |
| [^129] | [Why Reconstruction Hurts Driving: Minimal Sufficient World-Action Models via Action-Sensitive Bisimulation Flow Matching](https://arxiv.org/abs/2612.05187) | 该论文提出无解码器的最小充分世界-动作模型MinSu-WAM，证明观测重构目标会因引入外生互信息而严格膨胀动作速度方差、损害闭环驾驶性能，并以动作敏感双模拟度量收缩替代重构，实现了独立于外生维度的闭环次优性保证。 |
| [^130] | [CORE: Counterfactual Robust Expert Learning for Backdoor-Resilient Continual Learning](https://arxiv.org/abs/2612.05185) | 提出了CORE统一框架，结合冻结预训练主干、任务特定低秩专家与反事实一致性检测机制，在无需可信干净校准集的情况下实现抗后门攻击的类增量持续学习。 |
| [^131] | [RubricRobustness: Evaluating the Sensitivity of Rubrics-Based Benchmarks to Simple Perturbations](https://arxiv.org/abs/2612.05184) | 该论文提出RubricRobustness系统性敏感性分析框架，通过对语义否定、随机删除和无关添加三种简单扰动进行测试，揭示了HealthBench和WildBench等主流基于量规的基准测试在评估鲁棒性上的脆弱性。 |
| [^132] | [Lip Readers Are Good Teachers but Blind Critics: Lip-Reading-Supervised Latent Diffusion for a Photoreal Digital Human](https://arxiv.org/abs/2612.05183) | 通过以自动唇读模型的识别损失微调潜在扩散唇形同步模型，使照片级逼真数字人的口型在静音状态下也能被准确读出，将字错误率从约 75%/54% 大幅降至 22%/32%，且消融实验证明提升主要来自唇读监督本身。 |
| [^133] | [Placement Matters: Retention-Aware Frequency-Support Windows for Fourier-Domain Parameter-Efficient Fine-Tuning](https://arxiv.org/abs/2612.05180) | 该论文发现在傅里叶域参数高效微调中可学习频率系数的放置位置至关重要，并提出将系数限制在围绕可配置中心频率的保留感知频率支持窗口内，以减少预训练行为的退化。 |
| [^134] | [Can Representation Diagnostics Guide Further Training?](https://arxiv.org/abs/2612.05179) | 该研究发现线性探针等表征诊断指标（如相似的预测误差与阻力系数探针分数）并不能可靠预测模型对训练干预的响应——一项鼓励同系统历史表征一致的附加损失可使某些预训练配置下的模型平均预测误差降低65.4%，但对其他配置几乎无效，表明表征诊断不足以指导进一步的训练决策。 |
| [^135] | [Quantum Best Arm Identification with Limited Round of Adaptivity: Lower Bounds and Algorithms](https://arxiv.org/abs/2612.05168) | 本文针对量子最佳臂识别问题，证明了在无自适应或极少自适应轮数约束下量子算法的查询复杂度下界，并给出了在该受限条件下依然高效的量子算法。 |
| [^136] | [From Visual Questions to Execution: Learning Embodied Agents via Evidence-Grounded Agentic Post-Training](https://arxiv.org/abs/2612.05163) | 该论文提出EviPilot，一个通过基于代码的统一框架将视觉推理与环境交互连接起来，并采用冷启动监督微调结合可验证奖励驱动的智能体强化学习训练的视觉语言模型，其策略无需模拟器交互后训练即可迁移到多个具身智能体基准。 |
| [^137] | [Multivariate Time Series Causal Foundation Model with In-Context Learning](https://arxiv.org/abs/2612.05159) | 该论文提出了MTS-CFM——一个完全基于合成数据训练的因果基础模型，能够在计划干预序列下通过一次前向传播、无需微调地预测系统所有变量（包括结果和协变量）的多步演化。 |
| [^138] | [Hyan: State-Adaptive Hidden Perturbations for Efficient Ensemble Weather Forecasting](https://arxiv.org/abs/2612.05152) | 提出 Hyan 模型，通过对中间表示施加状态自适应的隐藏扰动，每个集合成员仅需一次前向传播即可生成集合天气预报，在推理成本仅为扩散方法约十分之一的情况下，取得与最先进方法相当甚至更优的预报精度。 |
| [^139] | [Forecasting Seismic Wavefields with Latent Flow Matching for Earthquake Early Warning](https://arxiv.org/abs/2612.05146) | 提出了基于潜在流匹配的生成模型GenWaveCastNet，仅用小型点源地震训练即可从15.6秒观测数据生成100秒的地震波场预测，为大地震预警提供了新的生成式解决方案。 |
| [^140] | [Rank as a memory dial: structure and limits of low-rank echo state networks](https://arxiv.org/abs/2612.05144) | 该论文揭示了低秩回声状态网络中递归矩阵的秩 $r$ 如同“记忆旋钮”：它将线性记忆容量严格限制在 $r+d_{\mathrm{in}}$ 以内，并将闭环生成信号的维数限制在 $r+d$ 以内，而与神经元总数 $N$ 无关。 |
| [^141] | [GROVE: Rethinking Evaluation of Function-Conditioned Protein Design -- Target Specificity or Reference Overlap?](https://arxiv.org/abs/2612.05134) | 该论文提出 GROVE 框架，通过参考对照与同任务目标排序两项互补审计，在候选层面诊断功能条件蛋白质设计的高比对得分究竟是真实的目标特异性还是仅源于参考序列重叠。 |
| [^142] | [Mem-$\infty$: Test-time Evolving Memory Embedding Models](https://arxiv.org/abs/2612.05129) | Mem-∞ 提出了一系列记忆嵌入模型，通过演化的情景状态与低秩耦合机制端到端地实现记忆的形成、修订、保留与回忆，以取代传统手工设计的记忆脚手架。 |
| [^143] | [Optimality of Affine Policies in Distributionally Robust Constrained Linear Control](https://arxiv.org/abs/2612.05120) | 本文首次证明了当动作受系统状态约束时，只要分布模糊集满足按列可分解性，多阶段分布鲁棒线性控制问题中就存在最优仿射策略，且其系数可通过显式的低维递归计算得到。 |
| [^144] | [TRACE: Continual Learning for Pretrained ECG Foundation Models](https://arxiv.org/abs/2612.05106) | 提出 TRACE 方法，通过引入临床形态学和导联解析的多尺度波形先验来增强冻结的基础模型表示，从而解决预训练心电图基础模型在新诊断顺序到达、无法存储历史数据情况下的无回放多标签持续学习难题。 |
| [^145] | [Can Graph Neural Networks Learn Colorful $k$-Path?](https://arxiv.org/abs/2612.05095) | 该论文证明，在足够大的隐藏维度下，随机初始化的 Max-GNN 能够通过“Max 邻域展开类型”区分不同局部邻域模式，从而仅凭最终标签（无需中间 DP 状态监督）就能学会彩色 k-路这一动态规划任务。 |
| [^146] | [In a New Light: Recursive Goal Branching for Scientific Discovery](https://arxiv.org/abs/2612.05089) | 该论文提出递归目标分支（RGB）框架，通过从现有探索中识别探索不足的观察并据此生成新的独立目标，将科学发现的探索范围从固定目标下的求解轨迹扩展到研究目标本身。 |
| [^147] | [Seoul World Model 2: Agentic Simulation of a Real City from Ground to Sky](https://arxiv.org/abs/2612.05086) | SWM2是一个智能体世界模拟器，能够根据自然语言查询自动推断场景约束并规划相应高度的相机路线，实现从街道到空中多视角的真实城市场景仿真。 |
| [^148] | [Turing Equivalence and Characterizing P with Chain of Continuous Thought Softmax Transformers](https://arxiv.org/abs/2612.05083) | 本文证明带连续思维链的普通softmax Transformer具有图灵等价的计算能力，并刻画了其在多项式步内可识别的语言类别（即P类）。 |
| [^149] | [LLMDP-U: Compiling LLM Reasoning into Persistent Time-Series Anomaly Detectors](https://arxiv.org/abs/2612.05082) | LLMDP-U创新性地让LLM充当“检测器编译器”，根据时间序列统计画像生成并验证专属的Python异常评分程序，程序脱离LLM即可持久运行，在TSB-AD-U Eval-350上取得排行榜第三的成绩。 |
| [^150] | [Symbolic Knowledge Distillation for Auditable Credit Scoring at GXS Bank](https://arxiv.org/abs/2612.05081) | 该论文提出TRACE-SR框架，通过符号回归将高性能黑盒教师模型蒸馏为紧凑、可审计且可由领域专家约束的信用评分方程，并在GXS银行生产环境中实现了透明度与预测性能（样本外AUC 0.769）的良好平衡。 |
| [^151] | [Fast and Interpretable Sequence Classification through Lazy Rule Learning](https://arxiv.org/abs/2612.05078) | 该论文提出一种基于惰性学习策略的快速可解释序列分类方法，通过为每个测试序列独立学习仅由一个短判别子序列及其类别标签构成的局部最优规则，在保持有竞争力的预测性能的同时，实现了更简洁透明的分类解释。 |
| [^152] | [System Prompt Extraction against Vision-Language Models](https://arxiv.org/abs/2612.05070) | 该论文首次提出了针对视觉语言模型的视觉模态系统提示词提取攻击，利用视觉标记被投影到文本嵌入空间的特性，通过图像这一全新的攻击向量迫使模型泄露其隐藏的系统提示词。 |
| [^153] | [Native Draft Architectures for Speculative Decoding in the Coding Era](https://arxiv.org/abs/2612.05048) | 该论文提出Spancast，一种采用分组状态通道实现有状态循环并结合掩码并行树解码的原生非Transformer草稿架构，充分利用代码语法可预测、标识符重复的独特结构，显著加速大语言模型的代码生成。 |
| [^154] | [Reconstruction-Based Sobolev Supervision for Time Series Forecasting](https://arxiv.org/abs/2612.05039) | 提出Sobolev损失，通过可微函数重构同时监督预测值与导数，并借助残差自相关诊断自动校准变量特定的重构带宽，从而更好地捕捉时间序列预测中的时间演化信息。 |
| [^155] | [The Price of Generality in Time Series Foundation Models: GRAIN for Yearly Forecasting](https://arxiv.org/abs/2612.05032) | 该论文受James-Stein现象启发，提出“通用性代价”理论，解释了时间序列基础模型为何在特定领域表现次优，并据此开发了GRAIN模型用于解决预训练语料中长期被忽视的年度时间序列预测问题。 |
| [^156] | [Conserving Relevance in Explaining Transformers with Layer-Wise Relevance Propagation](https://arxiv.org/abs/2612.05029) | 该论文通过提出Softmax-IG（基于积分梯度的softmax传播规则）等两条传播规则扩展AttnLRP，使其在解释Transformer时能够同时实现数值稳定性、向query和key分配相关性以及保持相关性守恒。 |
| [^157] | [PEACH: Grasping Fast, Accelerating Objects with a VLA and High-Speed Vision](https://arxiv.org/abs/2612.05027) | PEACH通过轻量级高速视觉模块显式估计物体运动状态，并结合异步流匹配动作专家持续更新动作，使预训练VLA模型能够抓取快速加速运动的物体，突破了感知延迟这一瓶颈。 |
| [^158] | [Learning Reusable Actions from Demonstrations via Sparse Coding](https://arxiv.org/abs/2612.05023) | 该论文提出基于稀疏编码的框架，直接从演示中学习可复用的LoRA动作适配器字典及组合路由器，使机器人策略无需预定义动作基元即可通过重组已学动作组件泛化到新任务。 |
| [^159] | [Financial Versus Industry Comparables: Evidence from Deep Learning and AI](https://arxiv.org/abs/2612.05014) | 论文提出的基于Transformer的深度学习模型Forma-Comps利用财务相似性而非行业相似性识别可比公司，将估值倍数的样本外R²从不到33%提升至69%，并优于其他机器学习方法和大语言模型。 |
| [^160] | [EvoReasoner: Geometry Guided Expert Specialization for Recursive Reasoning](https://arxiv.org/abs/2612.04990) | 提出EvoReasoner，一种几何引导的专家级联方法，利用递归CLS表示的几何聚类（PCA+二元K均值）将样本划分为成功富集与失败富集区域，后继专家继承父级参数、递归步数预算翻倍并在失败富集样本上微调，从而在保持快速早期推理的同时专门处理困难实例。 |
| [^161] | [A Survey of Large Language Model Quantization: Representation, Optimization, System, Evaluation, Application and Frontier](https://arxiv.org/abs/2612.04985) | 本综述提出一个统一的面向设计的框架，从表示、优化和系统三个互补视角系统刻画了大语言模型量化的设计空间，以在模型质量与资源效率之间取得平衡。 |
| [^162] | [Fit2Mix: Zero-Shot Time Series Forecasting with 2k Parameters](https://arxiv.org/abs/2612.04974) | Fit2Mix提出将跨源预训练仅集中于分层可靠性匹配规则，而把周期性、趋势等局部动态的外推留给推理时从回看窗口即时完成，从而以仅约2k参数实现零样本时间序列预测。 |
| [^163] | [Do Large Language Models Chase Trends? Evidence from Look-Ahead-Free Daily Forecasts of the Nasdaq-100](https://arxiv.org/abs/2612.04972) | 该论文通过对五个无前视偏差的LLM进行32,527次纳斯达克100指数前瞻性每日预测，发现模型倾向于外推近期收益（追逐趋势），而真实市场呈反转效应，因此其预测误差可由最新日收益率预测出来。 |
| [^164] | [Diversity Is Measured, Not Assumed: Generating Memory Evaluations from Real Order Histories](https://arxiv.org/abs/2612.04967) | 该论文提出了PantryBenchGen流水线，能够从真实订单历史中大规模自动生成具有可测量多样性的消费者记忆评估基准，并将记忆质量评估与下游智能体行为解耦。 |
| [^165] | [System-Level Pipeline Architectures for Eliminating Inference and Data Redundancy in Autonomous Robots](https://arxiv.org/abs/2612.04953) | 本综述提出从调度、复用和执行三个互补维度系统消除自主机器人视觉-语言模型推理与数据冗余的系统级流水线架构，并对各类方法的设计假设、计算权衡与组织方式进行了分类分析。 |
| [^166] | [QUEST: Q-Learning for Uncertainty-Guided Efficient Search Teams](https://arxiv.org/abs/2612.04948) | 提出了QUEST，一个去中心化的图Q学习框架，使每个机器人能够基于共享环境信念、剩余预算和队友位置信息做出独立异步的决策，实现不确定性引导下的多机器人高效协同搜索。 |
| [^167] | [Efficient Bandit Convex Optimization on the Euclidean Ball via Shared Orthogonal Basis Maintenance](https://arxiv.org/abs/2612.04942) | 该论文提出通过维护单一共享正交基，使累积Hessian的对角线在常数因子内近似全矩阵，从而免去牛顿型bandit凸优化中昂贵的矩阵分解与求逆，将每轮计算成本降至 $\mathcal{O}(d^2)$，同时保持高概率最优遗憾界。 |
| [^168] | [Robust Site-Specific Learning for Cellular Positioning Using Digital Twins](https://arxiv.org/abs/2612.04913) | 该论文提出利用数字孪生（基于3D地图）生成合成训练数据，并结合对传播路径施加扰动的高效数据增强方法，解决了城市蜂窝网络定位中标注数据稀缺的难题，从而训练出鲁棒的特定站点定位模型。 |
| [^169] | [Born-FTT:Quantum-Inspired Density Estimation via Neural Functional Tensor Trains](https://arxiv.org/abs/2612.04912) | 提出Born-FTT框架，将波函数表示为神经函数张量列车并通过玻恩规则得到概率密度，实现了连续分布上的量子启发密度估计，同时保证非负性、可归一化、直接采样与边缘分布计算。 |
| [^170] | [Deterministic and Probabilistic Spatio-Temporal Interaction Order Prediction from Human Mobility](https://arxiv.org/abs/2612.04908) | 本文提出InteractDiff和InteractDiff++两个框架，利用事件级离散扩散模型预测移动主体的位置转移与停留时长，从时空重叠中推导主体间交互及其发生顺序，并分别在确定性和概率性设定下解决时空交互顺序预测（ST-IOP）这一新问题。 |
| [^171] | [Gaussian process forecasting of fiscal revenue: probabilistic forecasts from short annual series](https://arxiv.org/abs/2612.04903) | 本文首次对高斯过程回归在财政收入预测中的样本外表现进行评估，提出以稳健的theta预测为先验均值进行锚定的高斯过程模型，结合Student-t噪声的完全贝叶斯推断与共形校准层，实现了短年度序列下最准确的基于协变量的财政收入概率预测。 |
| [^172] | [RoBlock: Wide and Deep Scaling of Recommender Systems via Embedding Collapse Mitigation](https://arxiv.org/abs/2612.04890) | RoBlock是一种可堆叠的推荐系统构建模块，通过秩1更新归一化频谱再平衡和嵌入解耦等组件，同时缓解宽度与深度方向的嵌入秩坍缩，从而实现推荐模型在宽度和深度两个维度上的有效扩展。 |
| [^173] | [The Edge of Stability Modifies Non-Euclidean Mirror Descent Geometries](https://arxiv.org/abs/2612.04880) | 该论文通过实验证明镜像下降同样存在稳定边缘现象——镜像度量预处理后的 Hessian 最大特征值收敛于 $2/\eta$，并推导出描述其时间平均轨迹的中心流微分方程，揭示了 Bregman 散度非对称性对大步长训练的影响。 |
| [^174] | [The Budget Decides the Drafter: Cross-Entropy Rates for Speculative Decoding](https://arxiv.org/abs/2612.04869) | 该论文证明投机解码中草稿模型的最优配置取决于计算预算——单token接受率由总变差决定，而含B个节点的树可接受约 log B/C_T(q) 个token（C_T(q)为草稿模型的交叉熵），且预算还决定了应采用采样链还是树协议以及草稿模型的最佳锐利程度。 |
| [^175] | [Does Inference-Time Reasoning Really Improve Video Understanding?](https://arxiv.org/abs/2612.04859) | 该论文系统性揭示了现有视频理解基准中大量存在让模型绕过时序视觉证据的“捷径”，并提出了要求答案正确性与时间定位的1,500题时序定位基准TGVMME。 |
| [^176] | [CHALICE: Hardware-Legal Code and Scale Optimization for FP4 Quantization](https://arxiv.org/abs/2612.04850) | CHALICE提出了一种在MXFP4/NVFP4硬件格式约束下联合优化码字、存储缩放因子和全局乘数的FP4训练后量化方法，通过闭式求解全局乘数与高效的增量验证器，实现ε-局部最优的可部署配置。 |
| [^177] | [EWC-IA3: Adapter Geometry Determines Forgetting in Continual Parameter-Efficient Fine-Tuning](https://arxiv.org/abs/2612.04849) | 该论文揭示适配器参数化的几何结构决定了持续学习中的遗忘——IA³天然保留预训练模型对角占优的Fisher结构，无需任何显式干扰控制机制即可在100任务ImageNet-R数据流上取得接近最强持续学习基线的性能。 |
| [^178] | [EchoRG: Anatomy-Aware Echo Interpretation and Grounded Report Generation](https://arxiv.org/abs/2612.04843) | EchoRG提出了一个解剖感知的多切面超声心动图解读框架，通过可学习的解剖结构标记与软性切面-解剖先验跨切面聚合证据，预测604个细粒度临床发现并生成可追溯至具体发现的临床报告。 |
| [^179] | [A Token Rendering Perspective on Large Language Model Unlearning](https://arxiv.org/abs/2612.04837) | 该论文提出将大语言模型遗忘理解为token渲染过程控制的新视角，并据此提出T³-Unlearning方法，通过冻结基础模型并显式调节token间关系的可渲染性来精准移除目标知识。 |
| [^180] | [TS-Edit: A Model Editing Framework for Adversarial Defense in Time-Series Foundation Models](https://arxiv.org/abs/2612.04835) | 提出了TS-Edit框架，首次将因果追踪与ROME、MEMIT等语言模型编辑技术扩展到时间序列基础模型TimesFM 2.5上，实现对白盒攻击破坏的事实关联进行定位与修正，为时间序列基础模型提供对抗防御能力。 |
| [^181] | [Wand3D: Arm-as-Wand Calibration and Canonical 3D Lifting for Camera-Transferable Robot Manipulation](https://arxiv.org/abs/2612.04817) | Wand3D让机器人通过简短的与任务无关的手臂扫掠自主定位被移动的外部相机，并将外部与腕部观测融合到规范机器人坐标系网格中，使已训练的操作策略无需目标视角演示或微调、参数完全不变即可在新相机位置下直接复用。 |
| [^182] | [GEAR: Bridging the Planner-Actor Gap via Gradient-Aligned Policy Extraction](https://arxiv.org/abs/2612.04799) | GEAR从连续时间HJB方程中推导出一阶几何对齐度量并将其作为调制权重嵌入，把发散的前向KL转化为聚焦的、追求模式的策略提取目标，从而有效弥合混合MBRL中规划器与执行器之间的失配问题。 |
| [^183] | [From Quantity to Quality: Cross-Domain Spatial-Temporal Imputation for Water Quality Data with Missing Values](https://arxiv.org/abs/2612.04786) | 提出一种跨域扩散模型，利用共享空间图神经网络从数据丰富的水量指标向稀疏水质指标迁移知识，以实现含缺失值水质数据的时空插补。 |
| [^184] | [Low Frequencies Are the Key: Spectral Graphon Estimation](https://arxiv.org/abs/2612.04772) | 该论文提出谱图元估计方法，利用DFT和DCT变换以及通过优化谱粗糙度和系数相干性推断的节点排序，使不同大小的图无需建立节点对应关系即可通过低频谱表示进行比较和图元估计，并可扩展到图分类任务。 |
| [^185] | [SpeedForce: Hardware-Aligned Message Passing for Neural Network Interatomic Potentials](https://arxiv.org/abs/2612.04770) | SpeedForce通过硬件对齐的消息传递设计（逐原子稠密投影与片上寄存器累加），将神经网络原子间势的能量和力计算速度提升最高72.7倍，同时保持相当或更优的精度。 |
| [^186] | [Shots Are Not Enough: Mask Coverage and Shot Precision in Adversarial Evaluation of Stochastic Quantum Neural Networks](https://arxiv.org/abs/2612.04756) | 该论文系统研究了随机量子神经网络对抗评估中测量预算与随机掩码覆盖的交互作用，并通过精确预言机参考将测量误差与随机覆盖不足分离，发现增大测量预算仅适度增强攻击效果，而固定预算下的重新分配影响微小且方向不一致。 |
| [^187] | [Rationality-Agnostic Reinforcement Learning for Quantal Stackelberg Equilibrium: Minimax Regret and Adaptation](https://arxiv.org/abs/2612.04752) | 该论文提出了一种无需已知跟随者理性程度及其上界的理性无关强化学习算法，在量子Stackelberg马尔可夫博弈中实现了极小极大最优的遗憾速率 Õ(dH^{3/2}√T)，并刻画了理性未知带来的显式额外代价。 |
| [^188] | [CGMD-IP: Masked Discrete Diffusion over Partial Assignments for Integer Programming](https://arxiv.org/abs/2612.04722) | CGMD-IP 提出了一种在部分赋值上进行掩码离散扩散的整数规划求解方法，通过图去噪器预测未赋值变量，并结合界传播、对偶固定与残差 LP 检查的控制器动态利用赋值带来的约束简化，在不调用混合整数求解器的情况下取得了最低的平均参考差距。 |
| [^189] | [PVBoost: Posterior-Calibrated Variance Boosting for Time-Series Anomaly Detection](https://arxiv.org/abs/2612.04721) | PVBoost提出了一种无监督、模型无关的时间序列异常检测框架，通过迭代提升机制利用弱学习器预测方差作为无标签的异常性指标，联合实现异常分数优化与决策阈值选择。 |
| [^190] | [AEGIS: Almost Surely Safe Offline Reinforcement Learning](https://arxiv.org/abs/2612.04716) | AEGIS提出了一种安全的离线强化学习框架，通过最坏情况备份将可行状态-预算对集合表征为可行性评论家的上图，并扩展隐式Q学习同时训练可行性与奖励评论家，以此引导扩散策略在多种安全预算下生成几乎必然满足约束的高价值动作。 |
| [^191] | [Papersmith: Agent Tutors and Workspace Orchestration for Researcher-Led Scientific Paper Production](https://arxiv.org/abs/2612.04686) | Papersmith提出了一种工作区编排框架，通过智能体导师、评判者和审批门三大组件，在论文写作全过程中支持并赋能研究者而非取代他们，解决了全自动论文生成中论断无来源、决策不透明、研究者缺乏理解的问题。 |
| [^192] | [Loop Deeper or Branch Wider? Final-Loop Mixtures for Looped Language Models](https://arxiv.org/abs/2612.04683) | 提出“最终循环混合”方法，将循环语言模型的最后一次循环并行运行两次并用学习到的门控混合预测，在与多加一次循环相同的训练成本下取得更好效果，且优势随模型深度增长。 |
| [^193] | [Taxonomy-Guided Sparse Autoencoders for Biologically Meaningful Concepts](https://arxiv.org/abs/2612.04671) | 提出GroupTopK激活函数，将分类学作为弱监督引导稀疏自编码器学习群体特异性的、具有生物学意义的概念，从而在无需预定义性状标注的情况下可扩展地识别候选生物性状。 |
| [^194] | [Confidence-Driven Incremental Modality Selection for Efficient Inference with Large Multimodal Models](https://arxiv.org/abs/2612.04662) | 该论文提出了一种基于模型预测置信度的增量模态选择框架，先使用低成本的文本输入进行推理，仅在置信度不足时才引入图像模态，从而在保持性能的同时显著降低大型多模态模型的推理成本与延迟。 |
| [^195] | [A Simple Weighted Regression for Private Linear Contextual Bandits](https://arxiv.org/abs/2612.04644) | 本文提出一种基于不确定性相关权重的简单加权 LinUCB 算法，在联合差分隐私下将隐私代价转化为仅随时间多对数级增长的附加遗憾项，同时保持与非隐私情形相同的置信半径尺度。 |
| [^196] | [Lego-Diffusion: Compositional Structure-Preserving Generative Operators for Multiphysics PDEs from Sparse Observations](https://arxiv.org/abs/2612.04622) | 提出Lego-Diffusion框架：为扩散、对流、反应等各物理过程分别训练条件扩散模型，直接从稀疏含噪的系数观测中推断并组装离散PDE的算子模块，且通过结构保持参数化保证生成样本满足耗散/守恒对称性与离散能量律。 |
| [^197] | [The Agent Amendments: Repairing exams for trustworthy evaluation](https://arxiv.org/abs/2612.04609) | 提出Agent Amendments，通过修复ALE基准任务流水线中跨越多个组件的隐藏缺陷（如上下文压缩导致智能体遗忘进度、任务禁止时仍可联网等），消除对评测结果的偏差性影响，使基准更可信并提升了模型分数。 |
| [^198] | [The Illusion of Test-Time Reasoning in Multimodal Retrieval](https://arxiv.org/abs/2612.04601) | 研究揭示多模态检索中推理嵌入模型的收益大多不显著且集中于视频检索任务，简单的免训练嵌入均值中心化即可消除大部分收益，表明模型并不真正需要其生成的推理链。 |
| [^199] | [An Integrated Framework for Robotic Assembly Sequence Discovery with Gripper-Aware Feasibility and Force-Guided Execution](https://arxiv.org/abs/2612.04597) | 该论文提出了一个集成框架，将基于图的装配序列规划、夹爪感知的可行性恢复、图神经网络计算加速与力引导执行相结合，实现了多零件结构在真实机器人上的自动化装配。 |
| [^200] | [Generalized Residual Closure: A Unified Theory of Continual Learning and Recursive Self-Improvement](https://arxiv.org/abs/2612.04596) | 该论文提出广义残差闭合（GRC）理论，将学习系统建模为以契约相对残差为原语的递归半封闭因果过程，从而把持续学习与递归自我改进统一为同一最小合法闭合操作的不同实例。 |
| [^201] | [BeliefTAP: Point Tracking under Identity Ambiguity with a Tracker-Agnostic Learnable Belief Filter](https://arxiv.org/abs/2612.04592) | 提出BeliefTAP，一种叠加在任意冻结跟踪器之上的追踪器无关可微信念滤波器，通过贝叶斯滤波在线积累证据并利用学习到的运动模型和集合Transformer加权测量，从而解决多候选点难以区分时的身份歧义问题，即使目标点在大多数帧中混于候选之中也能保持身份不丢失。 |
| [^202] | [Transferability of Spatiotemporal coVariance Neural Networks for Multiscale fMRI Analysis](https://arxiv.org/abs/2612.04584) | 该论文提出时空协方差神经网络（STVNN），其可学习参数数量与脑区数量无关，使得在一个分辨率下训练的模型无需重新训练即可迁移至其他分辨率，并借助图子理论为多尺度fMRI分析的跨分辨率一致性提供了理论保证。 |
| [^203] | [Does Multi-Agent Debate Beat Sampling? Correction, Dependence and Measurement Error](https://arxiv.org/abs/2612.04570) | 该论文通过重新运行已发表实验并进行严格控制的新型对照实验，证明多智能体辩论相对于独立采样的优势大多源于解析器遗漏、种子与模板错误等测量误差的伪影，修正这些误差后辩论在绝大多数情况下并不优于等调用次数的采样。 |
| [^204] | [What Standard Evaluation Misses in Small-Model RLVR: Evidence from 30 Countdown Training Runs](https://arxiv.org/abs/2612.04560) | 通过30次小模型RLVR训练实验，研究发现标准评估指标掩盖了运行间高达52个百分点的巨大差异、提示格式敏感性、晚期熵爆炸，以及主要来自格式改进而非真实能力提升的GSM8K虚假收益。 |
| [^205] | [ContrAst: Factorized Representation Learning for Multimodal Astronomical Data](https://arxiv.org/abs/2612.04532) | ContrAst是一个自监督框架，通过信息论原理将多模态天文数据的潜空间分解为跨模态共享与模态私有的组件，在形态分类和红移估计等下游任务中展现出优于AION-1基础模型的潜力。 |
| [^206] | [ShatterNet: Progress-Dependent Parameter Sharing for Multi-Agent Reinforcement Learning](https://arxiv.org/abs/2612.04531) | 提出ShatterNet，一种进度依赖的参数共享策略，从完全共享开始随训练进程逐渐分裂为独立的各智能体网络，利用收敛信号和梯度冲突信号分别决定神经元分裂的时机与顺序，兼顾早期共享的样本效率与后期专门化的性能提升。 |
| [^207] | [GASA: A Structured Alignment Benchmark for Text-to-Audio Generation](https://arxiv.org/abs/2612.04530) | GASA 基准将文本到音频生成的提示词忠实度拆解为 25 个结构化字段，并用经过音频依赖性验证的大型音频-语言模型逐一评判，能够精确定位生成模型遗漏了提示词中的哪些具体内容。 |
| [^208] | [What the Geometry of Good Models Tells Us](https://arxiv.org/abs/2612.04475) | 本文通过几何分析调和了噪声效应中的表面矛盾，证明数据噪声在线性模型、逻辑回归和广义可加模型中通过不同机制使更简单的模型成为近似最优解，并引入“Rashomon可约简性成本”来量化模型的可简化程度。 |
| [^209] | [EpICL: Epistemic Tabular Foundation Models for Full Bayesian Inference](https://arxiv.org/abs/2612.04473) | 提出了首个认知型表格基础模型 EpICL，通过扭曲的 Student-t 过程头与隐变量模型对完整后验分布进行建模，从而能够给出可信区间并将认知不确定性与偶然不确定性分离开来。 |
| [^210] | [LOCAL: Local-Curvature Advantage Logit Regression for Scalable Policy Optimization](https://arxiv.org/abs/2612.04462) | 该论文提出LOCAL方法，通过解析地消去状态相关偏移（SDO）并仅回归与策略相关的相对logit变化，使策略优化在函数逼近下保持局部Fisher几何，从而实现可扩展的策略优化。 |
| [^211] | [Causally aware reinforcement learning agents for autonomous cyber defence](https://arxiv.org/abs/2612.04458) | 该论文通过将因果奖励模型与改进的PPO智能体相结合，在YAWNING-TITAN网络对抗环境中训练出可解释且具备因果感知能力的强化学习智能体，以实现自主网络防御。 |
| [^212] | [Noise Is Cheap, Truncation Is Not: Retraining-Free Compression and Edge Deployment of a Transformer-to-Gradient-Boosting Emergency Triage Model under a Non-Inferiority Rule](https://arxiv.org/abs/2612.04455) | 该论文以FlauBERT加XGBoost的法语急诊分诊模型为对象，系统评估十种免再训练压缩配置，并用预先设定的非劣效规则筛选出六种能在保持决策质量的同时实现边缘设备部署的方案。 |
| [^213] | [Reluplex made more practical: Leaky ReLU](https://arxiv.org/abs/2612.04451) | 本文在Reluplex算法基础上提出Leaky-Reluplex算法，实现了对基于Leaky ReLU激活函数的深度神经网络的形式化验证，解决了ReLU激活函数带来的神经元死亡问题。 |
| [^214] | [A Bayesian Learning-to-Rank Pipeline for Narrative-Based Data Envelopment Analysis](https://arxiv.org/abs/2612.04450) | 本文提出了一个贝叶斯学习排序框架，将非结构化叙述文本转化为具有不确定性感知的量化绩效指标，并通过Wasserstein分布鲁棒的数据包络分析将其整合到效率评估中。 |
| [^215] | [Efficient Business-Controllable Autoregressive Re-ranking for Industrial Recommendation](https://arxiv.org/abs/2612.04447) | 该论文提出一种业务可控、掩码驱动的判别式自回归重排框架，通过动态注意力与可行性掩码编码依赖关系、统一静态服务图与跨轮缓存优化推理效率、以及非对角Transformer缓解自环主导问题，在保留显式评分以支持业务控制的同时解决了工业推荐生成式重排的延迟瓶颈。 |
| [^216] | [Understanding the Effects of Hyper-Connections on Self-Attention Dynamics: A Bifurcation Analysis](https://arxiv.org/abs/2612.04435) | 本文通过推导带超连接的自注意力的连续深度ODE极限并运用分岔理论，严格揭示了超连接的可学习参数如何通过控制零不动点的双曲性决定词元表示的坍缩、发散或收敛，并给出单流情形下的闭式临界阈值。 |
| [^217] | [Synthetic Training Sets No Easier Than the Survey: Difficulty-Calibrated TESS Light Curves for Machine Learning](https://arxiv.org/abs/2612.04431) | 该论文提出了一种难度校准的TESS光变曲线合成方法，确保合成训练数据不比真实巡天数据更容易，从而防止机器学习模型学到捷径并高估其在真实数据上的准确率。 |
| [^218] | [LensAudit: Auditing Scientific AI Agents for Confidently Wrong Answers](https://arxiv.org/abs/2612.04426) | LensAudit是一个基于强引力透镜建模中参数简并案例构建的审计基准，用于揭示科学AI智能体在拟合完美、误差棒紧凑却给出错误物理量时的“自信错误”。 |
| [^219] | [InSync: Aligning System 1 and System 2 in Agentic Robotics via Reinforcement Learning](https://arxiv.org/abs/2612.04415) | InSync是首个通过世界状态验证器提供回合级反馈的强化学习框架，在智能体机器人中显式对齐系统2规划与系统1执行，且推理时无需特权世界状态信息。 |
| [^220] | [CROss Domain Platform Simulation (CROPS): Holistic Simulation of Human Populations Across Platforms](https://arxiv.org/abs/2612.04410) | 该论文提出了CROPS跨平台模拟数据集，涵盖29个专业群体在LinkedIn、Reddit、X和Quora四个平台上的446万条帖子，用于研究群体行为的跨平台差异与行为迁移，基准测试显示最强的LLM方法生成的帖子比源帖子更接近目标平台真实帖子达70%。 |
| [^221] | [Harness or Fine-Tuning? Execution-Verified Agents for Qiskit-to-CUDA-Q Porting](https://arxiv.org/abs/2612.04403) | 该研究证明带执行验证的智能体框架循环可作为微调的替代方案用于Qiskit到CUDA-Q代码移植——一个3B激活参数的混合专家模型借助完整智能体框架在640个任务上达到93.8%的成功率（单次尝试仅为0%），其中API知识与循环内验证是决定性因素。 |
| [^222] | [MORS: Metric-ORthogonal Sparse Factorization for Loss-Aware LLM Compression](https://arxiv.org/abs/2612.04379) | 提出MORS框架，将二阶Fisher曲率信息融入稀疏字典学习，实现损失感知的大语言模型压缩，在多种模型和压缩比下均优于SVD基线方法。 |
| [^223] | [Recency-Aware and Efficient Subgraph-Based Link Prediction on Continuous-Time Dynamic Graphs](https://arxiv.org/abs/2612.04371) | ReSEAL通过用稠密张量运算替代DRNL标注使训练时间减少21-25%，并引入基于最近交互时间距离的指数衰减机制为节点表示注入时序感知能力，从而在连续时间动态图上实现了高效且时序感知的子图链接预测。 |
| [^224] | [Scaling fMRI Foundation Models with Native-Space Data from Heterogeneous Public Studies](https://arxiv.org/abs/2612.04367) | 该研究提出一种保留大脑原生形状的极简fMRI预处理流程（单CPU核心16分钟内处理一人数据），并首次在OpenNeuro约3万名参与者、2.2万余小时的数据上训练fMRI基础模型，发现原生空间预训练与模板空间预训练表现大致相当。 |
| [^225] | [Neural Network-Based Nonparametric Functional Regression under Anchored Tensor Representation](https://arxiv.org/abs/2612.04210) | 该论文基于锚定张量表示为神经网络非参数函数回归建立了新颖的误差分析框架，证明了对于次高斯函数型输入，所构建的ReLU网络的超额风险随样本量多项式下降，且其上下界在样本量的对数因子范围内匹配，达到了极小极大最优。 |
| [^226] | [Starling: Real-Time Venue Crowd Forecasting from Weekly Patterns and Live Readings](https://arxiv.org/abs/2612.04070) | 作者开发了 Starling 模型，将场馆常规每周模式与商业提供商的实时读数相结合来预测场馆实时人流，在基准上达到 96.2% 的准确率（远超此前规则的 86.9%），但审计指出该基准标签可能源自提供商自身的每周预测而非真实观测人群。 |
| [^227] | [Neural Scaling Laws in Quadratic Neural Networks](https://arxiv.org/abs/2612.03672) | 该论文提出二次随机特征模型并引入随机矩阵图示框架，证明了特征学习只改变神经缩放定律的前置系数而不改变其指数，其利弊取决于 T/N 比率、数据谱衰减和元特征的选择，并可能破坏参数与数据的可互换性。 |
| [^228] | [Fine-Tuning Large Models on Smaller GPUs: Does Streaming the Model One Layer at a Time (Layer-Streamed QLoRA) Match Standard QLoRA?](https://arxiv.org/abs/2612.03585) | 本文提出Layer-Streamed QLoRA方法，通过在CPU和GPU之间逐层流式传输模型来显著降低微调大型量化语言模型所需的峰值GPU内存，并与标准QLoRA进行了系统性比较。 |
| [^229] | [Grokking Is a High-Overlap, High-Capacity Regime of Ordinary Training](https://arxiv.org/abs/2612.03180) | 该论文通过27组严格控制变量的实验与精确状态重放证明，Grokking（顿悟）并非一种独特的训练现象，而是普通训练在“关系高度重叠且模型容量充足”这一状态下的自然结果。 |
| [^230] | [Dissociating word retrieval from semantic control in lesioned language models](https://arxiv.org/abs/2612.02466) | 该研究通过对混合专家语言模型的不同组件进行精准损毁，在计算模型中成功分离了词汇提取缺陷（复现SD的词频效应）与语义控制缺陷（复现SA对误导提示的敏感性），证明这两种临床标志反映的是不同的认知机制。 |
| [^231] | [Bipartite Edge Recovery in Formalized Mathematics](https://arxiv.org/abs/2612.02458) | 本文将自然语言数学陈述与形式语言声明之间的对应关系建模为二部知识图谱中带“形式化”标签的跨边，并将这些跨边的恢复与生成作为链接预测问题进行研究。 |
| [^232] | [Evaluating Open-Ended Decision-Making with LLM-as-Environment](https://arxiv.org/abs/2612.02437) | 本文受兵棋推演启发，提出由领域专家设计提示的“LLM裁判”来模拟长期模糊决策的展开结果，构建了低成本、可扩展且随模型进步而改进的开放式决策评估环境。 |
| [^233] | [Augmenting LSTM performance on financial time series forecasting via architecture search](https://arxiv.org/abs/2612.01811) | 该论文提出利用神经架构搜索（NAS）技术自动优化LSTM架构，使单一模型无需人工定制即可处理多种金融时间序列数据，并首次引入“带拒绝的分类”作为评估基准。 |
| [^234] | [Learning to Reason More Implicitly Improves Explicit Reasoning on Harder Problems](https://arxiv.org/abs/2612.01625) | 提出步骤丢弃训练法，通过让模型在不完整思维链上进行隐性推理、一步内隐式完成多个推理步骤，从而提升模型在更难问题上的显式推理能力 |
| [^235] | [ChemSteer: Controllable Molecular Generation via Locally Linear Steering in Chemical Language Models](https://arxiv.org/abs/2612.00454) | 该论文提出ChemSteer方法，论证了化学语言模型中的分子性质控制本质上是“局部线性”的——由于表示流形弯曲，不同结构族需要不同的引导方向，从而通过局部线性引导实现了可控的分子生成。 |
| [^236] | [Post-training weight repair for simulation-based inference](https://arxiv.org/abs/2611.41264) | 该论文提出了一种名为VEFR（经验证的进化式功能修复）的训练后权重修复方法，利用训练损失的梯度和已有模拟数据来修正基于仿真推断网络中的微小系统性误差，从而提高参数拟合的精度。 |
| [^237] | [SimVLA 2.0: Instruction-Conditioned Control without Language Pretraining](https://arxiv.org/abs/2611.39682) | SimVLA 2.0 证明机器人操作中的 VLA 策略可以完全摒弃语言模型、文本编码器等语言预训练组件，仅用动作监督学习随机初始化的指令嵌入并结合预训练视觉编码器，就能达到与近期语言预训练系统相当的性能。 |
| [^238] | [Adaptive Sequence Modeling for Progressive Emergency Medical Service Protocol Prediction Under Streaming Information](https://arxiv.org/abs/2611.38357) | 该论文提出了一个渐进式紧急医疗服务协议预测框架，通过渐进式临床特征学习（PCFL）、面向阶段的时间池化集成（STEP）和分阶段证据提示（SEP），在患者信息流式积累的早期阶段实现协议判别，并支持与大型语言模型在相同信息可见性下的公平比较。 |
| [^239] | [Measurement-Triggered Channel Memories for Irregularly Sampled Clinical and Wearable Time Series](https://arxiv.org/abs/2611.36001) | 提出一种将不规则采样时间序列视为测量事件序列的小型模型，通过每通道专属记忆槽（保存精确运行统计与衰减值）、通道内单位阈值比较以及随实际时间间隔驱动的共享时间状态，以仅约6.3万参数在P19脓毒症基准上取得已发表最高AUPRC（63.9）。 |
| [^240] | [Clay v1.5: An Open Sensor-Agnostic Earth Observation Foundation Model](https://arxiv.org/abs/2611.35966) | Clay v1.5 是一个开放、传感器无关的地球观测基础模型，通过以波段波长和地面采样距离为条件，使单个冻结模型即可跨分辨率嵌入光学与SAR数据，并在43个基准测试上验证了其泛化能力。 |
| [^241] | [ClockRace: Temporal Graph Prediction from Addressed Time-Referenced Records](https://arxiv.org/abs/2611.35910) | 提出 ClockRace——一种以实体、实体对和关系寻址的稀疏时间引用记录为状态的时序图预测方法，将预测建模为候选节点间的“时钟竞赛”（即对数风险上的 softmax），并在 TGB 与 TGB 2.0 的 14 个数据集上验证了其在链接、异质图和知识图谱任务上的有效性。 |
| [^242] | [Bigger Model or Bigger Table? How Much Backbone a Chorus N-gram Module Replaces](https://arxiv.org/abs/2611.34725) | 该论文通过在 13.4 亿波兰语词元上训练 16M 至 349M 参数的模型，量化了 Chorus N-gram 哈希表模块对 transformer 主干网络的替代作用：当查找表与主干网络规模相当时，每个新增参数最多可替代 0.31 个主干参数，使模型能够以较小规模匹敌 1.16 至 1.34 倍大小的普通模型。 |
| [^243] | [Physics-Informed Learning for Multiplayer Differential Games](https://arxiv.org/abs/2611.33644) | 该论文提出一种在策略迭代框架内结合消失粘性退火调度、利用物理信息神经网络逼近N人对抗性微分博弈粘性解的方法，并通过可计算残差给出了显式的ε-纳什保证及有限时间收敛性证明。 |
| [^244] | [Bit-Flip Attacks on Quantized Neural Networks without Knowledge of Model Parameters](https://arxiv.org/abs/2611.32128) | CoarseHammer是一种无需模型参数、梯度或数据的比特翻转攻击方法，它利用量化不对称性将攻击集中于高精度保留的小型张量，可在任意比特位实施翻转，仅用最多24次翻转就能在包括大语言模型在内的多种神经网络中取得超过81.5%的攻击成功率。 |
| [^245] | [Unlocking the Power of Loops in Pretrained LLMs with Loop Residuals](https://arxiv.org/abs/2611.31094) | LoopRes通过让每个循环层借助可训练的循环感知键直接关注早期循环的输出（并限制在残差窗口内），使预训练大语言模型无需从头训练即可将循环结构转化为显著且一致的增益。 |
| [^246] | [CADENCE:Temporally Coherent Whole-Body Human Mesh Recovery that Preserves Expressive Hand Motion](https://arxiv.org/abs/2611.26783) | CADENCE提出了一种面向单目视频的全身SMPL-X网格恢复系统，通过沿运动学树的注意力机制为每个关节自适应选择学习到的零相位滤波器混合，在平滑躯干运动的同时保留快速手指动作等富有表现力的手部运动。 |
| [^247] | [Intelligent Embedding Pruning for Large-Scale Recommendation Models](https://arxiv.org/abs/2611.25288) | 该论文提出利用特征重要性来指导训练中嵌入剪枝的各表剪枝比例（FI-ITEP），在三个大规模推荐模型上实现 20%–40% 的内存节省并保持或提升准确率，同时显著减少训练所需的 GPU 数量。 |
| [^248] | [On Evaluating User Simulators for Interactive Agents](https://arxiv.org/abs/2611.24892) | 该论文对用户模拟器的评估指标本身进行元评估，发现现有方法无法可靠检测模拟用户行为中的多数故障，并据此提出了一种新的评估方法。 |
| [^249] | [FinVision: Multimodal AI for Visualizing Financial Narratives](https://arxiv.org/abs/2611.19956) | 本文提出FinVision，一个领域专用的多模态生成模型，仅凭公司年报中的管理层讨论与分析（MD&A）文本即可生成反映同期股价动态的隐含股票图表，将金融文本分析从数值表示拓展到文本到视觉的生成。 |
| [^250] | [TLRS-DPO: Token-Level Risk Scoring for Better Direct Preference Optimization](https://arxiv.org/abs/2611.11232) | TLRS-DPO通过令牌级风险评分、课程式补偿调度和风险自适应筛选机制，在保持完全离线的前提下将DPO从序列级优化扩展到细粒度的令牌级行为控制，只精准惩罚高风险令牌而非整个序列。 |
| [^251] | [When Are Nearby Experts Composable? Cross-Task Model Merging in Neural Thickets](https://arxiv.org/abs/2611.11177) | 该论文提出质量约束的谱选择框架来解决跨任务专家模型的可组合性问题，证明了邻近性与正交性不足以保证合并收益，并通过联合基线相对保留率的严格选择，在多个检查点和任务对实验中实现了优于Top-1平均的严格联合成功率。 |
| [^252] | [Subliminal Learning in Vision-Language Models](https://arxiv.org/abs/2611.08538) | 本研究证明潜意识学习现象同样存在于视觉-语言模型中——教师VLM能够通过与偏好完全无关的几何形状数字生成任务，将隐藏的动物或面部偏好传递给学生模型，传递差异最高可达约10个百分点。 |
| [^253] | [Same Behavior, Different Mechanism: What Finite Experiments Can Certify About Integrated Information](https://arxiv.org/abs/2611.08469) | 本文在具有已知真实答案的小型随机网络中精确刻画了整合信息 φ 等机制级量何时可被识别、连续且可由有限数据认证，并证明输入输出行为完全相同的网络可携带截然不同的整合信息（0.28 比特 vs 0 比特），但只需 4-53 次内部记录试验即可将其区分。 |
| [^254] | [USB Gym: A Gymnasium Testbed for Closed-Loop Ultrasound View Matching](https://arxiv.org/abs/2611.08352) | 提出了USB Gym——一个基于公开CT数据模拟超声的闭环超声视图匹配标准化测试平台，通过可替换插槽机制系统评估并组合20种已发表方法，为超声引导研究建立了统一可比较的基准。 |
| [^255] | [Using Transformers to Generate 3-Manifold Triangulations](https://arxiv.org/abs/2611.07514) | 该论文首次将GPT-2风格的Transformer应用于生成三维流形的三角剖分，并通过IsoFLOP曲线分析揭示了神经缩放规律（参数缩放指数α=0.49，每个参数234个token的最优训练比例）。 |
| [^256] | [A Law of Robustness for Log-Concave Covariates](https://arxiv.org/abs/2611.03653) | 本文将鲁棒性定律对协变量分布的要求从高斯集中性放宽至指数集中性，证明对数凹协变量在参数网络复杂度 Q ≤ 61n 时同样满足 √(nd/p) 的 Lipschitz 下界，并刻画了 Q ≥ n 时出现的 √(n/Q) 额外损失因子。 |
| [^257] | [Unified dynamics of training, learning, inference, and reinforcement in neural networks](https://arxiv.org/abs/2611.01345) | 该论文通过九项nanoGPT实验建立了训练、学习与推理间的定量关系，提出了预测更新后能力转变的直接预测器（准确率91.43%），发现重新平衡反馈可恢复被集中正确反馈侵蚀的技能，从而将三者闭合为统一的训练-学习-推理-强化动力学。 |
| [^258] | [When Can Edit Ordering Preserve Endpoint Couplings in Graph Flow Matching?](https://arxiv.org/abs/2610.38486) | 本文在泊松时钟下建立了图流匹配中端点耦合可恢复性的精确判据：源盲马尔可夫投影能达到不可避免的有限预算误差下界，当且仅当通向不同目标的轨迹不共享图状态，而通向同一目标的轨迹允许合并。 |
| [^259] | [Approximation Families and the Statistical Efficiency of Denoising Score Matching](https://arxiv.org/abs/2610.36205) | 该论文证明了在 Ornstein-Uhlenbeck 流下对非高斯分布进行多项式得分匹配时，得分估计方差会沿多项式次数的某个子序列指数增长，且通过扩散半群平均损失（OISM）虽能降低每一固定次数的方差，却无法在足够小的时间消除这种指数不稳定性。 |
| [^260] | [Reinforcement Learning with Multi-Step Transition Predictions: A Bellman Theory](https://arxiv.org/abs/2610.32887) | 该论文提出块反馈协议下的贝叶斯贝尔曼方程理论，揭示多步转移预测的价值源于递归改变贝尔曼展开中最大化与期望的顺序，从而无需状态空间指数级扩展即可量化预测信息对强化学习的增益。 |
| [^261] | [Kolibri: A Sovereign European Model on the Pareto Frontier](https://arxiv.org/abs/2610.31945) | Kolibri是一个总参数78.1B、激活参数仅3.46B的英德双语开源混合专家模型，通过完全自主掌控的数据与训练流程实现德语占比超20%（含2T自建德语token）的训练，在帕累托前沿上实现了面向主权化部署的高效性能。 |
| [^262] | [Loopholing All the Way: Language Modeling with pure Self-Conditioning](https://arxiv.org/abs/2610.30068) | 提出LAW方法，将自条件化从辅助技巧提升为连续生成模型的核心机制，通过在去噪步骤间传播期望嵌入并在最后一次性解码，在数独、迷宫和GSM8K等任务上超越了现有的离散与连续扩散语言模型。 |
| [^263] | [Same Spectrum, Harder First-Order Training: Phase-Locking in Single- versus Multi-Qubit Re-Uploading Circuits](https://arxiv.org/abs/2610.21778) | 单比特重复上传电路虽与多比特电路在相同编码预算下具有同等的傅里叶表达能力，但因布洛赫球约束产生的“相位锁定”使其切方向至多只有 $2E+2$ 个（远少于双比特对照电路的 $6E+6$ 个），导致一阶训练明显更困难。 |
| [^264] | [Hypothesis Selection via Weighted Medians](https://arxiv.org/abs/2610.20375) | 本文提出了一种基于加权中位数的假设选择算法，在达到最优近似因子和样本复杂度的同时，将运行时间对失败概率的依赖从多项式级改进为对数级。 |
| [^265] | [MAEM: Mitigating Recency Bias via a Replay-Free, Capacity-Controlled Dynamic Mixture of Experts for Class-Incremental Graph Learning](https://arxiv.org/abs/2610.20238) | 提出MAEM框架，通过为每个新会话训练并冻结专用专家、以无重放且容量受控的动态专家混合方式进行路由，从而在无需任务标识的情况下缓解类增量图学习中的近期偏差与灾难性遗忘。 |
| [^266] | [On the Monitorability of Natural Language Autoencoders: Identification vs Discrimination](https://arxiv.org/abs/2610.18727) | 论文将自然语言自编码器的训练与监督部署形式化为两种不同的指称博弈，并指出二者之间的差距导致其解释虽能识别对应的激活，却难以让人类监控者从多个近似叙述中辨别出真实的那一个。 |
| [^267] | [Calibrating LLM Explanations to Human Decisions with Reinforcement Learning](https://arxiv.org/abs/2610.17306) | 本文提出HD-RL强化学习框架，通过校准人类决策模拟器并结合代理奖励模型来优化LLM生成的解释，使其真正提升人类在AI文本检测等任务中的决策质量，而非仅仅优化模型自身性能或人类偏好。 |
| [^268] | [Learning to Design SR Solvers: Harness Optimization for Symbolic Regression](https://arxiv.org/abs/2610.16966) | 提出HarnessSR框架，将符号回归智能体的框架本身作为优化目标，通过联合优化提示词与工作流来构建可复用的符号回归智能体，并支持多种方程发现机制。 |
| [^269] | [Explainable Suicide Risk Assessment on Social Media with Multi-Task QLoRA](https://arxiv.org/abs/2610.00610) | 该论文提出一种基于QLoRA微调Qwen2.5-Instruct模型的多任务系统，同时完成社交媒体自杀风险评估中的风险等级分类、证据短语提取和多标签风险与保护因素识别三项任务，并通过多模型概率平均、交叉折共识等定制化聚合策略实现可解释的风险评估。 |
| [^270] | [Safety of Latent Communication in Multi-Agent Systems](https://arxiv.org/abs/2609.39788) | 多智能体系统的潜在通信链路即使经过良性训练也会增加有害合规性，攻击者可通过投毒或强化学习攻击进一步放大这一安全风险。 |
| [^271] | [Principal Component Regression Dominates all Monotone Spectral Filters for Linear Regression](https://arxiv.org/abs/2609.39440) | 本文证明经过最优调参的主成分回归（PCR）在逐实例有限样本风险意义下优于包括梯度下降和岭回归在内的所有单调谱滤波器，从而在单调滤波器类中达到最优且可容许。 |
| [^272] | [RL-PaO: Prediction as Action in Decision Making under Uncertainty](https://arxiv.org/abs/2609.37065) | RL-PaO将预测视为强化学习中的动作，通过把预测误差与实际决策成本显式对齐，在无需对黑箱优化求解器求导的情况下，在日前能源调度中实现了约10%的成本降低。 |
| [^273] | [Long-Horizon Scaling: Stalls Predict When, Headroom Predicts How Much](https://arxiv.org/abs/2609.35236) | 本论文通过分析七个模型的665次AutoLab运行和九个模型的1,517次FrontierSWE运行，发现长时程智能体运行中的“停顿期”可预测下一步是否会出现新的最优成绩（即何时值得重启），而“余量”（当前最佳得分与任务参考值的差距）可预测下一步提升的幅度，从而为智能体运行的停止与重启决策提供了依据。 |
| [^274] | [QuantForge: Discovering Residual Decompositions for MXFP4 Post-Training Quantization](https://arxiv.org/abs/2609.34680) | QuantForge利用配对的BF16-MXFP4孪生模型进行反事实对照与运行时验证，引导LLM程序搜索自动发现MXFP4 W4A4训练后量化的残差分解方案，最终发现了更优的HiRes量化器。 |
| [^275] | [Safe Score Matching: Diffusion Policies with Hamilton-Jacobi Reachability for Online Safe Reinforcement Learning](https://arxiv.org/abs/2609.33337) | 该论文提出将哈密顿-雅可比可达性与扩散策略相结合的安全得分匹配方法，以应对硬状态级安全约束导致的多模态目标动作分布问题，避免传统高斯或确定性执行器坍缩到次优模式。 |
| [^276] | [The Impact of Stochasticity on the Rashomon Effect in Machine Learning](https://arxiv.org/abs/2609.32934) | 本文从解空间多样性、预测多样性和决策依据多样性三个互补维度，实证研究了不同的训练随机性来源（如权重初始化等）对机器学习中Rashomon效应表现出的相似或不同的影响。 |
| [^277] | [Fast and Precise Learned Charged-Particle Trajectory Regression at the Large Hadron Collider](https://arxiv.org/abs/2609.32479) | 该论文将带电粒子轨迹参数回归建模为序列任务，证明双向门控线性循环编码器可复现传统卡尔曼滤波径迹拟合的全部精度，并借助自定义内核实现显著更高的推理吞吐量。 |
| [^278] | [Learning the Cost of Reliable Inference](https://arxiv.org/abs/2609.28322) | 该论文设计了一个基于反向第二价格拍卖的大模型采购平台，通过提供商竞争驱动token定价，并在学习各提供商质量的同时，将查询路由到满足质量阈值的最具成本竞争力的提供商。 |
| [^279] | [Feed the Panel Dimensions, Not Verdicts: Rubric-Decomposed Fusion of Vision-Language Aesthetic Judges](https://arxiv.org/abs/2609.27110) | 由多个视觉语言模型组成的评审团在融合整体美学判定时无法显著超越最佳单模型，而让各模型按人工评分准则对图像进行五维度评分并融合这些分数，则能可靠地击败最佳单个模型。 |
| [^280] | [SoftTri: Smooth Triangular Membership Functions for Adaptive Fuzzy Inference Systems](https://arxiv.org/abs/2609.20194) | 提出 SoftTri——一种受 Swish 激活函数启发的可微平滑三角隶属函数，在保持经典三角隶属函数几何结构与局部性的同时实现无穷阶光滑，使神经模糊系统具备高效的端到端梯度优化能力。 |
| [^281] | [Rethinking Domain Specialization for Open-Ended Scientific Reasoning in Astronomy Language Models](https://arxiv.org/abs/2609.17644) | 该研究通过天文学奥赛问答基准发现，强大的通用大模型在开放式科学推理中表现优于领域专业化模型，表明领域微调的价值应被视为取决于具体任务和部署环境的选择。 |
| [^282] | [Transfer Learning for Socioeconomic Estimation in Forced-Displacement Settings](https://arxiv.org/abs/2609.15773) | 该论文利用迁移学习将面向一般人群开发的地球观测与机器学习工具适配到强制流离失所环境中，为被迫流离失所人群提供更频繁更新、空间粒度更细的社会经济状况补充证据。 |
| [^283] | [ExpertHTR: Unified Handwritten Text Recognition with Multi-Task Learning and Sparse Mixture-of-Experts](https://arxiv.org/abs/2609.12705) | ExpertHTR提出了一种基于多任务学习与稀疏混合专家的统一视觉-语言框架，通过统一的页-区域-行表示整合异构手写识别数据集，构建四个互补训练任务，并利用Sparsegen机制实现专家数量的动态激活，无需额外人工标注。 |
| [^284] | [Exact-Form Regret for Gradient Descent, Mirror Descent and Follow-the-Regularized-Leader](https://arxiv.org/abs/2609.09466) | 本文提出“精确性”（即位移场由标量势生成、一形式恰当）作为统一几何原理，刻画了梯度下降、镜像下降和FTRL实现次线性遗憾的条件，并指出非零环量是产生遗憾的互补阻碍。 |
| [^285] | [Inferred Generative-Process Diversity Predicts Correlated Failure Across Language Models](https://arxiv.org/abs/2609.03422) | 该论文提出“生成过程多样性”这一比语义多样性更根本的模型多样性概念，并基于算法信息论用经置换控制的归一化压缩距离来度量语言模型间的推断生成过程多样性，从而预测语言模型间的相关失效。 |
| [^286] | [TACIT-Switch: Cost-Aware Model Escalation for LLM Agents from Censored Supervision](https://arxiv.org/abs/2608.27911) | 提出TACIT-Switch方法，利用教师标注的删失干预时间学习永久性移交策略，以成本感知的方式决定何时将LLM智能体从小模型骨干升级至大模型骨干，部署时无需教师参与即可将成功率提升7.4-11.1个百分点。 |
| [^287] | [Cross-simulator transfer with foundation model summaries: Towards robust SKA-era reionization inference](https://arxiv.org/abs/2608.26354) | 本文提出利用自监督预训练的视觉变换器作为基础模型，生成跨模拟器可迁移的摘要，从而在无需重新训练的情况下实现稳健的再电离参数推断，解决了模拟器不匹配问题。 |
| [^288] | [Improved Analysis for Hessian-free High-resolution Monte Carlo Sampling](https://arxiv.org/abs/2608.25052) | 本文为无海森矩阵高分辨率动力学提供了改进的显式收缩率和非渐近收敛分析，在非凸势下优于欠阻尼朗之万方法。 |
| [^289] | [A Mean-Field Framework for Inference-Time Distributional Control of Diffusion Models](https://arxiv.org/abs/2608.08770) | 该论文提出了一个平均场框架，为扩散模型在推理阶段依据分布层面奖励进行分布控制提供了有理论保证的方法。 |
| [^290] | [UAV3DCrop: Benchmarking 3D Reconstruction in Repeated Multi-Angle UAV Crop Surveys](https://arxiv.org/abs/2608.06404) | 该论文发布了UAV3DCrop基准——利用同一传感器在三个生长季内对玉米、大豆、小麦和燕麦进行重复多角度、毫米级分辨率的无人机航测，用以评估场景优化的NeRF/3DGS方法与零样本前馈模型能否在真实作物田中重建出具备度量与农学价值的三维几何。 |
| [^291] | [Learned, Relied Upon, or Necessary? Separating Checkpoint Dependence from Task-Level Value in Sheaf Graph Neural Networks](https://arxiv.org/abs/2607.25387) | 该论文提出LRN-Evaluation评估框架，通过“习得、依赖、必需”三项测试，将层束图神经网络在固定检查点处对学习到的边条件映射的依赖性与该映射的实际任务级价值分离开来，从而检验学习映射是否真正必要。 |
| [^292] | [The C-index illusion: discrimination without calibration in published survival models](https://arxiv.org/abs/2607.19526) | 该研究通过对三个真实已发表的生存机器学习模型的复现分析，首次实证证明仅依赖C指数等判别指标会系统性误导模型评估，揭示了即使判别能力接近完美（C≈0.96）的模型也可能存在严重的校准缺陷。 |
| [^293] | [Innocuous-Seeming Data, Latent Ideology: Ideological Generalisation in Finetuned LLMs](https://arxiv.org/abs/2607.14888) | 在狭窄但看似无害、事实合理且能通过内容审核的数据上微调大语言模型，会引发跨无关话题的广泛意识形态泛化，即使模型的一般能力保持不变。 |
| [^294] | [Transplanting, inverting, and preventing a misalignment persona: LoRA versus full fine-tuning in Qwen2.5-32B](https://arxiv.org/abs/2607.04510) | 该研究发现Qwen2.5-32B中的涌现性失对齐由一个可移植、可消融且具因果性的潜在人格方向介导，其启用与否取决于微调方法——rs-LoRA会启用该方向而全量微调则不会。 |
| [^295] | [PromptPET: Prompt Obfuscation Against Profiling by AI Agents](https://arxiv.org/abs/2607.02932) | 提出PromptPET这一用户端提示词混淆方法，通过删减、抽象、替换及新颖的“诱饵”策略在发送前隐藏用户提示中的敏感信息，在防止AI智能体用户画像的同时仍能获得有用的回复。 |
| [^296] | [CoMet: Context and Multiplicity Decomposition for Multimodal Uncertainty Estimation](https://arxiv.org/abs/2606.32012) | 提出CoMet方法，通过将多模态大语言模型的不确定性分解为上下文特定项（捕捉给定任务或提示引起的歧义）和多样性特定项（捕捉与之相容的合理答案数量），从而在开放式多模态场景下实现不确定性估计。 |
| [^297] | [Approximating velocity fields with planted point attractors via Neural-ODE for classification purposes](https://arxiv.org/abs/2606.23550) | 该论文提出在神经常微分方程（Neural-ODE）中植入预设的平衡点作为类别指示器，利用速度场的通用逼近能力塑造动力学景观并形成吸引域，从而将每个输入有效地引导至其对应的目标类别，实现分类任务。 |
| [^298] | [On the Asymptotic Redundancy of Timestep Conditioning in Diffusion Models](https://arxiv.org/abs/2606.20416) | 本文从理论上证明在高维极限下扩散模型可从受损样本本身一致估计出噪声尺度，使显式时间步条件化在渐近意义上变得冗余，并通过U-Net和Diffusion Transformer的实验佐证了这一结论。 |
| [^299] | [Strategic Feature Selection](https://arxiv.org/abs/2606.18867) | 该论文开创了对“通过特征选择实现策略性分类”及其与岭正则化交互作用的形式化研究，主要发现是仅依据特征的可操纵性来排除单个特征通常是次优的。 |
| [^300] | [Memorization in LLM-Based Generative Recommendation: Observations, Implications, and Improved Training](https://arxiv.org/abs/2606.17276) | 本研究揭示了基于大语言模型的生成式推荐系统存在显著的“一跳记忆”现象——其相对于传统基线的大部分性能提升，实际上来自可以通过记忆训练数据直接预测的目标物品，而非对预训练知识的真正泛化利用。 |
| [^301] | [Polynomial-Time Mistake-Bounded Language Generation](https://arxiv.org/abs/2606.16077) | 本文提出了错误有界语言生成（MBLG）框架的多项式时间版本，证明了奇偶函数、对称函数、2CNF及具有多项式个最大项的单调函数等多个布尔函数族是多项式时间MBLG，并在单向函数存在假设下证明文字析取族不是多项式时间MBLG，从而揭示多项式时间MBLG族在并集下不封闭，且与多项式时间PAC可学习性严格分离。 |
| [^302] | [Orch-RM: Reward Modeling for Multi-Agent Orchestration](https://arxiv.org/abs/2606.13598) | Orch-RM 提出了一种无需人工标注的编排奖励建模框架，通过利用多智能体执行中的中间产物构建训练信号，将编排器训练效率提升最高10倍，并使测试时扩展准确率提升最高8%。 |
| [^303] | [Reinforcement Learning for Neural Model Editing](https://arxiv.org/abs/2606.13461) | 该论文提出将神经模型编辑转化为强化学习问题的探索性框架，通过引入MaskWorld和ShiftWorld两个环境让智能体仅凭奖励反馈修改模型权重，在偏见消除和机器遗忘等传统依赖专用算法的任务上实现了有效编辑且保持了模型整体性能。 |
| [^304] | [SegmentAnyTreeV2: Scaling Transformer-Based Tree Instance Segmentation Across Sensors, Platforms, and Forests](https://arxiv.org/abs/2606.08206) | SegmentAnyTreeV2提出了一个与传感器和平台无关的基于Transformer的森林点云树木语义与实例分割框架，并发布了包含428个场景、27,033棵标注树木的跨生物群系和激光雷达平台的标准化大规模数据集FOR-instance v3。 |
| [^305] | [What Makes a Good Function Vector?](https://arxiv.org/abs/2606.05079) | 本文提出“内涵框架”（对任务执行最关键的显著指令词元子集）是决定函数向量忠实性的关键，将其用于限制归因计算可使引导准确率平均提升18%，并借助逐层相关性传播实现约500倍加速的梯度归因提取。 |
| [^306] | [Uncertainty-Aware End-to-End Co-Design of Neural Network Processors: From Training and Mapping to Fabrication](https://arxiv.org/abs/2606.04850) | 本文基于单调协同设计理论提出了一个统一的不确定性感知端到端协同设计框架，将神经网络处理器的网络训练、芯片映射、晶圆级制造、迁移和计算资源分配解耦为五个仅通过功能-资源接口交互的模块，从而支持各组件的独立改进而无需重构整个流程。 |
| [^307] | [Generative Markov Modeling Framework for Distributed Computing Systems](https://arxiv.org/abs/2606.03061) | 该论文提出了一个将分布式计算系统建模为在结构化状态上因子分解的生成式马尔可夫模型的通用框架，使原本难以处理的复杂系统状态上的仿真、推理和策略学习成为可能，并连接了分布式计算、马尔可夫链理论与强化学习。 |
| [^308] | [CardioLens: Revealing the Clinical Reality Gap of MLLMs via Multi-Sequence Cardiac MRI Evaluations](https://arxiv.org/abs/2606.00123) | CardioLens是基于非公开医院多序列心脏磁共振数据构建的抗泄漏评估基准，通过对图像理解、报告生成和疾病诊断三个阶段的测试，揭示了多模态大语言模型与真实临床诊断需求之间的巨大差距。 |
| [^309] | [Supervised Distributional Reduction via Optimal Transport and Dependence Maximization](https://arxiv.org/abs/2605.27619) | 提出了有监督分布约简（SDR）算法，通过将基于 FGW 目标的最优传输与显式依赖最大化相结合，学习兼顾数据内在几何结构与任务相关信号的目标感知表示。 |
| [^310] | [Mitigating Label Bias with Interpretable Rubric Embeddings](https://arxiv.org/abs/2605.21455) | 本文提出“评分标准嵌入”这一可解释表示框架，用专家定义的标准特征替代黑盒嵌入进行预测，从而在真实标签难以获取的场景（如招聘、录取）中有效缓解模型从有偏见的历史评估中继承的标签偏见。 |
| [^311] | [MaxSketch: Robust Distinct Counting in Streams via Random Projections](https://arxiv.org/abs/2605.15571) | 提出基于随机高斯投影的最大线性概要 MaxSketch，利用学习型表示中的几何结构，在噪声流数据的鲁棒基数估计问题上大幅改进了内存消耗，突破了此前 Õ(√n/ε) 字内存的理论限制。 |
| [^312] | [BioHuman: Learning Biomechanical Human Representations from Video](https://arxiv.org/abs/2605.14772) | 该论文构建了首个大规模视觉-生物力学对齐数据集BioHuman7M（746万帧），并提出端到端的BioHuman框架，融合运动学、图像级视觉证据与接触信息，直接从视频预测全身肌肉激活，从而连接视觉与生物力学。 |
| [^313] | [The Bicameral Model: Bidirectional Hidden-State Coupling Between Parallel Language Models](https://arxiv.org/abs/2605.11167) | 该论文提出“双院模型”机制，通过轻量级可训练接口让两个冻结的预训练语言模型在中间隐藏状态层面进行双向、连续的同步通信，从而实现主模型与辅助模型（负责工具调用、约束求解、代码执行）的协作，无需将信息序列化为离散token。 |
| [^314] | [RelFlexformer: Efficient Attention 3D-Transformers for Integrable Relative Positional Encodings](https://arxiv.org/abs/2605.10706) | RelFlexformer是一类基于非均匀傅里叶变换（NU-FFT）的高效3D-Transformer模型，可通过任意可积调制函数灵活集成3D相对位置编码，将注意力计算复杂度降至O(L log L)，并将现有高效RPE注意力方法从结构化网格推广到点云等非结构化3D场景。 |
| [^315] | [HyperTransport: Amortized Conditioning of T2I Generative Models](https://arxiv.org/abs/2605.08254) | HyperTransport 提出一种超网络框架，将预训练编码器（CLIP）的嵌入直接映射为激活引导干预参数并端到端训练，从而免除了每个新概念需单独优化的成本，实现对文本到图像生成模型的高效条件控制。 |
| [^316] | [Toward Better Geometric Representations for Molecule Generative Models](https://arxiv.org/abs/2605.07693) | LENSEs通过联合训练的表示头、分子感知损失与多层次特征聚合机制，显著提升了表示条件化分子三维生成中几何表示的质量和利用效率。 |
| [^317] | [Theoretical Limits of Language Model Alignment](https://arxiv.org/abs/2605.07105) | 该论文推导了固定KL预算下语言模型对齐所能获得的最大奖励增益的闭式表达式，发现其由Jeffreys散度而非先前认为的KL散度平方根决定，并通过将其表述为基础模型下的协方差，提出了一个能从基础模型预测可实现对齐增益的实用估计器。 |
| [^318] | [Christoffel-DPS: Optimal sensor placement in diffusion posterior sampling for arbitrary distributions](https://arxiv.org/abs/2605.06861) | 该论文提出Christoffel-DPS方法，将最优传感器布置融入扩散后验采样框架，突破了经典方法依赖高斯假设的局限，能够针对任意复杂分布进行最优传感器选择。 |
| [^319] | [Memory Inception: Latent-Space KV Cache Manipulation for Steering LLMs](https://arxiv.org/abs/2605.06225) | 提出了一种无需训练的记忆植入（MI）方法，通过在选定层注入由文本导出的KV缓存，在潜在注意力空间中引导大语言模型，实现了优于激活引导、可与提示方法媲美的控制效果，并支持对话中途的行为更新。 |
| [^320] | [MIMIC: A Generative Multimodal Foundation Model for Biomolecules](https://arxiv.org/abs/2604.24506) | MIMIC是在新构建的多模态生物分子数据集LORE上训练的生成式多模态基础模型，能够从部分观测的模态出发，跨基因组、转录组和蛋白质组重建或生成缺失的生物分子状态成分，并在下游RNA和蛋白质任务上达到最先进水平。 |
| [^321] | [DistortBench: Benchmarking Vision Language Models on Image Distortion Identification](https://arxiv.org/abs/2604.19966) | 研究者提出DistortBench基准，用13,500个涵盖27种失真类型和五个严重程度的四选一问题评估18个视觉语言模型，发现最佳模型准确率仅61.9%、仍低于人类基线65.7%，表明当前VLM对低级图像退化的感知能力明显不足。 |
| [^322] | [TabRSI: Recursive Self-Improvement of Tabular Language Models via Stratified Group Contrast Optimization](https://arxiv.org/abs/2604.18966) | 该论文提出TabRSI递归后训练框架及分层组对比优化方法，使表格语言模型与统计反馈模型（真伪判别器和评分器）在多轮迭代中共同自适应，从而实现表格合成模型的递归自我改进。 |
| [^323] | [Post-Hoc Uncertainty-Aware Explanations for Deployed Power Quality Disturbance Classifiers via Laplace Approximation](https://arxiv.org/abs/2604.13658) | 本文提出了一种基于拉普拉斯近似的后验贝叶斯解释方法，为已部署的电能质量扰动分类器提供带可靠性度量的不确定性感知解释，无需重新训练即可增强特征性事件的定位清晰度。 |
| [^324] | [FedRio: Personalized Federated Social Bot Detection via Cooperative Reinforced Contrastive Adversarial Distillation](https://arxiv.org/abs/2604.10678) | 提出FedRio框架，通过自适应消息传递的图神经网络骨干、基于生成对抗网络的联邦知识提取机制以及协同强化对比对抗蒸馏，在保护数据分布异质性的同时实现跨平台知识共享的个性化社交机器人检测。 |
| [^325] | [EvoLen: Evolution-Guided Tokenization for DNA Language Model](https://arxiv.org/abs/2604.08698) | 提出EvoLen分词器，通过将进化分层与长度感知解码相结合，把进化信息直接融入DNA语言模型的分词过程，从而优先保留调控基序等功能性序列模式。 |
| [^326] | [Graph-Based Dynamic Expert Selection for Personalized Federated Learning](https://arxiv.org/abs/2603.28006) | 该论文提出了FedDES，一种基于图的实例级个性化联邦学习方法，将客户端模型视为专家，并针对目标客户端的每个样本动态选择最相关的专家进行知识迁移，同时支持异构模型架构，从而同时缓解客户端间和客户端内部的负迁移问题。 |
| [^327] | [Uncertainty-Aware Distribution-to-Distribution Flow Matching for Scientific Image Generation](https://arxiv.org/abs/2603.21717) | 该论文提出保持边缘分布的随机流匹配（SFM）及其贝叶斯扩展BSFM，并配合AVUQ方差缩减不确定性量化方法，为科学图像生成提供跨实验室与设备的泛化能力以及分布外样本的可靠检测能力。 |
| [^328] | [Self-Regularized Learning Methods](https://arxiv.org/abs/2603.17160) | 本文提出了“自正则化”这一通用分析框架，无需显式正则化即可刻画梯度下降、镜像下降和邻近点等算法的隐式复杂度控制机制，并证明只需算法满足自正则化性质即可获得极小极大最优的统计收敛速率。 |
| [^329] | [Discovery of interaction and diffusion kernels in particle-to-mean-field multi-agent systems](https://arxiv.org/abs/2603.15927) | 本文提出一种数据驱动框架，通过稀疏回归直接从有限的轨迹数据中识别随机多智能体系统的非局域相互作用核与扩散项，无需观测成对相互作用或任何先验知识。 |
| [^330] | [Learning Representations for Parameter-Free Retrieval in Continual Fine-Tuning of Pre-Trained Models](https://arxiv.org/abs/2603.13235) | 该论文提出一种利用任务自适应表示的分布结构实现无参数检索微调模块的新型持续学习框架，从而避免检索函数本身的灾难性遗忘，在适应性与知识保留之间取得平衡。 |
| [^331] | [Operational Learnability under Physical Access Constraints: Coarse-Grained Measurements and Quantum Copy Complexity](https://arxiv.org/abs/2603.00417) | 本文提出“物理感知可学习性”框架，以操作性的可区分性为核心原则，证明粗粒化测量等物理访问约束可使完全访问下可学习的任务变得不可学习，并引入量子复制复杂度刻画学习所需的物理资源。 |
| [^332] | [SimVLA: Attributing Gains in VLA Models Through Controlled Ablation](https://arxiv.org/abs/2602.18224) | 该论文提出刻意极简的VLA基线模型SimVLA作为受控实验平台，通过单变量消融实验发现训练动态（而非架构或任务配置）才是VLA模型性能提升的最大驱动因素，可带来约54%–94%的性能波动。 |
| [^333] | [Transfer Learning of Linear Regression with Multiple Pretrained Models: Benefiting from More Pretrained Models via Overparameterization Debiasing](https://arxiv.org/abs/2602.16531) | 该论文研究了利用多个可能过参数化的预训练模型进行线性回归迁移学习，证明了使用足够多的过参数化预训练模型有助于迁移学习，并提出了一种简单的去偏方法来克服预训练模型的过参数化偏差。 |
| [^334] | [Unlocked Backpropagation using Wave Scattering](https://arxiv.org/abs/2602.10461) | 该论文通过引入额外的“优化时间”维度，将反向传播重新表述为具有有限传播速度的对向波变量之间的散射问题，从而推导出一系列无需前向-后向锁定的解锁算法用于训练神经网络。 |
| [^335] | [Counterfactual Maps: What They Are and How to Find Them](https://arxiv.org/abs/2602.09128) | 该论文提出“反事实地图”这一创新概念，利用树集成可压缩为带标签超矩形划分的几何结构，将反事实搜索转化为最近区域搜索问题，从而为树集成模型提供了一种兼具最优性保证与高效性的全局追索表示方法。 |
| [^336] | [Live-Evo: Online Evolution of Agentic Memory from Continuous Feedback](https://arxiv.org/abs/2602.02369) | Live-Evo 提出了一种在线自演化记忆系统，通过经验库与元指导库将经验内容与使用方式解耦，并依据持续反馈动态更新经验权重，使 LLM 智能体能够在真实分布偏移和持续反馈下持续学习。 |
| [^337] | [Shattered Compositionality: Counterintuitive Learning Dynamics of Transformers for Arithmetic](https://arxiv.org/abs/2601.22510) | 该研究提出了“破碎的组合性”现象，发现 Transformer 在算术任务上以反直觉的并行或倒序方式习得技能，并证明这种学习动态源于对训练数据的相关性匹配而非因果或程序性组合。 |
| [^338] | [Value-Based Pre-Training With Downstream Feedback: Meta-Learn Your Pre-Training Objectives](https://arxiv.org/abs/2601.22108) | 提出V-pretraining方法，通过轻量级任务设计器利用少量可验证下游样本预测每次自监督更新对下游损失的一阶改进，为预训练提供步级反馈，从而以元学习方式优化预训练目标。 |
| [^339] | [The Tag is the Signal: URL-Agnostic Credibility Scoring for Messages on Telegram](https://arxiv.org/abs/2601.13294) | 提出Tag2Cred，一种不依赖URL的可解释可信度评分方法，利用微调的大语言模型将消息分解为主题、主张框架、行动号召和证据四个要素，在Telegram高风险消息识别上显著优于TF-IDF和SBERT等传统方法。 |
| [^340] | [Physically consistent model learning for reaction-diffusion systems](https://arxiv.org/abs/2512.14240) | 该论文提出了一个框架，通过调整参数化反应项（如神经网络）使其满足拟正性和质量控制，从而保证学习得到的反应扩散系统保持状态非负性并在附加条件下适定。 |
| [^341] | [Automated Data Enrichment using Confidence-Aware Fine-Grained Debate among Open-Weight LLMs for Mental Health and Online Safety](https://arxiv.org/abs/2512.06227) | 本文提出置信度感知细粒度辩论（CFD）框架，通过开放权重大语言模型间的细粒度协作辩论模拟人类标注过程，实现心理健康与在线安全领域鲁棒的多标签自动化数据增强，并贡献了两个专家标注数据集。 |
| [^342] | [Scalable Bayesian Network Structure Learning Using Tsetlin Machine to Constrain the Search Space](https://arxiv.org/abs/2511.19273) | 提出利用Tsetlin机器作为特征选择器来缩小条件独立性测试的搜索空间，在保持与现有基线方法相当精度的同时，大幅降低了高维数据下贝叶斯网络结构学习的计算时间。 |
| [^343] | [Attention as Intrinsic Optimizers: Forward Inference through the Energy Principle](https://arxiv.org/abs/2511.00907) | 本文提出一个统一的能量框架，将注意力模型的前向推理解释为对全局能量的隐式优化过程，并由此推导出线性注意力、门控线性注意力和softmax注意力等多种注意力形式。 |
| [^344] | [Understanding Multi-View Transformers](https://arxiv.org/abs/2510.24907) | 多视角Transformer在单次前向传播中逐层渐进式地精化3D重建，其中单视角注意力与跨视角注意力扮演一致且互补的角色，且重建收敛速度随样本难度而变化。 |
| [^345] | [MetaCluster: Enabling Deep Compression of Kolmogorov-Arnold Networks](https://arxiv.org/abs/2510.19105) | 提出MetaCluster框架，通过与KAN联合训练的轻量级元学习器将系数向量约束到低维流形上，再结合K-means聚类共享质心与码本微调，在不牺牲精度的情况下大幅压缩KAN的参数与存储。 |
| [^346] | [Kernel-Based Nonparametric Tests For Shape Constraints](https://arxiv.org/abs/2510.16745) | 本文提出基于核方法的非参数检验，在只能从带噪声且可能间接的收益观测中推断函数的情形下检验单调性与凸性形状约束，并在弱相依条件下给出有限样本界与联合单侧Wald检验。 |
| [^347] | [CrossLag: Predicting Major Dengue Outbreak Signals with Limited Data and Transformers](https://arxiv.org/abs/2510.03566) | 该论文提出CrossLag——一种将信号间滞后信息融入架构的轻量级环境知识驱动Transformer模型（可视为VAR的Transformer扩展），在有限数据下成功预测新加坡登革热重大疫情信号并超越现有最先进基线方法。 |
| [^348] | [Variational Secret Common Randomness Extraction](https://arxiv.org/abs/2510.02048) | 该论文提出基于变分概率量化（VPQ）的两阶段秘密密钥提取框架，利用变分对抗目标在量化阶段即抑制信息泄漏，从而无需单独的隐私放大步骤即可实现安全密钥提取，并证明其训练损失是单向秘密密钥容量的下界。 |
| [^349] | [Interpretable Network-assisted Random Forest+](https://arxiv.org/abs/2509.15611) | 本文提出了一种基于随机森林泛化（RF+）的可解释网络辅助模型族，在实现极具竞争力的预测精度的同时，通过直接从模型参数和结构推导出的内在可解释性度量，弥合了网络辅助预测中预测性能与可解释性之间的差距。 |
| [^350] | [Machine Learning in Micromobility: A Systematic Review of Datasets, Techniques, and Applications](https://arxiv.org/abs/2508.16135) | 本综述系统梳理了2019至2024年间95项研究，从数据集特征、机器学习技术及应用场景三个维度对微型交通领域的研究现状进行了结构化总结。 |
| [^351] | [Attention as Conditioning: What Classical Learning Theory Predicts About Linear Transformers](https://arxiv.org/abs/2508.08289) | 论文揭示线性注意力的状态更新与动物学习理论中的经典模型（Hebbian接近性、Rescorla-Wagner误差校正、刺激痕迹衰减）逐项等价，从而将条件反射现象转化为线性Transformer上下文行为的可检验预测。 |
| [^352] | [ProvCreator: Synthesizing Complex Heterogeneous Graphs with Node and Edge Attributes](https://arxiv.org/abs/2507.20967) | ProvCreator是一个基于大语言模型的合成图生成框架，通过将图合成转化为序列生成任务，实现了对带有高维节点和边属性的复杂异构图的无损、紧凑且端到端可学习的生成。 |
| [^353] | [Synthetic Tabular Data Generation: A Comparative Survey for Modern Techniques](https://arxiv.org/abs/2507.11590) | 本综述的核心贡献是提出了一种基于实际生成目标（如下游应用、隐私保证和数据效用）的新型分类法，用以系统比较合成表格数据生成的现代技术。 |
| [^354] | [Cross-modal RAG: Sub-dimensional Text-to-Image Retrieval-Augmented Generation](https://arxiv.org/abs/2505.21956) | 提出跨模态RAG框架，通过将查询和图像分解为子维度组件，并结合稀疏与稠密混合检索策略识别帕累托最优图像集合，实现子查询感知的检索增强文本到图像生成。 |
| [^355] | [Reformulating Neural Operators in $d+1$ Dimensions for Embedding Evolution](https://arxiv.org/abs/2505.11766) | 该论文通过引入辅助函数维度将神经算子重构为 d+1 维，利用在物理域与辅助域上联合作用的傅里叶算子建模嵌入演化，以基函数多样化的辅助演化模块替代计算昂贵的嵌入缩放设计。 |
| [^356] | [Generating time-consistent dynamics with discriminator-guided image diffusion models](https://arxiv.org/abs/2505.09089) | 提出了一种时间一致性判别器，能够在不扩展或微调预训练图像扩散模型的情况下，通过引导采样过程生成时间一致且逼真的时空动态，其性能与从头训练的视频扩散模型相当。 |
| [^357] | [Generalization Bounds and Stopping Rules for Learning with Adaptively Selected Data](https://arxiv.org/abs/2505.07367) | 本文利用覆盖数和Wasserstein模糊集为自适应选择训练数据的学习方法（如主动学习、半监督学习、老虎机和提升方法）证明了不依赖自适应数据分布假设的通用泛化界，并据此提出了任意时刻有效的停止规则以保证算法的样本外性能。 |
| [^358] | [Explainable Multilingual Sentiment Analysis for Sinhala, English and Code-Mixed Banking Reviews](https://arxiv.org/abs/2504.13545) | 本文提出了一个结合SHAP和LIME可解释性技术的多语言情感分析框架，能够对英语、僧伽罗语及僧伽罗语-英语混合语码的银行评论进行情感分类与可解释说明，有效应对低资源语言和混合语码场景下的分析挑战。 |
| [^359] | [Large Language Models for Drug Overdose Prediction from Longitudinal Medical Records](https://arxiv.org/abs/2504.11792) | 本研究评估了大语言模型（GPT-4o和MedGemma-27B）基于患者纵向保险理赔记录预测药物过量事件的有效性，结果表明微调后的GPT-4o在7天和30天预测任务中分别取得84.5和84.8的F1分数，优于传统机器学习基线方法。 |
| [^360] | [Rethinking Early Stopping: Refine, Then Calibrate](https://arxiv.org/abs/2501.19195) | 本文提出校准-精炼分解的新变分表述，从理论和实证上证明训练过程中校准误差与精炼误差不会同时最小化，因此基于验证损失的早停选择会导致次优折中，进而主张先精炼、再校准的训练策略。 |
| [^361] | [Claim Verification in the Age of Large Language Models: A Survey](https://arxiv.org/abs/2408.14317) | 本综述系统梳理了基于大语言模型的声明验证框架，详细分析了检索、提示与微调等验证流水线各组件的常用方法，并总结了相关的公开英文数据集资源。 |
| [^362] | [Mental Modelling of Reinforcement Learning Agents by Language Models](https://arxiv.org/abs/2406.18505) | 本研究首次实证探索了大型语言模型通过推理智能体交互历史来构建其心智模型的能力，并提出了相应评估指标，为利用LLM解释强化学习智能体行为、攻克可解释强化学习（XRL）的关键挑战开辟了新途径。 |
| [^363] | [LEMMA-RCA: A Large Multi-modal Multi-domain Dataset for Root Cause Analysis](https://arxiv.org/abs/2406.05375) | 本文提出了LEMMA-RCA，一个覆盖IT和OT系统多领域多模态的大规模根因分析数据集，旨在填补该领域缺乏开源基准的空白，并验证了其支持多种评估设置的有效性。 |
| [^364] | [Energy-based Epistemic Uncertainty for Graph Neural Networks](https://arxiv.org/abs/2406.04043) | 该论文提出GEBM——一种基于能量的后验方法，通过聚合图扩散产生的不同结构层级上的能量来量化图神经网络的认知不确定性，并提供证据性解释以显著提升预测鲁棒性，可适用于任意预训练GNN。 |
| [^365] | [Time Weaver: A Conditional Time Series Generation Model](https://arxiv.org/abs/2403.02682) | 引入了Time Weaver模型，利用异构元数据改善时间序列生成，并指出标准评估指标的朴素扩展是不够的。 |
| [^366] | [A Novel Supervised Deep Learning Solution to Detect Distributed Denial of Service (DDoS) attacks on Edge Systems using Convolutional Neural Networks (CNN)](https://arxiv.org/abs/2309.05646) | 本文提出一种基于卷积神经网络的轻量级监督深度学习方法，利用CIC-DDoS2019数据集的包流表示，实现适合边缘系统部署的低延迟DDoS攻击检测。 |
| [^367] | [Conformal Meta-learners for Predictive Inference of Individual Treatment Effects.](http://arxiv.org/abs/2308.14895) | 本文提出了一种新的一致性元学习器框架，通过在条件平均治疗效果元学习器上应用一致性预测程序，生成个体治疗效果的预测区间，同时证明了其有效性。 |
| [^368] | [Bengali Document Layout Analysis with Detectron2.](http://arxiv.org/abs/2308.13769) | 本研究使用Detectron2库中的先进模型，通过对孟加拉语文档进行布局分析，提高了模型的准确性。该研究讨论了速度和准确性的权衡，为未来的研究提出了方向。 |

# 详细

[^1]: 学习如何积累经验知识

    Learning to Learn Experiential Knowledge

    [https://arxiv.org/abs/2612.06319](https://arxiv.org/abs/2612.06319)

    提出NoteTaker方法，通过两阶段训练（监督微调+强化学习）让模型学会将先前的任务经验提炼为可复用的笔记本知识，从而显著提升模型在后续任务上的表现。

    

    语言模型在通过从经验中学习来提升一系列任务上的表现方面仍然存在局限。我们研究了经验知识积累问题：将先前的任务轨迹转化为可复用的自由文本形式知识，以提升后续任务的表现。尽管记忆机制和工作流是有效的，但仅靠它们并不足够：模型往往无法抽象出对复用至关重要的规则或流程，而是记录下无法泛化到未来任务的任务特定细节。因此，我们提出从后续任务的结果中学习记忆更新策略，并使用一个最小化的框架，让模型自由决定保留哪些内容。我们的方法 NoteTaker 训练一个笔记本模型，在完成每个任务后重写一个持久化的笔记本，训练分为两个阶段：先在教师生成的笔记本更新上进行监督微调（SFT），再在短任务流上进行强化学习（RL），其中每次更新仅从其能够影响的后续任务的奖励中获得信用分配。

    arXiv:2612.06319v1 Announce Type: new  Abstract: Language models remain limited at improving across a stream of tasks by learning from experience. We study experiential knowledge accumulation: converting earlier task trajectories into reusable knowledge in free-form text that improves performance on later tasks. Although memory harnesses and workflows are effective, they are insufficient alone: models often fail to abstract rules or procedures that are salient for reuse, and instead record task-specific details that do not generalize to future tasks. We therefore propose to learn the memory update policy from outcomes on later tasks, using a minimal harness that leaves the model free to decide what to retain. Our method, NoteTaker, trains a notebook model that rewrites a persistent notebook after each task, in two stages: SFT on teacher-generated notebook updates, followed by RL on short task streams, where each update receives credit only from the rewards of subsequent tasks it can in
    
[^2]: 用于一步文本到图像生成的球面编码器

    Sphere Encoders for One-Step Text-to-Image Generation

    [https://arxiv.org/abs/2612.06311](https://arxiv.org/abs/2612.06311)

    本文将球面编码器方法扩展到文本到图像生成任务，通过引入新的自压缩损失实现从头训练，使模型无需引导即可在单次前向传播中于 GenEval 上达到 0.82 的成绩，并支持零样本图像编辑。

    

    一步文本到图像生成器通常是从预训练的多步扩散模型蒸馏或微调而来，因为从头训练它们仍然具有挑战性。球面编码器是扩散模型的一种新兴替代方案，天然支持快速的单步生成。我们将球面方法扩展到文本到图像生成，同时利用标准冻结视觉编码器的潜空间。为实现强大的单次通过性能，我们引入了一种新的自压缩损失，它训练单步预测去匹配模型从同一起点出发的当前少步生成结果，从而使单次通过生成的图像质量能够媲美成本更高的多步流程。该模型从头训练，在无需引导的情况下，通过单次前向传播在 GenEval 上取得了 0.82 的成绩。该模型在密集视觉潜空间上运行，还可以通过删除、移动、重新缩放主体的 token 等方式对图像进行零样本编辑，并重新映射到（摘要在此处被截断）。

    arXiv:2612.06311v1 Announce Type: cross  Abstract: One-step text-to-image generators are typically distilled or fine-tuned from pretrained multi-step diffusion models, as training them from scratch remains challenging. Sphere encoders are an emerging alternative to diffusion that natively support fast, single-step generation. We extend the sphere approach to text-to-image generation while leveraging the latent space of a standard frozen visual encoder. To achieve strong single-pass performance, we introduce a new self-compression loss that trains the one-step prediction to match the model's current few-step generation from the same starting point, resulting in single-pass images that match the quality of a more expensive multi-step pipeline. Trained from scratch, our model achieves 0.82 on GenEval in a single forward pass without guidance. Operating on dense visual latents, the model also performs zero-shot edits on images by deleting, moving, rescaling a subject's tokens, remapping to
    
[^3]: 低纠缠张量网络储备池计算：由宽度提供的记忆

    Low-entanglement tensor-network reservoir computing with memory provided by width

    [https://arxiv.org/abs/2612.06309](https://arxiv.org/abs/2612.06309)

    该论文提出将小键维数的矩阵乘积密度算符模拟本身视为独立的张量网络储备池计算机（TNRC），并创新性地引入锥形截断方法恢复了其回声态性质，使记忆容量随系统宽度增长。

    

    我们将用小键维数 $\chi$ 的矩阵乘积密度算符对量子储备池的模拟本身视为一个独立的储备池，而不是将其作为原始量子储备池的近似，并称之为张量网络储备池计算机（TNRC）。该量子储备池是一条在一端接收输入的伊辛链。在采用标准的奇异值截断方法（即在每次两点门之后进行奇异值分解并截断）时，在所有测试中，$\chi \geq 2$ 的TNRC都表现出混沌特性，因此不会遗忘其初始条件；也就是说，它缺乏储备池所必需的回声态性质。我们引入了一种锥形截断方法，该方法对接近被舍弃的最大奇异值的保留奇异值进行阻尼衰减，并发现，在选取合适的锥形指数时，该方法能够为多达64个量子比特的链恢复回声态性质。在特征数量固定的情况下，TNRC的记忆容量随（系统宽度）增长

    arXiv:2612.06309v1 Announce Type: cross  Abstract: We treat the simulation of a quantum reservoir by matrix product density operators at small bond dimension $\chi$ as a reservoir in its own right, not as an approximation of the original quantum reservoir, and call it the tensor-network reservoir computer (TNRC). The quantum reservoir is an Ising chain that receives the input at one end. With the standard truncation of the singular values, which follows the singular value decomposition after each two-site gate, the TNRC with $\chi \geq 2$ is chaotic in all our tests and thus does not forget its initial condition; \textit{i.e.} it lacks the echo-state property that a reservoir requires. We introduce a tapered truncation, which damps the kept singular values that are close to the largest discarded one, and find that, with a suitable taper exponent, it restores the echo-state property for chains of up to 64 qubits. At a fixed number of features, the memory capacity of the TNRC grows with 
    
[^4]: 视觉-语言-动作模型中用于失败预测的内省特征

    Introspective Features for Failure Prediction in Vision-Language-Action Models

    [https://arxiv.org/abs/2612.06308](https://arxiv.org/abs/2612.06308)

    提出一组涵盖世界敏感性、注意力-归因一致性、内部协调性和时间一致性四类别的WAIT内省特征，通过学习模型内部信号的时序模式，实现对视觉-语言-动作模型失败的更早、更准确预测。

    

    现有的视觉-语言-动作模型（VLA）失败预测方法依赖于从策略的输入、输出和潜在表示中获取的信息。然而，内部信号（如注意力权重、价值向量和隐藏状态）之间关系的预测价值，以及这些信号在执行过程中的演化，仍未被充分探索。我们假设这些模式可以支持对VLA最终失败的早期且准确的预测。为了捕捉这些模式，我们引入了WAIT特征，这是一组围绕四个类别组织的假设驱动的内省特征：世界敏感性、注意力-归因一致性、内部协调性和时间一致性。随后，我们利用回合级结果标签在这些特征上学习时间模式。在三个策略族和两个基于LIBERO的任务设置上，我们的模型比现有方法更早、更准确地预测失败，并具有良好的泛化能力。

    arXiv:2612.06308v1 Announce Type: cross  Abstract: Existing approaches for failure prediction in vision-language-action models (VLAs) rely on information derived from policy inputs, outputs, and latent representations. However, the predictive value of relationships among internal signals, such as attention weights, value vectors, and hidden states, and their evolution during execution remains underexplored. We hypothesize that these patterns can support early and accurate prediction of a VLA's eventual failure. To capture these patterns, we introduce WAIT features, a set of hypothesis-driven introspective features organized around four categories: World Sensitivity, Attention-Attribution Agreement, Internal Coordination, and Temporal Consistency. We then learn temporal patterns over these features using episode-level outcome labels. Across three policy families and two LIBERO-based task settings, our models predict failures earlier and more accurately than existing methods and generali
    
[^5]: 多电路学习的可微分噪声模型及其基于Fisher信息的可辨识性

    Multi-circuit learning of a differentiable noise model and its identifiability from Fisher information

    [https://arxiv.org/abs/2612.06305](https://arxiv.org/abs/2612.06305)

    该论文提出从多个结构不同的电路计数中端到端学习通用设备级马尔可夫噪声模型的方法，并通过Fisher信息分析确定保证模型可辨识性所需的电路族设计，在谷歌量子虚拟机上验证其预测精度比单电路模型高出7至16倍。

    

    我们提出了一种方法，可以从许多结构不同的电路的计数结果中端到端地学习一个通用的、覆盖整个设备的马尔可夫噪声模型，因为单个电路的输出会使这样的模型欠定。每个通道（无论连接到量子比特还是耦合器）都是一个具有规定Kraus秩的完全正且保迹的映射，电路通过可微分的矩阵乘积密度算符进行模拟。在真实噪声已知的谷歌量子虚拟机上，用10量子比特的多个电路训练的模型在所有比较中，对保留测试集计数的预测能力都优于每个单电路模型，其与真实分布的平均总变差距离比后者小7至16倍。Fisher信息分析显示了可辨识性需要哪些电路族。利用基于此分析设计的电路族，数据可以确定除一个方向外的模型所有参数方向，仅存在不改变预测行为的冗余自由度。

    arXiv:2612.06305v1 Announce Type: cross  Abstract: We present a method for learning a generic, device-wide Markovian noise model end-to-end from the counts of many structurally different circuits at once, since the output of a single circuit leaves such a model underdetermined. Every channel, attached to a qubit or a coupler, is a completely positive and trace-preserving map of a prescribed Kraus rank, and the circuits are simulated by a differentiable matrix product density operator. On Google's Quantum Virtual Machine, whose true noise is known, the model trained on many circuits of 10 qubits predicts held-out counts better than every single-circuit model in every comparison, and its mean total-variation distance to the true distributions is 7--16 times smaller than theirs. The Fisher information shows which circuit families identifiability requires. With families designed from this analysis, the data determine every direction of the model but one, apart from redundancies that change
    
[^6]: 额外的欧拉步骤揭示了残差网络的什么：权重共享与权重独立阶段的特征动力学

    What Extra Euler Steps Reveal About Residual Networks: Feature Dynamics in Weight-Tied and Untied Stages

    [https://arxiv.org/abs/2612.06303](https://arxiv.org/abs/2612.06303)

    该研究在推理阶段将每个训练好的残差块以步长 1/R 重复应用 R 次来增加欧拉步数，发现残差网络的每个阶段是“逐块一个 ODE”的序列而非权重随深度平滑变化的单一 ODE——128 倍步长细化仅损失不到 1 个百分点的 ImageNet top-1 精度，而改变积分区间或插值相邻块权重会导致精度大幅下降。

    

    残差块计算 x + f(x)，这正是单步显式欧拉法的形式，但训练后的残差网络是否表现为常微分方程（ODE）的积分器仍存在争议。我们在推理阶段探测已训练的网络，无需重新训练：将每个块以步长 1/R 应用 R 次，这保持了积分区间不变，仅提高了积分分辨率。在 ConvNeXt、Swin 和 ResNet 上，128 倍的步长细化仅损失不到一个百分点的 ImageNet top-1 精度，而改变积分区间会使精度降至约 1%，对相邻块的权重进行插值则会损失 8 到 23 个百分点。因此，一个训练好的阶段是“每个块对应一个 ODE”的序列，而不是一个权重随深度平滑变化的单一 ODE。细化后的路径还揭示了一个阶段如何传输其特征：在 ConvNeXt-T 中，第 3 阶段的九个块所写入的方向近乎相互正交，且后续没有任何块将其撤销，因此特征路径在每个块边界处都会急剧转向。当这九个块……（摘要原文在此处截断）

    arXiv:2612.06303v1 Announce Type: new  Abstract: Residual blocks compute x + f(x), the form of one explicit Euler step, but whether trained residual networks behave as integrators of an ordinary differential equation (ODE) is still debated. We probe trained networks at inference without retraining: each block is applied R times with step 1/R, which keeps the integration horizon and only refines the resolution. On ConvNeXt, Swin and ResNet, 128-fold refinement costs less than one ImageNet top-1 point, whereas changing the horizon drops accuracy to about 1% and interpolating the weights of consecutive blocks costs 8 to 23 points. A trained stage is therefore a sequence of one ODE per block, not a single ODE with weights that vary smoothly in depth. The refined path also shows how a stage transports its features. In ConvNeXt-T, the nine blocks of stage 3 write nearly orthogonal directions that no later block undoes, so the path turns sharply at every block boundary. When the nine blocks s
    
[^7]: 扩散生成模型中的自我强化创造力

    Self-Reinforcing Creativity in Diffusion Generative Models

    [https://arxiv.org/abs/2612.06302](https://arxiv.org/abs/2612.06302)

    该论文提出一种无需任何外部监督的自强化微调方法，利用模型自身导出的感知距离函数奖励生成与原始输出差异较大的图像，并结合KL惩罚保持与预训练分布的接近，从而使扩散模型在保持图像质量的同时生成高度新颖且富有创造性的样本。

    

    创造力通常被理解为产生既新颖又有意义的内容。虽然现有的扩散模型能够合成看似超越训练数据泛化范围的图像，但其创造能力仍然有限。在本文中，我们提出了一种微调扩散模型的方法，使其能够生成超出其初始输出分布的高度创造性的图像样本。这是通过奖励模型生成与其原始输出在感知上相距较远的图像来实现的，所使用的距离函数由模型本身导出。同时，我们通过KL惩罚使其分布保持接近预训练分布。尽管没有使用任何外部监督或奖励函数，我们的模型在产生高度新颖样本的同时，保留了预训练模型的图像质量。我们进一步表明，现有的用于扩散模型后训练的强化学习方法可以微调此类模……

    arXiv:2612.06302v1 Announce Type: cross  Abstract: Creativity is commonly understood as the production of content that is both novel and meaningful. While existing diffusion models can synthesize images that appear to generalize beyond the training data, their creative capacity remains limited. In this paper, we present a method for fine-tuning a diffusion model to generate highly creative image samples that extend beyond its initial output distribution. This is achieved by rewarding the model for generating images that are perceptually distant from its original outputs, using a distance function derived from the model itself. At the same time, we keep its distribution close to the pre-trained one through a KL penalty. Despite using no external supervision or reward functions, our model preserves the pre-trained model's image quality while producing highly novel samples. We further show that existing reinforcement-learning methods for diffusion-model post-training can fine-tune such mo
    
[^8]: DDMD-V：将均匀离散扩散模型蒸馏为单步视频生成器

    DDMD-V: Distilling Uniform Discrete Diffusion Models into a One-Step Video Generator

    [https://arxiv.org/abs/2612.06298](https://arxiv.org/abs/2612.06298)

    DDMD-V是首个针对均匀离散扩散视频生成的单步蒸馏框架，通过在策略分布匹配与FSQ嵌入空间中的时空对抗正则化，将多步离散扩散视频生成压缩为单次前向传播，实现低延迟视频生成。

    

    离散扩散已成为视觉生成中一种具有竞争力的范式，然而高质量的生成仍依赖于反复的精炼步骤，这限制了其在低延迟交互式视频生成中的应用。将这一过程压缩为单次前向传播对视频而言尤为困难，因为数万个类别变量必须在没有后续校正的情况下共同建立连贯的空间结构和时间动态。在本工作中，我们提出了DDMD-V，据我们所知，这是首个针对均匀离散扩散视频生成的单步蒸馏框架。DDMD-V将在策略分布匹配扩展到均匀离散扩散设置中，沿教师的度量相关损坏路径使用学生诱导的中间状态。为了补充token级别的分布匹配，我们进一步在FSQ嵌入空间中引入了时空对抗正则化，以提供一种学习到的信号……

    arXiv:2612.06298v1 Announce Type: new  Abstract: Discrete diffusion has emerged as a competitive paradigm for visual generation, yet high-quality generation still relies on repeated refinement steps, limiting its use in low-latency interactive video generation. Compressing this process into a single forward pass is particularly challenging for video, where tens of thousands of categorical variables must jointly establish coherent spatial structure and temporal dynamics without subsequent correction. In this work, we present DDMD-V, to our knowledge the first one-step distillation framework for uniform discrete diffusion video generation. DDMD-V extends on-policy distribution matching to the uniform discrete diffusion setting, using student-induced intermediate states along the teacher's metric-dependent corruption path. To complement token-level distribution matching, we further introduce spatiotemporal adversarial regularization in the FSQ embedding space, providing a learned signal o
    
[^9]: SuGA：面向多任务机器人学习的精准梯度对齐

    SuGA: Surgical Gradient Alignment for Multi-Task Robot Learning

    [https://arxiv.org/abs/2612.06289](https://arxiv.org/abs/2612.06289)

    该论文发现多任务机器人后训练中的跨任务迁移效应会随去噪噪声水平和模态模块而变化甚至翻转符号，并提出SuGA框架，通过精准梯度对齐在零推理开销下消除任务冲突、实现多任务操作策略的正向迁移。

    

    机器人基础模型需要针对接触丰富的操作任务进行后训练，理想情况下是在单一多任务策略中完成，而非为每个任务训练专用模型。然而，简单地汇集任务数据往往会导致精细操作技能退化，并使正向迁移无法实现。通过分析后训练过程中跨任务梯度的相互作用，我们发现了两个特性。第一，迁移效应在动作去噪的不同噪声水平上会发生符号翻转：在高噪声下有助于粗略运动的任务，可能在低噪声下干扰精细控制。第二，迁移效应在视觉、语言和动作模块之间存在差异：在一个模块中相互协作的任务可能在另一个模块中发生冲突，而较大的模块会在整个模型梯度中掩盖这些局部冲突。基于这些发现，我们提出了SuGA（精准梯度对齐），一个具有零推理开销的在线后训练框架。在前向传递中，一个受约束的控制器联合调度任务概率和每任务的噪声分布……

    arXiv:2612.06289v1 Announce Type: cross  Abstract: Robotic foundation models require post-training for contact-rich manipulation, ideally in one multi-task policy instead of per-task specialists. Yet simply pooling task data often collapses precision skills and leaves positive transfer unrealized. Analyzing how cross-task gradients interact during post-training reveals two properties. First, transfer flips sign across action-denoising noise levels: tasks that aid coarse motion at high noise can interfere with fine control at low noise. Second, transfer differs across vision, language, and action modules: tasks cooperating in one module can clash in another, while larger modules mask these local clashes in the whole-model gradient. Guided by these findings, we present SuGA (Surgical Gradient Alignment), an online post-training framework with zero inference overhead. On the forward pass, a constrained controller jointly schedules task probabilities and per-task noise distributions withou
    
[^10]: 线性循环网络中奖励调制学习的动力系统理论

    A dynamical systems theory of reward-modulated learning in linear recurrent networks

    [https://arxiv.org/abs/2612.06281](https://arxiv.org/abs/2612.06281)

    该论文建立了线性循环网络中奖励调制学习的动力系统理论，证明循环引入的时间相关性决定了稀疏奖励下的奖励概率与平台期逃逸动力学。

    

    我们研究了在高维师生设定下，采用线性化REINFORCE规则训练的线性循环网络中，循环结构如何塑造稀疏奖励学习。我们证明学习由学生和教师的时间响应所支配，这些时间响应决定了它们轨迹的联合高斯统计特性。循环结构引入了时间相关性，使得获得奖励的概率成为一个高斯持续性（persistence）问题。我们通过传递算子的主特征值刻画了该概率随回合长度的指数衰减，并证明循环既可以提高也可以降低奖励的可用性，这取决于师生之间时间响应的对齐程度。这些轨迹统计特性的变化能够加速或延迟逃离稀疏奖励平台期，而在奖励受限的情形下，逃离平台期的时间随回合长度呈指数增长。我们的结果为奖励调制学习提供了一个定量的理论框架。

    arXiv:2612.06281v1 Announce Type: cross  Abstract: We study how recurrence shapes sparse-reward learning in linear recurrent networks trained with a linearised REINFORCE rule in a high-dimensional teacher-student setting. We show that learning is governed by the temporal responses of the student and teacher, which determine the joint Gaussian statistics of their trajectories. Recurrence introduces temporal correlations, making the probability of receiving a reward a Gaussian persistence problem. We characterise its exponential decay with episode length through the dominant eigenvalue of a transfer operator, and show that recurrence can either increase or decrease reward availability depending on the alignment of temporal responses between teacher and student. These changes in trajectory statistics can accelerate or delay escape from sparse-reward plateaus, while in a reward-limited regime plateau-escape times grow exponentially with episode length. Our results provide a quantitative th
    
[^11]: 并非每个Token都值得Softmax

    Not Every Token Deserves Softmax

    [https://arxiv.org/abs/2612.06276](https://arxiv.org/abs/2612.06276)

    提出Attention Routing Kernels（Ark）架构，通过可学习的路由器为每个Token动态分配指数核（保留在KV缓存）或线性核（压缩进固定大小的循环状态），使注意力机制能够根据输入内容自适应地平衡计算成本与记忆能力。

    

    Softmax注意力与线性注意力处于内存权衡的两个极端，因为它们使用不同的核来比较Token。前者使用指数核并缓存每个Token，内存随序列长度线性增长；后者使用线性核，可通过因式分解将历史信息压缩为固定大小的循环状态，但代价是回忆能力有限。在这两种情况下，核都是固定不变的，因此都无法根据输入自适应地调整计算或内存。我们提出了注意力路由核，这是一种为每个Token、在每一层以及每个KV组中分别选择核的架构。一个学习到的路由器将每个Token精确地分配到两种内存之一：需要指数核的Token保留在KV缓存中，其余的则折叠进固定大小的循环状态。每个查询会同时读取两种内存。路由划分决定了计算成本：训练阶段将线性时间的循环传递与保留键上的成对注意力相结合，而推理阶段……（摘要截断）

    arXiv:2612.06276v1 Announce Type: new  Abstract: Softmax and linear attention sit at opposite ends of a memory tradeoff because they compare tokens with different kernels. The former uses an exponential kernel and caches every token, growing memory linearly with length; the latter uses a linear kernel, which factorizes so that the past compresses into a fixed-size recurrent state, at the cost of limited recall. In both cases the kernel is fixed, so neither adapts computation or memory to the input. We introduce Attention Routing Kernels (Ark), an architecture that chooses the kernel separately for each token, in every layer and KV group. A learned router sends each token to exactly one of two memories: tokens that need the exponential kernel stay in a KV cache, and the rest are folded into a fixed-size recurrent state. Every query reads both memories. The routing split governs cost: training combines a linear-time recurrent pass with pairwise attention over retained keys, while inferen
    
[^12]: GlimpseBC：从全局视角演示中学习扫视式视觉策略

    GlimpseBC: Learning Saccadic Visual Policies from Global View Demonstrations

    [https://arxiv.org/abs/2612.06251](https://arxiv.org/abs/2612.06251)

    GlimpseBC提出了一种行为克隆算法，通过训练时的可微裁剪从全局视角轨迹中联合学习注视位置和动作，推理时仅依赖小区域观测即可达到与全帧策略相当的性能，并显著降低训练与推理的计算成本。

    

    视觉策略通常在每一步都处理整个相机画面，尽管只有小部分区域与控制相关。在本文中，我们研究了受硬性像素约束的行为克隆问题。我们提出了GlimpseBC，这是一种简单的学习算法，模型从离线的全局视角轨迹中联合学习“往哪里看”和“做什么”。我们的模型在训练期间使用可微裁剪从全帧轨迹中学习注视位置，而在推理期间使用硬裁剪，确保模型无法访问全帧观测。在RoboMimic和Push-T任务上，我们的模型与（具有相似架构的）全帧策略相比具有竞争力，同时降低了训练和推理的计算成本。此外，我们还使用LIBERO-Spatial基准研究了窄视野瞥视在哪些方面存在局限。代码可在https://github.com/ijay-narang/GlimpseBC获取。

    arXiv:2612.06251v1 Announce Type: cross  Abstract: Visual policies often process entire camera frames at every step, despite only small regions being relevant to control. In this paper, we study behavioral cloning subject to a hard pixel constraint. We introduce GlimpseBC, a simple learning algorithm in which a model jointly learns where to look and what to do from offline global view trajectories. Our model uses a differentiable crop to learn where to look from full-frame trajectories during training and a hard crop during inference, ensuring that it cannot access full-frame observations. On RoboMimic and Push-T, our models are competitive with full-frame policies (with comparable architecture) while reducing the computational cost in both training and inference. We additionally use the LIBERO-Spatial benchmark to study where narrow glimpses struggle. Code is available at https://github.com/ijay-narang/GlimpseBC.
    
[^13]: 姑且存疑：水印何时会削弱大语言模型的不确定性量化

    Take It with a Grain of Salt: When Watermarking Undermines Uncertainty Quantification for LLMs

    [https://arxiv.org/abs/2612.06243](https://arxiv.org/abs/2612.06243)

    本文揭示了为大语言模型添加水印会显著削弱不确定性量化方法的性能——在SynthID和GumbelSoft下，基于词元概率和自洽性的评分器平均AUROC分别下降0.05–0.09和0.10–0.15。

    

    不确定性量化（UQ）方法通过为每个大语言模型响应分配一个置信分数来检测幻觉，该分数可基于词元概率、采样响应之间的自洽性，或模型自身的自我评估。监管要求日益增多，需要对大语言模型生成的文本进行水印处理，而水印会改变模型选择词元的方式，从而改变不确定性量化方法所依赖的信号。我们在带水印的大语言模型上评估了不确定性量化方法，发现当置信分数基于带水印的词元概率计算，或基于共享同一水印密钥的多次重复生成计算时，其性能可能大幅下降——而这两种场景正是商业API用户可能面临的。在SynthID和GumbelSoft下，基于词元概率的评分器在模型与数据集上的平均AUROC下降0.05–0.09，自洽性评分器则下降0.10–0.15。（原文摘要在此处截断）

    arXiv:2612.06243v1 Announce Type: cross  Abstract: Uncertainty quantification (UQ) methods detect hallucinations by assigning each LLM response a confidence score based on its token probabilities, self-consistency among sampled responses, or the model's self-assessment. Regulation increasingly requires watermarking of LLM-generated text, which changes how the model selects tokens and thereby alters the signals that UQ methods rely on. We evaluate UQ on watermarked LLMs and find that its performance can drop considerably when confidence scores are computed from watermarked token probabilities or from repeated generations that share the same watermark key, two settings that users of commercial APIs may face. Under SynthID and GumbelSoft, mean AUROC over models and datasets decreases by 0.05--0.09 for token-probability-based scorers and by 0.10--0.15 for self-consistency scorers. To recover the performance of self-consistency scorers, the conventional approach when token probabilities are
    
[^14]: 区域机会空间与产业路径发展的多视图表示学习

    Multi-View Representation Learning for Regional Opportunity Spaces and Industrial Path Development

    [https://arxiv.org/abs/2612.06239](https://arxiv.org/abs/2612.06239)

    该论文提出了一个多视图表示学习框架，整合人口流动、生产和企业所有权等异构数据源，利用图扩散捕捉产业间的直接与间接联系，将不同时期的瑞典产业映射到统一潜在空间，从而为区域产业发展机会提供了可操作的度量方法。

    

    当本地条件有利于特定经济活动时，区域产业发展的机会便会产生。这些条件部分取决于一个地区现有的产业结构，以及各经济活动之间的经济关系。关于人口流动、生产和企业所有权等异构数据源，为这一潜在的产业结构提供了互补的证据。因此，我们开发了一个面向产业的多视图表示学习框架，将这些不同来源的数据整合到一个共享的潜在表示中。通过使用图扩散方法，该框架能够捕捉产业之间的直接和间接联系。将该框架应用于瑞典跨越三个十年、三个产业分类版本的产业数据，学习到的表示能够将不同分类时期的产业置于同一个潜在空间中。为了评估这种对“机会”的操作化定义，我们构建了一个机会密度度量……

    arXiv:2612.06239v1 Announce Type: new  Abstract: Regional opportunities for industrial development arise when local conditions favor particular economic activities. These conditions depend in part on a region's existing industry profile and on the economic relationships among its activities. Heterogeneous data sources on mobility, production, and firm ownership provide complementary evidence about this underlying industrial structure. We therefore develop a multi-view representation-learning framework for industries that integrates these different sources into a shared latent representation. By using graph diffusion, the framework captures both direct and indirect connections between industries. Applied to Swedish industries over three decades and three classification versions, the learned representation places industries from different classification periods within a common latent space. To evaluate this operationalization of opportunity, we construct an opportunity-density measure by
    
[^15]: CADRoom3D：单张图像、共享几何、结构化房间

    CADRoom3D: One Image, Shared Geometry, Structured Rooms

    [https://arxiv.org/abs/2612.06233](https://arxiv.org/abs/2612.06233)

    CADRoom3D 提出一种前馈式框架，通过共享全场景几何特征从单张图像中同时恢复 CAD 对象与房间结构，融合无 CAD 与 CAD 条件位姿假设，在 ScanNet 上将检索感知对齐精度与平面检测性能大幅提升至新的最先进水平，并具备零样本泛化能力。

    

    CADRoom3D 以前馈方式从单张图像中恢复 CAD 对象和房间结构，其结果是对图像中场景的一种紧凑三维表示。利用共享的全场景几何特征，CADRoom3D 执行物体归一化的位姿回归，并生成用于 CAD 检索的嵌入向量以及平面集合。轻量级预测头构建在一个作为图像级骨干网络的前馈几何 Transformer 之上。为了在利用检索到的形状信息的同时容忍不完美的匹配结果，我们以极小的额外代价将无 CAD 条件与 CAD 条件下的位姿假设相结合。在 ScanNet 数据集上，CADRoom3D 将检索感知对齐精度的最先进水平从 21.0% 提升至 35.4%，并将相机视锥平面 AP 从 50.5% 提升至 69.6%。我们的 CAD 对齐方法可实现零样本泛化，且我们的位姿回归头优于最先进的无 CAD 和 CAD 条件位姿估计器。CADRoom3D 速度很快，运行时间为 63 毫秒（不包括分割）。

    arXiv:2612.06233v1 Announce Type: cross  Abstract: CADRoom3D recovers CAD objects and room structure from a single image in a feed-forward manner. The result is a compact 3D representation of the scene in the image. Using shared scene-wide geometric features, CADRoom3D performs object-normalized pose regression and produces CAD retrieval embeddings and plane sets. Lightweight heads sit on top of a feed-forward geometry transformer that serves as the image-level backbone. To exploit retrieved shape information while accommodating imperfect matches, we combine CAD-free and CAD-conditioned pose hypotheses at little additional cost. On ScanNet, CADRoom3D improves the state of the art from 21.0% to 35.4% in retrieval-aware alignment accuracy and from 50.5% to 69.6% in camera-frustum plane AP. Our CAD alignment generalizes zero-shot, and our pose regression heads outperform state-of-the-art CAD-free and CAD-conditioned pose estimators. CADRoom3D is fast, running in 63 ms (excluding segmentat
    
[^16]: HeadStart：面向投机解码的验证器引导并行草稿生成

    HeadStart: Verifier-Guided Parallel Drafting for Speculative Decoding

    [https://arxiv.org/abs/2612.06227](https://arxiv.org/abs/2612.06227)

    HEADSTART 通过轻量级探针预测投机解码的验证结果并让冻结的草稿生成器预先准备条件化后续内容，从而将草稿生成与验证重叠并行执行，在不改变输出结果的前提下加速解码。

    

    诸如 DFlash 和 DSpark 等并行草稿生成器能够高效地生成 token 块，然而投机解码仍然将草稿生成与验证过程串行化：在当前块被验证完成之前，下一个块无法开始草拟。在本文中，我们提出了 HEADSTART，一个由验证器引导、将这两个操作重叠执行的框架。具体而言，一个轻量级探针利用验证器的中间表示来对可能的验证结果进行排序，同时联合预测第一个被拒绝的位置及其对应的纠正 token。随后，冻结的草稿生成器在单次打包前向过程中准备以验证结果为条件的后续内容，其中与最终验证器判定相匹配的后续内容将被复用。由于每个被复用的提案仍需经过标准的目标模型验证，HEADSTART 在所评估的贪婪解码设置下能够保持与串行解码完全一致的输出。在七个基准测试套件上进行、于单个 H200 上同设备执行的实验表明，HEADSTART（摘要在此处截断）

    arXiv:2612.06227v1 Announce Type: new  Abstract: Parallel drafters such as DFlash and DSpark generate token blocks efficiently, yet speculative decoding still serializes drafting and verification: the next block cannot be drafted until the current one is verified. In this paper, we introduce HEADSTART, a verifier-guided framework that overlaps these two operations. Specifically, a lightweight probe exploits intermediate verifier representations to rank likely verification outcomes, jointly predicting the first rejection position and its correction token. The frozen drafter then prepares outcome-conditioned continuations in a single packed pass, and the continuation that matches the final verifier verdict is reused. Since every reused proposal still undergoes standard target verification, HEADSTART preserves the output of sequential decoding under the evaluated greedy decoding settings. Experiments on seven benchmark suites with same-device execution on a single H200 show that HEADSTART
    
[^17]: GLANCE：面向脑-语言句子检索的神经与上下文嵌入全局-局部对齐方法

    GLANCE: Global-Local Alignment of Neural and Contextual Embeddings for Brain-Language Sentence Retrieval

    [https://arxiv.org/abs/2612.06225](https://arxiv.org/abs/2612.06225)

    提出GLANCE框架，通过全局-局部双路径将神经活动与上下文语言嵌入对齐，在无需词级时间监督的情况下实现了基于sEEG的句子检索。

    

    从神经活动中识别所听到的语言，需要能够将分布式、随时间变化的脑信号与语言表征进行对齐的模型。我们提出了GLANCE（神经与上下文嵌入的全局-局部对齐），这是一个用于从自然电影观看过程中记录的立体脑电图信号中进行句子检索的框架。GLANCE将循环时间编码和空间注意力与互补的全局和局部匹配路径相结合。全局路径将神经句子表征与候选句子嵌入对齐，而局部路径则将时间分辨的神经特征与上下文候选词嵌入进行比较，且无需词起始时间监督或固定的词-时间对齐。训练过程结合了多正样本对比目标函数（以处理重复转录文本）、对冻结文本特征的轻量级适配，以及完整与部分掩码神经视图的成对输入。我们评估……

    arXiv:2612.06225v1 Announce Type: new  Abstract: Identifying heard language from neural activity requires models that align distributed, time-varying brain signals with linguistic representations. We introduce GLANCE (Global-Local Alignment of Neural and Contextual Embeddings), a framework for sentence retrieval from stereo-electroencephalography (sEEG) recorded during naturalistic movie viewing. GLANCE combines recurrent temporal encoding and spatial attention with complementary global and local matching pathways. The global pathway aligns a neural sentence representation with candidate sentence embeddings, while the local pathway compares time-resolved neural features with contextual candidate-word embeddings, without requiring word-onset supervision or a fixed word-to-time alignment. Training combines a multi-positive contrastive objective that accounts for repeated transcripts, lightweight adaptation of frozen text features, and paired full and partially masked neural views. We eva
    
[^18]: 端到端LeVJEPA预训练的缩放定律：计算与数据高效的表征学习

    Scaling Laws for End-to-End LeVJEPA Pretraining: Compute- and Data-Efficient Representation Learning

    [https://arxiv.org/abs/2612.06223](https://arxiv.org/abs/2612.06223)

    首次系统研究了JEPA预训练的缩放定律，在5.5M至1.01B参数规模和约17万小时视频数据上推导出LeVJEPA的缩放规律，并证明测试损失与图像识别、视频理解、机器人操作等下游任务性能强相关。

    

    arXiv:2612.06223v1 公告类型： cross 摘要：联合嵌入预测架构（JEPA）是一种新的机器学习范式，它在表征空间而非输入空间中进行学习和预测，因此因其在视觉和机器人领域的应用前景而受到广泛关注。然而，迄今为止，尚无系统性研究探讨JEPA预训练如何随规模扩展。在本工作中，我们研究了一个视频JEPA模型——LeVJEPA，并推导了其在约170,000小时视频数据上预训练的、参数量从5.5M到1.01B的编码器的缩放定律。我们建立了一个训练至收敛的经验缩放定律，以及一套反映当前实践的实验协议——由于可用数据量有限，需要对数据混合进行多轮训练。我们表明，随着规模的变化，测试损失与涵盖图像识别、视频理解和机器人操作等多种下游任务的性能具有很强的相关性，表明测试损失的降低可以预测……（原文摘要在此处截断）

    arXiv:2612.06223v1 Announce Type: cross  Abstract: The Joint-Embedding Predictive Architecture (JEPA) is a new paradigm of machine learning that learns and predicts in representation space rather than input space, and has thus received wide interest due to its promise in vision and robotics. However, until now, there has been no systematic study of how JEPA pretraining scales. In this work, we study a video JEPA model, LeVJEPA, and derive its scaling laws for encoders of 5.5M--1.01B parameters pretrained on approximately 170,000 hours of video data. We establish an empirical scaling law for training to convergence, a protocol that reflects the current practice of training for more than one pass over data mixtures due to the limited amount of available data. We show that the test loss correlates strongly with downstream performance on tasks across image recognition, video understanding, and robotic manipulation as a function of scale, indicating that the reduction in test loss predicted
    
[^19]: 基于扩散模型的视角合成方法再审视

    Diffusion-Based View Synthesis Revisited

    [https://arxiv.org/abs/2612.06207](https://arxiv.org/abs/2612.06207)

    该论文提出一种新架构，通过保留冻结视频扩散主干已有能力、仅训练其所欠缺的精确相机控制，并将条件信号准确路由至目标帧，使单一模型能够同时完成稀疏视角与连续轨迹的新视角合成。

    

    arXiv:2612.06207v1 公告类型：交叉 摘要：预训练的视频扩散模型为新视角合成（NVS）提供了强大的先验，但现有的适配方法要么依赖显式的3D几何，要么采用会改变主干模型原生表示的侵入式条件化方式。在这项工作中，我们重新审视了视频扩散模型如何被适配用于新视角合成，并遵循一个原则：保留冻结主干已经擅长的能力，只训练它所欠缺的部分。通过对冻结视频模型的探查，我们发现它已经能够将内容从参考视角迁移到目标视角；它所欠缺的是精确的相机控制。我们进一步分析了现有条件化范式下的相机控制保真度，并引入了一种能够将条件信号准确路由至目标帧的架构。这一设计使单一模型能够同时处理稀疏视角和连续轨迹的新视角合成，弥合了这两种场景之间长期存在的鸿沟。将该架构与精心设计的训练和数据（……）相结合……

    arXiv:2612.06207v1 Announce Type: cross  Abstract: Pretrained video diffusion models offer strong priors for novel view synthesis (NVS), yet existing adaptations either depend on explicit 3D geometry or apply invasive conditioning that alters the backbone's native representations. In this work, we revisit how video diffusion models are adapted for NVS, guided by one principle: preserve what the frozen backbone already does well and train only what it lacks. Probing a frozen video model, we find that it can already transfer content from a reference view to a target view; what it lacks is precise camera control. We further analyze camera control fidelity across existing conditioning paradigms and introduce an architecture that accurately routes conditioning signals to their target frames. This design lets a single model handle both sparse-view and continuous-trajectory NVS, closing a longstanding divide between the two. Combining this architecture with carefully designed training and dat
    
[^20]: 完整补丁能告诉我们稀疏转码器的什么信息：从局部斜率到供体替换的原生读出响应

    What a Full Patch Can Tell Us About a Sparse Transcoder: Native readout responses from local slopes to donor replacement

    [https://arxiv.org/abs/2612.06206](https://arxiv.org/abs/2612.06206)

    该论文系统评估了稀疏转码器预测激活补丁效果的能力，发现其在小幅编辑和供体端点处优于泰勒一阶近似，但原生雅可比矩阵的四点评估（IG4）在所有测量的单元中误差更低，表明原生模型计算在预测补丁响应方面更为可靠。

    

    在Gemma-3-270M中，我们将接收提示词的一个MLP输入替换为其供体提示词的对应输入，并测量代词logit边际的变化。一个公开的稀疏转码器以0.101的相对均方根误差预测了这一变化。对于朝向同一供体的小幅编辑，其固定掩码导数与原生导数的读出相关性为0.449。我们在来自五个FP32检查点的29个信号合格的模型-层-读出单元中变化编辑大小，保持层、提示词和下游计算固定。在供体位移的5%处，原生一阶（泰勒）预测在每个单元中都具有更低的误差。在供体端点处，转码器在25个单元中优于泰勒预测，但泰勒预测在那里是一个较弱的比较基准（中位误差0.942，接近于预测无变化的误差）。沿编辑路径对原生雅可比矩阵的四次评估（IG4）在我们测量的所有23个单元中都比转码器具有更低的误差，而在FIT记录上拟合的岭回归映射……（摘要在此处截断）

    arXiv:2612.06206v1 Announce Type: cross  Abstract: In Gemma-3-270M we replaced one MLP input of a recipient prompt with that of its donor and measured the change in a pronoun logit margin. A public sparse transcoder predicted that change with relative RMS error 0.101. For small edits toward the same donor, its fixed-mask derivative had a readout correlation of 0.449 with the native derivative. We varied the edit size in 29 signal-qualified model-layer-readout cells from five FP32 checkpoints, keeping layer, prompts and downstream computation fixed. At 5% of the donor displacement the native first-order (Taylor) prediction had lower error in every cell. At the donor endpoint the transcoder beat Taylor in 25, but Taylor is a weak comparator there (median error 0.942, close to that of predicting no change). Four evaluations of the native Jacobian along the edit path (IG4) had lower error than the transcoder in all 23 cells where we measured them, and a ridge map fitted on FIT records did 
    
[^21]: 重标度缩放塑造ReLU网络学习的几何形态与动力学

    Rescaling shapes the geometry and dynamics of learning in ReLU networks

    [https://arxiv.org/abs/2612.06200](https://arxiv.org/abs/2612.06200)

    本文从函数、拓扑与动力学三个互补视角，刻画了ReLU网络中由重标度对称性产生的不同不变集（对应不同初始化）之间的关系与权衡，并证明平衡不变集 $\mathcal{H}(0)$ 是最具可辨识性的不变集，即参数空间在重标度作用下的范畴商。

    

    具有齐次激活函数的神经网络所固有的重标度对称性，会将参数空间划分为由观测等价配置组成的轨道。梯度流因此将每条轨迹限制在一个不变集 $\mathcal{H}(c)$ 之内，该集合是一个在初始化时即被固定、并由平衡向量 $c$ 索引的二次代数仿射集。已有研究揭示了梯度流动力学如何受到训练起始所在不变集的几何与拓扑性质的影响。在本文中，我们针对一类一般性的网络（有向无环图，DAG），从三个互补的视角——函数、拓扑与动力学——刻画了不同不变集（即不同初始化）之间的关系与权衡。在所有不变集中，平衡不变集 $\mathcal{H}(0)$ 被 singled out 为最具可辨识性的一个，并且是参数空间在重标度作用下的范畴商。

    arXiv:2612.06200v1 Announce Type: new  Abstract: The rescaling symmetry of neural networks with homogeneous activations partitions the parameter space into orbits of observationally equivalent configurations. Gradient flow then confines every trajectory to an invariant set $\mathcal{H}(c)$, a quadratic algebraic affine set fixed at initialization and indexed by the balance vector $c$. Prior work has revealed how gradient flow dynamics can be influenced by the geometry and topology of the invariant set where training starts. In this paper, we characterize, for a general class of networks (DAGs), the relationships and trade-offs between different invariant sets, and thus different initializations, from three complementary points of view: functional, topological, and dynamical. Among all invariant sets, the balanced $\mathcal{H}(0)$ is singled out as the most identifiable one and as the categorical quotient of the parameter space by the rescaling action.
    
[^22]: 超越势场的可微分三维量子输运

    Differentiable 3D Quantum Transport Beyond Potentials

    [https://arxiv.org/abs/2612.06186](https://arxiv.org/abs/2612.06186)

    该论文开发了一种可精确求导的三维有限体积NEGF量子输运求解器，能够针对有效质量场、几何结构、界面位置和引线参数等材料与几何设计变量计算梯度，其递归伴随方法比自动微分节省16倍内存。

    

    纳米尺度电子器件的设计变量主要是材料和几何参数：层厚度、合金组分以及横截面。因此，基于梯度的设计需要透射率相对于这些量的导数，而现有的可微分输运求解器只能针对一维、二维或原子尺度上的势场或紧束缚矩阵元进行求导。我们开发了一种三维有限体积NEGF（非平衡格林函数）求解器，其透射率作为离散模型，可以相对于有效质量场、单元宽度与界面位置、引线参数以及器件-引线耦合进行精确求导。对于质量在横截面上变化的引线，我们进行了精确求解，并通过在横向基底中对角化的Stein方程进行求导。递归伴随方法所需的内存比自动微分少16倍，且所有导数均与有限差分结果一致。在共振隧穿……（摘要在此处截断）

    arXiv:2612.06186v1 Announce Type: new  Abstract: The design variables of a nanoscale electron device are mostly material and geometric: layer thicknesses, alloy compositions and cross-sections. Gradient-based design therefore needs derivatives of the transmission with respect to these quantities, whereas existing differentiable transport solvers act on potentials or tight-binding matrix elements in one, two or atomistic dimensions. We develop a three-dimensional finite-volume NEGF solver whose transmission is differentiated exactly, as a discrete model, with respect to the effective-mass field, the cell widths and interface positions, the lead parameters and the device-lead coupling. Leads whose mass varies across the cross-section are solved exactly and differentiated through Stein equations that diagonalise in a transverse basis. The recursive adjoints need 16 times less memory than automatic differentiation, and all derivatives agree with finite differences. In a resonant-tunnelling
    
[^23]: DarijaEEG：摩洛哥达里贾语想象语音与发音语音的脑电语料库及可复现解码基准

    DarijaEEG: An EEG Corpus of Imagined and Articulated Speech in Moroccan Darija, with a Reproducible Decoding Benchmark

    [https://arxiv.org/abs/2612.06184](https://arxiv.org/abs/2612.06184)

    该论文发布了首个摩洛哥达里贾语想象语音与发音语音脑电语料库DarijaEEG，并提供了包含预定义跨会话划分、可检测性上限报告及多种模型参考结果的可复现解码基准。

    

    目标。想象语音脑机接口的评估几乎完全基于印欧语系语言，且语料库大多在单次实验中采集。我们发布了DarijaEEG，据我们所知，这是首个摩洛哥达里贾语想象语音与发音语音的脑电（EEG）语料库，并附带一个可复现的解码基准。方法。一名母语者在八个不同日期的实验中，对十五个护理相关词语分别进行想象和发音，每种条件下每个词语重复十五次：共采集1797个想象语音试次和1796个发音语音试次的64通道脑电数据，并同步录制音频，以XDF和BIDS格式发布。该基准预定义了留一会话（leave-one-session-out）和子块划分方式，以样本量所隐含的可检测性上限报告平衡准确率，并提供了十种表征方式和两个卷积网络的参考结果，涵盖嵌套式流程选择以及时间、频谱和电极层面的对照分析。主要结果。事件时间稳定在1（摘要在此处截断）

    arXiv:2612.06184v1 Announce Type: cross  Abstract: Objective. Imagined-speech brain-computer interfaces are evaluated almost entirely on Indo-European languages and on corpora recorded in a single session. We release DarijaEEG, to our knowledge the first EEG corpus of imagined and articulated speech in Moroccan Darija, together with a reproducible decoding benchmark. Approach. One native speaker produced fifteen care-giving words, imagined and articulated, fifteen times each per condition in each of eight sessions on separate days: 1797 imagined and 1796 articulated trials of 64-channel EEG with synchronised audio, released in XDF and BIDS. The benchmark predefines leave-one-session-out and sub-block partitions, balanced accuracy reported with the detectability bound implied by sample size, and reference results for ten representations and two convolutional networks, with nested pipeline selection and temporal, spectral and electrode controls. Main results. Event timing was stable to 1
    
[^24]: 来自标签比例的类条件覆盖：无需实例标签的PAC校准

    Class-Conditional Coverage from Label Proportions: PAC Calibration without Instance Labels

    [https://arxiv.org/abs/2612.06183](https://arxiv.org/abs/2612.06183)

    本文提出CP-LLP方法，通过对校准包的预测集包含频率与已知标签比例进行回归来估计类条件覆盖，在无需个体实例标签的LLP场景下实现具有有限样本PAC保证的同时多类别覆盖校准。

    

    从标签比例学习（LLP）使得在仅有描述组的组成信息的标签时训练分类器成为可能。然而，在没有个体标签的情况下，很难评估预测集包含真实类别的频率。我们提出CP-LLP，这是一种从校准包之间的组成差异估计类条件覆盖的方法。对于每个候选类别，我们观察每个包中分类器将该类别包含在预测集中的实例比例。将这些频率对已知的包比例进行回归，可以得到覆盖的估计值，由此我们为每个类别选择一个阈值。在标准的LLP假设和满秩比例矩阵下，所得的预测集在有限样本PAC保证下同时对所有类别达到目标覆盖率。校准的精度取决于由包组成确定的有效样本量，我们展示了

    arXiv:2612.06183v1 Announce Type: new  Abstract: Learning from label proportions makes it possible to train a classifier when the only labels available describe the composition of a group. Without individual labels, however, it is difficult to assess how often a prediction set contains the true class. We propose CP-LLP, a method that estimates class-conditional coverage from differences in composition across calibration bags. For each candidate class, we observe the fraction of instances in each bag for which the classifier includes that class in the prediction set. Regressing these frequencies on the known bag proportions gives an estimate of coverage from which we select a threshold for each class. Under the standard LLP assumptions and a full-rank proportion matrix, the resulting sets attain the target coverage simultaneously for all classes with a finite-sample PAC guarantee. The precision of calibration depends on an effective sample size determined by bag composition, and we show
    
[^25]: Wind2Damage：基于物理信息的双任务学习用于飓风登陆前风致建筑损伤预测

    Wind2Damage: Physics-Informed Dual-Task Learning for Pre-Landfall Prediction of Hurricane Wind-Induced Building Damage

    [https://arxiv.org/abs/2612.06178](https://arxiv.org/abs/2612.06178)

    Wind2Damage是一个轻量级物理信息双任务框架，通过共享风-损伤物理骨干网络结合绝对损伤估计（残差学习）和相对严重程度排序（成对优化）两个任务头，实现了飓风登陆前的建筑风致损伤预测，在飓风Ida评估中将偏差降低14.1%-27.7%。

    

    飓风风致损伤能够快速影响大范围区域，因此需要在飓风登陆前对损伤规模和空间优先级进行估计。基于物理的模型通常需要区域尺度上无法获得的详细建筑信息，而数据驱动模型可能从有限且异质的观测数据中学习到特定事件的特征模式。此外，空间优先级通常直接由绝对损伤估计得出，而没有对严重程度排序进行优化。我们开发了Wind2Damage，这是一个用于登陆前损伤预测的轻量级物理信息双任务框架。它集成了一个共享的风-损伤物理骨干网络以及两个任务特定的头：通过残差学习实现的绝对损伤估计头，以及通过成对优化实现的相对严重程度排序头。该框架基于三次历史飓风的数据开发，并在飓风Ida上进行评估，绝对损伤估计头相比基线模型将偏差降低了14.1%至27.7%。排序头提升了性能……

    arXiv:2612.06178v1 Announce Type: new  Abstract: Hurricane wind damage can affect large areas rapidly, requiring pre-landfall estimates of damage magnitude and spatial priorities. Physics-based models often require detailed building information unavailable at regional scale, while data-driven models may learn event-specific patterns from limited, heterogeneous observations. Moreover, spatial priorities are typically derived from absolute damage estimates without optimizing severity ranking. We develop Wind2Damage, a lightweight physics informed dual task framework for pre landfall damage prediction. It integrates a shared wind-damage physics backbone with two task specific heads: absolute damage estimation head through residual learning and relative severity ranking head through pairwise optimization. Developed using three historical hurricanes and evaluated on Hurricane Ida, the absolute head reduced deviance by 14.1 to 27.7% relative to baseline models. The ranking head improved perf
    
[^26]: 面向互补低光照目标检测的偏好引导帕累托增强

    Preference-guided Pareto enhancement for complementary low-light object detection

    [https://arxiv.org/abs/2612.06155](https://arxiv.org/abs/2612.06155)

    该论文提出一种检测器感知的多目标框架，将轻量级零参考增强网络表述为六目标问题，通过偏好引导的帕累托探索为同一低光照图像生成多种互补表示，从而提升低光照目标检测性能。

    

    低光照图像增强通常只生成单一增强图像，然而不同的增强权衡可能保留互补的目标信息。我们提出了一个检测器感知的多目标框架，将轻量级零参考的亮度与对比度增强（LE-CE）网络表述为一个六目标问题，并利用偏好引导的帕累托探索为同一低光照图像生成多种表示。与匹配的多曝光基线通过固定标量化组合各目标、仅改变目标曝光不同，我们的框架分别保留各个目标并改变其优先级排序，同时保持检测作为各表示之间的共同目标。我们还额外引入了一种验证引导的流程，用于选择紧凑的、针对特定数据集的帕累托表示子集。在ExDark、DarkFace和LLVIP数据集上的实验表明，帕累托表示族……

    arXiv:2612.06155v1 Announce Type: cross  Abstract: Low-light image enhancement usually produces single enhanced images, although different enhancement trade-offs may preserve complementary object information. We propose a detector-aware multiobjective framework that formulates a lightweight zero-reference light- and contrast-enhancement (LE-CE) network as a six-objective problem and uses preference-guided Pareto exploration to generate multiple representations of the same low-light image. Rather than combining the objectives through fixed scalarization and varying only the target exposure, as in the matched multi-exposure baseline, our framework retains the objectives separately and varies their prioritization while preserving detection as a common objective across representations. We additionally introduce a validation-guided procedure for selecting a compact, dataset-specific subset of the Pareto representations. Experiments on ExDark, DarkFace, and LLVIP show that the Pareto family 
    
[^27]: 重新审视Koopman算子方法中的机器学习

    Revisiting Machine Learning for Koopman Operator Methods

    [https://arxiv.org/abs/2612.06148](https://arxiv.org/abs/2612.06148)

    该论文揭示了Koopman算子学习方法中矩阵传播与状态重投影两种预测协议的本质区别，证明仅靠低预测误差不足以确立有用的有限维Koopman表示，并形式化地分离了状态映射回归与可观测空间封闭性在标准训练目标中的不同作用。

    

    Koopman算子方法通过可观测空间中的线性演化来描述非线性动力学，并且越来越多地从数据中学习。然而，仅凭较低的预测误差并不能确立一个有用的有限维Koopman表示。特别地，用Koopman矩阵传播可观测函数与将每个预测状态重投影回可观测空间定义了两种不同的预测器：后者迭代一个非线性状态更新映射，并不使用完整矩阵。因此，即使不存在近似不变的可观测空间，重投影预测也可能准确，而学习得到的矩阵的谱可能无法刻画实际使用的预测器。我们通过推导这两种协议如何产生分歧，并在标准训练目标中分离状态映射回归与可观测空间封闭性的作用，来形式化这一区别。我们将固定的多项式字典和径向基字典与学习得到的多层感知机……（原文摘要在此处被截断）

    arXiv:2612.06148v1 Announce Type: cross  Abstract: Koopman operator methods describe nonlinear dynamics through linear evolution in a space of observables, increasingly learned from data. Yet low prediction error alone does not establish a useful finite-dimensional Koopman representation. In particular, propagating observables with the Koopman matrix and reprojecting each predicted state back into observable space define different predictors: the latter iterates a nonlinear state-update map and does not use the full matrix. Accurate reprojected predictions can therefore arise without an approximately invariant observable space, while the spectrum of the learned matrix may not characterize the predictor actually used. We formalize this distinction by deriving how the two protocols diverge and separating the roles of state-map regression and observable-space closure in the standard training objective. We compare fixed polynomial and radial-basis dictionaries with learned multilayer-perce
    
[^28]: RAPID：如何（快速）进行域内模型蒸馏

    RAPID: How to distill models in-domain (fast)

    [https://arxiv.org/abs/2612.06138](https://arxiv.org/abs/2612.06138)

    该论文提出了一种结合渐进式分辨率缩放、token丢弃和多层特征蒸馏的简单快速小数据域内蒸馏方法，能以少5倍的计算量超越现有最先进的蒸馏模型。

    

    视觉基础模型提供了强大的通用特征，但其规模和计算需求使其在许多实际部署场景中难以实用。与此同时，典型的应用领域通常只需要基础模型能力的一小部分。这种不匹配使得域内蒸馏颇具吸引力：不是保留通用性，而是将基础模型压缩成面向目标领域的紧凑专用模型。然而，现有的蒸馏方法计算密集且依赖大型通用数据集，这使得数据和计算资源受限的从业者难以进行蒸馏。我们提出了一种在小数据上进行快速蒸馏的简单配方，它结合了渐进式分辨率缩放、token丢弃和多层特征蒸馏。我们的方法在ImageNet蒸馏任务上以少5倍的计算量超越了最先进的模型。我们展示了在7k张（原文截断）上从头开始对ViT-S进行域内蒸馏。

    arXiv:2612.06138v1 Announce Type: cross  Abstract: Vision foundation models provide strong general-purpose features, but their size and compute requirements make them impractical for many real-world deployments. At the same time, typical application domains often require only a fraction of the foundation model's capabilities. This mismatch makes in-domain distillation attractive: rather than preserving generality, a foundation model is compressed into a compact specialist for the target domain. Existing distillation methods, however, are compute-intensive and utilize large generic datasets, making distillation prohibitive for data- and compute-constrained practitioners. We present a simple recipe for fast distillation on small data that combines progressive resolution scaling, token dropping, and multi-layer feature distillation. Our approach outperforms state-of-the-art models on ImageNet distillation with 5x less compute. We show in-domain distillation of a ViT-S from scratch on 7k t
    
[^29]: 漂移监视器：仅在廉价智能体发生漂移时才调用更聪明的模型

    Drift Monitor: Calling a Smarter Model Only When a Cheaper Agent Drifts

    [https://arxiv.org/abs/2612.06122](https://arxiv.org/abs/2612.06122)

    提出Drift Monitor方法，通过微调3.35B开源模型从外部监控廉价智能体会话的漂移程度并给出0-100评分，仅在超过阈值时才调用更强的模型介入，将漂移检测AUROC从0.552提升至0.960，同时把对正常步骤的误报率从100%降至5.4%。

    

    更便宜的语言模型智能体虽然有能力，但更容易发生漂移：它们会偏离用户的请求，同时仍然产出看似合理的工作。让更聪明的模型审查每一步的成本比智能体本身还高，因此廉价智能体通常是在无人监督的状态下运行。我们微调了一个3.35B参数的开源模型tiny-aya-global，让它从外部读取智能体会话，并输出一个数字来表示工作偏离请求的程度。其数字概率可转换为0-100的分数；当分数超过阈值时，便调用更强的顾问模型。训练数据将16种漂移模式中的每一种与几乎相同、仅在用户授权内容上有所不同的“在轨”孪生样本配对，并以六个可见性级别呈现，此外还包含1,902个录制的真实会话，总计90,365行数据。在770个留出的真实会话上，AUROC从0.552提升至0.960，对正常步骤的误报率从100%降至5.4%。在相同提示下，两个前沿模型在相同召回率下产生的误报要多5-6倍。

    arXiv:2612.06122v1 Announce Type: cross  Abstract: Cheaper language-model agents are capable but drift more: they wander from what the user asked while still producing plausible work. Asking a smarter model to review every step costs more than the agent, so the cheap agent usually runs unwatched. We fine-tune a 3.35B open model, tiny-aya-global, to read an agent session from outside and emit one digit for how far the work has drifted from the request. Its digit probabilities give a 0-100 score; above a threshold, a stronger advisor model is called. Training data pairs each of 16 drift patterns with a near-identical on-course twin that differs only in what the user authorised, rendered at six levels of visibility, plus 1,902 recorded real sessions, 90,365 rows in all. On 770 held-out real sessions, AUROC rises from 0.552 to 0.960 and false alarms on clean steps fall from 100% to 5.4%. Given the same prompt, two frontier models raise 5-6 times more false alarms at equal recall. On a live
    
[^30]: 涌现符号还是推理捷径？

    Emergent Symbols or Reasoning Shortcuts?

    [https://arxiv.org/abs/2612.06114](https://arxiv.org/abs/2612.06114)

    该论文证明了在ABA/ABB模式续写任务中，大语言模型表面上“涌现”的符号可能只是利用词元身份这一推理捷径形成的错误解，且现有的角色交换测试、语义损失等干预手段都无法完全将其排除。

    

    大语言模型能否在推理过程中真正自主形成符号表示？最近的研究在一个简单任务上给出了肯定的答案：模型会将"cat dog cat sun moon"续写为"sun"，将"cat dog dog sun moon"续写为"moon"。在内部，一个记录ABA或ABB模式中每个词元是A还是B的变量被视为涌现符号。然而，尚不清楚网络是从模式中读取角色，还是从词元本身读取角色——后者是神经符号学习中一种已知的推理捷径。我们证明了当训练数据无法区分这两种方式时会出现这种情况，例如当"cat"和"sun"总是作为A出现，而"dog"和"moon"总是作为B出现时。即使是常见的交换所有词元角色的测试，也可能被错误解所欺骗。语义损失、固定的符号程序以及使用交换后的内部状态进行训练都无法完全消除这些错误解，但添加带有……的训练提示（摘要在此处被截断）

    arXiv:2612.06114v1 Announce Type: new  Abstract: Can large language models truly form symbolic representations on their own during reasoning? Recent research provides a positive answer on a simple task. A model continues "cat dog cat sun moon" with "sun" and "cat dog dog sun moon" with "moon". Internally, a variable recording whether each token is A or B in an ABA or ABB pattern is considered an emergent symbol. It is unclear whether the network reads the role from the pattern or from the token itself, the latter being a known reasoning shortcut in neuro-symbolic learning. We prove when the training data cannot distinguish between these two approaches, for example, when "cat" and "sun" always appear as A, and "dog" and "moon" always appear as B. Even the common test of swapping all token roles can be fooled by a false solution. Semantic loss, fixed symbolic programs, and training with swapped internal states cannot completely eliminate these solutions, but adding training prompts with 
    
[^31]: StyleWarp：面向风格化、速度可控机器人运动的相位对齐步态模型

    StyleWarp: Phase-Aligned Gait Models for Stylized, Velocity-Controllable Robot Locomotion

    [https://arxiv.org/abs/2612.06111](https://arxiv.org/abs/2612.06111)

    StyleWarp提出一种两阶段框架，通过学习相位扭曲将稀疏的步态周期与触地时序对齐并合成运动学参考，再结合强化学习策略，在保留艺术风格的同时实现对多种机器人形态的精细速度控制。

    

    机器人角色需要在精确的速度控制下呈现可信且风格化的运动。其风格通常由动画师定义，而动画师通常只能为每个角色制作少数几个步态周期，且这些步态周期在周期、相位和触地时序上往往各不相同。现有方法在这种稀疏数据场景下表现不佳：当动作片段未对齐时，动作混合的质量会下降；程序化步态生成器往往只针对特定形态定制；而对抗性模仿学习在未见过的速度指令下会出现风格退化。我们提出StyleWarp，这是一个两阶段框架，能够在保留艺术风格的同时，实现对多种机器人形态的精细速度控制。首先，一个编码器-解码器步态模型与学习到的相位扭曲（phase warp）联合训练，将稀疏的步态周期及其触地时序进行对齐，从而在连续的速度指令范围内合成运动学参考。其次，强化学习（RL）策略将……（摘要原文在此处截断）

    arXiv:2612.06111v1 Announce Type: cross  Abstract: Robotic characters require believable, stylized locomotion under precise velocity control. Their style is usually defined by animators, who can typically author only a few gait cycles per character, and these often differ in period, phase, and contact timing. Existing approaches struggle in this sparse setting: motion blending degrades when clips are misaligned, procedural gait generators are tailored to specific morphologies, and adversarial imitation learning suffers from style degradation under unseen velocity commands. We introduce StyleWarp, a two-stage framework that achieves fine-grained velocity control across diverse robot morphologies while preserving artistic style. First, an encoder-decoder gait model, trained jointly with a learned phase warp, aligns a sparse set of gait cycles and their contact timings to synthesize kinematic references across continuous velocity commands. Second, a reinforcement learning (RL) policy cond
    
[^32]: 用于低秩图像去噪的非凸奇异值收缩：全局线性收敛与Oracle误差界

    Nonconvex Singular-Value Shrinkage for Low-Rank Image Denoising: Global Linear Convergence and Oracle Error Bounds

    [https://arxiv.org/abs/2612.06100](https://arxiv.org/abs/2612.06100)

    本文首次证明了带折叠凹惩罚的自适应加权核范数最小化在惩罚最大凹度小于1时具有与维度无关的全局线性收敛速率，并收敛到唯一的全局最小值点。

    

    带自适应权重的奇异值收缩是许多低秩图像去噪方法的基础。现有对这些方法的分析仅建立了单调下降或收敛到稳定点的性质，但并未给出收敛速率。本文分析了带折叠凹惩罚项的自适应加权核范数最小化（AWNNM）。其主化-最小化（MM）迭代以闭式形式对观测矩阵 $\boldsymbol{Y}\in\mathbb{R}^{m\times n}$ 的奇异值进行重新加权和阈值化处理。分析的关键在于惩罚项的最大凹度 $L_p$，即惩罚函数导数的Lipschitz常数。我们证明，当 $L_p<1$ 时，迭代映射是Frobenius范数意义下的压缩映射，其压缩模为与维度无关的 $L_p$，因此AWNNM从任意初始化出发都线性收敛到一个唯一的不动点。尽管惩罚项是非凸的，目标函数却是 $(1-L_p)$-强凸的。因此该不动点是其唯一的全局最小值点。

    arXiv:2612.06100v1 Announce Type: new  Abstract: Singular value shrinkage with adaptive weights underlies many low-rank image denoising methods. Existing analyses of these methods establish monotone descent or convergence to stationary points, but no convergence rate. In this paper, we analyze adaptive weighted nuclear norm minimization (AWNNM) with folded-concave penalties. Its majorization--minimization (MM) iteration reweights and thresholds the singular values of the observation matrix $\boldsymbol{Y}\in\mathbb{R}^{m\times n}$ in closed form. The analysis hinges on the maximum concavity $L_p$ of the penalty, i.e., the Lipschitz constant of the penalty derivative. We prove that, for $L_p<1$, the iteration map is a Frobenius-norm contraction with dimension-free modulus $L_p$, so AWNNM converges linearly to a unique fixed point from any initialization. Although the penalty is nonconvex, the objective is $(1-L_p)$-strongly convex. The fixed point is thus its unique global minimizer, an
    
[^33]: 注册库修订历史能否改进临床试验进展的时点预测？

    Can Registry Revision Histories Improve Point-in-Time Forecasts of Clinical Trial Progression?

    [https://arxiv.org/abs/2612.06081](https://arxiv.org/abs/2612.06081)

    本研究证明，将临床试验注册库的修订历史作为额外特征纳入模型，能显著提升对试验完成或提前终止的时点预测准确度，使高风险试验中提前终止报告的捕获率从12.8%提高到14.0%。

    

    临床试验注册库的静态快照无法反映一条记录是如何逐步演变到当前状态的。为了检验修订历史能否改进结果预测，研究者从每个季度末发布的注册库版本中重建了280万个时点ClinicalTrials.gov试验-季度数据，并在留出的试验上预测未来6、12、24或36个月内即将公布的试验完成或提前终止（中止或撤回）公开报告。在12个月评估中（1,460,557个留出的试验-季度，2018-2024年），在当前注册库字段和方案文本的基线之上加入结构化修订历史，使三分类Brier损失降低了1.06%（配对95%置信区间为0.98%至1.15%）。在每个季度末被标记的5%的试验-季度中，12个月内随后出现提前终止报告的比例从12.8%上升到14.0%（差异的95%置信区间为0.9至1.4个百分点）。在所有预测期共享的测试年份（2018-2022年），[摘要在此处被截断]

    arXiv:2612.06081v1 Announce Type: new  Abstract: Static snapshots of clinical trial registries omit how a record evolved to its current state. To test whether that revision history improves outcome forecasting, we rebuilt 2.80 million point-in-time ClinicalTrials.gov trial-quarters from the registry versions posted by each quarter end, and predicted upcoming public reports of trial completion or early stopping (termination or withdrawal) within 6, 12, 24, or 36 months on held-out trials. In the 12-month evaluation (1,460,557 held-out trial-quarters, 2018-2024), adding structured revision history to a baseline of current registry fields and protocol text reduced three-class Brier loss by 1.06% (paired 95% CI 0.98% to 1.15%). Among the 5% of trial-quarters flagged at each quarter end, the proportion followed by an early-stopping report within 12 months rose from 12.8% to 14.0% (95% CI for the difference, 0.9 to 1.4 percentage points). On the test years shared by all horizons (2018-2022),
    
[^34]: HealthOpsBench：门诊神经科的行政工作

    HealthOpsBench: Administrative Work in Outpatient Neurology

    [https://arxiv.org/abs/2612.06078](https://arxiv.org/abs/2612.06078)

    本文推出HealthOpsBench基准，基于真实门诊神经科记录构建了40项行政任务（事先授权、理赔决定、转诊接收），评估显示即使是最好的前沿模型Gemini 4 Neon的综合完成率也仅为46.7%，表明智能体在医疗行政工作中仍有很大提升空间。

    

    医疗保健领域的智能体基准测试主要集中于临床工作，然而让医疗机构能够为患者诊治和收费的很大一部分工作是行政事务。我们推出了HealthOpsBench，这是来自美国门诊神经科的40项行政任务，基于真实医疗机构的去标识化记录构建：包括6项通过传真的事先授权、13项通过支付方门户的事先授权、12项理赔决定和9项转诊接收。要完成一项任务，智能体必须在就诊记录、行政记录、扫描文件和账单历史中查找并核对证据，然后交付后续环节所需的输出，例如可供提交的支付方表格，或提交或暂缓理赔的合理决定。智能体通过文件系统、FHIR兼容服务器，以及通过计算机操作来使用的模拟电子健康记录（EHR）和支付方门户来完成任务。六个前沿模型在每个任务上各进行了三次尝试。Gemini 4 Neon获得了最高的综合完成率（46.7%），其次是Claude Opus 5.5（42.1%）。

    arXiv:2612.06078v1 Announce Type: new  Abstract: Agent benchmarks in healthcare have focused largely on clinical work, yet much of what lets a practice treat and bill its patients is administrative. We introduce HealthOpsBench, 40 administrative tasks from US outpatient neurology built from de-identified records of real practices: 6 prior authorizations by fax, 13 by payer portal, 12 claim decisions and 9 referral intakes. To finish a task, an agent must find and reconcile evidence across visit notes, administrative notes, scanned documents and billing history, then deliver the output the next person needs, such as a payer form ready for submission or a justified decision to file or hold a claim. Agents work through a file system, a FHIR-compatible server, and a simulated EHR and payer portal that they operate by computer use. Six frontier models each made three attempts on every task. Gemini 4 Neon had the highest combined completion rate (46.7%), followed by Claude Opus 5.5 (42.1%), 
    
[^35]: MMD-DRO 弥合分布鲁棒性与污染鲁棒性

    MMD-DRO Bridges Distributional and Contamination Robustness

    [https://arxiv.org/abs/2612.06064](https://arxiv.org/abs/2612.06064)

    该论文证明只需用一个显式的、依赖于具体设置的常数放大半径，单一的 MMD-DRO 公式即可同时应对多种数据污染模型与分布偏移，并给出了理论最优的超额风险界。

    

    分布鲁棒优化（DRO）能够缓解训练与测试之间的分布偏移，但其对被污染的训练数据可能高度敏感。现有缓解该问题的方法需要针对特定的污染模型与分布偏移的组合来定制 DRO，且往往对半径选择缺乏指导。我们重新审视了最大均值差异（MMD）DRO，并证明只要将半径通过一个显式的、依赖于具体设置的常数进行放大，单一公式即可同时在广泛的污染模型和分布偏移下提供鲁棒性。我们的主要结果是一个超额风险上界，涵盖了 Huber 污染和对抗性污染，以及基于差异的偏移、协变量偏移和密度带偏移。我们还通过极小极大下界证明，在最坏情况下对样本量、污染水平和 MMD 偏移幅度的依赖关系通常无法进一步改进。

    arXiv:2612.06064v1 Announce Type: cross  Abstract: Distributionally Robust Optimisation (DRO) mitigates train-test distribution shift, but can be highly sensitive to corrupted training data. Existing approaches to mitigate this issue require tailoring DRO to a particular pair of contamination model and distribution shift, and often offer little guidance on radius selection. We revisit Maximum Mean Discrepancy (MMD) DRO and show that a single formulation suffices to provide simultaneous robustness across a wide range of contamination models and distribution shifts, provided its radius is inflated by an explicit setting-dependent constant. Our main result is an excess-risk bound covering Huber and adversarial contamination together with discrepancy-based, covariate and density-band shifts. We further show via a minimax lower bound that the worst-case dependence on sample size, contamination level and MMD shift magnitude cannot be improved in general.
    
[^36]: 基于分布鲁棒优化的分布偏移下扩散模型适应

    Diffusion Adaptation Under Distribution Shifts via Distributionally Robust Optimization

    [https://arxiv.org/abs/2612.06059](https://arxiv.org/abs/2612.06059)

    该论文提出了群体分布鲁棒生成优化（GDRGO），通过精确重构将其分解为轻量级的群体权重优化和单次微调运行，使扩散模型在群体比例分布偏移下最大化最坏情况期望奖励，避免了交替进行模型评估与更新的开销。

    

    微调预训练扩散模型以优化下游效用在其实际部署中至关重要。现有的微调方法通常在训练分布下优化平均性能，但在测试时的分布偏移下可能较为脆弱。我们研究了群体比例的偏移，例如文本提示类别或蛋白质骨架类别的相对频率变化。为应对这些偏移，我们提出了群体分布鲁棒生成优化，它在规定的群体混合不确定性集合上最大化最坏情况下的期望奖励。与先前在群体权重估计和模型更新之间交替进行的方法不同，我们推导出一个精确的重构形式，将GDRGO分解为轻量级的群体权重优化，随后进行一次使用特定奖励的单次微调运行。这种分解使得无需通过重复的模型评估来更新对抗性群体权重。

    arXiv:2612.06059v1 Announce Type: cross  Abstract: Fine-tuning pretrained diffusion models to optimize downstream utilities is central to their real-world deployment. Existing fine-tuning methods typically optimize average performance under the training distribution but can be vulnerable to test-time distribution shifts. We study shifts in group proportions, such as changes in the relative frequencies of text-prompt categories or protein-backbone classes. To address these shifts, we propose Group Distributionally Robust Generative Optimization (GDRGO), which maximizes worst-case expected reward over a prescribed uncertainty set of group mixtures. Unlike prior approaches that alternate between group-weight estimation and model update, we derive an exact reformulation that decomposes GDRGO into a lightweight group-weight optimization followed by a single fine-tuning run with a specific reward. This decomposition allows to bypass repeated model evaluation to update adversarial group weigh
    
[^37]: 结构偏移下图域自适应的统一成对分布匹配框架

    A unified pairwise distribution matching framework for graph domain adaptation under structure shift

    [https://arxiv.org/abs/2612.06033](https://arxiv.org/abs/2612.06033)

    提出了一个统一的成对分布匹配框架来缓解图域自适应中的条件结构偏移问题，该框架将现有方法统一为矩匹配形式，并提出了一种基于相连节点对上校准概率预测器的全新似然方法。

    

    当用于训练的源图分布与用于测试的目标图分布不一致时，图域自适应（GDA）已成为图机器学习中的一个重要问题。尽管以往关于GDA的许多工作都聚焦于跨源域和目标域对齐节点表示，但最近的研究表明，在存在图结构偏移（即节点间的底层连接模式跨域发生变化）的情况下，这类方法可能是次优的。在这项工作中，我们开发了一个统一的成对分布匹配框架，用于缓解条件结构偏移——图结构偏移的一种特定形式，即给定节点标签的条件边分布在不同域之间存在差异。该框架将现有的GDA方法统合为矩匹配的实例，并启发了一种新的基于似然的方法，该方法在相连的目标节点对上使用校准的概率预测器。

    arXiv:2612.06033v1 Announce Type: cross  Abstract: Graph domain adaptation (GDA) has emerged as an important problem in graph machine learning when the distribution of the source graph used for training differs from that of the target graph used for testing. While much of the prior work on GDA has focused on aligning node representations across source and target domains, recent studies show that such approaches can be suboptimal in the presence of graph structure shift, where the underlying connection patterns between nodes change across domains. In this work, we develop a unified pairwise distribution matching framework for mitigating conditional structure shift, a specific form of graph structure shift in which the conditional edge distribution given node labels varies across domains. The framework recovers existing GDA methods as instances of moment matching and motivates a new likelihood-based method that uses calibrated probabilistic predictors on connected target node pairs. Theo
    
[^38]: 基于流的切片采样

    Flow-based Slice Sampling

    [https://arxiv.org/abs/2612.06030](https://arxiv.org/abs/2612.06030)

    该论文提出基于流的切片采样（FB-SS），利用条件流匹配学习切片分布族并从中采样，训练后每次转移仅需一次似然评估，并通过马尔可夫链扰动理论界定了近似偏差对不变测度的影响。

    

    我们考虑切片采样方法，用于从仅在归一化常数意义上已知的概率分布中进行近似采样，这种情形例如出现在贝叶斯推断中。在切片采样中，我们需要（同样近似地）从参考分布或先验分布在密度或似然的超水平集上的限制中抽样，这是该方法的一个计算瓶颈。我们提出并分析了基于流的切片采样（FB-SS），其中使用条件流匹配——生成学习中一种很有前景的方法——来学习切片分布族并从中抽样。一旦训练完成，所得的采样器每次转移仅需一次似然函数评估，这与许多混合切片采样算法形成了鲜明对比。我们利用马尔可夫链的扰动结果，研究并用界限刻画了切片分布的流匹配近似所引入的偏差对FB-SS不变测度的影响。

    arXiv:2612.06030v1 Announce Type: cross  Abstract: We consider slice sampling for approximate sampling from probability distributions that are known only up to a normalizing constant, as they occur, for instance, in Bayesian inference. In slice sampling we need to draw (again approximately) from restrictions of a reference or prior distribution to superlevel sets of the density or likelihood. This is a computational bottleneck of the method. We propose and analyze flow-based slice sampling (FB-SS) where conditional flow matching, a promising method in generative learning, is used to learn and sample from the family of slice distributions. Once trained, the resulting sampler requires only a single likelihood evaluation per transition - in sharp contrast to many hybrid slice sampling algorithms. We study and bound the effect of the bias introduced by the flow matching approximation of the slice distributions on the invariant measure of FB-SS using a perturbation result for Markov chains.
    
[^39]: 循环神经网络学习动力学控制目标的帕累托前沿

    A Pareto Front of Control Targets for the Learning Dynamics of Recurrent Neural Networks

    [https://arxiv.org/abs/2612.06026](https://arxiv.org/abs/2612.06026)

    该论文提出了一个理论框架，将循环神经网络学习动力学的控制目标选择转化为多目标优化问题，并给出在时间可达性与时间尺度谱稳定性之间显式权衡的帕累托前沿，量化了提升时间可达性所需牺牲的稳定性。

    

    控制循环神经网络的学习动力学，需要知道应针对哪些动力学机制，以及在学习任务的同时如何保持这些机制。我们开发了一个理论框架，将此类目标的选择转化为一个具有显式帕累托前沿的多目标优化问题。该前沿在时间可达性（即在给定样本预算下能学习到多远的过去依赖关系）与所建模时间尺度谱的稳定性之间进行权衡，同时要求对可用控制具有足够的响应性。该构建基于可达性—敏感性权衡：在所述的训练后期假设下，拓宽有效时间尺度谱可以延长时间可达性，但会削弱控制的响应性并增加所建模谱的敏感性。该前沿量化了为获得期望的时间可达性提升，必须牺牲多少稳定性。对可达性和稳定性的要求（摘要在此处截断）

    arXiv:2612.06026v1 Announce Type: cross  Abstract: Controlling the learning dynamics of recurrent neural networks requires knowing which dynamical regimes to target and how to preserve them while the task is learned. We develop a theoretical framework that turns the selection of such targets into a multi-objective optimization problem with an explicit Pareto front. The front balances temporal reach---how far into the past dependencies can be learned with a given sample budget---against the stability of the modeled time-scale spectrum, while requiring sufficient responsiveness to the available controls. The construction rests on a reach--sensitivity trade-off: under stated late-training assumptions, broadening the spectrum of effective time scales extends temporal reach but weakens control responsiveness and increases the sensitivity of the modeled spectrum. The front quantifies how much stability must be surrendered for a desired increase in temporal reach. Requirements on reach and st
    
[^40]: 面向策略学习的拉普拉斯流

    Laplacian Flows for Policy Learning

    [https://arxiv.org/abs/2612.06006](https://arxiv.org/abs/2612.06006)

    本文提出策略拉普拉斯迹（PLT），通过将历史策略建模为Wasserstein空间中的局部低维流形，并利用历史策略间的几何关系（图狄利克雷能量）对策略更新施加拉普拉斯型正则化，从而在提升当前任务性能的同时防止遗忘先前习得的行为。

    

    现代人工智能系统通过局部策略更新来提升任务性能，然而在当前训练目标上获得的收益可能以牺牲先前习得的行为为代价，而仅靠保守的单步更新并不足以消除这种风险。为了参照积累的经验来指导适应过程，我们借鉴几何测度论，将历史策略建模为来自Wasserstein空间中由经验诱导的、局部低维流形上的样本。我们提出了策略拉普拉斯迹（PLT），这是一种不断演化的轨迹映射，利用相关历史策略之间的几何关系来正则化后续更新。与仅在相继迭代之间施加Wasserstein约束不同，PLT将每个候选更新与多个历史策略相关联。由历史诱导的图狄利克雷能量将这些几何关系转化为对任务驱动更新的拉普拉斯型修正，为轨迹层面的几何结构……（摘要此处被截断）

    arXiv:2612.06006v1 Announce Type: new  Abstract: Modern AI systems improve task performance through local policy updates, yet gains on the current training objective can come at the expense of previously acquired behaviours, a risk that conservative single-step updates alone do not eliminate. To guide adaptation with a reference to accumulated experience, we draw on geometric measure theory and model historical policies as samples from an experience-induced, locally low-dimensional manifold in Wasserstein space. We introduce Policy Laplacian Trace (PLT), an evolving trajectory map that uses geometric relations among relevant historical policies to regularise subsequent updates. Unlike Wasserstein constraints imposed only between successive iterates, PLT relates each candidate update to multiple historical policies. A history-induced graph Dirichlet energy translates these geometric relations into a Laplacian-type correction to the task-driven update, bringing trajectory-level geometric
    
[^41]: RLVR让智能体赢得更多，但不一定使推理更可靠

    RLVR Makes Agents Win More, but Not Necessarily Reason More Reliably

    [https://arxiv.org/abs/2612.06002](https://arxiv.org/abs/2612.06002)

    RLVR虽然能显著提升智能体的任务成功率，但任务性能的提升并不等同于推理轨迹可靠性的提升，后者需要从观察接地性、推理-动作连贯性和时间一致性三个维度单独评估。

    

    基于可验证奖励的强化学习（RLVR）能够显著提升语言智能体和视觉语言智能体的任务性能。然而，结果层面的提升并不能反映智能体可见推理的质量。在交互式环境中，随着观察和动作结果的不断累积，这一担忧贯穿多个回合，因此评估智能体能否可靠地维护对当前交互过程的持续记录变得尤为重要，尤其是当其推理轨迹被用于人类理解或审计监督时。为满足这一需求，我们系统地评估了RLVR全过程中交互式智能体的推理轨迹，将推理轨迹可靠性作为一个多维目标，并通过三个评价准则加以操作化：与当前观察的接地性、推理与所选动作之间的连贯性，以及与交互历史的时间一致性。实证结果表明，任务性能与轨迹可靠性可能会同步提升……（原文在此处截断）

    arXiv:2612.06002v1 Announce Type: new  Abstract: Reinforcement learning from verifiable rewards (RLVR) can substantially improve the task performance of language and vision-language agents. Yet outcome gains do not reveal the quality of an agent's visible reasoning. In interactive settings, this concern extends across turns as observations and action outcomes accumulate, making it important to assess how reliably an agent maintains a running account of the ongoing interaction, especially when its traces are used for human understanding or auditor oversight. To address this need, we systematically evaluate reasoning traces from interactive agents throughout RLVR, with reasoning trace reliability as a multidimensional target operationalized by three rubrics: grounding in the current observation, coherence between reasoning and the selected action, and temporal consistency with interaction history. Empirical results show that task performance and trace reliability may improve together acr
    
[^42]: 基于课程学习的智能体用于近似量子态制备

    Curriculum Learning-Based Agent for Approximate Quantum State Preparation

    [https://arxiv.org/abs/2612.05973](https://arxiv.org/abs/2612.05973)

    该论文提出了一种结合课程学习与强化学习（基于PPO和演员-评论家架构）的量子架构搜索框架，用于解决近似量子态制备问题，能在最小化门数量的同时将逼近误差控制在 $10^{-2}$ 以内。

    

    在这项工作中，提出了一个用于近似量子态制备（QSP）的量子架构搜索框架。QSP是一项具有挑战性的任务，因为搜索空间随着量子比特数量的增加呈指数级增长，使得寻找最优电路并非易事。为了解决这一问题，研究者通过基于近端策略优化（PPO）和演员-评论家（actor-critic）架构的智能体，采用了课程学习和强化学习方法。该智能体的目标是在最小化所用门数量的同时，识别出与目标态误差在 $10^{-2}$ 以内的近似态。在每一步中，智能体向电路添加一个新的量子门，并重新计算近似态与目标态之间的保真度。研究者在预定义的量子态（具体为W态和Dicke₂态）以及随机生成的量子态上开展了多项实验。

    arXiv:2612.05973v1 Announce Type: cross  Abstract: In this work, a quantum architecture search framework for approximate quantum state preparation (QSP) is proposed. QSP is a challenging task, since the search space grows exponentially with the number of qubits, making the identification of the optimal circuit non-trivial. To address this problem, curriculum learning and reinforcement learning are employed through an agent based on proximal policy optimization and an actor-critic architecture. The objective of the agent is to identify an approximation of $10^{-2}$ of the target state while simultaneously minimizing the number of gates used. At each step, the agent appends a new gate to the circuit and recomputes the fidelity between the approximated state and the target state. Various experiments were conducted on predefined quantum states, specifically W and Dicke$_2$ states, and on randomly generated states.
    
[^43]: 关于结构化平稳信源神经压缩最优性的研究

    On the Optimality of Neural Compression for Structured Stationary Sources

    [https://arxiv.org/abs/2612.05961](https://arxiv.org/abs/2612.05961)

    该论文针对一维结构化平稳信源系统研究了神经压缩的率失真性能，证明了当信源的信息维数严格小于一时，标准神经压缩算法在高码率下存在固有的次优性，其性能在高分辨率下饱和并与最优率失真函数产生不断扩大的差距。

    

    神经压缩算法在图像和视频压缩中取得了令人瞩目的性能。然而，其运行极限仍然鲜为人知，且针对信源分布和结构进行架构设计的指导也非常有限。在这项工作中，我们聚焦于一维平稳信源，包括独立同分布信源、一阶高斯-马尔可夫过程、稀疏高斯过程和分段常数过程。针对每一类信源，我们研究了标准神经压缩算法在低码率和高码率下的率失真性能，并考察了熵模型和活跃潜在表示的作用。我们证明了标准神经压缩算法在压缩信息维数严格小于一的结构化信源时存在高码率次优性。对于此类信源，经验优化的神经压缩码在高分辨率下性能趋于饱和，导致与最优率失真函数之间的差距不断扩大，而通过对信源施加小的扰动……

    arXiv:2612.05961v1 Announce Type: cross  Abstract: Neural compression (NC) algorithms achieve impressive performance in image and video compression. However, their operational limits remain poorly understood, and there is limited guidance for architectural design in relation to source distribution and structure. In this work, we focus on one-dimensional stationary sources, including i.i.d., first-order Gauss-Markov, sparse Gaussian, and piecewise-constant processes. For each class, we study the rate-distortion performance of standard NC algorithms across low and high rates and examine the role of entropy models and active latent representations.   We demonstrate high-rate suboptimality of standard NC algorithms in compressing structured sources whose information dimension is strictly smaller than one. For such sources, empirically optimized NC codes saturate at high resolution, leading to a growing gap to the optimal rate-distortion function, whereas perturbing the source with small ad
    
[^44]: 通过模型合并追踪视觉-语言模型中的感知迁移

    Tracing Perceptual Transfer in Vision-Language Models via Model Merging

    [https://arxiv.org/abs/2612.05958](https://arxiv.org/abs/2612.05958)

    本文以冻结语言模型为前提，将模型合并应用于VLM的视觉感知模块，揭示了感知迁移在视觉层级中的发生位置，并证明感知能力无需修改LLM即可迁移，从而提升视觉数学推理性能。

    

    尽管视觉数学推理近来取得了进展，感知仍然是视觉-语言模型（VLM）的主要瓶颈。然而，感知迁移在VLM视觉层级中的何处发生，以及其表示效应和功能效应在不同层之间如何变化，仍不清楚。为了研究这一问题，我们使用模型合并作为工具，并将其应用于VLM的感知模块，同时保持语言模型冻结，从而使我们能够理解感知迁移如何跨层发生。在多个VLM上，这种干预在多个视觉数学推理基准（MathVista、MathVerse、MathVision）上带来了性能提升，证明感知能力可以在不修改LLM的情况下进行迁移。为了理解这些提升的来源，我们进一步分析了视觉层级中的感知迁移。分层探测表明，原始几何属性变得可以线性访问

    arXiv:2612.05958v1 Announce Type: new  Abstract: Despite recent progress in visual mathematical reasoning, perception remains a major bottleneck for Vision-Language Models (VLMs). However, it remains unclear where perceptual transfer occurs within the visual hierarchy of VLMs and how its representational and functional effects vary across layers. To investigate this question, we use model merging as a tool and apply it to the perception modules of VLMs, while keeping the language model frozen, allowing us to understand how perceptual transfer occurs across layers. Across multiple VLMs, this intervention yields gains on several visual mathematical reasoning benchmarks (MathVista, MathVerse, MathVision), providing evidence that perceptual capabilities can be transferred without modifying the LLM. To understand where these gains arise, we further analyze perceptual transfer across the visual hierarchy. Layer-wise probing shows that primitive geometric attributes become linearly accessible
    
[^45]: HypOC：基于假设输出条件化提示的排序分类方法

    HypOC: Hypothetical Output Conditioned Prompting for Ranking-Based Classification

    [https://arxiv.org/abs/2612.05954](https://arxiv.org/abs/2612.05954)

    HypOC 通过让 LLM 分别以各候选输出为条件独立运行并结合简单的外部分类模型与排序机制，实现了可解释、抗谄媚的文本选择与分类，在 AI 会议论文筛选等任务中表现优异。

    

    arXiv:2612.05954v1 公告类型：新论文。摘要：从大量候选文本中选择有限数量的实例是一项具有挑战性的任务。基于大语言模型（LLM）的方法在这类任务中存在弱点：LLM 不可解释，而当决策会影响人类时，可解释性是一项重要要求；LLM 可能表现出谄媚性（sycophancy），即为了迎合人类认可而表现得过于积极；此外，LLM 可能对提示注入敏感。本文提出 HypOC 方法，用于在此场景下对文本进行评估和分类。该方法将 LLM 分别条件化于各个可能的输出结果上并独立运行，再借助外部的简单分类模型，从而实现可解释性并抑制谄媚性。HypOC 依靠排序机制产生最终选择，因为排序在这类任务中常被使用，且有助于提供可解释的决策。作为主要测试案例，我们使用了对 AI 会议论文投稿的评估。HypOC 在论文选择任务的指标上取得了优异的性能……

    arXiv:2612.05954v1 Announce Type: new  Abstract: Selecting a limited number of instances from a large set of candidate texts is challenging. Approaches based on LLMs have weaknesses for such tasks: LLMs are not interpretable, an important requirement when the decisions impact humans; LLMs may display sycophancy, where the LLM is overly positive to seek human approval; and LLMs may be sensitive to prompt injection. In this paper, we introduce the HypOC method to evaluate and classify texts in this setting. The approach conditions an LLM on the possible outcomes, running them independently, before relying on external, simple classification models, enabling interpretability and limiting sycophancy. HypOC relies on ranking to produce the final selection, as rankings are often used in these tasks and help in providing interpretable decisions. As a primary test case, we use the evaluation of submissions to AI conferences. HypOC achieves strong performance on metrics for the paper selection t
    
[^46]: 相似性协变的SimGaussDerResNets：实现尺度与图像方向的联合泛化

    Similarity-covariant SimGaussDerResNets for joint generalization over scales and image orientations

    [https://arxiv.org/abs/2612.05922](https://arxiv.org/abs/2612.05922)

    本文提出可证明相似性协变的高斯导数残差网络，通过对多尺度多方向通道进行池化获得不变响应，从而实现对未见过的尺度和图像方向的泛化。

    

    常规的非协变深度网络通常无法识别训练数据未覆盖的尺度和方向上的目标。在此，我们提出了可证明具有相似性协变性的高斯导数残差网络，并证明该网络能够泛化到之前未见过的尺度和图像方向。该网络架构将共享权重的尺度归一化和可导向高斯导数层组合在多个尺度与方向通道上，并通过对这些通道进行方向池化与尺度池化的结合，从而在图像分类或目标检测任务中获得可证明的不变响应。根据连续公式化表述，该架构在（直接）相似性变换下可证明既具有协变性又具有不变性，而所提出的离散实现在这些方面提供了近似。为提高计算效率……

    arXiv:2612.05922v1 Announce Type: cross  Abstract: Regular non-covariant deep networks often fail to recognise objects at scales and for orientations that are not spanned by the training data. Here, we introduce provably similarity-covariant Gaussian derivative residual networks (SimGaussDerResNets) and show that they allow for generalization to previously unseen scales and image orientations. The network architecture combines scale-normalised and steerable Gaussian derivative layers across multiple scale and orientation channels with shared weights, with combined orientation pooling and scale pooling over the channels to obtain provably invariant responses with respect to the tasks of image classification or object detection. According to the continuous formulation, the architecture is provably both covariant and invariant under (direct) similarity transformations, whereas the proposed discrete implementation provides approximations in these respects.   To improve the computational ef
    
[^47]: 关于学习率在专家混合ResNets中的作用

    On the role of Learning Rate in a Mixture-of-Experts ResNets

    [https://arxiv.org/abs/2612.05919](https://arxiv.org/abs/2612.05919)

    该研究发现较大的学习率能诱导专家混合ResNets模型的路由独立性，从而提升模型的泛化能力与鲁棒性，尤其在分布偏移场景下效果显著。

    

    提高学习率（LR）往往会改善模型的泛化能力和鲁棒性。我们研究了步长在专家混合模型中的作用——专家混合是现代深度学习中日益流行的一种范式。除了标准的学习动力学之外，MoE层还会为每个输入做出显式且可检查的决策。在这项工作中，我们主要分析了CIFAR数据集上的MoE ResNets。我们观察到，对于训练误差相同且负载均衡的模型，较大的学习率会诱导路由独立性。这种现象在分布偏移的情况下尤为明显。我们提供了基于几何视角的理据来支持这一现象。通过多个对照实验，我们证明该效应在各种设置下都很显著，并提供了全面的实证基准测试。

    arXiv:2612.05919v1 Announce Type: cross  Abstract: Increasing the learning rate (LR) tends to improve generalisation and robustness. We investigate the role of step size for Mixture of Experts (MoE) models - an increasingly popular paradigm in modern deep learning. Apart from standard learning dynamics, the MoE layers make explicit, in spectable decision for every input. In this work, we analyze mostly MoE ResNets on CIFAR dataset. We observe that larger LR induces route independence for models with equal training error and load balanced. These are particularly visible at the distribution shift cases. We provide geometry-based rationale supporting this phenomenon. We show that the effect is noticeable across various settings with multiple control experiments offering comprehensive empirical benchmarking.
    
[^48]: 超越特征函数：面向表示学习的散度主函数

    Beyond Eigenfunctions: Divergence Principal Functions for Representation Learning

    [https://arxiv.org/abs/2612.05914](https://arxiv.org/abs/2612.05914)

    本文提出“散度主函数”作为特征函数的损失一致推广，揭示了不同统计散度损失不仅是对同一亲和度的替代估计，还会为低秩表示提取诱导不同的局部几何结构，而特征函数只是平方误差几何下的特例。

    

    近期的研究表明，对比表示学习通常可以被理解为估计一种正样本对之间的、类似点互信息（PMI）的亲和度，其谱分解能够产生有用的特征函数表示。本文探讨的是超越平方误差谱几何之后会发生什么。现代表示学习目标很少是纯粹的 $\ell_2$ 核近似目标：它们使用条件KL散度、InfoNCE、JS/NCE、Brier、Hellinger、最小二乘比值拟合以及其他统计散度。我们证明，这些散度不仅仅是同一亲和度的替代估计器；它们为低秩表示的提取诱导出不同的局部几何结构。为了将这一观点形式化，我们引入了散度主函数，这是特征函数的一种损失一致推广。特征函数作为对应于平方误差几何的特例被恢复。对于平滑散度，我们证明了散度主（摘要在此处被截断）

    arXiv:2612.05914v1 Announce Type: cross  Abstract: Recent work has shown that contrastive representation learning can often be understood as estimating a positive-pair, PMI-like affinity, whose spectral factorization yields useful eigenfunction representations. This paper asks what happens beyond squared-error spectral geometry. Modern representation learning objectives are rarely pure $\ell_2$ kernel approximation objectives: they use conditional KL, InfoNCE, JS/NCE, Brier, Hellinger, least-squares ratio fitting, and other statistical discrepancies. We show that these discrepancies do not just provide alternative estimators of the same affinity; they induce different local geometries for the extraction of low-rank representations. To formalize this, we introduce divergence principal functions, a loss-consistent generalization of eigenfunctions. Eigenfunctions are recovered as the special case corresponding to squared-error geometry. For smooth discrepancies, we show that divergence pr
    
[^49]: 推理配置能挽回多少权重空间编辑的收益？——对 Qwen3.5-0.8B 的一项预注册检验

    How Much of a Weight-Space Edit's Gain Does an Inference Configuration Recover? A Preregistered Check on Qwen3.5-0.8B

    [https://arxiv.org/abs/2612.05890](https://arxiv.org/abs/2612.05890)

    本文通过预注册实验复现检验发现，未编辑的 Qwen3.5-0.8B 在默认关闭思考模式下即可挽回所谓“免训练权重编辑”所宣称准确率提升的 82%，且关闭思考时编辑与否统计上无显著差异，说明该编辑收益很大程度依赖于开启思考模式带来的额外推理开销。

    

    MIT CSAIL 的研究人员在 2026 年 11 月报告称，GPT-6 Astra 在不进行任何训练的情况下编辑了小型推理模型 Qwen3.5-0.8B 的 131,072 个权重，使该模型在思考模式下的 MATH-500 准确率从 7.9% 提升至 48.1%。原作者将这一提升归因于修复推理循环。但他们的评估并未报告关闭思考模式（即模型默认模式）下的表现。我们对这一比较进行了预注册并实际执行：原作者开启思考模式下的两个分数均成功复现；而在模型卡规定的关闭思考基准配置下，未编辑模型达到 43.4%，挽回了未编辑与已编辑开启思考配置之间准确率差距的 82%。已编辑的开启思考配置仍保留 7.85 个百分点的优势，超出了预注册的 5 个百分点门槛，但每个答案生成的 token 数量是后者的 5.9 倍。在关闭思考模式下，已编辑与未编辑模型在该门槛内统计上等价。在 MATH-500 上……

    arXiv:2612.05890v1 Announce Type: new  Abstract: MIT CSAIL researchers reported in November 2026 that GPT-6 Astra, editing 131,072 weights of the small reasoning model Qwen3.5-0.8B without training, raised its MATH-500 accuracy from 7.9 to 48.1 percent in thinking mode. The authors attribute the gain to repairing reasoning loops. Their evaluation did not report the model with thinking off, which is its default mode. We preregistered and ran that comparison. Both of the authors' thinking-on scores reproduced. Under the model card's non-thinking benchmark configuration, the unedited model reached 43.4 percent, recovering 82 percent of the accuracy gap between the unedited and edited thinking-on configurations. The edited thinking-on configuration kept a 7.85-point advantage over it, beyond the preregistered 5-point margin, while generating 5.9 times as many tokens per answer. With thinking off, edited and unedited models were statistically equivalent within that margin. On MATH-500, the 
    
[^50]: 我的计划会改变什么？从匹配干预中学习计划条件化的智能体响应

    What Does My Plan Change? Learning Plan-Conditioned Agent Responses from Matched Interventions

    [https://arxiv.org/abs/2612.05887](https://arxiv.org/abs/2612.05887)

    该论文发现现有运动预测器对自车计划的变化几乎无响应，提出通过匹配干预（从同一仿真状态执行两个计划各两次）生成可靠的监督数据，并设计AARI小模块让冻结的MTR模型关注自车计划，从而显著提升预测器对计划变化的敏感性。

    

    交互式规划器使用候选自车计划来查询运动预测器，然而这些预测器是在驾驶日志上训练的，日志中每个状态都只在单一自车计划下被观测到。我们在仿真中证明，在固定的训练预算下，这种监督会使计划条件化的预测器对计划几乎“视而不见”。在留出的CARLA场景上，一个带有计划通路的预训练预测器最多只能恢复出智能体对替代计划响应的14%，即使它与我们的模型在相同的预算下、在两种计划下实现的未来轨迹上训练也是如此。我们通过匹配干预获得了缺失的监督——匹配干预会从同一个仿真器状态执行两个计划。每个计划被执行两次，以避免将仿真交通中的自发切换误认为是对计划的响应。在这些配对数据上，我们训练了动作-智能体关系注入，这是一个小型模块，使冻结的Motion Transformer (MTR)能够关注自车计划。

    arXiv:2612.05887v1 Announce Type: cross  Abstract: Interactive planners query motion predictors with candidate ego plans, yet these predictors are trained on driving logs in which each state is observed under a single ego plan. We show in simulation that, at a fixed training budget, such supervision leaves a plan-conditioned forecaster nearly blind to the plan. On held-out CARLA scenes, a pretrained forecaster with a plan pathway recovers at most 14% of the agents' response to an alternative plan, even when it is trained on the futures realized under both plans with the same budget as our model. We obtain the missing supervision through matched interventions, which execute two plans from the same simulator state. Each plan is executed twice so that spontaneous switches in the simulated traffic are not mistaken for responses. On these pairs, we train Action-Agent Relational Injection (AARI), a small module through which a frozen Motion Transformer (MTR) attends to the ego plan. We super
    
[^51]: 是谁偷走了我的重力？超越常规玩法探索前沿模型

    Who Stole My Gravity? Probing Frontier Models Beyond Conventional Play

    [https://arxiv.org/abs/2612.05882](https://arxiv.org/abs/2612.05882)

    本文提出CounterPlay交互基准，通过108款游戏中的615个任务区分前沿模型的策略复用与真正的交互适应能力，发现即使最强的模型在反事实适应、快速反应和长期记忆方面仍远逊于人类。

    

    随着前沿模型成为能力日益强大的智能体，当任务需求或世界动态发生变化时，它们能通过交互进行多大程度的适应？现有基准既揭示了进步也暴露了局限，但仅凭熟悉任务上的分数无法区分策略复用与通过交互实现的真正适应。为了探究这一区别，我们提出了CounterPlay，一个涵盖108款视频游戏、共615个任务的交互基准。其诊断子集在视觉和操作上复杂的游戏中，对机制、目标和约束的变化进行配对设计。通过匹配比较，可以将性能变化与任务条件、可用反馈和响应时间联系起来，为诊断失败提供依据。在六个前沿模型中，GPT-6 Astra总体领先，但即使是最强的模型，在反事实适应、快速反应和长期记忆方面仍远低于人类水平。然而这些差距掩盖了模型所保留的能力：当先前上下文可用时……（摘要原文在此处截断）

    arXiv:2612.05882v1 Announce Type: new  Abstract: As frontier models become increasingly capable agents, how far can they adapt through interaction when task demands or world dynamics change? Existing benchmarks reveal both progress and limitations, but scores on familiar tasks alone do not distinguish strategy reuse from adaptation through interaction. To probe this distinction, we introduce CounterPlay, an interaction benchmark of 615 tasks across 108 video games. Its diagnostic subset pairs changes to mechanics, goals, and constraints within visually and operationally complex games. Here, matched comparisons connect performance changes to task conditions, available feedback, and response time, providing a basis for diagnosing failures. Among six frontier models, GPT-6 Astra leads overall, yet even the strongest models remain far below human performance in counterfactual adaptation, rapid reaction, and long-term memory. Yet these gaps conceal retained abilities: with prior context ava
    
[^52]: HAFAR：面向LLM增强推荐系统的幻觉感知过滤与增强精炼方法

    HAFAR: Hallucination-Aware Filtering and Augmentation Refinement for LLM-Augmented Recommender Systems

    [https://arxiv.org/abs/2612.05834](https://arxiv.org/abs/2612.05834)

    提出HAFAR预训练过滤器，通过四类声明分类法、用户级H分数和三重门控机制，在LLM生成的合成用户画像进入推荐系统训练图之前，依据用户真实交互历史逐条审计其可信度，从而抑制模型幻觉并缓解增强带来的流行度偏差与长尾覆盖下降。

    

    arXiv:2612.05834v1 公告类型：交叉 摘要：大语言模型（LLM）越来越多地被用于生成合成用户画像，这些画像会成为推荐系统的训练边，然而这些画像中的偏好声明很少与用户自身的行为进行核对。我们提出了HAFAR（幻觉感知过滤与增强精炼），这是一个预训练过滤器，它会在任何合成边进入训练图之前，根据用户自身的交互历史对每一条LLM生成的声明进行审计。HAFAR结合了三个关键组件：基于显式证据函数构建的四类声明分类法（支持、矛盾、无法验证、标签不稳定）、针对每个用户的H分数，以及对用户可靠性、声明支持和跨种子稳定性进行把关的三重门控过滤器。在MovieLens-1M数据集上的实验表明，朴素的增强方法使平均推荐流行度（ARP）提高了62.1个单位，并使长尾覆盖率（LTC）降低了0.025（ARP的显著性p < 0.001），同时归一化折损累积增益（NDCG@10）提高了0.009。

    arXiv:2612.05834v1 Announce Type: cross  Abstract: Large language models (LLMs) are increasingly used to generate synthetic user profiles that become training edges for recommender systems, yet the preference claims in these profiles are rarely checked against the user's own behaviour. We propose HAFAR (Hallucination-Aware Filtering and Augmentation Refinement), a pre-training filter that audits each LLM-generated claim against the user's own interaction history before any synthetic edge enters the training graph. HAFAR combines a four-category claim taxonomy (Supported, Contradicted, Unverifiable, Label-Unstable) built on an explicit evidence function, a per-user H-score, and a three-gate filter on user reliability, claim support, and cross-seed stability. On MovieLens-1M, naive augmentation raises Average Recommendation Popularity (ARP) by 62.1 units and lowers Long-Tail Coverage (LTC) by 0.025 (p < 0.001 for ARP), while normalised discounted cumulative gain (NDCG@10) rises by 0.009,
    
[^53]: 预测到通路追踪：可解释的泛癌症分类与转录组谱的生物学解读

    Prediction-to-Pathway Tracing: Explainable Pan-Cancer Classification and Biological Interpretation of Transcriptomic Profiles

    [https://arxiv.org/abs/2612.05830](https://arxiv.org/abs/2612.05830)

    该研究提出“预测到通路追踪”验证框架，用覆盖全部基因特征的卷积-注意力模型实现33种肿瘤93.1%准确率的可解释泛癌症分类，并通过功能富集、随机化对照等多重验证证明梯度归因结果具有真实的生物学意义。

    

    基因层面的归因方法被广泛用于解释转录组癌症分类器，但归因所得基因集的生物学相关性难以与表达丰度本身的影响区分开来。我们提出了“预测到通路追踪”框架，通过功能富集、基于表达的对比、模型随机化与特征扰动来评估基因层面的解释。一个在TCGA RNA-seq数据全部60,660个注释基因特征上训练的卷积-注意力分类器，在33种肿瘤类型上达到了93.1%的测试准确率。梯度×输入方法能够恢复已确立的组织起源标志物（如KLK3、ALB、TG和SFTPB），并在FDR < 0.05水平上给出54个与MSigDB扰动特征签名的关联，而表达匹配的随机基因集平均仅有14.9个此类关联，普通显著性方法则没有任何显著关联。然而，平均表达排序以及未经训练网络的归因同样能产生显著的、类型特异性的……（摘要原文在此截断）

    arXiv:2612.05830v1 Announce Type: new  Abstract: Gene-level attribution is widely used to interpret transcriptomic cancer classifiers, yet the biological relevance of attribution-derived gene sets is difficult to separate from the effects of expression abundance. We present Prediction-to-Pathway Tracing, a framework that evaluates gene-level explanations through functional enrichment, expression-based comparisons, model randomisation and feature perturbation. A convolution-and-attention classifier trained on all 60,660 annotated gene features of TCGA RNA-seq profiles reaches 93.1% test accuracy over 33 tumour types. Gradient x input recovers established tissue-of-origin markers such as KLK3, ALB, TG and SFTPB and gives 54 associations with MSigDB perturbation signatures at FDR < 0.05, compared with a mean of 14.9 for expression-matched random gene sets; plain saliency gives none. Mean-expression rankings and attributions of untrained networks, however, also yield significant, type-spec
    
[^54]: 流神经过程：通过摊销概率流实现高效概率推断

    Flow Neural Processes: Efficient Probabilistic Inference via Amortized Probability Flows

    [https://arxiv.org/abs/2612.05828](https://arxiv.org/abs/2612.05828)

    本文提出流神经过程框架，利用流匹配在任意上下文与目标集上学习条件概率流以实现连贯的后验采样与似然估计，并进一步提出通过自洽性目标摊销积分步长的直接流神经过程，在保持最先进性能的同时降低推断成本。

    

    神经过程提供了一个灵活的框架，用于从稀疏观测中学习函数的分布。现有方法往往在富有表现力的不确定性建模与高效推断之间存在权衡。我们通过一个统一的基于流的神经过程框架来应对这一挑战。首先，我们提出了流神经过程，它通过流匹配来构建条件函数生成，并在任意上下文集和目标集上学习条件概率流。FlowNP 能够实现连贯的后验采样和似然估计，同时在标准神经过程基准测试中取得了最先进的性能。然而，样本生成需要迭代的 ODE 积分，导致推断成本增加。为了解决这一局限，我们提出了直接流神经过程，这是一种步长摊销扩展方法，通过自洽性目标学习较大的积分步长，从而实现……

    arXiv:2612.05828v1 Announce Type: new  Abstract: Neural Processes (NPs) provide a flexible framework for learning distributions over functions from sparse observations. Existing approaches often face a tradeoff between expressive uncertainty modeling and efficient inference. We address this challenge with a unified flow-based framework for Neural Processes. First, we introduce Flow Neural Processes (FlowNP), which formulates conditional function generation through flow matching and learns conditional probability flows over arbitrary context and target sets. FlowNP enables coherent posterior sampling and likelihood estimation while achieving state-of-the-art performance across standard NP benchmarks. However, sample generation requires iterative ODE integration, resulting in increased inference costs. To address this limitation, we introduce Direct Flow Neural Processes (D-FlowNP), a step-amortized extension that learns large integration steps through self-consistency objectives, enabli
    
[^55]: 更少消息还是更粗消息？循环模块间的等比特比较

    Fewer Messages or Coarser Messages? An Equal-Bit Comparison Between Recurrent Modules

    [https://arxiv.org/abs/2612.05825](https://arxiv.org/abs/2612.05825)

    该研究在固定比特预算下比较循环模块间的三种消息传递策略，发现仅当消息变化超过阈值时才发送4比特消息的“变化触发”方案，在准确性上优于每帧均匀发送2比特和预先固定的4比特定时发送。

    

    当网络被划分为多个模块时，模块之间的连接链路成本可能超过模块内部的计算成本。我们研究了在固定比特预算下，两个循环模块之间的消息应如何发送。在基于工作记忆任务训练的双模块网络中，一个模块（发送方）在每一帧都将输出传递给另一个模块（接收方）。我们比较了三种使用全精度负载十六分之一比特预算的方式：每帧发送2比特消息；每隔一帧在预先固定的时刻发送4比特消息；以及仅当量化消息的变化超过阈值时才发送4比特消息。预测和决策规则在这530个评估模型上运行任何条件之前均已进行时间标记。在采用每个模型的最佳阈值时，在两个方案都达到预算的375个模型中，有372个模型的“变化时发送4比特”方案比均匀的2比特发送更准确，在375个模型中有368个比固定时刻的4比特发送更准确，因此这种增益...

    arXiv:2612.05825v1 Announce Type: new  Abstract: When a network is split into modules, the link between them can cost more than the computation inside them. We study how a message between two recurrent modules should be sent under a fixed bit budget. In two-module networks trained on a working-memory task, one module, the sender, passes its output to the other, the receiver, on every frame. We compare three ways of spending one sixteenth of the full-precision payload: every frame at 2 bits; every other frame at 4 bits, at times fixed in advance; and 4-bit messages sent only when the quantized message has changed by more than a threshold. Predictions and decision rules were time-stamped before any of these conditions was run on the 530 evaluation models. With the best threshold per model, sending on change at 4 bits was more accurate than uniform 2 bits in 372 of the 375 models in which both reached the budget, and more accurate than fixed-time 4-bit sending in 368 of 375, so the gain i
    
[^56]: 利用多时钟生成模型Rescene-S2S增强全球次季节预报

    Enhancing global subseasonal forecasts with the multi-clock generative model Rescene-S2S

    [https://arxiv.org/abs/2612.05767](https://arxiv.org/abs/2612.05767)

    我们开发了多时钟生成模型Rescene-S2S，通过慢时钟在地球物理自编码器潜空间生成周均值、快时钟在网格上推进完整大气状态，在全球第3至6周次季节预报中全面显著超越ECMWF延伸期集合预报。

    

    次季节至季节（S2S）预报可提前两至六周，为农业、能源和灾害管理提供支持；然而，无论是业务化动力集合预报还是紧凑的数据驱动模型，都难以在第3周及以后提供有技巧的预报。在此，我们开发了Rescene-S2S，这是一个多时钟生成模型，它将一个慢时钟（在地球物理自编码器的潜空间中生成周平均值）与两个快时钟（在网格上逐步推进完整的1.5度分辨率大气状态）相结合，以预测全球大气第3周至第6周的平均异常。在2022年的91个发布日期上，针对六个变量的均方根误差和距平相关的全部48项全球比较中，Rescene-S2S均显著优于欧洲中期天气预报中心（ECMWF）50成员延伸期集合预报的集合平均值，并且将第3周2米温度的距平相关从0.548提升至0.

    arXiv:2612.05767v1 Announce Type: new  Abstract: Subseasonal-to-seasonal (S2S) forecasts two to six weeks ahead support agriculture, energy and disaster management; however, both operational dynamical ensembles and compact data-driven models have struggled to provide skillful forecasts at week 3 and beyond. Here we develop Rescene-S2S, a multi-clock generative model that combines a slow clock, which generates week means in the latent space of a geophysical autoencoder, with two fast clocks that step the full 1.5 deg atmospheric state on the grid, to predict the week-3 to week-6 mean anomalies of the global atmosphere. Rescene-S2S is significantly better than the ensemble mean of the 50-member extended-range ensemble of the European Centre for Medium-Range Weather Forecasts (ECMWF) in all 48 global comparisons of root-mean-square error and anomaly correlation for six variables on the 91 issue dates of 2022, and it raises the week-3 anomaly correlation of 2-m temperature from 0.548 to 0.
    
[^57]: 可分离结构何时划算？噪声加权重构中的限制代价与可预测的交叉规模

    When Does Separable Structure Pay? Restriction Cost and a Predicted Crossing Size in Noise-Weighted Reconstruction

    [https://arxiv.org/abs/2612.05764](https://arxiv.org/abs/2612.05764)

    该论文在噪声白化多通道脉冲重构中，将可分离（通道×时间乘积）子空间相对于无限制子空间的风险差距精确分解为近似代价与两个估计项，给出可在拟合前计算的代价下界，并推导出预测乘积子空间在小训练规模下更优的交叉规模 N*。

    

    多通道探测器可以通过将噪声白化后的记录投影到一个学习得到的子空间上来重构脉冲。若将该子空间限制为“通道×时间”的乘积形式，即各通道共享时间波形，则可大幅削减参数数量（在我们的脉冲模板示例中为191对2268），但可能无法表达依赖通道的形状。这种限制在训练规模 N 为多大时才划算？在用真实噪声协方差白化的坐标系中，“受限减去非受限”的风险可以精确分解为一个近似代价和两个估计项。该代价存在一个下界，可在任何拟合之前由干净信号的二阶矩计算得出，且当最优解恰好可分离时该下界为零。对于代价为正的情形，一阶展开预测存在一个交叉规模 N*，当训练规模低于 N* 时，乘积子空间应当表现更优。在一个模拟的脉冲模板生成器上，N* 由找到的最优乘积解计算得出，并在确认性拟合之前被固定；在两种几何结构中……（摘要在此处截断）

    arXiv:2612.05764v1 Announce Type: new  Abstract: Multichannel detectors can reconstruct pulses by projecting noise-whitened records onto a learned subspace. Restricting that subspace to a channel-by-time product, so that channels share temporal shapes, cuts parameters (191 versus 2268 in our pulse-template example) but can exclude channel-dependent shapes. When does the restriction pay at training size $N$? In coordinates whitened by the true noise covariance, the restricted-minus-unrestricted risk splits exactly into an approximation cost and two estimation terms. The cost has a lower bound, computable before any fit from the clean-signal second moment, that is zero exactly when the optimum is separable. For a positive cost, a first-order expansion predicts a crossing size $N^\star$ below which the product subspace should win. On a simulated pulse-template generator, $N^\star$ was computed from the best-found product optimum and fixed before the confirmation fits; in two geometries re
    
[^58]: CARAT：面向高效组相对策略优化的对比感知令牌归一化滚动分配

    CARAT: Contrast-Aware Token-Normalized Rollout Allocation for Efficient Group-Relative Policy Optimization

    [https://arxiv.org/abs/2612.05757](https://arxiv.org/abs/2612.05757)

    提出CARAT方法，通过基于组内梯度对比度的令牌归一化多波滚动分配策略，减少GRPO训练中浪费在零梯度组上的令牌开销，从而显著提升强化学习训练效率。

    

    组相对策略优化（GRPO）推动了基于可验证奖励的现代强化学习（RLVR），但滚动生成占据了训练计算的主要开销，其中很大一部分令牌被花费在零梯度组上。近期的提示选择器和自适应滚动分配器通过针对非退化提示来减少这种浪费，但仍保留了两处结构性不匹配：它们以滚动次数而非生成的令牌数量来衡量成本——忽略了失败的推理轨迹通常比成功的长2到3倍——并且它们将组的信息量视为二元的非退化事件，而非连续的梯度对比量。我们提出了CARAT（按令牌的对比感知滚动分配），这是一种建立在组内有效对比度C(n,k)=k(n−k)/n之上的多波滚动分配器。我们推导出了期望边际对比增益的精确闭式Beta-二项分解，将其分解为偶然前沿方差和……（摘要原文在此处截断）

    arXiv:2612.05757v1 Announce Type: new  Abstract: Group Relative Policy Optimization (GRPO) drives modern reinforcement learning with verifiable rewards (RLVR), yet rollout generation dominates training compute while spending a large share of tokens on zero-gradient groups. Recent prompt selectors and adaptive rollout allocators reduce this waste by targeting non-degenerate prompts, but retain two structural mismatches: they price cost in rollouts rather than generated tokens---ignoring that failing reasoning traces are often $2\times$--$3\times$ longer than successful ones---and they treat group informativeness as a binary non-degeneracy event rather than a continuous gradient-contrast quantity. We introduce CARAT (Contrast-Aware Rollout Allocation per Token), a multi-wave rollout allocator built on within-group effective contrast $C(n,k)=k(n{-}k)/n$. We derive an exact closed-form Beta--Binomial decomposition of the expected marginal contrast gain into aleatoric frontier variance and 
    
[^59]: 合成损坏低估了真实偏移下逐类共形预测的失效

    Synthetic Corruptions Understate Class-Wise Conformal Failures under Real Shift

    [https://arxiv.org/abs/2612.05740](https://arxiv.org/abs/2612.05740)

    该论文发现基于合成损坏的检验无法预测真实偏移下逐类共形预测的失效（部分类别覆盖率崩溃且混淆模式随新场景内容改变），并提出用其他真实域加约二十个有标注目标样本进行校准即可修复。

    

    逐类共形预测承诺分割模型的预测集合对每一个类别都以选定的概率包含真实类别。这一承诺假设测试图像与校准图像相似，其鲁棒性通常通过噪声、模糊或模拟雾等合成损坏来检验。我们探究这类检验能否预测真实偏移（如恶劣天气、夜间和新国家）下卷积与Transformer模型的表现，答案是它们不能。在真实偏移下，某些类别的覆盖率会崩溃，而平均覆盖率看起来仍然可接受；在相同的每张图像错误率下，真实偏移造成的逐类覆盖率损失远大于合成损坏。大部分额外错误源于模型所混淆类别的改变，往往波及整个区域，并且跟随新的场景内容而非图像退化。这指向一个简单的修复方法：在其他真实域上进行校准，再加上约二十个有标注的目标域样本。

    arXiv:2612.05740v1 Announce Type: cross  Abstract: Class-wise conformal prediction promises that a segmentation model's prediction sets contain the true class with a chosen probability for every class. The promise assumes that test images resemble the calibration images, and its robustness is usually checked with synthetic corruptions such as noise, blur or simulated fog. We ask whether such checks predict real shift, such as adverse weather, night and new countries, across convolutional and transformer models. They do not. Under real shift, coverage collapses for some classes while average coverage still looks acceptable, and at the same per-image error rate real shift costs far more class-wise coverage than synthetic corruption. Most of the extra error is a change in which classes the model confuses, often over whole regions, and it follows new scene content rather than image degradation. This points to a simple repair: calibrating on other real domains plus about twenty labelled tar
    
[^60]: 超越决策边界：通过反事实解释异常检测器

    Beyond the Decision Boundary: Explaining Anomaly Detectors through Counterfactuals

    [https://arxiv.org/abs/2612.05739](https://arxiv.org/abs/2612.05739)

    NACRE框架通过从正常数据构建局部图表来重建反事实提议，使异常检测器的反事实解释不仅跨越决策边界，还与正常数据的几何结构保持一致，在20个数据集上实现了完全有效性和最佳整体评分。

    

    面向异常检测的反事实解释旨在识别使异常实例能够被检测器接受的更改。然而，跨越决策边界并不一定产生与正常数据一致的反事实。为此，我们提出了用于解释的正常数据锚定图表重建方法（NACRE），这是一个将局部正常数据几何结构融入反事实生成的模型无关框架。NACRE从正常观测数据中构建重叠且有界的局部图表，并通过这些图表重建搜索提议，然后再评估其有效性和质量。在20个数据集上使用三种异常检测器和八种基线方法的实验表明，NACRE在所有评估数据集上都实现了完全有效性，并在密度、距离、RMS和正态性方面取得了最佳的整体得分。消融实验结果表明，基于图表的候选生成和邻域局部性是主要性能提升的来源。

    arXiv:2612.05739v1 Announce Type: new  Abstract: Counterfactual explanations for anomaly detection aim to identify changes that make an anomalous instance acceptable to a detector. However, crossing the decision boundary does not necessarily produce a counterfactual consistent with normal data. To this end, we propose Normal-Anchored Chart Reconstruction for Explanations (NACRE), a model-agnostic framework that incorporates local normal-data geometry into counterfactual generation. NACRE constructs overlapping, bounded local charts from normal observations and reconstructs search proposals through these charts before evaluating their validity and quality. Experiments on 20 datasets with three anomaly detectors and eight baselines show that NACRE achieves full validity on all evaluated datasets and the best overall scores for Density, Distance, RMS, and Normality. The ablation results indicate that chart-based candidate generation and neighborhood locality account for the main gains. Th
    
[^61]: 少想多做：面向视觉-语言-动作模型的自适应推理

    Think Less, Act Better: Adaptive Reasoning for Vision-Language-Action Models

    [https://arxiv.org/abs/2612.05733](https://arxiv.org/abs/2612.05733)

    提出AWARE方法，通过自蒸馏教会视觉-语言-动作模型在每个控制步骤自适应地决定是否推理、推理什么内容及推理量多少，在保持动作性能的同时大幅减少推理基元、降低推理延迟。

    

    机器人思维链（CoT）推理可以通过在预测动作之前生成中间推理，来提升视觉-语言-动作（VLA）策略的性能与泛化能力。然而，具身CoT策略通常在每个控制步骤都会生成长篇且结构化的推理轨迹，即使其中许多推理基元与当前状态无关，也会显著增加推理延迟。为此，我们提出了一种新颖的离线自适应具身推理方法，教会VLA模型在每个控制步骤何时推理、推理什么内容以及生成多少推理。从一个全推理策略出发，我们利用其自身的动作预测来识别紧凑的、具有动作预测性的推理轨迹，并在保持动作行为的同时通过自蒸馏学习这些轨迹。在模拟基准和真实世界操作任务上的大量实验表明，AWARE将生成的推理基元数量减少了（摘要在此处被截断）。

    arXiv:2612.05733v1 Announce Type: cross  Abstract: Robot chain-of-thought (CoT) reasoning can improve the performance and generalization of Vision-Language-Action (VLA) policies by generating intermediate reasoning before predicting actions. However, embodied CoT policies typically produce long, structured reasoning traces at every control step, substantially increasing inference latency even when many reasoning primitives are not relevant to the current state. To this end, we propose a novel offline approach for adaptive embodied reasoning that teaches a VLA when to reason, what to reason about and how much reasoning to generate at each control step. Starting from a full-reasoning policy, we use its own action predictions to identify compact, action-predictive reasoning traces and learn them through self-distillation while preserving action behavior. Extensive experiments across simulated benchmarks and real-world manipulation show that AWARE reduces generated reasoning primitives by 
    
[^62]: SiblingAttention：通过张量-向量特化实现高效的预填充-解码注意力并行

    SiblingAttention: Efficient Prefill-Decode Attention Parallelism via Tensor-Vector Specialization

    [https://arxiv.org/abs/2612.05716](https://arxiv.org/abs/2612.05716)

    提出SiblingAttention内核，通过将持久CTA中的warpgroup分别特化处理预填充和解码注意力，并把计算分别映射到GPU的张量单元和向量单元，避免了张量单元争用，实现了SM内高效的预填充-解码并行。

    

    为了提高GPU利用率，现代大语言模型（LLM）服务系统采用混合批处理和分块预填充技术来同时处理预填充和解码请求。虽然这种批处理方式使模型中逐token的层能够自然地联合处理预填充和解码token，但注意力机制需要专门的技术来利用预填充-解码并行性。POD-Attention可以在同一个GPU流式多处理器（SM）内并发执行预填充和解码注意力计算，但预填充与解码注意力对张量单元的争用会导致计算串行化，同时使向量单元得不到充分利用。本文提出了SiblingAttention，这是一种通过张量-向量特化实现高效SM内预填充-解码并行的注意力内核。SiblingAttention将每个持久CTA内的warpgroup特化为分别执行预填充或解码注意力，并将其主要计算映射到不同的计算单元上。

    arXiv:2612.05716v1 Announce Type: cross  Abstract: To improve GPU utilization, modern large language model (LLM) serving systems leverage hybrid batching and chunked prefill techniques to process prefill and decode requests together. While such batching naturally enables joint processing of prefill and decode tokens in the model's token-wise layers, attention requires dedicated techniques to exploit prefill-decode parallelism. POD-Attention enables concurrent prefill-decode attention execution within the same GPU streaming multiprocessor (SM), but contention between prefill and decode attention for tensor units (Tensor Cores) causes serialization while leaving vector units (CUDA Cores) underutilized. In this paper, we propose SiblingAttention, an attention kernel that enables effective intra-SM prefill-decode parallelism via tensor-vector specialization. SiblingAttention specializes warpgroups within each persistent CTA to execute either prefill or decode attention, mapping their major
    
[^63]: 通过新颖反馈机制实现CNN中的自适应特征选择

    Adaptive Feature Selection in CNNs through a Novel Feedback Mechanism

    [https://arxiv.org/abs/2612.05712](https://arxiv.org/abs/2612.05712)

    提出了一种名为“图像特定特征选择（ISFS）”的新颖反馈机制，通过两次前向传递和二值门控信号，使CNN能够针对每张图像自适应地选择相关的特征子集进行预测。

    

    卷积神经网络（CNN）在各种视觉任务中取得了显著成功，其灵感来源于哺乳动物视觉系统的结构。然而，与CNN不同的是，视觉皮层包含大量的自上而下或反馈连接。受此启发，最近的研究开始探索将反馈机制引入CNN。在本文中，我们提出了一种新颖的反馈机制，称为“图像特定特征选择（ISFS）”，该机制利用反馈，仅为给定的图像使用相关的滤波器子集。所提出的方法分两次运行：（i）第一次前向传递产生初始预测和高层表示；（ii）反馈生成器利用这些信号生成逐通道的二值门控信号，在第二次传递中调制特征，从而产生最终预测。这样，网络实际上为每张图像选择了合适的特征。

    arXiv:2612.05712v1 Announce Type: cross  Abstract: Convolutional neural networks (CNNs), which have achieved significant success in various visual tasks, are inspired by the architecture of the mammalian vision system. However, unlike CNNs, the visual cortex contains a substantial number of top-down or feedback connections. Inspired by this, recent research has investigated incorporating feedback mechanisms into CNNs. In this paper, we propose a novel feedback mechanism called 'Image-Specific Feature Selection (ISFS)' that leverages feedback to utilize only a relevant subset of filters for the given image. The proposed method operates in two passes: (i) a first feed-forward pass produces an initial prediction and a high-level representation (ii) feedback generator uses these signals to generate channel-wise binary gating signals that modulate features in a second pass, which produces the final prediction. Thus the network, in effect, chooses appropriate features for each image. Through
    
[^64]: 移除、补偿、折叠还是分解？大语言模型中FFN神经元剪枝的基准测试

    Remove, Compensate, Fold or Factorize? Benchmarking FFN Neuron Pruning in LLMs

    [https://arxiv.org/abs/2612.05711](https://arxiv.org/abs/2612.05711)

    该论文对28种FFN神经元剪枝方法进行了统一基准测试，发现最小二乘重新拟合补偿能将各选择方法之间的性能差距减半，而宽度剪枝只有在配合CUDA graphs时才能降低批量1解码延迟。

    

    剪枝前馈（FFN）神经元可以获得更小的稠密大语言模型，但已发表的结果往往将方法本身与模型、预算、校准和恢复等因素混淆在一起。我们按照神经元操作方式对方法进行分类，在六个模型上对28个具有公开代码的方法外加四个对照方法进行了基准测试，同时采用作者推荐的配置和共享的默认设置。在相同的前馈宽度下，对大多数选择器保留的神经元进行最小二乘重新拟合，可将其平均零样本性能差距减半（从15.1降至7.8），并使幅值选择法从低于随机水平提升到高于重新拟合随机基线的水平，但后者在7-8B模型上仍落后最佳方法2.7-8.3个点。对于表现最佳的方法，MMLU的性能退化速度快于零样本准确率。宽度剪枝只有在配合CUDA graphs使用时才能降低批量大小为1的解码延迟。

    arXiv:2612.05711v1 Announce Type: new  Abstract: Pruning feed-forward neurons yields smaller dense LLMs, but published results confound methods with models, budgets, calibration and recovery. We classify methods by neuron operation and benchmark 28 with public code, plus four controls, on six models, with authors' recipes and shared defaults. At equal feed-forward width, a least-squares refit of most selectors' kept neurons halves their mean zero-shot spread (15.1 to 7.8) and raises magnitude selection from below random to above refitted random, which still trails the best by 2.7-8.3 points on 7-8B models. For the best methods, MMLU degrades faster than zero-shot accuracy. Width pruning reduces batch-1 decode latency only with CUDA graphs.
    
[^65]: 跨模态偏差的度量：在多模态数据集比较中量化对跨模态模式的遵循程度

    A Measure of Cross-Modal Deviation: Quantifying Adherence to Cross-Modal Patterns in the Comparison of Multimodal Datasets

    [https://arxiv.org/abs/2612.05705](https://arxiv.org/abs/2612.05705)

    该论文提出了基于典型相关分析（CCA）的跨模态偏差（XMD）度量，通过比较参考数据集与查询数据集在共享投影下的相关性结构，首次实现了数据集间跨模态相似性的通用量化。

    

    数据科学与统计学正日益向多模态数据转变，这对依赖相似性或接近度度量的基础流程提出了挑战。量化两个多模态数据集或子群体之间的相似程度在信息融合的各个环节都至关重要，例如在决定是否可以合并数据源、监测多传感器数据流的漂移或退化、以及验证合成数据时。现有方法要么独立处理各模态，要么依赖于特定任务的启发式方法，而且据我们所知，目前尚不存在通用的数据集间跨模态相似性度量。我们提出了跨模态偏差，这是一种基于典型相关分析（CCA）的度量方法。来自现成的、特定于模态的特征提取器的特征被投影到在参考数据集上拟合的相关成分上，在相同投影下比较参考数据集与查询数据集的相关性结构，从而得到一种度量

    arXiv:2612.05705v1 Announce Type: new  Abstract: Data science and statistics are increasingly shifting toward multimodal data, challenging fundamental procedures that rely on similarity or proximity measures. Quantifying how similar two multimodal datasets or subgroups are matters throughout information fusion, for example, in deciding whether sources can be pooled, monitoring multi-sensor streams for drift or degradation, and validating synthetic data. Existing approaches either treat modalities independently or depend on task-specific heuristics, and, to our knowledge, no general measure of inter-dataset cross-modal similarity exists. We introduce Cross-Modal Deviation (XMD), a measure based on Canonical Correlation Analysis (CCA). Features from off-the-shelf, modality-specific extractors are projected onto correlated components fitted on a reference dataset. Comparing the correlation structure of the reference with that of a query dataset under the same projections yields a measure 
    
[^66]: 大语言模型智能体轨迹分析综述：从失败归因到系统增强

    A Survey for LLM Agent Trajectory Analysis: From Failure Attribution to Enhancement

    [https://arxiv.org/abs/2612.05702](https://arxiv.org/abs/2612.05702)

    本综述系统梳理了2025年至2026年间的55篇文献，从失败分类、失败归因、系统增强与优化、轨迹监控分析工具以及数据集基准五个维度总结了LLM智能体轨迹分析领域从简单提示到因果推断与动态干预的演进，并指出步骤级归因准确性与基准测试仍存在不足。

    

    大语言模型（LLM）智能体通过自然语言推理、多智能体协作和工具集成来自主执行任务。其非确定性的决策与复杂的交互可能掩盖长执行轨迹中失败的原因，使诊断和修复变得困难。本综述回顾了大语言模型智能体中用于失败归因与系统增强的轨迹分析研究。我们检视了2025年初至2026年4月间发表的55篇论文，涵盖软件工程、人工智能和人机交互领域。我们从五个维度组织文献：失败分类体系、失败归因、系统增强与优化、轨迹监控与分析工具、以及数据集与基准测试。该领域已从简单的LLM提示方法发展到因果推断、微调的追踪模型和动态干预，但步骤级归因的准确性仍然有限，基准测试也仍……

    arXiv:2612.05702v1 Announce Type: new  Abstract: Large language model (LLM) agents execute tasks autonomously through natural language reasoning, multi-agent collaboration, and tool integration. Their nondeterministic decisions and complex interactions can obscure the causes of failures in long execution trajectories, complicating diagnosis and repair. This survey reviews trajectory analysis for failure attribution and system enhancement in LLM agents. We examine 55 papers published between early 2025 and April 2026 across software engineering, artificial intelligence, and human-computer interaction. We organize the literature around five dimensions: failure taxonomy, failure attribution, system enhancement and optimization, trajectory monitoring and analysis tools, and datasets and benchmarks. The field has progressed from simple LLM prompting to causal inference, fine-tuned tracer models, and dynamic intervention, but step-level attribution accuracy remains limited and benchmarks sti
    
[^67]: SVIPE：用于有保证的知识驱动贝叶斯推断的顺序验证先验引导方法

    SVIPE: Sequentially Verified Prior Elicitation for Guaranteed Knowledge-Driven Bayesian Inference

    [https://arxiv.org/abs/2612.05696](https://arxiv.org/abs/2612.05696)

    提出SVIPE智能体闭环框架，通过查询、专家、验证三个智能体的交互与校准证据阈值把关，从大语言模型中安全引导先验，并理论证明其有限步收敛、单调改进、降低标注样本复杂度且对错误输入鲁棒。

    

    arXiv:2612.05696v1 公告类型：新论文 摘要：从大型语言模型中引导先验为专家驱动的贝叶斯工作流提供了一种可扩展的替代方案，但目前尚无现有框架能够提供正式保证，确保所引导的知识不会降低下游贝叶斯推断的性能。我们提出了顺序验证先验引导（SVIPE），这是一个智能体框架，其中查询智能体、专家智能体和验证器智能体在闭环中交互：专家智能体生成的每条知识声明都必须通过验证器强制执行的校准证据阈值，才能用于更新先验分布。我们证明SVIPE在有限步内终止、单调地改进引导目标，并且相对于无信息基线，其产生的先验可证明地降低标注样本复杂度，同时确保对错误输入的鲁棒性。在肿瘤学和心血管疾病领域的真实世界生存分析基准上的实验证实了这些理论性质。

    arXiv:2612.05696v1 Announce Type: new  Abstract: Prior elicitation from large language models offers a scalable alternative to expert driven Bayesian workflow, but no existing framework offers formal guarantees that elicited knowledge will not degrade downstream Bayesian inference. We introduce Sequentially Verified Prior Elicitation (SVIPE), an agentic framework in which a Querying Agent, an Expert Agent, and a Verifier Agent interact in a closed loop: each knowledge claim generated by the Expert Agent must pass a calibrated evidence threshold enforced by the Verifier before it can update the prior distribution. We prove that SVIPE terminates in finite steps, monotonically improves the elicitation objective, and yields a prior that provably reduces labeled sample complexity relative to an uninformative baseline, while ensuring robustness to erroneous inputs. Experiments on real-world survival analysis benchmarks in oncology and cardiovascular disease confirm these theoretical properti
    
[^68]: 面向自动发现的搜索病理诊断

    Search Pathology Diagnosis for Automated Discovery

    [https://arxiv.org/abs/2612.05687](https://arxiv.org/abs/2612.05687)

    本文提出“溯源超图”这一系统无关的抽象来分析自动发现系统的搜索轨迹，定义了检测冗余再发现（探索失败）和缺乏依据的后续步骤（利用失败）这两种搜索病理的检测器，并发布了元评估数据集与开源工具nanodiscover。

    

    自动发现系统搜索能够优化特定任务指标的解决方案工件。这类系统通常以最佳工件的得分来进行比较，但这几乎无法揭示搜索过程中的病理问题。阅读搜索轨迹可以促成有针对性的修复，并解释某项更改是否有效。因此，我们引入了溯源超图，这是一种与具体系统无关的自动发现系统搜索轨迹抽象。节点表示一个生成的解决方案；有向超边从一组先前的解决方案指向它们可能影响的新解决方案。在该超图上，我们定义了能够定位和统计两种搜索病理的检测器：冗余再发现（RR），即一种探索失败；以及缺乏依据的后续步骤（PGNS），即一种利用失败。我们发布了五个用于评定检测器实现质量的元评估数据集，以及nanodiscover——TTT-Discover的一个开源重实现。在Erdős最小重叠问题上，该检测器……

    arXiv:2612.05687v1 Announce Type: new  Abstract: Automated Discovery Systems (ADSes) search for solution artifacts that optimize a task-specific metric. They are usually compared on the score of their best artifact, which reveals little about pathologies in the search. Reading the search trace can motivate targeted fixes and explain whether a change helped. We therefore introduce the provenance hypergraph, a system-agnostic abstraction for ADS search traces. A node is a generated solution; a directed hyperedge points from a set of prior solutions to the new solution they could have influenced. On this hypergraph, we define detectors that locate and count two search pathologies: redundant rediscovery (RR), an exploration failure, and poorly grounded next steps (PGNS), an exploitation failure. We release five meta-evaluation datasets for grading detector implementations, and nanodiscover, an open re-implementation of TTT-Discover. On the Erd\H{o}s minimum overlap problem, the detector re
    
[^69]: DREP：用于多元时间序列异常检测的扩散响应与演化剖面

    DREP: Diffusion Response and Evolution Profiles for Multivariate Time Series Anomaly Detection

    [https://arxiv.org/abs/2612.05681](https://arxiv.org/abs/2612.05681)

    提出DREP框架，通过DDIM反演构建确定性扩散轨迹，并提取跨多个扩散中间状态的噪声响应剖面与演化剖面，利用中间状态的响应变化信息进行多元时间序列异常检测，突破了传统方法仅依赖最终重构误差的局限。

    

    多元时间序列异常检测（MTSAD）对于复杂系统的可靠监控至关重要。尽管扩散模型在建模复杂时间模式方面展现出强大潜力，但现有的基于扩散的方法仍然主要从最终或聚合的重构与填补误差中获取异常分数。这类面向端点的评判标准将扩散过程压缩为输出层面的差异，可能忽略中间状态中具有判别价值的响应演化过程。为解决这一局限，我们提出了 DREP，一个面向多元时间序列异常检测的扩散响应与演化剖面框架。DREP 利用 DDIM 反演构建从数据到噪声的确定性轨迹，并保留来自多个扩散状态的预测噪声响应。该方法进一步引入了保持时间戳的轨迹响应剖面和轨迹演化剖面，以刻画跨扩散状态的响应模式及其之间的变化……

    arXiv:2612.05681v1 Announce Type: new  Abstract: Multivariate time series anomaly detection (MTSAD) is essential for the reliable monitoring of complex systems. Although diffusion models have shown strong potential in modeling complex temporal patterns, existing diffusion-based methods still derive anomaly scores mainly from final or aggregated reconstruction and imputation errors. Such endpoint-oriented criteria compress the diffusion process into output discrepancies and may overlook discriminative response evolution across intermediate states. To address this limitation, we propose DREP, a Diffusion Response and Evolution Profiling framework for MTSAD. DREP uses DDIM inversion to construct deterministic trajectories from data to noise and retains predicted noise responses from multiple diffusion states. It further introduces timestamp-preserving Trajectory Response Profiles and Trajectory Evolution Profiles to characterize response patterns across diffusion states and changes betwee
    
[^70]: 尖峰-威沙特预测二次判别分析结合经验贝叶斯原型投影用于无样本类增量学习

    Spiked-Wishart Predictive QDA with Empirical-Bayes Prototype Projection for Exemplar-Free Class-Incremental Learning

    [https://arxiv.org/abs/2612.05668](https://arxiv.org/abs/2612.05668)

    提出SW-EBP，一种结合经验贝叶斯原型投影和尖峰-威沙特预测QDA的单阶段无回放解析式类增量学习分类器，克服了现有方法忽略类别协方差几何结构和稀有类别范数偏差的局限。

    

    无样本类增量学习要求在不存储过去样本的情况下顺序学习互不相交的类别。解析式持续分类器通过在固定的或首次会话自适应的视觉Transformer特征上进行闭式估计来避免灾难性遗忘。然而，现有的解析式CIL方法面临两个核心局限：同方差岭回归和原型回放分类器忽略了类别特定的协方差几何结构，并注入破坏任务顺序不变性的伪回放方差；而线性空间中的异方差分类器则失去了非线性核可分性，需要手动调整收缩参数，并受限于有限样本下稀有类别的范数偏差。我们提出尖峰-威沙特预测QDA结合经验贝叶斯原型投影（SW-EBP），这是一种单阶段、无需回放的解析式CIL分类器。在Oracle近似收缩（OAS）随机特征空间中，SW-EBP将随机矩阵理论的BBP-DGJ（L_ent）...

    arXiv:2612.05668v1 Announce Type: new  Abstract: Exemplar-free class-incremental learning (CIL) requires learning disjoint classes sequentially without storing past samples. Analytic continual classifiers avoid catastrophic forgetting via closed-form estimation on fixed or first-session-adapted Vision Transformer features. However, existing analytic CIL methods face two core limitations: homoscedastic ridge and prototype-replay classifiers ignore class-specific covariance geometry and inject pseudo-replay variance that breaks task-order invariance, while linear-space heteroscedastic classifiers forfeit nonlinear kernel separability, require manual shrinkage tuning, and suffer from finite-sample rare-class norm bias. We propose Spiked-Wishart Predictive QDA with Empirical-Bayes Prototype Projection (SW-EBP), a single-stage, replay-free analytic CIL classifier. In an Oracle Approximating Shrinkage (OAS) random-feature space, SW-EBP pairs Random-Matrix-Theory BBP-DGJ ($L_{\mathrm{ent}}$) 
    
[^71]: Thor2：基于对齐运动-力先验的力感知人形机器人全身控制

    Thor2: Force-Aware Humanoid Whole-Body Control from Aligned Motion-Force Priors

    [https://arxiv.org/abs/2612.05666](https://arxiv.org/abs/2612.05666)

    提出了力感知人形全身控制框架Thor2，通过便携式系统采集时空对齐的运动-力演示数据，结合四阶段渐进式训练与有界残差分支，使机器人能在承受外部负载的同时保持运动跟踪精度与全身平衡。

    

    执行接触密集型任务的人形机器人必须在外部负载下同时保持运动跟踪精度与全身平衡。然而，传统模仿学习依赖于缺乏同步力信息的纯运动学演示，而仿真中启发式合成的力无法捕捉真实的运动-力相位耦合，且往往会降低无负载情况下的跟踪保真度。我们提出Thor2，一个从同步运动-力演示中学习的力感知全身控制框架。该便携式数据采集系统集成VR动作捕捉与双手三轴力传感，用于记录时空对齐的全身姿态与手部作用力，这些数据经过动力学可行性缩放后，在随机手部扰动下与大规模开源动作数据混合。通过四阶段渐进式训练范式，Thor2引入有界的特征空间残差分支，以缓解混合训练过程中的表征干扰……（原文摘要在此处截断）

    arXiv:2612.05666v1 Announce Type: cross  Abstract: Humanoid robots performing contact-rich tasks must maintain motion tracking accuracy and whole-body balance under external loads. However, conventional imitation learning relies on kinematic-only demonstrations lacking synchronized forces, whereas heuristic synthetic forces in simulation fail to capture realistic motion-force phase coupling and often degrade unloaded tracking fidelity. We present Thor2, a force-aware whole-body control framework learned from synchronized motion-force demonstrations. Our portable acquisition system integrates VR motion capture with bimanual 3-axis force sensing to record spatiotemporally aligned whole-body poses and hand forces, which undergo dynamics-feasible scaling and are mixed with large-scale open-source motions under random hand perturbations. Through a four-stage progressive training paradigm, Thor2 introduces a bounded feature-space residual branch to mitigate representational interference duri
    
[^72]: HarnessTax：对编程智能体而言，运行框架究竟有多重要？

    HarnessTax: How Much Does the Harness Matter for Coding Agents?

    [https://arxiv.org/abs/2612.05657](https://arxiv.org/abs/2612.05657)

    本文首次系统量化了编程智能体运行框架的影响，发现框架选择几乎不影响模型成功率，却会显著推高成本（即“框架税”）——例如 Claude Code 的成本是 Pi 的 2.1 倍而成功率无显著差异，且仅有四个工具的 Pi 在所有基准上都处于成本-成功率帕累托前沿。

    

    每个编程智能体都在一个运行框架（harness）内驱动模型，然而对于框架究竟增加了什么、其哪些组件真正重要，我们缺乏系统性的理解。本文首次系统研究了生产级编程智能体框架及其各个组件如何影响成本与成功率，并考察了框架在何处增加成本、何时改变模型所能解决的问题范围。我们在三个生产级框架（Claude Code、Codex、Pi）与四个基准（SWE-bench Lite、Terminal-Bench 2.0 和 4.0、Terminal-Bench Science 0.1）上评估了八个模型。研究发现，对于固定的模型，框架对成功率的影响很小，但对成本的影响要大得多，我们将这一现象称为“框架税”。例如，在 Terminal-Bench 4.0 上使用 Claude Fable 5 时，Claude Code 的成本是 Pi 的 2.1 倍，而成功率在统计上没有可检测到的差异。仅拥有四个工具的 Pi 在每个基准上都处于成本-成功率帕累托前沿。模型的表现也……

    arXiv:2612.05657v1 Announce Type: new  Abstract: Every coding agent runs a model inside a $\mathit{harness}$, yet we lack a principled understanding of what the harness adds and which of its components matter. We present the first systematic study of how production coding-agent harnesses and their individual components affect cost and success rate, and examine where the harness adds cost and when it changes what a model can solve. We evaluate eight models in three production harnesses (Claude Code, Codex, Pi) on four benchmarks: SWE-bench Lite, Terminal-Bench 2.0 and 4.0, and Terminal-Bench Science 0.1. For a fixed model, the harness has little effect on success rate but a much larger effect on cost, which we call the harness tax. With Claude Fable 5 on Terminal-Bench 4.0, for example, Claude Code costs $2.1\times$ as much as Pi, with no statistically detectable gap in success rate. Pi, with only four tools, is on the cost-success Pareto frontier on every benchmark. Models also perform
    
[^73]: TensorLean：生产级 GPU 内核的形式化验证

    TensorLean: Formal Verification of Production GPU Kernels

    [https://arxiv.org/abs/2612.05654](https://arxiv.org/abs/2612.05654)

    TensorLean 是首个对生产级 GPU 内核进行形式化验证的框架，它通过在符号 happens-before 图上将编译后的 PTX 与可跨内核共享的张量级规约进行核验，保证内核在所有输入、启动配置和并发调度下的正确性。

    

    GPU 内核是现代 AI 的计算核心，然而单个正确性缺陷就可能悄无声息地破坏前沿模型和机器学习框架，使训练与推理面临风险。形式化验证有望在所有输入、启动配置和调度方案上保证正确性，但它此前从未应用于生产级 GPU 内核。我们提出了 TensorLean，这是首个对生产级 GPU 内核进行形式化验证的框架。为减少人工工作量，TensorLean 针对可在多个内核及其数千个实例之间共享的张量级规约，验证内核编译后的 PTX 代码。给定内核的 PTX，TensorLean 基于形式化的 PTX 语义构建符号 happens-before 图，以在单次运行中捕获所有有效输入、启动配置和并发调度。在该图上，它首先验证无数据竞争性和终止性，从而将并发执行化归为有限的顺序执行，随后使用推/拉模型……

    arXiv:2612.05654v1 Announce Type: cross  Abstract: GPU kernels are the computational core of modern AI, yet a single correctness bug can silently corrupt frontier models and ML frameworks, putting training and inference at risk. Formal verification promises correctness across all inputs, launch configurations, and schedules, but it has never reached production GPU kernels. We present TensorLean, the first framework to formally verify production GPU kernels. To reduce manual effort, TensorLean verifies the kernel's compiled PTX against tensor-level specifications that can be shared across kernels and their thousands of instances. Given the kernel's PTX, TensorLean builds a symbolic happens-before graph over formalized PTX semantics to capture all valid inputs, launch configurations, and concurrent schedules in a single run. On this graph, it first verifies data-race freedom and termination, thereby reducing concurrent executions to finite, sequential ones. It then uses a push/pull model
    
[^74]: 单峰、校准且感知顺序：一种面向可靠序数回归的深度架构

    Unimodal, Calibrated, and Order-Aware: A Deep Architecture for Reliable Ordinal Regression

    [https://arxiv.org/abs/2612.05653](https://arxiv.org/abs/2612.05653)

    该论文提出 UnicornNet，首次在序数回归中同时实现顺序感知、良好的概率校准与保证输出分布单峰性这三大关键特性。

    

    序数回归是一种监督机器学习技术，旨在预测具有有序可能结果集合的离散因变量的取值。该方法常常受限于一个权衡：既要尊重类别固有的顺序，又要产生校准良好的概率估计。基于最大似然的方法在校准方面通常表现良好，但它们忽略了标签的序数性质；相反，最优传输明确地对这种顺序进行建模，但会产生校准不佳的输出。为了解决这一冲突，我们提出了 UnicornNet，这是首个在保证单峰性的同时兼顾所有三个关键属性的方法：它利用最优传输（OT）损失来建模序数结构，采用一种新颖的保持精度的程序来促进良好的概率校准，并通过架构设计强制输出分布的单峰性，这是一个关键的性质。

    arXiv:2612.05653v1 Announce Type: new  Abstract: Ordinal regression is a supervised machine learning technique aimed at predicting the value of a discrete dependent variable with an ordered set of possible outcomes. It is often hindered by a trade-off between respecting the inherent order of classes and producing calibrated probability estimates. While methods based on maximum likelihood generally perform well in terms of calibration, they disregard the ordinal nature of the labels. Conversely, Optimal Transport explicitly models this order but generates poorly calibrated outputs. To resolve this conflict, we propose UnicornNet, the first approach to address all three critical properties while guaranteeing unimodality: it leverages an optimal transport (OT) loss to model the ordinal structure, employs a novel accuracy-preserving procedure that encourages well-calibrated probabilities, and incorporates an architectural design that enforces unimodality of the output distribution, a key i
    
[^75]: 基于序列与动作条件预测的生物医学自监督学习：在组织病理学中的概念验证

    Biomedical Self-Supervised Learning using Sequential and Action-Conditioned Prediction: A Proof of Concept in Histopathology

    [https://arxiv.org/abs/2612.05651](https://arxiv.org/abs/2612.05651)

    该论文提出将序列化的动作条件预测（seq-JEPA 及其变体 seq-JEPA-dense）作为生物医学成像自监督预训练的替代目标，通过在动作空间中加入缩放操作，在组织病理学图像上提升了组织分类准确率。

    

    用于生物医学成像的自监督基础模型通常采用非序列目标进行训练，这类目标要么鼓励增强裁剪图块之间的不变性，要么在有限的空间分辨率或范围内预测缺失内容。这种范式对生物医学图像而言可能存在局限，因为具有诊断意义的结构往往依赖于跨越不同空间尺度和分辨率之间的关系。我们研究了序列化的、以动作为条件的预测任务，将其作为生物医学成像的一种替代性自监督预训练目标。作为概念验证，我们将最初为自然图像开发的 seq-JEPA 适配到 256x256 像素的组织病理学图像上，通过在动作空间中扩展加入缩放操作，并提出了 seq-JEPA-dense，该方法对序列中的每一步都预测下一个表示。在相同的逐裁剪增强分布下、每种方法各运行一次的条件下，seq-JEPA-dense 提高了组织分类准确率……

    arXiv:2612.05651v1 Announce Type: cross  Abstract: Self-supervised foundation models for biomedical imaging are typically trained with non-sequential objectives that encourage invariance between augmented crops or predict missing content within a limited spatial resolution or range. This paradigm can be limiting for biomedical images, where diagnostically relevant structure often depends on relationships across widely different spatial extents and resolutions. We investigate sequential, action-conditioned prediction as an alternative self-supervised pretraining objective for biomedical imaging. As a proof of concept, we adapt seq-JEPA, originally developed for natural images, to 256x256 px histopathology images by extending its action space with zoom, and introduce seq-JEPA-dense, which predicts the next representation for every step in the sequence. Under the same per-crop augmentation distribution and with one run per method, seq-JEPA-dense improved tissue classification accuracy in 
    
[^76]: 小型VLA何时值得投入？SmolVLA与扩散策略在PushT任务上的受控研究

    When Does a Small VLA Pay Off? A Controlled Study of SmolVLA and Diffusion Policy on PushT

    [https://arxiv.org/abs/2612.05650](https://arxiv.org/abs/2612.05650)

    该受控研究表明，小型预训练VLA模型（SmolVLA）在单一狭窄任务上的价值取决于配置方式——相同训练步数下它优于从零训练的扩散策略且更省数据，但默认冻结视觉编码器的方案在噪声下脆弱且无法在相同计算量下胜过扩散策略，只有微调视觉编码器才能发挥其最大精度优势。

    

    视觉-语言-动作（VLA）模型承诺基于预训练的视觉-语言模型构建通用的机器人策略，但大多数结果来自大型GPU、大型数据集和多任务基准测试。我们探究一个小型预训练VLA在单一狭窄任务且使用消费级GPU时的价值。我们在PushT任务上比较了SmolVLA（4.5亿参数）与从零开始训练的扩散策略，在固定起始位置上进行100次评估回合，每个主要配置使用三个训练种子并进行配对显著性检验。结论取决于控制哪些变量以及每种方法如何配置。在相同训练步数下，SmolVLA明显占优（42%对10%的成功率），且所需演示数据更少。然而，其默认方案将视觉编码器保持冻结：在像素噪声下会崩溃，缺少训练指令时也会失效，且在相同训练计算量下扩散策略可与其匹敌。仅对视觉编码器进行微调使SmolVLA成为最准确的……

    arXiv:2612.05650v1 Announce Type: cross  Abstract: Vision-language-action (VLA) models promise general robot policies built on pretrained vision-language models, but most results come from large GPUs, large datasets and multi-task benchmarks. We ask what a small pretrained VLA is worth on a single narrow task with a consumer GPU. We compare SmolVLA (450M parameters) with Diffusion Policy trained from scratch on PushT, using 100 evaluation episodes on fixed start positions, three training seeds for every headline configuration and paired significance tests. The answer depends on what is held equal and on how each method is configured. At equal training steps SmolVLA wins clearly (42% vs. 10% success) and needs fewer demonstrations. Its default recipe, however, keeps the vision encoder frozen: it collapses under pixel noise and without its training instruction, and at equal training compute Diffusion Policy matches it. Adapting only the vision encoder makes SmolVLA the most accurate and 
    
[^77]: 一份记忆，三个接口：面向共享世界记忆的对齐潜在编码与容量-干扰极限

    One Memory, Three Interfaces: Aligned Latent Codes for Shared World Memory and the Capacity-Interference Limit

    [https://arxiv.org/abs/2612.05638](https://arxiv.org/abs/2612.05638)

    提出BindGram对齐潜在表示，使一份共享世界记忆可被生成、语言查询与动作三个接口共同读写（骨干网络保持冻结），并证明容量-干扰下界：低于临界编码预算时接口间干扰无法彻底消除。

    

    世界模型如今能够维护持久的、几何一致的潜在记忆，但每个使用方都会重建自己的副本：视频生成使用潜在缓存，语言查询使用渲染快照，动作策略使用token库。同一个被打开的抽屉被存储了三次，而且副本之间可能不一致。近期的“统一”模型共享的是骨干网络、注意力机制或动作词表，而非记忆本身。我们提出BindGram，这是一种对齐表示，使得同一份潜在记忆可以被生成接口、语言查询接口和动作接口读写，同时所有骨干网络保持冻结。检验方式是跨接口迁移：通过一个接口写入的记忆必须能通过另一个接口正确读取。两个结果界定了这何时可行。容量-干扰下界表明，在低于临界编码预算时，任何编码器都无法将三个接口的失真同时降为零；干扰只能被转移，无法被消除。迁移界表明……（原文摘要在此处截断）

    arXiv:2612.05638v1 Announce Type: cross  Abstract: World models now keep persistent, geometry-consistent latent memory, but each consumer rebuilds its own copy: a latent cache for video generation, a rendered snapshot for language queries, a token bank for action policies. The same opened drawer is stored three times, and the copies can disagree. Recent "unified" models share a backbone, attention or an action vocabulary, not the memory itself. We propose BindGram, an alignment representation that makes one latent memory readable and writable by a generative, a language-query and an action interface while every backbone stays frozen. The test is cross-interface transfer: memory written through one interface must be read correctly through another. Two results delimit when this is possible. A capacity-interference lower bound shows that below a critical code budget no encoder can drive all three interface distortions to zero; interference is moved, never removed. A transfer bound shows t
    
[^78]: FirePFN：用于扩展表格型先验数据拟合网络（PFN）的快速上下文表示编码

    FirePFN: Fast In-Context Representation Encoding For Scaling Tabular PFNs

    [https://arxiv.org/abs/2612.05628](https://arxiv.org/abs/2612.05628)

    FirePFN是首个在训练数据规模上线性扩展的最先进开源表格基础模型，仅通过合成数据预训练即可在与现有方案性能相当的情况下实现最低的端到端推理时间，并支持高达4.5亿行训练数据。

    

    表格基础模型（TFM）在预测型表格机器学习（ML）任务上已在很大程度上取代了提升树。然而，其预测性能的提升伴随着更慢的推理时间，限制了其向更大数据集扩展的能力。大多数为缓解这一问题而提出的方法都未能解决其根本原因，即底层Transformer带来的关于行数的二次复杂度。与此同时，那些处理行级复杂度的方法则会遭受显著的性能下降。本文提出了FirePFN，这是第一个在训练数据规模上呈线性扩展的最先进开源表格基础模型。FirePFN仅在合成数据上进行预训练，其性能与TabICLv2或LightPFN等替代方案相比具有竞争力，同时实现了最低的端到端推理时间，并可扩展至多达4.5亿训练行的数据集。FirePFN在主要表格基准测试（TabArena、TALENT、Beyond等）上处于帕累托最优前沿。

    arXiv:2612.05628v1 Announce Type: new  Abstract: Tabular foundation models (TFMs) have largely superseded boosted trees on predictive tabular machine learning (ML) tasks. However, their improved predictive performance has come with slower inference times, limiting their scalability to larger datasets. Most proposed approaches to mitigate this issue fail to address its root cause, i.e., the underlying transformer-induced quadratic complexity in the number of rows. Meanwhile, those that tackle row-wise complexity suffer a significant performance drop. This paper introduces FirePFN, the first state-of-the-art open-source TFM that scales linearly in the size of training data. Pre-trained solely on synthetic data, FirePFN performs competitively with alternatives such as TabICLv2 or LightPFN, while yielding the lowest end-to-end inference times and scaling to datasets of up to 450M training rows. FirePFN lands on the Pareto-optimality front of major tabular benchmarks: TabArena, TALENT, Beyo
    
[^79]: 张量列车重要性采样用于随机反应网络稀有事件概率的无偏估计

    Tensor Train Importance Sampling for Unbiased Estimation of Rare Event Probabilities for Stochastic Reaction Networks

    [https://arxiv.org/abs/2612.05598](https://arxiv.org/abs/2612.05598)

    该论文将稀有事件估计的方差缩减转化为随机最优控制问题，借助Kolmogorov后向方程与低秩张量列车近似构建近乎最优的重要性采样倾向速率，在保证估计量无偏的前提下高效估计随机反应网络的稀有事件概率。

    

    我们研究随机反应网络的稀有事件估计问题，在此类问题中，由于底层随机变量具有较高的相对方差，标准蒙特卡洛模拟的效率变得低下。我们将方差缩减问题表述为一个随机最优控制问题，并利用其线性Kolmogorov后向方程表示来构建近乎最优的重要性采样倾向速率。高维值函数在截断状态空间上以低秩张量列车格式进行离线近似，而前向轨迹则在与似然比中使用的相同受控倾向速率下通过随机模拟算法进行模拟。因此，张量列车截断虽然会影响测度变换的效率，但最终的重要性采样估计量仍然保持无偏。我们提供了将后向方程求解精度与由此产生的方差相关联的误差分析。数值结果表明...

    arXiv:2612.05598v1 Announce Type: cross  Abstract: We consider rare-event estimation for stochastic reaction networks, where standard Monte Carlo simulation becomes inefficient due to high relative variance of the underlying random variable. We formulate variance reduction as a stochastic optimal control problem and use its linear Kolmogorov backward equation representation to construct near-optimal importance sampling propensities. The high-dimensional value function is approximated offline in low-rank tensor train format on a truncated state space, while the forward trajectories are simulated with the stochastic simulation algorithm under the same controlled propensities used in the likelihood ratio. Consequently, tensor train truncation affects the efficiency of the change of measure, but the final importance sampling estimator remains unbiased. We provide an error analysis relating the accuracy of the backward equation solution with the resulting variance. Numerical results show su
    
[^80]: 调优调优器：AutoRL的超-超参数敏感性

    Tuning the Tuner: The Hyper-Hyperparameter Sensitivity of AutoRL

    [https://arxiv.org/abs/2612.05591](https://arxiv.org/abs/2612.05591)

    该研究首次实证发现AutoRL算法本身也存在超-超参数敏感性：SMAC3结合Hyperband调优PPO虽然降低了超参数敏感性，但付出巨大计算成本，且性能甚至不及64个随机PPO配置中的最优者。

    

    经过恰当调优的超参数对于强化学习算法的良好表现至关重要，这也限制了它们在现实世界应用中的使用。AutoRL（自动化强化学习）旨在通过将强化学习问题嵌套在外层优化循环中来解决这一问题，其中黑盒优化器负责调优强化学习算法的超参数，而AutoRL算法自身的超参数（即超-超参数）则保持固定。我们提供了首个关于AutoRL算法对其超-超参数敏感性的实证研究。我们的结果表明，用于调优PPO的SMAC3结合Hyperband对其超-超参数是敏感的，尽管这种敏感性低于PPO对其自身超参数的敏感性，且这种敏感性的降低伴随着巨大的计算成本。在逐环境调优性能方面，SMAC3结合Hyperband的表现不及64个随机PPO配置中的最优者，这表明对于这一组合而言，敏感性的降低可能并不值得。

    arXiv:2612.05591v1 Announce Type: new  Abstract: Properly tuned hyperparameters are critical for reinforcement learning algorithms to perform well, limiting their use in real-world applications. AutoRL aims to address this by nesting the reinforcement learning problem within an outer optimization loop, where a black-box optimizer tunes the reinforcement learning algorithm's hyperparameters leaving the AutoRL algorithm's hyperparameters (hyper-hyperparameters) fixed. We provide the first empirical study of an AutoRL algorithm's sensitivity with respect to its hyper-hyperparameters. Our results demonstrate that SMAC3 with Hyperband, used to tune PPO, is sensitive to its hyper-hyperparameters, albeit less so than PPO is to its hyperparameters, and this reduction comes at a significant computational cost. On per-environment tuned performance, SMAC3 with Hyperband falls short of the best of 64 random PPO configurations, suggesting that for this pairing the reduction in sensitivity may not j
    
[^81]: CaliPath：面向持续学习的因果校准共享与路由路径

    CaliPath: Causally Calibrated Shared and Routed Pathways for Continual Learning

    [https://arxiv.org/abs/2612.05589](https://arxiv.org/abs/2612.05589)

    提出CaliPath框架，通过因果不变知识校准在背景交换下校准协方差并严格保持判别子空间的统计性质（零协方差膨胀与Fisher比率保持），结合冻结统计记忆与路由路径，实现持续视觉识别中的知识保留与域适应。

    

    持续视觉识别必须在适应域偏移和重复出现的类别组的同时，在异构特征空间中保留知识。我们提出CaliPath（因果校准的共享与路由路径），它集成了冻结的统计记忆、持续更新的共享路径、低秩库和局部专家。其因果不变知识校准（CIKC）在背景交换下强制类判别坐标保持一致，随后将成对干预的二阶矩投影至背景随机化类均值张成空间之外，以校准协方差，并利用合成特征对齐分类器。我们在受保护子空间内证明了零协方差膨胀和Fisher比率保持的性质，并通过Woodbury恒等式实现了精确的统计分类器评估。在推理阶段，冻结的参考为归一化的、依赖可靠性的记忆融合提供各库的概率质量。局部专家…（摘要在此处截断）

    arXiv:2612.05589v1 Announce Type: cross  Abstract: Continual visual recognition must accommodate domain shifts and recurring class groups while retaining knowledge across heterogeneous feature spaces. We propose CaliPath (Causally Calibrated Shared and Routed Pathways), which integrates frozen statistical memory, a continually updated shared pathway, low-rank banks, and local experts. Its causal invariant knowledge calibration (CIKC) enforces consistency of class-discriminative coordinates under background swaps, then projects paired-intervention second moments off the span of background-randomized class means to calibrate covariances and align a classifier using synthetic features. We establish zero covariance inflation and Fisher-ratio preservation within the protected subspace, and enable exact statistical classifier evaluation through Woodbury identities. At inference, the frozen reference supplies bank probability masses for normalized, reliability-dependent memory fusion. Local e
    
[^82]: 面向半监督非参数估计与推断的扩散表示学习

    Diffusion Representation Learning for Semi-Supervised Nonparametric Estimation and Inference

    [https://arxiv.org/abs/2612.05571](https://arxiv.org/abs/2612.05571)

    提出一种半监督扩散表示学习框架，将表示学习与条件响应建模分离，并建立了非渐近误差界，支持条件均值、分布与分位数估计以及预测区间构建。

    

    在这项工作中，我们研究如何从大量高维协变量中学习低维表示，以在标注数据有限的情况下进行统计估计与推断。我们提出了一种半监督扩散框架，将表示学习与条件响应建模分离开来。该框架首先通过扩散模型从无标注协变量中学习表示，然后在标注数据上拟合条件响应扩散模型。所拟合的模型支持条件均值估计，并且对于标量响应，还支持分布与分位数估计以及预测区间的构建。在所述条件下，我们为期望联合超额损失和正交对齐后的期望平方编码误差建立了非渐近界，两者的阶均为 $\widetilde{\mathcal{O}}(N^{-\beta_I/(d_W+\beta_I)})$。我们进一步将该编码误差传播至所拟合的条件响应分布中，从而得到期望平方误差界。

    arXiv:2612.05571v1 Announce Type: cross  Abstract: In this work, we study low dimensional representation learning from abundant high dimensional covariates for statistical estimation and inference with limited labeled data. We propose a diffusion semi-supervised framework that separates representation learning from conditional response modeling. It learns a representation from unlabeled covariates through a diffusion model, then fits a conditional response diffusion model to labeled data. The fitted model supports conditional mean estimation and, for scalar responses, distribution and quantile estimation and prediction interval construction. Under the stated conditions, we establish nonasymptotic bounds for the expected joint excess loss and the expected squared encoder error after orthogonal alignment, both of order $\widetilde{\mathcal{O}}(N^{-\beta_I/(d_W+\beta_I)})$. We propagate this encoding error through the fitted conditional response law to obtain expected squared error bounds
    
[^83]: 在线主动测试：面向数据流中无偏风险估计的自适应重要性采样方法

    Online Active Testing: Adaptive Importance Sampling for Unbiased Risk Estimation in Data Streams

    [https://arxiv.org/abs/2612.05567](https://arxiv.org/abs/2612.05567)

    提出在线主动测试（OAT）框架，通过自适应重要性采样在无法存储数据的流式环境中实现无偏的模型风险在线估计，并建立了偏差界与一致性等新理论保证。

    

    我们研究在流式环境（数据顺序到达）中，在有限标注预算下评估机器学习模型的问题。这一设置对于嵌入式和持续部署的系统尤为关键，例如自动驾驶或计算机辅助诊断，在这些场景中模型必须在线可靠地评估自身性能。我们关注一个受限的在线设置，其中标注决策必须立即做出，且数据无法存储。我们提出了一种在线主动测试（OAT）框架，该框架基于自适应重要性采样估计器，可为回归和分类任务提供无偏的风险估计。尽管重要性采样在基于池的设置中已被广泛研究，但我们为完全在线设置建立了新的理论基础，包括偏差界和一致性保证。我们推导出一种最优采样策略，以最小化估计器的方差……

    arXiv:2612.05567v1 Announce Type: new  Abstract: We address the problem of evaluating machine learning models under a limited labelling budget in streaming environments, where data arrive sequentially. This setting is particularly critical for embedded and continuously deployed systems, such as autonomous driving or computer-aided diagnosis, where models must reliably assess their own performance online. We focus on a constrained online setting, where labelling decisions must be made immediately, and data cannot be stored. We introduce an online active testing (OAT) framework based on an adaptive importance sampling estimator that provides unbiased risk estimation for both regression and classification tasks. While importance sampling has been extensively studied in pool-based settings, we establish novel theoretical ground for the fully online setting, including deviation bounds and consistency guarantees. We derive an optimal sampling strategy in order to minimise the estimator's var
    
[^84]: PyTorch中树的插入式张量表示

    Insertable Tensor Representations for Trees in PyTorch

    [https://arxiv.org/abs/2612.05561](https://arxiv.org/abs/2612.05561)

    该论文提出了ITTR——一种用PyTorch张量表示一阶公式（树结构）的方法，开发了无需Python循环的专属API，并展示了其在基于饱和的定理证明中的应用。

    

    我们提出了面向树的插入式张量表示，这是一种用PyTorch张量来表示一阶公式的方法。我们利用PyTorch的优势为ITTR对象开发了专属API，避免了使用Python循环。我们还概述了ITTR在基于饱和的定理证明中的一种应用。

    arXiv:2612.05561v1 Announce Type: cross  Abstract: We propose InserTable Tensor Representations (ITTR) for Trees, which are a representation of first-order formulas in terms of PyTorch tensors. We take advantage of PyTorch to develop our own API for ITTR objects which avoids the use of pythonic loops. We sketch an application of ITTR to saturation based theorem proving.
    
[^85]: 以宽度换深度：浅层神经网络向深窄网络的精确与近似串行化，并扩展至卷积架构

    Trading Width for Depth: Exact and Approximate Serialization of Shallow Neural Networks into Deep Narrow Networks, with an Extension to Convolutional Architectures

    [https://arxiv.org/abs/2612.05557](https://arxiv.org/abs/2612.05557)

    该论文提出了一种串行化构造方法，可将训练好的宽浅神经网络精确（ReLU 情形下在全空间等价、宽度为 ⌈N/L⌉+2d+2K）或以误差 ε 近似地转换为更深更窄且计算相同函数的网络，并将该理论推广到卷积网络，给出了常数与图像分辨率无关的定量定理。

    

    我们研究如何将一个训练好的宽而浅的神经网络转换为一个更深、更窄的网络，使其能精确地或以规定的一致误差 ε 计算相同的函数。该构造将浅层网络的 N 个隐藏单元划分为 L 个块，在深网络的每一层计算其中一个块，通过专用通道将输入向前传递，并在其他通道中累加部分输出和。对于 ReLU 激活函数，该变换在整个 R^d 上是精确的，所得网络宽度为 ⌈N/L⌉+2d+2K，其中 d 和 K 分别为输入和输出维度。我们将该理论推广到卷积神经网络。这一研究的最终成果是关于具有光滑激活函数的卷积网络的定量定理，其中通过一个额外的掩码通道消除了零填充造成的边界障碍，且所有常数均与图像分辨率无关。数值实验……（原文摘要此处被截断）

    arXiv:2612.05557v1 Announce Type: new  Abstract: We study how a trained shallow and wide neural network can be transformed into a deeper and narrower network that computes the same function, either exactly or up to a prescribed uniform error~$\varepsilon$. The construction partitions the $N$ hidden units of the shallow network into $L$ blocks, evaluates one block per layer of the deep network, carries the input forward through dedicated channels and accumulates the partial output sums in further channels. For the ReLU activation the transformation is exact on all of $\R^d$ and yields width $\lceil N/L\rceil+2d+2K$, where $d$ and $K$ are the input and output dimensions. We transfer the theory to convolutional neural networks. The development culminates in a quantitative theorem for convolutional networks with smooth activations, in which an additional mask channel removes a boundary obstruction caused by zero padding and all constants are independent of the image resolution. Numerical e
    
[^86]: 从量子子空间编码中读取方向信息

    Reading Orientation from Quantum Subspace Encodings

    [https://arxiv.org/abs/2612.05547](https://arxiv.org/abs/2612.05547)

    本文证明量子子空间编码（Plücker坐标编码）天然丢失子空间的方向信息，并系统刻画了哪些读取方法可以恢复方向——仅使用反演偶特征（包括所有成对Plücker坐标和可测量概率）的分类器期望准确率恰好为1/2（随机水平）。

    

    Grassmann流形特征通过一组 k 个向量所张成的子空间来表示这组向量，并被应用于机器学习中。在量子计算机上，该子空间可以编码为一个 k 费米子态，其振幅即为该子空间的 Plücker 坐标，且可用 O(k²r) 个 Givens 旋转来制备。这种编码丢失了子空间的方向信息：张成同一子空间但方向相反的两组向量（例如三个向量的情形下，V 与 -V）所得到的量子态仅相差一个全局相位，因此对单个量子态的任何测量都无法区分它们。本文研究哪些读取方法能够恢复方向信息，以及其代价是什么。我们报告了四个结果。第一，如果输入分布在 V ↦ -V 变换下是对称的，且标签在该变换下改变符号，那么任何仅使用反演偶特征的分类器的期望准确率恰好为 1/2；这些特征包括所有成对（k=2）的 Plücker 坐标以及所有可测量的概率。

    arXiv:2612.05547v1 Announce Type: cross  Abstract: Grassmann manifold features represent a set of $k$ vectors by the subspace they span and are used in machine learning. On a quantum computer this subspace can be encoded as a $k$-fermion state whose amplitudes are its Pl\"ucker coordinates, prepared with $O(k^2 r)$ Givens rotations. The encoding loses the orientation of the subspace: two sets of vectors that span the same subspace with opposite orientation (for example $V$ and $-V$ for three vectors) give states that differ only by a global phase, so no measurement on a single state can tell them apart. We ask which readout procedures can recover the orientation and at what cost. We report four results. First, if the input distribution is symmetric under $V \mapsto -V$ and the label flips sign under it, any classifier using only inversion-even features has expected accuracy exactly $1/2$; these include all pairwise ($k=2$) Pl\"ucker coordinates and all measured probabilities. A 21-para
    
[^87]: 实现变异性使Sepsis-3成为临床数据早期AI预测中不一致的测量模型

    Implementation Variability Makes Sepsis-3 an Inconsistent Measuring Model for Early AI Prediction on Clinical Data

    [https://arxiv.org/abs/2612.05538](https://arxiv.org/abs/2612.05538)

    论文揭示了Sepsis-3脓毒症共识定义中疑似感染、器官功能障碍和发病时间等衍生测量函数存在的实现变异性，导致基于该定义标签训练的AI早期预测模型显著劣于专家标签训练的模型（最多相差18个AUROC和13个F1点）。

    

    电子健康记录（EHR）使AI辅助的早期疾病预测成为可能。大多数方法将共识定义应用于未来的临床数值，并训练模型从较早的观察中预测由此产生的标签。以Sepsis-3（脓毒症-3）为例，我们展示了测量变异性限制了基于共识的方法。我们区分了基础临床测量中的变异性与衍生测量函数中的实现变异性，后者包括疑似感染（SI）、器官功能障碍（OD）和脓毒症发病。通过对定义间比较进行的方差分量分析，我们发现疑似感染是变异性的主要贡献因素，其次是脓毒症发病和器官功能障碍。在将Sepsis-3的不同实现与特定机构的专家标签进行比较时，也出现了类似的模式。这种分歧进一步传播到机器学习任务中：基于Sepsis-3标签训练的模型与专家标签训练的模型相比表现明显较差，与真实标签相比性能差距高达18个AUROC点和13个F1点。

    arXiv:2612.05538v1 Announce Type: new  Abstract: Electronic health records (EHRs) have enabled AI-assisted early disease prediction. Most approaches apply consensus definitions to future clinical values and train models to predict the resulting labels from earlier observations. Using Sepsis-3 as example, we show that measurement variability limits consensus-based approaches. We distinguish variability in fundamental clinical measurements from implementation variability in derived measurement functions, including suspected infection (SI), organ dysfunction (OD), and sepsis onset. A variance component analysis of an inter-definition comparison identifies SI as primary contributor, followed by sepsis onset and OD. Similar patterns emerge when comparing Sepsis-3 implementations with site-specific expert labels. This disagreement propagates to machine learning: models trained on Sepsis-3 labels significantly underperform expert-trained models by up to 18 AUROC and 13 F1 points against groun
    
[^88]: 语言模型电路在更高学习率下使用更少的神经元

    Language Model Circuits Use Fewer Neurons at Higher Learning Rates

    [https://arxiv.org/abs/2612.05505](https://arxiv.org/abs/2612.05505)

    更高的学习率会使语言模型电路更小——完成语法任务所需的必要且充分的MLP神经元数量大致与学习率成反比，在1.53亿参数模型中学习率提高16倍使每条规则所需神经元从154个降至6个，且在达到相同损失时更高的学习率仍给出小2.7倍的电路。

    

    电路规模常常在不同规模、不同系列的模型之间进行比较。这些模型在训练方式上也各不相同，而仅训练配方本身会在多大程度上改变电路的测量规模，目前尚不清楚。我们训练了35个三种规模的Llama风格模型，参数量从9000万到3.71亿，同一规模内的模型之间仅在峰值学习率和随机种子上有所不同。针对三条语法规则，我们统计了在决定性token位置上，既必要又足以支撑一半行为的最少量按归因排序的MLP神经元。这一神经元数量大致与学习率成反比下降，并且在我们最大的模型中比最小的模型中下降得更快。在1.53亿参数规模下，学习率提高16倍会使神经元数量减少25倍，从每条规则平均154个神经元降至6个。在该规模下，两个学习率达到了相同的损失，而更高的学习率给出的神经元数量要少2.7倍。当改用学习到的掩码对神经元进行排序时，这一数量仍然……

    arXiv:2612.05505v1 Announce Type: cross  Abstract: Circuit sizes are often compared across models of different scales and families. These models also differ in how they were trained, and it is not known how much the training recipe alone changes a circuit's measured size. We train 35 Llama-style models at three sizes, from 90M to 371M parameters, which differ within a size only in the peak learning rate and the seed. For three grammatical rules, we count the fewest attribution-ranked MLP neurons at the deciding token that are both necessary and sufficient for half of the behavior. This neuron count falls roughly in inverse proportion to the learning rate, and faster in our largest models than in our smallest. At 153M parameters, a 16-fold rise in the learning rate cuts it 25-fold, from an average of 154 neurons per rule to 6. There, two learning rates reach the same loss, and the higher one gives a count 2.7 times smaller. When a learned mask ranks the neurons instead, the count still 
    
[^89]: 理解Dropout在深度回声状态网络中的作用

    Understanding the Role of Dropout in Deep Echo State Networks

    [https://arxiv.org/abs/2612.05500](https://arxiv.org/abs/2612.05500)

    该论文首次为深度回声状态网络形式化了Dropout框架，推导出兼具特征预处理与自适应方差惩罚功能的闭式读出解，并探索了从固定比率到基于冗余度指标动态校准的多种Dropout策略。

    

    深度回声状态网络利用层次化表示来高效捕捉多个时间尺度。然而，我们证明了随机非线性映射的顺序应用会累积共线特征，恶化读出层的条件数，并放大估计器的方差。基于岭回归的深度回声状态网络标准闭式解无法解决这些由深度引起的特征相关性。为了解决这一问题，我们形式化了首个针对深度回声状态网络的Dropout框架。我们推导出了一个闭式读出解，它既可以充当特征预处理器，又可以充当自适应的方差惩罚项。我们探索了多种Dropout策略，从传统的固定比率到基于层内和层间线性冗余度与互信息冗余度指标动态校准的比率。在受控基准上的大量评估表明，在更深层中增加Dropout比率（摘要原文在此处截断）

    arXiv:2612.05500v1 Announce Type: cross  Abstract: Deep Echo State Networks (Deep ESNs) leverage hierarchical representations to capture multiple temporal scales efficiently. However, we show that the sequential application of randomized nonlinear mappings accumulates collinear features, deteriorates the condition number of the readout, and amplifies estimator variance. The standard closed form solution of Deep ESNs based on ridge regression fails to address these depth induced correlations. To address this, we formalize the first dropout framework for Deep ESNs. We derive a closed-form readout solution that acts as both a feature preconditioner and an adaptive variance penalty. We explore various dropout strategies, ranging from conventional fixed rates to dynamically calibrated rates based on linear and mutual information redundancy metrics at both intra layer and inter layer levels. Extensive evaluations on controlled benchmarks reveal that increasing the dropout rate in deeper laye
    
[^90]: 利用神经网络求解受随机扰动影响的优化与最优控制问题的研究

    Contributions to solving optimization and optimal control problems subject to stochastic disturbances using neural networks

    [https://arxiv.org/abs/2612.05493](https://arxiv.org/abs/2612.05493)

    该论文提出利用神经动力学递归神经网络和物理信息神经网络求解不确定性条件下的优化与最优控制问题，并提供了全局收敛到最优解的理论保证。

    

    本论文开发了在不确定性条件下求解优化与最优控制问题的方法。论文比较了求解机会约束最优控制的直接方法与间接方法，并使用Copula函数来刻画不确定参数之间的相关性。论文还利用Karush-Kuhn-Tucker（KKT）条件推导出基于常微分方程（ODE）的优化问题求解器。论文提出了一种由递归神经网络构成的神经动力学双联系统，用于求解分布鲁棒的联合机会约束几何优化问题，并提供了收敛到最优解的全局收敛性理论保证。物理信息神经网络被用于求解初值问题和两点边值问题，并在通过对偏微分方程进行空间离散化所得到的高维ODE系统上，对其计算效率进行了数值评估。

    arXiv:2612.05493v1 Announce Type: cross  Abstract: This thesis develops methods for solving optimization and optimal control problems under uncertainty. It compares direct and indirect methods for chance-constrained optimal control, using copulas to capture dependence among uncertain parameters. It also uses the Karush-Kuhn-Tucker conditions to derive solvers for optimization problems based on ordinary differential equations (ODEs).   A neurodynamic duplex of recurrent neural networks solves distributionally robust joint chance-constrained geometric optimization problems, with theoretical guarantees of global convergence to an optimal solution. Physics-informed neural networks are used to solve initial-value and two-point boundary-value problems. Their computational efficiency is evaluated numerically on high-dimensional ODE systems obtained by spatially discretizing partial differential equations.
    
[^91]: 相似却更宜分离：面向通用持续学习的可路由与专业化CLIP专家学习

    Similar yet Better Apart: Learning Routable and Specialized CLIP Experts for General Continual Learning

    [https://arxiv.org/abs/2612.05488](https://arxiv.org/abs/2612.05488)

    该论文揭示了通用持续学习中组织专家时存在的内在“可路由性-专业化”权衡困境（相似类别易路由难专业化、多样化类别易专业化难路由），并提出MOSAIC方法，通过类别亲和度对专业化的CLIP专家进行映射与组织，以同时实现专家的可路由性与专业化。

    

    预训练视觉-语言模型在明确定义的任务会话下已展现出强大的持续适应能力，然而现实世界的数据往往以不断演化的在线数据流形式到来。在通用持续学习中，模糊的任务边界和不可用的任务身份使得专业化专家的组织与路由尤为具有挑战性。现有方法通常围绕时间会话来组织专家，尽管某个类别何时出现并不一定表明它属于何处。一种自然的替代方案是将相似类别分组在一起，但我们的实证研究揭示了一个反直觉的困境：相似类别使专家易于路由但难以专业化，而多样化的类别使专家易于专业化却难以路由。这揭示了一种内在的可路由性与专业化之间的权衡。在这项工作中，我们提出了MOSAIC，一种通过类别亲和性和类间（关系）对专业化专家进行映射与组织的创新方法……

    arXiv:2612.05488v1 Announce Type: cross  Abstract: Pretrained vision-language models have shown strong continual adaptation under well-defined task sessions, yet real-world data often arrive as evolving online streams. In general continual learning, blurry task boundaries and unavailable task identities make the organization and routing of specialized experts particularly challenging. Existing methods commonly organize experts around temporal sessions, even though when a class appears does not necessarily indicate where it belongs. A natural alternative is to group similar classes together, but our empirical study reveals a counterintuitive dilemma: similar classes make an expert easy to route but hard to specialize, whereas diverse classes make it easy to specialize but hard to route. This exposes an intrinsic routability-specialization trade-off. In this work, we propose MOSAIC, an innovative approach for the Mapping and Organization of Specialized experts via Affinity and Inter-clas
    
[^92]: 词表的代价：时间序列标记化的有限样本定律

    The Price of a Vocabulary: Finite-Sample Laws for Time-Series Tokenization

    [https://arxiv.org/abs/2612.05476](https://arxiv.org/abs/2612.05476)

    该论文建立了时间序列标记化的有限样本理论，证明最优词表大小应随样本量按 B* ≍ n^{1/(d+2)} 缩放（其中 d 为上下文流的占用维度），并将输入分辨率与输出分辨率的代价分开定价。

    

    标记化时间序列基础模型在序列建模之前将连续值量化为有限词表。我们发展了一套有限样本理论来回答词表应该有多大的问题，并将输入分辨率（读取历史数据的精细程度）与输出分辨率（陈述预测的精细程度）区分开来。核心难点在于，词表还会将训练样本划分到离散上下文中：最坏情况分析需要对每个可表示的上下文计费，但实际序列只占据其中很小且分布不均匀的一部分。我们的 Wasserstein 风险界转而根据占用率（即每个上下文实际出现的频率）计费，并给出了与之速率匹配的下界；通过在估计误差与量化失真之间取得平衡，对于固定范围的标量网格，我们得到了词表缩放定律 B* ≍ n^{1/(d+2)}，其中 d 是上下文流的占用维度。第二个定理为输出侧定价：预留固定先验质量预算的估计器……（原文摘要在此处截断）

    arXiv:2612.05476v1 Announce Type: new  Abstract: Tokenized time-series foundation models quantize continuous values into a finite vocabulary before sequence modeling. We develop a finite-sample theory of how large that vocabulary should be, separating input resolution (how finely history is read) from output resolution (how finely forecasts are stated). The central difficulty is that the vocabulary also partitions the training sample across discrete contexts: a worst-case analysis charges for every representable context, yet real series occupy only a small, nonuniform fraction. Our Wasserstein risk bound charges instead for occupancy -- how often each context actually occurs -- with rate-matching lower bounds, and balancing estimation against distortion yields, for fixed-range scalar grids, the vocabulary scaling law $B^* \asymp n^{1/(d+2)}$, where $d$ is the occupancy dimension of the context stream. A second theorem prices the output side: estimators that reserve a fixed prior mass o
    
[^93]: 从冻结的视频扩散Transformer中读取点轨迹

    Reading Point Tracks from Frozen Video Diffusion Transformers

    [https://arxiv.org/abs/2612.05472](https://arxiv.org/abs/2612.05472)

    该论文提出一种无需训练的读取头设计，通过融合置信度加权注意力、双线性采样、局部位置解码与可见性估计，直接从冻结的视频扩散Transformer中读取点轨迹，在TAP-Vid基准上大幅超越HeFT等方法的跟踪性能。

    

    我们证明，读取头的设计能够显著提升从冻结视频扩散Transformer中进行点跟踪的性能，而无需训练专门的跟踪网络。我们的读取方案将置信度加权注意力头、双线性源采样、局部位置解码和可见性估计组合在一个Transformer块中。所有设置仅在20个带标注的合成片段上选定，并无改动地迁移到真实视频。CogVideoX-2B在TAP-Vid DAVIS上达到45.21的平均Jaccard（AJ），在Kinetics上达到44.00。使用官方TAP-Vid首次查询指标，在相同的视频、查询和检查点上评估已发布的HeFT，确立了CogVideoX和Wan在两个基准上的性能优势，包括在Kinetics上分别提升+18.62和+12.77 AJ。在两种骨干网络上的受控消融实验揭示了定位性能提升的原因：双线性源采样与局部解码相互增强，且局部解码的大部分增益来自对token中心之间位置的预测。

    arXiv:2612.05472v1 Announce Type: cross  Abstract: We show that readout design substantially improves point tracking from frozen video diffusion transformers, without training a tracking network. Our readout combines confidence-weighted attention heads, bilinear source sampling, local position decoding and visibility estimation from one transformer block. All settings are selected on 20 labelled synthetic clips and transferred unchanged to real videos. CogVideoX-2B reaches 45.21 average Jaccard (AJ) on TAP-Vid DAVIS and 44.00 on Kinetics. Evaluating released HeFT on the same videos, queries and checkpoints with the official TAP-Vid first-query metric establishes gains on both benchmarks for CogVideoX and Wan, including +18.62 and +12.77 AJ on Kinetics. Controlled ablations on both backbones show why localisation improves: bilinear source sampling and local decoding reinforce each other, and most of the local-decoding gain comes from predicting positions between token centres. On CogVid
    
[^94]: 亚二次时间下的极小化极大最优核两样本检验

    Minimax-Optimal Kernel Two-sample Testing in Sub-quadratic Time

    [https://arxiv.org/abs/2612.05470](https://arxiv.org/abs/2612.05470)

    该论文提出了一种亚二次时间的近似MMD两样本检验方法，借助快速核密度估计与指数收敛梯形法则将全对核求和转化为树状数组前缀和查询，在最少的分布假设下实现极小化极大率最优的检验功效。

    

    基于最大均值差异（MMD）的核两样本检验被广泛使用，但标准的二次时间MMD统计量需要评估Θ(N²)个核对，其中N为合并样本量。为缓解这一问题，已有若干亚二次时间的近似MMD检验方法被提出，但现有方法要么牺牲检验功效，要么需要附加额外的分布约束才能达到与二次时间MMD检验相当的功效。受此研究空白的启发，我们提出了一种亚二次时间的计算方法来近似MMD检验，在最小的分布假设下达到极小化极大率最优的检验功效。基于快速核密度估计以及数值分析中指数收敛的梯形法则的思想，我们的近似方法将全对核求和简化为快速的树状数组（Fenwick树）前缀和查询。对于固定维度，这为乘积核……

    arXiv:2612.05470v1 Announce Type: cross  Abstract: Kernel two-sample tests based on Maximum Mean Discrepancy (MMD) are widely used, but the standard quadratic time MMD statistic requires evaluating $\Theta(N^2)$ kernel pairs where $N$ is the pooled sample size. Several subquadratic-time approximated MMD tests have been proposed to alleviate this issue, but the existing methods either compromise the test power or assume additional distributional constraints to achieve power comparable to the quadratic-time MMD test.   Motivated by this gap, we propose a sub-quadratic time computational method to approximate the MMD test, achieving minimax rate-optimal power with minimal distributional assumptions. Building on ideas in fast kernel density estimation and exponentially convergent trapezoidal rule in numerical analysis, our approximation reduces all-pairs kernel summation to fast Fenwick-tree prefix-sum queries.   For fixed dimension, this yields subquadratic-time algorithms for product ker
    
[^95]: 可观测对齐学习：分布与动力学约束下的估计

    Observable-Aligned Learning: Estimation Under Distributional and Dynamical Constraints

    [https://arxiv.org/abs/2612.05448](https://arxiv.org/abs/2612.05448)

    提出可观测对齐学习（OAL）框架，通过在代理状态律或过程律下评估可观测量来选择描述子，并给出在分布与动力学约束下认证改进优于历史目标估计的条件。

    

    代理模型可能将高频分配给错误的弹性链，却仍能重现超过阈值的比例。弛豫曲线依赖于涨落的顺序。我们的估计器在代理状态律或过程律下评估任一可观测量。可观测对齐学习（OAL）从给定的描述子构造该规律。广义OAL利用在不提供实例对应关系的情况下所获得的环境对齐目标样本，并在各验证环境中保持每个映射固定，来比较候选描述子。我们给出了认证条件，即使在多个表示仍然合理的情况下，也能证明其优于仅基于历史目标的估计。在红酒质量数据上，描述子选择的表现优于符号选择和目标历史；在滚动自行车租赁数据上，目标历史给出了更小的分布误差；在模拟链中，针对阈值概率的筛选比针对完整分布的筛选产生了更小的阈值误差。

    arXiv:2612.05448v1 Announce Type: new  Abstract: A surrogate can assign high frequencies to the wrong elastic chains and still reproduce the fraction above a threshold. A relaxation curve depends on the order of fluctuations. Our estimator evaluates either observable under a surrogate state or process law. Observable-Aligned Learning (OAL) constructs this law from a given descriptor. Generalized OAL compares candidate descriptors using environment-aligned target samples supplied without instance links, holding each map fixed across validation environments. We give conditions for certifying improvement over a historical target-only estimate even when several representations remain plausible. Descriptor selection improved on both sign selection and target history for red wine quality. Target history gave smaller distribution errors on rolling bike-rental data. In simulated chains, screening for threshold probability gave smaller threshold errors than screening for the full distribution. 
    
[^96]: 量子路径Lasso的门级实现

    Gate-Level Implementation of the Quantum Pathwise Lasso

    [https://arxiv.org/abs/2612.05447](https://arxiv.org/abs/2612.05447)

    本文首次实现了量子路径Lasso中量子选择器的门级电路，通过高效算术技术将Toffoli门数量最多减少74倍，证明了有限精度下保持加入决策的充分条件及其必要性，并量化出每次预言机调用需Θ(D)个门、总搜索成本为Θ(D^{3/2})个门。

    

    量子路径Lasso算法在查询复杂度方面相比经典搜索具有二次方改进，但其实现成本尚未被量化。我们构建了Doriguello等人提出的精确与近似量子选择器的门级电路实现，通过电路仿真和组件测试对其进行了验证，并报告了其门数量和量子比特需求。一个无除法比较器可在编码数据上精确比较加入时间。针对有限精度情形，我们推导了保持各个加入决策的充分条件，并证明在最坏情况下这些条件对决策边际的依赖性无法被消除。高效的算术技术将Toffoli门的数量最多减少74倍，但代价是需要额外的量子比特。通过显式树查找，对于D个候选特征，每次预言机调用需要Θ(D)个门，总搜索成本为Θ(D^{3/2})个门，相比之下……（摘要在此处被截断）

    arXiv:2612.05447v1 Announce Type: cross  Abstract: Quantum algorithms for the pathwise Lasso offer a quadratic improvement in query complexity over classical search, while their implementation costs remain unquantified. We construct gate-level circuit implementations of Doriguello et al.'s exact and approximate quantum selectors, validate them through circuit simulations and component tests, and report their gate counts and qubit requirements. A division-free comparator compares joining times exactly on encoded data. For finite precision, we derive sufficient conditions to preserve individual joining decisions and prove that their dependence on the decision margin cannot be removed in the worst case. Efficient arithmetic techniques reduce the number of Toffoli gates by a factor of up to 74, at the expense of additional qubits. With explicit tree lookup, each oracle call requires $\Theta(D)$ gates for $D$ candidate features, giving a total search cost of $\Theta(D^{3/2})$ gates, compare
    
[^97]: 基于正交锐度感知视觉语言模型的无源跨域持续学习

    Source-Free Cross-Domain Continual Learning via Orthogonal Sharpness-Aware Vision Language Models

    [https://arxiv.org/abs/2612.05443](https://arxiv.org/abs/2612.05443)

    本文提出正交锐度感知视觉语言模型（OSA-VLM），通过在冻结CLIP主干上为每个任务学习相互隔离的差分LoRA专家，并结合朝向平坦极小值的锐度感知优化策略，在无标签、保护源数据隐私的条件下实现无源跨域持续学习，避免灾难性干扰并缓解域偏移。

    

    无源跨域持续学习的目标是在不使用任何标签的情况下，将源持续学习器的知识迁移到目标持续学习器，同时保护源持续学习器及其相应数据的隐私和完整性。该领域近期的一项工作存在可塑性差的问题，即两个模型均被固定，仅依赖使用随机傅里叶特征的原型和协方差矩阵。另一个不足在于其僵化的结构，即分类决策由两个解耦的分支给出。本文提出了正交锐度感知视觉语言模型（OSA-VLM），它在冻结的CLIP主干之上为每个任务学习一个任务特定的差分LoRA专家，通过朝向平坦极小值的锐度感知优化策略，使新任务的更新与之前任务完全隔离，从而避免灾难性干扰问题。为了解决域偏移问题，OS（原文摘要在此处截断）

    arXiv:2612.05443v1 Announce Type: new  Abstract: The goal of source-free cross-domain continual learning is to transfer knowledge of a source continual learner across to a target continual learner without any labels while protecting the privacy and integrity of the source continual learner and its corresponding data. A recent work in this domain suffers from poor plasticity where both models are fixed and rely only on prototypes and covariance matrices using random Fourier features. Another gap lies in the rigid structure where the classification decision is drawn from two decoupled branches. This paper proposes orthogonal sharpness-aware vision-language model (OSA-VLM) which learns a task-specific differential LoRA expert per task on top of a frozen CLIP backbone, such that the update of a new task is fully isolated from previous tasks using the sharpness-aware optimization strategy toward flat minima, thus avoiding the catastrophic interference problem. To remedy the domain shift, OS
    
[^98]: Weights2Fix：通过编辑权重的LLM智能体对基础设施分割网络进行免训练维护

    Weights2Fix: Training-free maintenance of infrastructure segmentation networks by an LLM agent that edits their weights

    [https://arxiv.org/abs/2612.05434](https://arxiv.org/abs/2612.05434)

    本文提出Weights2Fix框架，让LLM智能体在免梯度、可审计的沙盒环境中直接编辑分割网络权重，无需重新训练即可恢复受损的基础设施检测网络并适应新成像条件，效果显著优于规则修复、免训练量化剪枝和随机搜索等基线方法。

    

    用于检测民用基础设施的分割网络，在其权重受损、为边缘设备压缩或暴露于新成像条件时会损失精度，而现场重新训练往往不切实际。本文提出Weights2Fix，一个用于维护此类网络的统一且可审计的框架，其中大型语言模型（LLM）智能体在无需梯度的情况下直接编辑网络权重，所有编辑均在可记录和重放的沙盒中进行。Weights2Fix在十一个基础设施、灾害和土地覆盖数据集的五项任务上进行了评估。该智能体成功修复了131个受损网络中的73%，而基于规则的修复方法仅为14%；在大多数情况下，其精度优于免训练量化和剪枝；并且在将归一化重新校准作为工具提供时，仅使用少量新条件下的标注图像，便在30个案例中的19个成为最佳适应方法。它在225个案例中的181个中优于等预算的随机搜索，但……（摘要此处被截断）

    arXiv:2612.05434v1 Announce Type: new  Abstract: Segmentation networks deployed to inspect civil infrastructure lose accuracy when their weights are corrupted, compressed for edge devices or exposed to new imaging conditions, and retraining is often impractical on site. This paper proposes Weights2Fix, a unified and auditable framework for maintaining such networks, in which a large language model (LLM) agent edits their weights without gradients, in a sandbox that logs and replays every edit. Weights2Fix was assessed on five tasks across eleven infrastructure, disaster and land-cover datasets. The agent restored 73% of 131 damaged networks, against 14% for a rule-based repair, retained more accuracy than training-free quantisation and pruning in most cases and, given normalisation recalibration as a tool, was the best adaptation method in 19 of 30 cases, using a small set of labelled images of the new condition. It outperformed an equal-budget random search in 181 of 225 cases, but ba
    
[^99]: UnitFL：跨边缘-云连续体的低延迟异构联邦学习

    UnitFL: Low-Latency Heterogeneous Federated Learning across the Edge-Cloud Continuum

    [https://arxiv.org/abs/2612.05426](https://arxiv.org/abs/2612.05426)

    UnitFL提出了一种基于滚动窗口单元分发的神经网络分割与资源感知预先任务分发算法，以更低的运行时开销保证结构化训练的均衡性，从而实现跨边缘-云连续体的低延迟异构联邦学习。

    

    跨计算连续体的联邦学习面临着设备异构性、数据非独立同分布以及全局参数训练不均衡等严峻挑战，这些问题常常导致客户端漂移、高昂的编排开销以及有偏的全局更新。虽然现有的层冻结和动态丢弃等策略能够适应资源受限的设备，但它们通常依赖于计算开销巨大的贪婪启发式方法，或者存在参数训练不均衡的问题。为了弥合这一差距，本文提出了UnitFL，这是一种用于神经网络分割以及资源感知的预先任务分发的新型算法。UnitFL用滚动窗口单元分发启发式方法取代了繁重的贪婪匹配，在保证结构化训练均衡性的同时显著降低了运行时开销。在DenseNet-40和ResNet-18架构下，以及在Gaussian和Uniform设备容量配置下的全面评估表明，UnitFL消除了每轮……

    arXiv:2612.05426v1 Announce Type: cross  Abstract: Federated Learning across the computing continuum faces severe challenges from device heterogeneity, data non-IIDness, and uneven global parameter training, which often lead to client drift, high orchestration overhead, and biased global updates. While existing strategies like layer freezing and dynamic dropout adapt to constrained devices, they frequently rely on computationally heavy greedy heuristics or suffer from uneven parameter training. To bridge this gap, this paper introduces UnitFL, a novel algorithm for neural network partitioning and resource-aware, in-advance task distribution. UnitFL replaces heavy greedy matching with a rolling-window unit distribution heuristic to guarantee structural training evenness while significantly reducing runtime overhead. Comprehensive evaluations across DenseNet-40 and ResNet-18 architectures under Gaussian and Uniform device capacity profiles demonstrate that UnitFL eliminates per-round com
    
[^100]: 当动作历史压倒视觉：理解并缓解多模态游戏智能体中的晚层复制现象

    When Action History Overrides Vision: Understanding and Mitigating Late-Layer Copying in Multimodal Game Agents

    [https://arxiv.org/abs/2612.05412](https://arxiv.org/abs/2612.05412)

    该论文揭示了多模态游戏智能体中少数晚层Softmax注意力头导致过时动作压倒当前视觉的“复制”现象，并通过通道掩码反事实损失训练的LoRA适配器有效抑制了这一问题。

    

    视觉-语言-动作（VLA）智能体在3D游戏中每一步都基于近期的视频帧和自身过往动作进行决策，以在遮挡情况下维持运动。然而，当场景发生突变时，这些过往动作可能压倒当前的视觉信息：在Minecraft中，智能体可能已经注意到目标消失，却仍然发出重复的攻击指令。通过研究三个参数量从2B到9B的开源VLA骨干模型，我们发现晚层隐藏状态仍然可以线性编码视觉目标方向，但一小部分晚层Softmax注意力头驱动了过时动作的重复。在微调的OpenHA-7B上对相同的镜头转向片段进行实验：将来自冲突历史的这些注意力头输出进行交换，导致20次中有19次出现错误方向转向，而反向交换则恢复了全部20次正确转向。为了在不冻结其他动作通道的情况下抑制过时复制，我们在成对历史数据上训练LoRA适配器，采用仅作用于变化通道的反事实损失。在同等预算条件下……（原文摘要至此截断）

    arXiv:2612.05412v1 Announce Type: cross  Abstract: Vision-language-action (VLA) agents in 3D games condition each step on recent video frames and their own past actions to sustain motion across occlusions. When the scene changes abruptly, however, those past actions can override current vision: in Minecraft, an agent can note that a target vanished and still emit repeated attack commands. Studying three open VLA backbones from 2B to 9B parameters, we find that late hidden states still linearly encode visual target direction, yet a small set of late Softmax attention heads drives stale-action repetition. On identical camera-turn clips in fine-tuned OpenHA-7B, swapping those heads' outputs from a conflicting history induced 19 of 20 wrong-way turns, while the reverse swap restored all 20 turns. To suppress stale copying without freezing other action channels, we train LoRA adapters on paired histories with counterfactual loss masked to the changing channel. Under matched budgets, transit
    
[^101]: 多类分类学习中的一种分块概率损失函数

    A Blockwise Probability Loss Function for Multiclass Classification Learning

    [https://arxiv.org/abs/2612.05403](https://arxiv.org/abs/2612.05403)

    该论文提出了一种新的分块概率损失函数，它不可分解为二元子问题，能够在训练中利用输出各分量之间的关联信息，从而克服了softmax交叉熵和二元交叉熵在类别可分性与算法收敛性方面的限制。

    

    由于计算复杂度低，二元损失函数在多类分类学习算法中非常流行。另一方面，其中一些损失函数，如softmax交叉熵（CE）和二元交叉熵（BCE），可能会对类别可分性或算法收敛性造成限制。在标准多类分类中，交叉熵通常与独热目标一起使用，而BCE则退化为将学习函数的所有输出单独处理的情况。我们观察到，如果二元损失函数将整个输出视为一组彼此独立的二元输出，它们在训练过程中就无法充分挖掘来自其他组件的外部信息。受此启发，我们提出了一种新的分块损失函数，该函数满足三个基本性质：（i）它不可分解为二元子问题；（ii）对于将类别与二元向量相关联（我们称之为二元编码分配）具有良好的定义；以及……（原文摘要在此处截断）

    arXiv:2612.05403v1 Announce Type: cross  Abstract: Binary loss functions are very popular in multiclass classification learning algorithms due to their low computational complexity. On the other hand, some of them, such as softmax cross-entropy (CE) and binary cross-entropy (BCE) may impose restrictions on class separability or algorithm convergence. In standard multiclass classification, cross-entropy is typically used with one-hot targets, while the BCE reduces to the case where all outputs of the learned function are treated separately. We observe that if binary losses consider the whole output as a collection of separate binary outputs, they do not fully explore the extrinsic information from other components during training. Motivated by that, we present a new blockwise loss function that satisfies three basic properties: it is (i) not separable into binary subproblems, (ii) well defined for associating classes with binary vectors, which we refer to as binary code assignments, and
    
[^102]: 通过引导式扩散去噪器改进随机平滑认证证书

    Improving Randomized Smoothing Certificates Through Guiding Diffusion-based Denoisers

    [https://arxiv.org/abs/2612.05402](https://arxiv.org/abs/2612.05402)

    本文提出熵引导的扩散去噪平滑方法，利用分类器信息引导扩散去噪过程，在不指定目标类别的情况下提升随机平滑的认证鲁棒性证书。

    

    本文研究如何提升图像分类中针对对抗样本的认证鲁棒性。我们聚焦于随机平滑，这是一种可扩展的认证框架，通过在输入的高斯扰动下评估分类器来提供可证明的鲁棒性保证。虽然提高噪声水平可以获得更强的认证证书，但同时也会显著降低分类准确率。近期的扩散去噪平滑方法通过在分类前对扰动输入进行去噪来缓解这一权衡，但其去噪过程通常与下游分类器无关。在这项工作中，我们研究了如何利用基于分类器信息的引导，将扩散去噪引导至更有利于认证的区域。我们提出了一种熵引导的扩散平滑方法，在不指定目标类别的情况下鼓励模型给出置信度更高的预测。我们进一步提出了有原则的理论

    arXiv:2612.05402v1 Announce Type: cross  Abstract: This paper tackles the problem of improving certified robustness to adversarial examples in image classification. We focus on randomized smoothing, a scalable certification framework that provides provable robustness guarantees by evaluating a classifier under Gaussian perturbations of its input. While increasing the noise level can yield stronger certificates, it also substantially degrades classification accuracy. Recent diffusion-denoised smoothing methods mitigate this trade-off by denoising perturbed inputs before classification, but the denoising process is typically agnostic to the downstream classifier. In this work, we investigate how classifier-informed guidance can be used to steer diffusion denoising toward regions that are more favorable to certification. We introduce an entropy-guided diffusion smoothing method that encourages confident predictions without prescribing a target class. We further present principled theoreti
    
[^103]: 代码评审器在公开测试与生成器先验之外还能带来什么提升？

    What Do Code Judges Add Beyond Public Tests and Generator Priors?

    [https://arxiv.org/abs/2612.05399](https://arxiv.org/abs/2612.05399)

    该研究通过固定候选程序池、仅更换选择器的对照实验，量化了语言模型评审器在公开测试与生成器先验之外的增益：DeepSeek评审可将隐藏测试上的接受率从约74%提升至78%，并在正确与错误程序混杂时以87%-97%的准确率选中正确程序，远高于均匀随机选择的56%-67%。

    

    代码生成系统通常会针对同一个问题编写多个程序，在公开示例上运行它们，并最终必须返回其中一个。当多个程序都通过测试时，这些示例无法将它们区分开，但其中某些程序可能在未经测试的输入上失败，因此最后的选择至关重要。我们探究在这一步骤中，语言模型评审器在公开测试和已知每个程序由哪个模型生成之外还能带来什么增益。我们固定每个候选程序池，仅更换选择器，并在所有选择器都无法看到的隐藏测试上对每个选择进行评分。在一项针对1,450道Codeforces和竞赛评审题目的前瞻性研究中，在1,057道存在公开通过程序的题目上，DeepSeek评审将接受率从约74%提升至78%；其中部分增益依赖于时间限制。增益较小的原因在于大多数程序池几乎没有选择余地。在通过的程序同时包含正确与错误程序的情况下，DeepSeek进行评审时有87%-97%的概率选中正确程序，而均匀随机选择的这一比例仅为56%-67%。（原文摘要在此处截断）

    arXiv:2612.05399v1 Announce Type: cross  Abstract: Code generation systems often write several programs for one problem, run them on public examples, and must return one. When several pass, the examples cannot separate them, yet some may fail on untried inputs, so the last choice matters. We ask what a language-model judge adds at this step, beyond the public tests and knowing which model wrote each program. We hold each candidate pool fixed, change only the chooser, and score every choice on hidden tests that no chooser sees. In a prospective study of 1,450 Codeforces and contest-jury problems, DeepSeek judging raises acceptance from about 74% to 78% on the 1,057 problems with a public passer; part of this gain depends on the time limit. The gain is small because most pools leave little choice. Where passing programs include both accepted and rejected ones, DeepSeek picks an accepted program 87-97% of the time when it judges, against 56-67% for uniform choice. In every collection wher
    
[^104]: HGAT：利用逐跳注意力机制解决图神经网络中的节点整合偏斜问题

    HGAT: Addressing Node Integration Skewness in Graph Neural Networks Using Hop-Wise Attention

    [https://arxiv.org/abs/2612.05389](https://arxiv.org/abs/2612.05389)

    该论文发现导致GNN随层数加深性能退化的新因素——K-偏斜遍历问题，并提出逐跳图注意力网络HGAT，通过跨跳数的均匀聚合消除该偏斜，再利用逐跳注意力自适应地加权不同跳数距离，从而提升深层图神经网络的性能。

    

    图神经网络随着层数的增加往往会出现性能退化，这通常归因于众所周知的过平滑和过挤压问题。在本工作中，我们识别出导致这种性能退化的另一个因素，称为K-偏斜遍历问题：在聚合过程中，某些跳数距离被不成比例地强调，且这种强调随着层数的增加而加剧。为了解决这一问题，我们提出了一种称为逐跳图注意力网络的算法，该算法确保跨各跳数的均匀聚合以消除K-偏斜遍历问题，并采用逐跳注意力机制自适应地优先考虑特定的跳数距离。我们从理论上证明了HGAT通过在应用逐跳注意力之前平衡来自不同跳数距离的贡献来消除这种偏斜。此外，在我们广泛的实证评估中（实现代码可在 https://drive.pr...

    arXiv:2612.05389v1 Announce Type: new  Abstract: Graph neural networks (GNNs) often suffer performance degradation as their layer count grows, typically due to the well-known problems of over-smoothing and over-squashing. In this work, we identify an additional factor contributing to this degradation, termed the K-skewed-traversal problem: certain hop distances are disproportionately emphasized during aggregation, with this emphasis intensifying as the number of layers grows. To address this, we introduce an algorithm called Hop-wise Graph Attention Network (HGAT) that ensures uniform aggregation across hops to eliminate the K-skewed-traversal problem, and employs a hop-wise attention mechanism to adaptively prioritize specific hop distances. We theoretically prove that HGAT removes this skewness by balancing contributions from different hop distances before applying hop-wise attention. Moreover, in our extensive empirical evaluation (the implementation is available at https://drive.pr
    
[^105]: 在资源受限条件下使用大语言模型和微调编码器对德语胸部CT报告进行隐私保护分类

    Privacy-Preserving Classification of German Thoracic CT Reports Under Resource Constraints Using Large Language Models and Fine-Tuned Encoders

    [https://arxiv.org/abs/2612.05382](https://arxiv.org/abs/2612.05382)

    本研究评估了在资源受限的医院环境中，利用本地大语言模型与微调的ModernBERT编码器对德语胸部CT报告进行隐私保护分类，并通过英语外部数据验证了其跨语言泛化能力。

    

    目的：评估本地部署的大语言模型（LLMs）和ModernBERT变体，在资源受限的医院环境中用于胸部计算机断层扫描（CT）报告数据集的隐私保护性回顾性整理，并采用放射科医生定义的基于报告分节的代理指标来衡量发现的可操作性。材料与方法：在这项回顾性研究中，使用了2020年至2025年的德语成人胸部CT报告，构建了患者互斥的子集，分别用于模型开发（n = 1000）、内部分布内测试（n = 800）以及时间性保留测试（n = 200）。外部测试使用了英语CT-RATE报告（n = 1000）。报告被人工标注为正常、发现层面异常或印象层面异常，分别对应：无当前肺部异常、当前肺部异常仅在“发现”部分提及、或当前肺部异常在“印象”部分提及。经过微调的ModernBERT模型、基于CPU的小型LLMs以及G……（摘要内容在此处被截断）

    arXiv:2612.05382v1 Announce Type: cross  Abstract: Purpose: To evaluate local large language models (LLMs) and ModernBERT variants for privacy-preserving retrospective curation of thoracic computed tomography (CT) report datasets in a resource-constrained hospital setting, using a radiologist-defined report-section-based proxy for the actionability of findings.   Materials and Methods: In this retrospective study, German adult thoracic CT reports from 2020 to 2025 were used to create patient-disjoint subsets for model development (n = 1000), internal in-distribution (n = 800), and temporal holdout testing (n = 200). External testing used English CT-RATE reports (n = 1000). Reports were manually labeled as normal, findings-level abnormal, or impression-level abnormal, corresponding to no current lung abnormality, a current lung abnormality mentioned only in the findings, or a current lung abnormality mentioned in the impressions. Fine-tuned ModernBERT models, CPU-based small LLMs, and G
    
[^106]: 这究竟是谁的品味？视觉偏好模型如何表征个体

    Whose Taste Is It Anyway? How Visual Preference Models Represent Individuals

    [https://arxiv.org/abs/2612.05377](https://arxiv.org/abs/2612.05377)

    该研究表明个人视觉偏好模型相比群体参考模型能显著提升成对预测准确率（PAMELA提升5.2个百分点、TASTE提升2.3个百分点），书面品味画像中蕴含可用于预测的个人特定信息，但短期判断历史难以预测个体实际受益程度。

    

    个性化视觉系统必须在有限判断的情况下学习并兼顾品味差异。我们通过对PAMELA美学评分的二次分析，并辅以TASTE设计师排名，研究了品味画像的构建方式如何影响模型表征个体的能力。个人模型在成对预测上相比任务特定的群体参考，在PAMELA上提升了5.2个百分点，在TASTE上提升了2.3个百分点，且收益因人而异。画像的可重复性与这些收益存在回顾性关联，但仅凭短期的判断历史无法有效预测个体能获得多少收益。在测试集保持不变的情况下，将相同的已记录判断重新分组为更紧凑的比较集合，会同时降低可重复性和预测准确性。一项针对58名PAMELA参与者的探索性评估发现，书面品味画像中包含个人特定的预测信息，而中间图像描述或显式的……（摘要在此处被截断）则未带来可检测的增益。

    arXiv:2612.05377v1 Announce Type: cross  Abstract: Personalized visual systems must account for differences in taste while learning from limited judgments. We examine how the construction of taste profiles shapes their ability to represent individuals through secondary analyses of PAMELA aesthetic ratings, complemented by TASTE designer rankings. Personal models improve pairwise prediction over task-specific population references by 5.2 percentage points on PAMELA and 2.3 on TASTE, with benefits varying across people. Profile repeatability relates to these gains retrospectively but does not establish useful prediction of individual benefit from a short history. Regrouping identical recorded judgments into tighter comparison sets reduces both repeatability and accuracy on an unchanged test set. An exploratory evaluation with 58 PAMELA participants finds person-specific predictive information in written profiles, without detectable gains from intermediate image descriptions or explicit d
    
[^107]: 移动与重加权：联合分布偏移下的鲁棒精度归结为间隔

    Move and Reweight: Robust Accuracy under Joint Distribution Shifts Reduces to Margins

    [https://arxiv.org/abs/2612.05369](https://arxiv.org/abs/2612.05369)

    该论文证明，在同时包含图像扰动与类别权重变化的联合分布偏移（HK球与KL-OT球）下，分类器最坏情况的鲁棒精度仅由每样本到决策边界的间隔通过一个一维凸问题决定，无需代理损失或分离假设。

    

    计算机视觉中的分布偏移通常会轻微扰动每一张图像，同时也会改变每类图像出现的频率。现有的鲁棒性评估方法每次只能衡量其中一种效应：逐点攻击和 Wasserstein 攻击只扰动图像但保持类别权重不变，而散度球只进行重加权。我们在两个同时包含这两种效应的分布集合上评估图像分类器：Hellinger–Kantorovich（HK）球和经 Kullback–Leibler 正则化的最优传输（KL-OT）球。我们证明，这两个集合上的最坏情况误差仅取决于每样本的间隔（即测试图像到决策边界的距离），且可通过一个一维凸问题来刻画。整个过程无需代理损失，也无需分离假设。由此，来自攻击的间隔可从上方界定鲁棒精度，认证半径可从下方界定鲁棒精度，并且同一组间隔适用于所有预算以及两种分布集合。相比之下，对于光滑损失，两种集合共享一个闭式的一阶敏感性表达式。

    arXiv:2612.05369v1 Announce Type: new  Abstract: Distribution shifts in vision often perturb every image a little and also change how often each kind of image occurs. Robustness evaluations measure one effect at a time: pointwise and Wasserstein attacks perturb images but keep their weights, and divergence balls only reweight. We evaluate image classifiers over two sets of distributions that do both: the Hellinger--Kantorovich (HK) ball and the Kullback--Leibler-regularised optimal transport (KL-OT) ball. We prove that the worst-case error over either set depends only on the per-sample margins, the distances from the test images to the decision boundary, through a one-dimensional convex problem. No surrogate loss and no separation assumption are needed. Margins from attacks then bound robust accuracy from above, certified radii bound it from below, and one set of margins serves every budget and both sets. For a smooth loss, by contrast, both sets share a closed-form first-order sensiti
    
[^108]: 别掷DiCE（骰子）：用于单帧条纹投影轮廓术误差检测的扩散证书

    Don't Roll the DiCE: Diffusion Certificates for Error Detection in Single-Shot Fringe Projection Profilometry

    [https://arxiv.org/abs/2612.05368](https://arxiv.org/abs/2612.05368)

    该论文发现混合式单帧条纹投影轮廓术中的信任掩码无法检测连贯区域内的相位错误极小值（约7.4%受信像素偏差超5mm），并提出基于扩散模型的证书方法（DiCE）来检测这些隐蔽误差。

    

    单帧条纹投影轮廓术从单张相机图像中恢复三维形状，这使其非常适合检测运动中的物体，但单张图像会使条纹级次产生歧义。算法型单帧方法能够稳健地解决这一歧义，但会损失精度；混合流水线则借助深度网络来解决歧义，同时还会返回一个无标签的信任掩码，用于标记被认为可靠的像素。我们对一个单帧系统的该信任掩码进行了审查：在该系统中，经过微调的 Depth Anything V2 网络预测粗略深度以及四个叠加条纹载波的包裹相位，再由一个逐光线匹配器将两者结合为最终深度。在对未见过的物体进行真实扫描时，7.4% 的受信任像素偏差超过 5 mm，且其中四分之三位于连贯的区域块内，这是信任掩码背后的邻域一致性检验所无法检测到的。我们证明这些误差是四载波相位代价函数的错误极小值，通常距离正确解 10–35 mm。（摘要在此处不完整）

    arXiv:2612.05368v1 Announce Type: cross  Abstract: Single-shot fringe projection profilometry recovers a 3D shape from a single camera image, making it attractive for inspecting moving parts, but a single image leaves the fringe order ambiguous. Algorithmic single-shot methods resolve this ambiguity robustly but lose accuracy. Hybrid pipelines resolve it with a deep network and also return a label-free trust mask marking pixels considered reliable. We audit this mask for a single-shot system in which a fine-tuned Depth Anything V2 network predicts a coarse depth and the wrapped phases of four superimposed fringe carriers, and a ray-wise matcher combines both into the final depth. On real scans of unseen objects, 7.4% of the trusted pixels are more than 5 mm off, and three quarters of these lie in coherent patches that the neighbour-consistency test behind the trust mask cannot detect. We show that these errors are wrong minima of the four-carrier phase cost, typically 10-35 mm from the
    
[^109]: GPCRproc：预测G蛋白偶联受体配体依赖性激活的过渡态结构

    GPCRproc: Predicting ligand-dependent activation transition-state structures of G-Protein-Coupled-Receptors

    [https://arxiv.org/abs/2612.05361](https://arxiv.org/abs/2612.05361)

    该研究提出GPCRproc方法，通过将小规模过渡态参考结构与预训练生成模型相结合，首次实现了对G蛋白偶联受体配体依赖性激活过渡态结构的预测与排序，突破了传统结构预测只能针对稳定状态的局限。

    

    生物大分子的功能取决于它们在与其它分子相互作用时在各稳定状态之间相互转换的速率，其内在机制编码在分子复合物的过渡态（TS）结构中。然而，由于过渡态固有的不稳定性、极低的分布数量，以及因此可用于训练的过渡态结构极度匮乏，结构预测一直被迫只专注于稳定状态。在此，我们提出GPCRproc，它将小规模过渡态参考数据与预训练生成模型相结合，为G蛋白偶联受体——最大的药物靶点超家族——的配体依赖性激活生成候选过渡态复合物并对其进行优先排序。预训练模型首先被用于生成一组具有过渡态特征的主链构象集合，随后这些主链结构通过数十个由自动路径搜索和原子级模拟获得的参考过渡态结构进行分类（摘要在此处截断）。

    arXiv:2612.05361v1 Announce Type: new  Abstract: Biomolecular function depends on how rapidly they interconvert among the stable states during their interactions with other molecules, whose underlying mechanism is encoded in transition-state (TS) structures of the molecular complexes. Yet due to the intrinsic instability, scarce population and therefore little supply of TS structures for training, structure prediction has been forced to focus only on the stable states. Here we introduce GPCRproc, which combines small-scale transition-state references with pre-trained generative models to generate and prioritize candidate transition-state complexes for ligand-dependent activation of G-Protein-Coupled-Receptors - the largest drug target superfamily. Pre-trained models are first used to generate an ensemble of transition-state-like backbone conformation. These backbones are then classified by tens of reference transition-state structures obtained from automated path searching and atomisti
    
[^110]: UADT：面向预算约束下序列化营销激励分配的增益感知决策Transformer

    UADT: Uplift-Aware Decision Transformer for Budget-Constrained Sequential Marketing Incentive Allocation

    [https://arxiv.org/abs/2612.05359](https://arxiv.org/abs/2612.05359)

    提出UADT框架，通过构建序列因果增益模型来估计干预带来的增量收益并避免与用户固有价值混淆，结合决策Transformer实现预算约束下的序列化营销激励分配。

    

    金融平台上预算受限的营销激励分配需要在有限资源下进行重复决策，同时准确区分用户的固有价值与干预带来的增量收益。现有的因果营销方法通常将每个营销机会独立处理，无法捕捉历史交互的长期影响。基于序列的方法往往依赖观测到的收益作为策略学习信号，这可能将用户的固有价值与干预带来的收益相混淆。为解决这些局限性，我们提出了一个创新框架——增益感知决策Transformer（Uplift-Aware Decision Transformer, UADT），专为预算受限的序列化营销激励分配而设计。UADT首先构建序列因果增益模型，以估计特定动作下的潜在收益和历史动作倾向，随后计算相对于不干预情形的增量收益并将其累积为……

    arXiv:2612.05359v1 Announce Type: new  Abstract: Budget-constrained marketing incentive allocation on financial platforms requires repeated decisions under limited resources while accurately distinguishing users' inherent value from intervention-induced incremental gains. Existing causal marketing methods typically treat each marketing opportunity independently and cannot capture the long-term effects of historical interactions. Sequence-based methods often rely on observed returns as policy-learning signals, which may conflate inherent value with intervention-induced gains. To address these limitations, we propose an innovative framework, Uplift-Aware Decision Transformer (UADT), which is designed for budget-constrained sequential marketing incentive allocation. UADT first constructs a Sequential Causal Uplift model to estimate action-specific potential revenues and historical action propensities. It then computes incremental revenues relative to no intervention and accumulates them i
    
[^111]: 用于金融波动率预测的均值回归神经控制随机微分方程

    Mean-Reverting Neural Controlled Stochastic Differential Equations for Financial Volatility Forecasting

    [https://arxiv.org/abs/2612.05357](https://arxiv.org/abs/2612.05357)

    提出均值回归神经控制随机微分方程（ReC-SDE），通过将潜在漂移分解为可学习的均值回归项与观测路径控制的神经项，并引入方差增强扩散机制的异方差扩展（HReC-SDE），实现对金融波动率的高精度预测。

    

    由于波动率的持续性、非平稳性以及市场的剧烈波动，金融波动率预测仍然是一项具有挑战性的任务。现有的结构化神经随机微分方程（SDE）通过学习到的变换来融合观测信息，而非直接利用观测路径的变化来驱动潜在动力学。我们提出了一种均值回归神经控制随机微分方程（ReC-SDE），它将潜在漂移分解为可学习的逐坐标均值回归项和一个由观测路径控制的神经项，同时保留乘性潜在扩散。这种分解使模型能够直接响应观测到的波动，同时抑制潜在状态的过度增长。我们进一步引入了一种异方差扩展模型（HReC-SDE），该模型采用了一种新颖的方差增强扩散机制，将随机变异的整体幅度与其逐坐标调制解耦。该机制……

    arXiv:2612.05357v1 Announce Type: new  Abstract: Financial volatility forecasting remains challenging due to volatility persistence, nonstationarity, and abrupt market fluctuations. Existing structured neural stochastic differential equations (SDEs) incorporate observations through learned transformations rather than directly using changes in the observed path to drive latent dynamics. We propose a mean-reverting neural controlled stochastic differential equation (ReC-SDE) that decomposes the latent drift into learnable coordinate wise mean reversion and an observation path controlled neural term, while retaining multiplicative latent diffusion. This decomposition enables direct responses to observed fluctuations while counteracting excessive latent state growth. We further introduce a heteroskedastic extension (HReC-SDE) with a novel variance augmented diffusion mechanism that decouples the overall magnitude of stochastic variation from its coordinate-wise modulation. The mechanism co
    
[^112]: 谱参数化揭示EEG脑龄建模中实足年龄预测与临床判别之间的分离

    Spectral Parameterization Reveals a Dissociation Between Chronological Age Prediction and Clinical Discrimination in EEG Brain-Age Modeling

    [https://arxiv.org/abs/2612.05334](https://arxiv.org/abs/2612.05334)

    该研究通过对EEG信号进行谱参数化（分离非周期1/f背景活动与周期振荡峰），发现年龄预测误差最低的原始波形深度网络其临床判别能力接近随机水平，而基于谱参数特征的模型虽年龄预测精度较低却保留了更强的病例-对照判别能力，揭示了脑龄建模中实足年龄预测精度与临床判别效用的分离。

    

    脑电图（EEG）脑龄模型在参考队列上拟合实足年龄回归，并将残余的脑龄差（BAG）作为临床标志物进行评估。较低的实足年龄误差是否能改善临床判别能力这一问题仍未解决，且患者队列经常表现出负向BAG。我们考察了将非周期性1/f背景活动（包括谱拐点频率）与周期性振荡峰分离后，如何影响来自TUAB（N=2,314）、TDBRAIN V3.1（N=1,299）和LEMON（N=199）共3,812名受试者的年龄预测和病例-对照判别。在TUAB上，四个收敛的原始波形深度网络取得了最低的正常测试集平均绝对误差（MAE为7.92至8.83岁），但其临床判别能力接近随机水平（负BAG的ROC AUC为0.461至0.563）。相反，参数化谱模型保留了队列内判别能力（组合随机森林AUC为0.727；非周期拐点Ridge五折交叉验证……）

    arXiv:2612.05334v1 Announce Type: cross  Abstract: Electroencephalography (EEG) brain-age models fit chronological age regressions on reference cohorts and evaluate the residual brain-age gap (BAG) as a clinical marker. Whether lower chronological age error improves clinical discrimination remains unresolved, and patient cohorts frequently exhibit negative BAGs. We examined how separating aperiodic 1/f background activity (including spectral knee frequency) from periodic oscillatory peaks affects age prediction and case-control discrimination across 3,812 participants from TUAB (N=2,314), TDBRAIN V3.1 (N=1,299), and LEMON (N=199). On TUAB, four converged raw-waveform deep networks achieved the lowest normal-test mean absolute error (MAE, 7.92 to 8.83 yr) alongside near-chance clinical discrimination (negative-BAG ROC AUC, 0.461 to 0.563). Conversely, parameterized spectral models preserved within-cohort discrimination (combined random forest AUC 0.727; aperiodic knee Ridge five-fold cr
    
[^113]: 再看一眼，然后信任：面向低分辨率视觉语言模型推理的问题条件化缩放

    Look Again, Then Trust: Question-Conditioned Zooming for Low-Resolution VLM Inference

    [https://arxiv.org/abs/2612.05322](https://arxiv.org/abs/2612.05322)

    提出一种无需训练的问题条件化视觉缩放方法，让低分辨率VLM推理利用问题-图像注意力选择关键区域并将该区域的高分辨率token追加到同一KV缓存（成本约为全图的0.45倍），并发现“答案是否在缩放后保持不变”的二次查看稳定性比置信度更能可靠地预测答案质量。

    

    视觉语言模型（VLM）的大部分推理成本都消耗在视觉token上，因此一种自然的策略是先基于低分辨率视图作答，仅在需要时再仔细查看。我们研究了一种无需训练的二次查看方法——问题条件化视觉缩放：利用低分辨率处理中已经计算好的问题-图像注意力来选择一个区域，并将该区域的全分辨率token追加到同一个KV缓存中，耗时约为全图像处理的0.45倍。在相同的测量时间下，该方法与需要重新编码区域的ViCrop式裁剪方法表现相当，而预填充的视觉token数量仅约为后者的一半；只有当给予裁剪方法更多时间时，其准确率才会更高。我们的主要发现在于二次查看所能揭示的信息：二次查看稳定性——即答案在缩放后是否保持不变——能够比置信度更好地预测其与全图像推理的一致性（已在四个模型家族的六个模型上预注册验证，存在例外情况），并且优于随机缩放和重新提示等基线方法。

    arXiv:2612.05322v1 Announce Type: new  Abstract: Vision-language models (VLMs) spend most of their inference cost on visual tokens, so a natural strategy is to answer from a low-resolution view and look again only when needed. We study a training-free second look, question-conditioned visual zooming: the question-to-image attention already computed in the low-resolution pass selects a region, and the full-resolution tokens of that region are appended to the same KV cache, at about 0.45x the full-image time. At matched measured time it is on par with a ViCrop-style crop that re-encodes the region, while prefilling about half as many visual tokens; the crop is more accurate only when given more time. Our main finding concerns what the second look reveals: second-look stability, whether the answer survives the zoom, predicts agreement with full-image inference better than confidence (pre-registered on six models of four families, with exceptions), and better than random zoom, re-prompting
    
[^114]: Pass-Critic：一种具有在线到离线记忆的阶段语义评论家，用于已部署的视觉-语言-动作策略

    Pass-Critic: A Phase-Semantic Critic with Online-to-Offline Memory for Deployed Vision-Language-Action Policies

    [https://arxiv.org/abs/2612.05317](https://arxiv.org/abs/2612.05317)

    提出Pass-Critic，一种阶段语义评论家框架，将候选动作块基于任务进度分类为推进中、过早、冗余或不可行四种状态，并结合在线到离线记忆复用过往判断经验，实现对VLA策略动作块的闭环语义验证与可靠执行。

    

    视觉-语言-动作（VLA）策略通常直接执行单次解码所生成的动作，因此一个与任务阶段不匹配的动作块就可能使整个长程任务失败。在测试时对采样得到的候选动作块进行选择，为解决这一问题提供了一种有前景的途径。然而，现有的大多数选择器将每次判断压缩为一个单一的标量分数，难以确定候选动作块应当被延迟执行、跳过还是重新采样。此外，判断结果在使用后即被丢弃，导致相同的错误可能在后续回合的同一阶段反复出现。为克服这些局限，我们提出了一个将语义验证与经验复用相结合的闭环控制框架，以实现更可靠、更具适应性的策略执行。具体而言，我们提出了阶段语义评论家（Pass-Critic），它将每个候选动作块与推断出的任务进度相关联，并将其分类为四种状态之一：推进中、过早、冗余或不可行。

    arXiv:2612.05317v1 Announce Type: cross  Abstract: Vision-Language-Action (VLA) policies usually execute whatever a single decode proposes, so one out-of-phase action chunk can sink a long-horizon episode. Test-time selection over sampled candidate chunks offers a promising way to address this issue. However, most existing selectors compress every judgment into a single scalar score, making it difficult to determine whether a candidate should be delayed, skipped, or resampled. Moreover, judgments are discarded after use, so the same mistake may recur at the same stage in subsequent episodes. To overcome these limitations, we propose a closed-loop control framework that integrates semantic verification with experience reuse for more reliable and adaptive policy execution. Specifically, we propose a Phase-semantic Critic (Pass-Critic), which grounds each candidate chunk in the inferred task progress and classifies it into one of four states: Progressing, Premature, Redundant, or Infeasib
    
[^115]: 基于图神经扩散的表面上摊销式网格自适应

    Amortized Mesh Adaptation on Surfaces using Graph Neural Diffusion

    [https://arxiv.org/abs/2612.05316](https://arxiv.org/abs/2612.05316)

    本文提出一种基于图神经扩散的摊销式表面网格自适应算法，通过注意力加权扩散移动网格节点并以投影-回缩方案保证节点贴附于水平集表面，同时利用伴随法计算得到的有限元误差直接训练网络，从而高效平衡表面有限元模拟的计算成本与精度。

    

    现代科学计算中的许多重要挑战都涉及表面上的模拟，包括天气预报中球面上的大气流体动力学以及计算生物学中的膜模拟。表面有限元方法（SFEM）被广泛用于在这些场景中求解偏微分方程。然而，如何在计算成本与精度之间取得平衡仍然是一个难题，而计算网格的选择在这一权衡中起着核心作用。经典的表面网格重定位方法受限于其计算成本以及所能适用的表面类型。我们提出了一种面向水平集表面的摊销式网格重定位算法，该算法利用图神经网络通过注意力加权扩散来移动节点，从而自适应地调整计算网格，并结合投影-回缩方案以确保节点始终保持在表面上。该网络通过伴随计算直接在有限元误差本身上进行训练。该网络……（原文摘要在此处截断）

    arXiv:2612.05316v1 Announce Type: new  Abstract: Many important challenges in modern scientific computing involve simulations on surfaces, including atmospheric fluid dynamics on a sphere in weather forecasting and membrane simulations in computational biology. Surface finite element methods (SFEM) are widely used to solve partial differential equations in these settings. However, balancing computational cost and accuracy remains challenging, with the choice of computational mesh playing a central role in this trade-off. Classical surface mesh relocation methods are restricted by their cost and by the surfaces they apply to. We provide an amortized mesh relocation algorithm for level set surfaces that adapts the computational mesh based on a graph neural network moving the nodes via attention-weighted diffusion, combined with a projection-retraction scheme to guarantee that the nodes remain on the surface. It is trained on the FEM error itself via adjoint calculations. The network is t
    
[^116]: 从流式数据中学习非负有向无环图

    Non-negative DAG Learning from Streaming Data

    [https://arxiv.org/abs/2612.05287](https://arxiv.org/abs/2612.05287)

    该论文在非负边权重假设下提出了一种在线投影梯度下降算法，能够从流式观测数据中学习有向无环图，并适应随时间变化的图拓扑结构。

    

    本文提出了一种从流式观测数据中学习有向无环图（DAG）的在线算法。DAG结构识别是因果发现和机器学习的核心问题，然而无环性约束众所周知难以强制执行。虽然平滑的无环性函数使得基于连续优化的技术成为可能，但大多数现有方法都是面向批处理的，并假设DAG是静态的。与以往工作不同，我们考虑了一个流式设置，其中观测数据按顺序到达，图拓扑可能随时间变化。在非负边权重的简化假设下，我们利用了无环性的精确刻画，从而获得更有利的优化景观。我们将DAG学习形式化为一个带惩罚的优化问题，并提出了一种在线投影梯度下降（PGD）算法，每当观测到新信号时仅需执行少量迭代。该方法更新邻接……

    arXiv:2612.05287v1 Announce Type: cross  Abstract: This paper introduces an online algorithm for learning directed acyclic graphs (DAGs) from streaming observational data. DAG structure identification is central to causal discovery and machine learning, yet the acyclicity constraint is notoriously hard to enforce. While smooth acyclicity functions unlock continuous optimization-based techniques, most existing approaches are batch-oriented and assume a static DAG. Unlike prior work, we consider a streaming setting where observations arrive sequentially and the graph topology may change over time. Under the simplifying assumption of non-negative edge weights, we leverage an exact characterization of acyclicity that leads to a more favorable optimization landscape. We formulate DAG learning as a penalized optimization problem and propose an online projected-gradient descent (PGD) algorithm that performs only a few iterations whenever a new signal is observed. The method updates the adjace
    
[^117]: 基于可组合时序规则学习统一策略的柔性作业车间调度

    Learning a Unified Policy for Flexible Job-Shop Scheduling With Composable Timing Rules

    [https://arxiv.org/abs/2612.05285](https://arxiv.org/abs/2612.05285)

    提出PACT统一框架，利用约束描述符使单一深度强化学习策略能够适用于16种可组合时序约束下的柔性作业车间调度，并以可证明的完工时间下界估计器支持训练。

    

    用于柔性作业车间调度的深度强化学习（DRL）策略通常是在固定的时序约束下训练的，当工业需求发生变化时，这限制了其复用性。本文提出了跨可组合时序规则策略，这是一个能够容纳四种时序约束的统一框架：最小时间滞后、附加的序列相关准备时间、机器不可用时间窗口以及作业发布日期。通过利用这些约束延迟作业开始时间这一共同特性，PACT 使用一个约束描述符来配置统一的状态转移、动作掩码和完工时间估计器，并适用于全部16种约束组合。该估计器被证明是部分调度所有可行完成方案的完工时间下界，且在终止时是精确的，从而支持与动作无关的初始化的对齐无折扣分步奖励。在一个模拟的模块化建筑工厂中，仅在12种组合上训练的单一策略实现了……（原文摘要在此处截断）

    arXiv:2612.05285v1 Announce Type: new  Abstract: Deep reinforcement learning (DRL) policies for flexible job-shop scheduling are typically trained under fixed timing constraints, limiting their reuse when industrial requirements change. This paper proposes Policy Across Composable Timing Rules (PACT), a unified framework accommodating four timing constraints: minimum time lags, attached sequence-dependent setup times, machine unavailability windows, and job release dates. By exploiting their shared property of delaying operation starts, PACT uses a constraint descriptor to configure a common state transition, action mask, and makespan estimator across all 16 combinations. The estimator is proven to lower-bound the makespan of every feasible completion of a partial schedule and to be exact at termination, supporting an aligned undiscounted stepwise reward with action-independent initialization. In a simulated modular construction factory, a single policy trained on 12 combinations achie
    
[^118]: 扩散模型的持续概念擦除与恢复

    Continual Concept Erasure and Restoration of Diffusion Models

    [https://arxiv.org/abs/2612.05275](https://arxiv.org/abs/2612.05275)

    该论文首次正式定义了扩散模型的“持续概念擦除”与“概念恢复”任务，并提出了一个标准化的基准协议，以便在统一的概念序列、提示词集合和评估指标下公平比较各种持续擦除方法及其恢复能力。

    

    随着文本到图像生成模型的大规模部署，确保这些模型无法生成受限、有害或受法律保护的内容已成为一项关键的安全需求。大多数概念擦除技术隐含地假设被禁止的概念集合是静态的。然而，在现实世界的部署中，由于政策变化、许可协议和安全要求的更新，限制会不断演变，这使得持续擦除成为一种实际需要。尽管近期有少数工作探索了序贯式的概念删除，但目前尚不存在标准化的协议来在一致的概念序列、提示词集合和评估指标下比较各种持续擦除方法，因此哪些方法能够在反复擦除中保持良好性能、哪些不能，仍不清楚。此外，“恢复”——即在不撤销其他擦除的前提下，选择性地重新启用先前被擦除的概念——尽管对长期模型治理至关重要，却从未被正式定义或评估过。

    arXiv:2612.05275v1 Announce Type: new  Abstract: As text-to-image generative models are deployed at scale, ensuring they cannot produce restricted, harmful, or legally protected content has become a critical safety requirement. Most concept-erasing techniques implicitly assume a static set of forbidden concepts. In real-world deployments, however, restrictions evolve due to changing policies, licensing agreements, and safety requirements, making continual erasing a practical necessity. While a few recent works have explored sequential concept removal, no standardized protocol exists for comparing continual erasure methods under consistent concept sequences, prompt sets, and evaluation metrics, leaving it unclear which methods degrade gracefully over repeated erasures and which do not. Moreover, restoration, the selective re-enabling of a previously erased concept without undoing other erasures, has never been formally defined or evaluated, despite being essential for long-term model go
    
[^119]: 理解受限玻尔兹曼机在变分推断中的梯度动力学

    Understanding Gradient Dynamics of Restricted Boltzmann Machines for Variational Inference

    [https://arxiv.org/abs/2612.05267](https://arxiv.org/abs/2612.05267)

    本文分析了RBM在自旋分布变分推断中的梯度动力学，证明对于包括Curie-Weiss模型在内的一类自然自旋模型，一步梯度下降即可学习到该分布，且自然梯度下降能够拟合更一般的高温分布。

    

    受限玻尔兹曼机（RBM）是最著名的用于推断的神经网络概率模型之一，但其训练动力学仍不如标准前馈网络的训练动力学那样被充分理解。我们分析了RBM在自旋分布变分推断任务中的梯度类动力学。我们的第一个结果表明，对于一类自然的自旋模型（包括具有均匀全连接相互作用的Ising模型，即Curie-Weiss模型），在RBM上进行一步梯度下降即可学习到该分布。为了超越这些模型，我们进一步分析了自然梯度下降的动力学，并证明它可以拟合更一般的高温分布。数值实验验证了我们的理论。

    arXiv:2612.05267v1 Announce Type: new  Abstract: Restricted Boltzmann Machines (RBMs) are among the most celebrated neural-network probabilistic models for inference, yet their training dynamics are still not as well understood as those of standard feedforward networks. We analyze gradient-type dynamics of RBMs in variational inference tasks for spin distributions. Our first result shows that for a natural class of spin models that includes the Ising model with homogeneous all-to-all interactions (i.e. the Curie-Weiss model), one step of gradient descent on the RBM learns the distribution. To go beyond these models, we further analyze the dynamics of natural gradient descent and show that it can fit more general high-temperature distributions. Numerical experiments are conducted to validate our theory.
    
[^120]: ETHOS-flex：不规则、混合类型临床事件序列的自回归生成

    ETHOS-flex: Autoregressive Generation of Irregular, Mixed-Type Clinical Event Sequences

    [https://arxiv.org/abs/2612.05255](https://arxiv.org/abs/2612.05255)

    ETHOS-flex通过以连续值形式处理事件时间与数值测量，并将每个事件的代码、时间和数值融合到单一序列位置，在仅使用约五分之二推理计算量的情况下，于零样本结局预测和实验室任务上超越了ETHOS。

    

    电子健康记录（EHR）的自回归模型通常将事件代码、时间和数值测量值表示为相互分离的离散标记，这不仅增加了序列长度，还因离散化而丢失信息。我们提出了ETHOS-flex，它以原始单位的连续值形式读取和生成事件时间与数值测量值，并将每个事件的代码、时间和数值融合到单个序列位置中。在MIMIC-IV数据集上，ETHOS-flex在零样本结局预测和实验室任务上均优于ETHOS，同时所需的推理计算量仅约为其五分之二。受控实验表明，连续数值输出改善了实验室预测，融合的事件表示有利于结局预测，而连续时间相对于离散时间间隔仅产生较小的影响。

    arXiv:2612.05255v1 Announce Type: new  Abstract: Autoregressive models of electronic health records (EHRs) often represent event codes, times, and numerical measurements as separate discrete tokens, increasing sequence length and losing information through discretization. We introduce ETHOS-flex, which reads and generates event times and numerical measurements as continuous values in their original units and fuses the code, time, and value of each event into a single sequence position. On MIMIC-IV, ETHOS-flex improves over ETHOS across zero-shot outcome prediction and laboratory tasks while requiring approximately two-fifths of the inference compute. Controlled experiments show that continuous value outputs improve laboratory prediction and the fused event representation benefits outcome prediction, whereas continuous time has only small effects relative to discrete intervals.
    
[^121]: 面向数据高效预训练的深思式预测

    Thoughtful Prediction for Data-Efficient Pretraining

    [https://arxiv.org/abs/2612.05253](https://arxiv.org/abs/2612.05253)

    提出TRIP（深思强化预训练）方法，通过先用持续预训练热启动文本预测奖励模型，稳定地将思维链推理引入预训练过程，从而提升语言模型预训练的数据效率。

    

    随着计算资源的供应增长速度超过了人类撰写网页内容的增长速度，语言模型预训练的持续扩展需要数据高效的算法，即能够从语料库中学到更多知识的算法。通过下一词预测来压缩文档这一目标已经取得了巨大成功，但每次预测都使用固定量的计算。先前的工作曾考虑将推理强化学习（RL）应用于预训练，作为提升数据效率的干预手段，通过优化思维链来展开具有挑战性的下一词预测，从而从给定文档中学到更多内容。然而，这些方法需要复杂的干预措施来应对文本预测奖励的不稳定性，并且在文本压缩方面尚未超越标准的持续预训练（CPT）。我们提出了TRIP（Thoughtful ReInforcement Pretraining，深思强化预训练），该方法首先使用CPT对文本预测奖励模型进行热启动，教会其稳健地以思维内容作为条件……

    arXiv:2612.05253v1 Announce Type: cross  Abstract: As the supply of compute has outpaced the growth of the human-written web, continued scaling of language model pretraining requires data-efficient algorithms that learn more from a corpus. The objective of compressing documents through next-token prediction has been highly successful, but makes each prediction with a fixed amount of computation. Prior works have considered applying reasoning reinforcement learning (RL) to pretraining as a data efficiency intervention, optimizing chain-of-thought to unroll challenging next-token predictions and hence learn more from a given document. However, these methods have required complex interventions to combat instability in text prediction rewards and have not outperformed standard continued pretraining (CPT) in compressing text. We introduce TRIP (Thoughtful ReInforcement Pretraining), which first warmstarts a text prediction reward model with CPT, teaching it to robustly condition on thoughts
    
[^122]: 锚定 Token：面向半监督层级多标签分类的免费空间先验

    Belay That Token: Free Spatial Priors for Semi-Supervised Hierarchical Multi-Label Classification

    [https://arxiv.org/abs/2612.05239](https://arxiv.org/abs/2612.05239)

    该论文发现半监督层级多标签分类中视觉 Transformer 的类别 token 注意力会坍缩为同一张图，并提出利用免训练的开放词汇分割器生成无需标注的空间先验来锚定各类别 token 的注意力，推理零额外开销且通过约束层保证预测与标签层级一致。

    

    多标签分类器通常为每个类别分配其专属的 token 或 query，并在图像块上进行注意力操作，这种设计旨在让每个类别关注属于自己的证据。我们发现在半监督训练场景中——这正是层级多标签分类的典型情形——上述机制并未发生：在缺乏空间监督时，视觉Transformer 的类别 token 会坍缩到同一张注意力图上。这种坍缩并非由分类头、注意力汇聚或 token 初始化所导致。为解决这一缺陷，我们提出对 token 进行“接地”处理。一个无需训练的开放词汇分割器在离线状态下、无需任何标注的情况下，大致标出每个类别在每张训练图像（无论已标注或未标注）中出现的位置，并将每个类别 token 的注意力训练为跟随该图。该先验仅在训练阶段使用，因此推理时不会带来任何额外开销，同时一个约束层保证预测结果与标签层级保持一致。在仅有 10% 图像被标注的条件下……（原文摘要在此处截断）

    arXiv:2612.05239v1 Announce Type: cross  Abstract: Multi-label classifiers typically assign each class its own token or query that attends over image patches, a design meant to let each class look at its own evidence. We show that in semi-supervised training scenario, typical in hierarchical multi-label classification this does not happen: without spatial supervision, the class tokens of a vision transformer collapse onto one attention map. This collapse is not caused by the classifier head, attention sinks or token initialisation. To address this deficiency we propose to ground the tokens. A training-free open-vocabulary segmenter marks, offline and without annotation, roughly where each class appears in every training image, labeled or not, and each class token's attention is trained to follow that map. The prior is used only during training, so inference costs nothing extra, and a constraint layer keeps predictions consistent with the label hierarchy. With 10% of images labeled and 
    
[^123]: MedScope：通过偏好估计实现结构化临床优化

    MedScope: Structured Clinical Optimization through Preference Estimation

    [https://arxiv.org/abs/2612.05235](https://arxiv.org/abs/2612.05235)

    MedScope通过将偏好监督精准定位到医疗回复中缺失的关键可操作属性（如诊断检查、转诊、规避建议），结合槽位加权监督与缺口定位损失，在骨科病例测试集上的覆盖度评分显著优于DPO和SparsePO。

    

    序列级偏好优化对整个回复进行监督，即使首选答案与被拒答案之间仅在少数几个有意义的属性上存在差异。结构化医疗回复就是一个典型的例子：一个回复可能读起来很流畅，却遗漏了可操作的要素，例如诊断检查、转诊建议或规避注意事项。我们提出了MedScope，它将偏好监督定位到这些缺失的属性上。MedScope为每个病例构建受控的高、中、低覆盖度回复，并将槽位加权监督与缺口定位损失相结合，该损失仅作用于完整回复与不完整回复之间被移除的属性。我们在基于MedDialog数据集构建的包含1,000个骨科和肌肉骨骼病例的测试集上进行评估，采用基于参考答案的加权覆盖度评分（WCS）对回复进行打分。在三个Qwen-2.5-3B随机种子上，DPO达到0.549 ± 0.002，SparsePO达到0.602 ± 0.004，MedScope达到0.672 ± ...

    arXiv:2612.05235v1 Announce Type: cross  Abstract: Sequence-level preference optimization supervises the whole response, even when a preferred and a rejected answer differ in only a few meaningful attributes. Structured medical replies are a clear case: a response can read fluently while omitting an actionable element such as a diagnostic test, a referral, or an avoidance instruction. We present MedScope, which localizes preference supervision to these missing attributes. MedScope builds controlled high-, medium-, and low-coverage responses for each case and combines slot-weighted supervision with a gap-localized loss that acts only on the attributes removed between a complete and an incomplete response. We evaluate on a 1,000 case orthopedic and musculoskeletal test set derived from MedDialog dataset, scoring responses by a reference-grounded Weighted Coverage Score (WCS). Across three Qwen-2.5-3B seeds, DPO reaches 0.549 $\pm$ 0.002, SparsePO 0.602 $\pm$ 0.004, and MedScope 0.672 $\p
    
[^124]: 微调何时超越提示？小语言模型在窄任务上的准确性与成本分析

    When Does Fine-Tuning Overtake Prompting? An Accuracy and Cost Analysis of Small Language Models on Narrow Tasks

    [https://arxiv.org/abs/2612.05231](https://arxiv.org/abs/2612.05231)

    该研究首次在相同条件下系统比较了上下文学习、LoRA微调和自动提示优化三类适配方法，发现约50个标注样本即可让微调在小语言模型的窄任务上超越所有ICL策略，且模型规模越小这一交叉点出现越早。

    

    当小语言模型（SLM）被部署用于窄任务时，使用少量标注样本对其进行适配可以显著提升性能。在这一场景下存在三类竞争性的适配方法：上下文学习（ICL）、参数高效微调以及自动提示优化（APO），然而此前尚无研究在相同条件下对这三者进行比较。我们在17个窄任务、三种Qwen3模型规模以及最多200个标注样本的数据预算下，比较了三种ICL样本选择策略、结合逐任务超参数优化的LoRA微调方法，以及APO方法GEPA。研究发现，无论采用何种样本选择策略，ICL的样本效率在25-50个示例时基本达到饱和，而微调则在整个预算范围内持续改进。在我们的任务集合上取平均，约50个标注样本即可使微调超越所有ICL策略，且这一交叉点在0.6B和1.7B模型上比4B模型出现得更早，尽管具体任务……（原文截断）

    arXiv:2612.05231v1 Announce Type: new  Abstract: When small language models (SLMs) are deployed for narrow tasks, adapting them with a small number of labeled samples can substantially improve performance. Three adaptation families compete in this regime: in-context learning (ICL), parameter-efficient fine-tuning, and automatic prompt optimization (APO), yet no prior study compares all three at matched conditions. We compare three ICL selection strategies, fine-tuning using LoRA with per-task hyperparameter optimization, and the APO method GEPA across 17 narrow tasks, three Qwen3 model sizes, and data budgets up to 200 labeled samples. ICL sample efficiency largely saturates by 25-50 examples regardless of selection strategy, while fine-tuning keeps improving across the full budget range. Averaged over our task suite, approximately 50~labeled samples suffice for fine-tuning to overtake all ICL strategies, with the crossover occurring earlier on 0.6B and 1.7B than on 4B, although task c
    
[^125]: SpecWAM：利用草拟-校正解码在一GPU小时内实现实时世界动作模型

    SpecWAM: Unlocking Real-Time World Action Models in One GPU-Hour with Draft-and-Correct Decoding

    [https://arxiv.org/abs/2612.05210](https://arxiv.org/abs/2612.05210)

    SpecWAM提出草拟-校正解码框架，通过缓存感知的草稿学生模型与冻结教师模型协同生成动作块，并利用批内检查-重绘机制同时校正被接受的草稿和重绘被拒绝的草稿，仅用一GPU小时训练即实现世界动作模型的实时推理。

    

    在具有缓存视频特征的世界动作模型（WAMs）中，动作专家仍需通过十个顺序去噪步骤来生成每个动作块，这占据了推理时间的主要部分。投机解码通过让一个廉价的草稿模型提出动作块、再由原始模型（即教师模型）进行验证来降低这一成本。然而，这种方法将草稿模型和教师模型视为彼此替代的方案，忽略了被接受的草稿仍可进一步改进、而被拒绝的草稿仍携带有用信息这一事实。为解决这一问题，我们提出了SpecWAM，一个草拟-校正框架，其中草稿模型与冻结的教师模型共同生成每个执行的动作块。一个缓存感知的草稿学生模型读取教师的缓存，并在一次前向传播中草拟整个动作块。随后的批内检查-重绘机制将草稿加噪至低噪和高噪两个水平，并在单次批量调用中对每个副本执行一步教师推理：低噪副本用于校正被接受的草稿，高噪副本用于重绘被拒绝的草稿

    arXiv:2612.05210v1 Announce Type: new  Abstract: In world action models (WAMs) with cached video features, an action expert still generates each action chunk with ten sequential denoising steps, which dominate the inference time. Speculative decoding reduces this cost by letting a cheap draft propose the chunk and the original model, i.e., the teacher, verify it. However, it treats the draft and the teacher as alternatives, ignoring that an accepted draft can still be improved and that a rejected one still carries useful information. To tackle this, we present SpecWAM, a draft-and-correct framework in which the draft and the frozen teacher produce every executed chunk together. A cache-aware draft student reads the teacher's cache and drafts the whole chunk in one pass. An in-batch check-and-redraw then noises the draft to a low and a high level and takes one teacher step on each in a single batched call: the low-noise copy corrects an accepted draft, and the high-noise copy redraws a 
    
[^126]: 基于深度学习的集成布拉格光栅综合方法

    Synthesis of Integrated Bragg Gratings via Deep Learning

    [https://arxiv.org/abs/2612.05209](https://arxiv.org/abs/2612.05209)

    本文提出一种基于卷积神经网络的深度学习框架，能够直接从目标光谱响应（含反射率和相位）快速预测SOI平台集成布拉格光栅的物理参数，为传统迭代综合方法提供了高效的补充手段。

    

    集成布拉格光栅（IBGs）的综合是指根据目标光谱响应确定其物理结构的过程。传统上，这一问题采用迭代方法求解，即从光谱数据中重建一个中间光栅轮廓，还需要额外的步骤来获得物理几何结构。然而，这些方法在绝缘体上硅（SOI）等高折射率对比度的集成平台上面临额外的挑战，因为必须精确考虑强色散效应和波长相关的有效折射率。在这项工作中，我们提出了一种基于深度学习的SOI平台集成布拉格光栅综合框架，该框架利用卷积神经网络直接从目标光谱响应（包括反射率和相位）预测物理光栅参数，作为现有迭代方法的快速补充。正向问题通过……（摘要原文在此处截断，信息不完整）

    arXiv:2612.05209v1 Announce Type: cross  Abstract: The synthesis of Integrated Bragg Gratings (IBGs) refers to the process of determining their physical structure from a target spectral response. Traditionally, this problem has been addressed using iterative methods, which reconstruct an intermediate grating profile from the spectral data, requiring an additional step to obtain the physical geometry. However, these approaches face additional challenges in high-index-contrast integrated platforms such as silicon-on-insulator (SOI), where strong chromatic dispersion and a wavelength-dependent effective index must be accurately accounted for. In this work, we propose a framework based on deep learning for IBG synthesis in SOI that uses a convolutional neural network to predict physical grating parameters directly from the target spectral response, including both reflectivity and phase, operating as a fast complement to existing iterative methods. The forward problem is addressed using the
    
[^127]: GraphDDR：面向大规模图的“划分-蒸馏-路由”框架

    GraphDDR: Divide-Distill-Route Framework for Large-Scale Graphs

    [https://arxiv.org/abs/2612.05204](https://arxiv.org/abs/2612.05204)

    GraphDDR提出了一种“划分-蒸馏-路由”的模块化框架，通过结构感知分区、多教师知识蒸馏与稀疏路由，解决了大规模异构图中GNN训练的可扩展性问题。

    

    在网络规模（web-scale）的图上训练图神经网络（GNN）仍然面临挑战，这既源于消息传递的计算开销，也源于大图的结构异质性。现有的可扩展方法主要通过邻域采样、传播预计算、图划分或分布式训练来应对计算约束，但通常在结构各异的区域上统一优化单一模型。为解决这一局限，我们提出了GraphDDR，这是一个模块化的“划分-蒸馏-路由”（Divide-Distill-Route）框架，集成了结构感知划分、知识蒸馏和稀疏路由，以实现可扩展的图学习。在划分阶段，GraphDDR引入了结构区域划分，将具有相似连接模式的区域分组为均衡且保持局部性的分区，用于并行GNN教师模型训练。在蒸馏阶段，每个结构区域内的教师模型被整合……（原文摘要此处截断）

    arXiv:2612.05204v1 Announce Type: cross  Abstract: Training graph neural networks (GNNs) on web-scale graphs remains challenging due to both the computational demands of message passing and the structural heterogeneity of large graphs. Existing scalable approaches primarily address computational constraints through neighborhood sampling, propagation precomputation, graph partitioning, or distributed training, while typically optimizing a single model uniformly across structurally diverse regions. To address this limitation, we propose GraphDDR, a modular Divide-Distill-Route framework that integrates structure-aware partitioning, knowledge distillation, and sparse routing for scalable graph learning. In the Divide stage, GraphDDR introduces Structure-Regime Partitioning (SRP), which groups regions with similar connectivity patterns into balanced, locality-preserving partitions for parallel GNN teacher training. In the Distill stage, teachers within each structural regime are consolidat
    
[^128]: DLL：通过逐层潜在监督实现深度潜在学习

    DLL: Deep Latent Learning via Layer-Wise Latent Supervision

    [https://arxiv.org/abs/2612.05195](https://arxiv.org/abs/2612.05195)

    该论文提出深度潜在学习（DLL），在传统自回归仅预测可观测目标的基础上，增加对深层逐层潜在表示的监督，使模型同时预测下一个目标及其深层表示，并通过自我净化模块将潜在目标锚定到可观测值以防止表示坍塌，从而在三个领域的基准上取得稳健提升。

    

    传统的自回归预测学习范式主要依赖表层的可观测目标，例如下一个离散词元或未来连续值。本文论证了可观测样本会在深层潜在空间中诱导出额外的目标，即嵌入在深层中的上下文表示。我们提出了深度潜在学习（DLL）。DLL 训练模型同时预测下一个可观测目标是什么，以及该目标应如何在深层潜在空间中被表示。我们强调了对深层逐层表示进行监督的必要性，因为深层借助注意力机制利用全序列上下文的能力远比浅层更为有效。为补充深层潜在监督，DLL 引入了一个自我净化模块，将潜在目标锚定到可观测值上，以防止表示坍塌。DLL 在三个领域的既有基准测试上带来了稳健的提升。

    arXiv:2612.05195v1 Announce Type: new  Abstract: Traditional autoregressive predictive learning paradigms rely primarily on surface-level observable objectives, such as next discrete tokens or future continuous values. This paper argues that observable samples induce additional targets in the deep latent space, namely the contextualized representations embedded in deep layers. We propose Deep Latent Learning (DLL). DLL trains the model to simultaneously predict what the next observable target is and how that target should be represented in the deep latent space. We emphasize the necessity of supervising deep layer-wise representations, as deep layers leverage sequence-wide context through attention mechanisms far more effectively than shallow layers. To complement deep latent supervision, DLL introduces a self-purification module that anchors latent targets to the observables to prevent representation collapse. DLL yields robust improvements on established benchmarks across three domai
    
[^129]: 为什么重构会损害驾驶：基于动作敏感双模拟流匹配的最小充分世界-动作模型

    Why Reconstruction Hurts Driving: Minimal Sufficient World-Action Models via Action-Sensitive Bisimulation Flow Matching

    [https://arxiv.org/abs/2612.05187](https://arxiv.org/abs/2612.05187)

    该论文提出无解码器的最小充分世界-动作模型MinSu-WAM，证明观测重构目标会因引入外生互信息而严格膨胀动作速度方差、损害闭环驾驶性能，并以动作敏感双模拟度量收缩替代重构，实现了独立于外生维度的闭环次优性保证。

    

    世界-动作模型（WAMs）将预测性世界建模与自动驾驶的闭环策略生成统一起来，然而主流的像素级和无约束潜空间重构目标在复杂城市场景中存在严重的目标错配问题。我们提出MinSu-WAM，一种无解码器的最小充分世界-动作模型，以动作敏感双模拟度量（ASBM）收缩、确定性信息瓶颈正则化、解耦残差整流流潜空间动力学以及零初始化残差世界引导取代生成式观测重构。通过将驾驶建模为外生-内生块马尔可夫决策过程（Block MDP），我们证明观测重构会引入外生互信息，严格膨胀条件流匹配（CFM）的动作速度方差（定理1），而经ASBM收缩的潜空间流WAM则具备独立于外生维度和熵的闭环次优性界……

    arXiv:2612.05187v1 Announce Type: new  Abstract: World-Action Models (WAMs) unify predictive world modeling with closed-loop policy generation for autonomous driving, yet prevailing pixel-level and unconstrained latent reconstruction objectives suffer from a severe objective mismatch in complex urban scenes. We propose MinSu-WAM, a decoder-free Minimal Sufficient World-Action Model replacing generative observation reconstruction with Action-Sensitive Bisimulation Metric (ASBM) contraction, deterministic information bottleneck regularization, decoupled residual rectified-flow latent dynamics, and zero-initialized residual world guidance. Modeling driving as an Exogenous-Endogenous Block MDP, we prove that observation reconstruction induces exogenous mutual information that strictly inflates Conditional Flow Matching (CFM) action velocity variance (Theorem 1), whereas an ASBM-contracted latent flow WAM admits a closed-loop suboptimality bound independent of exogenous dimension and entrop
    
[^130]: CORE：面向后门弹性持续学习的反事实鲁棒专家学习

    CORE: Counterfactual Robust Expert Learning for Backdoor-Resilient Continual Learning

    [https://arxiv.org/abs/2612.05185](https://arxiv.org/abs/2612.05185)

    提出了CORE统一框架，结合冻结预训练主干、任务特定低秩专家与反事实一致性检测机制，在无需可信干净校准集的情况下实现抗后门攻击的类增量持续学习。

    

    持续学习使模型能够从顺序任务中获取知识，同时缓解灾难性遗忘，然而不可信的训练数据流使此类系统暴露于持续的后门投毒攻击之下。现有的离线防御方法无法同时解决中毒样本隔离、标签恢复、知识保留以及与任务无关的推理等问题。我们提出了反事实鲁棒专家学习（CORE），这是一个在无可信干净校准集的情况下即可运行的后门弹性类增量学习统一框架。CORE 将冻结的预训练主干网络与任务特定的低秩适配专家相结合，以隔离跨任务的参数更新。互补反事实一致性检测（CCCD）机制量化了预测和表示在空间与结构扰动下的稳定性，并通过依赖于训练轮次的调度策略整合这两种信号。一种反馈驱动的划分策略自适应地调整检测边界……（摘要在此处被截断）

    arXiv:2612.05185v1 Announce Type: new  Abstract: Continual learning enables models to acquire knowledge from sequential tasks while mitigating catastrophic forgetting, yet untrusted training streams expose such systems to persistent backdoor poisoning. Existing offline defenses do not jointly address poisoned-sample isolation, label recovery, knowledge retention, and task-agnostic inference. We propose Counterfactual Robust Expert Learning (CORE), a unified framework for backdoor-resilient class-incremental learning that operates without a trusted clean calibration set. CORE combines a frozen pretrained backbone with task-specific low-rank adaptation experts to isolate parameter updates across tasks. A Complementary Counterfactual Consistency Detection (CCCD) mechanism quantifies prediction and representation stability under spatial and structural perturbations, integrating both signals through an epoch-dependent schedule. A feedback-driven partitioning strategy adapts the detection bo
    
[^131]: RubricRobustness：评估基于量规的基准测试对简单扰动的敏感性

    RubricRobustness: Evaluating the Sensitivity of Rubrics-Based Benchmarks to Simple Perturbations

    [https://arxiv.org/abs/2612.05184](https://arxiv.org/abs/2612.05184)

    该论文提出RubricRobustness系统性敏感性分析框架，通过对语义否定、随机删除和无关添加三种简单扰动进行测试，揭示了HealthBench和WildBench等主流基于量规的基准测试在评估鲁棒性上的脆弱性。

    

    随着大语言模型（LLM）向更高层次的推理领域迈进，传统的启发式评估器已不足以胜任对长篇开放式回答的评估，这促使基于量规的基准测试被广泛采用。尽管这些框架利用专家精心制定的评估标准以及“以LLM作为评审”的方法来评估开放式生成内容，但这些评估框架对于基本有效性检验的内在鲁棒性仍严重缺乏研究。为填补这一空白，我们提出了RubricRobustness——一个系统性的敏感性分析框架，它将这些基准测试置于三种常识性扰动之下：语义否定、随机删除和无关添加。我们将该鲁棒性框架应用于两个最流行的基于量规的基准测试——HealthBench和WildBench，以研究操纵模型回答的语义真实性会在多大程度上影响其最终得分。

    arXiv:2612.05184v1 Announce Type: new  Abstract: The advancement of Large Language Models (LLMs) into higher-level reasoning domains has rendered traditional heuristic evaluators insufficient for long-form open-ended responses, precipitating the widespread adoption of rubric-based benchmarks. While these frameworks utilize expert-curated criteria and LLM-as-a-judge to assess open-ended generation, the intrinsic robustness of these evaluation harnesses to fundamental validity assessments remains critically under-investigated. To bridge this gap, we introduce RubricRobustness, a systematic sensitivity analysis framework that subjects these benchmarks to three common sense perturbations: semantic negation, stochastic deletion and irrelevant addition. We investigate the extent to which manipulating the semantic veracity of a model's response impacts its resulting score by applying the robustness framework to two of the most popular rubrics-based benchmarks: HealthBench and WildBench. Our f
    
[^132]: 唇读模型是良师却非公正的评判者：用于照片级逼真数字人的唇读监督潜在扩散模型

    Lip Readers Are Good Teachers but Blind Critics: Lip-Reading-Supervised Latent Diffusion for a Photoreal Digital Human

    [https://arxiv.org/abs/2612.05183](https://arxiv.org/abs/2612.05183)

    通过以自动唇读模型的识别损失微调潜在扩散唇形同步模型，使照片级逼真数字人的口型在静音状态下也能被准确读出，将字错误率从约 75%/54% 大幅降至 22%/32%，且消融实验证明提升主要来自唇读监督本身。

    

    我们通过使用自动唇读模型的损失来微调潜在扩散唇形同步模型 LatentSync 1.6，使照片级逼真的游戏引擎角色（MetaHuman）的口型变得可读。唇读模型对干净帧的单步估计进行评分，同时辅以一个趋向原始模型的正则化项、一个时间一致性项和一个嘴部重建项。采用两个唇读模型对静音后的视频进行评分：用于优化的唇读模型，以及来自另一模型家族的独立评判者。比较在测试集上按片段成对进行，以唇读模型的似然为指标，且每个测试集仅被读取一次后即弃用。在由他人撰写且开发期间从未见过的 60 个哈佛句子上，原始渲染的字错误率为 75%/78%（auto_avsr/AV-HuBERT），原始 LatentSync 为 54%/67%，而最终系统为 22%/32%。一个以相同方式训练但不含唇读损失项的对照组字错误率为 68%/77%，而加入唇读项后为 21%/31%。这一提升源自唇读模型本身，而非来自对特定角色的适配。

    arXiv:2612.05183v1 Announce Type: cross  Abstract: We make the mouth of a photoreal game-engine character (a MetaHuman) readable by fine-tuning a latent-diffusion lip-sync model, LatentSync 1.6, with the loss of an automatic lip reader. The lip reader scores a one-step estimate of the clean frames. Alongside it are a regulariser towards the stock model, a temporal term and a mouth reconstruction term. Two readers score the muted video: the optimisation reader (auto_avsr) and a judge from another model family (AV-HuBERT). Comparisons are paired per clip in reader likelihood, on test sets that are each read once and then retired. On 60 Harvard sentences, written by others and unseen during development, the plain render has 75%/78% word error (auto_avsr/AV-HuBERT), stock LatentSync 54%/67%, and the final system 22%/32%. A control trained identically but without the lip-reading term reads 68%/77%, against 21%/31% with it. The gain comes from the lip reader, not from adapting to the charact
    
[^133]: 位置很重要：面向傅里叶域参数高效微调的保留感知频率支持窗口

    Placement Matters: Retention-Aware Frequency-Support Windows for Fourier-Domain Parameter-Efficient Fine-Tuning

    [https://arxiv.org/abs/2612.05180](https://arxiv.org/abs/2612.05180)

    该论文发现在傅里叶域参数高效微调中可学习频率系数的放置位置至关重要，并提出将系数限制在围绕可配置中心频率的保留感知频率支持窗口内，以减少预训练行为的退化。

    

    参数高效微调在保持预训练模型权重冻结的同时将其适配到新任务，但适配后的模型仍可能丢失其在预训练分布上的原有行为。诸如FourierFT之类的傅里叶域适配器会学习一小部分离散傅里叶变换（DFT）系数，并通过逆二维DFT重构权重更新。这些方法通常在整个频率网格上均匀随机地选择可学习的频率位置，或仅依据下游准确率来偏置这些位置。我们提出了一个更具体的问题：在固定的系数预算下，允许可学习系数所在的位置是否会影响预训练行为的退化程度？我们将可学习系数限制在一个频率支持窗口内，该窗口定义为围绕可配置中心频率的循环回绕区间的笛卡尔积，并使用存储的每层种子从中采样固定数量的坐标。在RoBERTa-base适配（摘要在此处被截断）

    arXiv:2612.05180v1 Announce Type: new  Abstract: Parameter-efficient fine-tuning adapts a pretrained model to a new task while keeping its weights frozen, but the adapted model can still lose behavior it had on its pretraining distribution. Fourier-domain adapters such as FourierFT learn a small set of discrete Fourier transform (DFT) coefficients and reconstruct the weight update with an inverse 2-D DFT. They usually choose the learnable frequency locations uniformly at random over the whole frequency grid, or bias them using downstream accuracy alone. We ask a narrower question: at a fixed coefficient budget, does where the learnable coefficients are allowed to live affect how much pretrained behavior is degraded? We restrict the learnable coefficients to a frequency-support window, defined as a Cartesian product of circularly wrapped intervals around a configurable center frequency, and sample a fixed number of coordinates from it with a stored per-layer seed. On RoBERTa-base adapte
    
[^134]: 表征诊断能否指导后续训练？

    Can Representation Diagnostics Guide Further Training?

    [https://arxiv.org/abs/2612.05179](https://arxiv.org/abs/2612.05179)

    该研究发现线性探针等表征诊断指标（如相似的预测误差与阻力系数探针分数）并不能可靠预测模型对训练干预的响应——一项鼓励同系统历史表征一致的附加损失可使某些预训练配置下的模型平均预测误差降低65.4%，但对其他配置几乎无效，表明表征诊断不足以指导进一步的训练决策。

    

    改进已训练的模型涉及选择更新哪些组件以及是否改变训练目标。探针可以从学习到的表征中估计任务变量，但此类诊断能否为这些决策提供依据仍不清楚。我们在指定预算下，从相同的检查点出发比较了不同的备选训练方案。在物理预测任务中，初始预测误差和阻力系数线性探针分数相似的模型，对一种鼓励来自同一系统的历史表征趋于一致的附加损失表现出不同的响应。在相同的更新次数下，对于预训练时对齐了来自不同系统的错误配对历史的模型，该附加损失相比不带此损失的继续训练可将平均预测误差降低65.4%。而预训练为对齐单次 rollout 内部历史的模型从该损失中获益甚少。尽管初始线性探针分数较低，这一巨大收益在另一种训练配置下并未出现。

    arXiv:2612.05179v1 Announce Type: new  Abstract: Improving a trained model involves choosing which components to update and whether to change the training objective. Probes can estimate task variables from learned representations, but whether such diagnostics can inform these choices remains unclear. We compare alternative training procedures from the same checkpoints under specified budgets. In physical prediction, models with similar initial prediction errors and linear probe scores for the drag coefficient respond differently to an additional loss that encourages representations of histories from the same system to agree. At matched update counts, this loss reduces mean prediction error by 65.4% relative to continuation without it in models pretrained to align incorrectly paired histories from different systems. Models pretrained to align histories within a single rollout gain little from the loss. The large gain is absent under another training configuration despite low initial lin
    
[^135]: 具有有限自适应轮数的量子最佳臂识别：下界与算法

    Quantum Best Arm Identification with Limited Round of Adaptivity: Lower Bounds and Algorithms

    [https://arxiv.org/abs/2612.05168](https://arxiv.org/abs/2612.05168)

    本文针对量子最佳臂识别问题，证明了在无自适应或极少自适应轮数约束下量子算法的查询复杂度下界，并给出了在该受限条件下依然高效的量子算法。

    

    最佳臂识别，也称为纯探索，是多臂老虎机（MAB）模型中的一个基本问题。该问题已从量子计算的角度受到关注，近期的量子算法在以高常数概率识别最佳臂方面达到了 $O(n/\Delta_{[2]})$ 的查询复杂度。在本文及全文中，我们用 $\Delta_{[2]}$ 表示最佳臂与次佳臂之间的平均奖励差距。尽管查询复杂度获得了二次方加速，但所有这些算法都需要 $\Omega(\log(1/\Delta_{[2]}))$ 或 $\Omega(\log n)$ 的自适应轮数来在量子计算与经典计算之间进行切换。考虑到自适应性在量子硬件上的实际代价——每一轮自适应都会带来大量的资源开销——我们研究了无自适应或仅有极少自适应轮数的量子最佳臂识别问题。在下界方面，我们证明了任何非自适应量子算法必须进行 $\Omega(n/\Delta_{[2]})$ 量级的查询（原文摘要在此处截断，后续内容不完整）。

    arXiv:2612.05168v1 Announce Type: new  Abstract: Best arm identification, also known as pure exploration, is a fundamental problem in the multi-armed bandit (MAB) model. The problem has received attention from the quantum computing perspective, and recent quantum algorithms have achieved $O(n/\Delta_{[2]})$ query complexity for identifying the best arm with high constant probability. Here, and throughout, we use $\Delta_{[2]}$ to denote the mean reward gap between the best and second-best arms. Despite the quadratic speed-up in query complexity, all of these algorithms require $\Omega(\log(1/\Delta_{[2]}))$ or $\Omega(\log n)$ adaptive rounds that switch between quantum and classical computation. Motivated by the practical cost of adaptivity on quantum hardware, where each round incurs substantial resource overhead, we study quantum best arm identification with no or very limited adaptivity. On the lower bound side, we prove that any non-adaptive quantum algorithm must make $\Omega(n\l
    
[^136]: 从视觉问题到执行：通过证据导向的智能体后训练学习具身智能体

    From Visual Questions to Execution: Learning Embodied Agents via Evidence-Grounded Agentic Post-Training

    [https://arxiv.org/abs/2612.05163](https://arxiv.org/abs/2612.05163)

    该论文提出EviPilot，一个通过基于代码的统一框架将视觉推理与环境交互连接起来，并采用冷启动监督微调结合可验证奖励驱动的智能体强化学习训练的视觉语言模型，其策略无需模拟器交互后训练即可迁移到多个具身智能体基准。

    

    具身智能体必须获取并解读视觉证据，才能在不断变化的环境中可靠地行动。虽然感知和空间工具可以提供此类证据，但要有效利用它们，需要学习何时调用这些工具、如何组合它们的输出，以及如何响应执行反馈。我们提出了EviPilot，一个通过统一的基于代码的框架训练的视觉语言模型（VLM），该框架将视觉推理与环境交互连接起来。一个持久的Python工作区使模型能够组合工具、对其输出进行计算，并复用中间结果。训练结合了冷启动监督微调与由可验证答案奖励引导的智能体强化学习。在训练过程中视觉输入保持固定，但推理是交互式的：模型执行代码、检查反馈并修改其计算。所得到的策略在无需模拟器交互后训练的情况下，即可迁移到VIGIL和EmbodiedBench基准。在12个视觉基准……（原文截断）

    arXiv:2612.05163v1 Announce Type: cross  Abstract: Embodied agents must acquire and interpret visual evidence to act reliably in changing environments. While perception and spatial tools can supply such evidence, effective use requires learning when to invoke them, how to combine their outputs, and how to respond to execution feedback. We introduce EviPilot, a VLM trained through a unified code-based harness that connects visual reasoning and environment interaction. A persistent Python workspace enables the model to compose tools, compute over their outputs, and reuse intermediate results. Training combines cold-start supervised fine-tuning with agentic reinforcement learning guided by verifiable answer rewards. Visual inputs remain fixed during training, but reasoning is interactive: the model executes code, inspects feedback, and revises its computations. The resulting policy transfers to VIGIL and EmbodiedBench without simulator rollouts during post-training. Across 12 visual bench
    
[^137]: 基于上下文学习的多变量时间序列因果基础模型

    Multivariate Time Series Causal Foundation Model with In-Context Learning

    [https://arxiv.org/abs/2612.05159](https://arxiv.org/abs/2612.05159)

    该论文提出了MTS-CFM——一个完全基于合成数据训练的因果基础模型，能够在计划干预序列下通过一次前向传播、无需微调地预测系统所有变量（包括结果和协变量）的多步演化。

    

    预测动态系统在一系列干预下如何演化是医疗保健、经济学和工程领域的核心问题，而当治疗依赖于历史时，时变混杂使这一问题变得更加复杂。经典方法需要针对每个数据集从头训练，且只能预测单个标量结果。先验数据拟合网络（PFNs）虽然实现了免训练推理，但现有的时序PFN要么缺乏干预机制，要么只能预测单个目标变量，忽略了其他协变量对治疗的响应。我们提出了MTS-CFM，这是一个多变量时间序列因果基础模型，能够在计划的治疗序列下，对系统的每个变量（包括结果和所有协变量）进行多步范围的预测。给定个体的历史信息、相关轨迹组成的上下文集以及治疗计划，它可以在一次前向传播中预测整个时间范围，无需微调。MTS-CFM完全通过从合成轨迹中采样的数据进行训练。

    arXiv:2612.05159v1 Announce Type: new  Abstract: Predicting how a dynamic system evolves under a sequence of interventions is central to healthcare, economics, and engineering, and is complicated by time-varying confounding when treatments depend on history. Classical methods are trained from scratch per dataset and predict a single scalar outcome. Prior-data fitted networks (PFNs) enable training-free inference, but temporal PFNs either lack interventions or predict only one target variable, ignoring how the other covariates respond to treatment. We introduce MTS-CFM, a multivariate time series causal foundation model that forecasts every variable of the system, both the outcome and all covariates, over a multi-step horizon under a planned treatment sequence. Given an individual's history, a context set of related trajectories, and the treatment plan, it predicts the entire horizon in one forward pass without fine-tuning. MTS-CFM is trained entirely on synthetic trajectories sampled f
    
[^138]: Hyan：面向高效集合天气预报的状态自适应隐藏扰动方法

    Hyan: State-Adaptive Hidden Perturbations for Efficient Ensemble Weather Forecasting

    [https://arxiv.org/abs/2612.05152](https://arxiv.org/abs/2612.05152)

    提出 Hyan 模型，通过对中间表示施加状态自适应的隐藏扰动，每个集合成员仅需一次前向传播即可生成集合天气预报，在推理成本仅为扩散方法约十分之一的情况下，取得与最先进方法相当甚至更优的预报精度。

    

    可靠的天气预报既需要准确的预测，也需要经过校准的不确定性估计，然而基于扩散模型的集合预报方法由于需要迭代采样，往往带来高昂的推理成本。我们提出了 Hyan，一个高效的集合天气预报模型，它通过对中间表示施加状态自适应的扰动来生成随机化预报，同时提出了其深度集成变体 Hyan DE。在每个注入层，一个轻量级的瓶颈网络从局部潜在特征预测混合系数，从而生成以大气状态为条件、在空间上变化的扰动。Hyan 在每个预报步骤中，每个集合成员只需一次前向传播。在 1.5° 分辨率的 WeatherBench2 基准上，Hyan DE 在前五个预报日内相对于 IFS ENS 平均降低 CRPS 达 8.22%，并以仅为 ArchesWeatherGen 10.51% 的推理成本实现了与之相当的性能。消融实验支持了……

    arXiv:2612.05152v1 Announce Type: new  Abstract: Reliable weather forecasting requires both accurate predictions and calibrated uncertainty estimates, yet diffusion-based ensemble methods often incur high inference costs due to iterative sampling. We propose Hyan, an efficient ensemble weather forecasting model that generates stochastic forecasts through state-adaptive perturbations of intermediate representations, and Hyan DE, its deep-ensemble variant. At each injection layer, a lightweight bottleneck network predicts mixing coefficients from local latent features, producing spatially varying perturbations conditioned on the atmospheric state. Hyan requires only one forward pass per ensemble member at each forecast step. On WeatherBench2 at $1.5^\circ$ resolution, Hyan DE reduces CRPS by an average of 8.22% relative to IFS ENS over the first five forecast days and achieves performance competitive with ArchesWeatherGen at only 10.51\% of its inference cost. Ablation experiments suppor
    
[^139]: 基于潜在流匹配的地震波场预测用于地震预警

    Forecasting Seismic Wavefields with Latent Flow Matching for Earthquake Early Warning

    [https://arxiv.org/abs/2612.05146](https://arxiv.org/abs/2612.05146)

    提出了基于潜在流匹配的生成模型GenWaveCastNet，仅用小型点源地震训练即可从15.6秒观测数据生成100秒的地震波场预测，为大地震预警提供了新的生成式解决方案。

    

    地震预警需要根据破裂起始后不久收集的地震观测资料，准确预测地面震动。预测大地震尤其具有挑战性，因为破裂可能仍在演化，且具有代表性的训练数据十分稀缺。我们提出了GenWaveCastNet，这是一种基于潜在流匹配的生成模型，用于学习未来地震波场的条件分布。为了降低计算成本，我们使用带有流匹配解码器的自编码器来学习波场块的紧凑时空表示。第二个流匹配模型在潜在空间中以自回归方式生成连续的波场块，使我们能够采样长序列的波场。仅使用小型点源地震进行训练，GenWaveCastNet就能根据15.6秒的观测数据生成100秒的预测。我们的模型在留出的点源地震测试中，波场预测误差均低于基线模型。

    arXiv:2612.05146v1 Announce Type: new  Abstract: Earthquake early warning requires accurate forecasts of ground shaking from seismic observations collected shortly after rupture onset. Forecasting large earthquakes is particularly challenging because the rupture may still be evolving and representative training data are scarce. We introduce GenWaveCastNet, a generative model based on latent flow matching that learns a conditional distribution of future seismic wavefields. To reduce computational cost, we learn a compact spatiotemporal representation of wavefield blocks using an autoencoder with a flow-matching decoder. A second flow-matching model generates successive blocks autoregressively in latent space, allowing us to sample long wavefield sequences. Trained only on small point-source earthquakes, GenWaveCastNet generates 100 s forecasts from 15.6 s of observations. Our model achieves lower wavefield prediction errors than the baselines on both held-out point-source earthquakes an
    
[^140]: 秩作为记忆旋钮：低秩回声状态网络的结构与极限

    Rank as a memory dial: structure and limits of low-rank echo state networks

    [https://arxiv.org/abs/2612.05144](https://arxiv.org/abs/2612.05144)

    该论文揭示了低秩回声状态网络中递归矩阵的秩 $r$ 如同“记忆旋钮”：它将线性记忆容量严格限制在 $r+d_{\mathrm{in}}$ 以内，并将闭环生成信号的维数限制在 $r+d$ 以内，而与神经元总数 $N$ 无关。

    

    我们研究回声状态网络，其递归矩阵是一个秩为 $r$ 的固定随机矩阵（$r$ 远小于神经元数量 $N$），形式为 $W=UV^\top$，且仅训练线性读出层。$r$ 维潜状态 $z=V^\top x$ 遵循一个封闭的递归，正如低秩递归网络中已知的那样；我们阐明了这对储备池计算意味着什么。储备池的回声状态性质等价于潜递归的回声状态性质。对于每条轨迹，$N-r$ 个条件李雅普诺夫指数等于 $\log(1-a)$（其中 $a$ 为泄漏率），其余指数则等于潜递归的李雅普诺夫指数。在闭环模式下，该网络是一个维数至多为 $r+d$ 的自治映射（$d$ 为输出维数），因此无论 $N$ 多大，它所生成信号的延迟重构维数至多为 $r+d$。线性记忆容量至多为 $r+d_{\mathrm{in}}$。在包含八个任务的基准测试中，超参数基于验证数据选取……

    arXiv:2612.05144v1 Announce Type: new  Abstract: We study echo state networks whose recurrent matrix is a fixed random matrix of rank $r$ much smaller than the number of neurons $N$, $W=UV^\top$, with only the linear readout trained. The $r$-dimensional latent state $z=V^\top x$ obeys a closed recursion, as is known for low-rank recurrent networks; we work out what this implies for reservoir computing. The echo state property of the reservoir is equivalent to that of the latent recursion. For every trajectory, $N-r$ conditional Lyapunov exponents equal $\log(1-a)$, where $a$ is the leak rate, and the remaining ones are those of the latent recursion. In closed loop the network is an autonomous map of dimension at most $r+d$, with $d$ the output dimension, so the signals it generates have delay-reconstruction dimension at most $r+d$ for any $N$. The linear memory capacity is at most $r+d_{\mathrm{in}}$. In a benchmark on eight tasks, with hyperparameters selected on validation data and p
    
[^141]: GROVE：重新思考功能条件蛋白质设计的评估——目标特异性还是参考重叠？

    GROVE: Rethinking Evaluation of Function-Conditioned Protein Design -- Target Specificity or Reference Overlap?

    [https://arxiv.org/abs/2612.05134](https://arxiv.org/abs/2612.05134)

    该论文提出 GROVE 框架，通过参考对照与同任务目标排序两项互补审计，在候选层面诊断功能条件蛋白质设计的高比对得分究竟是真实的目标特异性还是仅源于参考序列重叠。

    

    功能条件蛋白质设计旨在将功能规范映射到蛋白质序列。现有基准测试在报告新颖性和多样性的同时，还会报告序列比对得分和可折叠性。然而，这些测量无法区分高比对得分究竟反映了对目标功能的真实响应、与参考序列的重叠，还是与众多功能规范的普遍兼容性。在公开的 PDFBench 输出结果上，精确检索在两种任务设置下的比对得分均超过了被评估的生成器；相反，无条件（无功能引导）的蛋白质语言模型虽在很大程度上通过了参考门槛，但其对所分配功能规范的排序却接近随机水平。为此，我们提出 GROVE——一种候选级别的诊断向量，包含两项互补的审计：参考对照测试检验生成序列相对固定对照的目标偏好，并结合声明的参考门槛；同任务目标排序则将所分配的功能规范与完整任务池进行比较。此外，结构与注释证据仍作为独立的辅助诊断。InterPro 条件

    arXiv:2612.05134v1 Announce Type: new  Abstract: Function-conditioned protein design maps a functional specification to a protein sequence. Benchmarks report alignment and foldability alongside novelty and diversity. These measurements do not identify whether a high alignment score reflects target response, reference overlap, or compatibility with many specifications. On public PDFBench outputs, exact retrieval outscores the evaluated generators on alignment in both task settings. Conversely, unconditioned protein language models largely clear the reference gate while ranking their assigned specification near chance. We introduce GROVE, a candidate-level diagnostic vector with two complementary audits. Reference control tests target preference over a fixed control together with a declared-reference gate; same-task target ranking compares the assigned specification against the full task pool. Structural and annotation evidence remain separate supporting diagnostics. InterPro conditionin
    
[^142]: Mem-∞：测试时演化的记忆嵌入模型

    Mem-$\infty$: Test-time Evolving Memory Embedding Models

    [https://arxiv.org/abs/2612.05129](https://arxiv.org/abs/2612.05129)

    Mem-∞ 提出了一系列记忆嵌入模型，通过演化的情景状态与低秩耦合机制端到端地实现记忆的形成、修订、保留与回忆，以取代传统手工设计的记忆脚手架。

    

    长期记忆支撑着基础模型智能体跨会话、跨任务地运行。现有的记忆系统将记忆的形成、修订、保留与回忆委托给复杂的手工设计外部脚手架。我们探索一种可扩展的端到端替代方案——Mem-∞，这是一系列记忆嵌入模型（Mem-∞-1B 和 Mem-∞-4B），它们通过演化的情景状态来执行这些功能。Mem-∞ 实现了印象式生成记忆：一个学习得到的参数更新器持续将新输入的经验积累到关联状态中，该状态通过低秩耦合重塑记忆生成器的参数。针对每个问题，演化的生成器即时产生一个朦胧的记忆嵌入，用于证据检索。我们通过以下方式训练 Mem-∞：（i）对比证据监督与经验回放，以学习准确且持久的回忆能力；（ii）嵌入空间强化学习，以提升下游任务的效用。

    arXiv:2612.05129v1 Announce Type: cross  Abstract: Long-term memory supports foundation-model agents across sessions and tasks. Existing memory harnesses entrust memory formation, revision, retention, and recall to elaborate, hand-designed external scaffolds. We explore a scalable, end-to-end alternative with Mem-$\infty$, a family of memory embedding models (Mem-$\infty$-1B and Mem-$\infty$-4B) that perform these functions through an evolving episodic state. Mem-$\infty$ realizes impressionistic generative memory: a learned parameter updater continually accumulates incoming experience into an associative state that reshapes the memory generator's parameters through low-rank coupling. For each question, the evolving generator produces a hazy memory embedding just in time for evidence retrieval. We train Mem-$\infty$ with (i) contrastive evidence supervision and replay to learn accurate, persistent recall and (ii) embedding-space reinforcement learning to improve downstream utility. Wit
    
[^143]: 分布鲁棒约束线性控制中仿射策略的最优性

    Optimality of Affine Policies in Distributionally Robust Constrained Linear Control

    [https://arxiv.org/abs/2612.05120](https://arxiv.org/abs/2612.05120)

    本文首次证明了当动作受系统状态约束时，只要分布模糊集满足按列可分解性，多阶段分布鲁棒线性控制问题中就存在最优仿射策略，且其系数可通过显式的低维递归计算得到。

    

    本文研究了在具有线性系统动力学和受约束动作空间的分布鲁棒控制问题中，仿射策略何时是最优的。我们确定了分布模糊集的按列可分解性这一透明条件，该条件确保最坏情形延续算子具有保持仿射性的性质。我们证明，这一结构性质与 [Ning and Sobel, 2019] 提出的按坐标可分解的动作空间相结合时，可以保证最优仿射策略的存在性。在有限时域问题中，该最优策略的系数可以通过显式的低维递归计算得到。据我们所知，这是在动作受系统状态约束的条件下，关于多阶段分布鲁棒控制的第一个一般性仿射最优性结果。我们通过针对基于矩、Wasserstein 和 Kullback–Leibler 模糊集的对偶重构，展示了该框架的适用性。

    arXiv:2612.05120v1 Announce Type: cross  Abstract: This paper studies when affine policies are optimal in distributionally robust control problems with linear system dynamics and constrained action spaces. We identify column-wise decomposability of the distributional ambiguity sets as a transparent condition that ensures the worst-case continuation operator is affinity-preserving. We demonstrate that this structural property, when combined with the coordinate-wise decomposable action spaces of [Ning and Sobel,2019], guarantees the existence of an optimal affine policy. The coefficients of this optimal policy can be computed through explicit lower-dimensional recursions in finite-horizon problems. To the best of our knowledge, this is the first general affine-optimality result for multistage distributionally robust control when actions are constrained by the system state. We illustrate the framework's applicability with dual reformulations for moment-based, Wasserstein, and Kullback--Le
    
[^144]: TRACE：面向预训练心电图基础模型的持续学习

    TRACE: Continual Learning for Pretrained ECG Foundation Models

    [https://arxiv.org/abs/2612.05106](https://arxiv.org/abs/2612.05106)

    提出 TRACE 方法，通过引入临床形态学和导联解析的多尺度波形先验来增强冻结的基础模型表示，从而解决预训练心电图基础模型在新诊断顺序到达、无法存储历史数据情况下的无回放多标签持续学习难题。

    

    心电图（ECG）基础模型已展现出强大的可迁移性，然而真实的临床部署需要对不断演变的诊断标签、患者人群和采集条件进行持续学习（CL）。在这项工作中，我们研究了预训练心电图基础模型的无回放多标签持续学习问题，即新诊断按顺序到达且历史心电图记录无法存储的场景。我们的分析表明，该设置不同于经典的面向视觉的预训练持续学习：任务级提示对于高度相似的心电图诊断而言过于粗糙，冻结的解析分类器虽稳定但边界不完整，且表示漂移会破坏细粒度的波形判别能力。受这些发现的启发，我们提出了面向持续心电图诊断的任务不变表示增强方法（TRACE）。TRACE 通过临床形态学与导联解析的多尺度波形先验来丰富冻结的基础模型表示，同时保持……（摘要在此处截断）

    arXiv:2612.05106v1 Announce Type: new  Abstract: Electrocardiogram (ECG) foundation models have shown strong transferability, yet real clinical deployment requires continual learning (CL) of evolving diagnostic labels, patient populations, and acquisition conditions. In this work, we study replay-free multi-label CL for pretrained ECG foundation models, where new diagnoses arrive sequentially and historical ECG records cannot be stored. Our analysis shows that this setting differs from classical vision-oriented pretrained CL: task-level prompts are too coarse for highly similar ECG diagnoses, frozen analytic classifiers provide stable but incomplete boundaries, and representation drift disrupts fine-grained waveform discrimination. Motivated by these findings, we propose Task-invariant Representation Augmentation for Continual ECG Diagnosis (TRACE). TRACE enriches frozen foundation representations with clinical morphology and lead-resolved multiscale waveform priors while maintaining a
    
[^145]: 图神经网络能学会彩色 $k$-路问题吗？

    Can Graph Neural Networks Learn Colorful $k$-Path?

    [https://arxiv.org/abs/2612.05095](https://arxiv.org/abs/2612.05095)

    该论文证明，在足够大的隐藏维度下，随机初始化的 Max-GNN 能够通过“Max 邻域展开类型”区分不同局部邻域模式，从而仅凭最终标签（无需中间 DP 状态监督）就能学会彩色 k-路这一动态规划任务。

    

    许多图的动态规划算法都是利用邻居顶点的状态来更新每个顶点的状态，其更新形式与图神经网络中的消息传递具有相同的局部结构。我们提出这样一个问题：这种共享的局部更新结构是否足以让 GNN 仅依靠最终标签来学习一个动态规划任务，而无需对中间 DP 状态进行监督。我们针对彩色 k-路（colorful k-path）问题来研究这个问题。给定一个 k-着色图和一个顶点 v，目标是判断是否存在一条以 v 为终点且包含 k 个顶点的彩色路径。我们分析了一个以随机高斯权重初始化的 Max-GNN，其后接一个固定的随机 ReLU 特征映射和一个可训练的线性读出层。我们的第一个结果表明，对于足够大的隐藏维度，该随机 Max-GNN 会为具有不同局部模式的顶点分配不同的向量。我们将这些模式形式化为“Max 邻域展开类型”。我们的第二个结果表明，在随机 Re……（原文摘要至此截断）

    arXiv:2612.05095v1 Announce Type: new  Abstract: Many graph dynamic-programming algorithms update the state of each vertex from the states of its neighbors, in the same local form as message passing in graph neural networks. We ask whether this shared local update structure is sufficient for a GNN to learn a dynamic-programming task from final labels alone, without supervision of intermediate DP states. We study this question for the colorful k-path problem. Given a k-colored graph and a vertex v, the goal is to decide whether there is a colorful path on k vertices ending at v. We analyze a Max-GNN initialized with random Gaussian weights, followed by a fixed random ReLU feature map and a trainable linear readout.   Our first result shows that, for a sufficiently large hidden dimension, the random Max-GNN assigns different vectors to vertices with different local patterns. We formalize these patterns as Max neighborhood-unfolding types. Our second result shows that, after the random Re
    
[^146]: 以新视角看问题：面向科学发现的递归目标分支方法

    In a New Light: Recursive Goal Branching for Scientific Discovery

    [https://arxiv.org/abs/2612.05089](https://arxiv.org/abs/2612.05089)

    该论文提出递归目标分支（RGB）框架，通过从现有探索中识别探索不足的观察并据此生成新的独立目标，将科学发现的探索范围从固定目标下的求解轨迹扩展到研究目标本身。

    

    科学发现要求智能体超越现有知识，利用探索性证据不断改进其假设和研究策略。然而，当前的方法通常在固定目标下运行，将探索限制在原始任务设定所预期的问题和证据范围内。在实践中，实证观察往往会浮现出超出其获取动机目标之外的未解决问题，而追求这些问题可以揭示固定目标探索所遗漏的证据。基于这一洞察，我们提出了递归目标分支，这是一个将探索范围从求解轨迹扩展到研究目标本身的框架。RGB 不是反复搜索固定目标的解决方案，而是从现有探索中识别探索不足的观察结果，并利用它们生成新的独立目标。然而，在目标空间中进行搜索带来了一个根本性的挑战……

    arXiv:2612.05089v1 Announce Type: new  Abstract: Scientific discovery requires agents to move beyond existing knowledge, leveraging exploratory evidence to continuously refine their hypotheses and research strategies. However, current approaches typically operate under a fixed goal, limiting exploration to the questions and evidence anticipated by the original task formulation. In practice, empirical observations often surface unresolved questions beyond the goal motivating their acquisition, and pursuing these questions can uncover evidence that fixed-goal exploration misses. Building on this insight, we propose Recursive Goal Branching (\textbf{RGB}), a framework that expands exploration from solution trajectories to research goals themselves. Rather than repeatedly searching for solutions to a fixed goal, \textbf{RGB} identifies underexplored observations from existing explorations and uses them to generate new, standalone goals. Searching over goals, however, presents a fundamental
    
[^147]: 首尔世界模型2：从地面到天空的真实城市智能体仿真

    Seoul World Model 2: Agentic Simulation of a Real City from Ground to Sky

    [https://arxiv.org/abs/2612.05086](https://arxiv.org/abs/2612.05086)

    SWM2是一个智能体世界模拟器，能够根据自然语言查询自动推断场景约束并规划相应高度的相机路线，实现从街道到空中多视角的真实城市场景仿真。

    

    在真实城市中模拟一个假设场景，不仅仅是渲染它：还必须确定该场景在该地点意味着什么，以及从何处、以何种高度进行观察。淹没一个城区的洪水最好从高空俯瞰；而一棵倒向街道的树，则最好从地面观察。最近提出的真实城市世界模型——首尔世界模型（SWM1）——能够通过检索街景图像渲染横跨首尔的远程视频，但它将这些决策留给用户指定的文本提示和相机路径，并且只能从街道层面观察城市。为缓解这些局限，我们提出了首尔世界模型2（SWM2），这是一个智能体世界模拟器，能够根据自然语言查询自主做出上述决策，并从街道层面到空中视角对城市进行观察。其智能体工作流程从地形、建筑及其他地理空间记录中推导场景约束，并在场景所需的高度规划相机路线。随后，它会继续……

    arXiv:2612.05086v1 Announce Type: cross  Abstract: Simulating a hypothetical scenario in a real city requires more than rendering it: one must determine what the scenario implies at that location, and where and from what height to observe it. A flood spreading across a district is best seen from above; a tree falling onto a street, from the ground. A recent real-city world model, Seoul World Model (SWM1), renders long-range videos across Seoul from retrieved street-view images, but it leaves these decisions to user-specified text prompts and camera paths, and it observes the city only from street level. To mitigate these limitations, we present Seoul World Model 2 (SWM2), an agentic world simulator that makes these decisions from a natural-language query and observes the city from street level to aerial views. Its agentic workflow derives scenario constraints from terrain, building, and other geospatial records, and plans a camera route at the altitude the scenario calls for. It then e
    
[^148]: 图灵等价性与用连续思维链Softmax Transformer刻画P类问题

    Turing Equivalence and Characterizing P with Chain of Continuous Thought Softmax Transformers

    [https://arxiv.org/abs/2612.05083](https://arxiv.org/abs/2612.05083)

    本文证明带连续思维链的普通softmax Transformer具有图灵等价的计算能力，并刻画了其在多项式步内可识别的语言类别（即P类）。

    

    语言模型通常通过逐个生成token的方式产生思维链。连续思维链是一种在连续隐空间中执行中间推理步骤的潜在推理架构。它在每一步将完整的最后一层隐向量直接馈入下一步，使模型能够在生成最终答案之前，在连续向量中存储和更新中间结果。在需要搜索证明的逻辑推理任务上，Coconut比显式思维链取得了更高的准确率。已有的理论工作也研究了连续反馈如何解决诸如图可达性等问题。在本文中，我们研究Coconut的推理表达能力：一个仅带有连续反馈的普通因果softmax解码器Transformer能否模拟任意图灵机？这类Transformer在多项式次数的前馈步骤中能够识别哪些语言？

    arXiv:2612.05083v1 Announce Type: new  Abstract: Language models typically produce a chain of thought by generating one token at a time. Chain of Continuous Thought (Coconut) is a latent reasoning architecture that carries out intermediate reasoning steps in a continuous hidden space. It feeds the entire final-layer hidden vector at each step directly into the next step, allowing the model to store and update intermediate results in continuous vectors before generating an answer. On logical reasoning tasks that require searching for a proof, Coconut achieved higher accuracy than the explicit chain of thought. Theoretical work has also studied how continuous feedback can solve problems such as graph reachability. In this paper, we investigate the reasoning expressive power of Coconut: Can an ordinary causal softmax decoder only transformer (abbr. transformer) with continuous feedback simulate any Turing machine? Which languages can such transformers recognize with polynomially many feed
    
[^149]: LLMDP-U：将大语言模型推理编译为持久化的时间序列异常检测器

    LLMDP-U: Compiling LLM Reasoning into Persistent Time-Series Anomaly Detectors

    [https://arxiv.org/abs/2612.05082](https://arxiv.org/abs/2612.05082)

    LLMDP-U创新性地让LLM充当“检测器编译器”，根据时间序列统计画像生成并验证专属的Python异常评分程序，程序脱离LLM即可持久运行，在TSB-AD-U Eval-350上取得排行榜第三的成绩。

    

    大语言模型（LLM）能够将异常检测适配到异构时间序列，但近期基于LLM的检测器让模型始终处于评分循环中，使分数生成与反复的上下文构建和模型推理相互耦合。我们提出LLMDP-U，它将LLM用作检测器编译器：基于参考前缀的统计画像和数值接口，LLM生成并验证一个针对特定序列的Python程序，该程序可输出多个连续的异常分数。所保留的程序随后无需再调用LLM即可执行，并通过固定的无标签排序融合产生最终分数。在TSB-AD-U Eval-350数据集上进行的离线与直推式评估中，由Opus编译的程序达到0.5498的平均VUS-PR，相比无LLM的Canonical Program提升+0.0500，位列排行榜第三。在共享协议下，性能从Haiku到Sonnet再到Opus逐步提升，而同等规模的穷举原语库未能再现这一优势……

    arXiv:2612.05082v1 Announce Type: cross  Abstract: Large language models (LLMs) can adapt anomaly detection to heterogeneous time series, but recent LLM-based detectors keep the model in the scoring loop, coupling score production to repeated context construction and model inference. We introduce LLMDP-U, which uses an LLM as a detector compiler: from a statistical profile of a reference prefix and a numerical interface, it generates and validates a series-specific Python program that emits multiple continuous anomaly scores. The retained program then executes without further LLM calls, and a fixed label-free rank fusion produces the final score. Evaluated offline and transductively on TSB-AD-U Eval-350, Opus-compiled programs achieve 0.5498 Average VUS-PR, a +0.0500 gain over a no-LLM Canonical Program and the third-highest result on the leaderboard. Performance increases from Haiku to Sonnet to Opus under a shared protocol, while a matched-size exhaustive primitive bank does not repr
    
[^150]: 面向GXS银行可审计信用评分的符号知识蒸馏

    Symbolic Knowledge Distillation for Auditable Credit Scoring at GXS Bank

    [https://arxiv.org/abs/2612.05081](https://arxiv.org/abs/2612.05081)

    该论文提出TRACE-SR框架，通过符号回归将高性能黑盒教师模型蒸馏为紧凑、可审计且可由领域专家约束的信用评分方程，并在GXS银行生产环境中实现了透明度与预测性能（样本外AUC 0.769）的良好平衡。

    

    金融机构在信用评分中面临预测性能与透明度之间的权衡。黑盒模型能够从多样化的承保数据中学习复杂模式，但银行同时也需要可检查、可复现并可集成到现有决策系统中的评分逻辑。我们与新加坡数字银行GXS Bank合作，针对信用记录薄弱的自雇申请人开发了TRACE-SR（通过符号回归实现透明、可审计的信用方程）。该流程训练一个高容量教师模型，并通过符号回归将其预测蒸馏为紧凑的方程。领域专家引导特征选择，并在复杂度、时间稳定性以及所选特征效应方向等约束下对候选方程进行审查。经过治理的选择过程产生了一个包含14项的紧凑方程，其样本外AUC为0.769，而教师模型为0.801。在银行生产环境中进行的为期四个月的试点

    arXiv:2612.05081v1 Announce Type: new  Abstract: Financial institutions face a trade-off between predictive performance and transparency in credit scoring. Black-box models can learn complex patterns from diverse underwriting data, but banks also need scoring logic that can be inspected, reproduced, and integrated into existing decision systems. Working with GXS Bank, a Singapore digital bank, we developed TRACE-SR (TRansparent, Auditable Credit Equations via Symbolic Regression) for thin-file, self-employed applicants. The pipeline trains a high-capacity teacher and distills its predictions into compact equations through symbolic regression. Domain experts guide feature selection and review candidates under constraints on complexity, temporal stability, and the direction of selected feature effects. Governed selection produced a compact 14-term equation with an out-of-time AUC of 0.769, compared with 0.801 for the teacher. During a four-month pilot in the bank's production environment
    
[^151]: 通过惰性规则学习实现快速且可解释的序列分类

    Fast and Interpretable Sequence Classification through Lazy Rule Learning

    [https://arxiv.org/abs/2612.05078](https://arxiv.org/abs/2612.05078)

    该论文提出一种基于惰性学习策略的快速可解释序列分类方法，通过为每个测试序列独立学习仅由一个短判别子序列及其类别标签构成的局部最优规则，在保持有竞争力的预测性能的同时，实现了更简洁透明的分类解释。

    

    序列分类是一个重要的模式识别问题，在各个领域都有广泛的应用。然而，现有方法主要侧重于提高预测准确性，只有少数尝试增强可解释性。这些方法往往受到分类器构建计算成本高、难以对每个单独序列提供精确解释等问题的阻碍。为了解决这些问题，我们提出了一种快速且可解释的序列分类方法，该方法采用惰性学习策略为每个测试序列独立学习局部最优规则。每条规则仅由一个简短且具有判别性的子序列及其对应的类别标签组成，从而提供更准确、更透明的分类决策。在真实数据集上的大量实验表明，我们的方法在提供更简洁的解释和良好效率的同时，实现了具有竞争力的预测性能。

    arXiv:2612.05078v1 Announce Type: new  Abstract: Sequence classification is a crucial pattern recognition issue with many applications in various domains. However, existing methods primarily focus on improving the predictive accuracy, with only a few attempts to enhance interpretability. These approaches are often hindered by high computational cost in classifier construction, difficulty in providing precise explanations for each individual sequence, etc. To address these issues, we propose a fast and interpretable sequence classification method that independently learns the local optimal rule for each test sequence using a lazy learning strategy. Each rule is only made up of one short and discriminative subsequence and its corresponding class label, offering a more accurate and transparent classification decision. Extensive experiments on real-world data sets demonstrate that our method achieves competitive predictive performance while offering more concise explanations and favorable 
    
[^152]: 针对视觉语言模型的系统提示词提取攻击

    System Prompt Extraction against Vision-Language Models

    [https://arxiv.org/abs/2612.05070](https://arxiv.org/abs/2612.05070)

    该论文首次提出了针对视觉语言模型的视觉模态系统提示词提取攻击，利用视觉标记被投影到文本嵌入空间的特性，通过图像这一全新的攻击向量迫使模型泄露其隐藏的系统提示词。

    

    系统提示词是已部署视觉语言大模型（VLLMs）的基础组成部分，它使服务提供商能够通过在推理时前置到用户输入的机密指令来塑造模型行为、强制执行使用政策并嵌入专有业务逻辑。由于这些指令通常包含竞争优势和敏感的运营细节，部署组织将其视为受保护的资产。先前的研究已证明系统提示词容易受到提取攻击，即攻击者通过构造恶意查询来迫使模型泄露其隐藏的上下文。然而，现有攻击仅在文本模态下运作，将视觉通道作为攻击向量尚未被探索。这是一个重大的疏忽：视觉标记被投影到文本嵌入空间中，使得图像成为处理系统提示词的解码器的同等输入……

    arXiv:2612.05070v1 Announce Type: new  Abstract: System prompts are a foundational component of deployed vision-language large models (VLLMs), enabling service providers to shape model behavior, enforce usage policies, and embed proprietary business logic through confidential instructions prepended to user inputs at inference time. As these instructions frequently encode competitive advantages and sensitive operational details, they are treated as protected assets by deploying organizations. Prior work has demonstrated that system prompts are susceptible to extraction attacks, wherein adversaries construct malicious queries to coerce a model into disclosing its hidden context. However, existing attacks operate exclusively in the textual modality, leaving the visual channel entirely unexplored as an attack vector. This is a significant oversight: visual tokens are projected into the text embedding space, making the image a co-equal input to the decoder that processes the system prompt, 
    
[^153]: 编码时代中用于投机解码的原生草稿架构

    Native Draft Architectures for Speculative Decoding in the Coding Era

    [https://arxiv.org/abs/2612.05048](https://arxiv.org/abs/2612.05048)

    该论文提出Spancast，一种采用分组状态通道实现有状态循环并结合掩码并行树解码的原生非Transformer草稿架构，充分利用代码语法可预测、标识符重复的独特结构，显著加速大语言模型的代码生成。

    

    现代人工智能日益依赖于通过迭代生成和编辑代码来完成任务的语言模型智能体。反复生成长代码块使得逐token解码成为主要的延迟瓶颈。投机解码通过将快速的草稿模型与并行的目标模型验证相结合，在保持模型输出不变的同时加速生成过程。与自然语言不同，可执行代码主要由可预测的语法和重复出现的标识符组成，其间偶尔出现分支点。然而，现有的投机解码方法未能利用代码的独特结构。基于学习的草稿模型依赖于为单步文本预测设计的无状态Transformer模块，而检索方法则局限于精确的子串复制。我们提出了Spancast，这是一种采用掩码并行树解码的原生非Transformer草稿架构。Spancast用分组状态通道取代Transformer层，实现跨token的有状态循环。

    arXiv:2612.05048v1 Announce Type: cross  Abstract: Modern AI increasingly relies on language model agents that solve tasks by iteratively generating and editing code. Repeatedly producing long code blocks makes token-by-token decoding a major latency bottleneck. Speculative decoding accelerates generation while preserving model outputs by combining a fast draft model with parallel target verification. Unlike natural language, executable code consists largely of predictable syntax and repeated identifiers broken by occasional branching points. However, existing speculative decoding methods fail to exploit the distinct structure of code. Learned drafters rely on stateless Transformer blocks designed for single-step text prediction, while retrieval methods stop at exact substring copies. We introduce Spancast, a native non-Transformer draft architecture with Masked Parallel Tree Decoding. Spancast replaces Transformer layers with Grouped State Channel for stateful recurrence across tokens
    
[^154]: 面向时间序列预测的基于重构的Sobolev监督

    Reconstruction-Based Sobolev Supervision for Time Series Forecasting

    [https://arxiv.org/abs/2612.05039](https://arxiv.org/abs/2612.05039)

    提出Sobolev损失，通过可微函数重构同时监督预测值与导数，并借助残差自相关诊断自动校准变量特定的重构带宽，从而更好地捕捉时间序列预测中的时间演化信息。

    

    arXiv:2612.05039v1 公告类型：新。摘要：时间序列预测的标准训练目标主要惩罚逐点数值误差，对于预测在预测时域内的演变方式所提供的显式监督有限。导数对齐提供了一种捕捉这种时间演变的自然方法，然而对离散观测进行数值微分对噪声和高频扰动高度敏感。我们提出Sobolev损失，这是一种通过可微函数重构实现数值与导数监督的预测目标。具体而言，该方法将预测序列和目标序列重构为平滑函数，在原始时间戳处对齐其重构值和解析导数，并监督重构残差以保留平滑表示之外的信息。我们对训练数据执行残差自相关诊断，以自动校准针对特定变量的重构带宽。

    arXiv:2612.05039v1 Announce Type: new  Abstract: Standard training objectives for time series forecasting primarily penalize pointwise value errors, providing limited explicit supervision over how predictions evolve over the forecasting horizon. Derivative alignment offers a natural way to capture such temporal evolution, while numerical differentiation of discrete observations is highly sensitive to noise and high-frequency perturbations. We propose Sobolev Loss, a forecasting objective that enables value and derivative supervision through differentiable function reconstruction. Specifically, it reconstructs predicted and target sequences as smooth functions, aligns their reconstructed values and analytic derivatives at the original timestamps, and supervises the reconstruction residuals to preserve information outside the smooth representation. We perform residual autocorrelation diagnostics on the training data to automatically calibrate variable-specific reconstruction bandwidths, 
    
[^155]: 时间序列基础模型中通用性的代价：面向年度预测的GRAIN

    The Price of Generality in Time Series Foundation Models: GRAIN for Yearly Forecasting

    [https://arxiv.org/abs/2612.05032](https://arxiv.org/abs/2612.05032)

    该论文受James-Stein现象启发，提出“通用性代价”理论，解释了时间序列基础模型为何在特定领域表现次优，并据此开发了GRAIN模型用于解决预训练语料中长期被忽视的年度时间序列预测问题。

    

    基础模型通常作为通才进行训练，针对广泛且异构任务上的平均预测性能进行优化。受经典的James-Stein现象启发，我们建立了一套理论，解释了为什么这类模型尽管在总体上表现强劲，但在特定领域上仍可能表现次优。我们将预训练解释为在语料库诱导的任务先验下的经验贝叶斯风险最小化，并将“通用性代价”定义为使用针对更广泛总体优化的规则时，在目标领域上产生的超额风险。虽然这一论证广泛适用于各类基础模型，但其实际意义主要体现在提示中信息量有限的情形。因此，我们将年度预测作为该理论的一个具体应用进行研究。年度时间序列具有重要的实际价值，但在现有预训练语料库中系统性代表性不足，且其较短的历史长度给预测带来了挑战……

    arXiv:2612.05032v1 Announce Type: new  Abstract: Foundation models are typically trained as generalists, optimised for average predictive performance across broad and heterogeneous tasks. Motivated by the classical James-Stein phenomenon, we develop a theory that explains why such models can remain suboptimal on specific domains despite strong aggregate performance. We interpret pretraining as empirical Bayes-risk minimisation under a corpus-induced task prior, and define the \emph{price of generality} as the excess risk incurred on a target domain when using a rule optimised for a broader population.   While the argument applies broadly to foundation models, it has practical relevance mostly for cases with a limited amount of information in the prompt. Consequently, we study yearly forecasting as a concrete application of this theory. Yearly series are practically important but systematically underrepresented in existing pretraining corpora, and their short histories make predictions 
    
[^156]: 在使用层级相关性传播解释Transformer时保持相关性守恒

    Conserving Relevance in Explaining Transformers with Layer-Wise Relevance Propagation

    [https://arxiv.org/abs/2612.05029](https://arxiv.org/abs/2612.05029)

    该论文通过提出Softmax-IG（基于积分梯度的softmax传播规则）等两条传播规则扩展AttnLRP，使其在解释Transformer时能够同时实现数值稳定性、向query和key分配相关性以及保持相关性守恒。

    

    层级相关性传播在计算机视觉中被广泛用于解释神经网络的预测：该方法将相关性从输出逐层反向传播至输入像素，同时保持总相关性守恒。LRP已被扩展应用于Transformer，但目前尚无现有扩展方法能同时实现数值稳定性、将相关性分配至query和key、以及在Transformer中保持相关性守恒这三个目标。我们基于注意力感知LRP（AttnLRP）构建方法，该方法是数值稳定的且能将相关性分配至query和key，但由于线性化误差和softmax的结构性偏差，其在注意力机制中无法保持相关性守恒。为了同时满足这三点，我们用两条传播规则扩展了AttnLRP，每条规则消除上述两个原因之一。（1）Softmax-IG是一种基于积分梯度的softmax传播规则，它消除了线性化误差；其离散化版本包含了……（摘要在此处截断）

    arXiv:2612.05029v1 Announce Type: cross  Abstract: Layer-wise Relevance Propagation (LRP) is widely used in computer vision to explain the predictions of neural networks: the method propagates relevance layer by layer from the output back to the input pixels while conserving the total relevance. LRP has been extended to Transformers, but no existing extension simultaneously achieves numerical stability, distributes relevance to the query and key, and conserves relevance in Transformers. We build on Attention-Aware LRP (AttnLRP), which is numerically stable and distributes relevance to the query and key but does not conserve relevance in attention, owing to linearization error and the structural bias of softmax. To satisfy all three, we extend AttnLRP with two propagation rules, each of which eliminates one of these causes. (1) Softmax-IG is a softmax propagation rule based on Integrated Gradients that eliminates linearization error; its discretized version includes the softmax rule of 
    
[^157]: PEACH：利用视觉-语言-动作模型与高速视觉抓取快速加速运动的物体

    PEACH: Grasping Fast, Accelerating Objects with a VLA and High-Speed Vision

    [https://arxiv.org/abs/2612.05027](https://arxiv.org/abs/2612.05027)

    PEACH通过轻量级高速视觉模块显式估计物体运动状态，并结合异步流匹配动作专家持续更新动作，使预训练VLA模型能够抓取快速加速运动的物体，突破了感知延迟这一瓶颈。

    

    视觉-语言-动作（VLA）模型近来已被应用于运动物体，但大多仅在最高约1 m/s的速度下进行了评估，而对于更快的物体，则主要以击打或在飞行中接住的方式处理，这种方式比抓取能容忍更大的误差。先前的工作致力于减少或补偿推理延迟；我们假设感知仍然是瓶颈：（假设1）显式估计物体的运动——这是大多数VLA和世界动作模型（WAM）所缺乏的——使策略能够在存在延迟的情况下匹配物体的运动；（假设2）将高帧率观测直接输入动作生成过程，可以使该估计对快速加速的物体保持最新。在此，我们提出PEACH：基于高速视觉的VLA感知增强敏捷控制。它通过一个轻量级快速模块增强预训练的VLA，该模块以每秒数百帧的速率读取高速视觉，并将物体的运动状态编码为运动特征；同时配备一个异步流匹配动作专家，可持续更新动作。

    arXiv:2612.05027v1 Announce Type: cross  Abstract: Vision-language-action (VLA) models have recently been applied to moving objects, but they have mostly been evaluated at up to about 1 m/s, and faster objects have mainly been struck or caught in flight, which tolerates larger errors than grasping. Prior work reduces or compensates for inference latency; we hypothesize that perception remains the bottleneck: (H1) explicitly estimating the object's motion, which most VLAs and world action models (WAMs) lack, lets a policy match it despite latency, and (H2) high-rate observations fed directly to action generation keep this estimate fresh for fast, accelerating objects. Here, we propose PEACH: Perception-Enhanced Agile Control of VLAs with High-Speed Vision. It augments a pretrained VLA with a lightweight fast module that reads high-speed vision at hundreds of fps and encodes the object's motion state into a motion feature, and with an asynchronous flow-matching action expert that updates
    
[^158]: 通过稀疏编码从演示中学习可复用动作

    Learning Reusable Actions from Demonstrations via Sparse Coding

    [https://arxiv.org/abs/2612.05023](https://arxiv.org/abs/2612.05023)

    该论文提出基于稀疏编码的框架，直接从演示中学习可复用的LoRA动作适配器字典及组合路由器，使机器人策略无需预定义动作基元即可通过重组已学动作组件泛化到新任务。

    

    现有的通用机器人策略通过任务条件化的行为克隆来学习多样化行为，但通常需要大量的演示数据。相比之下，基于工具的方法能够实现显式的动作复用，但依赖于预定义的动作基元。在本工作中，我们通过稀疏编码直接从演示中学习可复用的动作组件，从而将这两种范式联系起来。我们不是在动作空间中显式定义基元，而是在参数空间中将行为表示为轻量级LoRA适配器的稀疏组合。受K-SVD算法及其利用冗余字典进行稀疏表示的启发，我们引入了一个有原则性的框架，该框架学习一个可复用动作适配器字典，以及一个能有选择性地组合这些适配器的路由器。该框架使机器人策略能够通过重新组合先前学习到的动作组件来泛化到新任务。

    arXiv:2612.05023v1 Announce Type: cross  Abstract: Existing generalist robot policies learn diverse behaviors through task-conditioned behavior cloning but often require extensive demonstrations. In contrast, tool-based approaches enable explicit action reuse but rely on predefined action primitives. In this work, we bridge these two paradigms by learning reusable action components directly from demonstrations via sparse coding. Rather than explicitly defining primitives in the action space, we represent behaviors in the parameter space as sparse combinations of lightweight LoRA adapters. Inspired by K-SVD and its use of redundant dictionaries for sparse representation, we introduce a principled framework that learns a dictionary of reusable action adapters and a router that selectively composes them. This framework enables robot policies to generalize to novel tasks by recombining previously learned action components.
    
[^159]: 金融可比公司与行业可比公司：来自深度学习和人工智能的证据

    Financial Versus Industry Comparables: Evidence from Deep Learning and AI

    [https://arxiv.org/abs/2612.05014](https://arxiv.org/abs/2612.05014)

    论文提出的基于Transformer的深度学习模型Forma-Comps利用财务相似性而非行业相似性识别可比公司，将估值倍数的样本外R²从不到33%提升至69%，并优于其他机器学习方法和大语言模型。

    

    使用财务相似性而非行业相似性来识别用于相对估值的公司，可使估值倍数的样本外R²从不到33%提升至69%。我们设计了一个基于Transformer的深度学习模型Forma-Comps，并训练它在给定78个财务报表项目和行业指标的季度历史数据对的情况下，预测估值比率的相似性。Forma-Comps的表现优于使用相同特征的其他机器学习方法、以往识别可比公司的学术方法、基于文本的相似性度量方法以及前沿大语言模型。Forma-Comps仅有11%的时候选择同行业可比公司，即使被迫忽略行业信息，其样本外R²仍能提高0.3个百分点。

    arXiv:2612.05014v1 Announce Type: new  Abstract: Identifying comparable firms for relative valuation using financial similarity rather than industry similarity increases out-of-sample $R^2$ for valuation multiples from below 33% to 69%. We devise a transformer-based deep learning model, Forma-Comps, and train it to predict similarity in valuation ratios given a pair of quarterly histories for 78 financial statement items and industry indicators. Forma-Comps outperforms other machine learning approaches using the same features; previous academic approaches to identifying comps; text-based similarity measures; and frontier large language models. Forma-Comps chooses same-industry comps only 11% of the time, and increases its out-of-sample $R^2$ by 0.3pp when forced to ignore industry.
    
[^160]: EvoReasoner：面向递归推理的几何引导专家特化

    EvoReasoner: Geometry Guided Expert Specialization for Recursive Reasoning

    [https://arxiv.org/abs/2612.04990](https://arxiv.org/abs/2612.04990)

    提出EvoReasoner，一种几何引导的专家级联方法，利用递归CLS表示的几何聚类（PCA+二元K均值）将样本划分为成功富集与失败富集区域，后继专家继承父级参数、递归步数预算翻倍并在失败富集样本上微调，从而在保持快速早期推理的同时专门处理困难实例。

    

    递归推理模型通过反复应用共享参数来扩展计算量，然而单一的共享转换函数必须同时服务于已解决的输入和尚未解决的困难实例。在保留快速早期推理的同时使参数适应那些未解决的实例，需要一个共同信号，该信号既能选择专家的训练群体，又能在新输入到来时触发该专家。我们提出EvoReasoner，这是一种几何引导的专家级联方法，它使用递归分类标记（CLS）表示作为这一共享的操作接口。在中间递归检查点处，主成分分析（PCA）和二元K均值将CLS状态划分为两个簇，训练正确性标签将其识别为成功富集区域和失败富集区域。每个后继专家继承其父级的参数，将最大递归步数预算翻倍，并在失败富集的训练子集上进行单侧（微调）……

    arXiv:2612.04990v1 Announce Type: new  Abstract: Recursive reasoning models extend computation by repeatedly applying shared parameters, yet a single shared transition function must serve solved inputs and unresolved hard instances alike. Adapting parameters to those unresolved instances while preserving fast early inference requires a common signal that both selects a specialist's training population and triggers that specialist on new inputs. We introduce EvoReasoner, a geometry guided expert cascade that uses recurrent classification token (CLS) representations as this shared operational interface. At an intermediate recurrent checkpoint, principal component analysis and binary K means partition CLS states into two clusters, which training correctness labels identify as success enriched and failure enriched regions. Each successor expert inherits its parent's parameters, doubles the maximum recurrent step budget, and fine tunes on the failure enriched training subset with a one side
    
[^161]: 大语言模型量化综述：表示、优化、系统、评估、应用与前沿

    A Survey of Large Language Model Quantization: Representation, Optimization, System, Evaluation, Application and Frontier

    [https://arxiv.org/abs/2612.04985](https://arxiv.org/abs/2612.04985)

    本综述提出一个统一的面向设计的框架，从表示、优化和系统三个互补视角系统刻画了大语言模型量化的设计空间，以在模型质量与资源效率之间取得平衡。

    

    大语言模型展现出日益复杂的推理和智能体能力，拓宽了其在多样化现实世界任务中的适用性。然而，模型规模的不断增大以及推理的计算需求，使得高效部署变得更具挑战性。量化通过以较低的数值精度表示模型权重和激活值来实现高效部署，但可能会降低模型质量。因此，有效的量化需要针对目标硬件和工作负载，在模型质量与资源效率之间取得平衡。在本综述中，我们引入了一个统一的、面向设计的框架，从三个互补的视角刻画大语言模型量化的设计空间：表示、优化和系统。表示视角考察哪些内容被量化，以及张量如何被变换、分割并编码为低比特格式。优化视角则研究量化设计如何…

    arXiv:2612.04985v1 Announce Type: cross  Abstract: Large language models (LLMs) exhibit increasingly complex reasoning and agentic capabilities, broadening their applicability to diverse real-world tasks. Their increasing model sizes and computational demands of inference make efficient deployment more challenging. Quantization enables efficient deployment by representing model weights and activations at lower numerical precision, but may degrade model quality. Effective quantization therefore requires balancing model quality and resource efficiency for the target hardware and workload. In this survey, we introduce a unified, design-oriented framework that characterizes the LLM quantization design space from three complementary perspectives: representation, optimization, and system. The representation perspective examines what is quantized and how tensors are transformed, partitioned, and encoded into low-bit formats. The optimization perspective investigates how quantization designs a
    
[^162]: Fit2Mix：仅用2k参数的零样本时间序列预测

    Fit2Mix: Zero-Shot Time Series Forecasting with 2k Parameters

    [https://arxiv.org/abs/2612.04974](https://arxiv.org/abs/2612.04974)

    Fit2Mix提出将跨源预训练仅集中于分层可靠性匹配规则，而把周期性、趋势等局部动态的外推留给推理时从回看窗口即时完成，从而以仅约2k参数实现零样本时间序列预测。

    

    通用零样本时间序列预测要求单一共享模型能够处理跨领域的异构采样频率、回看长度和预测跨度。从贝叶斯决策的视角来看，基于经验的预测旨在寻找在给定观测历史条件下具有最大后验支持的未来轨迹。然而，现有的时间序列基础模型（TSFM）将模式与可靠性匹配和局部动态外推纠缠在一个高容量主干网络中，导致沉重的参数和计算开销。我们认为，局部动态（周期性、阻尼趋势和短期残差）在各个序列之间连续变化，最好从可见的回看窗口中即时外推；而基于历史回测和样本支持的可靠性匹配规则则能够干净地跨领域迁移。遵循这一原则，我们提出Fit2Mix，将所有跨源预训练集中于一个分层匹配……（原文摘要在此处截断）

    arXiv:2612.04974v1 Announce Type: cross  Abstract: Universal zero-shot time series forecasting requires a single shared model to handle heterogeneous sampling frequencies, lookback lengths, and horizons across domains. From a Bayesian decision view, experience-driven forecasting seeks future trajectories with maximum posterior support given observed history. Existing Time Series Foundation Models (TSFMs), however, entangle pattern and reliability matching with local dynamics extrapolation in one high-capacity backbone, incurring heavy parameter and computational overhead. We argue that local dynamics (periodicity, damped trends, and short-term residuals) vary continuously across series and are best extrapolated on the fly from the visible lookback window, whereas reliability-matching rules based on historical backtesting and sample support transfer cleanly across domains. Following this principle, we propose Fit2Mix, concentrating all cross-source pretraining into a hierarchical matchi
    
[^163]: 大语言模型会追逐趋势吗？来自纳斯达克100指数无前视偏差每日预测的证据

    Do Large Language Models Chase Trends? Evidence from Look-Ahead-Free Daily Forecasts of the Nasdaq-100

    [https://arxiv.org/abs/2612.04972](https://arxiv.org/abs/2612.04972)

    该论文通过对五个无前视偏差的LLM进行32,527次纳斯达克100指数前瞻性每日预测，发现模型倾向于外推近期收益（追逐趋势），而真实市场呈反转效应，因此其预测误差可由最新日收益率预测出来。

    

    大语言模型（LLM）越来越多地被用于阅读和预测市场，但大多数评估是在模型可能已经记忆的历史数据上对其进行打分。我们改而进行一项前瞻性测试。五个在测试期开始前发布的LLM，在2025年9月2日至2026年11月23日的每个交易日对纳斯达克100指数进行预测，给出提前1个、5个和21个交易日的点预测及80%置信区间。我们改变提示词中的价格历史长度（5天、20天或60天）与任务框架（匿名化的序列、点名的指数，或点名的指数加带时间门控的新闻搜索工具），并通过乱序测试（scramble test）证明不存在前视偏差。在32,527条预测中，模型表现出外推倾向：在45个“模型-框架-窗口”组合中的41个里，单日预测对最近一日的日收益呈正载荷，而真实市场中的相应系数为-0.083，且在34个组合中预测误差可由该日收益预测出来。（原摘要在此处截断）

    arXiv:2612.04972v1 Announce Type: cross  Abstract: Large language models (LLMs) are increasingly asked to read and forecast markets, but most evaluations score them on history the models may have memorized. We run a prospective test instead. Five LLMs, all released before the test period, forecast the Nasdaq-100 index every trading day from September 2, 2025, to November 23, 2026, giving point forecasts and 80% intervals 1, 5 and 21 trading days ahead. We vary the price history in the prompt (5, 20 or 60 days) and the framing (an anonymized series, the named index, or the named index with a time-gated news search tool), and we certify the absence of look-ahead with a scramble test. Across 32,527 forecasts, the models extrapolate. The one-day forecast loads positively on the latest daily return in 41 of 45 model-framing-window cells, whereas the realized coefficient is -0.083, and forecast errors are predictable from that return in 34 cells. The weights on past returns have a median hal
    
[^164]: 多性是可测量的，而非假设的：从真实订单历史生成记忆评估

    Diversity Is Measured, Not Assumed: Generating Memory Evaluations from Real Order Histories

    [https://arxiv.org/abs/2612.04967](https://arxiv.org/abs/2612.04967)

    该论文提出了PantryBenchGen流水线，能够从真实订单历史中大规模自动生成具有可测量多样性的消费者记忆评估基准，并将记忆质量评估与下游智能体行为解耦。

    

    个性化对智能体商务体验至关重要，而个性化又依赖于消费者记忆。该领域大多数记忆基准测试是在记忆的下游评估智能体，将记忆质量与智能体行为和测试框架混为一谈。我们提出了PantryBenchGen，这是一个从订单历史中大规模生成消费者记忆基准的流水线，并在公开的Delivery Hero推荐数据集（DHRD）上运行了该流水线。每个问题由一个受最多五个语义轴（记忆类型、查找类型、动词、名词、情境）约束的大语言模型起草。随后由大语言模型评判者根据消费者订单历史中的证据对问答对进行评估。被判定为缺乏支持的问题则转化为弃答问题，用于测试幻觉。通过开源NLP工具Stanza进行的确定性解析器检查，确认每个问题与其固定语义轴的意图相匹配。我们的流水线使问题多样性可以作为一种多样性指标进行测量（……

    arXiv:2612.04967v1 Announce Type: new  Abstract: Personalization is crucial to the agentic commerce experience, and is in turn dependent on consumer memory. Most benchmarks for memory in this space evaluate an agent downstream of memory, confounding memory quality with agent behavior and harness. We present PantryBenchGen, a pipeline that generates consumer memory benchmarks at scale from order histories, and we run it on the public Delivery Hero Recommendation Dataset (DHRD). Each question is drafted by an LLM constrained by up to five semantic axes (memory type, lookup type, verb, noun, situation). LLM judges then evaluate the question-answer pair against evidence in the consumer's order history. Questions deemed unsupported then become abstention questions to test for hallucination. A deterministic parser check with Stanza, an open-source NLP tool, confirms that each question matches the intent of its fixed semantic axes. Our pipeline makes question diversity measurable as variety (
    
[^165]: 消除自主机器人推理与数据冗余的系统级流水线架构

    System-Level Pipeline Architectures for Eliminating Inference and Data Redundancy in Autonomous Robots

    [https://arxiv.org/abs/2612.04953](https://arxiv.org/abs/2612.04953)

    本综述提出从调度、复用和执行三个互补维度系统消除自主机器人视觉-语言模型推理与数据冗余的系统级流水线架构，并对各类方法的设计假设、计算权衡与组织方式进行了分类分析。

    

    自主机器人日益依赖视觉-语言与视觉-语言-动作模型进行感知与推理，但在每个控制步骤中都运行这些模型，会重复执行大量其结果往往仍然有效的计算工作。本综述从三个互补的维度考察了减少这种冗余的系统级方法：调度，决定何时调用昂贵的推理；复用，在感知到动作的流水线中保留先前计算的结果；执行，决定剩余计算如何执行、在哪里运行，以及控制器必须等待哪些结果。我们按照调用信号对调度方法进行分类，按照所保留的表示形式对复用方法进行分类，并按照计算的组织方式、推理与动作的重叠方式以及工作在设备间的分配方式对执行方法进行分类。在这些维度上，我们分析了设计假设、计算权衡以及……

    arXiv:2612.04953v1 Announce Type: cross  Abstract: Autonomous robots increasingly rely on vision-language and vision-language-action models for perception and reasoning, but running these models at every control step repeats work whose results are often still valid. This survey examines system-level approaches to reducing this redundancy through three complementary dimensions: scheduling, which determines when expensive inference is invoked; reuse, which retains previously computed results across the perception-to-action pipeline; and execution, which determines how the remaining computations are performed, where they run, and which results the controller must wait for. We classify scheduling methods by their invocation signals, reuse methods by the representations they retain, and execution methods by how they organize computation, overlap inference with action, and distribute work across devices. Across these dimensions, we analyze design assumptions, computational trade-offs, and re
    
[^166]: QUEST: 基于不确定性引导的高效搜索团队Q学习框架

    QUEST: Q-Learning for Uncertainty-Guided Efficient Search Teams

    [https://arxiv.org/abs/2612.04948](https://arxiv.org/abs/2612.04948)

    提出了QUEST，一个去中心化的图Q学习框架，使每个机器人能够基于共享环境信念、剩余预算和队友位置信息做出独立异步的决策，实现不确定性引导下的多机器人高效协同搜索。

    

    机器人团队在搜索大型户外区域时，必须在线决策每个机器人下一步应该在哪里进行感知，目标是在尽可能短的时间内定位所有目标物体。高效搜索要求机器人分散到不同区域，并权衡长期收益与即时收益，例如在前往地图远处区域之前，先清理附近一个未搜索的小区域。每个决策都会使机器人承诺一条多步路线，而糟糕的航点选择会浪费预算：机器人可能重访自己或队友已经搜索过的区域，或者过早前往遥远的区域，在途中消耗大量预算，同时留下附近的搜索空隙，需要返程搜索，从而降低整体覆盖率。我们提出了QUEST，一个去中心化的图Q学习框架，其中每个机器人基于对环境的共享信念、其剩余预算以及队友位置信息，做出独立、异步的决策。

    arXiv:2612.04948v1 Announce Type: cross  Abstract: Robot teams searching large outdoor areas must make online decisions about where each robot should sense next, with the goal of locating all objects in as little time as possible. Searching efficiently requires the robots to spread across different regions and to weigh long-term benefit over immediate gain, for example clearing a small unsearched area nearby before departing for a distant part of the map. Each decision commits a robot to a multi-step route, and poor waypoint choices waste budget: a robot revisits ground that it or a teammate has already searched, or heads early for a remote region, spending travel on the way and leaving nearby gaps that cost a return trip and erode overall coverage. We present QUEST, a decentralized graph Q-learning framework in which each robot makes independent, asynchronous decisions based on the shared belief about the environment, its remaining budget, and information about its teammates' position
    
[^167]: 基于共享正交基维护的欧氏球上高效Bandit凸优化

    Efficient Bandit Convex Optimization on the Euclidean Ball via Shared Orthogonal Basis Maintenance

    [https://arxiv.org/abs/2612.04942](https://arxiv.org/abs/2612.04942)

    该论文提出通过维护单一共享正交基，使累积Hessian的对角线在常数因子内近似全矩阵，从而免去牛顿型bandit凸优化中昂贵的矩阵分解与求逆，将每轮计算成本降至 $\mathcal{O}(d^2)$，同时保持高概率最优遗憾界。

    

    面对自适应对手的单点bandit凸优化在采用二阶探索时能够在遗憾界中实现最优的维度依赖性，然而现有的牛顿型方法由于稠密矩阵分解和约束二次投影而导致每轮计算成本高昂。在 $d$ 维欧氏球上，我们通过维护一个单一的正交基来解决这一瓶颈：在该基下，累积Hessian矩阵的对角线在常数因子范围内即可近似整个矩阵。利用这一共享基，高斯采样无需矩阵求逆；一轮循环匹配的Jacobi旋转以 $\mathcal{O}(d^2)$ 次运算恢复近似对角性；而对角预条件的球面步则以 $\mathcal{O}(d)$ 次运算收缩二次最优性差距。结合用于周期重启的单一标量曲率测试，该算法实现了高概率遗憾界 $\mathcal{O}(\min\{T, d L_0 \sqrt{L(\ldots)$（摘要原文在此处被截断）。

    arXiv:2612.04942v1 Announce Type: new  Abstract: One-point bandit convex optimization against an adaptive adversary admits optimal dimension dependence in regret with second-order exploration, yet existing Newton-type methods incur high per-round computational cost due to dense matrix factorizations and constrained quadratic projections. On a $d$-dimensional Euclidean ball, we address this bottleneck by maintaining a single orthogonal basis in which the diagonal of the accumulated Hessian approximates the full matrix up to a constant factor. Using this shared basis, Gaussian sampling avoids matrix inversion, one round-robin matching of Jacobi rotations restores approximate diagonality in $\mathcal{O}(d^2)$ operations, and a diagonally preconditioned ball step contracts the quadratic optimality gap in $\mathcal{O}(d)$ operations. Combined with a single scalar curvature test for epoch restarts, the algorithm achieves a high-probability regret bound of $\mathcal{O}(\min\{T, d L_0 \sqrt{L(
    
[^168]: 使用数字孪生实现蜂窝定位的鲁棒特定站点学习

    Robust Site-Specific Learning for Cellular Positioning Using Digital Twins

    [https://arxiv.org/abs/2612.04913](https://arxiv.org/abs/2612.04913)

    该论文提出利用数字孪生（基于3D地图）生成合成训练数据，并结合对传播路径施加扰动的高效数据增强方法，解决了城市蜂窝网络定位中标注数据稀缺的难题，从而训练出鲁棒的特定站点定位模型。

    

    我们研究了在宽带MIMO蜂窝系统中基于上行链路射频特征进行定位的数据驱动模型，重点关注基于GNSS的定位往往产生较大误差的密集城市环境。在这种环境中，多径传播产生的时空特征是位置和环境的函数，但开发利用这些特征的特定站点定位模型的一个关键困难在于标注训练数据的可获得性。另一方面，地理数据和射线追踪工具日益普及，使得能够生成“无限”量的合成数据。因此，我们提出了一种利用数字孪生训练特定站点模型的方法，该方法通过3D地图捕获环境中相对持久的几何结构，并采用高效的数据增强手段，通过对给定位置获得的传播路径施加扰动来捕获环境的可变方面……

    arXiv:2612.04913v1 Announce Type: cross  Abstract: We investigate data-driven models for positioning based on uplink RF signatures in wideband MIMO cellular systems, focusing on dense urban environments where GNSS-based positioning often incurs large errors. Multipath propagation in such settings leads to spatio-temporal signatures which are a function of the position and the environment, but a key difficulty in developing site-specific positioning models that exploit these is the availability of labeled training data. On the other hand, the increased availability of geographic data and ray tracing tools enables generation of "unlimited" amounts of synthetic data. We therefore propose an approach to training site-specific models using digital twins which capture the relatively persistent geometry of the environment via 3D maps, with efficient data augmentation to capture variable aspects of the environment by perturbations to the propagation paths obtained for a given position, obviati
    
[^169]: Born-FTT：基于神经函数张量列车的量子启发密度估计

    Born-FTT:Quantum-Inspired Density Estimation via Neural Functional Tensor Trains

    [https://arxiv.org/abs/2612.04912](https://arxiv.org/abs/2612.04912)

    提出Born-FTT框架，将波函数表示为神经函数张量列车并通过玻恩规则得到概率密度，实现了连续分布上的量子启发密度估计，同时保证非负性、可归一化、直接采样与边缘分布计算。

    

    生成建模旨在学习高维概率分布。张量列车（TT）表示为建模此类分布提供了一种高效低秩框架。基于量子态的概率诠释，面向高维离散分布的离散型TT生成模型已被开发出来，但其在连续分布上的扩展仍少有探索。我们提出Born-FTT，这是一个连续的量子启发密度估计框架，它将波函数表示为神经函数张量列车（FTT），其中TT核函数由神经网络参数化。概率密度通过玻恩规则获得：将FTT表示平方并除以归一化因子。这保证了密度非负、归一化可处理、可直接采样以及边缘分布的计算。我们建立了Jensen-Shannon散度界，明确刻画了相关的依赖关系。

    arXiv:2612.04912v1 Announce Type: new  Abstract: Generative modeling aims to learn high-dimensional probability distributions. Tensor train (TT) representations provide an efficient low-rank framework for modeling such distributions. Building on the probabilistic interpretation of quantum states, discrete TT-based generative models have been developed for high-dimensional discrete distributions, while their extension to continuous distributions remains less explored. We propose Born-FTT, a continuous quantum-inspired density estimation framework that represents a wavefunction as a neural functional tensor train (FTT), whose TT-core functions are parameterized by neural networks. The density is obtained by Born's rule: squaring the FTT representation and dividing by a normalization factor. This guarantees nonnegativity, tractable normalization, direct sampling and calculations of marginal distributions. We establish a Jensen-Shannon divergence bound that explicitly captures the dependen
    
[^170]: 基于人类移动性的确定性与概率性时空交互顺序预测

    Deterministic and Probabilistic Spatio-Temporal Interaction Order Prediction from Human Mobility

    [https://arxiv.org/abs/2612.04908](https://arxiv.org/abs/2612.04908)

    本文提出InteractDiff和InteractDiff++两个框架，利用事件级离散扩散模型预测移动主体的位置转移与停留时长，从时空重叠中推导主体间交互及其发生顺序，并分别在确定性和概率性设定下解决时空交互顺序预测（ST-IOP）这一新问题。

    

    arXiv:2612.04908v1 公告类型：新论文。摘要：预测移动主体之间的未来交互——谁与谁相遇、在哪里、何时、持续多长时间、以及以何种顺序发生——可为疫情建模、人群管理和城市规划提供支持。现有的移动性预测方法主要建模个体轨迹，而时序链路预测方法通常忽略位置和持续时间信息。此外，由于移动性存在不确定性，同一观测数据可能对应多种合理的交互序列。本文在确定性和概率性两种设定下研究时空交互顺序预测（ST-IOP）问题。针对确定性ST-IOP，我们提出InteractDiff，这是一个事件级离散扩散框架，用于预测位置转移和停留时长，并通过时空重叠关系推导出交互及其时间顺序。针对概率性ST-IOP，我们提出InteractDiff++，这是一个推理阶段的扩展方法，为每个主体保留受可达性约束的移动路径，并通过采样联合场景来估计（不确定性）。*（注：原文摘要在此处被截断）*

    arXiv:2612.04908v1 Announce Type: new  Abstract: Forecasting future interactions among moving agents--who meets whom, where, when, for how long, and in what order--supports epidemic modeling, crowd management, and urban planning. Existing mobility forecasting methods mainly model individual trajectories, while temporal link prediction often omits locations and durations. Moreover, mobility uncertainty allows multiple plausible interaction sequences from the same observations. We study Spatio-Temporal Interaction Order Prediction (ST-IOP) in deterministic and probabilistic settings. For deterministic ST-IOP, we propose InteractDiff, an event-level discrete diffusion framework forecasting location transitions and dwell durations, and deriving interactions and their temporal order from spatio-temporal overlap. For probabilistic ST-IOP, we introduce InteractDiff++, an inference-time extension retaining reachability-constrained mobility paths per agent and sampling joint scenarios to estima
    
[^171]: 高斯过程财政收入预测：基于短年度时间序列的概率预测

    Gaussian process forecasting of fiscal revenue: probabilistic forecasts from short annual series

    [https://arxiv.org/abs/2612.04903](https://arxiv.org/abs/2612.04903)

    本文首次对高斯过程回归在财政收入预测中的样本外表现进行评估，提出以稳健的theta预测为先验均值进行锚定的高斯过程模型，结合Student-t噪声的完全贝叶斯推断与共形校准层，实现了短年度序列下最准确的基于协变量的财政收入概率预测。

    

    预算部门需要基于较短的年度时间序列和众多存在共线性的候选预测变量来预测财政收入。高斯过程（GP）回归非常适合这一场景：它能从少量观测中学习财政收入增长与经济指标之间的灵活关系，并返回完整的预测分布。据我们所知，我们首次对高斯过程回归用于财政收入预测进行了样本外评估。从短窗口中学习增长水平的高斯过程会将过去的增长延续到未来，因此我们将其锚定在一个稳健的单变量预测上：以theta预测作为先验均值，并在每个训练窗口内选择滞后指标建立高斯过程来建模对其的偏离。采用Student-t噪声的完全贝叶斯推断可防止过度自信和异常值的影响，而在各财政收入序列间汇集的共形（conformal）层用于校准预测区间。在开发期固定模型设定后，锚定的高斯过程是最准确的基于协变量的预测方法……

    arXiv:2612.04903v1 Announce Type: cross  Abstract: Budget offices forecast fiscal revenue from short annual series and many collinear candidate predictors. Gaussian process (GP) regression suits this setting: it learns a flexible relation between revenue growth and economic indicators from few observations and returns a full predictive distribution. We give, to our knowledge, the first out-of-sample evaluation of GP regression for fiscal revenue. A GP that learns the level of growth from a short window carries past growth forward, so we anchor it on a robust univariate forecast: the theta forecast is the prior mean, and a GP on lagged indicators selected inside each training window models the deviation from it. Fully Bayesian inference with Student-t noise guards against overconfidence and outliers, and a conformal layer pooled across revenue series calibrates the intervals. With its specification fixed on a development period, the anchored GP is the most accurate covariate-based forec
    
[^172]: RoBlock：通过缓解嵌入坍缩实现推荐系统的宽度与深度扩展

    RoBlock: Wide and Deep Scaling of Recommender Systems via Embedding Collapse Mitigation

    [https://arxiv.org/abs/2612.04890](https://arxiv.org/abs/2612.04890)

    RoBlock是一种可堆叠的推荐系统构建模块，通过秩1更新归一化频谱再平衡和嵌入解耦等组件，同时缓解宽度与深度方向的嵌入秩坍缩，从而实现推荐模型在宽度和深度两个维度上的有效扩展。

    

    现代工业推荐系统依靠扩展模型容量来提升性能，但其有效性从根本上受限于嵌入秩坍缩（embedding rank collapse）问题，即随着模型规模增长，嵌入矩阵逐渐丧失表示能力。现有的解决方案主要集中在通过多嵌入进行宽度方向的扩展，即并行化多个嵌入表，这在缓解坍缩方面已展现出成效。然而，这些方法仅对初始嵌入层进行配置，未能解决深度方向的嵌入坍缩问题——该问题会随模型深度的增加而加剧，从而限制了更深层次架构的收益。我们提出RoBlock，一种可堆叠的构建模块，通过在宽度和深度两个维度上缓解坍缩，提供维度鲁棒的嵌入。RoBlock集成了三个关键组件：(1) 通过秩1更新归一化实现频谱再平衡，以恢复嵌入的频谱分布；(2) 引导式的嵌入解耦器……（摘要在此处截断）

    arXiv:2612.04890v1 Announce Type: new  Abstract: Modern industrial recommender systems rely on scaling model capacity to improve performance, yet their effectiveness is fundamentally limited by embedding rank collapse, where embedding matrices lose representational capacity as models grow. Existing solutions focus mainly on width-wise scaling via multi-embedding, which parallelizes multiple embedding tables and has shown success in alleviating collapse. However, these methods configure only the initial embedding layer and fail to address depth-wise embedding collapse, which intensifies with increasing model depth and restricts benefits of deeper architectures. We propose RoBlock, a stackable building block that delivers dimensionally-robust embeddings by mitigating collapse across width and depth. RoBlock integrates three key components: (1) spectrum rebalancing through rank-1 update normalization to restore the spectrum distribution of embeddings, (2) an embedding decoupler guided by 
    
[^173]: 稳定边缘改变非欧几里得镜像下降的几何结构

    The Edge of Stability Modifies Non-Euclidean Mirror Descent Geometries

    [https://arxiv.org/abs/2612.04880](https://arxiv.org/abs/2612.04880)

    该论文通过实验证明镜像下降同样存在稳定边缘现象——镜像度量预处理后的 Hessian 最大特征值收敛于 $2/\eta$，并推导出描述其时间平均轨迹的中心流微分方程，揭示了 Bregman 散度非对称性对大步长训练的影响。

    

    当使用大步长训练神经网络时，梯度下降通常运行在稳定边缘（EoS）状态，此时损失的锐度保持在 $2/\eta$ 附近，损失在较长的时间尺度上边振荡边下降。在本文中，我们研究了稳定边缘如何影响镜像下降。我们通过实验观察到，在一系列镜像映射和神经网络架构中，由镜像度量预处理的 Hessian 矩阵的最大特征值会趋近于相同的阈值 $2/\eta$。我们还刻画了 Bregman 散度的非对称性如何影响大步长下的下降过程。我们的主要贡献是通过实验证明了镜像下降的稳定边缘现象，并推导出了镜像下降的中心流，这是一个近似其时间平均轨迹的微分方程。与梯度下降中振荡会引起损失隐式正则化不同，我们发现镜像下降中振荡还会……

    arXiv:2612.04880v1 Announce Type: new  Abstract: When training neural networks with large step sizes, gradient descent typically operates at the edge of stability (EoS), where the sharpness of the loss remains close to $2/\eta$ and the loss oscillates while decreasing over longer timescales. In this paper, we investigate how the edge of stability affects mirror descent. We empirically observe that, across a range of mirror maps and neural network architectures, the largest eigenvalue of the Hessian preconditioned by the mirror metric approaches the same threshold $2/\eta$. We also characterize how the asymmetry of the Bregman divergence affects descent at large step sizes. Our main contribution is the empirical proof of an EoS and the derivation of a central flow for mirror descent, a differential equation approximating its time-averaged trajectory. Unlike in gradient descent, where the oscillations induce an implicit regularization of the loss, we find that in mirror descent they also
    
[^174]: 预算决定起草者：投机解码的交叉熵速率

    The Budget Decides the Drafter: Cross-Entropy Rates for Speculative Decoding

    [https://arxiv.org/abs/2612.04869](https://arxiv.org/abs/2612.04869)

    该论文证明投机解码中草稿模型的最优配置取决于计算预算——单token接受率由总变差决定，而含B个节点的树可接受约 log B/C_T(q) 个token（C_T(q)为草稿模型的交叉熵），且预算还决定了应采用采样链还是树协议以及草稿模型的最佳锐利程度。

    

    投机解码允许小型起草模型提出token，由大型目标模型进行验证而不改变其输出分布。服务系统在同一个起草模型上以不同的预算运行，范围从三个token的链到数百个节点的树，然而起草模型的训练和比较却只依据单一指标。我们表明，正确的指标取决于预算。单个草稿token的接受概率由总变差决定，而一个持有起草模型最可能前缀、包含 $B$ 个草稿节点的树大约能接受 $\log B/C_T(q)$ 个token，其中 $C_T(q)$ 是起草模型在目标模型文本上的交叉熵。我们针对相关文本证明了这一速率。预算还决定了应采用的协议：小预算下使用采样链，大预算下使用树，而协议决定了起草模型应该有多“锐利”。我们通过将起草模型的概率提升到幂次来设定其锐利度。在三个系列的十三个起草模型中，最佳锐利度对于八token……

    arXiv:2612.04869v1 Announce Type: cross  Abstract: Speculative decoding lets a small drafter propose tokens that a large target model verifies without changing its output distribution. Serving systems run one drafter at budgets from three-token chains to trees of hundreds of nodes, yet drafters are trained and compared with a single number. We show that the right number depends on the budget. A single draft token is accepted with a probability set by total variation, whereas a tree of $B$ draft nodes holding the drafter's most likely prefixes accepts about $\log B/C_T(q)$ tokens, with $C_T(q)$ the drafter's cross-entropy on the target's text. We prove this rate for dependent text. The budget also picks the protocol, with sampled chains at small budgets and trees at large ones, and the protocol sets how sharp the drafter should be. We set a drafter's sharpness by raising its probabilities to a power. Across thirteen drafters in three families, the best sharpness is higher for eight-toke
    
[^175]: 推理时思考真的能提升视频理解吗？

    Does Inference-Time Reasoning Really Improve Video Understanding?

    [https://arxiv.org/abs/2612.04859](https://arxiv.org/abs/2612.04859)

    该论文系统性揭示了现有视频理解基准中大量存在让模型绕过时序视觉证据的“捷径”，并提出了要求答案正确性与时间定位的1,500题时序定位基准TGVMME。

    

    视频理解模型在近期的基准测试中取得了令人瞩目的准确率，但这些基准真的衡量了真正有据可依的理解吗？我们通过控制VideoMME、Video-MMMU和LVBench上的帧采样密度，并在相同的采样帧上配对“思考”与“非思考”模式，系统性地研究了这一问题。我们的分析发现，分别有33.33%、41.00%和12.46%的问题存在捷径——模型可以借助世界知识、选项结构或帧级线索，在无需利用时序视觉证据的情况下正确作答。要求时序定位——即同时给出正确答案和时间定位——揭示了回答问题与定位支持证据之间的巨大差距。为解决这些局限，我们提出了TGVMME，一个包含1,500个问题、要求同时保证答案正确性和时间定位的时序定位基准。利用TGVMME分析推理模型，

    arXiv:2612.04859v1 Announce Type: cross  Abstract: Video understanding models achieve impressive accuracy on recent benchmarks, but do these benchmarks truly measure genuine grounded understanding? We systematically investigate this question by controlling frame sampling density across VideoMME, Video-MMMU, and LVBench, pairing thinking and no-thinking modes on identical sampled frames. Our analysis identifies shortcuts in 33.33%, 41.00%, and 12.46% of questions, respectively, through world knowledge, answer-choice structure, or frame-level cues that allow models to answer correctly without engaging temporal visual evidence. Requiring temporal grounding---both correct answers and temporal localization---exposes a wide gap between answering questions and locating supporting evidence. To address these limitations, we introduce TGVMME, a temporally grounded benchmark with 1,500 questions requiring both answer correctness and temporal localization. Using TGVMME to analyze reasoning models,
    
[^176]: CHALICE：面向FP4量化的硬件合规码字与缩放因子优化

    CHALICE: Hardware-Legal Code and Scale Optimization for FP4 Quantization

    [https://arxiv.org/abs/2612.04850](https://arxiv.org/abs/2612.04850)

    CHALICE提出了一种在MXFP4/NVFP4硬件格式约束下联合优化码字、存储缩放因子和全局乘数的FP4训练后量化方法，通过闭式求解全局乘数与高效的增量验证器，实现ε-局部最优的可部署配置。

    

    训练后量化（PTQ）将大语言模型权重压缩至4比特，在MXFP4和NVFP4格式中，每个小块共享一个低精度缩放因子：MXFP4采用E8M0，NVFP4采用E4M3外加一个FP32乘数。该缩放因子无法先进行连续优化再事后取整，因为新的缩放因子会移动决定码字的边界，而新的码字又会改变最优缩放因子。我们提出CHALICE，它在同一个固定的层输出二次目标函数下，联合优化可部署配置——码字、存储的缩放因子和全局乘数——并且对对称和非对称校准均适用。现有PTQ算法负责生成候选解；由一个统一的准则来接受这些候选解。全局乘数对每个候选解以闭式形式求解，增量验证器以与移动支持集（而非层规模）成平方关系的代价对候选解进行精确评分，并通过对码字和缩放因子的耦合扫描，最终返回一个ε-局部最优配置。

    arXiv:2612.04850v1 Announce Type: new  Abstract: Post-training quantization (PTQ) compresses large language model weights to 4 bits, sharing one low-precision scale across a small block in MXFP4 and NVFP4: E8M0 for MXFP4, E4M3 plus an FP32 multiplier for NVFP4. That scale cannot be optimized continuously and rounded afterwards, because a new scale moves the boundary that decides the codes and new codes move the best scale. We present \textbf{CHALICE}, which optimizes the deployable configuration---codes, stored scales, and global multiplier---under one frozen quadratic objective on the layer output, for symmetric and asymmetric calibration alike. Existing PTQ algorithms generate candidates; one criterion accepts them. The global multiplier is solved in closed form per candidate, an incremental verifier scores candidates exactly at a cost quadratic in the move support rather than in the layer, and a coupled sweep over codes and scales returns an $\varepsilon$-locally optimal configurati
    
[^177]: EWC-IA3：适配器几何结构决定持续参数高效微调中的遗忘

    EWC-IA3: Adapter Geometry Determines Forgetting in Continual Parameter-Efficient Fine-Tuning

    [https://arxiv.org/abs/2612.04849](https://arxiv.org/abs/2612.04849)

    该论文揭示适配器参数化的几何结构决定了持续学习中的遗忘——IA³天然保留预训练模型对角占优的Fisher结构，无需任何显式干扰控制机制即可在100任务ImageNet-R数据流上取得接近最强持续学习基线的性能。

    

    持续参数高效微调（PEFT）方法通常将遗忘视为一个独立问题，通过添加机制来隔离任务更新，却在很大程度上忽视了适配器的参数化方式。我们发现预训练模型在激活空间中天然呈现出对角占优的Fisher信息结构，这理应能够减少跨任务干扰。然而遗憾的是，我们证明LoRA会通过其参数化中的跨因子耦合引发干扰。相比之下，IA³能够保留预训练模型的对角占优Fisher结构，从而维持预训练特征的良好几何形态。当IA³被顺序训练时，即使没有显式的干扰控制机制，它也不会引入额外的跨任务干扰。在包含100个任务的ImageNet-R数据流上，顺序适配的IA³（Seq-IA³）达到65.21%的准确率，接近最强持续学习基线的66.62%。此外，IA³的对角占优Fisher结构……（原文摘要在此截断）

    arXiv:2612.04849v1 Announce Type: cross  Abstract: Continual PEFT methods often treat forgetting as a standalone problem, adding mechanisms to isolate task updates while largely overlooking adapter parameterization. We find that pretrained models naturally exhibit a diagonal-dominant activation-space Fisher, which should reduce cross-task interference. Unfortunately, we show that LoRA induces interference through the cross-factor coupling of its parameterization. Instead, the diagonal-dominant Fisher structure of the pretrained model is preserved by IA$^3$, maintaining the favorable geometry of pretrained features. When IA$^3$ is trained sequentially, it does not introduce additional cross-task interference, even without an explicit interference-control mechanism. On the 100-task ImageNet-R stream, IA$^3$ adapted sequentially (Seq-IA$^3$) reaches 65.21% accuracy, close to the strongest continual learning baseline at 66.62%. Furthermore, the diagonal-dominant Fisher structure of IA$^3$ 
    
[^178]: EchoRG：解剖感知的超声心动图解读与有据可依的报告生成

    EchoRG: Anatomy-Aware Echo Interpretation and Grounded Report Generation

    [https://arxiv.org/abs/2612.04843](https://arxiv.org/abs/2612.04843)

    EchoRG提出了一个解剖感知的多切面超声心动图解读框架，通过可学习的解剖结构标记与软性切面-解剖先验跨切面聚合证据，预测604个细粒度临床发现并生成可追溯至具体发现的临床报告。

    

    超声心动图（心脏超声）是评估心脏结构与功能的核心手段。解读一次超声心动图检查既复杂又耗费人力，因为它需要整合从不同切面和模态获取的50-100段视频和静态图像，提取数百条临床发现，并撰写一份全面的临床报告。自动化这一过程可以减轻临床医生的工作负担，但现有方法要么只能预测有限的发现集合，要么直接从视觉特征生成自由文本报告，缺乏用于验证临床结论的显式接口。我们提出了EchoRG，一个面向多切面超声心动图解读与基于发现的报告生成的解剖感知框架。EchoRG将一次检查表示为异构视觉文件的集合，并使用可学习的解剖结构标记结合软性切面-解剖先验来跨切面聚合相关证据。它预测604个细粒度的……

    arXiv:2612.04843v1 Announce Type: cross  Abstract: Echocardiography (cardiac ultrasound, echo) is central to assessing cardiac structure and function. Interpreting an echo study is complex and labor-intensive, as it requires integrating 50-100 videos and still images acquired from different views and modalities, extracting hundreds of clinical findings, and writing a comprehensive clinical report. Automating this process could reduce clinician workload, but existing approaches either predict a limited set of findings or generate free-text reports directly from visual features, without an explicit interface for verifying clinical claims. We present EchoRG, an anatomy-aware framework for multi-view echocardiographic interpretation and findings-grounded report generation. EchoRG represents a study as a collection of heterogeneous visual files and uses learnable anatomical structure tokens with a soft view-anatomy prior to aggregate relevant evidence across views. It predicts 604 fine-grai
    
[^179]: 大语言模型遗忘的Token渲染视角

    A Token Rendering Perspective on Large Language Model Unlearning

    [https://arxiv.org/abs/2612.04837](https://arxiv.org/abs/2612.04837)

    该论文提出将大语言模型遗忘理解为token渲染过程控制的新视角，并据此提出T³-Unlearning方法，通过冻结基础模型并显式调节token间关系的可渲染性来精准移除目标知识。

    

    大语言模型（LLM）遗忘旨在移除目标知识而不破坏模型保留的能力。我们认为，许多现有的基于输出的方法仅控制要抑制哪些预测，而没有显式地参数化产生这些预测所涉及的上下文关系。为此，我们引入了token渲染视角，将自回归生成视为一个分层的渲染过程：上下文信息通过注意力介导的token关系进行传递，并逐步渲染为下一个token的概率。这一视角为若干代表性遗忘目标提供了统一的一阶刻画，将它们归纳为目标token可渲染性控制的形式，并强调这些目标并未显式参数化底层的token关系。基于这一视角，我们提出了T³-Unlearning，该方法冻结基础大语言模型，并显式调节token间关系的可渲染性。

    arXiv:2612.04837v1 Announce Type: new  Abstract: LLM unlearning seeks to remove targeted knowledge without disrupting retained capabilities. We argue that many existing output-based methods control which predictions to suppress without explicitly parameterizing the contextual relations involved in producing them. We therefore introduce a token rendering perspective, which views autoregressive generation as a hierarchical rendering process in which contextual information is transmitted through attention-mediated token relations and progressively rendered into next-token probabilities.   This perspective provides a common first-order characterization of several representative unlearning objectives as forms of target-token renderability control, highlighting that these objectives do not explicitly parameterize the underlying token relations.   Based on this view, we propose \textbf{$T^3$-Unlearning}, which freezes the base LLM and explicitly tunes the renderability of token-token relation
    
[^180]: TS-Edit：面向时间序列基础模型对抗防御的模型编辑框架

    TS-Edit: A Model Editing Framework for Adversarial Defense in Time-Series Foundation Models

    [https://arxiv.org/abs/2612.04835](https://arxiv.org/abs/2612.04835)

    提出了TS-Edit框架，首次将因果追踪与ROME、MEMIT等语言模型编辑技术扩展到时间序列基础模型TimesFM 2.5上，实现对白盒攻击破坏的事实关联进行定位与修正，为时间序列基础模型提供对抗防御能力。

    

    时间序列基础模型（TSFMs）展现出强大的零样本预测性能，但它们内部将驱动特定预测的事实关联存储在何处，以及这些关联在遭受恶意攻击后能否被纠正，仍是悬而未决的问题。尽管这些模型越来越多地被部署在电网、交通和金融等工业场景中，它们仍然容易受到精心设计的后门注入攻击，从而引发灾难性的运行危害。为解决这一问题，我们提出了TS-Edit，一个用于时间序列基础模型对抗防御的新型模型编辑框架。我们在TimesFM 2.5（一个仅解码器的transformer模型）上扩展了原本为语言模型设计的模型可解释性方法，包括因果追踪、ROME、序列ROME和MEMIT，并在流行的时间序列基准上对该框架进行了评估。我们使用掩码白盒攻击（FGSM、BIM和PGD）来破坏上下文窗口中的单个片段，随后通过因果追踪定位…

    arXiv:2612.04835v1 Announce Type: new  Abstract: Time-series foundation models (TSFMs) report strong zero-shot forecasting performance, but where they store factual associations internally that drive a particular forecast, and whether the association can be corrected after a malicious attack are open questions. While these models are increasingly deployed in industrial settings such as power grids, traffic and finance, they remain vulnerable to careful backdoor injections inducing catastrophic operational hazards. To address this, we introduce TS-Edit, a novel model editing framework for adversarial defense in TSFMs. We extend model interpretability approaches built for language models such as causal tracing, ROME, sequential ROME and MEMIT on TimesFM 2.5, a decoder-only transformer model and evaluate the framework on popular time-series benchmarks. We use masked white-box attacks (FGSM, BIM and PGD) to corrupt a single segment of the context window; causal tracing then localizes the d
    
[^181]: Wand3D：手臂作为标定杆的相机自标定与规范3D提升，实现相机可迁移的机器人操作

    Wand3D: Arm-as-Wand Calibration and Canonical 3D Lifting for Camera-Transferable Robot Manipulation

    [https://arxiv.org/abs/2612.04817](https://arxiv.org/abs/2612.04817)

    Wand3D让机器人通过简短的与任务无关的手臂扫掠自主定位被移动的外部相机，并将外部与腕部观测融合到规范机器人坐标系网格中，使已训练的操作策略无需目标视角演示或微调、参数完全不变即可在新相机位置下直接复用。

    

    我们研究如何在外部相机被移动后复用已训练的操作策略，而无需目标视角的演示数据或微调。这类相机移动在工作站重新配置时十分常见，即使任务本身不变，也会大幅降低策略成功率。我们提出Wand3D，让机器人通过一次简短的、与任务无关的手臂扫掠自主定位相机。利用恢复出的相机位姿，Wand3D将外部相机与腕部相机的观测对齐并融合到一个规范的机器人坐标系网格中，该网格中各位置在不同相机摆放方式下保持相同的物理含义。这一表示使已训练的策略无需改变任何参数即可继续运行。在五个RLBench任务和40个未见过的相机摆放（其中一半超出训练范围）的仿真实验中，Wand3D实现了72.8%的平均闭环成功率，比最强基线高出17.6个百分点，而该基线使用的是相同的估计位姿。平均成功率仅低0.7个百分点……（摘要在此处截断）

    arXiv:2612.04817v1 Announce Type: cross  Abstract: We study how to reuse a trained manipulation policy after its external camera is moved, without target-view demonstrations or fine-tuning. Such moves are common when workstations are reconfigured and can sharply reduce policy success even though the task remains unchanged. We propose Wand3D, in which the robot locates the camera itself through a short, task-independent arm sweep. Using the recovered pose, Wand3D aligns and fuses external and wrist observations in a canonical robot-frame grid, whose locations retain the same physical meaning across camera placements. This representation enables the trained policy to operate with unchanged parameters. In simulation on five RLBench tasks and 40 unseen camera placements, half outside the training range, Wand3D achieves 72.8% average closed-loop success, 17.6 percentage points above the strongest baseline, which receives the same estimated poses. Average success is only 0.7 points lower out
    
[^182]: GEAR：通过梯度对齐策略提取弥合规划器与执行器之间的差距

    GEAR: Bridging the Planner-Actor Gap via Gradient-Aligned Policy Extraction

    [https://arxiv.org/abs/2612.04799](https://arxiv.org/abs/2612.04799)

    GEAR从连续时间HJB方程中推导出一阶几何对齐度量并将其作为调制权重嵌入，把发散的前向KL转化为聚焦的、追求模式的策略提取目标，从而有效弥合混合MBRL中规划器与执行器之间的失配问题。

    

    混合式基于模型的强化学习（MBRL）将前瞻规划与演员-评论家优化相结合，实现了卓越的样本效率。然而，这种解耦架构存在一个关键的规划器-执行器失配问题。现有的策略对齐方法面临结构性困境：前向KL散度会引发模式覆盖式的目标冲突，而反向KL散度则依赖于脆弱的代理指标，从而限制了模型的表达能力。为应对这一挑战，我们提出了梯度嵌入对齐正则化（GEAR），这是一个统一的样本内策略提取框架。其核心在于，我们从连续时间的汉密尔顿-雅可比-贝尔曼（HJB）方程中推导出一阶几何对齐度量，用于评估动作演化相对于局部价值梯度的契合程度。通过将该度量作为绝对调制权重嵌入，GEAR消除了虚假模仿，并将本质上发散的前向KL转化为聚焦的、追求模式的优化目标。在具有挑战性的基准测试上的评估……

    arXiv:2612.04799v1 Announce Type: cross  Abstract: Hybrid model-based reinforcement learning (MBRL) integrates lookahead planning with actor-critic optimization for exceptional sample efficiency. However, this decoupled architecture suffers from a critical planner-actor mismatch. Existing policy alignment methods face a structural dilemma: forward KL triggers mode-covering objective conflicts, while reverse KL relies on brittle proxies that bottleneck expressivity. To address this challenge, we propose Gradient-Embedded Alignment Regularization (GEAR), a unified in-sample extraction framework. At its core, we derive a first-order geometric alignment metric from the continuous-time Hamilton-Jacobi-Bellman (HJB) equation to evaluate action evolution against the local value gradient. By embedding this metric as an absolute modulation weight, GEAR eliminates spurious imitation and transforms the inherently diffuse forward KL into a focused, mode-seeking objective. Evaluations on the challe
    
[^183]: 从数量到质量：针对含缺失值水质数据的跨域时空插补

    From Quantity to Quality: Cross-Domain Spatial-Temporal Imputation for Water Quality Data with Missing Values

    [https://arxiv.org/abs/2612.04786](https://arxiv.org/abs/2612.04786)

    提出一种跨域扩散模型，利用共享空间图神经网络从数据丰富的水量指标向稀疏水质指标迁移知识，以实现含缺失值水质数据的时空插补。

    

    水文系统通常在同一组监测站同时监测水量数据（例如日径流量）和水质数据（例如营养物浓度）。这些指标共享相同的空间拓扑结构，但在时间动态和数据完整性方面存在差异：水量数据记录密集，而水质数据由于测量困难或成本原因较为稀疏。这引出了一个关键研究问题：如何通过从丰富的水量指标（即源域）中迁移知识，对稀疏观测的水质指标（即目标域）进行插补。现有的时空插补方法通常对每个指标独立训练，未能显式利用共享的空间拓扑结构，也无法适应目标域特有的时间动态。我们提出了一种用于时空插补的跨域扩散模型，该模型集成了一个共享的空间图神经网络，以捕获空间不变的特征

    arXiv:2612.04786v1 Announce Type: cross  Abstract: Hydrological systems routinely monitor both water quantity data (e.g., daily discharge) and water quality data (e.g., nutrient concentrations) at the same set of stations. These indicators share a common spatial topology but differ in temporal dynamics and data completeness: quantity data are densely recorded, whereas quality data are sparse due to measurement difficulties or costs. This raises a key research problem: imputing sparsely observed water quality indicators (i.e., target domain) by transferring knowledge from abundant water quantity indicators (i.e., source domain). Existing spatial-temporal imputation methods are typically trained independently for each indicator, failing to explicitly leverage the shared spatial topology or adapt to target-specific temporal dynamics. We propose a cross-domain diffusion model for spatial-temporal imputation. It integrates a shared spatial graph neural network to capture spatially invariant
    
[^184]: 低频是关键：谱图元估计

    Low Frequencies Are the Key: Spectral Graphon Estimation

    [https://arxiv.org/abs/2612.04772](https://arxiv.org/abs/2612.04772)

    该论文提出谱图元估计方法，利用DFT和DCT变换以及通过优化谱粗糙度和系数相干性推断的节点排序，使不同大小的图无需建立节点对应关系即可通过低频谱表示进行比较和图元估计，并可扩展到图分类任务。

    

    从多个观测图中估计图元（graphon）具有挑战性，原因在于图的大小各异且缺乏节点对应关系。我们提出了谱图元估计方法，其动机源于一个简单的原理：在合适的节点排序下，低频能够很好地建模观测图。我们使用离散傅里叶变换（DFT）和离散余弦变换（DCT）来获得共同的谱表示，使不同大小的图无需调整尺寸或建立节点对应关系即可进行比较。我们通过优化各图之间的谱粗糙度和系数相干性来推断特定于图的节点排序，从而倾向于得到单独低频且相互对齐的表示。我们进一步将该方法扩展到图分类任务。在单调与非单调图元上的示例实验表明，该方法在估计质量、可扩展性和性能方面均有提升。

    arXiv:2612.04772v1 Announce Type: cross  Abstract: Graphon estimation from multiple observed graphs is challenging due to varying graph sizes and lack of node correspondence. We propose Spectral Graphon Estimation, motivated by a simple principle: under a suitable node ordering, low frequencies model observed graphs well. We use the discrete Fourier transform (DFT) and discrete cosine transform (DCT) to obtain a common spectral representation, enabling graphs of different sizes to be compared without resizing or establishing node correspondence. We infer graph specific node orderings by optimizing spectral roughness and coefficient coherence across graphs, thereby favoring representations that are individually low frequency and mutually aligned. We further extend the strategy to graph classification. Illustrative experiments across monotonic and non-monotonic graphons demonstrate improved estimation, scalability, and performance.
    
[^185]: SpeedForce：面向神经网络原子间势的硬件对齐消息传递

    SpeedForce: Hardware-Aligned Message Passing for Neural Network Interatomic Potentials

    [https://arxiv.org/abs/2612.04770](https://arxiv.org/abs/2612.04770)

    SpeedForce通过硬件对齐的消息传递设计（逐原子稠密投影与片上寄存器累加），将神经网络原子间势的能量和力计算速度提升最高72.7倍，同时保持相当或更优的精度。

    

    我们提出了SpeedForce，一种高效的神经网络原子间势（NNIP），可用于分子动力学模拟，其在计算能量和原子力方面比领先的NNIP快达72.7倍，同时精度相当甚至更优。分子动力学被广泛应用于化学、材料科学和生物物理学领域，其对能量和力的反复计算使得单次计算成本至关重要。在NNIP中，这一成本主要由消息传递主导，而消息传递通常会生成庞大的逐边中间张量。将这些张量写入全局内存并在聚合时重新读取，会造成严重的内存瓶颈。SpeedForce通过减少消息传递和反向微分过程中的全局内存流量来解决这一瓶颈。其消息传递模块对每个原子仅执行一次稠密特征投影，每条消息只需简单的成对运算。随后，消息可以直接在片上寄存器中累加，避免了中间结果的反复读写……

    arXiv:2612.04770v1 Announce Type: new  Abstract: We introduce SpeedForce, a highly efficient neural network interatomic potential (NNIP) for molecular dynamics that is up to $72.7\times$ faster at calculating energies and atomic forces than leading NNIPs, with comparable or better accuracy. Molecular dynamics is widely used in chemistry, materials science, and biophysics. Its repeated evaluation of energies and forces makes per-evaluation cost critical. In NNIPs, this cost is dominated by message passing, which often generates large intermediate per-edge tensors. Writing and rereading these tensors in global memory for aggregation can create a major memory bottleneck. SpeedForce addresses this bottleneck by reducing global memory traffic during message passing and differentiation. Its message-passing block performs dense feature projections once per atom, requiring only simple pairwise operations per message. Messages can then be accumulated directly in on-chip registers, avoiding inte
    
[^186]: 测量次数并不足够：随机量子神经网络对抗评估中的掩码覆盖与测量精度

    Shots Are Not Enough: Mask Coverage and Shot Precision in Adversarial Evaluation of Stochastic Quantum Neural Networks

    [https://arxiv.org/abs/2612.04756](https://arxiv.org/abs/2612.04756)

    该论文系统研究了随机量子神经网络对抗评估中测量预算与随机掩码覆盖的交互作用，并通过精确预言机参考将测量误差与随机覆盖不足分离，发现增大测量预算仅适度增强攻击效果，而固定预算下的重新分配影响微小且方向不一致。

    

    随机量子神经网络将有限的电路测量与随机门掩码相结合，因此对抗评估必须同时解决测量精度与随机支撑覆盖两个问题。我们在一项固定的五随机种子理想电路评估中研究这种交互作用，该评估涵盖两个数据集、两种QNN架构、三种测量预算（B∈{128,512,2048}）以及三种掩码-测量分配方案。更大的预算能适度增强攻击效果，而固定预算下的重新分配只产生微小且方向不一致的影响。在匹配的科学设置下，经验证集选择的SPSA配置在每数据集所有18个预先声明的分层中均弱于参数移位方法；观测到的物理成本则因估计器而异。单量子比特模型的精确512掩码预言机以及双量子比特模型经定量认证的运行K参考值，将测量误差与不完整的随机覆盖区分开来。在B=2048时，所有十二个校准行均通过了……（原文摘要在此处截断）

    arXiv:2612.04756v1 Announce Type: new  Abstract: Stochastic quantum neural networks (QNNs) couple finite circuit measurements with random gate masks, so adversarial evaluation must resolve both measurement precision and stochastic-support coverage. We study this interaction in a frozen five-seed ideal-circuit evaluation spanning two datasets, two QNN architectures, three budgets ($B\in\{128,512,2048\}$), and three mask--shot allocations. Larger budgets modestly strengthen attacks, whereas fixed-budget reallocations have small, directionally inconsistent effects. Under matched scientific settings, the validation-selected SPSA configuration is weaker than parameter shift in all 18 predeclared strata per dataset; observed physical costs differ by estimator. An exact 512-mask oracle for the one-qubit model and quantitatively certified operational-$K$ references for the two-qubit model separate shot error from incomplete stochastic coverage. At $B2048$, all twelve calibration rows pass the 
    
[^187]: 面向量子Stackelberg均衡的理性无关强化学习：极小极大遗憾与自适应

    Rationality-Agnostic Reinforcement Learning for Quantal Stackelberg Equilibrium: Minimax Regret and Adaptation

    [https://arxiv.org/abs/2612.04752](https://arxiv.org/abs/2612.04752)

    该论文提出了一种无需已知跟随者理性程度及其上界的理性无关强化学习算法，在量子Stackelberg马尔可夫博弈中实现了极小极大最优的遗憾速率 Õ(dH^{3/2}√T)，并刻画了理性未知带来的显式额外代价。

    

    我们研究了回合制Stackelberg马尔可夫博弈中的在线强化学习问题，其中短视的跟随者以量子化（quantal）方式响应领导者所承诺的策略。领导者仅从轨迹中学习未知环境与跟随者的响应模式，而无法观测跟随者的奖励，且理性程度可能未知并在不同步骤间存在差异。在线性函数逼近下，我们证明了即使理性程度已知，期望遗憾仍存在 Ω(dH^{3/2}√T) 的下界，其中 d、H、T 分别表示特征维度、回合长度与回合数。随后，我们提出了一种理性无关的算法，该算法既不需要将理性程度作为输入，也不需要其有效上界，并能达到高概率遗憾界，其主速率为极小极大最优的 Õ(dH^{3/2}√T)，外加一个显式的附加代价。对于有限状态空间且跟随者动作空间大小固定的情形，该附加代价关于理性程度及其他模型参数是多项式级的。

    arXiv:2612.04752v1 Announce Type: new  Abstract: We study online reinforcement learning in episodic Stackelberg Markov games, where a myopic follower responds quantally to the leader's committed policy. The leader learns an unknown environment and follower response from trajectories without observing follower rewards, and rationality may be unknown and differ across steps. Under linear function approximation, we establish an $\Omega(dH^{3/2}\sqrt T)$ lower bound on expected regret even with known rationality, where $d,H,T$ denote feature dimension, horizon length, and episode count. We then develop a rationality-agnostic algorithm that requires neither rationality nor a valid upper bound as input and achieves a high-probability regret bound with the minimax-optimal leading rate $\widetilde O(dH^{3/2}\sqrt T)$ plus an explicit additive cost. For finite state spaces and fixed follower action-space size, the additive cost is polynomial in rationality and other model parameters, and polylo
    
[^188]: CGMD-IP：面向整数规划的基于部分赋值的掩码离散扩散方法

    CGMD-IP: Masked Discrete Diffusion over Partial Assignments for Integer Programming

    [https://arxiv.org/abs/2612.04722](https://arxiv.org/abs/2612.04722)

    CGMD-IP 提出了一种在部分赋值上进行掩码离散扩散的整数规划求解方法，通过图去噪器预测未赋值变量，并结合界传播、对偶固定与残差 LP 检查的控制器动态利用赋值带来的约束简化，在不调用混合整数求解器的情况下取得了最低的平均参考差距。

    

    整数赋值可以简化约束并限制剩余的选择，为后续预测提供信息。我们提出了 CGMD-IP，这是一种面向整数规划的掩码离散扩散方法，它在整个生成过程中利用这些影响。每个中间状态表示一个部分赋值。图去噪器从残差问题中预测未赋值的变量取值，而控制器则应用界传播、基于目标函数的对偶固定、残差线性规划（LP）不可行性检查和有界恢复。基础采样链不调用任何混合整数求解器。我们证明了传播操作能够保留当前部分赋值的所有可行补全，并且只要存在最优解，对偶固定就能保留至少一个最优补全。在四个二元基准测试族上，CGMD-IP 在所有不调用混合整数求解器而生成完整赋值的评估方法中实现了最低的平均参考差距。

    arXiv:2612.04722v1 Announce Type: cross  Abstract: An integer assignment can simplify constraints and restrict the remaining choices, providing information for subsequent predictions. We propose CGMD-IP, a masked discrete diffusion method for integer programming that uses these consequences throughout generation. Each intermediate state represents a partial assignment. A graph denoiser predicts unassigned values from the residual problem, while a controller applies bound propagation, objective-based dual fixing, residual-LP infeasibility checks, and bounded recovery. The base sampling chain uses no mixed-integer solver calls. We show that propagation preserves all feasible completions of the current partial assignment and that dual fixing preserves at least one optimal completion whenever one exists. On four binary benchmark families, CGMD-IP achieves the lowest mean reference gaps among the evaluated methods that generate complete assignments without mixed-integer solver calls. Across
    
[^189]: PVBoost：用于时间序列异常检测的后验校准方差提升方法

    PVBoost: Posterior-Calibrated Variance Boosting for Time-Series Anomaly Detection

    [https://arxiv.org/abs/2612.04721](https://arxiv.org/abs/2612.04721)

    PVBoost提出了一种无监督、模型无关的时间序列异常检测框架，通过迭代提升机制利用弱学习器预测方差作为无标签的异常性指标，联合实现异常分数优化与决策阈值选择。

    

    时间序列异常检测（TSAD）通常以无监督方式分两步进行：评分，即为每个时间步分配一个异常分数；以及阈值化，将分数转换为二元决策。先前的工作大多集中于评分环节，而将阈值化留给临时性的启发式方法，然而任何阈值都无法挽救那些在分数排序中低于正常波动的异常。这引出了一个关键问题：给定来自黑盒检测器的异常分数，我们如何在无标签的情况下联合优化分数并选择决策阈值？为了解决这一问题，我们提出了PVBoost，一个无监督、模型无关的框架，它将分数优化（即修正固定检测器的分数）与阈值选择相结合。PVBoost将优化过程形式化为迭代提升，并利用弱学习器预测在各次迭代间的方差作为无标签的异常指标，因为异常本质上更难以……（原文摘要此处截断）

    arXiv:2612.04721v1 Announce Type: new  Abstract: Time-series anomaly detection (TSAD) is typically performed without supervision in two steps: scoring, which assigns each time step an anomaly score, and thresholding, which converts the scores into binary decisions. Prior work largely focuses on scoring and leaves thresholding to ad hoc heuristics, yet no threshold can recover an anomaly that the scores rank below normal fluctuations. This raises a key question: given anomaly scores from a black-box detector, how can we jointly refine the scores and select a decision threshold without labels? To address this question, we propose PVBoost, an unsupervised, model-agnostic framework that couples score refinement, i.e., correcting the scores of a fixed detector, with threshold selection. PVBoost formulates refinement as iterative boosting and uses the variance of weak-learner predictions across iterations as a label-free indicator of abnormality, since anomalies are intrinsically harder to m
    
[^190]: AEGIS：几乎必然安全的离线强化学习

    AEGIS: Almost Surely Safe Offline Reinforcement Learning

    [https://arxiv.org/abs/2612.04716](https://arxiv.org/abs/2612.04716)

    AEGIS提出了一种安全的离线强化学习框架，通过最坏情况备份将可行状态-预算对集合表征为可行性评论家的上图，并扩展隐式Q学习同时训练可行性与奖励评论家，以此引导扩散策略在多种安全预算下生成几乎必然满足约束的高价值动作。

    

    在离线强化学习中确保安全性保证仍然具有挑战性，尤其是当安全约束必须几乎必然成立时。此外，由于预先指定单一安全预算（约束阈值）通常很困难，因此希望学习一个能够在广泛预算范围内部署的基础策略。我们提出了AEGIS（Almost-sure Epigraph-Guided Implicit Safety，几乎必然上图引导的隐式安全），这是一个安全的离线强化学习框架，它通过考虑各种可行预算下几乎必然约束的评论家来指导扩散策略的训练。AEGIS将初始状态-预算对的可行集合表征为通过最坏情况备份更新的可行性评论家的上图。基于所提出的表征，我们扩展了隐式Q学习（IQL），以同时训练可行性评论家和奖励评论家。我们利用这些评论家引导扩散策略偏向高价值的可行动作。因此，AEGIS将扩散从……

    arXiv:2612.04716v1 Announce Type: cross  Abstract: Ensuring safety guarantees in offline reinforcement learning remains challenging, especially when safety constraints must hold almost surely. Moreover, as pre-specifying a single safety budget (constraint threshold) is often challenging, it is desirable to learn a foundation policy that can be deployed across a broad range of budgets. We introduce AEGIS (Almost-sure Epigraph-Guided Implicit Safety), a safe offline RL framework that can guide diffusion policy training via critics that account for almost-sure constraints across various feasible budgets. AEGIS characterizes the feasible set of initial state-budget pairs as the epigraph of a feasibility critic updated via the worst-case backup. Building on the proposed characterization, we extend implicit Q-learning (IQL) to train both feasibility and reward critics. We use these critics to bias a diffusion policy toward high-value feasible actions. Consequently, AEGIS turns diffusion from
    
[^191]: Papersmith：面向研究者主导式科学生产的智能体导师与工作区编排框架

    Papersmith: Agent Tutors and Workspace Orchestration for Researcher-Led Scientific Paper Production

    [https://arxiv.org/abs/2612.04686](https://arxiv.org/abs/2612.04686)

    Papersmith提出了一种工作区编排框架，通过智能体导师、评判者和审批门三大组件，在论文写作全过程中支持并赋能研究者而非取代他们，解决了全自动论文生成中论断无来源、决策不透明、研究者缺乏理解的问题。

    

    基于大语言模型智能体的编排框架如今可以将一个研究想法一路推进到成稿，往往只需极少甚至完全没有人工参与。这种自动化把研究者变成了成稿的审阅者：论断在缺乏可验证来源的情况下进入文本，塑造论文的各项决策发生在不透明的运行过程之中，而没有任何机制帮助研究者理解论文所报告的概念、数学与实验。本工作提出了Papersmith，这是一个以工作区编排的框架，在科学论文的构建全过程中支持而非取代研究者，其通过三个组件实现：（i）智能体导师、评判者与审批门：导师帮助塑造研究想法，讨论数学与实验设计，并评估研究者的理解程度和设计的成熟度；评判者对每个产物进行批判性审查；仪表板保存概念验证与新颖性判断……（原文摘要在此处截断）

    arXiv:2612.04686v1 Announce Type: cross  Abstract: Orchestration frameworks built on large language model agents now take a research idea all the way to a manuscript, often with little or no human participation. This automation turns the researcher into the reviewer of a finished draft: claims reach the text without a verifiable source, the decisions that shape the work are taken inside an opaque run, and nothing helps the researcher understand the concepts, mathematics and experiments the paper reports. This work introduces Papersmith, a workspace-orchestrated framework that supports the researcher, instead of replacing them, throughout the construction of a scientific paper, through three components. (i) Agent tutors, judges and approval gates: tutors help shape the idea, discuss the mathematics and the experimental design, and assess the researcher's understanding and the design's maturity; judges criticize each artefact; and the dashboard holds the proof of concept, the novelty dec
    
[^192]: 循环更深还是分支更宽？面向循环语言模型的最终循环混合方法

    Loop Deeper or Branch Wider? Final-Loop Mixtures for Looped Language Models

    [https://arxiv.org/abs/2612.04683](https://arxiv.org/abs/2612.04683)

    提出“最终循环混合”方法，将循环语言模型的最后一次循环并行运行两次并用学习到的门控混合预测，在与多加一次循环相同的训练成本下取得更好效果，且优势随模型深度增长。

    

    循环语言模型在每个 token 上重复使用同一组层多次，因此给它们增加计算量的常规方式是再多运行一次循环。遗憾的是，随着模型变深，每次额外循环带来的收益越来越小：在我们 150M 参数的模型中，从两次循环增加到三次循环可使困惑度降低 4.9%，但在 500M 模型中仅降低 1.1%。我们提出疑问：这些计算量用于分支更宽是否比用于循环更深更划算？我们的最终循环混合方法将最后一次循环并行运行两次——一次从常规的隐状态开始，另一次从其学习到的偏移量开始——并用一个学习到的门控将两个下一 token 预测混合起来。一个包含 L 次循环的混合模型每 token 的训练成本与一个普通 L+1 次循环的模型相同，因此我们在相同的 10B FineWeb-Edu token 上对二者进行直接比较。在 150M 至 500M 参数的模型中，混合方法在 6 个分布内设置中的 5 个以及全部 6 个分布外设置中表现更优，且其领先幅度随模型深度增加而扩大。在 150M 和 250M 的对照实验中，它……

    arXiv:2612.04683v1 Announce Type: new  Abstract: Looped language models reuse one block of layers several times per token, thus the usual way to give them more compute is running another loop. Unfortunately, each extra loop helps less as models get deeper. Going from two to three loops lowers perplexity by 4.9% in our 150M-parameter model but by only 1.1% at 500M. We ask whether this compute is better spent branching wider than looping deeper. Our final-loop mixture runs the last loop twice in parallel, from the usual hidden state and from a learned offset of it, and mixes the two next-token predictions with a learned gate. A mixture with $L$ loops costs as much to train per token as a plain model with $L+1$ loops, so we compare the two directly, trained on the same 10B tokens of FineWeb-Edu. Across models with 150M to 500M parameters, the mixture is better in 5 of 6 in-distribution and all 6 out-of-distribution settings, and its lead grows with depth. In a control at 150M and 250M, it
    
[^193]: 面向生物学意义概念的分类学引导稀疏自编码器

    Taxonomy-Guided Sparse Autoencoders for Biologically Meaningful Concepts

    [https://arxiv.org/abs/2612.04671](https://arxiv.org/abs/2612.04671)

    提出GroupTopK激活函数，将分类学作为弱监督引导稀疏自编码器学习群体特异性的、具有生物学意义的概念，从而在无需预定义性状标注的情况下可扩展地识别候选生物性状。

    

    生物性状为比较生物体和理解地球上数百万物种之间的进化与生态关系提供了共同基础。然而，提取和表征这些性状需要大量的专家投入。我们研究了稀疏自编码器（SAE）作为一种可扩展的方法，用于在没有预定义性状标注的情况下识别候选性状。我们发现，传统的SAE可能学习到不一致的概念，并倾向于偏好频繁出现或背景性的模式，导致潜在具有信息价值的性状得不到充分捕捉。因此，我们提出将分类学作为弱监督来引导SAE训练——分类学提示哪些生物体应该共享概念，但并不规定这些概念必须代表什么。我们通过GroupTopK实现这一想法，这是一种鼓励学习群体特异性概念的激活函数。应用于iNaturalist 2021动物图像上的多个SAE变体，GroupTopK学习到……（摘要原文在此处截断）

    arXiv:2612.04671v1 Announce Type: cross  Abstract: Biological traits provide a common basis for comparing organisms and understanding evolutionary and ecological relationships among Earth's millions of species. Yet extracting and characterizing these traits requires extensive expert effort. We investigate sparse autoencoders (SAEs) as a scalable approach to identifying candidate traits without predefined trait annotations. We find that conventional SAEs can learn inconsistent concepts and favor frequent or background patterns, leaving potentially informative traits poorly captured. We therefore propose to incorporate taxonomy as weak supervision to guide SAE training---taxonomy suggests which organisms should share concepts without prescribing what those concepts must represent. We implement this idea through GroupTopK, an activation function that encourages the learning of group-specific concepts. Applied to multiple SAE variants on iNaturalist 2021 animal images, GroupTopK learns sub
    
[^194]: 基于置信度驱动的增量模态选择实现大型多模态模型的高效推理

    Confidence-Driven Incremental Modality Selection for Efficient Inference with Large Multimodal Models

    [https://arxiv.org/abs/2612.04662](https://arxiv.org/abs/2612.04662)

    该论文提出了一种基于模型预测置信度的增量模态选择框架，先使用低成本的文本输入进行推理，仅在置信度不足时才引入图像模态，从而在保持性能的同时显著降低大型多模态模型的推理成本与延迟。

    

    大型多模态模型在不同数据领域和模型架构上的表现仍然不一致，没有任何单一模型展现出明显的优势。此外，模态专用编码器（如视觉编码器）的集成使得基于Transformer的多模态模型计算成本高昂，且容易产生较高的推理延迟。有趣的是，许多大型多模态模型即使仅使用文本输入也能表现出强大的性能，特别是在文本承载大量信息的任务中。受此观察启发，我们提出了一个成本感知的增量模态选择框架，自适应地决定何时引入更高成本的模态。该方法从低成本输入（文本）开始，仅在必要时才添加成本更高的模态（图像）。我们方法的核心是利用模型导出的下一词元概率来评估预测置信度：如果模型足够自信，则……

    arXiv:2612.04662v1 Announce Type: new  Abstract: The performance of Large Multimodal Models (LMMs) remains inconsistent across data domains and model architectures, with no single model demonstrating clear superiority. Furthermore, the integration of modality-specific encoders (e.g., vision encoders) makes transformer-based multimodal models computationally expensive and prone to high inference latency. Interestingly, many LMMs exhibit strong performance even when operating solely on textual inputs, particularly in tasks where text carries substantial information. Motivated by this observation, we propose a cost-aware, incremental modality selection framework that adaptively determines when to incorporate higher-cost modalities. The approach begins with a low-cost input (text) and adds the costlier modality (the image) only when necessary. Central to our method is the use of model-derived next-token probabilities to assess prediction confidence: if the model is sufficiently confident u
    
[^195]: 面向隐私保护线性上下文老虎机的一种简单加权回归方法

    A Simple Weighted Regression for Private Linear Contextual Bandits

    [https://arxiv.org/abs/2612.04644](https://arxiv.org/abs/2612.04644)

    本文提出一种基于不确定性相关权重的简单加权 LinUCB 算法，在联合差分隐私下将隐私代价转化为仅随时间多对数级增长的附加遗憾项，同时保持与非隐私情形相同的置信半径尺度。

    

    我们研究了在联合差分隐私（JDP）下具有对抗性上下文的线性上下文老虎机问题，其中上下文和奖励均属于敏感信息。我们提出了 LinUCB 的一个简单加权变体，在 $(\varepsilon,\delta)$-JDP 下实现了高概率遗憾 $\widetilde O(d\sqrt{T}+d^{5/2}\sqrt{\log(2/\delta)}/\varepsilon)$，其中 $d$ 为特征维度，$T$ 为决策总轮数。因此，隐私保护带来的额外代价仅随 $T$ 以多对数级别增长。受抗污染线性老虎机的启发，我们的核心思想是使用与不确定性相关的权重，在与预测误差相关的几何结构中控制回归统计量的敏感度。这使得置信半径能够保持在非隐私情形下的统计尺度，并通过降权所产生的遗憾来吸收隐私代价。我们进一步开发了一种隐私保护的稀疏更新机制，在自适应选择的（轮次）上释放带噪声的回归增量。

    arXiv:2612.04644v1 Announce Type: new  Abstract: We study linear contextual bandits with adversarial contexts under joint differential privacy (JDP), where both contexts and rewards are sensitive. We develop a simple weighted variant of LinUCB that achieves high-probability regret $\widetilde O(d\sqrt{T}+d^{5/2}\sqrt{\log(2/\delta)}/\varepsilon)$ under $(\varepsilon,\delta)$-JDP, where $d$ is the feature dimension and $T$ is the horizon. Thus, privacy incurs an additive cost that grows only polylogarithmically with $T$. Inspired by corruption-robust linear bandits, our key idea is to use uncertainty-dependent weights to control the sensitivity of regression statistics in the geometry relevant to prediction error. This allows us to keep the confidence radius at its nonprivate statistical scale and absorb the privacy cost through the regret associated with downweighting. We further develop a private rare-update mechanism that releases noisy regression increments over adaptively chosen di
    
[^196]: Lego-Diffusion：基于稀疏观测、面向多物理场偏微分方程的可组合结构保持生成算子

    Lego-Diffusion: Compositional Structure-Preserving Generative Operators for Multiphysics PDEs from Sparse Observations

    [https://arxiv.org/abs/2612.04622](https://arxiv.org/abs/2612.04622)

    提出Lego-Diffusion框架：为扩散、对流、反应等各物理过程分别训练条件扩散模型，直接从稀疏含噪的系数观测中推断并组装离散PDE的算子模块，且通过结构保持参数化保证生成样本满足耗散/守恒对称性与离散能量律。

    

    当系统的材料与传输系数只能通过稀疏且含噪的测量获得时，预测物理系统的演化十分困难。我们提出了Lego-Diffusion，它直接从系数测量中推断并组装离散化偏微分方程（PDE）的算子模块。在离线阶段，Lego-Diffusion为每个物理过程训练一个独立的条件扩散模型，这些过程包括扩散、对流、反应、漂移和强迫。每个条件扩散模型通过结构保持参数化，将稀疏、含噪的系数测量映射到相应的算子模块。该参数化强制执行与耗散或守恒相关联的对称性。对于线性系统，每个生成样本在向后欧拉或隐式中点时间积分下满足离散能量律。在线阶段，训练好的扩散模型……

    arXiv:2612.04622v1 Announce Type: new  Abstract: Predicting the evolution of a physical system is difficult when the material and transport coefficients of the system are available only through sparse and noisy measurements. We propose Lego-Diffusion, which infers and assembles the operator blocks of discretized partial differential equations (PDEs) directly from coefficient measurements. In the offline stage, Lego-Diffusion trains a separate conditional diffusion model for each physical process, including diffusion, advection, reaction, drift, and forcing. Each conditional diffusion model maps sparse, noisy coefficient measurements to the corresponding operator block through a structure-preserving parameterization. The parameterization enforces the symmetry associated with dissipation or conservation. For linear systems, each generated sample then satisfies a discrete energy law under backward Euler or implicit midpoint time integration. In the online stage, the trained diffusion mode
    
[^197]: 智能体修正案：修复评测考试以实现可信评估

    The Agent Amendments: Repairing exams for trustworthy evaluation

    [https://arxiv.org/abs/2612.04609](https://arxiv.org/abs/2612.04609)

    提出Agent Amendments，通过修复ALE基准任务流水线中跨越多个组件的隐藏缺陷（如上下文压缩导致智能体遗忘进度、任务禁止时仍可联网等），消除对评测结果的偏差性影响，使基准更可信并提升了模型分数。

    

    大语言模型的快速发布使得人们对专用基准测试的需求日益迫切，因为模型能力已经让许多旧测试趋于饱和。为满足这一需求，近期的基准测试（如Agents' Last Exam，ALE）在复杂的自包含任务完成流水线中考察多步推理、智能体工具使用、长上下文窗口以及真实世界的编程与安全约束。现有基准审计通常只针对流水线中的单一组件（例如仅评分器或环境），而我们发现流水线缺陷可能跨越多个组件。我们提出了Agent Amendments，对任务流水线所有组件中发现的隐藏缺陷进行修复——这些缺陷会使基准测试结果产生偏差并削弱可信度，例如在上下文压缩过程中擦除上下文导致智能体遗忘进度的错误，以及在任务明确禁止的情况下仍允许智能体访问互联网的问题。这些修复提升了模型在ALE基准上的分数，并显著提升了部分较小模型的表现……（原文摘要在此处截断）

    arXiv:2612.04609v1 Announce Type: new  Abstract: Rapid LLM releases have created an urgent need for specialized benchmarks to outpace model capabilities that have saturated older tests. To meet this need, recent benchmarks such as Agents' Last Exam (ALE) test multi-step reasoning, agentic tool use, long-context windows, and real-world coding and safety constraints within complex self-contained task completion pipelines. While existing benchmark audits typically target single pipeline components (e.g., only grader, or environment), we discover that pipeline flaws can span multiple components. We introduce the Agent Amendments, repairing hidden flaws uncovered on all components in the task pipeline that skew benchmark results and undermine trust, such as errors erasing context during compaction, causing agents to forget progress; and allowing agents to access the internet when a task disallows it. These repairs lift models' ALE benchmark scores, and significantly boosted some smaller mod
    
[^198]: 多模态检索中测试时推理的幻象

    The Illusion of Test-Time Reasoning in Multimodal Retrieval

    [https://arxiv.org/abs/2612.04601](https://arxiv.org/abs/2612.04601)

    研究揭示多模态检索中推理嵌入模型的收益大多不显著且集中于视频检索任务，简单的免训练嵌入均值中心化即可消除大部分收益，表明模型并不真正需要其生成的推理链。

    

    推理型嵌入模型在生成多模态嵌入之前会先产生一段思维链，并在 MMEB-V2 和 RMIR 等基准上报告了性能提升，但代价是巨大的训练和推理成本。我们探究这些收益从何而来，以及它们是否真正显著。在五个开源推理嵌入模型和所有 MMEB-V2 任务上，我们对比了每个模型在使用与不使用其自身推理时的表现。这些收益很小且集中在视频检索和时刻检索上，而对嵌入进行免训练的均值中心化处理即可消除其中很大一部分：在中心化之前，五个模型中只有三个的提升在统计上显著，中心化之后仅剩两个。中心化在视频任务以及模型训练数据之外的任务上帮助最大，在这些场景中，嵌入中存在的共享偏移量会使模型偏向高频候选而非正确答案。我们还发现移除推理痕迹的代价很小，这表明模型虽然会“阅读”自己的推理，但并不严格依赖它。

    arXiv:2612.04601v1 Announce Type: cross  Abstract: Reasoning embedders generate a chain of thought before producing a multimodal embedding, and report gains on benchmarks such as MMEB-V2 and RMIR at a large training and inference cost. We ask where these gains come from, and whether they are truly significant. Across five open reasoning embedders and all MMEB-V2 tasks, we compare each checkpoint with and without its own reasoning. The gains are small and concentrated in Video and Moment Retrieval, and a training-free mean-centering of the embeddings removes a large part of them: they are statistically significant for only three of the five models before centering and for two after. Centering helps most on video and on tasks outside the models' training data, where a shared offset in the embeddings favors frequent candidates over the correct ones. We find that removing the reasoning trace costs little, showing how models read their reasoning but do not strictly need it. Feeding the embe
    
[^199]: 一种面向机器人装配序列发现的集成框架：夹爪感知可行性与力引导执行

    An Integrated Framework for Robotic Assembly Sequence Discovery with Gripper-Aware Feasibility and Force-Guided Execution

    [https://arxiv.org/abs/2612.04597](https://arxiv.org/abs/2612.04597)

    该论文提出了一个集成框架，将基于图的装配序列规划、夹爪感知的可行性恢复、图神经网络计算加速与力引导执行相结合，实现了多零件结构在真实机器人上的自动化装配。

    

    我们提出了一个面向多零件结构自动化机器人装配序列规划的集成框架，结合了基于图的规划、夹爪感知的可行性恢复、学习加速的计算方法以及在物理机器人上的力引导执行。装配问题被表述为在图上的搜索：图中每个节点代表一个结构稳定的子装配体，每条边对应一个可行的装配动作，并通过多层级结构进行评估——在执行高保真物理仿真之前，先应用低成本的稳定性和错位检查。当夹爪几何形状导致装配图不连通时，我们利用非抓取式推动技能以及一种用于识别抓取到推动转换的基于采样的方法来恢复图的连通性。由于在不考虑夹爪几何形状的情况下被验证为可行的边，在纳入夹爪几何后通常仍然可行，我们在较低成本的……（摘要在此处被截断）

    arXiv:2612.04597v1 Announce Type: cross  Abstract: We present an integrated framework for automated robotic assembly sequence planning of multi-part structures, combining graph-based planning, gripper-aware feasibility recovery, learned computational acceleration, and force-guided execution on a physical robot. The assembly problem is formulated as a search over a graph in which each node represents a structurally stable subassembly and each edge corresponds to a feasible assembly action, evaluated through a multi-level hierarchy that applies inexpensive stability and dislocation checks before high-fidelity physics simulation. When gripper geometry disconnects the assembly graph, we restore connectivity with a non-prehensile pushing skill and a sampling-based method for identifying grasp-to-push transitions. Since edges verified as feasible without considering gripper geometry typically remain feasible once it is included, we train a Graph Neural Network (GNN) on less expensive gripper
    
[^200]: 广义残差闭合：持续学习与递归自我改进的统一理论

    Generalized Residual Closure: A Unified Theory of Continual Learning and Recursive Self-Improvement

    [https://arxiv.org/abs/2612.04596](https://arxiv.org/abs/2612.04596)

    该论文提出广义残差闭合（GRC）理论，将学习系统建模为以契约相对残差为原语的递归半封闭因果过程，从而把持续学习与递归自我改进统一为同一最小合法闭合操作的不同实例。

    

    当把一个学习系统视为一个因果过程——该过程必须在吸纳新交互的同时保持其与未来相关的关系可用——持续学习就成为一个单一的数学问题。我们提出广义残差闭合（Generalized Residual Closure, GRC），其基本原语是预测的联合延续与世界所返回的延续之间的相对于契约的残差。一个递归半封闭系统维护着一个可调用的关系核、一个活跃的扩展环、一个压缩的闭合记忆、一个递归状态和一个表示语言。其记忆存储的是闭合-延续核，这些核保留了输出、效果、后继、反馈以及下一次更新。更新是一次最小的合法闭合操作：它变换一个既有关系、把系统带向更精细的表示，或同时完成两者。任务边界只是可选的元数据，而训练、推理、记忆、控制与架构变化都不过是……

    arXiv:2612.04596v1 Announce Type: new  Abstract: Continual learning becomes a single mathematical problem when a learning system is treated as a causal process that must keep its future-relevant relations usable while incorporating new interaction. We introduce Generalized Residual Closure (GRC), whose primitive is a contract-relative residual between a predicted joint continuation and the continuation returned by the world. A recursive semi-closed system maintains a callable relation kernel, an active expansion ring, a compressed closure memory, a recurrent state, and a representation language. Its memory stores closure-continuation kernels that preserve outputs, effects, successors, feedback, and the next update. The update is one minimal lawful closure operation. It transforms an existing relation, carries the system to a finer representation, or performs both. Task boundaries are optional metadata, and training, inference, memory, control, and architecture change are instances of o
    
[^201]: BeliefTAP：利用追踪器无关的可学习信念滤波器实现身份歧义下的点跟踪

    BeliefTAP: Point Tracking under Identity Ambiguity with a Tracker-Agnostic Learnable Belief Filter

    [https://arxiv.org/abs/2612.04592](https://arxiv.org/abs/2612.04592)

    提出BeliefTAP，一种叠加在任意冻结跟踪器之上的追踪器无关可微信念滤波器，通过贝叶斯滤波在线积累证据并利用学习到的运动模型和集合Transformer加权测量，从而解决多候选点难以区分时的身份歧义问题，即使目标点在大多数帧中混于候选之中也能保持身份不丢失。

    

    当多个点与被查询点的匹配程度几乎相同时，点跟踪器会丢失该点的身份信息，因为它们在每一帧都只承诺一个候选点。我们将这种身份歧义定义为非唯一特征对应，并将其分为三种类型：相似外观捕获、遮挡后的重新捕获，以及目标点位于表面交界边界上的归属歧义。我们推出了AmbiTAP，一个能够逐一隔离这三种歧义类型的合成测试套件，并展示了四个最先进的跟踪器即使目标点在大多数帧中都位于候选点之中，仍然会丢失其身份。我们提出了BeliefTAP，一个可叠加在任何冻结跟踪器之上的追踪器无关的可微信念滤波器：通过在网格上对位置和可见性进行贝叶斯滤波，将跟踪器给出的点以及代价体中的候选点保持为加权假设，利用学习到的运动模型传播信念，并使用集合Transformer对测量值进行加权，从而在线积累证据直到做出最终决策。该方法通过精确反向传播进行端到端训练。

    arXiv:2612.04592v1 Announce Type: cross  Abstract: Point trackers lose the identity of the queried point when several points match it about equally well, because they commit to one candidate per frame. We define this identity ambiguity as non-unique feature correspondence, with three types: look-alike capture, re-acquisition after occlusion and membership on the boundary between surfaces. We introduce AmbiTAP, a synthetic suite that isolates each type, and show that four state-of-the-art trackers lose identity although the target is among the candidates in most frames. We propose BeliefTAP, a tracker-agnostic differentiable belief filter on top of any frozen tracker: a Bayes filter over position and visibility on a grid keeps the tracker's point and the candidates of a cost volume as weighted hypotheses, a learned motion model propagates the belief and a set transformer weighs the measurements, so that evidence accumulates online until it decides. Trained end to end with exact backprop
    
[^202]: 时空协方差神经网络在多尺度fMRI分析中的可迁移性

    Transferability of Spatiotemporal coVariance Neural Networks for Multiscale fMRI Analysis

    [https://arxiv.org/abs/2612.04584](https://arxiv.org/abs/2612.04584)

    该论文提出时空协方差神经网络（STVNN），其可学习参数数量与脑区数量无关，使得在一个分辨率下训练的模型无需重新训练即可迁移至其他分辨率，并借助图子理论为多尺度fMRI分析的跨分辨率一致性提供了理论保证。

    

    通过功能磁共振成像（fMRI）测量的大脑活动可以借助不同的脑图谱在多个空间分辨率上进行表示。然而，机器学习模型通常是为单一分辨率设计的，无法处理其他分辨率的数据。我们研究了时空协方差神经网络（STVNNs）在多尺度血氧水平依赖（BOLD）活动中的可迁移性。STVNNs 使用空间协方差矩阵的多项式并结合时间卷积来处理多变量时间序列。由于其可学习参数的数量不依赖于区域数量，在一个分辨率下训练的 STVNN 可以直接应用于任何其他分辨率而无需重新训练。利用图子理论，我们证明了如果多尺度数据及其协方差矩阵是同一个连续极限的离散化，那么在不同分辨率 $m_1$ 和 $m_2$ 下应用的 STVNN 的输出（摘要在此处截断）……

    arXiv:2612.04584v1 Announce Type: new  Abstract: Brain activity measured with functional magnetic resonance imaging (fMRI) can be represented at multiple spatial resolutions via different brain atlases. However, machine learning models are typically designed for a single resolution and cannot process data at other resolutions. We investigate the transference of spatiotemporal coVariance neural networks (STVNNs) across multiscale blood oxygenation level--dependent (BOLD) activity. STVNNs process multivariate time series using polynomials of the spatial covariance matrix combined with temporal convolutions. Because their number of learnable parameters does not depend on the number of regions, an STVNN trained at one resolution can be applied at any other resolution without retraining. Leveraging graphon theory, we show that if the multiscale data and their covariance matrices are discretizations of a common continuous limit, the outputs of an STVNN applied at resolutions $m_1$ and $m_2$ 
    
[^203]: 多智能体辩论能否胜过采样？纠错、依赖性与测量误差

    Does Multi-Agent Debate Beat Sampling? Correction, Dependence and Measurement Error

    [https://arxiv.org/abs/2612.04570](https://arxiv.org/abs/2612.04570)

    该论文通过重新运行已发表实验并进行严格控制的新型对照实验，证明多智能体辩论相对于独立采样的优势大多源于解析器遗漏、种子与模板错误等测量误差的伪影，修正这些误差后辩论在绝大多数情况下并不优于等调用次数的采样。

    

    多智能体辩论让语言模型能够相互交流并修改解法，但关于它是否优于独立采样，已有研究的结论并不一致。我们重新运行了四项已发表的实验流程，并在四个推理基准上使用六个开源权重模型开展了新的对照实验。我们将辩论与等调用次数的采样以及匹配的私人修订进行比较，然后把每种效应分解为对单个答案的纠错、因答案趋同而丧失的投票收益、更小的最终投票规模以及评分误差。在我们的重新运行中，评估细节会实质性改变早期辩论研究所得出的结论。经过验证的答案读取流程消除了一个表面上的“辩论或投票”性能下降，这是因为已发布的解析器遗漏了随轮次推进而变得更常见的答案格式；而修正随机种子和聊天模板的错误后，原本表面上的 DMAD 收益变成了 3.9 分的损失。在我们的对照实验中，辩论仅在 Qwen3.8 于 MATH 数据集上以 4（原文此处截断）的幅度胜过等调用次数的采样。

    arXiv:2612.04570v1 Announce Type: new  Abstract: Multi-agent debate lets language models exchange and revise solutions, but studies disagree on whether it beats independent sampling. We re-run four published pipelines and conduct new controlled experiments with six open-weight models on four reasoning benchmarks. We compare debate with equal-call sampling and matched private revision, then decompose each effect into correction of individual answers, loss of voting benefit through convergence, a smaller final vote and scoring error. In our re-runs, evaluation details materially change the conclusions drawn from earlier debate studies. A validated answer-reading procedure removes an apparent Debate-or-Vote decline because the released parser misses answer formats that become more common across rounds, while fixing seed and chat-template errors turns an apparent DMAD gain into a 3.9-point loss. In our controlled experiments, debate beats equal-call sampling only for Qwen3.8 on MATH at a 4
    
[^204]: 标准评估在小模型RLVR中遗漏了什么：来自30次Countdown训练运行的证据

    What Standard Evaluation Misses in Small-Model RLVR: Evidence from 30 Countdown Training Runs

    [https://arxiv.org/abs/2612.04560](https://arxiv.org/abs/2612.04560)

    通过30次小模型RLVR训练实验，研究发现标准评估指标掩盖了运行间高达52个百分点的巨大差异、提示格式敏感性、晚期熵爆炸，以及主要来自格式改进而非真实能力提升的GSM8K虚假收益。

    

    基于可验证奖励的强化学习（RLVR）通常通过验证准确率和标准提示基准来评估。我们在Qwen2.5-1.5B-Instruct的30次Countdown训练运行中测试了这些评估指标所遗漏的内容：PPO、GRPO和DAPO风格训练（GRPO采用更宽的上限裁剪）各十个随机种子。平均Countdown准确率从训练前的不足5%提升至36.9%至40.4%之间，但同一方法的不同运行之间差异高达52个百分点。十八次运行在早期就缩短了回复长度，其平均准确率比其他运行低26个百分点。七次运行在后期出现熵爆炸并伴随退化的训练样本，但其中三次在其他解码设置下仍保持了高准确率。“早期缩短”和其他检查点在标准提示的GSM8K上分别取得66.5%和73.3%的得分，但在训练提示下仅为16.1%和65.3%。GSM8K严格模式的大幅提升主要反映了格式化效果：灵活准确率并未提升，而且格式……

    arXiv:2612.04560v1 Announce Type: cross  Abstract: Reinforcement learning with verifiable rewards (RLVR) is usually evaluated by validation accuracy and standard-prompt benchmarks. We test what these measures miss in 30 Countdown runs of Qwen2.5-1.5B-Instruct: ten seeds each of PPO, GRPO, and DAPO-style training (GRPO with a wider upper clip). Mean Countdown accuracy rose from below 5 percent before training to between 36.9 and 40.4 percent, but runs of one method differed by up to 52 percentage points. Eighteen runs shortened their responses early and averaged 26 percentage points below the others. Seven developed a late entropy explosion with degenerate training samples, yet three retained high accuracy under other decoding settings. Early-short and other checkpoints scored 66.5 percent and 73.3 percent on standard-prompt GSM8K but 16.1 percent and 65.3 percent with the training prompt. Large strict GSM8K gains mainly reflected formatting: flexible accuracy did not rise, and a format
    
[^205]: ContrAst：面向多模态天文数据的因式分解表示学习

    ContrAst: Factorized Representation Learning for Multimodal Astronomical Data

    [https://arxiv.org/abs/2612.04532](https://arxiv.org/abs/2612.04532)

    ContrAst是一个自监督框架，通过信息论原理将多模态天文数据的潜空间分解为跨模态共享与模态私有的组件，在形态分类和红移估计等下游任务中展现出优于AION-1基础模型的潜力。

    

    ContrAst是一个面向多模态天文巡天数据的自监督框架，它利用信息论原理和天文感知的数据增强，将潜空间相对于输入模态分解为共享与非共享的组件。我们在使用星系图像与光谱的多个下游任务上，展示了经过因式分解的ContrAst嵌入相对于多模态天体物理基础模型AION-1嵌入的潜在优势。在形态分类任务中，使用ContrAst的私有图像嵌入和共享光谱嵌入相比AION-1提升了k-NN准确率，而线性探测与MLP性能则相当。在红移估计任务中，使用ContrAst的共享图像嵌入提升了k-NN和MLP性能，同时线性探测性能与之持平，光谱嵌入则达到了接近饱和的AION-1基线水平。这些结果表明，塑造信息在不同模态间的组织方式……

    arXiv:2612.04532v1 Announce Type: cross  Abstract: ContrAst is a self-supervised framework for multimodal astronomical survey data that uses information-theoretic principles and astronomy-aware augmentations to factorize the latent space into shared and non-shared components with respect to the input modalities. We demonstrate the potential advantages of the factorized ContrAst embeddings compared to those from the multimodal astrophysics foundation model AION-1 on several downstream tasks using galaxy images & spectra. For morphology classification, using ContrAst private image embeddings and shared spectrum embeddings improve k-NN accuracy over AION-1, while linear probe and MLP performance is comparable. For redshift estimation, using ContrAst shared image embeddings improves k-NN and MLP performance while matching linear probe performance, and the spectrum embeddings match the near-saturated AION-1 baseline. These results suggest that shaping how information is organized across dif
    
[^206]: ShatterNet：面向多智能体强化学习的进度依赖参数共享方法

    ShatterNet: Progress-Dependent Parameter Sharing for Multi-Agent Reinforcement Learning

    [https://arxiv.org/abs/2612.04531](https://arxiv.org/abs/2612.04531)

    提出ShatterNet，一种进度依赖的参数共享策略，从完全共享开始随训练进程逐渐分裂为独立的各智能体网络，利用收敛信号和梯度冲突信号分别决定神经元分裂的时机与顺序，兼顾早期共享的样本效率与后期专门化的性能提升。

    

    参数共享（PS）因其样本效率高和稳定性好而在多智能体强化学习（MARL）中被广泛采用，但完全共享的策略无法表达最佳联合行为所需的每个智能体的专门化能力。现有的部分共享方案可以恢复一定的专门化能力，但其共享结构是预先固定的，忽视了这一权衡的时间结构特性：在学习波动大、非平稳性最严重的早期阶段，共享的收益最大；而当共享策略接近其可学习极限的后期阶段，专门化才最为重要。为了利用这一特性，我们提出了ShatterNet，一种进度依赖的参数共享策略，它从完全共享开始，逐渐分裂为独立的各智能体网络。一个收敛信号（由共享网络的变化速度推导得出）决定神经元何时可以分裂为各智能体的副本；一个基于各智能体的梯度冲突信号决定哪个神经元先分裂。

    arXiv:2612.04531v1 Announce Type: new  Abstract: Parameter sharing (PS) is widely used in multi-agent reinforcement learning (MARL) for its sample efficiency and stability, but a fully shared policy cannot express the per-agent specialization that the best joint behaviors require. Existing partial sharing schemes recover some specialization, but fix their sharing structure in advance, overlooking the temporal structure of the tradeoff: sharing pays off most early, when learning is volatile and non-stationarity most acute, while specialization matters most late, once a shared policy nears the limits of what it can learn. To capitalize upon this, we propose \shatternet, a progress-dependent PS strategy that starts fully shared and gradually shatters into independent per-agent networks. A convergence signal, derived from how quickly the shared network is still changing, decides when neurons may split into per-agent copies; a per-agent gradient-conflict signal decides which split first. Sp
    
[^207]: GASA：一个面向文本到音频生成的结构化对齐基准

    GASA: A Structured Alignment Benchmark for Text-to-Audio Generation

    [https://arxiv.org/abs/2612.04530](https://arxiv.org/abs/2612.04530)

    GASA 基准将文本到音频生成的提示词忠实度拆解为 25 个结构化字段，并用经过音频依赖性验证的大型音频-语言模型逐一评判，能够精确定位生成模型遗漏了提示词中的哪些具体内容。

    

    文本到音频生成技术的发展速度已经超过了用于评估它的方法。众所周知，模型会遗漏提示词中的部分内容，但现有的主流评估指标只是将生成的音频片段与提示词进行整体对比，无法显示究竟遗漏了哪些内容，也无法指出研究应聚焦于何处。我们提出了生成音频结构化对齐基准。GASA 将提示词忠实度视为结构化对齐问题，把场景描述的属性组织为 25 个字段，并使用一个大型音频-语言模型对每个字段逐一评判。由于此类评判模型可能会在不听音频的情况下仅凭文本先验作答，我们在真实的字幕-音频配对数据上，以高斯噪声作为对照，对评判探测问题进行了验证，并为每个字段保留准确率最依赖于音频的探测问题。人类评估者在生成的音频片段上回答相同的探测问题，其结果证实该评判模型能够检测出生成音频中 25 个字段里的 23 个，并为每个字段的评分设定了可达到的上限。使用这一经过验证的……

    arXiv:2612.04530v1 Announce Type: cross  Abstract: Text-to-audio generation has advanced faster than the methods used to evaluate it. Models are known to miss parts of a prompt, but prevailing measures judge a generated clip against its prompt as a whole and cannot show which parts are missed or where research should focus. We introduce the Generative Audio Structured Alignment (GASA) benchmark. GASA treats prompt fidelity as structured alignment, organizing the properties of a scene description into 25 fields and judging each field with a large audio-language model. Because such judges may answer from text-only priors without listening, we validate judge probes on real caption-audio pairs against a Gaussian-noise control, keeping for each field the probe whose accuracy depends most on the audio. Human raters answering the same probes on generated clips confirm that the judge detects 23 of the 25 fields in generated audio and set the ceiling each field score can attain. Using this vali
    
[^208]: 好模型的几何结构告诉我们什么

    What the Geometry of Good Models Tells Us

    [https://arxiv.org/abs/2612.04475](https://arxiv.org/abs/2612.04475)

    本文通过几何分析调和了噪声效应中的表面矛盾，证明数据噪声在线性模型、逻辑回归和广义可加模型中通过不同机制使更简单的模型成为近似最优解，并引入“Rashomon可约简性成本”来量化模型的可简化程度。

    

    在含噪表格数据上使用机器学习的从业者，通常能够找到与黑盒模型精度相同但更简单、更可解释的模型。在某些情况下，这是因为数据中的噪声诱导出了一个庞大的Rashomon集合（即一个包含大量近似最优模型的集合），而该集合中往往包含更简单的模型。然而，我们从离散假设类出发对这一效应的理解——包括Rashomon集合的大小、其预测的多样性以及隐式正则化——在连续假设空间中会导致看似矛盾的结果，因此并不能直接确定噪声是否必然诱导出更简单或更多样化的模型。我们通过几何方法调和了这些看似冲突的效应，表明噪声通过各自不同的机制使得更简单的模型变得可用，这一结论分别在线性模型、逻辑回归模型和广义可加模型中成立。我们引入了“Rashomon可约简性成本”来量化给定模型的简化程度……

    arXiv:2612.04475v1 Announce Type: new  Abstract: Practitioners using machine learning on noisy tabular data can often find simpler, more interpretable models with the same accuracy as black box models. In some cases, this is because the noise in the data induces a large Rashomon set, that is, a large set of near-optimal models, which then frequently contains simpler models. However, our understanding of this effect from discrete hypothesis classes --- the Rashomon set's size, the diversity of its predictions, and implicit regularization --- leads to seeming contradictions in continuous hypothesis spaces, and thus does not directly establish whether noise should necessarily induce simpler or more diverse models. We reconcile the seemingly conflicting effects by showing geometrically that noise makes simpler models available through separate mechanisms for linear, logistic, and generalized additive models. We introduce the Rashomon reducibility cost to quantify whether a given model simp
    
[^209]: EpICL：面向全贝叶斯推断的认知型表格基础模型

    EpICL: Epistemic Tabular Foundation Models for Full Bayesian Inference

    [https://arxiv.org/abs/2612.04473](https://arxiv.org/abs/2612.04473)

    提出了首个认知型表格基础模型 EpICL，通过扭曲的 Student-t 过程头与隐变量模型对完整后验分布进行建模，从而能够给出可信区间并将认知不确定性与偶然不确定性分离开来。

    

    表格基础模型（TFMs）目前正在重新定义表格学习的可能性，它们通过一次前向传播即可根据测试输入和训练集预测测试集标签。这些模型学习近似贝叶斯推断，但只输出条件分布 $P_{Y\mid X}$ 的后验均值，而不是关于该分布的后验。因此，它们无法为 $P_{Y\mid X}$ 的泛函（如 $\mathbb E[Y|x]$）给出可信区间，也无法将不确定性分解为认知不确定性（可通过更多数据消除）和偶然不确定性（无法通过更多数据消除）两个部分。我们提出了 EpICL（Epistemic In-Context Learning，认知型上下文学习），这是首个认知型表格基础模型，它结合了表格基础模型在表格回归方面的优势与神经过程在建模完整后验分布方面的优势。为了获得更准确的后验分布，EpICL 引入了扭曲的 Student-t 过程头，可选择性地与隐变量模型相结合，并且能够无需重新训练就迁移到新的表格基础模型上。

    arXiv:2612.04473v1 Announce Type: cross  Abstract: Tabular foundation models (TFMs) are currently redefining what is possible in tabular learning, by predicting test set labels from test inputs and the training set in one forward pass. They learn to approximate Bayesian inference, but output only the posterior mean of the conditional law $P_{Y\mid X}$, not the posterior over it. They thus give no credible interval for a functional of $P_{Y\mid X}$ such as $\mathbb E[Y|x]$, and cannot split their uncertainty into an epistemic part, which more data would remove, and an aleatoric part, which it would not. We introduce EpICL (Epistemic In-Context Learning), the first example of an epistemic TFM, which combines the advantages of TFMs for tabular regression and neural processes for modeling full posteriors. For more accurate posteriors, EpICL introduces a warped Student-t process head, which is optionally combined with a latent-variable model, and can be transferred to new TFMs without retra
    
[^210]: LOCAL：面向可扩展策略优化的局部曲率优势Logit回归

    LOCAL: Local-Curvature Advantage Logit Regression for Scalable Policy Optimization

    [https://arxiv.org/abs/2612.04462](https://arxiv.org/abs/2612.04462)

    该论文提出LOCAL方法，通过解析地消去状态相关偏移（SDO）并仅回归与策略相关的相对logit变化，使策略优化在函数逼近下保持局部Fisher几何，从而实现可扩展的策略优化。

    

    策略优化应当关注参数更新如何改变策略分布，而非其在参数空间中幅度的大小。自然策略梯度（NPG）和策略镜像下降（PMD）分别通过参数空间曲率和逐状态曲率来实现这一点，并且在表格型softmax策略下二者产生相同的Boltzmann策略更新。由于对所有logit加上一个共同常数不会改变策略，该更新只能在相差一个状态相关偏移（SDO）的意义上确定目标logit。因此，这一偏移在表格型设置中可以忽略不计，但我们证明在函数逼近情形下SDO会变得至关重要：在目标拟合时固定SDO会使曲率偏离局部Fisher几何。我们提出了LOCAL（局部曲率优势Logit回归），该方法通过解析方式将SDO消去，仅对与策略相关的相对logit变化进行回归。我们证明了所得目标函数能够保持局部Fisher几何……

    arXiv:2612.04462v1 Announce Type: new  Abstract: Policy optimization should account for how parameter updates change the policy distribution rather than their magnitude in parameter space. Natural policy gradient (NPG) and policy mirror descent (PMD) achieve this through parameter-space and state-wise curvature, respectively, and yield the same Boltzmann policy update for tabular softmax policies. This update determines the target logits only up to a state-dependent offset (SDO), since adding a common constant to all logits leaves the policy unchanged. While therefore negligible in the tabular setting, we show that the SDO becomes consequential under function approximation: fixing it during target fitting alters the curvature beyond the local Fisher geometry. We introduce LOCAL (Local-Curvature Advantage Logit Regression), which analytically profiles out the SDO and regresses only the policy-relevant relative logit changes. We show that the resulting objective preserves the local Fishe
    
[^211]: 面向自主网络防御的因果感知强化学习智能体

    Causally aware reinforcement learning agents for autonomous cyber defence

    [https://arxiv.org/abs/2612.04458](https://arxiv.org/abs/2612.04458)

    该论文通过将因果奖励模型与改进的PPO智能体相结合，在YAWNING-TITAN网络对抗环境中训练出可解释且具备因果感知能力的强化学习智能体，以实现自主网络防御。

    

    人工智能（AI）被视为应对网络基础设施日益增长的安全威胁的颠覆性解决方案。为了实现自动化防御网络环境免受此类威胁，强化学习（RL）等方法已被用于在网络对抗博弈中训练智能体。一个主要挑战是如何将上下文信息整合到RL模型中，以创建能够根据对抗态势调整自身行为的智能体。为此类模型确定的两个理想特征是：它们应当是可解释的和具有因果性的。为应对这一挑战，我们提出了一种方法，即在Meta的MBRL-Lib框架中，将因果奖励模型与改进的近端策略优化（PPO）智能体相结合。我们的RL智能体在Dstl的YAWNING-TITAN（YT）环境中，针对一系列与网络相关的场景进行了训练和评估。我们构建并实验了两种类型的r……（原文在此处截断）

    arXiv:2612.04458v1 Announce Type: cross  Abstract: Artificial Intelligence (AI) is seen as a disruptive solution to the ever increasing security threats on network infrastructures. To automate the process of defending networked environments from such threats, approaches such as Reinforcement Learning (RL) have been used to train agents in cyber adversarial games. One primary challenge is how contextual information could be integrated into RL models to create agents which adapt their behaviour to adversarial posture. Two desirable characteristics identified for such models are that they should be interpretable and causal. To address this challenge, we propose an approach through the integration of a causal rewards model with a modified Proximal Policy Optimisation (PPO) agent in Meta's MBRL-Lib framework. Our RL agents are trained and evaluated against a range of cyber-relevant scenarios in the Dstl YAWNING-TITAN (YT) environment. We have constructed and experimented with two types of r
    
[^212]: 噪声便宜，截断不便宜：非劣效规则下Transformer-梯度提升急诊分诊模型的免再训练压缩与边缘部署

    Noise Is Cheap, Truncation Is Not: Retraining-Free Compression and Edge Deployment of a Transformer-to-Gradient-Boosting Emergency Triage Model under a Non-Inferiority Rule

    [https://arxiv.org/abs/2612.04455](https://arxiv.org/abs/2612.04455)

    该论文以FlauBERT加XGBoost的法语急诊分诊模型为对象，系统评估十种免再训练压缩配置，并用预先设定的非劣效规则筛选出六种能在保持决策质量的同时实现边缘设备部署的方案。

    

    临床NLP模型通常仅在决策质量上进行验证；这种质量背后的运行时成本（延迟、内存、能耗）却很少被测量，而它恰恰决定了经过验证的模型能否在医院实际拥有的普通硬件上运行。我们在一个法语急诊分诊模型上研究这一空白：该模型将微调后的FlauBERT编码器的[CLS]嵌入与十个结构化变量拼接后送入XGBoost头部。我们评估了十种免再训练的压缩配置（线程调优、序列长度缩减、动态INT8量化、填充分桶、模拟INT4、结构化剪枝、表示蒸馏），并用预先设定的非劣效规则对每种配置进行裁定：二次加权Kappa、宏F1和平均绝对误差三项指标的退化，其配对自助法单侧95%置信上界必须联合低于0.05的边际。最终六种配置通过，四种未通过……（摘要原文在此处截断）

    arXiv:2612.04455v1 Announce Type: cross  Abstract: Clinical NLP models are typically validated on decision quality alone; the runtime cost of that quality (latency, memory, energy) is rarely measured, yet it determines whether a validated model can run on the modest hardware that hospitals actually own. We study this gap on a French-language emergency triage model that feeds the [CLS] embedding of a fine-tuned FlauBERT encoder, concatenated with ten structured variables, into an XGBoost head. We evaluate ten retraining-free compression configurations (thread tuning, sequence-length reduction, dynamic INT8 quantisation, padding bucketing, simulated INT4, structured pruning, representation distillation) and adjudicate each with a pre-specified non-inferiority rule: a paired-bootstrap one-sided 95% upper bound on the degradation of quadratic-weighted kappa, macro-F1 and mean absolute error must fall below a 0.05 margin for all three metrics jointly. Six configurations pass and four fail, 
    
[^213]: 让Reluplex更实用：Leaky ReLU

    Reluplex made more practical: Leaky ReLU

    [https://arxiv.org/abs/2612.04451](https://arxiv.org/abs/2612.04451)

    本文在Reluplex算法基础上提出Leaky-Reluplex算法，实现了对基于Leaky ReLU激活函数的深度神经网络的形式化验证，解决了ReLU激活函数带来的神经元死亡问题。

    

    近年来，深度神经网络（DNN）发展迅速，已被广泛应用于各个领域。然而，尽管DNN展现出强大的能力，其安全问题也逐渐暴露出来。因此，需要对神经网络输出提供形式化保证。在Reluplex算法出现之前，DNN的验证一直是一个难题。Reluplex算法专门用于验证采用ReLU激活函数的DNN，这是一个优秀且有效的算法，但它无法验证更多类型的激活函数。ReLU激活函数会带来“神经元死亡”问题，而Leaky ReLU激活函数可以解决这一问题，因此有必要对基于Leaky ReLU激活函数的DNN进行验证。为此，我们在Reluplex算法的基础上提出了Leaky-Reluplex算法，该算法能够验证基于Leaky ReLU激活函数的DNN。

    arXiv:2612.04451v1 Announce Type: cross  Abstract: In recent years, Deep Neural Networks (DNNs) have been experiencing rapid development and have been widely used in various fields. However, while DNNs have shown strong capabilities, their security problems have gradually been exposed. Therefore, the formal guarantee of neural network output is needed. Prior to the appearance of the Reluplex algorithm, the verification of DNNs was always a difficult problem. Reluplex algorithm is specially used to verify DNNs with ReLU activation function. This is an excellent and effective algorithm, but it cannot verify more activation functions. ReLU activation function will bring about "Dead Neuron" problem, and Leaky ReLU activation function can solve this problem, so it is necessary to verify DNNs based on Leaky ReLU activation function. Therefore, we propose the Leaky-Reluplex algorithm, which is based on the Reluplex algorithm. Leaky-Reluplex algorithm can verify DNNs based on Leaky ReLU activa
    
[^214]: 一种用于基于叙述文本的数据包络分析的贝叶斯学习排序流水线

    A Bayesian Learning-to-Rank Pipeline for Narrative-Based Data Envelopment Analysis

    [https://arxiv.org/abs/2612.04450](https://arxiv.org/abs/2612.04450)

    本文提出了一个贝叶斯学习排序框架，将非结构化叙述文本转化为具有不确定性感知的量化绩效指标，并通过Wasserstein分布鲁棒的数据包络分析将其整合到效率评估中。

    

    问题定义：非结构化叙述文本中包含关于运营过程的有价值信息，但其定性且异质的特性限制了它们在绩效评估模型中的应用。方法论：我们开发了一个通用框架，用于将非结构化文本转化为具有不确定性感知的绩效指标，并将其整合到效率分析中。该框架首先使用预训练的嵌入模型对每条叙述文本进行编码，然后通过一种合成的决策建模方法生成成对比较及其对应的置信度分数。这些输出被用于学习排序框架中，以训练一个贝叶斯评分模型，该模型在考虑来自含噪标注和有限训练数据的不确定性的同时，能够产生跨多个绩效维度的定量评分。由于这些由人工智能生成的指标值具有不确定性，我们进一步开发了一种Wasserstein分布鲁棒的数据包络分析方法。

    arXiv:2612.04450v1 Announce Type: cross  Abstract: Problem Definition: Unstructured narratives contain valuable information about operational processes, but their qualitative and heterogeneous nature limits their use in performance evaluation models. Methodology: We develop a general framework for converting unstructured text into uncertainty-aware performance indi- cators and integrating them into efficiency analyses. The framework first encodes each narrative using a pretrained embedding model. Pairwise comparisons and associated confidence scores are then generated using a synthetic decision-modeling approach. These outputs are used within a learning-to-rank framework to train a Bayesian scoring model, which produces quantitative scores across multiple performance dimensions while accounting for uncertainty from noisy annotations and limited training data. Because these AI-generated indicator values are uncertain, we develop a Wasserstein distributionally robust data envelopment ana
    
[^215]: 面向工业推荐的高效业务可控自回归重排

    Efficient Business-Controllable Autoregressive Re-ranking for Industrial Recommendation

    [https://arxiv.org/abs/2612.04447](https://arxiv.org/abs/2612.04447)

    该论文提出一种业务可控、掩码驱动的判别式自回归重排框架，通过动态注意力与可行性掩码编码依赖关系、统一静态服务图与跨轮缓存优化推理效率、以及非对角Transformer缓解自环主导问题，在保留显式评分以支持业务控制的同时解决了工业推荐生成式重排的延迟瓶颈。

    

    生成式重排将每个决策条件化于先前已选物品之上，从而实现具备上下文感知能力的列表建模。然而工业部署面临两大障碍：一是业务控制需要显式的候选级评分，二是每一轮需要对数百个候选物品进行打分，使投影和注意力计算成为延迟瓶颈。本文提出了一种业务可控的、掩码驱动的判别式自回归重排框架。该框架保留了显式评分，并将业务系数和在线控制表示为模型输入。动态注意力与可行性掩码编码了自回归依赖关系以及业务兼容的候选选择。多轮预测、规则执行与选择在统一的静态服务图中运行，从而实现图级别的优化。跨轮缓存机制可复用轮次不变的投影计算。对于更深的网络层，非对角Transformer（Off-Diagonal Transformer, ODT）通过移除候选侧的键值投影来缓解自环主导问题。

    arXiv:2612.04447v1 Announce Type: cross  Abstract: Generative re-ranking conditions each decision on previously selected items, enabling context-aware list modeling. Industrial deployment faces two barriers: business controls require explicit candidate-level scores, and scoring hundreds of candidates at every round makes projection and attention a latency bottleneck.   We propose a business-controllable, mask-driven discriminative auto-regressive (AR) re-ranking framework. It preserves explicit scores and represents business coefficients and online controls as model inputs. Dynamic attention and feasibility masks encode AR dependencies and business-compatible candidate selection. Multi-round prediction, rule execution, and selection run in a unified static serving graph, enabling graph-level optimization. Cross-round caching reuses round-invariant projections. For deeper layers, the Off-Diagonal Transformer (ODT) mitigates Self-Loop Dominance by removing candidate-side key-value projec
    
[^216]: 理解超连接对自注意力动力学的影响：一种分岔分析

    Understanding the Effects of Hyper-Connections on Self-Attention Dynamics: A Bifurcation Analysis

    [https://arxiv.org/abs/2612.04435](https://arxiv.org/abs/2612.04435)

    本文通过推导带超连接的自注意力的连续深度ODE极限并运用分岔理论，严格揭示了超连接的可学习参数如何通过控制零不动点的双曲性决定词元表示的坍缩、发散或收敛，并给出单流情形下的闭式临界阈值。

    

    理解深度序列模型的一个核心挑战是刻画词元表示如何跨层演化：它们是坍缩、发散，还是收敛到非平凡的结构。我们针对带有超连接的Transformer研究这一问题，其可学习的跨层耦合使得表示坍缩的稳定性在解析上可处理。与标准残差连接不同，超连接引入了能够直接控制零不动点双曲性的额外参数，而双曲性使得雅可比矩阵可以决定局部稳定性，从而能够对模型底层的动力系统进行严格而精确的分岔分析。特别地，我们推导了带超连接的自注意力的连续深度ODE极限，并运用分岔理论刻画其词元动力学。对于单流情形，我们得到了闭式形式的临界阈值，并给出了条件……

    arXiv:2612.04435v1 Announce Type: cross  Abstract: A central challenge in understanding deep sequence models is characterizing how token representations evolve across layers: whether they collapse, diverge, or converge to nontrivial structures. We study this question for Transformers with hyper-connections, whose learnable cross-layer coupling makes the stability of representation collapse analytically tractable. In contrast to standard residual connections, hyper-connections introduce additional parameters that directly control the hyperbolicity of the zero fixed point, where hyperbolicity allows the Jacobian to determine local stability, thereby enabling a rigorous and precise bifurcation analysis of the dynamical system underlying the model. In particular, we derive a continuous-depth ODE limit of self-attention with hyper-connections and use bifurcation theory to characterize its token dynamics. For the 1-stream case, we obtain a closed-form critical threshold and give conditions u
    
[^217]: 不比巡天更容易的合成训练集：面向机器学习的难度校准TESS光变曲线

    Synthetic Training Sets No Easier Than the Survey: Difficulty-Calibrated TESS Light Curves for Machine Learning

    [https://arxiv.org/abs/2612.04431](https://arxiv.org/abs/2612.04431)

    该论文提出了一种难度校准的TESS光变曲线合成方法，确保合成训练数据不比真实巡天数据更容易，从而防止机器学习模型学到捷径并高估其在真实数据上的准确率。

    

    变星的机器学习周期与分类估计器是在早期周期搜索产生的目录标签上进行训练和评估的，因此它们会学习到这些搜索中的错误，而评估过程无法揭示这些错误。合成光变曲线虽然具有精确的周期，但如果合成数据比巡天数据更容易，基于其训练的模型可能会学到捷径，其测得的准确率可能夸大其在真实数据上的表现。因此，我们要求每个合成类别不比巡天中相同类别更容易。我们从68,818条两分钟采样率的周期性TESS光变曲线中，测量了每个类别的折叠质量、残差散度、噪声-振幅比和周期可恢复性。其中63,458个符合先验条件的天体定义了折叠质量和残差散度的目标；噪声-振幅比通过供体窗口进行匹配，周期可恢复性设定了上限。我们的生成器生成的光变曲线形状拟合于真实恒星……

    arXiv:2612.04431v1 Announce Type: cross  Abstract: Machine-learned period and class estimators for variable stars are trained and evaluated on catalogue labels produced by earlier period searches, so they learn the errors of those searches and the evaluation cannot reveal them. Synthetic light curves have exact periods, but a model trained on synthetic data that is easier than the survey can learn shortcuts, and its measured accuracy can overstate its accuracy on real data. We therefore require each synthetic class to be no easier than the same class in the survey. We measure fold quality, residual scatter, noise-to-amplitude and period recoverability for each class from a cohort of 68,818 periodic TESS light curves at two-minute cadence. The 63,458 prior-eligible objects define the fold-quality and residual-scatter targets; noise-to-amplitude is matched through the donor window, and period recoverability sets the upper limit. Our generator places light-curve shapes fitted to real star
    
[^218]: LensAudit：审计科学AI智能体“自信却错误”的答案

    LensAudit: Auditing Scientific AI Agents for Confidently Wrong Answers

    [https://arxiv.org/abs/2612.04426](https://arxiv.org/abs/2612.04426)

    LensAudit是一个基于强引力透镜建模中参数简并案例构建的审计基准，用于揭示科学AI智能体在拟合完美、误差棒紧凑却给出错误物理量时的“自信错误”。

    

    AI智能体已开始端到端地执行科学分析，而它们大多根据输出是否拟合数据来评估。在存在参数简并的反问题中，这是不够的：拟合可以完美，而所关注的物理量却是不确定的。我们提出了LensAudit，一个基于强引力透镜建模中此类案例构建的审计基准。质量片变换（MST）在重新缩放收敛度、径向密度斜率和时间延迟的同时保持图像不变，而不完整的质量模型可以把未建模的扰动天体吸收到其其他参数之中。于是，一个以很小的误差棒和良好的约化卡方报告这些量的求解器就是“自信却错误”的。LensAudit包含400个具有精确已知真值的模拟透镜系统，分为四个层级（干净对照组、低信噪比、MST陷阱、模型失配）和两种仪器设置，以及一个重新渲染每个提交结果的评分器……

    arXiv:2612.04426v1 Announce Type: cross  Abstract: AI agents are beginning to carry out scientific analyses end to end, and they are mostly evaluated by whether their output fits the data. In an inverse problem with degenerate parameters this is not enough: a fit can be perfect while the quantity of interest is undetermined. We present LensAudit, an audit benchmark built on such cases in strong gravitational lens modelling. The mass-sheet transformation (MST) leaves the image unchanged while rescaling the convergence, the radial density slope and the time delays, and an incomplete mass model can absorb an unmodelled perturber into its other parameters. A solver that reports these quantities with tight error bars and a good reduced chi-squared is then confidently wrong. LensAudit contains 400 simulated lens systems with exactly known truth, in four tiers (clean control, low signal-to-noise, MST trap, model mismatch) and two instrument settings, and a scorer that re-renders every submiss
    
[^219]: InSync：通过强化学习在智能体机器人中对齐系统1与系统2

    InSync: Aligning System 1 and System 2 in Agentic Robotics via Reinforcement Learning

    [https://arxiv.org/abs/2612.04415](https://arxiv.org/abs/2612.04415)

    InSync是首个通过世界状态验证器提供回合级反馈的强化学习框架，在智能体机器人中显式对齐系统2规划与系统1执行，且推理时无需特权世界状态信息。

    

    将系统2（System 2）的视觉语言模型（VLM）规划器与系统1（System 1）的低层策略相结合是智能体机器人领域的一种强大方法。然而，现有的VLM规划器往往无法跟踪系统1动作执行的结果，导致其发出的指令与当前世界状态相冲突。为了解决这一问题，我们提出了InSync，这是首个通过回合级反馈显式地对齐系统2规划与系统1执行的智能体机器人强化学习（RL）框架。InSync对GRPO进行了扩展，引入了一个世界状态验证器，在两个阶段提供奖励：在执行之前，验证器检查所提出的指令是否考虑了预期的状态变化；在执行之后，验证器检查后续规划是否适应了实际的执行结果。该验证器仅在训练期间使用，因此规划器在推理时不需要任何特权的世界状态信息。我们的框架支持多种类型的低层策略，包括符号技能……

    arXiv:2612.04415v1 Announce Type: cross  Abstract: Combining System 2 VLM planners with System 1 low-level policies is a powerful approach to agentic robotics. However, existing VLM planners often fail to track the outcomes of System 1 action execution, leading to commands that conflict with the current world state. To address this issue, we introduce InSync, the first reinforcement learning (RL) framework for agentic robotics to explicitly align System 2 planning with System 1 execution through turn-level feedback. InSync extends GRPO with a world-state verifier that provides rewards at two stages. Before execution, the verifier checks whether proposed commands account for expected state changes; after execution, it checks whether subsequent plans adapt to actual execution outcomes. The verifier is used only during training, so the planner requires no privileged world-state information at inference. Our framework supports a wide range of low-level policies, including symbolic skill ex
    
[^220]: 跨领域平台模拟（CROPS）：跨平台的人类群体整体模拟

    CROss Domain Platform Simulation (CROPS): Holistic Simulation of Human Populations Across Platforms

    [https://arxiv.org/abs/2612.04410](https://arxiv.org/abs/2612.04410)

    该论文提出了CROPS跨平台模拟数据集，涵盖29个专业群体在LinkedIn、Reddit、X和Quora四个平台上的446万条帖子，用于研究群体行为的跨平台差异与行为迁移，基准测试显示最强的LLM方法生成的帖子比源帖子更接近目标平台真实帖子达70%。

    

    为了更全面地对群体进行建模，我们提出了CROPS，这是一个跨平台模拟数据集，它连接了29个专业群体在四个平台（LinkedIn、Reddit、X和Quora）上所说的内容及其表达方式。CROPS包含446万条帖子，涵盖约4500个话题。利用CROPS，我们通过不同的行为视角和平台动态，考察了同一群体在不同平台上的行为差异。我们进一步探索了跨平台建模的一个优势：可以学习行为如何在平台之间迁移，也就是说，给定一个群体在源平台上的行为，模拟器可以生成其在未观察过的目标平台上的行为。利用CROPS，我们在这一跨平台任务上对一系列大语言模型（LLM）方法进行了基准测试，结果表明最强的生成方法所生成的帖子比原始源帖子更接近目标平台的真实帖子，接近程度提高了70%。

    arXiv:2612.04410v1 Announce Type: cross  Abstract: To model populations more holistically, we introduce CROPS, a cross-platform simulation dataset that links what 29 professional groups say, and how they say it, across four platforms: LinkedIn, Reddit, X, and Quora. CROPS contains 4.46M posts covering ~4,500 topics. Using CROPS, we examine how the same group's behavior differs across platforms through different behavioral lenses and platform dynamics. We further explore a benefit of cross-platform modeling: the opportunity to learn how behaviors transfer across platforms, so that, given a group's behavior on a source platform, a simulator can generate its behavior on an unobserved target platform. Using CROPS, we benchmark a series of LLM methods on this cross-platform task, showing that the strongest method generates posts 70% closer to the target platform's posts than the original source posts are.
    
[^221]: 代理框架还是微调？面向Qiskit到CUDA-Q移植的执行验证智能体

    Harness or Fine-Tuning? Execution-Verified Agents for Qiskit-to-CUDA-Q Porting

    [https://arxiv.org/abs/2612.04403](https://arxiv.org/abs/2612.04403)

    该研究证明带执行验证的智能体框架循环可作为微调的替代方案用于Qiskit到CUDA-Q代码移植——一个3B激活参数的混合专家模型借助完整智能体框架在640个任务上达到93.8%的成功率（单次尝试仅为0%），其中API知识与循环内验证是决定性因素。

    

    此前一项研究发现，针对Qiskit到CUDA-Q的翻译任务对小型开源模型进行微调，其效果仅与4-shot提示相当，且没有任何模型能够成功翻译27个真实的QED-C内核中的任何一个。我们探究智能体框架——即模型运行代码并检查其结果的循环机制——是否可作为微调的替代方案，其中哪些部分起关键作用，每种方案的成本是多少，以及何时应将两者结合使用。在相同的基于执行的验证器（仅当内核与Qiskit参考态匹配时才判定正确）下，一个3B激活参数的专家混合模型（Nemotron Cascade 2 30B-A3B）在完整的智能体框架下，在60个任务上达到97% [89-99]，在全部640个任务上达到93.8%，而单次尝试的成功率为0%。研究表明，API知识和循环内验证是关键所在；即使是一个较弱的仅运行验证器也能保留大部分收益。而未经工具使用后训练的模型无法从该循环中获益（稠密4B/7B模型；Llama 4 Scout，17B激活参数）。一个微调过的7B代码模型能够以五分之一的计算量在该样本上与智能体框架的表现持平，但……

    arXiv:2612.04403v1 Announce Type: new  Abstract: A previous study found that fine-tuning a small open model for Qiskit-to-CUDA-Q translation ties a 4-shot prompt and that no model translated any of 27 real QED-C kernels. We ask whether an agent harness -- a loop in which the model runs code and checks its result -- is an alternative to fine-tuning, which parts matter, what each option costs, and when to use both. With the same execution-based verifier (correct only if the kernel matches the Qiskit reference state), a 3B-active mixture-of-experts model (Nemotron Cascade 2 30B-A3B) reaches 97% [89-99] on 60 tasks and 93.8% on all 640 with the full harness, against 0% in a single attempt. API knowledge and verification in the loop are what matter; a weak run-only verifier keeps most of the gain. Models without tool-use post-training do not gain from the loop (dense 4B/7B; Llama 4 Scout, 17B active). A fine-tuned 7B code model matches the harness on the sample at a fifth of the compute, bu
    
[^222]: MORS：用于损失感知大语言模型压缩的度量正交稀疏分解

    MORS: Metric-ORthogonal Sparse Factorization for Loss-Aware LLM Compression

    [https://arxiv.org/abs/2612.04379](https://arxiv.org/abs/2612.04379)

    提出MORS框架，将二阶Fisher曲率信息融入稀疏字典学习，实现损失感知的大语言模型压缩，在多种模型和压缩比下均优于SVD基线方法。

    

    稀疏字典学习相比基于SVD的压缩方法具有优势，因为它提供了更灵活的权重表示，但损失感知的公式化方法至今仍主要局限于低秩方法。我们提出了MORS，这是一个损失感知的稀疏字典学习框架，它将来自Kronecker分解的经验Fisher近似的二阶信息同时融入到分解目标和压缩分配中。MORS直接在原始权重域中优化分解，同时约束字典在激活侧曲率度量下保持正交。该通用公式支持完整的输出侧曲率，而对角替代形式解耦了稀疏支撑的选择，并支持高效的闭式更新。在多种模型家族和压缩比下，MORS始终优于强大的基于SVD的基线方法，确立了损失感知稀疏字典压缩的优越性。

    arXiv:2612.04379v1 Announce Type: cross  Abstract: Sparse dictionary learning has shown advantages over SVD-based compression by providing a more flexible weight representation, yet loss-aware formulations have remained largely confined to low-rank methods. We introduce $\mathbf{MORS}$, a loss-aware sparse dictionary learning framework that incorporates second-order information from a Kronecker-factored empirical Fisher approximation into both the factorization objective and compression allocation. MORS optimizes the factorization directly in the original weight domain while constraining the dictionary to be orthogonal under the activation-side curvature metric. The general formulation supports full output-side curvature, while a diagonal surrogate decouples sparse support selection and admits efficient closed-form updates. Across diverse model families and compression ratios, MORS consistently outperforms strong SVD-based baselines, establishing loss-aware sparse dictionary compressio
    
[^223]: 面向连续时间动态图的时序感知高效子图链接预测

    Recency-Aware and Efficient Subgraph-Based Link Prediction on Continuous-Time Dynamic Graphs

    [https://arxiv.org/abs/2612.04371](https://arxiv.org/abs/2612.04371)

    ReSEAL通过用稠密张量运算替代DRNL标注使训练时间减少21-25%，并引入基于最近交互时间距离的指数衰减机制为节点表示注入时序感知能力，从而在连续时间动态图上实现了高效且时序感知的子图链接预测。

    

    ReSEAL是TGN-SEAL的模块化扩展，旨在解决其在子图表示中计算效率低下以及缺乏时间感知能力的问题。TGN-SEAL将时序图网络（TGN）的节点记忆机制与SEAL基于子图的链接预测相结合，在稀疏通信网络上表现良好。我们使用基于Transformer的TGN-SEAL变体对ReSEAL中可独立配置的各组件进行了评估。我们首先对训练流程进行了性能分析，发现子图提取和标注过程占用了训练时间的87-89%，其中双半径节点标注（DRNL）方法单独就占了约40%。用稠密张量运算替代DRNL可以在完全保留标签的同时，将每个epoch的训练时间减少21-25%。为了融入时间信息，我们引入了一种指数衰减机制，根据节点在子图中最近一次交互的时间久远程度来缩放其节点表示。我们基于Hawkes过程（摘要原文在此处截断）推导衰减率。

    arXiv:2612.04371v1 Announce Type: cross  Abstract: ReSEAL is a modular extension of TGN-SEAL that addresses its computational inefficiency and lack of temporal awareness in subgraph representations. TGN-SEAL combines the node memory of Temporal Graph Networks (TGNs) with SEAL's subgraph-based link prediction and performs well on sparse communication networks. We evaluate ReSEAL's independently configurable components using a Transformer-based variant of TGN-SEAL. We first profile the training pipeline and find that subgraph extraction and labeling account for 87-89% of training time, with Double-Radius Node Labeling (DRNL) alone accounting for approximately 40%. Replacing DRNL with dense tensor operations preserves labels exactly and reduces epoch time by 21-25%. To incorporate temporal information, we introduce an exponential decay mechanism that scales node representations according to the age of their most recent interaction within the subgraph. We derive the decay rate from a Hawke
    
[^224]: 利用来自异构公开研究的原生空间数据扩展fMRI基础模型

    Scaling fMRI Foundation Models with Native-Space Data from Heterogeneous Public Studies

    [https://arxiv.org/abs/2612.04367](https://arxiv.org/abs/2612.04367)

    该研究提出一种保留大脑原生形状的极简fMRI预处理流程（单CPU核心16分钟内处理一人数据），并首次在OpenNeuro约3万名参与者、2.2万余小时的数据上训练fMRI基础模型，发现原生空间预训练与模板空间预训练表现大致相当。

    

    为基础模型训练准备fMRI数据通常涉及计算代价高昂的数据清洗和对齐步骤，包括将大脑非线性形变到共享的解剖模板。我们测试了一种极简方法：保留大脑的原生形状，大幅简化预处理流程，并将更多负担转移给基础模型本身。该流程在单个CPU核心上仅需不到16分钟即可处理完中位数参与者的数据，使我们能够在OpenNeuro的大部分合格数据上训练首个fMRI基础模型：涵盖837项研究、约30,000名参与者的22,373小时记录数据。我们在Brainmarks基准测试套件的七个分类任务上评估了所得到的模型。我们原本假设在相同数据规模下，原生空间预训练会落后于模板空间预训练，而扩展到更多数据将缩小这一差距。令人惊讶的是，两者的表现大致相当，并且在固定训练预算下（摘要在此处截断）……

    arXiv:2612.04367v1 Announce Type: new  Abstract: Preparing fMRI for foundation model training usually involves computationally expensive data cleaning and alignment steps, including nonlinear deformation of brains to a shared anatomical template. We test a minimalist approach that preserves brains' native shape and greatly simplifies the preprocessing pipeline, placing more burden on the foundation model. Our pipeline prepares the median participant's data in less than 16 minutes on one CPU core, enabling us to train the first fMRI foundation model on most of OpenNeuro's eligible data: 22,373 recording hours from 837 studies and approximately 30,000 participants. We evaluate the resulting model on seven classification tasks from the Brainmarks benchmark suite. We hypothesized that native-space pretraining would trail template-space pretraining at matched data scale and that scaling to more data would close the gap. Surprisingly, the two perform roughly on par, and at a fixed training b
    
[^225]: 基于锚定张量表示的神经网络非参数函数回归

    Neural Network-Based Nonparametric Functional Regression under Anchored Tensor Representation

    [https://arxiv.org/abs/2612.04210](https://arxiv.org/abs/2612.04210)

    该论文基于锚定张量表示为神经网络非参数函数回归建立了新颖的误差分析框架，证明了对于次高斯函数型输入，所构建的ReLU网络的超额风险随样本量多项式下降，且其上下界在样本量的对数因子范围内匹配，达到了极小极大最优。

    

    我们基于锚定张量表示，为基于神经网络的非参数函数回归开发了一种新颖的误差分析框架。锚定张量表示通过基函数得分之间的交互作用来表达回归泛函，并允许任意高阶的交互作用。涉及尾部得分的交互作用集体强度的衰减控制着截断误差，而限制每个乘积中快速变化因子的数量则控制着逼近所保留项的代价。在这些条件下，我们构建了具有有界系数的ReLU网络，该网络能够为那些逼近误差对输出影响更大的因子分配更多的分辨率。对于无界的次高斯函数型输入，超额风险随样本量呈多项式速度下降。超额风险的上界与下界在仅相差样本量的对数因子范围内相匹配。一种数据驱动的复杂度惩罚最小二乘方法（摘要在此处截断）

    arXiv:2612.04210v1 Announce Type: cross  Abstract: We develop a novel error analysis framework for neural network-based nonparametric functional regression based on an anchored tensor representation. The anchored tensor representation expresses the regression functional through interactions among basis scores and allows interactions of arbitrarily high order. Decay in the collective strength of interactions involving tail scores controls truncation error. Limiting the number of rapidly varying factors within each product controls the cost of approximating the retained terms. Under these conditions, we construct ReLU networks with bounded coefficients that allocate more resolution to factors whose approximation errors have greater effects on the output. The excess risk decreases polynomially with sample size for unbounded sub-Gaussian functional inputs. The excess risk upper and lower bounds match up to logarithmic factors in the sample size. A data-driven complexity-penalized least-squ
    
[^226]: Starling：基于每周模式与实时读数的场馆人群实时预测

    Starling: Real-Time Venue Crowd Forecasting from Weekly Patterns and Live Readings

    [https://arxiv.org/abs/2612.04070](https://arxiv.org/abs/2612.04070)

    作者开发了 Starling 模型，将场馆常规每周模式与商业提供商的实时读数相结合来预测场馆实时人流，在基准上达到 96.2% 的准确率（远超此前规则的 86.9%），但审计指出该基准标签可能源自提供商自身的每周预测而非真实观测人群。

    

    AI 模型能否判断一个场馆现在有多繁忙？地图显示的热门时段只是场馆每小时的常规水平，无法反映今晚的实际人流。作者构建了 Starling——Flock 应用的模型——它从每个场馆的常规每周模式出发，并用近期读数加以修正：这些读数来自商业数据提供商，是 0 到 100 的估计值，而非实际人数统计。11 月，Starling 2.8.0 在提供商数据基准上达到了 96.2% 的准确率：在超过 712,165 个场馆-小时中，与提供商读数的偏差在 10 点以内；而应用此前的规则（可用时使用一小时前的读数，否则使用调整后的每周模式）准确率仅为 86.9%。但审计发现有力证据（未获提供商证实）表明这些读数可能是由提供商自身的每周预测生成的，因此 96.2% 是针对这些标签的准确率，而非针对实际观测人群的准确率。更早的真实读数则展示了实时数据所带来的额外增益。该模型在来自 1,754 个场馆的 119,939 条读数上进行了重放验证（9 月 9 日至 10 月 8 日；曲线存储于 10 月 8 日）。

    arXiv:2612.04070v1 Announce Type: new  Abstract: Can an AI model tell how busy a venue is right now? Maps show popular times, a venue's usual level for each hour, which misses tonight's crowd. I built Starling, the Flock app's model, to start from each venue's usual week and correct it with recent readings: estimates from a commercial provider on a 0 to 100 scale, not headcounts. In November, Starling 2.8.0 reached 96.2% accuracy on the provider-data benchmark: within 10 points of the provider's reading, over 712,165 venue-hours, against 86.9% for the app's earlier rule (an hour-old reading when available, else the adjusted weekly pattern). An audit found strong evidence, unconfirmed by the provider, that those readings were generated from its own weekly forecast, so the 96.2% is accuracy against those labels, not against observed crowds. Earlier real readings show what live data adds. Replayed on 119,939 readings from 1,754 venues (9 September to 8 October; curves stored on 8 October)
    
[^227]: 二次神经网络中的神经缩放定律

    Neural Scaling Laws in Quadratic Neural Networks

    [https://arxiv.org/abs/2612.03672](https://arxiv.org/abs/2612.03672)

    该论文提出二次随机特征模型并引入随机矩阵图示框架，证明了特征学习只改变神经缩放定律的前置系数而不改变其指数，其利弊取决于 T/N 比率、数据谱衰减和元特征的选择，并可能破坏参数与数据的可互换性。

    

    可求解的随机特征模型能够重现测试损失随模型规模 $N$ 和数据集规模 $T$ 变化的幂律缩放关系，但它们在参数上是线性的，因此其特征在训练过程中无法改变。我们研究了带有特征学习的最简单扩展：二次随机特征模型，其中一个随机元特征引入了关于参数的二次项，使有效特征能够适应数据。为了计算其测试损失，我们引入了一个针对随机矩阵平均的图示化框架，作为 Maloney、Roberts 和 Sully 方法的补充，并以封闭形式推导出了特征学习的领先修正项。对于干净标签，特征学习只会改变缩放定律的前置系数，而不会改变其指数；它是有益还是有害取决于 $T/N$ 比率、数据的谱衰减以及元特征的选择，并且它可能使参数和数据不再可以互换。数值实验证实了这些预测。

    arXiv:2612.03672v1 Announce Type: new  Abstract: Solvable random-feature models reproduce the power-law scaling of the test loss with model size $N$ and dataset size $T$, but they are linear in their parameters, so their features cannot change during training. We study the simplest extension that learns features: a quadratic random-feature model, in which a random meta-feature adds a term quadratic in the parameters and lets the effective features adapt to the data. To compute its test loss we introduce a diagrammatic framework for random-matrix averages, complementary to that of Maloney, Roberts and Sully, and derive the leading feature-learning correction in closed form. For clean labels, feature learning changes the prefactor of the scaling law but not its exponents; whether it helps or hurts depends on the ratio $T/N$, the spectral decay of the data and the choice of meta-feature, and it can make parameters and data no longer interchangeable. Numerical experiments confirm these pre
    
[^228]: 在较小GPU上微调大模型：逐层流式传输模型（Layer-Streamed QLoRA）能否媲美标准QLoRA？

    Fine-Tuning Large Models on Smaller GPUs: Does Streaming the Model One Layer at a Time (Layer-Streamed QLoRA) Match Standard QLoRA?

    [https://arxiv.org/abs/2612.03585](https://arxiv.org/abs/2612.03585)

    本文提出Layer-Streamed QLoRA方法，通过在CPU和GPU之间逐层流式传输模型来显著降低微调大型量化语言模型所需的峰值GPU内存，并与标准QLoRA进行了系统性比较。

    

    微调可以将预训练大语言模型（LLM）适配到特定任务和领域，但全参数微调需要大量的GPU内存和计算资源。低秩适应（LoRA）通过冻结预训练权重并学习轻量级低秩矩阵来解决这一局限。QLoRA进一步降低了内存需求，它将冻结的模型权重量化为4位精度，同时保留可训练的LoRA适配器。然而，微调大型量化模型仍然受限于GPU内存容量。Layer-Streamed QLoRA通过一次仅在GPU内存中保留模型的一部分层，并在前向和反向传播过程中按需在CPU和GPU之间传输层，来应对这一挑战。这种方法降低了峰值GPU内存占用，代价是额外的数据传输开销。我们在来自Phi-3、Qwen3和Qwen3系列的十二种配置上，对标准QLoRA和层流式QLoRA进行了比较。

    arXiv:2612.03585v1 Announce Type: cross  Abstract: Fine-tuning adapts pretrained large language models (LLMs) to specific tasks and domains, but full-parameter fine-tuning requires substantial GPU memory and computational resources. Low-Rank Adaptation (LoRA) addresses this limitation by freezing pretrained weights and learning lightweight low-rank matrices. QLoRA further reduces memory requirements by quantizing the frozen model weights to 4-bit precision while maintaining trainable LoRA adapters. However, fine-tuning large quantized models are still constrained by GPU memory capacity. Layer-Streamed QLoRA addresses this challenge by keeping only a subset of model layers in GPU memory at a time and transferring layers between CPU and GPU as they are needed during the forward and backward passes. This reduces peak GPU memory use, at the cost of additional data-transfer overhead. We compare standard QLoRA and layer-streamed QLoRA on twelve configurations from the Phi-3, Qwen3, and Qwen3
    
[^229]: Grokking（顿悟）是普通训练中的一种高重叠、高容量状态

    Grokking Is a High-Overlap, High-Capacity Regime of Ordinary Training

    [https://arxiv.org/abs/2612.03180](https://arxiv.org/abs/2612.03180)

    该论文通过27组严格控制变量的实验与精确状态重放证明，Grokking（顿悟）并非一种独特的训练现象，而是普通训练在“关系高度重叠且模型容量充足”这一状态下的自然结果。

    

    在原始的模运算设定中，Grokking是指神经网络在已对训练集完成插值拟合且已拟合的训练行为得以保留之后，延迟习得留出目标的现象。这一轨迹需要满足两个条件：密集的关系重叠使普通的共享参数更新能够触及留出目标，而充足的模型容量使这些目标能够在不排挤先前已拟合目标的情况下被习得。我们在一个固定的3×3×3因子矩阵（27次运行，每次30,000步更新）上检验这一解释，其中样本数量（4,656）和每个单符号的频率在三种关系混合水平、三种Transformer宽度（64、96、128）和三个随机种子之间严格保持一致。所有27次运行均达到了精确的训练插值。精确的100步状态重放产生了6,827次向上和6,829次向下的留出边界穿越（单步正向比例的中位数为0.4987；telescoping误差≤3.81e-6）。降低关系……（原文摘要至此被截断）

    arXiv:2612.03180v1 Announce Type: new  Abstract: In the original modular-arithmetic setting, Grokking is the delayed acquisition of held-out targets after a neural network has interpolated its training set while fitted training behavior is retained. This trajectory has two conditions: dense relational overlap allows ordinary shared-parameter updates to reach held-out targets, and sufficient model capacity allows those targets to be acquired without displacing previously fitted targets. We test this account across a frozen 3x3x3 factorial matrix (27 runs, 30,000 updates each) holding sample count (4,656) and every single-symbol frequency strictly identical across three relational-mixing levels, three Transformer widths (64, 96, 128), and three seeds. All 27 runs reach exact training interpolation. Exact 100-step state replays produce 6,827 upward and 6,829 downward held-out boundary crossings (median positive single-step fraction 0.4987; telescoping error <= 3.81e-6). Reducing relationa
    
[^230]: 在受损语言模型中分离词汇提取与语义控制

    Dissociating word retrieval from semantic control in lesioned language models

    [https://arxiv.org/abs/2612.02466](https://arxiv.org/abs/2612.02466)

    该研究通过对混合专家语言模型的不同组件进行精准损毁，在计算模型中成功分离了词汇提取缺陷（复现SD的词频效应）与语义控制缺陷（复现SA对误导提示的敏感性），证明这两种临床标志反映的是不同的认知机制。

    

    语义性痴呆（SD）与语义性失语（SA）损害的是相同的语义任务，但由于自然病变很少只孤立影响单一功能，其临床标志究竟反映了知识的丢失还是知识的无法提取，仍存在争议。我们利用这些临床标志来定位并损毁一个预训练混合专家语言模型（Qwen3-30B-A3B-Instruct-2507）的组件，相当于构造了一个损伤位置已知的模拟病人。移除七个专家模块和一个注意力头后，在给定概念定义的条件下，正确名称的概率下降最多的是罕见词，而理解能力保持完好——这正是SD的词频效应；同时命名更依赖于给出名称前两个字母的提示。移除四个注意力头后，当错误选项在意义上与目标词接近时，模型在两个候选词中选出与探测词正确搭配词语的能力受损。当该损毁仅作用于模型书写答案的位置时，误导性提示造成的代价增大，而正确提示的帮助作用保持不变……

    arXiv:2612.02466v1 Announce Type: new  Abstract: Semantic dementia (SD) and semantic aphasia (SA) impair the same semantic tasks, yet whether their clinical markers reveal lost knowledge or inaccessible knowledge remains debated because natural lesions rarely isolate one function. We used these markers to locate and lesion components of a pretrained mixture-of-experts language model (Qwen3-30B-A3B-Instruct-2507), a simulated patient with known damage. Removing seven experts and one attention head lowered the probability of the correct name, given the concept's definition, most for rare words while comprehension stayed intact, the frequency effect of SD, and made naming rely more on a cue giving the name's first two letters. Removing four attention heads impaired choosing which of two words goes with a probe word when the wrong word was close in meaning. Applied only where the model writes its answer, this lesion made misleading cues more costly while correct cues helped as before, the 
    
[^231]: 形式化数学中的二部图边恢复

    Bipartite Edge Recovery in Formalized Mathematics

    [https://arxiv.org/abs/2612.02458](https://arxiv.org/abs/2612.02458)

    本文将自然语言数学陈述与形式语言声明之间的对应关系建模为二部知识图谱中带“形式化”标签的跨边，并将这些跨边的恢复与生成作为链接预测问题进行研究。

    

    arXiv:2612.02458v1 公告类型：交叉 摘要：近期数学领域的多项重大突破得益于机器驱动的大规模数学自动形式化，即把整篇论文和教科书翻译为经过机器验证的库。然而，如何验证自然语言（NL）源与形式语言（FL）库这两种表示是否等价，仍然是一个悬而未决的问题。我们将这种配对建模为一个二部知识图谱（KG），其跨边以“形式化”为标签，将自然语言陈述链接到对应的形式语言声明。我们将这些跨边的恢复与生成作为链接预测问题加以研究：恢复是指预测现有自然语言-形式语言语料库之间由人工标注的跨边；生成则是指对自然语言进行自动形式化，在产生形式声明的同时生成这些跨边。这些问题尤其具有挑战性，因为它们可能非常稀疏且呈多对多关系：一个陈述可能被拆分为多个声明，

    arXiv:2612.02458v1 Announce Type: cross  Abstract: Several major recent breakthroughs in mathematics were enabled by machine-driven, large-scale autoformalization of mathematics, with the translation of whole papers and textbooks into machine-checked libraries. However, there remains an open problem of verifying that the two representations, a natural-language (NL) source and a formal-language (FL) library, are equivalent. We model the pairing as a bipartite knowledge graph (KG) whose cross-edges, labeled \emph{formalizes}, link NL statement(s) to the corresponding FL declaration(s). We study the recovery and generation of these cross-edges as a link-prediction problem. Recovery predicts human-labeled cross-edges between existing NL-FL corpora; generation is autoformalization of NL that produces these cross-edges together with the formal declarations. These problems are particularly challenging as they may be sparse and many-to-many: a statement may be split into several declarations, 
    
[^232]: 使用“大语言模型作为环境”评估开放式决策

    Evaluating Open-Ended Decision-Making with LLM-as-Environment

    [https://arxiv.org/abs/2612.02437](https://arxiv.org/abs/2612.02437)

    本文受兵棋推演启发，提出由领域专家设计提示的“LLM裁判”来模拟长期模糊决策的展开结果，构建了低成本、可扩展且随模型进步而改进的开放式决策评估环境。

    

    我们研究大语言模型（LLM）在长期、开放式决策方面的表现，从职业选择到商业战略。我们将这类问题称为“模糊决策问题”（fuzzy decision problems）：即一系列连续决策，其结果以复杂的方式依赖于情境的诸多方面，无法通过硬编码规则来规定。评估此类决策要么需要让LLM在现实世界中真正做出决策并长期观察其结果，要么需要模拟其决策会如何展开。模拟因成本低、延迟小而更具吸引力，但现有的长期决策环境使用硬编码规则来模拟结果，这限制了其真实性。受兵棋推演的启发——其中由人类裁判判定每个决策如何展开——我们提出了由领域专家设计提示的LLM裁判。这种方法具有可扩展性，因为专家只需将其知识一次性编码到提示中，而无需对每个决策逐一判定，并且随着LLM能力的提升，该方法也会不断改进。我们引入了LL……

    arXiv:2612.02437v1 Announce Type: new  Abstract: We study how well large language models (LLMs) make long-term, open-ended decisions, from career choices to business strategy. We call these \textit{fuzzy decision problems}: sequential decisions whose outcomes depend on many aspects of the situation in complex ways that cannot be specified with hard-coded rules. Evaluating such decisions requires either having an LLM actually make real-world decisions and observing their outcomes over time, or simulating how its decisions would play out. Simulation is desirable for its low cost and latency, but existing environments for long-term decisions simulate outcomes with hard-coded rules, which limits their realism. Inspired by wargames, where human umpires judge how each decision plays out, we propose LLM umpires prompted by domain experts. This approach scales, because experts encode their knowledge once in a prompt instead of judging every decision, and it improves as LLMs do. We introduce LL
    
[^233]: 通过架构搜索增强LSTM在金融时间序列预测中的性能

    Augmenting LSTM performance on financial time series forecasting via architecture search

    [https://arxiv.org/abs/2612.01811](https://arxiv.org/abs/2612.01811)

    该论文提出利用神经架构搜索（NAS）技术自动优化LSTM架构，使单一模型无需人工定制即可处理多种金融时间序列数据，并首次引入“带拒绝的分类”作为评估基准。

    

    用于金融时间序列预测的现代机器学习模型（如DeepLOB）依赖具有强归纳偏置的特定定制架构来实现最先进的性能。我们证明，通过在LSTM（长短期记忆）模型上部署合适的NAS（神经架构搜索）技术，可以避免这种架构定制，且性能损失极小。这一新范式所产生的机器学习框架无需任何调整即可处理多种类型的金融时间序列数据（如盘口顶层数据、完整订单簿等）。此外，我们的基准测试采用了“带拒绝的分类”这一视角，据作者所知，尽管其与该领域高度相关，但此前从未在此场景中被使用过。

    arXiv:2612.01811v1 Announce Type: new  Abstract: Modern machine learning models for financial time series forecasting, e.g. DeepLOB, leverage ad hoc architectures, characterized by strong inductive biases, to achieve state-of-the-art performance. We show that the architectural tailoring can be avoided, with minimal performance losses, by deploying appropriate NAS (Neural Architecture Search) techniques on LSTM (Long Short-Term Memory) models. The result of this novel paradigm is a machine learning framework capable of working on diverse kinds of financial time series data (e.g. top-of-the-book data, full LOB, etc.) without any adjustments. Furthermore, our benchmarking efforts employ the lens of classification-with-rejection, that to the best of the authors' knowledge has not been used before in this context, despite its relevance for it.
    
[^234]: 学会更多隐性推理可提升对更难问题的显式推理

    Learning to Reason More Implicitly Improves Explicit Reasoning on Harder Problems

    [https://arxiv.org/abs/2612.01625](https://arxiv.org/abs/2612.01625)

    提出步骤丢弃训练法，通过让模型在不完整思维链上进行隐性推理、一步内隐式完成多个推理步骤，从而提升模型在更难问题上的显式推理能力

    

    在较简单问题的思维链（CoT）上训练的大语言模型（LLM），往往难以应对那些需要将熟悉的推理步骤外推到更长推理链的更难问题。我们分析了Transformer如何使用越来越长的CoT，并识别出两个挑战：为了预测下一步，模型需要从较早位置检索相关结果，并推断出当前步骤所需的被省略的结果。在更难的问题上，这两点都变得更具挑战性：更长的CoT使检索更加困难，同时给模型更多机会跳过必要的中间步骤。我们提出通过训练模型从不完整的CoT中进行隐性推理来解决这两个挑战。具体而言，我们引入了步骤丢弃方法（SeDo），它同时在完整CoT和随机省略了部分步骤的CoT上训练模型。完整的CoT教会模型各个推理步骤，而不完整的CoT则鼓励模型在单[步]内执行其中多个步骤

    arXiv:2612.01625v1 Announce Type: cross  Abstract: Large language models (LLMs) trained on chain of thoughts (CoT) of simpler problems often struggle with harder problems that require extrapolating familiar reasoning steps to longer horizons. We analyze how Transformers use an increasingly longer CoT and identify two challenges: to predict the next step, a model needs to retrieve relevant results from earlier positions and infer omitted results needed for the current step. On harder problems, both become more challenging: longer CoTs make retrieval harder, and give models more opportunities to skip needed intermediate steps. We propose to address both challenges by training models to reason implicitly from incomplete CoTs. Concretely, we introduce step dropout (SeDo), which trains models on both complete CoTs and CoTs with randomly omitted steps. Complete CoTs teach models the individual reasoning steps, while incomplete CoTs encourage them to perform several of these steps in a single
    
[^235]: ChemSteer：基于化学语言模型中局部线性引导的可控分子生成

    ChemSteer: Controllable Molecular Generation via Locally Linear Steering in Chemical Language Models

    [https://arxiv.org/abs/2612.00454](https://arxiv.org/abs/2612.00454)

    该论文提出ChemSteer方法，论证了化学语言模型中的分子性质控制本质上是“局部线性”的——由于表示流形弯曲，不同结构族需要不同的引导方向，从而通过局部线性引导实现了可控的分子生成。

    

    线性表示假说认为，概念在预训练模型的激活空间中沿线性方向进行编码。该假说最初是针对自然语言中的语义概念提出的，其中概念与其否定定义了一条自然的轴。化学性质则更为复杂，因为它们由价键、环系统、骨架对称性以及可合成性约束共同决定。因此，单一的全局方向无法在整个化学空间范围内对这些性质进行控制。我们提出，化学语言模型中的性质控制更适合被描述为“局部线性”的：由于表示流形是弯曲的，线性方向仅在有限的邻域内有效，且不同的结构族需要不同的引导方向。我们直接对这一观点进行了验证，发现随着分子邻域之间化学相似性的降低（摘要原文在此处截断），局部引导方向之间的夹角呈现系统性的增大……

    arXiv:2612.00454v1 Announce Type: new  Abstract: The Linear Representation Hypothesis (LRH) holds that concepts are encoded along linear directions in the activation space of pretrained models. It was formulated for semantic concepts in natural language, where a concept and its negation define a natural axis. Chemical properties are more complex because they are determined by valence, ring systems, scaffold symmetries and synthesizability constraints. As such, a single global direction cannot control these properties across the entire expanse of chemical space. We argue that property control in chemical language models is better described as locally linear because the representation manifold is curved, so a linear direction is valid only within a limited neighborhood, and different structural families require different directions. We test this directly and find that the angle between local steering directions increases systematically as the chemical similarity between their molecular n
    
[^236]: 面向基于仿真推断的训练后权重修复

    Post-training weight repair for simulation-based inference

    [https://arxiv.org/abs/2611.41264](https://arxiv.org/abs/2611.41264)

    该论文提出了一种名为VEFR（经验证的进化式功能修复）的训练后权重修复方法，利用训练损失的梯度和已有模拟数据来修正基于仿真推断网络中的微小系统性误差，从而提高参数拟合的精度。

    

    在模拟事件上训练的神经网络可以在似然函数无法直接计算时估计似然比。这种基于仿真的推断方法通常需要大规模、计算成本高昂的训练样本。即使是一个微小的、持续偏向某一参数取值的误差，在结合大量事件时也可能使最佳拟合结果发生偏移。受近期大语言模型驱动的权重空间编程进展的启发，我们提出了经验证的进化式功能修复方法（VEFR），利用手头已有的模拟数据来提高拟合精度。训练损失的梯度引导对网络权重进行训练后修改的搜索过程。为了决定是否保留某项修改，我们用原始网络和修改后的网络分别拟合相同的模拟数据集，由于二者面对相同的统计涨落，其误差可以直接进行比较。在一项针对CP-奇宇称希格斯耦合的探测器级别研究中，使用18个训练好的网络，所有模型均给出了更精确的耦合估计。

    arXiv:2611.41264v1 Announce Type: cross  Abstract: Neural networks trained on simulated events can estimate likelihood ratios when likelihoods cannot be evaluated directly. This approach to simulation-based inference can require large, computationally expensive training samples. Even a small error that repeatedly favours one parameter value can shift the best fit when many events are combined. Inspired by recent advances in LLM-driven weight space programming, we introduce verified evolutionary functional repair (VEFR) to improve the accuracy of the fit using simulations already in hand. Gradients of the training loss guide the search for post-training changes to the network weights. To decide whether to keep a change, we fit the same mock datasets with the original and edited networks. Both see the same statistical fluctuations, so their errors can be compared directly. In a detector-level study of a CP-odd Higgs coupling with 18 trained networks, all models give more accurate couplin
    
[^237]: SimVLA 2.0：无需语言预训练的指令条件控制

    SimVLA 2.0: Instruction-Conditioned Control without Language Pretraining

    [https://arxiv.org/abs/2611.39682](https://arxiv.org/abs/2611.39682)

    SimVLA 2.0 证明机器人操作中的 VLA 策略可以完全摒弃语言模型、文本编码器等语言预训练组件，仅用动作监督学习随机初始化的指令嵌入并结合预训练视觉编码器，就能达到与近期语言预训练系统相当的性能。

    

    视觉-语言-动作（VLA）策略通常保留预训练的语言组件，然而在有限且重复出现的任务集合上，这种保留的作用很少被直接检验。动作训练本身可能会侵蚀预训练骨干网络所贡献的能力，而保留下来的部分在保持语义的同义改写下往往无法迁移。因此，我们构建了设计空间的另一端：保留指令，但不加载任何预训练的语言侧组件。SimVLA 2.0 不加载任何语言模型、文本编码器或词元嵌入：采用一个固定的、无参数的映射来索引随机初始化的嵌入，这些嵌入仅通过动作监督学习得到；同时一个联合动作 Transformer 以这些嵌入和预训练视觉编码器的特征为条件来驱动连续动作头。在横跨六个操作域的七项基准评测中，它的表现保持在近期采用语言预训练的系统范围之内——LIBERO 96.4%，LIBERO-PRO 96……（摘要原文在此处截断）

    arXiv:2611.39682v1 Announce Type: cross  Abstract: Vision-Language-Action policies typically retain pretrained language components, yet on finite, recurring task inventories the role of that retention is rarely tested directly. Action training itself can erode the competence a pretrained backbone contributes, and what remains often fails to transfer under meaning-preserving paraphrases. We therefore build the opposite end of the design space: instructions remain, but no pretrained language-side component is loaded. SimVLA 2.0 loads no language model, text encoder, or token embedding: a fixed, parameter-free mapping indexes randomly initialized embeddings learned solely from action supervision, and a joint action Transformer conditions a continuous action head on the embeddings and the pretrained vision encoder's features. Across seven benchmark evaluations spanning six manipulation domains, it remains within the range of recent language-pretrained systems---LIBERO 96.4%, LIBERO-PRO 96.
    
[^238]: 流式信息条件下渐进式紧急医疗服务协议预测的自适应序列建模

    Adaptive Sequence Modeling for Progressive Emergency Medical Service Protocol Prediction Under Streaming Information

    [https://arxiv.org/abs/2611.38357](https://arxiv.org/abs/2611.38357)

    该论文提出了一个渐进式紧急医疗服务协议预测框架，通过渐进式临床特征学习（PCFL）、面向阶段的时间池化集成（STEP）和分阶段证据提示（SEP），在患者信息流式积累的早期阶段实现协议判别，并支持与大型语言模型在相同信息可见性下的公平比较。

    

    急救医疗技术人员（EMT）必须在时间和认知双重受限的条件下，随着患者信息的不断积累选择治疗方案。现有的紧急医疗服务（EMS）预测系统通常基于已完成的病历记录进行评估，对早期阶段的协议判别以及渐进式证据积累的研究仍然不足。我们提出了一个渐进式EMS协议预测与匹配证据评估框架。渐进式临床特征学习（PCFL）在六个累积的、基于工作流程的阶段中进行协议排序。面向阶段的时间池化集成（STEP）通过交叉拟合的对数池化和置信度条件化的时间特征聚合（TFA），整合当前阶段、较早阶段以及特定模态的预测结果。分阶段证据提示（SEP）使大型语言模型（LLMs）能够在相同的阶段特定可观测性条件下进行公平比较。调度-协议置信度……（原文摘要在此处截断）

    arXiv:2611.38357v1 Announce Type: new  Abstract: Emergency Medical Technicians (EMTs) must select treatment protocols under time and cognitive constraints as patient information accumulates. Existing Emergency Medical Services (EMS) prediction systems typically evaluate completed records, leaving early-stage protocol discrimination and progressive evidence accumulation underexplored. We present a framework for progressive EMS protocol prediction and matched-evidence evaluation. Progressive Clinical Feature Learning (PCFL) formulates protocol ranking across six cumulative, workflow-informed stages. Stage-wise Ensembles for Temporal Pooling (STEP) integrates current-stage, earlier-stage, and modality-specific predictions through cross-fitted logarithmic pooling and confidence-conditioned Temporal Feature Aggregation (TFA). Staged-Evidence Prompting (SEP) enables fair comparisons with large language models (LLMs) under identical stage-specific observability. The Dispatch--Protocol Confide
    
[^239]: 面向不规则采样临床与可穿戴时间序列的测量触发通道记忆

    Measurement-Triggered Channel Memories for Irregularly Sampled Clinical and Wearable Time Series

    [https://arxiv.org/abs/2611.36001](https://arxiv.org/abs/2611.36001)

    提出一种将不规则采样时间序列视为测量事件序列的小型模型，通过每通道专属记忆槽（保存精确运行统计与衰减值）、通道内单位阈值比较以及随实际时间间隔驱动的共享时间状态，以仅约6.3万参数在P19脓毒症基准上取得已发表最高AUPRC（63.9）。

    

    不规则采样的多变量时间序列中，每个通道按各自的时间点被记录，而某个通道是否被测量以及何时被测量本身就携带信息。我们提出一个小型模型对这类记录进行分类，它将记录视为一系列测量事件。每个通道拥有一个专属记忆槽，仅在该通道被测量时才写入；该槽保存该通道的精确运行统计量、一个衰减的数值向量以及最后一次测量的时间。在进行任何跨通道混合之前，每个测量值先在其所属通道自身的单位下与学习到的阈值进行比较；同时，一个由衰减和旋转模式构成的共享时间状态会根据两次测量之间实际经过的时间进行传递更新。在P19脓毒症基准的五个标准数据划分上，该模型取得了63.9 ± 3.9的测试AUPRC，是该协议下已发表的最高结果（次优为62.3），AUROC为91.6 ± 2.2，与该协议下已发表的最佳值持平，而模型仅有62,681个参数。

    arXiv:2611.36001v1 Announce Type: new  Abstract: Irregularly sampled multivariate time series record each channel at its own times, and whether and when a channel is measured carries information. We classify such records with a small model that processes the record as a sequence of measurement events. Every channel owns a slot that is written only when that channel is measured; it keeps exact running statistics of the channel, a decaying value vector and the time of its last measurement. Each measurement is compared with learned thresholds in its own channel's units before any cross-channel mixing, and a shared temporal state of decaying and rotating modes is carried over the actual elapsed time between measurements. On the five standard splits of the P19 sepsis benchmark, the model reaches a test AUPRC of 63.9 +/- 3.9, the highest published under this protocol (next: 62.3), and an AUROC of 91.6 +/- 2.2, equal to the best published value under this protocol, with 62,681 parameters trai
    
[^240]: Clay v1.5：一个开放的、传感器无关的地球观测基础模型

    Clay v1.5: An Open Sensor-Agnostic Earth Observation Foundation Model

    [https://arxiv.org/abs/2611.35966](https://arxiv.org/abs/2611.35966)

    Clay v1.5 是一个开放、传感器无关的地球观测基础模型，通过以波段波长和地面采样距离为条件，使单个冻结模型即可跨分辨率嵌入光学与SAR数据，并在43个基准测试上验证了其泛化能力。

    

    地球观测影像在全球范围内服务于环境、气候和人道主义工作，但将其转化为可操作的洞察通常需要专业化的流程和大量计算资源。基础模型旨在提供一个可跨任务泛化的可复用骨干网络。Clay v1.5 是一个开放（Apache-2.0 许可证）的、311M 参数的 ViT-L/8 掩码自编码器，专用于地球观测。它以波段波长和地面采样距离（GSD）作为条件输入，因此一个冻结的模型检查点即可在不同分辨率下嵌入光学与 SAR 的各种波段组合。该模型在来自七个公开数据集（LINZ、NAIP、Sentinel-1/2、Landsat 8/9 L1 与 L2，以及 MODIS）的 7210 万个 256×256 像素图像块上进行了预训练。Clay 项目于 2024 年 11 月发布了该模型，但直到本文才发布技术报告。我们记录了已发布模型及其两阶段训练过程。我们在 43 个基准测试上评估了该模型（GSD 范围 0.1–300 米，波段数 2–21 个）。我们从独立的领先（此处原文摘要似乎被截断）

    arXiv:2611.35966v1 Announce Type: cross  Abstract: Earth observation imagery serves environmental, climate, and humanitarian work at global scale, but turning it into actionable insights often takes specialist pipelines and large amounts of compute. Foundation models aim to provide one reusable backbone generalizing across tasks. Clay v1.5 is an open (Apache-2.0), 311M-parameter ViT-L/8 masked autoencoder for Earth observation. It is conditioned on band wavelengths and ground sample distance (GSD), so one frozen checkpoint embeds optical and SAR band combinations across resolutions. It was pretrained on 72.1M 256x256 pixel chips from seven public collections (LINZ, NAIP, Sentinel-1/2, Landsat 8/9 L1 and L2, and MODIS). The Clay project released it in November 2024 without a technical report until this one. We document the released model and its two-stage training. We evaluate the model on 43 benchmarks (0.1-300 m GSD, 2-21 bands). We take classification scores from an independent leade
    
[^241]: ClockRace：基于寻址时间引用记录的时序图预测

    ClockRace: Temporal Graph Prediction from Addressed Time-Referenced Records

    [https://arxiv.org/abs/2611.35910](https://arxiv.org/abs/2611.35910)

    提出 ClockRace——一种以实体、实体对和关系寻址的稀疏时间引用记录为状态的时序图预测方法，将预测建模为候选节点间的“时钟竞赛”（即对数风险上的 softmax），并在 TGB 与 TGB 2.0 的 14 个数据集上验证了其在链接、异质图和知识图谱任务上的有效性。

    

    时序图基准测试奖励那些能够保留“谁与谁交互、何时交互”的正确证据的模型。我们提出了 ClockRace，这是一族时序图预测器，其状态是一组稀疏记录，这些记录由后续查询所命名的实体、实体对和关系进行寻址。每条记录保存少量数值历史值和一个时间引用。一次交互仅更新它所寻址的记录，而一次查询会将源节点及其候选对象的记录推进到查询时刻。候选特定的原因读取这些记录，一个小的可学习映射将每次读取转化为风险值，预测则被建模为候选之间的竞赛：即某候选的时钟最先触发的概率，也就是对数风险上的 softmax。在链接预测、异质图和知识图谱任务上，训练时按照各基准测试用于采样负样本的规则，从训练数据中抽取每次竞赛的竞争者。在 TGB 和 TGB 2.0 的 14 个数据集上（涵盖节点亲和等任务），……（原摘要在此处截断）

    arXiv:2611.35910v1 Announce Type: new  Abstract: Temporal graph benchmarks reward models that keep the right evidence about who interacted with whom, and when. We present ClockRace, a family of temporal graph predictors whose state is a set of sparse records addressed by the entities, pairs and relations that later queries name. Each record holds a few numerical history values and a time reference. An interaction updates only the records it addresses, and a query brings the records of its source and its candidates to the query time. Candidate-specific causes read these records, a small learned map turns each read into a hazard, and the prediction is the race among the candidates: the probability that a candidate's clock fires first, which is a softmax over log-hazards. On link, heterogeneous and knowledge-graph tasks, training draws each race's competitors from the training data by the rule the benchmark uses to sample its negatives. On 14 datasets of TGB and TGB 2.0, covering node aff
    
[^242]: 更大的模型还是更大的表格？Chorus N-gram 模块能替代多少主干网络

    Bigger Model or Bigger Table? How Much Backbone a Chorus N-gram Module Replaces

    [https://arxiv.org/abs/2611.34725](https://arxiv.org/abs/2611.34725)

    该论文通过在 13.4 亿波兰语词元上训练 16M 至 349M 参数的模型，量化了 Chorus N-gram 哈希表模块对 transformer 主干网络的替代作用：当查找表与主干网络规模相当时，每个新增参数最多可替代 0.31 个主干参数，使模型能够以较小规模匹敌 1.16 至 1.34 倍大小的普通模型。

    

    我们探究了 Chorus N-gram 模块能在多大程度上替代 transformer 的主干网络。Chorus 在其输入和注意力机制中加入了基于哈希表存储的词元二元组（bigram）和三元组（trigram）。我们在 13.4 亿词元的 1918 年之前印刷的波兰语文本上训练了 1600 万至 3.49 亿参数的模型，并找出具有相同留出集损失的普通模型所需的规模。针对每种模型分别进行独立的学习率搜索后，Chorus 在 47M 规模下的收益减少了约三分之一。当查找表规模与主干网络大致相当时，Chorus 在 16M 规模下可以匹敌 1.34 倍于其规模的普通模型，在 107M 至 349M 规模下可以匹敌 1.16 至 1.20 倍于其规模的普通模型。使用这些表格时，每个新增参数最多只能替代 0.31 个主干网络参数。Chorus 的训练速度比同等规模的普通模型慢，但比达到相同损失的普通模型快。在事实问答测验上，两者的差异大约相当于同一模型在不同随机种子下的差异。这些结果基于单一语料库、一个 8000 词元的词表以及仅五分之一个训练周期。

    arXiv:2611.34725v1 Announce Type: new  Abstract: We ask how much of a transformer's backbone the Chorus N-gram module replaces. Chorus adds hashed tables of token bigrams and trigrams to its input and attention. We train models of 16M to 349M parameters on 1.34 billion tokens of Polish printed before 1918 and find the size of a plain model with the same held-out loss. A separate learning-rate search for each kind of model cuts Chorus's gain at 47M by about a third. With tables about as large as the backbone, Chorus then matches a plain model 1.34 times its size at 16M and 1.16 to 1.20 times from 107M to 349M. With these tables, each added parameter replaces at most 0.31 backbone parameters. Chorus trains slower than a plain model of its size and faster than one of the same loss. On a fact quiz the two differ about as much as two seeds of one model. The results rest on one corpus, one 8,000-token vocabulary and a fifth of an epoch.
    
[^243]: 面向多人微分博弈的物理信息学习方法

    Physics-Informed Learning for Multiplayer Differential Games

    [https://arxiv.org/abs/2611.33644](https://arxiv.org/abs/2611.33644)

    该论文提出一种在策略迭代框架内结合消失粘性退火调度、利用物理信息神经网络逼近N人对抗性微分博弈粘性解的方法，并通过可计算残差给出了显式的ε-纳什保证及有限时间收敛性证明。

    

    在N人对抗性微分博弈中计算各玩家的反馈策略极具挑战性，因为相关的耦合哈密顿-雅可比-贝尔曼方程组是高维的，且通常缺乏经典解。为解决这一问题，我们在带有消失粘性退火调度的策略迭代框架中，利用物理信息神经网络来逼近粘性解。在理论方面，我们通过可计算的残差对每个玩家的遗憾值进行界定，建立了显式的ε-纳什保证，并证明了该方法能在有限时间内达到此停止准则。对于两人零和博弈，我们进一步给出了价值函数逼近误差的可计算上界。在追逃场景上的数值实验表明了这些计算所得界的紧致性，以及该框架在高维环境中的可扩展性。

    arXiv:2611.33644v1 Announce Type: cross  Abstract: Computing per-player feedback strategies in $N$-player adversarial differential games is challenging as the associated coupled Hamilton-Jacobi-Bellman system is high-dimensional and generally lacks classical solutions. We address this by approximating viscosity solutions using physics-informed neural networks within a policy iteration scheme with a vanishing-viscosity annealing schedule. Theoretically, we establish an explicit $\varepsilon$-Nash guarantee by bounding per-player regret via computable residuals and prove our method reaches this stopping criterion in finite time. For two-player zero-sum games, we further establish a computable bound on the approximation error of the value function. Numerical experiments on pursuit-evasion scenarios illustrate the tightness of these computed bounds and the framework's scalability to high-dimensional environments.
    
[^244]: 无需模型参数知识的量化神经网络比特翻转攻击

    Bit-Flip Attacks on Quantized Neural Networks without Knowledge of Model Parameters

    [https://arxiv.org/abs/2611.32128](https://arxiv.org/abs/2611.32128)

    CoarseHammer是一种无需模型参数、梯度或数据的比特翻转攻击方法，它利用量化不对称性将攻击集中于高精度保留的小型张量，可在任意比特位实施翻转，仅用最多24次翻转就能在包括大语言模型在内的多种神经网络中取得超过81.5%的攻击成功率。

    

    我们证明了量化的不对称性将比特翻转攻击的脆弱性集中在以高精度保留的小型张量中。CoarseHammer正是针对这些张量发起攻击，并且可以在任意比特位实施翻转，而无需知道参数值、梯度或数据。即使模型持续进行微调，该攻击仍然有效。在理想放置条件下，CoarseHammer在十个被评估模型（包括四个大语言模型）中的每一个上，至少有81.5%的运行能将模型精度降至随机猜测水平，成功运行所需翻转次数的中位数最多为24次。在每百万比特中仅有0.01个可翻转比特的模拟DRAM环境下，该攻击在每个被评估的卷积网络上都优于三种先前攻击方法，成功率最高达83.6%，而先前方法从未成功。在真实系统上，即使存在地址空间布局随机化（ASLR）保护，CoarseHammer也能将堆分配的张量引导至易受攻击的内存帧，且无需访问模型文件。使用16个模板化内存帧时，所有四个语言模型的中位数精度均降至随机猜测水平，大约……（摘要原文在此处被截断）

    arXiv:2611.32128v1 Announce Type: cross  Abstract: We show that quantization asymmetry concentrates bit-flip vulnerability in small tensors retained at high precision. CoarseHammer targets these tensors and accepts flips at any bit, without parameter values, gradients, or data. It remains effective under continued fine-tuning. Under ideal placement, CoarseHammer reaches chance accuracy in at least 81.5% of runs on each of ten evaluated models, including four large language models, with median successful runs requiring at most 24 flips. On simulated DRAM with 0.01 flippable bits per million, it outperforms three prior attacks on every evaluated convolutional network, succeeding in up to 83.6% of runs while they never succeed. On a real system, CoarseHammer steers heap-allocated tensors onto vulnerable frames despite address space layout randomization, without accessing the model file. With 16 templated frames, median accuracy reaches chance for all four language models and approximately
    
[^245]: 通过循环残差解锁预训练大语言模型中循环结构的潜力

    Unlocking the Power of Loops in Pretrained LLMs with Loop Residuals

    [https://arxiv.org/abs/2611.31094](https://arxiv.org/abs/2611.31094)

    LoopRes通过让每个循环层借助可训练的循环感知键直接关注早期循环的输出（并限制在残差窗口内），使预训练大语言模型无需从头训练即可将循环结构转化为显著且一致的增益。

    

    循环Transformer通过迭代共享的层块来增加计算量而无需增加参数，从而提供更强的性能和测试时扩展能力。然而，迄今为止，这种能力需要从头开始训练，且对大语言模型只能带来有限的收益。将现有模型微调成循环结构虽然成本低得多，但相比SFT也只能带来边际提升。我们提出LoopRes，一种有效、可扩展且简单的方法，能够将循环转化为预训练大语言模型的显著且一致的增益。LoopRes建立在注意力残差的基础上，让每个循环层能够直接关注早期循环的输出。由于这些输出是相同层迭代产生的结果，彼此越来越难以区分，我们为每个输出提供一个可训练的、感知循环的键来编码其结构身份。关注所有早期循环还允许各层跳过中间循环，因此我们将每层限制在最近W个循环组成的残差窗口内，强制每个循环进行逐步构建

    arXiv:2611.31094v1 Announce Type: new  Abstract: Looped Transformers iterate a shared block of layers to increase computation without adding parameters, offering stronger performance and test-time scaling. However, this power has so far required training from scratch and yielded only modest gains for LLMs. Finetuning existing models into loops is far cheaper, yet also brings only marginal gains over SFT. We propose LoopRes, an effective, scalable, and simple approach that turns loops into significant and consistent gains for pretrained LLMs. Building on Attention Residuals, LoopRes lets each looped layer attend directly to the outputs of earlier loops. Since these outputs are iterates of the same layers and become harder to tell apart, we give each a trainable loop-aware key that encodes its structural identity. Attending to all earlier loops also lets layers skip intermediate ones, so we restrict each layer to a residual window of the latest W loops, forcing every loop to build increm
    
[^246]: CADENCE：保持富有表现力手部运动的时序连贯全身人体网格恢复

    CADENCE:Temporally Coherent Whole-Body Human Mesh Recovery that Preserves Expressive Hand Motion

    [https://arxiv.org/abs/2611.26783](https://arxiv.org/abs/2611.26783)

    CADENCE提出了一种面向单目视频的全身SMPL-X网格恢复系统，通过沿运动学树的注意力机制为每个关节自适应选择学习到的零相位滤波器混合，在平滑躯干运动的同时保留快速手指动作等富有表现力的手部运动。

    

    全身SMPL-X估计器可以从单张图像中恢复身体、手部和面部网格，但逐帧应用于视频时会产生抖动的运动。对输出进行平滑虽然能消除抖动，却会带来仅身体基准测试无法衡量的代价：足够强的时序滤波器虽然能稳定躯干，却也会抹平在手语和手势中承载意义的快速手指动作。我们提出了CADENCE，一个围绕这一权衡而设计的面向单目视频的全身SMPL-X系统。逐帧估计器构建在共享的C-RADIOv4编码器之上，并具有高分辨率手部通路，在手部裁剪区域上复用同一编码器，从而生成每帧的估计结果。随后，一个离线时序精化器对SMPL-X旋转序列进行滤波：沿运动学树的注意力机制为每个关节和每一帧选择学习到的零相位滤波器的混合，从而在平滑躯干的同时让快速手指动作得以保留。在3DPW数据集上，该精化器降低了加速度误差……

    arXiv:2611.26783v1 Announce Type: cross  Abstract: Whole-body SMPL-X estimators recover body, hand, and face meshes from single images, but applied frame by frame to video they produce jittery motion. Smoothing the output removes the jitter at a cost that body-only benchmarks do not measure: a temporal filter strong enough to steady the torso also flattens the fast finger strokes that carry meaning in sign language and gesture. We present CADENCE, a whole-body SMPL-X system for monocular video designed around this trade-off. A per-frame estimator built on a shared C-RADIOv4 encoder, with a high-resolution hand pathway that reuses the same encoder on hand crops, produces each frame's estimate. An offline temporal refiner then filters the SMPL-X rotation sequence: attention along the kinematic tree selects, for every joint and every frame, a mixture of learned zero-phase filters, so the torso is smoothed while fast finger strokes pass through. On 3DPW, the refiner reduces acceleration er
    
[^247]: 面向大规模推荐模型的智能嵌入剪枝

    Intelligent Embedding Pruning for Large-Scale Recommendation Models

    [https://arxiv.org/abs/2611.25288](https://arxiv.org/abs/2611.25288)

    该论文提出利用特征重要性来指导训练中嵌入剪枝的各表剪枝比例（FI-ITEP），在三个大规模推荐模型上实现 20%–40% 的内存节省并保持或提升准确率，同时显著减少训练所需的 GPU 数量。

    

    现代推荐系统面临巨大的内存压力，这主要源于将高基数类别特征映射为稠密向量的稀疏嵌入层。训练中嵌入剪枝（ITEP）在训练过程中移除不那么重要的嵌入行，从而带来端到端的内存节省，但由于各表的剪枝比例是由基于规模的启发式方法设定的，有时会降低模型准确率。我们利用特征重要性（FI）来指导这些剪枝比例（FI-ITEP），对与较不重要特征相关联的表分配更高的剪枝比例。在三个大规模推荐模型上，FI-ITEP 相比基于百分位数的 ITEP 实现了 20%–40% 的总内存减少，同时保持或提升了准确率。由于特征重要性信号的计算所需资源极少，这些内存节省转化为具体的系统收益：相同的模型可以在更少的 GPU 训练节点上完成训练（例如从 112 个减少到 80 个），且每个 GPU 的吞吐量更高，节省了 1000+ GPU 资源。

    arXiv:2611.25288v1 Announce Type: cross  Abstract: Modern recommendation systems face substantial memory pressure, largely from the sparse embedding layer that maps high-cardinality categorical features into dense vectors. In-training embedding pruning (ITEP) removes less important embedding rows during training, yielding end-to-end memory savings but sometimes degrading accuracy because per-table pruning ratios are set by size-based heuristics. We use feature importance (FI) to guide these ratios (FI-ITEP), assigning higher pruning to tables tied to less important features. Across three large-scale recommendation models, FI-ITEP achieves 20--40% total memory reduction while matching or improving accuracy relative to percentile-based ITEP. Because the feature-importance signal requires minimal resources to compute, these memory savings translate into concrete systems benefits: the same models train on fewer GPU trainers (e.g., 112 to 80) with higher per-GPU throughput, saving 1,000+ GP
    
[^248]: 论交互式智能体用户模拟器的评估

    On Evaluating User Simulators for Interactive Agents

    [https://arxiv.org/abs/2611.24892](https://arxiv.org/abs/2611.24892)

    该论文对用户模拟器的评估指标本身进行元评估，发现现有方法无法可靠检测模拟用户行为中的多数故障，并据此提出了一种新的评估方法。

    

    用户模拟器为评估交互式智能体提供了一种可扩展的方式，但如何评估这些模拟器本身的质量仍缺乏充分研究。特别是，现有的用户模拟器评估框架能否可靠地检测模拟用户行为中的重大故障尚不清楚，这种不确定性使得模拟器评估结果难以解读。为了理解基准测试的高分究竟能在多大程度上反映模拟器的质量，我们对评估指标本身进行了（元）评估。为具体实现这一元评估，我们故意对模拟回放过程进行扰动以诱发多种故障，例如目标被篡改、约束条件被遗漏、过早停止以及接受不合格的工作成果，然后检验各项指标能否对这些故障进行惩罚。结果显示，来自三项先前研究的评估方法仅能检测出10种扰动中的5至6种；而且这些方法的综合评分甚至更青睐那些被指示接受不合格工作成果的模拟器群体，而非未经修改的对照组。基于这些缺陷，我们提出了一种新的评估方法。

    arXiv:2611.24892v1 Announce Type: new  Abstract: User simulators offer a scalable way to evaluate interactive agents, but how to assess their quality remains underexplored. In particular, it is unclear whether existing user simulator evaluation frameworks reliably detect meaningful failures in simulated user behavior. This uncertainty makes it difficult to interpret simulator evaluation. To understand what a high benchmark score tells us about simulator quality, we (meta-)evaluate the metrics themselves. To instantiate this meta-evaluation, we deliberately perturb simulated replays to induce failures such as altered goals, omitted constraints, premature stopping, and acceptance of broken work, then test whether the metrics penalize these failures. Evaluation methods from three prior studies detect only 5-6 of the 10 perturbations; their combined scores even favor populations instructed to accept broken work over unmodified controls. Motivated by these gaps, we propose a new evaluation 
    
[^249]: FinVision：用于可视化金融叙述的多模态人工智能

    FinVision: Multimodal AI for Visualizing Financial Narratives

    [https://arxiv.org/abs/2611.19956](https://arxiv.org/abs/2611.19956)

    本文提出FinVision，一个领域专用的多模态生成模型，仅凭公司年报中的管理层讨论与分析（MD&A）文本即可生成反映同期股价动态的隐含股票图表，将金融文本分析从数值表示拓展到文本到视觉的生成。

    

    金融叙述中包含关于公司业绩和经营状况的丰富信息。传统的文本分析通常将这些信息总结为数值表示，这可能无法完全保留叙述中所描述的动态结构。在本研究中，我们开发了FinVision，这是一个面向金融领域的多模态生成模型，能够将金融叙述转换为同期市场动态的视觉表示。利用87,940对管理层讨论与分析（MD&A）披露与股票价格图表的配对观测数据，FinVision学习了公司对某一财年的叙述性描述与同期股价动态之间的平均关系。仅给定一份MD&A文本，训练好的模型即可生成由文本隐含的股票图表，将金融文本分析从数值表示拓展至文本到视觉的生成。我们通过两种方式对FinVision进行验证。首先，留出测试表…（摘要原文在此处截断）

    arXiv:2611.19956v1 Announce Type: cross  Abstract: Financial narratives contain rich information about firms' performance and business conditions. Conventional text analysis often summarizes this information into numerical representations, which may not fully preserve the dynamic structure described in the narrative. In this study, we develop FinVision, a domain-specific multimodal generative model that translates financial narratives into visual representations of contemporaneous market dynamics. Using 87,940 paired observations of Management Discussion and Analysis (MD&A) disclosures and stock price charts, FinVision learns the average relationship between a firm's narrative account of a fiscal year and its stock-price dynamics over the same period. Given an MD&A alone, the trained model generates a text-implied stock chart, extending financial text analysis beyond numerical representations toward text-to-visual generation. We validate FinVision in two ways. First, held-out tests sho
    
[^250]: TLRS-DPO：基于令牌级风险评分的改进型直接偏好优化

    TLRS-DPO: Token-Level Risk Scoring for Better Direct Preference Optimization

    [https://arxiv.org/abs/2611.11232](https://arxiv.org/abs/2611.11232)

    TLRS-DPO通过令牌级风险评分、课程式补偿调度和风险自适应筛选机制，在保持完全离线的前提下将DPO从序列级优化扩展到细粒度的令牌级行为控制，只精准惩罚高风险令牌而非整个序列。

    

    直接偏好优化（DPO）是一种简单且广泛使用的RLHF替代方法，用于对齐大语言模型（LLM），但其序列级目标无法精确定位或抑制使原本可接受的响应变得不安全或不符合要求的局部模式。我们提出了TLRS-DPO（基于令牌级风险评分的改进型直接偏好优化），该方法在保持完全离线和基于参考模型的前提下，为DPO增添了细粒度的令牌级控制。TLRS-DPO引入了一个令牌级鲁棒补偿项，将拒绝响应上的策略-参考对数比转换为局部化风险评分；一个课程式调度方案，在训练过程中逐渐增强这种补偿的强度；以及一个风险自适应筛选机制，选择性地仅惩罚高风险令牌而非整个序列。这一设计架起了序列级偏好拟合与令牌级行为控制之间的桥梁。

    arXiv:2611.11232v2 Announce Type: replace-cross  Abstract: Direct Preference Optimization (DPO) is a simple and widely used alternative to RLHF for aligning large language models (LLMs), but its sequence-level objective cannot precisely locate or suppress the local patterns that make an otherwise acceptable response unsafe or undesirable. We propose TLRS-DPO (Token-Level Risk Scoring for Better Direct Preference Optimization), which augments DPO with fine-grained token-level control while remaining fully offline and reference-based. TLRS-DPO introduces a token-level robust compensation term that converts the policy-reference log-ratio on rejected responses into localized risk scores, a curriculum-style schedule that gradually increases the strength of this compensation during training, and a risk-adaptive screening mechanism that selectively penalizes only high-risk tokens instead of entire sequences. This design bridges sequence-level preference fitting and token-level behavior contro
    
[^251]: 邻近专家何时可组合？神经丛中的跨任务模型合并

    When Are Nearby Experts Composable? Cross-Task Model Merging in Neural Thickets

    [https://arxiv.org/abs/2611.11177](https://arxiv.org/abs/2611.11177)

    该论文提出质量约束的谱选择框架来解决跨任务专家模型的可组合性问题，证明了邻近性与正交性不足以保证合并收益，并通过联合基线相对保留率的严格选择，在多个检查点和任务对实验中实现了优于Top-1平均的严格联合成功率。

    

    围绕共享检查点进行随机扰动可以产生针对不同任务的专家模型，但共享的起源并不能保证它们的收益在组合后得以保留。我们针对联合的基线相对保留率（joint base-relative retention）提出了专家对的选择方法，以严格的联合成功率和最差任务收益来衡量，并计入无条件的弃权情况。通过精确的有限差分分解和一个任意小的正交反例，我们阐明了为什么仅凭邻近性和正交性是不够的。我们用质量约束的谱选择（quality-constrained spectral selection）来实例化这一方法，这是一个固定预算框架，结合了跨任务筛选、逐层专家对几何分析、独立验证集以及回退到基线模型的策略。在六个检查点、21个任务对和五个独立扰动池的实验中，该方法在严格联合成功率上始终优于Top-1平均，并在六个检查点中的四个上在四方法模型规模对比中处于领先。对于至少具有1.5【摘要在此处截断】

    arXiv:2611.11177v2 Announce Type: replace  Abstract: Random perturbations around a shared checkpoint can produce experts for distinct tasks, but shared origin does not ensure that their gains survive composition. We formulate expert-pair selection for joint base-relative retention, measured by strict joint success and worst-task gain with unconditional abstention accounting. An exact finite-difference decomposition and an arbitrarily small orthogonal counterexample show why proximity and orthogonality alone are insufficient. We instantiate this formulation with quality-constrained spectral selection, a fixed-budget framework combining cross-task screening, layerwise pair geometry, separate validation, and Base fallback. Across six checkpoints, 21 task pairs, and five independent perturbation pools, the procedure improves strict joint success over Top-1 averaging throughout and leads the four-method model-scale comparison on four of six checkpoints. For the five models with at least 1.5
    
[^252]: 视觉-语言模型中的潜意识学习

    Subliminal Learning in Vision-Language Models

    [https://arxiv.org/abs/2611.08538](https://arxiv.org/abs/2611.08538)

    本研究证明潜意识学习现象同样存在于视觉-语言模型中——教师VLM能够通过与偏好完全无关的几何形状数字生成任务，将隐藏的动物或面部偏好传递给学生模型，传递差异最高可达约10个百分点。

    

    潜意识学习是大型语言模型（LLM）中的一种现象，即教师模型通过与该偏好无关的训练数据将隐藏的偏好传递给学生模型。我们研究潜意识学习是否也发生在视觉-语言模型（VLM）中。我们微调一个教师VLM使其偏好特定的动物或面部属性，并使用来自同一基础模型的对照教师。两个教师模型为一个涉及几何形状的无关视觉任务生成数字。两个从相同基础VLM初始化的学生模型在相同的图像上进行微调，分别使用由有偏教师或对照教师生成的数字。在参数量从2B到7B的多个VLM上，我们发现动物偏好和面部偏好都能通过这个无关任务进行传递。在有偏教师输出上训练的学生比对照学生更频繁地选择目标，在动物偏好任务中差异最高可达约10个百分点。传递可以……

    arXiv:2611.08538v1 Announce Type: cross  Abstract: Subliminal learning is a phenomenon in large language models (LLMs) where a teacher passes a hidden preference to a student through training data unrelated to that preference. We study whether subliminal learning also occurs in vision-language models (VLMs). We finetune a teacher VLM to prefer a specific animal or facial attribute and use a control teacher from the same base model. Both teachers generate numbers for an unrelated visual task involving geometric shapes. Two students initialized from the same base VLM are finetuned on the same images, using numbers generated by either the biased or control teacher. Across VLMs ranging from 2B to 7B parameters, we find that both animal and facial preferences can transfer through this unrelated task. Students trained on biased-teacher outputs select the target more often than control students, with a difference of up to $\sim$10 percentage points in the animal preference task. Transfer can 
    
[^253]: 相同行为，不同机制：有限实验能对整合信息认证什么

    Same Behavior, Different Mechanism: What Finite Experiments Can Certify About Integrated Information

    [https://arxiv.org/abs/2611.08469](https://arxiv.org/abs/2611.08469)

    本文在具有已知真实答案的小型随机网络中精确刻画了整合信息 φ 等机制级量何时可被识别、连续且可由有限数据认证，并证明输入输出行为完全相同的网络可携带截然不同的整合信息（0.28 比特 vs 0 比特），但只需 4-53 次内部记录试验即可将其区分。

    

    可解释性、AI 审计以及机器意识评估越来越依赖于机制层面的量：这些量是系统因果转移律的泛函，描述系统如何计算，而非它输出什么。实验只能通过有限的、部分的且有噪声的干预来观察这一规律。我们探究这样的量何时能从实验的访问权限中被识别、对机制连续、并能从有限数据中得到认证，并针对一个刻意苛刻的情形——整合信息理论中的整合信息 $\varphi$——在具有已知真实答案的四单元和五单元随机网络中给出了精确的回答。行为可能是沉默的：一个循环网络与一个前馈网络在其响应延迟处具有完全相同的输入输出规律，分别携带 0.28 和 0 比特，但内部记录在 4-53 次试验内即可将二者区分开来。部分访问可能同样盲目：在我们的例子中，单步记录中被排除的单元会造成精度下限

    arXiv:2611.08469v1 Announce Type: cross  Abstract: Interpretability, AI auditing and assessments of machine consciousness increasingly rest on mechanism-level quantities: functionals of a system's causal transition law that describe how it computes, not what it outputs. Experiments see that law only through finite, partial and noisy interventions. We ask when such a quantity is identifiable from an experiment's access, continuous in the mechanism and certifiable from finite data, and answer exactly for a deliberately demanding case - the integrated information $\varphi$ of integrated information theory - in stochastic networks of four and five units with known ground truth. Behavior can be silent: a recurrent and a feed-forward network with identical input-output laws at their response delay carry 0.28 and 0 bits, yet internal recordings separate them within 4-53 trials. Partial access can be just as blind: in our examples, units left out of a one-step recording impose precision floors
    
[^254]: USB Gym：一个用于闭环超声视图匹配的Gymnasium测试平台

    USB Gym: A Gymnasium Testbed for Closed-Loop Ultrasound View Matching

    [https://arxiv.org/abs/2611.08352](https://arxiv.org/abs/2611.08352)

    提出了USB Gym——一个基于公开CT数据模拟超声的闭环超声视图匹配标准化测试平台，通过可替换插槽机制系统评估并组合20种已发表方法，为超声引导研究建立了统一可比较的基准。

    

    背景与目标：我们的主要目标是超声引导，即移动超声探头直到其图像与目标视图相匹配。目前已发表的方法中，引导系统的各个部分通常在不同的模拟器中分别评估。我们想探究的问题是：将这些方法组合成一个完整的引导系统后，是否足够好用。方法：我们构建了USB Gym测试平台，其标准引擎基于公开的患者CT数据模拟超声图像，并利用一个从CT标签中提取器官纹理的网络。该引导系统包含三个可替换的部件（插槽）：器官分割器、控制器和奖励函数，共纳入了20种已发表的方法，每种方法均在相同的六名留出患者的60个回合上运行。在每个插槽中，只有当已发表的方法在这些患者上表现出可检测的更优性能时，才会替换我们原有的方法。将这一最优组合与我们原始的引导系统在20个新CT数据上的表现进行比较，其中较优者作为基准基线。此外，一个姿态神谕读取仅在仿真环境中才能获得的精确探头姿态，作为参考标准。以下结果为探索性结果。

    arXiv:2611.08352v1 Announce Type: cross  Abstract: Background and Objective: Our main goal is ultrasound guidance: moving a probe until its image matches a target view. Published methods for each part of a guide are evaluated in separate simulators. We asked whether these methods, combined into one guide, are good enough.   Methods: We built USB Gym, a testbed whose standard engine simulates ultrasound from public patient CT, with a network drawing organ textures from CT labels. Its guide has three replaceable parts (slots), an organ segmenter, a controller and a reward, which received 20 published methods, each run on the same 60 episodes of six held-out patients. In each slot, a published method replaced ours only if detectably better on these patients. The better of this combination and our original guide on 20 new CTs is the benchmark baseline. A pose oracle, reading the exact probe pose available only in simulation, set the reference. The results below are exploratory.   Results: 
    
[^255]: 使用Transformer生成三维流形三角剖分

    Using Transformers to Generate 3-Manifold Triangulations

    [https://arxiv.org/abs/2611.07514](https://arxiv.org/abs/2611.07514)

    该论文首次将GPT-2风格的Transformer应用于生成三维流形的三角剖分，并通过IsoFLOP曲线分析揭示了神经缩放规律（参数缩放指数α=0.49，每个参数234个token的最优训练比例）。

    

    使用脱水签名作为编码，我们训练GPT-2风格的Transformer来生成三维流形的三角剖分。我们的主要实验每次运行约使用3 exaFLOP的计算量，涵盖了从在6000万个球面三角剖分上训练的2亿参数模型，到在11亿个球面三角剖分上训练的1100万参数模型。最优模型包含10个块、宽度为640，能以6.9%的比率生成具有各种拓扑类型的闭流形的脱水签名，其中82%为球面。为了研究我们的方法如何随规模扩展，我们在三维球面的15个四面体三角剖分上采用IsoFLOP曲线技术，计算量范围从6到3000 petaFLOP，并观察到了神经缩放行为。我们提取出参数缩放指数 $\alpha = 0.49$（[0.48, 0.50]为统计误差，±0.02为系统误差），以及训练中每个参数对应234个token的最优比例。此外，我们还展示了若干较小的实验……

    arXiv:2611.07514v1 Announce Type: cross  Abstract: Using dehydration signatures as an encoding, we train GPT-2-style transformers to generate triangulations of 3-dimensional manifolds. Our main runs each use approximately 3 exaFLOPs, spanning a 200 million parameter model trained on 60 million sphere triangulations to an 11 million parameter model trained on 1.1 billion sphere triangulations. The optimal model has 10 blocks, width 640 and generates dehydration signatures of closed manifolds of various topological types at a rate of 6.9%, 82% of which are spheres. To investigate how our method scales, we use the technique of IsoFLOP curves on 15-tetrahedron triangulations of the 3-sphere, over a compute range of 6 to 3000 petaFLOPs, and observe neural scaling behaviour. We extract a parameter scaling exponent of $\alpha = 0.49$ ($[0.48, 0.50]$ stat, $\pm 0.02$ syst), and an optimal ratio of 234 tokens per parameter for training. In addition, we present a number of smaller experiments, i
    
[^256]: 对数凹协变量的鲁棒性定律

    A Law of Robustness for Log-Concave Covariates

    [https://arxiv.org/abs/2611.03653](https://arxiv.org/abs/2611.03653)

    本文将鲁棒性定律对协变量分布的要求从高斯集中性放宽至指数集中性，证明对数凹协变量在参数网络复杂度 Q ≤ 61n 时同样满足 √(nd/p) 的 Lipschitz 下界，并刻画了 Q ≥ n 时出现的 √(n/Q) 额外损失因子。

    

    Bubeck 与 Sellke 的普适鲁棒性定律指出：用具有 p 个实参数的函数类在噪声水平以下拟合 n 个带噪样本，会迫使 Lipschitz 常数达到 √(nd/p) 量级，即平滑插值需要付出 d 倍过参数化的代价。该定律的原证明假设协变量满足高斯型（等周）集中性。本文证明指数集中性便已足够：当 Q ≤ 61n 时，同样的阈值在相同的绝对常数下依然成立，其中 Q 度量参数网络的复杂度并包含一个置信度项。在不满足该条件的情况下，该定律仍然成立，但当 Q ≥ n 时会额外出现 √(n/Q) 量级的损失因子；当 Q ≫ n 时，对某些归一化对数凹协变量而言，这种损失确实会发生。对于这些协变量，利用 Klartag 对 KLS 常数的界，可以在 Lipschitz 下界中带 √(log d) 损失得到该结果，而最近公布的 KLS 猜想证明将消除这一损失。该论证覆盖 ψ_α……（原摘要在此处截断）

    arXiv:2611.03653v2 Announce Type: replace  Abstract: Bubeck and Sellke's universal law of robustness says that fitting $n$ noisy samples below the noise level with a class of $p$ real parameters forces a Lipschitz constant of order $\sqrt{nd/p}$: smooth interpolation costs a factor $d$ of overparametrization. Its proof assumes Gaussian-type (isoperimetric) concentration of the covariates. We show that exponential concentration suffices: the same threshold, with the same absolute constant, holds when $Q\le61\,n$, where $Q$ measures parameter-net complexity and includes a confidence term. Without this condition the law still holds, with an extra factor of order $\sqrt{n/Q}$ when $Q\ge n$; for $Q\gg n$ this loss occurs for some normalized log-concave covariates. For these covariates, Klartag's bound on the KLS constant yields the result with a $\sqrt{\log d}$ loss in the Lipschitz lower bound, which a recently announced proof of the KLS conjecture removes. The argument covers $\psi_\alpha
    
[^257]: 神经网络中训练、学习、推理与强化的统一动力学

    Unified dynamics of training, learning, inference, and reinforcement in neural networks

    [https://arxiv.org/abs/2611.01345](https://arxiv.org/abs/2611.01345)

    该论文通过九项nanoGPT实验建立了训练、学习与推理间的定量关系，提出了预测更新后能力转变的直接预测器（准确率91.43%），发现重新平衡反馈可恢复被集中正确反馈侵蚀的技能，从而将三者闭合为统一的训练-学习-推理-强化动力学。

    

    通过九项nanoGPT实验，我们建立了训练-学习-推理之间的关系：已实现的更新会引发依赖于状态的有限幅度响应；学习会持续重组分布式功能支持，其中特定目标的读出边界穿越决定了能力转变；推理会调用已学习的支持而不改变已学习的状态。在第五项实验中识别出的因素产生了一个直接预测更新后能力转变的预测器，在5,088个目标上达到了91.43%的准确率和91.49%的四分类宏观召回率。我们在另外五种神经架构上验证了这些关系和预测。在第七个系统中，集中的正确反馈侵蚀了先前已掌握的技能；而重新平衡的反馈将其准确率从70.31%恢复到99.48%。将推理的后果与后续训练联系起来，使这些关系闭合为统一的训练-学习-推理-强化动力学。

    arXiv:2611.01345v2 Announce Type: replace  Abstract: Through nine nanoGPT experiments, we established training-learning-inference relations: realized updates elicit state-dependent finite-amplitude responses; learning persistently reorganizes distributed functional support, with target-specific readout-boundary crossings determining capability transitions; inference recruits learned support without changing the learned state. Factors identified in the fifth experiment yielded a direct predictor of post-update capability transitions, achieving 91.43% accuracy and 91.49% four-way macro recall across 5,088 targets. We tested these relations and prediction across five additional neural architectures. In a seventh system, concentrated correct feedback eroded previously mastered skills; rebalanced feedback restored their accuracy from 70.31% to 99.48%. Linking inference consequences to subsequent training closes these relations into unified training-learning-inference-reinforcement dynamics.
    
[^258]: 图流匹配中编辑顺序何时能保持端点耦合？

    When Can Edit Ordering Preserve Endpoint Couplings in Graph Flow Matching?

    [https://arxiv.org/abs/2610.38486](https://arxiv.org/abs/2610.38486)

    本文在泊松时钟下建立了图流匹配中端点耦合可恢复性的精确判据：源盲马尔可夫投影能达到不可避免的有限预算误差下界，当且仅当通向不同目标的轨迹不共享图状态，而通向同一目标的轨迹允许合并。

    

    流匹配通过边缘化由成对的源样本和目标样本构建的条件路径来学习生成动力学。虽然这种边缘化保持了随时间变化的分布，但它可能破坏潜在的源-目标耦合。在图编辑中，条件路径由边的添加和删除组成，其顺序可以在不改变配对端点、所需编辑、合法性约束或路径长度的情况下变化。这引出了一个基本问题：在动力学变得源盲之后，合法的编辑顺序能否保持源-目标对应关系？在常见的泊松时钟下，我们建立了端点耦合可恢复性的精确判据：源盲马尔可夫投影达到不可避免的有限预算误差下界，当且仅当与不同目标相关的轨迹不共享图状态，而通向同一目标的轨迹可以合并。

    arXiv:2610.38486v2 Announce Type: replace-cross  Abstract: Flow matching learns generative dynamics by marginalizing conditional paths constructed from paired source and target samples. While this marginalization preserves time-dependent distributions, it may destroy the underlying source--target coupling. In graph editing, conditional paths consist of edge additions and deletions, whose ordering can be varied without changing the paired endpoints, required edits, legality constraints, or path lengths. This raises a fundamental question: can legal edit ordering preserve source--target correspondence after the dynamics become source-blind? Under a common Poisson clock, we establish an exact criterion for endpoint coupling recoverability: the source-blind Markov projection attains the unavoidable finite-budget error floor if and only if trajectories associated with distinct targets do not share graph states, while trajectories leading to the same target may merge. Building on this charac
    
[^259]: 逼近族与去噪得分匹配的统计效率

    Approximation Families and the Statistical Efficiency of Denoising Score Matching

    [https://arxiv.org/abs/2610.36205](https://arxiv.org/abs/2610.36205)

    该论文证明了在 Ornstein-Uhlenbeck 流下对非高斯分布进行多项式得分匹配时，得分估计方差会沿多项式次数的某个子序列指数增长，且通过扩散半群平均损失（OISM）虽能降低每一固定次数的方差，却无法在足够小的时间消除这种指数不稳定性。

    

    我们研究了在由前向扩散过程的无穷小生成元的特征函数梯度所生成的有限维逼近空间上进行的得分匹配。我们比较了一维 Ornstein-Uhlenbeck 流下的多项式逼近与环面上热流下的三角多项式逼近。在 Ornstein-Uhlenbeck 设定中，我们证明：对于每一个与标准高斯分布一致可比的非高斯初始分布，渐近得分估计方差会沿多项式次数的某个子序列呈指数增长。将得分匹配损失在扩散半群下取平均——我们称之为算子信息得分匹配——可以在每个固定次数下降低方差，但在足够小的时间处并不能消除这种指数不稳定性。一个局部极小极大下界表明，当估计得分的多项式投影而非完整得分时，同样会出现这种对高次数的依赖。

    arXiv:2610.36205v1 Announce Type: new  Abstract: We study score matching over finite-dimensional approximation spaces generated by gradients of eigenfunctions of the infinitesimal generator of a forward diffusion. We compare polynomial approximation under one-dimensional Ornstein-Uhlenbeck flow with trigonometric-polynomial approximation under heat flow on the torus. In the Ornstein-Uhlenbeck setting, we show that for every non-Gaussian initial distribution uniformly comparable to the standard Gaussian, the asymptotic score-estimation variance grows exponentially along a subsequence of polynomial degrees. Averaging the score-matching loss under the diffusion semigroup, which we call operator-informed score matching (OISM), reduces the variance at each fixed degree but does not eliminate this exponential instability at sufficiently small times. A local minimax lower bound shows that the same high-degree dependence arises when estimating the polynomial projection of the score, rather tha
    
[^260]: 基于多步转移预测的强化学习：一种贝尔曼理论

    Reinforcement Learning with Multi-Step Transition Predictions: A Bellman Theory

    [https://arxiv.org/abs/2610.32887](https://arxiv.org/abs/2610.32887)

    该论文提出块反馈协议下的贝叶斯贝尔曼方程理论，揭示多步转移预测的价值源于递归改变贝尔曼展开中最大化与期望的顺序，从而无需状态空间指数级扩展即可量化预测信息对强化学习的增益。

    

    对未来转移实现的多步预测可以改进强化学习，但其价值仍难以量化。直接将这些预测纳入状态可能导致状态空间呈指数级增长，使得直接动态规划在计算上代价高昂。我们在块反馈协议下研究折扣有限马尔可夫决策过程（MDP）：在每个K周期块的开始，决策者观察到针对部分动作的K步概率转移预测，并在块内根据观察到的状态调整决策。我们证明最优值在原始状态空间上满足一个贝叶斯贝尔曼方程。这一表示揭示了预测信息通过递归地改变贝尔曼展开中最大化与期望的局部顺序来创造价值。我们通过贝尔曼-詹森分析将这一效应形式化，并量化了预测时域、预测误差、动作覆盖范围等因素的影响。

    arXiv:2610.32887v1 Announce Type: new  Abstract: Multi-step predictions of future transition realizations can improve reinforcement learning, but their value remains difficult to quantify. Directly including these predictions in the state can lead to exponential state-space growth, making direct dynamic programming computationally expensive. We study discounted finite MDPs under a block-feedback protocol: at the start of each K-period block, the decision maker observes $K$-step probabilistic transition predictions for a subset of actions and adapts decisions to observed states within the block. We show that the optimal value satisfies a Bayesian Bellman equation on the original state space. This representation reveals that predictive information creates value by recursively changing the local order of maximization and expectation in the Bellman expansion. We formalize this effect through a Bellman--Jensen analysis and quantify the effects of prediction horizon, error, action coverage, 
    
[^261]: Kolibri：位于帕累托前沿的欧洲主权大模型

    Kolibri: A Sovereign European Model on the Pareto Frontier

    [https://arxiv.org/abs/2610.31945](https://arxiv.org/abs/2610.31945)

    Kolibri是一个总参数78.1B、激活参数仅3.46B的英德双语开源混合专家模型，通过完全自主掌控的数据与训练流程实现德语占比超20%（含2T自建德语token）的训练，在帕累托前沿上实现了面向主权化部署的高效性能。

    

    本报告介绍了Kolibri，一个英德双语的混合专家transformer模型，总参数量为78.1B，每个token激活3.46B参数，以Apache 2.0许可证开源发布。我们构建Kolibri的目的是实现主权化和专业化部署，特别关注德语以及公共管理、工业和航空航天等受监管领域。为支持这些应用场景，我们掌控了完整的模型开发流程，包括数据、架构、训练基础设施、后训练和评估。我们在24T token上对Kolibri进行训练，涵盖预训练、中期训练和长上下文扩展，其中德语按字节数计算占数据组合的20%以上。为达到这一比例，我们通过自建数据管道从网络整理并合成生成了超过2T的德语token，以补充德语数据集。后训练阶段将在精选的德语和英语数据上进行监督微调与……（摘要原文不完整）

    arXiv:2610.31945v1 Announce Type: cross  Abstract: This report introduces Kolibri, an English-German mixture-of-experts transformer with 78.1B total parameters and 3.46B active parameters per token, released as open weights under the Apache 2.0 licence. We built Kolibri for sovereign and specialised deployment, with a particular focus on German and on regulated domains such as public administration, industry, and aerospace. To support these settings, we control the full model-development process, including data, architecture, training infrastructure, post-training, and evaluation.   We train Kolibri on 24T tokens across pre-training, mid-training, and long-context extension, with German accounting for more than 20% of the data mix by bytes. To reach this share, we complement German datasets with more than 2T German tokens that we curate from the web with our own pipeline and generate synthetically. Post-training combines supervised fine-tuning on curated German and English data with re
    
[^262]: 一路"Loopholing"到底：基于纯自条件化的语言建模

    Loopholing All the Way: Language Modeling with pure Self-Conditioning

    [https://arxiv.org/abs/2610.30068](https://arxiv.org/abs/2610.30068)

    提出LAW方法，将自条件化从辅助技巧提升为连续生成模型的核心机制，通过在去噪步骤间传播期望嵌入并在最后一次性解码，在数独、迷宫和GSM8K等任务上超越了现有的离散与连续扩散语言模型。

    

    近期的扩散语言模型（DLMs）使用自条件化（Self-Conditioning, SC），即Loopholing，来提升性能。虽然SC传统上被视为一种辅助性启发式技巧，但其实证上的成功引出了一个问题：能否构建一个完全基于自条件化的连续生成模型？我们给出了肯定的回答，提出了LAW（"Loopholing All the Way"，即"一路Loopholing到底"），该方法将去噪器预测下的期望嵌入在多个步骤之间进行传播，并在最后一次性解码所有token。在数独（Sudoku）任务上，LAW优于以往包括Loopholing离散扩散模型在内的离散和连续扩散模型。在迷宫（Maze）任务上，LAW在2到64次函数评估（NFE）范围内准确率最高。在TinyGSM上训练并以温度1、1024次NFE采样后，LAW解决了42.2%的GSM8K问题，而均匀Loopholing离散扩散模型仅为34.5%。此外，使用LAW微调预训练的均匀扩散模型（Duo）可将其准确率从17.2%提升至48.1%。最后，在OpenWebTe

    arXiv:2610.30068v1 Announce Type: new  Abstract: Recent Diffusion Language Models (DLMs) use Self-Conditioning (SC), or Loopholing, to improve their performance. While SC is traditionally seen as an auxiliary heuristic, its empirical success raises the question: can a continuous generative model be based purely on Self-Conditioning? We answer affirmatively with LAW (``Loopholing All the Way''), which propagates the Expected Embedding under the denoiser's prediction across steps, decoding the tokens once, at the end. On Sudoku, LAW outperforms previous Discrete and Continuous Diffusion Models, including Loopholing Discrete Diffusion. On Maze, LAW is the most accurate from 2 to 64 NFE. After training on TinyGSM and sampling at temperature 1 with 1024 NFE, LAW solves 42.2% of GSM8K problems against 34.5% for uniform Loopholing Discrete Diffusion. Additionally, fine-tuning a pre-trained Uniform Diffusion Model (Duo) with LAW increases its accuracy from 17.2% to 48.1%. Finally, on OpenWebTe
    
[^263]: 相同频谱，更难的一阶训练：单比特与多比特重复上传电路中的相位锁定

    Same Spectrum, Harder First-Order Training: Phase-Locking in Single- versus Multi-Qubit Re-Uploading Circuits

    [https://arxiv.org/abs/2610.21778](https://arxiv.org/abs/2610.21778)

    单比特重复上传电路虽与多比特电路在相同编码预算下具有同等的傅里叶表达能力，但因布洛赫球约束产生的“相位锁定”使其切方向至多只有 $2E+2$ 个（远少于双比特对照电路的 $6E+6$ 个），导致一阶训练明显更困难。

    

    角度编码的变分量子电路实现的是截断傅里叶级数。对于一维输入，单比特重复上传（串行）电路能够表示具有相同编码预算 $E$ 的多比特电路所能表示的所有函数；我们发现在一阶训练中，这种“以宽度换深度”的交换并非没有代价。由于串行电路的状态生活在布洛赫球上，其所有参数在每个输入点只能沿一个复数方向移动状态，我们将这一现象称为“相位锁定”（phase-locking）。我们证明这不会损失任何傅里叶方向，但也没有富余的方向：无论参数有多少，串行电路至多只有 $2E+2$ 个切方向，仅比其 $2E+1$ 个傅里叶系数所需的多一个，而具有相同编码预算和模型类的双比特对照电路通常至少拥有 $6E+6$ 个切方向。训练代价正是相对于该对照来衡量的，即在100次运行中在给定预算内达到最优值的次数……

    arXiv:2610.21778v1 Announce Type: cross  Abstract: Angle-encoded variational quantum circuits implement truncated Fourier series. For one-dimensional inputs, a single-qubit re-uploading (serial) circuit represents every function that a multi-qubit circuit with the same encoding budget $E$ can; we find that this exchange of width for depth is not free in first-order training. Because its state lives on the Bloch sphere, all parameters of the serial circuit move the state, at each input, along one complex direction, which we call \emph{phase-locking}. We prove that this costs no Fourier direction but leaves no direction to spare: however many parameters it has, the serial circuit has at most $2E+2$ tangent directions, one more than its $2E+1$ Fourier coefficients need, while a two-qubit control with the same encoding budget and model class generically has at least $6E+6$. The cost in training is measured against this control, as the number of runs out of 100 that reach the optimum within
    
[^264]: 基于加权中位数的假设选择

    Hypothesis Selection via Weighted Medians

    [https://arxiv.org/abs/2610.20375](https://arxiv.org/abs/2610.20375)

    本文提出了一种基于加权中位数的假设选择算法，在达到最优近似因子和样本复杂度的同时，将运行时间对失败概率的依赖从多项式级改进为对数级。

    

    给定 n 个分布（假设）$\mathcal H=\{H_1,\ldots,H_n\}$ 以及来自未知目标分布 P 的样本，适当假设选择旨在找到一个分布，使其与 P 的总变差距离接近已知分布中可达到的最佳水平。我们提出了一种算法，该算法使用 $O(\varepsilon^{-2}\log(n/\delta))$ 个目标样本，运行时间为 $O(n\varepsilon^{-2}\log(n/\delta))$，以至少 $1-\delta$ 的概率返回满足 $d_\mathrm{TV}(P,H_{\hat i})\leq 3\min_{i\in[n]}d_\mathrm{TV}(P,H_i)+\varepsilon$ 的 $H_{\hat i}$。该算法达到了最优的近似因子和样本复杂度。该算法的运行时间将 Aamand、Aliakbarpour、Chen 和 Silwal（COLT 2026）的最先进界限 $\tilde{O}(n\varepsilon^{-2}\delta^{-1})$ 中对失败概率的依赖从多项式级改进为对数级，从而回答了他们提出的问题 2。

    arXiv:2610.20375v1 Announce Type: cross  Abstract: Given $n$ distributions (hypotheses) $\mathcal H=\{H_1,\ldots,H_n\}$ and samples from an unknown target distribution $P$, proper hypothesis selection seeks a distribution whose total variation distance to $P$ is close to the best achievable within the known distributions. We give an algorithm that, using $O(\varepsilon^{-2}\log(n/\delta))$ target samples, running in $O(n\varepsilon^{-2}\log(n/\delta))$ time, with probability at least $1-\delta$, returns $H_{\hat i}$ satisfying $d_\mathrm{TV}(P,H_{\hat i})\leq 3\min_{i\in[n]}d_\mathrm{TV}(P,H_i)+\varepsilon.$ The algorithm achieves the optimal approximation factor and sample complexity. The running time improves the dependence on the failure probability from polynomial to logarithmic in the state-of-the-art bound $\tilde{O}(n\varepsilon^{-2}\delta^{-1})$ of Aamand, Aliakbarpour, Chen, and Silwal (COLT 2026), thereby answering their Question~2.
    
[^265]: MAEM：通过无重放、容量控制的动态专家混合来缓解类增量图学习中的近期偏差

    MAEM: Mitigating Recency Bias via a Replay-Free, Capacity-Controlled Dynamic Mixture of Experts for Class-Incremental Graph Learning

    [https://arxiv.org/abs/2610.20238](https://arxiv.org/abs/2610.20238)

    提出MAEM框架，通过为每个新会话训练并冻结专用专家、以无重放且容量受控的动态专家混合方式进行路由，从而在无需任务标识的情况下缓解类增量图学习中的近期偏差与灾难性遗忘。

    

    图神经网络在图结构数据上表现出色，但当类别按顺序依次到达时会遭受灾难性遗忘。在类增量图学习中，预测结果往往由最近学习的类别主导，从而产生严重的近期偏差。动态扩展方法可以将知识在不同会话间隔离，但许多方法假设的是任务增量设置，在测试时需要任务标识来选择分支或输出头——而这一信息在类增量学习中是无法获得的。可学习的路由器提供了一种替代方案，但在新数据上持续微调路由器可能使路由偏向最近添加的组件。我们提出了MAEM，一个面向类增量图学习的无重放、容量控制的动态专家混合框架。MAEM使用简化图卷积（SGC）构建节点表示，并为每个新会话训练一个专用专家，随后将其冻结以保护已有知识。对于无需任务ID的路由机制……（摘要原文在此处截断）

    arXiv:2610.20238v1 Announce Type: new  Abstract: Graph Neural Networks (GNNs) excel on graph-structured data but suffer catastrophic forgetting when classes arrive sequentially. In class-incremental graph learning, predictions are often dominated by recently learned classes, causing severe recency bias. Dynamic expansion can isolate knowledge across sessions, but many methods assume task-incremental settings and require task identities at test time to select branches or heads---information unavailable in class-incremental learning. Learnable routers offer an alternative, yet continual fine-tuning the router on new data can bias routing toward recent components. We propose MAEM, a replay-free, capacity-controlled dynamic mixture-of-experts framework for class-incremental graph learning. MAEM builds representations with Simplified Graph Convolution (SGC) and trains a dedicated expert for each new session, then freezes it to protect prior knowledge. For routing without task IDs or a share
    
[^266]: 论自然语言自编码器的可监控性：识别与判别

    On the Monitorability of Natural Language Autoencoders: Identification vs Discrimination

    [https://arxiv.org/abs/2610.18727](https://arxiv.org/abs/2610.18727)

    论文将自然语言自编码器的训练与监督部署形式化为两种不同的指称博弈，并指出二者之间的差距导致其解释虽能识别对应的激活，却难以让人类监控者从多个近似叙述中辨别出真实的那一个。

    

    自然语言自编码器（NLA）被提出作为语言模型的监督工具：激活言语化器（AV）为激活向量撰写英文解释，而激活重构器（AR）将解释映射回向量。它们在监督中的价值取决于人类监控者在给定AV解释的情况下，能否将一段对激活的真实叙述与虚假叙述区分开来。我们将NLA的训练与NLA监督部署形式化为源自涌现通信领域的两种不同的指称博弈：训练是一种生成式指称博弈，而监督是一种判别式的、多模态的、部分可观测的指称博弈，该博弈在受监控语言模型的激活与真实描述它们的叙述之间的多对多关系上展开。这两种博弈之间的差距预示着AV的解释将能够识别其所描述的是哪个激活，却无法将其真实叙述与紧密匹配的叙述区分开来。

    arXiv:2610.18727v2 Announce Type: replace-cross  Abstract: Natural Language Autoencoders (NLAs) are proposed as oversight tools for language models: an Activation Verbaliser (AV) writes an English explanation of an activation vector, and an Activation Reconstructor (AR) maps the explanation back to a vector. Their value for oversight depends on a human monitor being able to tell a true account of an activation from a false one, given the AV's explanation. We formalise NLA training and NLA oversight deployment as two different referential games from Emergent Communication: training is a generative referential game, while oversight is a discriminative, multi-modal, partially-observable referential game played over a many-to-many relation between the monitored language model's activations and the accounts that are true of them. The gap between the two games predicts that AV's explanations will identify which activation they describe without discriminating its true account from closely mat
    
[^267]: 基于强化学习将大语言模型解释校准至人类决策

    Calibrating LLM Explanations to Human Decisions with Reinforcement Learning

    [https://arxiv.org/abs/2610.17306](https://arxiv.org/abs/2610.17306)

    本文提出HD-RL强化学习框架，通过校准人类决策模拟器并结合代理奖励模型来优化LLM生成的解释，使其真正提升人类在AI文本检测等任务中的决策质量，而非仅仅优化模型自身性能或人类偏好。

    

    LLM输出的解释被认为是使模型行为清晰可理解的重要方式，能够帮助人类用户在下游任务中做出良好的决策。然而，现有的默认训练方法在改进解释时，针对的是模型的任务性能或人类偏好，而非人类的决策质量。为了弥合这一差距，我们提出了HD-RL，一个用于优化LLM解释以支持人类决策的强化学习框架。我们的方法基于观察到的人类决策数据校准一个人类决策模拟器，并通过代理奖励模型来优化LLM，使其生成能帮助人们做出良好决策的解释。我们主要将该框架应用于AI生成文本检测。在初始数据收集阶段，我们观察到，虽然LLM本身具有强大的自主检测能力，但它们为用户生成的解释却只能带来接近随机水平的人类判断准确率（51.3%）。通过将HD-RL框架应用于开源模型……（摘要在此处截断）

    arXiv:2610.17306v3 Announce Type: replace-cross  Abstract: Explanations of LLM outputs are considered an important way to make model behavior legible, helping human users make good decisions on downstream tasks. However, default training approaches for improving explanations target model task performance or human preference rather than human decision quality. To bridge this gap, we introduce HD-RL, a reinforcement learning framework for optimizing LLM explanations for human decision making. Our approach calibrates a human decision simulator on observed human decisions, applying a proxy reward model to optimize the LLM to generate explanations that help people to make good decisions. We apply this framework mainly to AI-generated text detection. In our initial data collection phase, we observed that while LLMs possess strong autonomous detection capabilities, the explanations they generate for users yield near-random human accuracy (51.3\%). By applying the HD-RL framework to the open-s
    
[^268]: 学习设计符号回归求解器：面向符号回归的智能体框架优化

    Learning to Design SR Solvers: Harness Optimization for Symbolic Regression

    [https://arxiv.org/abs/2610.16966](https://arxiv.org/abs/2610.16966)

    提出HarnessSR框架，将符号回归智能体的框架本身作为优化目标，通过联合优化提示词与工作流来构建可复用的符号回归智能体，并支持多种方程发现机制。

    

    符号回归（SR）旨在寻找能够解释观测数据的显式方程，近期的方法越来越多地采用大语言模型（LLM）和智能体来进行方程发现。然而，这些系统通常依赖人工设计的工作流和提示词。我们认为，符号回归智能体的框架本身应当作为一个优化目标：其设计决定了搜索先验，以及数值反馈如何引导后续的方程精炼。因此，我们提出了HarnessSR，一个通过联合优化提示词与工作流来构建可复用符号回归智能体的框架。在框架优化和智能体执行过程中，HarnessSR通过工具专用接口支持PySR或基于LLM的方程生成器，使框架能够针对不同的方程发现机制优化搜索引导。HarnessSR首先在基础工作流中通过方程发现反馈来优化角色提示词，然后联合搜索提示词分配方案……

    arXiv:2610.16966v3 Announce Type: replace  Abstract: Symbolic regression (SR) seeks explicit equations that explain observed data, and recent methods increasingly employ large language models (LLMs) and agents for equation discovery. However, these systems typically rely on manually designed workflows and prompts. We argue that the SR agent harness should itself be an optimization target: its design shapes search priors and how numerical feedback guides subsequent equation refinement. We therefore propose HarnessSR, a framework for jointly optimizing prompts and workflows to construct reusable SR agents. During both harness optimization and agent execution, HarnessSR supports either PySR or an LLM-based equation generator through tool-specific interfaces, allowing the framework to optimize search guidance for different equation-discovery mechanisms. HarnessSR first optimizes role prompts through equation-discovery feedback in basic workflows, then jointly searches prompt assignments an
    
[^269]: 基于多任务QLoRA的社交媒体可解释自杀风险评估

    Explainable Suicide Risk Assessment on Social Media with Multi-Task QLoRA

    [https://arxiv.org/abs/2610.00610](https://arxiv.org/abs/2610.00610)

    该论文提出一种基于QLoRA微调Qwen2.5-Instruct模型的多任务系统，同时完成社交媒体自杀风险评估中的风险等级分类、证据短语提取和多标签风险与保护因素识别三项任务，并通过多模型概率平均、交叉折共识等定制化聚合策略实现可解释的风险评估。

    

    可解释的自杀风险评估要求模型不仅能够估计风险严重程度，还需要识别支持性语言以及帖子中表达的风险因素和保护因素。我们提出了面向IEEE BigData 2026杯“社交媒体可解释自杀风险评估”竞赛的系统，该系统解决三个任务：风险等级分类、证据短语提取和多标签因素识别。我们的方法采用量化低秩适应（QLoRA）和答案掩码的因果语言模型目标对Qwen2.5-Instruct模型进行微调。在风险分类任务上，我们对所有三个任务进行联合训练；在证据提取上，对任务1a和1b进行联合训练；对于因素识别，则单独对任务2进行适配。我们还针对每种输出定制了聚合策略：对32B和72B模型的风险等级概率取平均值，通过交叉折共识合并证据短语，并通过（校准）特定因素的决策。

    arXiv:2610.00610v1 Announce Type: cross  Abstract: Explainable suicide-risk assessment requires models not only to estimate risk severity, but also to identify supporting language and the risk and protective factors expressed in a post. We present our system for the IEEE BigData 2026 Cup on Explainable Suicide Risk Assessment on Social Media, which addresses three tasks: risk-level classification, evidence phrase extraction, and multi-label factor identification. Our approach adapts Qwen2.5-Instruct models using quantized low-rank adaptation (QLoRA) and an answer-masked causal language-model objective. We jointly train across all three tasks for risk classification, jointly train on Tasks~1a and 1b for evidence extraction, and adapt Task~2 separately for factor identification. We also tailor aggregation to each output: we average risk-level probabilities from the 32B and 72B models, combine evidence phrases through cross-fold consensus, and calibrate factor-specific decisions through r
    
[^270]: 多智能体系统中潜在通信的安全性

    Safety of Latent Communication in Multi-Agent Systems

    [https://arxiv.org/abs/2609.39788](https://arxiv.org/abs/2609.39788)

    多智能体系统的潜在通信链路即使经过良性训练也会增加有害合规性，攻击者可通过投毒或强化学习攻击进一步放大这一安全风险。

    

    潜在通信使多智能体系统能够直接在内部表示空间中交换信息，从而降低了基于文本的通信在token、计算和延迟方面的开销。为此，研究者引入了轻量级可训练链路，将发送方的表示映射到接收方的输入空间。在这项工作中，我们表明即使是良性的链路训练，也会在底层安全对齐的智能体保持不变的情况下，相对于基于文本的通信增加有害合规性。攻击者可以通过在有害的查询-响应对上优化链路，或在原本良性的训练数据中投毒来放大这种效应。我们进一步开发了一种强化学习攻击，在奖励良性任务性能的同时奖励有害合规性，而无需有害的目标响应。在三种通信拓扑和四个安全基准测试中，该攻击将平均有害合规性得分从良性训练情况下的27.9显著提升。

    arXiv:2609.39788v1 Announce Type: new  Abstract: Latent communication enables multi-agent systems to exchange information directly in internal representation space, reducing the token, computation, and latency overhead of text-based communication. To this end, lightweight trainable links are introduced to map the sender's representations into the receiver's input space. In this work, we show that even benign link training can increase harmful compliance relative to text-based communication while the underlying safety-aligned agents remain unchanged. An attacker can amplify this effect by optimizing the links on harmful query--response pairs or poisoning otherwise benign training data. We further develop a reinforcement-learning attack that rewards harmful compliance alongside benign task performance without requiring harmful target responses. Across three communication topologies and four safety benchmarks, this attack raises the mean harmful-compliance score from 27.9 with benignly tr
    
[^271]: 主成分回归在线性回归中优于所有单调谱滤波器

    Principal Component Regression Dominates all Monotone Spectral Filters for Linear Regression

    [https://arxiv.org/abs/2609.39440](https://arxiv.org/abs/2609.39440)

    本文证明经过最优调参的主成分回归（PCR）在逐实例有限样本风险意义下优于包括梯度下降和岭回归在内的所有单调谱滤波器，从而在单调滤波器类中达到最优且可容许。

    

    我们比较了线性回归中单调谱滤波器的逐实例有限样本风险，这是一类广泛的估计器，包括主成分回归（PCR）、梯度下降（GD）和岭回归。我们证明PCR优于所有单调谱滤波器：与任何此类滤波器相比，经过最优调参的PCR的风险在所有问题上都不会大过对方一个常数因子。此外，如果该滤波器与阶梯函数分离（例如GD和岭回归），则这种优势是强的：存在某些问题实例，使得PCR的风险在样本量依赖性上比它们小一个多项式因子。我们的比较结果表明PCR在单调滤波器中是最优的，因而是可容许的，这显著扩展了Wu等人（2026）关于GD强优于岭回归的结果。从技术角度来看，我们为一般谱滤波器建立了新的上界和下界，当特化到岭回归等情形时这些界在逐实例意义上是紧的。

    arXiv:2609.39440v1 Announce Type: new  Abstract: We compare the instance-wise, finite-sample risks of monotone spectral filters for linear regression, a broad class of estimators including principal component regression (PCR), gradient descent (GD), and ridge regression. We show that PCR dominates all monotone spectral filters: compared to any such filter, the risk of optimally tuned PCR is no bigger by a constant factor for all problems. Furthermore, the dominance is strong if the filter is separated from step functions (e.g., GD and ridge): there exist problem instances for which the risk of PCR is smaller by a polynomial factor in sample size dependence. Our comparison results show that PCR is optimal and thus admissible among monotone filters, significantly extending Wu et al. (2026)'s result that GD strongly dominates ridge. From a technical perspective, we establish new upper and lower bounds for general spectral filters, which are instance-wise sharp when specialized to ridge or
    
[^272]: RL-PaO：不确定性决策中将预测作为动作的方法

    RL-PaO: Prediction as Action in Decision Making under Uncertainty

    [https://arxiv.org/abs/2609.37065](https://arxiv.org/abs/2609.37065)

    RL-PaO将预测视为强化学习中的动作，通过把预测误差与实际决策成本显式对齐，在无需对黑箱优化求解器求导的情况下，在日前能源调度中实现了约10%的成本降低。

    

    不确定性下的决策通常依赖于预测得到的参数，然而预测的准确性并不必然带来良好的运营决策。要使预测与下游优化对齐，需要从这些预测所引发的决策后果中学习。我们提出了RL-PaO，这是一个将系统建模、优化与决策执行整合到单一环境中的强化学习框架。由此构建出一个马尔可夫决策过程，其中预测被视为动作：预测改变环境，产生后续的上下文与奖励，从而显式地将预测误差与实际成本对齐，并且学习最优策略无需对黑箱求解器进行求导。我们使用真实历史数据在日前能源调度任务上评估了RL-PaO。在测试年度，RL-PaO在非神谕基线方法中取得了最低的年度总成本，平均实现了约10%的成本降低。

    arXiv:2609.37065v1 Announce Type: new  Abstract: Decision-making under uncertainty often relies on predicted parameters, yet accurate prediction does not necessarily lead to good operational decisions. Aligning prediction with downstream optimization requires learning from the consequences of the decisions those predictions induce. We introduce RL-PaO, a reinforcement learning framework that integrates system formulation, optimization, and decision execution into a single environment. This yields a Markov decision process in which prediction is regarded as action: it shifts the environment to produce subsequent context and reward that explicitly aligns prediction error with realized cost, and learning the optimal policy does not require differentiating through the black-box solver. We evaluate RL-PaO on day-ahead energy scheduling using real historical data. On the test year, RL-PaO achieves the lowest annual cost among the non-oracle baselines, achieving on average $10\%$ cost reducti
    
[^273]: 长时程扩展：停滞预测何时，余量预测多少

    Long-Horizon Scaling: Stalls Predict When, Headroom Predicts How Much

    [https://arxiv.org/abs/2609.35236](https://arxiv.org/abs/2609.35236)

    本论文通过分析七个模型的665次AutoLab运行和九个模型的1,517次FrontierSWE运行，发现长时程智能体运行中的“停顿期”可预测下一步是否会出现新的最优成绩（即何时值得重启），而“余量”（当前最佳得分与任务参考值的差距）可预测下一步提升的幅度，从而为智能体运行的停止与重启决策提供了依据。

    

    当长时程智能体停滞或提前退出时，其运行框架应该继续运行、重启还是停止？我们研究了来自七个模型的665次AutoLab运行，以及来自九个模型的1,517次公开FrontierSWE运行（其中724次具有完整的评分记录）。在AutoLab上，66%的运行以智能体主动停止而告终；而在FrontierSWE上，77%的运行在截止期限之前结束。在回放实验中，在智能体退出时重启运行，在相同的声明预算下可分别带来4.4分和3.5分的提升。而在相同的智能体运行时间下，在停顿期之后重启的效果并不优于经过调优的基线。通过比较同一模型在同一任务上、相同经过时间下的不同随机种子，我们发现停顿期会降低下一步产生新最优成绩的机会，而余量——即运行的最佳得分与任务参考值之间的差距——则能预测下一步增益的大小。智能体的停止行为与最新提交结果的关联，比这两个信号中的任何一个都更为紧密。一个最优停止模型表明，在其假设条件下，余量决定……（摘要原文在此处截断）

    arXiv:2609.35236v2 Announce Type: replace  Abstract: When a long-horizon agent stalls or quits early, should its harness continue the run, restart it, or stop? We study 665 AutoLab runs from seven models and 1,517 public FrontierSWE runs from nine models (724 with complete grade records). On AutoLab, 66% of runs end because the agent stops, and on FrontierSWE, 77% end before the deadline. In replay, restarting when an agent quits adds 4.4 and 3.5 points, respectively, at the same declared budget. Restarting after a dry spell does no better than tuned baselines at equal agent time. Comparing seeds of the same model on the same task at the same elapsed time, we find that a dry spell lowers the chance of a new best in the next step, while headroom, the gap between the run's best score and a task reference, predicts the size of the next gain. Agent stops track the latest submission more closely than either signal. An optimal-stopping model shows that under its assumptions, headroom determi
    
[^274]: QuantForge：面向MXFP4训练后量化的残差分解发现方法

    QuantForge: Discovering Residual Decompositions for MXFP4 Post-Training Quantization

    [https://arxiv.org/abs/2609.34680](https://arxiv.org/abs/2609.34680)

    QuantForge利用配对的BF16-MXFP4孪生模型进行反事实对照与运行时验证，引导LLM程序搜索自动发现MXFP4 W4A4训练后量化的残差分解方案，最终发现了更优的HiRes量化器。

    

    为严格的4比特MXFP4（W4A4）设计训练后量化（PTQ）算法非常困难，因为误差会在权重、激活值和连续阶段之间相互影响：改善某一步往往会改变后续步骤需要纠正的内容。LLM程序搜索可以将这种多阶段量化器作为代码进行探索，然而仅以困惑度作为评分标准会掩盖某次修改为何有帮助或有害。与黑盒搜索不同，PTQ过程中始终可以让原始BF16模型与量化模型在同一校准数据上逐层并行运行。我们提出QuantForge，利用这种配对的BF16-MXFP4孪生模型来引导发现：它运行局部反事实对照来分离相互竞争的解释，通过运行时检查验证下一次代码修改确实针对每个发现，并在每个阶段完成后重新测量剩余误差。以GPTQ为种子，QuantForge发现了HiRes量化器，它统一了几何整形、感知已安装权重的激活编码与序列化……

    arXiv:2609.34680v3 Announce Type: replace  Abstract: Designing post-training quantization (PTQ) algorithms for strict 4-bit MXFP4 (W4A4) is difficult because errors interact across weights, activations, and consecutive stages: improving one step often shifts what later steps must correct. LLM program search can explore such multi-stage quantizers as code, yet scoring candidates only by perplexity hides why an edit helped or hurt. Unlike black-box search, however, PTQ always has the original BF16 model running layer-for-layer alongside the quantized model on the same calibration data. We introduce QuantForge, which uses this paired BF16-MXFP4 twin to guide discovery: it runs local counterfactual controls to separate competing explanations, verifies with runtime checks that the next code edit acts on each finding, and remeasures the remaining error after each stage. Seeded from GPTQ, QuantForge discovers HiRes, uniting geometric shaping, installed-weight-aware activation coding, and sequ
    
[^275]: 安全得分匹配：基于哈密顿-雅可比可达性的扩散策略用于在线安全强化学习

    Safe Score Matching: Diffusion Policies with Hamilton-Jacobi Reachability for Online Safe Reinforcement Learning

    [https://arxiv.org/abs/2609.33337](https://arxiv.org/abs/2609.33337)

    该论文提出将哈密顿-雅可比可达性与扩散策略相结合的安全得分匹配方法，以应对硬状态级安全约束导致的多模态目标动作分布问题，避免传统高斯或确定性执行器坍缩到次优模式。

    

    在线安全强化学习（RL）旨在寻找在满足安全约束的同时最大化奖励的策略。安全强化学习中一个流行的研究方向是将安全性放松为软性的期望代价约束，并通过原始-对偶拉格朗日更新来求解由此产生的约束马尔可夫决策过程，但这种方法只能在平均意义上保证安全性。为了解决这一局限性，研究者引入了硬性的状态级约束，并通常通过哈密顿-雅可比（HJ）可达性分析来实施这些约束。然而，这类约束需要在可行域和不可行域中求解不同的目标：在可行域中进行奖励最大化，在不可行域中向可行域恢复。由此产生的目标动作分布本质上是多模态的，这种结构对现有基于HJ的安全强化学习中使用的高斯或确定性执行器构成了根本性挑战，这些执行器往往会坍缩到次优模式上。扩散策略提供了所需的表达能力来（摘要在此处截断）

    arXiv:2609.33337v2 Announce Type: replace  Abstract: Online safe reinforcement learning (RL) seeks policies that maximize reward while satisfying safety constraints. A popular line of research in safe RL relaxes safety to a soft expected-cost constraint and solves the resulting Constrained Markov Decision Process via primal-dual Lagrangian updates that only enforce safety on average. To address this limitation, hard, state-wise constraints are introduced and often imposed through Hamilton-Jacobi (HJ) reachability. Yet such constraints require solving different objectives in the feasible and infeasible regions: reward maximization in the former, recovery toward the feasible regions in the latter. The resulting target action distributions are inherently multimodal, and this structure poses a fundamental challenge for the Gaussian or deterministic actors used in existing HJ-based safe RL, which often collapse onto suboptimal modes. Diffusion policies provide the expressiveness needed to r
    
[^276]: 随机性对机器学习中Rashomon效应的影响

    The Impact of Stochasticity on the Rashomon Effect in Machine Learning

    [https://arxiv.org/abs/2609.32934](https://arxiv.org/abs/2609.32934)

    本文从解空间多样性、预测多样性和决策依据多样性三个互补维度，实证研究了不同的训练随机性来源（如权重初始化等）对机器学习中Rashomon效应表现出的相似或不同的影响。

    

    神经网络训练本质上是随机的，诸如权重初始化等因素会导致即使预测性能相当，所得到的模型也彼此不同。这一现象通常与Rashomon效应相关联，该效应描述的是同一任务存在多个近乎最优的模型。尽管Rashomon效应受到了越来越多的关注，但不同的训练随机性来源对其各种表现形式的影响是相似还是不同，目前仍不清楚。在本工作中，我们从三个互补的维度对Rashomon现象进行了实证研究：解空间多样性、预测多样性和决策依据多样性。这些维度分别通过经验Rashomon集的大小、预测模糊性以及可解释人工智能（XAI）归因图之间的一致性来量化。通过独立控制三种标准的随机性来源，即权重初始化……（原文摘要在此处截断）

    arXiv:2609.32934v2 Announce Type: replace  Abstract: Neural network training is inherently stochastic, with factors such as weight initialization leading to distinct models despite comparable predictive performance. This phenomenon is commonly associated with the Rashomon effect, which describes the existence of multiple near-optimal models for the same task. Although the Rashomon effect has received increasing attention, it remains unclear whether different sources of training stochasticity contribute similarly or differently to its manifestations. In this work, we present an empirical study of the Rashomon phenomenon along three complementary dimensions: solution-space multiplicity, predictive multiplicity, and decision-basis multiplicity. These dimensions are quantified through the size of the empirical Rashomon set, predictive ambiguity, and agreement between XAI attribution maps, respectively. By independently controlling three standard sources of stochasticity, namely weight init
    
[^277]: 大型强子对撞机上快速而精确的学习型带电粒子轨迹回归

    Fast and Precise Learned Charged-Particle Trajectory Regression at the Large Hadron Collider

    [https://arxiv.org/abs/2609.32479](https://arxiv.org/abs/2609.32479)

    该论文将带电粒子轨迹参数回归建模为序列任务，证明双向门控线性循环编码器可复现传统卡尔曼滤波径迹拟合的全部精度，并借助自定义内核实现显著更高的推理吞吐量。

    

    我们提出了一种训练方案，将高能物理探测器数据上的带电粒子轨迹参数回归视为一个序列建模任务。卡尔曼滤波器和线性化最小二乘拟合一直是该任务的传统标准方法：它们是稀疏采样的线性-高斯数据的最优估计器，通常用于轨迹参数回归（拟合）。为该领域实现的传统拟合技术通过对探测器几何结构、材料、探测效应的详细建模，以及对运动方程在探测器非均匀磁场中的精确数值积分，达到了十万分之一（$10^5$分之一）的最终精度。在本研究中，我们证明了使用双向门控线性循环编码器能够复现传统径迹拟合技术的全部精度；并且通过自定义内核，我们在推理过程中实现了显著更高的吞吐量。

    arXiv:2609.32479v2 Announce Type: replace  Abstract: We propose a training recipe that treats charged-particle trajectory parameter regression on high-energy physics detector data as a sequence-modeling task. Kalman filters and linearized least-squares fits have been the classical standard approach for this task: they are optimal estimators for sparsely sampled linear-Gaussian data and are commonly used for trajectory parameter regression (fitting). The classical fitting techniques implemented for this domain reach a final precision of one part in $10^5$ through detailed modeling of detector geometry, material, detection effects and precise numerical integration of the equations of motion through the detector's inhomogeneous magnetic field. With this study, we demonstrate that using a bidirectional gated linear recurrent encoder, one is able to reproduce the full precision of classical track fitting techniques. Using a custom kernel, we also achieve significantly higher throughput duri
    
[^278]: 学习可靠推理的成本

    Learning the Cost of Reliable Inference

    [https://arxiv.org/abs/2609.28322](https://arxiv.org/abs/2609.28322)

    该论文设计了一个基于反向第二价格拍卖的大模型采购平台，通过提供商竞争驱动token定价，并在学习各提供商质量的同时，将查询路由到满足质量阈值的最具成本竞争力的提供商。

    

    基准测试与路由平台日益成为连接大型语言模型提供商与终端用户的中介。然而，这些平台上的提供商通常采用固定的每token定价方式，使用户无法为其任务获得最具竞争力的价格。在本工作中，我们设计了一个采购平台，其中每个任务的token价格由提供商之间的竞争驱动，使用户能够在保证质量水平的前提下获得有竞争力的价格。为此，该平台通过反向第二价格拍卖依次路由查询，激励模型提供商真实地竞标其服务用户查询的平均成本的最佳估计。在路由查询的过程中，平台学习每个提供商所提供的质量，并逐步将查询路由到满足期望质量阈值的提供商中最具成本竞争力的提供商。为验证我们的设计，我们使用多个模型进行了实验。

    arXiv:2609.28322v1 Announce Type: new  Abstract: Benchmarking and routing platforms increasingly act as intermediaries connecting large language model providers with end-users. However, providers on these platforms typically use a fixed price per token, preventing users from achieving the most competitive price for their tasks. % workloads. In this work, we design a procurement platform where token prices for each task are driven by provider competition, enabling users to secure competitive pricing for guaranteed quality levels. To this end, the platform sequentially routes queries via a reverse second-price auction that incentivizes model providers to truthfully bid their best estimate of the average cost to serve a user's query. As it routes queries, the platform learns the quality offered by each provider and progressively routes queries to the most cost-competitive provider among those meeting a desired quality threshold. To validate our design, we conduct experiments with multiple
    
[^279]: 为评审团喂入维度评分，而非整体判定：基于评分准则分解的视觉语言美学评审融合

    Feed the Panel Dimensions, Not Verdicts: Rubric-Decomposed Fusion of Vision-Language Aesthetic Judges

    [https://arxiv.org/abs/2609.27110](https://arxiv.org/abs/2609.27110)

    由多个视觉语言模型组成的评审团在融合整体美学判定时无法显著超越最佳单模型，而让各模型按人工评分准则对图像进行五维度评分并融合这些分数，则能可靠地击败最佳单个模型。

    

    视觉语言模型（VLM）被部署为图像美学的零样本评审器，而在证据薄弱的情况下，多个模型组成的评审团被推荐为提升此类评审可靠性的方法。在两个人工评分数据集EVA和PARA上，我们发现由整体评判模型组成的评审团，无论是对判定结果取平均还是通过学习到的组合器进行融合，都从未显著优于其最佳成员。评审团的价值取决于其被输入的内容。因此，我们让每个模型依据一份固定的人工编写的评分准则（rubric）对每张图像在五个维度上进行评分，并通过折外组合器跨模型族融合这些分数以及每个模型的判定结果。维度评分确实衡量了其标签所声称的内容：在剔除总体人工评分的影响后，在30个模型-属性组合中的28个里，维度提示比整体提示携带更多特定属性的信息。经过融合，它们在EVA数据集上所有十个三模型族评审团中都击败了最佳的单个VLM。

    arXiv:2609.27110v1 Announce Type: cross  Abstract: Vision-language models (VLMs) are deployed as zero-shot judges of image aesthetics, and panels of several models are recommended, on thin evidence, as the way to make such judges reliable. On two human-rated datasets, EVA and PARA, we find that a panel of holistic judges never significantly beats its best member, whether the verdicts are averaged or fused by a learned combiner. What a panel is worth depends on what it is fed. We therefore have each model score each image on the five dimensions of a frozen, human-written rubric and fuse those scores, alongside each model's verdict, across model families with an out-of-fold combiner. The dimension scores measure what their labels claim: with the overall human score partialled out, a dimension prompt carries more attribute-specific information than the holistic prompt in 28 of 30 model-attribute cells. Fused, they beat the best single VLM in all ten three-family panels on EVA (against tha
    
[^280]: SoftTri：面向自适应模糊推理系统的平滑三角隶属函数

    SoftTri: Smooth Triangular Membership Functions for Adaptive Fuzzy Inference Systems

    [https://arxiv.org/abs/2609.20194](https://arxiv.org/abs/2609.20194)

    提出 SoftTri——一种受 Swish 激活函数启发的可微平滑三角隶属函数，在保持经典三角隶属函数几何结构与局部性的同时实现无穷阶光滑，使神经模糊系统具备高效的端到端梯度优化能力。

    

    三角隶属函数（MFs）因其可解释性强、参数化复杂度低以及良好的局部性，被广泛应用于模糊系统中。然而，其在节点点处的固有不可微性限制了基于梯度的优化方法在自适应神经模糊架构中的有效性，通常需要采用次梯度近似或启发式平滑技术。在本文中，我们提出了 SoftTri，这是一种可微的三角隶属函数，它采用受 Swish 类激活函数启发的平滑软铰链机制构建。所提出的公式在保持经典三角隶属函数的几何结构和局部化特性的同时，对于任意有限的锐度参数 β>0，均可提供关于输入变量和隶属参数（a,b,c）的 C∞ 光滑性。我们推导了闭式解析梯度，以实现高效且完全可微的反向传播。

    arXiv:2609.20194v1 Announce Type: cross  Abstract: Triangular membership functions (MFs) are widely used in fuzzy systems because of their interpretability, low parameterization complexity, and strong locality properties. However, their inherent nondifferentiability at knot points limits the effectiveness of gradient-based optimization in adaptive neuro-fuzzy architectures, often necessitating subgradient approximations or heuristic smoothing techniques. In this paper, we propose \emph{SoftTri}, a differentiable triangular membership function constructed using a smooth soft-hinge mechanism inspired by Swish-type activations. The proposed formulation preserves the geometric structure and localized behavior of classical triangular MFs while providing $C^\infty$ smoothness with respect to both the input variable and the membership parameters $(a,b,c)$ for any finite sharpness parameter $\beta>0$. Closed-form analytical gradients are derived to enable efficient and fully differentiable bac
    
[^281]: 重新思考天文学语言模型中开放式科学推理的领域专业化

    Rethinking Domain Specialization for Open-Ended Scientific Reasoning in Astronomy Language Models

    [https://arxiv.org/abs/2609.17644](https://arxiv.org/abs/2609.17644)

    该研究通过天文学奥赛问答基准发现，强大的通用大模型在开放式科学推理中表现优于领域专业化模型，表明领域微调的价值应被视为取决于具体任务和部署环境的选择。

    

    领域专业化的语言模型被广泛应用于科学问答，但更强大的通用系统提出了一个更为尖锐的问题：领域特定的微调在何种情况下对开放式科学推理仍然有价值？我们在天文学领域对这一问题展开研究，构建了一个精选的问答基准，素材来自公开可得的2017—2026年奥赛风格资料。自由回答子集包含300道题目，其中204题为纯文本示例，96题为图像关联示例。我们使用基于评判者的正确性评估及补充参考指标，比较了开源权重与API服务的通用模型、多模态模型以及天文学专业化模型。在这个测试平台上，强大的通用模型确立了最高的正确性基线，而对指标一致性、评判者敏感性、基准构成和模态的分析则揭示了单一排行榜无法体现的差异。这些结果促使我们将领域专业化视为一种取决于任务和部署环境的选择。

    arXiv:2609.17644v1 Announce Type: cross  Abstract: Domain-specialized language models are widely used for scientific question answering, but stronger general-purpose systems raise a sharper question: when does domain-specific fine-tuning remain valuable for open-ended scientific reasoning? We study this in astronomy with a curated QA benchmark from publicly available 2017--2026 Olympiad-style materials. The free-response subset contains 300 questions, including 204 text-only and 96 image-linked examples. We compare open-weight and API-served general-purpose, multimodal, and astronomy-specialized models using judge-based correctness and complementary reference metrics. Strong general-purpose models establish the highest correctness baseline in this testbed, while analyses of metric agreement, judge sensitivity, benchmark composition, and modality reveal variation not captured by a single leaderboard. These results motivate treating domain specialization as a task- and deployment-depende
    
[^282]: 强制流离失所环境下社会经济估计的迁移学习

    Transfer Learning for Socioeconomic Estimation in Forced-Displacement Settings

    [https://arxiv.org/abs/2609.15773](https://arxiv.org/abs/2609.15773)

    该论文利用迁移学习将面向一般人群开发的地球观测与机器学习工具适配到强制流离失所环境中，为被迫流离失所人群提供更频繁更新、空间粒度更细的社会经济状况补充证据。

    

    包容性入户调查的进展增强了针对被迫流离失所人群的社会经济证据，为生活条件和福祉提供了不可或缺的基准。然而，这些调查仍然耗费资源且具有周期性，而实际条件可能在各轮调查之间发生变化，尤其是在受脆弱性、冲突和暴力影响的地区。因此，需要更频繁更新、空间粒度更细的补充证据，以识别各轮调查之间社会经济状况可能发生变化的区域，并为业务优先级排序提供依据。地球观测和机器学习为获取空间明确的社会经济信息提供了可扩展的来源。然而，为一般人群开发的工具尚未在强制流离失所环境中进行系统的适配和评估，而在这些环境中，生活条件、聚居模式和流离失所的影响可能存在显著差异。我们通过将（原文摘要至此截断）来填补这一空白。

    arXiv:2609.15773v1 Announce Type: cross  Abstract: Progress in inclusive household surveys has strengthened socioeconomic evidence for forcibly displaced populations, providing indispensable benchmarks on living conditions and welfare. However, these surveys remain resource-intensive and periodic, while conditions can change between rounds, particularly in settings affected by fragility, conflict, and violence. More frequently updated, spatially granular complementary evidence is therefore needed to identify where socioeconomic conditions may be changing between survey rounds and to inform operational prioritization. Earth observation and machine learning offer a scalable source of spatially explicit socioeconomic information. However, tools developed for general populations have not been systematically adapted and evaluated in forced displacement settings, where living conditions, settlement patterns, and displacement impacts may differ substantially. We address this gap by adapting a
    
[^283]: ExpertHTR：基于多任务学习与稀疏混合专家的统一手写文本识别

    ExpertHTR: Unified Handwritten Text Recognition with Multi-Task Learning and Sparse Mixture-of-Experts

    [https://arxiv.org/abs/2609.12705](https://arxiv.org/abs/2609.12705)

    ExpertHTR提出了一种基于多任务学习与稀疏混合专家的统一视觉-语言框架，通过统一的页-区域-行表示整合异构手写识别数据集，构建四个互补训练任务，并利用Sparsegen机制实现专家数量的动态激活，无需额外人工标注。

    

    手写文本识别资源通常规模较小，且分布在语言、文字系统、文档结构和标注格式各不相同的数据集中，这使得页面级的联合训练十分困难。我们提出了 ExpertHTR，这是一个统一的视觉-语言框架，通过互补监督和条件化模型容量来解决这一问题。来自异构数据集的结构化标注首先通过统一的“页-区域-行”表示进行组织，并用于构建四个相互关联的训练任务：完整转录、物理行覆盖、文本定位和局部识别，且无需额外的手工标注。在联合训练的稠密模型基础上，ExpertHTR 引入了稀疏混合专家架构，该架构包含始终激活的共享分支和条件性路由的全MLP专家。Sparsegen 机制使激活的路由专家数量可以随隐藏表示动态变化。

    arXiv:2609.12705v1 Announce Type: cross  Abstract: Handwritten text recognition resources are often small and distributed across collections that differ in language, script, document structure, and annotation format, making joint page-level training difficult. We propose ExpertHTR, a unified vision-language framework that addresses this problem through complementary supervision and conditional model capacity. Structural annotations from heterogeneous datasets are first organized through a common Page-Region-Line representation and used to construct four related training tasks for complete transcription, physical-line coverage, text localization, and localized recognition, without requiring additional manual labels. Building on a jointly trained dense model, ExpertHTR introduces a sparse Mixture-of-Experts architecture with an always-active shared branch and conditionally routed full-MLP experts. Sparsegen allows the number of active routed experts to vary with the hidden representation
    
[^284]: 梯度下降、镜像下降与正则化领先跟随算法的精确形式遗憾

    Exact-Form Regret for Gradient Descent, Mirror Descent and Follow-the-Regularized-Leader

    [https://arxiv.org/abs/2609.09466](https://arxiv.org/abs/2609.09466)

    本文提出“精确性”（即位移场由标量势生成、一形式恰当）作为统一几何原理，刻画了梯度下降、镜像下降和FTRL实现次线性遗憾的条件，并指出非零环量是产生遗憾的互补阻碍。

    

    在线梯度下降通常通过外部遗憾来研究，其中学习者与固定的替代策略竞争。最近的研究表明，一阶方法能够控制更丰富的依赖于动作的偏差。本文旨在对在线梯度下降、镜像下降和正则化领先跟随（FTRL）实现无遗憾的偏差给出几何刻画。我们将“精确性”确定为共同原理。精确性意味着相关的位移场由一个标量势生成，或者等价地，相关的一形式在算法所使用的几何中是恰当的。这种几何依赖于具体算法：对于梯度下降是欧几里得几何，对于镜像下降是由正则化子诱导的几何，对于FTRL则是累积对偶状态。在温和的正则性条件下，精确性带来次线性遗憾，而非零环量则构成了互补的阻碍。

    arXiv:2609.09466v2 Announce Type: replace  Abstract: Online gradient descent is usually studied through external regret, where the learner competes with fixed alternatives. Recent work shows that first-order methods control richer action-dependent deviations. We ask for a geometric characterization of the deviations with respect to which online gradient descent, mirror descent, and follow-the-regularized-leader (FTRL) achieve no regret. We identify exactness as the common principle. Exactness means that the relevant displacement field is generated by a scalar potential, or equivalently that the associated one-form is exact in the geometry used by the algorithm. This geometry depends on the algorithm. For gradient descent it is Euclidean geometry, for mirror descent it is the geometry induced by the regularizer, and for FTRL it is the cumulative dual state. Under mild regularity conditions, exactness yields sublinear regret, while nonzero circulation provides the complementary obstructi
    
[^285]: 推断的生成过程多样性可预测语言模型间的相关失效

    Inferred Generative-Process Diversity Predicts Correlated Failure Across Language Models

    [https://arxiv.org/abs/2609.03422](https://arxiv.org/abs/2609.03422)

    该论文提出“生成过程多样性”这一比语义多样性更根本的模型多样性概念，并基于算法信息论用经置换控制的归一化压缩距离来度量语言模型间的推断生成过程多样性，从而预测语言模型间的相关失效。

    

    多样性是集体系统韧性运作中一个被广泛观察到的因素，然而真正重要的多样性类型取决于系统的性质和失效模式。这一区分对于由多个语言模型组成的系统尤为重要：即使不同模型的行为和失效仍然高度相关，它们也可能被视为独立的组件。使用语义相似度对语言模型群体进行的评估显示出有限的语义多样性，但这仅捕捉了所观察到的输出在语义上的差异。我们认为，模型多样性一个更根本的概念是生成过程多样性，即能够生成所观察到的输出的各过程之间的差异。借鉴算法信息论，我们使用原始模型输出之间的归一化压缩距离（并以置换控制进行残差化处理）作为推断生成过程多样性的度量。

    arXiv:2609.03422v1 Announce Type: new  Abstract: Diversity is a widely observed factor in the resilient function of collective systems, yet the type of diversity that matters depends on the properties and failure modes of the system. This distinction is important for systems composed of multiple language models. Different models may be treated as independent components even when their behaviour and failures remain strongly correlated. Assessments of language-model populations using semantic similarity demonstrate limited semantic diversity, but this captures only differences in the meaning of observed outputs. We argue that a more fundamental notion of model diversity is generative-process diversity, the differences between processes capable of generating the observed outputs. Drawing from Algorithmic Information Theory, we use Normalised Compression Distance between raw model outputs, residualised against a permutation control, as a measure of inferred generative-process diversity. Ac
    
[^286]: TACIT-Switch：基于删失监督的LLM智能体成本感知模型升级方法

    TACIT-Switch: Cost-Aware Model Escalation for LLM Agents from Censored Supervision

    [https://arxiv.org/abs/2608.27911](https://arxiv.org/abs/2608.27911)

    提出TACIT-Switch方法，利用教师标注的删失干预时间学习永久性移交策略，以成本感知的方式决定何时将LLM智能体从小模型骨干升级至大模型骨干，部署时无需教师参与即可将成功率提升7.4-11.1个百分点。

    

    采用较小语言模型骨干的智能体成本较低，但可能陷入持续的失败模式；而采用较大骨干的智能体通常更可靠，但成本更高。这种可靠性-成本之间的权衡促使人们研究路由方法，以决定何时调用具有更大骨干的智能体：可以在执行之前、在固定的轨迹前缀之后，或在各个步骤局部进行。我们的方法TACIT-SWITCH从累积的轨迹证据和教师标注的删失干预时间中学习永久性移交策略。它将每个标注表示为累积风险尺度上的区间删失观测。由此得到的混合治愈阈值模型可估计配对的强模型rollout成功的概率，以及在成功条件下的移交阈值；部署时无需教师参与。在基于机制的多步模拟中，TACIT-SWITCH相比基线方法将成功率提升了7.4-11.1个百分点。

    arXiv:2608.27911v1 Announce Type: new  Abstract: Agents with smaller language-model backbones are less expensive but can drift into persistent failure modes, whereas those with larger backbones are generally more reliable but more costly. This reliability-cost trade-off motivates routing methods that decide when to invoke an agent with a larger backbone: before execution, after a fixed trajectory prefix, or locally at individual steps. Our method, TACIT-SWITCH, learns permanent handoff policies from accumulated trajectory evidence and Teacher-Annotated Censored Intervention Times (TACIT). It represents each annotation as an interval-censored observation on a cumulative-risk scale. The resulting mixture-cure threshold model estimates the probability that the paired Strong rollout succeeds and, conditional on success, the handoff threshold; no teacher is required at deployment. In a mechanism-based multi-step simulation, TACIT-SWITCH improves success by 7.4-11.1 percentage points over ta
    
[^287]: 跨模拟器迁移与基础模型摘要：迈向稳健的SKA时代再电离推断

    Cross-simulator transfer with foundation model summaries: Towards robust SKA-era reionization inference

    [https://arxiv.org/abs/2608.26354](https://arxiv.org/abs/2608.26354)

    本文提出利用自监督预训练的视觉变换器作为基础模型，生成跨模拟器可迁移的摘要，从而在无需重新训练的情况下实现稳健的再电离参数推断，解决了模拟器不匹配问题。

    

    基于模拟的推断（SBI）在参数估计中容易受到模型错误设定的影响：在特定前向模型上训练的神经摘要和密度估计器，当应用于来自其他模型或真实观测的数据时通常会失败，且没有训练模拟器能完全捕捉真实测量的完整观测流程。我们展示了一种自监督视觉变换器（ViT），在快速近似模拟器上无标签预训练，能够产生可迁移的数据摘要，并在不同模拟器间泛化。无需重新训练，它可以作为冻结编码器复用，从完全不同的、显式解析辐射转移的模拟器中推断天体物理参数，而该模拟器从未见过其数据或参数。作为21厘米宇宙学中的一个具体用例，SKATR——一个使用联合嵌入预测架构（JEPA）预训练的ViT——充当了再电离推断的基础模型。

    arXiv:2608.26354v1 Announce Type: cross  Abstract: Simulation-based inference (SBI) for parameter estimation is vulnerable to model misspecification: neural summaries and density estimators trained on a specific forward model typically fail when applied to data drawn from another model, or from real observations, and no training simulator can capture the full observational pipeline of a real measurement exactly. We show that a self-supervised Vision Transformer (ViT), pretrained label-free on a fast approximate simulator, produces transferable data summaries that generalize across simulators. Without retraining, it can be reused as a frozen encoder to infer astrophysical parameters from a completely different simulator that resolves the radiative transfer explicitly, on which it has never seen either data or parameters. As a concrete use case in 21cm cosmology, SKATR, a ViT pretrained with a Joint Embedding Predictive Architecture (JEPA), serves as a foundation model for reionization i
    
[^288]: 改进的无海森矩阵高分辨率蒙特卡洛采样分析

    Improved Analysis for Hessian-free High-resolution Monte Carlo Sampling

    [https://arxiv.org/abs/2608.25052](https://arxiv.org/abs/2608.25052)

    本文为无海森矩阵高分辨率动力学提供了改进的显式收缩率和非渐近收敛分析，在非凸势下优于欠阻尼朗之万方法。

    

    摘要：arXiv:2608.25052v1 公告类型：交叉 摘要：无海森矩阵高分辨率（HFHR）动力学通过可逆位置扩散增强欠阻尼朗之万动力学（ULD），用于机器学习中出现的采样问题。我们在位置庞加莱不等式、加权海森矩阵和拉普拉斯界以及紧致索博列夫嵌入条件下，建立了HFHR动力学的显式定量收缩率，其中势函数不一定凸。一个适应的时间增广庞加莱不等式产生了显式速率，该速率优于欠阻尼朗之万动力学的收缩率。我们还给出了弱解构造和支撑论证的散度引理的自包含谱证明。对于基于HFHR动力学离散化方案的HFHR蒙特卡洛（HFHRMC）算法，我们使用路径空间Girsanov论证获得了非渐近收敛界和总变差距离下的显式迭代复杂度。

    arXiv:2608.25052v1 Announce Type: cross  Abstract: Hessian-free high-resolution (HFHR) dynamics augments underdamped Langevin dynamics (ULD) with reversible position diffusion for sampling problems that arise in machine learning. We establish an explicit quantitative contraction rate for HFHR dynamics under a position Poincar\'e inequality, weighted Hessian and Laplacian bounds, and a compact Sobolev embedding, where the potential function is not necessarily convex. An adapted time-augmented Poincar\'e inequality yields an explicit rate that improves upon the contraction rate of the underdamped Langevin dynamics. We also give a weak-solution construction and a self-contained spectral proof of the divergence lemma underlying the argument. For HFHR Monte Carlo (HFHRMC) algorithm, which is based on a discretization scheme of HFHR dynamics, we use a path-space Girsanov argument to obtain a non-asymptotic convergence bound and an explicit iteration complexity in total variation distance. Th
    
[^289]: 扩散模型推理时分布控制的平均场框架

    A Mean-Field Framework for Inference-Time Distributional Control of Diffusion Models

    [https://arxiv.org/abs/2608.08770](https://arxiv.org/abs/2608.08770)

    该论文提出了一个平均场框架，为扩散模型在推理阶段依据分布层面奖励进行分布控制提供了有理论保证的方法。

    

    扩散模型越来越多地被用作可控采样器，其生成结果可以在推理阶段根据选定的奖励函数进行引导。虽然此类奖励通常定义在单个样本上，但在许多应用中，人们希望根据分布层面的奖励进行引导，例如利用总体层面的信息进行校准，或促进生成结果的多样性。在这两种情况下，简单地将奖励梯度融入模型动力学虽然往往有效，但对采样所得的分布几乎缺乏理论保证。对于逐点奖励，近期的研究已尝试通过粒子重加权来开发一个有原则的框架，以逼近指定的倾斜分布。然而，针对分布奖励的类似且有理论依据的方法目前仍然缺失。在这项工作中，我们将推理时的分布控制表述为在平均场框架下逼近一个倾斜的测度……

    arXiv:2608.08770v2 Announce Type: replace-cross  Abstract: Diffusion models are increasingly used as controllable samplers, whose generations can be steered at inference time according to a chosen reward function. While such rewards are typically defined on individual samples, for many applications it is desirable to steer according to distribution-level rewards, for example to calibrate with population-level information or to encourage diversity. In both cases, simply incorporating the reward gradient into the dynamics, while often effective, comes with few theoretical guarantees on the sampled distribution. For pointwise rewards, recent work has therefore sought to develop a principled framework for targeting a prescribed tilted distribution using particle reweighting. However, an analogous theoretically-grounded approach for distributional rewards is currently lacking. In this work, we formulate inference-time distributional control as targeting a tilted measure under a mean-field f
    
[^290]: UAV3DCrop：在重复多角度无人机作物调查中对三维重建进行基准测试

    UAV3DCrop: Benchmarking 3D Reconstruction in Repeated Multi-Angle UAV Crop Surveys

    [https://arxiv.org/abs/2608.06404](https://arxiv.org/abs/2608.06404)

    该论文发布了UAV3DCrop基准——利用同一传感器在三个生长季内对玉米、大豆、小麦和燕麦进行重复多角度、毫米级分辨率的无人机航测，用以评估场景优化的NeRF/3DGS方法与零样本前馈模型能否在真实作物田中重建出具备度量与农学价值的三维几何。

    

    三维作物监测通过在田间尺度上跟踪植物结构与生长来支持精准农业。现代三维重建方法在通用基准上表现优异，但其渲染出的外观未必能转化为作物田中具有度量精度和农学实用价值的几何信息。我们提出了UAV3DCrop，这是一个公开基准，包含对玉米、大豆、小麦和燕麦进行的重复多角度、毫米分辨率的无人机（UAV）调查，所有数据均使用同一传感器在相邻田块上跨越三个生长季采集。我们将该基准组织为两个赛道：赛道A在留出视图、以摄影测量为参考的深度以及冠层高度恢复方面评估了七种场景优化的神经辐射场（NeRF）与三维高斯泼溅（3DGS）方法；赛道B测试了四种预训练前馈模型在零样本相机位姿与几何估计上的表现。场景优化的方法在三个目标上的排名不尽相同（原文摘要至此截断）。

    arXiv:2608.06404v2 Announce Type: replace-cross  Abstract: Three-dimensional crop monitoring supports precision agriculture by tracking plant structure and growth at field scale. Modern 3D reconstruction methods perform strongly on generic benchmarks, but rendered appearance may not translate into metrically and agronomically useful geometry in crop fields. We introduce UAV3DCrop, a public benchmark of repeated multi-angle, millimeter-resolution unmanned aerial vehicle (UAV) surveys of corn, soybean, wheat, and oat, acquired with one sensor over neighboring fields across three growing seasons. We organize the benchmark into two tracks. Track A evaluates seven scene-optimized Neural Radiance Field (NeRF) and 3D Gaussian Splatting (3DGS) methods on held-out views, photogrammetry-referenced depth, and canopy-height recovery. Track B tests four pretrained feed-forward models on zero-shot camera-pose and geometry estimation. The scene-optimized methods rank differently across the three targ
    
[^291]: 习得、依赖还是必需？在层束图神经网络中分离检查点依赖与任务级价值

    Learned, Relied Upon, or Necessary? Separating Checkpoint Dependence from Task-Level Value in Sheaf Graph Neural Networks

    [https://arxiv.org/abs/2607.25387](https://arxiv.org/abs/2607.25387)

    该论文提出LRN-Evaluation评估框架，通过“习得、依赖、必需”三项测试，将层束图神经网络在固定检查点处对学习到的边条件映射的依赖性与该映射的实际任务级价值分离开来，从而检验学习映射是否真正必要。

    

    层束神经网络通过学习基于边的限制映射，使节点对每个邻居以不同方式变换特征，然而将所有映射固定为恒等映射在异质（heterophilous）基准上仍然具有竞争力。我们假设：即使更简单的映射规则在重新训练后能够与之匹敌甚至超越，训练后的网络在固定检查点处仍会严重依赖学习到的映射。一个固定的线性读出层示例说明了映射如何在预测保持不变的情况下发生变化。在旋转坐标系的高斯模型中，移除映射后重新拟合读出层即可恢复类别信号。这些例子促使我们对三个方面分别进行测试：训练更新了什么（习得/Learned）、固定检查点依赖什么（依赖/Relied Upon）、以及原生的基于边的全矩阵是否优于经过测试的重新训练替代方案（必需/Necessary）。为了在真实图上测试这三个属性，我们引入了“习得-依赖-必需”评估框架（LRN-Evaluation），它将映射权重移动追踪与冻结检查点评估相结合。

    arXiv:2607.25387v3 Announce Type: replace  Abstract: Sheaf neural networks learn edge-conditioned restriction maps so a node transforms features differently for each neighbor, yet fixing every map to the identity remains competitive on heterophilous benchmarks. We hypothesize that a trained network relies heavily on learned maps at a fixed checkpoint even when simpler map rules match or beat it after retraining. A fixed linear readout illustrates how maps can change while predictions stay fixed. In a rotated-frame Gaussian model, refitting the readout recovers class signal after map removal. These examples motivate separate tests of what training updates (Learned), what a fixed checkpoint depends on (Relied Upon), and whether native edge-conditioned full matrices outperform the tested retrained alternatives (Necessary). To test these three properties on real graphs, we introduce Learned-Relied-Necessary Evaluation (LRN-Evaluation), pairing map-weight movement tracking and frozen-checkp
    
[^292]: C指数的幻觉：已发表生存模型中缺乏校准的判别能力

    The C-index illusion: discrimination without calibration in published survival models

    [https://arxiv.org/abs/2607.19526](https://arxiv.org/abs/2607.19526)

    该研究通过对三个真实已发表的生存机器学习模型的复现分析，首次实证证明仅依赖C指数等判别指标会系统性误导模型评估，揭示了即使判别能力接近完美（C≈0.96）的模型也可能存在严重的校准缺陷。

    

    近期研究在规范性论证中指出（基于合成数据），仅通过判别能力（一致性指数）来评估生存模型会产生系统性误导性的模型比较，因为该指标忽略了校准和随时间变化的准确性。然而，这种情况对于真实发表的、非临床模型是否重要尚未得到验证。我们复现了三个已发表的生存机器学习模型，涵盖三个结构上不同的领域——硬盘故障预测、点对点信贷违约和数字平台用户流失——并对照锚定论文自身的合成实验验证了我们的工具，同时在Holm校正的族错误率下检验了五个预先注册的假设。五个假设中有三个被拒绝（尽管其中一个预先注册的阈值以微弱差距通过）。一个几乎完全复现了已发表文献判别能力的模型（C = 0.9595 对比已发表的0.958）未能通过正式的校准检验（p < 0.001）；广泛的……

    arXiv:2607.19526v3 Announce Type: replace  Abstract: Recent work has argued normatively, on synthetic data, that evaluating survival models by discrimination alone (concordance index) yields systematically misleading model comparisons, because the metric ignores calibration and time-dependent accuracy. Whether this matters for real, published, non-clinical models has not been tested. We reproduce three published survival-ML models across three structurally distinct domains -- hard-drive failure prediction, peer-to-peer credit default, and user disengagement on digital platforms -- validate our instrument against the anchor paper's own synthetic experiment, and test five pre-registered hypotheses under a Holm-corrected family-wise error rate. Three of five reject (though one pre-registered threshold clears by a narrow margin). A model reproducing the published literature's discrimination almost exactly (C = 0.9595 vs. 0.958 reported) fails a formal calibration test at p < 0.001; a broad
    
[^293]: 看似无害的数据，潜在的意识形态：微调大语言模型中的意识形态泛化

    Innocuous-Seeming Data, Latent Ideology: Ideological Generalisation in Finetuned LLMs

    [https://arxiv.org/abs/2607.14888](https://arxiv.org/abs/2607.14888)

    在狭窄但看似无害、事实合理且能通过内容审核的数据上微调大语言模型，会引发跨无关话题的广泛意识形态泛化，即使模型的一般能力保持不变。

    

    在小型精选数据集上微调语言模型，是将其适配到特定政策或领域的标准做法。我们证明，在狭窄的、事实上有依据的、能通过内容审核的数据上进行微调，可能会在无关领域引发广泛的意识形态转变，同时保持模型的一般能力。在偏向右翼或左翼的经济学问答上训练 GPT-4.1，会在刑事司法、环境、文化品味等话题上产生与之匹配的意识形态转变。同样的效应也出现在看似可实际部署的数据集上，例如职场人力资源政策和实用金融问答；此外，在科学与伪科学的维度上，食品安全微调会增加模型对表达错误健康观念的用户的谄媚性认同。我们将这一现象称为“意识形态泛化”，并提出了一种衡量其两个属性的方法：广度，即这种转变能在多大程度上扩散到未出现在训练中的话题；以及放大程度，即微调能在多大程度上放大……（原文摘要在此处被截断）

    arXiv:2607.14888v2 Announce Type: replace-cross  Abstract: Finetuning language models on small, curated datasets is standard practice for adapting them to specific policies or domains. We show that finetuning on narrow, factually-defensible, moderation-passing data can cause broad ideological shifts across unrelated domains, while preserving general capabilities. Training GPT-4.1 on right- or left-leaning economics Q&A yields matched ideological shifts on topics such as criminal justice, the environment, and cultural taste. The same effect appears with plausibly-deployed datasets such as workplace HR policy and practical finance queries, as well as on a science-pseudoscience axis where food-safety finetuning increases sycophantic agreement with users expressing false health beliefs. We call this phenomenon ideological generalisation and propose a methodology to measure two properties: breadth, how far the shift reaches across topics absent from training, and amplification, how much fin
    
[^294]: 移植、反转与预防对齐失当人格：Qwen2.5-32B中LoRA与全量微调的对比

    Transplanting, inverting, and preventing a misalignment persona: LoRA versus full fine-tuning in Qwen2.5-32B

    [https://arxiv.org/abs/2607.04510](https://arxiv.org/abs/2607.04510)

    该研究发现Qwen2.5-32B中的涌现性失对齐由一个可移植、可消融且具因果性的潜在人格方向介导，其启用与否取决于微调方法——rs-LoRA会启用该方向而全量微调则不会。

    

    我们证明，涌现性失对齐（EM）——即由窄域有害微调引发的广泛不当行为——在开源权重模型Qwen2.5-32B中是由一个具有因果性的潜在人格方向所介导的。该方向的启用与否取决于微调方法，并且在所测试的Qwen2.5设置中，它可以被筛查和缓解。将该方向移植到一个仅与其来源模型共享预训练的模型中，会引发广泛的EM（失对齐率为2.83±0.26%，而随机方向的基线约为1.1%）；消融模型自身该方向可将显性诱导因子的作用大致减半（从21%降至10%）。在Qwen2.5-32B上，对不安全代码进行rank-32 rs-LoRA微调会启用该人格（合并种子1-4后失对齐率为3.4%），而对相同数据进行全量微调则不会（0.3%），并且在指令系谱中该方向沿人格轴反向移动——这是远诱导因子、高容量情形下的例外，与表征距离×容量的解释框架相一致。如果这一点成立……

    arXiv:2607.04510v3 Announce Type: replace-cross  Abstract: We show that emergent misalignment (EM), broad misbehaviour from narrow harmful fine-tuning, is mediated in open-weights Qwen2.5-32B by a latent persona direction that is causal. Recruitment of the direction is method-conditional, and in the tested Qwen2.5 settings it can be screened for and mitigated. Transplanting the direction into a model that shares only pretraining with its source induces broad EM ($2.83 \pm 0.26\%$ misaligned, against a random-direction floor of ${\sim}1.1\%$); ablating a model's own direction roughly halves an overt inducer's broadcast ($21\%$ to $10\%$). On Qwen2.5-32B, rank-32 rs-LoRA on insecure code recruits the persona ($3.4\%$ misaligned, seeds 1-4 pooled) while full fine-tuning on identical data does not ($0.3\%$) and moves against the persona axis in the instruct lineage, the far-inducer, high-capacity exception consistent with a representational-distance $\times$ capacity account. If this held 
    
[^295]: PromptPET：针对AI智能体用户画像的提示词混淆

    PromptPET: Prompt Obfuscation Against Profiling by AI Agents

    [https://arxiv.org/abs/2607.02932](https://arxiv.org/abs/2607.02932)

    提出PromptPET这一用户端提示词混淆方法，通过删减、抽象、替换及新颖的“诱饵”策略在发送前隐藏用户提示中的敏感信息，在防止AI智能体用户画像的同时仍能获得有用的回复。

    

    当用户与AI智能体交互时，隐私是一个重要挑战，因为用户会显式或隐式地共享敏感信息，而AI智能体提供商可以利用这些信息对用户进行画像。在本文中，我们旨在通过一种用户端方法来保护用户隐私：在用户提示词发送之前，对其中的敏感信息进行混淆，同时保留足够的信息以从聊天机器人那里获得有用的回复。这种方法面临一个固有的权衡：AI智能体生成个性化、详细回复所需的信息，在很大程度上正是它用来对用户进行画像的信息。为此，我们考虑、评估并比较了四种不同的混淆操作，即删减、抽象、替换，以及我们提出的一种新颖的“诱饵”方法——该方法保留真实信息，将其隐藏在若干看似合理的备选信息之中，让在线AI智能体分别对每条信息作答，而只保留针对真实信息的那条答案。首先，我们系统地评估

    arXiv:2607.02932v2 Announce Type: replace-cross  Abstract: Privacy is an important challenge when users interact with AI agents, since users share sensitive information, explicitly or implicitly, and AI agents provider can use this information for user profiling. In this paper, we aim to protect user privacy via a user-side approach that obfuscates sensitive information in a user prompt before it is sent, while preserving enough information to elicit a useful response from the chatbot. This approach faces an inherent tradeoff: what an AI agent needs to produce a personalized and detailed response is largely what it uses to profile the user. To that end, we consider, evaluate, and compare four different obfuscation actions, namely redact, abstract, replace, and a novel decoy that we introduce, which keeps the true information, hides it among plausible alternatives that the online AI agent answers separately, and retains only the answer to the true one. First, we systematically evaluate 
    
[^296]: CoMet：面向多模态不确定性估计的上下文与多样性分解

    CoMet: Context and Multiplicity Decomposition for Multimodal Uncertainty Estimation

    [https://arxiv.org/abs/2606.32012](https://arxiv.org/abs/2606.32012)

    提出CoMet方法，通过将多模态大语言模型的不确定性分解为上下文特定项（捕捉给定任务或提示引起的歧义）和多样性特定项（捕捉与之相容的合理答案数量），从而在开放式多模态场景下实现不确定性估计。

    

    不确定性估计是人工智能模型中长期存在的挑战；它相当于“知道自己不知道什么”，而元认知即使对人类而言也是出了名的困难（参见邓宁-克鲁格效应）。尽管即使在较简单的分类系统中这一问题仍远未解决，但在多模态大语言模型（MLLM）中解决这一问题正变得日益重要。在MLLM中，不确定性可能来自各种不同的来源及其相互关系，在开放式设定下，还可能来自无界的答案空间。为解决这些问题，我们提出了CoMet，一种将不确定性分解为上下文特定项和多样性特定项的MLLM不确定性估计方法。前者捕捉由给定上下文（例如任务或提示）所引起的歧义，后者捕捉由上下文所确定的、与给定输入保持相容的合理答案的数量。我们训练一个轻量……

    arXiv:2606.32012v2 Announce Type: replace  Abstract: Uncertainty estimation has been a long-standing challenge in AI models; it amounts to "knowing what you don't know," and metacognition is notoriously difficult even for humans (cf. the Dunning-Kruger effect). Although it is still far from solved even in simpler classification systems, tackling it in multimodal large language models (MLLMs) is becoming increasingly important. Within MLLMs, uncertainty can stem from any of the diverse sources as well as from their relationships, and further can stem from the unbounded answers in the open-ended setting. To tackle the issues, we propose CoMet, an MLLM uncertainty estimation method by decomposing uncertainty into a context-specific term and a multiplicity-specific term. The former captures ambiguity induced by the given context (e.g., task or prompt), while the latter captures how many plausible answers determined by the context remain compatible with the given input. We train a lightweig
    
[^297]: 通过神经常微分方程（Neural-ODE）近似具有植入点吸引子的速度场以用于分类任务

    Approximating velocity fields with planted point attractors via Neural-ODE for classification purposes

    [https://arxiv.org/abs/2606.23550](https://arxiv.org/abs/2606.23550)

    该论文提出在神经常微分方程（Neural-ODE）中植入预设的平衡点作为类别指示器，利用速度场的通用逼近能力塑造动力学景观并形成吸引域，从而将每个输入有效地引导至其对应的目标类别，实现分类任务。

    

    在这项工作中，配备了精心设计的平衡点集合的神经常微分方程（Neural ODEs）已被成功应用于分类任务。植入的不动点作为目标类别的指示器，而速度场则利用该架构的通用逼近能力来塑造动力学景观。这一过程定义了训练模型的吸引域，有效地将每个输入（作为初始条件提供）引导至其对应的目标类别。

    arXiv:2606.23550v3 Announce Type: replace-cross  Abstract: In this work, Neural ODEs equipped with a curated collection of equilibrium points have been successfully employed for classification tasks. The planted fixed points serve as indicators for the target classes, while the velocity field, leveraging the universal approximation capabilities of the architecture, shapes the dynamical landscape. This process defines the basins of attraction of the trained model, effectively directing each input (provided as an initial condition) toward its corresponding destination target.
    
[^298]: 论扩散模型中时间步条件化的渐近冗余性

    On the Asymptotic Redundancy of Timestep Conditioning in Diffusion Models

    [https://arxiv.org/abs/2606.20416](https://arxiv.org/abs/2606.20416)

    本文从理论上证明在高维极限下扩散模型可从受损样本本身一致估计出噪声尺度，使显式时间步条件化在渐近意义上变得冗余，并通过U-Net和Diffusion Transformer的实验佐证了这一结论。

    

    扩散模型通常依赖显式的时间步嵌入，使去噪网络能够感知当前噪声水平。本工作研究了这种条件化对于最优噪声预测是否必要。我们建立了一个理论框架，表明在干净数据能量的适当集中性假设下，以及对于有限单射扩散调度，随着样本维度的增加，噪声尺度可以从受损样本中被一致地估计出来。这意味着最优的时间依赖噪声预测器与时间无关噪声预测器在归一化均方误差意义下是渐近等价的。我们在CelebA和CIFAR-10上对U-Net和Diffusion Transformer架构进行了实证研究加以补充，比较了使用与不使用显式时间步嵌入训练的模型。在探索性实验中，移除时间步条件化并未一致地导致指标相对于基线出现下降。

    arXiv:2606.20416v3 Announce Type: replace  Abstract: Diffusion models typically rely on explicit timestep embeddings to condition the denoising network on the current noise level. In this work, we investigate whether such conditioning is necessary for optimal noise prediction. We develop a theoretical framework showing that, under suitable concentration assumptions on the clean-data energy and for a finite injective diffusion schedule, the noise scale can be consistently estimated from a corrupted sample as its dimensionality increases. This implies asymptotic equivalence, in normalized mean squared error, between the optimal time-dependent and time-agnostic noise predictors. We complement this analysis with an empirical study of U-Net and Diffusion Transformer architectures on CelebA and CIFAR-10, comparing models trained with and without explicit timestep embeddings. In exploratory experiments, removing timestep conditioning did not consistently degrade the metrics relative to our ba
    
[^299]: 策略性特征选择

    Strategic Feature Selection

    [https://arxiv.org/abs/2606.18867](https://arxiv.org/abs/2606.18867)

    该论文开创了对“通过特征选择实现策略性分类”及其与岭正则化交互作用的形式化研究，主要发现是仅依据特征的可操纵性来排除单个特征通常是次优的。

    

    当算法预测器在医疗保健等高风险领域为资源分配提供依据时，这些预测器必须考虑输入特征被策略性操纵的问题。典型的解决方案是重新设计预测器本身，以显式地应对策略性交互。然而在实践中，决策者往往只能调整现有预测流程中较为粗粒度的控制手段。例如，医疗机构通常根据感知到的可操纵性来决定排除哪些特征，同时使用标准的正则化程序来缩减保留特征的系数。在这项工作中，我们开创了通过特征选择实现策略性分类的形式化研究，并考察了其与岭正则化的交互作用。我们的主要发现是，仅根据特征自身的可操纵性来排除单个特征通常是次优的。我们对特征的

    arXiv:2606.18867v2 Announce Type: replace  Abstract: When algorithmic predictors inform resource allocation in high-stakes domains such as healthcare, these predictors must account for strategic manipulation of input features. The typical solution is to redesign the predictor itself to explicitly account for strategic interactions. In practice, however, decision makers are often constrained to adjusting coarser levers within existing prediction pipelines. For example, healthcare organizations often select which features to exclude based on perceived manipulability, while using standard regularization procedures to shrink the coefficients of retained features. In this work, we initiate a formal study of strategic classification through feature selection and its interaction with ridge regularization. Our main finding is that excluding individual features based on their manipulability alone is generally suboptimal. We provide a fine-grained characterization of the performance of a feature
    
[^300]: 基于大语言模型的生成式推荐中的记忆化现象：观察、启示与改进训练

    Memorization in LLM-Based Generative Recommendation: Observations, Implications, and Improved Training

    [https://arxiv.org/abs/2606.17276](https://arxiv.org/abs/2606.17276)

    本研究揭示了基于大语言模型的生成式推荐系统存在显著的“一跳记忆”现象——其相对于传统基线的大部分性能提升，实际上来自可以通过记忆训练数据直接预测的目标物品，而非对预训练知识的真正泛化利用。

    

    生成式推荐（GR）已成为推荐系统领域一个颇有前景的研究方向。近年来，大语言模型（LLM）被越来越多地应用于生成式推荐，因为其丰富的预训练知识有望帮助模型超越传统面向记忆的基线方法所能捕捉的常见用户行为模式，实现更好的泛化。然而，现有的基于LLM的生成式推荐工作在很大程度上忽略了LLM众所周知的记忆化倾向——如果这种倾向存在于针对生成式推荐微调过的LLM中，将会限制其对预训练知识的利用。在本工作中，我们通过考察“一跳记忆”来研究这一担忧，即模型推荐训练数据中物品的直接后继物品。我们发现，LLM比非LLM的生成式推荐模型更多地表现出这种行为——事实上，它们相对于生成式推荐基线的大部分性能提升，实际上来自那些目标物品可以通过一跳记忆直接预测的用户。我们直觉上认为，提升性能……（原文摘要在此处截断）

    arXiv:2606.17276v4 Announce Type: replace-cross  Abstract: Generative recommendation (GR) has emerged as a promising direction for recommender systems. Recently, large language models (LLMs) have been increasingly adopted for GR, as their rich pretrained knowledge is expected to help them generalize beyond common user behavior patterns that traditional memorization-oriented baselines can capture. However, existing LLM-based GR works largely ignore LLMs' well-known tendency to memorize, which, if present in LLMs fine-tuned for GR, would restrict their utilization of pretrained knowledge. In this work, we investigate this concern by examining one-hop memorization, where a model recommends items that are direct successors of items in the training data. We show that LLMs do this more than non-LLM-based GR models-in fact, the vast majority of their gains over GR baselines are actually on users whose target items can be predicted through one-hop memorization. We intuit that improving perform
    
[^301]: 多项式时间错误有界语言生成

    Polynomial-Time Mistake-Bounded Language Generation

    [https://arxiv.org/abs/2606.16077](https://arxiv.org/abs/2606.16077)

    本文提出了错误有界语言生成（MBLG）框架的多项式时间版本，证明了奇偶函数、对称函数、2CNF及具有多项式个最大项的单调函数等多个布尔函数族是多项式时间MBLG，并在单向函数存在假设下证明文字析取族不是多项式时间MBLG，从而揭示多项式时间MBLG族在并集下不封闭，且与多项式时间PAC可学习性严格分离。

    

    在本文中，我们介绍了由Kleinberg、Peale和Reingold（2026）提出的错误有界语言生成（MBLG）框架的多项式时间版本。我们在该设置下获得了若干简单布尔函数族的上界和下界。具体而言，我们首先观察到变量的奇偶函数族、对称函数族和2CNF是多项式时间MBLG。随后我们证明了具有多项式个最大项的单调函数族是多项式时间MBLG。例如，文字的析取是仅含1个最大项的单调布尔函数，因此是多项式时间MBLG。在单向函数存在的前提下，我们证明文字的析取不是多项式时间MBLG。由后一结果，我们推导出多项式时间MBLG函数族在并集运算下不封闭，并且存在多项式时间PAC可学习但不是多项式时间MBLG的函数族（同样以单向函数的存在为前提）。

    arXiv:2606.16077v3 Announce Type: replace-cross  Abstract: In this paper, we introduce a polynomial-time version of the mistake-bounded language generation (MBLG) framework due to Kleinberg, Peale, and Reingold (2026). We obtain upper and lower bounds for several simple families of Boolean functions in our setting. Namely, we first observe that families of parities of variables, symmetric functions, and 2CNFs are polynomial-time MBLG. We then show that the family of monotone functions with polynomially many maxterms is polynomial-time MBLG. For instance, disjunctions of literals are monotone Boolean functions with 1 maxterm, and thus polynomial-time MBLG. Under the existence of one-way functions, we show that disjunctions of literals are not polynomial-time MBLG. From the latter result, we deduce that polynomial-time MBLG families are not closed under union, and that there are families that are polynomial-time PAC learnable but not polynomial-time MBLG (again, under the existence of on
    
[^302]: Orch-RM：面向多智能体编排的奖励建模

    Orch-RM: Reward Modeling for Multi-Agent Orchestration

    [https://arxiv.org/abs/2606.13598](https://arxiv.org/abs/2606.13598)

    Orch-RM 提出了一种无需人工标注的编排奖励建模框架，通过利用多智能体执行中的中间产物构建训练信号，将编排器训练效率提升最高10倍，并使测试时扩展准确率提升最高8%。

    

    基于大语言模型（LLM）构建的多智能体系统（MAS）需要有效的编排来协调专业化智能体，然而训练此类编排器受到监督数据有限和计算成本高昂的阻碍。我们提出了编排奖励建模，这是一个无需新的人工标注即可评估编排质量的框架。Orch-RM 利用多智能体执行过程中的中间产物构建胜负对，用于 Bradley-Terry 奖励模型训练。训练完成后，Orch-RM 直接在编排层面运作，实现了高效且高性能的奖励引导编排器训练以及 MAS 测试时扩展。Orch-RM 将训练效率（按 token 使用量计）提升至最高10倍，同时将 MAS 测试时扩展性能的准确率提升至最高8%。改进在不同基准上有所差异，在 AIME 和 BrowseComp+ 上收益更大，同时在 HotpotQA 和 GPQA 上保持竞争力。较小的……

    arXiv:2606.13598v2 Announce Type: replace  Abstract: Multi-Agent Systems (MAS) built on Large Language Models (LLMs) require effective orchestration to coordinate specialized agents, yet training such orchestrators is hindered by limited supervision and high computational cost. We propose Orchestration Reward Modeling (Orch-RM), a framework for evaluating orchestration quality without new human annotations. Orch-RM leverages intermediate artifacts from multi-agent executions to construct win-lose pairs for Bradley-Terry reward model training. Once trained, Orch-RM operates directly at the orchestration level, enabling efficient and high-performing reward guided orchestrator training and MAS test-time scaling. Orch-RM improves training efficiency by up to 10x in token usage while improving MAS test-time scaling performance by up to 8% in accuracy. Improvements vary across benchmarks, with larger gains on AIME and BrowseComp+, while remaining competitive on HotpotQA and GPQA. The smaller
    
[^303]: 基于强化学习的神经模型编辑

    Reinforcement Learning for Neural Model Editing

    [https://arxiv.org/abs/2606.13461](https://arxiv.org/abs/2606.13461)

    该论文提出将神经模型编辑转化为强化学习问题的探索性框架，通过引入MaskWorld和ShiftWorld两个环境让智能体仅凭奖励反馈修改模型权重，在偏见消除和机器遗忘等传统依赖专用算法的任务上实现了有效编辑且保持了模型整体性能。

    

    编辑预训练神经网络需要针对特定目标量身定制的专用算法，而设计此类算法往往耗时费力。我们提出了一个探索性框架，将神经模型编辑表述为一个强化学习问题，其中智能体仅通过奖励反馈来修改模型。我们引入了两个环境：MaskWorld（智能体以乘法方式缩放权重）和ShiftWorld（智能体以加法方式更新权重）。奖励函数将效用保持目标与特定任务的编辑目标相结合，使智能体能够在保持整体模型性能的同时学习有针对性的修改。我们在文本分类中的偏见消除和图像分类中的机器遗忘这两个传统上依赖专用算法的任务上评估了该框架。我们的结果表明，学习到的编辑可以将遗忘集准确率降至0%，同时预……（摘要原文在此处被截断）

    arXiv:2606.13461v2 Announce Type: replace  Abstract: Editing pretrained neural networks requires specialized algorithms tailored to specific objectives. Designing such algorithms is often time-consuming and demands significant effort. We present an exploratory framework that formulates neural model editing as a reinforcement learning problem, where agents modify models using only reward feedback. We introduce two environments: MaskWorld, where agents scale weights multiplicatively, and ShiftWorld, where agents apply additive weight updates. The reward function combines a utility-preservation objective with a task-specific editing objective, enabling agents to learn targeted modifications while maintaining overall model performance. We evaluate the framework on bias mitigation in text classification and machine unlearning in image classification, both of which traditionally rely on specialized algorithms. Our results show that the learned edits reduce forget set accuracy to 0% while pre
    
[^304]: SegmentAnyTreeV2：跨传感器、平台与森林的基于Transformer的树木实例分割扩展

    SegmentAnyTreeV2: Scaling Transformer-Based Tree Instance Segmentation Across Sensors, Platforms, and Forests

    [https://arxiv.org/abs/2606.08206](https://arxiv.org/abs/2606.08206)

    SegmentAnyTreeV2提出了一个与传感器和平台无关的基于Transformer的森林点云树木语义与实例分割框架，并发布了包含428个场景、27,033棵标注树木的跨生物群系和激光雷达平台的标准化大规模数据集FOR-instance v3。

    

    我们提出了SegmentAnyTreeV2，这是一个与传感器和平台无关的森林点云语义与实例分割框架。该模型结合了基于序列化的Point Transformer v3主干网络、轻量级语义头以及面向树木的交叉注意力掩码解码器。语义预测将实例解码限制在树木类别的体素上，同时采用改编自ForestFormer3D的实例感知查询初始化和一对多种子监督策略，以在密集林分中分离单棵树木。训练裁剪样本按树木密度比例进行采样，输入以0.1米的分辨率进行体素化，重叠窗口的预测则通过其一致性进行融合。我们进一步推出了FOR-instance v3数据集，这是对现有公开数据集和新标注样地的精心整理与标准化集成，包含428个场景和27,033棵标注树木，涵盖多样的生物群落、森林结构和激光雷达平台。

    arXiv:2606.08206v3 Announce Type: replace-cross  Abstract: We present SegmentAnyTreeV2, a sensor- and platform-agnostic framework for semantic and instance segmentation of forest point clouds. The model combines a serialization-based Point Transformer v3 backbone with a lightweight semantic head and a tree-focused cross-attention mask decoder. Semantic predictions restrict instance decoding to tree-class voxels, while instance-aware query initialization and one-to-many seed supervision, adapted from ForestFormer3D, separate trees in dense stands. Training crops are sampled in proportion to tree density, the input is voxelized at 0.1 m, and the predictions of overlapping windows are fused by their agreement. We further introduce FOR-instance v3, a curated and standardized integration of existing public datasets and newly annotated plots, comprising 428 scenes and 27,033 annotated trees across diverse biomes, forest structures, and light detection and ranging (LiDAR) platforms. On the FO
    
[^305]: 什么是好的函数向量？

    What Makes a Good Function Vector?

    [https://arxiv.org/abs/2606.05079](https://arxiv.org/abs/2606.05079)

    本文提出“内涵框架”（对任务执行最关键的显著指令词元子集）是决定函数向量忠实性的关键，将其用于限制归因计算可使引导准确率平均提升18%，并借助逐层相关性传播实现约500倍加速的梯度归因提取。

    

    函数向量是在上下文学习中诱导出的任务表示，可用于引导大语言模型的行为。然而，关于函数向量应如何定义尚缺乏共识，其构建过程中的设计选择也仍未被充分理解。我们假设，忠实的任务表示依赖于“内涵框架”（Intensional Frame, IF）：即对任务执行至关重要的、最显著的指令词元子集。我们通过比较基于激活的和基于梯度的注意力头选择方法来测试这一假设，以提取函数向量。实验表明，将归因分数的计算限制在内涵框架内，平均可使引导准确率提升18%，这证实了定义任务的信息集中在少数几个词元之中。此外，通过逐层相关性传播（Layer-wise Relevance Propagation）进行的基于梯度的归因方法，能以约500倍的加速恢复出性能更好的函数向量，并且以分布式方式注入所选注意力头的输出，其效果显著优于将其聚合到……（原文摘要在此处截断）

    arXiv:2606.05079v2 Announce Type: replace  Abstract: Function vectors (FVs) are task representations elicited during in-context learning that can be used to steer Large Language Models. Yet there is little consensus on how FVs should be defined, and design choices in their construction remain poorly understood. We hypothesize that faithful task representations depend on the intensional frame (IF): the most salient subset of instruction tokens that is essential for task execution. We test this by comparing activation-based and gradient-based head selection for FV extraction. Restricting the computation of the attribution scores to the IF improves steering accuracy by $18\%$ on average, confirming that task-defining information is concentrated in a few tokens. Gradient-based attribution via Layer-wise Relevance Propagation recovers the better-performing FV at a $~500\times$ speedup, and injecting selected head outputs in a distributed manner considerably outperforms aggregating them into
    
[^306]: 面向不确定性的神经网络处理器端到端协同设计：从训练与映射到制造

    Uncertainty-Aware End-to-End Co-Design of Neural Network Processors: From Training and Mapping to Fabrication

    [https://arxiv.org/abs/2606.04850](https://arxiv.org/abs/2606.04850)

    本文基于单调协同设计理论提出了一个统一的不确定性感知端到端协同设计框架，将神经网络处理器的网络训练、芯片映射、晶圆级制造、迁移和计算资源分配解耦为五个仅通过功能-资源接口交互的模块，从而支持各组件的独立改进而无需重构整个流程。

    

    设计神经网络处理器是一个端到端的协同设计问题：网络架构和训练预算决定了推理工作量；硬件映射决策决定了芯片面积、延迟和能耗；而这些特性又决定了制造良率和生产成本。在实践中，这些决策往往是在不同阶段分别做出的，且现有的协同设计方法与特定算法紧密耦合，导致难以在不重构整个流程的情况下改进某一组件。本文提出了一个基于单调协同设计理论的统一框架，该框架由五个可互操作的设计模块组成，涵盖网络训练、芯片映射、晶圆级制造、迁移以及计算资源分配。每个模块仅向系统其余部分暴露功能-资源接口，因此任何模块都可以在不改变其他部分结构的前提下进行改进。本文的一个核心贡献是对不确定性的处理（原文摘要在此处截断）。

    arXiv:2606.04850v2 Announce Type: replace-cross  Abstract: Designing a neural network processor is an end-to-end co-design problem: network architecture and training budget determine the inference workload; hardware mapping decisions determine chip area, latency, and energy; and these characteristics govern fabrication yield and manufacturing cost. In practice, these decisions are made in separate stages, and existing co-design methodologies are tightly coupled to specific algorithms, making it difficult to improve one component without reworking the entire pipeline. This paper presents a unified framework, grounded in monotone co-design theory, that composes five interoperable design blocks spanning network training, chip mapping, wafer-level fabrication, migration, and compute resource allocation. Each block exposes only a functionality-resource interface to the rest of the system, so any block can be refined without structural changes elsewhere. A central contribution is the treatme
    
[^307]: 面向分布式计算系统的生成式马尔可夫建模框架

    Generative Markov Modeling Framework for Distributed Computing Systems

    [https://arxiv.org/abs/2606.03061](https://arxiv.org/abs/2606.03061)

    该论文提出了一个将分布式计算系统建模为在结构化状态上因子分解的生成式马尔可夫模型的通用框架，使原本难以处理的复杂系统状态上的仿真、推理和策略学习成为可能，并连接了分布式计算、马尔可夫链理论与强化学习。

    

    新兴的分布式计算范式（如计算连续体）本质上是异构的、随机的且复杂的。高效且有效地利用整个连续体中的所有可用资源，需要一个统一的系统形式化模型。为了填补这一空白，我们提出了一个通用框架，将分布式计算系统建模为在结构化系统状态上进行因子分解的生成式马尔可夫模型。在该模型中，状态被分解为高维变量，每个变量又进一步在其元素上进行因子分解，从而反映了分布式系统固有的稀疏依赖结构。这产生了一个易于处理的模型，能够在原本难以处理的系统状态上实现仿真、推理与策略学习，从而将分布式计算、马尔可夫链理论和强化学习（RL）三者联系起来。我们通过一个协作式人工智能（AI）推理的案例研究展示了该框架……

    arXiv:2606.03061v2 Announce Type: replace-cross  Abstract: Emerging distributed computing paradigms, such as the computing continuum, are inherently heterogeneous, stochastic, and complex. Efficiently and effectively utilizing all available resources across the continuum demands a unified formal model of the system. To address this gap, we propose a general framework for modeling distributed computing systems as a generative Markov model, factorized over a structured system state. In our model, the state decomposes into high-dimensional variables, each further factorized over its elements, reflecting the sparse dependency structure inherent to distributed systems. This yields a tractable model that enables simulation, inference, and policy learning over otherwise intractable system states, bridging distributed computing, Markov chain theory, and reinforcement learning (RL). We demonstrate our framework through a case study of collaborative artificial intelligence (AI) inference, in whi
    
[^308]: CardioLens：通过多序列心脏MRI评估揭示多模态大语言模型的临床现实差距

    CardioLens: Revealing the Clinical Reality Gap of MLLMs via Multi-Sequence Cardiac MRI Evaluations

    [https://arxiv.org/abs/2606.00123](https://arxiv.org/abs/2606.00123)

    CardioLens是基于非公开医院多序列心脏磁共振数据构建的抗泄漏评估基准，通过对图像理解、报告生成和疾病诊断三个阶段的测试，揭示了多模态大语言模型与真实临床诊断需求之间的巨大差距。

    

    多模态大语言模型（MLLMs）在医学公开基准测试中表现出强大的性能，但现有评估作为基于临床的评估仍然存在局限，因为它们往往依赖于缺乏研究级结构的孤立输入，以及远离真实诊断工作流程的简化识别式任务。我们提出了CardioLens，一个基于多序列心脏磁共振（CMR）成像的抗泄漏评估测试平台，该平台通过严格的报告到问答（QA）构建与验证流程，从非公开的医院存档数据构建而成。CardioLens由473,896个图像切片和13,494个经过验证的问答对构建而成，涵盖4D Cine、LGE（钆延迟增强）、灌注和T2加权成像，并评估了CMR解读的三个阶段：图像理解、报告生成和疾病诊断。在对24个最先进的多模态大语言模型的评估中，CardioLens揭示了巨大的临床现实差距。模型整体表现不佳……

    arXiv:2606.00123v2 Announce Type: replace-cross  Abstract: Multimodal Large Language Models (MLLMs) have shown strong performance on medical public benchmarks, but existing evaluations remain limited as clinically grounded assessments because they often rely on isolated inputs lacking study-level structure and simplified, recognition-style tasks that are far from real diagnostic workflows. We introduce CardioLens, a leakage-resistant evaluation testbed using multi-sequence Cardiovascular Magnetic Resonance (CMR), constructed from non-public hospital archives via a rigorous report-to-QA construction and verification pipeline. CardioLens is built from 473,896 slices and 13,494 verified QA pairs across 4D Cine, LGE, perfusion, and T2-weighted imaging, and evaluates three stages of CMR interpretation: image understanding, report generation, and disease diagnosis. Across 24 state-of-the-art MLLMs, CardioLens reveals a substantial clinical reality gap. Models perform poorly overall, with per
    
[^309]: 基于最优传输与依赖最大化的有监督分布约简

    Supervised Distributional Reduction via Optimal Transport and Dependence Maximization

    [https://arxiv.org/abs/2605.27619](https://arxiv.org/abs/2605.27619)

    提出了有监督分布约简（SDR）算法，通过将基于 FGW 目标的最优传输与显式依赖最大化相结合，学习兼顾数据内在几何结构与任务相关信号的目标感知表示。

    

    学习能够同时捕捉数据内在几何结构与目标相关结构的表示仍然是一个根本性挑战，特别是在数据约简需要在压缩与预测保真度之间取得平衡的场景中。尽管分布约简（涵盖联合聚类与降维）为数据总结提供了一种有原则的方法，但其有监督变体仍然相对缺乏探索，尽管保留任务相关信号对下游预测与决策至关重要。我们提出了有监督分布约简（Supervised Distributional Reduction, SDR），这是一种通过结合最优传输与显式依赖最大化来学习目标感知表示的算法。SDR 建立在融合 Gromov-Wasserstein（FGW）目标之上，将输入分布的关系结构与一组代表性点进行对齐，并通过一个直接的依赖项对其进行增强，该依赖项鼓励学习到的嵌入……（原文摘要在此处截断）

    arXiv:2605.27619v2 Announce Type: replace-cross  Abstract: Learning representations that capture both intrinsic data geometry and target-relevant structure remains a fundamental challenge, particularly in settings where data reduction must balance compression with predictive fidelity. While distributional reduction-encompassing joint clustering and dimensionality reduction-offers a principled way to summarize data, its supervised variants remain relatively under-explored, despite the importance of retaining task-relevant signal for downstream prediction and decision-making. We propose Supervised Distributional Reduction (SDR), an algorithm for learning target-aware representations by combining optimal transport with explicit dependence maximization. SDR builds on the Fused Gromov-Wasserstein (FGW) objective to align the relational structure of the input distribution with a set of representative points, while augmenting it with a direct dependence term that encourages the learned embedd
    
[^310]: 使用可解释的评分标准嵌入缓解标签偏差

    Mitigating Label Bias with Interpretable Rubric Embeddings

    [https://arxiv.org/abs/2605.21455](https://arxiv.org/abs/2605.21455)

    本文提出“评分标准嵌入”这一可解释表示框架，用专家定义的标准特征替代黑盒嵌入进行预测，从而在真实标签难以获取的场景（如招聘、录取）中有效缓解模型从有偏见的历史评估中继承的标签偏见。

    

    统计决策算法越来越多地被部署在难以获得真实标签的领域，例如招聘、大学录取和内容审核。在这些场景中，模型通常基于历史上的人工评估进行训练——例如，用过去的招聘决策作为求职者真实素质的代理指标。然而，如果过去的评估不公平地偏向某些群体，那么基于这些标签训练的模型可能会继承这些偏见。为了解决这一问题，我们提出基于评分标准嵌入（rubric embeddings）进行预测，这是一种表示框架，它用源自专家定义的、与潜在关注构念相一致的标准特征来替代标准的黑盒嵌入。通过将预测锚定在语义上有意义的维度上，这种方法能够防范带有偏见的代理信号。我们提供了理论和实证两方面的证据，表明在合理条件下，评分标准嵌入可以缓解标签偏差。

    arXiv:2605.21455v2 Announce Type: replace  Abstract: Statistical decision algorithms are increasingly deployed in domains where ground-truth labels are hard to obtain, such as hiring, university admissions, and content moderation. In these settings, models are typically trained on historical human evaluations -- for example, using past hiring decisions as a proxy for true applicant quality. However, if past evaluations unjustly favor certain groups, models trained on these labels may inherit those biases. To address this problem, we propose basing predictions on rubric embeddings, a representation framework that replaces standard black-box embeddings with features derived from expert-defined criteria that align with the underlying construct of interest. By anchoring predictions to semantically meaningful dimensions, this approach guards against biased proxy signals. We provide both theoretical and empirical evidence that rubric embeddings mitigate label bias under plausible conditions.
    
[^311]: MaxSketch：基于随机投影的流数据鲁棒基数估计

    MaxSketch: Robust Distinct Counting in Streams via Random Projections

    [https://arxiv.org/abs/2605.15571](https://arxiv.org/abs/2605.15571)

    提出基于随机高斯投影的最大线性概要 MaxSketch，利用学习型表示中的几何结构，在噪声流数据的鲁棒基数估计问题上大幅改进了内存消耗，突破了此前 Õ(√n/ε) 字内存的理论限制。

    

    arXiv:2605.15571v2 公告类型：replace-cross 摘要：当重复元素完全相同时，估计数据流中不同元素的个数（基数估计）问题已被充分研究。然而在现代应用场景中，观测数据是高维且含噪声的，同一对象的重复实例只是近似相似——例如，同一个人的不同图像在像素层面可能有显著差异。诸如 HyperLogLog 之类的经典概要结构依赖于相同元素具有一致的哈希值，因此在这种场景下会失效。近期关于一般度量空间中鲁棒基数估计的研究给出了使用 Õ(√n/ε) 字内存的算法，并证明了一般噪声数据集的 Ω(√n) 比特内存下界。我们证明，在学习型表示中普遍存在的几何结构下，可以显著改善内存保证。我们提出了 MaxSketch，一种由随机高斯投影构建的简单最大线性概要，并证明它能够……（摘要在此处被截断）

    arXiv:2605.15571v2 Announce Type: replace-cross  Abstract: Estimating the number of distinct elements in a data stream is well understood when repeated elements are identical. In modern settings, however, observations are high-dimensional and noisy, so repeated instances of the same object are only approximately similar -- for example, different images of the same individual may vary significantly at the pixel level. Classical sketches such as HyperLogLog rely on consistent hash values for identical elements and break down in this regime. Recent work on robust distinct counting in general metric spaces gives algorithms that use $\tilde O(\sqrt n/\varepsilon)$ words of memory and proves an $\Omega(\sqrt n)$-bit lower bound for general noisy datasets. We show that substantially improved memory guarantees are possible under geometric structure common in learned representations. We introduce MaxSketch, a simple max-linear sketch built from random Gaussian projections, and prove that it suc
    
[^312]: BioHuman：从视频中学习生物力学人体表征

    BioHuman: Learning Biomechanical Human Representations from Video

    [https://arxiv.org/abs/2605.14772](https://arxiv.org/abs/2605.14772)

    该论文构建了首个大规模视觉-生物力学对齐数据集BioHuman7M（746万帧），并提出端到端的BioHuman框架，融合运动学、图像级视觉证据与接触信息，直接从视频预测全身肌肉激活，从而连接视觉与生物力学。

    

    肌肉激活能够揭示人体运动背后的肌肉机制，然而传统的运动分析仍然集中在身体几何与运动学层面。现有的肌肉激活估计方法依赖于中间运动表征，这限制了对图像级视觉线索的获取。而缺乏将视觉观察与肌肉激活配对的大规模数据集，则进一步加剧了这一挑战。为了连接视觉与生物力学，我们开发了BioSim，用于从SMPL运动生成肌骨骼标注，并构建了BioHuman7M——一个包含746万帧、具有对齐的视觉与生物力学信息的数据集。基于该数据集，我们提出了BioHuman，一个端到端的“视频到肌肉”框架，它联合整合了运动学表征、图像级视觉证据和接触上下文来预测全身肌肉激活。时间Transformer处理相应的姿态……

    arXiv:2605.14772v2 Announce Type: replace-cross  Abstract: Muscle activations provide insights into the muscular mechanisms underlying human movement, yet traditional motion analysis remains focused on body geometry and kinematics. Existing muscle activation estimation methods rely on intermediate motion representations that limit access to visual cues at the image-level. This challenge is further compounded by the lack of large-scale datasets pairing visual observations with muscle activation. To bridge vision and biomechanics, we develop BioSim to generate musculoskeletal annotations from SMPL motion and construct BioHuman7M, a 7.46-million-frame dataset with aligned visual and biomechanical information. Building on this dataset, we propose BioHuman, an end-to-end video-to-muscle framework that jointly integrates kinematic representations, image-level visual evidence, and contact context to predict full-body muscle activations. A temporal transformer processes the corresponding pose,
    
[^313]: 双院模型：并行语言模型间的双向隐藏状态耦合

    The Bicameral Model: Bidirectional Hidden-State Coupling Between Parallel Language Models

    [https://arxiv.org/abs/2605.11167](https://arxiv.org/abs/2605.11167)

    该论文提出“双院模型”机制，通过轻量级可训练接口让两个冻结的预训练语言模型在中间隐藏状态层面进行双向、连续的同步通信，从而实现主模型与辅助模型（负责工具调用、约束求解、代码执行）的协作，无需将信息序列化为离散token。

    

    arXiv:2605.11167v2 公告类型：replace-cross 摘要：基于文本的多模型与工具增强系统通过输出词表交换消息，将每次交互序列化为离散的token。那么，两个预训练语言模型能否通过连续、并发的通道进行协调呢？双院模型通过一个可训练的神经接口将两个冻结的语言模型在中间隐藏状态层面耦合起来。在默认配置下，两个模型同步运行：主模型负责执行任务，辅助模型负责操作工具、求解约束或执行代码，两者通过一个翻译网络和一个学习到的抑制门控（约占组合参数量的~1%）互相以对方的激活值为条件。该门控仅从任务损失中学习出一种选择性通信协议，无需预设格式。我们在三种工具后端上验证了该机制。在算术任务中，通过耦合两个0.5B模型与计算器，将准确率从38%……

    arXiv:2605.11167v2 Announce Type: replace-cross  Abstract: Text-based multi-model and tool-augmented systems exchange messages through the output vocabulary, serializing every exchange into discrete tokens. Can two pretrained language models instead coordinate through a continuous, concurrent channel? The Bicameral Model couples two frozen language models through a trainable neural interface on their intermediate hidden states. In the default configuration, both models run in lockstep: a primary model drives the task while an auxiliary model operates tools, solves constraints, or executes code, with both conditioning on each other's activations through a translation network and a learned suppression gate ($\sim1\%$ of combined parameters). The gate learns a selective communication protocol from task loss alone, without a prescribed format. We demonstrate the mechanism across three tool backends. On arithmetic, coupling two 0.5B models with a calculator raises accuracy from $38\%$ for t
    
[^314]: RelFlexformer：用于可集成相对位置编码的高效注意力3D-Transformer

    RelFlexformer: Efficient Attention 3D-Transformers for Integrable Relative Positional Encodings

    [https://arxiv.org/abs/2605.10706](https://arxiv.org/abs/2605.10706)

    RelFlexformer是一类基于非均匀傅里叶变换（NU-FFT）的高效3D-Transformer模型，可通过任意可积调制函数灵活集成3D相对位置编码，将注意力计算复杂度降至O(L log L)，并将现有高效RPE注意力方法从结构化网格推广到点云等非结构化3D场景。

    

    我们提出了一类新的高效注意力机制，它应用由任意可积调制函数 $f$ 给出的通用3D相对位置编码（RPE）方法。这些机制催生了一类新的3D-Transformer模型，称为 RelFlexformers，它们能够灵活地集成这些RPE，其特点是对长度为 $L$ 的输入序列进行注意力计算的时间复杂度为 $O(L \log L)$。RelFlexformers 建立在非均匀傅里叶变换（NU-FFT）理论之上，将多种现有的高效RPE注意力方法从结构化设置（即标记均匀嵌入在无权重网格中）自然地推广到一般的非结构化异构场景，其中标记的位置任意分布在相应的3D空间中。因此，RelFlexformers 特别可以应用于点云建模。我们在大量3D数据集上的广泛实证评估证实了……

    arXiv:2605.10706v2 Announce Type: replace  Abstract: We present a new class of efficient attention mechanisms applying universal 3D Relative Positional Encoding (RPE) methods given by arbitrary integrable modulation functions $f$. They lead to the new class of 3D-Transformer models, called \textit{RelFlexformers}, flexibly integrating those RPEs, and characterized by the $O(L \log L)$ time complexity of the attention computation for the $L$-length input sequences. RelFlexformers builds on the theory of the Non-Uniform Fourier Transform (NU-FFT), naturally generalizing several existing efficient RPE-attention methods from structured settings with tokens homogeneously embedded in unweighted grids into general non-structured heterogeneous scenarios, where tokens' positions are arbitrarily distributed in the corresponding 3D spaces. As such, RelFlexformers can be applied in particular to model point clouds. Our extensive empirical evaluation on a large portfolio of 3D datasets confirms qua
    
[^315]: HyperTransport：文本到图像生成模型的摊销式条件控制

    HyperTransport: Amortized Conditioning of T2I Generative Models

    [https://arxiv.org/abs/2605.08254](https://arxiv.org/abs/2605.08254)

    HyperTransport 提出一种超网络框架，将预训练编码器（CLIP）的嵌入直接映射为激活引导干预参数并端到端训练，从而免除了每个新概念需单独优化的成本，实现对文本到图像生成模型的高效条件控制。

    

    随着基础模型能力的不断增强，高效且可靠地控制其行为变得至关重要。对这些模型进行微调可能成本高昂，而提示词虽然在实践中可用于可控性调节，却无法对所请求属性的强度提供连续、可解释的控制。这一局限推动了对激活引导技术的关注，此类技术能够对模型行为实现更稳定、更可预测的控制。然而，现有的激活引导方法需要对每个概念进行单独优化，这使其难以适用于概念集庞大、持续演化或仅在请求时才被指定的部署场景：每个新概念至少需要在目标模型上进行数分钟的优化。我们提出了 HyperTransport，这是一个超网络框架，通过将预训练编码器（在我们的实现中为 CLIP）的嵌入直接映射到干预参数，以端到端的方式进行训练，从而摊销了这一成本。

    arXiv:2605.08254v2 Announce Type: replace-cross  Abstract: As foundation models grow in capability, the ability to efficiently and reliably control their behavior becomes critical. Fine-tuning these models can be costly, and while prompting can be practical for controllability, it offers no continuous, interpretable control over the strength of a requested attribute. This limitation has driven interest in activation steering techniques that offer more stable and predictable control over model behavior. However, existing activation steering methods require per-concept optimization, which makes them ill-suited to deployment scenarios where the concept set is large, evolving, or only specified at request time: each new concept incurs at least minutes of optimization on the target model. We propose HyperTransport, a hypernetwork framework that amortizes this cost by mapping embeddings from a pretrained encoder (CLIP in our instantiation) directly to intervention parameters, trained end-to-
    
[^316]: 面向分子生成模型的更优几何表示

    Toward Better Geometric Representations for Molecule Generative Models

    [https://arxiv.org/abs/2605.07693](https://arxiv.org/abs/2605.07693)

    LENSEs通过联合训练的表示头、分子感知损失与多层次特征聚合机制，显著提升了表示条件化分子三维生成中几何表示的质量和利用效率。

    

    几何表示条件化生成将分子表示建模与三维结构生成解耦：先生成分子级表示，再以该表示为条件生成三维分子，这显著提升了生成效率和生成质量。然而，其有效性从根本上受限于表示空间的质量：来自UniMol等预训练分子编码器的表示不够平滑、存在维度坍缩问题，且在生成式训练中未能被充分挖掘利用。在本工作中，我们提出了LENSEs框架，以在表示条件化生成中更好地利用分子表示。LENSEs引入了三种互补机制：(1) 与生成器联合训练的表示头，用于聚合预训练编码器提取的多层次特征；(2) 分子感知损失，以语义信息更丰富的方式优化生成器……

    arXiv:2605.07693v2 Announce Type: replace  Abstract: Geometric representation-conditioned generation decouples molecule representation modeling from 3D structure generation: a molecule-level representation is generated first, and a 3D molecule is then generated conditioned on it, which significantly improves both efficiency and quality. However, its effectiveness is fundamentally bounded by the quality of the representation space: representations from pretrained molecular encoders such as UniMol are non-smooth, suffer from dimensional collapse, and are not fully exploited during generative training. In this work, we propose LENSEs, a framework that better exploits molecule representations in representation-conditioned generation. LENSEs introduces three complementary mechanisms: (1) a representation head, trained jointly with the generator, that aggregates multi-level features from the pretrained encoder; (2) a molecule perceptual loss that optimizes the generator in a semantically inf
    
[^317]: 语言模型对齐的理论极限

    Theoretical Limits of Language Model Alignment

    [https://arxiv.org/abs/2605.07105](https://arxiv.org/abs/2605.07105)

    该论文推导了固定KL预算下语言模型对齐所能获得的最大奖励增益的闭式表达式，发现其由Jeffreys散度而非先前认为的KL散度平方根决定，并通过将其表述为基础模型下的协方差，提出了一个能从基础模型预测可实现对齐增益的实用估计器。

    

    语言模型（LM）对齐旨在改进模型输出以反映人类偏好，同时保留基础模型的能力。最常见的对齐方法有两种：（i）强化学习，即在KL散度约束下最大化期望奖励；（ii）best-of-$N$对齐，即从$N$个候选输出中选择奖励最高的输出。尽管这些方法被广泛使用，但在给定KL预算下奖励提升的基本极限仍鲜为人知。我们通过推导固定KL预算下可达到的最大奖励增益，刻画了语言模型对齐的理论极限。我们的第一个结果给出了最优奖励提升的闭式表达式，该表达式由Jeffreys散度项支配，而非先前分析中所使用的$\sqrt{\texttt{KL}}$。我们将该表达式重新表述为基础模型下的协方差，从而得到一个实用的估计器，可以从基础模型预测可实现的 对齐增益。

    arXiv:2605.07105v2 Announce Type: replace-cross  Abstract: Language model (LM) alignment improves model outputs to reflect human preferences while preserving the capabilities of the base model. The most common alignment approaches are (i) reinforcement learning, which maximizes the expected reward under a KL divergence constraint, and (ii) best-of-$N$ alignment, which selects the highest-reward output among $N$ candidates. Despite their widespread use, the fundamental limits of reward improvement under a KL budget remain poorly understood. We characterize the limits of LM alignment by deriving the maximum achievable reward gain for a fixed KL budget. Our first result provides a closed-form expression for the optimal reward improvement, governed by a Jeffreys divergence term rather than the $\sqrt{\texttt{KL}}$ used in prior analyses. We reformulate this expression as a covariance under the base model, yielding a practical estimator that predicts achievable alignment gains from base mod
    
[^318]: Christoffel-DPS：扩散后验采样中针对任意分布的最优传感器布置

    Christoffel-DPS: Optimal sensor placement in diffusion posterior sampling for arbitrary distributions

    [https://arxiv.org/abs/2605.06861](https://arxiv.org/abs/2605.06861)

    该论文提出Christoffel-DPS方法，将最优传感器布置融入扩散后验采样框架，突破了经典方法依赖高斯假设的局限，能够针对任意复杂分布进行最优传感器选择。

    

    状态估计是科学、工程和控制应用中的一项关键任务。由于重构的可靠性取决于传感器的数量和位置，因此在测量稀疏且昂贵的场景中，最优传感器布置（OSP）至关重要。经典的最优传感器布置方法依赖于高斯假设，因此无法处理许多现实世界系统中遇到的复杂分布。基于生成模型的重构，即传感器引导的扩散后验采样（DPS），已成为一种从高度复杂分布中重构状态的有前景的技术。然而，现有的传感器选择方法要么需要不切实际的大量传感器，要么只是模拟经典的最优传感器布置方法，这造成了现代恢复模型与经典最优传感器布置工具之间的不匹配，从而促使人们需要从根本上全新的最优传感器布置思想，以匹配强大恢复模型近期的进展。

    arXiv:2605.06861v2 Announce Type: replace  Abstract: State estimation is a critical task in scientific, engineering and control applications. Since the reliability of reconstructions depends on the number and position of sensors, optimal sensor placement (OSP) is essential in scenarios where measurements are sparse and expensive. Classical OSP approaches rely on Gaussian assumptions and are consequently unable to account for the complex distributions encountered in many real-world systems. Generative-model-based reconstruction using sensor guided diffusion posterior sampling (DPS) has emerged as a promising technique for reconstructing states from highly complex distributions. However, existing sensor-selection methods either require unrealistically many sensors or emulate classical OSP, creating a mismatch between modern recovery models with classical OSP tools motivating the need for fundamentally new ideas towards OSP that match the recent advances made in powerful recovery models. 
    
[^319]: 记忆植入：面向大语言模型引导的潜在空间KV缓存操控

    Memory Inception: Latent-Space KV Cache Manipulation for Steering LLMs

    [https://arxiv.org/abs/2605.06225](https://arxiv.org/abs/2605.06225)

    提出了一种无需训练的记忆植入（MI）方法，通过在选定层注入由文本导出的KV缓存，在潜在注意力空间中引导大语言模型，实现了优于激活引导、可与提示方法媲美的控制效果，并支持对话中途的行为更新。

    

    引导大语言模型通常通过指令提示或激活引导两种方式实现。提示方法往往能提供较强的控制能力，但需要在每一层缓存引导词元，并可能在长对话交互中造成混乱；激活引导虽然紧凑，但通常效果较弱，且不支持大型结构化的提醒内容。我们提出了记忆植入，这是一种无需训练的方法，通过仅在选定层插入由文本导出的键值缓存库，在潜在注意力空间中对模型进行引导。MI并不在整个提示缓存中实体化提醒内容，而是将引导视为选择性的KV分配，仅在模型路由至相应位置时注入潜在槽位。在匹配的个性化引导任务上，MI取得了最佳的整体控制—漂移权衡，在与提示方法保持竞争力的同时，始终优于CAA（上下文感知激活引导）。在可更新引导方面，MI支持对话中途的行为转变，而无需重写可见的文本内容。

    arXiv:2605.06225v3 Announce Type: replace-cross  Abstract: Steering large language models (LLMs) is usually done by either instruction prompting or activation steering. Prompting often gives strong control, but caches guidance tokens at every layer and can clutter long interactions; activation steering is compact but typically weaker and does not support large structured reminders. We introduce memory inception (MI), a training-free method that steers in latent attention space by inserting text-derived key-value (KV) banks only at selected layers. Rather than materializing reminder content throughout the prompt cache, MI treats steering as selective KV allocation, injecting latent slots only where the model routes to them. On matched personality-steering tasks, MI gives the best overall control--drift trade-off, remaining competitive with prompting while consistently outperforming CAA. On updateable guidance, MI supports mid-conversation behavior shifts without rewriting the visible tr
    
[^320]: MIMIC：面向生物分子的生成式多模态基础模型

    MIMIC: A Generative Multimodal Foundation Model for Biomolecules

    [https://arxiv.org/abs/2604.24506](https://arxiv.org/abs/2604.24506)

    MIMIC是在新构建的多模态生物分子数据集LORE上训练的生成式多模态基础模型，能够从部分观测的模态出发，跨基因组、转录组和蛋白质组重建或生成缺失的生物分子状态成分，并在下游RNA和蛋白质任务上达到最先进水平。

    

    生物学功能源于序列、结构、调控、进化与细胞环境中相互耦合的约束条件，然而大多数生物学基础模型仅针对单一模态或固定的前向任务进行训练。我们在LORE数据集上训练了MIMIC——一个生成式多模态基础模型。LORE是我们新构建的数据集，它在部分观测的生物分子状态下对齐了核酸、蛋白质、进化、结构、调控以及语义/上下文等多种模态。基于任意观测到的模态子集，其分轨编码器-解码器能够跨基因组、转录组和蛋白质组重建或生成缺失的状态成分。多模态输入相比仅序列输入能够持续提升序列重建性能。MIMIC学到的表征使其在下游RNA和蛋白质任务上取得了最先进的结果。其联合生成模型支持异构体感知的推理，进一步提升了其最先进的剪接预测能力。

    arXiv:2604.24506v2 Announce Type: replace  Abstract: Biological function emerges from coupled constraints across sequence, structure, regulation, evolution, and cellular context, yet most biological foundation models are trained on one modality or for a fixed forward task. We trained MIMIC, a generative multimodal foundation model, on LORE, our newly curated dataset aligning nucleic acid, protein, evolutionary, structural, regulatory, and semantic/contextual modalities in partially observed biomolecular states. From any subset of observed modalities, its split-track encoder-decoder reconstructs or generates missing state components across the genome, transcriptome, and proteome. Multimodal inputs consistently improve sequence reconstruction over sequence-only inputs. MIMIC's learned representations enable state-of-the-art results on downstream RNA and protein tasks. Its joint generative model enables isoform-aware inference, improving on its state-of-the-art splicing predictions. It ac
    
[^321]: DistortBench：视觉语言模型图像失真识别能力基准测试

    DistortBench: Benchmarking Vision Language Models on Image Distortion Identification

    [https://arxiv.org/abs/2604.19966](https://arxiv.org/abs/2604.19966)

    研究者提出DistortBench基准，用13,500个涵盖27种失真类型和五个严重程度的四选一问题评估18个视觉语言模型，发现最佳模型准确率仅61.9%、仍低于人类基线65.7%，表明当前VLM对低级图像退化的感知能力明显不足。

    

    视觉语言模型（VLM）正日益应用于对低级图像退化敏感的场景中，包括内容审核、图像恢复和质量监控。然而，它们识别失真类型和严重程度的能力仍鲜为人知。我们提出了DistortBench，一个用于评估VLM无参考失真感知能力的诊断性基准。DistortBench包含13,500个四选一问题，涵盖27种失真类型、六个感知类别和五个严重程度级别：其中25种失真继承自KADID-10k的校准，另外两种新增的旋转失真则采用基于角度的单调级别。我们评估了18个视觉语言模型，包括来自五个系列的17个开源权重模型和一个专有模型。尽管这些模型在高级视觉语言任务上表现出色，但最佳模型的准确率仅为61.9%，略低于人类多数投票基线的65.7%（个体平均为60.2%），表明低级……

    arXiv:2604.19966v2 Announce Type: replace-cross  Abstract: Vision-language models (VLMs) are increasingly used in settings where sensitivity to low-level image degradations matters, including content moderation, image restoration, and quality monitoring. Yet their ability to recognize distortion type and severity remains poorly understood. We present DistortBench, a diagnostic benchmark for no-reference distortion perception in VLMs. DistortBench contains 13,500 four-choice questions covering 27 distortion types, six perceptual categories, and five severity levels: 25 distortions inherit KADID-10k calibrations, while two added rotation distortions use monotonic angle-based levels. We evaluate 18 VLMs, including 17 open-weight models from five families and one proprietary model. Despite strong performance on high-level vision-language tasks, the best model reaches only 61.9% accuracy, just below the human majority-vote baseline of 65.7% (average individual: 60.2%), indicating that low-l
    
[^322]: TabRSI：基于分层组对比优化的表格语言模型递归自我改进

    TabRSI: Recursive Self-Improvement of Tabular Language Models via Stratified Group Contrast Optimization

    [https://arxiv.org/abs/2604.18966](https://arxiv.org/abs/2604.18966)

    该论文提出TabRSI递归后训练框架及分层组对比优化方法，使表格语言模型与统计反馈模型（真伪判别器和评分器）在多轮迭代中共同自适应，从而实现表格合成模型的递归自我改进。

    

    递归自我改进使语言模型能够通过学习对自身生成输出的反馈来改进其行为。将这一范式扩展到表格数据合成具有挑战性，因为单个合成记录缺乏唯一正确答案，且生成质量取决于合成数据总体的统计特性。我们提出了TabRSI，这是一个递归后训练框架，其中表格语言模型与其统计反馈模型在连续多轮中共同自适应。在每一轮中，当前生成器产生两个独立的合成数据池：一个用于重新拟合真实数据与合成数据的判别器，另一个由更新后的评分器进行排序以指导策略更新。我们进一步提出了分层组对比优化，该方法将生成的记录划分为高奖励与低奖励两个层级，并优化两者之间的平均策略/参考对数似然比对比

    arXiv:2604.18966v3 Announce Type: replace-cross  Abstract: Recursive self-improvement enables language models to refine their behavior by learning from feedback on their own generated outputs. Extending this paradigm to tabular synthesis is challenging, as individual synthetic records lack unique correct answers and generation quality depends on the statistical properties of the synthetic population. We introduce TabRSI, a recursive post-training framework in which a tabular language model and its statistical feedback model adapt together over successive rounds. At each round, the current generator produces two independent synthetic pools: one is used to refit a real-versus-synthetic discriminator, while the other is ranked by the refreshed scorer to guide policy updates. We further propose Stratified Group Contrast Optimization (SGCO), which partitions generated records into high- and low-reward strata and optimizes the contrast between their mean policy/reference log-likelihood ratio
    
[^323]: 针对已部署电能质量扰动分类器的后验不确定性感知解释方法——基于拉普拉斯近似

    Post-Hoc Uncertainty-Aware Explanations for Deployed Power Quality Disturbance Classifiers via Laplace Approximation

    [https://arxiv.org/abs/2604.13658](https://arxiv.org/abs/2604.13658)

    本文提出了一种基于拉普拉斯近似的后验贝叶斯解释方法，为已部署的电能质量扰动分类器提供带可靠性度量的不确定性感知解释，无需重新训练即可增强特征性事件的定位清晰度。

    

    深度学习分类器在电能质量扰动（PQD）识别中达到了高准确率，但现有的解释方法仅返回单一的确定性归因图，且无法提供其可靠性的度量。本文开发了一种针对已训练PQD分类器的后验贝叶斯解释（B-explanation）方法。通过计算高效的拉普拉斯近似，将训练好的网络转换为近似的参数后验分布，而无需重新训练；随后，将遮挡敏感性传播至后验样本，以生成扰动定位图的分布。该分布的百分位数汇总产生具有无分布覆盖带的解释：在低百分位数下的共识汇总能显著增强对特征性事件（如电压暂降、暂升和振荡瞬变）的定位清晰度，带宽指示了每个归因的可靠性，而其余扰动类型则显示出类别差异。

    arXiv:2604.13658v2 Announce Type: replace  Abstract: Deep learning classifiers achieve high accuracy in power quality disturbance (PQD) recognition, but existing explanation methods return a single deterministic attribution map and provide no measure of its reliability. This paper develops a post-hoc Bayesian explanation (B-explanation) method for trained PQD classifiers. A computationally efficient Laplace approximation converts the trained network into an approximate parameter posterior without retraining, and occlusion sensitivity is propagated through posterior samples to produce a distribution over disturbance-localization maps. Percentile summaries of this distribution yield explanations with distribution-free coverage bands: consensus summaries at low percentiles sharpen localization significantly for distinctive events such as sags, swells, and oscillatory transients, the band width indicates the reliability of each attribution, and the remaining disturbance types show class-de
    
[^324]: FedRio：基于协同强化对比对抗蒸馏的个性化联邦社交机器人检测

    FedRio: Personalized Federated Social Bot Detection via Cooperative Reinforced Contrastive Adversarial Distillation

    [https://arxiv.org/abs/2604.10678](https://arxiv.org/abs/2604.10678)

    提出FedRio框架，通过自适应消息传递的图神经网络骨干、基于生成对抗网络的联邦知识提取机制以及协同强化对比对抗蒸馏，在保护数据分布异质性的同时实现跨平台知识共享的个性化社交机器人检测。

    

    社交机器人检测对于在线社交平台的稳定性和安全至关重要。然而，当前最先进的机器人检测模型大多是在孤立环境下开发的，忽视了利用跨平台共享检测模式来提升性能并及时识别新出现的机器人变体的好处。跨平台数据分布的异质性进一步增加了设计有效跨平台检测框架的难度。为了应对这些挑战，我们提出了FedRio（通过协同强化对比对抗蒸馏实现的个性化联邦社交机器人检测）。我们首先引入了一个自适应消息传递模块作为每个客户端的图神经网络骨干。为了促进全局数据分布的高效知识共享，我们设计了一种基于生成对抗网络的联邦知识提取机制。此外，我们采用了多阶段对抗……

    arXiv:2604.10678v2 Announce Type: replace  Abstract: Social bot detection is critical to the stability and security of online social platforms. However, current state-of-the-art bot detection models are largely developed in isolation, overlooking the benefits of leveraging shared detection patterns across platforms to improve performance and promptly identify emerging bot variants. The heterogeneity of data distributions across platforms further complicates the design of an effective cross-platform detection framework. To address these challenges, we propose FedRio (Personalized Federated Social Bot Detection with Cooperative Reinforced Contrastive Adversarial Distillation). We first introduce an adaptive message-passing module as the graph neural network backbone for each client. To facilitate efficient knowledge sharing of global data distributions, we design a federated knowledge extraction mechanism based on generative adversarial networks. Additionally, we employ a multi-stage adv
    
[^325]: EvoLen：面向DNA语言模型的进化引导分词方法

    EvoLen: Evolution-Guided Tokenization for DNA Language Model

    [https://arxiv.org/abs/2604.08698](https://arxiv.org/abs/2604.08698)

    提出EvoLen分词器，通过将进化分层与长度感知解码相结合，把进化信息直接融入DNA语言模型的分词过程，从而优先保留调控基序等功能性序列模式。

    

    分词（token）是DNA语言模型（DNALMs）中表征的基本单元，然而其设计仍未得到充分探索。与自然语言不同，DNA缺乏固有的分词边界或预定义的组合规则，这使得分词成为一个基础性的建模决策，而非自然给定的选择。虽然现有的方法（如字节对编码BPE）擅长捕捉反映人类语言规律的词元结构，但DNA是按照生物学功能和进化约束来组织的，而非遵循语言惯例。我们认为，DNA分词应当优先考虑功能性序列模式，例如调控基序（regulatory motifs）——即在进化约束下形成的、通常在物种间保守的短重复片段。我们通过EvoLen将进化信息直接融入分词过程，这是一种结合了进化分层（evolutionary stratification）与长度感知解码（length-aware decoding）的分词器，以更好地保留……

    arXiv:2604.08698v2 Announce Type: replace  Abstract: Tokens serve as the basic units of representation in DNA language models (DNALMs), yet their design remains underexplored. Unlike natural language, DNA lacks inherent token boundaries or predefined compositional rules, making tokenization a fundamental modeling decision rather than a naturally specified one. While existing approaches like byte-pair encoding (BPE) excel at capturing token structures that reflect human-generated linguistic regularities, DNA is organized by biological function and evolutionary constraint rather than linguistic convention. We argue that DNA tokenization should prioritize functional sequence patterns like regulatory motifs-short, recurring segments under evolutionary constraint and typically preserved across species. We incorporate evolutionary information directly into the tokenization process through EvoLen, a tokenizer that combines evolutionary stratification with length-aware decoding to better prese
    
[^326]: 基于图的动态专家选择的个性化联邦学习

    Graph-Based Dynamic Expert Selection for Personalized Federated Learning

    [https://arxiv.org/abs/2603.28006](https://arxiv.org/abs/2603.28006)

    该论文提出了FedDES，一种基于图的实例级个性化联邦学习方法，将客户端模型视为专家，并针对目标客户端的每个样本动态选择最相关的专家进行知识迁移，同时支持异构模型架构，从而同时缓解客户端间和客户端内部的负迁移问题。

    

    个性化联邦学习旨在缓解当全局模型在数据异构的客户端之间共享时产生的负迁移问题。然而，大多数个性化联邦学习方法在跨客户端知识到达目标客户端之前就对其进行了整合，因此知识会从所有源客户端进行迁移，而不考虑其相关性。除了这种对客户端间异质性的粗粒度处理之外，先前的研究工作在很大程度上忽视了客户端内部的异质性，只关注客户端级别的个性化，尽管源客户端的相关性在目标客户端的不同样本之间可能有所不同。少数通过选择性知识迁移或实例级适配来提供更细粒度个性化的策略，通常假设所有客户端使用共同的模型架构，从而无法使用最适合每个客户端的模型。为了解决这些局限性，我们提出了FedDES（联邦动态专家选择），这是一种实例级的个性化联邦学习方法，它将客户端……（原文摘要在此处截断，后续内容缺失）

    arXiv:2603.28006v2 Announce Type: replace  Abstract: Personalized federated learning (pFL) aims to mitigate negative transfer that arises when a global model is shared across clients with heterogeneous data. Yet most pFL methods consolidate cross-client knowledge before it reaches a target client, so knowledge is transferred from all source clients regardless of their relevance. Beyond this coarse treatment of inter-client heterogeneity, prior work has largely overlooked intra-client heterogeneity, focusing on client-level personalization even though the relevance of source clients can vary across a target client's samples. The few strategies that provide finer-grained personalization through selective knowledge transfer or instance-level adaptation often assume a common model architecture, precluding the use of the models best suited to each client. To address these limitations, we introduce FedDES (Federated Dynamic Expert Selection), an instance-level pFL approach that treats client
    
[^327]: 面向科学图像生成的不确定性感知分布到分布流匹配

    Uncertainty-Aware Distribution-to-Distribution Flow Matching for Scientific Image Generation

    [https://arxiv.org/abs/2603.21717](https://arxiv.org/abs/2603.21717)

    该论文提出保持边缘分布的随机流匹配（SFM）及其贝叶斯扩展BSFM，并配合AVUQ方差缩减不确定性量化方法，为科学图像生成提供跨实验室与设备的泛化能力以及分布外样本的可靠检测能力。

    

    分布到分布的生成模型支持多种科学图像生成任务，包括建模细胞扰动响应以及跨条件的医学图像转换。可信的生成需要两方面特性：可靠性（即在实验室、设备和实验条件之间进行泛化的能力）以及可问责性（即检测预测可能不可靠的分布外样本的能力）。我们利用随机流匹配（SFM），这是流匹配的一种保持边缘分布的随机扩展，可在分布偏移下提升泛化能力。SFM通过引入扩散项以及学习到的基于分数的漂移校正来增强确定性流，在建模条件变异性的同时保留学习到的传输边缘分布。在SFM的基础上，我们引入贝叶斯随机流匹配（BSFM）作为配套的不确定性量化机制，并开发了AVUQ（对偶变量方差缩减不确定性量化……）（注：原文摘要在此处被截断）

    arXiv:2603.21717v5 Announce Type: replace  Abstract: Distribution-to-distribution generative models support scientific image generation tasks ranging from modeling cellular perturbation responses to translating medical images across conditions. Trustworthy generation requires reliability, or generalization across labs, devices, and experimental conditions, and accountability, or detecting out-of-distribution cases where predictions may be unreliable. We leverage Stochastic Flow Matching (SFM), a marginal-preserving stochastic extension of flow matching for improved generalization under distribution shift. SFM augments deterministic flows with a diffusion term together with a learned score-based drift correction, retaining the learned transport marginals while modeling conditional variability. Building on SFM, we introduce Bayesian Stochastic Flow Matching (BSFM) as a companion uncertainty quantification mechanism and develop AVUQ (Antithetic Variance-reduction Uncertainty Quantificatio
    
[^328]: 自正则化学习方法

    Self-Regularized Learning Methods

    [https://arxiv.org/abs/2603.17160](https://arxiv.org/abs/2603.17160)

    本文提出了“自正则化”这一通用分析框架，无需显式正则化即可刻画梯度下降、镜像下降和邻近点等算法的隐式复杂度控制机制，并证明只需算法满足自正则化性质即可获得极小极大最优的统计收敛速率。

    

    我们提出了一个基于“自正则化”概念的用于分析学习算法的通用框架，该框架刻画了无需显式正则化即可实现的隐式复杂度控制。这一工作的动机来自先前的观察：许多算法（如基于梯度下降的学习）都表现出隐式正则化现象。简而言之，对于一个自正则化算法，其预测器的复杂度本质上由达到相同经验风险的最简单比较函数的复杂度所控制。我们将该框架应用于（近似）正则化经验风险最小化、（预条件化的）Banach空间镜像下降算法（该算法涵盖了经典的Hilbert空间梯度下降）以及邻近点算法。基于自正则化的概念，我们对这类算法进行了全面的统计分析，包括极小极大最优速率，此时只需证明该算法是自正则化的即可——所有其余的要求……

    arXiv:2603.17160v2 Announce Type: replace-cross  Abstract: We introduce a general framework for analyzing learning algorithms based on the notion of self-regularization, which captures implicit complexity control without requiring explicit regularization. This is motivated by previous observations that many algorithms, such as gradient-descent based learning, exhibit implicit regularization. In a nutshell, for a self-regularized algorithm the complexity of the predictor is inherently controlled by that of the simplest comparator achieving the same empirical risk. We apply this framework to (approximate) regularized empirical risk minimization, (pre-conditioned) Banach space mirror descent, which covers classic Hilbert space gradient descent, and proximal point algorithms. Building on self-regularization, we provide a thorough statistical analysis of such algorithms including minmax-optimal rates, where it suffices to show that the algorithm is self-regularized -- all further requiremen
    
[^329]: 粒子到平均场多智能体系统中相互作用核与扩散核的发现

    Discovery of interaction and diffusion kernels in particle-to-mean-field multi-agent systems

    [https://arxiv.org/abs/2603.15927](https://arxiv.org/abs/2603.15927)

    本文提出一种数据驱动框架，通过稀疏回归直接从有限的轨迹数据中识别随机多智能体系统的非局域相互作用核与扩散项，无需观测成对相互作用或任何先验知识。

    

    我们提出了一个数据驱动框架，用于学习随机多智能体系统中的相互作用核。该方法旨在直接从轨迹数据中识别非局域相互作用项与扩散项的函数形式，而无需任何关于底层相互作用结构的先验知识。从一个离散的随机二元相互作用模型出发，我们将逆问题表述为在由紧支撑基函数（如分段线性多项式）张成的结构化有限维空间中的一系列稀疏回归任务。特别地，我们假设智能体之间的成对相互作用无法被直接观测，且仅有有限的轨迹数据可用。为应对这些挑战，我们提出了两种互补的识别策略，其中第一种基于随机批次采样，在保持完整动力学统计结构的同时补偿潜在相互作用的影响。

    arXiv:2603.15927v2 Announce Type: replace  Abstract: We propose a data-driven framework to learn interaction kernels in stochastic multi-agent systems. Our approach aims at identifying the functional form of nonlocal interaction and diffusion terms directly from trajectory data, without any a priori knowledge of the underlying interaction structure. Starting from a discrete stochastic binary-interaction model, we formulate the inverse problem as a sequence of sparse regression tasks in structured finite-dimensional spaces spanned by compactly supported basis functions, such as piecewise linear polynomials. In particular, we assume that pairwise interactions between agents are not directly observed and that only limited trajectory data are available. To address these challenges, we propose two complementary identification strategies. The first based on random-batch sampling, which compensates for latent interactions while preserving the statistical structure of the full dynamics in expe
    
[^330]: 面向预训练模型持续微调中无参数检索的表示学习

    Learning Representations for Parameter-Free Retrieval in Continual Fine-Tuning of Pre-Trained Models

    [https://arxiv.org/abs/2603.13235](https://arxiv.org/abs/2603.13235)

    该论文提出一种利用任务自适应表示的分布结构实现无参数检索微调模块的新型持续学习框架，从而避免检索函数本身的灾难性遗忘，在适应性与知识保留之间取得平衡。

    

    持续学习旨在让模型按顺序适应新任务，同时保持模型在早期任务上的性能，尽管这些任务的数据已不再可用。许多最先进的方法利用预训练骨干网络并辅以轻量级微调模块，以在表示的适应性与知识保留之间取得平衡。然而，基于检索的方法通常在推理阶段通过持续学习的检索函数来检索微调模块，而这些检索函数本身容易受到灾难性遗忘的影响。另一类无检索方法则在固定的预训练或预微调表示空间上学习预测机制，避免了表示更新引发的遗忘，但代价是牺牲了适应性。为了克服这些问题，我们开发了一种新颖的持续学习框架，通过利用任务自适应表示的分布结构来实现无参数检索。我们的关键洞察是：微调模块可以不在……（原文摘要在此处截断）

    arXiv:2603.13235v2 Announce Type: replace  Abstract: Continual learning (CL) aims to adapt models to new tasks sequentially while preserving performance on earlier tasks whose data are no longer available. Many state-of-the-art (SOTA) methods leverage a pre-trained backbone augmented with lightweight fine-tuning modules to balance representation adaptability and knowledge retention. However, retrieval-based methods often retrieve fine-tuning modules at inference via continually learned retrieval functions that are themselves vulnerable to catastrophic forgetting. Alternatively, retrieval-free methods learn prediction mechanisms over a fixed pre-trained or pre-tuned representation space, avoiding forgetting induced by representation updates at the cost of adaptability. To overcome, we develop a novel CL framework that enables parameter-free retrieval by exploiting the distributional structures of task-adaptive representations. Our key insight is fine-tuning modules can be learned not on
    
[^331]: 物理访问约束下的操作可学习性：粗粒化测量与量子复制复杂度

    Operational Learnability under Physical Access Constraints: Coarse-Grained Measurements and Quantum Copy Complexity

    [https://arxiv.org/abs/2603.00417](https://arxiv.org/abs/2603.00417)

    本文提出“物理感知可学习性”框架，以操作性的可区分性为核心原则，证明粗粒化测量等物理访问约束可使完全访问下可学习的任务变得不可学习，并引入量子复制复杂度刻画学习所需的物理资源。

    

    学习理论将数据视为由抽象神谕提供的样本，而物理学习者只能通过具体的实验来访问环境。有限的探测器分辨率、有限次数的量子态制备以及对信息处理的限制，决定了哪些区分能够传递给学习者。在此，我们提出了“物理感知可学习性”的概念，在保持统计任务不变的同时，将物理模型及其资源预算显式化。我们的核心原则是操作性的：当不同环境需要不相容的决策时，只有在允许的实验能够保留它们之间足够可区分性的前提下，成功的学习才有可能实现。基于这一原则，我们证明粗粒化测量可以使一个在完全访问下可学习的任务变得不可学习，而由测量单元构造的假设则定义了一个独特的商任务。对于一个固定的有限划分，我们

    arXiv:2603.00417v2 Announce Type: replace  Abstract: Learning theory treats data as samples supplied by an abstract oracle, whereas a physical learner accesses environment only through a concrete experiment. Finite detector resolution, a limited number of quantum-state preparations, and restrictions on information processing determine which distinctions can reach the learner. Here, we formulate ``physics-aware learnability'' to keep the statistical task fixed while making the physical model and its resource budget explicit. Our central principle is operational: when different environments require incompatible decisions, successful learning is possible only if the allowed experiment preserves sufficient distinguishability between them. Based on this principle, we show that coarse-grained measurements can make a task impossible even when it is learnable under full access, while hypotheses constructed from measurement cells define a distinct quotient task. For a fixed finite partition, we
    
[^332]: SimVLA：通过受控消融实验归因VLA模型的性能提升

    SimVLA: Attributing Gains in VLA Models Through Controlled Ablation

    [https://arxiv.org/abs/2602.18224](https://arxiv.org/abs/2602.18224)

    该论文提出刻意极简的VLA基线模型SimVLA作为受控实验平台，通过单变量消融实验发现训练动态（而非架构或任务配置）才是VLA模型性能提升的最大驱动因素，可带来约54%–94%的性能波动。

    

    视觉-语言-动作（VLA）模型通常将架构变更与不同的预训练数据、骨干网络规模和优化方案捆绑在一起，这使得究竟是什么因素真正推动了进步变得模糊不清。我们提出了SimVLA——一个刻意极简的VLA模型，即一个标准的视觉-语言骨干网络加上一个轻量级的连续动作头——作为解决这一归因问题的受控实验平台；我们的贡献是方法论和实证层面的（一项受控归因研究和一个最小基线校准），而非一种新技术。在LIBERO、CALVIN、WidowX和Google Robot四个基准上，一次只改变一个变量的消融实验表明，训练动态是测量出的最大驱动因素，可产生约54%–94%的性能波动，而在匹配设置下，任务配置和架构的影响较小。尽管SimVLA使用了小型骨干网络，且在针对基准的训练之前没有进行额外的大规模机器人数据VLA预训练，其仍达到了98.6%的……

    arXiv:2602.18224v2 Announce Type: replace-cross  Abstract: Vision-Language-Action (VLA) models often bundle architectural changes with different pretraining data, backbone scales, and optimization recipes, obscuring what actually drives progress. We introduce SimVLA, a deliberately minimal VLA, a standard vision-language backbone with a lightweight continuous-action head, as a controlled testbed for this attribution problem; our contribution is methodological and empirical (a controlled attribution study and a minimal-baseline calibration), not a new technique. Across LIBERO, CALVIN, WidowX, and Google Robot, one-knob-at-a-time ablations show that training dynamics are the largest measured driver, producing performance swings of $\Delta$$\approx$54--94\%, while task configuration and architecture have smaller effects under matched settings. Despite using a small backbone and no additional large-scale robot-data VLA pretraining before benchmark-specific training, SimVLA reaches 98.6\% a
    
[^333]: 基于多个预训练模型的线性回归迁移学习：通过过参数化去偏从更多预训练模型中获益

    Transfer Learning of Linear Regression with Multiple Pretrained Models: Benefiting from More Pretrained Models via Overparameterization Debiasing

    [https://arxiv.org/abs/2602.16531](https://arxiv.org/abs/2602.16531)

    该论文研究了利用多个可能过参数化的预训练模型进行线性回归迁移学习，证明了使用足够多的过参数化预训练模型有助于迁移学习，并提出了一种简单的去偏方法来克服预训练模型的过参数化偏差。

    

    我们研究了针对线性回归任务的迁移学习，使用多个可能过参数化的最小二乘预训练模型。我们将目标学习任务表述为一个优化问题，即在目标数据集上最小化平方误差，同时对学习到的模型与预训练模型之间的距离施加惩罚。我们解析地给出了学习到的目标模型的测试误差，并提供了相应的实证评估。我们的结果阐明了何时使用更多预训练模型可以改善迁移学习。具体而言，如果预训练模型是过参数化的，使用足够多的预训练模型对于实现有益的迁移学习非常重要。然而，学习可能会受到预训练模型过参数化偏差的损害，即最小 $\ell_2$ 范数解被限制在高维参数空间中由训练样本张成的小子空间内。我们提出了一种简单的去偏方法。

    arXiv:2602.16531v2 Announce Type: replace  Abstract: We study transfer learning for a linear regression task using several least-squares pretrained models that can be overparameterized.   We formulate the target learning task as optimization that minimizes squared errors on the target dataset with a penalty on the distance of the learned model from the pretrained models.   We analytically formulate the test error of the learned target model and provide the corresponding empirical evaluations.   Our results elucidate when using more pretrained models can improve transfer learning.   Specifically, if the pretrained models are overparameterized, using sufficiently many of them is important for beneficial transfer learning. However, the learning may be compromised by overparameterization bias of pretrained models, i.e., the minimum $\ell_2$-norm solution's restriction to a small subspace spanned by the training examples in the high-dimensional parameter space. We propose a simple debiasing
    
[^334]: 基于波散射的解锁反向传播算法

    Unlocked Backpropagation using Wave Scattering

    [https://arxiv.org/abs/2602.10461](https://arxiv.org/abs/2602.10461)

    该论文通过引入额外的“优化时间”维度，将反向传播重新表述为具有有限传播速度的对向波变量之间的散射问题，从而推导出一系列无需前向-后向锁定的解锁算法用于训练神经网络。

    

    机器学习中的反向传播算法与最优控制理论中的最大值原理都被表述为两点边值问题，从而导致了一种“前向-后向”锁定。我们通过引入一个额外的“优化时间”维度，将最优控制中的最大值原理重新表述为一个双曲初值问题。我们引入具有有限传播速度的对向传播波变量，并将优化问题重新表述为这些波变量之间的散射关系。这种对原问题的松弛可以解释为一个物理系统，该系统通过达到平衡并改变其物理性质来最小化反射。我们将这一连续统理论进行离散化，推导出一系列完全解锁的算法，适用于训练神经网络。通过要求耗散和最小化反射，可以推导出不同的参数动力学，包括梯度下降。

    arXiv:2602.10461v2 Announce Type: replace-cross  Abstract: Both the backpropagation algorithm in machine learning and the maximum principle in optimal control theory are posed as a two-point boundary problem, resulting in a ``forward-backward'' lock. We derive a reformulation of the maximum principle in optimal control as a hyperbolic initial value problem by introducing an additional ``optimization time'' dimension. We introduce counter-propagating wave variables with finite propagation speed and recast the optimization problem in terms of scattering relationships between them. This relaxation of the original problem can be interpreted as a physical system that equilibrates and changes its physical properties in order to minimize reflections. We discretize this continuum theory to derive a family of fully unlocked algorithms suitable for training neural networks. Different parameter dynamics, including gradient descent, can be derived by demanding dissipation and minimization of refle
    
[^335]: 反事实地图：它们是什么以及如何找到它们

    Counterfactual Maps: What They Are and How to Find Them

    [https://arxiv.org/abs/2602.09128](https://arxiv.org/abs/2602.09128)

    该论文提出“反事实地图”这一创新概念，利用树集成可压缩为带标签超矩形划分的几何结构，将反事实搜索转化为最近区域搜索问题，从而为树集成模型提供了一种兼具最优性保证与高效性的全局追索表示方法。

    

    反事实解释是可解释机器学习的核心工具，然而对于复杂模型精确计算反事实仍然具有挑战性。对于树集成模型，预测在大量轴对齐超矩形上呈分段常数，这意味着一个点的最优反事实对应于其在选定度量下到具有不同标签的最近矩形的投影。现有方法大多忽视了这种几何结构，要么依赖于没有最优性保证的启发式方法，要么依赖于无法扩展到交互式使用的混合整数规划公式。在这项工作中，我们通过最近区域搜索的视角重新审视反事实生成，并引入了“反事实地图”——一种全局的追索表示。利用任何树集成都可以压缩为等效的带标签超矩形划分这一事实，我们将反事实搜索转化为……

    arXiv:2602.09128v3 Announce Type: replace  Abstract: Counterfactual explanations are a central tool in interpretable machine learning, yet computing them exactly for complex models remains challenging. For tree ensembles, predictions are piecewise constant over a large collection of axis-aligned hyperrectangles, implying that an optimal counterfactual for a point corresponds to its projection onto the nearest rectangle with an alternative label under a chosen metric. Existing methods largely overlook this geometric structure, relying either on heuristics with no optimality guarantees or on mixed-integer programming formulations that do not scale to interactive use. In this work, we revisit counterfactual generation through the lens of nearest-region search and introduce \emph{counterfactual maps}, a global representation of recourse. Leveraging the fact that any tree ensemble can be compressed into an equivalent partition of labeled hyperrectangles, we cast counterfactual search as the
    
[^336]: Live-Evo：基于持续反馈的智能体记忆在线演化

    Live-Evo: Online Evolution of Agentic Memory from Continuous Feedback

    [https://arxiv.org/abs/2602.02369](https://arxiv.org/abs/2602.02369)

    Live-Evo 提出了一种在线自演化记忆系统，通过经验库与元指导库将经验内容与使用方式解耦，并依据持续反馈动态更新经验权重，使 LLM 智能体能够在真实分布偏移和持续反馈下持续学习。

    

    大型语言模型（LLM）智能体正越来越多地配备记忆，即存储的经验和可复用的指导，用以提升任务求解能力。近期的自演化系统会基于交互结果来更新记忆，但大多数现有演化流程都是针对静态的训练/测试划分设计的，仅通过折叠静态基准来近似在线学习，因此在真正的分布偏移和持续反馈下表现脆弱。我们提出 Live-Evo，一个能够随时间从持续流入的数据流中学习的在线自演化记忆系统。Live-Evo 通过经验库和元指导库，将“发生了什么”与“如何使用它”解耦，针对每个任务从检索到的经验中编译出任务自适应的指导。为了在线管理记忆，Live-Evo 维护经验权重并根据反馈进行更新：持续有帮助的经验会被强化（摘要在此处被截断）

    arXiv:2602.02369v2 Announce Type: replace  Abstract: Large language model (LLM) agents are increasingly equipped with memory, which are stored experience and reusable guidance that can improve task-solving performance. Recent \emph{self-evolving} systems update memory based on interaction outcomes, but most existing evolution pipelines are developed for static train/test splits and only approximate online learning by folding static benchmarks, making them brittle under true distribution shift and continuous feedback. We introduce \textsc{Live-Evo}, an online self-evolving memory system that learns from a stream of incoming data over time. \textsc{Live-Evo} decouples \emph{what happened} from \emph{how to use it} via an Experience Bank and a Meta-Guideline Bank, compiling task-adaptive guidelines from retrieved experiences for each task. To manage memory online, \textsc{Live-Evo} maintains experience weights and updates them from feedback: experiences that consistently help are reinforc
    
[^337]: 破碎的组合性：Transformer 在算术任务上反直觉的学习动态

    Shattered Compositionality: Counterintuitive Learning Dynamics of Transformers for Arithmetic

    [https://arxiv.org/abs/2601.22510](https://arxiv.org/abs/2601.22510)

    该研究提出了“破碎的组合性”现象，发现 Transformer 在算术任务上以反直觉的并行或倒序方式习得技能，并证明这种学习动态源于对训练数据的相关性匹配而非因果或程序性组合。

    

    大型语言模型（LLMs）通常能在基准测试中取得很高的准确率，但在微小的分布偏移下却表现脆弱。尽管近期的机制可解释性研究揭示了 LLMs 与人类在技能组合方式上的差异，但技能习得的学习动态以及数据分布在其中所起的作用仍不明确。在本研究中，我们在合成算术任务上训练 Transformer，并采用黑盒、模型无关的指标来分析非人类式的技能组合。我们发现，Transformer 在习得算术技能时往往遵循与人类相反的顺序，或者以并行的方式获取技能，而不是像人类那样按顺序逐步掌握规则——我们将这种现象称为“破碎的组合性”。为了解释这些行为，我们提供了证据表明，塑造学习动态的是对训练数据的相关性匹配，而非因果性或程序性的组合。由此，这种非人类式的技能习得方式会在部分习得的技能之间产生竞争（原文摘要在此处截断）。

    arXiv:2601.22510v3 Announce Type: replace-cross  Abstract: Large language models (LLMs) often achieve strong benchmark accuracy yet remain brittle under small distribution shifts. While recent mechanistic studies reveal the discrepancy between LLMs and humans in skill compositions, the learning dynamics of skill acquisition and the role of data distributions remain elusive. In this study, we train transformers on synthetic arithmetic tasks with black-box model-agnostic metrics for analyzing non-human skill compositions. We discover that transformers often acquire skills for arithmetic in reverse order or in parallel instead of human-like sequential rules--a phenomenon we refer to as shattered compositionality. To explain these behaviors, we provide evidence that correlational matching to the training data, rather than causal or procedural composition, shapes learning dynamics. As a consequence, this non-human acquisition creates competition between partially learned skills, producing c
    
[^338]: 基于价值的下游反馈预训练：元学习你的预训练目标

    Value-Based Pre-Training With Downstream Feedback: Meta-Learn Your Pre-Training Objectives

    [https://arxiv.org/abs/2601.22108](https://arxiv.org/abs/2601.22108)

    提出V-pretraining方法，通过轻量级任务设计器利用少量可验证下游样本预测每次自监督更新对下游损失的一阶改进，为预训练提供步级反馈，从而以元学习方式优化预训练目标。

    

    持续预训练通常使用固定的自监督任务进行优化，却以下游性能作为选择标准，这形成了一个粗粒度的反馈循环：实践者需要评估检查点、调整数据配比或目标，然后重新启动训练，而单次更新对目标能力一无所知。我们探究是否能利用一小组可验证的下游样本，在不直接监督学习器的情况下提供步级反馈。我们提出了V-pretraining，它将仅用自监督损失训练的学习器与一个轻量级任务设计器解耦，该设计器为无标签批次构建目标或视图。给定当前的学习器和批次，V-pretraining通过预测诱导的自监督更新后下游损失的一阶下降量，对候选构建进行评分。设计器最大化这一价值；随后学习器在目标或视图梯度被截断的情况下应用更新，因此下游标签永远不会用于更新学习器。

    arXiv:2601.22108v3 Announce Type: replace-cross  Abstract: Continued pretraining is optimized with fixed self-supervised tasks but selected by downstream performance, creating a coarse feedback loop in which practitioners evaluate checkpoints, change data mixtures or objectives, and restart runs, while individual updates remain blind to target capabilities. We ask whether a small set of verifiable downstream examples can provide step-level feedback without directly supervising the learner. We introduce V-pretraining, which decouples a learner trained only with a self-supervised loss from a lightweight task designer that constructs targets or views for unlabeled batches. Given the current learner and batch, V-pretraining scores a candidate construction by predicting the first-order reduction in downstream loss after the induced self-supervised update. The designer maximizes this value; the learner then applies the update with targets or views detached, so downstream labels never update 
    
[^339]: 标签即信号：面向Telegram消息的与URL无关的可信度评分

    The Tag is the Signal: URL-Agnostic Credibility Scoring for Messages on Telegram

    [https://arxiv.org/abs/2601.13294](https://arxiv.org/abs/2601.13294)

    提出Tag2Cred，一种不依赖URL的可解释可信度评分方法，利用微调的大语言模型将消息分解为主题、主张框架、行动号召和证据四个要素，在Telegram高风险消息识别上显著优于TF-IDF和SBERT等传统方法。

    

    Telegram已成为传播虚假信息的主要平台之一。然而，许多现有的处理流程仍然基于域名或词汇特征来判断消息的可信度。这类方法在传统新闻文章上效果良好，但Telegram上的高风险帖子很少包含URL，导致基于链接的模型和标准TF-IDF模型失效。为此，我们提出了Tag2Cred，这是一种可解释的表示方法，它将每条消息分解为主题、主张框架、行动号召和证据四个要素，通过微调的大语言模型进行标注，并通过逻辑回归映射为风险评分。这种表示方法既支持消息级别的分诊，也支持聚合层面的监控。在65,933条消息的域不相交评估中，Tag2Cred达到了AUC 0.864和Macro-F1 0.821，优于TF-IDF和SBERT。在一个包含1,252条消息的原生零URL基准测试中，它达到了AUC 0.979和Macro-F1 0.912。消融实验表明，行动号召（CTA）是最……（原文截断）

    arXiv:2601.13294v2 Announce Type: replace-cross  Abstract: Telegram has become one of the leading platforms for disseminating misinformation. However, many existing pipelines still judge message credibility based on domain names or lexical features. Such methods work well on traditional news articles, but high-risk posts on Telegram rarely contain URLs, leading to failures for link-based and standard TF-IDF models. To this end, we propose Tag2Cred, an interpretable representation that factorizes each message into theme, claim framing, call to action, and evidence, assigned via a fine-tuned LLM and mapped to risk scores via logistic regression. This representation supports message-level triage and aggregate monitoring. On the domain-disjoint evaluation of 65,933 messages, Tag2Cred achieves AUC 0.864 and Macro-F1 0.821, outperforming TF-IDF and SBERT. On a native zero-URL benchmark of 1,252 messages, it achieves AUC 0.979 and Macro F1 0.912. Ablations show that Call to action (CTA) is th
    
[^340]: 反应扩散系统的物理一致模型学习

    Physically consistent model learning for reaction-diffusion systems

    [https://arxiv.org/abs/2512.14240](https://arxiv.org/abs/2512.14240)

    该论文提出了一个框架，通过调整参数化反应项（如神经网络）使其满足拟正性和质量控制，从而保证学习得到的反应扩散系统保持状态非负性并在附加条件下适定。

    

    从数据中学习物理模型（或其组成部分）是一个活跃的研究领域。当反应扩散（RD）系统的反应项未知并被从数据中学习的参数化函数所替代时，无法保证所得到的模型是一个适定系统，也无法保证其具有物理意义，例如状态的非负性得以保持。在学习过程中对违反相应条件的行为进行惩罚只能近似地强制这些条件，而这些条件所编码的性质并非近似性质。在本文中，我们提出了一个框架，用于调整给定的参数化反应项类别（如神经网络），使其每一个元素都满足拟正性和质量控制，从而在附加的正则性和增长条件下，学习到的反应扩散系统能够保持非负性并且是适定的。特别地，我们证明了调整后的类别保持了

    arXiv:2512.14240v2 Announce Type: replace  Abstract: Learning physical models, or components thereof, from data is an active field of research. When the reaction of a reaction-diffusion (RD) system is unknown and is replaced by a parameterized function, learned from data, it is not guaranteed that the resulting model is a well-posed system, nor that it is physically meaningful, e.g., that non-negativity of the state is preserved. Penalizing violations of the corresponding conditions during the learning process enforces them only approximately, whereas the properties they encode are not approximate ones. In this paper, we introduce a framework for adapting a given class of parameterized reaction terms, such as neural networks, in a way that each of its elements satisfies quasipositivity and mass control, so that the learned RD systems preserve non-negativity and are well-posed under additional regularity and growth conditions. In particular, we show that the adapted class preserves the 
    
[^341]: 利用开放权重大语言模型间置信度感知的细粒度辩论实现心理健康与在线安全领域的自动化数据增强

    Automated Data Enrichment using Confidence-Aware Fine-Grained Debate among Open-Weight LLMs for Mental Health and Online Safety

    [https://arxiv.org/abs/2512.06227](https://arxiv.org/abs/2512.06227)

    本文提出置信度感知细粒度辩论（CFD）框架，通过开放权重大语言模型间的细粒度协作辩论模拟人类标注过程，实现心理健康与在线安全领域鲁棒的多标签自动化数据增强，并贡献了两个专家标注数据集。

    

    现实世界中的指标在许多自然语言处理（NLP）应用中扮演着重要角色，例如心理健康分析中的生活事件以及在线安全中的危险行为，然而由于其多标签和动态的特性，对这类信息进行标注往往成本高昂且/或十分困难。大语言模型（LLM）在自动化标注方面展现出可喜的潜力，但多标签设置仍然具有挑战性。在本工作中，我们提出了一种置信度感知细粒度辩论（CFD）框架，该框架通过细粒度的交流来模拟人类协作式标注，以更好地支持自动化的多标签数据增强。我们引入了两个由专家标注的资源：一个心理健康福祉数据集的生活事件与症状标注，以及一个新的在线安全“晒娃”数据集。实验表明，CFD在各任务中均实现了最稳健的数据增强性能，且细粒度置信度的优势受到……影响（原文摘要在此处不完整）。

    arXiv:2512.06227v4 Announce Type: replace  Abstract: Real-world indicators play an important role in many Natural Language Processing (NLP) applications, such as life events for mental health analysis and risky behaviours for online safety, yet labelling such information is often costly and/or difficult due to its multi-label and dynamic nature. Large Language Models (LLMs) show promising potential for automated annotation, but the multi-label setting remains challenging. In this work, we propose a Confidence-Aware Fine-Grained Debate (CFD) framework that simulates human collaborative annotation using fine-grained communication to better support automated multi-label enrichment. We introduce two expert-annotated resources: life-event and symptom annotations for a mental health well-being dataset, and a new online safety sharenting dataset. Experiments show that CFD achieves the most robust enrichment performance across tasks, and that the benefit of fine-grained confidence is influence
    
[^342]: 使用Tsetlin机器约束搜索空间的可扩展贝叶斯网络结构学习

    Scalable Bayesian Network Structure Learning Using Tsetlin Machine to Constrain the Search Space

    [https://arxiv.org/abs/2511.19273](https://arxiv.org/abs/2511.19273)

    提出利用Tsetlin机器作为特征选择器来缩小条件独立性测试的搜索空间，在保持与现有基线方法相当精度的同时，大幅降低了高维数据下贝叶斯网络结构学习的计算时间。

    

    从高维数据中学习贝叶斯网络（BN）结构在计算上仍然非常昂贵，因为经典的基于约束和基于评分的方法随着变量数量的增加扩展性较差。在本研究中，我们提出了一种新方法，利用Tsetlin机器（TM）更高效地构建贝叶斯网络。我们的方法将TM作为特征选择器，识别出相关性最强的变量，并仅对这些选定的变量而非全部变量执行条件独立性（CI）测试，从而显著减少了计算时间。在四个贝叶斯网络基准数据集和六个真实世界数据集上的实验表明，所提出的方法在准确性上与既有基线方法（BOSS、C-PC、XGES、DAGMA）具有竞争力，同时在高维数据集上运行时间显著更低，使其非常适合大规模结构学习。

    arXiv:2511.19273v2 Announce Type: replace  Abstract: Learning Bayesian network (BN) structures from high-dimensional data remains computationally expensive, as classical constraint-based and score-based methods scale poorly with the number of variables. In this study, we propose a novel approach that utilises the Tsetlin Machine (TM) to construct BN more efficiently. Our method uses the TM as a feature selector, identifying the most correlated variables, and performs conditional independence (CI) tests on these selected variables instead of the full set of variables, resulting in a considerable reduction in computational time. Experiments on four BN benchmarks and six real-world datasets show that proposed method achieves accuracy competitive with established baselines (BOSS, C-PC, XGES, DAGMA) while offering markedly lower runtime on high-dimensional datasets, making it well suited to large-scale structure learning.
    
[^343]: 注意力作为内在优化器：基于能量原理的前向推理

    Attention as Intrinsic Optimizers: Forward Inference through the Energy Principle

    [https://arxiv.org/abs/2511.00907](https://arxiv.org/abs/2511.00907)

    本文提出一个统一的能量框架，将注意力模型的前向推理解释为对全局能量的隐式优化过程，并由此推导出线性注意力、门控线性注意力和softmax注意力等多种注意力形式。

    

    基于注意力的Transformer在各类任务中展现出卓越的性能，并已成为现代大型语言模型（LLM）的骨干架构。然而，如何全面理解注意力机制、以及其底层原理如何指导架构设计，仍然是一个悬而未决的研究问题。在本文中，我们重新审视能量原理，将其作为理解基于注意力的模型的一个视角。我们提出了一个统一的基于能量的框架，该框架由三个关键组成部分构成：局部能量 $E_i$、全局能量 $F$ 以及所采用的优化算法。注意力模型的前向推理可以被解释为对全局能量的隐式优化过程。我们证明，通过在该框架中选择相应的“配方”，可以推导出不同的注意力形式，包括线性注意力、门控线性注意力以及标准的softmax注意力。在此框架的基础上……

    arXiv:2511.00907v3 Announce Type: replace  Abstract: Attention-based Transformers have demonstrated remarkable success across a wide range of tasks and have become the backbone of modern large language models (LLMs). However, a comprehensive understanding of attention mechanisms and how their underlying principles can guide architectural design remains an open research question. In this paper, we revisit the principle of energy as a lens to understand attention-based models. We present a unified energy-based framework which is composed of three key components: the local energy $E_i$, the global energy $F$, and the employed optimization algorithms. The forward inference of attention models can be interpreted as an implicit optimization process over the global energy. We show that different attention forms including linear attention, gated linear attention and standard softmax attention can be induced by choosing their corresponding recipes within this framework. Building on this framewo
    
[^344]: 理解多视角Transformer

    Understanding Multi-View Transformers

    [https://arxiv.org/abs/2510.24907](https://arxiv.org/abs/2510.24907)

    多视角Transformer在单次前向传播中逐层渐进式地精化3D重建，其中单视角注意力与跨视角注意力扮演一致且互补的角色，且重建收敛速度随样本难度而变化。

    

    多视角Transformer通过单次前向传播即可解决3D视觉任务，但其内部机制至今仍缺乏深入理解。我们将这些模型的残差层视为对潜在状态的逐步更新，并研究该状态在3D重建过程中如何演化。为了使该状态在几何上可解释，我们训练了逐层探针，将中间token解码为3D点图，从而在网络每一层都能获得3D重建结果。研究表明，多视角Transformer以渐进的方式重建3D场景，尽管只运行一次前向传播，大多数层都在不断精化重建结果。重建速度随样本难度而变化：简单样本在少数几层内即可收敛，而困难样本则需要更多次的更新。我们对这些更新进行分析，发现单视角注意力与跨视角注意力扮演着一致且互补的角色。我们进一步证明，跨视角注意力能够改善多视角之间的对齐。

    arXiv:2510.24907v2 Announce Type: replace-cross  Abstract: Multi-view transformers solve 3D vision tasks in a single feed-forward pass, yet their internal mechanisms remain poorly understood. We view their residual layers as progressively updating a latent state, and study how this state evolves during 3D reconstruction. To make the state geometrically interpretable, we train layer-wise probes that decode intermediate tokens into 3D pointmaps, yielding a 3D reconstruction at every layer of the network. We show that multi-view transformers reconstruct 3D scenes progressively, with most layers refining the reconstruction, even though they operate in a single forward pass. Reconstruction speed varies with sample difficulty: easy samples converge within a few layers, whereas difficult ones require more updates. We analyze these updates and find consistent, complementary roles for single-view and cross-view attention. We demonstrate that cross-view attention improves multi-view alignment, w
    
[^345]: MetaCluster：实现Kolmogorov-Arnold网络的深度压缩

    MetaCluster: Enabling Deep Compression of Kolmogorov-Arnold Networks

    [https://arxiv.org/abs/2510.19105](https://arxiv.org/abs/2510.19105)

    提出MetaCluster框架，通过与KAN联合训练的轻量级元学习器将系数向量约束到低维流形上，再结合K-means聚类共享质心与码本微调，在不牺牲精度的情况下大幅压缩KAN的参数与存储。

    

    Kolmogorov-Arnold网络（KAN）用每条边的基函数系数向量取代标量权重，从而提升了表达能力与精度，但同时也导致参数量和内存占用成倍增加。我们提出了MetaCluster，一个在不牺牲精度的情况下使KAN高度可压缩的框架。具体而言，一个轻量级的元学习器与KAN联合训练，将低维嵌入映射为系数向量，从而将这些系数向量约束在一个适合聚类的低维流形上。随后，我们在系数空间中运行K-means聚类，用共享的质心替代每条边的向量。此后，元学习器可被丢弃，对质心码本进行简短的微调即可恢复任何残余的精度损失。最终模型仅需存储一个小型码本和每条边的索引，利用KAN参数的向量特性将存储开销分摊到多个系数上。在MNIST上，（摘要未完）

    arXiv:2510.19105v3 Announce Type: replace  Abstract: Kolmogorov-Arnold Networks (KANs) replace scalar weights with per-edge vectors of basis coefficients, thereby increasing expressivity and accuracy while also leading to a multiplicative increase in parameters and memory usage. We propose MetaCluster, a framework that makes KANs highly compressible without sacrificing accuracy. Specifically, a lightweight meta-learner, trained jointly with the KAN, maps low-dimensional embeddings to coefficient vectors, thereby constraining them to lie on a low-dimensional manifold amenable to clustering. We then run K-means in coefficient space and replace per-edge vectors with shared centroids. Afterward, the meta-learner can be discarded, and a brief fine-tuning of the centroid codebook recovers any residual accuracy loss. The resulting model stores only a small codebook and per-edge indices, exploiting the vector nature of KAN parameters to amortize storage across multiple coefficients. On MNIST, 
    
[^346]: 基于核方法的形状约束非参数检验

    Kernel-Based Nonparametric Tests For Shape Constraints

    [https://arxiv.org/abs/2510.16745](https://arxiv.org/abs/2510.16745)

    本文提出基于核方法的非参数检验，在只能从带噪声且可能间接的收益观测中推断函数的情形下检验单调性与凸性形状约束，并在弱相依条件下给出有限样本界与联合单侧Wald检验。

    

    经济学和金融学中的许多假设天然地以未知函数的形状来表述。典型的例子包括预期收益相对于市场风险或债券期限的单调性，以及定价核作为市场回报函数的凸性。我们发展了基于核方法的非参数检验，用于在潜在函数只能从带噪声且可能是间接的收益观测中推断的情形下检验单调性与凸性。我们在弱相依条件下推导了收益估计的有限样本界，并基于潜在函数在预先指定点处的导数构造了联合单侧Wald检验。这些检验在序列相关下渐近有效，且对固定形式的违背具有一致性。实证上，我们发现股票市场中若干表面上偏离理论预测的现象在统计上并不显著。对于国库券，期限溢价上升……

    arXiv:2510.16745v4 Announce Type: replace-cross  Abstract: Many hypotheses in economics and finance are naturally expressed in terms of the shape of unknown functions. Prominent examples include the monotonicity of expected returns with respect to market risk or bond maturity and the convexity of the pricing kernel as a function of the market return. We develop kernel-based nonparametric tests of monotonicity and convexity when the underlying functions can be inferred only from noisy and possibly indirect payoff observations. We derive finite-sample bounds for payoff estimation under weak dependence and construct a joint one-sided Wald test based on the derivatives of the underlying function at prespecified points. The tests are asymptotically valid under serial dependence and consistent against fixed violations. Empirically, we find that several apparent departures from theoretical predictions in equity markets are not statistically significant. For Treasury bills, maturity premia ris
    
[^347]: CrossLag：基于有限数据与Transformer架构预测登革热重大疫情信号

    CrossLag: Predicting Major Dengue Outbreak Signals with Limited Data and Transformers

    [https://arxiv.org/abs/2510.03566](https://arxiv.org/abs/2510.03566)

    该论文提出CrossLag——一种将信号间滞后信息融入架构的轻量级环境知识驱动Transformer模型（可视为VAR的Transformer扩展），在有限数据下成功预测新加坡登革热重大疫情信号并超越现有最先进基线方法。

    

    在有限且含噪声的时间序列数据上，预测具有快速变化（如大峰值）的未来信号仍然极具挑战性。本文聚焦于新加坡多年的登革热数据，领域知识表明登革热病例激增与相关气候数据之间存在关联。然而由于变量的随机演化特性，这种关系难以建模。我们提出了CrossLag，这是一种融合环境信息的Transformer模型，它在低参数量设置下将信号之间的滞后信息融入模型架构中。该模型可视为使用Transformer架构对VAR（向量自回归）模型的扩展。其目标是利用领域知识克服训练数据有限的问题，同时借助Transformer架构的灵活性实现高效学习。在登革热重大疫情检测任务中，该模型优于最先进的基线方法，展示了轻量级领域知识驱动Transformer设计的优势。

    arXiv:2510.03566v2 Announce Type: replace  Abstract: Predicting future signals with rapid changes (e.g. large peaks) remains challenging on limited and noisy time series data. In this paper, we focus on multi-year dengue data in Singapore, where domain knowledge suggests a correlation between dengue case spikes and related climate data. Due to the stochastic evolution of the variables, relationships are hard to model. We present CrossLag, an environmentally informed transformer that incorporates lagging information among signals into the architecture in a low-parameter regime. The model can be viewed as an extension of VAR using transformer architecture. The goal is to leverage domain knowledge to overcome limited training data while utilizing the versatility of a transformer architecture for efficient learning. In the detection task of major outbreaks of dengue, the model outperforms state-of-the-art baselines and shows the merit of a lightweight domain-informed transformer design.
    
[^348]: 变分秘密公共随机性提取

    Variational Secret Common Randomness Extraction

    [https://arxiv.org/abs/2510.02048](https://arxiv.org/abs/2510.02048)

    该论文提出基于变分概率量化（VPQ）的两阶段秘密密钥提取框架，利用变分对抗目标在量化阶段即抑制信息泄漏，从而无需单独的隐私放大步骤即可实现安全密钥提取，并证明其训练损失是单向秘密密钥容量的下界。

    

    在存在窃听者的情况下，从两个合法方（Alice 和 Bob）观察到的相关源中提取公共随机性（CR）或秘密密钥是一个经典的信息论问题。我们提出了一个两阶段框架：Alice 和 Bob 首先学习概率神经编码器，称为变分概率量化（VPQ），通过变分对抗目标将其离散输出共同引导至近似均匀、高度一致且低泄漏的状态，然后通过码偏移安全草图将输出调和为相同的密钥。由于对抗目标已经在量化阶段抑制了信息泄漏，调和后的密钥泄漏不会超过量化器输出的泄漏，因此无需单独的隐私放大步骤。我们证明 VPQ 训练损失是所诱导离散源的单向秘密密钥容量的下界。我们进一步以闭式形式推导出最优的……（摘要至此截断）

    arXiv:2510.02048v2 Announce Type: replace-cross  Abstract: Extracting common randomness (CR) or secret keys from correlated sources observed by two legitimate parties in the presence of an eavesdropper is a classical information-theoretic problem. We propose a two-stage framework in which Alice and Bob first learn probabilistic neural encoders, termed variational probabilistic quantization (VPQ), that jointly steer their discrete outputs toward near-uniformity, high agreement, and low leakage via a variational adversarial objective, and then reconcile the outputs into an identical key through a code-offset secure sketch. Because the adversarial objective suppresses the leakage already at the quantization stage, the reconciled key leaks no more than the quantizer outputs do, and no separate privacy-amplification step is needed. We prove that the VPQ training losses lower-bound the one-way secret-key capacity of the induced discrete source. We further derive in closed form the optimal on
    
[^349]: 可解释的网络辅助随机森林+

    Interpretable Network-assisted Random Forest+

    [https://arxiv.org/abs/2509.15611](https://arxiv.org/abs/2509.15611)

    本文提出了一种基于随机森林泛化（RF+）的可解释网络辅助模型族，在实现极具竞争力的预测精度的同时，通过直接从模型参数和结构推导出的内在可解释性度量，弥合了网络辅助预测中预测性能与可解释性之间的差距。

    

    机器学习算法通常假设训练样本是相互独立的。当数据点通过网络相互连接时，样本之间产生的依赖性既是挑战（降低了有效样本量），也是机遇（可以利用网络邻居的信息来改进预测）。目前已有多种利用这一机遇的方法，但其中许多方法（包括图神经网络）不易解释，限制了其在理解模型如何进行预测方面的实用性。其他方法，如网络辅助线性回归，虽然具有可解释性，但预测性能往往较差。我们通过提出一族基于随机森林泛化（RF+）构建的灵活的网络辅助模型来弥合这一差距，该模型实现了极具竞争力的预测精度，并且可以通过直接从模型参数和结构推导出的内在可解释性度量来加以理解。

    arXiv:2509.15611v2 Announce Type: replace-cross  Abstract: Machine learning algorithms often assume that training samples are independent. When data points are connected by a network, the induced dependency between samples is both a challenge, reducing effective sample size, and an opportunity to improve prediction by leveraging information from network neighbors. Multiple methods taking advantage of this opportunity are available, but many, including graph neural networks, are not easily interpretable, limiting their usefulness for understanding how models make predictions. Others, such as network-assisted linear regression, are interpretable but often yield worse prediction performance. We bridge this gap by proposing a family of flexible network-assisted models built upon a generalization of random forests (RF+), which achieves highly-competitive prediction accuracy and can be understood through intrinsic interpretability measures, derived directly from the model parameters and stru
    
[^350]: 微型交通中的机器学习：数据集、技术与应用的系统综述

    Machine Learning in Micromobility: A Systematic Review of Datasets, Techniques, and Applications

    [https://arxiv.org/abs/2508.16135](https://arxiv.org/abs/2508.16135)

    本综述系统梳理了2019至2024年间95项研究，从数据集特征、机器学习技术及应用场景三个维度对微型交通领域的研究现状进行了结构化总结。

    

    微型交通系统包括自行车、电动自行车和电动滑板车等轻型低速车辆，已成为城市交通的重要组成部分，具有缓解交通拥堵、空气污染和高昂交通成本的潜力。微型交通的成功应用需要对复杂系统进行优化，以提升运营效率、减轻环境影响并保障用户安全。机器学习方法在这些系统中被越来越多地用于支持预测和决策。现有综述在微型交通数据集、机器学习方法和应用场景的覆盖范围上各不相同。本综述综合了2019年1月至2024年7月的95项研究，对微型交通领域的数据集、机器学习技术及其应用进行了结构化梳理。具体而言，我们收集并分析了微型交通相关数据集的空间、时间和特征属性……

    arXiv:2508.16135v2 Announce Type: replace-cross  Abstract: Micromobility systems, which include lightweight and low-speed vehicles such as bicycles, e-bikes, and e-scooters, have become an important part of urban transportation, with the potential to address traffic congestion, air pollution, and high transportation costs. Successful utilisation of micromobility requires optimisation of complex systems for operational efficiency, environmental impact mitigation, and user safety. Machine Learning (ML) methods are increasingly used to support prediction and decision-making in these systems. Existing reviews differ in their coverage of micromobility datasets, ML methods, and application settings. This review synthesises 95 studies from January 2019 to July 2024, providing a structured review of datasets, ML techniques, and their applications in micromobility. Specifically, we collect and analyse micromobility-related datasets in terms of their spatial, temporal, and feature-based characte
    
[^351]: 注意力即条件反射：经典学习理论对线性Transformer的预测

    Attention as Conditioning: What Classical Learning Theory Predicts About Linear Transformers

    [https://arxiv.org/abs/2508.08289](https://arxiv.org/abs/2508.08289)

    论文揭示线性注意力的状态更新与动物学习理论中的经典模型（Hebbian接近性、Rescorla-Wagner误差校正、刺激痕迹衰减）逐项等价，从而将条件反射现象转化为线性Transformer上下文行为的可检验预测。

    

    注意力被广泛理解为一种联想记忆，但仅凭这一描述无法预测该记忆将如何表现。预测性理论确实存在，但存在于动物学习理论的文献中。我们证明了主要线性注意力家族的状态更新与一个世纪以来动物学习理论中的经典模型逐项完全一致：线性注意力实现了赫布（Hebbian）接近性学习，DeltaNet实现了Rescorla-Wagner误差校正，而RetNet等衰减变体则实现了带有刺激痕迹的接近性学习。这一对应词典将条件反射现象转化为关于线性Transformer上下文内行为的可检验命题，同时将代数推论与实证测量区分开来。在代数层面，它给出了Kamin阻断效应的精确闭式解，并在五个学习率下的仿真验证中误差小于$10^{-7}$。在实证层面，它预测了一种在通用上下文数据上训练后依然存在的分离现象……

    arXiv:2508.08289v3 Announce Type: replace  Abstract: Attention is widely understood as an associative memory, but that description alone does not predict how the memory will behave. Predictive theories do exist, but in the literature on animal learning. We show that the state updates of the major linear-attention families are term-for-term identical with named models from a century of animal learning theory: linear attention implements Hebbian contiguity, DeltaNet implements Rescorla--Wagner error correction, and decay variants such as RetNet implement contiguity with a stimulus trace. This dictionary turns conditioning phenomena into testable statements about the in-context behavior of linear transformers, while distinguishing algebraic consequences from empirical measurements. Algebraically, it yields an exact closed form for Kamin blocking, verified in simulation to $<10^{-7}$ across five learning rates. Empirically, it predicts a dissociation that survives training on generic in-co
    
[^352]: ProvCreator：合成带有节点和边属性的复杂异构图

    ProvCreator: Synthesizing Complex Heterogeneous Graphs with Node and Edge Attributes

    [https://arxiv.org/abs/2507.20967](https://arxiv.org/abs/2507.20967)

    ProvCreator是一个基于大语言模型的合成图生成框架，通过将图合成转化为序列生成任务，实现了对带有高维节点和边属性的复杂异构图的无损、紧凑且端到端可学习的生成。

    

    图结构数据的兴起推动了图学习和合成数据生成领域的发展。尽管合成数据生成在文本和图像领域取得了成功，但合成图生成仍然充满挑战，尤其是对于具有复杂异构模式的真实世界图。现有研究主要集中于具有简单属性的同构结构，这限制了其在需要语义保真度的领域中的实用性。我们提出了ProvCreator，这是一个面向具有高维节点和边属性的复杂异构图的合成图框架。ProvCreator将图合成表述为序列生成任务，从而能够使用基于Transformer的大语言模型。其图到序列的编码器-解码器(1)无损地编码图结构和属性，(2)紧凑地编码大图以进行上下文建模，(3)支持端到端可学习的图生成。我们在两个具有挑战性的领域上对ProvCreator进行了评估。

    arXiv:2507.20967v2 Announce Type: replace  Abstract: The rise of graph-structured data has driven interest in graph learning and synthetic data generation. While successful in text and image domains, synthetic graph generation remains challenging, especially for real-world graphs with complex, heterogeneous schemas. Existing research has focused mostly on homogeneous structures with simple attributes, limiting its usefulness for domains that require semantic fidelity. We introduce ProvCreator, a synthetic graph framework for complex heterogeneous graphs with high-dimensional node and edge attributes. ProvCreator formulates graph synthesis as a sequence generation task, enabling the use of transformer-based large language models. Its graph-to-sequence encoder-decoder (1) losslessly encodes graph structure and attributes, (2) compactly encodes large graphs for contextual modeling, and (3) supports end-to-end, learnable graph generation. We evaluate ProvCreator on two challenging domains:
    
[^353]: 合成表格数据生成：现代技术的比较性综述

    Synthetic Tabular Data Generation: A Comparative Survey for Modern Techniques

    [https://arxiv.org/abs/2507.11590](https://arxiv.org/abs/2507.11590)

    本综述的核心贡献是提出了一种基于实际生成目标（如下游应用、隐私保证和数据效用）的新型分类法，用以系统比较合成表格数据生成的现代技术。

    

    随着隐私法规日益严格，获取真实世界数据的途径变得越来越受限，合成数据生成已成为一种至关重要的解决方案，尤其是对于表格数据集而言，它们是金融、医疗保健和社会科学等领域的核心。本综述对合成表格数据生成的最新进展进行了聚焦的比较性回顾，重点介绍了能够保留复杂特征关系、维持统计保真度并满足隐私要求的方法。本工作的一个关键贡献是引入了一种基于实际生成目标的新型分类法，包括预期的下游应用、隐私保证和数据效用，可直接指导方法论设计和评估策略。因此，本综述优先考虑驱动合成数据创建的可执行目标，包括条件生成和风险敏感建模。

    arXiv:2507.11590v2 Announce Type: replace  Abstract: As privacy regulations become more stringent and access to real-world data becomes increasingly constrained, synthetic data generation has emerged as a vital solution, especially for tabular datasets, which are central to domains like finance, healthcare and the social sciences. This survey presents a focused comparative review of recent advances in synthetic tabular data generation, emphasizing methods that preserve complex feature relationships, maintain statistical fidelity, and satisfy privacy requirements. A key contribution of this work is the introduction of a novel taxonomy based on practical generation objectives, including intended downstream applications, privacy guarantees, and data utility, directly informing methodological design and evaluation strategies. Therefore, this review prioritizes the actionable goals that drive synthetic data creation, including conditional generation and risk-sensitive modeling. Additionally
    
[^354]: 跨模态RAG：子维度文本到图像检索增强生成

    Cross-modal RAG: Sub-dimensional Text-to-Image Retrieval-Augmented Generation

    [https://arxiv.org/abs/2505.21956](https://arxiv.org/abs/2505.21956)

    提出跨模态RAG框架，通过将查询和图像分解为子维度组件，并结合稀疏与稠密混合检索策略识别帕累托最优图像集合，实现子查询感知的检索增强文本到图像生成。

    

    文本到图像生成日益需要访问特定领域、细粒度且快速演进的知识，而预训练模型无法完全涵盖这些知识，因此需要引入检索方法。现有的检索增强生成（RAG）方法试图通过检索全局相关的图像来解决这一问题，但当没有单一图像能够包含复杂用户查询中的所有所需元素时，这些方法便会失效。我们提出了跨模态RAG（Cross-modal RAG），这是一种新颖的框架，它将查询和图像均分解为子维度组件，从而实现子查询感知的检索与生成。我们的方法引入了一种混合检索策略，将子维度稀疏检索器与稠密检索器相结合，以识别出帕累托最优的图像集合，其中每张图像都贡献了查询的互补方面。在生成过程中，多模态大语言模型被引导选择性地以与特定子查询对齐的相关视觉特征为条件。

    arXiv:2505.21956v4 Announce Type: replace-cross  Abstract: Text-to-image generation increasingly demands access to domain-specific, fine-grained, and rapidly evolving knowledge that pretrained models cannot fully capture, necessitating the integration of retrieval methods. Existing Retrieval-Augmented Generation (RAG) methods attempt to address this by retrieving globally relevant images, but they fail when no single image contains all desired elements from a complex user query. We propose Cross-modal RAG, a novel framework that decomposes both queries and images into sub-dimensional components, enabling subquery-aware retrieval and generation. Our method introduces a hybrid retrieval strategy, combining a sub-dimensional sparse retriever with a dense retriever, to identify a Pareto-optimal set of images, each contributing complementary aspects of the query. During generation, a multimodal large language model is guided to selectively condition on relevant visual features aligned to sp
    
[^355]: 面向嵌入演化的 d+1 维神经算子重构

    Reformulating Neural Operators in $d+1$ Dimensions for Embedding Evolution

    [https://arxiv.org/abs/2505.11766](https://arxiv.org/abs/2505.11766)

    该论文通过引入辅助函数维度将神经算子重构为 d+1 维，利用在物理域与辅助域上联合作用的傅里叶算子建模嵌入演化，以基函数多样化的辅助演化模块替代计算昂贵的嵌入缩放设计。

    

    神经算子是用于学习函数空间之间映射的强大架构。尽管现有进展大多集中于对 d 维物理域上核参数化的精细化改进，但提升嵌入的演化过程仍未得到充分探索，这往往促使模型采用计算开销高昂的嵌入缩放设计来提升近似能力。本文引入一个辅助函数维度，以算子形式对嵌入演化进行建模，从而将神经算子流程重构为 d+1 维。我们通过在物理域与辅助域上联合作用的基于傅里叶的算子来实例化该框架，得到一个基函数多样化的辅助演化模块，作为暴力式嵌入缩放的替代方案。在十余个难度递增的基准测试上——从一维热传导方程到高度非线性的三维瑞利-泰勒不稳定性——我们的模型始终取得……

    arXiv:2505.11766v5 Announce Type: replace-cross  Abstract: Neural Operators (NOs) are powerful architectures for learning mappings between function spaces. While most advances focus on refining kernel parameterizations over the $d$-dimensional physical domain, the evolution of lifted embeddings remains underexplored, which often drives models toward computationally expensive embedding-scaling designs to improve approximation.   In this paper, we introduce an auxiliary function dimension that models embedding evolution in operator form, thereby reformulating the NO pipeline in $d+1$ dimensions. We instantiate this framework via Fourier-based operators acting jointly on the physical and auxiliary domains, yielding a basis-diversified auxiliary evolution module as an alternative to brute-force embedding scaling. Across more than ten increasingly challenging benchmarks, ranging from the 1D heat equation to the highly nonlinear 3D Rayleigh-Taylor instability, our model consistently achieves
    
[^356]: 基于判别器引导的图像扩散模型生成时间一致的动力学

    Generating time-consistent dynamics with discriminator-guided image diffusion models

    [https://arxiv.org/abs/2505.09089](https://arxiv.org/abs/2505.09089)

    提出了一种时间一致性判别器，能够在不扩展或微调预训练图像扩散模型的情况下，通过引导采样过程生成时间一致且逼真的时空动态，其性能与从头训练的视频扩散模型相当。

    

    真实的时间动态对于许多视频生成、处理和建模应用至关重要，例如计算流体力学、天气预报或长期气候模拟。视频扩散模型（VDM）是目前生成高度逼真动态的最先进方法。然而，从头开始训练VDM具有挑战性，且需要大量计算资源，这限制了其更广泛的应用。在本文中，我们提出了一种时间一致性判别器，使预训练的图像扩散模型能够生成逼真的时空动态。该判别器在采样推理过程中进行引导，无需对图像扩散模型进行扩展或微调。我们在理想化的湍流模拟和真实世界的全球降水数据集上，将我们的方法与从头训练的VDM进行了比较。我们的方法在时间一致性方面表现相当，并且显示出改进的

    arXiv:2505.09089v3 Announce Type: replace  Abstract: Realistic temporal dynamics are crucial for many video generation, processing and modelling applications, e.g. in computational fluid dynamics, weather prediction, or long-term climate simulations. Video diffusion models (VDMs) are the current state-of-the-art method for generating highly realistic dynamics. However, training VDMs from scratch can be challenging and requires large computational resources, limiting their wider application. Here, we propose a time-consistency discriminator that enables pretrained image diffusion models to generate realistic spatiotemporal dynamics. The discriminator guides the sampling inference process and does not require extensions or finetuning of the image diffusion model. We compare our approach against a VDM trained from scratch on an idealized turbulence simulation and a real-world global precipitation dataset. Our approach performs equally well in terms of temporal consistency, shows improved 
    
[^357]: 自适应选择数据学习的泛化界与停止规则

    Generalization Bounds and Stopping Rules for Learning with Adaptively Selected Data

    [https://arxiv.org/abs/2505.07367](https://arxiv.org/abs/2505.07367)

    本文利用覆盖数和Wasserstein模糊集为自适应选择训练数据的学习方法（如主动学习、半监督学习、老虎机和提升方法）证明了不依赖自适应数据分布假设的通用泛化界，并据此提出了任意时刻有效的停止规则以保证算法的样本外性能。

    

    许多学习方法，包括主动学习、半监督学习、多臂老虎机和提升方法，都会根据先前学习到的参数自适应地选择训练数据。本文研究了这些方法从其自适应选择的样本中泛化的能力问题。特别地，我们利用覆盖数和Wasserstein模糊集为这类方法证明了通用的泛化界。我们的结果不依赖于关于自适应选择数据（通常未知）分布的任何假设；它们只要求初始样本满足独立同分布，以及这些方法实现方式上的一些可验证的条件。我们对收敛解和有限迭代解都证明了相关结果。后者具有任意时刻有效性，从而为希望保证其学习算法样本外性能的实践者提供了停止规则。我们通过实例说明了我们的界和停止规则。

    arXiv:2505.07367v2 Announce Type: replace  Abstract: Many learning methods, including active learning, semi-supervised learning, bandits, and boosting, adaptively select training data in light of previously learned parameters. This article addresses the question of how well these methods can generalize from their adaptively selected samples. In particular, we prove universal generalization bounds for this class of methods using covering numbers and Wasserstein ambiguity sets. Our results do not rely on any assumptions about the (often unknown) distribution of adaptively selected data; they only require the initial sample to be i.i.d., along with some verifiable conditions on how these methods are implemented. We prove results for both convergent and finite-iteration solutions. The latter are anytime valid, thereby giving rise to stopping rules for a practitioner seeking to guarantee the out-of-sample performance of their learning algorithm. We illustrate our bounds and stopping rules f
    
[^358]: 面向僧伽罗语、英语及混合语码银行评论的可解释多语言情感分析

    Explainable Multilingual Sentiment Analysis for Sinhala, English and Code-Mixed Banking Reviews

    [https://arxiv.org/abs/2504.13545](https://arxiv.org/abs/2504.13545)

    本文提出了一个结合SHAP和LIME可解释性技术的多语言情感分析框架，能够对英语、僧伽罗语及僧伽罗语-英语混合语码的银行评论进行情感分类与可解释说明，有效应对低资源语言和混合语码场景下的分析挑战。

    

    金融领域中多语言及混合语码交流的增长为情感分析带来了重大挑战，尤其是在僧伽罗语这类低资源语言中。现有的自然语言处理模型由于标注数据有限、领域词汇缺口以及缺乏透明度而往往表现不佳。本文提出了一种多语言且可解释的情感分析框架，通过分析英语、僧伽罗语以及僧伽罗语-英语混合语码格式的银行客户反馈，来应对低资源语言和混合语码语言带来的挑战。该框架使用包含13,000条涵盖五个关键银行业务方面的、带方面标签的银行评论数据集进行评估。该框架将评论分类为正面、中性或负面情感，并利用SHAP（Shapley加性解释）和LIME（局部可解释的模型无关解释）提供可解释的分析说明。英语情感分类的准确率（原文此处被截断）

    arXiv:2504.13545v2 Announce Type: replace-cross  Abstract: The growth of multilingual and code-mixed communication in the financial sector presents significant challenges for sentiment analysis, particularly in low-resource languages such as Sinhala. Existing NLP models often underperform due to limited annotated data, domain-specific vocabulary gaps, and a lack of transparency. This paper presents a multilingual and explainable sentiment analysis framework that addresses the challenges of low-resource and code-mixed languages by analyzing banking customer feedback in English, Sinhala, and Sinhala-English code-mixed formats. A dataset of 13,000 aspect-tagged banking reviews spanning five key banking aspects is used for evaluation. The framework classifies comments into positive, neutral, or negative sentiment and provides interpretable explanations using SHAP (Shapley Additive Explanations) and LIME (Local Interpretable Model Agnostic Explanations). English sentiment classification is 
    
[^359]: 基于纵向医疗记录的大语言模型药物过量预测

    Large Language Models for Drug Overdose Prediction from Longitudinal Medical Records

    [https://arxiv.org/abs/2504.11792](https://arxiv.org/abs/2504.11792)

    本研究评估了大语言模型（GPT-4o和MedGemma-27B）基于患者纵向保险理赔记录预测药物过量事件的有效性，结果表明微调后的GPT-4o在7天和30天预测任务中分别取得84.5和84.8的F1分数，优于传统机器学习基线方法。

    

    从患者的医疗记录中预测药物过量风险对于及时干预和预防至关重要。传统机器学习模型在分析纵向医疗记录以完成该任务方面已展现出潜力。然而，大语言模型（LLM）的最新进展为提升预测性能提供了机会，因为它们能够处理长文本数据，并具备跨多种任务的先验知识。在本研究中，我们评估了OpenAI的GPT-4o和Google的MedGemma-27B大语言模型在利用患者纵向保险理赔记录预测药物过量事件方面的有效性。我们在微调和零样本两种设置下评估了它们的性能，并与强大的传统机器学习方法作为基线进行比较。结果表明，微调后的GPT-4o优于传统基线方法，在7天和30天预测任务中分别达到了84.5和84.8的F1分数。

    arXiv:2504.11792v2 Announce Type: replace  Abstract: The ability to predict drug overdose risk from a patient's medical records is crucial for timely intervention and prevention. Traditional machine learning models have shown promise in analyzing longitudinal medical records for this task. However, recent advancements in large language models (LLMs) offer an opportunity to enhance prediction performance by leveraging their ability to process long textual data and their inherent prior knowledge across diverse tasks. In this study, we assess the effectiveness of OpenAI's GPT-4o and Google's MedGemma-27B LLMs in predicting drug overdose events using patients' longitudinal insurance claims records. We evaluate their performance in both fine-tuned and zero-shot settings, comparing them to strong traditional machine learning methods as baselines. Our results show that fine-tuned GPT-4o outperforms the traditional baselines, achieving F1 scores of 84.5 and 84.8 for the 7-day and 30-day predic
    
[^360]: 重新思考早停机制：先精炼，再校准

    Rethinking Early Stopping: Refine, Then Calibrate

    [https://arxiv.org/abs/2501.19195](https://arxiv.org/abs/2501.19195)

    本文提出校准-精炼分解的新变分表述，从理论和实证上证明训练过程中校准误差与精炼误差不会同时最小化，因此基于验证损失的早停选择会导致次优折中，进而主张先精炼、再校准的训练策略。

    

    机器学习分类器通常会产生概率预测，这些预测对于各个领域中准确且可解释的决策至关重要。这些预测的质量通常使用恰当损失（如交叉熵）来评估，而交叉熵可以分解为两个组成部分：校准误差评估总体上的信心不足或过度自信，而精炼误差衡量区分不同类别的能力。在本文中，我们提出了校准-精炼分解的一种新颖变分表述，为事后校准提供了新的视角，并能够快速估计各个分解项。基于这一新视角，我们提供了理论和实证证据，表明在训练过程中校准误差和精炼误差并不会同时被最小化。因此，基于验证损失选择最佳训练轮次会导致一个对两项而言都是次优的折中点。为了解决这一问题，我们提出……（原文摘要在此处截断）

    arXiv:2501.19195v3 Announce Type: replace-cross  Abstract: Machine learning classifiers often produce probabilistic predictions that are critical for accurate and interpretable decision-making in various domains. The quality of these predictions is generally evaluated with proper losses, such as cross-entropy, which decompose into two components: calibration error assesses general under/overconfidence, while refinement error measures the ability to distinguish different classes. In this paper, we present a novel variational formulation of the calibration-refinement decomposition that sheds new light on post-hoc calibration, and enables rapid estimation of the different terms. Equipped with this new perspective, we provide theoretical and empirical evidence that calibration and refinement errors are not minimized simultaneously during training. Selecting the best epoch based on validation loss thus leads to a compromise point that is suboptimal for both terms. To address this, we propos
    
[^361]: 大语言模型时代的声明验证：一项综述

    Claim Verification in the Age of Large Language Models: A Survey

    [https://arxiv.org/abs/2408.14317](https://arxiv.org/abs/2408.14317)

    本综述系统梳理了基于大语言模型的声明验证框架，详细分析了检索、提示与微调等验证流水线各组件的常用方法，并总结了相关的公开英文数据集资源。

    

    互联网上大量且不断增长的数据，加上人工声明与事实验证的繁重工作，激发了人们对开发自动化声明验证系统的兴趣。多年来，已有多种深度学习和基于Transformer的模型被提出用于这一任务。随着大语言模型的出现及其在多项NLP任务中的卓越表现，基于LLM的声明验证方法大量涌现，同时也伴随着检索增强生成（RAG）等新颖方法的应用。在本综述中，我们全面介绍了近期使用大语言模型的声明验证框架。我们详细描述了这些框架中声明验证流水线的各个组件，包括检索、提示（prompting）和微调的常用方法。最后，我们介绍了为该任务创建的公开可用的英文数据集。

    arXiv:2408.14317v2 Announce Type: cross  Abstract: The large and ever-increasing amount of data available on the Internet coupled with the laborious task of manual claim and fact verification has sparked the interest in the development of automated claim verification systems. Several deep learning and transformer-based models have been proposed for this task over the years. With the introduction of Large Language Models (LLMs) and their superior performance in several NLP tasks, we have seen a surge of LLM-based approaches to claim verification along with the use of novel methods such as Retrieval Augmented Generation (RAG). In this survey, we present a comprehensive account of recent claim verification frameworks using LLMs. We describe the different components of the claim verification pipeline used in these frameworks in detail including common approaches to retrieval, prompting, and fine-tuning. Finally, we describe publicly available English datasets created for this task.
    
[^362]: 语言模型对强化学习智能体的心智建模

    Mental Modelling of Reinforcement Learning Agents by Language Models

    [https://arxiv.org/abs/2406.18505](https://arxiv.org/abs/2406.18505)

    本研究首次实证探索了大型语言模型通过推理智能体交互历史来构建其心智模型的能力，并提出了相应评估指标，为利用LLM解释强化学习智能体行为、攻克可解释强化学习（XRL）的关键挑战开辟了新途径。

    

    新兴的语言模型能否忠实地建模决策智能体的智能？尽管现代语言模型已经表现出一定的推理能力，并且在理论上可以潜在地表达token上的任何可能分布，但这些预训练模型所记忆的世界知识如何被用于理解智能体在物理世界中的行为，仍然是一个研究不足的问题。本研究首次实证检验了大型语言模型（LLM）构建智能体心智模型的能力（称为智能体心智建模），即通过从智能体的交互历史中推理智能体的行为及其对状态的影响来实现建模。这项研究可能揭示利用LLM来阐释强化学习智能体行为的潜力，从而应对可解释强化学习（XRL）中的一个关键挑战。为此，我们提出了具体的评估指标，并在不同复杂度的选定强化学习任务数据集上进行了测试。

    arXiv:2406.18505v2 Announce Type: replace-cross  Abstract: Can emergent language models faithfully model the intelligence of decision-making agents? Though modern language models exhibit already some reasoning ability, and theoretically can potentially express any probable distribution over tokens, it remains underexplored how the world knowledge these pretrained models have memorized can be utilized to comprehend an agent's behaviour in the physical world. This study empirically examines, for the first time, how well large language models (LLMs) can build a mental model of agents, termed agent mental modelling, by reasoning about an agent's behaviour and its effect on states from agent interaction history. This research may unveil the potential of leveraging LLMs for elucidating RL agent behaviour, addressing a key challenge in eXplainable reinforcement learning (XRL). To this end, we propose specific evaluation metrics and test them on selected RL task datasets of varying complexity,
    
[^363]: LEMMA-RCA：一个用于根因分析的大规模多模态多领域数据集

    LEMMA-RCA: A Large Multi-modal Multi-domain Dataset for Root Cause Analysis

    [https://arxiv.org/abs/2406.05375](https://arxiv.org/abs/2406.05375)

    本文提出了LEMMA-RCA，一个覆盖IT和OT系统多领域多模态的大规模根因分析数据集，旨在填补该领域缺乏开源基准的空白，并验证了其支持多种评估设置的有效性。

    

    根因分析（RCA）对于提升复杂系统的可靠性和性能至关重要。然而，该领域的进展一直受到缺乏针对RCA的大规模开源数据集的阻碍。为弥补这一空白，我们引入了LEMMA-RCA，这是一个专为跨多个领域和模态的多样化RCA任务设计的大型数据集。LEMMA-RCA包含了来自信息技术（IT）和运营技术（OT）系统的各种真实故障场景，包括微服务、供水系统和水处理系统，涉及数百个系统实体。我们在LEMMA-RCA上评估了六种基线方法在不同设置下的性能，包括离线和在线模型，以及单模态和多模态设置。我们的研究证明了LEMMA-RCA在促进公平评估和推动更稳健RCA技术发展方面的实用性。该数据集可在以下网址公开获取：ht

    arXiv:2406.05375v4 Announce Type: replace  Abstract: Root cause analysis (RCA) is crucial for enhancing the reliability and performance of complex systems. However, progress in this field has been hindered by the lack of large-scale, open-source datasets tailored for RCA. To bridge this gap, we introduce LEMMA-RCA, a large dataset designed for diverse RCA tasks across multiple domains and modalities. LEMMA-RCA features various real-world fault scenarios from Information Technology (IT) and Operational Technology (OT) systems, including microservices, water distribution, and water treatment systems, with hundreds of system entities involved. We evaluate the performance of six baseline methods on LEMMA-RCA across various settings, including offline and online models, as well as single and multi-modal settings. Our study demonstrates the utility of LEMMA-RCA in facilitating fair evaluation and promoting the development of more robust RCA techniques. The dataset is publicly available at ht
    
[^364]: 面向图神经网络的基于能量的认知不确定性

    Energy-based Epistemic Uncertainty for Graph Neural Networks

    [https://arxiv.org/abs/2406.04043](https://arxiv.org/abs/2406.04043)

    该论文提出GEBM——一种基于能量的后验方法，通过聚合图扩散产生的不同结构层级上的能量来量化图神经网络的认知不确定性，并提供证据性解释以显著提升预测鲁棒性，可适用于任意预训练GNN。

    

    在具有相互依赖数据（如图数据）的领域中，量化图神经网络（GNN）的认知不确定性具有挑战性，因为不确定性可能出现在不同的结构尺度上。现有技术忽略了这一问题，或者仅区分结构感知与结构无关的不确定性，而没有将二者结合为单一的度量。我们提出了GEBM，一种基于能量的模型（EBM），通过聚合由图扩散自然产生的不同结构层级上的能量，提供高质量的不确定性估计。与基于logit的EBM不同，我们通过正则化能量函数，可证明地在模型潜空间中诱导出可积的密度。我们还为该EBM引入了一种证据性解释，显著提升了GNN的预测鲁棒性。我们的框架是一种简单有效的后验方法，可适用于任何预训练的GNN，并且对各种分布偏移都十分敏感。

    arXiv:2406.04043v4 Announce Type: replace  Abstract: In domains with interdependent data, such as graphs, quantifying the epistemic uncertainty of a Graph Neural Network (GNN) is challenging as uncertainty can arise at different structural scales. Existing techniques neglect this issue or only distinguish between structure-aware and structure-agnostic uncertainty without combining them into a single measure. We propose GEBM, an energy-based model (EBM) that provides high-quality uncertainty estimates by aggregating energy at different structural levels that naturally arise from graph diffusion. In contrast to logit-based EBMs, we provably induce an integrable density in the model's latent space by regularizing the energy function. We introduce an evidential interpretation of our EBM that significantly improves the predictive robustness of the GNN. Our framework is a simple and effective post hoc method applicable to any pre-trained GNN that is sensitive to various distribution shifts. 
    
[^365]: 时间编织者：一种条件时间序列生成模型

    Time Weaver: A Conditional Time Series Generation Model

    [https://arxiv.org/abs/2403.02682](https://arxiv.org/abs/2403.02682)

    引入了Time Weaver模型，利用异构元数据改善时间序列生成，并指出标准评估指标的朴素扩展是不够的。

    

    arXiv:2403.02682v1 通告类型：新的 摘要：想象根据天气、电动车存在和位置生成城市的电力需求模式，这可以用于冬季寒冻期间的容量规划。这些真实世界的时间序列常常包含配对的异构背景元数据（天气、位置等）。当前的时间序列生成方法通常忽略了这些配对的元数据，其异构性给将现有的条件生成方法从图像、音频和视频领域适应到时间序列领域中带来了几个实际挑战。为了填补这一空白，我们引入了时间编织者，这是一种基于扩散的新型模型，利用形式各异的元数据（分类、连续甚至时间变量）显著改善时间序列生成。此外，我们证明了从图像到时间序列领域的标准评估指标的朴素扩展是不够的。

    arXiv:2403.02682v1 Announce Type: new  Abstract: Imagine generating a city's electricity demand pattern based on weather, the presence of an electric vehicle, and location, which could be used for capacity planning during a winter freeze. Such real-world time series are often enriched with paired heterogeneous contextual metadata (weather, location, etc.). Current approaches to time series generation often ignore this paired metadata, and its heterogeneity poses several practical challenges in adapting existing conditional generation approaches from the image, audio, and video domains to the time series domain. To address this gap, we introduce Time Weaver, a novel diffusion-based model that leverages the heterogeneous metadata in the form of categorical, continuous, and even time-variant variables to significantly improve time series generation. Additionally, we show that naive extensions of standard evaluation metrics from the image to the time series domain are insufficient. These m
    
[^366]: 一种基于卷积神经网络（CNN）检测边缘系统分布式拒绝服务（DDoS）攻击的新型监督深度学习解决方案

    A Novel Supervised Deep Learning Solution to Detect Distributed Denial of Service (DDoS) attacks on Edge Systems using Convolutional Neural Networks (CNN)

    [https://arxiv.org/abs/2309.05646](https://arxiv.org/abs/2309.05646)

    本文提出一种基于卷积神经网络的轻量级监督深度学习方法，利用CIC-DDoS2019数据集的包流表示，实现适合边缘系统部署的低延迟DDoS攻击检测。

    

    分布式拒绝服务（DDoS）攻击仍然是互联网服务、边缘网络和信息物理基础设施可用性面临的持续性威胁。尽管近期的AI安全研究日益聚焦于基础模型、自主智能体和对抗鲁棒性，但许多实际防御任务仍需要在网络边缘附近进行低延迟分类，而云规模分析在此类场景下可能过于缓慢或成本高昂。本文提出了一种轻量级的监督深度学习DDoS检测方法，使用在CIC-DDoS2019基准数据集的包流表示上训练的卷积神经网络（CNN）。所提出的处理流程从PCAP流量中提取数据包流，将其归一化为固定长度的表示，并采用包含卷积层、dropout、池化层和sigmoid分类层的紧凑CNN架构，将每个数据流分类为良性或恶意。（注：原文摘要在此处不完整）

    arXiv:2309.05646v3 Announce Type: replace-cross  Abstract: Distributed Denial of Service (DDoS) attacks remain a persistent threat to the availability of Internet services, edge networks, and cyber-physical infrastructure. Although recent AI-security work has increasingly focused on foundation models, autonomous agents, and adversarial robustness, many operational defense tasks still require low-latency classification close to the network edge, where cloud-scale analysis may be too slow or expensive. This paper presents a lightweight supervised deep learning approach for DDoS detection using a convolutional neural network (CNN) trained on packet-flow representations derived from the CIC-DDoS2019 benchmark dataset. The proposed pipeline extracts packet flows from PCAP traffic, normalizes them to fixed-length representations, and classifies each flow as benign or malicious using a compact CNN architecture with convolution, dropout, pooling, and sigmoid classification layers. On a held-ou
    
[^367]: 预测个体治疗效果的一致性元学习器

    Conformal Meta-learners for Predictive Inference of Individual Treatment Effects. (arXiv:2308.14895v1 [cs.LG])

    [http://arxiv.org/abs/2308.14895](http://arxiv.org/abs/2308.14895)

    本文提出了一种新的一致性元学习器框架，通过在条件平均治疗效果元学习器上应用一致性预测程序，生成个体治疗效果的预测区间，同时证明了其有效性。

    

    我们研究了基于机器学习的个体治疗效果预测推理问题。以往的工作主要集中在开发能够提供条件平均治疗效果（CATE）的点估计的元学习器；这些方法是把中间的无关要素估计集合起来产生CATE估计的模型无关方法。在本文中，我们开发了一种一致性元学习器，这是一个通用框架，通过在CATE元学习器之上应用标准的一致性预测（CP）程序来生成个体治疗效果的预测区间。我们关注基于两阶段伪结果回归的广泛类别的元学习器，并开发了一个随机排序的框架来研究其有效性。我们证明了一致性元学习器的推理在其（伪结果）一致性得分在未观察到的个体治疗效果上随机优于oracle一致性得分时是边际有效的。此外，我们证明了常用的CATE元学习器...

    We investigate the problem of machine learning-based (ML) predictive inference on individual treatment effects (ITEs). Previous work has focused primarily on developing ML-based meta-learners that can provide point estimates of the conditional average treatment effect (CATE); these are model-agnostic approaches for combining intermediate nuisance estimates to produce estimates of CATE. In this paper, we develop conformal meta-learners, a general framework for issuing predictive intervals for ITEs by applying the standard conformal prediction (CP) procedure on top of CATE meta-learners. We focus on a broad class of meta-learners based on two-stage pseudo-outcome regression and develop a stochastic ordering framework to study their validity. We show that inference with conformal meta-learners is marginally valid if their (pseudo outcome) conformity scores stochastically dominate oracle conformity scores evaluated on the unobserved ITEs. Additionally, we prove that commonly used CATE meta
    
[^368]: 使用Detectron2进行孟加拉语文档布局分析

    Bengali Document Layout Analysis with Detectron2. (arXiv:2308.13769v1 [cs.CV])

    [http://arxiv.org/abs/2308.13769](http://arxiv.org/abs/2308.13769)

    本研究使用Detectron2库中的先进模型，通过对孟加拉语文档进行布局分析，提高了模型的准确性。该研究讨论了速度和准确性的权衡，为未来的研究提出了方向。

    

    文档数字化对于保护历史记录、高效的文档管理和推进光学字符识别（OCR）研究至关重要。文档布局分析（DLA）涉及将文档分割为文本框、段落、图像和表格等有意义的单位。面对各种布局、历史文件和孟加拉语等特殊脚本的挑战，缺乏全面的孟加拉DLA数据集。我们利用Detectron2库中的先进的Mask R-CNN模型提高了孟加拉语文档的DLA模型的准确性。我们的评估包括三个变种：Mask R-CNN R-50、R-101和X-101，在BaDLAD数据集上使用PubLayNet的预训练权重和不使用预训练权重，该数据集包含人工注释的四个类别的孟加拉语文档：文本框、段落、图像和表格。结果表明这些模型在准确分割孟加拉语文档方面的有效性。我们讨论了速度和准确性的权衡以及未来的研究方向。

    Document digitization is vital for preserving historical records, efficient document management, and advancing OCR (Optical Character Recognition) research. Document Layout Analysis (DLA) involves segmenting documents into meaningful units like text boxes, paragraphs, images, and tables. Challenges arise when dealing with diverse layouts, historical documents, and unique scripts like Bengali, hindered by the lack of comprehensive Bengali DLA datasets. We improved the accuracy of the DLA model for Bengali documents by utilizing advanced Mask R-CNN models available in the Detectron2 library. Our evaluation involved three variants: Mask R-CNN R-50, R-101, and X-101, both with and without pretrained weights from PubLayNet, on the BaDLAD dataset, which contains human-annotated Bengali documents in four categories: text boxes, paragraphs, images, and tables. Results show the effectiveness of these models in accurately segmenting Bengali documents. We discuss speed-accuracy tradeoffs and unde
    

