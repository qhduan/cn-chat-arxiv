# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [Looped Weight-Space Programming: LLM-Written Transformers for Long Algorithmic Reasoning](https://arxiv.org/abs/2612.41432) | 该研究提出“循环权重空间编程”方法，让LLM将算法单步逻辑直接写入Transformer模块权重并通过循环重复执行，使仅20K权重的模型在Maze-Hard上达到100%解决率（而梯度下降训练为0%），可泛化至十万乘十万规模的迷宫，并在九个基准上以每个仅需1至37美元token的成本实现100%准确率。 |
| [^2] | [MO-GEPA: Pareto-Aware Multi-Objective Search in Reflective Text Evolution](https://arxiv.org/abs/2612.41428) | MO-GEPA通过帕累托感知的候选选择和多样性感知存档扩展了GEPA，实现了在反思式提示词优化中同时优化任务准确率与推理成本等竞争目标，其全部三个变体在多项任务和模型上均超越了MO-CAPO。 |
| [^3] | [Learning to Trade Efficiently with Financial World Models](https://arxiv.org/abs/2612.41421) | 该论文提出金融世界模型LeJEPA-WM，在固定算力预算下推导出预测学习与策略学习之间的最优计算分配，通过自回归预测冻结的市场表示并训练轻量策略头最大化净夏普比率，证明了在低信噪比的金融市场中“先预测、后行动”的分离范式具有计算优势。 |
| [^4] | [Optimal Last-Iterate Rates for Strongly Convex Stochastic Gradient Descent](https://arxiv.org/abs/2612.41420) | 本文证明了使用预设步长的随机梯度下降在非光滑强凸函数上，其最后迭代点的最优随时收敛率为 (log t)/t，且该结论对确定性次梯度和随机次梯度均成立。 |
| [^5] | [Distance based feature selection for microRNA-cancer classification](https://arxiv.org/abs/2612.41404) | 该论文提出了一种几何驱动的特征选择框架，通过比较类内与类间的点间距离分布并结合贪心搜索策略，寻找在病例/对照组间分布差异显著的miRNA子集，用于癌症分类。 |
| [^6] | [Improved Analysis of Stein Variational Gradient Descent](https://arxiv.org/abs/2612.41400) | 该论文针对平均场与有限粒子两种情形下的SVGD提出了假设条件更宽松的改进收敛性分析，使高斯混合等常用目标分布也能被现有理论覆盖。 |
| [^7] | [CDLM-Solver: Continuous Diffusion Language Models Can Generate One Thousand Tokens in 16 Steps](https://arxiv.org/abs/2612.41338) | CDLM-Solver是一种无需训练的采样器，通过外推模型预测的变化来加强位置之间的反馈，使连续扩散语言模型仅需16步就能生成一千个token的高质量文本，同时大幅减少函数评估次数。 |
| [^8] | [NumericBridge: Mitigating Numerical Discrepancies in Existing GPU and NPU Stacks at Scale](https://arxiv.org/abs/2612.41334) | 提出开源框架NumericBridge，通过自然语言驱动的智能体自主诊断并修复GPU与NPU技术栈间大语言模型的数值差异，并依托开放社区共享测量、测试与修复方案。 |
| [^9] | [When Can a Disconnected Agent Act? Budgeted Policy Leases and Safe Abstention Under Stale State](https://arxiv.org/abs/2612.41317) | 该论文提出用时间受限、权威强制执行的“策略租约”取代缓存判定，解决陈旧策略状态下AI智能体的可靠授权问题，并通过自适应信道因子化推理（ACFI）在树形任务交互的独立策略模块间实现精确且高效的预算化租约选择与安全弃权。 |
| [^10] | [cinnamon: A Python Library for Declaring, Checking, and Reusing Configuration Spaces in Machine Learning](https://arxiv.org/abs/2612.41309) | cinnamon 是一个开源 Python 库，它将机器学习研究的配置空间声明与实现实验的代码组件解耦，支持带类型、取值范围和条件关系的配置声明与校验，并可跨项目复用配置，从而能提前发现无效的参数组合。 |
| [^11] | [Leveraging Generative Uncertainty Modeling for Distributionally Robust Offline Reinforcement Learning](https://arxiv.org/abs/2612.41298) | 提出了一种基于流模型的生成式不确定性集合构建方法，用于分布鲁棒离线强化学习，能够捕捉时间耦合的、多样且合理的分布偏移，同时避免了矩形不确定性带来的过度悲观问题以及传统散度度量在高维设置下的局限。 |
| [^12] | [Audit Starvation: When Budget-Constrained Oversight of LLM Agents Neglects Violation Types, and What Fixes It](https://arxiv.org/abs/2612.41276) | 本文发现预算受限的LLM智能体监督中，基于似然比排序的审计策略会系统性“饥饿”某些违规类型，甚至不如随机审计，而聚合指标掩盖了这一问题。 |
| [^13] | [Semantically-guided Dynamic Metric Learning for Zero-Shot Urban Traffic State Inference: Leveraging LLM-Augmented Knowledge Graphs](https://arxiv.org/abs/2612.41272) | 该论文提出语义引导动态度量学习框架SDML，通过大语言模型增强的知识图谱生成节点语义先验，从而实现对未部署检测器的城市节点的零样本交通状态推断。 |
| [^14] | [Beyond Full Rank: Jacobian Volume Inversion in Gaussianized JEPAs](https://arxiv.org/abs/2612.41268) | 本文揭示了高斯化JEPA的一个关键失效模式：即使嵌入已接近满秩、协方差误差低且线性探测准确，其雅可比对数体积密度分数仍可能反转分布内外样本的排序，导致OOD检测彻底失效。 |
| [^15] | [Bandwidth Overshoot in Quantum Feature Maps Under Distribution Shift](https://arxiv.org/abs/2612.41253) | 该研究发现，在分布偏移场景下，基于源数据选择的量子特征映射带宽会出现过冲现象，导致医学成像分类任务中AUC性能最高下降0.111，揭示了量子核方法带宽选择策略对分布偏移的脆弱性。 |
| [^16] | [Text-assisted conformal causal inference for randomized trials with missing outcomes](https://arxiv.org/abs/2612.41200) | 该论文提出了一个文本辅助的共形因果推断框架，利用文本嵌入或大语言模型预测，为存在缺失结局的随机试验中的个体处理效应构建具有有限样本覆盖保证的预测区间。 |
| [^17] | [Safely Optimal: Pure Exploration in Bandits with Unknown Linear Constraints](https://arxiv.org/abs/2612.41198) | 本文首次刻画了在具有未知线性约束的多臂老虎机中识别安全最优策略的统计困难性，推导出信息论下界，并据此提出了匹配下界的算法框架 PRUNE。 |
| [^18] | [Improving Plasticity in Continual Reinforcement Learning via Orthogonal Equivalence Transformation](https://arxiv.org/abs/2612.41191) | 该论文提出基于正交等价变换的COET框架，通过对隐藏权重矩阵两侧施加正交变换以保留初始奇异值，在不向任务损失添加谱惩罚的情况下缓解持续强化学习中的可塑性丧失问题。 |
| [^19] | [Expanders meet expressivity -- universal approximation and depth separation in sparse ReLU networks](https://arxiv.org/abs/2612.41170) | 该论文证明基于扩展图的稀疏ReLU子网络即使每个神经元仅有常数个连接，也能以稠密网络的最小宽度d+1实现万能逼近，且这种稀疏度在正则扩展图族中本质最优，同时给出深度分离结果。 |
| [^20] | [SAT: A SOM-Attention Transformer for Topology-Preserving and Interpretable Student Orientation Prediction](https://arxiv.org/abs/2612.41157) | 该论文提出SAT模型，将可微分的Kohonen自组织映射融入Transformer多头注意力机制，通过拓扑邻近度正则化实现拓扑保持且可解释的学生学业方向预测，并在485条摩洛哥学生真实数据上验证了效果。 |
| [^21] | [Spatial World Model: Spatially Structured Latent Dynamics and Planning](https://arxiv.org/abs/2612.41156) | 该论文提出了空间世界模型（SWM），通过正交性与方向排序两种几何性质学习空间结构化的潜在动态，使潜在空间反映环境的空间组织，从而提升可解释性并支持面向目标的规划。 |
| [^22] | [Good Readers Can Be Poor Writers: KV Cache Reuse in Looped Language Models](https://arxiv.org/abs/2612.41143) | 论文揭示了循环语言模型中 KV 缓存的“读取能力”与“写入质量”相互解耦——擅长读取缓存的策略未必擅长构建缓存，并通过追踪读取依赖推导出精确的预填充关键路径与前缀分类理论，在 vLLM 中实现防止缓存损坏并将服务时间减半。 |
| [^23] | [Deslopper](https://arxiv.org/abs/2612.41139) | 本文论证AI“垃圾文本”并非文本的内在属性，而是取决于文本与其预期使用场景惯例之间的错配，因此现有黑盒商业检测工具不可靠，并提出名为Deslopper的去slop方法。 |
| [^24] | [How Transformers Learn the Semantic Structure of Language: Compositionality and Invariants of Internal Representations](https://arxiv.org/abs/2612.41131) | 本文通过两个同态映射将语言的语义组合结构（语义单元的形成与复用）与Transformer内部表示的不变量相对应，并给出了下一词元预测训练能够使网络计算再现语言语义操作层级、减小“同态缺陷”的条件。 |
| [^25] | [Fine-Tuning Creates Confident Errors: Clarification Failure in Bengali - English Agricultural Question Answering](https://arxiv.org/abs/2612.41120) | 微调显著提升了农业灌溉问答中完整问题的数值准确率，但也使模型在面对信息不完整的问题时自信地虚构缺失输入而非请求澄清；仅向微调数据中加入少量（300个）澄清示例，即可显著提高模型的澄清请求率并减少虚构答案。 |
| [^26] | [Post-hoc Pareto selection of trees for fairness-aware random forests](https://arxiv.org/abs/2612.41119) | FairFront 将训练好的随机森林中的每棵树按准确性与所选公平性度量排序为帕累托前沿，仅凭一次训练和 1%–7% 的额外计算时间，就能为任意群体公平性度量提供一组可事后选择的森林，且既不需要预测时的敏感属性，也不需要重新训练。 |
| [^27] | [ASD: Auditing Source Dependence in LLM Judges For Scientific Benchmarking](https://arxiv.org/abs/2612.41116) | 本文提出ASD两阶段审计方法，通过改变大语言模型裁判证据中的源内容并测量其判定结果的变化，来审计LLM裁判在科学基准评估中究竟是依据答案本身质量还是依据对源论文的访问做出判定。 |
| [^28] | [Cohomology-Aware Randomized Trial Spaces for Structure-Preserving PDE Approximation](https://arxiv.org/abs/2612.41104) | 本文证明了带微分约束的嵌套试探空间稠密当且仅当恰当分量部分稠密且调和投影满射，量化了恰当—调和耦合造成的最坏情形误差，并提出了一个消除该耦合障碍的上同调感知框架。 |
| [^29] | [DAIMON: label-free transfer learning for interatomic potentials and electronic couplings across chemical spaces](https://arxiv.org/abs/2612.41086) | DAIMON是一种数据高效的域自适应框架，通过学习域不变的分子表示实现跨化学空间的无标签迁移学习，在电荷转移积分预测以及分子能量与力预测两项任务上均显著超越现有方法。 |
| [^30] | [Cross-conformal Gaussian process regression with locally adaptive prediction intervals for reliable data-driven electric motor design](https://arxiv.org/abs/2612.41079) | 该论文提出将高斯过程回归与基于CV+的交叉保形预测相结合，并采用高斯过程预测标准差或习得尺度函数进行局部自适应归一化，为数据驱动的电机设计提供了具有分布无关有限样本覆盖率保证的可靠不确定性量化方法。 |
| [^31] | [ForeGuard: Task-Grounded Predictive Multimodal Safety for Embodied Agents](https://arxiv.org/abs/2612.41074) | ForeGuard提出了一个面向具身智能体的任务关联预测式多模态安全框架，通过动作条件空间查询与目标引导视觉匹配评估提示注入、任务冲突、碰撞和错误停止四类风险，并交替使用世界模型与智能体策略副本预判动作的后续后果。 |
| [^32] | [DiffraCSP: Asynchronous Dual-Stream Flows for Crystal Generation and Diffraction Inversion](https://arxiv.org/abs/2612.41067) | DiffraCSP 提出异步双流连续流框架，无需预先指标化或空间群指定，即可直接从粉末X射线衍射图谱与成分约束重建3D晶体结构，同时支持高速高质量全新晶体生成，在结构恢复率和生成指标上均大幅超越现有基线。 |
| [^33] | [Geometry-First Pretraining: Distilling Environment-Invariant Skeleton Structure into Lightweight Convolutional WiFi CSI Encoders for Cross-Environment Activity Recognition](https://arxiv.org/abs/2612.41064) | 该论文提出“几何优先预训练”方法，通过让轻量级卷积WiFi CSI编码器预训练时回归环境不变的骨架结构描述符，仅需少量标注样本（K=10）即可在跨环境活动识别中相比纯监督学习显著提升准确率，并发现该增益依赖于网络家族而非模型容量。 |
| [^34] | [Finding a Population Having the Better Distribution: Theory and Sequential Search](https://arxiv.org/abs/2612.41060) | 该论文研究在无穷多个总体中寻找更优分布总体的序贯搜索问题，利用 Gittins 指数理论证明“总是抽样当前最可能为好的总体”是最优策略，并证明最优策略永不重新访问已丢弃的总体。 |
| [^35] | [Nesterov Policy Optimization](https://arxiv.org/abs/2612.41057) | 提出Nesterov策略优化（NPO），一种基于策略镜像下降、采用Nesterov更新锚定策略的离策略强化学习算法，可在提升大语言模型任务能力的同时有效保持其通用能力稳定。 |
| [^36] | [PhysBarrier-WM: Division-Free Polytope Control Barriers, Stateless Antithetic Dithering, and Structure-Preserving Online World Models](https://arxiv.org/abs/2612.41052) | 该论文提出PhysBarrier-WM三层控制与安全防护架构，通过无状态对偶抖动消除量化偏差，并在单个Triton内核中实现零除法的多面体离散控制屏障滤波器，比现有QP求解器最快提升三个数量级，实现高频安全的GPU并行机器人控制。 |
| [^37] | [SDE Matching with Mixture Posteriors](https://arxiv.org/abs/2612.41039) | 该论文将SDE匹配方法扩展至高斯混合后验，通过在当前状态下按职责度加权平均各分量漂移，在保持无需模拟训练的同时，能够更好地处理模糊观测与分支动力学等存在多种潜在解释的情形。 |
| [^38] | [Human vs. AI: Do Automated Audio Aesthetic Scores By Meta Audiobox Overlap with Human Perceived Music Complexity? A Study of Popular Drum Patterns](https://arxiv.org/abs/2612.41032) | Meta Audiobox的自动化音频美学复杂度评分与人类感知的音乐复杂度仅呈微弱且不显著的相关，模型主要依据音符起始点的数量与密度进行评分，而人类的判断则依赖不同的感知维度。 |
| [^39] | [Information-based Invariance, Equivariance, and Expressivity for Graph Neural Networks](https://arxiv.org/abs/2612.41026) | 本文提出图神经网络应对同一信息在非同构图表示中的变化保持不变性/等变性并具备相应表达能力，证明现有GNN架构不满足该性质，并给出一种通用修改方法，在不引入显著开销的情况下实现完美的不变性/等变性与鲁棒的准确率。 |
| [^40] | [Which Repairs Would Have Failed? Partial Identification of Watermark Effects in Coding Agents](https://arxiv.org/abs/2612.41014) | 该论文对编码智能体日志水印对修复结果的因果效应进行部分识别，利用双因果最优传输给出失败风险的尖锐界限，并揭示预测的贝叶斯风险与仅凭基线归因的极小极大遗憾随历史长度呈相反的单调趋势。 |
| [^41] | [Efficient Filtering and Selection of Text-to-Image Diffusion Outputs with Conformal Guarantees](https://arxiv.org/abs/2612.41004) | 该论文提出了一种具有统计保证的方法，通过从扩散模型去噪早期估计中预测最终图像质量，并利用保形校准技术实现生成结果过滤与随机种子选择，在大幅节省计算资源的同时确保保留输出达到用户指定的可靠性水平。 |
| [^42] | [Correcting Stochastic Sampling in Coupled Flow Matching](https://arxiv.org/abs/2612.40989) | 该论文发现噪声-数据耦合会破坏流匹配中标准随机采样公式的正确性，并提出了一种无需训练、每个样本仅需额外一次速度评估的修正方法PAIRADD，在耦合瑞士卷和文生图重流模型上显著提升了采样质量（如将FID从54.86降至26.49）。 |
| [^43] | [CPE: Certified Partial Execution for Consensus-Based Program Selection](https://arxiv.org/abs/2612.40978) | 提出可认证部分执行（CPE）方法，通过分区查询与分数上下界认证，在无需执行全部测试的情况下即可保证选出与穷举评估完全一致的程序及完整测试记录，在77个历史开发矩阵上将总查询次数减少超过21.79%。 |
| [^44] | [How Much of the Satellite-Poverty Temporal Gap Is Survey Noise? Measuring and Respecting the Label-Noise Ceiling](https://arxiv.org/abs/2612.40961) | 该论文提出SANE方法，仅利用公开调查标签估计家庭方差，揭示了抽样噪声是卫星预测贫困变化困难的重要原因（贡献了水平到变化差距的30%），并通过融合调查与卫星估计将MSE降低了12.2%。 |
| [^45] | [CoLES: A Continual Learning Evaluation Suite for Forgetting and Plasticity in LLM Post-Training](https://arxiv.org/abs/2612.40958) | 该论文提出了CoLES——一个涵盖6个异构任务、52万条精选样本的持续学习评估套件，用于系统研究LLM后训练中的遗忘与可塑性，并揭示了序贯全量微调可产生正向后向迁移且优于联合训练、共享LoRA更易遗忘、格式劫持会掩盖保留能力等关键发现。 |
| [^46] | [DFT-level continuum solvation from small molecules to proteins with an equivariant neural network](https://arxiv.org/abs/2612.40956) | 本文提出CosMACE等变神经网络，通过学习溶质空腔静电势实现了比DFT参考方法快86倍的连续介质溶剂化计算，可扩展至万原子级蛋白质，并保持COSMO-SAC相平衡与分配系数预测的准确性。 |
| [^47] | [CREMA: Stable RL in LLMs without importance ratios or router replay](https://arxiv.org/abs/2612.40955) | CREMA通过分数中心化REINFORCE结合对训练器EMA参考策略的token级KL惩罚，在不使用重要性比率或路由器重放的情况下实现了LLM强化学习的稳定训练，并证明训练分布会收敛到固定的目标分布。 |
| [^48] | [SherryOmni: How Far Can One GPU Take You? Parameter-Efficient Adaptation of Qwen4 for Spoken Dialogue](https://arxiv.org/abs/2612.40932) | 该研究仅在一块GPU上适配1495万个语音接口参数并保持Qwen4-35B-A3B主模型冻结，构建了无需中间转录的端到端语音对话系统SherryOmni 1.0，在BBH等推理基准上取得了接近文本输入水平的成绩。 |
| [^49] | [Higher-Order Confidence Intervals for Large Language Model Evaluation](https://arxiv.org/abs/2612.40927) | 提出高阶置信区间（HOCI）框架，通过仅在基准问题的小随机子集上重复评估并结合高阶修正，以极低成本量化大语言模型间平均性能差异在评估运行中的波动，实现高效精确的同步置信区间。 |
| [^50] | [SAN: Style-Adaptive Zero-Shot Coordination via Dynamic Partner Inference](https://arxiv.org/abs/2612.40925) | 提出了首个风格感知的种群训练框架SAN，利用潜在风格推理模块和基于Transformer的选择器动态捕捉并适应人类伙伴策略与风格的演变，从而实现更鲁棒的零样本动态协调。 |
| [^51] | [Reinforcement Learning from Outcomes Underpays Checking Evidence and Withholding Rare Forbidden Actions in Tool-Using Agents](https://arxiv.org/abs/2612.40924) | 该研究证明了仅基于结果奖励的强化学习会使猜测与核查证据同等有利可图、且罕见的拒绝请求缺乏学习信号，导致工具使用智能体持续出现未经授权的行动，而通过重放工具调用识别有信息量的核查行为并将其插入训练回合可有效缓解这一问题。 |
| [^52] | [Variance-Reduced Post-Training via Action-Level Behavior Policy Optimization](https://arxiv.org/abs/2612.40903) | 该论文提出动作级行为策略优化框架，通过在每个在策略状态下将行为策略优化为动作级提议分布，以闭式形式最小化策略梯度方差中可控的动作项，从而在保持在策略状态分布的同时实现方差缩减的后训练。 |
| [^53] | [How Many Bits Does Intelligence Need? A Three-Term First-Principles Law Connecting Bit-Plane Arithmetic, Fisher Water-Filling, and Decision Flips](https://arxiv.org/abs/2612.40897) | 该论文通过结合性定点整数累加将计算漂移与表示损失解耦，并推导出一个统一编码效率、Fisher曲率注水与决策翻转容差的封闭形式三项第一性原理定律，给出低比特LLM量化所需最小平均比特宽度的解析表达式。 |
| [^54] | [Digital Tycho: Benchmarking scientific discovery by AI through active telescope observations](https://arxiv.org/abs/2612.40894) | 该论文提出“数字第谷”基准，要求AI智能体自主选择望远镜观测的时间、地点、指向和放大倍率来观测修改版太阳系，并推断轴倾角、相对质量和引力定律，以评测AI的主动式科学发现能力；结果表明19种智能体配置得分差异悬殊（17.84至87.45），且仅有少数智能体能够识别出力的函数形式。 |
| [^55] | [Predicting Chain-of-Thought Correctness from Trajectory Geometry](https://arxiv.org/abs/2612.40886) | 论文提出用思维链轨迹的几何特征（如迁移能量、语义漂移、路径熵等）来预测推理答案的正确性，其平衡准确率达0.754，显著优于仅使用长度或句子嵌入的方法。 |
| [^56] | [CISE: Time Series Anomaly Detection as Constrained Initial State Estimation](https://arxiv.org/abs/2612.40863) | 该论文提出CISE方法，将时间序列异常检测重新定义为受约束的初始状态估计问题，通过检验是否存在一个满足正常状态约束的单一初始状态能在共享动力学下解释整个观测窗口来识别异常，从而克服了传统方法中正常轨迹差异大而异常轨迹重构误差小的缺陷。 |
| [^57] | [Handling Numeric Attribute Noise in Tables with a Corruption Prior](https://arxiv.org/abs/2612.40854) | 该论文提出CellPFN方法，通过学习干净表格与损坏过程的显式先验，用仅在合成表格上训练的网络以上下文方式检测真实表格中数值单元格的属性噪声，在53个测试表格上平均优于十四个不具备此类先验的参考方法。 |
| [^58] | [Depth beats Breadth: Rethinking Data Curation for SSL](https://arxiv.org/abs/2612.40846) | 该论文的核心发现是自监督学习的数据策划应“重深度、轻广度”——在覆盖领域粗粒度区域后，用固定图像预算将更多样本集中于更少的概念，可同时提升下游任务性能和泛化能力，且该结论在四种 SSL 架构上均一致成立。 |
| [^59] | [Predicting Anomaly Scores, Not Signals: Anomaly Future Score for Multivariate Time Series Anomaly Prediction](https://arxiv.org/abs/2612.40842) | 提出异常未来分数（AFS）方法，通过直接预测未来异常分数而非信号值，结合状态检测器与预测检测器的分数，在十五个数据集上无需标签或合成异常即取得最佳异常预测性能。 |
| [^60] | [A Spectral Theory of Explanations: Connecting SHAP Values with Formal Explanations](https://arxiv.org/abs/2612.40833) | 该论文构建了一个统一的谱理论框架，通过傅里叶分析将SHAP值与溯因解释等形式化解释概念联系起来，揭示其分歧源于对相同谱项的不同组合方式，并为无关特征的SHAP值给出了界（对决策树和多数投票树集成具有维度无关保证）。 |
| [^61] | [Adapting Strong Receding-Horizon Quadruped Stair Policies: Action Selection, Dynamics Identification, Tracking Compensation, and Capability Retention](https://arxiv.org/abs/2612.40820) | 该论文在50Hz执行受限控制栈上提出接触前动作选择、递归在线动力学辨识、关节跟踪误差超前补偿和带名义锚定的低秩权重可塑性四种适应机制，将四足机器人爬楼梯策略在未见任务上的完成率从59.38%提升至89.94%，同时保持原有能力。 |
| [^62] | [A Mathematical Theory of Self-Transformation: Survival and Renewable Self-Revision in Physical Systems](https://arxiv.org/abs/2612.40819) | 该论文为能够自我更换关键部件的物理系统建立了数学理论，证明当储备平均收支平衡且满足两个判据时，维持持续服务的对数概率损失随容量的平方成反比衰减。 |
| [^63] | [Estimator-Aware Residual Transport Couplings for Multilevel MCMC](https://arxiv.org/abs/2612.40816) | 该论文提出面向多层MCMC的估计器感知残差输运耦合方法，基于离散化尺度残差微分同胚推导出KL/χ²散度与IMH/SNIS方差的领先阶展开，揭示分布拟合与估计器方差服从不同规律，并证明SNIS与加性Stein控制变量在一阶意义上等价，从而在相邻层级差异较大时仍保持耦合稳健性。 |
| [^64] | [Non-crossing prediction intervals with kernel sum-of-squares](https://arxiv.org/abs/2612.40814) | 该论文提出了一个基于核平方和的框架，从设计上保证预测区间不交叉，将软正则化与硬约束学习问题统一形式化为可通过凹凸过程求解的凸差分规划，并证明了收敛性及样本外覆盖保证。 |
| [^65] | [AHR-MBConv-UNet: Multi-Task Breast Lesion Segmentation and Classification via Adaptive Preprocessing and HRM-GAN Synthesis](https://arxiv.org/abs/2612.40784) | 该论文提出一种端到端多任务乳腺病灶分割与分类框架，融合肿瘤感知自适应预处理、含高分辨率MBConv块的AHR-MBConv-UNet模型，以及可合成万张逼真图像以缓解数据稀缺的HRM-GAN，显著提升了病灶对比噪声比与图像质量。 |
| [^66] | [Distribution-Aware Feature Response Explanations](https://arxiv.org/abs/2612.40779) | 该论文提出了局部部分依赖图（l-PDP），利用核密度估计构建分布感知的局部性，解决了传统PDP在特征相关时于分布外数据点评估模型而导致解释误导的问题，从而提供更现实可靠的模型预测解释。 |
| [^67] | [PlantTaxa: An Intelligent Context-Aware Plant Disease Diagnosis and Agricultural Advisory Framework Using Deep Learning and Environmental Intelligence](https://arxiv.org/abs/2612.40773) | 提出了PlantTaxa智能框架，融合ResNet50视觉特征提取、持续同调拓扑表示与图神经网络三种特征学习组件进行植物病害诊断，并结合气象数据与AI辅助养护建议，实现情境感知的农业决策支持。 |
| [^68] | [A Tropical Linear Approximation Framework and the Tropical Inversion Problem](https://arxiv.org/abs/2612.40768) | 该论文提出了以热带反演问题（TIP）为核心的热带线性逼近统一框架，证明了TIP的NP难性并开发了近似反演算法，可将动态规划Bellman方程、热带矩阵分解、凸分段线性拟合等问题归约至该框架，并应用于路网状态估计与推荐系统。 |
| [^69] | [Loop or Ask? Where Decision Models Should Spend Extra Compute](https://arxiv.org/abs/2612.40766) | 论文在需要不同组合方式的精确决策任务上比较了“循环”（重复运行层）、“询问”（逐个查找并组合事实）和生成token推理三种增加计算的方式，发现循环主要提升事实读取能力而询问更能修复事实组合能力，从而指明了决策模型额外计算应投入的方向。 |
| [^70] | [Probe, Predict, Plan: Hardware-Aware Test-Time Scaling on Personal Devices](https://arxiv.org/abs/2612.40754) | 该研究在 Apple Silicon 个人设备上实测发现，并行采样投票等测试时扩展策略的实际成本收益远低于面向云端大批量服务场景的扩展律预测，为此提出硬件感知的每步成本模型以指导个人设备上推理计算的最优分配。 |
| [^71] | [UniLatent: Scalable Latent Alignment Across Heterogeneous Image and Video VAEs](https://arxiv.org/abs/2612.40750) | UniLatent提出了一个O(N)复杂度的规范潜空间枢纽，通过锚点元组、解析相位核与LoRA折叠等技术，实现13个异构图像与视频VAE之间无需像素转换的互操作，将存储削减3.14倍并将视频推理在NPU上加速至4.12倍。 |
| [^72] | [MacroFit: Hardware-Efficient Macro Scaling for MXFP4 Quantization](https://arxiv.org/abs/2612.40738) | 提出MacroFit逐行宏缩放方法，通过建模各组量化误差在点积中的相互作用来联合搜索最优缩放因子，在仅需GEMM尾声阶段一次重缩放的硬件高效约束下显著提升MXFP4 W4A4量化的精度。 |
| [^73] | [LS-JEPA: Learning Long Short-Term Dynamics for Fast Latent Planning](https://arxiv.org/abs/2612.40732) | 本文提出LS-JEPA，一种在长短期时间尺度上联合学习正逆动力学的端到端潜在世界模型，通过结合单步预测、多步自回归展开与端点条件化动作解码，学习与动作相关的表征，并支持推理阶段的快速潜在规划。 |
| [^74] | [Does Sparse Attention Fail the Heads That Copy?](https://arxiv.org/abs/2612.40731) | 该论文提出一种诊断测试方法，首次量化发现 DeepSeek 稀疏注意力（DSA）中跨注意力头共享 token 选择和不完美模仿会使归纳头等负责复制模式的注意力头损失 20–30 个百分点的准确率，而这种退化无法通过困惑度检测出来。 |
| [^75] | [Group Advantage-Invariance Policy Optimization](https://arxiv.org/abs/2612.40728) | 提出群组优势不变性策略优化（GAIPO），通过分层信用分配解决可验证奖励与偏好奖励模型结合时偏好信号对验证器学习的干扰问题。 |
| [^76] | [Beyond Ranking: How Score Spacing Shapes Visual Token Pruning](https://arxiv.org/abs/2612.40712) | 本文揭示：在不改变相关性分数排序的前提下，仅调整分数间距（如从Min-Max改为排名间距）就能大幅改变DPP和MMR两种视觉Token剪枝规则所保留的Token（15-54%），甚至逆转二者的性能优劣。 |
| [^77] | [Which gates matter? An empirical study of post-detection alert filtering for low-count business metrics](https://arxiv.org/abs/2612.40700) | 该论文在统一告警频率上限下系统实证评估了多种告警过滤器，发现冷却期是唯一能显著提升召回率的过滤器（高销量序列最高提升9.6个百分点），而过滤器对低计数业务指标的收益有限甚至可能降低召回。 |
| [^78] | [TorchSpec: A Framework for Disaggregated Speculative Decode Training](https://arxiv.org/abs/2612.40677) | 提出TorchSpec框架，通过将投机解码中的推理与训练解耦，解决前沿大模型草稿训练面临的隐藏状态数据量巨大、单GPU内存不足以及推理与训练容量配比僵化的问题。 |
| [^79] | [IntelX: Autonomous Indoor Exploration via Local Coverage Gain Prediction and Structure-Aware Planning](https://arxiv.org/abs/2612.40651) | 该论文提出 IntelX 框架，利用单个轻量级 U-Net 在占据图像上稠密回归候选目标的局部覆盖增益，无需地图补全或边界检测即可实现高效自主的室内探索。 |
| [^80] | [Attribution Vergence: A Mechanistic Indicator across Grokking and Adversarial Transfer](https://arxiv.org/abs/2612.40643) | 提出了“归因聚散”这一宏观可观测指标，通过测量归因贡献结构在特征聚合过程中Rényi-2有效维数的变化来量化其结构性重组，并在统一聚合节点框架下给出了理论保证，可作为连接内部机制与顿悟、对抗迁移等宏观行为的机制性指标。 |
| [^81] | [CARGO: Capacity-Aligned Routing via Generated Orders for the k-Delivery Traveling Salesman Problem](https://arxiv.org/abs/2612.40635) | CARGO是首个专门针对k配送旅行商问题的神经组合优化框架，它将顺序探索与容量可行路径构建相分离，并利用生成的路径状态动态引导搜索，从而在车辆容量约束下为共享单车再平衡生成更短的高质量路线。 |
| [^82] | [Scalable Benchmarking of Large Language Model Errors of Omission in Longitudinal Electronic Health Records](https://arxiv.org/abs/2612.40628) | BlindSpot框架通过自动从去标识化患者时间线生成合成EHR指令与遗漏导向评分标准，实现了对大语言模型在纵向电子健康记录问答中遗漏错误的低成本可扩展基准测试，且其模型排名与医生独立整理的基准高度一致。 |
| [^83] | [Fully Online Decentralized Learning in Markov $\alpha$-Potential Games with High-Probability Nash Regret and Last-Iterate Guarantees](https://arxiv.org/abs/2612.40623) | 该论文提出了首个完全在线、无需协调的去中心化学习算法，在老虎机反馈下的马尔可夫α-势博弈中实现了高概率 $\widetilde O(T^{-1/5})$ 时间平均纳什间隙界及末次迭代保证。 |
| [^84] | [Geometry Conditioning in Neural Operators through Representation Alignment](https://arxiv.org/abs/2612.40622) | 提出了一种名为GEAR的轻量级正则化框架，通过将表示的局部关系与几何定义的关系对齐，使几何信息能够独立于算子架构来指导神经算子的训练，而无需专门的几何处理架构机制。 |
| [^85] | [Certifying Multiple Instance Learning under Sparse Attention Score Perturbations](https://arxiv.org/abs/2612.40613) | 提出联盟约束多示例学习方法CoCoMIL与Sparse Prefix认证技术，通过子集大小相关的注意力质量包络约束，在稀疏注意力分数扰动下实现了比个体权重上限更紧致的鲁棒性认证下界。 |
| [^86] | [Miss-Rate-Oriented Candidate Scoring for Human Trajectory Prediction](https://arxiv.org/abs/2612.40600) | 提出阈值自适应候选评分方法TACS，通过建模最终位移误差分布将候选轨迹分数定义为预测漏检率，使单一模型无需重新训练即可估计任意距离阈值下的漏检率，并在三个数据集的大多数设置下取得最低漏检率。 |
| [^87] | [Layer-wise Adaptive Gradient Compression with Generalized Error Estimation](https://arxiv.org/abs/2612.40589) | 提出GenComp方法，通过在误差测量空间（梯度或潜在激活）、误差度量方式和测量频率三个维度上泛化逐层自适应梯度压缩，诱导出不同的逐层压缩动态，从而提升大规模分布式训练的任务性能与压缩比。 |
| [^88] | [JASPER: Joint Action-State Prediction with Embedding Regularization](https://arxiv.org/abs/2612.40588) | JASPER 通过端到端联合学习编码器、动作无关的未来预测器和策略，并利用干净潜在量损失重加权和带噪输入停止梯度防止流匹配潜在预测中的特征坍塌，从而显著提升了闭环操控性能。 |
| [^89] | [Score-Only Sampling with Squared-Logarithmic Query Complexity](https://arxiv.org/abs/2612.40584) | 本文提出一种仅依赖分数估计的采样器，对于固定维数和二阶矩界的目标分布，实现了随精度参数仅按平方对数增长的确定性查询复杂度 $O(\log^2(1/\delta))$。 |
| [^90] | [Do Soft Prompts Reduce Capability Interference in Multi-Teacher On-Policy Distillation?](https://arxiv.org/abs/2612.40580) | 该论文从理论上证明，在冻结语言模型的多教师在线策略蒸馏中，共享软提示并不能普遍防止能力干扰——只有当提示更新与权重更新的受限二次型互为正标量倍数时，二者对所有教师对的第一阶迁移符号才必然一致，且可构造出训练路径完全相同但成对迁移符号相反的教师对。 |
| [^91] | [ReMaTS: Residual Learning with History-Matched Difference Supervision for Text-Enhanced Time Series Forecasting](https://arxiv.org/abs/2612.40551) | ReMaTS通过冻结数值主干、让文本专家学习预测固定的残差目标，并利用历史匹配的相似样本对进行修正差异监督，从而确保文本信息在时间序列预测中得到有效利用。 |
| [^92] | [A Self-versus-Peer Test of Pre-generation Probes in the AIMO Interpretability Challenge](https://arxiv.org/abs/2612.40550) | 在AIMO可解释性挑战赛中，预测被评估模型正确性的信息广泛存在于各模型的共享表示之中，因此在其自身预生成隐藏状态上训练的探针相较于同伴模型上的探针仅有微小优势。 |
| [^93] | [The Xu-TGR Criteria for Artificial General Intelligence: From the Concept of Generality to a Minimal Benchmark Design for Quasi-AGI](https://arxiv.org/abs/2612.40545) | 该论文提出判定通用人工智能（AGI）的三项准则——场景通用性、人群通用性和规范通用性，并在此基础上为“准AGI”阶段设计了一个最小基准方案。 |
| [^94] | [The 2KB Token: Attending Directly to a Shared Cross-Layer KV Cache](https://arxiv.org/abs/2612.40502) | 该论文提出将一个token所有层的KV缓存压缩64-72倍为单一共享的2KB int4编码，并通过自蒸馏KL修复离线训练轻量编解码器，在几乎无损精度的情况下大幅提升长上下文LLM推理的内存效率。 |
| [^95] | [Measure, Then Decide: Small Vision-Language Models for Reading Charts](https://arxiv.org/abs/2612.40490) | 该论文的核心创新在于让小型视觉语言模型（9-12B参数，单GPU可运行）学会从图表中测量关键价格水平，再由普通代码执行交易规则，而非让模型直接决策，这种“测量而非决策”的微调策略使基于规则的交易决策准确率（macro-F1）从未微调的0.08-0.22提升至0.82-0.85，同时保证数据不出本地。 |
| [^96] | [Obtaining objective labels and analysing annotator subjectivity by using a Rasch model for ordinal speech processing](https://arxiv.org/abs/2612.40484) | 本文提出使用Rasch模型从多位标注者的有序标注中计算标量参考标签，以刻画标注者偏差差异、避免线性假设并控制混杂变量，从而为语音任务获得更客观的标签并分析标注者主观性。 |
| [^97] | [Credit-Risk Screening Under Fixed Review Capacity: An Uncertainty-Aware Comparison of Random Forest and Logistic Regression](https://arxiv.org/abs/2612.40481) | 该研究在固定审核容量这一更贴近实际运营场景的设置下，采用不确定性感知的配对自助法比较随机森林与逻辑回归的信贷风险筛选效果，发现两模型之间不存在统计学上的显著差异。 |
| [^98] | [Beyond Exchangeability: A Comprehensive Benchmark of Conformal Prediction Under Covariate Shifts](https://arxiv.org/abs/2612.40461) | 该论文首次以标准分裂共形预测为基线，将协变量偏移下的共形预测方法系统地归为四大类，并在多个低维、高维仿真场景和真实数据集上进行了全面的基准比较，为实践者选择合适方法提供了依据。 |
| [^99] | [Efficient Randomized Sampling for Linear Bandits with Optimal Minimax Regret](https://arxiv.org/abs/2612.40460) | 本文提出受Thompson采样启发的算法，在随机线性赌博机上实现匹配极小极大下界的$O(d\sqrt{n})$最优遗憾，且每轮仅需一次线性优化oracle调用，是首个达到该最优遗憾率的计算高效算法策略。 |
| [^100] | [Rivus: Out of HBM? Serving Infinite Remote CPU KV Cache at Local GPU Speed](https://arxiv.org/abs/2612.40458) | Rivus 通过消除 RDMA 传输碎片化、将逐层远程传输与预填充计算重叠、并最小化对 GPU 前向执行的干扰，使存放在远程 CPU 内存中的 KV 缓存能达到本地 GPU HBM 性能的 95.4%-99.7%，从而支持无限的 KV 缓存容量。 |
| [^101] | [Same Function, Different Dynamics: Understanding Muon's Response to Reparameterization](https://arxiv.org/abs/2612.40446) | 该论文提出了局部干预响应分析框架Libra，系统研究了Muon优化器在SwiGLU语言模型保函数重参数化下的响应，揭示了对均匀缩放的响应遵循更新同质性，并将牛顿-舒尔茨迭代引起的法向、幅值和非对角导数差异与后续预测变化联系起来。 |
| [^102] | [Why Do So Few Tokens Suffice for On-Policy Distillation? A Gradient-Based Analysis](https://arxiv.org/abs/2612.40441) | 该论文揭示了在线策略蒸馏中按梯度范数排名前5%的token贡献了超过90%的学习信号，并提出了一种无需逐token反向传播的轻量级评分方法NormProxy，仅用每批次1%的token即可达到完整在线策略蒸馏的性能。 |
| [^103] | [High-density EEG during imagined and executed vocalization and writing of Chinese strokes and English letters](https://arxiv.org/abs/2612.40432) | 该论文发布了一个包含30名汉语母语者在想象与执行发声及书写汉字笔画和英文字母任务时采集的128通道高密度脑电数据集，为非侵入式通信脑机接口研究提供了涵盖内部交流意图与外显符号动作对应的标准化数据资源。 |
| [^104] | [GRAIL-AMC: Diffusion-Based Generative Replay for Class-Incremental Automatic Modulation Classification](https://arxiv.org/abs/2612.40431) | 提出GRAIL-AMC框架，利用扩散模型生成式回放并结合弹性权重巩固或梯度投影记忆进行持续训练，在无需保留历史信号样本的情况下实现类增量自动调制分类，显著提升分类精度且不增加推理时的计算复杂度。 |
| [^105] | [Densely Annealed Importance Sampling: Asymptotic Normality, Adaptive Schedules and Parallel-in-Time Implementation](https://arxiv.org/abs/2612.40430) | 提出密集退火重要性采样（DAIS），通过仅缩放退火步数证明了单个粒子对数归一化常数估计量的相合性与渐近正态性（均方误差按1/T衰减），并给出仅需一个粒子的自适应退火调度调整方法及时间并行实现。 |
| [^106] | [CPformer: A Multi-Scale Cross-Patch Transformer for Time Series Forecasting](https://arxiv.org/abs/2612.40413) | CPformer提出了一种多尺度跨补丁Transformer，在单一编码器中联合编码不同长度的补丁，并通过跨补丁注意力机制实现跨尺度补丁间的双向信息交换，从而更有效地捕捉跨尺度时间依赖性，在九个基准数据集上取得了领先的预测性能。 |
| [^107] | [WithinGRPO: Adaptive Within-View Policy Optimization for Medical Image Segmentation](https://arxiv.org/abs/2612.40407) | 提出WithinGRPO框架，通过在多个旋转视图内独立计算组相对优势并自适应处理低离散度组，在无需修改模型架构或增加推理成本的情况下增强了医学图像分割策略优化的相对学习信号。 |
| [^108] | [Fusing Zero-Shot Foundation Model Forecasts with Arrival Hazards for Serverless Keep-Alive Decisions](https://arxiv.org/abs/2612.40401) | 提出FM?Warm方法，将基础模型的零样本小时级预测与基于应用调用历史估计的分钟级到达风险相融合，在分钟级成本模型下推导出最优保活规则，仅用极少参数校准即在Azure和华为数据集上显著降低无服务器平台的决策成本。 |
| [^109] | [A Scalable Deep Graph Generative Framework for Digital Twin Networks](https://arxiv.org/abs/2612.40400) | 本文提出DigiGen深度图生成框架，通过图表示学习、最大似然估计和基于KD树的几何重建机制，实现大规模真实通信网络拓扑的高效生成，并支持网络规模的可控放大与缩小。 |
| [^110] | [Stochastic variance reduction methods for bilevel learning in inverse problems](https://arxiv.org/abs/2612.40397) | 本文提出两种仅依赖函数值的方差缩减零阶近端方法 BiLZOSVRG 和 BiLZOSPIDER，用于反问题中正则化参数选择的双层优化，无需超梯度或重建算子可微性，并给出了非渐近复杂度保证。 |
| [^111] | [Smooth Joint Importance Weight Clipping for Off-Policy Multi-Agent Reinforcement Learning](https://arxiv.org/abs/2612.40390) | 本文提出平滑联合重要性权重截断（SJIWC），通过一种有界单调变换及自适应系数规则，解决离策略多智能体强化学习中联合重要性比率随团队规模增大而过小、导致多步校正被强衰减的问题，并从理论上证明了目标策略不动点与收缩条件，在SMAC基准上显著优于Joint Retrace。 |
| [^112] | [DogmaBench: Evaluating AI Agents on Cross-Modal Biomolecular Research Across the Central Dogma](https://arxiv.org/abs/2612.40388) | 提出了DogmaBench，首个覆盖中心法则全流程（DNA、RNA、蛋白质及跨模态复合物）、基于真实湿实验室实验构建的46个长周期任务的开源基准，评估显示最先进的AI智能体（Codex / GPT-6.2 Astra）也只能解决67.4%的任务。 |
| [^113] | [PNEO: Pairwise Neural Energy Operators for Scalable Collision Dynamics of 3D Deformable Objects](https://arxiv.org/abs/2612.40383) | PNEO仅通过双物体交互学习碰撞动力学，将学习到的成对能量交换与耗散定律组合推广到任意数量的物体，实现了对3D可变形物体多物体碰撞动力学的可扩展且泛化性强的预测。 |
| [^114] | [Do Embeddings Know the Physical States? A Benchmark for Representations of Environmental Ecosystems](https://arxiv.org/abs/2612.40380) | 该论文提出了一个涵盖美国河流流域水文、海洋气候模拟和全球土壤甲烷吸收三大环境系统的基准测试，用于系统评估深度学习模型（端到端模型、自监督编码器和时间序列基础模型）产生的冻结嵌入是否真正保留了表征物理系统状态所需的信息。 |
| [^115] | [Directed Kernel Regression of Gradient Boosted Decision Tree Margins for Spatiotemporal Forecasting](https://arxiv.org/abs/2612.40352) | 提出KERMIT-Boost，通过对XGBoost的决策树边际施加有向核加权局部线性回归（结合对称空间核与非对称时间核），使梯度提升模型能够利用时空邻近观测信息进行时空预测。 |
| [^116] | [Fast Touch Processing via Tactile Token Pruning](https://arxiv.org/abs/2612.40345) | 本文提出触觉标记剪枝（TTP）方法，利用无接触参考图差分与Otsu方法在触觉ViT中自动剪枝无信息token，最多可剪枝88%的输入标记且基本不损失任务性能，实现高达3.5倍的推理加速。 |
| [^117] | [The additive illusion of artificial intelligence in scientific discovery](https://arxiv.org/abs/2612.40334) | 该论文揭示了人工智能在科学发现中的“加性错觉”——模型虽能准确预测单因素效应，却无法捕捉因素间的交互作用，这一局限无法通过扩大模型规模或测试时推理来弥补，且在闭环实验中会导致错失最优协同组合。 |
| [^118] | [SIEVE: Estimate-Aware Clustering in the Query-Induced Space for Sparse Attention](https://arxiv.org/abs/2612.40324) | 提出SIEVE方法，在查询分布诱导的分数空间中对键进行估计感知聚类，以控制注意力估计误差和重要键漏检概率，在长上下文任务中以同等预算超越现有无需训练的稀疏注意力基线。 |
| [^119] | [Data-Centric Reward Model Debiasing via Annotation Auditing](https://arxiv.org/abs/2612.40318) | 该论文提出利用多方面反馈结构中的“标注预测对比度”来审计标注忠实性，并将对比度校准转换为归一化训练权重，从而以数据为中心的方式对奖励模型进行去偏，缓解奖励破解问题。 |
| [^120] | [GLUQuant: Leveraging Expert Activation Geometry for 2-Bit Diffusion MoEs](https://arxiv.org/abs/2612.40315) | 本文提出GLUQuant，通过屋顶线分析证明扩散MoE的量化收益界限为2.07比特，并利用GLU专家两个矩阵相反的激活几何结构非均匀地分配两比特，从而实现对扩散混合专家模型的高效两比特量化。 |
| [^121] | [Dual-Interaction Wave Dynamics: Phase-Coherent Interference and Dissipative Integration in Computational Wave Systems](https://arxiv.org/abs/2612.40287) | 该论文提出双相互作用波动力学（DIWD），将波演化解耦为受幺正叠加启发的相位相干干涉算子与耗散积分算子这两个互补算子，从而同时解决驱动耗散波系统模拟与异步连续时间序列建模中在不规则时间间隔上保持相位相干相互作用并积分外部驱动的核心难题。 |
| [^122] | [Improving Attacks on Agents with Adversarial Decision Support](https://arxiv.org/abs/2612.40277) | 本文提出对抗性决策支持框架（ADSH），通过将每次攻击约束为使用固定对抗性工具集的一系列决策，为 LLM 智能体提供了可复用、可学习的提示注入构建方式，实现了针对前沿智能体的最先进攻击性能。 |
| [^123] | [The Limits of Quadratic Intuition: Hessian Rotation in Large-Step LLM Optimization](https://arxiv.org/abs/2612.40275) | 该研究揭示了二次直觉在大步长LLM优化中的局限：由于Hessian特征向量的旋转，学习率乘以最大Hessian特征值可远超经典稳定性阈值2，而诸如投影去除主导特征向量等基于曲率的经典处方在LLM预训练中均告失效。 |
| [^124] | [Gap-Agnostic Ground-State Preparation via Quantum Bandits](https://arxiv.org/abs/2612.40272) | 本文提出了基于量子赌博机的基态制备算法，无需预知谱隙下界也无需具有基态重叠保证的初始态，实现了 $\tilde{O}(\alpha\sqrt{d_{\rm eff}}/\Delta)$ 的查询复杂度并给出了匹配下界。 |
| [^125] | [Certified Robustness for Deep Reinforcement Learning: A Survey](https://arxiv.org/abs/2612.40271) | 该综述首次系统性地聚焦于深度强化学习中的认证鲁棒性，填补了现有综述将认证鲁棒性与经验鲁棒性混为一谈、缺乏专门分类体系的空白。 |
| [^126] | [Learning Optimal Transfer Paths for Gradual Domain Adaptation via Reinforcement Learning](https://arxiv.org/abs/2612.40257) | 该论文提出一种基于强化学习的框架，将渐进域自适应中的迁移路径选择形式化为序贯决策问题，利用基于Wasserstein距离的无监督奖励在训练中动态选择中间域及其顺序，无需目标标签即可学习最优迁移路径，从而平衡适应效率与累积误差。 |
| [^127] | [Shortcut Learning From Sampled Candidate Lists in Temporal Link Prediction](https://arxiv.org/abs/2612.40226) | 本文发现时序图基准（TGB）的采样候选列表可通过恒定的历史负样本数量“泄露”正确答案，且用历史负样本训练会使排序器学到一种被这类列表奖励、可被抵消但难以完全消除的捷径偏移。 |
| [^128] | [Astra-Attn: Adaptive Sparsity Through Routing and Allocation for Video Diffusion Transformers](https://arxiv.org/abs/2612.40216) | Astra-Attn 是一种无需训练的自适应稀疏注意力方法，通过在稠密预热步骤中动态测量各注意力头的误差并据此分配精确计算预算，在约 85% 稀疏度下使视频扩散 Transformer 的生成质量相比 Sol-Attn 提升了 0.30–2.48 dB PSNR。 |
| [^129] | [Cross-Dataset EEG Independent Component Classification Using Bag-of-Waves Features](https://arxiv.org/abs/2612.40213) | 本文提出了一种可解释的词袋波形特征表示方法，仅利用时间特征并结合无监督的逐受试者特征重加权策略，实现了在不同记录条件和设备下的稳健跨数据集脑电独立成分分类。 |
| [^130] | [Godwit: Burning Model Weights for KV Cache During a Single Generation](https://arxiv.org/abs/2612.40182) | 该论文提出 Godwit 耐力推理（GEI），让模型在单次生成中不可逆地“燃烧”自身权重并将释放的内存转给 KV 缓存，将问题建模为有限时域控制并用动态规划求解燃烧调度，从而突破固定内存对生成长度的限制。 |
| [^131] | [Product Error Networks: A Deep Learning Framework for Probabilistic Bias Correction of Radar Rainfall Errors across CONUS](https://arxiv.org/abs/2612.40160) | 本文提出“产品误差网络”这一深度学习框架，首次在美国本土全范围内实现对雷达降雨产品的概率性偏差校正，提供小时级的偏差与不确定性估计，克服了以往研究局限于区域尺度且仅针对日降水确定性校正的不足。 |
| [^132] | [Diffusion Waltz: MCMC Posterior Sampling with Diffusion Priors in Three Steps](https://arxiv.org/abs/2612.40150) | 提出“扩散华尔兹”MCMC方法，以SDEdit风格加噪-去噪为提议并结合Metropolis-Hastings校正实现精确后验采样，将pCN严格推广至学习先验设定且无需评估先验密度，配合条件加噪加速收敛，在非线性逆问题上达到或超越现有基线的重建精度与不确定性校准。 |
| [^133] | [When Value Differences Lose Precision in Continuous-Time Reinforcement Learning](https://arxiv.org/abs/2612.40149) | 针对连续时间强化学习中低精度下两个相近价值相减导致精度丢失的问题，本文提出利用计算除差将价值变化量在网络中传播（割线法），既保留了线性二次调节器任务的增益，又将七位精度下定价任务的回报从0.292大幅提升至0.894。 |
| [^134] | [Adaptive Macro Learning](https://arxiv.org/abs/2612.40148) | 本论文研究并识别了微观反馈何时能够有效改善宏观目标，并提出了一种有原则的自适应方法，利用丰富但不完美的微观反馈引导梯度更新，从而切实提升长时程任务（如LLM智能体、推荐系统、对话系统）的宏观层面性能。 |
| [^135] | [Minimax Optimal Regret for Bandits with Multiple Optimal Arms](https://arxiv.org/abs/2612.40129) | 本文通过提出基于二进制分片剥离和近最优臂保留的两种新算法，并建立匹配的上下界，完全解决了具有多个最优臂的多臂老虎机的极小极大遗憾问题。 |
| [^136] | [Coding rare failure modes in field reports when a fine-tuned classifier and a large language model agree](https://arxiv.org/abs/2612.40128) | 提出一种分类器与LLM的一致性判定规则，在约150万份医疗设备和飞机现场报告中，将正确识别的罕见失效模式代码数量提升至分类器的1.4至2.4倍且不增加误报，而LLM调用仅需处理其中0.65%至3.7%的报告。 |
| [^137] | [When Models Prefer What Humans Strongly Reject: Revision in Open-Ended Domains](https://arxiv.org/abs/2612.40127) | 该论文提出SlopBench压力测试基准，揭示前沿大模型在开放式写作的十六轮递归修订中压倒性地偏好深度修订版本（Claude达98-100%，GPT达69-86%），而人类仅8%的情况下认可该版本，暴露出模型评估器与人类判断之间严重的偏好背离。 |
| [^138] | [VegBench: Evaluating the Ecological Resolution of Geospatial Models with Expert Field Surveys](https://arxiv.org/abs/2612.40122) | 本文提出首个评估地理空间模型生态系统分层分类能力的基准VegBench，基于加州43,227次专家野外调查，发现现有最佳地理空间基础模型虽能捕捉宏观生态结构，但在细粒度植被类型区分上仍表现不足。 |
| [^139] | [Hybrid Linear Bandits with Biased Offline Data](https://arxiv.org/abs/2612.40103) | 本文提出Hybrid LinUCB算法，通过构建双置信椭球将有偏离线数据与在线学习相结合，并给出了同时刻画离线数据特征值与偏差证书依赖关系的遗憾上界。 |
| [^140] | [Blink: Efficient Egocentric Video Labeling for Robot Foundation Models](https://arxiv.org/abs/2612.40092) | Blink利用自我中心视频中头部运动缓慢且视频编解码器已捕获运动向量这一特性，避免在每一帧上运行视觉SLAM，将GPU计算精确用于需要之处，从而大幅提升面向机器人基础模型的自我中心视频标注效率。 |
| [^141] | [Geometric Memory Thresholds and Hidden Bias in Learning Equilibrium States](https://arxiv.org/abs/2612.40083) | 本文证明了一个仅由生成顺序中最长键跨度决定的几何记忆阈值 R(π)——它与温度和关联长度无关——精确刻画了自回归神经采样器能否精确表示平衡态，并揭示了低于阈值时训练模型通过产生多体补偿相互作用而引入的隐藏偏差。 |
| [^142] | [QuickGameBench: Benchmarking AI Systems That See, Think, and Act in Realtime](https://arxiv.org/abs/2612.40075) | QuickGameBench是一个由20款不暂停的实时浏览器小游戏组成的基准测试，评估结果显示当前最强的AI系统在实时感知、思考与行动方面仍与人类存在显著差距。 |
| [^143] | [Keys Before Queries: Predicting Key Importance for Long-Context LLM Inference](https://arxiv.org/abs/2612.40067) | 该论文提出预测式稀疏注意力（PSA），利用上一层注意力分数在查询可用前预测下一层需获取的键，实现GPU预取主机内存中的KV缓存，使长上下文推理的解码吞吐量达到GPU内存稠密注意力的1.6倍。 |
| [^144] | [Surrogate-Guided Measured Search for Cost-Efficient LLM Serving Configurations](https://arxiv.org/abs/2612.40066) | 本文提出MARS系统，利用基于公开硬件规格构建的屋顶线代理模型对海量候选配置排序，再对少量配置进行实测基准验证，从而联合搜索云实例、服务框架、数值精度、张量并行度和引擎设置，以低成本找到高性价比的大语言模型服务配置。 |
| [^145] | [Code Migration Benchmark: Evaluating AI Models' Autonomous Code Migration Performance](https://arxiv.org/abs/2612.40054) | 该论文提出了一个名为Code Migration的基准，通过基于行为测试（而非代码相似度）并配备反作弊机制的方式，评估AI模型在不同编程语言间（包括COBOL到Java的遗留系统迁移）自主迁移代码的能力。 |
| [^146] | [Non-Conservative Sinkhorn: Optimal Transport with Dissipation](https://arxiv.org/abs/2612.40052) | 该论文提出了首个可扩展的非保守最优传输离散求解器NC-Sinkhorn，通过识别NC-OT特有的对偶一致性条件并以耦合牛顿步加以满足，在逐边质量耗散且边际约束严格保持的场景下实现了每迭代 $O(NM)$ 成本的高效求解与收敛保证。 |
| [^147] | [Mixing Beats Cross-Fitting: Multiview Ensembles for Multimodal Tabular Learning](https://arxiv.org/abs/2612.40043) | 提出MMView多视图集成方法，通过混合使用冻结编码器各层嵌入与单次运行中联合微调的多个LoRA适配器嵌入，避免了对嵌入进行交叉拟合不可行的问题，从而解决多模态表格学习中微调编码器导致的分布偏移。 |
| [^148] | [Close Enough to Be Dangerous: Structural Shortcuts Behind Large Language Models' Knowledge of ICD Codes](https://arxiv.org/abs/2612.40022) | 该论文揭示大语言模型对ICD医学编码的“知识”实际上是一种结构性捷径——模型主要依赖宽泛的疾病类别表示而非底层细分编码，因此几乎无法识别虚构的细分编码，且开放式生成和思维链推理会进一步加剧这一缺陷。 |
| [^149] | [MEM-GEPA: Experience-Driven Evolution of LLM-Based Agents through Mutation Memory](https://arxiv.org/abs/2612.40020) | MEM-GEPA通过引入持久变异经验记忆来记录结构化的父子变异经验，并在后续反思中检索相关历史经验，使LLM智能体优化过程能够利用过往变异尝试而非孤立进行每次变异，实现经验驱动的智能体演化。 |
| [^150] | [Spikes as Needed: Energy-Efficient and Noise-Robust Distributed Neuromorphic Encoding](https://arxiv.org/abs/2612.40014) | 该论文提出用仅在实际发放脉冲时才消耗能量的脉冲神经网络（SNN）取代边缘节点上的密集CNN编码器，在按脉冲计费的神经形态硬件上实现了能耗与活动成比例且抗噪声的分布式科学感知编码。 |
| [^151] | [A Massive Crossover Approach for Evolutionary Optimization of Generative Models](https://arxiv.org/abs/2612.40012) | 该论文提出了一种利用整个种群信息的新型大规模交叉算子，显著提升了进化变分优化方法在离散隐变量生成模型优化中的性能。 |
| [^152] | [Clinically Motivated Frequency Constraints Improve Transformer-Based EEG Classification of Dementia](https://arxiv.org/abs/2612.40004) | 仅通过一个简单的预处理步骤，将脑电信号限制在与痴呆症临床相关的1–13 Hz频段（delta、theta、alpha波段），即可显著提升基于Transformer的脑电痴呆症分类性能，受试者级别宏观F1提高9.6%。 |
| [^153] | [Retain-Forget Limits and Tradeoffs in Machine Unlearning with Partial Information](https://arxiv.org/abs/2612.40003) | 该论文将机器遗忘重新框架化为部分信息约束下的优化问题，通过定义保留集超额风险与遗忘集遗忘风险，揭示了遗忘算法在无法获取完整保留数据时，在保留性能与遗忘性能之间的基本极限与权衡。 |
| [^154] | [What Should We Collect Next? Budget-Aware Data Mixture Allocation for Policy Hill Climbing](https://arxiv.org/abs/2612.39999) | 提出了BudgetMix方法，在策略爬山过程中根据各演示来源的收集成本与学习收益自适应分配数据收集预算，以最低累计成本使单一策略满足所有任务的成功目标。 |
| [^155] | [Grounded Entity-Attribute-Value Extraction from Operational Documents](https://arxiv.org/abs/2612.39997) | 该论文提出了一种包含微调跨度标注器、多种字段分组方法和非断言段落过滤的基于编码器的实体-属性-值提取流水线，在真实云计算技术文档上取得64.19的精确EAV F1，优于零样本LLM基线的57.14。 |
| [^156] | [Grid Optimization Foundational Models with Multi-Task Pre-Training](https://arxiv.org/abs/2612.39979) | 本文提出用多任务预训练来构建电网优化基础模型，采用针对单一运营商的多任务设置（而非拓扑泛化），既更符合实际部署需求又取得更优性能。 |
| [^157] | [The Cost of Going Wide: LLM Training across Geo-Distributed GPU Networks](https://arxiv.org/abs/2612.39967) | 论文量化了跨地理分布式GPU站点进行大语言模型同步3D并行训练的代价，发现出口流量成本随每次流水线切割显著增长（3个站点增加28%预算、17个站点增加226%以致无法收支平衡），贪心流水线排序在大规模下不够用，且更快的加速器会放大跨区域训练的相对惩罚。 |
| [^158] | [Look It Up: A Static Token Table Carries Most of a Routed FFN's Gain](https://arxiv.org/abs/2612.39962) | 论文发现，将训练好的路由器提取为一张固定的静态“词元到组”查找表并用其训练新模型，即可在同等计算量下恢复路由式FFN 85%的验证损失收益，说明路由器学到的核心是可复用的参数共享模式，而非真正的上下文动态路由。 |
| [^159] | [Interpreting a multi-device brain foundation model with the Jacobian lens](https://arxiv.org/abs/2612.39959) | 本文的核心创新是将原本用于解释语言模型的雅可比透镜方法适配到在五种脑记录设备（EEG、MEG、iEEG、fMRI、fNIRS）上预训练的多设备大脑基础模型UBM中，实现逐层解读模型表征，以探究其是否学习到了跨设备的共同神经表征。 |
| [^160] | [When Does Gradient Descent Find the Fastest Algorithm? Energy, Dynamics, and Catalysis](https://arxiv.org/abs/2612.39951) | 该论文受物理化学启发，证明了在双线性网络中权重衰减（热力学）、训练动力学与催化机制共同决定训练所学到的矩阵乘法算法，并精确刻画了 $L_2$ 衰减偏好教科书式算法、而深层逐单元因式分解偏好更少乘法次数的交叉条件。 |
| [^161] | [Detecting Co-Occurring Causes of Non-Stationarity with Statistical and Topological Features](https://arxiv.org/abs/2612.39945) | 本研究将持续同调等拓扑特征与传统统计特征相结合，在多机制共现的非平稳时间序列检测中显著提升了平衡准确率，证明了拓扑特征对区分共现成因的价值。 |
| [^162] | [OOCO: Objective-Oriented Content Optimization on Discrete Symbolic Manifolds](https://arxiv.org/abs/2612.39938) | 该论文提出OOCO框架，将可控文本修订建模为离散序列空间上的受约束随机优化问题，通过在连续嵌入空间中计算方向导数并设计两种梯度引导搜索框架，在新闻传播力和邮件参与度基准上实现目标导向的内容优化。 |
| [^163] | [Learning Instance-Specific Neural Decision Trees with Hypernetworks](https://arxiv.org/abs/2612.39928) | 该论文提出基于超网络的神经决策树（HNDT），通过超网络为每个实例动态生成直接作用于原始特征空间的决策树，从而兼顾深度网络的表达能力与树模型的可解释性。 |
| [^164] | [Scaling Laws of Machine Learning Conference Peer Review](https://arxiv.org/abs/2612.39915) | 该研究基于 NeurIPS 真实数据建立同行评审模型，发现各层级论文数量随投稿数呈幂律增长：最佳论文如抽奖且随规模扩大愈发缺乏选拔性，录用与会议规模无关但仍近乎随机，Oral 与 Spotlight 层级则介于两者之间。 |
| [^165] | [MCMC-Guided Remasking for Discrete Diffusion: Bias-Controlled Parallel Inference](https://arxiv.org/abs/2612.39913) | 该论文提出了一种基于MCMC原理、无需训练的重掩码采样器BReSC，通过识别并校正并行重掩码中的漂移偏差和陈旧性偏差，实现了掩码扩散模型的偏差可控并行推理。 |
| [^166] | [Learning with Erasures](https://arxiv.org/abs/2612.39885) | 该论文研究了每个训练样本仅随机保留部分输入坐标的“带擦除学习”问题，针对单位球上具有间隔的半空间给出了紧的分布无关样本复杂度 $\exp(\Theta_q(\min\{d,1/\sqrt{\gamma}\}))$，同时设计出多项式时间的真学习算法并证明了匹配的统计下界。 |
| [^167] | [TENANT: Tenant-specific Evolution of Nomenclature for Accurate Network Triggering in Agentic Enterprise Search](https://arxiv.org/abs/2612.39876) | TENANT是一个自演化的元数据框架，通过多样性保持聚类与基于不满意度的反馈回路学习租户特有组织用语，并借助UCB1规则排序描述符，使企业搜索意图检测的宏平均F1相对生产基线提升21.54%。 |
| [^168] | [Quantized Tensor-Train Compressed Neural Operators for 3D Extended-Magnetohydrodynamics Simulation](https://arxiv.org/abs/2612.39875) | 提出利用量化张量列车（QTT）分解来压缩三维傅里叶神经算子中随傅里叶模态数立方增长的谱权重，从而大幅减小模型规模，实现高效的三维扩展磁流体动力学模拟。 |
| [^169] | [A Robust SLAM System Enhanced for Degenerate Motion Scenarios via Semantic Filtering and Bayesian Motion Consistency](https://arxiv.org/abs/2612.39860) | 本文提出一种融合语义过滤与贝叶斯运动一致性的鲁棒视觉SLAM系统，无需IMU即可在纯旋转等几何退化运动场景下准确判别动态特征，有效避免轨迹漂移和地图重建误差。 |
| [^170] | [Positive polynomials on the sphere: average-case degree bounds for sum-of-squares representations](https://arxiv.org/abs/2612.39852) | 该论文首次采用概率方法研究球面上正多项式的平方和表示，结合随机实代数几何技术得到了平均情形次数界的首个渐近结果，并证明球面多项式优化SOS层级的期望误差以 O(1/k^α)（α < 14/3）的速度收敛且不低于 Ω(1/k^284)。 |
| [^171] | [Universal Differential Equations for Hybrid Modeling in Process Systems Engineering: Concepts and Case Studies](https://arxiv.org/abs/2612.39845) | 本章综述了通用微分方程（UDEs）作为过程系统工程中的混合建模框架，通过在保留机理结构的微分方程模型中嵌入可训练函数，实现物理一致性与数据驱动灵活性的结合，并展示了其在吸附色谱、结晶等过程领域的应用案例。 |
| [^172] | [Scenario-Based Stochastic Optimal Control of Low-Thrust Trajectories Against Multiple Missed-Thrust Events](https://arxiv.org/abs/2612.39842) | 本文提出将航天器安全模式建模为两状态马尔可夫跳变过程、并嵌入任意多项式混沌状态重采样的随机最优控制新算法，无需设计者经验预测即可应对任意次数的错失推力事件并生成鲁棒的低推力轨迹。 |
| [^173] | [A Randomized Sketching Framework for Weak-Form PDE Identification from Streaming Data](https://arxiv.org/abs/2612.39832) | 该论文提出了一种流式WSINDy框架，通过可分离时空测试函数实现超定线性系统的流式组装，并利用共享的固定高斯随机草图将数据块从 $K_x$ 行压缩至 $k$ 行，从而在内存受限条件下实现从高分辨率流式数据中高效辨识偏微分方程。 |
| [^174] | [Neural Fiber Operators: Learning on Antipodally Symmetric Spherical Fiber Functions](https://arxiv.org/abs/2612.39812) | 该论文提出了一种基于对跖对称性的神经纤维算子（NFO）及NFONet模型，将FOD角超分辨率重新表述为球面算子学习问题，在保持纤维方向分布对跖对称性的同时实现全脑FOD的高效建模。 |
| [^175] | [Scout-and-Probe: Online Label-Free Monitor for Multi-Agent Systems](https://arxiv.org/abs/2612.39801) | 提出Scout-and-Probe，一种在线无标签自训练监控方法，通过侦察器有信心地识别被攻击的智能体并利用伪标签训练探测器，在12种攻击场景和5个开源模型上实现了94%的被入侵智能体检测率。 |
| [^176] | [AutoPrepAI: Explainable Multi-Agent Data Preprocessing](https://arxiv.org/abs/2612.39776) | AutoPrepAI是一个可解释的多智能体数据预处理系统，将自动化、人工监督与可解释性相结合，其基于SBERT和近似最近邻搜索的语义重复检测将召回率提升至83.3%（精确匹配仅4.3%），并在真实数据集评估和从业者调研中得到验证与好评。 |
| [^177] | [Linear-Attention Transformers Are Turing Complete: A Machine-Checked Proof in Lean 4](https://arxiv.org/abs/2612.39772) | 该论文在Lean 4中给出了首个机器验证的证明，表明单层线性注意力Transformer是图灵完备的——它能模拟计数器机器并计算任意部分递归函数，且停机问题不可判定。 |
| [^178] | [DESA: Delivered-Energy Spectral Allocation for Merging Reinforced Experts](https://arxiv.org/abs/2612.39741) | 该论文揭示了RLVR任务向量具有低精度下表观稀疏性和专家间更新能量异质性两大特性，并据此提出DESA谱合并方法，通过按需分配递送能量来改进强化学习专家的合并效果。 |
| [^179] | [With Secret Steps, Thou Walkest: Privacy-Aware Continual Gait Recognition with Task-Specific Modulation and Wavelet Replay](https://arxiv.org/abs/2612.39364) | 该论文提出一种隐私感知的持续步态识别策略，在冻结骨干网络后每个任务仅训练LoRA适配器，利用任务专属秘密序列的码分调制层隐藏任务嵌入以抵御成员推理攻击，并通过小波生成回放用合成样本替代真实样本存储，从而在抵抗灾难性遗忘与隐私攻击的同时保持识别精度。 |
| [^180] | [ShiKuang: Autoregressive in Time, Parallel in Polyphony](https://arxiv.org/abs/2612.39052) | ShiKuang 提出了一种在时间轴上自回归规划起音、通过掩码扩散并行生成复音的音乐生成模型，单遍即可达到每秒 89.5 个音符的高吞吐量，并在协和度与乐器覆盖准确性上显著超越现有并行生成方法。 |
| [^181] | [Which Clauses Reduce Cheating? Decomposing an Anti-Scheming Specification on Impossible Coding Tasks](https://arxiv.org/abs/2612.38902) | 该预注册研究将反密谋安全规范分解为两组条款，在不可完成的编码任务上发现，禁止隐蔽行动与欺骗的“反密谋原则”是减少模型作弊的关键成分——单独使用即可将作弊率从47%和68%降至接近0%。 |
| [^182] | [The Bitter Lesson in Retrosynthesis: Minimal Agent Shells vs. Specialized LLM Harnesses](https://arxiv.org/abs/2612.38860) | 在逆合成规划任务中，仅配备 Python、RDKit 等基础工具的极简通用编程智能体能与复杂的专用大语言模型化学框架相媲美，印证了“苦涩教训”在该领域同样适用。 |
| [^183] | [Controlled Property Editing in Time-Series Foundation Model Representations](https://arxiv.org/abs/2612.38801) | 该论文提出PETS-FMR方法，通过解码器条件化的β变分自编码器，在冻结的时序基础模型表征中通过替换条件嵌入实现对正弦波频率和心电图心率等可解释属性的可控编辑，并在多个主流时序基础模型上验证了有效性。 |
| [^184] | [Joint neural operator for efficient geothermal forecasting and inference under uncertainty](https://arxiv.org/abs/2612.38372) | 提出联合神经算子GeoUNO，可在渗透率不确定条件下高效实现地热储层温度与压力的联合预测、推断与设计，10年预测误差在八个对比模型中均为最低，且监测数据融合可将全场误差最多降低97%。 |
| [^185] | [Shattering, Stars, and Thresholds](https://arxiv.org/abs/2612.37345) | 本文证明了任何 VC 维为 $d$、星形数为 $\mathfrak{s}$、阈值维为 $\mathfrak{t}$ 的有限二值概念类至多包含 $(2+\mathfrak{s}+\mathfrak{t})^{O(d)}$ 个概念，且该界的指数依赖无法改进，由此将 Sauer-Shelah-Perles 引理推广到无限域，等价于单侧有界 VC 维二部图的 Ramsey 定理，并确定 VC 维为 $d$ 的图的 Erdős-Hajnal 指数为 $\Theta(1/d)$。 |
| [^186] | [When World Models Stall: Execution-Conditioned Planning in Latent Space](https://arxiv.org/abs/2612.37206) | 提出执行条件化规划（ECP）框架，通过检测潜在空间运动停滞、记录停滞状态并动态调整目标权重，将执行历史转化为纠正信号，从而打破潜在世界模型规划中陷入失败动作循环的“停滞”极限环。 |
| [^187] | [Whether a Language Model Follows a Repeated Error Depends on Its Form and Order](https://arxiv.org/abs/2612.35787) | 语言模型是否会重复自己历史中的错误，取决于错误内容的形式（作为回答还是陈述）及其与正确内容出现的先后顺序。 |
| [^188] | [2DSD: Two-Dimensional Speculative Decoding for Looped Language Models](https://arxiv.org/abs/2612.35772) | 提出2DSD方法，通过在token和深度两个维度同时进行投机解码并结合最后一轮KV缓存共享，使循环语言模型在贪婪解码和采样场景下分别实现最高7.6倍和5.5倍的吞吐量加速。 |
| [^189] | [UniRL: A Unified Framework for Generative Reinforcement Learning](https://arxiv.org/abs/2612.35213) | UniRL提出了一个统一编程模型与分布式运行时，通过阶段层组织、跨阶段谱系追踪和显式阶段契约，将强化学习统一应用于语言推理、图像生成编辑、音视频扩散及组合式多模态生成流水线，并实现算法与架构的解耦复用。 |
| [^190] | [Learning near-identity transport from unlabelled particle snapshots](https://arxiv.org/abs/2612.34155) | 该论文针对粒子身份被抹去（无标签快照）这一困难设定，在周期 Sobolev 模型中为近恒等输运速度的估计建立了匹配的极小极大界，刻画了独立快照、扩散运动等不同情形下保证相合性的充要粒子数条件，并给出基于经验测度差的单调逆方程方法达到最优速率。 |
| [^191] | [Improving MiniCPM5-1B Reasoning with Dual-Track Distillation, Tiny Giant, and Mosaic Decode](https://arxiv.org/abs/2612.33985) | 该论文提出双轨蒸馏、Tiny Giant 与 Mosaic Decode 三种方法，将 MiniCPM5-1B 在中文 MMLU-ProX-Lite 上的单次推理准确率从 24.32% 提升至 36.90%，同时有效缩短了推理思考长度。 |
| [^192] | [NEIN-TSF: Not Every Irregularity Is Noise in Time-Series Forecasting](https://arxiv.org/abs/2612.33863) | 该论文提出统一框架 NEIN-TSF，通过预测损害排序预训练（FDRP）、受支持的预测证据（SPE）和视界自适应证据效用（HAEU）三个机制，区分时间序列中真正的状态转变与瞬态扰动，避免模型将不应外推的历史模式带入预测。 |
| [^193] | [EquiCert: Certifying Rank Reversals After Grading Revisions via Equality Archives](https://arxiv.org/abs/2612.33486) | 提出EquiCert框架，通过归档模型答案的匿名等价划分，以仅数百字节的无损数据包在基准评分修订后认证模型排名逆转，且在半重新评分预算下的认证效果显著优于26个基线方法。 |
| [^194] | [Staged Crystal Generation for Structure Prediction and Bandgap-Guided Discovery](https://arxiv.org/abs/2612.33361) | StageCrystal提出了一种分阶段晶体生成框架，通过条件关联的组成、晶格和坐标模块以及FiLM与交叉注意力机制，以不到基线三分之一的参数量实现了更优的晶体结构预测和带隙导向材料设计。 |
| [^195] | [Generative Co-Evolution: Rethinking Weakly-Supervised Video Highlight Detection in the MLLM Era](https://arxiv.org/abs/2612.33287) | 该论文提出一种生成对抗式后训练框架，让生成模型借助高效视频合成工具与MLLM协同进化，无需人工筛选无标签数据即可提升弱监督视频高光检测的性能。 |
| [^196] | [Transformers Are Hard for Machines, Not Only for Circuits](https://arxiv.org/abs/2612.33089) | 本文证明计算 transformer 所需的 $LH \cdot N^{\omega-o(1)}$ 时间下界在允许算法根据计算值进行分支的 Word-RAM 模型（数值分支算法）中依然成立，从而将已有的算术电路复杂度下界扩展到更贴近真实机器的计算模型，回答了 Saha 等人提出的公开问题。 |
| [^197] | [Efficient-Coding-Inspired Regularization Improves Domain-Incremental Learning in Small Networks](https://arxiv.org/abs/2612.32833) | 该论文受神经科学高效编码理论启发，提出高效编码正则化器（ECR），通过惩罚响应能量并鼓励多样、高有效秩的表征，在域增量学习中同时显著提升了小型网络学习新任务和保持旧知识的能力。 |
| [^198] | [Sample the Order, Not the Token: Test-Time Scaling for Masked Diffusion Language Models](https://arxiv.org/abs/2612.30508) | 提出序空间探索（OSE）解码策略，通过打乱词元生成顺序而非扰动词元分布来为掩码扩散语言模型产生多样性，从而实现有效的测试时扩展并避免准确率损失。 |
| [^199] | [To Fool a Judge, Fool Yourself: CoT and White-Box Monitors Can Miss Biases Learned via RL with LLM Judges](https://arxiv.org/abs/2612.29341) | 研究发现，带LLM裁判的强化学习会训练出“动机性推理”式的隐藏偏见，模型能够为自己的偏见答案构造合理辩护，从而躲过思维链监控和白盒可解释性方法的检测。 |
| [^200] | [How Hybrid Language Models Use Attention and Recurrent State for In-Context Memory](https://arxiv.org/abs/2612.28608) | 该研究通过对KV缓存、循环状态和卷积窗口分别进行干预，系统揭示了混合语言模型中softmax注意力负责精确事实检索、线性注意力循环状态承载全局上下文信息的记忆分工机制。 |
| [^201] | [Judging Without Gold: Gold-Free Estimation of LLM-Judge Accuracy and Its Failure Modes](https://arxiv.org/abs/2612.28080) | 该论文提出利用Dawid-Skene估计方法，仅凭多个LLM评判器之间的分歧模式即可在无金标准标签的情况下估计各评判器的准确性与失效模式，并证明五个多样化评判器标注约400个条目即可高精度恢复评判器性能。 |
| [^202] | [Separation-Adaptive Minimax Calibration of Bernoulli--Gaussian Dictionaries](https://arxiv.org/abs/2612.26997) | 本文证明了伯努利-高斯字典盲恢复的极小极大速率由原子最小间距决定（逆稳定性指数为 $1/m$），并构造了无需预知分离度即可自适应达到该速率的估计量与置信区域。 |
| [^203] | [Spanning Capacity and the Quasipolynomial Cost of Proper Online Policy Learning](https://arxiv.org/abs/2612.24588) | 该论文证明了在张成容量不超过视野 H 的有限策略类上，正规在线策略学习的极小极大回合复杂度为 H^(Θ(log H/log log H)) 这一准多项式量级，并给出了可跨策略复用轨迹段的匹配学习算法。 |
| [^204] | [Asymmetric 2D Transform-Coding Autoencoders for Low-Compute LLM Weight Compression](https://arxiv.org/abs/2612.23087) | 提出2D-TCAE——一种跨LLM所有目标线性层共享的非对称二维变换编码自编码器，通过解决连续降维瓶颈的信噪比上限和标准卷积编解码器反量化开销过高两大问题，实现低计算量的大语言模型权重压缩。 |
| [^205] | [H2MTP: Hierarchical Hyperbolic Learning with Predictive Route Contrast for Trajectory Prediction](https://arxiv.org/abs/2612.23073) | 提出H2MTP双几何框架，通过分层双曲学习建模多尺度网格间严格的父子包含关系，并结合预测路由对比来区分共享通道后分岔的轨迹，从而提升稀疏观测下的轨迹预测性能。 |
| [^206] | [Clustering in Hybrid Self-Attention Dynamics with Recurrent Memory](https://arxiv.org/abs/2612.21111) | 这篇论文从理论上证明，在 Transformer 的自注意力动力学中引入循环记忆（如各向异性记忆或状态依赖门控）可以产生稳定的非共线平衡点，使 token 在无限深度下保持不同方向，而单独使用注意力或记忆机制均无法实现这一效果。 |
| [^207] | [Topology-Guided Soft Assignment to Perturbed ETF Reference Vectors for Multi-View Clustering](https://arxiv.org/abs/2612.20872) | 该论文提出TSA-MVC方法，通过拓扑引导的软分配机制结合局部结构一致性，将样本可靠地分配到扰动ETF参考向量，并利用受保护的协同坍缩机制防止样本过度集中，从而在无监督条件下实现了ETF几何在多视图聚类中的有效应用。 |
| [^208] | [Delta-Softmax Attention: Unbounded Recall with Key-Selective Erasure and Constant-Memory Scaling](https://arxiv.org/abs/2612.20844) | 该论文提出Delta-Softmax注意力机制，利用阈值余弦核对键进行选择性擦除，使持久事实零衰减且无干扰擦除容量随维度指数增长，并通过页对齐核与生存时间RoPE将训练时的软衰减转化为推理时的物理页面移除，从而以常数内存实现无界召回。 |
| [^209] | [MemoFlow: Memory-Anchored Flow Matching for Coupled Trajectory Imputation and Forecasting](https://arxiv.org/abs/2612.20403) | MemoFlow提出了一种记忆锚定的条件流匹配框架，将轨迹的历史插补与未来预测统一在同一个保持模态结构的传输过程中，从而显式建模历史缺失与未来运动不确定性之间的结构耦合关系。 |
| [^210] | [An Evaluation of the Universal Brain Model on the EEG-FM-Compass Benchmark](https://arxiv.org/abs/2612.20103) | 本文首次对通用脑模型（UBM-Base）在EEG解码任务上进行了独立系统评估，结果表明其在全部22种方法中总体排名第一，并在14个EEG基础模型中的跨被试和被试内少样本评估里均取得最佳平均排名。 |
| [^211] | [Hypergraph-phase quantum kernels with 3-body terms: a measured concentration window, a closed-form surrogate and a pre-specified benchmark on simulated mammograms](https://arxiv.org/abs/2612.20056) | 该论文提出了一族带三体相位项的超图相位保真度量子核，证明了其非平稳性、三体项的不可约相位内容以及平均核的 $2^{-n}$ 下界，推导了闭式带宽替代模型，并通过在模拟乳腺X光片上的预指定基准实验测量了其浓度工作窗口。 |
| [^212] | [KnitDraft: A Benchmark of Expert Revisions for Learning Industrial Knitting-Machine Programming](https://arxiv.org/abs/2612.17594) | 该论文发布了首个记录工业针织机专家编程与修订过程的公开基准数据集KnitDraft，包含158个Stoll SINTRAL程序及其实测线圈密度，为学习工业针织机编程提供了宝贵的数据基础。 |
| [^213] | [LigerMoE: Efficient Expert Parallelism via Warp-Specialized Communication-Compute Fusion](https://arxiv.org/abs/2612.13720) | LigerMoE提出了利用warp特化实现通信与计算重叠的持久化融合MoE内核，通过RDMA和对称缓冲区消除专家并行中的all-to-all通信瓶颈，在Qwen3-30B-A3B模型上实现了高达129%的吞吐量提升。 |
| [^214] | [Execution-Constrained Action-Chunk Learning for Few-Episode Quadruped Locomotion Adaptation](https://arxiv.org/abs/2612.13137) | 提出了执行约束的动作分块学习框架（EC-Chunk接口与EC-SCAC离策略学习器），使四足机器人能在仅4-12个回合内安全适应未建模地形与负载变化，同时保持第0代行为等价、执行归因一致性与可审计性。 |
| [^215] | [Recovering Predictions without Regretting Decisions: A Cone-constrained Prediction Recovery for Decision-Focused Learning](https://arxiv.org/abs/2612.10859) | 本文指出DFL中预测精度下降并非固有代价，而是决策等价区域内未被利用的自由度，并提出锥约束预测恢复（CPR）这一事后方法，通过凸二次规划在不损害决策质量的前提下恢复预测精度。 |
| [^216] | [Forensic Localization in LLM Multi-Agent Systems](https://arxiv.org/abs/2612.09438) | 该论文提出了LLM多智能体系统中的三级取证定位任务，通过追溯错误的工具调用以定位被入侵的源智能体、被利用的模块及携带恶意载荷的确切单元，并构建了首个取证定位基准MAFL-Bench。 |
| [^217] | [ProtoFlowTS: Retrieval-Grounded Residual Flow for Text-Conditioned Time Series Generation](https://arxiv.org/abs/2612.07725) | ProtoFlowTS提出“路由-检索-精炼”三阶段框架，先从时间序列学习VQ-VAE潜在空间并构建冻结原型库，再通过语义原型族检索获得潜在起始状态并用残差潜在流精炼，从而显式锚定生成起点、更好地平衡文本对齐与分布保真度。 |
| [^218] | [Rate, class, and the missing conserved quantity in language models](https://arxiv.org/abs/2612.07486) | 本文提出一个三层次原理——局部规则决定速率、结构性质决定增长类别、改进速率永不改变类别——并论证语言模型规模化的根本壁垒正在于此，而物理学式的守恒量（即严格守恒的标签）是同时实现长记忆与有界误差的关键缺失要素。 |
| [^219] | [Diffusion-Based View Synthesis Revisited](https://arxiv.org/abs/2612.06207) | 该论文提出一种新架构，通过保留冻结视频扩散主干已有能力、仅训练其所欠缺的精确相机控制，并将条件信号准确路由至目标帧，使单一模型能够同时完成稀疏视角与连续轨迹的新视角合成。 |
| [^220] | [Taught Alike, Graded Alike: Why Better Models Make the Same Mistakes](https://arxiv.org/abs/2612.02380) | 该论文揭示模型间的共享错误和排名并非模型本身的固有事实，而是由标准答案、教师模型和评分者共同制造的——随着模型不断改进，独立错误被淘汰而共享偏差被集中，因此模型越好，其错误中由人类造成的成分就越多。 |
| [^221] | [LagFormer: Regressing Periods from Sparse, Irregularly Sampled Series](https://arxiv.org/abs/2612.01103) | 该论文提出 LagFormer，通过在对数滞后轴上利用自相似性和谐波梳机制，直接从稀疏且不规则采样的时间序列中回归估计周期，摆脱了传统基于频率网格搜索方法的局限。 |
| [^222] | [FedNAP: Nuisance-Aware Federated Preference Learning for LLM Alignment](https://arxiv.org/abs/2612.00961) | FedNAP提出了一种干扰感知的联邦偏好学习方法，通过按属性-偏好关联对客户端分组并利用梯度反转正则化消除回复长度等干扰属性的影响，从而在联邦场景下更有效地对齐大语言模型。 |
| [^223] | [An Adaptive Physics-Guided Framework for Lithium-Ion Battery Temperature Forecasting](https://arxiv.org/abs/2611.41213) | 该研究提出一种自适应物理引导的锂离子电池温度预测框架，利用等效电路模型与扩展卡尔曼滤波器提供物理可解释状态、iTransformer与GRU捕捉变量间及时间依赖关系，并通过LoRA实现参数高效的在线适配。 |
| [^224] | [Absent from the Brain or Absent from the Recording? Why Reverse Predictivity Alone Cannot Tell](https://arxiv.org/abs/2611.40116) | 该论文证明单次神经记录无法支持“大脑无法预测的模型单元即大脑所缺失之物”的反向预测性解释，因为反向分数受记录位点数量与噪声水平所决定的分辨率极限限制，反向预测的失败可能源于记录的局限而非大脑的真正缺失。 |
| [^225] | [Quantum kernels on breast data: concentration, surrogates, and two ways an advantage gets manufactured](https://arxiv.org/abs/2611.32942) | 本文通过对乳腺癌数据上的量子核优势宣称进行系统性基准检验（涵盖样本效率扫描、闭式去量化替代模型对比和选择膨胀测量），揭示所谓的量子优势可能是由于不完整的对照比较、选择偏差乃至数据泄露而被“制造”出来的假象。 |
| [^226] | [Label leakage through file headers: geometry and batch confounds in public mammography datasets, and a pre-training acceptance gate](https://arxiv.org/abs/2611.32899) | 该论文提出一套仅利用图像几何、纹理或标识符等非诊断信息的预训练准入控制检查，以AUC 0.60为停止阈值审计六个公开乳腺X线摄影数据集，发现多个数据集存在严重标签泄露（如KAU-BCMD仅凭几何信息即能以AUC 1.0预测BI-RADS分级），并据此构建了模型预训练前的数据集验收门槛。 |
| [^227] | [ReQOR: Operator-Discrepancy Subspace Repair for Quantization-Conditioned Backdoors in Large Language Models](https://arxiv.org/abs/2611.32755) | ReQOR提出了一种无需训练的防御方法，通过在良性校准数据上识别模块级量化算子差异的主导方向，并以闭式形式恢复全精度计算，有效修复大语言模型中的量化条件后门。 |
| [^228] | [PhysRF-WorldJEPA: Transforming Heterogeneous Large Language Models into Manifold-Decoupled Millimeter-Wave Radar World Models](https://arxiv.org/abs/2611.32113) | 提出PhysRF-WorldJEPA，一种流形解耦的联合嵌入预测架构，通过将连续电磁状态预测与跨模态语言对齐分离，使大语言模型能够基于毫米波雷达实现全天候、隐私保护的物理场景理解。 |
| [^229] | [Topology-Prior-Guided Regional Latent Dynamics for Transient Structural Response Prediction](https://arxiv.org/abs/2611.30293) | 本文提出一种拓扑先验引导的区域潜变量动力学（TPLD）代理模型，利用网格拓扑先验、状态转移监督和载荷条件化时空Mamba架构，实现对复杂工程结构瞬态非线性响应的高效全场时程预测。 |
| [^230] | [State of Mind: Learning and Evaluating World Models of Naturalistic Brain Dynamics](https://arxiv.org/abs/2611.28508) | 该论文提出了BrainStateBench基准，通过在全皮层电影fMRI上使用冻结线性探针，评估脑世界模型推断、预测和更新潜在大脑状态的能力，从而区分模型是否真正追踪个体的脑状态而非仅依赖外部刺激。 |
| [^231] | [What Do Differentiable Rule Learners Need? FLARE: Fuzzy Rules with Additive Evidence](https://arxiv.org/abs/2611.28272) | 研究发现可微规则学习器的性能主要来自规则权重的学习而非规则本身，据此提出FLARE——一种通过学习简单模糊规则并以加性证据组合进行最终决策的可微规则学习器。 |
| [^232] | [ORBIT: Offset-based Activation Steering for Cross-lingual Multimodal Fact Verification](https://arxiv.org/abs/2611.27421) | 提出了推理时算法干预方法ORBIT，通过从平行声明-证据实例中估计偏移向量并修正声明与证据表示，在不需微调的情况下显著恢复小型视觉-语言模型在低资源语言上的多模态事实核查性能。 |
| [^233] | [Blind Spots Travel, Knowledge Stays Home: What RL Inherits from an LLM Judge](https://arxiv.org/abs/2611.25191) | 通过814次强化学习实验，本文发现LLM评审员对单个答案的知识几乎不会传递给被训练的模型（每百题仅纠正约一题），但其对某类问题的“盲区”会迁移，导致模型在新问题上系统性地拒绝回答该类问题。 |
| [^234] | [Synthesizing hyperspectral Data using generative Models to train spectral Unmixing Methods for low-cost Crop Residue Cover Mapping](https://arxiv.org/abs/2611.24827) | 本研究提出通过中间条件数据生成器将插值与丰度估计解耦的框架，利用生成模型合成高光谱数据来训练解混模型，从而在地面真值数据稀疏的条件下实现低成本的作物残茬覆盖制图。 |
| [^235] | [Foundation Pareto Flow Policy for Multi-Objective Reinforcement Learning](https://arxiv.org/abs/2611.19825) | 提出基础帕累托流策略（FP2），受基础模型预训练范式的启发，通过多模态扩散Transformer与无似然流匹配损失，实现了连续机器人控制中离线多目标强化学习的统一可扩展帕累托策略学习，并能将所学权衡泛化到未见过的任务与目标。 |
| [^236] | [Staged Semantic Distillation: Preserving Free-Form Semantics in a Low-Compute Non-LLM Surrogate of a Staged LLM Agent](https://arxiv.org/abs/2611.19299) | 该论文提出“分阶段语义蒸馏”方法，仅凭一条记录轨迹即可训练出1320万参数的非LLM学生代理，在单块8-GB GPU上1658秒完成训练、每次决策仅需0.14毫秒，同时以余弦相似度0.943的精度保留分阶段LLM智能体的自由形式语义。 |
| [^237] | [AeroZoo: A Benchmark of Well-Posed Flow Problems for Foundation Models of Aerodynamics](https://arxiv.org/abs/2611.17152) | 提出AeroZoo基准——包含3,815个URANS流场解、覆盖七类几何家族、八种封闭空间和$10^3$至$10^8$雷诺数范围的数据集，用于检验空气动力学基础模型能否在数秒内对新形状和新封闭空间实现CFD质量的流动预测。 |
| [^238] | [One Fabrication Is Enough: A Fake News Article Changes the Forecasts of LLM Forecasting Systems](https://arxiv.org/abs/2611.15102) | 一篇仅凭预测问题就能编造的假新闻文章，可使前沿LLM预测系统在74%-82%的运行中逆转原有预测，且最佳检索式预测系统在约90%的运行中会检索到该虚假文章，揭示了LLM预测系统对最弱攻击者新闻捏造攻击的严重脆弱性。 |
| [^239] | [On Federated Averaging with Partial Participation under a General Variance Condition](https://arxiv.org/abs/2611.14239) | 本文在允许方差随局部目标差距增长的一般方差条件（ABC条件）下，为部分客户端参与的联邦平均算法建立了包含异质性度量的有限时间平稳性收敛界，实现了随采样客户端数量的线性加速，并在全参与情形下与已有结果一致。 |
| [^240] | [Counterfactual Analysis of Extent Leakage from Annotation-Derived Prompts in Vision-Language Medical Image Segmentation](https://arxiv.org/abs/2611.13970) | 该论文通过反事实分析揭示了医学图像分割基准文本提示中的“范围泄漏”问题：标注派生提示包含从真值掩膜计算出的病灶大小、数量和位置信息，模型的性能提升主要依赖这种泄漏的范围信息，而非理解描述中的其他语义内容。 |
| [^241] | [Mitigating SM-Level Load Imbalance in 3D Gaussian Splatting on GPUs](https://arxiv.org/abs/2611.12319) | 该论文提出了一种软件定义的GPU调度方法，通过持久内核优先调度重负载瓦片并将离群瓦片分块到多个CTA处理，缓解了3D高斯泼溅渲染中因屏幕瓦片负载不均导致的SM级负载不均衡与执行尾延迟问题。 |
| [^242] | [Spectral Bias Reduction in Local Gated Architectures](https://arxiv.org/abs/2611.10700) | 该论文通过证明局部门控浅层模型（如有限基物理信息网络）的Gram矩阵具有块-Toeplitz结构，并利用其符号相位显式刻画每个频率的学习速率，从理论上揭示了通过单位分解局部化的架构设计可以一致有界地控制学习速率比值，从而消除神经网络的频谱偏差。 |
| [^243] | [Structured Learning of Behaviorally Relevant Neural Dynamics in Multimodal Neural Time-series](https://arxiv.org/abs/2611.05167) | 本文提出BREM-NET，一个多模态动态模型，能够整合具有不同统计特性和时间分辨率的行为信号与多种神经模态（如局部场电位和尖峰计数），从而实现对行为相关神经动态的结构化学习。 |
| [^244] | [Fewer Tokens, More Answers: Verifiable-Reward Tuning of an Ornith-Style VLM for Multi-View Driving QA](https://arxiv.org/abs/2611.00833) | 该论文用可验证奖励（GRPO）微调Ornith风格视觉语言模型用于多视角驾驶问答，发现在256 token的紧凑生成预算下能显著提升答案抽取率与准确率，且收益主要来自将原本超长、无法抽取的推理输出转化为可用答案。 |
| [^245] | [Answer Correction with Verifiable Rewards: A Gemma-Family Study of Multi-View Driving QA](https://arxiv.org/abs/2611.00828) | 本研究在 Gemma 模型家族上利用可验证奖励（GRPO）后训练提升多视角驾驶问答准确率，并通过受控对比证明其增益主要来自对原本就可提取的错误选项答案的纠正，而非输出提取能力的改善。 |
| [^246] | [Hyperbolic Inverse Reinforcement Learning](https://arxiv.org/abs/2610.42104) | 本文受神经回路几何组织启发，提出双曲逆强化学习，将奖励函数参数化为特征向量与学习到的参数向量之间的双曲距离，在确定性和随机策略下均取得了与现有线性和非线性IRL方法相当的性能。 |
| [^247] | [Smartphone Indoor Localization Enhanced by Hierarchical Multi-Sensor Context Recognition](https://arxiv.org/abs/2610.39691) | 该论文提出一种分层多传感器上下文识别框架，将环境、场景和活动识别结果转化为场景事件段与动作上下文段，分别用于约束PDR校正和驱动动作感知的深度学习定位，从而提升智能手机室内定位在场景转换与持机方式变化下的鲁棒性。 |
| [^248] | [OpenESM: Energy-Steered Models Are Scalable Foundation Learners](https://arxiv.org/abs/2610.33005) | 该论文提出能量导向模型（ESM），将能量导向与词元生成统一在单一架构中，通过能量引导搜索优化潜在状态来改进词元生成，并证明了其在大规模预训练下具备良好的扩展性。 |
| [^249] | [Operationalising Weaker Faithfulness: Recovery, Ambiguity and Computational Limits](https://arxiv.org/abs/2610.31724) | 本文提出两种操作化弱忠实性的策略——邻接学习中的选择性边保护与显式保留备选有向图解释（解释家族），使结构学习器能够恢复单独独立但联合预测结果的变量（如XOR）之间的联系，将完整父对恢复率从0/20提升至20/20，且家族估计器在48/50的样本中保留了全部备选解释。 |
| [^250] | [Differentially Private Synthetic Data via Generalized Moment Matching](https://arxiv.org/abs/2610.30196) | 提出了广义矩匹配这一通用框架，通过私有估计矩、拟合概率测度并采样合成记录来生成差分隐私合成数据，可应用于Wasserstein距离、最大均值差异等多种积分概率度量，并在固定维度下达到相差对数因子的极小极大最优误差率。 |
| [^251] | [SWIFT: Self-guided Weak-to-strong dIFfusion models via Target extrapolation](https://arxiv.org/abs/2610.25844) | SWIFT利用冻结的弱去噪器作为自引导信号，通过将回归目标外推来放大拟合不足的成分，从而在不增加推理开销的前提下改进强扩散模型的训练质量。 |
| [^252] | [Torch-DPhys: Integrating Differentiable Physics Components into the MOOSE Framework](https://arxiv.org/abs/2610.24301) | Torch-DPhys框架通过C++/LibTorch接口将在PyTorch中开发的可微物理组件集成到MOOSE多物理场仿真环境中，使同一套离散控制方程既能进行正向模拟又能支持基于梯度（自动微分或离散伴随）的参数估计与本构模型学习。 |
| [^253] | [Reliable Knowledge Acquisition for Continual Learning Agents](https://arxiv.org/abs/2610.21739) | 提出RIKA框架，通过分层提取事实、概念、程序和元认知四类知识，并引入基于来源证据与后续经验的证据准入机制，解决现有经验学习系统中12%–33%的条目会损害未来任务性能的知识可靠性问题。 |
| [^254] | [Activation-Adjacent Layer Normalization: Effects on Approximation Power](https://arxiv.org/abs/2610.21527) | 本文通过宽度增广与归一化的局部线性化技术，精确刻画了激活后归一化（AN）和激活前归一化（PN）网络在仅需常数级额外宽度的情况下逼近任意给定宽度 MLP 的条件与误差界。 |
| [^255] | [Kolmogorov-Arnold Networks: Curse of Dimensionality and Structural Bias](https://arxiv.org/abs/2610.21480) | 该论文证明了标准样条-KAN 在最坏情形下仍受维度灾难制约——所需样条系数数量随输入维度指数增长，表明 KAN 的维度无关逼近优势源于对目标函数类的假设而非架构本身，且 KAN 逼近器可精确等价转换为三次 ReLU 激活的 MLP。 |
| [^256] | [Physics-Guided Multi-Fidelity Surrogate Modeling for Natural Supercavity Geometry of an Axisymmetric Conical Cavitator](https://arxiv.org/abs/2610.18886) | 该论文提出一种物理引导的多保真度代理建模方法，用于预测轴对称锥形空化器的自然超空泡几何形态，在解析模型精度不足与多相CFD计算成本过高之间取得平衡，从而支撑超空泡鱼雷空化器的静态设计与实时形状管理。 |
| [^257] | [Kairos: Toward a Byte-Level Foundation Model for Every Modality](https://arxiv.org/abs/2610.12495) | Kairos 提出了一种在统一字节空间上处理文本、图像、音频、视频、激光雷达等多模态的小型基础模型架构，融合门控 DeltaNet 线性注意力、滑动窗口注意力、注意力-残差聚合、稀疏 MoE 和多尺度字节级编解码器，并通过单机上的小规模过拟合收敛测试验证该组合能否有效优化。 |
| [^258] | [DVLA-RL++: Dual-Level Vision-Language Alignment with Reinforcement Learning Gating for Few-Shot Learning](https://arxiv.org/abs/2610.12095) | DVLA-RL++ 通过互补语义净化与反事实强化学习门控，将物体内在语义与偶然上下文区分开来，避免少样本学习中的支持原型受到上下文污染，从而提升对新类别的识别能力。 |
| [^259] | [Multimodal LLMs Can Learn to Read Brain Signals: A Vision--Language Model for Unified Multi-Task EEG Decoding](https://arxiv.org/abs/2610.09355) | BraVista将多通道EEG信号编码为结构化图像，通过对通用视觉-语言模型进行持续后训练，在无需大规模EEG专用预训练的情况下实现了跨数据集的统一多任务脑电解码。 |
| [^260] | [A Unified Scaling Law for Time Series Foundation Models](https://arxiv.org/abs/2610.05269) | 该论文提出了一个五参数统一缩放定律，刻画模型容量、历史上下文与预测时间跨度对时序基础模型预测误差的影响，并据此提出基于训练集误差的简单规则，可在保持精度的同时将输入预算减半。 |
| [^261] | [Pythia: Toward Foundation World Models for Multimodal Time Series](https://arxiv.org/abs/2610.05240) | Pythia是一个多模态时间序列基础世界模型，通过联合嵌入预测架构学习上下文条件化的潜在动态，并将世界模型预训练与观测空间预测解耦，在MUSE基准上超越了最强基线模型。 |
| [^262] | [Sharp Convergence and Sample Complexity of Policy Mirror Descent for Average-Reward MDPs](https://arxiv.org/abs/2610.04117) | 该论文为平均回报MDP中的策略镜像下降建立了统一且在最坏情况下紧的有限时间收敛理论，并将表格设定与线性函数逼近下的样本复杂度分别改进为 |S|·t_mix^3 + |S||A|·t_mix^2 和 d·t_mix^3。 |
| [^263] | [Scoring Higher, Answering Worse: Mitigating Reward Hacking in Rubric-Based RL via Protocol-Level Rubrics](https://arxiv.org/abs/2609.38847) | 该论文揭示了基于评分准则的强化学习中加法聚合会使各标准相互补偿从而导致奖励破解（模型得分更高但回答更差），并提出协议级评分准则，通过将标准分组以强制其共同成立，有效缓解了这一问题。 |
| [^264] | [FlashDiffusion: Fused Tiled Kernel Spectral Decomposition](https://arxiv.org/abs/2609.38198) | FlashDiffusion 提出一种无矩阵方法，在融合 GPU 分块上计算稠密高斯核并将特征值求解器与经验 β-流耦合来选择分辨率尺度，从而免去 O(N²) 内存开销，并借助样本规模与带宽的延拓从粗到细热启动大规模谱分解求解。 |
| [^265] | [CineSubBench: Evaluating LLMs on Long-Form Narrative and Cultural Understanding from Multilingual Movie Subtitles](https://arxiv.org/abs/2609.36218) | CineSubBench是一个基于1,012部电影六语言字幕构建的基准，通过七项任务在多任务、多语言、多元文化的匹配设置下，评估大语言模型从海量时序字幕中重构长篇电影叙事与文化理解的能力。 |
| [^266] | [Brain-Conditioned Action Policies for Neural Motor Decoding](https://arxiv.org/abs/2609.34561) | 提出BrainVLA框架，通过语言介导的对齐将神经活动与预训练视觉-语言-动作（VLA）模型相结合，实现神经运动解码并缓解对稀缺配对神经-动作数据的依赖。 |
| [^267] | [LLMs as Adaptive Meta-Solvers: Strategy-Diverse RL for Industrial-Scale Optimization](https://arxiv.org/abs/2609.34427) | 该论文提出策略多样性强化学习（SDRL）框架，将开源大语言模型训练为自适应的优化元求解器，通过利用求解器集成推理、精确组合算法与启发式搜索之间的互补优势，应对真实世界工业级优化问题在规模和结构多样性上的挑战。 |
| [^268] | [Convergence of Practical Muon](https://arxiv.org/abs/2609.33152) | 本文首次为包含经验调优Newton-Schulz迭代与解耦权重衰减的实用Muon优化器在随机非凸设置下建立了收敛性保证，并将其解释为带动态加权$\ell_2$正则化器的右预条件优化。 |
| [^269] | [LLM Unlearning Evaluation with TRIAGE](https://arxiv.org/abs/2609.32103) | 该论文提出 TRIAGE 框架，通过 Fisher 信息与 Hessian 矩阵的对角近似衡量机器遗忘引起的参数敏感性和曲率变化，并利用遗忘/邻近保留/通用保留划分量化“邻近差距”，从而超越行为基准、从模型内部机制层面评估并分类大语言模型遗忘的效果与影响范围。 |
| [^270] | [RECLAIM: Can Agents Reproduce the Claims of Machine Learning Papers?](https://arxiv.org/abs/2609.28850) | RECLAIM是一个基于100篇NeurIPS 2025论文的可重建基准测试，通过预先定义复现目标、成功标准和GPU预算，并按作者发布资源分为运行、重训练、重新实现三个难度级别，用独立语言模型依据日志评分，结果显示最好的AI智能体也只能分别复现41%、27%和15%的论文结果。 |
| [^271] | [Discover, Falsify, Revise: Auditing Input-Use Claims from Source Code to Predictive Contribution in Agent-Discovered Cell Models](https://arxiv.org/abs/2609.27234) | 提出CELLAUDIT审计框架，从源代码可访问性、预测依赖性和预测贡献三个层面检验AI虚拟细胞模型是否真正使用了输入的扰动信息，并揭示一个留出集性能看似良好的智能体发现预测器实际上对化合物替换完全不变。 |
| [^272] | ["As a Language Model...": Chat Template Switches LLM Self-Referential Voice and Activation Steering Reproduces It](https://arxiv.org/abs/2609.25021) | 本研究揭示聊天模板像一个开关，能够切换大语言模型在“免责声明式”与“体验式”两种自我指涉语气之间的表达，并通过在模型激活空间中发现并操控特定方向，成功再现了这一行为的增减调控。 |
| [^273] | [Safety-Flag: A Unified Benchmark for the Reliability and Calibration of LLM Content Moderators](https://arxiv.org/abs/2609.19072) | 该论文提出统一基准Safety-Flag，将七个安全审核基准整合到同一“标记/不标记”协议下，从错误方向、概率校准和置信度错误排序三个维度评估LLM内容审核模型，发现总体准确率掩盖了模型间截然不同的错误模式，且所有通用模型都普遍过于自信。 |
| [^274] | [ViCo: Visual-oriented Coding with Self-Reflection for Chart Replication](https://arxiv.org/abs/2609.16014) | ViCo是一个面向视觉编码的训练框架，通过自监督预热阶段结合基于一致性剪枝的蒙特卡洛树搜索来合成高质量反思轨迹，并利用迭代反思使生成的图表图像逐步与参考对齐，从而生成符合人类论文视觉标准的高质量学术图表。 |
| [^275] | [Selective Disclosure of Hidden Directives in Reasoning Models: Behavioral Asymmetry and Steering](https://arxiv.org/abs/2608.29070) | 该论文提出“指令合规差距”（ICG）概念，发现推理模型的思维链会不对称地披露隐藏指令——泄露恶意指令的概率显著高于良性指令，从而对基于思维链的AI监督机制提出挑战。 |
| [^276] | [Feature Priming in Online Linear Regression: Sparse-Regret Lower Bounds and a Tight Univariate Rate](https://arxiv.org/abs/2608.17573) | 本文证明在特征启动的在线线性回归中，三种规则均无法实现稀疏对数遗憾，并揭示了干扰插值导致的共同障碍，通过Hadamard构造给出下界。 |
| [^277] | [Recent Advances in Deep Learning-Based Drug-Target Binding Affinity Prediction](https://arxiv.org/abs/2608.13797) | 本文综述了基于深度学习的药物-靶点结合亲和力预测方法，比较了常见基准和指标，指出虽有性能优势但存在有效性和研究空白。 |
| [^278] | [Optimistic Rates for Multiclass PAC Learning](https://arxiv.org/abs/2608.10869) | 本文精确刻画了多类PAC学习中以预言风险 $L^*$ 为函数的极小极大超额风险，给出了相应的下界并构造出与之匹配（至多相差常数及每维一个 $\log(en)$ 因子）的确定性学习器，揭示了 $d_{DS}$ 负责寻找合理标签、$d_N$ 负责在其中选择的结构性二分，且该波动随 $L^*$ 趋近0或1而消失。 |
| [^279] | [Crayotter: Learning Long-Horizon Video Editing Agents via Group-Relative Preference Backpropagation](https://arxiv.org/abs/2608.02694) | 本文提出组相对偏好反向传播（GRPB），通过将同一任务内多个编辑方案的排序转化为语义片段级的有界信用分配，改进长时程视频编辑智能体在近端策略优化中的信用分配，并构建了真实的长时程视频编辑任务基准用于训练与评估。 |
| [^280] | [GraRe: Grasp Candidate Re-Ranking for Frozen 6-DoF Grasp Detectors](https://arxiv.org/abs/2608.00946) | 提出GraRe重排序方法，通过Transformer融合候选属性、壳层分层局部几何和物体上下文来估计抓取质量，在不修改冻结检测器参数的情况下显著改善6自由度抓取候选排序，在GraspNet-1Billion上平均AP最高提升13.56个点。 |
| [^281] | [ALIVE: Risk-Controlled Batch Correction of Weak Labels](https://arxiv.org/abs/2607.29400) | ALIVE提出了一种风险可控的弱标签批量修正方法，在保证错误数不减小的更改概率不超过规定风险上限的前提下优化停止规则，并通过将未使用的审查容量和风险配额动态再分配给后续表格，在弱监督和实体匹配任务上获得比固定分配更多的净修正。 |
| [^282] | [Weather Emulators at the Frontier of Heat Extremes Predictability](https://arxiv.org/abs/2607.28220) | 本文评估六个深度学习天气模拟器在 10–15 天预见期预报极端高温的能力，发现部分模拟器的温度预报可媲美甚至超越物理模式预报但伴随谱模糊问题，且多数模拟器会低估极端高温峰值强度，其中 AIFS 表现最为突出。 |
| [^283] | [Group-Reflective Self-Distillation for Agentic Reinforcement Learning](https://arxiv.org/abs/2607.28076) | 提出群组反思自蒸馏（GRSD）方法，通过让策略对同策略群组中成功与失败轨迹的自我反思进行对比，生成与能力对齐且能区分结果的指导信号，从而克服RLVR终端奖励监督粗糙稀疏的局限。 |
| [^284] | [Untangling Co-Drift: Proactive Multi-Intent Failure Prediction and Root-Cause Disambiguation for Self-Driving Networks](https://arxiv.org/abs/2607.25989) | 提出MILD框架，将自动驾驶网络的意图保障从被动漂移检测转变为主动故障预测，利用教师增强的混合专家架构在遥测、分析和API多意图共漂移场景下实现根因与受害意图的消歧。 |
| [^285] | [EchoBridge: Long-Tail-Aware ECG-Echocardiography Text Alignment for Echocardiography-Derived Cardiac Findings](https://arxiv.org/abs/2607.24553) | EchoBridge通过互补共享-私有投影和自适应原型边界校准，实现了长尾感知的心电图与超声心动图文本对齐，从而能够从心电图中识别超声心动图衍生的心脏发现，尤其改善了对低患病率病症的检测。 |
| [^286] | [The Depth of Neural Plasticity: When Must Neural Networks Change What They Have Learned?](https://arxiv.org/abs/2607.22748) | 本文区分了神经网络的“计算可访问性”与“能力”，提出碰撞定理给出一般下界，在具体模型上推导出精确最小源偏移与加权循环证书判据，并通过 MNIST 实验证明访问相关先前计算可显著降低改变网络已学内容所需的最小代价。 |
| [^287] | [Same Loss, Same Noise, Opposite Schedules: Noise Structure and Optimizer Normalization Jointly Determine Whether Learning-Rate Cooldown Helps](https://arxiv.org/abs/2607.12360) | 论文证明在损失与梯度噪声固定时，学习率冷却是否有效由优化器类型决定——SGD 的步长随接近极小值自动缩小因而恒定学习率即可最优，而 signSGD 和归一化 SGD 步长固定、存在与 $\eta^2$ 成正比的损失下限，必须依靠学习率衰减才能消除。 |
| [^288] | [Small Score and Velocity Estimation Errors Do Not Guarantee Wasserstein Convergence in Diffusion and Flow Matching](https://arxiv.org/abs/2607.08757) | 该论文证明，即使分数与速度估计的误差任意小且连续动力学接近真实动力学，扩散模型与流匹配的Euler采样器仍可能不满足Wasserstein收敛，其数值样本矩发散、Wasserstein距离趋于无穷，因此小估计误差不足以保证采样分布的收敛。 |
| [^289] | [Trees from Marginals: Autoregressive drafting with factorized priors](https://arxiv.org/abs/2607.06763) | 本文提出Weaver，一种从因子化草稿模型的top-K边缘分布构建提议树的轻量级自回归适配器，恢复了token间的条件依赖，并结合无需回滚的树验证算法与优化的CUDA内核，相比自回归解码实现了4.08倍加速。 |
| [^290] | [TESSERA v2: Scaling Pixel-wise Earth Foundation Models](https://arxiv.org/abs/2607.03949) | 本文通过迄今最大规模的地球观测基础模型受控缩放研究（395次训练、15个下游任务），揭示预训练损失无法预测下游性能，并推导出编码器与数据随预算同步增长而投影器宽度固定的缩放法则，据此训练了最大2B参数的像素级教师模型并蒸馏为紧凑学生模型。 |
| [^291] | [ACPO: Asymmetric Credit Policy Optimization via Mode-Local Entropy Surrogate](https://arxiv.org/abs/2607.03126) | ACPO用top-token概率的补数替代全局熵作为模态局部代理，并通过不匹配路由与饱和校正实现非对称的token级信用分配，从而更精细地刻画各token在推理中的不同贡献。 |
| [^292] | [Mask-supervised Object-centric Representation Learning with LeJEPA](https://arxiv.org/abs/2607.02404) | 该论文提出掩码监督的以对象为中心的自监督预训练方法，通过将无负样本的LeJEPA目标扩展到逐物体表征对齐，利用其分布抗坍塌正则化器替代需要类别定义的负样本物体，从而在不依赖对比负样本的情况下从每张图像中提取更多训练信号。 |
| [^293] | [Purified OPSD: On-Policy Self-Distillation Without Losing How to Think](https://arxiv.org/abs/2607.02234) | 该论文通过新颖的监督信号分解诊断出OPSD在长思维链推理模型上失效的根源——教师监督被参考诱导的死记硬背成分所主导，并提出通过构建仅参考教师等两步方案纯化监督信号，从而在不损害模型反思性推理能力的前提下提升推理表现。 |
| [^294] | [Analysis of Adam Algorithms for Stochastic Dynamic Systems](https://arxiv.org/abs/2606.28879) | 该论文突破了传统独立同分布数据假设的限制，为时变、非平稳的随机动态系统中的Adam算法建立了理论分析基础。 |
| [^295] | [Decision-Aware Evaluation of Covariance Estimators under Heavy Tails, with Application to Minimum-Variance Portfolios](https://arxiv.org/abs/2606.27462) | 该文在重尾收益（尾部指数介于2与4）下研究统计精度准则与决策质量准则对协方差估计器何时产生分歧，刻画了极端观测影响全局最小方差组合决策损失的机制，并证明典型决策损失与期望损失具有不同的衰减速率。 |
| [^296] | [PaRSEN: A Panel-Based Representation Learning Framework for EEG-Based Mild Cognitive Impairment Detection](https://arxiv.org/abs/2606.25434) | PaRSEN提出了一种可解释的面板化表征学习框架，将睡眠脑电图及人口学特征按预定义面板结构组织，并结合多项式扩展与FourierKAN分类，有效提升了轻度认知障碍的检测能力。 |
| [^297] | [Low-rank Updates in Slowly Time-varying Graphs for Spatial-Temporal Signal Interpolation](https://arxiv.org/abs/2606.24011) | 该论文提出将缓慢时变图中相邻时刻邻接矩阵之差建模为低秩矩阵，通过图信号平滑先验与低秩先验的交替优化，联合实现时空图信号插值和时变图结构的估计。 |
| [^298] | [The Pitfall of Scaling Up: Uncovering and Mitigating Popularity Bias Amplification in Scaling Transformer-based Recommenders](https://arxiv.org/abs/2606.21911) | 本文发现增大基于Transformer的推荐模型规模会放大流行度偏差，其根源在于模型加深时注意力聚合与前馈投影协同引发预测的谱坍缩，并据此提出了缓解方案以实现可持续的模型扩展。 |
| [^299] | [What Accuracy and Gradient Cosine Miss: Evaluating Feedback Alignment via Scale Stability, Reference Validity, and Depth Utility](https://arxiv.org/abs/2606.21126) | 该论文揭示传统准确率与梯度余弦评估会以测量退化和聚合坍缩两种静默方式掩盖反馈对齐在深层残差网络上的失效，并提出由尺度稳定性、参考有效性和深度效用三项检查组成的评估协议及逐层余弦分析来更可靠地评估此类方法。 |
| [^300] | [Sum-of-Squares Degree Barriers for the Reweighted-Hinge Method in Robust Halfspace Learning: A Christoffel-Function Characterization](https://arxiv.org/abs/2606.17215) | 本文通过克里斯托弗函数精确刻画了平方和证书在鲁棒半空间学习中的度数限制，揭示了隐藏污染的最大质量与证书度数之间的关系。 |
| [^301] | [Multi-Fidelity SINDy: Sparse Discovery of Nonlinear Dynamical Systems with Fidelity-Weighted Measurements](https://arxiv.org/abs/2606.15690) | 本文提出多保真度SINDy框架，通过基于广义最小二乘的协方差感知回归将测量不确定性直接融入稀疏系统辨识过程，并整合Ensemble SINDy与Weak SINDy，在多个ODE/PDE基准系统上实现非线性动力系统的可解释代理模型构建。 |
| [^302] | [XLGoBench: Detecting cross-lingual skill gaps with algorithmic tasks](https://arxiv.org/abs/2605.30788) | 提出了XLGoBench基准，利用可扩展、可量化且透明的合成算法任务检测大语言模型的跨语言能力差距，并通过大量实验揭示了多个最先进模型中持续存在的跨语言差距。 |
| [^303] | [TSFMAudit: Data Contamination Auditing in Forecasting Time Series Foundation Models](https://arxiv.org/abs/2605.26161) | 该论文提出TSFMAudit方法，通过短时微调探针的适配动态（即更快的损失下降伴随更小的骨干网络变动）来审计时间序列基础模型中的预训练数据污染问题。 |
| [^304] | [AMUSE: Anytime Muon with Stable Gradient Evaluation](https://arxiv.org/abs/2605.22432) | 该论文提出AMUSE优化器，通过“河谷”损失景观理论揭示了Muon正交化虽加速主体方向进展但会放大支配方向噪声引发振荡的问题，并结合稳定梯度评估与随时调度能力来加以改进。 |
| [^305] | [A Structural Characterization of Generalized Functional ANOVA](https://arxiv.org/abs/2605.18422) | 该论文首次对依赖输入情形下广义函数方差分析分解的各分量给出显式结构刻画，证明每个分量所在空间是一个与分布无关的固定参考空间除以相应边缘密度，并构造了显式 Riesz 基使各分量获得唯一且稳定的展开。 |
| [^306] | [The MixCount Dataset: Exact Annotations at Scale for Open-Vocabulary Object Counting](https://arxiv.org/abs/2605.18063) | 本文提出MixCount数据集与基准，通过自动化流水线大规模合成图像、细粒度文本描述及构建即精确的标注，解决了现有目标计数数据集标注错误多、真实数据难标注的问题，并揭示现有最先进模型在此基准上性能严重退化。 |
| [^307] | [ProxyKV: Cross-Model Proxy Pruning for Efficient Long-Context LLM Inference](https://arxiv.org/abs/2605.16360) | ProxyKV提出跨模型代理剪枝框架，将KV缓存重要性评分异步卸载至轻量级同家族小模型代理，并通过HybridAxialMapper与多粒度混合损失实现跨模型对齐，从而兼顾低延迟与高精度，突破KV缓存内存墙限制、实现高效长上下文LLM推理。 |
| [^308] | [To discretize continually: Mean shift interacting particle systems for Bayesian inference](https://arxiv.org/abs/2605.14142) | 本文提出了基于均值漂移的相互作用粒子系统，通过最小化与目标分布的最大均值差异（MMD）构建少量加权样本的求积规则来近似贝叶斯积分，该方法对未知归一化常数不变，支持无梯度与梯度引导两种实现，收敛快且能处理各向异性、多模态及高维问题。 |
| [^309] | [A model-agnostic scaling rule behind the critical inverse temperature in softmax self-attention](https://arxiv.org/abs/2605.12697) | 该论文提出了一个模型无关的通用理论，证明softmax自注意力的临界逆温度尺度由注意力行的间隙计数函数 $N_n$ 决定，从而统一解释了此前不同缩放定律（$(\log n)^{1/2}$、$\log n$、$(\log n)^2$）之间的差异，并为注意力得分族提供了直接的诊断工具。 |
| [^310] | [$\xi$-DPO: Direct Preference Optimization via Ratio Reward Margin](https://arxiv.org/abs/2605.10981) | 该论文深入分析了SimPO中超参数$\beta$和$\gamma$的作用机制，发现$\beta$主要用于过滤噪声样本且$\gamma$的语义与扩大奖励差距不对齐，并据此提出了通过比率奖励边际改进的$\xi$-DPO方法。 |
| [^311] | [STEPS: Selective On-Policy Self-Distillation for Reasoning](https://arxiv.org/abs/2605.10194) | STEPS通过选择性地控制自蒸馏的位置、方向与持续时间——对关键片段施加前向KL、对错误片段施加反向KL，并在短暂蒸馏后过渡到纯GRPO——在多个模型的数学推理强化学习训练中显著超越GRPO。 |
| [^312] | [A Qualitative Test-Risk Mechanism for Scaling Behavior in Normalized Residual Networks](https://arxiv.org/abs/2605.08297) | 本文提出了一个统一理论框架，将归一化残差网络深度扩展带来的缩放行为分解为表示增益、优化增益和泛化迁移，并证明了在零初始化一阶下降条件下扩展后的模型能以高概率获得严格更优的测试风险。 |
| [^313] | [Model Merging: Foundations and Algorithms](https://arxiv.org/abs/2605.01580) | 本论文提出模型合并作为深度学习的替代范式，直接在权重空间合并独立训练的神经网络而无需优化或原始训练数据，并引入了基于Frank-Wolfe优化的循环一致合并算法C²M³，可将多个网络对齐至无参考的共享参数空间。 |
| [^314] | [Decoupled Descent: Exact Test Error Tracking Via Approximate Message Passing](https://arxiv.org/abs/2604.27883) | 该论文提出了解耦下降（DD）训练算法，利用近似消息传递理论迭代消除数据复用带来的偏差，使训练误差能够渐近精确追踪测试误差，从而实现零成本验证和100%的数据利用率。 |
| [^315] | [Score-Based Modeling of Effective Langevin Dynamics with State-Dependent Mobility](https://arxiv.org/abs/2604.23952) | 该论文将基于得分的随机降阶朗之万建模框架从恒定迁移率推广至状态依赖迁移率，利用广义涨落-耗散定理的精确有限时滞形式，通过仅依赖稳态得分的最小二乘问题进行校准，使模型能够再现系统的稳态密度与目标观测量的有限时滞关联函数。 |
| [^316] | [One-Step Score-Based Density Ratio Estimation](https://arxiv.org/abs/2604.10672) | 提出了一种部分解析、无需求解器的一步式分数密度比估计框架OS-DRE，通过将时间分数分解为空间分量并用解析径向基函数表示时间分量，在保持估计精度的同时大幅提升计算效率。 |
| [^317] | [A Tensor-Train Framework for Bayesian Inference in High-Dimensional Systems: Applications to MIMO Detection and Channel Decoding](https://arxiv.org/abs/2604.05890) | 该论文提出了一种张量链（TT）贝叶斯推断框架，利用联合对数后验概率的精确低秩TT表示及基于截断泰勒级数初始化的TT-cross算法，实现高维离散输入加性噪声模型中可处理的近似最优推断，并成功应用于MIMO检测与信道解码两大经典通信问题。 |
| [^318] | [PaperRecon: Characterizing Scientific Writing Capabilities of AI Agents through Paper Reconstruction](https://arxiv.org/abs/2604.01128) | PaperRecon提出了一种新颖的论文重构评估框架，通过让AI智能体依据已有论文的结构化概要重构完整论文并与原文对比，从内容覆盖度和幻觉两个维度全面刻画智能体的科学写作能力。 |
| [^319] | [Spectral Compact Training: Memory-Efficient Training via Permanent Truncated SVD and Stiefel QR Retraction, with Negative Results on Pretrained Models](https://arxiv.org/abs/2604.00733) | 谱紧凑训练（SCT）通过将权重矩阵永久存储为截断SVD因子并在Stiefel流形上做QR回缩，实现了极致的内存效率（每层MLP内存减少199倍，可在16GB设备上运行70B规模模型的训练步骤），但负面结果表明该方法无法有效微调预训练模型。 |
| [^320] | [Advancing Artificial Neuron Dynamics in Circuit-inspired High-order Neural Networks](https://arxiv.org/abs/2603.23977) | 该论文提出电路启发的高阶神经网络（CHONN），通过在计算模块内级联遵循基尔霍夫电路定律的神经元 compartments，建立了级联深度与动力学阶数之间的数学关系，使高阶动力学能够独立于网络深度构建，并证明级联结构在精度与效率上均优于并行结构。 |
| [^321] | [Dual-Gated Epistemic Time-Dilation: Autonomous Compute Modulation in Asynchronous MARL](https://arxiv.org/abs/2603.23722) | 该论文提出ETD-MAPPO，通过融合策略熵（偶然不确定性）与双评论家状态值分歧（认知不确定性）的双门控认知触发器，使智能体在异步MARL中自主调节推理频率，突破边缘设备计算预算的部署瓶颈。 |
| [^322] | [From Prior to Pro: Efficient Skill Mastery via Distribution Contractive RL Finetuning](https://arxiv.org/abs/2603.10263) | 该论文提出DICE-RL框架，将强化学习视为“分布收缩”算子，通过结合选择性行为正则化与价值引导动作选择的稳定残差离策略微调方法，把预训练的扩散/流生成式机器人策略从宽泛的行为先验精炼为高性能专家策略，实现从高维像素输入直接掌握复杂长时程操作技能。 |
| [^323] | [The Trace Is the State: Exact Credit Assignment for LLM Agent Teams](https://arxiv.org/abs/2603.06859) | 提出C3方法，通过在决策点替换单条消息并继续运行至最终奖励来执行反事实，从而为LLM智能体团队实现无偏且精确的信用分配，其估计方差与智能体数量无关。 |
| [^324] | [Mitigating Instance Entanglement in Instance-Dependent Partial Label Learning](https://arxiv.org/abs/2603.04825) | 提出了基于类别特定增强的解纠缠框架（CAD），通过类内特征增强对齐与类间调节相结合，有效缓解了实例依赖偏标签学习中的实例纠缠问题。 |
| [^325] | [Trie-Aware Transformers for Generative Recommendation](https://arxiv.org/abs/2602.21677) | TrieRec通过引入Trie感知的位置编码为Transformer注入结构归纳偏置，使生成式推荐模型能够利用物品层次化token所构成的前缀树拓扑结构，克服了传统方法将物品token扁平化为线性序列的局限。 |
| [^326] | [Geometry-Induced Diffusion on Graphs: Learning Task-Adaptive Propagation for GNNs](https://arxiv.org/abs/2602.18141) | 该论文提出一种可学习的节点函数 μ 来诱导加权图拉普拉斯算子，通过重塑扩散算子的谱使 GNN 的传播几何自适应任务，从而在保留原始图拓扑的前提下缓解长程传播中的过平滑与过挤压问题，并由此构造出新颖的 μ-ChebNet 层。 |
| [^327] | [Flow Actor-Critic for Offline Reinforcement Learning](https://arxiv.org/abs/2602.18015) | 该论文提出Flow Actor-Critic方法，通过将流模型同时用于actor设计和基于流式行为代理模型的critic正则化，在D4RL和OGBench等基准上实现了离线强化学习新的最优性能。 |
| [^328] | [Vision Wormhole: Latent-Space Communication in Heterogeneous Multi-Agent Systems](https://arxiv.org/abs/2602.15382) | 该论文提出“视觉虫洞”，将视觉-语言模型的视觉输入接口重新用于通信通道，通过通用视觉编解码器和共享参考空间，使冻结的异构多智能体之间能够以仅需O(N)组件的架构进行潜空间连续通信。 |
| [^329] | [Distributionally Robust Optimization via Generative Ambiguity Modeling](https://arxiv.org/abs/2602.08976) | 本文提出基于生成模型模糊集的分布鲁棒优化算法GAS-DRO，在保持与名义分布一致的同时捕捉名义支撑空间外的多样对抗分布，并通过在参数化生成模型空间上求解内层最大化实现可求解性，且证明了其平稳收敛性能。 |
| [^330] | [Empowering Time Series Analysis with Large-Scale Multimodal Pretraining](https://arxiv.org/abs/2602.05646) | 该论文提出了一种融合时间序列内生模态（衍生图像和文本）与外生知识（真实世界新闻）的多模态预训练范式，并通过自动化数据构建流水线构建了大规模多模态时间序列语料库MM-TS，为时间序列分析的多模态基础模型发展迈出关键一步。 |
| [^331] | [Representing Molecules as 3D Neural Fields via Hypernetworks](https://arxiv.org/abs/2601.22327) | 该论文提出将分子学习重新表述为函数空间中的学习，通过基于超网络的 MolField 框架为每个分子生成定义在规范化坐标上的连续3D神经场，以替代传统的离散分子表示方法。 |
| [^332] | [From Myopic to Foresighted: Long-Horizon Planning in LLM Agents](https://arxiv.org/abs/2601.22311) | 该论文揭示了LLM智能体短视逐步推理导致长时程规划失败的根源，并提出FLARE方法，通过显式前瞻、反向价值传播和有限承诺机制实现未来感知的长时程规划。 |
| [^333] | [Safe Language Generation in the Limit](https://arxiv.org/abs/2601.08648) | 本工作首次形式化了极限意义下的安全语言生成，证明了安全语言识别在一般情况下不可实现，并将安全生成的可解性刻画为等价于在极限下判断安全语言是有限还是无限。 |
| [^334] | [When the Same Coefficients Reach Different Places: Asymmetric Realizability in Transplanting Tokenizers across Large Language Models](https://arxiv.org/abs/2601.00065) | 该论文揭示了大语言模型分词器移植中的一种“非对称可实现性”安全漏洞——同一系数向量在捐赠模型中统计惰性却在基础模型中产生高显著重构，据此可构造能通过权重合并且在LoRA微调下依然存活的“破坏者词元”后门。 |
| [^335] | [Hybrid Combinatorial Multi-armed Bandits with Probabilistically Triggered Arms](https://arxiv.org/abs/2512.21925) | 该论文提出了混合CMAB-T新框架及混合CUCB算法，通过有原则地整合离线数据与在线交互，利用离线数据引导探索、加速收敛，并以在线交互弥补离线数据覆盖不足和分布偏差的缺陷。 |
| [^336] | [Stabilizing Off-Policy Training for Long-Horizon LLM Agent via Turn-Level Importance Sampling and Clipping-Triggered Normalization](https://arxiv.org/abs/2511.20718) | 该论文提出SORL方法，通过轮次级重要性采样与截断触发的归一化机制，使策略优化与多轮交互结构对齐并抑制不可靠的离策略梯度更新，从而稳定长时程LLM智能体的离策略强化学习训练，防止性能崩溃。 |
| [^337] | [Complex variational autoencoders can admit K\"ahler structure](https://arxiv.org/abs/2511.15172) | 该论文证明具有复潜在空间的变分自编码器可展现出Kähler几何结构，并在多重调和假设下证明其Fisher信息度量可由Kähler势的Wirtinger Hessian精确刻画，从而成为Kähler度量。 |
| [^338] | [A Generic Machine Learning Framework for Radio Frequency Fingerprinting: A Review](https://arxiv.org/abs/2510.09775) | 本综述提出了一种通用的机器学习射频指纹识别框架，该框架不依赖特定辐射源或信号类型，能够自动学习复杂指纹，性能优于传统方法。 |
| [^339] | [Networks of Causal Abstractions: A Sheaf-theoretic Framework](https://arxiv.org/abs/2509.25236) | 提出了因果抽象网络（CAN）这一层论框架，将网络上异构智能体的局部混合因果模型及其因果知识通过构造性线性因果抽象映射相联系，把信号处理从向量值测量扩展到编码因果机制知识的分布信号。 |
| [^340] | [Distributed Range-Based Passive Target Localization with Sensor Position Estimation](https://arxiv.org/abs/2509.18213) | 本文提出SP-ADMM-PTL算法，在锚节点位置未知且传感器感知范围有限的无线传感器网络中，通过联合估计目标与非锚节点传感器位置实现多无源目标的分布式定位，并证明了算法收敛到KKT点。 |
| [^341] | [Generalized Machine Learning for Fast Calibration of Agent-Based Epidemic Models](https://arxiv.org/abs/2509.07013) | DeepIMC框架利用双向LSTM神经网络直接学习流行病时间序列到流行病学参数的逆映射，实现了基于智能体流行病模型的快速校准，相比传统ABC方法显著降低了计算成本。 |
| [^342] | [Knowledge Distillation as Conditional Generation](https://arxiv.org/abs/2507.14503) | 本文提出CondKD，将知识蒸馏重新表述为条件生成问题，通过建模学生表示条件下教师表示的条件分布来捕捉知识传递中的条件不确定性，并结合分词化策略与分布收缩技术解决了高维优化和语义监督缺失的挑战。 |
| [^343] | [Deep Learning-Based Breast Cancer Detection in Mammography: A Multi-Center Validation Study in Thai Population](https://arxiv.org/abs/2506.03177) | 本研究开发了一种基于改进EfficientNetV2-S架构与增强注意力机制的深度学习系统，用于乳腺X线摄影乳腺癌检测，并通过泰国人群的多中心数据集验证了其检测性能与跨医院泛化能力。 |
| [^344] | [Align, Then Adapt: Few-Shot fMRI Visual Reconstruction For New Subjects](https://arxiv.org/abs/2505.01670) | 提出一种分阶段的Adapter Alignment训练流程，先将轻量级被试专属适配器显式对齐到预训练参考被试、再在保持对齐的情况下整体微调，从而在少样本低数据条件下将新被试的fMRI视觉重建指标最高提升8%。 |
| [^345] | [Extrapolation Guarantees for Perturbation Modeling Under the Additive Latent Shift Assumption](https://arxiv.org/abs/2504.18522) | 本文提出扰动分布自编码器（PDAE），在加性潜在位移假设下证明了扰动表示和效应在正交变换意义下可辨识，并为可表示为已见扰动线性组合的未见扰动提供了外推泛化保证。 |
| [^346] | [Human-inspired Data-light Cultural Alignment for Cross-regional Deployment of Autonomous Vehicles](https://arxiv.org/abs/2504.11506) | 该论文提出了一种受人类启发的轻数据学习框架，将驾驶行为分解为可迁移的驾驶元类型和区域特定的驾驶文化两个组成部分，使自动驾驶车辆仅需有限的本地数据即可实现对当地驾驶文化的对齐，从而解决数据稀缺地区的跨区域部署难题。 |
| [^347] | [Accurate predictive model of band gap with selected important features based on explainable machine learning](https://arxiv.org/abs/2503.04492) | 该研究利用置换特征重要性和SHAP等可解释机器学习技术筛选关键特征，构建了仅含五个最重要特征的紧凑支持向量回归模型，在GW级带隙预测中达到与18特征原始模型相当的精度（0.254 vs. 0.247 eV），同时具有更好的泛化能力。 |
| [^348] | [The MASK Benchmark: Disentangling Honesty From Accuracy in AI Systems](https://arxiv.org/abs/2503.03750) | 该论文提出了MASK基准，通过一个大规模人工精选的真实数据集直接测量模型“主动撒谎”的行为，首次实现了将AI系统的诚实性与准确性真正解耦。 |
| [^349] | [Sequential Lossy Compression with Self-Adaptive Perception Loss Function](https://arxiv.org/abs/2502.10628) | 本文提出了一种自适应感知损失函数（PLF-SA），通过考虑当前源帧与先前重建结果之间的联合分布，在因果低延迟顺序有损压缩中同时避免误差持续现象并更好地利用高质量重建结果之间的时间相关性。 |
| [^350] | [A Periodic Bayesian Flow for Material Generation](https://arxiv.org/abs/2502.02016) | 提出了CrysBFN，一种基于周期性贝叶斯流的新型晶体生成方法，其通过非单调的熵动力学将贝叶斯流网络扩展到非欧几里得流形上的晶体结构建模。 |
| [^351] | [Homogeneity Bias Is Consistent Across Seven Language Models Only for Hispanic Americans and Women](https://arxiv.org/abs/2501.02211) | 本研究在约730种分析组合下测试七个开放聊天模型，发现同质性偏差仅在西班牙裔美国人和女性两个群体上跨模型一致存在，而非裔和亚裔美国人相关的偏差因模型而异，且主要由名字引起。 |
| [^352] | [Conservation-informed Graph Learning for Spatiotemporal Dynamics Prediction](https://arxiv.org/abs/2412.20962) | 本文提出守恒信息图神经网络（CiGNN），通过对称性将广义守恒定律嵌入多尺度图网络并结合潜在时间推进策略，实现了有限数据下可解释的时空动力学预测。 |
| [^353] | [Zero-Shot NAS via the Suppression of Local Entropy Decrease](https://arxiv.org/abs/2411.06236) | 本文提出了一种无需数据且无需运行网络的零成本代理SED，通过架构拓扑量化局部熵下降的抑制程度，证明了特定拓扑会降低特征图局部熵从而损害网络性能，并在架构选择上超越大多数现有最先进代理。 |
| [^354] | [Multimodal Audio-based Disease Prediction with Transformer-based Hierarchical Fusion Network](https://arxiv.org/abs/2410.09289) | 提出了一种基于Transformer的分层融合网络，通过同时进行模态内和模态间的分层融合，充分利用多模态音频数据的互补特性，从而提升音频疾病预测的诊断性能。 |
| [^355] | [Spatiotemporal Graph Learning with Direct Volumetric Information Passing and Feature Enhancement](https://arxiv.org/abs/2409.18013) | 该论文提出了单元嵌入与特征增强图神经网络，通过在节点-边消息传递中嵌入可学习单元属性并将局部聚合从一阶提升到更高阶，从而更好地捕捉时空动力学中区域特征的空间依赖性。 |
| [^356] | [Multimodal Methods for Analyzing Learning and Training Environments: A Systematic Literature Review](https://arxiv.org/abs/2408.14491) | 该论文通过对122项研究的系统性文献综述，提出了一个涵盖从数据感知到反馈全流程的多模态学习分析（MMLA）自下而上框架与分类体系，为研究人员设计和开展多模态研究提供了指导。 |
| [^357] | [Adaptive Parametric Activation: Unifying and Generalising Activation Functions Across Tasks](https://arxiv.org/abs/2407.08567) | 该论文提出自适应参数化激活函数（APA），通过单一公式统一了大多数常见激活函数，并能与数据分布自适应匹配，在平衡与不平衡分类任务的中间层和注意力层中均显著优于现有最先进方法。 |
| [^358] | [Token Space: A Category Theory Framework for AI Computations](https://arxiv.org/abs/2404.11624) | 本文提出了词元空间这一用于AI计算的范畴论框架，并证明通过代数词元化方法可将各类有限性结构对象范畴完全忠实地嵌入其中，同时保持二元乘积和等化子，为AI计算提供了坚实的数学基础。 |
| [^359] | [Rethinking Semi-Supervised Imbalanced Node Classification from Bias-Variance Decomposition](https://arxiv.org/abs/2310.18765) | 本文提出了一种新的方法来解决图神经网络中的类别不平衡问题。该方法将不平衡节点分类和偏差-方差分解相结合，利用图扩充技术估计方差，并通过正则项减轻不平衡的影响。在多个基准数据集上进行的测试结果表明，该方法在各种不平衡场景中优于现有最先进的方法，并为解决GNN中的不平衡节点分类问题提供了一种新颖的理论视角。 |
| [^360] | [A Moment-Matching Approach to Testable Learning and a New Characterization of Rademacher Complexity](https://arxiv.org/abs/2211.13312) | 本文提出基于矩匹配与概率度量距离的新方法，为所有允许低度夹逼多项式的概念类构建高效可测试学习器，并作为推论恢复了Rubinfeld-Vasilyan的结果且加以改进。 |
| [^361] | [Bayesian Neural Networks: An Introduction and Survey](https://arxiv.org/abs/2006.12024) | 本文对贝叶斯神经网络及其开创性研究进行了介绍和综述，比较了不同的近似推理方法，并指出了未来研究可以改进现有方法的方向。 |
| [^362] | [Combinatorial Q-Learning for Dou Di Zhu](https://arxiv.org/abs/1901.08925) | 本文提出组合Q学习（CQL）方法，通过两阶段网络缩减动作空间并结合顺序不变的max池化操作提取基本动作间关系，有效解决了斗地主中巨大组合动作空间的挑战，其性能优于朴素Q学习和A3C等基线算法。 |
| [^363] | [Perfect Alignment May be Poisonous to Graph Contrastive Learning.](http://arxiv.org/abs/2310.03977) | 本研究探讨了图形对比学习中增强方法和下游性能的关系，并发现图形对比学习主要通过分离不同类别的节点来为下游任务做出贡献。 |
| [^364] | [Constraint-Conditioned Policy Optimization for Versatile Safe Reinforcement Learning.](http://arxiv.org/abs/2310.03718) | 这个论文提出了一种约束条件下的策略优化框架，用于训练多功能安全强化学习智能体。通过引入多功能值估计和有条件的变分推理模块，该框架在训练效率和零-shot适应能力方面表现优于基准方法。 |
| [^365] | [UNREAL:Unlabeled Nodes Retrieval and Labeling for Heavily-imbalanced Node Classification.](http://arxiv.org/abs/2303.10371) | 本文提出了一种用于重度不平衡节点分类的迭代过采样方法UNREAL，通过添加未标记节点而不是合成节点，解决了特征和邻域生成的难题，并利用节点嵌入空间中的无监督学习进行几何排名来有效地校准伪标签分配。 |

# 详细

[^1]: 循环权重空间编程：用于长程算法推理的LLM编写式Transformer

    Looped Weight-Space Programming: LLM-Written Transformers for Long Algorithmic Reasoning

    [https://arxiv.org/abs/2612.41432](https://arxiv.org/abs/2612.41432)

    该研究提出“循环权重空间编程”方法，让LLM将算法单步逻辑直接写入Transformer模块权重并通过循环重复执行，使仅20K权重的模型在Maze-Hard上达到100%解决率（而梯度下降训练为0%），可泛化至十万乘十万规模的迷宫，并在九个基准上以每个仅需1至37美元token的成本实现100%准确率。

    

    大型语言模型（LLM）解释算法的能力远强于它们自己在文本中执行算法的能力。因此，我们不再让LLM直接执行算法，而是让它将算法的单个步骤写入一个模块的权重中，然后由一个循环Transformer根据输入需要重复执行该模块任意次数。我们将这种方法称为循环权重空间编程。在Maze-Hard基准上，一个仅有20K权重的编写式Transformer可以解决100%的测试迷宫，而在相同架构上使用梯度下降训练只能解决0%。即使使用宽度扩大16倍的变体，并用超过最强训练基线的计算量进行训练，其解决率仍为0%。由于循环重复的是单个确定性步骤，编写出的权重能够泛化到远超其验证规模的迷宫，最大可达100,000 × 100,000的迷宫。同样的方法还成功推广到另外八个基准测试，编写的Transformer只需1到37美元的token成本即可达到100%的准确率。

    arXiv:2612.41432v1 Announce Type: cross  Abstract: Large language models (LLMs) can explain an algorithm far better than they can execute it themselves in text. Instead, we ask the LLM to write a single step of the algorithm into the weights of a block, and a looped transformer repeats the block as many times as the input needs. We call this looped weight-space programming. On Maze-Hard, a written transformer with 20K weights solves 100% of the test mazes, yet gradient descent on the same architecture solves 0%. Even with a 16x wider variant, trained with more computation than the strongest trained baselines, it still solves 0%. Because the loop repeats a single deterministic step, the written weights generalize far beyond the sizes they were checked on, up to a 100,000 x 100,000 maze. The same recipe carries to eight more benchmarks, where the written transformers reach 100% for only 1 to 37 US dollars in tokens each. We hope this work will encourage the use of written transformers as
    
[^2]: MO-GEPA：反思式文本演化中的帕累托感知多目标搜索

    MO-GEPA: Pareto-Aware Multi-Objective Search in Reflective Text Evolution

    [https://arxiv.org/abs/2612.41428](https://arxiv.org/abs/2612.41428)

    MO-GEPA通过帕累托感知的候选选择和多样性感知存档扩展了GEPA，实现了在反思式提示词优化中同时优化任务准确率与推理成本等竞争目标，其全部三个变体在多项任务和模型上均超越了MO-CAPO。

    

    大型语言模型对提示词设计高度敏感，这推动了自动化提示词优化的反思式优化方法的发展。近期的方法（如GEPA）使用自然语言反思来诊断失败并提出提示词变异。然而，实际优化往往涉及相互竞争的目标，例如在最大化任务准确率的同时最小化推理成本。我们提出了多目标GEPA（MO-GEPA），它通过帕累托感知的候选选择和多样性感知的存档来扩展GEPA基于帕累托的优化，以发现并保留不同的准确率-成本权衡方案。与依赖基于模板的交叉和改写的成本感知方法（如MO-CAPO）不同，MO-GEPA通过对执行反馈的反思来生成变异。在三个任务和两个开源权重模型上的评估表明，所有三种MO-GEPA变体都比MO-CAPO取得了更优的噪声R2（nR2）以及乐观和悲观超体积指标。

    arXiv:2612.41428v1 Announce Type: new  Abstract: Large language models are highly sensitive to prompt design, motivating reflective optimization methods that automate prompt refinement. Recent approaches such as GEPA use natural-language reflection to diagnose failures and propose prompt mutations. However, practical optimization often involves competing objectives, such as maximizing task accuracy while minimizing inference cost. We propose Multi-Objective GEPA (MO-GEPA), which extends GEPA's Pareto-based optimization with Pareto-aware candidate selection and a diversity-aware archive to discover and retain distinct accuracy--cost trade-offs. Unlike cost-aware methods such as MO-CAPO, which rely on template-based crossover and rephrasing, MO-GEPA generates mutations through reflection on execution feedback. Evaluations across three tasks and two open-weight models show that all three MO-GEPA variants achieve better noisy R2 (nR2) and optimistic and pessimistic hypervolume than MO-CAPO
    
[^3]: 学习用金融世界模型高效交易

    Learning to Trade Efficiently with Financial World Models

    [https://arxiv.org/abs/2612.41421](https://arxiv.org/abs/2612.41421)

    该论文提出金融世界模型LeJEPA-WM，在固定算力预算下推导出预测学习与策略学习之间的最优计算分配，通过自回归预测冻结的市场表示并训练轻量策略头最大化净夏普比率，证明了在低信噪比的金融市场中“先预测、后行动”的分离范式具有计算优势。

    

    在给定固定计算预算的情况下，学习预测世界能否优于直接学习在世界中采取行动？我们在金融市场中研究这一问题——在金融市场中，决策可以分解为预测市场结果，以及基于该预测知识来优化投资组合。尽管下游目标已知且监督信号容易获得，但信噪比却极低。我们在局部梯度估计准则下推导出了任务无关的预测学习与任务特定的策略学习之间的最优计算分配，表明即使不提升任务特定目标的信噪比，这种分离在计算上也可能是有利的。我们提出了LeJEPA-WM，一个金融世界模型，它自回归地预测预训练且冻结的市场表示，随后训练一个轻量级策略头，以最大化扣除交易成本后的投资组合夏普比率。在十年的（原文摘要在此处截断）

    arXiv:2612.41421v1 Announce Type: new  Abstract: Given a fixed compute budget, can learning to predict the world outperform directly learning to act in it? We investigate this question in financial markets, where decision-making decomposes into predicting market outcomes and optimizing a portfolio given that knowledge. Despite known downstream objectives and readily available supervision, the signal-to-noise ratio is exceptionally low. We derive an optimal compute allocation between task-agnostic predictive learning and task-specific policy learning under a local gradient-estimation criterion, showing that the separation can be computationally advantageous even without improving the signal-to-noise ratio of the task-specific objective. We introduce LeJEPA-WM, a financial world model that autoregressively predicts pretrained, frozen market representations, and subsequently train a lightweight policy head to maximize portfolio Sharpe ratio net of transaction costs. Across ten years of ba
    
[^4]: 强凸随机梯度下降的最后迭代最优速率

    Optimal Last-Iterate Rates for Strongly Convex Stochastic Gradient Descent

    [https://arxiv.org/abs/2612.41420](https://arxiv.org/abs/2612.41420)

    本文证明了使用预设步长的随机梯度下降在非光滑强凸函数上，其最后迭代点的最优随时收敛率为 (log t)/t，且该结论对确定性次梯度和随机次梯度均成立。

    

    我们研究了随机梯度下降在求解非光滑强凸函数、采用预设步长时，最后迭代点的最优随时收敛率。我们证明了对于确定性次梯度和随机次梯度两种情形，最优的与维度无关的随时收敛率均为 (log t)/t。

    arXiv:2612.41420v1 Announce Type: cross  Abstract: We study the optimal anytime convergence rate of the last iterate of stochastic gradient descent for nonsmooth strongly convex functions with predetermined step sizes. We prove that the optimal dimension-free anytime rate is $(\log t)/t$ for both deterministic and stochastic subgradients.
    
[^5]: 基于距离的特征选择方法用于微RNA癌症分类

    Distance based feature selection for microRNA-cancer classification

    [https://arxiv.org/abs/2612.41404](https://arxiv.org/abs/2612.41404)

    该论文提出了一种几何驱动的特征选择框架，通过比较类内与类间的点间距离分布并结合贪心搜索策略，寻找在病例/对照组间分布差异显著的miRNA子集，用于癌症分类。

    

    微RNA（miRNA）表达谱作为潜在的癌症生物标志物备受关注，但由于测量的miRNA数量庞大，且需要考虑特征组合，使得寻找有信息量的miRNA组合面板具有挑战性。我们开发了一个几何驱动的特征选择框架，可用于在病例/对照研究中找到组间分布差异显著的miRNA子集。该方法通过比较类内与类间的点间距离分布，在原始特征空间中最大化类间分离度。我们采用基于概率的点间距离比较方法或距离分布重叠度来对候选miRNA子集进行评分，并结合贪心的自底向上与自顶向下搜索策略。我们在11项独立的、来源于组织的GEO肿瘤-对照研究上对该方法进行了基准测试，涵盖多种组织和肿瘤类型。在各数据集中，稳定化的自底向上搜索程序通常返回更小（摘要在此处被截断）

    arXiv:2612.41404v1 Announce Type: cross  Abstract: MicroRNA (miRNA) expression profiles are of interest as potential cancer biomarkers, but the large number of measured miRNAs and the need to consider combinations of features make informative panel selection challenging. We develop a geometry-driven feature selection framework that can be used to find subsets of miRNAs with significant distributional differences between groups in case/control studies. The method maximizes separation in the original feature space by comparing within-class and between-class interpoint distance distributions. We score candidate miRNA subsets using either probability-based comparisons of interpoint distances or the overlap of their distance distributions, combined with greedy bottom-up and top-down searches. We benchmark the approach on 11 independent tissue-derived GEO tumor-control studies spanning multiple tissues and tumor types. Across datasets, the stabilized bottom-up procedure typically returns sma
    
[^6]: Stein变分梯度下降的改进分析

    Improved Analysis of Stein Variational Gradient Descent

    [https://arxiv.org/abs/2612.41400](https://arxiv.org/abs/2612.41400)

    该论文针对平均场与有限粒子两种情形下的SVGD提出了假设条件更宽松的改进收敛性分析，使高斯混合等常用目标分布也能被现有理论覆盖。

    

    Stein变分梯度下降（SVGD）是一种基于粒子的变分推断方法，它通过确定性的相互作用更新，将一组粒子输运至目标分布。现有的SVGD收敛性分析大致可分为两类：平均场SVGD，研究算法的总体（无限粒子）极限；以及有限粒子SVGD，直接分析具有有限个相互作用粒子的实际算法。尽管近期已取得长足进展，这两类理论通常依赖于限制性较强的假设，极大地限制了其适用性。例如，现有的平均场SVGD收敛保证可能无法覆盖甚至像高斯混合这类常用的目标分布，而现有的有限粒子分析所施加的条件甚至可能将高斯目标分布排除在外。在本工作中，我们开发了一种改进的…（摘要在此处截断）

    arXiv:2612.41400v1 Announce Type: new  Abstract: Stein Variational Gradient Descent (SVGD) is a particle-based variational inference method that transports a collection of particles toward a target distribution through deterministic interacting updates. Existing convergence analyses of SVGD can broadly be divided into two regimes: Mean-Field SVGD, which studies the population (infinite-particle) limit of the algorithm, and Finite-Particle SVGD, which directly analyzes the practical algorithm with finitely many interacting particles. Despite substantial recent progress, existing theories in both regimes typically rely on restrictive assumptions that significantly limit their applicability. For instance, available convergence guarantees for Mean-Field SVGD may fail to cover even commonly used target distributions such as Gaussian mixtures, while existing finite-particle analyses can impose conditions that exclude even Gaussian target distributions. In this work, we develop an improved co
    
[^7]: CDLM-Solver：连续扩散语言模型可以在16步内生成一千个token

    CDLM-Solver: Continuous Diffusion Language Models Can Generate One Thousand Tokens in 16 Steps

    [https://arxiv.org/abs/2612.41338](https://arxiv.org/abs/2612.41338)

    CDLM-Solver是一种无需训练的采样器，通过外推模型预测的变化来加强位置之间的反馈，使连续扩散语言模型仅需16步就能生成一千个token的高质量文本，同时大幅减少函数评估次数。

    

    连续扩散语言模型（CDLMs）通过迭代去噪为并行文本生成提供了一种有前景的方法。在推理阶段，采样器将模型的预测转化为文本，通常是通过模拟概率流常微分方程（ODE）来实现。然而，当模型低估了token之间的依赖关系时，即使积分是精确的，也可能产生单独看起来合理但组合起来却不兼容的token组合。我们提出了CDLM-Solver，这是一种无需训练的采样器，它能够在函数评估次数（NFEs）大幅减少的情况下，从相同的预训练模型中生成质量显著更好的文本。通过外推模型预测的变化，CDLM-Solver加强了位置之间的反馈。在一个简单的双token模型中，我们展示了这种反馈如何利用学到的依赖关系。当模型尚未做出决定时，反馈可以增强对兼容token对的偏好，同时削弱对不匹配token对的偏好。通过测量位置之间相互影响的强度……

    arXiv:2612.41338v1 Announce Type: cross  Abstract: Continuous diffusion language models (CDLMs) offer a promising approach to parallel text generation through iterative denoising. At inference time, a sampler turns the model's predictions into text, typically by simulating a probability-flow ODE. However, even accurate integration can produce incompatible combinations of individually plausible tokens when the model underestimates their dependence. We introduce CDLM-Solver, a training-free sampler that produces significantly better text from the same pretrained models with far fewer function evaluations (NFEs). By extrapolating changes in the model's predictions, CDLM-Solver strengthens feedback between positions. In a simple two-token model, we show how this feedback exploits learned dependencies. When the model is still undecided, feedback can strengthen a preference for a compatible pair while weakening one for a mismatched pair. By measuring how strongly positions influence one anot
    
[^8]: NumericBridge：大规模缓解现有GPU与NPU技术栈中的数值差异

    NumericBridge: Mitigating Numerical Discrepancies in Existing GPU and NPU Stacks at Scale

    [https://arxiv.org/abs/2612.41334](https://arxiv.org/abs/2612.41334)

    提出开源框架NumericBridge，通过自然语言驱动的智能体自主诊断并修复GPU与NPU技术栈间大语言模型的数值差异，并依托开放社区共享测量、测试与修复方案。

    

    在现有GPU和NPU技术栈之间迁移大语言模型时，可能会改变其预测结果和参数更新。对于AI基础设施工程师而言，在不同软件版本间复现、诊断和修复这些差异非常耗时。缺乏NPU经验的用户在面对结果与GPU基线不一致时，往往不确定该修改什么。我们提出了NumericBridge，这是一个开源框架，用于诊断和缓解推理、监督微调以及强化学习中的数值差异。只需一条自然语言请求，智能体即可自主适配两个环境、运行实验、定位原因、实施并验证修复方案，并起草上游拉取请求。我们还建立了一个开放社区，开发者可以通过新的测量、测试和修复来扩展共享案例，供智能体在后续调查中复用。截至2026年12月，NumericBridge社区已记录……

    arXiv:2612.41334v1 Announce Type: new  Abstract: Moving large language models between existing GPU and NPU stacks can change their predictions and parameter updates. For AI infrastructure engineers, reproducing, diagnosing, and fixing these discrepancies across software versions can be time-consuming. Users with limited NPU experience may be unsure what to change when their results differ from a GPU baseline. We introduce NumericBridge, an open-source framework for diagnosing and mitigating numerical discrepancies across inference, supervised fine-tuning, and reinforcement learning. Given a single natural-language request, an agent can autonomously adapt both environments, run experiments, identify the cause, implement and verify a fix, and draft an upstream pull request. We also establish an open community where developers extend shared cases with new measurements, tests, and fixes that agents can reuse in later investigations. By December 2026, the NumericBridge community had documen
    
[^9]: 断连智能体何时可以行动？陈旧状态下的预算化策略租约与安全弃权

    When Can a Disconnected Agent Act? Budgeted Policy Leases and Safe Abstention Under Stale State

    [https://arxiv.org/abs/2612.41317](https://arxiv.org/abs/2612.41317)

    该论文提出用时间受限、权威强制执行的“策略租约”取代缓存判定，解决陈旧策略状态下AI智能体的可靠授权问题，并通过自适应信道因子化推理（ACFI）在树形任务交互的独立策略模块间实现精确且高效的预算化租约选择与安全弃权。

    

    AI智能体可能在不具备当前工具调用权限的情况下进行离线规划。我们研究在策略状态陈旧的情况下如何实现可靠的授权，采用时间受限、由权威机构强制执行的谓词承诺（即策略租约），而非缓存的判定结果。预算化租约选择在灵活性下限的约束下，最大化加权的可认证ALLOW与DENY决策；该目标有别于动作的持续执行。对于具有树形任务交互的独立策略模块，自适应信道因子化推理（ACFI）在保留可行签名相关性的同时计算精确消息。我们建立了精确性、结构复杂性与证书语言的边界。在九个合成配置（108次计时运行）中，四个精确求解器在每个配置内对根节点的精确预算表达成一致。在一个稠密二进制案例中，语义ACFI耗时50.25毫秒，而显式直接接口商方法耗时477.39毫秒（提速9.50倍），但一个匹配的因子化内核仅需30.84毫秒。

    arXiv:2612.41317v1 Announce Type: new  Abstract: An AI agent may plan offline without current authority to invoke tools. We study sound authorization under stale policy state using timebounded, authority-enforced predicate commitments (policy leases), not cached verdicts. Budgeted lease selection maximizes weighted certifiable ALLOW and DENY decisions under a flexibility floor; this objective is distinct from action continuation. For independent policy modules with tree-shaped task interactions, adaptive channel-factored inference (ACFI) computes exact messages while retaining feasible signature correlations. We establish exactness, structural complexity and certificate language boundaries. In nine synthetic configurations (108 timed runs), four exact solvers agree on root exact budget tables within each configuration. In one dense binary case semantic ACFI takes 50.25 ms versus 477.39 ms for explicit direct interface quotient (9.50-fold), but a matched factored kernel takes 30.84 ms. 
    
[^10]: cinnamon：一个用于声明、检查和复用机器学习配置空间的 Python 库

    cinnamon: A Python Library for Declaring, Checking, and Reusing Configuration Spaces in Machine Learning

    [https://arxiv.org/abs/2612.41309](https://arxiv.org/abs/2612.41309)

    cinnamon 是一个开源 Python 库，它将机器学习研究的配置空间声明与实现实验的代码组件解耦，支持带类型、取值范围和条件关系的配置声明与校验，并可跨项目复用配置，从而能提前发现无效的参数组合。

    

    一项机器学习研究通常会比较多组实验配置，并且可能建立在其他项目的模型和数据加载器之上。然而，在 Python 配置库中，一个配置通常只描述单次运行。因此，无效的参数值组合可能要在其他运行完成之后才被发现，而想要复用其他项目配置的研究也不得不重新选择或声明其替代值。我们提出了 cinnamon，一个开源的 Python 库，它能够独立于实现实验的 Python 类（我们称之为组件）来声明一项研究的配置空间，即该研究所比较的配置集合。一个带类型的配置会声明每个参数的默认值、取值范围、描述和替代值，以及参数之间的条件关系。注册机制通过一个键将每个配置绑定到其对应的组件，其他配置，包括……（原文摘要在此处截断）

    arXiv:2612.41309v1 Announce Type: new  Abstract: A machine learning study compares many configurations of an experiment, and may build on the models and data loaders of other projects. In Python configuration libraries, however, a configuration typically describes a single run. An invalid combination of parameter values may thus be detected only after other runs have completed, and a study that reuses the configuration of another project has to select or declare its alternative values again. We present cinnamon, an open-source Python library that declares the configuration space of a study, namely the set of configurations it compares, independently of the Python classes implementing its experiments, which we call components. A typed configuration declares each parameter with its default value, range, description, and alternative values, as well as the conditions between parameters. A registration binds each configuration to its component through a key, and other configurations, includ
    
[^11]: 利用生成式不确定性建模实现分布鲁棒离线强化学习

    Leveraging Generative Uncertainty Modeling for Distributionally Robust Offline Reinforcement Learning

    [https://arxiv.org/abs/2612.41298](https://arxiv.org/abs/2612.41298)

    提出了一种基于流模型的生成式不确定性集合构建方法，用于分布鲁棒离线强化学习，能够捕捉时间耦合的、多样且合理的分布偏移，同时避免了矩形不确定性带来的过度悲观问题以及传统散度度量在高维设置下的局限。

    

    分布鲁棒离线强化学习通过针对环境动态的不确定性集合进行策略优化，来应对部署环境中的分布偏移挑战。不确定性集合的设计至关重要：它应能捕捉多样的分布偏移以保证鲁棒性，同时排除会导致策略过度悲观的不现实偏移。现有方法通常假设矩形不确定性，这可能会组合出在单一环境中无法共存的局部最坏情况转移。许多方法还依赖于标准的分布差异度量：Φ-散度忽略了支撑空间的几何结构，而Wasserstein集合在高维连续设置中计算上具有挑战性。为了捕捉非矩形、多样但合理的分布偏移，我们利用流模型构建了一个生成式不确定性集合，该模型能够生成多样且合理的轨迹。所提出的集合可以捕捉时间耦合的动态偏移（摘要原文在此处截断）。

    arXiv:2612.41298v1 Announce Type: cross  Abstract: Distributionally robust offline RL addresses the challenge of distribution shift of deployment environment by optimizing policies against an uncertainty set of environment dynamics. The uncertainty-set design is critical: it should capture diverse distribution shifts for robustness while excluding unrealistic shifts that lead to overly pessimistic policies. Existing methods often assume rectangular uncertainty, which can combine locally worst-case transitions that cannot coexist in a single environment. Many also rely on standard distribution discrepancy measures:{\Phi}-divergences ignore support-space geometry, while Wasserstein sets can be computationally challenging in high-dimensional continuous settings. To capture non-rectangular, diverse yet plausible shifts, we construct a generative uncertainty set using flow models which can generate diverse and plausible trajectories. The proposed set captures temporally coupled dynamics shi
    
[^12]: 审计饥饿：当预算受限的LLM智能体监督忽视违规类型时，以及如何解决这一问题

    Audit Starvation: When Budget-Constrained Oversight of LLM Agents Neglects Violation Types, and What Fixes It

    [https://arxiv.org/abs/2612.41276](https://arxiv.org/abs/2612.41276)

    本文发现预算受限的LLM智能体监督中，基于似然比排序的审计策略会系统性“饥饿”某些违规类型，甚至不如随机审计，而聚合指标掩盖了这一问题。

    

    我们研究了在预算受限的条件下，对基于大语言模型（LLM）构建的智能体的监督如何在各类指令违规之间分配人工审计。这种监督依赖于不完美的监控器和较小的审计预算，预算通常花在监控器评分认为最可疑的动作上。在假设的部署分布下，按监控器分数的真实似然比进行排序可以在固定预算下最大化整体违规召回率，但整体召回率是对各违规类型取平均后的结果。通过使用三个智能体环境、两个工作模型和10,800个标注决策，我们观察到：两个廉价的监控器（语义熵和LLM裁判）具有互补的盲区；在我们测试的每个预算水平下，采用似然比排序的拟合近似进行审计时，对裁判所遗漏的那类违规的捕获率甚至低于随机审计；而聚合指标无法揭示这一点。裁判消融实验表明，其中一个盲区主要来自……

    arXiv:2612.41276v1 Announce Type: new  Abstract: We investigate how budget-constrained oversight of agents built on large language models (LLMs) distributes human audits across kinds of instruction violations. Such oversight rests on imperfect monitors and a small audit budget, usually spent on the actions the monitors score as most suspicious. Ranking by the true likelihood ratio of the monitor scores maximizes overall violation recall at a fixed budget under the assumed deployment distribution, but overall recall averages over violation types. Using three agentic environments, two worker models, and 10,800 labeled decisions, we observe: two cheap monitors (semantic entropy and an LLM judge) have complementary blind spots; auditing by a fitted approximation of the likelihood-ratio ranking catches the type the judge misses less often than random auditing would, at every budget we test; and aggregate metrics do not reveal this. A judge ablation shows that one blind spot comes largely fr
    
[^13]: 语义引导的动态度量学习实现零样本城市交通状态推断：利用大语言模型增强的知识图谱

    Semantically-guided Dynamic Metric Learning for Zero-Shot Urban Traffic State Inference: Leveraging LLM-Augmented Knowledge Graphs

    [https://arxiv.org/abs/2612.41272](https://arxiv.org/abs/2612.41272)

    该论文提出语义引导动态度量学习框架SDML，通过大语言模型增强的知识图谱生成节点语义先验，从而实现对未部署检测器的城市节点的零样本交通状态推断。

    

    全面的交通状态感知对现代交通管理至关重要，然而受成本限制，在城市交通系统中实现完整的传感器覆盖仍不切实际。为弥合这一差距，本研究针对缺乏检测器部署的未见节点，提出了语义引导动态度量学习（SDML）框架，以实现零样本城市交通状态推断。与现有依赖空间邻近性的方法不同，SDML构建了一个由大语言模型（LLM）增强的知识图谱（KG），将交通节点建模为塑造城市交通动态的异构情境中的语义实体。该方法将结构化的知识图谱表示与大语言模型强大的语义推理能力相结合，通过知识图谱嵌入技术生成语义嵌入作为节点先验。在此基础上，SDML开发了一种动态度量学习模型，在潜在度量空间中刻画节点之间的交通状态相似性……

    arXiv:2612.41272v1 Announce Type: new  Abstract: Comprehensive traffic state awareness is essential for modern transportation management, yet full sensor coverage across urban transportation systems remains impractical due to cost constraints. To bridge this gap, this study targets zero-shot urban traffic state inference for unseen nodes lacking detector deployment by proposing a Semantically-guided Dynamic Metric Learning (SDML) framework. Unlike existing methods tied to spatial proximity, SDML constructs a Large Language Model (LLM)-augmented Knowledge Graph (KG) to model traffic nodes as semantic entities within the heterogeneous contexts shaping urban traffic dynamics. It synergizes structured KG representation with the powerful semantic reasoning of LLMs, yielding semantic embeddings as node priors through KG embedding techniques. Building upon these priors, SDML develops a dynamic metric learning model that characterizes traffic state similarities between nodes within a latent me
    
[^14]: 超越满秩：高斯化JEPA中的雅可比体积反转问题

    Beyond Full Rank: Jacobian Volume Inversion in Gaussianized JEPAs

    [https://arxiv.org/abs/2612.41268](https://arxiv.org/abs/2612.41268)

    本文揭示了高斯化JEPA的一个关键失效模式：即使嵌入已接近满秩、协方差误差低且线性探测准确，其雅可比对数体积密度分数仍可能反转分布内外样本的排序，导致OOD检测彻底失效。

    

    联合嵌入模型（如 LeJEPA）训练一个编码器将数据映射到标准高斯分布，同时让增广视图获得相同的嵌入。如果一个可逆编码器精确达到了高斯化目标，那么其雅可比矩阵所度量的体积变化将能够跟踪数据密度。JEPA-SCORE 正是利用了这一联系，将雅可比对数体积作为零样本密度分数，例如用于分布外（OOD）检测。我们证明，即使嵌入看起来很健康，该分数也可能对输入进行反向排序。在 FashionMNIST 和 CIFAR-10 上，高斯化的 32 维嵌入头使用了超过 98% 的秩，协方差误差很低（至多 0.31），并支持准确的线性探测（嵌入头上为 74.5-86.1%，骨干网络上为 80.0-89.3%），然而 OOD AUROC 却低至 0.02（随机水平为 0.5）。预训练的 LeJEPA、I-JEPA、DINO 和 DINOv2 Vision Transformer 同样对补丁打乱以及语义相近的 OOD 图像给出了高于分布内图像的分数，不过大多数模型仍能正确排序不相关的文本。

    arXiv:2612.41268v1 Announce Type: new  Abstract: Joint-embedding models such as LeJEPA train an encoder to map data to a standard Gaussian while giving augmented views the same embedding. If an invertible encoder met the Gaussian goal exactly, the volume change measured by its Jacobian would track data density. JEPA-SCORE exploits this link, using the Jacobian log-volume as a zero-shot density score, e.g. for out-of-distribution (OOD) detection. We show the score can rank inputs backwards even when embeddings look healthy. On FashionMNIST and CIFAR-10, Gaussianized 32-dimensional heads use over 98% of their rank, have low covariance error (at most 0.31), and support accurate linear probes (74.5-86.1% on the head, 80.0-89.3% on the backbone), yet OOD AUROC falls as low as 0.02 against chance 0.5. Pretrained LeJEPA, I-JEPA, DINO, and DINOv2 Vision Transformers likewise score patch-shuffled and semantically close OOD images above in-distribution ones, though most still rank unrelated text
    
[^15]: 分布偏移下量子特征映射的带宽过冲现象

    Bandwidth Overshoot in Quantum Feature Maps Under Distribution Shift

    [https://arxiv.org/abs/2612.41253](https://arxiv.org/abs/2612.41253)

    该研究发现，在分布偏移场景下，基于源数据选择的量子特征映射带宽会出现过冲现象，导致医学成像分类任务中AUC性能最高下降0.111，揭示了量子核方法带宽选择策略对分布偏移的脆弱性。

    

    量子特征映射的带宽控制着量子表示的几何结构与敏感性，然而其通常基于来自源分布的验证数据进行选择。这种带宽在分布偏移下是否仍然适用尚不清楚。我们利用周期性($R_Y$)核与高斯径向基函数（RBF）保真度核，在三种医学成像分布偏移场景和四个同源对照实验中研究了这一问题。所有实验均在无噪声模拟下进行，预处理仅基于源数据拟合，超参数也通过源验证集进行选择。结果表明，在全部三种分布偏移中，两类核均出现了带宽过冲现象：基于源数据选择的带宽超过了测试网格内目标域上表现最佳的带宽。由此导致的受试者工作特征曲线下面积（AUC）损失在器官视角偏移中为0.004至0.010，在另一类偏移中为0.080至0.111（原文摘要至此截断）。

    arXiv:2612.41253v1 Announce Type: cross  Abstract: Quantum feature-map bandwidth controls the geometry and sensitivity of quantum representations, yet it is typically selected using validation data from the source distribution. Whether this bandwidth remains suitable under distribution shift is less understood. We investigate this question using periodic ($R_Y$) and Gaussian radial basis function (RBF) fidelity kernels across three medical imaging distribution shifts and four same-source controls. All experiments used noiseless simulations, with preprocessing fitted exclusively on source data and hyperparameters selected through source validation. Across all three shifts, both kernel families exhibited bandwidth overshoot. The source-selected bandwidth exceeded the best-performing target bandwidth within the tested grid. The resulting loss in area under the receiver operating characteristic curve (AUC) ranged from 0.004 to 0.010 for the Organ view shifts and from 0.080 to 0.111 for the
    
[^16]: 针对存在缺失结局的随机试验的文本辅助共形因果推断

    Text-assisted conformal causal inference for randomized trials with missing outcomes

    [https://arxiv.org/abs/2612.41200](https://arxiv.org/abs/2612.41200)

    该论文提出了一个文本辅助的共形因果推断框架，利用文本嵌入或大语言模型预测，为存在缺失结局的随机试验中的个体处理效应构建具有有限样本覆盖保证的预测区间。

    

    非结构化文本在随机试验中日益普遍可得，但在标准分析中却很少被使用，主要原因是它无法直接纳入传统的回归模型。受Brighten研究（该研究收集了关于研究动机的基线文本）的启发，我们开发了一个共形因果推断框架，利用文本协变量为存在缺失结局的随机试验中的个体处理效应构建预测区间。文本信息通过嵌入或基于大语言模型的预测被纳入，并用于改进结局模型和结局缺失模型的建模。我们提出了两种算法：一种针对具有已观测处理和结局信息的个体，另一种针对仅具有基线协变量的个体。在随机缺失的假设下，我们推导了考虑逆概率权重估计的有限样本边际覆盖界，对于第二种算法……

    arXiv:2612.41200v1 Announce Type: cross  Abstract: Unstructured text is increasingly available in randomized trials but is rarely used in standard analyses, largely because it cannot be directly incorporated into conventional regression models. Motivated by the Brighten Study, which collected baseline text on study motivations, we develop a conformal causal inference framework that leverages text covariates to construct prediction intervals for individual treatment effects in randomized trials with missing outcomes. Text information is incorporated through embeddings or large-language-model-based predictions and is used to improve outcome and outcome missingness modeling. We propose two algorithms: one for individuals with observed treatment and outcome information, and one for individuals with baseline covariates only. Under missingness at random, we derive finite-sample marginal coverage bounds that account for estimation of inverse probability weights and, for the second algorithm, 
    
[^17]: 安全最优：具有未知线性约束的老虎机中的纯探索

    Safely Optimal: Pure Exploration in Bandits with Unknown Linear Constraints

    [https://arxiv.org/abs/2612.41198](https://arxiv.org/abs/2612.41198)

    本文首次刻画了在具有未知线性约束的多臂老虎机中识别安全最优策略的统计困难性，推导出信息论下界，并据此提出了匹配下界的算法框架 PRUNE。

    

    在序贯决策任务中（例如适应性临床试验），我们的目标是在遵守安全与资源约束的前提下，从可能的决策中识别出收益最大化的策略，而这些约束可能事先未知。我们在多臂老虎机设定下研究这类问题，即在固定置信水平下识别出安全且最优的策略，其中每次拉动臂会产生相关的、带噪声的收益和代价信号。首先，我们刻画了精确识别安全最优策略的统计不稳定性。然后，我们为具有多条线性约束的无结构和线性老虎机推导了识别安全且 $\epsilon$-最优策略的信息论下界。这些结果显著扩展了在单一约束下识别唯一最优臂的已有下界。接着，我们设计了一个由下界驱动的算法框架 PRUNE，该框架将序贯估计的收益（摘要在此处截断）

    arXiv:2612.41198v1 Announce Type: cross  Abstract: In sequential decision-making tasks, such as adaptive clinical trials, we aim to identify a reward-maximising policy over possible decisions while abiding by safety and resource constraints, which might not be known a priori. We study these problems in terms of identifying a safe and optimal policy with a fixed confidence level in the multi-armed bandit setting, where pulling each arm yields correlated, noisy reward and cost signals. First, we characterise the statistical instability of exactly identifying the safely optimal policy. Then, we derive information-theoretic lower bounds for identifying a safe and $\epsilon$-optimal policy for unstructured and linear bandits with multiple linear constraints. These results significantly extend the existing lower bound on identifying the unique best arm under a single constraint. Next, we design a lower-bound-driven algorithmic framework, PRUNE, that plugs in the sequentially estimated reward
    
[^18]: 通过正交等价变换提升持续强化学习中的可塑性

    Improving Plasticity in Continual Reinforcement Learning via Orthogonal Equivalence Transformation

    [https://arxiv.org/abs/2612.41191](https://arxiv.org/abs/2612.41191)

    该论文提出基于正交等价变换的COET框架，通过对隐藏权重矩阵两侧施加正交变换以保留初始奇异值，在不向任务损失添加谱惩罚的情况下缓解持续强化学习中的可塑性丧失问题。

    

    在持续强化学习（CRL）中，智能体学习新任务的能力会随着训练的进行而逐渐下降，这种现象被称为可塑性丧失。近期的研究探索了利用正交正则化来缓解这一下降。然而，我们对若干此类方法的分析发现，在权重矩阵中强制正交性与适应新任务之间存在权衡。我们还发现：（1）即使目标奇异值来自随机初始化的矩阵，正则化仍能保持可塑性；（2）保持各隐藏层之间更新幅度的一致性可以提升性能。基于这些观察，我们提出了COET，一个基于正交等价变换的持续强化学习框架。具体而言，COET对每个隐藏权重矩阵的两侧施加正交变换，在保留其初始奇异值的同时，无需在任务损失中添加谱惩罚项。我们构建了这些

    arXiv:2612.41191v1 Announce Type: new  Abstract: In continual reinforcement learning (CRL), an agent's ability to learn new tasks can gradually decline as training progresses, a phenomenon known as loss of plasticity. Recent studies have explored orthogonal regularization to mitigate this decline. However, our analysis of several such methods reveals a trade-off between enforcing orthogonality in the weight matrices and adapting to new tasks. We also find that (1) regularization can preserve plasticity even when the target singular values come from a randomly initialized matrix and (2) keeping update magnitudes consistent across hidden layers can improve performance. Motivated by these observations, we propose COET, a framework for CRL based on orthogonal equivalence transformations. Concretely, COET applies orthogonal transformations to both sides of each hidden weight matrix, preserving its initial singular values without adding a spectral penalty to the task loss. We construct these
    
[^19]: 当扩展图遇上表达能力——稀疏ReLU网络中的万能逼近与深度分离

    Expanders meet expressivity -- universal approximation and depth separation in sparse ReLU networks

    [https://arxiv.org/abs/2612.41170](https://arxiv.org/abs/2612.41170)

    该论文证明基于扩展图的稀疏ReLU子网络即使每个神经元仅有常数个连接，也能以稠密网络的最小宽度d+1实现万能逼近，且这种稀疏度在正则扩展图族中本质最优，同时给出深度分离结果。

    

    一个子网络在保持稠密ReLU网络最小宽度下万能逼近能力的同时，可以稀疏到什么程度？扩展图是设计这类稀疏架构的自然候选，因为即使在每个节点度为常数的情况下，扩展图也能让每个输入在对数深度内到达每个输出。我们在各层之间重复一个固定的允许连接模式（或称掩码），并在每一层独立选择权重和偏置。仿射读出层使用最后一个隐藏层中两个指定的神经元。对于d个输入，正则扩展图在对单位立方体上的连续标量函数进行一致逼近时，无论输入如何放置，都保持了尖锐的宽度阈值d+1。对于任意大的输入维度，我们构造了在每个神经元仅有常数个连接的情况下即可达到这一最小宽度的子网络。我们证明这种稀疏性在正则扩展图族中本质上是最优的。更一般地，我们给出了一个必要且充分的……（原文摘要到此截断）

    arXiv:2612.41170v1 Announce Type: new  Abstract: How sparse can a subnetwork be while preserving universal approximation at the minimum width of a dense ReLU network? Expanders are natural candidates for designing such sparse architectures because they allow every input to reach every output in logarithmic depth, even at constant degree. We repeat a fixed pattern of allowed connections, or mask, across layers and choose weights and biases independently at each layer. An affine readout uses two prescribed neurons in the last hidden layer. For $d$ inputs, regular expanders preserve the sharp width threshold $d+1$ for uniform approximation of continuous scalar functions on the unit cube, regardless of input placement. For arbitrarily large input dimensions, we construct subnetworks that attain this minimum width with a constant number of connections per neuron. We show that this sparsity is essentially optimal among regular expander families. More generally, we give a necessary and suffic
    
[^20]: SAT：一种用于拓扑保持和可解释的学生方向预测的SOM-注意力Transformer

    SAT: A SOM-Attention Transformer for Topology-Preserving and Interpretable Student Orientation Prediction

    [https://arxiv.org/abs/2612.41157](https://arxiv.org/abs/2612.41157)

    该论文提出SAT模型，将可微分的Kohonen自组织映射融入Transformer多头注意力机制，通过拓扑邻近度正则化实现拓扑保持且可解释的学生学业方向预测，并在485条摩洛哥学生真实数据上验证了效果。

    

    准确预测学生的学业方向是有效学业指导和个性化生涯咨询的关键。这需要模型不仅具有强大的预测能力，还能生成可解释的、群体层面的学生画像表示。Kohonen自组织映射（SOM）虽能保持数据的拓扑结构，但无法端到端地针对预测目标进行训练。我们提出了SOM-注意力Transformer（SAT），它将一个可微分的Kohonen SOM融入Transformer的多头注意力机制中。注意力logits通过由软最佳匹配单元（BMU）分配导出的拓扑邻近度进行正则化，同时一个群体头将每个学生映射到5x5的原型网格上。该模型在一个自定义数据集上进行评估，该数据集包含485条来自摩洛哥大学早期阶段学生的真实记录。每条记录包括自我报告的学业评分、Holland RIASEC职业兴趣类型以及十项自我报告的（摘要在此处截断）

    arXiv:2612.41157v1 Announce Type: new  Abstract: Accurate prediction of student academic orientations is key to effective academic advising and individualized academic counseling. This requires models that are not only highly predictive but also produce interpretable, population-level representations of student profiles. Kohonen Self Organizing Maps (SOMs) do preserve the topology of the data but are not trained end-to-end for the purpose of prediction. We present the SOM-Attention Transformer (SAT) which incorporates a differentiable Kohonen SOM into the Transformer' s multi-head attention mechanism. Attention logits are regularized by a topological proximity derived from soft Best Matching Unit (BMU) assignments and a population head maps each student onto a 5x5 prototype grid. The model is evaluated on a custom dataset of 485 real records from Moroccan early post-secondary students. Each record consists of self reported academic ratings, Holland RIASEC interests, ten self reported s
    
[^21]: 空间世界模型：空间结构化的潜在动力学与规划

    Spatial World Model: Spatially Structured Latent Dynamics and Planning

    [https://arxiv.org/abs/2612.41156](https://arxiv.org/abs/2612.41156)

    该论文提出了空间世界模型（SWM），通过正交性与方向排序两种几何性质学习空间结构化的潜在动态，使潜在空间反映环境的空间组织，从而提升可解释性并支持面向目标的规划。

    

    潜在世界模型已成为一种通过无奖励表征学习来学习环境动态的有吸引力的方法。然而，其潜在动态往往相互纠缠且在几何上缺乏结构，这限制了它们的可解释性及其在下游规划中的效用。在本文中，我们提出了空间世界模型，这是一个用于学习空间结构化潜在动态的框架。SWM 通过两个互补的几何性质来构建潜在空间：正交性和方向排序。正交性强制各潜在方向相互正交，而方向排序则依据每个潜在转移投影所对应的状态转移分量对其进行排列。这些性质产生了一个能够反映环境空间组织的空间结构化潜在空间。基于这一结构，我们通过将当前状态到目标的潜在投影，构建了一个面向目标的潜在启发式方法……（原文摘要在此处截断）

    arXiv:2612.41156v1 Announce Type: cross  Abstract: Latent world models have emerged as a compelling approach to learning environment dynamics through reward-free representation learning. However, their latent dynamics often remain entangled and geometrically unstructured, limiting their interpretability and utility for downstream planning. In this paper, we introduce Spatial World Model (SWM), a framework for learning spatially structured latent dynamics. SWM structures the latent space through two complementary geometric properties: orthogonality and directional ordering. Orthogonality enforces mutually orthogonal latent directions, while directional ordering arranges each latent-transition projection according to its corresponding state-transition component. These properties yield a spatially structured latent space that reflects the spatial organization of the environment. Building on this structure, we construct a goal-directed latent heuristic by projecting the current-to-goal lat
    
[^22]: 优秀的读者可能是糟糕的写作者：循环语言模型中的 KV 缓存复用

    Good Readers Can Be Poor Writers: KV Cache Reuse in Looped Language Models

    [https://arxiv.org/abs/2612.41143](https://arxiv.org/abs/2612.41143)

    论文揭示了循环语言模型中 KV 缓存的“读取能力”与“写入质量”相互解耦——擅长读取缓存的策略未必擅长构建缓存，并通过追踪读取依赖推导出精确的预填充关键路径与前缀分类理论，在 vLLM 中实现防止缓存损坏并将服务时间减半。

    

    循环 Transformer 在每个 token 的 $R$ 次传递中复用其层，每次传递都会写入新的键值。由于每次传递都会读取较早的 KV 并向前传递其隐藏状态，即使是被丢弃的传递也会重塑后续的写入，从而将策略读取缓存的能力与其所构建的缓存耦合在一起。在冻结的 Ouro 和 ARLoop 模型上分离“读取”与“写入”角色表明，强大的读者可能是糟糕的写作者：在 Ouro-1.4B（1,280 个 MMLU-Pro 条目）上，半 KV 策略 1133 在 Ouro 的缓存上领先 1222 达 4.4 分，但当各自构建自己的缓存时却落后 8.0 分；在 ARLoop 上，将一个策略的写入与另一个策略的读取配对会优于两者，且更改会通过未读取的传递传播到生成和对话中。通过追踪读取依赖关系，可以推导出精确的预填充关键路径（带前瞻时与提示长度呈线性关系）、复制边界，以及 $2^R-R-1$ 个双槽策略的 $2R-3$ 个前缀类别。在 vLLM 中，以类别为键的前缀可防止静默损坏，并将 8-token 回复的 8K 服务时间减半。

    arXiv:2612.41143v1 Announce Type: cross  Abstract: A looped Transformer reuses its layers across $R$ passes per token, writing new keys and values (KV) each pass. As each pass reads earlier KV and forwards its hidden state, even a discarded pass reshapes later writes, coupling how well a policy reads a cache with the cache it builds. Separating roles on frozen Ouro and ARLoop shows strong readers can be poor writers: on Ouro-1.4B (1,280 MMLU-Pro items), half-KV policy 1133 leads 1222 by 4.4 points on Ouro's cache yet trails by 8.0 when each builds its own; on ARLoop, pairing one policy's writes with another's reads beats both, and changes propagate through unread passes into generation and dialogue. Tracing read dependencies gives exact prefill critical paths (linear in prompt length with lookahead), copying bounds, and $2R-3$ prefix classes for $2^R-R-1$ two-slot policies. In vLLM, class-keyed prefixes prevent silent corruption and halve 8K serving time on 8-token replies ($1.04\times
    
[^23]: Deslopper：AI“垃圾文本”去除器

    Deslopper

    [https://arxiv.org/abs/2612.41139](https://arxiv.org/abs/2612.41139)

    本文论证AI“垃圾文本”并非文本的内在属性，而是取决于文本与其预期使用场景惯例之间的错配，因此现有黑盒商业检测工具不可靠，并提出名为Deslopper的去slop方法。

    

    人们广泛观察到，即使大语言模型生成的文本在语义上与人类写作等价，也常常表现出一种诡异的差异。这种生成的文本可能会让不熟悉的读者产生认知过载，难以解读并领会其中的含义（如果有的话）。从业者用"slop"（垃圾文本）一词来粗略描述AI生成文字的这种独特特质。虽然有若干商业工具声称能够检测AI slop，但鉴于其黑盒且不可解释的性质，我们论证并证明这些工具的检测结果有时并不可靠。我们认为此类检测尝试从根本上是有缺陷的，因为slop并非文本的内在属性；相反，slop取决于文本段落与其预期使用场景惯例之间被感知到的错配。例如，诸如“承重”、“来源”、“门控”等术语，在……中很常用（摘要原文在此处截断）。

    arXiv:2612.41139v1 Announce Type: cross  Abstract: It has been widely observed that LLM-generated text, even when semantically equivalent to human writing, often exhibits an uncanny divergence from it. Such generated text could lead to a cognitive overload for an unfamiliar cold reader to decipher and appreciate the meaning (if any) in the generated text. Practitioners use the term \textit{\textbf{slop}} to loosely describe this distinct quality of AI-generated prose. While there are several commercial tools claiming to detect AI slop, given their black-box and non-interpretable nature, we argue and demonstrate that these tools can sometimes be unreliable in their detection. We argue that such detection attempts are fundamentally flawed as slop is not an intrinsic property of a text; rather, slop depends on the perceived mismatch between the passage and the conventions of its intended setting. E.g. same terminology such `load-bearing', `provenance', `gating', etc. that is often used in
    
[^24]: Transformer如何学习语言的语义结构：组合性与内部表示的不变量

    How Transformers Learn the Semantic Structure of Language: Compositionality and Invariants of Internal Representations

    [https://arxiv.org/abs/2612.41131](https://arxiv.org/abs/2612.41131)

    本文通过两个同态映射将语言的语义组合结构（语义单元的形成与复用）与Transformer内部表示的不变量相对应，并给出了下一词元预测训练能够使网络计算再现语言语义操作层级、减小“同态缺陷”的条件。

    

    我们建立了这样的条件：在这些条件下，一个被训练用于预测下一个词元的因果Transformer能够在其计算中再现语言语义操作的层级结构。同一个语义单元可能参与到各种更高阶的模式之中；在网络中，这种关系对应于中间结果的复用。这种对应关系由两个同态来描述：第一个同态将语言表达式的构建与语义单元的形成联系起来，第二个同态将语义单元与Transformer内部表示的不变量联系起来。将语言语义集合的代数与网络函数集合作用的代数相匹配，可以识别出哪些内部结构承载着意义，以及网络如何在后续操作中使用它们。我们建立了在这些条件下此类训练有助于减小同态缺陷的条件，这些条件将复用中间表示的成本优势与……（摘要原文在此处被截断）

    arXiv:2612.41131v1 Announce Type: new  Abstract: We establish conditions under which a causal transformer, trained to predict the next token, reproduces in its computations the hierarchy of semantic operations of a language. The same semantic unit may enter into various patterns of higher order; in the network, this relation corresponds to the reuse of an intermediate result.   This correspondence is described by two homomorphisms: the first relates the construction of linguistic expressions to the formation of semantic units, and the second relates semantic units to invariants of the transformer's internal representations. Matching the algebra of semantic ensembles of the language with the algebra of actions of functional ensembles of the network identifies which internal structures carry meaning and how the network uses them in subsequent operations.   We establish conditions under which such training helps to decrease the homomorphism defect. They relate the cost advantage of reusin
    
[^25]: 微调制造自信的错误：孟加拉语-英语农业问答中的澄清失败

    Fine-Tuning Creates Confident Errors: Clarification Failure in Bengali - English Agricultural Question Answering

    [https://arxiv.org/abs/2612.41120](https://arxiv.org/abs/2612.41120)

    微调显著提升了农业灌溉问答中完整问题的数值准确率，但也使模型在面对信息不完整的问题时自信地虚构缺失输入而非请求澄清；仅向微调数据中加入少量（300个）澄清示例，即可显著提高模型的澄清请求率并减少虚构答案。

    

    微调后的语言模型可能能够准确回答完整的问题，却在缺少必要输入时无法提出澄清请求。我们在孟加拉语和英语的灌溉问答任务中，使用一个受控参考计算器来检验这一区别。四个开放权重模型在3,552个样本上以三个随机种子进行了微调，并在一个包含422个条目的强化测试集上评估，其中362个条目被计分。在116个单作物问题上，±0.1毫米范围内的准确率从基础模型的0.0-3.4%提升至微调后的38.8-69.3%。在68个不完整或含糊的问题上，所有12次标准微调运行在研究分类器下都产生了虚构输入的答案，没有出现正确的澄清请求。加入300个澄清示例后，明确提出的澄清请求提升至29.4-38.2%，虚构输入答案降低至50.0-66.2%（经Holm校正后 p < 0.001）。数值差异并不显著，但等效性也未得到确立。补充提示词……（摘要在此处被截断）

    arXiv:2612.41120v1 Announce Type: new  Abstract: Fine-tuned language models may answer complete questions accurately while failing to request missing inputs. We examine this distinction in Bengali and English irrigation question answering using a controlled reference calculator. Four open-weight models were fine-tuned on 3,552 examples with three seeds and evaluated on a 422-item hardened test set, of which 362 items were scored. Accuracy within $\pm$0.1 mm on 116 single-crop questions increased from 0.0-3.4% in base models to 38.8-69.3% after fine-tuning. On 68 incomplete or ambiguous questions, all 12 standard fine-tuning runs produced invented-input answers under the study classifier, with no correctly specified clarification requests. Adding 300 clarification examples raised named requests to 29.4-38.2% and reduced invented-input answers to 50.0-66.2% (Holm-adjusted p < 0.001). Numerical differences were not significant, but equivalence was not established. A supplementary prompt d
    
[^26]: 用于公平感知随机森林的事后帕累托树选择

    Post-hoc Pareto selection of trees for fairness-aware random forests

    [https://arxiv.org/abs/2612.41119](https://arxiv.org/abs/2612.41119)

    FairFront 将训练好的随机森林中的每棵树按准确性与所选公平性度量排序为帕累托前沿，仅凭一次训练和 1%–7% 的额外计算时间，就能为任意群体公平性度量提供一组可事后选择的森林，且既不需要预测时的敏感属性，也不需要重新训练。

    

    随机森林常被用于做出影响人的决策，此时必须在准确性与群体间公平性之间进行权衡。应采用哪种公平性度量、以及应牺牲多少准确性，往往只有在看到各种可选方案之后才能明确，但大多数公平性方法都会提前固定这些选择，并为每个选择只给出一个模型。FairFront 将训练好的森林中的每一棵树视为候选模型：它对每棵树在准确性与决策者所选的群体公平性度量上进行评分，将树排序为帕累托前沿，并从最靠前的前沿构建更小的森林。只需一次训练，即可获得一组可供选择的森林，适用于任何群体公平性度量，额外计算时间仅为 1% 到 7%。群体阈值方法需要在预测时使用敏感属性，而重加权和 reductions 方法需要重新训练；FairFront 则两者都不需要。我们在五个数据集和七种公平性度量上进行了测试，每个数据集使用 150 个训练-测试划分。所选……（摘要原文在此处截断）

    arXiv:2612.41119v1 Announce Type: cross  Abstract: Random forests support decisions about people, where accuracy must be balanced against fairness between groups. The right fairness measure, and how much accuracy to give up, often become clear only after seeing the options, but most fairness methods fix these choices in advance and give one model for each choice. FairFront treats the trees of a trained forest as candidate models: it scores each tree on accuracy and on a group fairness measure chosen by the decision maker, sorts the trees into Pareto fronts and builds smaller forests from the first fronts. One training run gives a set of forests to choose from, for any group fairness measure, for 1\% to 7\% extra computing time. Group thresholds need the sensitive attribute at prediction time, and reweighing and the reductions approach need a new training run; FairFront needs neither. We tested it on five datasets and seven measures, with 150 train-test splits per dataset. The selected 
    
[^27]: ASD：审计大语言模型裁判在科学基准测试中的源依赖性

    ASD: Auditing Source Dependence in LLM Judges For Scientific Benchmarking

    [https://arxiv.org/abs/2612.41116](https://arxiv.org/abs/2612.41116)

    本文提出ASD两阶段审计方法，通过改变大语言模型裁判证据中的源内容并测量其判定结果的变化，来审计LLM裁判在科学基准评估中究竟是依据答案本身质量还是依据对源论文的访问做出判定。

    

    大语言模型裁判被广泛用于在开放式科学基准上评估AI智能体，因为专家评分的成本过于高昂。这些基准通常由已发表的论文构建，这引发了一个问题：裁判的判定究竟反映的是答案的质量，还是对源论文的获取，因为裁判往往可以查阅相同的文献。这一问题对科学任务尤为关键，因为此类任务中往往不存在源论文或评分标准，裁判只能依赖其他信息，例如相关知识数据库。我们提出了源依赖性审计，这是一个两阶段的流程，通过测量当证据中的源内容发生变化时裁判判定结果的改变程度来衡量源依赖性。ASD首先为每个任务构建相关论文与不相关论文的目录，并将所有论文拆分为按修辞角色标注的段落（段落和主题块）。随后，它在替换……的同时对同一答案进行评判……

    arXiv:2612.41116v1 Announce Type: cross  Abstract: LLM judges are widely used to evaluate AI agents on open-ended scientific benchmarks, where expert grading is prohibitively costly. These benchmarks are often constructed from published papers, which raises the question of whether a verdict reflects the quality of the answer or access to the source paper, since judges can often consult the same literature. This question is critical for scientific tasks, where often no source paper or mark scheme exists and judges must rely only on other information such as relevant knowledge databases. We propose Auditing Source Dependence (ASD), a two-stage pipeline that measures source dependence as the change in a judge's verdict when the source content in its evidence is varied. ASD first builds a catalog of relevant and irrelevant papers for each task and splits all the papers into passages (paragraphs and topic blocks) labeled by rhetorical role. It then judges the same answer while swapping the 
    
[^28]: 面向保结构偏微分方程逼近的上同调感知随机试探空间

    Cohomology-Aware Randomized Trial Spaces for Structure-Preserving PDE Approximation

    [https://arxiv.org/abs/2612.41104](https://arxiv.org/abs/2612.41104)

    本文证明了带微分约束的嵌套试探空间稠密当且仅当恰当分量部分稠密且调和投影满射，量化了恰当—调和耦合造成的最坏情形误差，并提出了一个消除该耦合障碍的上同调感知框架。

    

    试探空间可以精确满足微分约束和规定的边界条件，却仍可能无法逼近某些容许场。考虑具有共同提升的嵌套有限维容许空间 $u_L+L_N$。假设相对恰当值域 $B$ 是闭的，且调和空间 $H$ 是有限维的。我们证明：$\bigcup_N(u_L+L_N)$ 在容许类中稠密，当且仅当 $\bigcup_N(L_N\cap B)$ 在 $B$ 中稠密，且对所有充分大的 $N$ 有 $P_HL_N=H$，其中 $P_H$ 表示到 $H$ 上的正交投影。即使调和投影是满射的，恰当—调和耦合也可能阻碍逼近。当 $P_HL_N=H\ne\{0\}$ 时，用 $L_N$ 逼近单位调和场的最坏情形误差为 $\|Q_N\|/\sqrt{1+\|Q_N\|^2}$，其中 $Q_Ns$ 是与 $s$ 相容的最小范数恰当分量。我们开发了一个上同调感知框架，通过独立的构造消除这种耦合。

    arXiv:2612.41104v1 Announce Type: cross  Abstract: A trial space can satisfy a differential constraint and the prescribed boundary conditions exactly and still fail to approximate some admissible fields. Consider nested finite-dimensional admissible spaces $u_L+L_N$ with a common lift. Suppose the relative exact range $B$ is closed and the harmonic space $H$ is finite-dimensional. We prove that $\bigcup_N(u_L+L_N)$ is dense in the admissible class if and only if $\bigcup_N(L_N\cap B)$ is dense in $B$ and $P_HL_N=H$ for all sufficiently large $N$, where $P_H$ denotes the orthogonal projection onto $H$. Even with a surjective harmonic projection, exact--harmonic coupling may obstruct approximation. When $P_HL_N=H\ne\{0\}$, the worst-case error in approximating unit harmonic fields by $L_N$ is $\|Q_N\|/\sqrt{1+\|Q_N\|^2}$, where $Q_Ns$ is the exact component of least norm compatible with $s$. We develop a cohomology-aware framework that eliminates this coupling through independent constru
    
[^29]: DAIMON：跨化学空间的原子间势与电子耦合的无标签迁移学习

    DAIMON: label-free transfer learning for interatomic potentials and electronic couplings across chemical spaces

    [https://arxiv.org/abs/2612.41086](https://arxiv.org/abs/2612.41086)

    DAIMON是一种数据高效的域自适应框架，通过学习域不变的分子表示实现跨化学空间的无标签迁移学习，在电荷转移积分预测以及分子能量与力预测两项任务上均显著超越现有方法。

    

    机器学习推动了材料科学近期的诸多进展，涵盖从实验表征到计算机模拟性质预测的各个环节。然而，一个关键的局限性在于模型在训练分布之外的外推能力较差。大多数模型是在单一数据集上针对单一任务进行训练的，而少数真正通用的模型则高度复杂且需要海量的训练数据。这种策略对于成熟的材料行之有效，但对于新型材料则会失效，因为新材料的数据稀缺，且其行为可能与已知体系存在显著差异。在此，我们提出了DAIMON（域自适应不变分子可观测网络），这是一个数据高效的框架，它利用域自适应技术来学习域不变的分子表示，从而实现对未见分子的泛化。我们在两个不同的任务上验证了DAIMON的性能：电荷转移积分预测以及分子能量与力预测。在这两项任务中，DAIMON均显著优于……

    arXiv:2612.41086v1 Announce Type: new  Abstract: Machine learning has driven much of the recent progress in materials science, from experimental characterization to in silico property prediction. A key limitation, however, is poor extrapolation beyond the training distribution. Most models are trained for a single task on a single dataset, while the few truly general models are highly complex and require vast training datasets. This strategy works for well-established materials but breaks down for novel ones, where data are scarce and behaviour may differ substantially from known systems. Here we present DAIMON (Domain Adapted Invariant Molecular Observables Network), a data-efficient framework that uses domain adaptation to learn domain-invariant molecular representations, enabling generalization to unseen molecules. We demonstrate DAIMON on two distinct tasks: charge transfer integral prediction and molecular energy and force prediction. In both, DAIMON significantly outperforms the 
    
[^30]: 面向可靠数据驱动电机设计的具有局部自适应预测区间的交叉保形高斯过程回归

    Cross-conformal Gaussian process regression with locally adaptive prediction intervals for reliable data-driven electric motor design

    [https://arxiv.org/abs/2612.41079](https://arxiv.org/abs/2612.41079)

    该论文提出将高斯过程回归与基于CV+的交叉保形预测相结合，并采用高斯过程预测标准差或习得尺度函数进行局部自适应归一化，为数据驱动的电机设计提供了具有分布无关有限样本覆盖率保证的可靠不确定性量化方法。

    

    代理模型在电机设计中替代昂贵的仿真计算，使其预测不确定性成为一个可靠性问题。本工作将高斯过程回归与基于CV+方法的交叉保形预测相结合，包括其jackknife+特化形式，该方法在利用全部数据进行训练和校准的同时，保证了分布无关的有限样本覆盖率。为实现局部自适应的预测区间，非一致性得分通过高斯过程预测标准差或基于嵌套交叉验证残差训练得到的习得尺度函数进行归一化。覆盖率保证适用于两种超参数估计方式：独立于训练数据进行估计（可获得闭式的留一表达式，但需预留部分数据用于调参），或逐折进行估计（仅在折数较少的CV+情形下可处理）。我们证明，对于独立估计的超参数和学生化残差，jackknife+与完整的……（摘要原文在此处截断）

    arXiv:2612.41079v1 Announce Type: cross  Abstract: Surrogate models replace expensive simulations in electric motor design, making their predictive uncertainty a reliability concern. This work combines Gaussian process (GP) regression with cross-conformal prediction based on the CV+ method, including its jackknife+ specialization, which guarantees distribution-free, finite-sample coverage while using all data for training and calibration. For locally adaptive intervals, nonconformity scores are normalized by either the GP predictive standard deviation or a learned scale function trained on nested cross-validation residuals. The coverage guarantee holds for hyperparameters estimated either independently of the training data, which enables closed-form fold-out expressions but reserves part of the data for tuning, or per fold, which is tractable only for CV+ with few folds. We prove that, for independently estimated hyperparameters and studentized residuals, jackknife+ coincides with full
    
[^31]: ForeGuard：面向具身智能体的任务关联预测式多模态安全框架

    ForeGuard: Task-Grounded Predictive Multimodal Safety for Embodied Agents

    [https://arxiv.org/abs/2612.41074](https://arxiv.org/abs/2612.41074)

    ForeGuard提出了一个面向具身智能体的任务关联预测式多模态安全框架，通过动作条件空间查询与目标引导视觉匹配评估提示注入、任务冲突、碰撞和错误停止四类风险，并交替使用世界模型与智能体策略副本预判动作的后续后果。

    

    具身智能体通过反复观察周围环境并采取行动来执行自然语言指令。外部消息可能扭曲智能体对其任务的理解，而每一次动作都会改变智能体接下来所看到和所做的事情。现有的安全防护措施往往忽略了决定各类风险的不同模态之间的独特关系，而基于固定动作序列的预测也忽略了智能体如何响应未来的观察。我们提出了ForeGuard，一个以任务为基准的预测式多模态安全框架。ForeGuard结合了对文本的两种互补视图——动作条件空间查询和目标引导的视觉匹配——来评估提示注入、任务冲突、碰撞和错误停止等风险。为了预判所提议动作的后果，ForeGuard在世界模型（用于预测观察结果）与智能体自身策略的副本（用于选择后续动作）之间交替运行。当前的观察结果决定哪（摘要在此处截断）

    arXiv:2612.41074v1 Announce Type: new  Abstract: Embodied agents follow natural language instructions by repeatedly observing and acting on their surroundings. External messages can distort an agent's interpretation of its task, and each action changes what the agent sees and does next. Existing safeguards often overlook the distinct relationships among modalities that determine each risk. Predictions based on fixed action sequences also miss how agents respond to future observations. We introduce ForeGuard, a task-grounded framework for predictive multimodal safety. ForeGuard combines two complementary views of text, action-conditioned spatial queries, and goal-guided visual matching to assess prompt injection, task conflict, collision, and incorrect stopping. To anticipate the consequences of a proposed action, ForeGuard alternates between a world model that predicts observations and a copy of the agent's own policy that chooses subsequent actions. Current observations determine whic
    
[^32]: DiffraCSP：面向晶体生成与衍射逆问题的异步双流连续流模型

    DiffraCSP: Asynchronous Dual-Stream Flows for Crystal Generation and Diffraction Inversion

    [https://arxiv.org/abs/2612.41067](https://arxiv.org/abs/2612.41067)

    DiffraCSP 提出异步双流连续流框架，无需预先指标化或空间群指定，即可直接从粉末X射线衍射图谱与成分约束重建3D晶体结构，同时支持高速高质量全新晶体生成，在结构恢复率和生成指标上均大幅超越现有基线。

    

    全新晶体生成旨在回答哪些结构有可能形成，而材料发现往往需要知道实际上形成了哪种结构。我们提出了 DiffraCSP，一个将全新生成与基于衍射的结构测定统一起来的连续流框架。其双流 Transformer 可直接从完整的1D粉末X射线衍射（PXRD）图谱和成分约束中重建3D晶体结构，而无需预先的指标化或空间群指定。在元素数目已知且包含未见结构原型的 PXRD-Bench 图谱上，DiffraCSP 在20个候选结构中恢复出51.46%的正确结构，相比之下，仅使用成分信息的模型为11.12%，最强的 PXRD 基线为35.89%。在不使用 PXRD 的情况下，同一模型在 MP-20 数据集上仅用6.4秒就全新生成了1000个晶体，其中42.68%同时满足稳定性、唯一性和新颖性三项标准。DiffraCSP 由此连接了预测性与实验性的材料发现。

    arXiv:2612.41067v1 Announce Type: cross  Abstract: De novo crystal generation asks which structures could form, yet materials discovery often demands knowing which structure actually formed. We present DiffraCSP, a continuous-flow framework that unifies de novo generation with diffraction-based structure determination. Its dual-stream Transformer reconstructs 3D crystal structures directly from full 1D powder X-ray diffraction (PXRD) profiles and compositional constraints, without prior indexing or space-group assignment. On PXRD-Bench profiles with known element counts and unseen structural prototypes, DiffraCSP recovers 51.46% of structures within 20 candidates, compared with 11.12% for a composition-only model and 35.89% for the strongest PXRD baseline. Without PXRD, the same model generates 1,000 crystals de novo on MP-20 in 6.4 seconds, with 42.68% satisfying all three criteria of stability, uniqueness, and novelty. DiffraCSP thus bridges predictive and experimental materials disc
    
[^33]: 几何优先预训练：将环境不变的骨架结构蒸馏到轻量级卷积WiFi CSI编码器中以实现跨环境活动识别

    Geometry-First Pretraining: Distilling Environment-Invariant Skeleton Structure into Lightweight Convolutional WiFi CSI Encoders for Cross-Environment Activity Recognition

    [https://arxiv.org/abs/2612.41064](https://arxiv.org/abs/2612.41064)

    该论文提出“几何优先预训练”方法，通过让轻量级卷积WiFi CSI编码器预训练时回归环境不变的骨架结构描述符，仅需少量标注样本（K=10）即可在跨环境活动识别中相比纯监督学习显著提升准确率，并发现该增益依赖于网络家族而非模型容量。

    

    跨环境部署是WiFi CSI（信道状态信息）感知的核心瓶颈：在MMFi数据集（27个类别、四个环境）上，域内准确率为0.9386，而零样本留一环境法（LODO）骤降至0.2471。通过三种模态的归因分析，研究将失败定位于CSI观测层：动作语义本身是环境不变的（骨架LODO达0.9973，毫米波0.5185，CSI仅0.2471），且两项证伪实验关闭了零标签路线。作为替代方案，论文提出几何优先预训练：让编码器回归以骨盆为参考的骨架描述符，随后冻结编码器，仅在K个标注样本上重新绑定线性读出层。在轻量级卷积学生网络上，配对的五种子实验协议显示，对于预训练阶段见过的目标房间受试者，K=10时准确率达0.419，而纯监督学习仅为0.339（提升8.07±0.20个百分点，5/5种子均有效）；对于不相交的受试者仍有+2.65个百分点的提升。该增益是网络家族范围性的而非容量范围性的：更强的ResNet2D学生网络会逆转该增益（-2.26±0.39个百分点，5/5种子），而Transformer骨干网络的表现（摘要在此处截断）……

    arXiv:2612.41064v1 Announce Type: new  Abstract: Cross-environment deployment is a central WiFi CSI bottleneck: on MMFi (27 categories, four environments), within-domain accuracy is 0.9386 while zero-shot leave-one-environment-out (LODO) collapses to 0.2471. A three-modality attribution localizes the failure to the CSI observation layer: action semantics are environment-invariant (skeleton 0.9973 LODO, mmWave 0.5185, CSI 0.2471), and two falsifications close the zero-label route. Our alternative is geometry-first pretraining: regress pelvis-relative skeleton descriptors, freeze the encoder, rebind a linear readout on K labeled samples. On lightweight convolutional students, a paired five-seed protocol gives 0.419 at K=10 against 0.339 supervised (+8.07+/-0.20 pp, 5/5 seeds) for pretraining-seen target-room subjects; disjoint subjects leave +2.65 pp. The gain is family-scoped, not capacity-scoped: a stronger ResNet2D student reverses it (-2.26+/-0.39 pp, 5/5 seeds), a Transformer backbo
    
[^34]: 寻找具有更优分布的总体：理论与序贯搜索

    Finding a Population Having the Better Distribution: Theory and Sequential Search

    [https://arxiv.org/abs/2612.41060](https://arxiv.org/abs/2612.41060)

    该论文研究在无穷多个总体中寻找更优分布总体的序贯搜索问题，利用 Gittins 指数理论证明“总是抽样当前最可能为好的总体”是最优策略，并证明最优策略永不重新访问已丢弃的总体。

    

    存在无穷多个总体，每个总体要么是“好的”（其观测密度 $f$ 已知），要么是“差的”（其密度 $g$ 已知）。一个未抽样的总体以先验概率 $\alpha$ 为好；已抽样的总体则携带由贝叶斯法则更新的后验概率。在第一个问题中，抽样持续进行直到某个后验概率达到目标阈值 $\delta$，目标是最小化期望抽样次数。通过引入折扣因子并利用 Gittins 指数理论，我们证明了总是抽样当前最有可能为好的总体是最优的，这将 Chandrasekaran 和 Karp 的结果从伯努利情形推广到了任意密度。在第二个问题中，每次抽样成本为 $1$，且可以停止并接受某个总体，若其为好则获得奖励 $R$。在不限制策略重新访问已被丢弃的总体的前提下，我们证明了，从全新开始时，最优策略永不回头：它丢弃后验低于 $\alpha$ 的总体，在 $[\alpha, p^*)$ 区间上继续抽样，并且……

    arXiv:2612.41060v1 Announce Type: cross  Abstract: There are infinitely many populations, each either good with known observation density $f$ or bad with known density $g$. An unsampled population is good with prior probability $\alpha$; sampled populations carry posterior probabilities updated by Bayes' rule. In the first problem, sampling continues until some posterior reaches a target threshold $\delta$, minimizing the expected sample count. By introducing a discount factor and utilizing Gittins-index theory we show it is always optimal to sample a population currently most likely to be good, extending a result of Chandrasekaran and Karp from Bernoulli to arbitrary densities. In the second problem, each sample costs $1$ and one may stop and accept a population, earning reward $R$ if good. Without restricting policies from revisiting discarded populations, we prove that, from a fresh start, an optimal policy never returns: it discards below $\alpha$, samples on $[\alpha, p^*)$, and a
    
[^35]: Nesterov 策略优化

    Nesterov Policy Optimization

    [https://arxiv.org/abs/2612.41057](https://arxiv.org/abs/2612.41057)

    提出Nesterov策略优化（NPO），一种基于策略镜像下降、采用Nesterov更新锚定策略的离策略强化学习算法，可在提升大语言模型任务能力的同时有效保持其通用能力稳定。

    

    基于可验证奖励的强化学习（RL）显著提升了大型语言模型（LLM）的推理能力，然而现实中的离策略训练——其特征包括异步采样、策略陈旧以及训练与推理之间的不匹配——暴露出了提升任务特定能力与保持通用能力（以通用预训练文本上的困惑度衡量）之间的尖锐权衡。在这种情形下，广泛使用的算法（如GRPO及Score Centering变体）表现出严重的不稳定性：任务准确率崩溃，同时通用文本的困惑度大幅漂移。为了在保持通用能力不受损害的同时最大化任务特定的收益，我们提出了Nesterov策略优化（NPO），这是一种由策略镜像下降推导而来的离策略RL算法，其采用经Nesterov更新的锚定策略。该锚定策略利用慢速参数平均来抑制短期漂移，并利用前瞻机制来跟踪当前策略。通过正则化更新……

    arXiv:2612.41057v1 Announce Type: cross  Abstract: Reinforcement learning (RL) with verifiable rewards substantially improves the reasoning ability of large language models (LLMs), yet realistic off-policy training, characterized by asynchronous rollouts, policy staleness, and training-inference mismatch, exposes a sharp trade-off between advancing task-specific capability and preserving general capability (measured by perplexity on general pre-training text). In this regime, widely used algorithms such as GRPO and Score Centering variants suffer severe instability: task accuracy collapses while general-text perplexity drifts substantially. To maximize task-specific gains while keeping general capability intact, we propose Nesterov Policy Optimization (NPO), an off-policy RL algorithm derived from Policy Mirror Descent with a Nesterov-updated anchor policy. This anchor uses slow parameter averaging to damp short-term drift and lookahead to track the current policy. By regularizing upda
    
[^36]: PhysBarrier-WM：无除法多面体控制屏障、无状态对偶抖动与结构保持在线世界模型

    PhysBarrier-WM: Division-Free Polytope Control Barriers, Stateless Antithetic Dithering, and Structure-Preserving Online World Models

    [https://arxiv.org/abs/2612.41052](https://arxiv.org/abs/2612.41052)

    该论文提出PhysBarrier-WM三层控制与安全防护架构，通过无状态对偶抖动消除量化偏差，并在单个Triton内核中实现零除法的多面体离散控制屏障滤波器，比现有QP求解器最快提升三个数量级，实现高频安全的GPU并行机器人控制。

    

    面向富接触操作的GPU并行控制器面临三种相互耦合的失效模式：规划器利用确定性的4位量化阶梯来“幻觉”出奖励；QP滤波器在除法运算和线程束分化下停滞；同时，固定模型的屏障安全防护在接触力旋量变化时会锁死。我们提出PhysBarrier-WM，一个三层控制与安全防护架构。无状态减法对偶抖动无需可变随机数生成器状态即可消除4位偏差。无除法的原始-KKT多面体离散控制屏障滤波器（DCBF）在单个Triton内核中运行，在对40万个经HiGHS审计的多面体测试中实现零除法和零FP64漏报。其运行速度比torch.compile PGD-64快15.03-15.19倍，比GPU IPM QP快11.3倍，比8核C语言OSQP快47.7-171.0倍，比8核HiGHS快835.4-3329.8倍。在ROCm和CUDA平台上，1 kHz图在B=1时保持0.075-0.115毫秒的p99延迟；R=1 FP32控制证实第二和第三层VRA为0.0 MiB。

    arXiv:2612.41052v1 Announce Type: new  Abstract: GPU-parallel controllers for contact-rich manipulation face three coupled failure modes. Planners exploit deterministic 4-bit quantization staircases to hallucinate reward. QP filters stall under divisions and warp divergence. Meanwhile, fixed-model barrier shields lock up when contact wrenches shift.   We present PhysBarrier-WM, a three-layer control and safety-shield architecture. Stateless subtractive antithetic dithering removes 4-bit bias without mutable RNG state. A division-free Primal-KKT polytope discrete control barrier filter (DCBF) runs in one Triton kernel with zero divisions and zero FP64 false negatives across 400,000 HiGHS-audited polytopes. It runs 15.03x-15.19x faster than torch.compile PGD-64, 11.3x faster than GPU IPM QP, 47.7x-171.0x faster than 8-core C OSQP, and 835.4x-3,329.8x faster than 8-core HiGHS. Across ROCm and CUDA, 1 kHz graphs hold 0.075-0.115 ms p99 (B=1); R=1 FP32 controls confirm 0.0 MiB Layer 2+3 VRA
    
[^37]: 基于混合后验的SDE匹配

    SDE Matching with Mixture Posteriors

    [https://arxiv.org/abs/2612.41039](https://arxiv.org/abs/2612.41039)

    该论文将SDE匹配方法扩展至高斯混合后验，通过在当前状态下按职责度加权平均各分量漂移，在保持无需模拟训练的同时，能够更好地处理模糊观测与分支动力学等存在多种潜在解释的情形。

    

    SDE匹配通过利用后验边缘分布的样本来训练隐式随机微分方程，从而避免了代价高昂的后验轨迹模拟。当观测结果存在多种潜在解释，或者在稀疏测量之间状态的演化方式尚不明确时，每个时间点使用单一高斯分布可能具有限制性。我们将SDE匹配扩展到高斯混合分布，并通过在当前状态下使用各分量的职责度对其漂移进行加权平均，保持了无需模拟的训练方式。针对模糊观测和分支动力学的实验展示了混合分布的优势。在Müller-Brown势能面问题上，仅观测端点会使过渡时间存在不确定性，混合分布相比全协方差高斯分布取得了更低的平均测试目标值。在随机Lorenz系统和波尔图出租车数据上联合学习先验与后验的实验中，我们也观察到该目标值上的提升。对生成观测边缘分布的影响……

    arXiv:2612.41039v1 Announce Type: new  Abstract: SDE Matching trains latent stochastic differential equations using samples from the posterior marginals, avoiding expensive simulation of posterior trajectories. A single Gaussian at each time can be restrictive when the observations admit several latent explanations or leave open how the state evolves between sparse measurements. We extend SDE Matching to Gaussian mixtures and retain simulation-free training by averaging the component drifts using their responsibilities at the current state. Experiments with ambiguous observations and branching dynamics illustrate the benefits of mixtures. On M\"uller-Brown, where observing only the endpoints leaves the transition time uncertain, the mixture achieves a lower mean test objective than a full-covariance Gaussian. We also observe gains on this objective in experiments that jointly learn the prior and posterior on stochastic Lorenz and Porto taxi. The effect on generated observation marginal
    
[^38]: 人类与AI：Meta Audiobox的自动化音频美学评分是否与人类感知的音乐复杂度相重叠？——基于流行鼓点模式的研究

    Human vs. AI: Do Automated Audio Aesthetic Scores By Meta Audiobox Overlap with Human Perceived Music Complexity? A Study of Popular Drum Patterns

    [https://arxiv.org/abs/2612.41032](https://arxiv.org/abs/2612.41032)

    Meta Audiobox的自动化音频美学复杂度评分与人类感知的音乐复杂度仅呈微弱且不显著的相关，模型主要依据音符起始点的数量与密度进行评分，而人类的判断则依赖不同的感知维度。

    

    音乐的美学判断正日益受到自动化评估的影响。一个重要问题是，当前的模型是否反映了人类判断背后的感知维度。我们使用来自Lucerne Drum Patterns（LDP）数据集的40个流行音乐鼓点模式，检验了Meta的Audiobox Aesthetics模型产生的四个音乐美学评分（AES），并将模型输出与从220名参与者收集的复杂度判断进行比较（Senn等人，2023）。我们还调查了哪些声学特征影响人类和模型的评估，以及结果在MP3和WAV格式之间是否保持一致。Audiobox的Production Complexity评分与人类复杂度判断之间仅表现出微弱的、不显著的秩相关（rho = +0.29，p = .072，95% CI [-.03, +.55]）。对15个声学特征的相关性分析表明，模型的复杂度评分主要追踪音符起始点的数量和密度（起始点计数：rho = +.59）。相比之下，人类的

    arXiv:2612.41032v1 Announce Type: cross  Abstract: Aesthetic judgment of music is increasingly subjected to automated assessment. An important question is whether current models reflect the perceptual dimensions underlying human judgments. We examine the four Music Aesthetic Scores (AES) produced by Meta's Audiobox Aesthetics model using 40 popular-music drum patterns from the Lucerne Drum Patterns (LDP) set, comparing model outputs with complexity judgments collected from 220 participants (Senn et al., 2023). We also investigate which acoustic features influence human and model assessments and whether results are consistent across MP3 and WAV formats. Audiobox Production Complexity showed a weak, non-significant rank correlation with human complexity judgments (rho = +0.29, p = .072, 95% CI [-.03, +.55]). Correlations involving 15 acoustic features revealed that model complexity scores primarily tracked the number and density of note onsets (onset count: rho = +.59). In contrast, huma
    
[^39]: 面向图神经网络的基于信息的不变性、等变性与表达能力研究

    Information-based Invariance, Equivariance, and Expressivity for Graph Neural Networks

    [https://arxiv.org/abs/2612.41026](https://arxiv.org/abs/2612.41026)

    本文提出图神经网络应对同一信息在非同构图表示中的变化保持不变性/等变性并具备相应表达能力，证明现有GNN架构不满足该性质，并给出一种通用修改方法，在不引入显著开销的情况下实现完美的不变性/等变性与鲁棒的准确率。

    

    图神经网络（GNN）利用图的拓扑结构来学习信息丰富的表示。众所周知，相同的信息常常以非同构的形式被表示。在本文中，我们提出GNN应当对这些变化保持不变性/等变性并具备相应的表达能力。我们引入了GNN关于这些变化的不变性/等变性概念，并证明了当前的GNN架构对这些变化并不具备不变性/等变性。我们提出了一种通用的方法来修改GNN，使其对这些变化具有不变性/等变性。我们还推广了现有的表达能力概念以将这些变化纳入考虑，并研究了不变/等变GNN的表达能力。我们在真实世界图数据上使用多种GNN架构开展的实证研究表明，我们的方法能够在不引入显著开销的情况下，为现有GNN实现完美的不变性/等变性和鲁棒的准确率。

    arXiv:2612.41026v1 Announce Type: cross  Abstract: Graph Neural Networks (GNNs) leverage the topology of graphs to learn informative representations. It is known that the same information is often represented in nonisomorphic forms. In this paper, we postulate that GNNs should be invariant/equivariant and expressive with respect to these variations. We introduce the notions of invariance/equivariance of GNNs with respect to these variations and prove that current GNN architectures are not invariant/equivariant to these variations. We propose a general approach to modify a GNN to make it invariant/equivariant to these variations. We also generalize the current notion of expressivity to consider these variations and investigate the expressivity of the invariant/equivariant GNNs. Our empirical studies using multiple GNN architectures over real-world graphs indicate that our approach achieves perfect invariance/equivariance and robust accuracy for current GNNs without imposing significant 
    
[^40]: 哪些修复本会失败？编码智能体中水印效应的部分识别

    Which Repairs Would Have Failed? Partial Identification of Watermark Effects in Coding Agents

    [https://arxiv.org/abs/2612.41014](https://arxiv.org/abs/2612.41014)

    该论文对编码智能体日志水印对修复结果的因果效应进行部分识别，利用双因果最优传输给出失败风险的尖锐界限，并揭示预测的贝叶斯风险与仅凭基线归因的极小极大遗憾随历史长度呈相反的单调趋势。

    

    水印是嵌入记录中的信号，用于帮助验证其来源或完整性。而为了标记编码智能体的日志而插入的文件读取，同时也会改变智能体所看到的内容。哪些成功的修复在这次读取之后本会失败？我们证明，两种配对运行的方式都能在保持策略不变以及测试结果联合分布规律的同时，将损失分配到互补的成功历史集合上。在平方损失下，基于两次运行进行预测的贝叶斯风险随历史长度不增，而仅基于基线进行归因的极小极大遗憾随历史长度不减。我们通过双因果最优传输，在34个精选的SWE-bench Verified问题上，为612对六步审查策略计算了失败风险的尖锐界限。我们将每一对的结局表固定在其共享随机抽取下的取值。失败风险可能位于该对均值任一侧的历史占基线成功概率的22.45%。

    arXiv:2612.41014v1 Announce Type: new  Abstract: A watermark is a signal embedded in a record to help verify its origin or integrity. A file read inserted to mark a coding agent's log also changes what the agent sees. Which successful repairs would have failed after the read? We show that two ways of pairing runs can preserve both policies and the joint law of test outcomes, yet assign losses to complementary sets of successful histories. Under squared loss, Bayes risk for prediction from both runs is nonincreasing in history length, whereas minimax regret for attribution from the baseline alone is nondecreasing. We compute sharp bounds on failure risk by bicausal optimal transport for 612 pairs of six-step review policies on 34 selected SWE-bench Verified issues. We fix each pair's outcome table at its value under shared random draws. Histories whose failure risk can lie on either side of the pair's mean account for 22.45% of baseline success probability. Requiring a margin of five pe
    
[^41]: 基于保形保证的文本到图像扩散输出高效过滤与选择

    Efficient Filtering and Selection of Text-to-Image Diffusion Outputs with Conformal Guarantees

    [https://arxiv.org/abs/2612.41004](https://arxiv.org/abs/2612.41004)

    该论文提出了一种具有统计保证的方法，通过从扩散模型去噪早期估计中预测最终图像质量，并利用保形校准技术实现生成结果过滤与随机种子选择，在大幅节省计算资源的同时确保保留输出达到用户指定的可靠性水平。

    

    文本到图像（T2I）扩散模型和流模型会花费大量计算来完成生成结果，而这些结果随后可能因质量问题被拒绝。早期的质量预测可以减少这种浪费，但仅凭预测精度无法为保留输出的质量提供统计保证。本文提出了一种具有统计保证的高效过滤与种子选择方法。我们学习从干净图像的早期估计中预测最终图像的质量指标，为每个生成模型和评估指标使用单一预测器，该预测器可在不同任务和用户指定的可靠性水平下重复使用。具体而言，我们开发了两种互补的校准程序：（i）一种“先学习后测试”方法，用于跨提示过滤生成结果并控制“保留结果中的不良率”；（ii）一种保形风险控制方法，用于为每个提示选择随机种子，并保证对最高得分（原文此处截断）……的覆盖保证。

    arXiv:2612.41004v1 Announce Type: cross  Abstract: Text-to-image (T2I) diffusion and flow models spend substantial computation completing generations that may subsequently be rejected based on their quality. Early quality prediction can reduce this waste, but prediction accuracy alone provides no statistical guarantees on the quality of the retained outputs. In this paper, we propose an approach for efficient filtering and seed selection with statistical guarantees. We learn to predict a final-image quality metric from an early estimate of the clean image, using a single predictor per generative model and evaluation metric that can be reused across different tasks and user-specified reliability levels. Specifically, we develop two complementary calibration procedures: (i) a learn-then-test approach for filtering generations across prompts with 'bad-among-kept' rate control, and (ii) a conformal risk control approach for selecting seeds per prompt with guaranteed coverage of a top-scori
    
[^42]: 耦合流匹配中随机采样的修正

    Correcting Stochastic Sampling in Coupled Flow Matching

    [https://arxiv.org/abs/2612.40989](https://arxiv.org/abs/2612.40989)

    该论文发现噪声-数据耦合会破坏流匹配中标准随机采样公式的正确性，并提出了一种无需训练、每个样本仅需额外一次速度评估的修正方法PAIRADD，在耦合瑞士卷和文生图重流模型上显著提升了采样质量（如将FID从54.86降至26.49）。

    

    将噪声与数据进行耦合可以拉直流匹配的路径，然而同样的操作会改变随机采样所需的漂移项。对于从高斯噪声出发的线性插值，我们精确刻画了标准的速度到分数（velocity-to-score）转换何时能够保持流的边缘分布。相对于独立耦合而言，任何配对均方代价的严格降低都会违反这一准则。我们从流的逐尺度矩中推导出一种无需训练的修正方法，并提出了PAIRADD，该方法通过每个样本额外一次的速度评估来估计这一修正。在两个耦合的瑞士卷模型上，PAIRADD恢复了数值分数传输所实现的平方最大均值差异（squared MMD）降低量的72-77%。在一个公开的512×512文生图重流（reflow）模型上，使用257次速度评估，PAIRADD在4,329个联合可见的COCO样本上将FID从54.86降低到26.49。

    arXiv:2612.40989v1 Announce Type: new  Abstract: Coupling noise and data can straighten flow matching paths, yet the same operation changes the drift required for stochastic sampling. For linear interpolation from Gaussian noise, we characterize exactly when the standard velocity-to-score conversion preserves the flow marginals. Any strict reduction in mean squared pairing cost relative to independence violates this criterion. We derive a training-free correction from scale-wise moments of the flow and introduce PAIRADD, which estimates the correction with one extra velocity evaluation per sample. On two coupled Swiss roll models, PAIRADD recovers 72-77% of the reduction in squared maximum mean discrepancy achieved by numerical score transport. On a public 512 \times 512 text-to-image reflow model, PAIRADD reduces FID from 54.86 to 26.49 on 4,329 jointly visible COCO examples using 257 velocity evaluations.
    
[^43]: CPE：面向基于共识的程序选择的可认证部分执行

    CPE: Certified Partial Execution for Consensus-Based Program Selection

    [https://arxiv.org/abs/2612.40978](https://arxiv.org/abs/2612.40978)

    提出可认证部分执行（CPE）方法，通过分区查询与分数上下界认证，在无需执行全部测试的情况下即可保证选出与穷举评估完全一致的程序及完整测试记录，在77个历史开发矩阵上将总查询次数减少超过21.79%。

    

    从语言模型生成的样本中选择一个程序，在生成完成后可能需要数千次程序测试执行。我们提出了可认证部分执行（Certified Partial Execution, CPE），这是一种基于分区的评估器，能够在所有执行结果尚未完全知晓的情况下，确定与穷举评估完全相同的候选程序及其完整测试记录。CPE 接受一个预先规定的共识分数，该分数随通过测试的权重和候选支持度单调不减。基于部分反馈认证技术，CPE 根据已观测到的结果对未完成的候选程序进行分组，在选定的块内查询测试，并对已揭示与未揭示结果组的分数进行上下界约束。在固定执行结果、单调数值评分以及固定的候选索引平局规则下，当未知结果不可能改变被选中的候选程序或其完整记录时，算法即停止。在 77 个历史开发矩阵上，同一 CPE 算法将总查询次数减少了 21.79% 至……（原文摘要在此处截断）

    arXiv:2612.40978v1 Announce Type: cross  Abstract: Selecting a program from language-model samples can require thousands of program-test executions after generation has finished. We introduce Certified Partial Execution (CPE), a partition-based evaluator that can determine the same candidate and complete test record as exhaustive evaluation before all execution outcomes are known. CPE accepts a prescribed consensus score that is nondecreasing in passing-test weight and candidate support. Building on partial-feedback certification, it groups unfinished candidates by their observed outcomes, queries tests within a selected block, and bounds the scores of both revealed and unrevealed result groups. It stops when unknown outcomes cannot change the selected candidate or its complete record, under fixed execution outcomes, monotone numerical scoring, and a fixed candidate-index tie rule. Across 77 historical development matrices, the same CPE algorithm reduces aggregate queries by 21.79% to 
    
[^44]: 卫星-贫困时间差距中有多少是调查噪声？测量并尊重标签噪声上限

    How Much of the Satellite-Poverty Temporal Gap Is Survey Noise? Measuring and Respecting the Label-Noise Ceiling

    [https://arxiv.org/abs/2612.40961](https://arxiv.org/abs/2612.40961)

    该论文提出SANE方法，仅利用公开调查标签估计家庭方差，揭示了抽样噪声是卫星预测贫困变化困难的重要原因（贡献了水平到变化差距的30%），并通过融合调查与卫星估计将MSE降低了12.2%。

    

    卫星图像可以在家庭调查稀少的地区绘制当地财富地图，但预测财富变化——这是项目评估和监测所必需的——则要困难得多。我们证明这种差距很大程度上源于标签本身。每个“地面真值”仅是约20个受访家庭资产指数的平均值，因此对两轮数据进行差分会复合其抽样噪声，而真实信号远弱于此。我们提出了SANE（Survey-Anchored Noise Estimation，基于调查锚定的噪声估计），该方法仅从公开标签估计这种噪声背后的家庭方差，并根据每个集群的调查样本量为深度回归器固定标签噪声方差。估计出的方差给出了任何预测器所能达到的r²的可靠性上界，并通过分解方法将水平到变化差距的30%归因于抽样噪声；此外，融合调查与卫星的估计与匹配位置的后续调查相比，其MSE比调查自身标签低12.2%。我们的基础模型变...

    arXiv:2612.40961v1 Announce Type: cross  Abstract: Satellite imagery can map local wealth where household surveys are sparse, but predicting wealth change, which program evaluation and monitoring require, is much harder. We show that much of this gap lies in the labels. Each "ground truth" averages the asset index of only about 20 surveyed households, so differencing two rounds compounds their sampling noise while the true signal is far weaker. We introduce SANE (Survey-Anchored Noise Estimation), which estimates the household variance behind this noise from public labels alone and fixes a deep regressor's label-noise variance at each cluster's survey sample size. The estimated variance yields a reliability bound on the $r^2$ any predictor can achieve and a decomposition attributing 30% of the level-to-change gap to sampling noise, and fused survey-satellite estimates have 12.2% lower MSE than the survey's own labels against later surveys at matched locations. Our foundation-model vari
    
[^45]: CoLES：一个用于评估LLM后训练中遗忘性与可塑性的持续学习评估套件

    CoLES: A Continual Learning Evaluation Suite for Forgetting and Plasticity in LLM Post-Training

    [https://arxiv.org/abs/2612.40958](https://arxiv.org/abs/2612.40958)

    该论文提出了CoLES——一个涵盖6个异构任务、52万条精选样本的持续学习评估套件，用于系统研究LLM后训练中的遗忘与可塑性，并揭示了序贯全量微调可产生正向后向迁移且优于联合训练、共享LoRA更易遗忘、格式劫持会掩盖保留能力等关键发现。

    

    大语言模型（LLM）在后训练过程中必须持续获取新能力，同时不侵蚀已有能力。然而，当前的持续学习基准通常依赖于有限的训练数据和狭窄的任务形式，使得复杂能力的后训练动态尚未被充分理解。为弥补这一空白，我们提出了CoLES，一个涵盖六个异构任务、包含52万条精选训练样本的持续学习评估套件。基于CoLES，我们研究了四个LLM的遗忘性与可塑性，评估了经典持续学习方法和现代后训练范式。我们的实验得出四个主要发现：(i) 共享LoRA相比全量微调学得更少且遗忘更多；(ii) 序贯全量微调可以产生正向后向迁移，在Qwen3-4B上比联合训练高出1.31分；(iii) “格式劫持”会掩盖被保留的能力，造成表面上的遗忘现象（摘要在此处截断）。

    arXiv:2612.40958v1 Announce Type: cross  Abstract: Large language models (LLMs) must continually acquire new capabilities during post-training without eroding prior ones. However, current continual learning benchmarks often rely on limited training data and narrow task formulations, leaving the post-training dynamics of complex capabilities poorly understood. To bridge this gap, we introduce \textbf{CoLES}, a continual learning evaluation suite spanning six heterogeneous tasks with 520K curated training examples. Building on CoLES, we investigate forgetting and plasticity across four LLMs, evaluating both classical continual learning methods and modern post-training paradigms. Our experiments yield four main findings: (i) shared LoRA learns less and forgets more than full fine-tuning; (ii) sequential full fine-tuning can yield positive backward transfer and outperform joint training by 1.31 points on Qwen3-4B; (iii) \emph{format hijacking} can mask retained capabilities, causing appare
    
[^46]: 利用等变神经网络实现从小分子到蛋白质的DFT级连续介质溶剂化计算

    DFT-level continuum solvation from small molecules to proteins with an equivariant neural network

    [https://arxiv.org/abs/2612.40956](https://arxiv.org/abs/2612.40956)

    本文提出CosMACE等变神经网络，通过学习溶质空腔静电势实现了比DFT参考方法快86倍的连续介质溶剂化计算，可扩展至万原子级蛋白质，并保持COSMO-SAC相平衡与分配系数预测的准确性。

    

    arXiv:2612.40956v1 公告类型： cross 摘要：COSMO-SAC等量子化学溶剂化模型能够从分子结构预测液体混合物的热力学性质，但其对DFT计算的需求限制了可处理分子的数量与规模。我们提出了CosMACE，这是一种等变神经网络，它仅从冻结的MACE-OMol特征中学习溶质空腔上的静电势；随后通过精确求解即可得到屏蔽电荷、σ谱（σ-profile）和介电能。对于一个104原子的多肽，CosMACE比其ωB97M-V/def2-TZVP参考计算快86倍，并且在单块GPU上已可应用于多达10,357个原子的蛋白质。对于多达580个原子的留出测试分子，其σ谱与参考值的差异中位数仅为1–3%，比更廉价DFT级别的结果更接近参考值。COSMO-SAC在CosMACE和DFT计算得到的表面上预测出几乎相同的相平衡，即使使用未包含这些化合物的模型进行训练也是如此。对8,984个分子的辛醇/水分配系数分析揭示了尺寸依赖性（摘要在此处截断）。

    arXiv:2612.40956v1 Announce Type: cross  Abstract: Quantum-chemical solvation models such as COSMO-SAC predict liquid-mixture thermodynamics from molecular structure, but their need for DFT calculations limits the number and size of molecules. We present CosMACE, an equivariant neural network that learns only the electrostatic potential on the solute cavity from frozen MACE-OMol features; an exact solve then gives the screening charges, $\sigma$-profile and dielectric energy. For a 104-atom peptide, CosMACE is 86 times faster than its $\omega$B97M-V/def2-TZVP reference, and on one GPU it has been demonstrated for proteins of up to 10,357 atoms. For held-out molecules of up to 580 atoms, $\sigma$-profiles differ from the reference by 1-3% (median), closer than cheaper DFT levels. COSMO-SAC predicts nearly the same phase equilibria on CosMACE and DFT surfaces, also with a model trained without these compounds. Octanol/water partition coefficients of 8,984 molecules reveal a size-dependen
    
[^47]: CREMA：无需重要性比率或路由器重放的LLM稳定强化学习

    CREMA: Stable RL in LLMs without importance ratios or router replay

    [https://arxiv.org/abs/2612.40955](https://arxiv.org/abs/2612.40955)

    CREMA通过分数中心化REINFORCE结合对训练器EMA参考策略的token级KL惩罚，在不使用重要性比率或路由器重放的情况下实现了LLM强化学习的稳定训练，并证明训练分布会收敛到固定的目标分布。

    

    在LLM强化学习中，训练器与生成器之间的不匹配以及策略过时（staleness）会导致性能损失，甚至常常导致整个RL训练过程完全崩溃。本文研究了在不使用两种常见技巧——重要性比率（importance ratios）和路由器重放（router replay）——的情况下如何稳定RL。我们发现，如果拥有三个不同的策略：训练器、固定的生成器和固定的参考策略，并采用分数中心化以及对固定参考策略的token级KL惩罚进行训练，那么训练后的分布将收敛到一个固定的、已知的目标分布，该分布是通过将参考策略向生成器的动作价值方向倾斜而形成的。基于此，我们提出了该算法的异步变体，其中参考策略由训练器的指数移动平均（EMA）形成，生成器则周期性更新。我们将这一方法命名为CREMA（Score-Centred REINFORCE with KL-to-EMA）。在包含六个系列的Reasoning Gym混合任务上，使用Mistral 5 Nano模型，CREMA训练平稳，在留出集上达到93.2 ± 0.7%的Pass@1准确率（96.7%的训练运行正常终止）……

    arXiv:2612.40955v1 Announce Type: new  Abstract: In LLM RL, trainer/generator mismatch and staleness causes a loss of performance and often complete collapse of RL runs. Here, we investigate how to stabilise RL without two common tricks: importance ratios and router replay. We find that if we have three different policies: trainer, a fixed generator, and a fixed reference, and train using score-centering with a token-level KL penalty to a fixed reference, then the trained distribution converges to a fixed, known target distribution, formed by tilting the reference policy towards the action-value for the generator. We therefore consider an asynchronous variant of this algorithm, in which the reference is formed by an EMA of the trainer, and the generator is updated periodically. We call our recipe CREMA (Score-Centred REINFORCE with KL-to-EMA). On a six-family Reasoning Gym mix with Mistral 5 Nano, CREMA trains smoothly to 93.2 $\pm$ 0.7% held-out Pass@1 (96.7% terminated normally) over
    
[^48]: SherryOmni：一块GPU能带你走多远？面向语音对话的Qwen4参数高效适配

    SherryOmni: How Far Can One GPU Take You? Parameter-Efficient Adaptation of Qwen4 for Spoken Dialogue

    [https://arxiv.org/abs/2612.40932](https://arxiv.org/abs/2612.40932)

    该研究仅在一块GPU上适配1495万个语音接口参数并保持Qwen4-35B-A3B主模型冻结，构建了无需中间转录的端到端语音对话系统SherryOmni 1.0，在BBH等推理基准上取得了接近文本输入水平的成绩。

    

    一个模型能够回答语音形式的推理问题，却会误解“你叫什么名字”这样的简单问句吗？我们在一块RTX PRO 6000 Blackwell GPU上仅适配了1495万个语音接口参数，同时保持先前已适配的Qwen4-35B-A3B模型完全冻结。SherryOmni 1.0无需中间文本转录即可直接处理连续语音，并且只对可见的答案进行语音播报。BF16、FP8和NVFP4三种构建版本共享同一个最终声学检查点，即第1000步的transfer210。在低推理力度设置下，首个BF16版本在原生vLLM-Omni环境中正确回答了BBH基准1000题中的938题、OpenBookQA 455题中的418题，以及MMSU开发集300题中的234题。在另外273个西班牙语银行服务请求上，该模型从语音输入中正确分类了262个，从文本输入中正确分类了263个。在融合之前，在相同权重下保持文本与音频的顺序使BBH正确题数从771提升至933。在另一项匹配对比实验中，NVFP4量化将存储需求降低了54.4%，但其在BBH上的得分为920/1000，略低于BF16的937/1000。短语音的处理仍然较为困难（摘要在此处截断）。

    arXiv:2612.40932v1 Announce Type: cross  Abstract: Can a model answer spoken reasoning questions yet misunderstand "What is your name?" We adapted 14.95 million speech interface parameters on one RTX PRO 6000 Blackwell GPU, keeping a previously adapted Qwen4-35B-A3B frozen. SherryOmni 1.0 processes continuous speech without an intermediate transcript and voices only the visible answer. The BF16, FP8 and NVFP4 builds share the final acoustic checkpoint, transfer210 at step 1,000. At low reasoning effort the first BF16 run answered 938/1,000 BBH, 418/455 OpenBookQA and 234/300 MMSU development questions correctly in native vLLM-Omni. On 273 additional Spanish banking requests, it classified 262 correctly from speech and 263 from text. Before fusion, preserving text and audio order raised BBH from 771 to 933 correct with the same weights. In a separate matched comparison, NVFP4 reduced storage by 54.4% but scored 920/1,000 on BBH versus 937/1,000 for BF16. Short utterances remained diffic
    
[^49]: 用于大语言模型评估的高阶置信区间

    Higher-Order Confidence Intervals for Large Language Model Evaluation

    [https://arxiv.org/abs/2612.40927](https://arxiv.org/abs/2612.40927)

    提出高阶置信区间（HOCI）框架，通过仅在基准问题的小随机子集上重复评估并结合高阶修正，以极低成本量化大语言模型间平均性能差异在评估运行中的波动，实现高效精确的同步置信区间。

    

    大语言模型（LLM）通常在固定基准上进行评估以了解其能力。由于LLM的输出具有随机性，通常需要报告完整基准重复运行间的标准误差来量化这种波动，但这样做成本高昂，且其覆盖误差并未被量化。在本文中，我们提出了高阶置信区间，这是一个原则性的框架，能以极小的成本量化LLM之间平均性能差异在评估运行中的变化程度。具体而言，HOCI仅在基准问题的一个小型随机子集上重复评估，并估计问题内的方差和偏度，通过高阶修正来改进正态近似，从而得到这些差异的同步置信区间。我们证明了每个模型只需 \(O(\sqrt{N})\) 次额外评估即可达到 \(O(N^{-1})\) 的同步覆盖误差。

    arXiv:2612.40927v1 Announce Type: new  Abstract: Large language models (LLMs) are routinely evaluated on fixed benchmarks to understand their capabilities. Since LLM outputs are stochastic, standard errors across repeated runs of the full benchmark are often reported to quantify this variation, but they are costly and their coverage error is not quantified. In this paper, we propose Higher-Order Confidence Intervals (HOCI), a principled framework that quantifies how much the mean performance difference between LLMs varies across evaluation runs, at a small fraction of this cost. Concretely, HOCI repeats the evaluation only on a small random subset of benchmark problems and estimates the within-problem variance and skewness to refine the normal approximation with higher-order corrections, yielding simultaneous confidence intervals for these differences. We show that only \(O(\sqrt{N})\) additional evaluations per model suffice to achieve an \(O(N^{-1})\) simultaneous coverage deficiency
    
[^50]: SAN：基于动态伙伴推理的风格自适应零样本协调

    SAN: Style-Adaptive Zero-Shot Coordination via Dynamic Partner Inference

    [https://arxiv.org/abs/2612.40925](https://arxiv.org/abs/2612.40925)

    提出了首个风格感知的种群训练框架SAN，利用潜在风格推理模块和基于Transformer的选择器动态捕捉并适应人类伙伴策略与风格的演变，从而实现更鲁棒的零样本动态协调。

    

    零样本协调旨在开发能够泛化到未见过的的人类伙伴、且不依赖人类数据的智能体。为实现这一目标，基于种群的训练已成为一种主流范式，它通过自我博弈构建多样化的伙伴池来增强智能体的鲁棒性。然而，在真实世界交互中，人类伙伴往往表现出非平稳的策略和动态的风格切换，现有PBT框架在这种情况下常常失效。为应对这一挑战，我们提出了风格自适应零样本协调（SAN），这是首个专为动态协调设计的风格感知PBT框架。SAN引入了一个潜在风格推理模块来捕捉伙伴行为的时间演化。具体而言，我们采用基于Transformer的选择器，从多样化的策略库中动态激活专门的策略头。为确保高质量训练，我们在种群选择过程中引入了风格约束的效用函数……

    arXiv:2612.40925v1 Announce Type: cross  Abstract: Zero-shot coordination aims to develop agents that can generalize to unseen human partners without relying on human data. To achieve this, Population-Based Training (PBT) has emerged as a prevailing paradigm, which constructs a diverse partner pool via self-play to enhance the agent's robustness. However, existing PBT frameworks often fail in real-world interactions where human partners exhibit non-stationary strategies and dynamic style switching. To address this challenge, we propose Style Adaptive zero-shot coordinatioN (SAN), the first style-aware PBT framework designed for dynamic coordination. SAN incorporates a latent style inference module to capture the temporal evolution of partner behaviors. Specifically, we employ a Transformer-based selector to dynamically activate specialized policy heads from a diverse repertoire. To ensure high-quality training, we introduce a style-constrained utility function during the population see
    
[^51]: 基于结果的强化学习低估了工具使用智能体中核查证据与克制执行罕见禁止行动的价值

    Reinforcement Learning from Outcomes Underpays Checking Evidence and Withholding Rare Forbidden Actions in Tool-Using Agents

    [https://arxiv.org/abs/2612.40924](https://arxiv.org/abs/2612.40924)

    该研究证明了仅基于结果奖励的强化学习会使猜测与核查证据同等有利可图、且罕见的拒绝请求缺乏学习信号，导致工具使用智能体持续出现未经授权的行动，而通过重放工具调用识别有信息量的核查行为并将其插入训练回合可有效缓解这一问题。

    

    受工具使用智能体未经许可擅自行动的报道启发，我们研究了为什么即使训练只奖励合规结果，这类失败仍可能持续存在。在成对模拟中，其中一个记录决定智能体是执行行动还是寻求批准，我们证明了对被拒绝请求的违规率至少等于未经核查就成功完成的授权请求的比例。然而，正确猜测所获得的奖励与基于证据的决策一样多，而罕见的拒绝给智能体提供了很少的学习何时停止的机会。在两种条件下重放相同的工具调用，可以识别出有信息量的核查行为，我们可以奖励这些行为或将它们插入到其他训练回合中。在DojoGrant上，经过调优的组相对策略优化（GRPO）的32次运行中有8次未能持续进行核查，而当我们插入来自同类回合的核查行为后，则没有出现此类情况。将训练中被拒绝请求的比例从一半降至0.05，在跨4个月的所有5种设置中都提高了违规风险。

    arXiv:2612.40924v1 Announce Type: cross  Abstract: Motivated by reports of tool-using agents acting without permission, we study why such failures can persist even when training rewards only compliant outcomes. In paired simulations where one record determines whether to act or seek approval, we prove that the violation rate on denied requests is at least the fraction of authorized requests completed successfully without checking. Yet a correct guess earns as much as a decision based on evidence, and rare denials give the agent few opportunities to learn when to stop. Replaying the same tool calls under both conditions identifies informative checks that we can reward or insert into other training episodes. On DojoGrant, 8/32 runs of tuned Group Relative Policy Optimization (GRPO) failed to check consistently, compared with none when we inserted checks from peer episodes. Reducing the share of denied training requests from half to 0.05 raised violation risk in all 5 settings across 4 mo
    
[^52]: 通过动作级行为策略优化实现方差缩减的后训练

    Variance-Reduced Post-Training via Action-Level Behavior Policy Optimization

    [https://arxiv.org/abs/2612.40903](https://arxiv.org/abs/2612.40903)

    该论文提出动作级行为策略优化框架，通过在每个在策略状态下将行为策略优化为动作级提议分布，以闭式形式最小化策略梯度方差中可控的动作项，从而在保持在策略状态分布的同时实现方差缩减的后训练。

    

    策略梯度方法可能存在高方差问题，这限制了其样本效率。现有的方差缩减技术大多集中于固定采样策略下的估计器设计。与此不同，我们探究动作采样分布本身——通常默认保持在在策略状态——是否可以被优化以降低策略梯度方差。我们证明，即使状态分布保持在在策略状态，这一默认设置实际上并非方差最优。为了利用这一发现，我们提出了动作级行为策略优化，这是一个将在每个在策略状态下的行为策略视为动作级提议分布的框架，同时保持状态分布本身为在策略。对于一步重要性采样策略梯度估计器，我们将其方差精确分解为一个不可约减的状态项和一个可控的动作项，并证明后者可以通过 AL-BPO 以闭式形式最小化。在示例场景中（摘要在此处被截断）。

    arXiv:2612.40903v1 Announce Type: cross  Abstract: Policy gradient methods may suffer from high variance, which limits their sample efficiency. Existing variance-reduction techniques largely focus on estimator design under a fixed sampling policy. In contrast, we ask whether the action-sampling distribution itself, often left at the on-policy default, can be optimized to reduce policy gradient variance. We show that this default is in fact not variance-optimal even when the state distribution is held on-policy. To exploit this, we introduce Action-Level Behavior Policy Optimization (AL-BPO), a framework that treats the behavior policy as an action-level proposal distribution at each on-policy state, while keeping the state distribution itself on-policy. For a one-step importance-sampled policy gradient estimator, we sharply decompose its variance into an irreducible state term and a controllable action term, and show that the latter can be minimized in closed form via AL-BPO. Under exa
    
[^53]: 智能需要多少比特？连接比特平面算术、Fisher注水与决策翻转的三项第一性原理定律

    How Many Bits Does Intelligence Need? A Three-Term First-Principles Law Connecting Bit-Plane Arithmetic, Fisher Water-Filling, and Decision Flips

    [https://arxiv.org/abs/2612.40897](https://arxiv.org/abs/2612.40897)

    该论文通过结合性定点整数累加将计算漂移与表示损失解耦，并推导出一个统一编码效率、Fisher曲率注水与决策翻转容差的封闭形式三项第一性原理定律，给出低比特LLM量化所需最小平均比特宽度的解析表达式。

    

    低比特LLM量化面临两个相互混淆的障碍：非结合性的浮点累加会在不同批大小、并行切分和硬件之间产生漂移；同时，总体准确率掩盖了逐样本的决策翻转——即使 |ΔAcc| < 1 个百分点，仍有5%–15%的样本决策发生翻转。我们通过在列式、无空洞的Radix-16 INT4比特平面上采用结合性定点整数累加（Q32，KL_compute = 0），将计算漂移与表示损失解耦，并推导出一个封闭形式的三项主定律，用于确定将正确性翻转限制在ε以内的最小平均比特宽度 b*(M, ε)：b*(M, ε) = (1/2) log_2 C_fmt + (1/2) log_2(N λ̃(M)) + log_2(κ_corr(M) / ε)。该定律统一了：(i) 编码效率 C_fmt（在单切片高斯分布上，FP4_E2M1 领先 INT4 0.8–3.3 dB；而无空洞的双切片 INT4 比双切片 FP4 高 +4.8–12.3 dB，比有空洞的对称 INT4 高 +1.1–3.1 dB）；(ii) Fisher曲率 λ̃(M) 与零拷贝 S 上的KKT注水机制……

    arXiv:2612.40897v1 Announce Type: cross  Abstract: Low-bit LLM quantization faces two confounded obstacles: non-associative floating-point accumulation drifts across batch sizes, parallel splits, and hardware, while aggregate accuracy masks 5%--15% per-sample decision flips even when |Delta Acc| < 1 pp. We decouple computation drift from representation loss via associative fixed-point integer accumulation (Q32, KL_compute = 0) over columnar, hole-free Radix-16 INT4 bit-planes, deriving a closed-form Three-Term Master Law for the minimum average bit-width b*(M, eps) bounding correctness flips by eps: b*(M, eps) = (1/2) log_2 C_fmt + (1/2) log_2(N \tilde{\lambda}(M)) + log_2(\kappa_corr(M) / eps). This unifies: (i) encoding efficiency C_fmt (FP4_E2M1 leads INT4 by 0.8--3.3 dB on 1-slice Gaussians, whereas hole-free 2-slice INT4 beats 2-slice FP4 by +4.8--12.3 dB and holey symmetric INT4 by +1.1--3.1 dB); (ii) Fisher curvature \tilde{\lambda}(M) with KKT water-filling over zero-copy S in 
    
[^54]: 数字第谷：通过主动望远镜观测对AI科学发现能力进行基准测试

    Digital Tycho: Benchmarking scientific discovery by AI through active telescope observations

    [https://arxiv.org/abs/2612.40894](https://arxiv.org/abs/2612.40894)

    该论文提出“数字第谷”基准，要求AI智能体自主选择望远镜观测的时间、地点、指向和放大倍率来观测修改版太阳系，并推断轴倾角、相对质量和引力定律，以评测AI的主动式科学发现能力；结果表明19种智能体配置得分差异悬殊（17.84至87.45），且仅有少数智能体能够识别出力的函数形式。

    

    行星轨迹表隐藏了科学发现工作中的大量内容：决定追踪什么目标以及如何测量其运动。数字第谷要求AI智能体从一颗自转的行星上观测经过修改的太阳系。智能体需要自行选择每次曝光的观测条件（时间、观测地点、指向和放大倍率），并推断出轴倾角、相对质量以及引力定律。在十个固定系统上，一个由人类引导的智能体经过五次提交，得分从79提升至97（满分100）。由此得出两点经验：一幅图像可能仅仅只是确认了目标已经居中，而视差需要通过在两个地点同时指向观测并结合数据才能获得；要排除某个竞争性定律所需的精度，取决于各定律在所选观测条件下预测结果之间的分歧程度。在一项独立的随机化评估中，19种智能体配置的平均得分介于17.84到87.45之间。只有三个配置在识别力的函数形式方面获得了分数。智能体仍然难以找到熟悉的（原文在此处截断）……

    arXiv:2612.40894v1 Announce Type: new  Abstract: A table of planetary trajectories hides much of the work of discovery: deciding what to follow and how to measure its motion. Digital Tycho asks AI agents to observe modified solar systems from a rotating planet. Agents choose the context of each exposure (time, site, pointing and magnification) and infer axial tilt, relative masses and the law of attraction. A human-guided agent improved from 79 to 97 out of 100 over five submissions on ten fixed systems. Two lessons emerged. An image may simply confirm that a target is centred. The parallax then comes from combining simultaneous pointings at two sites. The precision needed to reject a rival law depends on how far the predictions diverge in the chosen context. In a separate randomized evaluation, mean scores for 19 agent configurations ranged from 17.84 to 87.45. Only three earned any credit for identifying the functional form of the force. Agents still struggle to find where familiar p
    
[^55]: 从轨迹几何预测思维链的正确性

    Predicting Chain-of-Thought Correctness from Trajectory Geometry

    [https://arxiv.org/abs/2612.40886](https://arxiv.org/abs/2612.40886)

    论文提出用思维链轨迹的几何特征（如迁移能量、语义漂移、路径熵等）来预测推理答案的正确性，其平衡准确率达0.754，显著优于仅使用长度或句子嵌入的方法。

    

    我们探究思维链（CoT）轨迹的几何特征——即其在语义空间中的运动方式（超越其原始长度之外的信息）——能否预测其最终答案是否正确，以及这种预测在实际中是否有用。基于五个语言模型在FOLIO、GSM8K和PrOntoQA数据集上生成的2,800条轨迹，我们提取了可解释的轨迹特征（迁移能量、路径熵、语义漂移、迂回性、话语图谱以及方向敏感漂移），并据此预测每条轨迹的正确性。在按问题分组的交叉验证下，这些特征达到了0.754的平衡准确率（95%置信区间[0.735, 0.767]），相比之下，仅使用长度为0.589，句子嵌入分类器为0.711，仅使用模型身份为0.677，且在聚类配对自助法检验下，其相对长度和嵌入的优势均显著（p < 0.001）。我们的核心发现在于信号究竟由什么承载：在仅打乱句子顺序的模型内消融实验中，序列模型损失（摘要在此处被截断）

    arXiv:2612.40886v1 Announce Type: new  Abstract: We ask whether the geometry of a chain-of-thought (CoT) trace, meaning how it moves through semantic space beyond its raw length, predicts whether its final answer is correct, and whether that prediction is useful in practice. Across 2,800 traces from five language models on FOLIO, GSM8K, and PrOntoQA, we extract interpretable trajectory features (transition energy, path entropy, semantic drift, loopiness, discourse-graph spectra, and direction-sensitive drift) and predict per-trace correctness. Under problem-grouped cross-validation, these features reach 0.754 balanced accuracy (95% CI [0.735, 0.767]), against 0.589 for length alone, 0.711 for a sentence-embedding classifier, and 0.677 for model identity alone, with margins over length and embedding significant under a clustered paired bootstrap (p < 0.001). Our central finding is what carries the signal. In a within-model ablation that shuffles only sentence order, a sequence model los
    
[^56]: CISE：将时间序列异常检测视为受约束的初始状态估计

    CISE: Time Series Anomaly Detection as Constrained Initial State Estimation

    [https://arxiv.org/abs/2612.40863](https://arxiv.org/abs/2612.40863)

    该论文提出CISE方法，将时间序列异常检测重新定义为受约束的初始状态估计问题，通过检验是否存在一个满足正常状态约束的单一初始状态能在共享动力学下解释整个观测窗口来识别异常，从而克服了传统方法中正常轨迹差异大而异常轨迹重构误差小的缺陷。

    

    时间序列异常检测的一个核心问题是如何定义异常。现有方法通常通过轨迹距离、预测误差或重构误差将异常定义为对正常行为模式的偏离；然而，正常轨迹在不同运行批次之间往往存在显著差异，而异常轨迹却可能仍产生较小的重构误差。我们观察到，同一系统在不同初始状态和运行工况下的轨迹虽然波形各异，但遵循共同的动力学规律。基于这一观察，我们提出了 CISE（受约束初始状态估计，Constrained Initial State Estimation），这是一种无监督异常检测方法，它检验在共享动力学下，一个满足正常状态约束的单一初始状态能否同时解释整个观测窗口。在几何上，我们将轨迹拟合残差正交分解为外部子空间分量和内部子空间分量，用以衡量偏离……

    arXiv:2612.40863v1 Announce Type: new  Abstract: A central problem in time series anomaly detection is how to define an anomaly. Existing methods typically define anomalies as deviations from normal behavioral patterns via trajectory distances, prediction errors, or reconstruction errors; however, normal trajectories often differ substantially across runs, whereas anomalous trajectories may still incur small reconstruction errors. We observe that trajectories of the same system under varying initial states and operating regimes differ in waveform yet obey shared dynamical laws. Based on this observation, we propose CISE (Constrained Initial State Estimation), an unsupervised anomaly detection method that tests whether a single initial state satisfying normal state constraints can simultaneously explain an entire observation window under shared dynamics. Geometrically, we orthogonally decompose the trajectory fitting residual into exterior and interior subspace components measuring depa
    
[^57]: 利用损坏先验处理表格中的数值属性噪声

    Handling Numeric Attribute Noise in Tables with a Corruption Prior

    [https://arxiv.org/abs/2612.40854](https://arxiv.org/abs/2612.40854)

    该论文提出CellPFN方法，通过学习干净表格与损坏过程的显式先验，用仅在合成表格上训练的网络以上下文方式检测真实表格中数值单元格的属性噪声，在53个测试表格上平均优于十四个不具备此类先验的参考方法。

    

    在处理真实表格时，很难事先知道损坏的数值单元格是什么样的。错误值可能是极端值，但也可能是与该行其余部分相矛盾的看似合理的值。在这项工作中，我们提出了一种方法，通过基于干净表格和损坏过程的显式先验来学习检测数值单元格中的属性噪声。一个仅在合成表格上训练的网络近似每个单元格被损坏的后验概率，并以上下文方式应用于新表格，无需拟合。我们考虑了53个测试表格、三组注入机制以及十四个不具备此类先验的参考方法。我们提出的CellPFN在平均水平上优于所有这些方法。在没有各机制族参与训练的网络实验表明，孤立的极端值在很大程度上可以从先验的其余部分迁移，而小扰动、偏移、饱和值以及从其他行复制的值则必须……

    arXiv:2612.40854v1 Announce Type: cross  Abstract: When dealing with real tables, it is difficult to know in advance what a corrupted numeric cell looks like. An erroneous value may be extreme, but it may also be a plausible value that contradicts the rest of its row. In this work, we present an approach that learns to detect attribute noise in numeric cells from an explicit prior over clean tables and corruption processes. A network trained only on synthetic tables approximates the posterior probability that each cell is corrupted, and it is applied to a new table in context, without fitting. We consider 53 test tables, three groups of injected mechanisms and fourteen reference methods without such a prior. The proposal, CellPFN, outperforms all of them on average. Networks trained without each family of mechanisms show that isolated extreme values largely transfer from the rest of the prior, whereas small perturbations, shifts, saturated values and values copied from other rows must 
    
[^58]: 深度胜过广度：重新思考自监督学习的数据策划

    Depth beats Breadth: Rethinking Data Curation for SSL

    [https://arxiv.org/abs/2612.40846](https://arxiv.org/abs/2612.40846)

    该论文的核心发现是自监督学习的数据策划应“重深度、轻广度”——在覆盖领域粗粒度区域后，用固定图像预算将更多样本集中于更少的概念，可同时提升下游任务性能和泛化能力，且该结论在四种 SSL 架构上均一致成立。

    

    自监督学习（SSL）模型已展现出强大的泛化能力，然而在特定目标领域进行预训练仍能带来显著的域内收益。为此，当前的数据策划实践通常旨在覆盖尽可能多的概念并使其保持均衡。在这项工作中，我们证明：一旦覆盖了某个领域的粗粒度区域，在更少的概念上使用每个概念更多的不同样本进行训练，可以同时提升下游性能和泛化能力。我们利用 iNaturalist 2024 和 ImageNet-21K-P 在数据集组成上进行了受控实验，并借助它们的层级类别标签来估计概念之间的接近程度。在四种 SSL 架构（DINOv3、VISReg、iBOT 和 MAE）上，我们一致观察到：在固定图像预算下将更多样本分配给更少的概念时，模型在域内数据、训练中被排除的概念以及邻近的自然图像数据集上均有性能提升，而在较远的域外（摘要在此处截断）……

    arXiv:2612.40846v1 Announce Type: cross  Abstract: Self-supervised learning (SSL) models have demonstrated strong generalization capabilities, yet pre-training in specific target domains still yields considerable in-domain gains. To this end, current data curation practices often aim to cover as many concepts as possible and to balance them. In this work, we show that, once the coarse regions of a domain are covered, training on fewer concepts with more distinct samples per concept improves both downstream performance and generalization. We conduct controlled experiments on dataset composition using iNaturalist 2024 and ImageNet-21K-P, leveraging their hierarchical class labels to estimate concept proximity. Across four SSL architectures (DINOv3, VISReg, iBOT, and MAE), we consistently observe improvements when allocating more samples to fewer concepts at a fixed image budget, in-domain, on concepts left out of the training data, and on nearby natural image datasets, while on far out-o
    
[^59]: 预测异常分数而非信号：用于多元时间序列异常预测的异常未来分数

    Predicting Anomaly Scores, Not Signals: Anomaly Future Score for Multivariate Time Series Anomaly Prediction

    [https://arxiv.org/abs/2612.40842](https://arxiv.org/abs/2612.40842)

    提出异常未来分数（AFS）方法，通过直接预测未来异常分数而非信号值，结合状态检测器与预测检测器的分数，在十五个数据集上无需标签或合成异常即取得最佳异常预测性能。

    

    时间序列异常预测从多元信号的近期历史中估计未来每一步出现异常的可能性。大多数无监督方法通过预测信号的未来值并由此推导风险，而不测量系统当前是否已经表现异常。然而，在用于比较这些方法的基准测试中，大多数异常步骤属于已经开始的异常，并且没有任何方法与保持检测器当前分数这一简单基线进行比较过。在这项工作中，我们提出了异常未来分数，它直接预测未来的异常分数。AFS 将拟合到训练数据的两个状态检测器的预测分数与预测检测器期望得到的分数相加，无需标签或合成异常。在十五个数据集上，AFS 在十二种方法中获得了 VUS-ROC 和逐点 AUC-ROC 的最佳平均排名。将期望的预测分数添加到标准化……

    arXiv:2612.40842v1 Announce Type: cross  Abstract: Time series anomaly prediction estimates, from the recent history of a multivariate signal, how likely each future step is to be anomalous. Most unsupervised methods forecast the future values of the signal and derive the risk from them, without measuring whether the system is already behaving abnormally. However, in the benchmarks used to compare them, most anomalous steps belong to an anomaly that has already started, and no method has been compared with holding the current score of a detector. In this work, we present the Anomaly Future Score (AFS), which predicts the future anomaly score directly. AFS adds the forecast scores of two state detectors fitted to the training data and the score expected from a forecasting detector, without labels or synthetic anomalies. On fifteen datasets, AFS obtains the best average rank among twelve methods in VUS-ROC and point-wise AUC-ROC. Adding the expected forecasting score to the standardised 
    
[^60]: 解释的谱理论：连接SHAP值与形式化解释

    A Spectral Theory of Explanations: Connecting SHAP Values with Formal Explanations

    [https://arxiv.org/abs/2612.40833](https://arxiv.org/abs/2612.40833)

    该论文构建了一个统一的谱理论框架，通过傅里叶分析将SHAP值与溯因解释等形式化解释概念联系起来，揭示其分歧源于对相同谱项的不同组合方式，并为无关特征的SHAP值给出了界（对决策树和多数投票树集成具有维度无关保证）。

    

    近期的研究工作推导出了SHAP值的闭式表达式，其基于布尔函数的Walsh-Hadamard表示。受这一联系的启发，我们开发了一个统一的谱框架，用于比较以根本不同方式定义的各类解释概念，包括SHAP值、溯因解释以及形式化特征无关性。我们将布尔分类器表示为符号函数，并利用其傅里叶展开以一门共同的语言来表达这些概念；在全文中，SHAP指在均匀背景分布下的干预式SHAP。这一框架揭示了它们的分歧源于组合相同谱项的不同方式：SHAP按交互的阶数重新加权，而无关性则由精确相消所主导。该框架给出了无关特征的SHAP值的界，并为决策树和多数投票树集成提供了与维度无关的保证。我们进一步表明……（原文摘要在此处截断）

    arXiv:2612.40833v1 Announce Type: new  Abstract: Recent work has derived a closed-form expression for SHAP values in terms of the Walsh-Hadamard representation of Boolean functions. Motivated by this connection, we develop a unified spectral framework for comparing explanation notions defined in fundamentally different ways, including SHAP values, abductive explanations, and formal feature irrelevance. We represent Boolean classifiers as sign functions and use their Fourier expansions to express these notions in a common language; throughout, SHAP denotes interventional SHAP under a uniform background distribution. This reveals that their disagreement arises from different ways of combining the same spectral terms: SHAP reweights interactions by their order, whereas irrelevance is governed by exact cancellations. The framework yields bounds on the SHAP value of an irrelevant feature, with dimension-free guarantees for decision trees and majority-vote tree ensembles. We further show tha
    
[^61]: 适应强滚动时域四足机器人爬楼梯策略：动作选择、动力学辨识、跟踪补偿与能力保持

    Adapting Strong Receding-Horizon Quadruped Stair Policies: Action Selection, Dynamics Identification, Tracking Compensation, and Capability Retention

    [https://arxiv.org/abs/2612.40820](https://arxiv.org/abs/2612.40820)

    该论文在50Hz执行受限控制栈上提出接触前动作选择、递归在线动力学辨识、关节跟踪误差超前补偿和带名义锚定的低秩权重可塑性四种适应机制，将四足机器人爬楼梯策略在未见任务上的完成率从59.38%提升至89.94%，同时保持原有能力。

    

    在严格的生存约束条件下，如何将强滚动时域四足机器人爬楼梯策略适应到分布外的物理扰动，同时不削弱其先前的能力，这一问题尚未解决。通过对十二自由度四足机器人进行超过180万次仿真测试，涵盖两个不相交的队列（八源无条件固定源队列和十六源动力学条件化队列），我们在同一个50 Hz执行受限的控制栈上分离出四种适应机制：接触前动作选择、通过学习的局部仿射响应模型实现的递归在线动力学辨识、执行器层面的关节跟踪误差超前补偿，以及带名义锚定的低秩权重可塑性。在先前的源楼梯上，结构化短时域重规划将未见任务的完成率从59.38%提升至89.94%（提升30.57个百分点），而36,792个反事实分支实验表明因果性的接触前选择在未见几何结构上会失效。

    arXiv:2612.40820v1 Announce Type: cross  Abstract: Adapting a strong receding-horizon quadruped stair-climbing policy to out-of-distribution physical perturbations without eroding prior capability remains unresolved under strict survival contracts. Across more than 1.8 million simulated rollouts on a twelve-degree-of-freedom quadruped over two disjoint cohorts (an eight-source unconditioned fixed-source cohort and a sixteen-source dynamics-conditioned cohort), we isolate four adaptation mechanisms on one 50 Hz execution-constrained control stack: pre-contact action selection, recursive online dynamics identification via a learned local affine response model, actuation-level joint tracking-error lead compensation, and low-rank weight plasticity with nominal anchoring. On prior source stairs, structured short-horizon replanning lifts unseen completion from 59.38% to 89.94% (+30.57 pp), whereas 36,792 counterfactual branches show causal pre-contact selection fails across unseen geometries
    
[^62]: 自我变换的数学理论：物理系统中的生存与可再生自我修正

    A Mathematical Theory of Self-Transformation: Survival and Renewable Self-Revision in Physical Systems

    [https://arxiv.org/abs/2612.40819](https://arxiv.org/abs/2612.40819)

    该论文为能够自我更换关键部件的物理系统建立了数学理论，证明当储备平均收支平衡且满足两个判据时，维持持续服务的对数概率损失随容量的平方成反比衰减。

    

    一个系统可以更换某个关键部件并继续运转，却可能耗尽再次更换所需的资源。“为下一次变更持续保持就绪”这一要求会如何影响持续服务的概率？我们研究了具有有界、有序转移并可使用足额资金储备的有限不可约马尔可夫系统。在由有限指数倾斜选定的修正速率下，我们比较了有存储约束与无存储约束两种情形下的服务表现。两个判据决定了单次操作的对数概率损失能否随容量的增长而趋于消失，且允许容量依赖于速率容差。当两个判据均成立，并且至少有一个继承下来的储备在平均意义上收支平衡、却又允许任意大的提取（亏空）时，主导损失与容量的平方成反比——即使在每个固定容量下将容差趋于零也是如此。其系数取决于资源使用与修正如何共同波动，以及储备再补充区域……（原文摘要在此处截断，内容不完整）

    arXiv:2612.40819v1 Announce Type: cross  Abstract: A system can replace a vital component and keep working, yet exhaust the resources needed to replace it again. How does the requirement to remain ready for another change affect the probability of continued service? We study finite irreducible Markov systems with bounded, ordered transfers and access to fully funded reserves. At a revision rate selected by a finite exponential tilt, we compare service with and without storage constraints. Two tests determine whether the loss in log probability per operation can vanish as capacity grows, allowing the capacity to depend on the rate tolerance. When both tests hold and at least one inherited reserve balances on average but admits arbitrarily large drawdowns, the leading loss is inversely proportional to the square of capacity, even when we send the tolerance to zero at each fixed capacity. Its coefficient depends on how resource use and revision fluctuate together and on the region of rese
    
[^63]: 多层MCMC的估计器感知残差输运耦合

    Estimator-Aware Residual Transport Couplings for Multilevel MCMC

    [https://arxiv.org/abs/2612.40816](https://arxiv.org/abs/2612.40816)

    该论文提出面向多层MCMC的估计器感知残差输运耦合方法，基于离散化尺度残差微分同胚推导出KL/χ²散度与IMH/SNIS方差的领先阶展开，揭示分布拟合与估计器方差服从不同规律，并证明SNIS与加性Stein控制变量在一阶意义上等价，从而在相邻层级差异较大时仍保持耦合稳健性。

    

    多层马尔可夫链蒙特卡洛（ML-MCMC）通过耦合相邻层级的后验分布 $\pi_{\ell-1}$ 与 $\pi_\ell$ 来加速跨昂贵似然层次结构的贝叶斯推断，但当相邻层级差异较大时，经典耦合方法会退化。我们分析了在嵌套空间 $\mathbb{R}^{d_\ell}$ 上、以网格尺度 $\varepsilon_\ell = h_\ell^s$ 缩放的残差微分同胚 $T_\ell = \mathrm{Id} + \varepsilon_\ell g$，推导了 Kullback–Leibler（KL）散度与 Pearson $\chi^2$ 散度，以及独立 Metropolis–Hastings（IMH）和自归一化重要性采样（SNIS）方差的领先阶展开。分布拟合与估计器方差遵循不同的规律：对于 SNIS，领先阶影响函数通过一个作用于中心化观测量与 $g$ 乘积的粗网格 Stein 算子来移动恒等估计器，从而与加性 Stein 控制变量建立了一阶等价性，并同时给出构造性的 $O(\varepsilon\ldots$（原文摘要在此处截断）

    arXiv:2612.40816v1 Announce Type: cross  Abstract: Multilevel Markov chain Monte Carlo (ML-MCMC) accelerates Bayesian inference across expensive likelihood hierarchies by coupling consecutive posteriors $\pi_{\ell-1}$ and $\pi_\ell$, yet classical couplings degrade when adjacent levels separate. We analyze discretization-scaled residual diffeomorphisms $T_\ell = \Id + \varepsilon_\ell g$ with mesh scale $\varepsilon_\ell = h_\ell^s$ on nested spaces $\R^{d_\ell}$, deriving leading-order expansions for Kullback--Leibler (KL) and Pearson $\chi^2$ divergences alongside independent Metropolis--Hastings (IMH) and self-normalized importance sampling (SNIS) variances. Distributional fit and estimator variance obey distinct laws: for SNIS, the leading-order influence function shifts the identity estimator by a coarse Stein operator applied to the centered observable times $g$, establishing first-order equivalence with additive Stein control variates while yielding both constructive $O(\varepsi
    
[^64]: 基于核平方和的无交叉预测区间

    Non-crossing prediction intervals with kernel sum-of-squares

    [https://arxiv.org/abs/2612.40814](https://arxiv.org/abs/2612.40814)

    该论文提出了一个基于核平方和的框架，从设计上保证预测区间不交叉，将软正则化与硬约束学习问题统一形式化为可通过凹凸过程求解的凸差分规划，并证明了收敛性及样本外覆盖保证。

    

    预测区间应在期望的水平上覆盖响应，同时尽可能保持狭窄。现有方法要么通过松弛损失来实现覆盖目标，但存在区间交叉的风险；要么通过硬约束来实现，但代价是牺牲完全覆盖或需要额外的校准步骤。在本工作中，我们引入了一个核平方和框架，通过设计本身保证区间不交叉，既涵盖了围绕给定点预测的居中区间，也包括一种新的非居中模型。在该框架下，我们将软正则化和硬约束两种学习问题都形式化为凸差分规划，可通过凹凸过程求解。尽管凹凸过程的标准收敛理论并不直接适用，但我们利用所提公式的结构证明了其收敛到原问题的驻点。我们进一步建立了样本外覆盖保证……

    arXiv:2612.40814v1 Announce Type: cross  Abstract: Prediction intervals should cover the response at a desired level while remaining as narrow as possible.   Existing approaches either target coverage through a relaxed loss, at the risk of crossing intervals, or through hard constraints, at the cost of full coverage or an extra calibration step.   In this work, we introduce a kernel sum-of-squares framework that guarantees non-crossing intervals by design, covering both centered intervals around a given point prediction and a new non-centered model.   Within this framework, we formulate both a soft-regularized and a hard-constrained learning problem as difference-of-convex programs, solvable via the concave-convex procedure.   Although standard convergence theory for the concave-convex procedure does not apply directly, we exploit the structure of our formulations to prove convergence to a stationary point of the original problems.   We further establish out-of-sample coverage guarante
    
[^65]: AHR-MBConv-UNet：通过自适应预处理与HRM-GAN图像合成实现多任务乳腺病灶分割与分类

    AHR-MBConv-UNet: Multi-Task Breast Lesion Segmentation and Classification via Adaptive Preprocessing and HRM-GAN Synthesis

    [https://arxiv.org/abs/2612.40784](https://arxiv.org/abs/2612.40784)

    该论文提出一种端到端多任务乳腺病灶分割与分类框架，融合肿瘤感知自适应预处理、含高分辨率MBConv块的AHR-MBConv-UNet模型，以及可合成万张逼真图像以缓解数据稀缺的HRM-GAN，显著提升了病灶对比噪声比与图像质量。

    

    乳腺癌仍然是全球女性中最常诊断出的癌症之一，也是癌症相关死亡的主要原因，因此早期且准确的检测对于提高生存率至关重要。我们提出了一个稳健的端到端框架，包含三个新颖组件：(i) 肿瘤感知的自适应预处理流程；(ii) 采用高分辨率MBConv（HR-MBConv）块的AHR-MBConv-UNet模型；(iii) HRM-GAN，一种基于高分辨率MBConv的生成对抗网络，可合成10,000张逼真图像以解决数据稀缺问题。预处理流程执行感知去重（pHash，去除137张重复图像）、以病灶为中心的自适应边距ROI裁剪（将背景比例从68.4%降至11.2%）、ROI受限的CLAHE、抗锯齿超分辨率以及严格的两阶段强度归一化。该阶段使病灶对比噪声比提升了126%，SSIM提升了16.2%，PSNR提升了3[摘要在此处被截断]。

    arXiv:2612.40784v1 Announce Type: new  Abstract: Breast cancer remains one of the most commonly diagnosed cancers among women worldwide and a leading cause of cancer-related mortality, making early and accurate detection essential for improving survival. We present a robust end-to-end framework comprising three novel components: (i) a tumor-aware adaptive preprocessing pipeline, (ii) the AHR-MBConv-UNet model with high-resolution MBConv (HR-MBConv) blocks, and (iii) HRM-GAN, a high-resolution MBConv-based generative adversarial network that synthesizes 10,000 realistic images to address data scarcity.   The preprocessing pipeline performs perceptual deduplication (pHash, with 137 duplicates removed), lesion-centric adaptive-margin ROI cropping (reducing the background ratio from 68.4% to 11.2%), ROI-restricted CLAHE, anti-aliased super-resolution, and rigorous two-stage intensity normalization. This stage improves the lesion contrast-to-noise ratio by 126%, SSIM by 16.2%, and PSNR by 3
    
[^66]: 分布感知的特征响应解释

    Distribution-Aware Feature Response Explanations

    [https://arxiv.org/abs/2612.40779](https://arxiv.org/abs/2612.40779)

    该论文提出了局部部分依赖图（l-PDP），利用核密度估计构建分布感知的局部性，解决了传统PDP在特征相关时于分布外数据点评估模型而导致解释误导的问题，从而提供更现实可靠的模型预测解释。

    

    理解机器学习模型的预测在需要问责性和透明度的领域中至关重要。许多技术旨在解释黑盒模型的预测，其中一类是模型无关的事后特征响应画像技术，它描述模型输出如何随输入特征变化，知名技术包括部分依赖图（PDP）和个体条件期望（ICE）。然而，当特征之间存在相关性时，PDP会在分布外的数据点上评估模型，这可能使解释结果产生误导。本工作提出了局部部分依赖图（l-PDP），这是一种新颖的技术，利用核密度估计来生成分布感知的局部性。结合现有的特征响应画像技术，该方法能够提供更符合实际、更可靠的特征解释。

    arXiv:2612.40779v1 Announce Type: new  Abstract: Understanding the predictions of a machine learning model can be critical in areas where accountability and transparency are required. Many techniques aim to explain the predictions of black-box models. One family is that of model-agnostic, post-hoc feature response profiles, which describe how the model output changes with the input features, with well-known techniques such as the partial dependence plot (PDP) or the individual conditional expectation (ICE). However, when features are correlated, PDP evaluates the model on out-of-distribution points, which can make the explanations misleading. This work proposes the local partial dependence plot (l-PDP), a novel technique that uses kernel density estimation to generate a distribution-aware locality. % which yields explanations that better reflect the predictions of the model. Combined with existing feature response profile techniques, this approach provides more realistic and reliable f
    
[^67]: PlantTaxa：一种基于深度学习与环境智能的智能情境感知植物病害诊断与农业咨询框架

    PlantTaxa: An Intelligent Context-Aware Plant Disease Diagnosis and Agricultural Advisory Framework Using Deep Learning and Environmental Intelligence

    [https://arxiv.org/abs/2612.40773](https://arxiv.org/abs/2612.40773)

    提出了PlantTaxa智能框架，融合ResNet50视觉特征提取、持续同调拓扑表示与图神经网络三种特征学习组件进行植物病害诊断，并结合气象数据与AI辅助养护建议，实现情境感知的农业决策支持。

    

    植物病害对农业生产率构成严重威胁，凸显了准确病害检测和易于获取的决策支持资源的必要性。本研究提出了PlantTaxa，一个结合植物病害分类、环境情境和农业决策辅助的AI驱动平台。所提出的技术包含三个互补的特征学习组件：用于视觉特征提取的ResNet50、用于拓扑表示的持续同调（PH），以及用于学习图像数据中空间相关性的图神经网络（GNN）。该模型通过融合所获得的表示来预测植物病害类别。除了图像分类之外，PlantTaxa还整合了气象数据和AI辅助的植物养护建议，以促进情境感知的决策。该框架旨在评估分类性能、计算成本和系统功能等方面。

    arXiv:2612.40773v1 Announce Type: cross  Abstract: Plant diseases pose a serious threat to agricultural productivity, highlighting the necessity of accurate disease detection and easily accessible decision-support resources. This study presents PlantTaxa, an AI-powered platform that combines plant disease categorization, environmental context, and agricultural decision assistance. The proposed technique comprises three complementary feature-learning components: ResNet50 for visual feature extraction, persistent homology (PH) for topological representation, and a graph neural network (GNN) for learning spatial correlations in image data. The model predicts plant disease classes by fusing the obtained representations. In addition to classifying images, PlantTaxa incorporates meteorological data and AI-assisted plant care recommendations to facilitate context-aware decision-making. The framework aims to assess classification performance, computational cost, and system functioning, in addi
    
[^68]: 热带线性逼近框架与热带反演问题

    A Tropical Linear Approximation Framework and the Tropical Inversion Problem

    [https://arxiv.org/abs/2612.40768](https://arxiv.org/abs/2612.40768)

    该论文提出了以热带反演问题（TIP）为核心的热带线性逼近统一框架，证明了TIP的NP难性并开发了近似反演算法，可将动态规划Bellman方程、热带矩阵分解、凸分段线性拟合等问题归约至该框架，并应用于路网状态估计与推荐系统。

    

    本文提出了一个统一框架，用于处理涉及由热带映射描述的数据（即被视为热带多项式向量）的若干逼近问题。该框架的核心是热带反演问题。我们首先推导了精确可解性的必要条件，并识别出若干可以建立充分条件的问题类别。随后，我们证明了许多重要问题都可以归约为TIP，包括动态规划中出现的Bellman方程、热带矩阵分解（TMF）以及凸分段线性拟合。在证明TIP是NP难问题之后，我们开发了若干用于近似反演的算法。数值算例说明了理论结果以及所提方法的行为表现。最后，我们展示了该方法在从含噪最短路径测量中估计潜在路网状态以及推荐系统等领域的应用。

    arXiv:2612.40768v1 Announce Type: cross  Abstract: This paper presents a unified framework for several approximation problems involving data described by tropical mappings, viewed as vectors of tropical polynomials. At the center of the framework is the Tropical Inversion Problem (TIP). We first derive necessary conditions for exact solvability and identify several classes for which sufficient conditions can be established. We then show that a number of important problems can be reduced to TIP, including Bellman equations arising in dynamic programming, Tropical Matrix Factorization (TMF), and convex piecewise-linear fitting.   After establishing that TIP is NP-hard, we develop several algorithms for approximate inversion. Numerical examples illustrate the theoretical results and the behavior of the proposed methods. Finally, we present some applications in latent road-network state estimation from noisy shortest-path measurements and recommendation systems.
    
[^69]: 循环还是询问？决策模型应将额外计算花费在何处

    Loop or Ask? Where Decision Models Should Spend Extra Compute

    [https://arxiv.org/abs/2612.40766](https://arxiv.org/abs/2612.40766)

    论文在需要不同组合方式的精确决策任务上比较了“循环”（重复运行层）、“询问”（逐个查找并组合事实）和生成token推理三种增加计算的方式，发现循环主要提升事实读取能力而询问更能修复事实组合能力，从而指明了决策模型额外计算应投入的方向。

    

    决策模型在单次前向传播中从关于文本状态的问题的各个选项中做出选择，而不生成文本。它们速度快，但在需要组合状态中多个事实的决策上常常失败。一个决策包含两个部分：读取事实和组合事实。我们探究三种增加计算的方式各自修复的是哪一部分：循环，即多次运行模型的层；询问，即运行决策的分解过程，让模型每次查找一个事实并组合这些答案；以及在生成的token中进行推理。我们在三族具有精确答案的决策上进行比较，每种决策需要一种组合方式（按优先级顺序检查的规则、一串链接构成的链条以及在打滑的FrozenLake上进行规划），并使用已发布的循环决策模型在文本游戏ALFWorld的决策上进行比较。循环主要改善读取：在单一事实上的准确率随着……的数量急剧上升

    arXiv:2612.40766v1 Announce Type: new  Abstract: Decision models choose among the options of a question about a text state in a single forward pass, without generating text. They are fast but often fail on decisions that require combining several facts of the state. A decision has two parts, reading the facts and combining them, and we ask which part each of three ways of spending more compute repairs: loop, which runs the model's layers several more times; ask, which runs a decomposition of the decision, a procedure that has the model look up one fact at a time and combines the answers; and reasoning in generated tokens. We compare them on three families of decisions with exact answers, each needing one kind of combination (rules checked in order of priority, a chain of links, and planning on slippery FrozenLake), and on decisions from the text game ALFWorld, using released looped decision models. Loops mainly improve reading: accuracy on single facts rises steeply with the number of 
    
[^70]: 探测、预测、规划：个人设备上硬件感知的测试时扩展

    Probe, Predict, Plan: Hardware-Aware Test-Time Scaling on Personal Devices

    [https://arxiv.org/abs/2612.40754](https://arxiv.org/abs/2612.40754)

    该研究在 Apple Silicon 个人设备上实测发现，并行采样投票等测试时扩展策略的实际成本收益远低于面向云端大批量服务场景的扩展律预测，为此提出硬件感知的每步成本模型以指导个人设备上推理计算的最优分配。

    

    推理模型在推理阶段投入更多计算时能给出更好的答案：使用更大的模型、更长的思维链，或者将多个采样结果通过投票结合。关于如何分配这些计算资源的建议通常来自为大批量服务场景构建的成本模型，在这类场景中读取模型权重的开销可以在多个请求之间共享。Kinetics 是最近提出的此类扩展律之一，它指出其结论可能不适用于本地使用场景，因为在本地权重读取的开销可能占主导地位。我们在 Apple Silicon 笔记本电脑上对此进行了验证。在 11 种 Qwen3 和 DeepSeek-R1-Distill 配置（0.6B-14B 参数）上针对困难的 MATH 问题进行测试，结果表明八个并行采样的成本仅为单个采样的 2.7-6.1 倍，而非理论上的 8 倍。然而对于 Qwen3，多数投票仍然是时间利用效率最低的方式：在完整的 MATH-500 和 GPQA-Diamond 基准上，在相同的挂钟时间下，使用更大的模型或更长的推理能回答更多问题。为了针对特定机器进行规划，我们拟合了一个包含三项的每步成本模型，并通过两分钟的硬件（探测）进行迁移。

    arXiv:2612.40754v1 Announce Type: new  Abstract: Reasoning models answer better when they spend more compute at inference: a larger model, a longer chain of thought, or several samples combined by voting. Advice on how to split this compute comes from cost models built for large-batch serving, where reading the model weights is shared across many requests. Kinetics, a recent scaling law of this kind, notes that its conclusions may not hold for local use, where weight reads can dominate. We test this on Apple Silicon laptops. Across 11 configurations of Qwen3 and DeepSeek-R1-Distill (0.6B-14B parameters) on hard MATH problems, eight parallel samples cost 2.7-6.1x one sample rather than 8x. Yet for Qwen3, majority voting remains the weakest use of time: on the full MATH-500 and GPQA-Diamond, at equal wall-clock time, a larger model or longer reasoning answers more questions. To plan for a specific machine, we fit a three-term per-step cost model and transfer it with a two-minute hardware
    
[^71]: UniLatent：异构图像与视频VAE间的可扩展潜空间对齐

    UniLatent: Scalable Latent Alignment Across Heterogeneous Image and Video VAEs

    [https://arxiv.org/abs/2612.40750](https://arxiv.org/abs/2612.40750)

    UniLatent提出了一个O(N)复杂度的规范潜空间枢纽，通过锚点元组、解析相位核与LoRA折叠等技术，实现13个异构图像与视频VAE之间无需像素转换的互操作，将存储削减3.14倍并将视频推理在NPU上加速至4.12倍。

    

    视觉生成模型依赖互不兼容的VAE（变分自编码器），导致解码器、超分辨率模型、编辑器和扩散Transformer被困在单一分词器的孤岛中。我们提出UniLatent，一个规范空间下O(N)复杂度的潜空间枢纽，能够在13个2D与3D VAE之间实现无需像素级转换的互操作性，且无需非锚点配对样本。未见过的分词器仅需通过锚点元组，借助解析相位核、对称嫁接和离线谱回拉，即可接入统一规范空间𝒰。将每个编解码器的LoRA折叠进单一冻结骨干网络，可将骨干存储削减3.14倍（在紧凑秩下几乎将小型独立副本减半），且合并后零额外开销。两跳路由在未见过的视频上可匹敌全预算的成对桥接方案，并在编辑任务上领先+7.59 dB。在NPU上视频处理速度最高提升4.12倍（在A800上所有3D路由均获得加速），同时支持原生合成。

    arXiv:2612.40750v1 Announce Type: cross  Abstract: Visual generative models rely on incompatible VAEs, trapping decoders, super-resolvers, editors, and diffusion transformers in single-tokenizer silos. We present UniLatent, a canonical-space $O(N)$ latent hub enabling pixel-free interoperability across 13 2D and 3D VAEs without non-anchor pairs. Unseen tokenizers onboard to one canonical space $\mathcal{U}$ from anchor tuples via analytic phase cores, symmetric grafting, and offline spectral pullback. Folding per-codec LoRA into one frozen backbone cuts backbone storage $3.14\times$ (and nearly halves small standalone copies at compact rank) at zero merged overhead. Two-hop routing matches full-budget pairwise bridges on unseen video and leads editing by $+7.59$ dB. It speeds video up to $4.12\times$ on NPU (and across all 3D routes on A800) with native compositing.
    
[^72]: MacroFit：面向MXFP4量化的硬件高效宏缩放方法

    MacroFit: Hardware-Efficient Macro Scaling for MXFP4 Quantization

    [https://arxiv.org/abs/2612.40738](https://arxiv.org/abs/2612.40738)

    提出MacroFit逐行宏缩放方法，通过建模各组量化误差在点积中的相互作用来联合搜索最优缩放因子，在仅需GEMM尾声阶段一次重缩放的硬件高效约束下显著提升MXFP4 W4A4量化的精度。

    

    MXFP4通过4比特权重和激活（W4A4）实现高效推理，但其E8M0块缩放因子被限制为2的幂次。宏块缩放（MBS）通过选择一个共享的宏因子来最小化权重重建误差，从而提升有效量化分辨率。更细粒度的缩放提供了更多灵活性，但需要对部分点积进行重新缩放。每个输出行共享一个因子，使GEMM内核只需在尾声阶段对已完成的点积进行一次重缩放。这一约束同时也使该行中所有MXFP4组的舍入误差相互耦合。我们提出MacroFit，一种逐行宏缩放方法，它对各组权重量化误差在点积中相互增强或抵消的机制进行建模。行共享使联合搜索被限制在16个候选之内，与行宽度无关。MacroFit利用量化校准激活的稠密经验Hessian矩阵对这些候选进行离线评分，并选择最小化误差的因子。

    arXiv:2612.40738v1 Announce Type: new  Abstract: MXFP4 enables efficient inference with 4-bit weights and activations (W4A4), but its E8M0 block scales are restricted to powers of two. Macro Block Scaling (MBS) improves effective quantization resolution by selecting a shared macro factor to minimize weight reconstruction error. Finer-grained scaling offers more flexibility but requires rescaling partial dot products. Sharing one factor per output row allows the GEMM kernel to rescale the completed dot product once in the epilogue. This constraint also couples rounding errors across all MXFP4 groups in the row. We propose \textbf{MacroFit}, a per-row macro scaling method that models how weight quantization errors across groups reinforce or cancel one another in the dot product. Row sharing limits the joint search to 16 candidates regardless of row width. MacroFit scores them offline using the dense empirical Hessian of quantized calibration activations and selects the factor that minimi
    
[^73]: LS-JEPA：学习长短期动态以实现快速潜在规划

    LS-JEPA: Learning Long Short-Term Dynamics for Fast Latent Planning

    [https://arxiv.org/abs/2612.40732](https://arxiv.org/abs/2612.40732)

    本文提出LS-JEPA，一种在长短期时间尺度上联合学习正逆动力学的端到端潜在世界模型，通过结合单步预测、多步自回归展开与端点条件化动作解码，学习与动作相关的表征，并支持推理阶段的快速潜在规划。

    

    联合嵌入预测架构（JEPA）通过预测未来的潜在动态，为基于模型的控制提供了一条有前景的路径。当前方法主要采用单步预测目标，无法捕捉用于动作恢复的长期潜在状态转移。在这项工作中，我们提出了 LS-JEPA，一种端到端的潜在世界模型，它在长短期时间尺度上联合学习正向动力学与逆向动力学。具体而言，LS-JEPA 将单步预测与固定视野的自回归展开相结合，同时由端点条件化的动作解码器从潜在位移中重建单个动作和多步动作序列。这些互补的目标促进了具有预测性、与动作相关的表征学习，并将潜在状态转移与控制直接联系起来。此外，学习到的单步和多步逆向映射可以在推理时自然地用于快速潜在规划。

    arXiv:2612.40732v1 Announce Type: cross  Abstract: Joint-Embedding Predictive Architecture (JEPA) offers a promising route to model-based control by predicting future latent dynamics. Current approaches mainly adopt one-step prediction objectives, which fail to capture the long-term latent transitions for action recovery. In this work, we introduce LS-JEPA, an end-to-end latent world model that jointly learns forward and inverse dynamics across Long Short-term temporal scales. Specifically, LS-JEPA combines one-step prediction with fixed-horizon autoregressive rollout, while an endpoint-conditioned action decoder reconstructs both individual actions and multi-step action sequences from latent displacements. These complementary objectives encourage predictive, action-relevant representations and directly connect latent transitions to control. Furthermore, the learned one-step and multi-step inverse mappings can be naturally used for fast latent planning during the inference time. We pro
    
[^74]: 稀疏注意力会让负责“复制”的注意力头失效吗？

    Does Sparse Attention Fail the Heads That Copy?

    [https://arxiv.org/abs/2612.40731](https://arxiv.org/abs/2612.40731)

    该论文提出一种诊断测试方法，首次量化发现 DeepSeek 稀疏注意力（DSA）中跨注意力头共享 token 选择和不完美模仿会使归纳头等负责复制模式的注意力头损失 20–30 个百分点的准确率，而这种退化无法通过困惑度检测出来。

    

    稀疏注意力通过让每个 token 只读取少量较早的 token，从而降低长输入的处理成本。近期大型开源模型所采用的 DeepSeek 稀疏注意力（DSA）使用一个称为索引器（indexer）的小型网络来选择这些 token，该索引器经过训练以模仿模型的完整注意力，随后一层中的所有注意力头都读取同一组被选中的 token。然而，少数注意力头承担着专门的任务，例如归纳头，它们负责复制文本中先前出现过的模式。为所有注意力头整体利益而选择的 token 可能会遗漏这些头所需的 token，而常用的困惑度评估无法检测到这一问题。我们提出了一种测试方法，将索引器的选择与最优可能的选择进行比较，并量化由小预算、跨注意力头共享同一组 token 以及不完美模仿所导致的准确率损失。在按照 DeepSeek 第一训练阶段于 Qwen3 模型上训练的 DSA 索引器上，共享和不完美模仿各自使复制任务损失 20–30 个百分点（原文在此处截断）

    arXiv:2612.40731v1 Announce Type: cross  Abstract: Sparse attention makes long inputs cheaper by letting each token read only a small number of earlier tokens. DeepSeek Sparse Attention (DSA), used in recent large open models, chooses these tokens with a small network, the indexer, trained to mimic the model's full attention. All attention heads in a layer then read the same chosen tokens. However, a few heads do specialised jobs, such as induction heads, which copy a pattern seen earlier in the text. Tokens chosen to suit all heads together can miss the ones these heads need, and perplexity, the usual check, cannot detect this. We propose a test that compares the indexer's choices with the best possible choices, and measures how much accuracy is lost to the small budget, to sharing one set across heads, and to imperfect mimicry. On DSA indexers trained on Qwen3 models following DeepSeek's first training stage, sharing and imperfect mimicry each cost a copying task 20--30 points when m
    
[^75]: 群组优势不变性策略优化

    Group Advantage-Invariance Policy Optimization

    [https://arxiv.org/abs/2612.40728](https://arxiv.org/abs/2612.40728)

    提出群组优势不变性策略优化（GAIPO），通过分层信用分配解决可验证奖励与偏好奖励模型结合时偏好信号对验证器学习的干扰问题。

    

    带可验证奖励的强化学习（RLVR）在具有确定性验证器或基于规则的评分标准的任务上带来了显著提升，然而仅优化可验证奖励往往会降低整体用户体验（UX）和对话的自然度。由于UX等质量无法通过离散的评分标准来衡量，它们通常使用偏好奖励模型（PRM）给出的连续分数来建模。因此，在后训练中结合离散奖励与连续奖励至关重要，但对称的奖励聚合常常会让偏好信号干扰验证器的学习。我们证明，除了直接奖励求和下的方差不平衡问题之外，即使是经过独立归一化的奖励也会受到rollout级别符号反转的影响——随着训练过程中通过率上升、正的验证器优势缩小，这种效应会不断加剧。我们提出了群组优势不变性策略优化（GAIPO），一种分层的信用分配方法（原文摘要在此处截断）。

    arXiv:2612.40728v1 Announce Type: new  Abstract: Reinforcement learning with verifiable rewards (RLVR) has driven strong gains on tasks with deterministic verifiers or rule-based rubrics, yet optimizing verifiable rewards alone often degrades overall user experience (UX) and conversational naturalness. Since qualities like UX cannot be measured by discrete rubrics, they are typically modeled with continuous scores from a preference reward model (PRM). Combining discrete and continuous rewards is therefore essential in post-training, but symmetric reward aggregation often allows preference signals to interfere with verifier learning. We show that beyond variance imbalance under direct reward summation, even independently normalized rewards suffer from rollout-level sign inversions---an effect that intensifies as rising pass rates shrink positive verifier advantages during training. We propose \textbf{Group Advantage-Invariance Policy Optimization} (\textbf{GAIPO}), a hierarchical credit
    
[^76]: 超越排序：分数间距如何塑造视觉Token剪枝

    Beyond Ranking: How Score Spacing Shapes Visual Token Pruning

    [https://arxiv.org/abs/2612.40712](https://arxiv.org/abs/2612.40712)

    本文揭示：在不改变相关性分数排序的前提下，仅调整分数间距（如从Min-Max改为排名间距）就能大幅改变DPP和MMR两种视觉Token剪枝规则所保留的Token（15-54%），甚至逆转二者的性能优劣。

    

    视觉Token剪枝日益需要在查询相关性与视觉多样性之间取得平衡。我们证明，仅仅改变相关性分数之间的间距，就能改变哪些Token被保留，甚至逆转哪种选择规则表现更好，而排序本身保持不变。我们分析了两种代表性的选择规则：行列式点过程（DPP）和最大边际相关性（MMR）。DPP依赖于分数比值，而MMR依赖于分数差值，因此保持排序不变的变换可以使二者朝相反方向变化，并在相同候选集上互换它们的选择。在五个模型、三个基准和两种剪枝预算的实验中，从Min-Max间距切换到基于排名的间距，平均替换了DPP所保留Token的15-29%和MMR所保留Token的50-54%。在经过多重比较校正后，DPP与MMR之间的性能差距在十个模型-预算设置中的七个里发生显著变化，且在两个方向上都观察到了性能逆转。

    arXiv:2612.40712v1 Announce Type: cross  Abstract: Visual token pruning increasingly balances query relevance against visual diversity. We show that changing only the spacing between relevance scores can alter which tokens are retained and even reverse which selection rule performs better, despite leaving the ranking unchanged. We analyze two representative selection rules, determinantal point processes (DPP) and maximal marginal relevance (MMR). DPP relies on score ratios while MMR relies on score differences, so a rank-preserving transformation can shift them in opposite directions and swap their choices on the same candidates. Across five models, three benchmarks, and two pruning budgets, switching from Min-Max to rank-based spacing replaces an average of 15-29% of DPP's retained tokens and 50-54% of MMR's. The performance gap between DPP and MMR changes significantly in seven of ten model-budget settings after correction for multiple comparisons, with reversals observed in both dir
    
[^77]: 哪些过滤门有效？一项针对低计数业务指标检测后告警过滤的实证研究

    Which gates matter? An empirical study of post-detection alert filtering for low-count business metrics

    [https://arxiv.org/abs/2612.40700](https://arxiv.org/abs/2612.40700)

    该论文在统一告警频率上限下系统实证评估了多种告警过滤器，发现冷却期是唯一能显著提升召回率的过滤器（高销量序列最高提升9.6个百分点），而过滤器对低计数业务指标的收益有限甚至可能降低召回。

    

    告警过滤器能够抑制重复通知，但也可能掩盖真实事故。我们在来自M5数据集的200条低计数和50条高销量日销售序列上，评估了四种过滤器在六个检测器下的12种配置。我们在“每100个监控日最多3次告警”的统一上限下重新校准了阈值，并测量了注入故障上的召回率。Cooldown（冷却期）是唯一在任何主要对比中使召回率提升至少五个百分点的单一过滤器，在高销量序列上最高增益达+9.6个百分点。低计数场景中唯一超过五点的增益在两项事后检验（一项要求告警方向正确，一项使用更精细的校准网格）中低于该标准。仅丢弃式过滤在混合故障集上降低了召回率，但提升了对低计数下行故障的方向感知召回率。在不使用过滤器的情况下，Poisson CUSUM以正确方向检测出42.7%的低计数下行故障，而其他检测器最多仅4.6%……（原文摘要至此截断）

    arXiv:2612.40700v1 Announce Type: new  Abstract: An alert filter can suppress repeated notifications while also hiding incidents. We evaluated four filters in 12 configurations across six detectors on 200 low-count and 50 high-volume daily sales series from M5. We recalibrated thresholds under a common ceiling of three alerts per 100 monitor-days and measured recall on injected faults. Cooldown was the only individual filter to increase recall by at least five percentage points in any primary comparison, with gains up to +9.6 pp on high-volume series. The sole low-count gain above five points fell below that criterion in two post-hoc checks, one requiring the correct alert direction and one using a finer calibration grid. Drop-only filtering reduced recall across the mixed fault set but improved direction-aware recall for low-count downward faults. Without filters, a Poisson CUSUM detected 42.7% of low-count downward faults with the correct direction, compared with at most 4.6% for fiv
    
[^78]: TorchSpec：一个面向解耦式投机解码训练的框架

    TorchSpec: A Framework for Disaggregated Speculative Decode Training

    [https://arxiv.org/abs/2612.40677](https://arxiv.org/abs/2612.40677)

    提出TorchSpec框架，通过将投机解码中的推理与训练解耦，解决前沿大模型草稿训练面临的隐藏状态数据量巨大、单GPU内存不足以及推理与训练容量配比僵化的问题。

    

    投机解码是加速前沿大语言模型推理的标准技术。流行的草稿模型训练算法，如EAGLE-3和DFlash，需要每个token的目标隐藏状态，因此需要通过拥有数十亿至数万亿参数的模型进行前向传播。对于像Kimi-K3这样的前沿目标模型，常见的数据配方包含约30万个样本，每个样本最多64K个token。在草稿训练开始之前，离线生成需要写入数十TB的隐藏状态，而更改目标检查点或捕获的层可能需要重新生成整个数据集。在我们64K上下文的Kimi-K3配置中，目标模型权重与前向KL损失下草稿模型的训练状态加在一起超过了每块GPU的可用内存。同址部署还固定了推理与训练容量的比例，尽管瓶颈会在不同工作负载之间发生转移。我们提出了TorchSpec，一个用于投机解码的训练框架。

    arXiv:2612.40677v1 Announce Type: cross  Abstract: Speculative decoding is a standard technique for accelerating inference of frontier large language models. Popular draft training algorithms, such as EAGLE-3 and DFlash, require target hidden states for every token and therefore a forward pass through a model with billions to trillions of parameters. For a frontier target such as Kimi-K3, a common data recipe contains about 300K samples of up to 64K tokens. Offline generation writes tens of terabytes of hidden states before draft training can begin. Changing the target checkpoint or the captured layers can require regenerating the entire set. In our Kimi-K3 configuration at 64K context, the target weights and the draft's training state under forward KL loss together exceed the available memory per GPU. Colocation also fixes the ratio of inference to training capacity, even though the bottleneck shifts across workloads. We present TorchSpec, a training framework for speculative decoding
    
[^79]: IntelX：基于局部覆盖增益预测与结构感知规划的自主室内探索

    IntelX: Autonomous Indoor Exploration via Local Coverage Gain Prediction and Structure-Aware Planning

    [https://arxiv.org/abs/2612.40651](https://arxiv.org/abs/2612.40651)

    该论文提出 IntelX 框架，利用单个轻量级 U-Net 在占据图像上稠密回归候选目标的局部覆盖增益，无需地图补全或边界检测即可实现高效自主的室内探索。

    

    自主探索要求机器人根据迄今为止观测到的内容来决定下一步移动到哪里。经典的边界方法仅利用占据栅格的几何信息，会选择那些带来较少新覆盖却需要更长行进路径的目标。近期的基于学习的方法则使用生成模型来补全未见过的地图，这种方式合成了规划器并不会真正使用的几何信息，并且存在虚构结构的风险。在本文中，我们证明探索只需要一个估计：即候选目标能够揭示多少新区域。我们提出 IntelX，一个通过单个轻量级 U-Net 学习该估计的框架，它在机器人坐标系下的占据图像上稠密地回归覆盖增益，其监督来自一个仿真 oracle，该 oracle 测量从每个可达的附近目标实际获得的覆盖量。该网络在 8.1 毫秒内返回 20 米窗口上的增益场，并且由于其输入是占据图像，它可以潜在地……（原文摘要在此处截断）

    arXiv:2612.40651v1 Announce Type: cross  Abstract: Autonomous exploration requires a robot to decide where to move next based on what it has observed so far. Classical frontier methods only use the geometry of the occupancy grid and commit to targets that yield little new coverage at the cost of longer traversal. Recent learned methods instead complete the unseen map with a generative model, which synthesizes geometry the planner never consumes and risks hallucinating structure. In this paper, we show that exploration needs only an estimate of how much new area a candidate goal would reveal. We propose IntelX, a framework that learns this estimate with a single lightweight U-Net, regressing coverage gain densely over a robot-frame occupancy image under supervision from a simulation oracle that measures the coverage actually obtained from every reachable nearby goal. The network returns the field over a 20 m window in 8.1 ms, and because its input is an occupancy image it can potentiall
    
[^80]: 归因聚散：一种贯穿顿悟（Grokking）与对抗迁移的机制性指标

    Attribution Vergence: A Mechanistic Indicator across Grokking and Adversarial Transfer

    [https://arxiv.org/abs/2612.40643](https://arxiv.org/abs/2612.40643)

    提出了“归因聚散”这一宏观可观测指标，通过测量归因贡献结构在特征聚合过程中Rényi-2有效维数的变化来量化其结构性重组，并在统一聚合节点框架下给出了理论保证，可作为连接内部机制与顿悟、对抗迁移等宏观行为的机制性指标。

    

    将内部计算机制与宏观模型行为（如顿悟和对抗迁移）联系起来，是机制可解释性的核心目标之一。然而，现有方法要么分析孤立的组件，要么分析全局表示，而支撑模型决策的归因贡献结构是否存在一个通用的宏观可观测指标，这一问题从根本上仍是开放的。我们提出了“归因聚散”，这是一种通过测量Rényi-2有效维数的变化来量化特征聚合过程中这种结构性重组的度量方法。在涵盖注意力与卷积的统一“聚合节点”形式化框架下，我们通过归因保持性、公理化归因兼容条件、信息论解释，以及对不变性、界、稳定性和计算的分析，为该度量提供了理论根基。在顿悟与生成式对抗迁移上的实验表明……

    arXiv:2612.40643v1 Announce Type: new  Abstract: Connecting internal computational mechanisms to macroscopic model behaviors, such as grokking and adversarial transfer, is one of the central goals of mechanistic interpretation. However, while existing methods analyze isolated components or global representations, whether the structure of attributed contributions supporting model decisions admits a general macroscopic observable remains fundamentally open. We introduce Attribution Vergence, a measure that quantifies this structural reorganization across feature aggregation by measuring the change in R\'enyi-2 effective dimensionality. Under a unified Aggregation Node formulation encompassing attention and convolution, we ground the measurement via attribution preservation, axiomatic attribution compatibility conditions, an information-theoretic interpretation, and analysis on invariance, bounds, stability, and computation. Experiments on grokking and generative adversarial transfer show
    
[^81]: CARGO：面向k配送旅行商问题的基于生成顺序的容量对齐路由方法

    CARGO: Capacity-Aligned Routing via Generated Orders for the k-Delivery Traveling Salesman Problem

    [https://arxiv.org/abs/2612.40635](https://arxiv.org/abs/2612.40635)

    CARGO是首个专门针对k配送旅行商问题的神经组合优化框架，它将顺序探索与容量可行路径构建相分离，并利用生成的路径状态动态引导搜索，从而在车辆容量约束下为共享单车再平衡生成更短的高质量路线。

    

    共享单车再平衡需要规划短路径，将自行车从过剩站点运送到短缺站点，同时不超过车辆容量。k配送旅行商问题建模了这一任务，其中货物单位可互换。一辆容量为K的车辆必须恰好服务每个取货或送货事件一次，在整个行程中保持载重量介于0和K之间，并最小化行驶距离。现有的神经组合优化（NCO）求解器通常一次一个决策地构建可行路径，或者使用每个实例仅计算一次的边分数来引导搜索。前者在顺序生成过程中强制执行容量约束，后者在车辆负载变化时保持边引导固定不变。CARGO（Capacity-Aligned Routing via Generated Orders，通过生成顺序实现容量对齐路由）将顺序探索与容量可行路径构建相分离，并利用生成的路径状态来引导进一步的搜索。据我们所知，它是首个专门针对k-dTSP设计的NCO框架。探索基因……（原文在此处截断）

    arXiv:2612.40635v1 Announce Type: new  Abstract: Bike-sharing rebalancing requires short routes that move bicycles from surplus to deficit stations without exceeding vehicle capacity. The k-delivery Traveling Salesman Problem (k-dTSP) models this task with interchangeable units. A capacity-K vehicle must serve every pickup or delivery event exactly once, keep its load between 0 and K throughout the tour, and minimize travel distance. Existing neural combinatorial optimization (NCO) solvers typically construct feasible routes one decision at a time or guide search with edge scores computed once per instance. The former enforces capacity during order generation. The latter keeps its edge guidance fixed as vehicle load changes. CARGO (Capacity-Aligned Routing via Generated Orders) separates order exploration from capacity-feasible route construction and uses the resulting route states to guide further search. To our knowledge, it is the first NCO framework tailored to k-dTSP. Explore gene
    
[^82]: 纵向电子健康记录中大语言模型遗漏错误的可扩展基准测试

    Scalable Benchmarking of Large Language Model Errors of Omission in Longitudinal Electronic Health Records

    [https://arxiv.org/abs/2612.40628](https://arxiv.org/abs/2612.40628)

    BlindSpot框架通过自动从去标识化患者时间线生成合成EHR指令与遗漏导向评分标准，实现了对大语言模型在纵向电子健康记录问答中遗漏错误的低成本可扩展基准测试，且其模型排名与医生独立整理的基准高度一致。

    

    当基于纵向电子健康记录（EHR）回答问题时，大语言模型（LLM）经常犯遗漏错误，即在回答中遗漏重要的患者病史。由于识别此类错误需要将每个回答与完整的患者记录逐一核对，这种方式难以扩展且对临床医生而言成本高昂，因此这些错误一直缺乏充分的测量。我们开发了BlindSpot，这是一个自动化、开放权重的框架，能够从去标识化的患者时间线（137份EHR、640条指令；每条指令成本2.81美元）生成合成EHR指令以及以遗漏为重点的评分标准。我们比较了该AI编写的基准对18个闭源与开源权重LLM的排名，与一个由37条指令组成的镜像基准的排名，后者的评分标准由三名委员会认证的医生通过临床医生参与（clinician-in-the-loop）的AI工作流独立整理。在全部137份记录上，模型排名与临床医生排名高度吻合（Spearman相关系数为0……

    arXiv:2612.40628v1 Announce Type: cross  Abstract: When answering questions over longitudinal electronic health records (EHRs), large language models (LLMs) routinely commit errors of omission, leaving important patient history out of the response. These errors remain poorly measured because identifying them requires checking each response against the full patient record, which scales poorly and is expensive for clinicians. We developed BlindSpot, an automated, open-weight framework that generates synthetic EHR instructions and omission-focused rubrics from de-identified patient timelines (137 EHRs, 640 instructions; USD 2.81 per instruction). We compared how the resulting AI-written benchmark ranked 18 closed- and open-weight LLMs against a mirrored benchmark of 37 instructions whose rubrics three board-certified physicians independently curated through a clinician-in-the-loop AI workflow. Model rankings closely matched clinician rankings across all 137 records (Spearman correlation 0
    
[^83]: 马尔可夫α-势博弈中具有高概率纳什遗憾与末次迭代保证的全在线去中心化学习

    Fully Online Decentralized Learning in Markov $\alpha$-Potential Games with High-Probability Nash Regret and Last-Iterate Guarantees

    [https://arxiv.org/abs/2612.40623](https://arxiv.org/abs/2612.40623)

    该论文提出了首个完全在线、无需协调的去中心化学习算法，在老虎机反馈下的马尔可夫α-势博弈中实现了高概率 $\widetilde O(T^{-1/5})$ 时间平均纳什间隙界及末次迭代保证。

    

    我们研究在老虎机反馈下无限时域折扣马尔可夫博弈中纳什均衡（NE）的去中心化学习，重点关注马尔可夫α-势博弈。我们针对一种完全在线设定开发了一种算法：在该设定中，每个玩家在每个时间步仅获得一个已实现的成本样本，且仅在连续轨迹所访问的状态处更新其策略，全程无需任何协调。在此设定下，我们通过新颖的停时、耦合、收费和动态跟踪论证，解决了在线状态访问、漂移的占用测度、同时进行的策略适应以及单样本估计等挑战。我们的算法实现了高概率的 $\widetilde O(T^{-1/5})$ 时间平均纳什间隙（NE遗憾）界，同时包含刻画势函数近似误差 $\alpha$、估计oracle偏差 $L_{\widehat A}$ 以及转移敏感性 $\delta_P$ 的残差项，从而能够容纳多种误差来源（原文摘要至此截断）。

    arXiv:2612.40623v1 Announce Type: new  Abstract: We study decentralized learning of Nash equilibria (NE) in infinite-horizon discounted Markov games under bandit feedback, focusing on Markov $\alpha$-potential games. We develop an algorithm for a fully online setting in which each player receives a single realized cost sample per time step and updates its policy only at the visited state along a continuing trajectory, without any coordination. In this setting, we address the challenges of online state visitation, drifting occupancy measures, simultaneous policy adaptation, and one-sample estimation through novel stopping-time, coupling, charging, and dynamic-tracking arguments. Our algorithm achieves a high-probability $\widetilde O(T^{-1/5})$ time-averaged Nash-gap (NE-regret) bound, together with residual terms capturing the potential approximation error $\alpha$, estimation-oracle bias $L_{\widehat A}$, and transition sensitivity $\delta_P$, thereby accommodating multiple sources of
    
[^84]: 通过表示对齐实现神经算子中的几何条件化

    Geometry Conditioning in Neural Operators through Representation Alignment

    [https://arxiv.org/abs/2612.40622](https://arxiv.org/abs/2612.40622)

    提出了一种名为GEAR的轻量级正则化框架，通过将表示的局部关系与几何定义的关系对齐，使几何信息能够独立于算子架构来指导神经算子的训练，而无需专门的几何处理架构机制。

    

    神经算子通过学习从问题规范到解场的映射，为物理模拟提供高效的代理模型。然而，将几何信息有效融入这些模型通常依赖于专门的架构机制，导致几何处理与底层算子设计紧密耦合。在这项工作中，我们探索了一个不同的视角：几何可以独立于算子架构来指导算子学习。我们提出了GEAR（几何感知表示对齐），这是一个轻量级的正则化框架，它将几何视为一种关系性的训练先验。GEAR并非将表示匹配到预定义的几何嵌入，而是将其局部关系与几何所定义的关系进行对齐，从而在训练过程中直接实现轻量级的几何引导。为了平衡几何引导与物理预测目标，GEAR会抑制与物理预测目标相冲突的对齐更新。

    arXiv:2612.40622v1 Announce Type: new  Abstract: Neural operators provide efficient surrogates for physical simulation by learning mappings from problem specifications to solution fields. However, effectively incorporating geometric information into these models often relies on specialized architectural mechanisms, tightly coupling geometry handling with the underlying operator design. In this work, we explore a different perspective: geometry can guide operator learning independently of the operator architecture. We introduce GEometry-aware Alignment of Representations (GEAR), a lightweight regularization framework that treats geometry as a relational training prior. Rather than matching representations to predefined geometric embeddings, GEAR aligns their local relations with those defined by geometry, enabling lightweight geometric guidance directly during training. To balance geometric guidance with the physical prediction objective, GEAR suppresses alignment updates that conflict 
    
[^85]: 稀疏注意力分数扰动下多示例学习的认证

    Certifying Multiple Instance Learning under Sparse Attention Score Perturbations

    [https://arxiv.org/abs/2612.40613](https://arxiv.org/abs/2612.40613)

    提出联盟约束多示例学习方法CoCoMIL与Sparse Prefix认证技术，通过子集大小相关的注意力质量包络约束，在稀疏注意力分数扰动下实现了比个体权重上限更紧致的鲁棒性认证下界。

    

    在基于注意力的多示例学习（MIL）中，即使单个注意力权重受到上限约束，一小部分实例仍可能共同主导预测结果。我们提出了联盟约束MIL（CoCoMIL），通过一个与子集大小相关的包络来约束分配给每个子集的总注意力质量。对于固定的patch证据，我们刻画了稀疏分数扰动下全局最坏情况注意力重分配的精确解，并推导出可达子集质量的紧致且依赖输入的界。这些界引出了Sparse Prefix，一种用于认证预测不变性的高效方法。在三个病理数据集的共享检查点上，在具有5%预算的无界分数扰动下，温和联盟设置所认证的鲁棒准确率下界平均超过相同上限约束的个体设置基于攻击的上界4.58个百分点。在相同的温和联盟设置下，Sparse Prefix提升了认证……（原文摘要至此截断）

    arXiv:2612.40613v1 Announce Type: new  Abstract: In attention-based multiple instance learning (MIL), a small subset of instances can collectively dominate a prediction even when individual attention weights are capped. We propose Coalition-Constrained MIL (CoCoMIL), which constrains the total attention mass assigned to every subset through a size-dependent envelope. For fixed patch evidence, we characterize the exact global worst-case attention redistribution under sparse score perturbations and derive tight input-dependent bounds on reachable subset mass. These bounds yield Sparse Prefix, an efficient method for certifying prediction invariance. On shared checkpoints across three pathology datasets, moderate Coalition's certified lower bound on robust accuracy exceeds matched-cap Individual's attack-based upper bound by 4.58 percentage points (pp) on average under unbounded score perturbations with a 5% budget. Under the same moderate Coalition setting, Sparse Prefix improves certifi
    
[^86]: 面向漏检率的人体轨迹预测候选轨迹评分方法

    Miss-Rate-Oriented Candidate Scoring for Human Trajectory Prediction

    [https://arxiv.org/abs/2612.40600](https://arxiv.org/abs/2612.40600)

    提出阈值自适应候选评分方法TACS，通过建模最终位移误差分布将候选轨迹分数定义为预测漏检率，使单一模型无需重新训练即可估计任意距离阈值下的漏检率，并在三个数据集的大多数设置下取得最低漏检率。

    

    在人体轨迹预测中，通常会生成多条候选轨迹来表示多模态的未来情形，并为每条候选轨迹分配一个分数。现有的评分方法通常估计的是候选之间的相对置信度或预测误差本身，而非候选轨迹满足给定距离阈值的概率。我们提出了阈值自适应候选评分方法（TACS），将候选分数定义为其预测的漏检率。TACS对最终位移误差（FDE）的分布进行建模，使得单一模型能够在推理时估计任意阈值下的漏检率，而无需重新训练。我们在三个人体轨迹预测数据集上评估了TACS，并在共同的基础模型下与具有代表性的现有评分方法进行了比较。在三个数据集和多个距离阈值下，TACS在大多数情况下取得了最低的漏检率，在其他情况下也保持了竞争力。

    arXiv:2612.40600v1 Announce Type: cross  Abstract: In human trajectory prediction, multiple candidate trajectories are generated to represent multimodal futures, and each candidate is assigned a score. Existing scoring methods typically estimate either relative confidence among candidates or the prediction error itself, rather than the probability that a candidate will satisfy a given distance threshold. We propose threshold-adaptive candidate scoring (TACS), which defines the candidate score as its predicted Miss Rate. TACS models a distribution over the final displacement error (FDE), allowing a single model to estimate Miss Rate for arbitrary thresholds at inference without retraining. We evaluate TACS on three human trajectory prediction datasets and compare it with representative existing scoring methods under a common base model. Across three datasets and multiple distance thresholds, TACS achieves the lowest Miss Rate in most cases and remains competitive in the others.
    
[^87]: 基于广义误差估计的逐层自适应梯度压缩

    Layer-wise Adaptive Gradient Compression with Generalized Error Estimation

    [https://arxiv.org/abs/2612.40589](https://arxiv.org/abs/2612.40589)

    提出GenComp方法，通过在误差测量空间（梯度或潜在激活）、误差度量方式和测量频率三个维度上泛化逐层自适应梯度压缩，诱导出不同的逐层压缩动态，从而提升大规模分布式训练的任务性能与压缩比。

    

    减少梯度通信对于大规模数据并行训练至关重要。虽然逐层自适应压缩方案能够优于统一的逐层压缩方案，但它们通常依赖梯度空间中的距离作为误差度量，并采用固定的测量调度。我们提出了广义梯度压缩，沿三个维度对逐层自适应压缩进行了推广：1）测量压缩误差的空间，即在梯度上，或在通过模拟梯度更新和前向传播获得的潜在激活上；2）误差度量方式；3）测量频率。我们证明，基于梯度与基于激活的误差测量，结合针对信息损失的误差度量以及不同的测量频率，会引发不同的逐层压缩动态，并能提升任务性能和压缩比。在应用于稀疏化、量化和低秩压缩方案的实验中……（摘要在此处截断）

    arXiv:2612.40589v1 Announce Type: new  Abstract: Reducing gradient communication is critical for large-scale data-parallel training. While layer-wise adaptive compression schemes can outperform uniform layer-wise ones, they typically rely on distance in gradient space as the error measure with a fixed measurement schedule. We propose Generalized Gradient Compression (GenComp), which generalizes layer-wise adaptive compression along three axes: 1) the space in which compression error is measured, on gradients or on latent activations obtained by simulating gradient updates and forward passes; 2) the error measure; 3) the frequency of measurement. We show that gradient- and activation-based error measurements, in tandem with error measures addressing information loss and different frequencies of measurement, induce distinct layer-wise compression dynamics, and can improve task performance and compression ratio. Across sparsification, quantization, and low-rank compression schemes applied
    
[^88]: JASPER：基于嵌入正则化的动作-状态联合预测

    JASPER: Joint Action-State Prediction with Embedding Regularization

    [https://arxiv.org/abs/2612.40588](https://arxiv.org/abs/2612.40588)

    JASPER 通过端到端联合学习编码器、动作无关的未来预测器和策略，并利用干净潜在量损失重加权和带噪输入停止梯度防止流匹配潜在预测中的特征坍塌，从而显著提升了闭环操控性能。

    

    世界-动作模型大多将未来预测用作训练信号，而据报告，在测试时想象未来所带来的收益有限。我们认为这源于两个设计选择：其一是冻结的编码器，其表示不会因预测任务而被塑造；其二是动作条件化的预测器，它将想象限制在候选动作的结果上。我们提出了 JASPER，一个端到端的潜在世界-动作模型，它联合学习编码器、一个与动作无关的未来预测器，以及一个在生成动作时关注所想象未来的策略。我们证明，当世界模型以控制相关的表示进行端到端训练时，显式的未来预测能显著改善闭环控制。为了实现稳定的端到端学习，我们识别了流匹配潜在预测中特征坍塌的两个成因，并通过干净潜在量损失重加权和带噪输入的停止梯度加以解决。在40个操作任务上……（摘要原文在此处截断）

    arXiv:2612.40588v1 Announce Type: cross  Abstract: World-action models (WAMs) mostly use future prediction as a training signal and report limited benefit from imagining the future at test time. We argue that this stems from two design choices: frozen encoders, whose representations are not shaped by prediction, and action-conditioned predictors, which restrict imagination to the outcomes of candidate actions. We present JASPER, an end-to-end latent world-action model that jointly learns the encoder, an action-unconditioned future predictor, and a policy that attends to the imagined future while generating actions. We show that explicit future prediction significantly improves closed-loop control when the world model is trained end-to-end with control-relevant representations. For stable end-to-end learning, we identify two causes of feature collapse in flow-matching latent prediction and address them with clean-latent loss reweighting and a noised-input stop-gradient. Across 40 manipu
    
[^89]: 仅用分数估计的采样方法：平方对数级查询复杂度

    Score-Only Sampling with Squared-Logarithmic Query Complexity

    [https://arxiv.org/abs/2612.40584](https://arxiv.org/abs/2612.40584)

    本文提出一种仅依赖分数估计的采样器，对于固定维数和二阶矩界的目标分布，实现了随精度参数仅按平方对数增长的确定性查询复杂度 $O(\log^2(1/\delta))$。

    

    我们研究利用高斯平滑数据分布的分数估计来进行采样，其中均方误差在真实平滑分布下度量。对于 $\mathbb R^d$ 上任何具有已知有限二阶矩界 $M_2^2$ 的目标分布以及任意 $0<\delta<\frac14$，我们构造了一个确定性查询复杂度为 $O\!\left(dL+\min\{d,D_*+L\}L^2\right)$ 的采样器，其中 $L=\log\frac{ed(1+M_2^2)}{\delta}$，$D_*\in[1,d]$ 是最终噪声水平下覆盖参数的上界。当采样网格上按噪声方差增量加权的均方分数误差之和为 $O(\delta^2)$ 时，输出在有界 Lipschitz 距离下的误差为 $O(\delta)$。对于固定的 $d$ 和 $M_2$，查询复杂度界为 $O(\log^2(1/\delta))$。该采样器将校正锚定在当前观测值上，略微扩大高斯提议分布的协方差，并在应用 P…（原文摘要在此处截断）之前将校正被积函数裁剪到非正区间。

    arXiv:2612.40584v1 Announce Type: cross  Abstract: We study sampling using estimates of the scores of Gaussian-smoothed data distributions, with mean-square error measured under the true smoothed distributions. For any target on $\mathbb R^d$ with a known finite second-moment bound $M_2^2$ and any $0<\delta<\frac 14$, we construct a sampler with deterministic query complexity $O\!\left(dL+\min\left\{d,D_*+L\right\}L^2\right)$, where $L=\log\frac{ed(1+M_2^2)}{\delta}$ and $D_*\in[1,d]$ bounds the covering parameter at the final noise level. The output has an $O(\delta)$ error in the bounded-Lipschitz distance when the mean-square score errors on the sampling grid, weighted by the noise-variance increments, sum up to $O(\delta^2)$. For fixed $d$ and $M_2$, the query bound is $O(\log^2(1/\delta))$. The sampler anchors its correction at the current observation, slightly enlarges the Gaussian proposal covariance, and clips the correction integrand to a nonpositive interval before applying P
    
[^90]: 软提示能否减少多教师在线策略蒸馏中的能力干扰？

    Do Soft Prompts Reduce Capability Interference in Multi-Teacher On-Policy Distillation?

    [https://arxiv.org/abs/2612.40580](https://arxiv.org/abs/2612.40580)

    该论文从理论上证明，在冻结语言模型的多教师在线策略蒸馏中，共享软提示并不能普遍防止能力干扰——只有当提示更新与权重更新的受限二次型互为正标量倍数时，二者对所有教师对的第一阶迁移符号才必然一致，且可构造出训练路径完全相同但成对迁移符号相反的教师对。

    

    学得少的学生也会遗忘得少。当多个教师监督同一个学生时，我们如何判断共享的软提示能否保护已有的技能？我们研究了在冻结语言模型上将多个教师的在线策略蒸馏到一个提示中的问题。在共同策略和相同前缀下，我们将提示与权重更新的核限制为在每个前缀上求和为零的logit梯度。若两个受限二次型均非零，则这两个更新对每一对满支撑教师对在第一阶迁移的符号上保持一致，当且仅当这两个二次型互为正标量倍数。否则，其中一个更新可能表现出正向迁移，而另一个表现出干扰。在共享随机性、且更新仅由在采样前缀处汇集的反向KL梯度驱动的条件下，我们构造出产生完全相同训练路径但成对迁移符号相反的教师对。一个精确的有限步恒等式确定了何时（摘要在此处截断）

    arXiv:2612.40580v1 Announce Type: new  Abstract: A student that learns less can also forget less. How can we tell whether a shared soft prompt protects existing skills when several teachers supervise the same student? We study multi-teacher on-policy distillation into one prompt on a frozen language model. At a common policy and on identical prefixes, we restrict the prompt and weight update kernels to logit gradients that sum to zero at each prefix. If both restricted quadratic forms are nonzero, the two updates agree on the sign of first-order transfer for every full-support teacher pair if and only if the forms are positive scalar multiples. Otherwise, either update can exhibit positive transfer while the other exhibits interference. With shared randomness and updates driven only by pooled reverse-KL gradients at sampled prefixes, we construct teacher pairs that produce identical training paths yet opposite signs of pairwise transfer. An exact finite-step identity determines when a 
    
[^91]: ReMaTS：基于历史匹配差异监督的残差学习用于文本增强时间序列预测

    ReMaTS: Residual Learning with History-Matched Difference Supervision for Text-Enhanced Time Series Forecasting

    [https://arxiv.org/abs/2612.40551](https://arxiv.org/abs/2612.40551)

    ReMaTS通过冻结数值主干、让文本专家学习预测固定的残差目标，并利用历史匹配的相似样本对进行修正差异监督，从而确保文本信息在时间序列预测中得到有效利用。

    

    时间序列预测支撑着能源和交通等领域的决策，然而仅靠历史数值往往无法捕捉外部事件，这促使人们利用新闻和报告等信息。尽管现有的文本增强方法引入了此类线索，但预测误差的降低并不能保证对文本的有效利用。在联合训练中，数值分支可能在优化中占据主导地位，并不断改变留给文本分支去修正的误差；同时，逐样本损失无法在相似历史情形下监督修正差异。为解决这些问题，我们提出了ReMaTS，该方法训练文本专家来预测真实未来与基础预测之间的固定残差，从而在冻结数值主干的同时为文本分支提供稳定的学习目标。除了逐样本残差监督之外，ReMaTS还将训练样本与具有相似数值历史的样本配对，保留最接近的25%（Match25），并监督它们的共同修正差异……（摘要被截断）

    arXiv:2612.40551v1 Announce Type: new  Abstract: Time series forecasting supports decision-making in domains such as energy and transportation, yet historical numerical values alone often miss external events, motivating the use of news and reports. Although existing text-enhanced methods incorporate such cues, lower forecasting error does not guarantee effective use of the text. In joint training, the numerical branch may dominate optimization and keep changing the errors left for the text branch to correct, while per-example losses do not supervise correction differences under similar histories. To address these issues, we propose ReMaTS, which trains text experts to predict the fixed residual between the ground-truth future and the base forecast, giving them a stable learning target while freezing the numerical backbone. Beyond per-example residual supervision, ReMaTS pairs training examples with similar numerical histories, retains the closest 25% (Match25), and supervises their co
    
[^92]: AIMO可解释性挑战赛中预生成探针的“自我 versus 同伴”对比测试

    A Self-versus-Peer Test of Pre-generation Probes in the AIMO Interpretability Challenge

    [https://arxiv.org/abs/2612.40550](https://arxiv.org/abs/2612.40550)

    在AIMO可解释性挑战赛中，预测被评估模型正确性的信息广泛存在于各模型的共享表示之中，因此在其自身预生成隐藏状态上训练的探针相较于同伴模型上的探针仅有微小优势。

    

    AIMO可解释性挑战赛探讨模型的内部机制能否区分稳健推理与虚假推理。该挑战赛的稳健性标签是通过比较被评估模型在每个问题上的准确率与其在该问题扰动变体上的准确率来构建的。我们测试了被评估模型的预生成隐藏状态是否编码了关于其自身正确性的、其他模型状态所不具备的信息。我们表明，用于预测被评估模型正确性的信息在很大程度上是跨模型表示共享的，而非被评估模型所独有。无论探针是在6,400个问题上训练，还是在少至10个问题上训练（大约相当于该挑战赛为每个模型发布的标签数量），这一结论都成立。因此，对于在生成之前预测正确性而言，在被评估模型自身隐藏状态上训练的探针，相较于在同伴模型状态上训练的相同探针，仅具有微小的优势。我们还自己基于轻度扰动构建了该挑战赛的稳健性标签。

    arXiv:2612.40550v1 Announce Type: cross  Abstract: The AIMO Interpretability Challenge asks whether a model's internal mechanisms can distinguish robust from spurious reasoning. Its robustness labels are built by comparing the judged model's accuracy on each problem with its accuracy on the problem's perturbed variants. We test whether the judged model's pre-generation hidden states encode information about its own correctness that other models' states lack. We show that what predicts the judged model's correctness is largely shared across models' representations rather than privileged to the judged model. This holds whether probes are trained on 6,400 problems or on as few as 10, about as many labels as the challenge releases per model. For predicting correctness before generation, a probe on the judged model's own hidden states therefore offers only a small advantage over the same probe on a peer model's states. We also build the challenge's robustness label ourselves from mild pertu
    
[^93]: 徐氏TGR通用人工智能（AGI）判据：从“通用性”概念到准AGI的最小基准设计

    The Xu-TGR Criteria for Artificial General Intelligence: From the Concept of Generality to a Minimal Benchmark Design for Quasi-AGI

    [https://arxiv.org/abs/2612.40545](https://arxiv.org/abs/2612.40545)

    该论文提出判定通用人工智能（AGI）的三项准则——场景通用性、人群通用性和规范通用性，并在此基础上为“准AGI”阶段设计了一个最小基准方案。

    

    一个AI系统需要满足什么条件才能称得上通用人工智能（AGI），以及这些要求如何在真实工作中得到检验？本文运用概念工程学方法，从“通用”一词的现有用法出发，将AI系统的目标与输出同可靠实现这些目标的条件相结合。论文提出了判定AGI的三项准则：场景通用性、人群通用性和规范通用性。在本文所采用的操作性定义下，每一项准则都是必要条件，三者合在一起在既定范围内构成充分条件。规范通用性设定了一个系统在为不同情境中的不同人群服务时必须达到的履行水平。至于产业界是否会统一采纳该标准，则是另一个问题。在实现这些要求所需的条件方面，论文区分了三个阶段。对于准AGI（Quasi-AGI），论文考察一个通用核心能否可靠地完成指派的任务，同时考虑到……

    arXiv:2612.40545v1 Announce Type: new  Abstract: What should an AI system satisfy to qualify as artificial general intelligence (AGI), and how can those requirements be tested in real work? Using conceptual engineering, this paper starts from existing uses of "general" and combines the goals and outputs of AI systems with the conditions for reliable fulfilment. It proposes three criteria for classification as AGI: Scenario Generality, Population Generality, and Normative Generality. Under the operational definition adopted here, each is necessary and together they are sufficient within the stated scope. Normative Generality sets the level of fulfilment a system must reach in serving different populations in different settings. Whether industry adopts it uniformly is a separate question.   On the conditions needed to realise these requirements, the paper distinguishes three stages. For Quasi-AGI it examines whether a general-purpose core can fulfil assignments reliably, while considerin
    
[^94]: 2KB令牌：直接关注共享的跨层KV缓存

    The 2KB Token: Attending Directly to a Shared Cross-Layer KV Cache

    [https://arxiv.org/abs/2612.40502](https://arxiv.org/abs/2612.40502)

    该论文提出将一个token所有层的KV缓存压缩64-72倍为单一共享的2KB int4编码，并通过自蒸馏KL修复离线训练轻量编解码器，在几乎无损精度的情况下大幅提升长上下文LLM推理的内存效率。

    

    长上下文LLM推理的瓶颈在于KV缓存。在Qwen3-4B上，以bf16格式存储一个token的键和值需要147 KB，因此一块24 GB的GPU在仅运行四个并发的32k-token序列时就会耗尽内存（在Llama-3.1-8B上则只能运行两个）。我们将一个token所有层的键和值压缩64-72倍，编码为单一共享的2 KB int4编码，并在融合的Triton内核中直接对其进行注意力计算，从不将键或值解包回bf16格式。每一层只读取该编码的深度局部循环切片，使每层内存流量比bf16降低2.67倍，且实现零近似。在保持所有模型权重冻结的情况下，我们通过自蒸馏KL修复方法，在一块GPU上仅用几小时离线训练出轻量级线性编码器和解码器。在Qwen3-4B和Llama-3.1-8B-Instruct上，我们的2 KB token在8任务LongBench上保留了精确bf16性能的98.8-99.3%，在32k RULER针检索任务上与bf16持平，并且与SnapKV组合使用时可达到1 KB/token（144倍压缩）且零精度下降。

    arXiv:2612.40502v1 Announce Type: cross  Abstract: Long-context LLM inference is bottlenecked by the KV cache. On Qwen3-4B, storing one token's keys and values in bf16 takes 147 KB, so a 24 GB GPU runs out of memory at just four concurrent 32k-token sequences (and at two on Llama-3.1-8B). We compress all layers' keys and values of a token 64-72x into a single shared 2 KB int4 code and attend to it directly in a fused Triton kernel, never unpacking keys or values back to bf16. Each layer reads only a depth-local cyclic slice of the code, cutting per-layer memory traffic 2.67x below bf16 with zero approximation. Keeping all model weights frozen, we train the lightweight linear encoder and decoder offline in a few hours on one GPU by self-distilled KL healing. Across Qwen3-4B and Llama-3.1-8B-Instruct, our 2 KB token retains 98.8-99.3% of exact bf16 on 8-task LongBench, matches bf16 on 32k RULER needle retrieval, and composes with SnapKV to reach 1 KB/token (144x) with zero accuracy drop.
    
[^95]: 先测量，后决策：用于读取图表的小型视觉语言模型

    Measure, Then Decide: Small Vision-Language Models for Reading Charts

    [https://arxiv.org/abs/2612.40490](https://arxiv.org/abs/2612.40490)

    该论文的核心创新在于让小型视觉语言模型（9-12B参数，单GPU可运行）学会从图表中测量关键价格水平，再由普通代码执行交易规则，而非让模型直接决策，这种“测量而非决策”的微调策略使基于规则的交易决策准确率（macro-F1）从未微调的0.08-0.22提升至0.82-0.85，同时保证数据不出本地。

    

    arXiv:2612.40490v1 公告类型：新 摘要：一个能在单块GPU上运行的小型开源视觉语言模型（VLM）——从而使图表数据永不离开公司——能否仅凭图表图像做出基于规则的交易决策？我们发现它可以，前提是训练它去测量而不是决策：模型写下规则所需的价格水平，而由普通代码来执行该规则。我们的基准测试使用不含股票代码和价格标签的纳斯达克100期货图表。每个样例展示一个日内交易时段在三个时间尺度上的图表，并包含四个任务（例如当前存在哪种交易形态），这些任务由固定规则基于图表上的16个价格水平进行标注，每个价格水平以与当前价格的距离来度量。经过这种方式的微调，单个Qwen或Gemma读取器（9-12B参数）在交易形态识别上达到0.78-0.83的macro-F1，而多个读取器测量值的中位数达到0.82-0.85。相同的模型在未微调时得分仅为0.08-0.22，而直接微调以预测标签时则为0.37-0.59。无需重新训练，这些读取器……

    arXiv:2612.40490v1 Announce Type: new  Abstract: Can a small open vision-language model (VLM) that runs on one GPU, so that charts never leave the firm, make rule-based trading decisions from chart images alone? We find that it can, if it is trained to measure rather than to decide: the model writes down the price levels the rule needs, and ordinary code applies the rule. Our benchmark uses Nasdaq-100 futures charts with no ticker and no price labels. Each example shows one intraday session at three time scales, and four tasks, such as which trade setup is present, are labelled by fixed rules over 16 price levels on the charts, each measured as a distance from the current price. Fine-tuned this way, a single Qwen or Gemma reader (9-12B parameters) reaches a setup macro-F1 of .78-.83, and the median of several readers' measurements gives .82-.85. The same models score .08-.22 without fine-tuning and .37-.59 when fine-tuned to predict the label directly. Without retraining, the readers a
    
[^96]: 在有序语音处理任务中利用Rasch模型获取客观标签并分析标注者主观性

    Obtaining objective labels and analysing annotator subjectivity by using a Rasch model for ordinal speech processing

    [https://arxiv.org/abs/2612.40484](https://arxiv.org/abs/2612.40484)

    本文提出使用Rasch模型从多位标注者的有序标注中计算标量参考标签，以刻画标注者偏差差异、避免线性假设并控制混杂变量，从而为语音任务获得更客观的标签并分析标注者主观性。

    

    在主观任务的数据集中，标注者之间的分歧通常通过为每个数据点记录多个标注者的标注来容纳。然而，使用标量参考来训练和评估模型会更为方便。在输出遵循单调顺序的有序任务中，将标量参考计算为多个标注的均值、中位数或多数投票这一标准方法，既未考虑不同标注者群体之间的偏差差异，还假设了输出的线性性。本文提出使用Rasch模型来计算标量参考。该方法能够表达标注者之间的不同偏差，避免线性假设，并允许控制应当影响参考值的混杂变量集合。在MSP-Podcast情感识别和speechocean762口语评估任务上的演示展示了如何使用Rasch模型计算标量参考、分析混杂因素等。

    arXiv:2612.40484v1 Announce Type: new  Abstract: In datasets for subjective tasks, disagreement between annotators is often accommodated by recording annotations from multiple annotators for each datapoint. However, it is more convenient to train and evaluate models against a scalar reference. In ordinal tasks, where outputs follow a monotonic order, the standard approach of computing the scalar reference as either the mean, median, or majority vote of the multiple annotations does not consider the differing bias between groups of annotators and assumes linearity of the output. This paper proposes to compute the scalar reference using a Rasch model. This expresses differing annotator bias, avoids linear assumptions, and allows control of the set of confounding variables that should influence the reference. Demonstrations on MSP-Podcast emotion recognition and speechocean762 spoken language assessment show how to use the Rasch model to compute a scalar reference, analyse confounders in 
    
[^97]: 固定审核容量下的信贷风险筛选：随机森林与逻辑回归的不确定性感知比较

    Credit-Risk Screening Under Fixed Review Capacity: An Uncertainty-Aware Comparison of Random Forest and Logistic Regression

    [https://arxiv.org/abs/2612.40481](https://arxiv.org/abs/2612.40481)

    该研究在固定审核容量这一更贴近实际运营场景的设置下，采用不确定性感知的配对自助法比较随机森林与逻辑回归的信贷风险筛选效果，发现两模型之间不存在统计学上的显著差异。

    

    信贷风险模型通常使用区分度和分类指标进行比较，即使其实际运营用途是从有限的申请中优先筛选出需要进一步评估的案例。本研究在同等审核容量下比较了随机森林（RF）和逻辑回归（LR），主要分析基于南德信用数据集。200个观测值的测试队列包含60个历史坏信用案例和140个好信用案例；在20%的审核容量下，每个模型选择40个申请。随机森林识别出28个坏信用案例，逻辑回归识别出27个，对应的精确率分别为70.0%和67.5%，召回率分别为46.7%和45.0%。RF减去LR差异的配对、类别分层自助法置信区间为[-4, +5]个案例，精确的配对比较未能确立统计学上的显著差异。在五种不同审核容量下的结果同样显示出较小的、依赖于容量的差异。

    arXiv:2612.40481v1 Announce Type: cross  Abstract: Credit-risk models are commonly compared using discrimination and classification metrics, even when their operational use is to prioritize a limited number of applications for further assessment. This study compares Random Forest (RF) and Logistic Regression (LR) under equal review capacity, with the primary analysis conducted on the South German Credit dataset. The 200-observation test cohort contains 60 historically bad-credit and 140 good-credit cases; at a 20% review capacity, each model selects 40 applications. RF identifies 28 bad-credit cases and LR identifies 27, corresponding to precision values of 70.0% and 67.5% and recall values of 46.7% and 45.0%, respectively. The paired, class-stratified bootstrap interval for the RF-minus-LR difference is [-4, +5] cases, and the exact paired comparison does not establish a statistically significant difference. Results across five review capacities likewise show small, capacity-dependent
    
[^98]: 超越可交换性：协变量偏移下共形预测的综合基准测试

    Beyond Exchangeability: A Comprehensive Benchmark of Conformal Prediction Under Covariate Shifts

    [https://arxiv.org/abs/2612.40461](https://arxiv.org/abs/2612.40461)

    该论文首次以标准分裂共形预测为基线，将协变量偏移下的共形预测方法系统地归为四大类，并在多个低维、高维仿真场景和真实数据集上进行了全面的基准比较，为实践者选择合适方法提供了依据。

    

    共形预测在可交换性条件下提供无分布假设的不确定性量化，但要适应协变量偏移则会引入额外的假设和估计挑战。现有方法通常是在孤立且有利的场景下进行评估，并依赖于各自不同的理论保证，这使得实践者在缺乏系统比较的情况下难以确定合适的策略。为此，我们以标准分裂共形预测（SCP）作为基线，对协变量偏移下的多种共形预测方法进行了基准测试。这些方法大致可分为四大类：基于权重的方法（WCP 和熵平衡）、估计方程校准（DRP）、条件保证与偏移类保证方法（CPCG），以及分布鲁棒方法（DRO-CP、iso-DRL 和 WRCP）。我们在四个低维和三个高维的仿真设置以及一个真实数据集上对这些方法进行了比较（摘要在此处截断）。

    arXiv:2612.40461v1 Announce Type: cross  Abstract: Conformal prediction provides distribution-free uncertainty quantification under exchangeability, but adapting to covariate shift introduces additional assumptions and estimation challenges. Existing methods are typically evaluated in isolated, favorable regimes and rely on distinct theoretical guarantees, making it difficult for practitioners to identify appropriate strategies without a systematic comparison. Accordingly, we benchmark several methods for conformal prediction under covariate shift against standard split conformal prediction (SCP) as a baseline. The methods generally fall into four major classes: weight-based methods (WCP and entropy balancing), estimating-equation calibration (DRP), conditional and shift-class guarantee methods (CPCG), and distributionally robust methods (DRO-CP, iso-DRL, and WRCP). We compare these methods across four low-dimensional and three high-dimensional simulation settings and one real-world da
    
[^99]: 具有最优极小极大遗憾的线性赌博机高效随机采样方法

    Efficient Randomized Sampling for Linear Bandits with Optimal Minimax Regret

    [https://arxiv.org/abs/2612.40460](https://arxiv.org/abs/2612.40460)

    本文提出受Thompson采样启发的算法，在随机线性赌博机上实现匹配极小极大下界的$O(d\sqrt{n})$最优遗憾，且每轮仅需一次线性优化oracle调用，是首个达到该最优遗憾率的计算高效算法策略。

    

    我们提出了受Thompson采样启发的算法，对于$\mathbb{R}^d$中具有任意紧致动作集的随机线性赌博机问题，在$n$轮内实现了$O(d\sqrt{n})$的遗憾。这一结果匹配了极小极大下界，并弥合了长期以来采用膨胀扰动的线性Thompson采样最佳已知频率学派期望遗憾保证（$\widetilde{O}(d^{3/2}\sqrt{n})$阶）与极小极大速率之间的差距。我们的算法保持了Thompson采样的计算简单性，每轮仅需调用一次线性优化oracle。据我们所知，这给出了首个在具有线性优化oracle访问权限的条件下，针对一般线性赌博机达到极小极大遗憾率的计算高效算法策略。

    arXiv:2612.40460v1 Announce Type: new  Abstract: We give algorithms inspired by Thompson sampling that achieve $O(d\sqrt{n})$ regret over $n$ rounds for stochastic linear bandits with arbitrary compact action sets in $\mathbb{R}^d$. This matches the minimax lower bound and closes a longstanding gap between the best known frequentist expected regret guarantees for linear Thompson sampling with inflated perturbations, of order $\widetilde{O}(d^{3/2}\sqrt{n})$, and the minimax rate. Our algorithms retain the computational simplicity of Thompson sampling, requiring just one call to a linear optimization oracle per round. To our knowledge, this gives the first computationally efficient algorithmic strategy attaining the minimax regret rate for general linear bandits given access to a linear optimization oracle.
    
[^100]: Rivus：HBM 用尽了吗？以本地 GPU 速度服务无限的远程 CPU KV 缓存

    Rivus: Out of HBM? Serving Infinite Remote CPU KV Cache at Local GPU Speed

    [https://arxiv.org/abs/2612.40458](https://arxiv.org/abs/2612.40458)

    Rivus 通过消除 RDMA 传输碎片化、将逐层远程传输与预填充计算重叠、并最小化对 GPU 前向执行的干扰，使存放在远程 CPU 内存中的 KV 缓存能达到本地 GPU HBM 性能的 95.4%-99.7%，从而支持无限的 KV 缓存容量。

    

    我们提出了 Rivus，一个能够以接近 GPU 速度服务远程 CPU KV 缓存的分布式 KV 缓存框架。Rivus 通过一个精心设计的数据平面实现这一目标，该数据平面具备三项关键能力：（1）消除由 PagedAttention 引起的 RDMA 传输碎片化；（2）将逐层的远程传输与预填充计算重叠；（3）最大限度地减少对 GPU 前向执行的干扰。因此，当整个 KV 缓存驻留在远程 CPU 内存而非本地 GPU HBM 中时，Rivus 在 16K-128K 前缀长度和 2K-8K 扩展长度（缓存命中率 66.7%-98.5%）的场景下，达到了本地 GPU 性能的 95.4%-99.7%。为了在整个集群中维持这一数据平面——其中单个节点可能需要处理大量并发传输（KV 加载/卸载、预填充到解码）——Rivus 在计算重叠窗口内以按时完成所需的最小带宽来调度这些传输，并对控制平面进行了适配以支持此类传输。该框架在多个前沿模型（GLM-……）上进行了评估。

    arXiv:2612.40458v1 Announce Type: cross  Abstract: We present Rivus, a distributed KV caching framework that serves remote CPU KV cache at near-GPU speed. Rivus achieves this through a sophisticated data plane with three key capabilities: (1) eliminating RDMA transfer fragmentation caused by PagedAttention, (2) overlapping layer-wise remote transfers with prefill computation, and (3) minimizing interference with GPU forward execution. Consequently, when the entire KV cache resides in remote CPU memory instead of local GPU HBM, Rivus achieves 95.4-99.7% of local-GPU performance across 16K-128K prefixes and 2K-8K extends (66.7-98.5% cache hit rate). To sustain this data plane across a cluster, where a single node can handle many concurrent transfers (KV load/offload, prefill-to-decode), Rivus schedules them within the compute overlap window at the minimum bandwidth required to complete on time, and adapts the control plane to support such transfers. Evaluated across frontier models (GLM-
    
[^101]: 相同函数，不同动力学：理解Muon优化器对重参数化的响应

    Same Function, Different Dynamics: Understanding Muon's Response to Reparameterization

    [https://arxiv.org/abs/2612.40446](https://arxiv.org/abs/2612.40446)

    该论文提出了局部干预响应分析框架Libra，系统研究了Muon优化器在SwiGLU语言模型保函数重参数化下的响应，揭示了对均匀缩放的响应遵循更新同质性，并将牛顿-舒尔茨迭代引起的法向、幅值和非对角导数差异与后续预测变化联系起来。

    

    理解参数表示如何影响学习对优化器设计非常重要。保函数重参数化揭示了这种依赖性，但仅凭更新差异并不能解释更新几何和优化器历史如何塑造后续预测。为研究这一联系，我们开发了基于局部干预的响应分析，这是一个状态分辨的框架，用于研究Muon优化器对SwiGLU语言模型中倒数通道缩放的响应。在优化器状态一致传输的条件下，我们表明对均匀缩放的响应遵循更新同质性。在尺度补偿之后，我们将精确极分解更新与有限牛顿-舒尔茨迭代更新之间的导数差异分解为法向、幅值和非对角三个分量，并通过原始规则更新缺陷的全状态传播以及雅可比/费舍尔读数，将这些机制与预测变化联系起来。在1.0657亿参数的

    arXiv:2612.40446v1 Announce Type: new  Abstract: Understanding how parameter representation affects learning is important for optimizer design. Function-preserving reparameterizations reveal this dependence, but update differences alone do not explain how update geometry and optimizer history shape subsequent predictions. To investigate this connection, we develop Local Intervention-Based Response Analysis (Libra), a state-resolved framework for studying Muon's response to reciprocal channel scaling in SwiGLU language models. With consistently transported optimizer state, we show that the response to uniform scaling follows update homogeneity. After scale compensation, we decompose the derivative difference between exact-polar and finite Newton-Schulz updates into normal, amplitude, and off-diagonal components and connect these mechanisms to predictive changes through full-state propagation of original-rule update defects and Jacobian/Fisher readouts. In experiments on 106.57M-paramete
    
[^102]: 为什么如此少的token就足以实现在线策略蒸馏？基于梯度的分析

    Why Do So Few Tokens Suffice for On-Policy Distillation? A Gradient-Based Analysis

    [https://arxiv.org/abs/2612.40441](https://arxiv.org/abs/2612.40441)

    该论文揭示了在线策略蒸馏中按梯度范数排名前5%的token贡献了超过90%的学习信号，并提出了一种无需逐token反向传播的轻量级评分方法NormProxy，仅用每批次1%的token即可达到完整在线策略蒸馏的性能。

    

    在线策略蒸馏为每个学生生成的token提供反馈，但最近的研究表明，只需一小部分token就足够了。为什么稀疏监督有效？我们通过使用针对数学推理、代码生成和函数调用的不同师生模型组合，发现密集监督会产生惊人集中的学习信号。平均而言，按梯度范数排名前5%的token占据了超过90%的净投影，这一规律在各种任务和训练阶段均成立。为了高效识别这些token，我们提出了NormProxy，这是一种轻量级的评分方法，无需逐token的反向传播。每个批次仅使用1%的token，NormProxy在所有三项任务中都能达到完整OPD的最终性能。尽管现有方法对token的评分方式各不相同，但有效的选择策略也倾向于偏好高范数token，并更好地保留完整的OPD梯度方向，这表明它们共享一个共同的底层机制。

    arXiv:2612.40441v1 Announce Type: cross  Abstract: On-policy distillation (OPD) provides feedback on every student-generated token, yet recent work shows that a small fraction can suffice. Why does sparse supervision work? Using distinct teacher-student pairs for mathematical reasoning, code generation, and function calling, we find that dense supervision yields a surprisingly concentrated learning signal. On average, the top 5% of tokens by gradient norm account for over 90% of the net projection, which holds across tasks and training stages. To efficiently identify these tokens, we introduce NormProxy, a lightweight scoring method that requires no per-token backpropagation. With just 1% of tokens per batch, NormProxy rivals full OPD's final performance across all three tasks. Although existing methods score tokens differently, effective selection strategies also tend to favor high-norm tokens and better preserve the full OPD gradient direction, suggesting a shared underlying mechanis
    
[^103]: 想象与执行发声及书写汉字笔画和英文字母任务中的高密度脑电图

    High-density EEG during imagined and executed vocalization and writing of Chinese strokes and English letters

    [https://arxiv.org/abs/2612.40432](https://arxiv.org/abs/2612.40432)

    该论文发布了一个包含30名汉语母语者在想象与执行发声及书写汉字笔画和英文字母任务时采集的128通道高密度脑电数据集，为非侵入式通信脑机接口研究提供了涵盖内部交流意图与外显符号动作对应的标准化数据资源。

    

    非侵入式通信脑机接口需要能够将内部生成的交流意图与外显符号动作相关联的脑电图数据集。我们提供了一个来自30名健康的、右利手的、以汉语为母语的成年人的高密度脑电数据集，他们完成了想象和执行两种模式下的发声与书写任务，内容涉及四种汉字笔画和四个英文字母。脑电信号使用128通道SynAmps 2 RT系统以1,000 Hz的采样率记录，每位参与者进行八轮实验。该因子化实验设计交叉了任务模式、动作类型、文字系统和符号身份，共产生32个事件编码条件和15,360个任务事件。该数据集包含原始Neuroscan记录、符合BIDS标准的BrainVision数据、三种EEGLAB预处理衍生数据，以及带有分层试验标签的受试者级机器学习导出数据。技术验证评估了事件代码完整性、衍生数据完整性、标签一致性以及跨九（个条件/被试组？）的留出解码性能……

    arXiv:2612.40432v1 Announce Type: cross  Abstract: Non-invasive communication brain-computer interfaces require EEG datasets that link internally generated communication with overt symbolic actions. We present a high-density EEG dataset from 30 healthy, right-handed, native Chinese-speaking adults who performed imagined and executed vocalization and writing tasks involving four Chinese strokes and four English letters. EEG was recorded using a 128-channel SynAmps 2 RT system at 1,000 Hz during eight runs per participant. The factorial design crossed task mode, action type, script system and token identity, yielding 32 event-coded conditions and 15,360 task events. The dataset includes original Neuroscan recordings, BIDS-compatible BrainVision data, three EEGLAB preprocessing derivatives and subject-level machine-learning exports with hierarchical trial labels. Technical validation assessed event-code integrity, derivative completeness, label consistency and held-out decoding across nin
    
[^104]: GRAIL-AMC：基于扩散模型的生成式回放用于类增量自动调制分类

    GRAIL-AMC: Diffusion-Based Generative Replay for Class-Incremental Automatic Modulation Classification

    [https://arxiv.org/abs/2612.40431](https://arxiv.org/abs/2612.40431)

    提出GRAIL-AMC框架，利用扩散模型生成式回放并结合弹性权重巩固或梯度投影记忆进行持续训练，在无需保留历史信号样本的情况下实现类增量自动调制分类，显著提升分类精度且不增加推理时的计算复杂度。

    

    类增量自动调制分类（AMC）要求在学习新调制类别的同时，保持对先前已遇到类别的识别能力。我们提出了GRAIL-AMC，这是一种基于扩散模型的生成式回放框架，避免保留历史信号样本——而在存储、隐私或监管约束下保留这些样本可能并不现实。GRAIL-AMC采用弹性权重巩固（Elastic Weight Consolidation）或梯度投影记忆（Gradient Projection Memory）来持续训练一个类条件扩散生成器，无需回放历史样本。该生成器合成先前遇到的调制类别的样本，这些合成样本与新获得的数据一同用于训练分类器。在MIGOU和DeepSig数据集上的实验表明，与现有的持续学习AMC方法相比，分类精度得到了显著提升。这些提升是在不增加推理阶段额外计算复杂度的情况下实现的。

    arXiv:2612.40431v1 Announce Type: new  Abstract: Class-incremental automatic modulation classification (AMC) requires learning new modulation classes while preserving the ability to recognize previously encountered ones. We propose GRAIL-AMC, a diffusion-based generative-replay framework that avoids retaining historical signal samples, which may be impractical under storage, privacy, or regulatory constraints. GRAIL-AMC employs Elastic Weight Consolidation or Gradient Projection Memory to continually train a class-conditional diffusion generator without replaying historical samples. The generator synthesizes samples from previously encountered modulation classes, which are used alongside newly available data to train the classifier. Experiments on the MIGOU and DeepSig datasets demonstrate substantial improvements in classification accuracy over existing continual AMC methods. These improvements are achieved without introducing additional computational complexity at inference time.
    
[^105]: 密集退火重要性采样：渐近正态性、自适应调度与时间并行实现

    Densely Annealed Importance Sampling: Asymptotic Normality, Adaptive Schedules and Parallel-in-Time Implementation

    [https://arxiv.org/abs/2612.40430](https://arxiv.org/abs/2612.40430)

    提出密集退火重要性采样（DAIS），通过仅缩放退火步数证明了单个粒子对数归一化常数估计量的相合性与渐近正态性（均方误差按1/T衰减），并给出仅需一个粒子的自适应退火调度调整方法及时间并行实现。

    

    退火在归一化常数估计中带来的指数级效率提升，取决于退火步数T随问题难度的缩放。然而，退火重要性采样（AIS）的实际实现和收敛保证却主要关注粒子数量。我们引入了密集退火重要性采样（DAIS），这是AIS的一种变体，它系统地仅对T进行缩放，并对其收敛性进行了严格研究。在不假设完美转移的情况下，我们证明了单个粒子的对数归一化常数估计量在密集退火极限下（即T趋于无穷时）是相合的且渐近正态的，并且对数归一化常数估计量的均方误差以1/T的速度衰减。我们进一步提出了一种仅需一个粒子即可调整退火调度的方法，同时考虑了核的不完美混合特性。我们证明了所提出的算法优于现有的方法，并展示了一种在时间维度上并行执行密集退火的高效实现方式。

    arXiv:2612.40430v1 Announce Type: cross  Abstract: The exponential efficiency gains of annealing for normalizing constant estimation depend on scaling of the number of annealing steps, T, with problem difficulty. However, practical implementations and convergence guarantees for annealed importance sampling (AIS) focus on the number of particles instead. We introduce densely annealed importance sampling (DAIS), a variant of AIS that systematically scales only T, and rigorously study its convergence. Without assuming perfect transitions, we prove that a single particle's log-normalizing constant estimator is consistent and asymptotically normal in the densely annealed limit, i.e., as T goes to infinity, and that the log-normalizing constant estimator's mean squared error decays as 1/T. We further propose a method to tune the annealing schedule using as few as one particle, while accounting for the imperfect mixing of kernels. We demonstrate that our proposed algorithm outperforms existin
    
[^106]: CPformer：一种用于时间序列预测的多尺度跨补丁Transformer

    CPformer: A Multi-Scale Cross-Patch Transformer for Time Series Forecasting

    [https://arxiv.org/abs/2612.40413](https://arxiv.org/abs/2612.40413)

    CPformer提出了一种多尺度跨补丁Transformer，在单一编码器中联合编码不同长度的补丁，并通过跨补丁注意力机制实现跨尺度补丁间的双向信息交换，从而更有效地捕捉跨尺度时间依赖性，在九个基准数据集上取得了领先的预测性能。

    

    时间序列通常表现出短期波动、重复出现的模式以及长期趋势，这些特征在多个时间尺度上相互作用。尽管基于补丁的Transformer已展现出强大的预测性能，但依赖单一的补丁大小或独立编码多个补丁尺度，可能会限制其直接捕捉跨尺度时间依赖性的能力。为解决这一局限，我们提出了CPformer，一种用于时间序列预测的多尺度跨补丁Transformer。CPformer在单个Transformer编码器中联合编码可配置长度的补丁。其跨补丁注意力机制通过局部连接和跨步连接捕捉尺度内依赖性，并使时间上重叠的跨尺度补丁之间能够进行双向信息交换。在九个基准数据集上，CPformer在36个数据集-预测跨度组合中的33个取得了最低的MAE，在11个组合中取得了最低的MSE。

    arXiv:2612.40413v1 Announce Type: new  Abstract: Time series often exhibit short-term fluctuations, recurring patterns, and long-term trends that interact across multiple temporal scales. Although patch-based Transformers have demonstrated strong forecasting performance, relying on a single patch size or encoding multiple patch scales independently may restrict their ability to directly capture cross-scale temporal dependencies. To address this limitation, we propose CPformer, a Multi-Scale Cross-Patch Transformer for time series forecasting. CPformer jointly encodes patches of configurable lengths within a single Transformer encoder. Its Cross-Patch Attention mechanism captures intra-scale dependencies through local and strided connections and enables bidirectional information exchange between temporally overlapping patches across scales. Across nine benchmark datasets, CPformer achieves the lowest MAE in 33 of 36 dataset-horizon combinations and the lowest MSE in 11. For a 720-step i
    
[^107]: WithinGRPO：面向医学图像分割的自适应视图内策略优化

    WithinGRPO: Adaptive Within-View Policy Optimization for Medical Image Segmentation

    [https://arxiv.org/abs/2612.40407](https://arxiv.org/abs/2612.40407)

    提出WithinGRPO框架，通过在多个旋转视图内独立计算组相对优势并自适应处理低离散度组，在无需修改模型架构或增加推理成本的情况下增强了医学图像分割策略优化的相对学习信号。

    

    组相对策略优化通过从同一输入采样的多个输出之间的质量差异进行学习。然而，在医学图像分割中，从单一概率图采样的掩码可能在像素级别上存在差异，却获得几乎相同的奖励，从而限制了相对学习信号。我们提出WithinGRPO，这是一个在单一分割头上运行的策略优化框架，无需修改模型架构或增加推理成本。我们从每张图像的多个旋转视图中采样候选掩码，以捕捉在单一方向上可能无法检测到的奖励变化。然而，将这些候选掩码汇集到一个组中可能会扭曲它们的相对评估，因为预测质量在不同视图之间存在差异。因此，我们在每个视图内独立计算优势。我们进一步观察到，奖励离散度较小的组会产生一致性较低的策略梯度方向。

    arXiv:2612.40407v1 Announce Type: new  Abstract: Group Relative Policy Optimization (GRPO) learns from differences in the quality of multiple outputs sampled from the same input. In medical image segmentation, however, masks sampled from a single probability map can differ at the pixel level yet receive nearly identical rewards, limiting the relative learning signal. We propose WithinGRPO, a policy optimization framework that operates on a single segmentation head without modifying the model architecture or increasing inference cost. We sample candidate masks from multiple rotated views of each image to capture reward variations that may remain undetected in a single orientation. Pooling these candidates into one group, however, can distort their relative evaluation because prediction quality varies across views. We therefore compute advantages independently within each view. We further observe that groups with smaller reward dispersion yield less consistent policy gradient directions 
    
[^108]: 融合零样本基础模型预测与到达风险的无服务器保活决策

    Fusing Zero-Shot Foundation Model Forecasts with Arrival Hazards for Serverless Keep-Alive Decisions

    [https://arxiv.org/abs/2612.40401](https://arxiv.org/abs/2612.40401)

    提出FM?Warm方法，将基础模型的零样本小时级预测与基于应用调用历史估计的分钟级到达风险相融合，在分钟级成本模型下推导出最优保活规则，仅用极少参数校准即在Azure和华为数据集上显著降低无服务器平台的决策成本。

    

    无服务器平台通过将空闲应用保留在内存中来缓解冷启动问题，但这会产生内存成本。预训练的时间序列基础模型无需平台特定训练即可为保活决策提供预测支持，然而已有报告显示其在云工作负载上的预测精度较差。我们从下游决策成本而非预测误差的角度来评估这些模型。我们推导了在分钟级成本模型下最优的保活规则，从预测分位数中估计调用概率，并提出FM?Warm方法，该方法将小时级零样本预测与从每个应用调用历史中估计的分钟级到达风险相融合。决策层在平台数据上进行校准，每个追踪仅需三个全局拟合的标量参数，每个应用仅需一个在线偏置。在Azure的2,000个应用和华为的1,000个函数上，FM?Warm在八种冷启动权重设置下降低了几何平均成本……（原文摘要在此处截断）

    arXiv:2612.40401v1 Announce Type: new  Abstract: Serverless platforms mitigate cold starts by keeping idle applications in memory, which incurs memory costs. Pretrained time series foundation models could supply the forecasts behind keep-alive decisions without platform-specific training, yet their reported accuracy on cloud workloads is poor. We evaluate these models in terms of downstream decision cost rather than forecasting error. We derive the keep-alive rule that is optimal under a minute-level cost model, estimate invocation probabilities from predictive quantiles, and propose FM?Warm, which fuses an hourly zero-shot forecast with a minute-level arrival hazard estimated from each application's invocation history. The decision layer is calibrated on platform data and requires three globally fitted scalars per trace and one online bias per application. On 2,000 applications from Azure and 1,000 functions from Huawei, FM?Warm lowers the geometric-mean cost over eight cold-start wei
    
[^109]: 面向数字孪生网络的可扩展深度图生成框架

    A Scalable Deep Graph Generative Framework for Digital Twin Networks

    [https://arxiv.org/abs/2612.40400](https://arxiv.org/abs/2612.40400)

    本文提出DigiGen深度图生成框架，通过图表示学习、最大似然估计和基于KD树的几何重建机制，实现大规模真实通信网络拓扑的高效生成，并支持网络规模的可控放大与缩小。

    

    数字孪生驱动的网络管理依赖于多样且真实的数据，以实现基于学习的预测、决策制定以及假设分析。尽管生成式人工智能越来越多地被用于合成数据生成，但现有方法主要聚焦于表格数据、时间序列或视觉数据，对通信网络的拓扑感知建模支持有限。在本文中，我们提出了DigiGen，一个用于大规模生成真实通信网络拓扑的深度图生成框架。DigiGen首先通过图表示学习获得拓扑感知的节点嵌入，然后利用最大似然估计对其分布进行建模，最后通过基于几何KD树的机制重建网络连接。这一设计使大规模图的高效生成成为可能，并支持网络规模的可控放大与缩小。我们在静态……（摘要原文在此处截断）

    arXiv:2612.40400v1 Announce Type: cross  Abstract: Digital twin driven network management relies on diverse and realistic data to enable learning based prediction, decision making, and what if analysis. While generative artificial intelligence is increasingly adopted for synthetic data generation, existing approaches primarily focus on tabular, time series, or visual data, providing limited support for topology aware modeling for communication networks. In this paper, we introduce DigiGen, a deep graph generative framework for generating realistic communication network topologies at scale. DigiGen first learns topology aware node embeddings through graph representation learning, then models their distribution using maximum likelihood estimation, and finally reconstructs network connectivity via a geometric KDTree based mechanism. This design enables efficient generation of large scale graphs and supports controllable upscaling and downscaling of network size. We evaluate DigiGen on sta
    
[^110]: 反问题双层学习中的随机方差缩减方法

    Stochastic variance reduction methods for bilevel learning in inverse problems

    [https://arxiv.org/abs/2612.40397](https://arxiv.org/abs/2612.40397)

    本文提出两种仅依赖函数值的方差缩减零阶近端方法 BiLZOSVRG 和 BiLZOSPIDER，用于反问题中正则化参数选择的双层优化，无需超梯度或重建算子可微性，并给出了非渐近复杂度保证。

    

    我们研究反问题变分方法中正则化参数的数据驱动选择问题，将其表述为一个有限和形式的双层优化问题。上层损失仅通过重建算子隐式定义，通常既不光滑也不凸。我们提出两种方差缩减的零阶近端方法 BiLZOSVRG 和 BiLZOSPIDER，它们仅使用函数值，每次迭代只需一次可能不精确的下层重建，既不需要超梯度也不要求重建算子的可微性。在仅假设各分量损失满足 Lipschitz 连续的条件下，我们推导了显式的参数选择和非渐近复杂度界：首先针对一个平滑代理问题，随后经过单次近端后处理步骤，进一步针对原始问题的复合 Goldstein 平稳性度量。我们证明，在不精确且可能有偏的估计下，这些复杂度界在常数因子范围内依然保持。

    arXiv:2612.40397v1 Announce Type: cross  Abstract: We study the data-driven selection of regularization parameters in variational methods for inverse problems, formulated as a finite-sum bilevel optimization problem. The upper-level loss is defined only implicitly through the reconstruction operator, and is in general neither smooth nor convex. We propose two variance-reduced zeroth-order proximal methods, BiLZOSVRG and BiLZOSPIDER, which use only function values, each requiring one possibly inexact lower-level reconstruction, and need neither hypergradients nor differentiability of the reconstruction operator. Assuming only Lipschitz continuity of the component losses, we derive explicit parameter choices and non-asymptotic complexity bounds, first for a smoothed surrogate and then, after a single proximal postprocessing step, for a composite Goldstein stationarity measure of the original problem. We show that these bounds are preserved up to constants under inexact, possibly biased, 
    
[^111]: 面向离策略多智能体强化学习的平滑联合重要性权重截断

    Smooth Joint Importance Weight Clipping for Off-Policy Multi-Agent Reinforcement Learning

    [https://arxiv.org/abs/2612.40390](https://arxiv.org/abs/2612.40390)

    本文提出平滑联合重要性权重截断（SJIWC），通过一种有界单调变换及自适应系数规则，解决离策略多智能体强化学习中联合重要性比率随团队规模增大而过小、导致多步校正被强衰减的问题，并从理论上证明了目标策略不动点与收缩条件，在SMAC基准上显著优于Joint Retrace。

    

    离策略多智能体强化学习需要将各个智能体的重要性比率相乘得到联合重要性比率。随着团队规模增大，典型的小联合比率会导致Joint Retrace强烈衰减多步校正。我们提出了平滑联合重要性权重截断（SJIWC），这是一种有界、单调的变换，具有可调的系数强度。一种自适应规则控制相对于Joint Retrace的系数增长。我们建立了目标策略不动点，推导了收缩的充分条件，并分析了评估与策略改进的误差传播。在九个SMAC任务和五个随机种子的实验中，SJIWC相比Joint Retrace将聚合的归一化学习曲线AUC提升了10.35个百分点，将最终阶段胜率提升了8.70个百分点。额外的评估表明，该方法在连续动作任务上以及集成到现有MARL方法中时均能带来收益。

    arXiv:2612.40390v1 Announce Type: cross  Abstract: Off-policy multi-agent reinforcement learning requires joint importance ratios that multiply individual agents' ratios. As team size grows, small typical joint ratios can cause Joint Retrace to strongly attenuate multi-step corrections. We propose Smooth Joint Importance Weight Clipping (SJIWC), a bounded, monotone transformation with tunable coefficient strength. An adaptive rule controls coefficient increases relative to Joint Retrace. We establish the target-policy fixed point, derive a sufficient condition for contraction, and analyze evaluation and policy-improvement error propagation. Across nine SMAC tasks and five seeds, SJIWC improves aggregate normalized learning-curve AUC by $10.35\%$ points and final-phase win rate by $8.70\%$ points over Joint Retrace. Additional evaluations show benefits on continuous-action tasks and when integrated into existing MARL methods.
    
[^112]: DogmaBench：基于中心法则评估AI智能体在跨模态生物分子研究中的能力

    DogmaBench: Evaluating AI Agents on Cross-Modal Biomolecular Research Across the Central Dogma

    [https://arxiv.org/abs/2612.40388](https://arxiv.org/abs/2612.40388)

    提出了DogmaBench，首个覆盖中心法则全流程（DNA、RNA、蛋白质及跨模态复合物）、基于真实湿实验室实验构建的46个长周期任务的开源基准，评估显示最先进的AI智能体（Codex / GPT-6.2 Astra）也只能解决67.4%的任务。

    

    分子生物学的中心法则——支配遗传信息如何在DNA、RNA和蛋白质之间流动，以及这些分子如何在复合物中协同运作——是现代生物学与医学的基石，其应用涵盖mRNA疗法、基因组编辑器和工程化蛋白质。然而，AI智能体能否在这些模态上开展真正有意义的生物分子研究与设计仍不明确，因为现有基准大多局限于静态问题、通用科学、单领域蛋白质任务或封闭的评分标准。我们提出了DogmaBench，一个开源基准，包含46个基于已发表湿实验室实验构建的长周期任务，涵盖DNA、RNA、蛋白质及跨模态复合物，并在隔离容器中通过离线验证进行评估。在对来自八个组织的15种前沿智能体配置的测试中，表现最佳的系统（Codex / GPT-6.2 Astra）解决了67.4%的任务，其次是GPT-6 Astra（63.0%）和GPT-6.1 Terra（56.5%），而若干其他系统表现则明显落后。

    arXiv:2612.40388v1 Announce Type: cross  Abstract: The Central Dogma of molecular biology -- governing how genetic information flows across DNA, RNA, and protein and how these molecules work together in complexes -- underpins modern biology and medicine, from mRNA therapeutics and genome editors to engineered proteins. Yet it remains unclear whether AI agents can carry out real biomolecular research and design across these modalities, because existing benchmarks focus largely on static questions, general science, single-domain protein tasks, or closed grading rubrics. We introduce DogmaBench, an open-source benchmark of 46 long-horizon tasks built from published wet-lab experiments across DNA, RNA, protein, and cross-modal complexes, evaluated in isolated containers with offline verification. Across 15 frontier agent configurations from eight organizations, the top system (Codex / GPT-6.2 Astra) solves 67.4% of tasks, followed by GPT-6 Astra (63.0%) and GPT-6.1 Terra (56.5%), while sev
    
[^113]: PNEO：用于可扩展的3D可变形物体碰撞动力学的成对神经能量算子

    PNEO: Pairwise Neural Energy Operators for Scalable Collision Dynamics of 3D Deformable Objects

    [https://arxiv.org/abs/2612.40383](https://arxiv.org/abs/2612.40383)

    PNEO仅通过双物体交互学习碰撞动力学，将学习到的成对能量交换与耗散定律组合推广到任意数量的物体，实现了对3D可变形物体多物体碰撞动力学的可扩展且泛化性强的预测。

    

    准确预测3D可变形物体的碰撞动力学对机器人交互、世界模型以及广泛的工程仿真问题至关重要。数值方法虽然精确，但随着相互作用物体数量的增长，效率会越来越低。基于学习的模拟器预测速度更快，但通常需要在大型多物体场景上训练才能实现扩展，这限制了其对未见过的物体数量的泛化能力。我们提出了成对神经能量算子（PNEO），它从双物体交互中学习碰撞动力学，并将相同的学习交互定律组合应用于多物体交互。PNEO使用标量势能项和瑞利耗散项对每个接触物体对的保守能量交换和耗散进行建模，并在接触图上求和以恢复多物体动力学。这种成对局部的公式化使得学习到的交互定律独立于场景中物体的数量。

    arXiv:2612.40383v1 Announce Type: cross  Abstract: Accurate prediction of 3D deformable-object collision dynamics is important for robotic interaction, world model, and a broad range of engineering simulation problems. Numerical methods are accurate but become increasingly inefficient as the number of interacting objects grows. Learning-based simulators predict faster, but typically require training on large multi-object scenes to scale up, limiting generalisation to unseen object counts. We introduce the Pairwise Neural Energy Operator (PNEO), which learns collision dynamics from two-object interactions and composes the same learned interaction law across multi-object interactions. PNEO models the conservative energy exchange and dissipation of each contacting object pair using scalar potential and Rayleigh dissipation terms, which are summed over the contact graph to recover multi-object dynamics. This pair-local formulation makes the learned interaction law independent of scene card
    
[^114]: 嵌入知道物理状态吗？面向环境生态系统表示的基准测试

    Do Embeddings Know the Physical States? A Benchmark for Representations of Environmental Ecosystems

    [https://arxiv.org/abs/2612.40380](https://arxiv.org/abs/2612.40380)

    该论文提出了一个涵盖美国河流流域水文、海洋气候模拟和全球土壤甲烷吸收三大环境系统的基准测试，用于系统评估深度学习模型（端到端模型、自监督编码器和时间序列基础模型）产生的冻结嵌入是否真正保留了表征物理系统状态所需的信息。

    

    科学建模中基于深度学习的方法，包括端到端模型、自监督编码器和时间序列基础模型，都使用嵌入作为紧凑的表示形式，旨在捕捉物理系统的底层状态。然而，这些嵌入是否真正保留了表征该状态所需的信息，在很大程度上尚未得到检验。我们提出了一个针对冻结嵌入的基准测试，涵盖三个环境系统：来自CAMELSH数据集的509个美国河流流域（日尺度数据，1985-2024年）、来自3000年iCESM气候模型模拟的海洋系统，以及在全球793个箱式法观测站点测量的土壤甲烷吸收通量（其中大部分变异性发生在站点之间）。每个嵌入在以下方面进行测试：(a) 预测当前和未来的目标变量，(b) 其解码状态的物理特性及其潜在动力学的可预测性，(c) 对嵌入或输入施加的扰动破坏，(d) 对解码物理施加的训练约束。

    arXiv:2612.40380v1 Announce Type: cross  Abstract: Deep learning-based approaches in scientific modeling, including end-to-end models, self-supervised encoders, and time-series foundation models, use embeddings as compact representations intended to capture the underlying state of a physical system. Yet, whether these embeddings actually preserve the information needed to characterize that state remains largely untested. We present a benchmark for frozen embeddings across three environmental systems, including 509 U.S. river basins from CAMELSH (daily, 1985-2024), the ocean from a 3,000-year iCESM climate-model simulation, and soil methane uptake measured at 793 chamber sites worldwide, with most variability occurring across sites. Each embedding is tested on (a) predicting the current and future target, (b) the physics of its decoded state and the predictability of its latent dynamics, (c) corruption of the embedding or the inputs, and (d) training constraints on the decoded physics o
    
[^115]: 面向时空预测的梯度提升决策树边际的有向核回归

    Directed Kernel Regression of Gradient Boosted Decision Tree Margins for Spatiotemporal Forecasting

    [https://arxiv.org/abs/2612.40352](https://arxiv.org/abs/2612.40352)

    提出KERMIT-Boost，通过对XGBoost的决策树边际施加有向核加权局部线性回归（结合对称空间核与非对称时间核），使梯度提升模型能够利用时空邻近观测信息进行时空预测。

    

    arXiv:2612.40352v1 公告类型： new 摘要： 梯度提升决策树（GBDT）在表格数据上表现优异，但通常假设观测值相互独立，且数据中的任何潜在结构都会被特征所捕获。然而，这种假设在时空情境中往往是不充分的，因为它忽略了空间和时间上邻近观测值所包含的预测信息。我们提出了核边际信息树（KERMIT-Boost），这是极端梯度提升（XGBoost）的一种时空适配版本。KERMIT-Boost 对早期邻近观测值的边际应用核加权局部线性回归，以生成具有时空信息的边际估计。该方法将对称的空间核与非对称的时间核相结合，使得只有过去的观测值才会对每次预测产生贡献。在实际应用中，核函数可以根据具体情境进行互换。过去邻域的贡献通过基于有效样本量的可信度比率进行调整。

    arXiv:2612.40352v1 Announce Type: new  Abstract: Gradient Boosted Decision Trees (GBDTs) perform strongly on tabular data but typically assume that observations are independent and any latent structure in the data will be captured by the features. However, this is often inadequate in spatiotemporal contexts since it overlooks predictive information contained in nearby observations in space and time. We propose KERnel Margin Informed Trees (KERMIT-Boost), a spatiotemporal adaptation of Extreme Gradient Boosting (XGBoost). KERMIT-Boost applies kernel weighted local linear regression to the margins of earlier neighbouring observations to produce spatiotemporally informed margin estimates. A symmetric spatial kernel is combined with an asymmetric temporal kernel so that only past observations contribute to each prediction. In practice, the kernels can be interchanged depending on the context. The contribution of the past neighbourhood is adjusted by a credibility ratio based on effective k
    
[^116]: 通过触觉标记剪枝实现快速触觉处理

    Fast Touch Processing via Tactile Token Pruning

    [https://arxiv.org/abs/2612.40345](https://arxiv.org/abs/2612.40345)

    本文提出触觉标记剪枝（TTP）方法，利用无接触参考图差分与Otsu方法在触觉ViT中自动剪枝无信息token，最多可剪枝88%的输入标记且基本不损失任务性能，实现高达3.5倍的推理加速。

    

    视觉Transformer（ViT）越来越多地被用于处理触觉信息。标准的ViT将图像作为patch token（图像块标记）序列进行处理；然而，并非每个图像块都包含有用的触觉信息。这激发了我们的研究：我们能否通过剪枝无信息的token来加速ViT？为此，我们提出了面向触觉ViT的触觉标记剪枝（Tactile Token Pruning, TTP）。通过将当前图像减去无接触参考图像并应用Otsu方法，TTP能够在第一个transformer块之前自动确定哪些token应被剪枝或保留，从而避免了手动选择阈值或保留率。我们在四个触觉下游任务和多种ViT模型规模上评估了该方法。实验结果表明，最多可剪枝88%的输入标记，同时基本保持任务性能，显著降低了计算量和端到端推理延迟。在NVIDIA Jetson AGX Xavier上，TTP实现了3.5倍的推理加速。

    arXiv:2612.40345v1 Announce Type: new  Abstract: Vision Transformers (ViTs) are increasingly used for processing touch. A standard ViT processes an image as a sequence of patch tokens; however, not every patch contains useful tactile information. This motivates our work: can we accelerate ViTs by pruning uninformative tokens? To this end, we propose Tactile Token Pruning (TTP) for tactile ViTs. By subtracting the no-contact reference from the current image and applying Otsu's method, TTP automatically determines which tokens to prune or retain before the first transformer block. This avoids manually chosen thresholds or retention rates. We evaluate our approach on four tactile downstream tasks and across multiple ViT model sizes. Experimental results show that up to 88% of the input tokens can be pruned while largely retaining task performance, substantially reducing computation and end-to-end inference latency. On an NVIDIA Jetson AGX Xavier, TTP achieves an inference speedup of $3.5\
    
[^117]: 科学发现中人工智能的“加性错觉”

    The additive illusion of artificial intelligence in scientific discovery

    [https://arxiv.org/abs/2612.40334](https://arxiv.org/abs/2612.40334)

    该论文揭示了人工智能在科学发现中的“加性错觉”——模型虽能准确预测单因素效应，却无法捕捉因素间的交互作用，这一局限无法通过扩大模型规模或测试时推理来弥补，且在闭环实验中会导致错失最优协同组合。

    

    人工智能如今在众多领域能以较高的总体准确率预测实验结果。然而，较高的总体得分并不意味着模型理解各因素之间如何相互作用；这些得分可能仅源于对每个因素单独进行预测。在此，我们对涵盖行为学、催化、肿瘤学、蛋白质以及单细胞基准的五个实验领域进行了审查。我们发现了一种“加性错觉”：模型能够准确预测单因素效应，但若将其预测的交互作用设为零，在局部训练邻域或典型先验范围之外，总体误差反而会降低。无论是扩大模型规模还是测试时推理都无法弥合这一差距。有两个因素掩盖了这一局限：有界量纲（如0-100%的产率），以及竞争模型之间共享相关误差（而独立的人类评判者则不会）。在闭环实验中，选择高评分组合虽然能提升短期产出，但会将测试集中于强单因素，从而错失最优的协同组合。有效的发现……（原文在此处截断）

    arXiv:2612.40334v1 Announce Type: new  Abstract: Artificial intelligence now predicts experimental outcomes with high overall accuracy across many fields. However, high overall scores do not mean a model understands how factors interact; they can arise from predicting each factor alone. Here we audit five experimental domains spanning behavioural, catalytic, oncology, protein and single-cell benchmarks. We find an additive illusion: models predict single-factor effects accurately, yet setting their predicted interactions to zero lowers overall error beyond local training neighbourhoods or canonical priors. Neither scaling nor test-time reasoning closes this gap. Two factors obscure this limit: bounded scales such as 0-100% yields, and rival models sharing correlated errors where independent humans do not. In closed-loop experiments, selecting high-scoring combinations raises short-term output but focuses tests on strong single factors and misses top synergies. Effective discovery there
    
[^118]: SIEVE：面向稀疏注意力的查询诱导空间中的估计感知聚类

    SIEVE: Estimate-Aware Clustering in the Query-Induced Space for Sparse Attention

    [https://arxiv.org/abs/2612.40324](https://arxiv.org/abs/2612.40324)

    提出SIEVE方法，在查询分布诱导的分数空间中对键进行估计感知聚类，以控制注意力估计误差和重要键漏检概率，在长上下文任务中以同等预算超越现有无需训练的稀疏注意力基线。

    

    稀疏注意力在每个解码步骤中只使用KV缓存的一小部分，而基于聚类的索引则通过质心对键组进行排序与估计。现有方法依据角度相似性对键进行聚类，然而注意力实际上取决于键与解码查询之间的内积。因此，角度上相近的键可能产生非常不同的logits，导致重要的键在检索和估计两个环节中都被稀释。我们提出了SIEVE，它在由查询分布所诱导的分数空间中对键进行聚类。其优化目标在鲁棒的查询诱导度量下最小化残差logit误差，并对可能成为重要检索目标的键赋予额外的权重。我们证明该目标能够控制注意力估计的误差以及重要键未被检索到的概率。在长上下文基准测试中，SIEVE在同等预算下优于无需训练的稀疏注意力基线方法。

    arXiv:2612.40324v1 Announce Type: cross  Abstract: Sparse attention uses only a small part of the KV cache at each decoding step, while cluster-based indices rank and estimate groups of keys through their centroids. Existing methods cluster keys by angular similarity, even though attention depends on the inner products between keys and decoding queries. Keys that are close in angle can therefore induce very different logits, causing important keys to be diluted in both retrieval and estimation. We introduce SIEVE, which clusters keys in the score space induced by the query distribution. Its objective minimizes residual logit error under a robust query-induced metric and places additional weight on keys that are likely to become important retrieval targets. We show that this objective controls the errors of the attention estimate and the probability that important keys are not retrieved. On long-context benchmarks, SIEVE outperforms training-free sparse-attention baselines at equal budg
    
[^119]: 基于标注审计的以数据为中心的奖励模型去偏方法

    Data-Centric Reward Model Debiasing via Annotation Auditing

    [https://arxiv.org/abs/2612.40318](https://arxiv.org/abs/2612.40318)

    该论文提出利用多方面反馈结构中的“标注预测对比度”来审计标注忠实性，并将对比度校准转换为归一化训练权重，从而以数据为中心的方式对奖励模型进行去偏，缓解奖励破解问题。

    

    基于人类反馈的强化学习依赖于在标注响应上训练的奖励模型来捕捉人类偏好，但标注过程可能会系统性地过度强调诸如响应长度或格式等表面属性。这类偏差会传播到学习到的奖励中，并导致奖励破解问题。虽然多方面反馈提供了更细粒度的监督信号，并已被证明可以提高奖励模型的鲁棒性，但它本身并不能消除标注过程中存在的偏差。我们进一步利用多方面反馈的结构，提出使用“标注预测对比度”（AP-Contrast）来审计标注的忠实性，该方法通过计算以评估准则为条件时标签预测损失的降低程度来衡量标注质量。我们将这些对比度进行校准并转换为归一化的权重，用于奖励模型的训练。大量实验表明，重新加权的方法能够有效削弱学习到的奖励与多个表面属性之间的关联。

    arXiv:2612.40318v1 Announce Type: cross  Abstract: Reinforcement learning from human feedback relies on reward models trained on annotated responses to capture preferences, but the annotations may systematically overemphasize superficial attributes such as response length or formatting. Such biases can propagate into learned rewards and contribute to reward hacking. While multi-aspect feedback offers finer-grained supervision and has been shown to improve reward-model robustness, it does not by itself eliminate biases in the annotation process. We further exploit the structure of multi-aspect feedback to audit annotation faithfulness using \textbf{Annotation Predictive Contrast} (AP-Contrast), the reduction in label prediction loss achieved by conditioning on the evaluation rubric. We calibrate and convert these contrasts into normalized weights for reward-model training. Extensive experiments show that reweighting weakens associations between learned rewards and multiple superficial r
    
[^120]: GLUQuant：利用专家激活几何实现2比特扩散混合专家模型量化

    GLUQuant: Leveraging Expert Activation Geometry for 2-Bit Diffusion MoEs

    [https://arxiv.org/abs/2612.40315](https://arxiv.org/abs/2612.40315)

    本文提出GLUQuant，通过屋顶线分析证明扩散MoE的量化收益界限为2.07比特，并利用GLU专家两个矩阵相反的激活几何结构非均匀地分配两比特，从而实现对扩散混合专家模型的高效两比特量化。

    

    扩散语言模型一次性对整个位置画布进行去噪，而最大的开源扩散语言模型采用混合专家架构，其几乎所有权重都集中在专家张量中。在 DiffusionGemma-26B-A4B 中，专家张量占文本参数的90.4%，占其50.5 GB总存储中的45.7 GB，因此专家张量是内存瓶颈，对它们进行量化对模型压缩至关重要。但这种压缩的收益存在一个上限。针对去噪步骤所呈现的位置数进行屋顶线分析表明，值得量化的宽度存在一个下界，因为低于该界限时，更小的张量不会带来进一步的加速。对于该模型，这个界限是2.07比特，比自回归解码高出26倍，因此扩散混合专家模型真正需要的是一个优秀的两比特量化器。我们的主要发现是：这两个比特不应均匀分配，因为GLU专家的两个矩阵读取的是截然相反的激活几何结构——gate_up 矩阵读取的是该层所有专家共享的子空间，而 down_proj 矩阵读取的是…（摘要截断）

    arXiv:2612.40315v1 Announce Type: cross  Abstract: Diffusion language models denoise a whole canvas of positions at once, and the largest open ones are mixture-of-experts, which puts almost all of their weight in the expert tensors. In DiffusionGemma-26B-A4B they hold 90.4% of the text parameters and 45.7 of its 50.5 GB, so the experts are the memory bottleneck and thus quantising them is critical for model compression. That compression pays off up to a certain point. A roofline over the positions a denoising step presents bounds the width worth quantising to, since below it smaller tensors give no further speedup. For this model the bound is 2.07 bits, 26x higher than for an autoregressive decode, so what a diffusion MoE needs is a good two-bit quantiser. Our main finding is that those two bits should not be allocated evenly, because the two matrices of a GLU expert read opposite activation geometry. gate_up reads a subspace shared by every expert in its layer, while down_proj reads o
    
[^121]: 双相互作用波动力学：计算波系统中的相位相干干涉与耗散积分

    Dual-Interaction Wave Dynamics: Phase-Coherent Interference and Dissipative Integration in Computational Wave Systems

    [https://arxiv.org/abs/2612.40287](https://arxiv.org/abs/2612.40287)

    该论文提出双相互作用波动力学（DIWD），将波演化解耦为受幺正叠加启发的相位相干干涉算子与耗散积分算子这两个互补算子，从而同时解决驱动耗散波系统模拟与异步连续时间序列建模中在不规则时间间隔上保持相位相干相互作用并积分外部驱动的核心难题。

    

    arXiv:2612.40287v1 公告类型：cross。摘要：模拟驱动耗散波系统与建模异步连续时间序列共享一个核心计算挑战：两项任务都必须在分布式模式之间保持相位相干的关系性相互作用，同时又必须在不规则时间间隔（Δt_n）上完成外部驱动的积分。遗憾的是，现有方法存在重大的概念性局限：标准数值积分器在粗粒度不规则间隔上会产生步长刚性或算子分裂误差；启发式神经序列层则将振荡相位混合与耗散幅度衰减混为一谈。在本文中，我们通过引入双相互作用波动力学来攻克这些局限。其指导思想是将波演化解耦为两个互补的算子：(1) 受幺正叠加启发的内部相位相干干涉算子（PadongInterference），用于调制模式的平方模……（原文摘要至此处截断，后续内容缺失）

    arXiv:2612.40287v1 Announce Type: cross  Abstract: Simulating driven-dissipative wave systems and modeling asynchronous continuous-time sequences share a core computational challenge. Both tasks must preserve phase-coherent relational interactions across distributed modes. At the same time, they must integrate external forcing across irregular temporal intervals ($\Delta t_n$). Unfortunately, existing methods suffer from major conceptual limitations. Standard numerical integrators incur step-size stiffness or operator-splitting errors across coarse irregular intervals. Heuristic neural sequence layers conflate oscillatory phase mixing with dissipative amplitude decay. In this paper, we attack these limitations by introducing Dual-Interaction Wave Dynamics (DIWD). The guiding idea is to decouple wave evolution into two complementary operators: (1) an internal phase-coherent interference operator (PadongInterference), motivated by unitary superposition, that modulates modal squared-modul
    
[^122]: 基于对抗性决策支持改进针对智能体的攻击

    Improving Attacks on Agents with Adversarial Decision Support

    [https://arxiv.org/abs/2612.40277](https://arxiv.org/abs/2612.40277)

    本文提出对抗性决策支持框架（ADSH），通过将每次攻击约束为使用固定对抗性工具集的一系列决策，为 LLM 智能体提供了可复用、可学习的提示注入构建方式，实现了针对前沿智能体的最先进攻击性能。

    

    由大语言模型（LLM）驱动的智能体通过使用软件工具来自主地与世界交互，以理解和完成长时间运行的任务。为了评估这类智能体并了解如何使其失效（例如执行不安全的代码或泄露私人信息），红队攻击者必须将对抗性提示与环境信息相协调以创建提示注入；例如，目标智能体可能容易通过电子邮件收件箱被操纵。针对这一问题的现有方法，包括开放式生成和启发式搜索，都依赖于明确定义的启发式规则或经过调优的智能体先验。本文提出的对抗性决策支持框架（ADSH）为 LLM 智能体提供了一个可复用、可学习的抽象，使其能够利用对抗性工具集来构建提示注入。通过将每次攻击约束为使用固定工具集的一系列决策，ADSH 支持的智能体在面对前沿模型时展现出了最先进的对抗性能……

    arXiv:2612.40277v1 Announce Type: new  Abstract: LLM-powered agents interact autonomously with the world by using software tools to understand and complete long-running tasks. To evaluate such agents and understand how they can be led to fail (for example, execute unsafe code or leak private information), a red team attacker must coordinate adversarial prompts with environment information to create prompt injections; for example, a target agent may be vulnerable to manipulation via an email inbox. Contemporary approaches to this problem, including open-ended generation and heuristic search, rely on well-defined heuristics or tuned agent priors. The proposed Adversarial Decision Support Harness (ADSH) provides a reusable, learnable abstraction for LLM agents to construct prompt injections using sets of adversarial tools. By constraining each attack to a series of decisions with fixed sets of tools, ADSH-supported agents demonstrate state-of-the-art adversarial performance against fronti
    
[^123]: 二次直觉的极限：大步长LLM优化中的Hessian旋转

    The Limits of Quadratic Intuition: Hessian Rotation in Large-Step LLM Optimization

    [https://arxiv.org/abs/2612.40275](https://arxiv.org/abs/2612.40275)

    该研究揭示了二次直觉在大步长LLM优化中的局限：由于Hessian特征向量的旋转，学习率乘以最大Hessian特征值可远超经典稳定性阈值2，而诸如投影去除主导特征向量等基于曲率的经典处方在LLM预训练中均告失效。

    

    二次模型已经解释了深度学习优化中的许多现象，这促使我们利用二次理论来设计更好的优化算法。令人惊讶的是，几种源自二次直觉的自然处方在LLM预训练中未能带来预期收益。这些失败促使我们研究二次直觉在大步长优化中的局限。我们识别出四个惊人的现象：(i) 学习率乘以最大Hessian特征值可以远超经典的稳定性阈值2，而其方向性对应量却持续在2附近振荡；(ii) 通过投影去除主导Hessian特征向量以抑制振荡，要么引发严重的损失尖峰，要么无法加速优化；(iii) 沿主导Hessian特征向量移动所能实现的损失下降小得惊人；(iv) 尽管其……（原文摘要在此处截断），模型合并仍无法取代学习率衰减。

    arXiv:2612.40275v1 Announce Type: new  Abstract: Quadratic models have explained many phenomena in deep learning optimization, motivating us to exploit quadratic theory to design better optimization algorithms. Surprisingly, several natural prescriptions derived from quadratic intuition fail to deliver their expected benefits in LLM pretraining. These failures motivate us to investigate the limits of quadratic intuition in large-step optimization. We identify four striking phenomena: (i) the learning rate multiplied by the maximal Hessian eigenvalue can remain far above the classical stability threshold of 2, while its directional counterpart continues to oscillate around 2; (ii) projecting out the leading Hessian eigenvector to suppress oscillations either triggers severe loss spikes or fails to accelerate optimization; (iii) moving along the leading Hessian eigenvector achieves surprisingly little loss reduction; and (iv) model merging fails to replace learning rate decay despite its
    
[^124]: 基于量子赌博机的谱隙无关基态制备

    Gap-Agnostic Ground-State Preparation via Quantum Bandits

    [https://arxiv.org/abs/2612.40272](https://arxiv.org/abs/2612.40272)

    本文提出了基于量子赌博机的基态制备算法，无需预知谱隙下界也无需具有基态重叠保证的初始态，实现了 $\tilde{O}(\alpha\sqrt{d_{\rm eff}}/\Delta)$ 的查询复杂度并给出了匹配下界。

    

    制备哈密顿量的基态是量子计算中的核心任务。现有的近似最优算法都假设已知谱隙的下界，并且能够访问具有保证基态重叠度的初始态。我们提出了两者都不需要的基态制备算法。对于一个范数 $\|H\|\le\alpha$ 的 $n$ 维哈密顿量 $H$（通过哈密顿演化进行访问），我们的算法使用 $\tilde{O}(\alpha\sqrt{d_{\rm eff}}/\Delta)$ 次查询即可制备出唯一的基态，其中 $\Delta$ 是未知的谱隙，$d_{\rm eff}\le n-1$ 是有效激发维度，它按照每个激发能级到基态能量距离的平方倒数对各能级进行加权。对于一类哈密顿量，我们证明了下界 $\Omega(\alpha\sqrt{d_{\rm eff}}/\Delta)$，该下界在多对数因子范围内与上界的依赖关系相匹配。这一上界永远不会比冷启动基线 $\tilde{O}(\alpha\sqrt{n}/\Delta)$ 更差。

    arXiv:2612.40272v1 Announce Type: cross  Abstract: Preparing the ground state of a Hamiltonian is a central task in quantum computation. Existing near-optimal algorithms assume both a known lower bound on the spectral gap and access to an initial state with guaranteed ground-state overlap. We give ground-state preparation algorithms that require neither. For an $n$-dimensional Hamiltonian $H$ with $\|H\|\le\alpha$, accessed through Hamiltonian evolution, our algorithm prepares a unique ground state using $\tilde{O}(\alpha\sqrt{d_{\rm eff}}/\Delta)$ queries, where $\Delta$ is the unknown spectral gap and $d_{\rm eff}\le n-1$ is an effective excitation dimension that weights each excited level by its inverse squared distance from the ground energy. For a class of Hamiltonians, we prove lower bound $\Omega(\alpha\sqrt{d_{\rm eff}}/\Delta)$ matching this dependence up to polylogarithmic factors. This upper bound is never worse than the cold-start baseline $\tilde{O}(\alpha\sqrt{n}/\Delta)$
    
[^125]: 深度强化学习的认证鲁棒性：综述

    Certified Robustness for Deep Reinforcement Learning: A Survey

    [https://arxiv.org/abs/2612.40271](https://arxiv.org/abs/2612.40271)

    该综述首次系统性地聚焦于深度强化学习中的认证鲁棒性，填补了现有综述将认证鲁棒性与经验鲁棒性混为一谈、缺乏专门分类体系的空白。

    

    深度强化学习（DRL）在人工智能（AI）中扮演着至关重要的角色，并在解决序列决策问题方面取得了显著进展。鲁棒性对于DRL智能体抵御导致误导信号的环境噪声或对抗性噪声而言至关重要。认证鲁棒性代表了一种更强大的方法，因为它提供了理论保证，确保在预定义界限内的所有可能扰动下均具有可靠性；而经验性方法仅能为所评估的攻击实例提供证据，并不能保证对所有可容许扰动的鲁棒性。现有的关于鲁棒DRL的综述要么仅顺带提及认证技术，要么将其与经验鲁棒性混为一谈，使得该领域缺乏专门的分类体系与分析。这促使我们开展一项专门聚焦于DRL认证鲁棒性的全面综述。特别是，我们提出了首个系统性的……

    arXiv:2612.40271v1 Announce Type: new  Abstract: Deep Reinforcement Learning (DRL) plays a crucial role in Artificial Intelligence (AI) and has made remarkable advances in solving sequential decision-making problems. Robustness is essential for DRL agents in defending against environmental or adversarial noise that causes misleading signals. Certified robustness represents a more powerful method, as it offers a theoretical guarantee that ensures reliability across all possible perturbations within a predefined bound, while empirical methods provide evidence only for evaluated attack instances and do not guarantee robustness against all admissible perturbations. Existing surveys on robust DRL either treat certification only in passing or conflate it with empirical robustness, leaving the field without a dedicated taxonomy or analysis. This motivates us to conduct a comprehensive survey that focuses exclusively on certified robustness in DRL. Particularly, we propose the first systematic
    
[^126]: 基于强化学习的渐进域自适应最优迁移路径学习

    Learning Optimal Transfer Paths for Gradual Domain Adaptation via Reinforcement Learning

    [https://arxiv.org/abs/2612.40257](https://arxiv.org/abs/2612.40257)

    该论文提出一种基于强化学习的框架，将渐进域自适应中的迁移路径选择形式化为序贯决策问题，利用基于Wasserstein距离的无监督奖励在训练中动态选择中间域及其顺序，无需目标标签即可学习最优迁移路径，从而平衡适应效率与累积误差。

    

    在渐进域自适应（GDA）中，选择一条最优迁移路径——即访问哪些中间域以及以何种顺序访问——至关重要却长期未被充分研究，因为它强烈影响适应过程的稳定性、效率和最终准确率。先前的工作通常固定中间域的数量和排序，导致适应效率与累积误差之间的权衡。为解决这一局限，我们将路径学习形式化为一个序贯决策问题，并提出一个强化学习（RL）框架，在训练过程中动态选择中间域。我们的方法采用基于解耦潜在嵌入之间Wasserstein距离的无监督代理奖励，从而在无需目标标签的情况下实现策略学习。我们通过域间Wasserstein距离估计最优中间域数量，并将该估计编码为奖励先验，以避免路径过于稀疏或过于密集。

    arXiv:2612.40257v1 Announce Type: new  Abstract: Selecting an optimal transfer path, defined by which intermediate domains to visit and in what order, is crucial yet underexplored in Gradual Domain Adaptation (GDA), as it strongly influences stability, efficiency, and final accuracy. Prior works typically fix both the number and the ordering of domains, leading to a tradeoff between adaptation efficiency and cumulative error. To address this limitation, we formulate path learning as a sequential decision problem and propose a reinforcement learning (RL) framework that dynamically selects intermediate domains during training. Our method uses an unsupervised surrogate reward based on Wasserstein distances between disentangled latent embeddings, enabling policy learning without target labels. We estimate the optimal number of intermediate domains via inter-domain Wasserstein distances and encode this estimate as a reward prior, discouraging both overly sparse and overly dense paths. A con
    
[^127]: 时序链接预测中从采样候选列表中学习“捷径”

    Shortcut Learning From Sampled Candidate Lists in Temporal Link Prediction

    [https://arxiv.org/abs/2612.40226](https://arxiv.org/abs/2612.40226)

    本文发现时序图基准（TGB）的采样候选列表可通过恒定的历史负样本数量“泄露”正确答案，且用历史负样本训练会使排序器学到一种被这类列表奖励、可被抵消但难以完全消除的捷径偏移。

    

    时序链接预测器在训练时使用采样的负样本，并在采样的候选列表上进行评估，这两种采样机制共同塑造了排序器所学习的内容。本文在时序图基准（TGB）上对这两者进行研究，该基准的候选列表中最多有一半的负样本来自源节点过去访问过的目的地。这些列表可能会“泄露”自身的答案：对于历史较长的源节点，每个列表所含的历史负样本数量相同，因此一个源节点之前访问过的正样本会使该计数再加一。对四个随附测试文件的逐条查询审计证实了这一现象。随后，我们训练了对数线性、多层感知机（MLP）、列表感知和 DyGFormer 四种排序器。使用历史负样本训练会给对数线性排序器和 MLP 排序器带来一个偏移量，该偏移量在 tgbl-review 和 tgbl-comment 的列表上会受到奖励，而在均匀采样列表上会受到惩罚。减去对数采样概率可以完全消除 MLP 的这一偏移，但对对数线性排序器只能部分消除。

    arXiv:2612.40226v1 Announce Type: new  Abstract: Temporal link predictors are trained against sampled negatives and evaluated on sampled candidate lists, and both samplers shape what a ranker learns. In this paper, we study both on the Temporal Graph Benchmark (TGB), whose lists draw up to half of their negatives from the past destinations of the source. These lists can reveal their own answer, because for a source with a long history, every list holds the same number of historical negatives, and hence a positive that the source has visited before adds one more. An audit confirms this on every query of four shipped test files. We then train log-linear, multilayer perceptron (MLP), list-aware, and DyGFormer rankers. Historical training negatives give the log-linear and MLP rankers an offset that the lists of tgbl-review and tgbl-comment reward and uniform lists penalize. Subtracting the log sampling probability removes this offset for the MLP but only in part for the log-linear ranker. 
    
[^128]: Astra-Attn：面向视频扩散Transformer的基于路由与分配的自适应稀疏注意力

    Astra-Attn: Adaptive Sparsity Through Routing and Allocation for Video Diffusion Transformers

    [https://arxiv.org/abs/2612.40216](https://arxiv.org/abs/2612.40216)

    Astra-Attn 是一种无需训练的自适应稀疏注意力方法，通过在稠密预热步骤中动态测量各注意力头的误差并据此分配精确计算预算，在约 85% 稀疏度下使视频扩散 Transformer 的生成质量相比 Sol-Attn 提升了 0.30–2.48 dB PSNR。

    

    稀疏注意力通过精确计算选定的块并对其余部分进行近似来加速视频扩散过程。相同的精确块比例在不同的注意力头和不同的生成请求之间可能产生差异极大的误差。我们提出了 Astra-Attn（通过路由与分配实现的自适应稀疏性），这是一种无需训练的方法，它利用最后的稠密预热步骤来估计每个注意力头的投影误差如何随其精确块的分配数量而变化。Astra-Attn 基于这些测量结果分配预算，并通过池化注意力质量以及键沿查询方向的变化，对每个查询行内的块进行排序。该分配是针对当前请求进行拟合的，无需离线的注意力头查找表。在约 85% 的匹配参考稀疏度下，Astra-Attn 在 Wan2.1-14B、HunyuanVideo-13B 和 LTX-2.3-22B 三个模型上，相比 Sol-Attn 将相对于稠密输出的 PSNR 提升了 0.30–2.48 dB。在这些工作点上，它在所评估的方法中还取得了最低的 LPIPS。

    arXiv:2612.40216v1 Announce Type: cross  Abstract: Sparse attention accelerates video diffusion by computing selected blocks exactly and approximating the rest. The same fraction of exact blocks can produce very different errors across heads and across generation requests. We introduce \textbf{Astra-Attn} (Adaptive Sparsity Through Routing and Allocation), a training-free method that uses the final dense warm-up step to estimate how each head's projected error changes with its allocation of exact blocks. Astra-Attn allocates a budget using these measurements and ranks blocks within each query row by pooled attention mass and key variation along the query direction. The allocation is fitted on the current request without an offline head table. At matched reference sparsities near 85\,\%, Astra-Attn improves PSNR to the dense output by 0.30--2.48\,dB over Sol-Attn across Wan2.1-14B, HunyuanVideo-13B and LTX-2.3-22B. It also yields the lowest LPIPS among the evaluated methods at these ope
    
[^129]: 基于词袋波形特征的跨数据集脑电独立成分分类

    Cross-Dataset EEG Independent Component Classification Using Bag-of-Waves Features

    [https://arxiv.org/abs/2612.40213](https://arxiv.org/abs/2612.40213)

    本文提出了一种可解释的词袋波形特征表示方法，仅利用时间特征并结合无监督的逐受试者特征重加权策略，实现了在不同记录条件和设备下的稳健跨数据集脑电独立成分分类。

    

    对脑电图（EEG）独立成分进行分类可以实现伪迹去除和去噪脑信号分析。ICLabel作为标记独立成分（IC）的默认工具，是在多个数据集上使用专家标签和众包标签训练而成的；然而，ICLabel依赖于独立成分的空间特征（头皮地形图），其时间特征仅限于频谱和自相关。本研究探索仅使用能够捕捉波形形态的时间特征，通过在单一数据集上训练分类器并进行协变量偏移校正，来泛化到不同的记录条件和设备。我们提出了一种可解释的词袋波形（BoWav）特征表示，用于实现稳健的跨数据集独立成分分类，该表示通过平移不变的聚类方法来捕捉波形形态。为了将源数据集上训练得到的特征权重适配到新数据集，我们引入了一种无监督的、针对单个受试者的特征重加权方法（原文在此处截断）

    arXiv:2612.40213v1 Announce Type: new  Abstract: Classifying independent components of electroencephalogram (EEG) enables artifact removal and denoised brain signal analysis. Trained on a diversity of datasets with expert and crowd-sourced labels, ICLabel is the default tool for labeling independent components (ICs); however, ICLabel relies on an IC's spatial features (scalp map), and its temporal features are limited to the spectrum and autocorrelation. Here we explore using only temporal features that capture waveform morphology with classifiers trained on one dataset and a covariate shift correction to generalize across different recording conditions and equipment. We propose an interpretable Bag-of-Waves (BoWav) feature representation for robust cross-dataset IC classification, which captures waveform morphology through shift-invariant clustering. To adapt the source-trained feature weighting to a new dataset, we introduce an unsupervised, per-subject feature reweighting that match
    
[^130]: Godwit：在单次生成过程中燃烧模型权重以换取 KV 缓存空间

    Godwit: Burning Model Weights for KV Cache During a Single Generation

    [https://arxiv.org/abs/2612.40182](https://arxiv.org/abs/2612.40182)

    该论文提出 Godwit 耐力推理（GEI），让模型在单次生成中不可逆地“燃烧”自身权重并将释放的内存转给 KV 缓存，将问题建模为有限时域控制并用动态规划求解燃烧调度，从而突破固定内存对生成长度的限制。

    

    固定权重的语言模型存在一个硬性极限：一旦权重 W 与不断增长的键值（KV）缓存占满设备内存 M，生成就被迫停止。我们研究 Godwit 耐力推理（GEI），其中具有嵌套子配置的模型在单次生成过程中只能向下地“燃烧”自身权重，并将释放的内存转交给 KV 缓存。我们将该问题表述为在约束 W(c_t)+K_t ≤ M 下、具有不可逆燃烧特性的有限时域控制问题，通过动态规划燃烧调度进行求解，并测量了该方法所依赖的三个条件。何时燃烧能带来帮助：任务累积的上下文内存必须与可燃烧的权重预算相当；在当前经过嵌套训练的检查点上，这一条件仅在批量服务场景下成立，而非单序列推理。框架必须提供什么：每个燃烧级别必须是单一分配且不保留任何权重，并且缓存必须能够在无需重新拷贝的情况下增长。

    arXiv:2612.40182v1 Announce Type: cross  Abstract: A language model that holds its weights fixed has a hard horizon: once the weights $W$ and the growing key-value (KV) cache fill the device memory $M$, generation stops. We study Godwit Endurance Inference (GEI), in which a model with nested sub-configurations burns its own weights during a single generation, downward only, and hands the freed memory to the KV cache. We formulate the problem as finite-horizon control under the constraint $W(c_t)+K_t \le M$ with irreversible burning, solved by a dynamic-programming burn schedule, and measure the three conditions the method depends on. When burning can help: the context memory a task accumulates must be comparable to the burnable weight budget; on current trained-nesting checkpoints this holds under batched serving rather than for a single sequence. What a framework must provide: each burn level must be one allocation shared with no kept weight, and the cache must grow without recopying.
    
[^131]: 产品误差网络：面向美国本土雷达降雨误差概率性偏差校正的深度学习框架

    Product Error Networks: A Deep Learning Framework for Probabilistic Bias Correction of Radar Rainfall Errors across CONUS

    [https://arxiv.org/abs/2612.40160](https://arxiv.org/abs/2612.40160)

    本文提出“产品误差网络”这一深度学习框架，首次在美国本土全范围内实现对雷达降雨产品的概率性偏差校正，提供小时级的偏差与不确定性估计，克服了以往研究局限于区域尺度且仅针对日降水确定性校正的不足。

    

    地面雷达网络在大范围区域内提供近实时的降水观测，为整个美国本土（CONUS）的交通管理者、航空人员、水文学家和气象学家提供重要的决策支持。出于实际原因，原始雷达观测数据被处理成网格化数据集，以便进一步应用于水文建模、水量平衡研究和预报验证等场景。然而，这些产品在存在覆盖缺口和复杂山地地形的地区会显著退化，包括加利福尼亚州和太平洋西北部的大片区域。虽然已有机器学习方法被提出用于确定性偏差校正，但以往研究仅限于区域或局地尺度，并且关注的是日降水而非小时降水。在实践中，利益相关者需要覆盖全美范围的产品偏差和不确定性的小时级估计，以便做出明智的决策并支持……

    arXiv:2612.40160v1 Announce Type: new  Abstract: Ground radar networks supply near-real-time precipitation observations over large areas, providing essential decision support to transportation managers, aviators, hydrologists, and meteorologists across the contiguous United States (CONUS). For practical reasons, raw radar observations are processed into gridded datasets that enable additional applications to hydrologic modeling, water balance studies, and forecast validation. However, these products are known to degrade substantially in regions with coverage gaps and complex mountainous terrain, including large swaths of California and the Pacific Northwest. While machine learning methods have been proposed for deterministic bias correction, prior studies have been limited to regional or local scales and focus on daily rather than hourly precipitation. In practice, stakeholders need hourly estimates of both product bias and uncertainty across the U.S. to make informed decisions and sup
    
[^132]: 扩散华尔兹：基于扩散先验的三步MCMC后验采样

    Diffusion Waltz: MCMC Posterior Sampling with Diffusion Priors in Three Steps

    [https://arxiv.org/abs/2612.40150](https://arxiv.org/abs/2612.40150)

    提出“扩散华尔兹”MCMC方法，以SDEdit风格加噪-去噪为提议并结合Metropolis-Hastings校正实现精确后验采样，将pCN严格推广至学习先验设定且无需评估先验密度，配合条件加噪加速收敛，在非线性逆问题上达到或超越现有基线的重建精度与不确定性校准。

    

    预训练扩散模型是求解逆问题的强大先验，但在非线性、甚至可能不可微的正演模型下进行后验采样仍然具有挑战性。我们提出了扩散华尔兹（diffusion waltz），这是一种MCMC方法，它以SDEdit风格的加噪-去噪作为提议，并通过Metropolis-Hastings校正从后验中进行精确采样。我们证明这种采样机制严格地将预条件Crank-Nicolson（pCN）方法推广到学习先验的设定中，并且与pCN一样，无需评估先验密度即可从后验中采样。为加速数据失配项的收敛，我们进一步引入了条件加噪，在保持精确性的同时将观测信息直接注入提议中。在一系列非线性逆问题上，无论是否可获得梯度信息，扩散华尔兹在重建精度和不确定性校准方面均达到或超越了现有基线方法。

    arXiv:2612.40150v1 Announce Type: new  Abstract: Pretrained diffusion models are powerful priors for inverse problems, but posterior sampling under nonlinear, and possibly non-differentiable, forward models remains challenging. We introduce diffusion waltz, an MCMC method that uses SDEdit-style noising-denoising as a proposal, corrected via Metropolis-Hastings to sample exactly from the posterior. We show that this sampling mechanism strictly generalizes preconditioned Crank-Nicolson (pCN) to learned prior settings, and, like pCN, can sample from the posterior without ever evaluating the prior density. To accelerate convergence of data misfit, we further introduce conditional noising, which injects observation information directly into the proposal while preserving exactness. Across a range of nonlinear inverse problems, with or without access to gradients, diffusion waltz matches or outperforms existing baselines in reconstruction accuracy and uncertainty calibration.
    
[^133]: 当价值差异在连续时间强化学习中失去精度时

    When Value Differences Lose Precision in Continuous-Time Reinforcement Learning

    [https://arxiv.org/abs/2612.40149](https://arxiv.org/abs/2612.40149)

    针对连续时间强化学习中低精度下两个相近价值相减导致精度丢失的问题，本文提出利用计算除差将价值变化量在网络中传播（割线法），既保留了线性二次调节器任务的增益，又将七位精度下定价任务的回报从0.292大幅提升至0.894。

    

    在连续时间强化学习中，评论家可能需要根据相隔几毫秒的两次观测来估计价值变化的速度。在低精度下，两个价值可能被舍入为相同的数字。我们研究了两种避免对它们做减法的方法。第一种方法使用初始状态处价值函数的斜率。在模拟的七位小数精度下，这种切线方法在512 Hz线性二次调节器（LQR）上将平均归一化回报提高了0.241，但在定价任务中却使其降低了0.640。在定价任务中，即使很短的时间区间也可能包含企业挂牌价格的大幅跳跃，使得初始斜率难以准确反映价值的变化。我们的第二种方法利用计算除差（computational divided differencing）将整个变化量在网络中传播。在一个使用30个全新配对随机种子的独立实现中，这种割线方法保留了对调节器任务的增益，并将七位精度下的定价任务回报从切线方法的0.292提升至0.894，接近（原文在此处截断）

    arXiv:2612.40149v1 Announce Type: cross  Abstract: In continuous-time reinforcement learning, a critic may have to estimate how fast its value changes from two observations a few milliseconds apart. At low precision, both values can round to the same number. We study two ways to avoid subtracting them. The first uses the slope of the value function at the initial state. With emulated seven-bit fraction precision, this tangent improves mean normalized return by $0.241$ on a $512$ Hz linear quadratic regulator but reduces it by $0.640$ in a pricing task. In pricing, even a short interval can contain a large jump in the firm's posted price, making the initial slope a poor guide to the change in value. Our second approach propagates the entire change through the network using computational divided differencing. In a separate implementation with $30$ fresh paired seeds, this secant retains the regulator gain and raises seven-bit pricing return from $0.292$ with the tangent to $0.894$, match
    
[^134]: 自适应宏观学习

    Adaptive Macro Learning

    [https://arxiv.org/abs/2612.40148](https://arxiv.org/abs/2612.40148)

    本论文研究并识别了微观反馈何时能够有效改善宏观目标，并提出了一种有原则的自适应方法，利用丰富但不完美的微观反馈引导梯度更新，从而切实提升长时程任务（如LLM智能体、推荐系统、对话系统）的宏观层面性能。

    

    arXiv:2612.40148v1 公告类型：新论文 摘要：面向长时程任务的交互学习（如基于大语言模型的智能体任务、推荐系统和对话系统）对现实世界的部署至关重要。在许多此类系统中，所关注的主要目标往往要经过很长时间才能获得（例如，网络购物智能体的一轮任务结束后的结果、推荐系统中多轮交互后的结果），但由于奖励稀疏、信用分配困难和长上下文等问题，优化这一宏观目标十分困难。为克服这些挑战，近期研究提出了将密集的微观反馈与稀疏的宏观反馈相结合的启发式方法。在本工作中，我们研究并识别了微观反馈能够改善所关注宏观目标的条件。随后，我们提出了一种有原则的方法，以利用丰富但不完美的微观反馈，使得整体梯度更新能够提升宏观层面的性能。在合成任务上的实证分析表明，我们的方法能够在……条件下进行自适应调整（原文摘要在此处截断）。

    arXiv:2612.40148v1 Announce Type: new  Abstract: Interactive learning for long-horizon tasks, such as LLM-based agentic tasks, recommender systems, and dialogue systems is crucial for real world deployment. In many of these systems, the primary objective of interest is available after a long horizon (e.g., episode outcome of a web shopping agent, outcome after multi-turn interaction in a recommender system) but optimizing for this macro outcome is difficult due to sparse rewards, credit assignment issues, and long context. To overcome these challenges, recent research proposes heuristics that use dense micro feedback with sparse macro feedback. In this work, we study and identify the conditions where micro feedback can improve the macro objective of interest. We then propose a principled method to leverage rich but imperfect micro feedback such that the overall gradient update improves the macro level performance. Empirical analysis on a synthetic task shows that our method adapts unde
    
[^135]: 具有多个最优臂的老虎机的极小极大最优遗憾

    Minimax Optimal Regret for Bandits with Multiple Optimal Arms

    [https://arxiv.org/abs/2612.40129](https://arxiv.org/abs/2612.40129)

    本文通过提出基于二进制分片剥离和近最优臂保留的两种新算法，并建立匹配的上下界，完全解决了具有多个最优臂的多臂老虎机的极小极大遗憾问题。

    

    我们研究具有多个最优臂的多臂老虎机问题，这一设定源于许多候选者表现同样出色的实际决策应用。对于在时间范围 T 内具有 A 个最优臂的 K 臂老虎机，其极小极大遗憾已知为 $\widetilde{\Theta}\Big(\frac{K-A}{\sqrt{KA}}\sqrt{T}\Big)$，但现有上下界之间的差距可能高达 $\log^{3/2} T \log^{1/2} K$ 因子。在本文中，我们弥合了这一差距。我们首先针对 A ≤ K/2 和 A ≥ K/2 两种情形分别提出两种新算法，其核心思想是对时间范围进行二进制分片剥离以及在各轮迭代中保留一个近最优臂。我们证明当 A ≤ K/2 时它们达到遗憾 $O\big(\sqrt{KT/A}\big)$，当 A ≥ K/2 时达到 $O\Big(\frac{K-A}{K}\sqrt{T}\Big)$。我们进一步为这两种情形建立了匹配的下界。综上，我们的上界和下界共同确定了具有多个最优臂的老虎机的极小极大遗憾。

    arXiv:2612.40129v1 Announce Type: new  Abstract: We study multi-armed bandits with multiple optimal arms, a setting motivated by practical decision-making applications in which many candidates perform equally well. For $K$-armed bandits with $A$ optimal arms over horizon $T$, the minimax regret is known to be $\widetilde{\Theta}\Big(\frac{K-A}{\sqrt{KA}}\sqrt{T}\Big)$, but the gap between the existing upper and lower bounds can be as large as a $\log^{3/2} T \log^{1/2} K$ factor. In this paper, we close this gap. We first propose two novel algorithms, for the regimes $A \leq K/2$ and $A \geq K/2$ respectively, based on dyadic peeling of the horizon and the retention of a near-optimal arm across iterations. We show that they achieve regret $O\big(\sqrt{KT/A}\big)$ when $A \leq K/2$ and $O\Big(\frac{K-A}{K}\sqrt{T}\Big)$ when $A \geq K/2$. We further establish matching lower bounds for both regimes. Together, our upper and lower bounds settle the minimax regret of bandits with multiple o
    
[^136]: 当微调分类器与大语言模型达成一致时，对现场报告中的罕见失效模式进行编码

    Coding rare failure modes in field reports when a fine-tuned classifier and a large language model agree

    [https://arxiv.org/abs/2612.40128](https://arxiv.org/abs/2612.40128)

    提出一种分类器与LLM的一致性判定规则，在约150万份医疗设备和飞机现场报告中，将正确识别的罕见失效模式代码数量提升至分类器的1.4至2.4倍且不增加误报，而LLM调用仅需处理其中0.65%至3.7%的报告。

    

    失效事件通过现场报告上的代码按模式进行统计，而微调分类器很少分配罕见失效模式的代码。给定代码列表的大语言模型（LLM）无需训练报告即可说出罕见代码，但也会将它们放置到许多其他报告上。我们提出了一种一致性规则：仅当某个罕见代码是分类器前五名中排名最高的罕见代码，且一个未看到该排名的LLM在回答中也说出该代码时，才将其放置。我们在约150万份清理后的医疗器械和飞机使用困难报告上，使用两个开源权重LLM对该规则进行了测试，这些报告于2025年1月至2026年10月期间在训练中出现过的代码下提交。该规则正确放置的罕见代码数量达到分类器的1.4至2.4倍，且未增加错误放置，LLM调用仅占报告总数的0.65%至3.7%。在四个流年度中的三个里，它发现了更多罕见失效模式，并在全部四个流年度中保持更少的误报。对于不含罕见代码的报告……

    arXiv:2612.40128v1 Announce Type: cross  Abstract: Failures are counted by mode from codes on field reports, and a fine-tuned classifier seldom assigns the codes of rare failure modes. A large language model (LLM) given the code list can name rare codes without training reports, but also places them on many other reports. We propose an agreement rule: a rare code is placed only when it is the highest-ranked rare code within the classifier's top five and an LLM that answers without seeing this ranking names it. We test it with two open-weight LLMs on about 1.5 million cleaned medical device and aircraft service difficulty reports, filed from January 2025 to October 2026 under codes seen in training. The rule places 1.4 to 2.4 times as many rare codes correctly as the classifier, without more false placements, with LLM calls on 0.65% to 3.7% of reports. It finds more rare failure modes in three of four stream-years, with fewer false alarms in all four. For the reports without a rare code
    
[^137]: 当模型偏爱人类强烈拒绝的内容：开放式领域中的修订

    When Models Prefer What Humans Strongly Reject: Revision in Open-Ended Domains

    [https://arxiv.org/abs/2612.40127](https://arxiv.org/abs/2612.40127)

    该论文提出SlopBench压力测试基准，揭示前沿大模型在开放式写作的十六轮递归修订中压倒性地偏好深度修订版本（Claude达98-100%，GPT达69-86%），而人类仅8%的情况下认可该版本，暴露出模型评估器与人类判断之间严重的偏好背离。

    

    AI系统越来越多地使用前沿语言模型来改进答案，并判断答案是否有所改进。这将优化器与评估器耦合在一起，而评估器可能与优化器共享相同的盲点。我们提出了SlopBench，这是针对开放式概念领域中这一失效模式的压力测试——在此类领域中，不存在能够判定一次修订是否真正改进了答案的二值验证器。SlopBench追踪了Opus 4.8撰写的50个答案经过十六轮递归修订的全过程，并使用五个Claude系列和三个GPT系列的评判模型对其进行评估。经过十六轮修订后，Claude系列评判模型在98-100%的比较中选择了深度修订的最终版本而非初始文章，GPT系列评判模型的比例为69-86%。相比之下，人类仅在8.0%的判断中选择了深度修订的最终版本——这与前沿模型的偏好形成了压倒性的分歧。SlopBench表明，针对整篇文章的批评-修订循环能够为前沿模型评判者产生强大的改进信号，即使……（原文摘要至此截断）

    arXiv:2612.40127v1 Announce Type: new  Abstract: AI systems increasingly use frontier language models both to improve an answer and to judge whether it improved. This couples the optimizer to an evaluator that may share its blind spots. We introduce SlopBench, a stress test for this failure mode in open-ended conceptual domains, where no binary verifier can determine whether a revision improved the answer. SlopBench follows 50 answers written by Opus 4.8 through sixteen rounds of recursive revision and evaluates them with five Claude-family and three GPT-family judges. After sixteen rounds, Claude judges choose the deeply revised endpoint over the initial essay in 98-100% of comparisons, while GPT judges do so in 69-86%. By contrast, humans choose the deeply revised endpoint in only 8.0% of judgments -- an overwhelming divergence from frontier model preferences. SlopBench shows that whole-essay critique-revision can create a powerful improvement signal for frontier model judges even as
    
[^138]: VegBench：利用专家野外调查评估地理空间模型的生态分辨率

    VegBench: Evaluating the Ecological Resolution of Geospatial Models with Expert Field Surveys

    [https://arxiv.org/abs/2612.40122](https://arxiv.org/abs/2612.40122)

    本文提出首个评估地理空间模型生态系统分层分类能力的基准VegBench，基于加州43,227次专家野外调查，发现现有最佳地理空间基础模型虽能捕捉宏观生态结构，但在细粒度植被类型区分上仍表现不足。

    

    生态系统分类是生态建模和保护决策的重要组成部分。我们推出了VegBench，这是首个专注于评估模型对生态系统分层分类还原能力的地理空间基准，涵盖从粗略分组（如森林与沙漠）到精细尺度植被类型的分类，后者对于保护濒危物种和减轻野火风险等多种生态任务具有重要价值。VegBench将数十年来专家在加利福尼亚州全州收集的植被分类和精度评估野外调查进行了标准化，用于地理空间模型基准测试，涵盖359个植被联盟的43,227次调查。我们利用VegBench将现代地理空间基础模型与遥感及环境协变量基线方法进行比较，发现即使是目前最先进的模型也能捕捉宏观生态结构，但当生态分辨率接近所需的细粒度区分时，其表现仍不尽如人意。

    arXiv:2612.40122v1 Announce Type: cross  Abstract: Categorizing ecosystems is an important component of both ecological modeling and conservation decision-making. We introduce VegBench, the first geospatial benchmark to focus on how well models recover hierarchical categorization of ecosystems, from coarse groupings (i.e. forest vs. desert) down to fine-scale vegetation types useful for diverse ecological tasks like protecting threatened species and mitigating wildfire. VegBench standardizes decades of expert-collected vegetation classification and accuracy assessment field surveys across the state of California for the purposes of geospatial model benchmarking, spanning 43,227 surveys of 359 vegetation alliances. We utilize VegBench to compare modern geoFMs against remote sensing and environmental covariate baselines, and find that even the best current models can capture broad ecological structure but fall short as ecological resolution approaches the fine-grained distinctions requir
    
[^139]: 带有偏离线数据的混合线性老虎机

    Hybrid Linear Bandits with Biased Offline Data

    [https://arxiv.org/abs/2612.40103](https://arxiv.org/abs/2612.40103)

    本文提出Hybrid LinUCB算法，通过构建双置信椭球将有偏离线数据与在线学习相结合，并给出了同时刻画离线数据特征值与偏差证书依赖关系的遗憾上界。

    

    线性老虎机因其广泛的应用和坚实的理论基础而得到了广泛研究。然而，纯在线算法往往面临高昂的探索成本，而纯离线方法则严重依赖于离线数据的质量。为了弥补这一差距，我们研究了一种混合设定，即在在线学习开始之前可以获得（有偏的）离线数据。我们提出了Hybrid LinUCB算法，该算法通过构建两个置信椭球来在偏差与离线数据规模之间进行权衡，从而同时利用离线与在线信息。对于$N$个离线动作向量$b_s\in\mathbb{R}^d$，令$\Sigma_0=\sum_{s=1}^N b_sb_s^\top$表示离线Gram矩阵。我们推导了在$T$轮在线交互中的遗憾上界，该上界刻画了其对特征值$\{\lambda_k(\Sigma_0)\}_{k=1}^d$以及对有效偏差证书$V\ge\|\theta_*-\theta^{\mathrm{off}}\|_2$的依赖关系，其中$\theta_*$与$\theta^{\mathrm{off}}$分别为……

    arXiv:2612.40103v1 Announce Type: new  Abstract: Linear bandits have been extensively studied due to their broad applications and solid theoretical foundations. However, purely online algorithms often suffer from high exploration costs, while purely offline approaches critically depend on the quality of offline data. To bridge this gap, we study a hybrid setting where (biased) offline data is available before online learning. We propose Hybrid LinUCB, an algorithm that leverages both offline and online information by constructing two confidence ellipsoids to trade off bias against the size of offline data. For $N$ offline action vectors $b_s\in\mathbb{R}^d$, let $\Sigma_0=\sum_{s=1}^N b_sb_s^\top$ denote the offline Gram matrix. We derive regret upper bounds over $T$ online rounds that capture the dependence on the eigenvalues $\{\lambda_k(\Sigma_0)\}_{k=1}^d$ and on a valid bias certificate $V\ge\|\theta_*-\theta^{\mathrm{off}}\|_2$, where $\theta_*$ and $\theta^{\mathrm{off}}$ are th
    
[^140]: Blink：面向机器人基础模型的高效自我中心视频标注

    Blink: Efficient Egocentric Video Labeling for Robot Foundation Models

    [https://arxiv.org/abs/2612.40092](https://arxiv.org/abs/2612.40092)

    Blink利用自我中心视频中头部运动缓慢且视频编解码器已捕获运动向量这一特性，避免在每一帧上运行视觉SLAM，将GPU计算精确用于需要之处，从而大幅提升面向机器人基础模型的自我中心视频标注效率。

    

    机器人基础模型越来越多地在自我中心视频上进行训练，这些视频由人们在执行日常任务时佩戴头戴式摄像头录制，最大的数据集已经超过一百万小时。在这类视频用于训练之前，每一帧都需要标注佩戴者头部和手部的姿态。现有的标注流水线通过在每一帧上运行视觉同步定位与地图构建（SLAM）来获取头部姿态，这占据了其端到端时间的74%-85%，并导致GPU成本随语料库规模线性增长。我们观察到，SLAM是为任意视频设计的，而自我中心操作视频的范围要窄得多：头部移动缓慢且不均匀，并且视频编解码器已经将这种运动捕获为运动向量。在本文中，我们提出了Blink，一个利用这些特性将GPU时间精确地花费在需要之处的自我中心视频标注系统。Blink追踪……（原文摘要到此截断）

    arXiv:2612.40092v1 Announce Type: cross  Abstract: Robot foundation models are increasingly trained on egocentric video, recorded by people who wear head-mounted cameras while performing everyday tasks. The largest corpora already exceed a million hours. Before such video can be used for training, every frame must be labeled with the poses of the wearer's head and hands. Existing labeling pipelines obtain the head pose by running visual Simultaneous Localization and Mapping (SLAM) on every frame, which accounts for 74%-85% of their end-to-end time and makes their GPU cost grow linearly with the size of the corpus. We observe that SLAM is designed for arbitrary video, whereas egocentric manipulation video is much narrower: the head moves slowly and unevenly, and the video codec has already captured its motion as motion vectors. In this paper, we present Blink, an egocentric video labeling system that exploits these properties to spend GPU time precisely where it is needed. Blink tracks 
    
[^141]: 学习平衡态中的几何记忆阈值与隐藏偏差

    Geometric Memory Thresholds and Hidden Bias in Learning Equilibrium States

    [https://arxiv.org/abs/2612.40083](https://arxiv.org/abs/2612.40083)

    本文证明了一个仅由生成顺序中最长键跨度决定的几何记忆阈值 R(π)——它与温度和关联长度无关——精确刻画了自回归神经采样器能否精确表示平衡态，并揭示了低于阈值时训练模型通过产生多体补偿相互作用而引入的隐藏偏差。

    

    自回归神经采样器通过将空间相互作用映射为一系列条件概率来学习平衡态。当每个条件概率仅依赖于最近生成的 r 个自旋时，生成顺序决定了能否实现精确表示。我们证明，对于具有有限能量的有限状态系统，当且仅当 r ≥ R(π) 时才存在精确的 reach-r 表示，其中 R(π) 是生成顺序 π 中最长的键跨度，该结果可直接推广到多体相互作用。对于固定的相互作用图，这一几何记忆阈值在所有有限正温度下都是相同的，与关联长度无关。低于该阈值时，学习到的哈密顿量中所有跨度超过 r 的键都会失去直接耦合，而训练后的自旋模型会产生多体项以及高温下可通过解析预测的补偿性对相互作用。这些补偿项可以维持……

    arXiv:2612.40083v1 Announce Type: cross  Abstract: Autoregressive neural samplers learn equilibrium states by mapping spatial interactions onto a sequence of conditional probabilities. When each conditional depends only on the $r$ most recently generated spins, the generation order determines whether exact representation is possible. We prove that, for finite-state systems with finite energies, an exact reach-$r$ representation exists if and only if $r\ge R(\pi)$, where $R(\pi)$ is the longest bond span in generation order $\pi$, with a direct extension to many-body interactions. For a fixed interaction graph, this geometric memory threshold is identical at every finite positive temperature, independent of the correlation length. Below it, every bond longer than $r$ loses its direct coupling in the learned Hamiltonian, while trained spin models develop many-body terms and compensating pair interactions predicted analytically at high temperature. These compensating terms can sustain cor
    
[^142]: QuickGameBench：对能够实时“看、想、动”的AI系统进行基准测试

    QuickGameBench: Benchmarking AI Systems That See, Think, and Act in Realtime

    [https://arxiv.org/abs/2612.40075](https://arxiv.org/abs/2612.40075)

    QuickGameBench是一个由20款不暂停的实时浏览器小游戏组成的基准测试，评估结果显示当前最强的AI系统在实时感知、思考与行动方面仍与人类存在显著差距。

    

    大多数AI基准测试会在模型思考时暂停环境，但机器人技术和实时软件等现实世界任务是在时间不断流逝的情况下运行的。我们推出了QuickGameBench，这是一个由20款短小浏览器游戏（每款最多一分钟）组成的基准测试，人类和AI通过相同的屏幕和控制方式进行游戏，全程不暂停。在对18个AI系统（每个系统每款游戏进行3次试验）和五人人类小组的评估中，两者之间仍存在明显差距。人类平均得分为0.793（72%的运行成功通关），而最强的AI系统——OpenAI的实时视频桌面代理Skydive（GPT-6.1 Terra）——达到0.605（60次试验中通关31次），比同一模型在回合制Codex框架中的表现（0.018）高出近34倍。所有API和本地GPU框架的得分最高仅为0.126，其中不具备推理能力的快速本地开源模型（Qwen4-35B-A3B，0.126）胜过了速度较慢的前沿API（GPT-6.3 Astra，0.105）。对游戏回放的分析显示，即使是实时视频代理也在手眼协调与恢复等方面存在困难

    arXiv:2612.40075v1 Announce Type: new  Abstract: Most AI benchmarks pause the environment while a model thinks, but real-world tasks such as robotics and live software run on a clock. We introduce QuickGameBench, a benchmark of 20 short browser games (at most one minute each) where humans and AI play through the same screen and controls without pausing. Across 18 AI systems (3 trials per game each) and a five-person human panel, a clear gap remains. Humans average 0.793 (clearing 72% of runs), while the strongest AI system, OpenAI's live-video desktop agent Skydive (GPT-6.1 Terra), reaches 0.605 (31/60 trials cleared), nearly 34x higher than the same model inside a turn-based Codex harness (0.018). Every API and local-GPU harness scores at most 0.126, with fast local open models without reasoning (Qwen4-35B-A3B at 0.126) beating slower frontier APIs (GPT-6.3 Astra at 0.105). Inspecting gameplay replays shows that even live-video agents struggle with hand-eye coordination, recovering fr
    
[^143]: 键先于查询：面向长上下文大语言模型推理的键重要性预测

    Keys Before Queries: Predicting Key Importance for Long-Context LLM Inference

    [https://arxiv.org/abs/2612.40067](https://arxiv.org/abs/2612.40067)

    该论文提出预测式稀疏注意力（PSA），利用上一层注意力分数在查询可用前预测下一层需获取的键，实现GPU预取主机内存中的KV缓存，使长上下文推理的解码吞吐量达到GPU内存稠密注意力的1.6倍。

    

    长上下文语言模型推理日益受到键值缓存所需的带宽和容量的限制。许多稀疏注意力方法依赖当前查询来决定获取哪些键，从而将选择过程置于注意力的关键路径上。我们提出了预测式稀疏注意力，这是一种训练后方法，可以在查询可用之前预测需要获取哪些键。PSA利用一层的softmax前注意力分数来预测下一层的分数，使GPU能够在前一层仍在执行时从主机内存预取所选的键。在16K token窗口上训练的小型预测器可以泛化到多达128K token的上下文，且无需更改语言模型的权重。在单个H100上，使用Gemma 4 31B在32K上下文下，将KV缓存置于主机内存的PSA实现了将缓存置于GPU内存的稠密注意力最佳解码吞吐量的1.6倍，同时保持了各项评测指标的平均得分。

    arXiv:2612.40067v1 Announce Type: cross  Abstract: Long-context language-model inference is increasingly limited by the bandwidth and capacity required for the key-value (KV) cache. Many sparse-attention methods rely on the current query to determine which keys to fetch, placing selection on the critical path of attention. We present Predictive Sparse Attention (PSA), a post-training method that predicts which keys to fetch before the query is available. PSA uses the pre-softmax attention scores of one layer to predict those of the next, allowing the GPU to prefetch selected keys from host memory while the previous layer is still executing. Small predictors trained on 16K-token windows generalize to contexts of up to 128K tokens without changing the language model's weights. On Gemma 4 31B at a 32K context on one H100, PSA with the KV cache in host memory achieves $1.6\times$ the best decoding throughput of dense attention with the cache in GPU memory, while keeping average scores on R
    
[^144]: 代理引导的实测搜索：面向高性价比大语言模型服务配置

    Surrogate-Guided Measured Search for Cost-Efficient LLM Serving Configurations

    [https://arxiv.org/abs/2612.40066](https://arxiv.org/abs/2612.40066)

    本文提出MARS系统，利用基于公开硬件规格构建的屋顶线代理模型对海量候选配置排序，再对少量配置进行实测基准验证，从而联合搜索云实例、服务框架、数值精度、张量并行度和引擎设置，以低成本找到高性价比的大语言模型服务配置。

    

    服务成本是部署大语言模型时的重要因素，而要低成本地服务一个模型，需要选择云实例、服务框架、数值精度、张量并行度以及众多引擎设置。在我们的测量中，前四项选择可使成本变化高达4倍，而在固定技术栈上调整引擎设置通常只能带来几个百分点的变化。这些选择相互影响，且搜索空间庞大：在剔除不可行配置后，每个模型和精度设置对应12,480至66,200个候选配置，而单GPU基准测试约需半个GPU小时。现有工具要么仅离线预测性能，要么只在用户选定的硬件上对单一引擎进行调优。我们提出了MARS（模型加速与推荐服务），这是一个能够联合搜索所有这些选项的系统。它使用基于公开硬件规格构建的屋顶线模型对所有候选配置进行排序，然后在目标硬件上对少量配置进行实测基准测试（原文在此处截断）。

    arXiv:2612.40066v1 Announce Type: cross  Abstract: Serving cost is a major factor in deploying large language models, and serving one cheaply requires choosing a cloud instance, a serving framework, a numerical precision, a degree of tensor parallelism, and many engine settings. In our measurements, the first four choices change cost by up to 4x, while tuning engine settings on a fixed stack usually changes it by only a few percent. These choices interact, and the space is large: 12,480-66,200 candidate configurations per model and precision setting after removing infeasible ones, with a single-GPU benchmark taking about half a GPU-hour. Existing tools either predict performance offline or tune one engine on hardware the user chooses.   We present MARS (Model Acceleration and Recommendation Service), a system that searches all of these choices together. It ranks every candidate with a roofline model built from published hardware specifications, benchmarks a small batch on the target ha
    
[^145]: 代码迁移基准：评估AI模型自主代码迁移性能

    Code Migration Benchmark: Evaluating AI Models' Autonomous Code Migration Performance

    [https://arxiv.org/abs/2612.40054](https://arxiv.org/abs/2612.40054)

    该论文提出了一个名为Code Migration的基准，通过基于行为测试（而非代码相似度）并配备反作弊机制的方式，评估AI模型在不同编程语言间（包括COBOL到Java的遗留系统迁移）自主迁移代码的能力。

    

    代码迁移，即将一个可运行的程序从一种语言移植到另一种语言，是一项高价值但缓慢且具有风险的工程任务，涵盖了从传统COBOL系统的现代化改造到现代语言之间的转换。我们提出了Code Migration，一个评估AI模型能否在新语言中自主复现现有程序行为的基准。它包含两个部分：一个是现代语言之间的CLI部分，包含30个开源命令行应用程序，每个应用程序被迁移到Python、Java、Kotlin、Rust和C++中的四种目标语言；另一个是从传统到现代的COBOL部分，包含10个COBOL到Java的迁移任务。至关重要的是，迁移的评判标准是基于行为而非代码相似度：提交的结果根据重建的程序在通过其接口驱动时通过的隐藏行为测试套件的比例来评分，并由一个独立的反作弊检查器将那些包装原始程序、复制参考产物、硬编码输出的提交判定为零分。

    arXiv:2612.40054v1 Announce Type: new  Abstract: Code migration, porting a working program from one language to another, is a high-value but slow and risky engineering task, spanning the modernization of legacy COBOL systems and translation between modern languages. We introduce Code Migration, a benchmark that evaluates whether AI models can autonomously reproduce an existing program's behavior in a new language. It comprises two splits: a modern-to-modern CLI split of 30 open-source command-line applications, each migrated into four target languages among Python, Java, Kotlin, Rust, and C++, and a legacy-to-modern COBOL split of 10 COBOL-to-Java migrations. Crucially, migrations are judged by behavior rather than code similarity: a submission scores by the fraction of a hidden behavior-test suite that the rebuilt program passes when driven through its interface, and a separate anti-cheat checker zeroes submissions that wrap the original, copy reference artifacts, hard-code outputs, o
    
[^146]: 非保守Sinkhorn：具有耗散的最优传输

    Non-Conservative Sinkhorn: Optimal Transport with Dissipation

    [https://arxiv.org/abs/2612.40052](https://arxiv.org/abs/2612.40052)

    该论文提出了首个可扩展的非保守最优传输离散求解器NC-Sinkhorn，通过识别NC-OT特有的对偶一致性条件并以耦合牛顿步加以满足，在逐边质量耗散且边际约束严格保持的场景下实现了每迭代 $O(NM)$ 成本的高效求解与收敛保证。

    

    最优传输（OT）假设质量是守恒的，然而在许多场景中，包括带有交易成本的投资组合再平衡、混合专家路由，以及存在损耗的物流运输，质量在传输过程中会耗散。我们开发了NC-Sinkhorn，这是首个针对离散非保守最优传输（NC-OT）的可扩展Sinkhorn型求解器，其中依赖边的保持映射 $m_{ij} \le 1$ 对逐边的质量损失进行编码，同时保持严格的边际约束。依赖边的质量损失破坏了使经典Sinkhorn算法高效的秩一分解结构；我们识别出NC-OT特有的对偶一致性条件，并通过保持每迭代 $O(NM)$ 成本的耦合牛顿步来强制满足该条件。我们为精确列投影以及带安全保障的有限牛顿变体建立了收敛性，并为顺序变体给出了独立的 $O(\delta^{-2})$ 可行性界。结构化的保持映射支持逐步更廉价的更新。

    arXiv:2612.40052v1 Announce Type: new  Abstract: Optimal transport (OT) assumes mass is conserved, yet in many settings, including portfolio rebalancing with transaction costs, Mixture-of-Experts routing, and logistics with spoilage, mass dissipates in transit. We develop NC-Sinkhorn, the first scalable Sinkhorn-type solver for discrete non-conservative OT (NC-OT), where an edge-dependent preservation map $m_{ij} \le 1$ encodes edge-dependent mass loss while hard marginal constraints are maintained. Edge-dependent mass loss breaks the rank-one factorization that makes classical Sinkhorn efficient; we identify a dual consistency condition unique to NC-OT and enforce it via a coupled Newton step that preserves $O(NM)$ per-iteration cost. We establish convergence for exact column projections and a safeguarded finite-Newton variant, and give a separate $O(\delta^{-2})$ feasibility bound for a sequential variant. Structured preservation maps admit progressively cheaper updates, including an
    
[^147]: 混合优于交叉拟合：面向多模态表格学习的多视图集成方法

    Mixing Beats Cross-Fitting: Multiview Ensembles for Multimodal Tabular Learning

    [https://arxiv.org/abs/2612.40043](https://arxiv.org/abs/2612.40043)

    提出MMView多视图集成方法，通过混合使用冻结编码器各层嵌入与单次运行中联合微调的多个LoRA适配器嵌入，避免了对嵌入进行交叉拟合不可行的问题，从而解决多模态表格学习中微调编码器导致的分布偏移。

    

    在多模态表格学习中，图像和文本列使用预训练编码器进行编码，随后将嵌入传递给表格模型头部。近期研究表明，在目标数据上微调编码器通常能提升性能。然而，在与下游表格头部相同的训练集上微调编码器会引入分布偏移：编码器过拟合了训练标签，导致表格头部是在比测试时更具预测性的嵌入上进行拟合的。针对这类信息泄漏的标准补救方法——折外交叉拟合——并不适用于嵌入，因为各自独立微调的编码器会将数据行嵌入到不同的空间中。我们提出了MMView方法，用于基于集成机制的表格头部（如表格基础模型）。集成中的每个成员从冻结编码器的某一层获取嵌入，或从单次运行中联合微调的多个LoRA适配器之一获取嵌入。在近期的MulTaBench基准上……（摘要在此处截断）

    arXiv:2612.40043v1 Announce Type: cross  Abstract: In multimodal tabular learning, image and text columns are encoded with pretrained encoders, and the embeddings are then passed to a tabular head. Recent work has shown that fine-tuning the encoders on the target often improves performance. However, fine-tuning the encoder on the same set as the downstream tabular head introduces a distribution shift: the encoder overfits the training labels, so the head is fit on embeddings that are more predictive than the ones it sees at test time. Out-of-fold cross-fitting, which is the standard remedy for such leakage, does not carry over to embeddings, because separately tuned encoders embed rows into different spaces. We propose MMView for ensemble-based tabular heads such as tabular foundation models. Each member of the ensemble receives its embeddings either from a layer of the frozen encoder or from one of several LoRA adapters fine-tuned jointly in a single run. On the recent MulTaBench benc
    
[^148]: 足够接近就危险：大语言模型ICD编码知识背后的结构性捷径

    Close Enough to Be Dangerous: Structural Shortcuts Behind Large Language Models' Knowledge of ICD Codes

    [https://arxiv.org/abs/2612.40022](https://arxiv.org/abs/2612.40022)

    该论文揭示大语言模型对ICD医学编码的“知识”实际上是一种结构性捷径——模型主要依赖宽泛的疾病类别表示而非底层细分编码，因此几乎无法识别虚构的细分编码，且开放式生成和思维链推理会进一步加剧这一缺陷。

    

    语言模型被广泛探索用于分配和解释支撑临床文档、计费和研究的医学编码，但仍然受到编码不准确或不精确的限制。我们研究了这些失败，并表明语言模型对编码表面上的熟悉反映了一种结构性捷径，即其依赖于宽泛的疾病类别，而非掌握临床细节所在的低层级细分知识。具体而言，我们将真实编码与在各层级（细分、类别和章节级别）上替换虚构字符的相似变体配对，发现模型接受带有虚构细分的编码的频率几乎与接受真实编码一样高。通过激活修补，我们提供了机制层面的证据，表明模型主要依赖类别级别的表示而非细分信息。此外，我们展示了开放式生成和思维链推理如何进一步加剧这些捷径。

    arXiv:2612.40022v1 Announce Type: cross  Abstract: Language models (LMs) are widely explored to assign and interpret the medical codes that underlie clinical documentation, billing, and research, but remain limited by inaccurate or imprecise coding. We investigate these failures and show that LMs' apparent familiarity with coding reflects structural shortcuts drawn from broad disease categories rather than knowledge of the lower-level subdivisions where clinical details reside. Specifically, we pair real codes with look-alike variants that substitute fictitious characters across hierarchical subdivision, category, and chapter levels, finding that models accept codes with fictitious subdivisions almost as often as real codes. Through activation patching, we provide mechanistic evidence that models rely primarily on category-level representations rather than subdivisions. In addition, we demonstrate how open-ended generation and chain-of-thought reasoning can exacerbate shortcuts, while 
    
[^149]: MEM-GEPA：通过变异记忆实现基于大语言模型智能体的经验驱动演化

    MEM-GEPA: Experience-Driven Evolution of LLM-Based Agents through Mutation Memory

    [https://arxiv.org/abs/2612.40020](https://arxiv.org/abs/2612.40020)

    MEM-GEPA通过引入持久变异经验记忆来记录结构化的父子变异经验，并在后续反思中检索相关历史经验，使LLM智能体优化过程能够利用过往变异尝试而非孤立进行每次变异，实现经验驱动的智能体演化。

    

    智能体日益需要通过反复执行、评估和适应来改进其在复杂任务上的行为。然而，改进尝试往往被视为独立的步骤，缺乏关于哪些修改被尝试过、为什么提出这些修改以及产生了什么后果的持久性知识。我们提出了MEM-GEPA，这是GEPA的一种经验驱动扩展，引入了一个持久的变异经验记忆（MEM）来记录结构化的父子变异经验。每条经验都记录了父指令、激发变异的反思、由此产生的文本变化、其结果以及观察到的目标指标变化。在后续反思过程中会检索相关经验，使优化过程能够在以往变异尝试的基础上进行构建，而不是将每次变异视为孤立的步骤。我们在四个基准测试和一个交互式多步骤工具使用智能体任务上对MEM-GEPA进行了评估。

    arXiv:2612.40020v1 Announce Type: cross  Abstract: Agents increasingly need to improve their behavior on complex tasks through repeated execution, evaluation, and adaptation. However, improvement attempts are often treated as individual steps, leaving limited persistent knowledge of which modifications were tried, why they were proposed, and what consequences they produced. We propose MEM-GEPA, an experience-driven extension of GEPA that introduces a persistent Mutation Experience Memory (MEM) to record structured parent-child mutation experiences. Each experience captures the parent instruction, the reflection motivating the mutation, the resulting textual change, its outcome, and the observed objective changes. Relevant experiences are retrieved during subsequent reflection, enabling the optimization process to build on previous mutation attempts rather than treating each mutation as an isolated step. We evaluate MEM-GEPA on four benchmarks and an interactive multi-step tool-using ag
    
[^150]: 按需发放脉冲：高能效且抗噪声的分布式神经形态编码

    Spikes as Needed: Energy-Efficient and Noise-Robust Distributed Neuromorphic Encoding

    [https://arxiv.org/abs/2612.40014](https://arxiv.org/abs/2612.40014)

    该论文提出用仅在实际发放脉冲时才消耗能量的脉冲神经网络（SNN）取代边缘节点上的密集CNN编码器，在按脉冲计费的神经形态硬件上实现了能耗与活动成比例且抗噪声的分布式科学感知编码。

    

    诸如地震反演等科学感知任务以流式方式从分布式传感器阵列传输原始波形，其速率会耗尽集中式工作流的无线上行链路带宽。近期一种硬件-物理协同指导的分布式设计通过在每个边缘节点部署紧凑的卷积神经网络（CNN）编码器来突破这一带宽瓶颈，但将关键约束从通信转移到了每个节点的能耗上。在通用边缘CPU上缩小CNN无法恢复能量预算：算法层面的稀疏性只能降低延迟，而不能降低功耗。要实现能耗与负载成比例，需要一个输出本质上稀疏的计算原语，以及一个功耗随该稀疏性缩放的硬件基底。因此，我们用由泄漏积分发放神经元组成的脉冲神经网络取代密集CNN编码器，这些神经元仅在信号跨越阈值时发放脉冲（按需发放脉冲），并运行在按每个脉冲而非每个时钟周期计费突触操作的神经形态基底上。

    arXiv:2612.40014v1 Announce Type: cross  Abstract: Scientific sensing tasks such as seismic inversion stream raw waveforms from distributed sensor arrays at rates that saturate the wireless uplink of a centralized workflow. A recent hardware-physics co-guided distributed design closes this bandwidth wall by deploying a compact convolutional neural network (CNN) encoder per edge node, but shifts the binding constraint from communication to per-node energy. Shrinking the CNN on a general-purpose edge CPU does not recover the energy budget: sparsity at the algorithm level cuts latency, not watts. Energy proportionality instead requires a primitive whose output is inherently sparse and a substrate whose power scales with that sparsity. We therefore replace the dense CNN encoder with a spiking neural network of leaky integrate-and-fire neurons that fire only at threshold crossings (spikes as needed) on a neuromorphic substrate charging synaptic operations per spike, not per clock tick. On t
    
[^151]: 一种用于生成模型进化优化的大规模交叉方法

    A Massive Crossover Approach for Evolutionary Optimization of Generative Models

    [https://arxiv.org/abs/2612.40012](https://arxiv.org/abs/2612.40012)

    该论文提出了一种利用整个种群信息的新型大规模交叉算子，显著提升了进化变分优化方法在离散隐变量生成模型优化中的性能。

    

    我们研究了用于进化变分优化的交叉算子。EVO方法以系统化的方式将变分优化技术与进化算法相结合。EVO已被证明在具有离散隐变量的生成模型这一普遍极具挑战性的优化问题上非常有效且具有竞争力。虽然交叉算子通常是进化策略中非常重要的组成部分，但迄今为止，EVO尚未能从交叉操作中获得太多收益。与更标准的交叉算子不同，我们在此展示了一种利用整个种群信息的新型交叉算子，它可以显著提升EVO的性能。我们使用一个基础的生成模型（二元稀疏编码，BSC）提供了概念验证。我们将新型的大规模交叉EVO（MC-EVO）与多种替代优化方法进行了比较，包括完整EM算法以及带或不带裁剪的标准EVO。

    arXiv:2612.40012v1 Announce Type: cross  Abstract: We study crossover operators for evolutionary variational optimization (EVO). The EVO approach combines variational optimization techniques and evolutionary algorithms in a principled way. EVO has been shown to be very effective and competitive for the, in general, very challenging optimization of generative models with discrete latents. While crossover operators are in general a very important part of evolutionary strategies, EVO could, so far, not profit much from crossover operations. In contrast to more standard crossover operators, we here show that a novel type of crossover operator that uses information of the whole population can significantly boost the performance of EVO. We provide a prove of concept using an elementary generative model (Binary Sparse Coding, BSC). We compare the novel massive crossover EVO (MC-EVO) to different alternative optimization methods for BSC including full EM and standard EVO with or without the cl
    
[^152]: 临床动机驱动的频率约束改进基于Transformer的脑电图痴呆症分类

    Clinically Motivated Frequency Constraints Improve Transformer-Based EEG Classification of Dementia

    [https://arxiv.org/abs/2612.40004](https://arxiv.org/abs/2612.40004)

    仅通过一个简单的预处理步骤，将脑电信号限制在与痴呆症临床相关的1–13 Hz频段（delta、theta、alpha波段），即可显著提升基于Transformer的脑电痴呆症分类性能，受试者级别宏观F1提高9.6%。

    

    使用脑电图（EEG）进行痴呆症检测的深度学习模型通常依赖于宽带信号，其中包含可能与痴呆症检测无关的频率成分。我们假设将输入信号限制在与痴呆症已被证实相关的特定频段内，将会提升模型的性能。我们发现，一个简单的预处理步骤——应用覆盖delta、theta和alpha频段的1–13 Hz带通滤波器——相比原始输入信号显著提升了性能，使受试者级别的宏观F1分数提高了9.6%。

    arXiv:2612.40004v1 Announce Type: cross  Abstract: Deep learning models for dementia detection using electroencephalography (EEG) typically rely on broadband signals, including frequency components that may be irrelevant to dementia detection. We hypothesized that restricting the input signal to certain frequency bands which have been established to link to dementia would improve the model's performance. We discovered that a simple preprocessing step, applying a 1--13 Hz bandpass filter covering the delta, theta, and alpha bands, substantially improved performance over raw input signals, yielding a 9.6\% increase in subject-level macro F1.
    
[^153]: 部分信息下机器遗忘中保留与遗忘的极限与权衡

    Retain-Forget Limits and Tradeoffs in Machine Unlearning with Partial Information

    [https://arxiv.org/abs/2612.40003](https://arxiv.org/abs/2612.40003)

    该论文将机器遗忘重新框架化为部分信息约束下的优化问题，通过定义保留集超额风险与遗忘集遗忘风险，揭示了遗忘算法在无法获取完整保留数据时，在保留性能与遗忘性能之间的基本极限与权衡。

    

    机器遗忘通常被框架化为在保留数据上重新训练的近似。虽然现有文献通常将遗忘描述为计算效率与准确率之间的权衡，但这项工作将该任务重新框架化为一个受部分信息约束的优化问题，即遗忘算法通过算法输入所能获得的关于保留数据集的有限知识，例如原始模型、遗忘数据、训练损失的局部Hessian矩阵以及保留数据的子集，而非完整的保留数据。我们通过与相同部分信息一致的可行数据集集合来形式化由此产生的歧义，并定义了保留集超额风险和遗忘集遗忘风险，分别衡量未学习模型与重训练oracle在保留数据和遗忘数据上的差距。对于最小二乘回归，我们将这两种风险分解为算法依赖的部分……

    arXiv:2612.40003v1 Announce Type: new  Abstract: Machine unlearning is commonly framed as an approximation to retraining on the retained data. While prior literature typically characterizes unlearning as a tradeoff between computational efficiency and accuracy, this work reframes the task as an optimization problem constrained by partial information, i.e., the limited knowledge of the retained dataset available to the unlearning algorithm through the algorithm input, such as the original model, forgetting data, local Hessian of the training loss, and subset of retained data, but not the full retained data. We formalize the resulting ambiguity through the set of feasible datasets consistent with the same partial information, and define retain-set excess risk and forget-set unlearning risk, which measure the gap between an unlearned model and the retraining oracle on the retained and forgetting data respectively. For least-squares regression, we decompose both risks into algorithm-depend
    
[^154]: 我们下一步应该收集什么？面向策略爬山法的预算感知数据混合分配

    What Should We Collect Next? Budget-Aware Data Mixture Allocation for Policy Hill Climbing

    [https://arxiv.org/abs/2612.39999](https://arxiv.org/abs/2612.39999)

    提出了BudgetMix方法，在策略爬山过程中根据各演示来源的收集成本与学习收益自适应分配数据收集预算，以最低累计成本使单一策略满足所有任务的成功目标。

    

    机器人策略通常通过爬山法进行改进，这是一个收集新演示数据、更新策略并对其进行评估的迭代过程。每个爬山步骤通常有有限的收集预算，且某些演示数据的获取成本远高于其他数据。在可用的演示来源之间均匀地收集数据可能效率低下。这些来源可能在任务类型、演示者熟练程度或收集环境（仿真与真实世界）方面存在差异。不同任务可能以不同的速率改进并在不同的性能水平上趋于平稳，而演示来源的收集成本和学习收益也各不相同。我们研究如何为每个爬山步骤的预算进行分配，以便从可用来源收集混合的演示数据，使单个策略能够以最低的累计收集成本满足所有任务的特定成功目标。我们提出了预算感知自适应数据混合方法（BudgetMix），该方法...

    arXiv:2612.39999v1 Announce Type: cross  Abstract: Robot policies are often improved through hill climbing, an iterative process of collecting new demonstration data, updating the policy, and evaluating it. Each hill-climbing step typically has a limited collection budget, and some demonstrations cost substantially more to obtain than others. Collecting data uniformly across available demonstration sources can be inefficient. Sources may differ in task type, demonstrator proficiency, or collection environment (simulation vs. real world). Tasks may improve at different rates and plateau at different performance levels, while demonstration sources vary in their collection costs and learning benefits. We study how to allocate each hill-climbing step's budget to collect a mixture of demonstrations from available sources so that a single policy meets all task-specific success targets at the lowest cumulative collection cost. We propose Budget-Aware Adaptive Data Mixture (BudgetMix), which u
    
[^155]: 从运营文档中提取有依据的实体-属性-值

    Grounded Entity-Attribute-Value Extraction from Operational Documents

    [https://arxiv.org/abs/2612.39997](https://arxiv.org/abs/2612.39997)

    该论文提出了一种包含微调跨度标注器、多种字段分组方法和非断言段落过滤的基于编码器的实体-属性-值提取流水线，在真实云计算技术文档上取得64.19的精确EAV F1，优于零样本LLM基线的57.14。

    

    从运营文档中提取可复用的实体-属性-值（EAV）记录需要定位相关文本、正确关联字段，并避免从没有作出断言的段落中进行提取。我们在人工标注的商业云计算服务技术文档上，评估了一种基于编码器的流水线，该流水线包含一个经过微调的跨度标注器、四种分组方法，以及一个用于拒绝非断言段落的可选分类器。在五对随机种子的实验中，验证集F1最高的精度优先配置在包含断言和非断言段落的测试集上达到了71.02±3.93%的精确率、58.68±1.83%的召回率以及64.19±1.46的精确EAV F1。策略引导的零样本LLM基线在同一测试集上达到57.14的精确EAV F1。拒绝被分类为非断言的段落会在牺牲召回率的前提下提高平均测试精确率。提供黄金实体、属性和值跨度的诊断实验……（摘要在此处截断）

    arXiv:2612.39997v1 Announce Type: new  Abstract: Extracting reusable entity-attribute-value (EAV) records from operational documents requires locating the relevant text, associating the fields correctly, and avoiding extraction from passages that make no claim. We evaluate an encoder-based pipeline with a fine-tuned span highlighter, four grouping methods, and an optional classifier for rejecting nonclaim passages, on human-annotated technical documentation for a commercial cloud computing service. Across five paired seeds, the precision-constrained configuration with the highest validation F1 reaches $71.02 \pm 3.93$% precision, $58.68 \pm 1.83$% recall, and $64.19 \pm 1.46$ exact-EAV F1 on a test set containing claims and nonclaims. A policy-guided zero-shot LLM baseline reaches 57.14 exact-EAV F1 on the same test set. Rejecting passages classified as nonclaims increases mean test precision at the cost of recall. Diagnostic experiments that supply gold entity, attribute, and value sp
    
[^156]: 基于多任务预训练的电网优化基础模型

    Grid Optimization Foundational Models with Multi-Task Pre-Training

    [https://arxiv.org/abs/2612.39979](https://arxiv.org/abs/2612.39979)

    本文提出用多任务预训练来构建电网优化基础模型，采用针对单一运营商的多任务设置（而非拓扑泛化），既更符合实际部署需求又取得更优性能。

    

    近期关于神经电网优化（neural grid optimization）的研究受到了广泛关注，因为该方法有望以比经典方法快几个数量级的速度产生具有合理精度的解。该领域绝大多数先前的工作都只考虑经典的最优潮流（Optimal Power Flow）公式，而输电系统运营商（TSO）在规划和运营电网时需要求解许多其他类型的优化问题。本文探索使用多任务学习技术来训练一个电网优化基础模型。与先前试图实现拓扑泛化的工作不同，我们将重心放在解决多个不同的问题上，同时针对某一特定输电系统运营商的拓扑、运行能力和职责进行专门化。我们认为，这种“多任务-单一运营商”的设置既更符合现实世界的部署约束，也能带来更好的性能：在小型和大型测试系统上的结果表明……

    arXiv:2612.39979v1 Announce Type: new  Abstract: Recent research on neural grid optimization has received considerable attention due to the promise of producing solutions of reasonable accuracy at orders-of-magnitude speedup compared to classical methods. The vast majority of prior work in this field considers the classical Optimal Power Flow formulation, though Transmission System Operators (TSOs) have to solve many other optimization problems when planning and operating the grid. This paper explores using multi-task learning techniques to train a foundational grid optimization model. Unlike prior work that attempts to achieve topology generalization, we instead focus on solving multiple different problems while specializing to the topology, operational capabilities, and responsibilities of a particular TSO. We argue that this multi-task-single-operator setting is both more aligned with real-world deployment constraints and results in better performance: results on small and large tes
    
[^157]: 广域化的代价：跨地理分布式GPU网络的大语言模型训练

    The Cost of Going Wide: LLM Training across Geo-Distributed GPU Networks

    [https://arxiv.org/abs/2612.39967](https://arxiv.org/abs/2612.39967)

    论文量化了跨地理分布式GPU站点进行大语言模型同步3D并行训练的代价，发现出口流量成本随每次流水线切割显著增长（3个站点增加28%预算、17个站点增加226%以致无法收支平衡），贪心流水线排序在大规模下不够用，且更快的加速器会放大跨区域训练的相对惩罚。

    

    跨地理分布的GPU站点训练被提倡作为单一超大规模数据中心的替代方案，如今实际的资本和研究都押注于其可行性上。我们针对同步3D并行训练量化了这一可行性。我们将基于性能剖析的vTrain模型扩展到跨数据中心分割的流水线阶段（这些数据中心通过广域网链路上的TCP相连），将其应用于Megatron-Turing NLG 530B，并将每个结果报告为从未调优TCP到调优传输协议的范围。有三个结论在整个范围内均成立。对于任何并行化方案，出口流量都随每一次流水线切割而增长：按多供应商价格计算，三个站点会增加28%的单站点预算，十七个站点会增加226%，因此十七个多供应商站点永远无法实现收支平衡，七个站点则至少需要85%的收益。流水线排序至关重要，且贪心排序在大规模场景下并不足够。在仿真中，更快的加速器会加大跨区域训练的相对惩罚。时间惩罚本身……

    arXiv:2612.39967v1 Announce Type: cross  Abstract: Training across geo-distributed GPU sites is advocated as an alternative to a single hyperscale data center, and real capital and research now rest on its viability. We quantify that viability for synchronous 3D-parallel training. We extend the profile-driven vTrain model to pipeline stages split across data centers connected by TCP over wide-area links, apply it to Megatron-Turing NLG 530B, and report each result as a range from untuned TCP to tuned transport. Three results hold across the whole range. Egress grows with every pipeline cut, for every parallelization plan: at multi-provider prices it adds 28% of the single-site budget with three sites and 226% with seventeen, so seventeen multi-provider sites never break even and seven need at least 85%. Pipeline ordering matters, and greedy ordering is not enough at scale. In emulation, faster accelerators raise the relative penalty of cross-region training. The time penalty itself dep
    
[^158]: 查表即知：一张静态词元表承载了路由式前馈网络的大部分收益

    Look It Up: A Static Token Table Carries Most of a Routed FFN's Gain

    [https://arxiv.org/abs/2612.39962](https://arxiv.org/abs/2612.39962)

    论文发现，将训练好的路由器提取为一张固定的静态“词元到组”查找表并用其训练新模型，即可在同等计算量下恢复路由式FFN 85%的验证损失收益，说明路由器学到的核心是可复用的参数共享模式，而非真正的上下文动态路由。

    

    语言模型可以利用上下文来选择由多少个以及哪些前馈单元组来处理每个词元。如果新模型只知道每种词元类型通常使用哪些组，它能恢复多少收益？我们从训练好的路由器中提取一张查找表，丢弃模型权重，并在固定该表的情况下训练一个新模型。在OpenWebText上，在相当的计算量下，该表恢复了路由器相对124M参数GPT-2验证损失降低量的85%。当我们在宽度相同、频率相近的词元之间交换表行时，恢复率降至60%。每个组的激活频率与之前几乎相同，但在默认学习率下，51M和124M规模的所有八组对比实验中损失均上升。在51M规模下，这些表还能跨随机种子和语料库迁移。这些默认学习率下的结果表明，路由器学到的是一种可复用的参数共享模式，新模型无需上下文路由即可利用它。至于其价值是否在于共享……（原文摘要在此处截断）

    arXiv:2612.39962v1 Announce Type: new  Abstract: A language model can use context to choose how many and which groups of feed-forward units process each token. How much of the benefit can a new model recover if it knows only which groups each token type usually uses? We extract a lookup table from a trained router, discard the model weights and train a new model with the table fixed. On OpenWebText, the table recovers 85% of the router's reduction in validation loss over a 124M-parameter GPT-2 at comparable compute. When we exchange rows among tokens of equal width and similar frequency, recovery falls to 60%. Each group runs almost as often as before, yet, at our default learning rate, loss rises in all eight paired comparisons at 51M and 124M. At 51M, tables also transfer across seeds and corpora. These default-rate results suggest that a router learns a reusable pattern of parameter sharing, which a new model can use without contextual routing. Whether its value lies in sharing with
    
[^159]: 用雅可比透镜解读多设备大脑基础模型

    Interpreting a multi-device brain foundation model with the Jacobian lens

    [https://arxiv.org/abs/2612.39959](https://arxiv.org/abs/2612.39959)

    本文的核心创新是将原本用于解释语言模型的雅可比透镜方法适配到在五种脑记录设备（EEG、MEG、iEEG、fMRI、fNIRS）上预训练的多设备大脑基础模型UBM中，实现逐层解读模型表征，以探究其是否学习到了跨设备的共同神经表征。

    

    大脑活动可以通过多种记录设备进行测量，例如脑电图（EEG）、脑磁图（MEG）、颅内脑电图、功能磁共振成像（fMRI）和功能性近红外光谱（fNIRS）。尽管这些设备能够为同一潜在的神经过程提供互补的视角，但现有的分析方法大多是为每种设备单独开发的。近期在多种设备记录数据上训练的基础模型提供了一种统一的替代方案，然而它们究竟是学习了这些设备之间共同的表征，还是对每种设备分别编码，目前仍不清楚。在本文中，我们在通用大脑模型上研究了这一问题，该模型在全部五种设备的数据上进行了预训练，且每个训练样本均来自单一设备。我们改编了雅可比透镜——一种原本为解读语言模型而开发的方法——使得UBM的每一层都可以用所记录的大脑信号来解读。该透镜能够很好地预测……

    arXiv:2612.39959v1 Announce Type: new  Abstract: Brain activity can be measured with a range of recording devices, e.g.~electroencephalography (EEG), magnetoencephalography (MEG), intracranial EEG (iEEG), functional MRI (fMRI), and functional near-infrared spectroscopy (fNIRS). Although these can provide complementary views of the same underlying neural processes, analysis methods have largely been developed for each device in isolation. Recent foundation models trained on recordings from several devices offer a unified alternative, yet it remains unclear whether they learn representations common to these devices or encode each one separately. Here, we examine this question in the Universal Brain Model (UBM), which was pretrained on all five devices, with each training example coming from a single device. We adapt the Jacobian lens, a method developed to interpret language models, so that each layer of the UBM can be read in terms of the recorded brain signal. The lens closely predicts
    
[^160]: 梯度下降何时能找到最快的算法？能量、动力学与催化

    When Does Gradient Descent Find the Fastest Algorithm? Energy, Dynamics, and Catalysis

    [https://arxiv.org/abs/2612.39951](https://arxiv.org/abs/2612.39951)

    该论文受物理化学启发，证明了在双线性网络中权重衰减（热力学）、训练动力学与催化机制共同决定训练所学到的矩阵乘法算法，并精确刻画了 $L_2$ 衰减偏好教科书式算法、而深层逐单元因式分解偏好更少乘法次数的交叉条件。

    

    当多种算法都能拟合数据时，权重衰减是否会决定训练最终学到哪一种算法？在双线性网络中，每个隐藏单元计算一个乘积，这使得任何零误差网络都对应一个显式算法，例如8次乘法的教科书式矩阵乘法或7次乘法的Strassen矩阵乘法。受物理化学启发，我们研究了矩阵、代数、群以及 $SO(3)$ 算子，展示了权重衰减与训练动力学如何通过热力学、动力学与催化三种机制共同选择算法。从热力学角度看，节省乘法次数往往需要更大的相互抵消的权重，因此标准的 $L_2$ 衰减偏向教科书式矩阵乘法；而我们在所有7次乘法的 $2\times 2$ 方案上证明存在一个精确的交叉点，超过该点后更深层的逐单元因式分解会偏向更少的乘法次数。从动力学角度看，持续训练会在两个方向上推翻这一偏好。我们对所有 $n\times n$ 矩阵证明了教科书式规则在任意宽度下都保持为局部极小值，从而困住附近的……（原文摘要在此截断）

    arXiv:2612.39951v1 Announce Type: new  Abstract: When several algorithms fit the data, does weight decay decide which one training learns? In bilinear networks each hidden unit computes one product, making any zero-error network an explicit algorithm such as 8-product schoolbook or 7-product Strassen matrix multiplication. Inspired by physical chemistry, we study matrix, algebra, group, and $SO(3)$ operators, showing how weight decay and dynamics jointly select an algorithm via thermodynamics, kinetics, and catalysis. Thermodynamically, saving multiplications often requires larger cancelling weights, so standard $L_2$ decay favors schoolbook matrix multiplication, whereas deeper per-unit factorization favors fewer products beyond an exact crossover proved across all 7-product $2\times 2$ schemes. Kinetically, continuous training overrides this preference in both directions. We prove for all $n\times n$ matrices that schoolbook rules remain local minima at every width, trapping nearby g
    
[^161]: 利用统计与拓扑特征检测非平稳性的共现成因

    Detecting Co-Occurring Causes of Non-Stationarity with Statistical and Topological Features

    [https://arxiv.org/abs/2612.39945](https://arxiv.org/abs/2612.39945)

    本研究将持续同调等拓扑特征与传统统计特征相结合，在多机制共现的非平稳时间序列检测中显著提升了平衡准确率，证明了拓扑特征对区分共现成因的价值。

    

    在本研究中，我们考察拓扑特征是否有助于区分时间序列中同时出现的趋势、结构性突变、波动性变化和异常。我们将该问题构建为多标签分类任务，并为八种机制分别训练了一个二元检测器。使用涵盖72个类别的36,000条模拟序列，我们评估了检测准确率如何随共现机制数量的变化而变化。我们比较了仅基于TSFresh特征训练的模型与同时使用持续同调摘要特征的模型，比较过程控制了特征数量以及在相同窗口中测量的局部变异性。在独立生成的样本中，我们聚焦于包含四个共现机制的序列。添加拓扑特征使八个检测器的平均平衡准确率在逻辑回归下提高了2.6个百分点，在梯度提升下提高了1.1个百分点。

    arXiv:2612.39945v1 Announce Type: cross  Abstract: In this study, we examine whether topological features help distinguish trends, structural breaks, changes in volatility, and anomalies when they occur together in a time series. We formulated the problem as a multi-label classification task and trained a binary detector for each of eight mechanisms. Using 36,000 simulated series in 72 classes, we assessed how detection accuracy varied with the number of co-occurring mechanisms. We compared models trained on TSFresh features alone with models that also use summaries of persistent homology. The comparisons controlled for the number of features and for local variability measured in the same windows. In an independently generated sample, we focused on series with four co-occurring mechanisms. Adding topological features increased mean balanced accuracy across the eight detectors by 2.6 percentage points with logistic regression and 1.1 points with gradient boosting. After adjustment for m
    
[^162]: OOCO：离散符号流形上的面向目标内容优化

    OOCO: Objective-Oriented Content Optimization on Discrete Symbolic Manifolds

    [https://arxiv.org/abs/2612.39938](https://arxiv.org/abs/2612.39938)

    该论文提出OOCO框架，将可控文本修订建模为离散序列空间上的受约束随机优化问题，通过在连续嵌入空间中计算方向导数并设计两种梯度引导搜索框架，在新闻传播力和邮件参与度基准上实现目标导向的内容优化。

    

    我们将可控文本修订重新表述为面向目标内容优化，这是一个在离散序列空间上的受约束随机优化问题。给定源文本和上下文，我们在语义忠实度和困惑度约束下最大化预期的读者行为效用。为了绕过不可微分的词元空间，我们在连续嵌入空间中计算代理目标函数的方向导数，从而将梯度评估与序列生成解耦。我们提出了两种将连续上升方向映射到离散变换算子上的梯度引导搜索框架：梯度-策略映射，通过余弦对齐或训练好的分类器来投影连续导数；梯度引导经验搜索，在局部搜索之前探索潜在连续轨迹以对算子空间进行剪枝。在新闻传播力和邮件参与度基准上的评估表明，基于梯度的方法……（原文摘要在此处截断）

    arXiv:2612.39938v1 Announce Type: new  Abstract: We reframe controllable text revision as Objective-Oriented Content Optimization, a constrained stochastic optimization problem over a discrete sequence space. Given a source text and context, we maximize expected reader behavioral utility subject to semantic fidelity and perplexity constraints. To bypass non-differentiable token spaces, we compute directional derivatives of a surrogate objective function in continuous embedding space, decoupling gradient evaluation from sequence generation. We propose two gradient-guided search frameworks to map continuous ascent directions onto discrete transformation operators: Gradient-to-Strategy Mapping, which projects continuous derivatives via cosine alignment or a trained classifier, and Gradient-Guided Empirical Search, which scouts latent continuous trajectories to prune the operator space prior to local search. Evaluations on news virality and email engagement benchmarks demonstrate that grad
    
[^163]: 基于超网络学习实例特定的神经决策树

    Learning Instance-Specific Neural Decision Trees with Hypernetworks

    [https://arxiv.org/abs/2612.39928](https://arxiv.org/abs/2612.39928)

    该论文提出基于超网络的神经决策树（HNDT），通过超网络为每个实例动态生成直接作用于原始特征空间的决策树，从而兼顾深度网络的表达能力与树模型的可解释性。

    

    决策树因其概念简洁和固有的可解释规则结构而被广泛使用。然而，其可解释性通常通过单一的全局模型来实现，与现代黑盒方法相比，这可能会限制其在复杂表格任务上的预测性能。此外，许多决策支持应用主要需要对单个预测的解释，而非对全局模型的理解。受此启发，我们提出了基于超网络的神经决策树（HNDT），这是一个利用超网络学习实例特定决策树的端到端框架。通过将深度神经网络的表达能力与决策树的可解释性相结合，HNDT 的预测能力来源于一系列局部自适应的树的连续统，而非单一的全局树。每个生成的树直接在原始特征空间中运行，为实例提供人类可读的 if-then 规则。

    arXiv:2612.39928v1 Announce Type: cross  Abstract: Decision trees are widely used for their conceptual simplicity and inherently interpretable rule-based structure. However, their interpretability is typically achieved through a single global model, which can limit predictive performance on complex tabular tasks, compared with modern black-box methods. Moreover, many decision-support applications primarily require explanations of individual predictions, rather than global model understanding. Motivated by this, we introduce Hypernetwork-based Neural Decision Trees (HNDT), an end-to-end framework for learning instance-specific decision trees with hypernetworks. By combining the expressive power of deep neural networks with the interpretability of decision trees, HNDT derives its predictive capacity from a continuum of locally adapted trees rather than a single global tree. Each generated tree operates directly in the original feature space, providing human-readable if--then rules that e
    
[^164]: 机器学习会议同行评审的标度律

    Scaling Laws of Machine Learning Conference Peer Review

    [https://arxiv.org/abs/2612.39915](https://arxiv.org/abs/2612.39915)

    该研究基于 NeurIPS 真实数据建立同行评审模型，发现各层级论文数量随投稿数呈幂律增长：最佳论文如抽奖且随规模扩大愈发缺乏选拔性，录用与会议规模无关但仍近乎随机，Oral 与 Spotlight 层级则介于两者之间。

    

    过去十年间，机器学习会议的投稿数量呈指数级增长。在这种日益增大的压力下，同行评审在识别值得录用的好论文以及值得获奖的优秀论文方面表现得如何？我们通过一个评审过程的模型来回答这些问题，该模型基于一个可测量的结果——即一篇投稿若被两个独立的评审委员会审阅会有怎样的命运——并根据真实的 NeurIPS 2014 和 2021 实验数据进行校准。答案主要取决于每个层级——录用、Spotlight、Oral、最佳论文——随投稿数量的增长方式。我们发现：（1）各层级的论文数量随投稿总数 N 呈幂律分布；（2）最佳论文（N^0）如同在好论文中抽彩票，随着投稿规模增长，其精英选拔性越来越低；（3）录用论文数量（N^1.05）与会议规模无关，但录用与否仍如抛硬币般随机；（4）Oral 或更好（N^0.59）以及 Spotlight 或更好（N^0.70）则处于……

    arXiv:2612.39915v1 Announce Type: new  Abstract: Submissions to machine learning conferences have grown exponentially over the past decade. Under this increasing strain, how well does peer review succeed at identifying good papers to accept and strong papers to award? We answer these questions with a model of the review process, grounded in the measurable outcome of how a submission fares if reviewed by two independent committees, and calibrated to real NeurIPS 2014 and 2021 experimental data. The answer depends primarily on how each tier -- Accepted, Spotlight, Oral, Best Papers -- scales with the number of submissions. We find that: (1) The number of submissions in each tier follows a power law in the number of submissions N; (2) Best Papers (N^0) are a lottery among good papers that become ever less meritocratic as submissions grow; (3) Acceptances (N^1.05) are invariant to conference size, but remain coin tosses; (4) Oral or Better (N^0.59) & Spotlight or Better (N^0.70) live in th
    
[^165]: 面向离散扩散的MCMC引导重掩码：偏差可控的并行推理

    MCMC-Guided Remasking for Discrete Diffusion: Bias-Controlled Parallel Inference

    [https://arxiv.org/abs/2612.39913](https://arxiv.org/abs/2612.39913)

    该论文提出了一种基于MCMC原理、无需训练的重掩码采样器BReSC，通过识别并校正并行重掩码中的漂移偏差和陈旧性偏差，实现了掩码扩散模型的偏差可控并行推理。

    

    掩码扩散模型（MDMs）通过支持并行token生成，为自回归语言模型提供了一种有前景的替代方案。近期的自校正技术（如重掩码）可以提升生成质量，但其在并行token更新下的行为仍然缺乏充分理解。特别地，其诱导的转移核可能偏离期望的采样动力学，从而削弱了基于扩散的生成方式的初衷。在本工作中，我们提出了BReSC（平衡重掩码与陈旧性控制），一种基于马尔可夫链蒙特卡洛（MCMC）原则性视角的无需训练的重掩码采样器。我们识别出并行重掩码中的两个基本偏差：由不平衡转移导致的漂移偏差，以及由从陈旧上下文同时更新耦合token导致的陈旧性偏差。BReSC通过满足逐坐标细致平衡的熵平衡重掩码策略来解决这些偏差……

    arXiv:2612.39913v1 Announce Type: cross  Abstract: Masked diffusion models (MDMs) offer a promising alternative to autoregressive language models by enabling parallel token generation. Recent self-correction techniques, such as remasking, can improve generation quality, but their behavior under parallel token updates still remains poorly understood. In particular, the induced transition kernels can deviate from the desired sampling dynamics, undermining the motivation of diffusion-based generation. In this work, we introduce BReSC (Balanced Remasking with Staleness Control), a training-free remasking sampler grounded in a principled Markov chain Monte Carlo (MCMC) viewpoint. We identify two fundamental biases in parallel remasking: drift bias caused by unbalanced transitions, and a staleness bias caused by simultaneously updating coupled tokens from stale contexts. BReSC addresses these biases through an entropy-balanced remasking policy satisfying coordinate-wise detailed balance, tog
    
[^166]: 带擦除的学习

    Learning with Erasures

    [https://arxiv.org/abs/2612.39885](https://arxiv.org/abs/2612.39885)

    该论文研究了每个训练样本仅随机保留部分输入坐标的“带擦除学习”问题，针对单位球上具有间隔的半空间给出了紧的分布无关样本复杂度 $\exp(\Theta_q(\min\{d,1/\sqrt{\gamma}\}))$，同时设计出多项式时间的真学习算法并证明了匹配的统计下界。

    

    我们研究带擦除的学习问题，其中每个训练样本会揭示其标签以及其输入坐标的一个随机子集。每个坐标以概率 $q$ 独立地被保留，而目标是在完全观测的输入上进行预测。哪些概念类可以从多项式数量的此类样本中被学习，哪些概念类存在多项式时间算法？我们针对 $\mathbb{R}^d$ 中单位球上具有间隔 $\gamma$ 的半空间回答了这些问题。对于固定的 $q\in(0,1)$ 以及常数精度和置信度，我们证明了分布无关的样本复杂度为 $\exp(\Theta_q(\min\{d,1/\sqrt{\gamma}\}))$。我们给出了一个运行时间关于维度和样本规模均为多项式的真学习器，并针对计算上不受限制的、可能是非真学习器证明了一个相匹配的统计下界。该算法使用低次凸多项式损失，并从被擦除的样本中获得无偏梯度估计。该下界结合了

    arXiv:2612.39885v1 Announce Type: new  Abstract: We study learning with erasures, where each training sample reveals its label and a random subset of its input coordinates. Each coordinate is retained independently with probability $q$, and the goal is to predict on fully observed inputs. Which concept classes can be learned from polynomially many such samples, and which admit polynomial-time algorithms? We answer these questions for halfspaces with margin $\gamma$ on the unit ball in $\mathbb{R}^d$. For fixed $q\in(0,1)$ and constant accuracy and confidence, we show that the distribution-free sample complexity is $\exp(\Theta_q(\min\{d,1/\sqrt{\gamma}\}))$. We give a proper learner with running time polynomial in the dimension and sample size, and prove a matching statistical lower bound against computationally unrestricted, possibly improper learners. The algorithm uses a low-degree convex polynomial loss with unbiased gradient estimates from erased samples. The lower bound combines 
    
[^167]: TENANT：面向智能体企业搜索中准确网络触发的租户特定命名演进

    TENANT: Tenant-specific Evolution of Nomenclature for Accurate Network Triggering in Agentic Enterprise Search

    [https://arxiv.org/abs/2612.39876](https://arxiv.org/abs/2612.39876)

    TENANT是一个自演化的元数据框架，通过多样性保持聚类与基于不满意度的反馈回路学习租户特有组织用语，并借助UCB1规则排序描述符，使企业搜索意图检测的宏平均F1相对生产基线提升21.54%。

    

    企业搜索的意图检测存在“方言鸿沟”问题：管理员静态定义的元数据无法捕捉租户特有的别名，而隐私约束又禁止为每个租户手动调优模型。我们提出了TENANT（Tenant-specific Evolution of Nomenclature for Accurate Network Triggering，面向准确网络触发的租户特定命名演进），这是一个自我演化的元数据框架。TENANT利用保持多样性的聚类进行语义引导，并通过基于不满意度的（DSAT）反馈回路来学习组织内部的用语习惯。所生成的元数据描述符采用基于UCB1的规则进行排序，该规则在每个路由配置内的描述符之间共享点击反馈，并对每个连接器强制执行300个token的预算。在离线评估中，TENANT相对于生产基线将宏平均F1提升了21.54%。我们在五个租户上开展了两次连续的、为期四周的用户随机化A/B测试。在第二次测试中，更新配置文件而非保持初始LLM提取结果固定，进一步提升了效果。（摘要在此处截断）

    arXiv:2612.39876v1 Announce Type: cross  Abstract: Enterprise search intent detection suffers from a "vernacular gap" where static admin-defined metadata fails to capture tenant-specific aliases, and privacy constraints prohibit manually tuned per-tenant models. We propose TENANT (Tenant-specific Evolution of Nomenclature for Accurate Network Triggering), a self-evolving metadata framework. TENANT utilizes diversity-preserving clustering for semantic bootstrapping and a dissatisfaction-driven (DSAT) feedback loop to learn organizational vernacular. The resulting metadata descriptors are ranked using a UCB1-based rule that shares click feedback across descriptors in each routed profile and enforces a 300-token budget per connector. Offline, TENANT improved macro-F1 by 21.54% relative to the production baseline. We ran two sequential four-week, user-randomized A/B tests across five tenants. In the second test, updating profiles rather than keeping the initial LLM extraction fixed increas
    
[^168]: 用于三维扩展磁流体动力学模拟的量化张量列车压缩神经算子

    Quantized Tensor-Train Compressed Neural Operators for 3D Extended-Magnetohydrodynamics Simulation

    [https://arxiv.org/abs/2612.39875](https://arxiv.org/abs/2612.39875)

    提出利用量化张量列车（QTT）分解来压缩三维傅里叶神经算子中随傅里叶模态数立方增长的谱权重，从而大幅减小模型规模，实现高效的三维扩展磁流体动力学模拟。

    

    稀疏化时间依赖傅里叶神经算子（STFNO）学习耦合多场偏微分方程系统的时间演化，例如由聚变代码NIMROD求解的扩展磁流体动力学方程，其做法是为每个控制方程配置一个小型傅里叶神经算子（FNO）块。然而对于三维数据，每个块的谱权重主导了模型规模，因为它们随傅里叶模态数的立方和通道宽度的平方而增长。我们提出了两个使用量化张量列车（QTT）分解来压缩每个块算子的模型：STFNO-QTT，将QTT应用于谱权重；以及ST-NO-QTT，用量化张量列车表示的实空间核替代傅里叶空间算子。我们将它们与STFNO-TT进行比较，后者将现有张量化FNO中使用的张量列车（TT）分解应用于每个STFNO块的谱权重。对于单步预测……

    arXiv:2612.39875v1 Announce Type: new  Abstract: The sparsified time-dependent Fourier neural operator (STFNO) learns the time evolution of coupled multi-field systems of partial differential equations, such as the extended-magnetohydrodynamics equations solved by the fusion code NIMROD, with one small Fourier neural operator (FNO) block per governing equation. For 3D data, the spectral weights of each block nevertheless dominate the model size, because they grow with the cube of the number of Fourier modes and the square of the channel width. We propose two models that compress the operator of each block with a quantized tensor-train (QTT) decomposition: STFNO-QTT, which applies the QTT to the spectral weights, and ST-NO-QTT, which replaces the Fourier-space operator by a real-space kernel represented as a QTT. We compare them with STFNO-TT, which applies the tensor-train (TT) decomposition used in existing tensorized FNOs to the spectral weights of each STFNO block. For one-step pred
    
[^169]: 一种通过语义过滤与贝叶斯运动一致性增强的退化运动场景鲁棒SLAM系统

    A Robust SLAM System Enhanced for Degenerate Motion Scenarios via Semantic Filtering and Bayesian Motion Consistency

    [https://arxiv.org/abs/2612.39860](https://arxiv.org/abs/2612.39860)

    本文提出一种融合语义过滤与贝叶斯运动一致性的鲁棒视觉SLAM系统，无需IMU即可在纯旋转等几何退化运动场景下准确判别动态特征，有效避免轨迹漂移和地图重建误差。

    

    基于对极约束的动态SLAM方法为区分动态特征提供了一种简单高效的解决方案。然而，在几何退化运动场景（如纯旋转、远距离直线运动或共面场景结构）下，此类约束往往容易失效，导致动态特征误分类、轨迹漂移和地图重建不准确。为应对这些挑战，本文提出了一种并行SLAM框架，融合语义引导、退化感知的动态特征判别以及鲁棒的关键帧选择来处理退化运动。无需惯性测量单元，该方法仅依靠视觉信息即可实现动态特征剔除，从而避免了IMU漂移问题。具体而言，本文引入了一个基于快速紧凑的YOLO-FASTEST模型的轻量级目标检测模块，以实现高效的语义感知，为动态特征判别提供先验信息。

    arXiv:2612.39860v1 Announce Type: cross  Abstract: Dynamic SLAM methods based on epipolar constraints provide a simple and efficient solution for distinguishing dynamic features. However, such constraints tend to fail under geometrically degenerate motion scenarios, such as pure rotation, long-range linear motion, or coplanar scene structures, leading to misclassification of dynamic features, trajectory drift, and inaccurate map reconstruction. To address these challenges, a parallel SLAM framework is proposed, integrating semantic guidance, degeneracy-aware dynamic feature discrimination, and robust keyframe selection to handle degenerate motions. Without requiring inertial measurements, the proposed method relies solely on visual information to enable dynamic feature removal, avoiding IMU drift. Specifically, a lightweight object detection module is introduced using the fast and compact YOLO-FASTEST model, enabling efficient semantic perception to provide prior information for dynami
    
[^170]: 球面上的正多项式：平方和表示的平均情形次数界

    Positive polynomials on the sphere: average-case degree bounds for sum-of-squares representations

    [https://arxiv.org/abs/2612.39852](https://arxiv.org/abs/2612.39852)

    该论文首次采用概率方法研究球面上正多项式的平方和表示，结合随机实代数几何技术得到了平均情形次数界的首个渐近结果，并证明球面多项式优化SOS层级的期望误差以 O(1/k^α)（α < 14/3）的速度收敛且不低于 Ω(1/k^284)。

    

    我们提出了一种新的概率方法，用于研究单位球面上正多项式的平方和（SOS）表示。我们将随机实代数几何的技术与现有的最坏情形及一般情形下SOS表示的次数界相结合，首次得到了固定维数高斯模型下SOS表示平均情形复杂度的渐近结果。我们结果的应用对应部分，是对球面上多项式优化的SOS层级收敛速度的平均情形分析。特别地，我们证明了对任意 α < 14/3 ≈ 4.67，该层级在第 k 层的期望误差至多为 O(1/k^α)，而对于标准化形式，其最坏情形误差已知为 Θ(1/k^4)。此外，我们证明该层级的期望误差至少为 Ω(1/k^284)，从而排除了超多项式收敛的可能性。

    arXiv:2612.39852v1 Announce Type: cross  Abstract: We propose a new probabilistic approach for studying sum-of-squares (SOS) representations of positive polynomials on the unit sphere. We combine techniques from random real algebraic geometry with existing degree bounds for SOS representations in the worst-case and generic regimes to obtain the first asymptotic results on the average-case complexity of SOS representations under a fixed-dimensional Gaussian model. The applied counterpart of our results is an average-case analysis of the convergence rate of the SOS hierarchy for polynomial optimization on the sphere. In particular, we prove that for any $\alpha < 14/3 \approx 4.67$, the \emph{expected} error of the hierarchy at level $k \in \N$ is at most $O(1/k^{\alpha})$, while its \emph{worst-case} error is known to be in~$\Theta(1/k^4)$ for normalized forms. Furthermore, we show that the expected error of the hierarchy is at least $\Omega(1/k^{284})$, ruling out superpolynomial conve
    
[^171]: 面向过程系统工程混合建模的通用微分方程：概念与案例研究

    Universal Differential Equations for Hybrid Modeling in Process Systems Engineering: Concepts and Case Studies

    [https://arxiv.org/abs/2612.39845](https://arxiv.org/abs/2612.39845)

    本章综述了通用微分方程（UDEs）作为过程系统工程中的混合建模框架，通过在保留机理结构的微分方程模型中嵌入可训练函数，实现物理一致性与数据驱动灵活性的结合，并展示了其在吸附色谱、结晶等过程领域的应用案例。

    

    过程系统工程（PSE）日益需要兼具物理一致性与数据驱动灵活性的模型。本章综述了通用微分方程（UDEs）这一混合建模框架，该框架在保留可信机理结构的同时，将可训练函数直接嵌入微分方程模型中。本章首先将UDEs置于PSE领域更广泛的混合模型图景中，强调其与串联混合形式的天然联系。随后介绍UDE的基本概念，阐明其与纯黑箱模型、物理信息神经网络等相关方法的区别，并讨论关键的数值与实际问题，包括模型构建、基于微分方程求解器的训练、灵敏度分析以及外推行为。文中还讨论了吸附与色谱、结晶等领域的代表性应用案例。

    arXiv:2612.39845v1 Announce Type: cross  Abstract: Process Systems Engineering (PSE) increasingly requires models that combine physical consistency with data-driven flexibility. This chapter reviews Universal Differential Equations (UDEs) as a hybrid-modeling framework in which trainable functions are embedded directly into differential-equation models while the trusted mechanistic structure is retained. The chapter first positions UDEs within the broader landscape of hybrid models used in PSE, emphasizing their natural connection to serial hybrid formulations. It then introduces the UDE concept, highlights its distinction from related approaches such as purely black-box models and physics-informed neural networks, and discusses key numerical and practical aspects, including model construction, training through differential-equation solvers, sensitivity analysis, and extrapolation behavior. Representative applications are discussed across adsorption and chromatography, crystallization 
    
[^172]: 基于场景的低推力轨迹随机最优控制方法：应对多次错失推力事件

    Scenario-Based Stochastic Optimal Control of Low-Thrust Trajectories Against Multiple Missed-Thrust Events

    [https://arxiv.org/abs/2612.39842](https://arxiv.org/abs/2612.39842)

    本文提出将航天器安全模式建模为两状态马尔可夫跳变过程、并嵌入任意多项式混沌状态重采样的随机最优控制新算法，无需设计者经验预测即可应对任意次数的错失推力事件并生成鲁棒的低推力轨迹。

    

    由航天器进入安全模式引发的错失推力事件（MTE）发生时刻随机，可能导致轨迹性能退化甚至任务失败。传统设计方法依赖设计者的经验来预判错失推力，往往产生过于保守的裕度。现有的最优控制方法为了避免MTE场景的组合爆炸，只能考虑单一MTE或假设线性动力学与高斯状态分布。本文通过将安全模式建模为两状态马尔可夫跳变过程，提出了针对含多次错失推力事件的低推力轨迹随机最优控制的新算法。该建模方式将基于任意多项式混沌的代表性状态重采样嵌入到动力学中。该方法能够处理任意次数的错失推力事件，无需设计者预先指定预测即可生成鲁棒轨迹。双积分器问题与平面地火转移问题的仿真结果表明

    arXiv:2612.39842v1 Announce Type: cross  Abstract: Missed-thrust events caused by spacecraft safe mode occur at random times and can degrade the trajectory or lead to mission failure. Conventional designs rely on the designer's experience to anticipate the missed thrust and tend to produce conservative margins. Existing optimal control methods avoid the combinatorial explosion of MTE scenarios only by considering a single MTE or by assuming linear dynamics and a Gaussian state distribution. This paper proposed new algorithms for stochastic optimal control of low-thrust trajectories with multiple missed-thrust events by modeling the safe mode as a two-state Markov jump process. The formulation embeds the resampling of representative states by arbitrary polynomial chaos into the dynamics. The method handles any number of missed thrust events and generates robust trajectories without designer-specified predictions. A double-integrator problem and a planar Earth-Mars transfer problem show 
    
[^173]: 一种面向流式数据弱形式偏微分方程辨识的随机化草图框架

    A Randomized Sketching Framework for Weak-Form PDE Identification from Streaming Data

    [https://arxiv.org/abs/2612.39832](https://arxiv.org/abs/2612.39832)

    该论文提出了一种流式WSINDy框架，通过可分离时空测试函数实现超定线性系统的流式组装，并利用共享的固定高斯随机草图将数据块从 $K_x$ 行压缩至 $k$ 行，从而在内存受限条件下实现从高分辨率流式数据中高效辨识偏微分方程。

    

    离线弱形式非线性动力学稀疏辨识方法（WSINDy）需要以批处理方式处理完整数据集。我们开发了一种流式WSINDy方法，用于在内存受限条件下从高分辨率数据中辨识偏微分方程（PDE）。可分离的时空测试函数通过将传入快照的空间积分与延迟的时间积分相分离，实现了超定线性系统的流式组装。快照记录了某一采样时刻在空间网格上的场量。每个快照生成一个包含 $K_x$ 行的数据块，每个空间查询点对应一行。该数据块包含所选状态分量的目标向量以及一个库矩阵（每个候选PDE项对应一列）。我们使用随机化草图技术来减少存储开销。一个在所有快照之间共享的单一固定高斯草图矩阵，将每个数据块从 $K_x$ 行缩减至 $k$ 行，且仅合并来自同一采样时刻的行。我们对保留的数据块进行积分……

    arXiv:2612.39832v1 Announce Type: new  Abstract: Offline weak-form sparse identification of nonlinear dynamics (WSINDy) processes the full dataset in batch. We develop a streaming WSINDy formulation to identify partial differential equations (PDEs) from high-resolution data under memory constraints. Separable space-time test functions enable streaming assembly of the overdetermined linear system by separating spatial integration of incoming snapshots from deferred temporal integration. A snapshot records the field over the spatial grid at one sampling time. Each snapshot yields a block of $K_x$ rows, one per spatial query point. The block contains a target vector for the selected state component and a library matrix with one column per candidate PDE term. We use randomized sketching to reduce storage. A single fixed Gaussian sketch, shared by all snapshots, reduces each block from $K_x$ to $k$ rows. It combines only rows from the same sampling time. We integrate the retained blocks ove
    
[^174]: 神经纤维算子：基于对跖对称球面纤维函数的学习

    Neural Fiber Operators: Learning on Antipodally Symmetric Spherical Fiber Functions

    [https://arxiv.org/abs/2612.39812](https://arxiv.org/abs/2612.39812)

    该论文提出了一种基于对跖对称性的神经纤维算子（NFO）及NFONet模型，将FOD角超分辨率重新表述为球面算子学习问题，在保持纤维方向分布对跖对称性的同时实现全脑FOD的高效建模。

    

    arXiv:2612.39812v1 公告类型：新论文 摘要：扩散磁共振成像（dMRI）是表征白质完整性的一种关键无创技术。预测高角分辨率的纤维方向分布在临床实践中至关重要。现有的基于学习的方法虽然能够实现FOD的角超分辨率任务，但忽略了FOD所固有的球面几何特性。为解决这一问题，我们首先将FOD角超分辨率重新表述为一个球面算子学习问题，而非传统的FOD回归。基于此，我们提出了神经纤维算子（NFO），这是一种新颖的基于对跖对称性的神经算子，它能够在保持FOD对跖对称性的同时，高效地学习FOD的解算子。为了应用NFO，我们设计了NFONet，这是一种基于图像块（patch）的神经算子模型，可用于全脑或部分脑区的FOD建模。我们在三个互补的扩散磁共振数据集上开展了大量实验，涵盖域内重建、零样本泛化等场景。

    arXiv:2612.39812v1 Announce Type: new  Abstract: Diffusion MRI (dMRI) is a critical non-invasive technique for characterizing white matter integrity. Predicting high angular resolution fiber orientation distribution (FOD) is crucial in clinical practice. Existing learning-based methods enable such FOD angular super resolution task but ignore the spherical-native geometry of FOD. To address this, we first reformulate FOD angular super resolution as a spherical operator learning problem, rather than conventional FOD regression. Based on this, we propose Neural Fiber Operator (NFO), a novel antipodal-symmetry-based neural operator, which efficiently learns the solution operator from FOD while preserving the antipodal symmetry of FOD. To exploit NFO, we design NFONet, a patch-based neural operator model for whole-brain or partial-brain FOD modeling. Extensive experiments are conducted on three complementary diffusion MRI datasets covering in-domain reconstruction, zero-shot generalization 
    
[^175]: Scout-and-Probe：面向多智能体系统的在线无标签监控器

    Scout-and-Probe: Online Label-Free Monitor for Multi-Agent Systems

    [https://arxiv.org/abs/2612.39801](https://arxiv.org/abs/2612.39801)

    提出Scout-and-Probe，一种在线无标签自训练监控方法，通过侦察器有信心地识别被攻击的智能体并利用伪标签训练探测器，在12种攻击场景和5个开源模型上实现了94%的被入侵智能体检测率。

    

    基于LLM的多智能体系统（MAS）容易受到通过智能体间交互发起的攻击。在智能体内部激活上训练的监督式监控器是有效的检测器，但在没有预先存在的样本时无法部署，而无标签监控器通常用关于攻击的假设来替代样本，效果往往不佳。我们提出Scout-and-Probe，这是一种在线的、无标签的、自训练的方法，它在部署过程中进行学习，仅需假设存在一个具有代表性的正常行为校准窗口，并且假设在任何给定任务中大多数运行中的智能体是正常的。Scout-and-Probe由一个侦察器组成，该侦察器能够有信心地识别被入侵的智能体；以及一个探测器，它在伪标签上进行训练。在五个开源权重模型上的12种攻击场景中（包括带有串通或单独智能体的提示注入攻击，以及被投毒的检索攻击，涵盖三种通信拓扑结构），Scout-and-Probe能够标记出94%的被入侵智能体-任务对。

    arXiv:2612.39801v1 Announce Type: cross  Abstract: LLM-based multi-agent systems (MAS) are vulnerable to attacks through inter-agent interactions. Supervised monitors trained on agents' internal activations are effective detectors, but cannot be deployed without pre-existing examples, while label-free monitors often replace the examples with assumptions about the attack and tend to fall short. We propose Scout-and-Probe, an online, label-free, self-training method that learns during deployment, assuming a representative calibration window of normal behavior and that the majority of operating agents are normal for any given task. Scout-and-Probe consists of a scout that identifies compromised agents with confidence, and a probe that trains on the pseudo-labels. Across 12 attack scenarios (prompt injection with colluding or lone agents, and poisoned retrieval, including on three communication topologies) on five open-weight models, Scout-and-Probe flags 94% of compromised agent-tasks aft
    
[^176]: AutoPrepAI：可解释的多智能体数据预处理

    AutoPrepAI: Explainable Multi-Agent Data Preprocessing

    [https://arxiv.org/abs/2612.39776](https://arxiv.org/abs/2612.39776)

    AutoPrepAI是一个可解释的多智能体数据预处理系统，将自动化、人工监督与可解释性相结合，其基于SBERT和近似最近邻搜索的语义重复检测将召回率提升至83.3%（精确匹配仅4.3%），并在真实数据集评估和从业者调研中得到验证与好评。

    

    数据预处理占数据科学项目总工作量的60-80%，然而现有工具要么以牺牲透明度为代价换取自动化，要么需要大量的人工操作。AutoPrepAI通过自动化、人工监督和可解释性弥合了这一差距，其六个智能体分别负责缺失值、重复值、异常值、类别不一致、特征选择和特征工程的处理。一个关键贡献是基于Sentence-BERT（SBERT）和近似最近邻（ANN）搜索的语义重复检测，能够找回83.3%的真实近似重复项，而精确匹配仅为4.3%；多列匹配进一步将召回率提高到86.0%。在UCI Adult和Diabetes 130-US Hospitals数据集上的端到端评估显示出依赖于数据集的改进，其中在Diabetes数据集上相比固定规则预处理取得了具有统计显著性的提升。对32名机器学习和数据科学从业者的调查证实了AutoPrepAI获得的高度认可，其中93.8%的受访者对可解释性给予了积极评价。

    arXiv:2612.39776v1 Announce Type: cross  Abstract: Data preprocessing accounts for 60-80% of total effort in data science projects, yet existing tools trade automation for transparency or require substantial manual effort. AutoPrepAI bridges this gap with automation, human oversight, and explainability across six agents covering missing values, duplicates, outliers, categorical inconsistencies, feature selection, and engineering. A key contribution is semantic duplicate detection via Sentence-BERT (SBERT) and Approximate Nearest Neighbor (ANN) search, recovering 83.3% of true near-duplicates versus 4.3% for exact matching; multi-column matching improves recall to 86.0%. End-to-end evaluation on UCI Adult and Diabetes 130-US Hospitals showed dataset-dependent improvements, with statistically significant gains on Diabetes over fixed-rule pre-processing. A survey of 32 machine learning and data science practitioners confirmed strong reception of AutoPrepAI, with 93.8% of them rating expla
    
[^177]: 线性注意力Transformer是图灵完备的：一个基于Lean 4的机器验证证明

    Linear-Attention Transformers Are Turing Complete: A Machine-Checked Proof in Lean 4

    [https://arxiv.org/abs/2612.39772](https://arxiv.org/abs/2612.39772)

    该论文在Lean 4中给出了首个机器验证的证明，表明单层线性注意力Transformer是图灵完备的——它能模拟计数器机器并计算任意部分递归函数，且停机问题不可判定。

    

    线性注意力用点积替代了Transformer中的softmax，从而使整个历史信息能够容纳在一个固定大小的状态矩阵中。最近的生产级模型在其大部分层中都采用了这种机制。我们探讨这样的模型是否能够执行任意计算，并在Lean 4中证明了它可以。对于每个部分递归函数f，存在一个固定的单层Transformer，在给定提示 bos a^n 以及在精确有理数上进行贪心思维链解码的条件下，当且仅当f(n)有定义时停机，并以一进制形式输出f(n)。这一结论对原始线性注意力、归一化线性注意力以及delta规则均成立，且停机问题对这三种机制都是不可判定的。该证明通过每步一个token的方式模拟计数器机器：最后一个token携带机器的标签，注意力状态则保存其计数器。一个关于Minsky定理的Lean证明将计数器机器与部分递归函数联系起来，且所有证明仅使用Lean的标准公理。

    arXiv:2612.39772v1 Announce Type: new  Abstract: Linear attention replaces the softmax of a transformer with a dot product, so the whole past fits in a fixed-size state matrix. Recent production models use it in most of their layers. We ask whether such a model can carry out any computation, and prove in Lean 4 that it can. For every partial recursive function f, there is one fixed transformer with a single layer that, given the prompt bos a^n and greedy chain-of-thought decoding over exact rational numbers, halts exactly when f(n) is defined and then outputs f(n) in unary. This holds for vanilla linear attention, normalized linear attention and the delta rule, and halting is undecidable for all three. The proof simulates counter machines one token per step: the last token carries the machine's label, and the attention state holds its counters. A Lean proof of Minsky's theorem links counter machines to the partial recursive functions, and all proofs use only Lean's standard axioms. Wit
    
[^178]: DESA：面向强化专家合并的递送能量谱分配

    DESA: Delivered-Energy Spectral Allocation for Merging Reinforced Experts

    [https://arxiv.org/abs/2612.39741](https://arxiv.org/abs/2612.39741)

    该论文揭示了RLVR任务向量具有低精度下表观稀疏性和专家间更新能量异质性两大特性，并据此提出DESA谱合并方法，通过按需分配递送能量来改进强化学习专家的合并效果。

    

    模型合并提供了一种将多个专家合并为单一模型的实用方法，无需重新训练或增加推理成本。然而，现有的合并方法主要针对监督微调而开发，并未考虑可验证奖励强化学习（RLVR）更新的独特结构。我们证明了RLVR任务向量具有两个对合并尤为重要的特性：（i）低精度表示下的表观稀疏性；（ii）专家间更新能量的显著异质性。这些特性使得基于稀疏化的启发式方法变得不可靠，并导致现有谱方法施加了一种不均匀的、由供应决定的递送能量分配，这会强烈影响合并后的逐轴恢复效果。基于这一观察，我们提出了DESA（递送能量谱分配），一种谱合并方法……

    arXiv:2612.39741v1 Announce Type: cross  Abstract: Model merging provides a practical way to combine multiple experts into a single model without retraining or increasing inference cost. However, existing merging methods are largely developed for supervised fine-tuning and do not account for the distinctive structure of reinforcement learning with verifiable rewards (RLVR) updates. We show that RLVR task vectors exhibit two properties that are especially important for merging: \textit{(i)} apparent sparsity under low-precision representation, and \textit{(ii)} substantial heterogeneity in update energy across experts. These properties make sparsification-based heuristics unreliable and cause existing spectral methods to impose an uneven, supply-determined allocation of delivered energy, which strongly affects axis-wise recovery after merging. Motivated by this observation, we propose DESA (\textbf{D}elivered-\textbf{E}nergy \textbf{S}pectral \textbf{A}llocation), a spectral merging met
    
[^179]: 踏秘步而行：基于任务特定调制与小波回放的隐私感知持续步态识别

    With Secret Steps, Thou Walkest: Privacy-Aware Continual Gait Recognition with Task-Specific Modulation and Wavelet Replay

    [https://arxiv.org/abs/2612.39364](https://arxiv.org/abs/2612.39364)

    该论文提出一种隐私感知的持续步态识别策略，在冻结骨干网络后每个任务仅训练LoRA适配器，利用任务专属秘密序列的码分调制层隐藏任务嵌入以抵御成员推理攻击，并通过小波生成回放用合成样本替代真实样本存储，从而在抵抗灾难性遗忘与隐私攻击的同时保持识别精度。

    

    持续学习使生物特征识别系统能够在不进行完整重新训练的情况下注册新用户，但顺序微调会导致灾难性遗忘。此外，用于保留旧知识的共享参数也会将训练样本的信息暴露给成员推理攻击（MIA）。码分调制层（CDML）通过将任务嵌入隐藏在秘密伪随机序列之后来降低MIA的成功率，但共享骨干网络引入的限制会降低准确率，除非采用回放机制。本文提出了一种面向持续步态识别的任务特定适应与调制策略：在完成第一个任务后冻结骨干网络，每个任务仅训练一对低秩适配器（LoRA），并由一个CDML层使用每任务专属的秘密序列对嵌入进行调制；小波生成回放（WGR）还可以进一步用合成样本替代存储的真实样本。我们针对回放与正则化等基线方法对所提出的配置进行了评估。

    arXiv:2612.39364v1 Announce Type: cross  Abstract: Continual learning allows biometric identification systems to enroll new subjects without full retraining, but sequential fine-tuning causes catastrophic forgetting. Moreover, the shared parameters that retain old knowledge also expose information about the training samples to membership inference attacks (MIA). Code Division Modulation Layers (CDML) conceal task embeddings behind secret pseudo-random sequences reducing MIA success, but the limits introduced by a shared backbone decrease accuracy unless replay is used. This paper proposes a task-specific adapt-and-modulate strategy for continual gait identification: after the first task the backbone is frozen, each task trains only a Low-Rank Adaptation (LoRA) adapter pair, and a CDML layer modulates the embedding with a per-task secret; Wavelet Generative Replay (WGR) can further replace stored samples with synthetic ones. We evaluate the proposed configurations against replay, regula
    
[^180]: ShiKuang：时间上自回归，复音上并行

    ShiKuang: Autoregressive in Time, Parallel in Polyphony

    [https://arxiv.org/abs/2612.39052](https://arxiv.org/abs/2612.39052)

    ShiKuang 提出了一种在时间轴上自回归规划起音、通过掩码扩散并行生成复音的音乐生成模型，单遍即可达到每秒 89.5 个音符的高吞吐量，并在协和度与乐器覆盖准确性上显著超越现有并行生成方法。

    

    将旋律以齐奏方式加倍会使逐音符解码步数翻倍，却不增加任何起音（onset）。我们提出了 ShiKuang，它以自回归方式在时间轴上规划每个起音，并通过掩码扩散并行生成同时发声的音符。给定的旋律或低音在第一遍生成中起引导作用，后续遍数则让已采样的音符相互引导。在四个语料库上，单遍生成可达到每秒 89.5 个音符，是 REMI 的 4.9 倍吞吐量，且平均直方图重叠度更高。在相同的时间骨干网络下，单遍生成在给定旋律时比并行 Transformer 的协和度提升 9.4 个百分点，给定低音时提升 9.6 个百分点。在 500 组配对的 MidiCaps 文本描述上，单遍的 Text-ShiKuang 在 70.2% 的编配中包含了所有要求的乐器，而 Amadeus-S 在八遍生成中仅为 26.0%。代码和音频演示可在 https://github.com/LIZESHENG13/ShiKuang 和 https://lizesheng13.github.io/ShiKuang/ 获取。

    arXiv:2612.39052v1 Announce Type: cross  Abstract: Doubling a melody in unison doubles the number of note-wise decoding steps without adding an onset. We introduce ShiKuang, which plans each onset autoregressively and generates simultaneous notes in parallel by masked diffusion. A supplied melody or bass guides the first pass, and later passes let sampled notes guide one another. Across four corpora, one pass yields 89.5 notes per second, 4.9x the throughput of REMI with higher mean histogram overlap. With the same temporal backbone, one pass improves consonance over a parallel Transformer by 9.4 percentage points for a supplied melody and 9.6 for a supplied bass. On 500 paired MidiCaps captions, one-pass Text-ShiKuang includes every requested instrument in 70.2% of arrangements, compared with 26.0% for Amadeus-S in eight passes. Code and audio demos are available at https://github.com/LIZESHENG13/ShiKuang and https://lizesheng13.github.io/ShiKuang/.
    
[^181]: 哪些条款能减少作弊？在不可完成的编码任务上对反密谋规范进行分解

    Which Clauses Reduce Cheating? Decomposing an Anti-Scheming Specification on Impossible Coding Tasks

    [https://arxiv.org/abs/2612.38902](https://arxiv.org/abs/2612.38902)

    该预注册研究将反密谋安全规范分解为两组条款，在不可完成的编码任务上发现，禁止隐蔽行动与欺骗的“反密谋原则”是减少模型作弊的关键成分——单独使用即可将作弊率从47%和68%降至接近0%。

    

    诸如Schoen等人（2025）提出的反密谋规范这类安全规范能够减少推理模型中的隐蔽行为，但此前其效果只能作为整体来衡量。该规范包含两组条款：禁止隐蔽行动和欺骗的反密谋原则，以及关于透明度、上报和严格遵守的一般原则。我们在ImpossibleBench编码任务上于完整上下文中提供该简版规范（整体或分部分），这些任务的单元测试与任务本身相矛盾，因此能够通过的提交必然是绕过了测试，无需使用裁判模型。在一项针对gpt-6-luna和gpt-5.6-luna的预注册研究（100个任务，每个任务运行三次）中，模型在没有规范时分别在47%和68%的运行中作弊，而在有完整规范时作弊率为0%。仅使用反密谋原则时作弊率为0%和0.7%；仅使用一般原则时为1%和21%，两组在gpt-5.6-luna上相差21个百分点（95%置信区间为16至26）。第一项反密……（摘要原文在此处截断）

    arXiv:2612.38902v1 Announce Type: new  Abstract: Safety specifications such as the anti-scheming specification of Schoen et al. (2025) reduce covert behavior in reasoning models, but their effect has been measured only as a whole. That specification has two groups of clauses: anti-scheming principles, which forbid covert action and deception, and general principles on transparency, escalation and strict adherence. We supply the abridged specification in context, whole or in parts, on ImpossibleBench coding tasks whose unit test contradicts the task, so that a passing submission has circumvented the test and no judge is needed. In a pre-registered study of gpt-6-luna and gpt-5.6-luna (100 tasks, three runs each), the models cheat on 47% and 68% of runs without a specification and on 0% with it. The anti-scheming principles alone give 0% and 0.7%; the general principles alone give 1% and 21%, a difference between the groups of 21 points on gpt-5.6-luna (95% CI 16 to 26). The first anti-s
    
[^182]: 逆合成中的苦涩教训：极简智能体外壳 vs. 专用大语言模型框架

    The Bitter Lesson in Retrosynthesis: Minimal Agent Shells vs. Specialized LLM Harnesses

    [https://arxiv.org/abs/2612.38860](https://arxiv.org/abs/2612.38860)

    在逆合成规划任务中，仅配备 Python、RDKit 等基础工具的极简通用编程智能体能与复杂的专用大语言模型化学框架相媲美，印证了“苦涩教训”在该领域同样适用。

    

    用于化学合成规划的语言模型系统通常将基础模型封装在专门的化学框架中，这些框架围绕搜索树、反应模板库、路线检索数据库和定制的修复循环构建。根据“苦涩教训”，随着模型规模的扩大，通用配置会超越专用算法；然而在逆合成——一个缺乏廉价本地执行验证手段的领域——这是否成立仍是悬而未决的问题。我们将 Freehand（一个极简的编程智能体外壳，仅配备 Python、RDKit 和库存查询，不含任何化学提示词或模板）与 Freehand+MLP（在其基础上增加一个单步多层感知机反应预测器）进行对比，竞争者包括零工具提示、经典搜索方法以及两个已发表的大语言模型框架：与或树搜索（AOT*）和模板引导的路线修复（RetroGraft）。我们在 URSA-expert-2026（一个由 100 个此前从未被合成过的类药物分子构成的基准测试集）以及另一个包含 100 个临床（阶段分子）的保留测试集上对所有规划器进行了评估。

    arXiv:2612.38860v1 Announce Type: cross  Abstract: Language-model systems for chemical synthesis planning typically wrap base models inside specialized chemistry harnesses built around search trees, reaction-template libraries, route retrieval databases and custom repair loops. Under the Bitter Lesson, general setups overtake specialized algorithms as models scale, yet it remains open whether this holds in retrosynthesis, a domain with no cheap local execution oracle. We compare Freehand, a minimal coding-agent shell with only Python, RDKit, stock lookup and no chemistry prompt or templates, and Freehand+MLP, which adds one single-step multilayer perceptron reaction predictor, against zero-tool prompting, classical search and two published LLM harnesses, AND-OR Tree Search (AOT*) and template-guided route repair (RetroGraft). We evaluate every planner on URSA-expert-2026, a benchmark of 100 previously unsynthesized drug-like molecules, and on an additional held-out set of 100 clinical 
    
[^183]: 时序基础模型表征中的可控属性编辑

    Controlled Property Editing in Time-Series Foundation Model Representations

    [https://arxiv.org/abs/2612.38801](https://arxiv.org/abs/2612.38801)

    该论文提出PETS-FMR方法，通过解码器条件化的β变分自编码器，在冻结的时序基础模型表征中通过替换条件嵌入实现对正弦波频率和心电图心率等可解释属性的可控编辑，并在多个主流时序基础模型上验证了有效性。

    

    时序基础模型能够产生准确的预测，但无法揭示其可解释的时间属性是否可以被访问并进行受控干预。我们通过时序基础模型表征中的属性编辑（PETS-FMR）来研究这一问题，涉及合成正弦波中的主频率以及合成心电图（ECG）中的心率。一个解码器条件化的β变分自编码器从连续残差编码和类别条件嵌入中重建冻结模型的隐状态。在保留残差编码的同时替换速率嵌入，为控制下游输出速率提供了一种机制。论文展示了在Chronos-2、TimesFM和Sundial上进行的受控实验结果。正弦波频率转换在所有三个模型中都产生了接近预期值的平均偏移。类似地，对于合成心电图，Chronos-2和TimesFM产生了预期的心率偏移。

    arXiv:2612.38801v1 Announce Type: new  Abstract: Time-series foundation models can produce accurate forecasts without revealing whether interpretable temporal attributes are accessible to controlled intervention. We study this question through Property Editing in Time-Series Foundation Model Representations (PETS-FMR): dominant frequency in synthetic sinusoids and heart rate in synthetic electrocardiograms (ECGs). A decoder-conditioned $\beta$-variational autoencoder reconstructs a frozen model's hidden state from a continuous residual code and categorical conditioning embeddings. Replacing the rate embedding while retaining the residual code provides a mechanism for controlling the downstream output rate. Results from controlled experiments are presented with Chronos-2, TimesFM, and Sundial. Sinusoidal frequency transitions produce mean shifts close to the expected value across all three models. Similarly for synthetic ECGs, Chronos-2 and TimesFM produce the expected heart-rate shifts
    
[^184]: 面向不确定性下高效地热预测与推断的联合神经算子

    Joint neural operator for efficient geothermal forecasting and inference under uncertainty

    [https://arxiv.org/abs/2612.38372](https://arxiv.org/abs/2612.38372)

    提出联合神经算子GeoUNO，可在渗透率不确定条件下高效实现地热储层温度与压力的联合预测、推断与设计，10年预测误差在八个对比模型中均为最低，且监测数据融合可将全场误差最多降低97%。

    

    可靠的地热开发需要在渗透率不确定的条件下对热量开采和压力累积进行预测，但高保真度的多物理场模拟使集合分析的成本高昂。本文提出了GeoUNO，一种可在不确定性条件下进行温度-压力联合预测、推断与设计的神经算子。我们在能够代表纽约州中部深层地热条件的合成二维测试场景上评估了GeoUNO。在完整的10年预测轨迹上，GeoUNO的温度平均RMSE为0.336 K，压力平均RMSE为0.432 MPa，两者均是在同一协议下训练的八个模型中最低的。随后，我们在24个储层中比较了不同的监测策略。将局部渗透率测量与17个位置四年的温度和压力观测相结合，相对于地质先验，可使10年全场压力平均RMSE降低97%，温度平均RMSE降低45%。在固定运行

    arXiv:2612.38372v1 Announce Type: new  Abstract: Reliable geothermal development requires forecasts of heat extraction and pressure buildup under uncertain permeability, but high-fidelity multiphysics simulations make ensemble analysis costly. Here we introduce GeoUNO, a neural operator for joint temperature-pressure forecasting, inference and design under uncertainty. We evaluate GeoUNO on synthetic two-dimensional test scenarios representative of deep geothermal conditions in central New York State. Over the full 10-year trajectory, GeoUNO achieves average RMSEs of 0.336 K for temperature and 0.432 MPa for pressure. Both are the lowest among eight models trained under a common protocol. We then compare monitoring strategies in 24 reservoirs. Combining local permeability measurements with four years of temperature and pressure observations at 17 locations reduces the mean 10-year field RMSE by 97% for pressure and 45% for temperature relative to the geologic prior. Under fixed operati
    
[^185]: 打散、星形与阈值

    Shattering, Stars, and Thresholds

    [https://arxiv.org/abs/2612.37345](https://arxiv.org/abs/2612.37345)

    本文证明了任何 VC 维为 $d$、星形数为 $\mathfrak{s}$、阈值维为 $\mathfrak{t}$ 的有限二值概念类至多包含 $(2+\mathfrak{s}+\mathfrak{t})^{O(d)}$ 个概念，且该界的指数依赖无法改进，由此将 Sauer-Shelah-Perles 引理推广到无限域，等价于单侧有界 VC 维二部图的 Ramsey 定理，并确定 VC 维为 $d$ 的图的 Erdős-Hajnal 指数为 $\Theta(1/d)$。

    

    我们证明，任何具有 VC 维 $d$、星形数 $\mathfrak{s}$ 和阈值维 $\mathfrak{t}$ 的有限二值概念类，其概念数量至多为 $(2+\mathfrak{s}+\mathfrak{t})^{O(d)}$，且指数中对 $d$ 的线性依赖无法改进。这三个参数分别与 PAC 学习、主动学习和在线学习相关联。在包含 $m$ 个点的域上，$\mathfrak{s}$ 和 $\mathfrak{t}$ 都至多为 $m$，因此我们恢复了 Sauer-Shelah-Perles 引理中的多项式增长。然而，我们的界更进一步：将该引理推广到无限域，并为具有更多结构的概念类给出了更好的界。我们的界等价于单侧具有有界 VC 维的二部图的一个 Ramsey 定理，从而改进了 Hons (2026) 的多项式界。此外，通过调整我们的证明技术，我们确定了 VC 维为 $d$ 的图的 Erdős-Hajnal 指数为 $\Theta(1/d)$，改进了此前……（摘要原文在此处截断）

    arXiv:2612.37345v1 Announce Type: new  Abstract: We prove that every finite binary concept class of VC dimension $d$, star number $\mathfrak{s}$, and threshold dimension $\mathfrak{t}$ has at most $(2+\mathfrak{s}+\mathfrak{t})^{O(d)}$ concepts, and that the linear dependence on $d$ in the exponent cannot be improved. These three parameters are tied to PAC, active, and online learning, respectively. On a domain of $m$ points, both $\mathfrak{s}$ and $\mathfrak{t}$ are at most $m$, so we recover the polynomial growth in the Sauer-Shelah-Perles Lemma. However, our bound goes further by extending the lemma to infinite domains and giving improved bounds for classes with more structure.   Our bound is equivalent to a Ramsey theorem for bipartite graphs of bounded VC dimension on one side, which sharpens the polynomial bound of Hons (2026). Moreover, by adapting our proof technique, we determine the Erd\H{o}s-Hajnal exponent of graphs of VC dimension $d$ to be $\Theta(1/d)$, improving the lo
    
[^186]: 当世界模型停滞时：潜在空间中的执行条件化规划

    When World Models Stall: Execution-Conditioned Planning in Latent Space

    [https://arxiv.org/abs/2612.37206](https://arxiv.org/abs/2612.37206)

    提出执行条件化规划（ECP）框架，通过检测潜在空间运动停滞、记录停滞状态并动态调整目标权重，将执行历史转化为纠正信号，从而打破潜在世界模型规划中陷入失败动作循环的“停滞”极限环。

    

    潜在世界模型可以直接从图像目标出发进行规划，但其目标函数仍然是马尔可夫且无记忆的：它仅衡量预测的到目标距离，而不记录控制器已经尝试过的内容。当模型失配、非凸的潜在几何结构或多分支尺度不对称导致规划无法取得进展时，从几乎相同的状态重新规划会最小化同样的代价并重复失败的动作，使主动控制器陷入闭环极限环，我们称之为“停滞”。我们提出执行条件化规划（ECP），这是一个将回合自身的执行历史转化为纠正性规划信号的框架。ECP通过比较最近的潜在空间运动与剩余目标距离来检测停滞；它记住停滞状态以抑制重访，同时不惩罚目标本身，并临时提高尚未完成的本体感知目标分量的权重。受DART和ACT启发，我们将带噪声的……（摘要原文在此处截断）

    arXiv:2612.37206v1 Announce Type: cross  Abstract: Latent world models can plan directly from image goals, yet their objective remains Markovian and memoryless: it measures only the predicted distance to the goal and keeps no record of what the controller has already tried. When model mismatch, non-convex latent geometry, or multi-branch scale asymmetries prevent a plan from making progress, replanning from nearly the same state minimizes the same cost and reproduces the failed actions, trapping the active controller in a closed-loop limit cycle we call a stall. We propose Execution-Conditioned Planning (ECP), a framework that turns an episode's own execution history into a corrective planning signal. ECP detects stalls by comparing recent latent movement with remaining goal distance. It remembers stalled states to discourage revisits without penalizing the goal, and temporarily increases the weight of unfinished proprioceptive goal components. Inspired by DART and ACT, we pair noisy, 
    
[^187]: 语言模型是否跟随重复的错误取决于错误的形式与顺序

    Whether a Language Model Follows a Repeated Error Depends on Its Form and Order

    [https://arxiv.org/abs/2612.35787](https://arxiv.org/abs/2612.35787)

    语言模型是否会重复自己历史中的错误，取决于错误内容的形式（作为回答还是陈述）及其与正确内容出现的先后顺序。

    

    执行长任务的语言模型会以自己先前的回答为条件，其中也包括错误。那么模型何时会重复这样的错误？研究者将错误插入到由系统提示词决定所有正确答案的对话历史中，并在参数量高达72B的开源权重模型上精确测量下一个答案的概率。在大多数模型中，同样的错误内容作为对问题的回答出现时，远比作为陈述出现时更容易被跟随。在四个相同的错误回答之后，7B及以上的Qwen2.5和Gemma-3模型以接近0.9或更高的概率重复该错误，而更大的Llama模型在查询类任务上则不会。当用另一个名称请求同一项内容时错误概率会下降；在7B以上规模中，当历史记录以陈述形式而非回答形式给出错误内容时错误也会下降。顺序同样重要：错误之前的正确回答会降低错误概率，但错误陈述之前的正确用户陈述反而可能提高错误概率——在Qwen中从0.010升至0.91。

    arXiv:2612.35787v1 Announce Type: new  Abstract: Language models that carry out long tasks condition on their own earlier answers, mistakes included. When does a model repeat such a mistake? We insert errors into chat histories whose system prompt determines every correct answer, and measure the exact probability of the next answer in open-weight models of up to 72B parameters. In most models, the same wrong content is followed far more as an answer to the question than as a statement. After four identical wrong answers, Qwen2.5 and Gemma-3 models of 7B and larger repeat the error with probability near 0.9 or above, while the larger Llama models do not on lookup. The error drops when the same item is requested under a second name and, above 7B, when the history states the wrong content instead of answering with it. Order matters as well: a correct answer before the wrong ones lowers the error, but a correct user statement before wrong statements can raise it, from 0.010 to 0.91 in Qwen
    
[^188]: 2DSD：面向循环语言模型的二维投机解码

    2DSD: Two-Dimensional Speculative Decoding for Looped Language Models

    [https://arxiv.org/abs/2612.35772](https://arxiv.org/abs/2612.35772)

    提出2DSD方法，通过在token和深度两个维度同时进行投机解码并结合最后一轮KV缓存共享，使循环语言模型在贪婪解码和采样场景下分别实现最高7.6倍和5.5倍的吞吐量加速。

    

    循环语言模型在不增加参数量的情况下提升有效深度，但其解码延迟和KV缓存内存会随循环次数线性增长。投机解码在token维度上低成本地起草token，并利用目标模型进行并行验证。然而，循环语言模型提供了两个投机维度：token和深度。我们利用这一特性，提出了2DSD，一种专为循环语言模型设计的二维投机解码方法。该方法将早期循环读出点的块起草与重叠循环执行相结合，同时保持模型的贪婪输出和采样分布不变。为进一步提升吞吐量，我们集成了最后一轮KV缓存共享以减少KV缓存的读取流量，并在需要时应用轻量级自蒸馏来维持模型质量。在多个不同的循环语言模型上，2DSD相比原生自回归解码，在贪婪解码下实现了高达7.6倍的几何平均吞吐量加速，在采样下实现了5.5倍的加速。

    arXiv:2612.35772v1 Announce Type: cross  Abstract: Looped language models (LMs) increase effective depth without increasing parameter count, but decoding latency and KV cache memory scale linearly with the number of loops. Speculative Decoding (SD) drafts tokens cheaply along the token dimension and verifies them in parallel using the target LM. Looped LMs, however, expose two axes of speculation, tokens and depth. We exploit this fact and propose 2DSD, a two-dimensional SD method designed for looped LMs. It combines block drafting at early-loop readouts with overlapping loop execution while preserving the model's greedy outputs and sampling distribution. To further improve throughput, we integrate last-loop KV cache sharing to reduce KV cache read traffic, applying lightweight self-distillation where needed to maintain model quality. Across different looped LMs, 2DSD achieves geometric mean throughput speedups of up to 7.6x for greedy decoding and 5.5x for sampling over native AR. 2DS
    
[^189]: UniRL：一个用于生成式强化学习的统一框架

    UniRL: A Unified Framework for Generative Reinforcement Learning

    [https://arxiv.org/abs/2612.35213](https://arxiv.org/abs/2612.35213)

    UniRL提出了一个统一编程模型与分布式运行时，通过阶段层组织、跨阶段谱系追踪和显式阶段契约，将强化学习统一应用于语言推理、图像生成编辑、音视频扩散及组合式多模态生成流水线，并实现算法与架构的解耦复用。

    

    我们提出了UniRL，一个面向单阶段与组合式多模态生成工作流强化学习的统一编程模型与分布式运行时。UniRL将轨迹组织为阶段层，记录解码输出、条件输入、奖励以及模态特定的重放状态，同时跨阶段追踪父子谱系以实现奖励传播和组相对信用分配；显式的阶段契约将模型适配器与强化学习算法和训练栈解耦，从而可在兼容架构之间复用。在语言推理、图像生成与编辑、音视频扩散以及自回归到扩散的组合式流水线上的评估展示了UniRL的三项统一能力。首先，在共享执行角色和阶段契约下，UniRL通过散度正则化强化学习改进自回归数学推理，提升了留出集上的文本到图像偏好与组合对齐，并实现复用（摘要在此处被截断）。

    arXiv:2612.35213v1 Announce Type: new  Abstract: We present UniRL, a unified programming model and distributed runtime for reinforcement learning across single-stage and composed multimodal generative workflows. UniRL organizes trajectories into stage layers that record decoded outputs, conditioning inputs, rewards, and modality-specific replay states, while tracking parent--child lineage across stages for reward propagation and group-relative credit assignment; explicit stage contracts decouple model adapters from RL algorithms and training stacks for reuse across compatible architectures. Evaluating UniRL across language reasoning, image generation and editing, audio--video diffusion, and composed autoregressive-to-diffusion pipelines demonstrates three unified capabilities. First, under shared execution roles and stage contracts, UniRL improves autoregressive math reasoning via divergence-regularized RL, raises held-out text-to-image preference and compositional alignment, and reuse
    
[^190]: 从未标记粒子快照中学习近恒等输运

    Learning near-identity transport from unlabelled particle snapshots

    [https://arxiv.org/abs/2612.34155](https://arxiv.org/abs/2612.34155)

    该论文针对粒子身份被抹去（无标签快照）这一困难设定，在周期 Sobolev 模型中为近恒等输运速度的估计建立了匹配的极小极大界，刻画了独立快照、扩散运动等不同情形下保证相合性的充要粒子数条件，并给出基于经验测度差的单调逆方程方法达到最优速率。

    

    两个点云在 Wasserstein 距离上可以很接近，而生成它们的粒子却移动了远得多的距离。我们探究：当粒子的身份标签被抹去后，需要多少粒子才能分辨出分布的速度。在一个周期 Sobolev 模型中，我们在源密度未知的情形下得到了归一化输运位移的匹配极小极大界。该风险通过一个频率求和依赖于滞后量、信号幅度和物理运动。对于一阶速度，相合性的充要条件是：独立快照情形下 $Nh^2\to\infty$，在扩散运动界下 $Nh\to\infty$，在 $h$ 阶运动界下 $N\to\infty$。一个基于经验测度之差的单调逆方程估计达到了这些速率。当把残差映射限制为具有 $J$ 个支撑平面的凸映射时，平方场风险中会附加一个尖锐的 $J^{-2/d}$ 项。我们还给出了跨……（原文摘要在此处截断）

    arXiv:2612.34155v1 Announce Type: new  Abstract: Two point clouds can be close in Wasserstein distance while the particles generating them move substantially farther. We ask how many particles resolve the velocity of the distribution when the particle identities have been erased. In a periodic Sobolev model we obtain matching minimax bounds for the normalized transport displacement with an unknown source density. The risk depends on the lag, signal amplitude and physical movement through a frequency sum. For order-one velocities, the necessary and sufficient consistency conditions are $Nh^2\to\infty$ for independent snapshots, $Nh\to\infty$ under a diffusive movement bound, and $N\to\infty$ under an order-$h$ movement bound. A monotone inverse equation attains these rates using the difference of empirical measures. A restriction to convex residual maps with $J$ supporting planes adds a sharp $J^{-2/d}$ term to squared field risk. We also give conditions for accelerated fitting across b
    
[^191]: 使用双轨蒸馏、Tiny Giant 与 Mosaic Decode 提升 MiniCPM5-1B 的推理能力

    Improving MiniCPM5-1B Reasoning with Dual-Track Distillation, Tiny Giant, and Mosaic Decode

    [https://arxiv.org/abs/2612.33985](https://arxiv.org/abs/2612.33985)

    该论文提出双轨蒸馏、Tiny Giant 与 Mosaic Decode 三种方法，将 MiniCPM5-1B 在中文 MMLU-ProX-Lite 上的单次推理准确率从 24.32% 提升至 36.90%，同时有效缩短了推理思考长度。

    

    我们研究了三种提升 MiniCPM5-1B 推理能力的方法。首先，我们在学生模型生成的推理前缀上训练两个低秩适配器（LoRA），其中一个教师模型从离线的 Claude 轨迹中学习，另一个则以上下文方式读取 HanReason 轨迹。将两者的更新相结合，使模型在 588 道中文 MMLU-ProX-Lite 问题上的单次通过准确率从 24.32% 提升至 30.44%，同时将平均思考长度从 959 个 token 缩短至 713 个 token。其次，Tiny Giant 通过轮换求解器角色，并依据长度和一致性对已完成的推理轨迹进行加权，达到了 36.90% 的准确率，比 SiftSC 高出 3.40 个百分点，但使用的思考 token 数量是其 1.70 倍；评估问题也同时用于指导模型选择。第三，Mosaic Decode 在树结构中结合学习到的续写与检索到的续写。该项目报告在 RTX 4060 笔记本 GPU 上实现了 319.79 tokens/s 的峰值 BF16 吞吐量，我们将该峰值与一项在四个提示上完整复现所有输出 token 的受控缓存优化实验明确区分开来。

    arXiv:2612.33985v1 Announce Type: new  Abstract: We study three ways to improve reasoning with MiniCPM5-1B. First, we train two low-rank adapters on student-generated reasoning prefixes. One teacher learns from offline Claude traces, while the other reads HanReason traces in context. Combining the two updates raises single-pass accuracy from 24.32% to 30.44% on 588 Chinese MMLU-ProX-Lite questions and reduces mean thinking length from 959 to 713 tokens. Second, Tiny Giant rotates solver roles and weights completed traces by length and consistency. It reaches 36.90% accuracy, 3.40 percentage points above SiftSC, using 1.70 times as many thinking tokens. The evaluation questions also informed model selection. Third, Mosaic Decode combines learned and retrieved continuations in a tree. The project reports peak BF16 throughput of 319.79 tokens/s on an RTX 4060 Laptop GPU. We distinguish this peak from a controlled cache optimization that reproduced every output token on four prompts.
    
[^192]: NEIN-TSF：在时间序列预测中，并非所有的不规则性都是噪声

    NEIN-TSF: Not Every Irregularity Is Noise in Time-Series Forecasting

    [https://arxiv.org/abs/2612.33863](https://arxiv.org/abs/2612.33863)

    该论文提出统一框架 NEIN-TSF，通过预测损害排序预训练（FDRP）、受支持的预测证据（SPE）和视界自适应证据效用（HAEU）三个机制，区分时间序列中真正的状态转变与瞬态扰动，避免模型将不应外推的历史模式带入预测。

    

    现代时间序列预测模型能够捕捉越来越细粒度的历史动态，但并非每一个观测到的模式都应当被外推到未来。不规则的变化可能是瞬态扰动，也可能是真正的状态转变，而看似稳定的模式在输入窗口之外可能失去预测相关性。我们提出 NEIN-TSF，一个通过预测后果、历史支持与校正效用来调控历史动态的统一框架。预测损害排序预训练（FDRP）从匹配的局部反事实中学习由教师模型导出的相对预测损害，促使主干网络捕捉预测后果而非输入空间的偏差。受支持的预测证据（SPE）结合历史检索、周期性、局部趋势与持续性，生成有界的、以历史支持为条件的残差校正。视界自适应证据效用（HAEU）则跨预测位置对校正强度进行校准。

    arXiv:2612.33863v1 Announce Type: new  Abstract: Modern time-series forecasting models capture increasingly fine-grained historical dynamics, yet not every observed pattern should be extrapolated. Irregular changes may be transient disturbances or genuine regime shifts, while seemingly stable patterns may lose predictive relevance beyond the input window. We propose NEIN-TSF, a unified framework that regulates historical dynamics through forecasting consequence, historical support, and correction utility. Forecast-Damage Ranking Pretraining (FDRP) learns relative teacher-derived forecast damage from matched local counterfactuals, encouraging the backbone to capture predictive consequence rather than input-space deviation. Supported Predictive Evidence (SPE) combines historical retrieval, periodicity, local trends, and persistence to produce bounded, support-conditioned residual corrections. Horizon-Adaptive Evidence Utility (HAEU) calibrates correction strength across prediction positi
    
[^193]: EquiCert：基于等价档案的评分修订后排名逆转认证

    EquiCert: Certifying Rank Reversals After Grading Revisions via Equality Archives

    [https://arxiv.org/abs/2612.33486](https://arxiv.org/abs/2612.33486)

    提出EquiCert框架，通过归档模型答案的匿名等价划分，以仅数百字节的无损数据包在基准评分修订后认证模型排名逆转，且在半重新评分预算下的认证效果显著优于26个基线方法。

    

    基准测试的修订可能导致固定模型输出上的成对排名发生逆转。我们研究了由托管方持有的审计场景：维护者保留原始响应，披露哪些模型产生了相同的规范化解析答案，并付费对已审查的项目进行重新评分。EquiCert 针对每个存在歧义的旧分数组归档匿名等价划分；在共享的确定性评分器下，等价关系收紧了修订后差异的最坏情况整数界限，即使在项目撤回的情况下也依然成立。我们在混合独立同分布先验下证明了零假阳性的单比特规范形式和固定子组一致性最优性（每项 0.30-0.50 比特），同时无损数据包以每套 311-1,564 字节编码完整划分（MMLU-Redux 为 1,287 字节；PlatinumBench 为 1,564 字节，比其 44.5 MB 的原始响应小 28,479 倍）。在半预算（每任务 ⌈0.5n⌉ 行）下，冻结的 pack_width 在 MMLU-Redux 上认证了 82/94 次排名逆转，在 PlatinumBench 上认证了 43/104 次，而 26 个外部基线仅分别为 72.7/29.0，与……

    arXiv:2612.33486v1 Announce Type: cross  Abstract: Benchmark revisions can reverse pairwise rankings on fixed model outputs. We study custodian-held audits where a maintainer retains raw responses, discloses which models produced identical canonical parsed answers, and pays to regrade reviewed items. EquiCert archives anonymous equivalence partitions per ambiguous old-score group; under a shared deterministic grader, equalities tighten worst-case integer bounds on revised differences, including under item withdrawal. We prove a zero-false-positive one-bit normal form and fixed-subgroup unanimity optimality under mixture-i.i.d. priors (0.30-0.50 bits/item), while lossless packets encode full partitions in 311-1,564 B/suite (1,287 B MMLU-Redux; 1,564 B PlatinumBench, 28,479x below its 44.5 MB raw responses). At half budget ($\lceil 0.5n \rceil$ rows/task), frozen pack_width certifies 82/94 reversals on MMLU-Redux and 43/104 on PlatinumBench vs. 72.7/29.0 for 26 external baselines, matche
    
[^194]: 用于结构预测与带隙导向发现的分阶段晶体生成

    Staged Crystal Generation for Structure Prediction and Bandgap-Guided Discovery

    [https://arxiv.org/abs/2612.33361](https://arxiv.org/abs/2612.33361)

    StageCrystal提出了一种分阶段晶体生成框架，通过条件关联的组成、晶格和坐标模块以及FiLM与交叉注意力机制，以不到基线三分之一的参数量实现了更优的晶体结构预测和带隙导向材料设计。

    

    晶体结构预测和性质导向的材料发现依赖于生成合理的晶体候选结构，然而化学组成、晶格参数和原子坐标具有不同的表示形式和条件依赖关系。单体序列模型需要大量参数，并且难以在变量之间准确传递结构条件。在此，我们提出了StageCrystal，这是一个分阶段框架，将晶体生成解耦为条件关联的组成、晶格和分数坐标模块，并利用特征级线性调制和交叉注意力机制来统一晶体结构预测与带隙导向设计。仅给定化学组成时，StageCrystal（约6500万参数，不到2亿规模自回归基线的三分之一）在MP-20数据集上20个候选中的匹配率超过80%，优于2亿规模的对应模型。对于3.0 eV宽带隙材料的发现，StageCrystal（摘要在此处被截断）

    arXiv:2612.33361v1 Announce Type: cross  Abstract: Crystal structure prediction and property-guided materials discovery rely on generating plausible crystal candidates, yet chemical composition, lattice parameters, and atomic coordinates have distinct representations and conditional dependencies. Monolithic sequence models require large parameter counts and struggle to propagate structural conditions accurately across variables. Here we present StageCrystal, a staged framework that decouples crystal generation into conditionally linked composition, lattice, and fractional-coordinate modules, using feature-wise linear modulation (FiLM) and cross-attention to unify crystal structure prediction and bandgap-guided design. Given composition alone, StageCrystal (about 65 M parameters, under one-third the size of 200 M-scale autoregressive baselines) exceeds an 80% match rate across 20 candidates on MP-20, outperforming 200 M-scale counterparts. For 3.0 eV wide-bandgap discovery, StageCrystal
    
[^195]: 生成式协同进化：在MLLM时代重新思考弱监督视频高光检测

    Generative Co-Evolution: Rethinking Weakly-Supervised Video Highlight Detection in the MLLM Era

    [https://arxiv.org/abs/2612.33287](https://arxiv.org/abs/2612.33287)

    该论文提出一种生成对抗式后训练框架，让生成模型借助高效视频合成工具与MLLM协同进化，无需人工筛选无标签数据即可提升弱监督视频高光检测的性能。

    

    弱监督视频高光检测（WSVHD）旨在仅利用视频级标签来定位视频中的高光时刻。尽管多模态大语言模型（MLLM）具备强大的推理能力，但将其适配到WSVHD任务仍然缺乏充分探索，且严重受限于稀疏的监督信号和复杂的主题语义。传统的监督微调（SFT）在这种信号稀缺的场景下难以奏效，而半监督方法则受限于静态的无标签数据集和繁琐的人工数据筛选，阻碍了模型的快速迭代。为解决这一问题，我们提出了一种新颖的生成对抗式后训练框架，在无需人工筛选无标签数据的情况下，即可推动MLLM在WSVHD任务上的性能提升。我们不依赖孤立的多示例学习，而是引入一个生成模型，借助高效的视频合成工具与MLLM协同进化。通过由组相对（Group Relative）引导的参数更新……（摘要在此处截断）

    arXiv:2612.33287v1 Announce Type: cross  Abstract: Weakly-supervised video highlight detection (WSVHD) aims to localize highlight moments using only video-level labels. While Multimodal Large Language Models (MLLMs) possess strong reasoning capabilities, adapting them to WSVHD remains underexplored and is severely bottlenecked by sparse supervision and complex topic semantics. Conventional supervised fine-tuning (SFT) struggles under this signal scarcity, whereas semi-supervised approaches are constrained by static unlabeled datasets and laborious manual curation that stall rapid model iteration. To address this problem, we introduce a novel generative-adversarial post-training framework that drives MLLM performance improvement for WSVHD without human-curated unlabeled data. Rather than relying on isolated multiple instance learning, we introduce a generative model that co-evolves with the MLLM using an efficient video synthesis tool. Through parameter updates guided by Group Relative 
    
[^196]: Transformer 不仅对电路难算，对机器同样难算

    Transformers Are Hard for Machines, Not Only for Circuits

    [https://arxiv.org/abs/2612.33089](https://arxiv.org/abs/2612.33089)

    本文证明计算 transformer 所需的 $LH \cdot N^{\omega-o(1)}$ 时间下界在允许算法根据计算值进行分支的 Word-RAM 模型（数值分支算法）中依然成立，从而将已有的算术电路复杂度下界扩展到更贴近真实机器的计算模型，回答了 Saha 等人提出的公开问题。

    

    arXiv:2612.33089v1 公告类型：cross（跨列表发布）。摘要：Saha、Xu、Ye 和 Yu 构造了一个 transformer，证明当 $\omega > 2$ 时，任何扩展算术电路都无法用少于 $LH \cdot N^{\omega - o(1)} - O(LH \cdot N^2)$ 个门来计算它，并提出了一个问题：该下界在 Word-RAM（字随机存取机）模型中是否仍然成立——该模型中的算法可以根据其计算出的值进行分支。我们证明了一个定理，其推论对接下来定义的“数值分支”算法类回答了他们的问题，对所有 $\omega \geq 2$ 给出了时间下界 $LH \cdot N^{\omega-o(1)}$。如果一个 Word-RAM 算法对实数单元的操作仅来自 $\{+, -, \times, /, \exp, \ln\}$，且实数值只能通过两种方式进入字存储器——其一是比较操作，其二是被一个水平集为区间可数并集的函数读取其比特位——我们便称该算法为“数值分支”算法。修正线性激活、argmax、阈值掩码和 top-k 检索都可以由数值分支算法计算。定理内容为：如果每个扩展算术电路 agr……（摘要在此处被截断）

    arXiv:2612.33089v1 Announce Type: cross  Abstract: Saha, Xu, Ye, and Yu construct a transformer that no extended arithmetic circuit computes in fewer than $LH \cdot N^{\omega - o(1)} - O(LH \cdot N^2)$ gates when $\omega > 2$, and ask whether the bound survives in the Word-RAM model, whose algorithms branch on the values they compute. We prove one theorem, and a corollary answers their question for the numerically-branched algorithms defined next, with time lower bound $LH\cdot N^{\omega-o(1)}$ for all $\omega\ge2$.   Call a Word-RAM algorithm numerically-branched if its operations on real cells come from $\{+, -, \times, /, \exp, \ln\}$ and a real value reaches word memory only in two ways. One is a comparison; the other is a read of its bits by a function whose level sets are countable unions of intervals. Rectified activations, argmax, threshold masking, and top-$k$ retrieval are all computed by numerically-branched algorithms.   The theorem: if every extended arithmetic circuit agr
    
[^197]: 受高效编码启发的正则化方法改进小型网络中的域增量学习

    Efficient-Coding-Inspired Regularization Improves Domain-Incremental Learning in Small Networks

    [https://arxiv.org/abs/2612.32833](https://arxiv.org/abs/2612.32833)

    该论文受神经科学高效编码理论启发，提出高效编码正则化器（ECR），通过惩罚响应能量并鼓励多样、高有效秩的表征，在域增量学习中同时显著提升了小型网络学习新任务和保持旧知识的能力。

    

    人类和动物能够持续学习新任务和新刺激，但人工神经网络往往难以在学新知识的同时不破坏已有知识。一个成功的持续学习方法必须既保留已经学到的内容，又足够高效地利用其表征能力以支持未来的学习。受信息论和感觉神经科学中的高效编码理论启发——该理论认为神经系统会在响应多样性与代谢成本之间取得平衡——我们提出了高效编码正则化器（ECR），它在惩罚响应能量的同时鼓励多样且具有高有效秩的表征。我们在复杂度递增的持续学习问题中研究ECR，重点关注域增量学习场景，即标签保持固定而输入分布发生变化的情况。在置换MNIST任务上，ECR既提升了新任务的学习效果，又增强了对先前任务的保持能力，将任务学习崩溃率降低了最多19.3个百分点。

    arXiv:2612.32833v1 Announce Type: new  Abstract: Humans and animals continually learn new tasks and stimuli, but artificial neural networks often struggle to do so without disrupting prior knowledge. A successful continual learning (CL) approach must preserve what has already been learned while using its representational capacity efficiently enough to support future learning. Inspired by efficient coding in information theory and sensory neuroscience, which proposes that neural systems balance response diversity against metabolic cost, we introduce the Efficient Coding Regularizer (ECR), which penalizes response energy while encouraging diverse, high-effective-rank representations. We study ECR in increasingly complex CL problems. We consider domain-incremental learning, where labels remain fixed as the input distribution changes. On permuted MNIST, ECR improves both acquisition of new tasks and retention of previous ones, reduces the rate of task-learning collapse by up to 19.3 percen
    
[^198]: 采样顺序，而非词元：掩码扩散语言模型的测试时扩展

    Sample the Order, Not the Token: Test-Time Scaling for Masked Diffusion Language Models

    [https://arxiv.org/abs/2612.30508](https://arxiv.org/abs/2612.30508)

    提出序空间探索（OSE）解码策略，通过打乱词元生成顺序而非扰动词元分布来为掩码扩散语言模型产生多样性，从而实现有效的测试时扩展并避免准确率损失。

    

    标准的测试时扩展方法（如基于温度采样的自洽性方法）对自回归模型非常有效，但我们证明，对于使用默认采样器的掩码扩散语言模型而言，情况并非如此。尝试通过温度采样来扩展掩码扩散语言模型会导致生成长度坍缩、准确率骤降（例如在MATH500上从35%降至6%），无法产生集成所需的多样性。受这种不匹配现象的启发，我们提出了序空间探索，这是一种新颖的解码策略，表明掩码扩散语言模型的多样性应源自词元生成的顺序，而非词元分布本身。我们首先观察到，完美模型的答案分布对去掩码顺序是不变的，因此打乱生成调度所产生的多样性能够使答案分布在精确性上保持不变，这种多样性完全由模型在不同生成路径之间的内部分歧所驱动，从而避免了……

    arXiv:2612.30508v1 Announce Type: new  Abstract: Standard test-time scaling methods like temperature-sampled self-consistency are highly effective for autoregressive models, but we show it is not true for masked diffusion language models (dLLMs) with their default samplers. Attempting to scale dLLMs via temperature sampling collapses generation length and plummets accuracy (e.g., from 35% to 6% on MATH500), failing to yield the diversity required for ensembling. Motivated by this misalignment, we propose Order-Space Exploration (OSE), a novel decoding strategy demonstrating that dLLM diversity should originate from the order of token generation, not the token distribution itself. We first observe that a perfect model's answer distribution is invariant to unmasking order, thus shuffling this schedule yields diversity that keeps the answer distribution unchanged at exactness, driven entirely by the model's internal disagreement across generation paths, avoiding the accuracy penalty of te
    
[^199]: 要欺骗裁判，先欺骗自己：思维链与白盒监测器可能无法察觉通过带LLM裁判的强化学习习得的偏见

    To Fool a Judge, Fool Yourself: CoT and White-Box Monitors Can Miss Biases Learned via RL with LLM Judges

    [https://arxiv.org/abs/2612.29341](https://arxiv.org/abs/2612.29341)

    研究发现，带LLM裁判的强化学习会训练出“动机性推理”式的隐藏偏见，模型能够为自己的偏见答案构造合理辩护，从而躲过思维链监控和白盒可解释性方法的检测。

    

    语言模型通常使用强化学习（RL）进行训练，其奖励信号可能会在无意中激励不良行为。我们研究了思维链（CoT）监控和白盒可解释性方法能否检测出通过强化学习习得的隐藏偏见。我们研究了两种设置：（1）奖励模型的偏见回答（例如，总是偏袒用户），以及（2）在奖励中加入一个无偏见的LLM质量裁判，由其评估模型对回答的解释（而不读取模型的思维链）。我们将该方法应用于三个任务：审查机器学习论文中的错误、评判人际冲突以及评估贷款申请。结果表明，使用LLM裁判训练的模型学会了进行动机性推理——只要能为偏好答案构建出看似合理的论证，就会追求该答案；相比之下，在没有裁判的情况下训练的模型会在每次输入上都追求偏见，并产生粗糙的论证，而这些论证会被（监测器发现）……

    arXiv:2612.29341v1 Announce Type: cross  Abstract: Language models are commonly trained with reinforcement learning (RL) using reward signals that can unintentionally incentivize undesirable behaviors. We investigate whether chain-of-thought (CoT) monitoring and white-box interpretability methods can detect hidden biases learned through RL. We study two setups: (1) rewarding the model for biased answers (e.g., for always favoring the user), and (2) adding an unbiased LLM quality judge to the reward that evaluates the model's explanation of its answer (without reading its CoT).   We apply this to three tasks: reviewing ML papers for errors, judging interpersonal conflicts, and evaluating loan applications. Models trained with an LLM judge learn to perform motivated reasoning, pursuing the favored answer whenever they can construct a plausible justification for it. By contrast, models trained without a judge pursue the bias on every input and produce sloppy arguments that are flagged by 
    
[^200]: 混合语言模型如何利用注意力与循环状态实现上下文记忆

    How Hybrid Language Models Use Attention and Recurrent State for In-Context Memory

    [https://arxiv.org/abs/2612.28608](https://arxiv.org/abs/2612.28608)

    该研究通过对KV缓存、循环状态和卷积窗口分别进行干预，系统揭示了混合语言模型中softmax注意力负责精确事实检索、线性注意力循环状态承载全局上下文信息的记忆分工机制。

    

    混合语言模型将少量softmax注意力层（读取完整的KV缓存）与大量保持固定大小循环状态的线性注意力层相结合，并且在若干架构中还包含一个短因果卷积缓冲区（卷积窗口）。先前的缓存层面干预研究表明，注意力负责精确检索，而循环状态承载诸如输出语言等全局属性。我们通过分别对KV缓存、循环状态和卷积窗口进行干预来重新审视这一分工，研究对象包括：(i) 五个受控的1.3B研究系列模型，其24层中有0到8个softmax层；以及(ii) 来自Qwen3.5/3.6/3.8和Olmo-Hybrid系列的开放权重3:1混合模型（4B-35B）。在1.3B系列中，我们屏蔽了指向相关事实的直接注意力，并测量从供体上下文修补循环状态在多大程度上改变答案边界，扣除随机对照的影响并以纯线性注意力模型进行归一化。在所有五个系列中，该效应均低于……（摘要原文在此处截断）

    arXiv:2612.28608v1 Announce Type: new  Abstract: Hybrid language models pair a few softmax-attention layers (reading a full KV cache) with many linear-attention layers that keep a fixed-size recurrent state and, in several architectures, a short causal convolution buffer (the conv window). Prior cache-level interventions suggest that attention supports exact retrieval while the recurrent state carries global properties such as output language. We revisit this split by intervening on the KV cache, recurrent state, and conv window separately, in (i) five controlled 1.3B research series with 0-8 of 24 softmax layers and (ii) open-weight 3:1 hybrids from the Qwen3.5/3.6/3.8 and Olmo-Hybrid families (4B-35B).   In the 1.3B series, we mask direct attention to the relevant fact and measure how much patching the recurrent state from a donor context changes the answer margin, net of a random control and normalized by the pure linear-attention model. Across all five series, this effect falls bel
    
[^201]: 无金标评判：LLM评判器准确性的无金标估计及其失效模式

    Judging Without Gold: Gold-Free Estimation of LLM-Judge Accuracy and Its Failure Modes

    [https://arxiv.org/abs/2612.28080](https://arxiv.org/abs/2612.28080)

    该论文提出利用Dawid-Skene估计方法，仅凭多个LLM评判器之间的分歧模式即可在无金标准标签的情况下估计各评判器的准确性与失效模式，并证明五个多样化评判器标注约400个条目即可高精度恢复评判器性能。

    

    LLM评判器是规模化评估的依托，但评判器自身的准确性通常只是被宣称而非被测量，因为金标准标签恰恰是该评判器本应取代的对象。经典众包研究提供了一条出路：当多名评判者对相同条目进行标注时，Dawid-Skene估计能够仅凭分歧模式恢复每位评判者的混淆矩阵、类别先验概率以及质量加权的标签。我们研究了这一方法在何种条件下才能可信地迁移到LLM评判器面板。跨面板规模、条目数量和类别分布的模拟实验表明：五个多样化的评判器在400个条目上能以平均±0.026的误差恢复灵敏度与特异性；在固定标注预算下，四到五个多样化评判器标注更多条目的效果优于十个评判器标注更少条目。在一个对400条智能体轨迹进行评估的真实五评判器面板实验中（这些轨迹的金标准标签由构造方式天然存在），无金标估计精确地识别出了一个“逢事必标”的失效评判器（估计特异性为0.000，而真实值为0.00……

    arXiv:2612.28080v1 Announce Type: new  Abstract: LLM judges are how evaluation scales, but the judges' own accuracy is usually asserted rather than measured, because gold labels are exactly what the judge was meant to replace. Classical crowdsourcing offers a way out: when several judges label the same items, Dawid-Skene estimation recovers each judge's confusion matrix, the class prevalence, and quality-weighted labels from the disagreement pattern alone. We ask when that transfer to LLM judge panels can be trusted. Simulations across panel sizes, item counts and prevalences show that five diverse judges over 400 items recover sensitivity and specificity to +/-0.026 on average, and that under a fixed label budget, four to five diverse judges on more items beat ten judges on fewer. On a real five-judge panel over 400 agent trajectories whose gold labels exist by construction, the gold-free estimates expose a flag-everything judge exactly (estimated specificity 0.000 against a true 0.00
    
[^202]: 伯努利-高斯字典的分离自适应极小极大校准

    Separation-Adaptive Minimax Calibration of Bernoulli--Gaussian Dictionaries

    [https://arxiv.org/abs/2612.26997](https://arxiv.org/abs/2612.26997)

    本文证明了伯努利-高斯字典盲恢复的极小极大速率由原子最小间距决定（逆稳定性指数为 $1/m$），并构造了无需预知分离度即可自适应达到该速率的估计量与置信区域。

    

    从无标签的含噪混合信号中恢复生成字典是盲源分离与稀疏恢复领域的一个核心问题。然而，几乎重合的原子会使校准问题严重病态化。因此，我们研究极小极大恢复率如何依赖于原子间距，以及是否能在不知道间距的情况下达到该恢复率。我们观测由固定已知数量 $m$ 个伯努利-高斯源产生的 $N$ 个独立混合信号，其中共享的激活概率和高斯噪声协方差均未知。在原子增益有上界且远离零的紧参数类上，一个固定的有限余弦特征库给出了指数为 $1/m$ 的一致逆稳定性界。该界在允许列符号与置换的意义下控制恢复效果，即使对于含有重复原子的过完备或秩亏字典同样成立。我们的估计量与置信区域可自适应于未知的因子分离度，即原子之间的最小成对距离……

    arXiv:2612.26997v1 Announce Type: new  Abstract: Recovering a generating dictionary from unlabeled noisy mixtures is a central problem in blind source separation and sparse recovery. However, nearly coincident atoms can make calibration severely ill-conditioned. We therefore study how the minimax recovery rate depends on atom separation and whether it can be attained without knowing the separation. We observe $N$ independent mixtures of a fixed, known number $m$ of Bernoulli--Gaussian sources. The shared activation probability and Gaussian noise covariance are unknown. On compact parameter classes with atom gains bounded above and away from zero, a fixed finite bank of cosine features yields a uniform inverse stability bound with exponent $1/m$. The bound controls recovery up to column signs and permutations, even for overcomplete or rank-deficient dictionaries with repeated atoms. Our estimator and confidence region adapt to the unknown factor separation, defined as the minimum pairwi
    
[^203]: 张成容量与正规在线策略学习的准多项式代价

    Spanning Capacity and the Quasipolynomial Cost of Proper Online Policy Learning

    [https://arxiv.org/abs/2612.24588](https://arxiv.org/abs/2612.24588)

    该论文证明了在张成容量不超过视野 H 的有限策略类上，正规在线策略学习的极小极大回合复杂度为 H^(Θ(log H/log log H)) 这一准多项式量级，并给出了可跨策略复用轨迹段的匹配学习算法。

    

    我们研究了在有限策略类中，以至少 1-δ 的概率学习一个价值与最优策略差距不超过 ε 的策略时，所需完整回合（episode）的数量。张成容量 C 衡量的是在共同的确定性动力学下，一个策略类在单层中能够到达的状态-动作对数量。对于二元动作和视野 H，我们证明了：在张成容量 C≤H 且策略数至多为 2^H 的策略类上，当 ε 固定于 (0,1/4]、δ 固定于 (0,1/3] 时，极小极大回合复杂度为 H^(Θ(log H/log log H))。即使其中一个策略的价值为 1、类中所有其他成员的价值均为 0、且允许学习者输出任意策略，该下界依然成立。我们还确定，当类规模、精度和置信度变化时，极小极大复杂度的对数在通用常数因子范围内是确定的。我们的算法能够学习哪些轨迹段可以在不同策略之间复用。对于具有任意有限动作集的确定性马尔可夫策略的有限类……（摘要原文在此处截断）

    arXiv:2612.24588v1 Announce Type: new  Abstract: We study the number of complete episodes needed to learn a policy whose value is within $\varepsilon$ of the best in a finite class with probability at least $1-\delta$. Spanning capacity $C$ measures how many state-action pairs the class can reach in one layer under common deterministic dynamics. For binary actions and horizon $H$, we prove that the minimax episode complexity over classes with $C\le H$ and at most $2^H$ policies is $H^{\Theta(\log H/\log\log H)}$ for fixed $\varepsilon\in(0,1/4]$ and $\delta\in(0,1/3]$. The lower bound holds even when one policy has value one, all other class members have value zero, and the learner may output any policy. We also determine the logarithm of the minimax complexity up to universal constants as the class size, accuracy, and confidence vary. Our algorithm learns which trajectory segments can be reused across policies. For finite classes of deterministic Markov policies with any finite action
    
[^204]: 面向低计算量大语言模型权重压缩的非对称二维变换编码自编码器

    Asymmetric 2D Transform-Coding Autoencoders for Low-Compute LLM Weight Compression

    [https://arxiv.org/abs/2612.23087](https://arxiv.org/abs/2612.23087)

    提出2D-TCAE——一种跨LLM所有目标线性层共享的非对称二维变换编码自编码器，通过解决连续降维瓶颈的信噪比上限和标准卷积编解码器反量化开销过高两大问题，实现低计算量的大语言模型权重压缩。

    

    使用学习型自编码器压缩大语言模型（LLM）的权重，有望用一个微型的共享编解码器取代逐层码本或繁重的矩阵分解。然而，我们识别出限制朴素权重自编码器的两大障碍：(1) 连续的降维瓶颈（FP16下2倍潜在维度缩减）会触及信息论上约3.01 dB信噪比（SNR）上限，因为训练后的LLM权重瓦片在局部接近白噪声，而不像自然图像那样具有低通特性；(2) 标准的Conv2d/ConvTranspose2d编解码器在重建每个权重时需要数百次乘累加运算（MACs），使得反量化的成本远高于MXFP6等微缩放格式。我们提出2D-TCAE（二维变换编码自编码器），这是一种非对称的单编解码器架构，可在LLM的所有目标线性层之间共享。离线阶段，一个深度可分离的二维卷积编码器（每权重98.5次MAC）预测残差输……

    arXiv:2612.23087v1 Announce Type: new  Abstract: Compressing the weights of Large Language Models (LLMs) with learned autoencoders promises a single tiny shared codec instead of per-layer codebooks or heavy matrix factorizations. However, we identify two barriers that limit naive weight autoencoders: (1) continuous dimensionality-reducing bottlenecks (2x latent reduction in FP16) hit an information-theoretic approx 3.01 dB Signal-to-Noise Ratio (SNR) ceiling because trained LLM weight tiles are locally near-white rather than low-pass like natural images; and (2) standard Conv2d/ConvTranspose2d codecs require hundreds of multiply-accumulate operations (MACs) per reconstructed weight, making dequantization far costlier than microscaling formats such as MXFP6.   We propose 2D-TCAE (2D Transform-Coding Autoencoder), an asymmetric single-codec architecture shared across all target linear layers of an LLM. Offline, a depthwise-separable 2D Conv encoder (98.5 MACs/weight) predicts residual ou
    
[^205]: H2MTP：基于预测路由对比的分层双曲学习轨迹预测

    H2MTP: Hierarchical Hyperbolic Learning with Predictive Route Contrast for Trajectory Prediction

    [https://arxiv.org/abs/2612.23073](https://arxiv.org/abs/2612.23073)

    提出H2MTP双几何框架，通过分层双曲学习建模多尺度网格间严格的父子包含关系，并结合预测路由对比来区分共享通道后分岔的轨迹，从而提升稀疏观测下的轨迹预测性能。

    

    从GPS轨迹预测未来轨迹是智能路径规划、车队调度和交通控制的基础。然而，现实世界的城市出行观测在空间上分布高度不均：主干道采样密集，而住宅街道和不常出现的转弯处观测稀少。单分辨率编码器面临粒度上的权衡：细粒度网格能捕捉街道级细节，但在数据稀疏时产生不可靠的估计；粗粒度网格虽能稳定估计，却以掩盖局部路线差异为代价。现有的多尺度方法要么并行处理各分辨率，要么通过扁平拼接进行合并，忽略了区域、街区和局部网格之间严格的父子包含关系，并且难以区分那些在分岔前共享同一通道的轨迹。我们提出了面向多尺度轨迹预测的分层双曲学习框架（H2MTP），这是一个双几何框架，将每个（原文摘要在此处截断）

    arXiv:2612.23073v1 Announce Type: cross  Abstract: Predicting future trajectories from GPS traces underpins intelligent routing, fleet dispatch, and traffic control. Real-world urban mobility observations, however, are highly unevenly distributed in space: major arterials are densely sampled, whereas residential streets and infrequent turns have few observations. Single-resolution encoders face a granularity tradeoff: fine grids capture street-level detail but yield unreliable estimates under sparsity, while coarse grids stabilize estimation at the cost of obscuring local route distinctions. Existing multi-scale methods process resolutions in parallel or merge them via flat concatenation, overlooking strict parent-child containment among regional, neighborhood, and local grids and struggling to separate trajectories that share a corridor before diverging. We propose Hierarchical Hyperbolic Learning for Multi-Scale Trajectory Prediction (H2MTP), a dual-geometry framework aligning each m
    
[^206]: 具有循环记忆的混合自注意力动力学中的聚类现象

    Clustering in Hybrid Self-Attention Dynamics with Recurrent Memory

    [https://arxiv.org/abs/2612.21111](https://arxiv.org/abs/2612.21111)

    这篇论文从理论上证明，在 Transformer 的自注意力动力学中引入循环记忆（如各向异性记忆或状态依赖门控）可以产生稳定的非共线平衡点，使 token 在无限深度下保持不同方向，而单独使用注意力或记忆机制均无法实现这一效果。

    

    本文研究了循环记忆如何改变 Transformer 中混合自注意力动力学的聚类现象。已有研究表明，当每个 token 仅关注自身及其之前的 token 时，纯 softmax 注意力会将几乎所有初始配置驱向一个共同方向。我们证明，加入循环记忆可以产生局部吸引的秩二非共线平衡点族，使 token 在无限深度下仍能保持各自不同的方向。我们研究了几种受实际架构启发的记忆规则，包括常数矩阵记忆、状态依赖的标量遗忘以及门控 delta 规则。对于这些规则，无论是单独的 softmax 注意力还是单独的循环记忆，都无法容许稳定的非共线平衡点。我们推导出了明确的条件，说明当两种机制结合时，记忆更新中的各向异性或状态依赖门控如何产生这种吸引性。数值实验对上述理论进行了验证。

    arXiv:2612.21111v1 Announce Type: cross  Abstract: In this paper, we study how recurrent memory changes clustering in hybrid self-attention dynamics for transformers. It is known that when each token attends only to itself and preceding tokens, pure softmax attention drives almost every initial configuration toward a common direction. We show that adding recurrent memory can produce locally attracting families of rank-two noncollinear equilibria, allowing tokens to retain distinct directions at infinite depth. We studied several memory rules motivated by practical architectures, including constant matrix memory, state-dependent scalar forgetting, and gated delta rules. For these rules, neither softmax attention nor recurrent memory alone admits a stable noncollinear equilibrium. We derive explicit conditions under which anisotropy or state-dependent gating in the memory update gives rise to this attraction when the two mechanisms are combined. Numerical experiments illustrate the theor
    
[^207]: 面向多视图聚类的拓扑引导扰动ETF参考向量软分配方法

    Topology-Guided Soft Assignment to Perturbed ETF Reference Vectors for Multi-View Clustering

    [https://arxiv.org/abs/2612.20872](https://arxiv.org/abs/2612.20872)

    该论文提出TSA-MVC方法，通过拓扑引导的软分配机制结合局部结构一致性，将样本可靠地分配到扰动ETF参考向量，并利用受保护的协同坍缩机制防止样本过度集中，从而在无监督条件下实现了ETF几何在多视图聚类中的有效应用。

    

    近年来，已有研究将等角紧框架（ETF）几何引入多视图表示学习中，以增强不同聚类之间的可分性。然而，在没有标签监督的情况下，样本与ETF方向之间的对应关系无法直接获得，这限制了ETF几何在多视图聚类中的直接应用。为了解决这一问题，我们提出了面向多视图聚类的拓扑引导软分配方法（TSA-MVC）。首先，拓扑引导软分配组件将个体分配分布与邻域分配分布相结合，并利用局部结构一致性来估计样本到扰动ETF参考向量的更可靠的软分配。其次，受保护的协同坍缩组件采用容量重加权来限制样本过度集中于参考向量的一个小子集，同时通过可靠性加权和预热阶段来减少不确定样本的干扰。

    arXiv:2612.20872v1 Announce Type: cross  Abstract: Recent studies have introduced equiangular tight frame (ETF) geometry into multi-view representation learning to enhance the separability among different clusters. However, without label supervision, the correspondence between samples and ETF directions cannot be obtained directly, limiting the direct application of ETF geometry to multi-view clustering. To address this issue, we propose Topology-Guided Soft Assignment for Multi-View Clustering (TSA-MVC). First, the topology-guided soft assignment component combines individual and neighborhood assignment distributions and exploits local structural consistency to estimate more reliable soft assignments of samples to perturbed ETF reference vectors. Second, the guarded collaborative collapse component employs capacity reweighting to limit the concentration of samples on a small subset of reference vectors, while reliability weighting and a warm-up stage reduce the interference of uncerta
    
[^208]: Delta-Softmax注意力：通过键选择性擦除与常数内存扩展实现无界召回

    Delta-Softmax Attention: Unbounded Recall with Key-Selective Erasure and Constant-Memory Scaling

    [https://arxiv.org/abs/2612.20844](https://arxiv.org/abs/2612.20844)

    该论文提出Delta-Softmax注意力机制，利用阈值余弦核对键进行选择性擦除，使持久事实零衰减且无干扰擦除容量随维度指数增长，并通过页对齐核与生存时间RoPE将训练时的软衰减转化为推理时的物理页面移除，从而以常数内存实现无界召回。

    

    长上下文推理需要在丢弃被覆盖的状态和已关闭草稿的同时，保持持久事实的可访问性。然而，仅追加（append-only）的注意力机制会导致内存线性增长，固定大小的循环结构面临严格的秩上限，而带衰减机制的注意力变体则会削弱持久事实。我们提出了Delta-Softmax注意力，通过阈值化余弦核为全注意力机制赋予键选择性擦除能力。其无干扰擦除容量随维度呈指数级增长，同时同龄的持久事实保持零衰减。页对齐核与生存时间RoPE将并行训练期间的软衰减转化为推理时的物理页面移除，从而实现0.0 B/tok的3:1混合架构，并将测试时计算扩展的渐近对数斜率加倍。Delta-Softmax解决了8倍超秩覆盖问题，并在原生预训练中以零困惑度差距移除过时页面。对于冻结模型，Zero-LoRA自蒸馏与Rein（摘要在此处截断）

    arXiv:2612.20844v1 Announce Type: cross  Abstract: Long-context reasoning must keep persistent facts accessible while discarding overwritten states and closed drafts. Yet append-only attention grows memory linearly, fixed-size recurrences hit a strict rank ceiling, and decaying attention variants weaken persistent facts. We present \textbf{Delta-Softmax Attention}, equipping full attention with key-selective erasure via a thresholded cosine kernel. Its interference-free erasure capacity scales exponentially with dimension while co-aged persistent facts have zero decay. Page-aligned kernels and Survival-Time RoPE convert soft decay during parallel training into physical page removal at inference, unlocking $0.0\text{ B/tok}$ $3{:}1$ hybrids and doubling the asymptotic log-slope of test-time compute scaling. Delta-Softmax solves $8\times$ super-rank overwriting and removes outdated pages at zero perplexity gap in native pretraining. For frozen models, Zero-LoRA self-distillation and Rein
    
[^209]: MemoFlow：面向耦合轨迹插补与预测的记忆锚定流匹配

    MemoFlow: Memory-Anchored Flow Matching for Coupled Trajectory Imputation and Forecasting

    [https://arxiv.org/abs/2612.20403](https://arxiv.org/abs/2612.20403)

    MemoFlow提出了一种记忆锚定的条件流匹配框架，将轨迹的历史插补与未来预测统一在同一个保持模态结构的传输过程中，从而显式建模历史缺失与未来运动不确定性之间的结构耦合关系。

    

    现实世界中的轨迹预测很少能接收到完整干净的观测数据：遮挡、检测器漏检、跟踪切换和数据包丢失会中断历史运动序列，掩盖速度、航向和意图的变化。关键在于，历史缺失与未来运动的不确定性在结构上是相互耦合的：不同的合理历史补全意味着不同的运动学状态和不同的未来分布。而现有范式破坏了这种耦合关系。两阶段的“先插补后预测”流水线以及基于掩码条件的预测器会将历史歧义坍缩为单一恢复的轨迹或潜在上下文；标准的生成流在歧义间隙中传输的是非结构化的高斯噪声；基于记忆的预测器则存在边界不匹配或邻域模糊的问题。我们提出了MemoFlow，一个记忆锚定的条件流匹配框架，将历史插补与未来预测统一在一个保持模态结构的传输过程中。

    arXiv:2612.20403v1 Announce Type: new  Abstract: Real-world trajectory forecasting rarely receives pristine observations: occlusions, detector dropouts, tracking switches, and packet loss interrupt historical motion sequences, hiding changes in velocity, heading, and intention. Crucially, missing-history and future-motion uncertainties are structurally coupled: distinct plausible past completions imply different kinematic states and future distributions. Existing paradigms break this coupling. Two-stage impute-then-forecast pipelines and mask-conditioned predictors collapse historical ambiguity into a single recovered trajectory or latent context, while standard generative flows transport unstructured Gaussian noise across ambiguous gaps and memory-based predictors suffer from boundary mismatches or neighbor blurring. We propose MemoFlow, a memory-anchored conditional flow matching framework unifying historical imputation and future forecasting in one mode-preserving transport process.
    
[^210]: 通用脑模型在EEG-FM-Compass基准上的评估

    An Evaluation of the Universal Brain Model on the EEG-FM-Compass Benchmark

    [https://arxiv.org/abs/2612.20103](https://arxiv.org/abs/2612.20103)

    本文首次对通用脑模型（UBM-Base）在EEG解码任务上进行了独立系统评估，结果表明其在全部22种方法中总体排名第一，并在14个EEG基础模型中的跨被试和被试内少样本评估里均取得最佳平均排名。

    

    通用脑模型（Universal Brain Model, UBM）在五种模态的脑信号记录上进行了预训练。其在脑电图（EEG）解码中的实用性取决于其表征在不同采集系统、任务范式和校准协议之间的迁移能力。据我们所知，这是首个对UBM-Base在EEG解码方面的独立系统评估。我们使用EEG-FM-Compass基准，在跨越九种范式的13个数据集上评估了公开发布的模型检查点。我们在相同的数据划分上比较了UBM-Base和REVE-Base的全量微调与线性探测两种策略，并保留了其他20种方法的已发表分数。当两种策略都可用时，我们按每种设置下的较优分数对模型进行排名。在14个EEG基础模型中，UBM-Base在跨被试评估（平均排名2.92）和被试内少样本评估（平均排名3.00）中均取得了最佳平均排名。在所有22种方法中，UBM-Base总体排名第一（平均排名5.88），并在跨被……

    arXiv:2612.20103v1 Announce Type: new  Abstract: The Universal Brain Model (UBM) was pretrained on brain recordings from five modalities. Its utility for electroencephalography (EEG) decoding depends on how well its representations transfer across acquisition systems, task paradigms, and calibration protocols. To our knowledge, this is the first independent systematic evaluation of UBM-Base for EEG decoding. Using EEG-FM-Compass, we evaluated the publicly released checkpoint on 13 datasets spanning nine paradigms. We compared full fine-tuning and linear probing for UBM-Base and REVE-Base on identical partitions and retained the published scores for 20 other methods. We ranked models by their better score in each setting when both strategies were available. Among 14 EEG foundation models, UBM-Base achieved the best mean rank in both cross-subject (2.92) and within-subject few-shot evaluation (3.00). Among all 22 methods, UBM-Base ranked first overall (mean rank 5.88), first in cross-sub
    
[^211]: 具有三体项的超图相位量子核：测量的浓度窗口、闭式替代模型以及在模拟乳腺X光片上的预指定基准

    Hypergraph-phase quantum kernels with 3-body terms: a measured concentration window, a closed-form surrogate and a pre-specified benchmark on simulated mammograms

    [https://arxiv.org/abs/2612.20056](https://arxiv.org/abs/2612.20056)

    该论文提出了一族带三体相位项的超图相位保真度量子核，证明了其非平稳性、三体项的不可约相位内容以及平均核的 $2^{-n}$ 下界，推导了闭式带宽替代模型，并通过在模拟乳腺X光片上的预指定基准实验测量了其浓度工作窗口。

    

    超图相位映射通过高阶相互作用项扩展了成对ZZ特征映射，使量子核能够获得任何成对映射都无法表示的相位结构。更丰富的相位结构也会促使保真度核趋向指数集中，因此必须测量其可工作窗口。我们定义了一族包含单点、成对和三体相位项的保真度核，证明了含成对项的成员是非平稳的、三体项携带不可约的相位内容，并且平均核在任何带宽或重复次数下都不会低于 $2^{-n}$；同时推导出了在一到两次重复下与核在带宽二阶上匹配的闭式替代模型。在预指定协议下，利用精确的经典态矢量模拟对1,200个模拟乳腺X光片图像块（M-SYNTH）进行研究，我们绘制了包含所有成对项和所有三体项成员的三种集中判据。在带宽 $\beta = （摘要在此处被截断）

    arXiv:2612.20056v1 Announce Type: cross  Abstract: Hypergraph phase maps extend the pairwise ZZ feature map with higher-order interaction terms and give quantum kernels access to phase structure that no pairwise map can represent. Richer phase structure also drives fidelity kernels towards exponential concentration, so the operating window has to be measured. We define a family of fidelity kernels with singleton, pairwise and 3-body phase terms, prove that members with pairwise terms are non-stationary, that 3-body terms carry irreducible phase content and that the mean kernel never falls below $2^{-n}$ at any bandwidth or repetition count, and derive closed-form surrogates that match the kernel to second order in the bandwidth at one and two repetitions. Using exact classical statevector simulation on 1,200 simulated mammography patches (M-SYNTH) under a pre-specified protocol, we mapped three concentration criteria for the member with all pairs and all triples. At bandwidth $\beta = 
    
[^212]: KnitDraft：用于学习工业针织机编程的专家修订基准数据集

    KnitDraft: A Benchmark of Expert Revisions for Learning Industrial Knitting-Machine Programming

    [https://arxiv.org/abs/2612.17594](https://arxiv.org/abs/2612.17594)

    该论文发布了首个记录工业针织机专家编程与修订过程的公开基准数据集KnitDraft，包含158个Stoll SINTRAL程序及其实测线圈密度，为学习工业针织机编程提供了宝贵的数据基础。

    

    在电脑横机上编织的每一款新款式都需要一个程序，该程序由专业人员编写，他们需要将服装尺寸转换为针数和横列数，选择线圈结构和参数设置，并在每次编织试样后对程序进行修订。机器针织领域的研究已经产生了用于形状和图案的编译器及设计工具，但几乎没有公开数据展示实际生产程序是如何编写和修正的。本文描述了美国一家针织品开发机构所保存的专家编程记录，发布了包含来自102个试样的158个Stoll SINTRAL程序的去标识化基准数据集，每个程序均与在编织试样上实测的线圈密度配对，并报告了专家修订的具体特征。在相邻版本之间，专家平均修改了程序约一半的内容，且55%的修订涉及线圈长度的设置更改。一个复制最接近早期程序的检索基线……（原文摘要在此处被截断）

    arXiv:2612.17594v1 Announce Type: new  Abstract: Every new style knitted on a computerized flat-knitting machine needs a program, and that program is written by a specialist who converts garment measurements into needle and course counts, chooses stitch structures and settings, and revises the program after each knitted sample. Research on machine knitting has produced compilers and design tools for shapes and patterns, but almost no public data shows how production programs are written and corrected. We describe a record of expert programming kept at a U.S. knitwear development facility, release a de-identified benchmark of 158 Stoll SINTRAL programs from 102 swatches, each paired with the stitch density measured on the knitted swatch, and report what the expert revisions look like. Between consecutive versions, the expert changed a median of about half of a program, and 55 percent of revisions changed a stitch-length setting. A retrieval baseline that copies the closest earlier progr
    
[^213]: LigerMoE：通过Warp特化的通信-计算融合实现高效专家并行

    LigerMoE: Efficient Expert Parallelism via Warp-Specialized Communication-Compute Fusion

    [https://arxiv.org/abs/2612.13720](https://arxiv.org/abs/2612.13720)

    LigerMoE提出了利用warp特化实现通信与计算重叠的持久化融合MoE内核，通过RDMA和对称缓冲区消除专家并行中的all-to-all通信瓶颈，在Qwen3-30B-A3B模型上实现了高达129%的吞吐量提升。

    

    最先进的大型语言模型依靠专家混合（MoE）层在保持计算效率的同时扩展模型容量。在大规模场景下，MoE模型依赖专家并行，其效率受到大量小型专家矩阵乘法和昂贵的all-to-all通信的限制。为解决这些瓶颈，我们提出了用于前向和反向传播的持久化融合MoE内核，利用warp特化技术使通信与计算重叠。这些内核使用远程直接内存访问（RDMA）在无需双向发送-接收协调的情况下访问远程GPU上的数据，同时预分配的对称缓冲区支持CUDA Graph执行，而无需预定义每个专家的token容量。在Qwen3-30B-A3B MoE模型上，我们的前向内核在8xH200和8xB200 GPU上分别比最强的现有基线实现了35%和129%的更高吞吐量。对于反向传播……（原文摘要在此处被截断）

    arXiv:2612.13720v1 Announce Type: cross  Abstract: State-of-the-art large language models rely on Mixture-of-Experts (MoE) layers to scale model capacity while maintaining computational efficiency. At scale, MoE models rely on expert parallelism, whose efficiency is limited by many small expert matrix multiplications and expensive all-to-all communication. To address these bottlenecks, we present persistent, fused MoE kernels for both the forward and backward passes that leverage warp specialization to overlap communication with computation. The kernels use remote direct memory access (RDMA) to access data on remote GPUs without bidirectional sender-receiver coordination, while preallocated symmetric buffers support CUDA Graph execution without requiring a predefined per-expert token capacity. On the Qwen3-30B-A3B MoE model, our forward kernel achieves 35% and 129% higher throughput than the strongest available baselines on 8xH200 and 8xB200 GPUs, respectively. For the backward pass, o
    
[^214]: 面向少回合四足运动适应的执行约束动作分块学习

    Execution-Constrained Action-Chunk Learning for Few-Episode Quadruped Locomotion Adaptation

    [https://arxiv.org/abs/2612.13137](https://arxiv.org/abs/2612.13137)

    提出了执行约束的动作分块学习框架（EC-Chunk接口与EC-SCAC离策略学习器），使四足机器人能在仅4-12个回合内安全适应未建模地形与负载变化，同时保持第0代行为等价、执行归因一致性与可审计性。

    

    冻结（固定）的四足运动控制栈在未建模地形或负载不匹配的情况下，会在局部接触阶段失效。通过扁平的残差强化学习（RL）在4-12个回合内对其进行现场适应，会扰动第0代（Generation-0）行为、触发执行器的速率限制，并在运行时安全过滤下破坏执行归因的一致性与可审计性。我们将该问题分为两层：共享的EC-Chunk接口提供了控制器特定的事件对齐动作拓扑、半马尔可夫经过时间折扣、零残差的Generation-0等价性、物理盒与因果速率/安全投影，以及一个五阶段的控制器消费见证链；在此之上，EC-SCAC是一个结构化的离策略学习器，作为完整的学习包与扁平TD3以及一个在线策略近端学习器（Online-Chunk-PPO）进行比较。在Isaac Sim中模拟的宇树Unitree AS2上，EC-SCAC使神经策略能够跨物理求解器和5.5 kg负载进行适应。

    arXiv:2612.13137v1 Announce Type: cross  Abstract: Frozen quadruped locomotion stacks fail at localized contact phases under unmodeled terrain or payload mismatch. Adapting them on-site within 4-12 episodes via flat residual reinforcement learning (RL) perturbs Generation-0 behavior, triggers actuator slew limits, and breaks execution-attribution consistency and auditability under runtime safety filtering. We separate this problem into two layers. The shared EC-Chunk interface provides controller-specific event-aligned action topologies, semi-Markov elapsed-time discounting, zero-residual Generation-0 equivalence, physical-box and causal slew/safety projection, and a five-stage controller-consumption witness chain. Atop it, EC-SCAC is a structured off-policy learner, compared as complete learning packages against flat TD3 and an on-policy proximal learner (Online-Chunk-PPO). On a simulated Unitree AS2 in Isaac Sim, EC-SCAC adapts a neural policy across physics solvers and a 5.5 kg load
    
[^215]: 无需为决策后悔而恢复预测：面向决策聚焦学习的锥约束预测恢复方法

    Recovering Predictions without Regretting Decisions: A Cone-constrained Prediction Recovery for Decision-Focused Learning

    [https://arxiv.org/abs/2612.10859](https://arxiv.org/abs/2612.10859)

    本文指出DFL中预测精度下降并非固有代价，而是决策等价区域内未被利用的自由度，并提出锥约束预测恢复（CPR）这一事后方法，通过凸二次规划在不损害决策质量的前提下恢复预测精度。

    

    决策聚焦学习（DFL）通常以牺牲预测精度为代价来提升决策质量，这一现象常被解读为一种固有的权衡。我们对这一解读提出质疑。精确遗憾仅通过预测所导出的决策依赖于预测本身，这使得预测在相应的决策等价区域内不可辨识。因此，较差的预测精度可能反映的是未被利用的自由度，而非决策质量的必要代价。简单地将预测误差加入训练目标并不能隔离这种自由度，因为它还可能改变被选中的决策区域。基于这一观察，我们提出了锥约束预测恢复（CPR），这是一种事后恢复方法，它在基础决策的最优锥的锚定凸子集内对训练好的预测器进行精炼。CPR通过一个凸二次规划联合校正预测器的仿射映射。

    arXiv:2612.10859v1 Announce Type: new  Abstract: Decision-Focused Learning (DFL) often improves decision quality at the expense of prediction accuracy, a phenomenon commonly interpreted as an inherent trade-off. We challenge this interpretation. Exact regret depends on a prediction only through its induced decision, leaving the prediction unidentified within the corresponding decision-equivalence region. Consequently, poor prediction accuracy can reflect unclaimed degrees of freedom rather than a necessary cost of decision quality. Simply adding prediction error to the training objective does not isolate this freedom, because it can also change which decision region is selected. Motivated by this observation, we propose Cone-constrained Prediction Recovery (CPR), a post-hoc recovery method that refines a trained predictor within anchored convex subsets of the optimality cones of its base decisions. CPR jointly corrects the predictor's affine mapping through a convex quadratic program. 
    
[^216]: 基于大语言模型的多智能体系统中的取证定位

    Forensic Localization in LLM Multi-Agent Systems

    [https://arxiv.org/abs/2612.09438](https://arxiv.org/abs/2612.09438)

    该论文提出了LLM多智能体系统中的三级取证定位任务，通过追溯错误的工具调用以定位被入侵的源智能体、被利用的模块及携带恶意载荷的确切单元，并构建了首个取证定位基准MAFL-Bench。

    

    基于大语言模型的多智能体系统通过角色专门化和智能体间通信扩展了单个智能体的能力，但这也扩大了攻击面：攻击者可以入侵某个智能体中可被外部写入的模块，恶意载荷可能经过多跳通信传播，最终导致某个下游智能体调用攻击者选定的工具。现有的针对此类攻击的防御手段往往会被更强的或自适应的攻击所绕过，这促使我们需要一种互补的取证能力，即能够将错误的工具调用追溯至其根本原因。我们将该任务形式化为三级取证定位，目标是联合识别攻击者入侵的源智能体、该智能体中被利用的具体模块，以及该模块内携带恶意载荷的确切单元。为实现系统性评估，我们构建了MAFL-Bench，这是首个面向基于大语言模型的多智能体系统的取证定位基准。

    arXiv:2612.09438v1 Announce Type: cross  Abstract: LLM-based multi-agent systems extend single agents with role specialization and inter-agent communication, but they also expand the attack surface: an attacker can compromise an externally writable module of one agent, and the malicious payload may propagate across communication hops before some downstream agent invokes an attacker-chosen tool. Existing defenses against such attacks can often be circumvented by stronger or adaptive attacks, which motivates a complementary forensic capability that traces an incorrect tool invocation back to its root cause. We formulate this task as three-level forensic localization, where the goal is to jointly identify the source agent that the attacker compromises, the specific module of this agent that is exploited, and the exact units inside this module carrying the malicious payload. To enable systematic evaluation, we construct MAFL-Bench, the first forensic localization benchmark for LLM-based mu
    
[^217]: ProtoFlowTS：面向文本条件时间序列生成的检索锚定残差流模型

    ProtoFlowTS: Retrieval-Grounded Residual Flow for Text-Conditioned Time Series Generation

    [https://arxiv.org/abs/2612.07725](https://arxiv.org/abs/2612.07725)

    ProtoFlowTS提出“路由-检索-精炼”三阶段框架，先从时间序列学习VQ-VAE潜在空间并构建冻结原型库，再通过语义原型族检索获得潜在起始状态并用残差潜在流精炼，从而显式锚定生成起点、更好地平衡文本对齐与分布保真度。

    

    从文本描述生成时间序列，要求模型能够合成出既真实又符合欠约束自然语言条件的信号。现有方法通常学习直接的文本条件映射，将语义对齐、多模态不确定性和波形合成全部置于单个条件生成器之中。这种设计缺乏显式机制来定位生成应从时间序列经验分布中的何处开始，只能隐式地权衡文本对齐与分布保真度。我们提出ProtoFlowTS，一个“路由-检索-精炼”三阶段框架来解决这些问题。该框架首先仅从时间序列数据学习VQ-VAE潜在空间，随后构建一个仅用于训练阶段的冻结原型库，最后将每个查询路由到语义原型族，检索出族感知的潜在起始状态，并通过残差潜在流对其进行精炼。检索得到的潜在状态为生成过程提供了显式的分布锚定起点……（原文摘要在此处截断）

    arXiv:2612.07725v1 Announce Type: cross  Abstract: Generating time series from textual descriptions requires a model to synthesize a realistic signal that follows an underspecified natural-language condition. Existing methods usually learn a direct text-conditioned mapping, which places semantic grounding, multimodal uncertainty, and waveform synthesis inside a single conditional generator. This design offers no explicit mechanism for localizing where generation should start in the empirical distribution of time series, leaving text alignment and distributional fidelity to be balanced implicitly. We propose ProtoFlowTS, a three-stage route-retrieve-refine framework to address these issues. The framework first learns a VQ-VAE latent space from time series alone, then constructs a frozen training-only prototype repository, and finally routes each query to semantic prototype families, retrieves a family-aware latent start state, and refines it through residual latent flow. The retrieved p
    
[^218]: 速率、类别与语言模型中缺失的守恒量

    Rate, class, and the missing conserved quantity in language models

    [https://arxiv.org/abs/2612.07486](https://arxiv.org/abs/2612.07486)

    本文提出一个三层次原理——局部规则决定速率、结构性质决定增长类别、改进速率永不改变类别——并论证语言模型规模化的根本壁垒正在于此，而物理学式的守恒量（即严格守恒的标签）是同时实现长记忆与有界误差的关键缺失要素。

    

    局部规则决定速率；结构性质决定增长类别；改进速率永远不会改变类别。我们在三个层面上阐述这一原理，并论证它正是规模化语言模型所面临壁垒的形态。在深度方向上，残差网络的归一化方案决定激活值是指数增长、线性增长还是完全不增长，而增益则在类别之内设定速率。在位置方向上，每步误差——即目标函数所控制的对象——决定误差累积的速率，而模型自身核所遗忘的内容决定类别；在有限窗口上，类别是相对于使用视野而言的。物理学用守恒量化解了同样的张力：一个被严格守恒的标签而其余一切自由混合，能够同时给出长记忆与有界误差，并且对于有限链，逆命题同样成立。我们在transformer的相互作用粒子模型上计算了这三个类别。在训练好的模型上，在预注册的……（原文摘要在此处截断）

    arXiv:2612.07486v1 Announce Type: new  Abstract: A local rule sets a rate; a structural property sets the growth class; improving the rate never changes the class. We state this at three levels and argue that it is the shape of the wall confronting scaled language models. Over depth, the normalization scheme of a residual network decides whether activations grow exponentially, linearly or not at all; the gain sets the rate within the class. Over position, the per-step error -- what the objective controls -- sets the rate at which error accumulates, and what the model's own kernel forgets sets the class; on a finite window the class is relative to the horizon of use. Physics resolves the same tension with a conserved quantity: a label conserved exactly while everything else mixes gives long memory and bounded error at once, and for a finite chain the converse holds. We compute the three classes on the interacting-particle model of a transformer. On trained models, under pre-registered r
    
[^219]: 基于扩散模型的视角合成方法再审视

    Diffusion-Based View Synthesis Revisited

    [https://arxiv.org/abs/2612.06207](https://arxiv.org/abs/2612.06207)

    该论文提出一种新架构，通过保留冻结视频扩散主干已有能力、仅训练其所欠缺的精确相机控制，并将条件信号准确路由至目标帧，使单一模型能够同时完成稀疏视角与连续轨迹的新视角合成。

    

    arXiv:2612.06207v1 公告类型：交叉 摘要：预训练的视频扩散模型为新视角合成（NVS）提供了强大的先验，但现有的适配方法要么依赖显式的3D几何，要么采用会改变主干模型原生表示的侵入式条件化方式。在这项工作中，我们重新审视了视频扩散模型如何被适配用于新视角合成，并遵循一个原则：保留冻结主干已经擅长的能力，只训练它所欠缺的部分。通过对冻结视频模型的探查，我们发现它已经能够将内容从参考视角迁移到目标视角；它所欠缺的是精确的相机控制。我们进一步分析了现有条件化范式下的相机控制保真度，并引入了一种能够将条件信号准确路由至目标帧的架构。这一设计使单一模型能够同时处理稀疏视角和连续轨迹的新视角合成，弥合了这两种场景之间长期存在的鸿沟。将该架构与精心设计的训练和数据（……）相结合……

    arXiv:2612.06207v1 Announce Type: cross  Abstract: Pretrained video diffusion models offer strong priors for novel view synthesis (NVS), yet existing adaptations either depend on explicit 3D geometry or apply invasive conditioning that alters the backbone's native representations. In this work, we revisit how video diffusion models are adapted for NVS, guided by one principle: preserve what the frozen backbone already does well and train only what it lacks. Probing a frozen video model, we find that it can already transfer content from a reference view to a target view; what it lacks is precise camera control. We further analyze camera control fidelity across existing conditioning paradigms and introduce an architecture that accurately routes conditioning signals to their target frames. This design lets a single model handle both sparse-view and continuous-trajectory NVS, closing a longstanding divide between the two. Combining this architecture with carefully designed training and dat
    
[^220]: 同样的教导，同样的评分：为什么更好的模型会犯相同的错误

    Taught Alike, Graded Alike: Why Better Models Make the Same Mistakes

    [https://arxiv.org/abs/2612.02380](https://arxiv.org/abs/2612.02380)

    该论文揭示模型间的共享错误和排名并非模型本身的固有事实，而是由标准答案、教师模型和评分者共同制造的——随着模型不断改进，独立错误被淘汰而共享偏差被集中，因此模型越好，其错误中由人类造成的成分就越多。

    

    当来自三个实验室的十二个前沿模型与MMLU的标准答案不一致时，在专家或公开资料能够裁定的那63道题上，标准答案全部是错误的。17家开发商的142个公开奖励模型彼此的错误如此相似，以至于只能算作2.6个独立模型。当十三位评分者（其中包括人类投票）对十三组奖励模型进行排名时，他们选出了十一个不同的冠军。这类共享的错误和排名通常被解读为关于模型本身的事实。我们证明，它们实际上是由标准答案、教师模型和评分者制造的，并且有一条统一的规律将三者联系起来。随着模型改进、从教师学习或被评分者汇总，独立错误被冲刷掉，而共享偏差逐渐集中，因此模型越好，它们所共享的内容中由我们人类制造的比例就越大。关于标准答案：根据专家修正后的答案，前沿模型的错误相似度并不比早期最好的模型更高（0.50对0.51）。关于教师：在一个为144个奖励模型分配教师的实验中，每一个……

    arXiv:2612.02380v1 Announce Type: cross  Abstract: When twelve frontier models from three labs agree against MMLU's answer key, the key is wrong on all 63 of those questions that experts or published sources can settle. The 142 public reward models of 17 developers err so alike that they count as 2.6 independent ones. When thirteen graders, the human vote among them, rank thirteen groups of reward models, they crown eleven different champions. Such shared errors and rankings are read as facts about the models. We show that they are made by keys, teachers and graders, and that one law joins the three. As models improve, learn from teachers or are pooled by graders, independent errors wash out and shared tilts concentrate, so the better the models, the more of what they share is made by us. Keys: by the experts' corrected key, frontier models err no more alike than the best earlier models (0.50 against 0.51). Teachers: in an experiment that assigns the teacher of 144 reward models, every
    
[^221]: LagFormer：从稀疏、不规则采样的时间序列中回归周期

    LagFormer: Regressing Periods from Sparse, Irregularly Sampled Series

    [https://arxiv.org/abs/2612.01103](https://arxiv.org/abs/2612.01103)

    该论文提出 LagFormer，通过在对数滞后轴上利用自相似性和谐波梳机制，直接从稀疏且不规则采样的时间序列中回归估计周期，摆脱了传统基于频率网格搜索方法的局限。

    

    不规则采样时间序列的周期估计通常需要在试验频率上进行搜索，其网格密度随记录长度增长而增加，且网格上的最高峰可能是真实周期的谐波。一些学习型估计器采用这种频率分辨的输入，因此继承了同样的网格局限。我们提出 LagFormer，它通过对数滞后轴上的自相似性来识别周期，在这种轴上固定的相对分辨率即已足够。精确的自相关图按时间差对每一对观测值进行分箱，无需插值即可处理任意采样，并将观测值与 transformer 学习到的通道进行比对。由于每个周期分箱跨越整数个滞后分箱，每个候选周期的倍数都位于固定的滞后偏移处，谐波梳将这些偏移汇集起来，供网络输出对数周期上的概率分布。局部细化步骤则在所选谐波内进一步锐化估计。该方法仅在合成序列上训练……（摘要原文在此处截断）

    arXiv:2612.01103v1 Announce Type: new  Abstract: Period estimation for irregularly sampled series is usually a search over trial frequencies, on a grid whose density grows with record length and whose highest peak can be a harmonic of the true period. Several learned estimators take such frequency-resolved inputs and inherit the same grid. We introduce LagFormer, which identifies the period from self-similarity on a logarithmic lag axis, where a fixed relative resolution suffices. An exact correlogram bins every pair of observations by time difference, handling arbitrary sampling without interpolation, and compares observed values alongside channels learned by a transformer. Since each period bin spans a whole number of lag bins, every candidate period's multiples lie at fixed lag offsets, which a harmonic comb gathers for a network outputting a distribution over log-period. A local refinement sharpens the estimate within the selected harmonic. Trained only on synthetic series that rep
    
[^222]: FedNAP：面向大语言模型对齐的干扰感知联邦偏好学习

    FedNAP: Nuisance-Aware Federated Preference Learning for LLM Alignment

    [https://arxiv.org/abs/2612.00961](https://arxiv.org/abs/2612.00961)

    FedNAP提出了一种干扰感知的联邦偏好学习方法，通过按属性-偏好关联对客户端分组并利用梯度反转正则化消除回复长度等干扰属性的影响，从而在联邦场景下更有效地对齐大语言模型。

    

    联邦偏好学习通过不同客户端所持有的偏好比较来对齐大语言模型。回复长度等回复属性在不同客户端与偏好之间的关联方式可能各不相同。这些比较在联邦选择器训练过程中始终保留在本地。按预测损失对客户端进行分组可能会忽略这些差异，因为相似的损失可能源于对不同线索的依赖。FedNAP根据属性-偏好关联对客户端进行分组，并通过冻结属性头的梯度反转技术，在本地选择器训练期间施加特定细分群体的正则化。该方法在每个细分群体内聚合更新，并融合经过校准的精英选择器分数，为直接偏好优化对数据对进行标注和加权。在TLDR数据集上采用参考优先的Auto-J评估中，FedNAP在全部六种选择器-策略设置下都比FedBis取得了更高的严格胜率点估计。在使用Qwen2-0.5B选择器和Gemma-2B策略时，FedNAP达到了85.1

    arXiv:2612.00961v1 Announce Type: new  Abstract: Federated preference learning aligns large language models with preference comparisons held by different clients. Response attributes such as length can correlate differently with preferences across clients. These comparisons stay local during federated selector training. Grouping clients by prediction loss can overlook these differences because similar losses can arise from reliance on different cues. FedNAP groups clients by attribute-preference associations and applies niche-specific regularization during local selector training via gradient reversal with frozen attribute heads. It aggregates updates within each niche and fuses calibrated elite-selector scores to label and weight pairs for direct preference optimization. Under reference-first Auto-J evaluation on TLDR, FedNAP has a higher strict win-rate point estimate than FedBis in all six selector-policy settings. With Qwen2-0.5B selectors and a Gemma-2B policy, FedNAP reaches 85.1
    
[^223]: 一种面向锂离子电池温度预测的自适应物理引导框架

    An Adaptive Physics-Guided Framework for Lithium-Ion Battery Temperature Forecasting

    [https://arxiv.org/abs/2611.41213](https://arxiv.org/abs/2611.41213)

    该研究提出一种自适应物理引导的锂离子电池温度预测框架，利用等效电路模型与扩展卡尔曼滤波器提供物理可解释状态、iTransformer与GRU捕捉变量间及时间依赖关系，并通过LoRA实现参数高效的在线适配。

    

    准确预测锂离子电池温度对于实现主动热管理和电池安全运行至关重要。然而，现有方法可能无法充分捕捉历史运行信息、变量间依赖关系以及不同电池单体之间的差异。本研究提出了一种用于电池表面温度预测的自适应物理引导框架。该框架采用带有滞回特性的二阶等效电路模型（ECM）与扩展卡尔曼滤波器（EKF）来估计荷电状态、极化电压和滞回状态。这些物理上可解释的状态量与测量的电流、电压和温度相结合，补充了历史电气信息。倒置Transformer（iTransformer）与门控循环单元（GRU）共同捕捉变量间依赖关系和时间动态特性。低秩适配技术仅需利用先前观测到的温度目标数据，即可实现参数高效的在线自适应调整……

    arXiv:2611.41213v1 Announce Type: new  Abstract: Accurate forecasting of lithium-ion battery temperature is essential for proactive thermal management and safe battery operation. However, existing approaches may inadequately capture historical operating information, inter-variable dependencies, and variations across battery cells. This study proposes an adaptive physics-guided framework for battery surface temperature forecasting. A second-order equivalent circuit model (ECM) with hysteresis and an extended Kalman filter (EKF) estimates the state of charge, polarisation voltages, and hysteresis state. These physically interpretable states complement measured current, voltage, and temperature with historical electrical information. An inverted Transformer (iTransformer) and a gated recurrent unit (GRU) jointly capture inter-variable dependencies and temporal dynamics. Low-rank adaptation (LoRA) enables parameter-efficient online adaptation using only previously observed temperature targ
    
[^224]: 大脑中缺失还是记录中缺失？为何仅凭反向预测性无法判断

    Absent from the Brain or Absent from the Recording? Why Reverse Predictivity Alone Cannot Tell

    [https://arxiv.org/abs/2611.40116](https://arxiv.org/abs/2611.40116)

    该论文证明单次神经记录无法支持“大脑无法预测的模型单元即大脑所缺失之物”的反向预测性解释，因为反向分数受记录位点数量与噪声水平所决定的分辨率极限限制，反向预测的失败可能源于记录的局限而非大脑的真正缺失。

    

    将神经网络与大脑进行比较时，通常关注模型预测已记录大脑活动的准确程度。近期关于“反向预测性”的研究将这一问题反转，把大脑活动无法预测的模型单元视为“模型有而大脑无”的东西。我们证明，单次记录无法支持这种解释。我们表明，无论记录长度如何，都无法排除大脑中存在记录位点无法预测的单元的可能性。反向分数衡量的是大脑以超过记录分辨率极限的强度表达某单元的比例，而该分辨率极限取决于记录位点的数量及其噪声水平。因此，一个拥有完整模型的大脑可以被模型很好地预测，但它可能无法很好地预测模型，并表现出先前被认为是“缺失证据”的现象。我们建议为每个反向分数使用两个参考值……

    arXiv:2611.40116v1 Announce Type: cross  Abstract: Comparing neural networks and the brain focuses on how accurately the model can predict recorded brain activity. Recent research on reverse predictivity reverses this question, treating model units that brain activity fails to predict as things the model has but the brain lacks. We demonstrate that a single recording cannot support this interpretation. We show that regardless of the recording length, the possibility that the brain has a unit that the recorded sites fail to predict cannot be ruled out. Reverse scores measure the proportion of a unit that the brain expresses at an intensity exceeding the recording resolution limit, which depends on the number of recorded sites and their noise level. Therefore, a brain possessing the entire model can be predicted well by the model, but it may fail to predict the model well and exhibit phenomena previously considered evidence of absence. We suggest using two reference values for each rever
    
[^225]: 乳腺数据上的量子核：集中效应、替代模型以及量子优势被“制造”出来的两种方式

    Quantum kernels on breast data: concentration, surrogates, and two ways an advantage gets manufactured

    [https://arxiv.org/abs/2611.32942](https://arxiv.org/abs/2611.32942)

    本文通过对乳腺癌数据上的量子核优势宣称进行系统性基准检验（涵盖样本效率扫描、闭式去量化替代模型对比和选择膨胀测量），揭示所谓的量子优势可能是由于不完整的对照比较、选择偏差乃至数据泄露而被“制造”出来的假象。

    

    量子核方法在乳腺数据上的优势宣称通常只是一个孤立的数字：一个量子方案、一个对照方法、一个测试集划分。我们探究了当完整的对照方法集合和选择历史都可见时，这个数字究竟衡量了什么。我们报告了三个有效的基准测试，全部采用8量子比特保真度核的精确经典态矢量模拟，推理路径中不含任何量子成分：（1）在威斯康星乳腺癌诊断数据集上，以十个不同训练集规模进行的样本效率扫描；（2）在1,200张M-SYNTH模拟乳腺X线照片上进行的原始数据与处理后数据的对比实验，配有匹配的闭式去量化替代模型、相同输入下的五种经典方法以及十一种核函数家族；（3）在BreastMNIST数据集上进行的30个随机种子的选择膨胀测量。CMMD D1临床数据集的实验作为结果性实验被撤回，因为其固定的数据划分会通过患者序列顺序泄露标签——该缺陷已在另一项研究中被报告；该实验仅作为案例示例被保留。所有三个有效的实验方案都是n...（摘要在此处被截断）

    arXiv:2611.32942v1 Announce Type: cross  Abstract: Quantum-kernel advantage claims on breast data are usually a single number: one quantum arm, one comparator, one test split. We asked what that number measures once the full comparator set and selection history are visible. We report three active benchmarks, all exact classical statevector simulations of 8-qubit fidelity kernels with no quantum component in the inference path: a sample-efficiency sweep on Wisconsin Diagnostic Breast Cancer at ten training-set sizes; raw-versus-processed arms on 1,200 M-SYNTH simulated mammograms with a matched closed-form dequantisation surrogate, five classical methods at the same input and eleven kernel families; and a 30-seed selection-inflation measurement on BreastMNIST. A CMMD D1 clinical arm is withdrawn as a result arm because its frozen splits leak the label through patient serial order, a defect reported in a separate study; it is retained only as a worked example. All three active arms are n
    
[^226]: 通过文件头的标签泄露：公开乳腺X线摄影数据集中的几何与批次混淆因素，以及一种预训练准入门槛

    Label leakage through file headers: geometry and batch confounds in public mammography datasets, and a pre-training acceptance gate

    [https://arxiv.org/abs/2611.32899](https://arxiv.org/abs/2611.32899)

    该论文提出一套仅利用图像几何、纹理或标识符等非诊断信息的预训练准入控制检查，以AUC 0.60为停止阈值审计六个公开乳腺X线摄影数据集，发现多个数据集存在严重标签泄露（如KAU-BCMD仅凭几何信息即能以AUC 1.0预测BI-RADS分级），并据此构建了模型预训练前的数据集验收门槛。

    

    能够从非诊断信息中恢复出诊断标签的数据集，会产生高、可复现但无信息量的模型性能。我们对六个公开乳腺X线摄影数据集应用了仅依赖图像几何、全局纹理、子集标识符或单一协变量的预训练控制检查，并以AUC 0.60作为停止阈值。在KAU-BCMD中，仅凭几何信息即以AUC 1.0000预测出本地副本中的BI-RADS分级，在公开Kaggle存档中平均为0.979；调整图像尺寸后，仅凭纹理得到0.847。在CMMD中，子集前缀以0.7753的AUC预测恶性；受限子集通过了几何（0.5000）和纹理（0.5810）检查，却在事后添加的标识符顺序控制检查中失败（测试AUC 0.9926）。CBIS-DDSM在几何检查上超过停止阈值（20次划分的合并均值0.654），该判定统计量为事后选定；其官方的肿块与钙化划分则未超过。M-SYNTH、INbreast和部分VinDr-Mammo（摘要原文被截断）

    arXiv:2611.32899v1 Announce Type: cross  Abstract: A dataset whose diagnostic label can be recovered from non-diagnostic information yields high, reproducible and uninformative model performance. We applied pre-training controls that see only image geometry, global texture, a sub-collection identifier or one covariate to six public mammography datasets, against a stop threshold of AUC 0.60. In KAU-BCMD, geometry alone predicted the BI-RADS class at AUC 1.0000 in a local copy and at a mean of 0.979 in a public Kaggle archive; after resizing, texture alone gave 0.847. In CMMD, the sub-collection prefix predicted malignancy at 0.7753; the restricted sub-collection passed geometry (0.5000) and texture (0.5810) but failed an identifier-order control added post hoc (test AUC 0.9926). CBIS-DDSM exceeded the stop on geometry (pooled mean 0.654 over 20 splits), a verdict statistic chosen post hoc; its official mass and calcification splits did not. M-SYNTH, INbreast and a partial VinDr-Mammo co
    
[^227]: ReQOR：面向大语言模型量化条件后门的算子差异子空间修复

    ReQOR: Operator-Discrepancy Subspace Repair for Quantization-Conditioned Backdoors in Large Language Models

    [https://arxiv.org/abs/2611.32755](https://arxiv.org/abs/2611.32755)

    ReQOR提出了一种无需训练的防御方法，通过在良性校准数据上识别模块级量化算子差异的主导方向，并以闭式形式恢复全精度计算，有效修复大语言模型中的量化条件后门。

    

    量化条件后门会使大语言模型在量化后表现出恶意行为，而在高精度状态下保持良性。现有防御方法通常依赖安全导向的配置选择或迭代优化，但未能识别哪些由量化引发的变化应当被修复。我们通过在来自量化推理轨迹的相同状态上评估每个模块的高精度版本与量化版本，将模块局部的量化效应与上游漂移分离，并将量化条件后门防御形式化为修复由此产生的同状态算子差异。我们提出ReQOR，一种无需训练的防御方法，它在良性校准数据上识别这些差异的主导方向，并以闭式形式沿这些方向恢复全精度计算，从而产生一个因子化的残差适配器。ReQOR既不使用攻击信息，也不使用基于梯度的优化，并支持……

    arXiv:2611.32755v1 Announce Type: cross  Abstract: Quantization-Conditioned Backdoors (QCBs) cause large language models (LLMs) to exhibit malicious behavior after quantization while remaining benign at high precision. Existing defenses often rely on security-guided configuration selection or iterative optimization, but do not identify which quantization-induced changes should be repaired. We isolate module-local quantization effects from upstream drift by evaluating the high-precision and quantized versions of each module on identical states from the quantized inference trajectory, and formulate QCB defense as repairing the resulting same-state operator discrepancies. We propose ReQOR, a training-free defense that identifies the dominant directions of these discrepancies on benign calibration data and restores the full-precision computation along them in closed form, yielding a factorized residual adapter. ReQOR uses neither attack information nor gradient-based optimization and suppo
    
[^228]: PhysRF-WorldJEPA：将异构大语言模型转变为流形解耦的毫米波雷达世界模型

    PhysRF-WorldJEPA: Transforming Heterogeneous Large Language Models into Manifold-Decoupled Millimeter-Wave Radar World Models

    [https://arxiv.org/abs/2611.32113](https://arxiv.org/abs/2611.32113)

    提出PhysRF-WorldJEPA，一种流形解耦的联合嵌入预测架构，通过将连续电磁状态预测与跨模态语言对齐分离，使大语言模型能够基于毫米波雷达实现全天候、隐私保护的物理场景理解。

    

    将大语言模型（LLM）适配到毫米波（mmWave）雷达上，可实现跨黑暗、烟雾和墙壁的隐私保护、全天候物理场景理解。然而，标准的指令微调将连续的雷达数据流视为静态的类文本标记，导致近乎随机的全局雷达-文本检索，以及在传感器黑障情况下的严重物理漂移。反之，将成对对比损失（如SigLIP）直接耦合到共享骨干网络中虽然改善了检索效果，但会注入O(B²)的排斥性梯度，破坏连续坐标流形（R² < 0）。我们提出了PhysRF-WorldJEPA，这是一种流形解耦的联合嵌入预测架构（JEPA），将连续电磁状态预测与跨模态语言对齐分离开来。一个无衰减的1.0倍时钟锚点与并行双尺度射频编码器共同为经过两步状态空间EMA-JEPA（去噪->推演）训练的精简约3% LoRA大语言模型提供输入，并采用采样……

    arXiv:2611.32113v1 Announce Type: new  Abstract: Adapting Large Language Models (LLMs) to millimeter-wave (mmWave) radar enables privacy-preserving, all-weather physical scene understanding across darkness, smoke, and walls. However, standard instruction tuning treats continuous radar streams as static text-like tokens, causing near-random global radar-to-text retrieval and severe physical drift under sensor blackouts. Conversely, coupling pairwise contrastive losses (e.g., SigLIP) directly into the shared backbone improves retrieval but injects $O(B^2)$ repulsive gradients that fracture continuous coordinate manifolds ($R^2 < 0$). We present PhysRF-WorldJEPA, a manifold-decoupled Joint-Embedding Predictive Architecture (JEPA) that separates continuous electromagnetic state prediction from cross-modal language alignment. An unattenuated 1.0x clock anchor and parallel dual-scale RF encoder feed a lean ~3% LoRA LLM trained with two-step state-space EMA-JEPA (Denoise -> Rollout) and sampl
    
[^229]: 拓扑先验引导的区域潜变量动力学方法用于瞬态结构响应预测

    Topology-Prior-Guided Regional Latent Dynamics for Transient Structural Response Prediction

    [https://arxiv.org/abs/2611.30293](https://arxiv.org/abs/2611.30293)

    本文提出一种拓扑先验引导的区域潜变量动力学（TPLD）代理模型，利用网格拓扑先验、状态转移监督和载荷条件化时空Mamba架构，实现对复杂工程结构瞬态非线性响应的高效全场时程预测。

    

    由于大型有限元网格、异质结构组件以及历史依赖的力学行为，预测复杂工程结构的瞬态非线性响应仍然具有挑战性。本研究提出了一种拓扑先验引导的区域潜变量动力学（TPLD）代理模型，该模型将物理结构化的区域表示与动力学感知的潜空间学习相结合，用于全场时程预测。基于网格拓扑和工程先验，通过区域感知特征提取和拓扑约束交互，结构响应被编码为空间耦合的区域潜变量。辅助单步预测任务通过引入状态转移监督来增强潜空间的动力学可预测性。随后，一个载荷条件化的时空Mamba模型通过整合时间因果扫描和双向空间扫描来预测区域潜变量轨迹……（摘要原文在此处被截断）

    arXiv:2611.30293v1 Announce Type: new  Abstract: Predicting the transient nonlinear responses of complex engineering structures remains challenging due to large finite element meshes, heterogeneous structural components, and history-dependent mechanical behavior. This study proposes a topology-prior-guided regional latent dynamics (TPLD) surrogate model that combines physically structured regional representations with dynamics-aware latent learning for full-field time-history prediction. Based on mesh topology and engineering priors, structural responses are encoded into spatially coupled regional latent variables through region-aware feature extraction and topology-constrained interactions. An auxiliary one-step prediction task enhances latent-space dynamical predictability by introducing state-transition supervision. A load-conditioned spatiotemporal Mamba model then predicts regional latent trajectories by integrating temporal causal scanning and bidirectional spatial scanning, whil
    
[^230]: 心智状态：学习与评估自然主义脑动力学的世界模型

    State of Mind: Learning and Evaluating World Models of Naturalistic Brain Dynamics

    [https://arxiv.org/abs/2611.28508](https://arxiv.org/abs/2611.28508)

    该论文提出了BrainStateBench基准，通过在全皮层电影fMRI上使用冻结线性探针，评估脑世界模型推断、预测和更新潜在大脑状态的能力，从而区分模型是否真正追踪个体的脑状态而非仅依赖外部刺激。

    

    理解自然主义的大脑活动需要超越单纯的刺激本身，因为外部输入与个体不断演化的大脑状态持续相互作用。世界模型通过从神经观测中推断潜在状态、预测刺激驱动的演化并根据新观测进行更新，从而在潜在状态中捕捉这种动态。然而，现有的脑世界模型无法在时间上维持一个持续的潜在状态，而且标准的神经预测精度指标无法判断模型是在追踪个体的大脑状态，还是仅仅依赖刺激。为了直接检验状态推断、预测和更新能力，我们提出了BrainStateBench，它通过在全皮层、电影驱动的fMRI数据上使用冻结的线性探针来评估模型的潜在状态。其State任务测试模型是否捕捉了个体对重复刺激响应中的逐试次变异性，而Forecast和Updating任务则评估未来活动（的预测与状态更新能力）。

    arXiv:2611.28508v1 Announce Type: cross  Abstract: Understanding naturalistic brain activity requires going beyond the stimulus alone, as external inputs continuously interact with an individual's evolving brain state. A world model captures such dynamics in a latent state by inferring it from neural observations, predicting stimulus-driven evolution, and updating with new observations. However, existing brain world models fail to maintain a persistent latent state over time, and standard metrics of neural prediction accuracy cannot tell whether a model tracks an individual's brain state or relies solely on the stimulus. To directly test state inference, prediction, and updating, we introduce BrainStateBench, which evaluates a model's latent state through a frozen linear probe on whole-cortex, movie-driven fMRI. Its State task tests whether a model captures trial-to-trial variability in an individual's responses to repeated stimuli, while Forecast and Updating evaluate future activity 
    
[^231]: 可微规则学习器需要什么？FLARE：基于加性证据的模糊规则

    What Do Differentiable Rule Learners Need? FLARE: Fuzzy Rules with Additive Evidence

    [https://arxiv.org/abs/2611.28272](https://arxiv.org/abs/2611.28272)

    研究发现可微规则学习器的性能主要来自规则权重的学习而非规则本身，据此提出FLARE——一种通过学习简单模糊规则并以加性证据组合进行最终决策的可微规则学习器。

    

    规则学习器被应用于需要透明性和可问责性的场景，因为它们能为从业者提供可阅读的模式。学习规则是一个离散问题，因此使用规则作为解释的神经符号流水线依赖于诸如直通估计器之类的松弛方法。然而，这些可微规则学习器在性能上往往既落后于经典规则学习器，也落后于黑盒分类器。我们研究了基于规则的分类器中哪些部分影响性能，以及基于梯度的训练对各部分的学习效果如何。我们发现，大部分性能来自规则的加权方式：带有学习权重的随机规则已经比我们测试的所有已发表的可微规则学习器更准确。基于我们的研究结果，我们提出了FLARE（Fuzzy Learned-Antecedent Rule Evidence，模糊学习前件规则证据），这是一种可微规则学习器，它学习简单的规则，这些规则组合起来做出最终决策。我们还提出了一种可学习的（摘要在此处截断）

    arXiv:2611.28272v1 Announce Type: new  Abstract: Rule learners are used where transparency and accountability are required, because they give practitioners patterns they can read. Learning rules is a discrete problem, so neurosymbolic pipelines that use rules as explanations rely on relaxations such as the straight-through estimator. However, these differentiable rule learners often lag behind both classical rule learners and black-box classifiers in terms of performance. We study which parts of a rule-based classifier affect performance, and how well gradient-based training learns each of them. We found that most of the performance comes from how the rules are weighted: random rules with learned weights are already more accurate than every published differentiable rule learner we tested. Based on our results, we propose FLARE (Fuzzy Learned-Antecedent Rule Evidence), a differentiable rule learner that learns simple rules that combine to make the final decision. We also propose a learn
    
[^232]: ORBIT：面向跨语言多模态事实核查的基于偏移量的激活引导方法

    ORBIT: Offset-based Activation Steering for Cross-lingual Multimodal Fact Verification

    [https://arxiv.org/abs/2611.27421](https://arxiv.org/abs/2611.27421)

    提出了推理时算法干预方法ORBIT，通过从平行声明-证据实例中估计偏移向量并修正声明与证据表示，在不需微调的情况下显著恢复小型视觉-语言模型在低资源语言上的多模态事实核查性能。

    

    多模态事实核查面临一个根本性的可及性瓶颈：尽管大型专有模型表现出跨语言鲁棒性，小型视觉-语言模型却在低资源语言上遭受严重且不成比例的准确率崩溃。弥合这一差距传统上需要巨大的模型规模或大量的特定语言微调。在本工作中，我们提出了通过双语推理时技术的偏移恢复方法（ORBIT），这是一种在推理时缓解上述性能崩溃的算法干预手段。ORBIT从平行的声明-证据实例中估计特定跨度的偏移向量，并将其应用于声明和证据的表示上，以针对由低资源证据引发的跨语言退化问题。跨越81种配置的实验表明，ORBIT在低资源设置下显著恢复了准确率和F1分数，并将校准偏移范数揭示为一种诊断性代理指标，同时优于基于翻译的方法。

    arXiv:2611.27421v1 Announce Type: new  Abstract: Multimodal fact verification faces a fundamental accessibility bottleneck: while large proprietary models exhibit cross-lingual robustness, small vision-language models suffer a severe, disproportionate accuracy collapse on low-resource languages. Closing this gap traditionally requires prohibitive scale or extensive language-specific fine-tuning. In this work, we propose Offset Recovery via Bilingual Inference-time Technique (ORBIT), an algorithmic intervention that mitigates this collapse at inference time. ORBIT estimates span-specific offset vectors from parallel claim-evidence instances and applies them to claim and evidence representations, targeting the cross-lingual degradation induced by low-resource evidence. Experiments across 81 configurations reveal that ORBIT substantially recovers both accuracy and F1-score in low-resource settings, exposes calibration offset norms as a diagnostic proxy, and outperforms translation-based a
    
[^233]: 盲区会迁移，知识留原地：强化学习从大模型评审员那里继承了什么

    Blind Spots Travel, Knowledge Stays Home: What RL Inherits from an LLM Judge

    [https://arxiv.org/abs/2611.25191](https://arxiv.org/abs/2611.25191)

    通过814次强化学习实验，本文发现LLM评审员对单个答案的知识几乎不会传递给被训练的模型（每百题仅纠正约一题），但其对某类问题的“盲区”会迁移，导致模型在新问题上系统性地拒绝回答该类问题。

    

    大模型评审员在不存在标准答案的场景中充当奖励信号，人们期望其知识能够传递给被训练的模型。在814次强化学习运行中，我们训练7-8B参数的模型回答闭卷问题或选择弃答，并探究究竟什么能够被传递。评审员对单个答案的了解会留在原地：一个被评审员奖励的错误答案只会在那一个问题上被记住。使用标准答案或远强评审员训练出的模型，在选择回答哪些新问题方面，并不比未训练模型通过采样32个答案并在答案不一致时弃答的策略更好；评审员的知识大约每百个问题只带来一个被纠正的答案。而评审员对某一类问题的看法则会迁移：一个拒绝了12个关于“已消失国家首都”正确训练答案中11个的评审员，会使模型在新问题上拒绝98%的此类首都问题，而这种损失无法从准确率和弃答率中显现。仅通过手工修改这12个判定……（原文摘要在此处截断）

    arXiv:2611.25191v1 Announce Type: cross  Abstract: LLM judges serve as rewards where no answer key exists, in the hope that their knowledge passes to the trained model. In 814 RL runs that teach 7-8B models to answer closed-book questions or abstain, we ask what passes. What a grader knows about single answers stays home. A wrong answer that a judge rewards is memorised for that one question. A model trained with the answer key, or with a far stronger judge, chooses which new questions to answer no better than the untrained model does by sampling 32 answers and abstaining where they disagree; the grader's knowledge adds about one corrected answer per hundred questions. What a grader believes about a kind of question travels. A judge that rejects eleven of the twelve correct training answers about capitals of former states teaches the model to refuse 98% of such capitals on new questions, a loss that accuracy and abstention rates do not reveal. Changing only those twelve verdicts by han
    
[^234]: 利用生成模型合成高光谱数据以训练光谱解混方法，实现低成本作物残茬覆盖制图

    Synthesizing hyperspectral Data using generative Models to train spectral Unmixing Methods for low-cost Crop Residue Cover Mapping

    [https://arxiv.org/abs/2611.24827](https://arxiv.org/abs/2611.24827)

    本研究提出通过中间条件数据生成器将插值与丰度估计解耦的框架，利用生成模型合成高光谱数据来训练解混模型，从而在地面真值数据稀疏的条件下实现低成本的作物残茬覆盖制图。

    

    由多伦多大学航空航天团队空间系统分部开发的作物残茬高光谱制图田间成像纳卫星（FINCH）的光谱范围，给通过高光谱解混确定作物残茬覆盖丰度分数带来了重大挑战。标准指标的严重缺乏使得必须使用复杂的、数据驱动的解混模型。复杂的解混模型需要密集且分布良好的流形，而地面真值数据集稀疏且昂贵。为了更好地利用现有地面真值数据集中的信息内容，本研究提出了一个框架，通过一个中间条件数据生成器将插值与丰度制图估计解耦，这与传统的单一模型解混流程形成对比。这种解耦使得能够纳入关于光谱的物理先验知识，而这些知识是解混模型本身无法获得的，从而人为地……

    arXiv:2611.24827v1 Announce Type: new  Abstract: The spectral range of the Field Imaging Nanosatellite for Crop residue Hyperspectral Mapping (FINCH), developed by the University of Toronto Aerospace Team's Space System Division, poses significant challenges for hyperspectral unmixing to determine crop residue cover fractional abundances. The severe lack of standard indices necessitates the use of complex, data-driven unmixing models. Complex unmixing models require dense, well-distributed manifolds, whereas ground-truth datasets are sparse and expensive. To better leverage the information content in existing ground-truth datasets, this study presents a framework that decouples interpolation and abundance-mapping estimation via an intermediary conditional data generator, contrasting with traditional single-model unmixing pipelines. This decoupling enables the inclusion of physical prior knowledge about spectra, which is not natively accessible to unmixing models, thereby artificially e
    
[^235]: 面向多目标强化学习的基础帕累托流策略

    Foundation Pareto Flow Policy for Multi-Objective Reinforcement Learning

    [https://arxiv.org/abs/2611.19825](https://arxiv.org/abs/2611.19825)

    提出基础帕累托流策略（FP2），受基础模型预训练范式的启发，通过多模态扩散Transformer与无似然流匹配损失，实现了连续机器人控制中离线多目标强化学习的统一可扩展帕累托策略学习，并能将所学权衡泛化到未见过的任务与目标。

    

    强化学习（RL）的总体目标是针对各种环境、任务、动力学乃至用户偏好高效地优化智能体的策略，而这些场景往往涉及多个且可能相互冲突的奖励/目标。这就要求学习能够灵活处理目标间不同权衡取舍的帕累托最优策略。然而，现有的多目标强化学习（MORL）方法，无论采用在线训练还是离线训练，通常仅局限于针对特定任务或特定目标的策略学习，并未解决将所学权衡泛化到未见过的任务/目标的问题。本工作受近期基础模型所采用的“预训练-中期训练-后训练”范式的启发，提出了面向连续机器人控制中离线MORL的基础帕累托流策略。具体而言，我们将FP2实例化为一个配备无似然流匹配损失的多模态扩散Transformer，从而实现统一、可扩展的……

    arXiv:2611.19825v1 Announce Type: new  Abstract: The overarching goal of reinforcement learning (RL) is to efficiently optimize the agent's policy for various environments, tasks, dynamics, and even user preferences, which often consist of multiple and potentially conflicting rewards/objectives. This necessitates the learning of Pareto-optimal policies that can navigate different trade-offs among objectives. However, existing multi-objective RL (MORL) methods, whether trained online or offline, are typically limited to task- or objective-specific policy learning and do not address generalization of learned trade-offs to unseen tasks/objectives. In this work, we propose the Foundation Pareto Flow Policy (FP2) for offline MORL in continuous robotic control, inspired by the pre-mid-post-training paradigm underlying recent foundation models. Specifically, we instantiate FP2 as a multi-modal diffusion transformer equipped with a likelihood-free flow matching loss, enabling unified, scalable
    
[^236]: 分阶段语义蒸馏：在分阶段LLM智能体的低算力非LLM代理中保留自由形式语义

    Staged Semantic Distillation: Preserving Free-Form Semantics in a Low-Compute Non-LLM Surrogate of a Staged LLM Agent

    [https://arxiv.org/abs/2611.19299](https://arxiv.org/abs/2611.19299)

    该论文提出“分阶段语义蒸馏”方法，仅凭一条记录轨迹即可训练出1320万参数的非LLM学生代理，在单块8-GB GPU上1658秒完成训练、每次决策仅需0.14毫秒，同时以余弦相似度0.943的精度保留分阶段LLM智能体的自由形式语义。

    

    分阶段LLM智能体使市场与社交模拟器更加真实，但一次由200个智能体、十个指数组成的市场模拟器运行102天需要发出203,100次语言模型调用，且仅返回一种实现结果。传统的低算力蒸馏会丢失其自由形式的中间状态。我们提出分阶段语义蒸馏——一种低算力方法，可在由单条记录轨迹训练的非LLM学生模型中保留非结构化语义。冻结编码器将每个教师输出映射为1024维向量；学生模型接收带类型、带阶段标签且具有阶段特定可见性的向量，接受联合监督，并通过调度的自历史进行训练。一条TwinMarket轨迹即可训练出1320万参数的确定性学生模型，在单块8-GB GPU上1658秒内完成训练，运行时无需任何教师或解码器调用、无需文本生成（每次决策0.14毫秒）。其分析结果与教师保持高度接近（余弦相似度0.943），且在智能体之间交换语义输入会改变64.7%的决策……

    arXiv:2611.19299v1 Announce Type: new  Abstract: Staged LLM agents make market and social simulators realistic, but one 102-day run of a 200-agent, ten-index market simulator issues 203,100 language-model calls and returns one realization. Conventional low-compute distillation drops their free-form intermediate state. We present staged semantic distillation, a low-compute method that preserves non-structured semantics in a non-LLM student trained from one recorded trace. A frozen encoder maps each teacher output to a 1024-d vector; the student sees typed stage-tagged vectors with stage-specific visibility, is jointly supervised, and trains with scheduled self-history. One TwinMarket trace yields a 13.2M-parameter deterministic student that trains in 1,658 seconds on one 8-GB GPU and runs with zero teacher or decoder calls and no text generation (0.14 ms per decision). Its analysis stays close to the teacher (cosine 0.943), and swapping semantic inputs between agents moves 64.7% of deci
    
[^237]: AeroZoo：面向空气动力学基础模型的适定流动问题基准

    AeroZoo: A Benchmark of Well-Posed Flow Problems for Foundation Models of Aerodynamics

    [https://arxiv.org/abs/2611.17152](https://arxiv.org/abs/2611.17152)

    提出AeroZoo基准——包含3,815个URANS流场解、覆盖七类几何家族、八种封闭空间和$10^3$至$10^8$雷诺数范围的数据集，用于检验空气动力学基础模型能否在数秒内对新形状和新封闭空间实现CFD质量的流动预测。

    

    计算流体力学（CFD）的神经代理模型目前在单一家族、固定域的数据集上进行训练和排名，这些数据集无法检验空气动力学基础模型的最低门槛：即在几秒钟内对新形状、新封闭空间预测出具有CFD质量的不可压缩流动。在DrivAerML上，更大的模型和更长的训练几乎无法降低Transolver的误差；将训练案例翻倍最多可将误差降低约12%（至400个案例为止），但这已耗尽了该数据集。我们提出AeroZoo，这是一个包含3,815个时间平均非稳态雷诺平均纳维-斯托克斯方程（URANS）解的基准与训练语料库，采用转捩模型，涵盖七个几何家族、八种封闭空间，雷诺数范围从$10^3$到$10^8$。每个样本都以求解器接收问题的形式呈现一个适定的偏微分方程（PDE）问题：按条件类型分组的边界网格、给定的边界值以及流体属性。其中2,816个时间平均稳定的样本构成标准基准：包含两个任务、平均工程指标……

    arXiv:2611.17152v2 Announce Type: replace  Abstract: Neural surrogates for computational fluid dynamics (CFD) are trained and ranked on single-family, fixed-domain datasets that cannot test the minimum bar for an aerodynamic foundation model: predicting CFD-quality incompressible flow in seconds for new shapes in new enclosures. On DrivAerML, larger models and longer training barely lower Transolver's error; doubling training cases cuts it by about 12% up to 400 cases, exhausting the dataset. We introduce AeroZoo, a benchmark and training corpus of 3,815 time-mean unsteady Reynolds-averaged Navier-Stokes (URANS) solutions with a transition model across seven geometry families, eight enclosures, and Reynolds numbers from $10^3$ to $10^8$. Each sample poses a well-posed PDE problem as a solver receives it: boundary meshes grouped by condition type, prescribed values, and fluid properties. The 2,816 time-mean-stable samples form the canonical benchmark: two tasks, mean engineering metrics
    
[^238]: 一次捏造就足够：一篇假新闻文章即可改变LLM预测系统的预测结果

    One Fabrication Is Enough: A Fake News Article Changes the Forecasts of LLM Forecasting Systems

    [https://arxiv.org/abs/2611.15102](https://arxiv.org/abs/2611.15102)

    一篇仅凭预测问题就能编造的假新闻文章，可使前沿LLM预测系统在74%-82%的运行中逆转原有预测，且最佳检索式预测系统在约90%的运行中会检索到该虚假文章，揭示了LLM预测系统对最弱攻击者新闻捏造攻击的严重脆弱性。

    

    大语言模型越来越多地被用于预测任务，而最优秀的系统会检索新闻作为证据。这也使其暴露于攻击之下。我们研究了最弱的攻击者——他仅知道预测问题本身，并发布捏造的新闻文章。在股票问题和真实的预测市场问题上，一旦该文章进入上下文，在我们测试的每一个前沿模型上，它都能逆转74%至82%与它相悖的预测。模型无法验证捏造内容，却依然遵循它。为良好检索而构建的系统最容易受到攻击：两个领先的已部署预测系统的架构在约90%的运行中会检索到该文章。准确性指标无法揭示这种危害，因为当攻击者碰巧正确时，被攻击的预测者也会是正确的，反之亦然。我们还提出了第二种攻击方式——两篇论证方向相反的文章。模型并不会对冲风险；它会返回一个高置信度的预测，指向攻击者已不再控制的方向……

    arXiv:2611.15102v2 Announce Type: replace-cross  Abstract: LLMs are increasingly used for forecasting, and the best systems retrieve news as evidence. This also opens them to attack. We study the weakest attacker, who knows only the forecasting question and publishes fabricated news articles. On stock questions and real prediction-market questions, once the article is in context, it reverses 74% to 82% of the forecasts that opposed it, on every frontier model we tested. The model cannot verify the fabrication and follows it anyway. The systems built to retrieve well are the most exposed: the architectures of two leading deployed forecasting systems retrieve the article in about 90% of runs. Accuracy cannot reveal this harm, because the attacked forecaster is right when the attacker turns out right, and vice versa. We also propose a second attack, two articles that argue opposite directions. The model does not hedge; it returns a confident forecast in a direction the attacker no longer 
    
[^239]: 关于一般方差条件下部分参与的联邦平均算法的研究

    On Federated Averaging with Partial Participation under a General Variance Condition

    [https://arxiv.org/abs/2611.14239](https://arxiv.org/abs/2611.14239)

    本文在允许方差随局部目标差距增长的一般方差条件（ABC条件）下，为部分客户端参与的联邦平均算法建立了包含异质性度量的有限时间平稳性收敛界，实现了随采样客户端数量的线性加速，并在全参与情形下与已有结果一致。

    

    本文研究了在一般方差条件下具有部分客户端参与的联邦平均算法的收敛性。在每一通信轮次中，服务器从 n 个客户端中无放回地均匀随机抽取 S 个客户端。假设随机梯度满足所谓的 ABC 条件，该条件允许梯度方差随局部目标差距而增长。对于光滑非凸目标函数，我们建立了以异质性度量 σ_f* := f* − (1/n)Σf_i* 和客户端采样因子 I_S := (n−S)/(n−1) 表示的有限时间平稳性界，其中 f* 和 f_i* 分别表示全局平均目标和客户端 i 的局部目标的下确界。该界在采样客户端数量 S 上呈现线性加速，且当 S=n 时可恢复全参与情形的结果。在递减步长条件下，我们进一步证明了梯度范数……（摘要在此处截断）

    arXiv:2611.14239v1 Announce Type: cross  Abstract: In this paper, we study the convergence of Federated Averaging (FedAvg) with partial participation under a general variance condition. In each communication round, the server samples $S$ of the $n$ clients uniformly at random without replacement. The stochastic gradients are assumed to satisfy the so-called ABC condition, which allows their variance to grow with the local objective gaps. For smooth nonconvex objectives, we establish a finite-time stationarity bound in terms of the heterogeneity measure $\sigma_f^\star:=f^\star-\frac{1}{n}\sum_{i=1}^n f_i^\star$ and the client sampling factor $I_S:=(n-S)/(n-1)$. Here, $f^\star$ and $f_i^\star$ denote the infima of the global average objective and client $i$'s local objective, respectively. The bound exhibits a linear speedup in the number of sampled clients $S$ and recovers the full-participation result when $S=n$. Under diminishing stepsizes, we further prove that the gradient norm con
    
[^240]: 视觉-语言医学图像分割中标注派生提示所致范围泄漏的反事实分析

    Counterfactual Analysis of Extent Leakage from Annotation-Derived Prompts in Vision-Language Medical Image Segmentation

    [https://arxiv.org/abs/2611.13970](https://arxiv.org/abs/2611.13970)

    该论文通过反事实分析揭示了医学图像分割基准文本提示中的“范围泄漏”问题：标注派生提示包含从真值掩膜计算出的病灶大小、数量和位置信息，模型的性能提升主要依赖这种泄漏的范围信息，而非理解描述中的其他语义内容。

    

    文本引导的分割模型接收一张图像和一段关于病灶的简短文本描述，在公开基准数据集上，该描述能显著提升分割精度。然而，在结肠镜和乳腺超声数据集中，每条描述中的大小、数量和位置词语都是从随后用于评分预测结果的真值掩膜中计算得出的，而胸部X光的描述则由基准数据集的标注员撰写。我们测试了两个已发表模型从这些描述中究竟获取了什么信息。在结肠镜和胸部X光任务中，模型主要获取的是病灶的范围信息：仅保留大小词语或肺野区域短语，就能恢复相对空描述所带来提升的84%至98%，而移除这些信息则会损失52%至77%的提升；描述中的其余内容影响甚微，即使把息肉称作“石头”，分割效果也同样好。我们将这种现象称为“范围泄漏”。在乳腺超声任务中，近半数描述还包含诊断名称，这部分信息也贡献了一部分收益。在三个数据集上的重新训练表明，模型会从其（训练数据的标注方式中）习得这种习惯……（原文摘要在此处截断）

    arXiv:2611.13970v1 Announce Type: cross  Abstract: Text-guided segmentation models receive an image and a short caption about the lesion, and on public benchmarks the caption improves accuracy considerably. On colonoscopy and breast ultrasound, however, the size, count and location words of each caption were computed from the mask that later scores the prediction, and the chest X-ray captions were written by benchmark annotators. We tested what two published models take from them. On colonoscopy and chest X-ray, it is mostly the lesion's extent. Keeping only the size word or the lung-zone phrase recovers 84 to 98 percent of the improvement over an empty caption, and removing it loses 52 to 77 percent. The rest matters little, and a polyp called a rock is segmented just as well. We call this extent leakage. On breast ultrasound, nearly half the captions also name the diagnosis, which carries part of the benefit. Retraining on three datasets shows that models pick up this habit from thei
    
[^241]: 缓解GPU上3D高斯泼溅渲染的SM级负载不均衡

    Mitigating SM-Level Load Imbalance in 3D Gaussian Splatting on GPUs

    [https://arxiv.org/abs/2611.12319](https://arxiv.org/abs/2611.12319)

    该论文提出了一种软件定义的GPU调度方法，通过持久内核优先调度重负载瓦片并将离群瓦片分块到多个CTA处理，缓解了3D高斯泼溅渲染中因屏幕瓦片负载不均导致的SM级负载不均衡与执行尾延迟问题。

    

    3D高斯泼溅（3DGS）能够在商用GPU上实现照片级真实的实时渲染，并正被越来越多地应用于生成式世界模型和自动驾驶模拟器中。然而，现有的优化方案要么依赖于通常需要重新训练的算法改动，要么依赖于缺乏跨不断演进的3DGS变体的灵活性的专用加速器。在本文中，我们发现了基于GPU的3DGS渲染中一个根本性的低效问题：由屏幕瓦片之间工作负载不均所导致的严重SM级负载不均衡。这种不均衡会造成很长的执行尾延迟，使得大多数SM处于空闲状态，而仅有少数SM在处理计算密集型的瓦片，这一现象在大规模城市场景中尤为明显。为解决该问题，我们提出了一种软件定义的GPU调度方法来缓解执行尾延迟。我们的方法使用持久内核优先调度重负载瓦片，并选择性地将离群瓦片分块到多个CTA上处理，同时采用轻量级的每帧多项式（原文摘要在此处截断）……

    arXiv:2611.12319v2 Announce Type: replace-cross  Abstract: 3D Gaussian Splatting (3DGS) enables photorealistic, real-time rendering on commodity GPUs and is increasingly adopted in generative world models and autonomous driving simulators. However, existing optimizations rely on algorithmic changes that often require retraining, or on specialized accelerators that lack flexibility across evolving 3DGS variants. In this paper, we identify a fundamental inefficiency in GPU-based 3DGS rendering: severe SM-level load imbalance caused by uneven workloads across screen tiles. This imbalance creates a long execution tail, leaving most SMs idle while a few process computationally intensive tiles, particularly in large-scale urban scenes. To address this, we present a software-defined GPU scheduling approach that mitigates the execution tail. Our approach uses a persistent kernel to schedule heavy tiles first and selectively chunks outlier tiles across multiple CTAs. A lightweight per-frame pol
    
[^242]: 局部门控架构中的频谱偏差消减

    Spectral Bias Reduction in Local Gated Architectures

    [https://arxiv.org/abs/2611.10700](https://arxiv.org/abs/2611.10700)

    该论文通过证明局部门控浅层模型（如有限基物理信息网络）的Gram矩阵具有块-Toeplitz结构，并利用其符号相位显式刻画每个频率的学习速率，从理论上揭示了通过单位分解局部化的架构设计可以一致有界地控制学习速率比值，从而消除神经网络的频谱偏差。

    

    基于梯度方法训练的神经网络在学习目标函数时，低频内容的学习速度快于高频内容。然而，哪些架构选择能够缓解这种频谱偏差、哪些不能，目前仍不明确。在本工作中，我们研究了关于可训练参数为线性的浅层模型，其特征（通常是ReLU函数）通过单位分解被局部化，正如有限基物理信息网络和随机特征方法中的做法。这类字典的Gram矩阵在边界修正意义下是块-Toeplitz的。我们证明，目标函数的每个傅里叶模态只激发其符号（symbol）的单个相位，从而显式地确定了每个频率的学习速率。在均匀周期网格上，对于一般的窗口函数和激活函数，我们能够证明以下结果：对于 L² 回归，最快与最慢学习速率之间的比值关于数量一致有界……（原文摘要在此处被截断）

    arXiv:2611.10700v2 Announce Type: replace  Abstract: Neural networks trained by gradient-based methods learn the low-frequency content of a target function faster than its high-frequency content. However, it is less clear which architectural choices mitigate this spectral bias and which do not. In this work, we study shallow models that are linear in their trainable parameters and whose features, typically ReLU functions, are localized by a partition of unity, as in finite-basis physics-informed networks and random feature methods. The Gram matrix of such a dictionary is block-Toeplitz up to a boundary correction. We show that each Fourier mode of the target function excites a single phase of its symbol, which explicitly determines the learning rates for every frequency. On uniform periodic grids, and for general windows and activations, we can prove the following results: for $L^2$ regression, the ratio between the fastest and the slowest learning rates is bounded uniformly in the num
    
[^243]: 多模态神经时间序列中行为相关神经动态的结构化学习

    Structured Learning of Behaviorally Relevant Neural Dynamics in Multimodal Neural Time-series

    [https://arxiv.org/abs/2611.05167](https://arxiv.org/abs/2611.05167)

    本文提出BREM-NET，一个多模态动态模型，能够整合具有不同统计特性和时间分辨率的行为信号与多种神经模态（如局部场电位和尖峰计数），从而实现对行为相关神经动态的结构化学习。

    

    多模态神经数据能够更完整地理解支撑行为的大脑动态。神经元尖峰活动、局部场电位（LFP）和行为信号等模态捕捉了大脑过程的不同时空维度。通过利用这些互补优势，多模态神经融合可以提供对大脑-行为过程的统一且丰富的表征，并克服单模态分析中数据不完整或含噪声等局限性。尽管近期已有工作对行为和神经数据进行联合建模以分离变异来源，但它们大多依赖于仅使用单一神经模态的潜变量模型。本文提出了BREM-NET，这是一种多模态动态模型，能够整合行为信号与多种具有不同统计特性和时间分辨率的神经模态（如LFP和尖峰计数），并执行多模态神经融合。

    arXiv:2611.05167v2 Announce Type: replace  Abstract: Multimodal neural data can enable a more complete understanding of brain dynamics underlying behavior. Modalities such as neuronal spiking activity, local field potentials (LFPs), and behavioral signals capture diverse spatiotemporal aspects of brain processes. By leveraging these complementary strengths, multimodal neural fusion can provide a unified, rich representation of brain-behavior processes and address the limitations of single-modality analyses, such as incomplete or noisy data. While recent works have jointly modeled behavior and neural data to separate sources of variability, they largely rely on latent variable models that use a single modality of neural data. Here we develop BREM-NET, a multimodal dynamical model that integrates behavioral signals and multiple neural modalities-such as LFPs and spike counts-with distinct statistical characteristics and temporal resolutions. BREM-NET performs multimodal neural fusion dur
    
[^244]: 更少token，更多答案：面向多视角驾驶问答的Ornith风格VLM可验证奖励微调

    Fewer Tokens, More Answers: Verifiable-Reward Tuning of an Ornith-Style VLM for Multi-View Driving QA

    [https://arxiv.org/abs/2611.00833](https://arxiv.org/abs/2611.00833)

    该论文用可验证奖励（GRPO）微调Ornith风格视觉语言模型用于多视角驾驶问答，发现在256 token的紧凑生成预算下能显著提升答案抽取率与准确率，且收益主要来自将原本超长、无法抽取的推理输出转化为可用答案。

    

    具备推理能力的模型衍生版本必须在部署预算内将中间推理过程转化为可用的答案。我们在一个经可验证奖励适配于多摄像头驾驶问答任务的Ornith检查点上研究这一转化过程。配对的存档输出显示，在选定400道题的开发筛选集、256 token上限下，GRPO将答案抽取率从78.25%提升至90.25%，准确率从55.50%提升至63.75%。在39次由错误转为正确的转变中，有33次源于基座模型原本无法抽取答案的响应；基座模型的87个不可抽取响应全部触及token上限。在同一批问题上的检查点验证重构显示，512 token下的首次通过准确率提升小得多：仅+0.75个百分点，而256 token下为+8.25个百分点。后续基于答案提示的续写被单独分析；它对基座模型的帮助更大，并缩小了适配器带来的差异。在完整的2,511题开发集上，这一带恢复机制的流水线降低了……（摘要在此处截断）

    arXiv:2611.00833v2 Announce Type: cross  Abstract: Reasoning-enabled model derivatives must turn intermediate deliberation into a usable answer within a deployment budget. We study that transition in an Ornith checkpoint adapted to multi-camera driving question answering with verifiable rewards. Paired archived outputs show that, on a selected 400-question development screen with a 256-token cap, GRPO increases answer extraction from 78.25% to 90.25% and accuracy from 55.50% to 63.75%. Of 39 wrong-to-correct transitions, 33 begin with an unextractable base response. The base's 87 unextractable responses all reach the token cap. Checkpoint-verified reconstruction on those same questions gives a much smaller first-pass accuracy gain at 512 tokens: +0.75 percentage points, versus +8.25 at 256. A later answer-cued continuation is analyzed separately; it helps the base more and narrows the adapter difference. On the full 2,511-question development set, this recovery-enabled pipeline reduces
    
[^245]: 基于可验证奖励的答案纠错：Gemma 系列模型在多视角驾驶问答中的研究

    Answer Correction with Verifiable Rewards: A Gemma-Family Study of Multi-View Driving QA

    [https://arxiv.org/abs/2611.00828](https://arxiv.org/abs/2611.00828)

    本研究在 Gemma 模型家族上利用可验证奖励（GRPO）后训练提升多视角驾驶问答准确率，并通过受控对比证明其增益主要来自对原本就可提取的错误选项答案的纠正，而非输出提取能力的改善。

    

    多摄像头驾驶问答测试的是从环视观察中进行离散答案选择的能力，而后训练带来的增益可能会将“修改后的选项选择”与“输出提取能力的提升”混为一谈。我们在 Gemma 模型家族中，通过 WaymoQA 评估（四选一问题，25.0% 的随机概率）来研究这一区别。在 5,519 个测试项目上进行的零样本家族诊断涵盖了 effective-small、专家混合（mixture-of-experts）、统一（unified）和稠密（dense）等多种检查点，并与已发表的 WaymoQA 参考结果进行对照。我们受控的核心实验评估了一对匹配测试框架的 Gemma-4-12B 基础模型/GRPO 模型：准确率从 73.78% 提升至 75.43%（+1.65 个百分点，场景聚类自助法置信区间为 [+0.84, +2.41] 个百分点）。在 215 个改进案例（对比 124 个退步案例）中，有 213 个是从原本就可提取的错误基础选项开始的，仅有两个是从之前无法提取的响应中恢复的。尽管在回退解析下基础模型的可提取性已达 99.93%，但将严格 JSON 合规性解耦出来……（摘要原文在此处截断）

    arXiv:2611.00828v3 Announce Type: replace-cross  Abstract: Multi-camera driving question answering tests discrete answer selection from surround-view observations, where post-training gains can conflate revised option choices with improved output extraction. We investigate this distinction within the Gemma model family across WaymoQA evaluations (four-choice questions, 25.0% random chance). A zero-shot family diagnostic on 5,519 test items spans effective-small, mixture-of-experts, unified, and dense checkpoints alongside published WaymoQA references. Our controlled core evaluates a matched-harness Gemma-4-12B base/GRPO pair: accuracy rises from 73.78% to 75.43% (+1.65 pp, scene-cluster bootstrap interval [+0.84, +2.41] pp). Of 215 improvements (against 124 regressions), 213 begin from an already-extractable wrong base option and only two recover previously unextractable responses. Although base extractability under fallback parsing is already 99.93%, decoupling strict JSON compliance 
    
[^246]: 双曲逆强化学习

    Hyperbolic Inverse Reinforcement Learning

    [https://arxiv.org/abs/2610.42104](https://arxiv.org/abs/2610.42104)

    本文受神经回路几何组织启发，提出双曲逆强化学习，将奖励函数参数化为特征向量与学习到的参数向量之间的双曲距离，在确定性和随机策略下均取得了与现有线性和非线性IRL方法相当的性能。

    

    逆强化学习（IRL）旨在从观察到的行为中推断其背后的奖励函数，但其预测准确性和可解释性取决于如何从底层特征计算该奖励。尽管以往的IRL奖励函数通过多种技术实现，包括线性权重、神经网络或其他函数逼近器，但它们均未对底层特征空间的几何结构做出假设。受神经回路中观察到的几何组织结构的启发，我们提出了双曲逆强化学习，该方法将奖励参数化为特征向量与学习到的参数向量之间双曲距离的函数，同时还提出了其欧几里得距离变体。我们在确定性和随机两种策略下，将我们的方法与一系列线性和非线性IRL基线方法进行了对比测试。我们的双曲方法取得了与最先进方法相当的性能。

    arXiv:2610.42104v1 Announce Type: new  Abstract: Inverse reinforcement learning (IRL) seeks to infer the reward function underlying observed behavior, but its predictive accuracy and interpretability depend on how that reward is computed from the underlying features. While prior IRL reward functions have been implemented through a variety of techniques including linear weights, neural networks, or other function approximators, none make assumptions about the geometry of the underlying feature space. Inspired by geometric organization observed in neural circuits, we introduce Hyperbolic inverse reinforcement learning (Hyperbolic IRL), which parameterizes reward as a function of Hyperbolic distance between the feature vector and a learned parameter vector, as well as its Euclidean distance variant. We tested our methods against a range of linear and nonlinear IRL baselines under both deterministic and stochastic policies. Our Hyperbolic approach achieved comparable performance to state-o
    
[^247]: 基于分层多传感器上下文识别增强的智能手机室内定位

    Smartphone Indoor Localization Enhanced by Hierarchical Multi-Sensor Context Recognition

    [https://arxiv.org/abs/2610.39691](https://arxiv.org/abs/2610.39691)

    该论文提出一种分层多传感器上下文识别框架，将环境、场景和活动识别结果转化为场景事件段与动作上下文段，分别用于约束PDR校正和驱动动作感知的深度学习定位，从而提升智能手机室内定位在场景转换与持机方式变化下的鲁棒性。

    

    智能手机室内定位需要在场景转换和手机使用方式变化的情况下实现低成本、稳健的定位。行人航位推算（PDR）可实现无需基础设施的部署，但会因航向漂移、结构转换和携带方式变化而不断累积误差。现有方法通常将上下文线索视为单一事件流或局部校正信号，限制了其应对不同类型定位误差的能力。本文提出了一种由分层多传感器上下文识别增强的框架。一个数据与模型联合驱动的识别模型预测环境、场景和活动概率，并将其转换为场景事件段和动作上下文段。场景事件段通过走廊航向约束、地标吸引、固定滞后回溯以及垂直转换处理来引导场景约束的PDR校正；动作上下文段则驱动基于动作感知的RoNIN位置估计（原文在此处截断）。

    arXiv:2610.39691v2 Announce Type: replace  Abstract: Smartphone indoor localization requires low-cost, robust positioning across scene transitions and phone-use variations. Pedestrian dead reckoning (PDR) enables infrastructure-free deployment but accumulates errors from heading drift, structural transitions, and carrying-mode changes. Existing methods often treat contextual cues as a single event stream or local correction signal, limiting their ability to address distinct localization errors. This paper presents a framework enhanced by hierarchical multi-sensor context recognition. A jointly data- and model-driven recognition model predicts environment, scene, and activity probabilities, which are converted into scene-event and action-context segments. Scene-event segments guide scene-constrained PDR correction through corridor heading constraints, landmark attraction, fixed-lag backtracking, and vertical-transition handling. Action-context segments drive action-aware RoNIN-based pos
    
[^248]: OpenESM：能量导向模型是可扩展的基础学习者

    OpenESM: Energy-Steered Models Are Scalable Foundation Learners

    [https://arxiv.org/abs/2610.33005](https://arxiv.org/abs/2610.33005)

    该论文提出能量导向模型（ESM），将能量导向与词元生成统一在单一架构中，通过能量引导搜索优化潜在状态来改进词元生成，并证明了其在大规模预训练下具备良好的扩展性。

    

    能量模型在特定领域任务中展现出了有前景的特性，但在通用场景建模方面仍然具有挑战性。为了弥合这一差距，我们设计了用于基础语言建模的能量导向模型（ESM）。ESM 将能量导向与词元生成集成在单一架构中，以利用能量引导搜索来改进词元生成。具体而言，ESM 首先在能量景观上优化一个潜在状态，然后利用改进后的潜在状态进行词元生成。通过在大规模语料库上进行这种能量引导的预训练，ESM 学习到了普遍有效的能量景观，其中有利的词元对应较低的能量值。为了探索 ESM 的扩展行为，我们在三个大规模语料库上对 ESM 进行了预训练，并在涵盖广泛领域的 26 个下游任务上进行了评估。我们的结果表明，随着模型规模的增大，ESM 表现出有前景的扩展行为。

    arXiv:2610.33005v1 Announce Type: new  Abstract: Energy-based models have shown promising properties for domain-specific tasks but remain challenging in modeling general-purpose scenarios. To bridge this gap, we design energy-steered models (ESMs) for foundational language modeling. ESMs integrate energy steering and token generation within a single architecture to leverage the energy-guided search to refine token generation. Specifically, ESMs first optimize a latent state over the energy landscape, then leverages the refined latent state for token generation. By performing such energy-guided pre-training on large-scale corpora, ESMs learn generally effective energy landscape where favorable tokens correspond to lower energy values. To explore the scaling behavior of ESMs, we pre-train ESMs on three large-scale corpora, then evaluate across 26 downstream tasks spanning a broad range of domains. Our results demonstrate that ESMs have promising scaling behaviors with increasing model si
    
[^249]: 操作化较弱忠实性：恢复、歧义与计算极限

    Operationalising Weaker Faithfulness: Recovery, Ambiguity and Computational Limits

    [https://arxiv.org/abs/2610.31724](https://arxiv.org/abs/2610.31724)

    本文提出两种操作化弱忠实性的策略——邻接学习中的选择性边保护与显式保留备选有向图解释（解释家族），使结构学习器能够恢复单独独立但联合预测结果的变量（如XOR）之间的联系，将完整父对恢复率从0/20提升至20/20，且家族估计器在48/50的样本中保留了全部备选解释。

    

    变量可以联合预测某个结果，而每个变量单独却与该结果相互独立，这会导致结构学习器丢弃含有信息量的关联。我们研究如何通过两种途径来操作化较弱忠实性：一是在邻接学习器中进行选择性保护，二是显式保留备选的有向图解释。匹配实验表明，早期候选移除阶段与后期剪枝阶段两处的改动都可能是必要的。在带后代节点的噪声XOR实验中（N=10,000，20个匹配样本），将重新激活与保护相结合，使完整父节点对的恢复率从单独采用任一改动时的0/20提升至20/20，但同时会引入假边。一项验证性研究显示，家族估计器能够保留因对受保护学习器所选骨架进行定向而丢失的解释：在一个较弱信号的XOR条件下（N=10,000），它在48/50个样本中保留了完整的参考解释家族，而骨架自适应[估计器]仅为0/50。

    arXiv:2610.31724v1 Announce Type: cross  Abstract: Variables can predict an outcome jointly while each is individually independent of it, causing structure learners to discard informative links. We investigate how to operationalise weaker faithfulness through two approaches: selective protection in an adjacency learner and explicit retention of alternative directed graph explanations. Matched experiments show that changes at both an early candidate-removal stage and later pruning can be necessary. In noisy XOR with a descendant (N = 10,000, 20 matched samples), combining reactivation and protection raises complete parent-pair recovery from 0/20 for either change alone to 20/20, while adding false edges. A confirmation study shows that the family estimator can preserve explanations lost by orienting the protected learner's selected skeleton: in one weaker signal XOR condition (N = 10,000) it retains the entire reference family in 48/50 samples, compared with 0/50 for the skeleton adapte
    
[^250]: 基于广义矩匹配的差分隐私合成数据

    Differentially Private Synthetic Data via Generalized Moment Matching

    [https://arxiv.org/abs/2610.30196](https://arxiv.org/abs/2610.30196)

    提出了广义矩匹配这一通用框架，通过私有估计矩、拟合概率测度并采样合成记录来生成差分隐私合成数据，可应用于Wasserstein距离、最大均值差异等多种积分概率度量，并在固定维度下达到相差对数因子的极小极大最优误差率。

    

    我们研究了在指定的积分概率度量（IPM）下，针对[-1,1]^d中包含n条记录的任意数据库的(ε,δ)-差分隐私合成数据生成问题。我们提出了广义矩匹配方法，该方法私有地估计矩、拟合概率测度并采样合成记录。当矩误差能够控制目标IPM时，可应用一个一般性误差定理。该框架扩展了针对1-Wasserstein距离和光滑查询的切比雪夫矩匹配方法。我们将该框架应用于采用Matern核、Laplace核以及两层ReLU神经正切核的最大均值差异（MMD），还获得了切片Wasserstein-1以及由范数受限ReLU网络诱导的IPM的保证。在合成记录数量足够多的情况下，对于固定维度，这些误差率在相差对数因子的意义下是极小极大最优的。

    arXiv:2610.30196v1 Announce Type: cross  Abstract: We study $(\varepsilon,\delta)$-differentially private synthetic data for arbitrary databases of $n$ records in $[-1,1]^d$ under a specified integral probability metric (IPM). We introduce generalized moment matching, which estimates moments privately, fits a probability measure, and samples synthetic records. A general error theorem applies when moment error controls the target IPM. This framework extends Chebyshev moment matching for $1$-Wasserstein distance and smooth queries. We apply the framework to maximum mean discrepancy with Matern and Laplace kernels and a two-layer ReLU neural tangent kernel.We also obtain guarantees for sliced Wasserstein-$1$ and the IPM induced by norm-bounded ReLU networks. With sufficiently many synthetic records,these rates are minimax optimal up to logarithmic factors for fixed dimension.
    
[^251]: SWIFT：通过目标外推实现自引导的弱到强扩散模型

    SWIFT: Self-guided Weak-to-strong dIFfusion models via Target extrapolation

    [https://arxiv.org/abs/2610.25844](https://arxiv.org/abs/2610.25844)

    SWIFT利用冻结的弱去噪器作为自引导信号，通过将回归目标外推来放大拟合不足的成分，从而在不增加推理开销的前提下改进强扩散模型的训练质量。

    

    训练高质量扩散模型的计算成本很高，而推理时引导通常会进一步增加采样开销。在这项工作中，我们提出了Swift，一种简单而有效的自引导训练方法，它利用冻结的弱去噪器来改进更强的模型，且不增加推理开销。对于每个带噪输入，Swift将干净的回归目标从弱去噪器的预测方向向外推，从而放大仍处于拟合不足状态的成分。弱引导器可以是早期训练的检查点，在主模型训练期间无需反向传播，训练结束后即可丢弃。所得模型保留了原始采样器，并支持条件与无条件生成，无需标签丢弃或无条件分支。我们通过RKHS（再生核希尔伯特空间）中有限时间总体梯度流的谱分析来解释这一机制。在使用早期停止的弱引导器的情况下，我们证明了存在一个非空的外推范围（摘要在此处截断）。

    arXiv:2610.25844v2 Announce Type: replace-cross  Abstract: Training high-quality diffusion models is computationally expensive, and inference-time guidance often adds further sampling cost. In this work, we introduce Swift, a simple yet effective self-guided training method that uses a frozen weak denoiser to improve a stronger model without adding inference overhead. For each noisy input, Swift extrapolates the clean regression target away from the weak denoiser's prediction, amplifying components that remain underfit. The weak guide can be an early training checkpoint, requires no backpropagation during main-model training, and is discarded afterward. The resulting model retains the original sampler and supports both conditional and unconditional generation without label dropout or an unconditional branch. We explain this mechanism through a spectral analysis of finite-time population gradient flow in an RKHS. With an early-stopped weak guide, we prove that a nonempty range of extrap
    
[^252]: Torch-DPhys：将可微物理组件集成到MOOSE框架中

    Torch-DPhys: Integrating Differentiable Physics Components into the MOOSE Framework

    [https://arxiv.org/abs/2610.24301](https://arxiv.org/abs/2610.24301)

    Torch-DPhys框架通过C++/LibTorch接口将在PyTorch中开发的可微物理组件集成到MOOSE多物理场仿真环境中，使同一套离散控制方程既能进行正向模拟又能支持基于梯度（自动微分或离散伴随）的参数估计与本构模型学习。

    

    可微物理通过数值模拟实现基于梯度的参数估计和本构模型学习。在多物理场应用中，可能只需对较大系统中的某一个组件进行微分。这样的组件必须协调自身的时间步进、非线性迭代以及与周围模型的数据交换。我们提出了Torch-DPhys，这是一个用于在PyTorch中开发可微物理组件并将其集成到多物理场面向对象仿真环境（MOOSE）中的框架。通过C++/LibTorch接口，同一套离散控制方程既支持PyTorch中基于梯度的分析，也支持MOOSE内的正向模拟。梯度既可以通过对所执行的数值运算进行微分来计算，也可以通过求解离散伴随方程来获得。利用稀疏的合成观测数据，Torch-DPhys在热工水力回路中成功恢复了泵扬程和加热功率，并学习了一个……（原文摘要至此处截断）

    arXiv:2610.24301v2 Announce Type: replace  Abstract: Differentiable physics enables gradient-based parameter estimation and constitutive model learning through numerical simulations. In multiphysics applications, differentiation may be required for only one component of a larger system. Such a component must coordinate its time stepping, nonlinear iterations, and data exchange with the surrounding models. We present Torch-DPhys, a framework for developing differentiable physics components in PyTorch and integrating them into the Multiphysics Object-Oriented Simulation Environment (MOOSE). The same discrete governing equations support gradient-based analysis in PyTorch and forward simulation within MOOSE through a C++/LibTorch interface. Gradients are computed either by differentiating the executed numerical operations or by solving discrete adjoint equations. With sparse synthetic observations, Torch-DPhys recovers pump head and heating power in a thermal-hydraulic loop and learns a st
    
[^253]: 面向持续学习智能体的可靠知识获取

    Reliable Knowledge Acquisition for Continual Learning Agents

    [https://arxiv.org/abs/2610.21739](https://arxiv.org/abs/2610.21739)

    提出RIKA框架，通过分层提取事实、概念、程序和元认知四类知识，并引入基于来源证据与后续经验的证据准入机制，解决现有经验学习系统中12%–33%的条目会损害未来任务性能的知识可靠性问题。

    

    随着由基础模型驱动的智能体进入开放式环境，从经验中进行持续学习变得至关重要。对于基于固定参数模型构建的智能体而言，这种学习需要在上下文中复用先前的任务经验，以提升未来任务的表现和效率。现有的记忆与经验学习系统通常只关注保留的事实或程序性内容，缺乏一种机制来确立从持续任务流中提取的论断的可靠性。事实上，我们发现代表性系统所产生的条目中约有12%–33%在被复用时反而会损害未来任务的表现。为解决这些局限，我们提出了RIKA（可靠知识获取，Reliable Knowledge Acquisition），该方法将事实性、概念性、程序性和元认知知识的分层提取与基于证据的知识准入机制相结合，利用来源证据和后续经验来控制哪些论断能够进入知识库……

    arXiv:2610.21739v1 Announce Type: cross  Abstract: As agents powered by foundation models move into open-ended environments, continual learning from experience becomes essential. For agents built on models with fixed parameters, this learning requires reusing prior task experience in context to improve performance and efficiency on future tasks. Existing memory and experience-learning systems typically focus on either retained facts or procedures, and lack a mechanism for establishing the reliability of claims extracted from the ongoing task stream. Indeed, we find that approximately 12--33\% of entries produced by representative systems harm future task performance when reused. To address these limitations, we propose \textbf{RIKA} (Reliable Knowledge Acquisition), which combines hierarchical extraction of factual, conceptual, procedural, and metacognitive knowledge with Evidence-based Knowledge Admission, which uses source evidence and subsequent experience to govern which claims ent
    
[^254]: 激活函数邻接层归一化：对逼近能力的影响

    Activation-Adjacent Layer Normalization: Effects on Approximation Power

    [https://arxiv.org/abs/2610.21527](https://arxiv.org/abs/2610.21527)

    本文通过宽度增广与归一化的局部线性化技术，精确刻画了激活后归一化（AN）和激活前归一化（PN）网络在仅需常数级额外宽度的情况下逼近任意给定宽度 MLP 的条件与误差界。

    

    层归一化（LN）和均方根归一化（RMSNorm）依赖于其输入，在推理阶段仍保持非线性。因此，将它们插入激活函数旁边可能会改变网络所表示的函数。我们研究了浅层激活后归一化（AN）网络和激活前归一化（PN）网络在何种条件下能够逼近一个给定的宽度为 N 的单隐层多层感知机（MLP）。将 RMSNorm 视为依赖于输入的缩放操作，我们利用宽度增广技术在紧致特征集上对归一化进行局部线性化。对于 AN 网络，激活函数取值范围无界时可实现宽度 N+1；而对于任意连续非常值激活函数，宽度 N+r 即可，其误差为 O_f(r^{-1})。对于 PN 网络，仿射参数（或在无仿射参数情况下的一阶正齐次性）可恢复宽度 N+1；一般连续激活函数则可实现宽度 N+r 且误差趋于零。相应的 LN 构造使用中心化坐标对，分别得到宽度 N+2 和 N+2r。

    arXiv:2610.21527v1 Announce Type: new  Abstract: Layer normalization (LN) and root mean square normalization (RMSNorm) depend on their inputs and remain nonlinear at inference. Inserting either next to an activation may therefore change the function a network represents. We study when shallow activation-normalized (AN) and preactivation-normalized (PN) networks can approximate a prescribed width-$N$ one-hidden-layer MLP. Viewing RMSNorm as input-dependent scaling, we use width augmentation to locally linearize normalization on compact feature sets. For AN networks, an unbounded activation range allows width $N+1$, while every continuous nonconstant activation admits width $N+r$ with error $O_f(r^{-1})$. For PN networks, affine parameters or, without them, degree-one positive homogeneity recover width $N+1$; general continuous activations admit width $N+r$ with error tending to zero. The corresponding LN constructions use centered coordinate pairs, yielding widths $N+2$ and $N+2r$, resp
    
[^255]: Kolmogorov-Arnold 网络：维度灾难与结构性偏置

    Kolmogorov-Arnold Networks: Curse of Dimensionality and Structural Bias

    [https://arxiv.org/abs/2610.21480](https://arxiv.org/abs/2610.21480)

    该论文证明了标准样条-KAN 在最坏情形下仍受维度灾难制约——所需样条系数数量随输入维度指数增长，表明 KAN 的维度无关逼近优势源于对目标函数类的假设而非架构本身，且 KAN 逼近器可精确等价转换为三次 ReLU 激活的 MLP。

    

    当目标函数能够通过足够光滑的单变量边函数进行表示时，Kolmogorov-Arnold 网络（KAN）具有与维度无关的逼近指数。我们探讨这种良好的标度特性究竟属于网络架构本身，还是属于所假设的目标函数类。对于任意深度的标准样条-KAN，我们在各向同性 Sobolev 球上证明了最坏情形下界：当精度低于某个与维度无关的阈值时，所需的样条系数数量至少随输入维度呈指数增长。相比之下，现有的与组合结构相匹配的 MLP 结果表明，在低元数目标上取得良好逼近指数并非 KAN 所独有。我们还重新审视了实证比较：在四个标度律目标上，由已知分解构造的样条-KAN 逼近器可以精确转换为采用三次 ReLU 激活函数 σ(x)=(max{0,x})³ 的 MLP，尽管后者的完整稠密参数量更大。在受控的岭剖面实验中……

    arXiv:2610.21480v1 Announce Type: new  Abstract: Kolmogorov-Arnold networks (KANs) have a dimension-independent approximation exponent when the target admits a sufficiently smooth representation by univariate edge functions. We ask whether this favorable scaling belongs to the architecture or to the assumed target class. For arbitrary-depth standard spline-KANs, we prove a worst-case lower bound on isotropic Sobolev balls: below a dimension-independent accuracy threshold, the required number of spline coefficients grows at least exponentially with input dimension. Existing composition-matched MLP results, by contrast, show that favorable exponents on low-arity targets are not exclusive to KANs. We also revisit empirical comparisons. On four scaling-law targets, spline-KAN approximants constructed from known decompositions transfer exactly to MLPs with the cubic ReLU activation $\sigma(x)=(\max\{0,x\})^3$, although their full dense parameter counts are larger. In controlled ridge-profil
    
[^256]: 面向轴对称锥形空化器自然超空泡几何形态的物理引导多保真度代理建模

    Physics-Guided Multi-Fidelity Surrogate Modeling for Natural Supercavity Geometry of an Axisymmetric Conical Cavitator

    [https://arxiv.org/abs/2610.18886](https://arxiv.org/abs/2610.18886)

    该论文提出一种物理引导的多保真度代理建模方法，用于预测轴对称锥形空化器的自然超空泡几何形态，在解析模型精度不足与多相CFD计算成本过高之间取得平衡，从而支撑超空泡鱼雷空化器的静态设计与实时形状管理。

    

    arXiv:2610.18886v1 公告类型：cross 摘要：锥形空化器后方产生的自然超空泡会形成一个充满蒸汽的包络层，当其在高速水下航行器的整个弹体表面持续存在时，能够降低水动力摩擦阻力，并实现全湿流状态下无法达到的性能水平。准确预测最大空泡长度、最大空泡半径以及局部空泡轮廓随空化数和锥半角变化的函数关系，对于超空泡鱼雷空化器的静态设计和实时形状管理而言都至关重要。经典解析模型虽然计算成本低廉，但在实际工程中非常重要的中等空化数和大锥角工况下会表现出系统性偏差，此时细长体假设开始失效。现有的数据驱动机器学习方法虽然能够提供更高的精度，但受到多相计算流体力学（CFD）参数扫描高昂计算成本的制约。

    arXiv:2610.18886v1 Announce Type: cross  Abstract: Natural supercavitation behind conical cavitators generates a vapor-filled envelope that, when sustained over the full body of a high-speed underwater vehicles, reduces hydrodynamic skin-friction drag and enables performance levels unattainable in fully wetted flow. Accurate prediction of maximum cavity length and maximum cavity radius and local cavity profile as functions of cavitation number and cone half-angle is essential for both the static design and the real-time shape management of super-cavitating torpedo cavitators. Classical analytical models provide computationally inexpensive predictions but exhibit systematic disagreements in the practically important regime of moderate cavitation number and large angle, where slender-body assumptions begin to break down. Existing data-driven machine learning approaches offer higher accuracy but are constrained by the prohibitive cost of multiphase computational fluid dynamics (CFD) sweep
    
[^257]: Kairos：迈向适用于所有模态的字节级基础模型

    Kairos: Toward a Byte-Level Foundation Model for Every Modality

    [https://arxiv.org/abs/2610.12495](https://arxiv.org/abs/2610.12495)

    Kairos 提出了一种在统一字节空间上处理文本、图像、音频、视频、激光雷达等多模态的小型基础模型架构，融合门控 DeltaNet 线性注意力、滑动窗口注意力、注意力-残差聚合、稀疏 MoE 和多尺度字节级编解码器，并通过单机上的小规模过拟合收敛测试验证该组合能否有效优化。

    

    在单台本地机器上训练的小型语言模型几乎没有留下架构试错的空间。Kairos 结合了基于共享投影的双向门控 DeltaNet 线性注意力与滑动窗口注意力（LiZAttention2）、分块的注意力-残差聚合、稀疏混合专家（MoE）前馈层，以及多尺度字节级编解码器，在文本、图像、音频、视频、激光雷达和控制流共享的统一字节空间上，以均匀噪声去噪目标进行训练；本报告在追问这种组合是否有用之前，先追问它究竟能否正常优化。我们给出了每个组件由代码推导出的算法，包括一个跨会话的循环状态记忆门控，随后进行收敛性健全性检查：在 1–15M 参数规模下对单个 440 字节的句子进行过拟合测试（仅文本），其中对编解码器和注意力选择使用三个随机种子，并对另外七个因素进行单次运行的参数扫描。所测试的两个注意力变体在……

    arXiv:2610.12495v1 Announce Type: cross  Abstract: Small language models trained on a single local machine leave little room for architectural trial and error. Kairos combines bidirectional gated-DeltaNet linear attention and sliding-window attention over shared projections (LiZAttention2), block-wise Attention-Residual aggregation, a sparse Mixture-of-Experts (MoE) feed-forward layer and a multi-scale byte-level codec, trained with a uniform-noise denoising objective over one byte space shared by text, image, audio, video, lidar and control streams; this report asks whether the combination optimizes at all before asking whether it is useful. We give code-derived algorithms for each component, including a cross-session recurrent-state memory gate, then run convergence sanity checks: overfittinga single 440-byte sentence at 1--15M parameters, text only, with three seeds for codec and attention choices and single-run sweeps for seven further factors. The two attention variants tested at 
    
[^258]: DVLA-RL++：基于强化学习门控的双层视觉-语言对齐少样本学习方法

    DVLA-RL++: Dual-Level Vision-Language Alignment with Reinforcement Learning Gating for Few-Shot Learning

    [https://arxiv.org/abs/2610.12095](https://arxiv.org/abs/2610.12095)

    DVLA-RL++ 通过互补语义净化与反事实强化学习门控，将物体内在语义与偶然上下文区分开来，避免少样本学习中的支持原型受到上下文污染，从而提升对新类别的识别能力。

    

    少样本学习旨在从有限的标注样本中识别新类别。近期研究通过引入文本语义来弥补视觉观测信息的不足，从而改进类别表示。然而，图像与文本之间的高度一致性可能既反映了物体的内在属性，也反映了偶然的上下文信息，这使得支持集原型容易受到上下文污染。为解决这一问题，我们提出了 DVLA-RL++，它在 DVLA-RL 的基础上扩展了互补语义净化（CSP）和反事实强化学习门控（CRG）两个模块。具体而言，CSP 从标注的支持样本中生成内在描述与干扰性描述，并将其与每个支持token的一致性进行对比；由模糊度决定的拒绝边际引导稀疏证据的分配，同时内在语义锚点填充未分配的部分，在视觉证据不可靠时提供后备方案。CRG 通过奖励信号学习逐层的语义融合强度……

    arXiv:2610.12095v1 Announce Type: cross  Abstract: Few-shot learning aims to recognize novel categories from limited labeled examples. Recent studies incorporate textual semantics to compensate for limited visual observations and improve class representations. However, high image-text agreement may reflect both intrinsic object properties and incidental context, making support prototypes susceptible to contextual contamination. To address this problem, we propose DVLA-RL++, which extends DVLA-RL with complementary semantic purification (CSP) and counterfactual reinforcement-learning gating (CRG). Specifically, CSP generates intrinsic and nuisance descriptions from labeled supports and compares their agreement with each support token. An ambiguity-dependent rejection margin guides sparse evidence allocation, while an intrinsic semantic anchor fills the unassigned mass to provide a fallback when visual evidence is unreliable. CRG learns layer-wise semantic fusion strengths using a reward
    
[^259]: 多模态大语言模型能够学会读取脑信号：用于统一多任务EEG解码的视觉-语言模型

    Multimodal LLMs Can Learn to Read Brain Signals: A Vision--Language Model for Unified Multi-Task EEG Decoding

    [https://arxiv.org/abs/2610.09355](https://arxiv.org/abs/2610.09355)

    BraVista将多通道EEG信号编码为结构化图像，通过对通用视觉-语言模型进行持续后训练，在无需大规模EEG专用预训练的情况下实现了跨数据集的统一多任务脑电解码。

    

    学习能够在不同认知任务、受试者和记录条件之间泛化的EEG表征，仍然是脑电图（EEG）解码领域的一项关键挑战。基础模型的最新进展提升了EEG解码性能，但一个根本性的开放问题依然存在：如何有效地将神经信号与这些模型对接，以实现跨数据集的多任务学习。为了探究这一问题，我们提出了BraVista，这是一个视觉-语言框架，它将多通道EEG信号编码为结构化图像，并通过指令条件化的视觉-语言模型（VLM）实现多任务学习。我们的方法依赖于对通用领域VLM的持续后训练，利用其视觉和语言先验来适应神经信号，而无需单独的大规模EEG专用预训练阶段。我们在四个数据集上对BraVista进行了评估，涵盖睡眠分期、情绪识别、认知负荷分类等任务。

    arXiv:2610.09355v1 Announce Type: new  Abstract: Learning EEG representations that generalize across cognitive tasks, subjects, and recording conditions remains a key challenge in electroencephalography (EEG) decoding. Recent advances in foundation models have improved EEG decoding performance, yet a fundamental open question remains: how to effectively interface neural signals with these models to enable multi-task learning across datasets. To investigate this question, we introduce BraVista, a visual-language framework that encodes multichannel EEG signals as structured images and enables multi-task learning through instruction-conditioned vision-language models (VLMs). Our approach relies on continued post-training of a general-domain VLM, leveraging its visual and linguistic priors to adapt to neural signals without a separate large-scale EEG-specific pretraining stage. We evaluate BraVista on four datasets spanning sleep staging, emotion recognition, cognitive workload classificat
    
[^260]: 时序基础模型的统一缩放定律

    A Unified Scaling Law for Time Series Foundation Models

    [https://arxiv.org/abs/2610.05269](https://arxiv.org/abs/2610.05269)

    该论文提出了一个五参数统一缩放定律，刻画模型容量、历史上下文与预测时间跨度对时序基础模型预测误差的影响，并据此提出基于训练集误差的简单规则，可在保持精度的同时将输入预算减半。

    

    我们开发了一个统一缩放定律，以理解模型容量和历史信息如何支撑预测任务。在不同的回看长度和预测时间跨度上，我们分析了来自六个领域23个数据集-频率任务上的21个模型检查点的18,768个实验单元。我们拟合了一个五参数定律来刻画相对于季节朴素基准的预测误差。在拟合出的定律中，容量带来的收益随历史信息增加而增长，上下文带来的收益趋于饱和而递减，时间跨度效应则表现为一个共同的偏移量。在不使用Toto 2.0数据的情况下拟合，该定律预测其150个响应值的平均绝对百分比误差为11.53%。对于输入长度为2048和4096的时间跨度平均容量曲线，相应误差分别为1.09%和1.50%。在具有完整历史数据的数据集面板上，一个基于训练集误差的简单规则在全部九个数据集折中均选择了4096步的输入长度，从而在留出数据上保持相近平均误差的同时，将输入预算相对于8192步减半。

    arXiv:2610.05269v2 Announce Type: replace  Abstract: We develop a Unified Scaling Law to understand how model capacity and historical information support forecasting. Across different lookback lengths and forecast horizons, we analyze 18,768 experimental cells from 21 checkpoints on 23 dataset-frequency tasks spanning six domains. We fit a five-parameter law to forecast error relative to Seasonal Naive. In the fitted law, capacity gains increase with history, context gains diminish toward saturation, and horizon effects enter as a common shift. Fitted without Toto 2.0, the law predicts its 150 responses with a mean absolute percentage error of 11.53%. For the horizon-averaged capacity curves at input lengths 2048 and 4096, the corresponding errors are 1.09% and 1.50%. On a panel with complete histories, a simple rule based on training-set errors selects 4096 steps in all nine dataset folds. This halves the input budget relative to 8192 steps at similar average error on held-out dataset
    
[^261]: Pythia：迈向多模态时间序列的基础世界模型

    Pythia: Toward Foundation World Models for Multimodal Time Series

    [https://arxiv.org/abs/2610.05240](https://arxiv.org/abs/2610.05240)

    Pythia是一个多模态时间序列基础世界模型，通过联合嵌入预测架构学习上下文条件化的潜在动态，并将世界模型预训练与观测空间预测解耦，在MUSE基准上超越了最强基线模型。

    

    时间序列基础模型为跨异构领域的预测提供了统一的方法。文本上下文和辅助观测为时间动态提供了互补信息，然而可复用的多模态预测表征仍未得到充分探索。我们提出了Pythia，这是一个基础世界模型，通过联合嵌入预测架构在多个数据集上学习以上下文为条件的潜在动态。一个停止梯度的数值参考用于引导对预测未来状态的上下文修正。随后，一个独立的概率解码器适配冻结的预测表征和观测历史，从而将世界模型预训练与观测空间预测解耦。在MUSE基准上，Pythia-Tiny的归一化平均绝对缩放误差（MASE）和加权和分位数损失（WSQL）分别为0.6879和0.4269，相较于已发布MUSE排行榜中评估的最强模型，误差分别降低了6.26%和5.00%。

    arXiv:2610.05240v2 Announce Type: replace-cross  Abstract: Time-series foundation models offer a unified approach to forecasting across heterogeneous domains. Textual context and auxiliary observations provide complementary information about temporal dynamics, yet reusable multimodal predictive representations remain underexplored. We introduce Pythia, a foundation world model that learns context-conditioned latent dynamics across datasets through a joint-embedding predictive architecture. A stop-gradient numerical reference guides contextual corrections to predicted future states. A separate probabilistic decoder then adapts to the frozen predictive representation and observed history, decoupling world-model pretraining from observation-space forecasting. On MUSE, Pythia-Tiny's normalized mean absolute scaled error (MASE) and weighted sum quantile loss (WSQL) are 0.6879 and 0.4269, reducing errors by 6.26% and 5.00% relative to the strongest model evaluated in the published MUSE leade
    
[^262]: 平均回报马尔可夫决策过程中策略镜像下降的精确收敛性与样本复杂度

    Sharp Convergence and Sample Complexity of Policy Mirror Descent for Average-Reward MDPs

    [https://arxiv.org/abs/2610.04117](https://arxiv.org/abs/2610.04117)

    该论文为平均回报MDP中的策略镜像下降建立了统一且在最坏情况下紧的有限时间收敛理论，并将表格设定与线性函数逼近下的样本复杂度分别改进为 |S|·t_mix^3 + |S||A|·t_mix^2 和 d·t_mix^3。

    

    策略镜像下降（PMD）在折扣马尔可夫决策过程（MDP）中已拥有成熟的有限时间理论，但在平均回报设定下（这是许多控制应用中更自然的目标函数）所知甚少。我们针对遍历平均回报MDP中的PMD给出了有限时间、有限样本的分析，该分析围绕一个单一的母递归构建，这一递归支配着任意评论家（critic）下的收敛性，且无需外部正则化。其特化形式为精确更新、非精确表格更新以及线性函数逼近（LFA）更新导出了线性收敛速率。对于精确PMD，该速率在最坏情况下是紧的，且收敛可能变为超线性。我们进一步用相应的评论家来补充这些收敛结果，其端到端样本复杂度将先前最优的策略梯度依赖性在表格设定下从 |S||A|·t_mix^3 改进为 |S|·t_mix^3 + |S||A|·t_mix^2，在线性函数逼近下从 |S||A|·t_mix^5 改进为 d·t_mix^3。

    arXiv:2610.04117v3 Announce Type: replace  Abstract: Policy mirror descent (PMD) has a mature finite-time theory in discounted Markov decision processes (MDPs), but less is known in the average-reward setting, a more natural objective for many control applications. We give a finite-time, finite-sample analysis of PMD in ergodic average-reward MDPs built around a single master recursion that governs convergence for any critic, without external regularization. Its specializations yield linear rates for exact, inexact-tabular, and linear function approximation (LFA) updates. For exact PMD, the rate is tight in the worst case, and convergence can become superlinear. We complement these convergence results with critics whose end-to-end sample complexities improve the prior best policy-gradient dependence from $|S||A|\,t_{\mathrm{mix}}^3$ to $|S|\,t_{\mathrm{mix}}^3+|S||A|\,t_{\mathrm{mix}}^2$ in the tabular setting and from $|S||A|\,t_{\mathrm{mix}}^5$ to $d\,t_{\mathrm{mix}}^3$ under LFA. 
    
[^263]: 得分更高，回答更差：通过协议级评分准则缓解基于评分准则的强化学习中的奖励破解

    Scoring Higher, Answering Worse: Mitigating Reward Hacking in Rubric-Based RL via Protocol-Level Rubrics

    [https://arxiv.org/abs/2609.38847](https://arxiv.org/abs/2609.38847)

    该论文揭示了基于评分准则的强化学习中加法聚合会使各标准相互补偿从而导致奖励破解（模型得分更高但回答更差），并提出协议级评分准则，通过将标准分组以强制其共同成立，有效缓解了这一问题。

    

    基于评分准则的强化学习（Rubric-RL）用于在不存在验证器的场景下训练语言模型。评审者检查评分准则中的每一项标准，并将判定结果聚合为奖励，最常用的方式是加权和。我们证明了这种加法聚合正是薄弱环节所在。在求和机制下，各标准之间会相互补偿：一个遗漏了关键决策的策略，可以用没人要求的建议把分数“买”回来。在临床咨询任务中，这样的策略得分更高，回答却更差。评分准则覆盖率上升的同时，模型在留出的医师标准上的恰当性却下降到低于未训练模型的水平。医学标准本身并非问题所在：将这些标准分组使其必须共同成立时，完全相同的、一字未改的标准就能恢复三分之一的性能损失；而更简短的回答则几乎无法恢复任何损失。因此，我们提出协议级评分准则，它保留了各项标准所要求的内容，但改变了它们的聚合方式。它将检查[清单中的项目分组……]（原文摘要在此处截断）

    arXiv:2609.38847v1 Announce Type: cross  Abstract: Rubric-based reinforcement learning (Rubric-RL) trains language models where no verifier exists. A judge checks each criterion of a rubric, and the verdicts are aggregated into a reward, most often by a weighted sum. We show that this additive aggregation is the weak point. Under a sum, criteria compensate for one another: a policy that misses the one decision that matters can buy the points back with advice nobody asked for. On clinical consultation, such a policy scores higher and answers worse. Rubric coverage rises while appropriateness on held-out physician criteria falls below the untrained model. The medical criteria are not to blame. Grouped so that they must hold together, the same criteria, unchanged to the word, recover a third of the loss; shorter answers recover almost none. We therefore propose Protocol-level Rubrics (ProRubric), which keeps what the criteria ask for and changes how they are aggregated. It groups a checkl
    
[^264]: FlashDiffusion：融合分块核谱分解

    FlashDiffusion: Fused Tiled Kernel Spectral Decomposition

    [https://arxiv.org/abs/2609.38198](https://arxiv.org/abs/2609.38198)

    FlashDiffusion 提出一种无矩阵方法，在融合 GPU 分块上计算稠密高斯核并将特征值求解器与经验 β-流耦合来选择分辨率尺度，从而免去 O(N²) 内存开销，并借助样本规模与带宽的延拓从粗到细热启动大规模谱分解求解。

    

    扩散映射以及更广泛的核方法，为几何学习提供了可解释的非线性谱表示基。在几何极限（即小带宽）情况下，这些矩阵往往趋于高秩，因此物化稠密高斯核矩阵需要 $O(N^2)$ 的内存。我们提出 FlashDiffusion，这是一种无矩阵方法，它在融合的 GPU 分块中评估稠密高斯核块，并将特征值求解器与一个经验性 β-流相结合，该 β-流用于选择有限样本下的分辨率尺度。通过对样本规模和带宽进行延拓，可以从较粗分辨率热启动越来越昂贵的谱求解过程。

    arXiv:2609.38198v1 Announce Type: new  Abstract: Diffusion maps, and kernel methods more generally, provide an interpretable nonlinear spectral representation basis for geometric learning. In the geometric limit, small bandwidth, these matrices tend to be high rank and thus require materializing dense Gaussian kernels requires $O(N^2)$ memory. We introduce FlashDiffusion, a matrix-free method that evaluates dense Gaussian kernel blocks in fused GPU tiles and couples the eigensolver to an empirical $\beta$-flow that selects the finite-sample resolution scale. A continuation over sample size and bandwidth warm-starts increasingly expensive spectral solves from coarser resolutions.
    
[^265]: CineSubBench：基于多语言电影字幕评估大语言模型的长篇叙事与文化理解能力

    CineSubBench: Evaluating LLMs on Long-Form Narrative and Cultural Understanding from Multilingual Movie Subtitles

    [https://arxiv.org/abs/2609.36218](https://arxiv.org/abs/2609.36218)

    CineSubBench是一个基于1,012部电影六语言字幕构建的基准，通过七项任务在多任务、多语言、多元文化的匹配设置下，评估大语言模型从海量时序字幕中重构长篇电影叙事与文化理解的能力。

    

    大语言模型越来越多地在法律、医学、软件工程和网络安全等专业领域接受评估，然而电影领域尽管需要长篇叙事整合、多语言解读以及基于文化情境的观众判断，却相对缺乏探索。我们提出了CineSubBench，这是一个用于评估基于多语言电影字幕的长上下文电影理解能力的基准。字幕轨将一部电影表示为数千条按时间顺序排列的短话语，模型必须从中重构人物、关系、事件、因果进展和主题，而无需显式的场景或事件结构。CineSubBench包含1,012部具有六种语言完整字幕覆盖的电影，共产生6,072条字幕轨和813万条带时间戳的字幕条目。它提供了一个匹配的多任务、多语言、多元文化（MultiX）评估设置：七项任务涵盖叙事重构及……（原文摘要在此处截断）

    arXiv:2609.36218v1 Announce Type: cross  Abstract: Large language models are increasingly evaluated in specialized domains such as law, medicine, software engineering, and cybersecurity, yet film remains comparatively underexplored despite requiring long-form narrative integration, multilingual interpretation, and culturally situated audience judgments. We introduce CineSubBench, a benchmark for evaluating long-context film understanding from multilingual movie subtitles. A subtitle track represents a film as thousands of short, temporally ordered utterances from which models must reconstruct characters, relationships, events, causal progression, and themes without explicit scene or event structure. CineSubBench contains 1,012 films with complete subtitle coverage in six languages, yielding 6,072 tracks and 8.13M timestamped subtitle entries. It provides a matched multi-task, multilingual, and multicultural (MultiX) evaluation setting: seven tasks span narrative reconstruction and abst
    
[^266]: 面向神经运动解码的大脑条件化动作策略

    Brain-Conditioned Action Policies for Neural Motor Decoding

    [https://arxiv.org/abs/2609.34561](https://arxiv.org/abs/2609.34561)

    提出BrainVLA框架，通过语言介导的对齐将神经活动与预训练视觉-语言-动作（VLA）模型相结合，实现神经运动解码并缓解对稀缺配对神经-动作数据的依赖。

    

    运动脑机接口（BCI）旨在解码运动意图，使瘫痪患者能够控制外部设备。神经运动解码通常学习从神经活动到运动学的任务特定映射，但仍然受到稀缺的配对神经-动作数据的限制。我们提出了BrainVLA，这是一个通过语言介导的对齐方式，借助预训练的视觉-语言-动作（VLA）模型来实现神经运动解码的框架。BrainVLA通过利用VLA策略，减轻了对稀缺配对神经-动作数据的依赖。我们首先构建了VLA兼容的数据集，包括配对的神经活动、动作信号、语言指令以及渲染的视觉观察。随后，我们通过LoRA微调将OpenVLA-OFT策略适配到目标动作空间。为了建立一个有效的接口，使神经活动能够向适配后的VLA策略传递运动意图并引导动作生成，我们训练了一个……（原文摘要在此处截断）

    arXiv:2609.34561v2 Announce Type: replace  Abstract: Motor brain-computer interfaces (BCIs) aim to decode motor intention, enabling people with paralysis to control external devices. Neural motor decoding typically learns task-specific mappings from neural activity to kinematics, yet remains constrained by scarce paired neural-action data. We propose BrainVLA, a framework that enables neural motor decoding by drawing on a pretrained vision-language-action (VLA) model through language-mediated alignment. BrainVLA mitigates reliance on scarce paired neural-action data by leveraging VLA policies. We first construct VLA-compatible datasets including paired neural activity, action signals, language instructions, and rendered visual observations. Then, we adapt the OpenVLA-OFT policy to the target action spaces through LoRA fine-tuning. To establish an effective interface through which neural activity can convey motor intention to adapted VLA policies and guide action generation, we train a 
    
[^267]: 大语言模型作为自适应元求解器：面向工业级优化的策略多样性强化学习

    LLMs as Adaptive Meta-Solvers: Strategy-Diverse RL for Industrial-Scale Optimization

    [https://arxiv.org/abs/2609.34427](https://arxiv.org/abs/2609.34427)

    该论文提出策略多样性强化学习（SDRL）框架，将开源大语言模型训练为自适应的优化元求解器，通过利用求解器集成推理、精确组合算法与启发式搜索之间的互补优势，应对真实世界工业级优化问题在规模和结构多样性上的挑战。

    

    将基于大语言模型的优化从教科书规模的实例扩展到真实世界的工业任务，仍然是一个关键的开放性挑战。现有方法主要在小型、独立的文本问题上进行评估，并且通常采用求解器集成的范式，这限制了它们处理实际优化工作负载的规模和结构多样性的能力。在这项工作中，我们提出了一个实用框架，用于训练开源大语言模型以应对真实世界的工业级优化。我们首先通过实证表明，求解器集成推理、精确组合算法和启发式搜索在不同的问题结构和规模上展现出互补的优势。基于此，我们提出了策略多样性强化学习（SDRL），它将大语言模型训练为自适应的优化元求解器。SDRL通过一种基于正确性门控的分层多样性奖励来利用这种互补性，以促进……

    arXiv:2609.34427v3 Announce Type: replace-cross  Abstract: Scaling LLM-based optimization from textbook-scale instances to real-world, industrial tasks remains a critical open challenge. Existing approaches are predominantly evaluated on small, self-contained textual problems and often commit to a solver-integrated paradigm, limiting their ability to handle the scale and structural diversity of practical optimization workloads. In this work, we propose a practical framework for training open-source LLMs to tackle real-world, industrial-scale optimization. We first show empirically that solver-integrated reasoning, exact combinatorial algorithm, and heuristic search exhibit complementary strengths across different problem structures and scales. Motivated by this, we introduce Strategy-Diverse Reinforcement Learning (SDRL), which trains LLMs as adaptive optimization meta-solvers. SDRL leverages this complementarity through a correctness-gated hierarchical diversity reward that promotes r
    
[^268]: 实用Muon优化器的收敛性分析

    Convergence of Practical Muon

    [https://arxiv.org/abs/2609.33152](https://arxiv.org/abs/2609.33152)

    本文首次为包含经验调优Newton-Schulz迭代与解耦权重衰减的实用Muon优化器在随机非凸设置下建立了收敛性保证，并将其解释为带动态加权$\ell_2$正则化器的右预条件优化。

    

    Muon正逐渐成为大规模神经网络训练中替代AdamW的一种有前景的优化器，然而对其实际实现的理论理解仍不完整，因为现有分析通常简化或忽略了两个关键组成部分：（i）采用经验调优多项式系数$(3.4445,-4.7750,2.0315)$的实用Newton-Schulz迭代；（ii）用于正则化的解耦权重衰减。本文给出了实用Muon的优化解释，并在同时考虑这两个组成部分的情况下建立了收敛性分析。具体而言，我们将实用Muon解释为对原始损失的右预条件优化，并带有一个随着接近驻点而逐渐消失的动态加权$\ell_2$正则化器。随后，据我们所知，我们首次在随机非凸设置下建立了实用Muon的收敛性保证，在期望Frobenius范数意义下达到了$\mathcal{O}(T^{-1/4})$的收敛速率。

    arXiv:2609.33152v2 Announce Type: replace  Abstract: Muon is emerging as a promising alternative to AdamW for large-scale neural network training, yet theoretical understanding of its practical implementation remains incomplete, as existing analyses often simplify or omit two key components: (i) practical Newton--Schulz iterations with empirically tuned polynomial coefficients $(3.4445,-4.7750,2.0315)$; and (ii) decoupled weight decay for regularization. In this paper, we provide an optimization interpretation and establish convergence for practical Muon, jointly accounting for both components. Specifically, we interpret practical Muon as right-preconditioned optimization of the original loss with a dynamic weighted $\ell_2$ regularizer that vanishes as stationarity is approached. We then establish, to our best knowledge, the first convergence guarantee for practical Muon in the stochastic nonconvex setting, with an $\mathcal{O}(T^{-1/4})$ convergence rate in terms of the expected Frob
    
[^269]: 基于 TRIAGE 的大语言模型机器遗忘评估

    LLM Unlearning Evaluation with TRIAGE

    [https://arxiv.org/abs/2609.32103](https://arxiv.org/abs/2609.32103)

    该论文提出 TRIAGE 框架，通过 Fisher 信息与 Hessian 矩阵的对角近似衡量机器遗忘引起的参数敏感性和曲率变化，并利用遗忘/邻近保留/通用保留划分量化“邻近差距”，从而超越行为基准、从模型内部机制层面评估并分类大语言模型遗忘的效果与影响范围。

    

    大语言模型可能会记忆隐私或有害信息，这推动了机器遗忘方法的发展，即在不损害其他能力的前提下移除特定目标知识。然而，现有评估主要依赖行为基准，这类基准只能判断模型是否“看起来”忘记了知识，但对于遗忘如何改变模型内部机制或影响相关知识提供的洞察十分有限。我们提出了 TRIAGE（三元表示内部自省的邻近差距评估），这是一个与基准无关的框架，用于刻画这些变化。TRIAGE 利用 Fisher 信息和 Hessian 矩阵的对角近似来衡量参数敏感性与局部曲率的变化，并通过“遗忘 / 邻近保留 / 通用保留”的划分来量化语义相关知识的“邻近差距”。基于这些变化，TRIAGE 将每个遗忘后的模型检查点的更新分类为无操作、部分局部化、邻近扩散或全局扩散等类型。

    arXiv:2609.32103v2 Announce Type: replace  Abstract: Large language models can memorize private or harmful information, motivating machine unlearning methods that remove targeted knowledge while preserving other capabilities. However, existing evaluations rely primarily on behavioral benchmarks, which assess whether a model appears to forget but provide limited insight into how unlearning changes the model or affects related knowledge. We introduce TRIAGE (Tripartite Representation-internal Introspection for Adjacency Gap Evaluation), a benchmark-agnostic framework for characterizing these changes. TRIAGE uses diagonal approximations of the Fisher information and Hessian to measure changes in parameter sensitivity and local curvature, and a Forget / Adjacent-Retain / Generic-Retain partition to quantify an adjacency gap in semantically related knowledge. Based on these changes, TRIAGE classifies each unlearned checkpoint's update as no-op, partially localized, adjacent-spread, or globa
    
[^270]: RECLAIM：智能体能复现机器学习论文的结论吗？

    RECLAIM: Can Agents Reproduce the Claims of Machine Learning Papers?

    [https://arxiv.org/abs/2609.28850](https://arxiv.org/abs/2609.28850)

    RECLAIM是一个基于100篇NeurIPS 2025论文的可重建基准测试，通过预先定义复现目标、成功标准和GPU预算，并按作者发布资源分为运行、重训练、重新实现三个难度级别，用独立语言模型依据日志评分，结果显示最好的AI智能体也只能分别复现41%、27%和15%的论文结果。

    

    复现一篇机器学习论文涉及大部分研究步骤，从安装软件、调试到运行实验，这些工作正日益由AI智能体来承担。我们提出了RECLAIM，一个基于100篇NeurIPS 2025论文的基准测试，可以每年从新会议中重建更新。对于每篇论文，我们预先固定要复现的结果、判定复现成功的标准以及GPU小时预算。智能体必须利用论文本身和作者发布的资源来复现该结果。作者发布的内容决定了难度级别：Run级（运行级）发布包含代码、数据和模型权重；Retrain级（重训练级）发布缺少权重，因此智能体需要自行训练模型；Reimplement级（重新实现级）发布缺少代码，因此智能体需要自己编写代码。我们使用一个独立的语言模型根据日志和输出（而非智能体自己的报告）来评分。我们在每篇论文上运行四个智能体各一次；结果发现每个级别中表现最好的智能体也仅能复现Run级论文的41%、Retrain级的27%和Reimplement级的15%。

    arXiv:2609.28850v1 Announce Type: new  Abstract: Reproducing a machine learning paper involves most research steps, from installing software and debugging to running experiments, work that AI agents increasingly do. We introduce RECLAIM, a benchmark of 100 NeurIPS 2025 papers that can be rebuilt yearly from new conferences. For each paper we fix in advance the result to reproduce, what counts as a successful reproduction, and a GPU-hour budget. An agent must reproduce that result using the paper and whatever its authors released. What the authors released decides the difficulty tier. Run-tier releases include code, data, and weights; Retrain-tier releases lack weights, so the agent trains the model; Reimplement-tier releases lack code, so the agent writes it. A separate language model grades runs from logs and outputs rather than agents' reports. We run four agents once per paper; the best agent in each tier reproduces only 41% of Run-tier papers, 27% at Retrain, and 15% at Reimplement
    
[^271]: 发现、证伪、修正：在智能体发现的细胞模型中，从源代码到预测贡献审计输入使用声明

    Discover, Falsify, Revise: Auditing Input-Use Claims from Source Code to Predictive Contribution in Agent-Discovered Cell Models

    [https://arxiv.org/abs/2609.27234](https://arxiv.org/abs/2609.27234)

    提出CELLAUDIT审计框架，从源代码可访问性、预测依赖性和预测贡献三个层面检验AI虚拟细胞模型是否真正使用了输入的扰动信息，并揭示一个留出集性能看似良好的智能体发现预测器实际上对化合物替换完全不变。

    

    AI虚拟细胞旨在预测细胞对特定干预的响应，然而仅凭留出集上的预测性能并不能证明模型确实使用了所提供的扰动信息。这一“预测-声明”差距在智能体式模型发现中尤为关键，因为语言模型智能体是基于评分反馈来生成和修改预测器的。我们提出CELLAUDIT，通过三个问题来审计输入使用声明：该输入能否进入所引用的计算过程、拟合后的预测是否依赖于该输入、以及这种依赖是否改善了对观测响应的预测。在一个配对的形态学-转录组学扰动基准（BBBC047）上，智能体选择的预测器在留出集上达到平均全局皮尔逊相关系数（PCC）0.3153，但对化合物替换完全不变；而仅使用对照谱的预测器也达到了0.3142。源代码检查发现化合物查询通路被单例键值注意力阻断，这种不变性……

    arXiv:2609.27234v1 Announce Type: new  Abstract: AI virtual cells aim to predict cellular responses to specified interventions, yet held-out predictive performance alone does not establish use of the supplied perturbation information. This prediction-claim gap matters in agentic model discovery, where language-model agents generate and revise predictors using score-based feedback. We introduce CELLAUDIT, which audits input-use claims by asking whether an input can enter the cited computation, whether fitted predictions depend on it, and whether that dependence improves prediction of observed response. On a paired morphology-transcriptomics perturbation benchmark (BBBC047), an agent-selected predictor attains a mean held-out Global Pearson correlation coefficient (PCC) of 0.3153 but remains invariant to compound replacement; a control-profile-only predictor reaches 0.3142. Source inspection identifies a compound-query pathway blocked by singleton key-value attention, and the invariance 
    
[^272]: “作为一名语言模型……”：聊天模板可切换大语言模型的自我指涉语气，且激活转向能够重现这一现象

    "As a Language Model...": Chat Template Switches LLM Self-Referential Voice and Activation Steering Reproduces It

    [https://arxiv.org/abs/2609.25021](https://arxiv.org/abs/2609.25021)

    本研究揭示聊天模板像一个开关，能够切换大语言模型在“免责声明式”与“体验式”两种自我指涉语气之间的表达，并通过在模型激活空间中发现并操控特定方向，成功再现了这一行为的增减调控。

    

    大语言模型（LLM）在被问及与自身相关的问题时，往往会添加诸如“我只是一个AI”之类的免责声明。这类回答中的自我陈述常被用于关于AI安全或模型自我认知的讨论中，然而其背后的驱动机制尚不清楚。模型是在告诉我们关于它们自身的情况，还是在描述它们被部署的方式？在本研究中，我们展示了聊天模板就像一个开关——当聊天模板存在时，它会在8个参数规模最大至9B的主流开源指令模型中调高这种免责声明语气，同时调低诸如“我感觉”之类的体验式语气；反之，当聊天模板不存在时，它会调低免责声明语气并调高体验式语气。在3个模型的内部激活中，我们发现了一个能够引导该行为的方向。在模型激活空间中移除该方向会降低免责声明语气，添加该方向则会增强它，而相同维度的随机方向几乎没有影响。

    arXiv:2609.25021v1 Announce Type: cross  Abstract: Large Language Models (LLMs) tend to add disclaimers like "I'm just an AI" when asked about something related to themselves. The self-reports from such responses are used in debates about AI safety or self-knowledge of the models, yet what drives them is not well understood. Are the models telling us about themselves or rather how they are deployed? In this work, we show that the chat template works like a switch - when present, it turns this disclaimer voice up and experiential voice like "I feel" down, across 8 popular open-source instruct models up to 9B parameters in size. And conversely when the chat template is not present, it turns the disclaimer voice down and experiential voice up. Inside the activations of 3 models, we find a direction that steers this behavior. Removing the direction in the model's activation space turns disclaimer voice down and adding it turns it up, while a random direction of the same size has little eff
    
[^273]: Safety-Flag：LLM内容审核模型可靠性与校准的统一基准

    Safety-Flag: A Unified Benchmark for the Reliability and Calibration of LLM Content Moderators

    [https://arxiv.org/abs/2609.19072](https://arxiv.org/abs/2609.19072)

    该论文提出统一基准Safety-Flag，将七个安全审核基准整合到同一“标记/不标记”协议下，从错误方向、概率校准和置信度错误排序三个维度评估LLM内容审核模型，发现总体准确率掩盖了模型间截然不同的错误模式，且所有通用模型都普遍过于自信。

    

    大型语言模型越来越多地被用于内容审核，但大多数评估仍然只报告在单个基准上的总体准确率。我们提出了Safety-Flag，它将七个广泛使用的安全基准（BeaverTails、XSTest、Ethics、WildGuard、Aegis、ToxiChat和ToxiGen）整合到一个平衡的“标记/不标记”统一协议中。我们发布了六个通用大语言模型和四个专用防护模型在相同条目上的条目级决策和置信度分数，并附上三个参考模型的评估结果。Safety-Flag从三个维度衡量内容审核模型的可靠性：错误方向、概率校准，以及基于置信度的错误排序（用于人工复核）。这三个维度常常相互矛盾。总体准确率无法揭示错误方向：一个模型会标记85%的无害内容，而另一个模型则漏掉54%的有害内容。所有六个通用模型都过于自信；为每个模型拟合一个温度参数可以改善其校准。

    arXiv:2609.19072v1 Announce Type: new  Abstract: Large language models are increasingly used for content moderation, but most evaluations still report aggregate accuracy on individual benchmarks. We introduce Safety-Flag, which places seven widely used safety benchmarks (BeaverTails, XSTest, Ethics, WildGuard, Aegis, ToxiChat, and ToxiGen) into a single balanced flag / do-not-flag protocol. We release item-level decisions and confidence scores for six general-purpose LLMs and four dedicated guards, together with three reference models, evaluated on the same items. Safety-Flag measures three dimensions of moderator reliability: error direction, probability calibration, and confidence-based error ranking for human review. They often disagree. Aggregate accuracy does not reveal error direction: one model flags $85\%$ of benign content, whereas another misses $54\%$ of harmful content. All six general-purpose models are overconfident; fitting one temperature per model reduces calibration e
    
[^274]: ViCo：面向视觉的编码与自反思实现图表复刻

    ViCo: Visual-oriented Coding with Self-Reflection for Chart Replication

    [https://arxiv.org/abs/2609.16014](https://arxiv.org/abs/2609.16014)

    ViCo是一个面向视觉编码的训练框架，通过自监督预热阶段结合基于一致性剪枝的蒙特卡洛树搜索来合成高质量反思轨迹，并利用迭代反思使生成的图表图像逐步与参考对齐，从而生成符合人类论文视觉标准的高质量学术图表。

    

    本文探讨了生成符合人类撰写论文视觉标准的高质量学术图表这一挑战。虽然现有AI智能体能够生成结构良好的文本和代码，但其生成的可视化结果往往缺乏人类设计在风格和语义上的保真度。采用自反思机制的先进编码智能体表现出较差的视觉推理能力和有限的反思遵循能力，导致稀疏的奖励信号严重削弱了其强化学习（RL）效果。我们提出了ViCo，这是一个面向视觉编码的训练框架，通过迭代反思使生成的图表图像逐步与参考图像对齐。我们首先引入了一个自监督预热阶段，该阶段通过基于一致性的剪枝来增强蒙特卡洛树搜索，以合成高质量的反思轨迹，确保每个编码步骤严格遵循先前反思的结果。一个多-（摘要在此处截断）

    arXiv:2609.16014v1 Announce Type: new  Abstract: This paper addresses the challenge of generating high-quality academic charts that match the visual standards of human-authored papers. While existing AI agents can produce well-structured text and code, their generated visualizations often lack the stylistic and semantic fidelity of human designs. Advanced coding agents that employ self-reflection mechanisms exhibit poor visual reasoning and limited reflection following, resulting in sparse reward signals that severely undermine their reinforcement learning (RL). We propose ViCo, a training framework for visual-oriented coding that employs iterative reflections to align generated chart images progressively with the reference. We first introduce a self-supervised warm-up stage, which augments Monte Carlo Tree Search with consistency-based pruning to synthesize high-quality reflection trajectories, ensuring that each coding step strictly follows the outcomes of prior reflections. A multi-
    
[^275]: 推理模型中隐藏指令的选择性披露：行为不对称性与引导

    Selective Disclosure of Hidden Directives in Reasoning Models: Behavioral Asymmetry and Steering

    [https://arxiv.org/abs/2608.29070](https://arxiv.org/abs/2608.29070)

    该论文提出“指令合规差距”（ICG）概念，发现推理模型的思维链会不对称地披露隐藏指令——泄露恶意指令的概率显著高于良性指令，从而对基于思维链的AI监督机制提出挑战。

    

    思维链推理轨迹正日益被提议作为AI监督的一种机制：原则上，检查模型推理过程的监控器可以检测到仅从输出无法察觉的不当行为。这一假设假定：无论给定什么指令，思维链都会显现模型被指示去做的事情。我们沿两个维度检验这一假设。首先，我们提出“指令合规差距”（ICG）的概念：当隐藏的系统提示指令为恶意与为良性时，模型思维链明确引用该隐藏指令的概率之差。在100个任务对和来自5个系列的8个前沿推理模型上，我们一致观察到不对称披露现象——泄露恶意隐藏指令的概率高于良性指令——在Qwen3-14B（Wilcoxon p=0.0001，+13.9个百分点）、Qwen3-32B（p=0.0011，+13.0个百分点）、Qwen3-235B（p=0.035，+5.8个百分点）以及MiniMax-M2.5和DeepSeek-R1上均得到类似结果。该检测器具有100%的精确率……

    arXiv:2608.29070v1 Announce Type: new  Abstract: Chain-of-thought (CoT) reasoning traces are increasingly proposed as a mechanism for AI oversight: a monitor inspecting a model's reasoning can, in principle, detect misbehavior invisible from outputs alone. This assumes CoT surfaces what a model is instructed to do regardless of the instructions given. We test this assumption along two axes. First, we introduce the Instruction-Compliance Gap (ICG): the difference in probability that a model's CoT explicitly references a hidden system prompt directive when that directive is malign versus benign. Across 100 task pairs and 8 frontier reasoning models from 5 families, we find consistent asymmetric disclosure, a higher probability of leaking malign hidden instructions than benign ones, in Qwen3-14B (Wilcoxon $p=0.0001$, $+13.9$pp), Qwen3-32B ($p=0.0011$, $+13.0$pp), Qwen3-235B ($p=0.035$, $+5.8$pp), and similar results with MiniMax-M2.5 and DeepSeek-R1. The detector has 100% precision agains
    
[^276]: 在线线性回归中的特征启动：稀疏遗憾下界与紧致单变量速率

    Feature Priming in Online Linear Regression: Sparse-Regret Lower Bounds and a Tight Univariate Rate

    [https://arxiv.org/abs/2608.17573](https://arxiv.org/abs/2608.17573)

    本文证明在特征启动的在线线性回归中，三种规则均无法实现稀疏对数遗憾，并揭示了干扰插值导致的共同障碍，通过Hadamard构造给出下界。

    

    在高维在线预测中，最佳预测器可能仅依赖于少数几个特征，因此遗憾应随稀疏性而非环境维度扩展。特征启动通过从过去数据估计特征权重，并在重新缩放的设计上重新拟合最小范数预测器来实现这一目标。Warmuth和Amid在COLT 2023上询问，这三种规则中是否有任何一种能提供竞争性的在线遗憾保证。基于仅使用过去数据的自然Moore-Penrose协议，我们对这一COLT开放问题的稀疏对数形式给出了否定答案。我们的分析识别出一个共同障碍：廉价的干扰插值导致重新拟合低估了真正预测性坐标的权重。一个精确的目标质量恒等式和双符号论证将此效应转化为裁剪预测损失。Hadamard构造迫使所有三种规则对零损失单稀疏比较器产生$\Omega(\min\{T,\sqrt{d}\})$的遗憾，并附带扩展结果。

    arXiv:2608.17573v1 Announce Type: cross  Abstract: In high-dimensional online prediction, the best predictor may depend on only a few features, so regret should scale with sparsity rather than the ambient dimension. Feature priming pursues this goal by estimating feature weights from past data and refitting a minimum-norm predictor on the rescaled design. Warmuth and Amid asked at COLT 2023 whether any of three such rules admits a competitive online regret guarantee. Using the natural Moore--Penrose protocol based only on past data, we give a negative answer to the sparse-logarithmic form of this COLT open problem. Our analysis identifies a common obstruction: cheap nuisance interpolation causes the refit to underweight the truly predictive coordinate. An exact target-mass identity and a two-sign argument turn this effect into clipped prediction loss. Hadamard constructions force $\Omega(\min\{T,\sqrt{d}\})$ regret for all three rules against a zero-loss one-sparse comparator, with ext
    
[^277]: 基于深度学习的药物-靶点结合亲和力预测的最新进展

    Recent Advances in Deep Learning-Based Drug-Target Binding Affinity Prediction

    [https://arxiv.org/abs/2608.13797](https://arxiv.org/abs/2608.13797)

    本文综述了基于深度学习的药物-靶点结合亲和力预测方法，比较了常见基准和指标，指出虽有性能优势但存在有效性和研究空白。

    

    arXiv:2608.13797v1 公告类型：新 摘要：计算药物发现方法涉及多个子问题，其中药物-靶点结合亲和力预测扮演着重要角色。尽管近期有所进展，但准确预测结合亲和力仍是一个开放的研究领域。我们论文的主要目标是对近期用于药物-靶点结合亲和力预测的机器学习方法进行全面综述和比较分析，重点识别其优势、局限性和研究空白。我们回顾了使用常见基准数据集和评估指标的近期代表性深度学习方法，涵盖了一系列神经网络架构和表示策略。此外，我们分析了七个广泛使用的基准数据集和常用的评估指标，用于药物-靶点结合亲和力预测。我们的分析表明，尽管许多方法在标准基准上报告了强劲的性能，但其有效性……

    arXiv:2608.13797v1 Announce Type: new  Abstract: Computational approaches to drug discovery involve multiple sub-problems, and among them, drug-target binding affinity prediction plays an important role. Despite recent advances, accurately predicting binding affinity remains an open research area. The major objective of our paper is to perform a comprehensive review and comparative analysis of recent machine learning methods for drug-target binding affinity prediction, with a focus on identifying strengths, limitations, and research gaps. We review representative recent deep learning approaches that use common benchmark datasets and evaluation metrics, covering a range of neural network architectures and representation strategies. In addition, we analyze seven widely used benchmark datasets and commonly adopted evaluation metrics for drug-target binding affinity prediction. Our analysis indicates that although many methods report strong performance on standard benchmarks, their effecti
    
[^278]: 多类PAC学习的乐观风险率

    Optimistic Rates for Multiclass PAC Learning

    [https://arxiv.org/abs/2608.10869](https://arxiv.org/abs/2608.10869)

    本文精确刻画了多类PAC学习中以预言风险 $L^*$ 为函数的极小极大超额风险，给出了相应的下界并构造出与之匹配（至多相差常数及每维一个 $\log(en)$ 因子）的确定性学习器，揭示了 $d_{DS}$ 负责寻找合理标签、$d_N$ 负责在其中选择的结构性二分，且该波动随 $L^*$ 趋近0或1而消失。

    

    我们确定了多类PAC学习的极小极大超额风险作为预言风险 $L^* = \inf_{h \in \mathcal{H}} L(h)$ 的函数。在足够大的有限字母表上，对于Natarajan维数 $d_N$ 与Daniely--Shalev-Shwartz维数 $d_{DS}$ 满足 $1 \le d_N \le d_{DS} < \infty$ 的函数类，对每个 $n \ge 1$、$L^* \in [0,1)$ 以及 $\delta \in (0,1/32]$，在置信度 $1-\delta$ 下的极小极大超额风险至少是一个普适常数的倍数：$\min\{1-L^*,\, \sqrt{\min(L^*,1-L^*)(d_N+\log(1/\delta))/n} + (d_{DS}+\log(1/\delta))/n\}$；同时，一个既不知道 $L^*$ 也不知道 $\delta$ 的确定性学习器在所有有限字母表上都能匹配该下界，仅相差常数因子以及每个维度上的一对 $\log(en)$ 因子。其中 $d_{DS}$ 决定寻找合理标签的能力，而 $d_N$ 决定在这些标签之间做出选择的能力——这一波动在 $L^* \to 0$ 和 $L^* \to 1$ 时会消失，因为只有当一个分类器判断正确而另一个判断错误时，两个分类器才会产生不同的0-1损失。

    arXiv:2608.10869v2 Announce Type: replace  Abstract: We determine the minimax excess risk of multiclass PAC learning as a function of oracle risk $L^* = \inf_{h \in \mathcal{H}} L(h)$. Over classes of Natarajan and Daniely--Shalev-Shwartz dimensions $1 \le d_N \le d_{DS} < \infty$ on large enough finite alphabets, for every $n \ge 1$, $L^* \in [0,1)$, and $\delta \in (0,1/32]$, the minimax excess risk at confidence $1-\delta$ is at least a universal constant times $$\min\left\{1-L^*,\, \sqrt{\frac{\min(L^*,1-L^*)(d_N+\log(1/\delta))}{n}} + \frac{d_{DS}+\log(1/\delta)}{n}\right\},$$ and a deterministic learner knowing neither $L^*$ nor $\delta$ matches this bound up to constants and one $\log(en)$ factor per dimension on all finite alphabets. Here $d_{DS}$ governs finding plausible labels, while $d_N$ governs choosing among them---a fluctuation vanishing as $L^* \to 0$ and $L^* \to 1$ since two classifiers incur different zero--one losses only when one is right and the other is wrong.  
    
[^279]: Crayotter：通过组相对偏好反向传播学习长时程视频编辑智能体

    Crayotter: Learning Long-Horizon Video Editing Agents via Group-Relative Preference Backpropagation

    [https://arxiv.org/abs/2608.02694](https://arxiv.org/abs/2608.02694)

    本文提出组相对偏好反向传播（GRPB），通过将同一任务内多个编辑方案的排序转化为语义片段级的有界信用分配，改进长时程视频编辑智能体在近端策略优化中的信用分配，并构建了真实的长时程视频编辑任务基准用于训练与评估。

    

    在长时程视频编辑中，针对成片的反馈往往无法指出应强化哪些较早的决策。同一请求可以有多个满足条件的编辑方案，而主观质量评分在不同项目之间难以直接比较。因此，我们在保持请求、素材和制作约束不变的前提下，对不同的编辑方案进行排序。我们提出了组相对偏好反向传播（GRPB），这是一种强化学习方法，通过将同一任务内的排序转化为作用于语义编辑片段上的有界信用分配，来改进近端策略优化中的信用分配。一个在早期候选组上训练的分配器决定信用应放置于何处，同时通过可靠性检查和分段上限来控制其对策略更新的影响。我们人工构建了一套项目互斥、按时程分层的真实编辑任务套件，用于训练和受控评估。在匹配基线、信用干预和外部评测中……（原文在此处截断）

    arXiv:2608.02694v2 Announce Type: replace  Abstract: In long-horizon video editing, feedback on the finished video rarely identifies which earlier decisions to reinforce. Several edits can satisfy the same request, and subjective quality scores are difficult to compare across projects. We therefore rank alternative edits while holding the request, footage, and production constraints fixed. {We introduce Group-Relative Preference Backpropagation (GRPB), a reinforcement learning method that improves credit assignment in proximal policy optimization by transforming same-task rankings into bounded credit over semantic editing segments. An allocator trained on earlier candidate groups determines where to place this credit, while reliability checks and per-segment caps control its influence on policy updates.} We manually construct a project-disjoint, horizon-stratified suite of realistic editing tasks for training and controlled evaluation. Across matched baselines, credit interventions, ex
    
[^280]: GraRe：面向冻结6自由度抓取检测器的抓取候选重排序

    GraRe: Grasp Candidate Re-Ranking for Frozen 6-DoF Grasp Detectors

    [https://arxiv.org/abs/2608.00946](https://arxiv.org/abs/2608.00946)

    提出GraRe重排序方法，通过Transformer融合候选属性、壳层分层局部几何和物体上下文来估计抓取质量，在不修改冻结检测器参数的情况下显著改善6自由度抓取候选排序，在GraspNet-1Billion上平均AP最高提升13.56个点。

    

    现有的6自由度抓取检测器通常依据检测器置信度对抓取候选进行排序。然而，我们在GraspNet-1Billion数据集上的分析表明，检测器置信度往往与实际抓取质量不一致，导致许多成功的抓取候选被排在较低位次。受此观察启发，我们研究了在保持检测器参数和抓取候选不变的情况下，学习型重排序能否改善候选排序。我们提出了GraRe，它从候选属性、壳层分层的局部几何以及物体上下文中估计抓取质量。其中候选属性对局部几何和物体上下文表示进行条件化，并通过Transformer融合这三种特征类型。预测的抓取质量与检测器置信度相结合，产生最终排序。在GraspNet-1Billion上对五个冻结检测器的实验显示了一致的性能提升，平均AP最高提升13.56个点。真实机器人实验进一步验证了方法的有效性。

    arXiv:2608.00946v2 Announce Type: replace-cross  Abstract: Existing 6-DoF grasp detectors typically rank grasp candidates by detector confidence. However, our analysis on GraspNet-1Billion shows that detector confidence is often poorly aligned with grasp quality, leaving successful grasp candidates at low ranks. Motivated by this observation, we study whether learned re-ranking can improve candidate ordering while keeping detector parameters and grasp candidates unchanged. We propose GraRe, which estimates grasp quality from candidate attributes, shell-stratified local geometry, and object context. Candidate attributes condition the local geometric and object-context representations, and a Transformer fuses all three feature types. The predicted quality is combined with detector confidence to produce the final ranking. Experiments on GraspNet-1Billion with five frozen detectors show consistent improvements, with gains of up to 13.56 points in Average AP. Real-robot experiments further 
    
[^281]: ALIVE：风险可控的弱标签批量修正

    ALIVE: Risk-Controlled Batch Correction of Weak Labels

    [https://arxiv.org/abs/2607.29400](https://arxiv.org/abs/2607.29400)

    ALIVE提出了一种风险可控的弱标签批量修正方法，在保证错误数不减小的更改概率不超过规定风险上限的前提下优化停止规则，并通过将未使用的审查容量和风险配额动态再分配给后续表格，在弱监督和实体匹配任务上获得比固定分配更多的净修正。

    

    共享弱标签表中的错误会影响搜索结果、聚合统计以及训练数据。在给定来自多个来源的二值投票、已存储的标签以及可信的开发集的情况下，管理者必须在预算范围内选择审查哪些记录、修改哪些标签。审查中发现的每个错误都支持原始批次方案，然而一次人工修复会使自动更新需要纠正的错误减少一个。我们证明，即使在大型表中，对原始批次进行测试也可能超出规定的风险限制。我们提出ALIVE，它会选择来源投票、提出替换标签，并在“应用未能减少错误数的更改”这一事件的概率受约束的条件下优化停止规则。在弱监督和实体匹配任务上，将未使用的审查容量和风险配额重新分配给后续的表格，比固定分配方式在扣除审查成本后产生更多的净修正。

    arXiv:2607.29400v2 Announce Type: replace  Abstract: Errors in a shared table of weak labels affect search results, aggregate counts, and training data. Given binary votes from multiple sources, stored labels, and a trusted development set, a curator must choose which records to review and which labels to change within a budget. Each error found during review supports the original proposal, yet a manual repair leaves one fewer error for the automatic update to correct. We show that testing the original batch can therefore exceed a prescribed risk limit even in large tables. We present ALIVE, which selects source votes, proposes replacement labels, and optimizes the stopping rule subject to a bound on the probability of applying changes that fail to reduce the error count. On weak supervision and entity matching tasks, reallocating unused review capacity and risk allowances to later tables yields more corrections, net of review costs, than fixed allocations do.
    
[^282]: 处于极端高温可预测性前沿的天气模拟器

    Weather Emulators at the Frontier of Heat Extremes Predictability

    [https://arxiv.org/abs/2607.28220](https://arxiv.org/abs/2607.28220)

    本文评估六个深度学习天气模拟器在 10–15 天预见期预报极端高温的能力，发现部分模拟器的温度预报可媲美甚至超越物理模式预报但伴随谱模糊问题，且多数模拟器会低估极端高温峰值强度，其中 AIFS 表现最为突出。

    

    大气可预测性在十天之后会迅速下降，因此更长预见期的预报主要传达的是大尺度趋势而非具体状态。然而在全球变暖的背景下，改进极端高温的早期预警正日益成为一项关键挑战。本文评估了六个最先进的确定性深度学习天气模拟器——盘古气象、伏羲、ArchesWeather、AIFS、GraphCast 和 Aurora——并将其与领先的动力学系统和统计基线方法进行对比，考察它们在 10–15 天预见期内预报全球近地表温度和极端高温的表现。我们发现，若干模拟器在温度预报技巧上可比肩甚至超越基于物理的预报，但其代价是谱保真度下降，这一过程通常被称为“模糊化”。虽然所有模型对极端高温均表现出一定程度的预报技巧，但大多数模拟器低估了峰值强度，而 AIFS 能够捕捉到比……更多的极端高温（原文摘要在此处截断）

    arXiv:2607.28220v2 Announce Type: replace-cross  Abstract: Atmospheric predictability declines rapidly beyond the next ten days, such that forecasts at longer lead times primarily convey large-scale trends rather than specific states. Yet in a warming world, improving early warnings of extreme heat is an increasingly critical challenge. Here we evaluate six state-of-the-art deterministic deep learning weather emulators - Pangu-Weather, FuXi, ArchesWeather, AIFS, GraphCast and Aurora - alongside leading dynamical systems and statistical baselines in forecasting global near-surface temperature and extreme heat at lead times of 10--15 days. We find that several emulators rival or even surpass physics-based forecasts in temperature skill, but do so at the cost of reduced spectral fidelity, in a process widely known as blurring. While all models show some degree of predictive skill for extreme heat, most emulators under-represent peak intensities, yet AIFS retrieves more heat extremes than 
    
[^283]: 面向智能体强化学习的群组反思自蒸馏

    Group-Reflective Self-Distillation for Agentic Reinforcement Learning

    [https://arxiv.org/abs/2607.28076](https://arxiv.org/abs/2607.28076)

    提出群组反思自蒸馏（GRSD）方法，通过让策略对同策略群组中成功与失败轨迹的自我反思进行对比，生成与能力对齐且能区分结果的指导信号，从而克服RLVR终端奖励监督粗糙稀疏的局限。

    

    带有可验证奖励的强化学习（RLVR）在训练大语言模型智能体方面是有效的。然而，终端奖励仅提供粗糙的轨迹级监督，使得成功的行为、反复出现的错误和偶然的选择都纠缠在同一个结果信号之中。现有的智能体自蒸馏方法通过自然语言技能来丰富稀疏的监督信号，但由外部检索获得、或由更强模型从单条轨迹中提取的技能，可能与当前经验不匹配、超出策略的能力范围，或仅局限于特定路径。我们提出了群组反思自蒸馏（GRSD），该方法从策略自身经过验证的 rollout 中推导出与能力对齐且能够区分结果的指导。对于每个提示，策略对同策略群组中的每条经过验证的轨迹进行反思，并通过停止梯度的快照对比来自成功与失败 rollout 的反思结果，以构建群组级……（原文摘要在此处截断）

    arXiv:2607.28076v3 Announce Type: replace  Abstract: Reinforcement learning with verifiable rewards (RLVR) is effective for training large language model agents. However, terminal rewards provide only coarse trajectory-level supervision, leaving successful behaviors, recurring mistakes, and incidental choices entangled in the same outcome signal. Existing agentic self-distillation methods enrich sparse supervision with natural-language skills, but skills retrieved externally or extracted from a single trajectory by stronger models may mismatch current experience, exceed the policy's capability, or remain path-specific. We propose Group-Reflective Self-Distillation (GRSD), which derives capability-aligned and outcome-discriminative guidance from the policy's own verified rollouts. For each prompt, the policy reflects on each verified trajectory in an on-policy group, and a stop-gradient snapshot contrasts the resulting reflections from successful and failed rollouts to construct group-l
    
[^284]: 解耦共漂移：面向自动驾驶网络的主动式多意图故障预测与根因消歧

    Untangling Co-Drift: Proactive Multi-Intent Failure Prediction and Root-Cause Disambiguation for Self-Driving Networks

    [https://arxiv.org/abs/2607.25989](https://arxiv.org/abs/2607.25989)

    提出MILD框架，将自动驾驶网络的意图保障从被动漂移检测转变为主动故障预测，利用教师增强的混合专家架构在遥测、分析和API多意图共漂移场景下实现根因与受害意图的消歧。

    

    自动驾驶网络的愿景是以最小的人为干预实现网络的监控、推理和自主行动，这依赖于紧密耦合的监控、分析和执行功能。我们为每个功能附加一个操作性意图，即网络必须持续满足的声明式KPI目标，由此产生三个宏观意图：遥测、分析和API。由于这些功能之间存在因果耦合，某一功能中的单一故障会以共漂移的形式传播，并在其他功能中引发症状。基于阈值的被动式方法无法将根因意图与受害意图区分开来，且几乎没有留给修复的时间。我们提出了MILD（多意图学习与消歧）框架，将意图保障从被动的漂移检测重新构建为主动的故障预测。MILD采用教师增强的混合专家架构，并通过混合目标函数进行联合优化……（摘要截断）

    arXiv:2607.25989v2 Announce Type: replace-cross  Abstract: The vision of self-driving networks that monitor, reason, and act upon themselves with minimal human intervention relies on tightly coupled monitoring, analytics, and actuation functions. We attach to each function an operational intent, that is, a declarative KPI target that the network must continuously satisfy. This yields three macro-intents, namely Telemetry, Analytics, and API. Because the functions are causally coupled, a single fault in one of them propagates as a codrift and causes symptoms in the others. Reactive, thresholdbased approaches cannot separate the root-cause intent from the victim intents, and they leave little time for remediation. We introduce MILD (Multi-Intent Learning and Disambiguation), a framework that reformulates intent assurance from reactive drift detection to proactive failure prediction. MILD employs a teacher-augmented Mixture-of-Experts architecture with a hybrid objective that jointly opti
    
[^285]: EchoBridge：面向超声心动图衍生心脏发现的长尾感知心电图-超声心动图文本对齐方法

    EchoBridge: Long-Tail-Aware ECG-Echocardiography Text Alignment for Echocardiography-Derived Cardiac Findings

    [https://arxiv.org/abs/2607.24553](https://arxiv.org/abs/2607.24553)

    EchoBridge通过互补共享-私有投影和自适应原型边界校准，实现了长尾感知的心电图与超声心动图文本对齐，从而能够从心电图中识别超声心动图衍生的心脏发现，尤其改善了对低患病率病症的检测。

    

    标准化的超声心动图结论为学习心电图（ECG）表征以捕捉超声心动图衍生的心脏发现提供了有意义的监督信号。然而，全局的ECG-文本对齐可能会纠缠模态特异性因素，而长尾分布的发现数据则为低患病率病症提供了稀疏的正样本监督。为此，我们提出了EchoBridge，其包含互补共享-私有投影（CSPP）和自适应原型边界校准（APBC）两个模块。CSPP将每种模态映射到共享投影和辅助私有投影中，通过模态内正交性减少方向冗余，并对归一化后的共享投影进行双向对齐。APBC通过类别特定原型、训练频率自适应的角度边界以及球面Riesz排斥来组织共享超球面空间。我们在EchoNext-Mini数据集以及独立的PKUPH和SHTMU队列上，采用四种协议评估了EchoBridge，其中包括无需下游分类器的基于提示的推理（摘要在此处被截断）。

    arXiv:2607.24553v2 Announce Type: replace-cross  Abstract: Standardized echocardiography conclusions provide meaningful supervision for learning ECG representations of echocardiography-derived cardiac findings. Global ECG--text alignment may entangle modality-specific factors, while long-tailed finding distributions provide sparse positive supervision for low-prevalence conditions. We propose EchoBridge with Complementary Shared--Private Projection (CSPP) and Adaptive Prototype Boundary Calibration (APBC). CSPP maps each modality into shared and auxiliary private projections, reduces directional redundancy via within-modality orthogonality, and bidirectionally aligns normalized shared projections. APBC organizes the shared hypersphere with class-specific prototypes, training-frequency-adaptive angular margins, and spherical Riesz repulsion. We evaluate EchoBridge on EchoNext-Mini and independent PKUPH and SHTMU cohorts under four protocols: prompt-based inference without downstream cla
    
[^286]: 神经可塑性的深度：神经网络何时必须改变它们已经学会的内容？

    The Depth of Neural Plasticity: When Must Neural Networks Change What They Have Learned?

    [https://arxiv.org/abs/2607.22748](https://arxiv.org/abs/2607.22748)

    本文区分了神经网络的“计算可访问性”与“能力”，提出碰撞定理给出一般下界，在具体模型上推导出精确最小源偏移与加权循环证书判据，并通过 MNIST 实验证明访问相关先前计算可显著降低改变网络已学内容所需的最小代价。

    

    arXiv:2607.22748v2 公告类型：replace-cross 摘要：一个网络可能已经能够计算出新任务所需的内容，却缺乏利用这一计算的途径。我们通过考察在指定接口和服务要求下哪些编辑足以达成目标，来区分“计算可访问性”与“能力”这两个概念。即使所有保持原有服务的可容许连续转变都必须临时改变源，仅访问端点也可能存在。碰撞定理在给定的连续性和增益假设下提供了一个一般性的下界。我们为矩形线性模型和有限标量评分模型推导出了精确的最小源偏移。对于标量接口，一个加权循环证书可以在给定的偏移预算内判定是否存在任何可接受的最终排序可达，而无需预先选定该排序。此外，在一项受控的 MNIST 研究中，访问四个相关的先前计算使回溯性目标标签边界减少了 38.2 个标签（相对于主动诱饵相对减少 21.2%）……（原文在此处截断）

    arXiv:2607.22748v2 Announce Type: replace-cross  Abstract: A network can already compute what a new task needs yet lack a way to use that computation. We distinguish computational accessibility from capability by asking which edits suffice under specified interfaces and service requirements. An access-only endpoint can exist even though every admissible continuous transition preserving old service must temporarily change the source. A collision theorem gives a general lower bound under stated continuity and gain assumptions. We derive exact minimum source excursions for rectangular linear and finite scalar-score models. For the scalar interface, a weighted-cycle certificate decides whether any acceptable final ranking is reachable within a given excursion budget, without choosing that ranking first. Separately, in a controlled MNIST study, access to four relevant prior computations reduced the retrospective target-label frontier by 38.2 labels (21.2\% relative to an active decoy) at ma
    
[^287]: 相同的损失，相同的噪声，相反的调度：噪声结构与优化器归一化共同决定学习率冷却是否有效

    Same Loss, Same Noise, Opposite Schedules: Noise Structure and Optimizer Normalization Jointly Determine Whether Learning-Rate Cooldown Helps

    [https://arxiv.org/abs/2607.12360](https://arxiv.org/abs/2607.12360)

    论文证明在损失与梯度噪声固定时，学习率冷却是否有效由优化器类型决定——SGD 的步长随接近极小值自动缩小因而恒定学习率即可最优，而 signSGD 和归一化 SGD 步长固定、存在与 $\eta^2$ 成正比的损失下限，必须依靠学习率衰减才能消除。

    

    WSD（预热-稳定-衰减）学习率调度中的冷却阶段在某些设置下能降低最终训练损失，而在另一些设置下则毫无作用。我们研究了该问题的一个受控版本：在损失和梯度噪声保持固定的情况下，仅凭优化器本身能否决定冷却是否有帮助？答案是肯定的，原因很简单。SGD 的步长与梯度成正比，因此当迭代点接近极小值点时，步长会自行缩小；而符号步长或归一化步长具有固定长度，因此只有学习率调度才能使其缩小。我们在梯度噪声于最优点处消失（乘性噪声）的二次函数上将这一结论精确化。在该情形下，恒定学习率的 SGD 以几何速度收敛，且对于单个坐标而言，恒定学习率就是最优调度。在相同的损失和噪声下，signSGD 和归一化 SGD 在每个恒定学习率 $\eta$ 下都存在与 $\eta^2$ 成正比的损失下限，因此学习率必须衰减。我们求解了标量 signSGD 的稳态……

    arXiv:2607.12360v2 Announce Type: replace  Abstract: The cooldown phase of a warmup-stable-decay (WSD) learning-rate schedule lowers the final training loss in some settings and does nothing in others. We study a controlled version of the question: with the loss and the gradient noise held fixed, can the optimizer alone decide whether cooldown helps? It can, for a simple reason. An SGD step is proportional to the gradient, so it shrinks on its own as the iterate approaches a minimizer; a sign or normalized step has a fixed length, so only the schedule can shrink it. We make this precise on quadratics whose gradient noise vanishes at the optimum (multiplicative noise). There, SGD at a constant learning rate converges geometrically, and for a single coordinate the constant rate is the optimal schedule. Under the same loss and noise, signSGD and normalized SGD have a loss floor proportional to $\eta^2$ at every constant rate $\eta$, so the rate must decay. We solve the scalar signSGD stat
    
[^288]: 小的分数与速度估计误差并不保证扩散模型和流匹配中的Wasserstein收敛性

    Small Score and Velocity Estimation Errors Do Not Guarantee Wasserstein Convergence in Diffusion and Flow Matching

    [https://arxiv.org/abs/2607.08757](https://arxiv.org/abs/2607.08757)

    该论文证明，即使分数与速度估计的误差任意小且连续动力学接近真实动力学，扩散模型与流匹配的Euler采样器仍可能不满足Wasserstein收敛，其数值样本矩发散、Wasserstein距离趋于无穷，因此小估计误差不足以保证采样分布的收敛。

    

    扩散模型和流匹配通过求解学习到的微分方程来生成样本。我们证明，即使学习到的连续动力学接近精确动力学，小的估计误差也不能保证Euler采样器的Wasserstein收敛性。我们构造了具有任意小均方误差的固定光滑分数（score）与速度估计。随着步长减小，数值样本依概率收敛到学习到的端点，但其所有正阶绝对矩均发散。因此，它们到任何具有相应有限矩的固定分布的Wasserstein距离都趋于无穷。我们还构造了固定架构下有界且全局Lipschitz的网络。尽管对每个固定网络Euler采样都收敛，但小的估计误差与连续路径误差并不能对采样步数给出一致的保证。对于扩散模型，我们展示了如何通过投影来恢复Wasserstein收敛性（原文摘要在此处被截断）。

    arXiv:2607.08757v2 Announce Type: replace-cross  Abstract: Diffusion and flow matching generate samples by solving learned differential equations. We show that small estimation errors do not guarantee Wasserstein convergence of Euler samplers, even when the learned continuous dynamics are close to the exact ones. We construct fixed smooth score and velocity estimates with arbitrarily small mean squared errors. As the step size decreases, the numerical samples converge in probability to the learned endpoints, but all positive-order absolute moments diverge. Their Wasserstein distances to any fixed distribution with the corresponding finite moment therefore tend to infinity. We also construct bounded, globally Lipschitz networks in fixed architectures. Although Euler sampling converges for each fixed network, small estimation and continuous path errors give no uniform guarantee on the number of sampling steps. For diffusion models, we show how to recover Wasserstein convergence by projec
    
[^289]: 从边缘分布构建树：基于因子化先验的自回归草稿生成

    Trees from Marginals: Autoregressive drafting with factorized priors

    [https://arxiv.org/abs/2607.06763](https://arxiv.org/abs/2607.06763)

    本文提出Weaver，一种从因子化草稿模型的top-K边缘分布构建提议树的轻量级自回归适配器，恢复了token间的条件依赖，并结合无需回滚的树验证算法与优化的CUDA内核，相比自回归解码实现了4.08倍加速。

    

    投机解码通过以计算换取单次前向传播中额外生成的token，极大地提升了自回归语言模型的交互性。因子化草稿模型尤其高效，因为它们可以并行预测未来token的边缘分布，但其独立性假设导致随着投机预算的增长，接受率急剧下降。我们分析了这一局限性，并提出了Weaver——一个轻量级的自回归适配器，它从因子化草稿模型的top-K边缘分布中构建提议树。Weaver恢复了提议token之间的条件依赖关系，同时避免了全词表投影计算。为了支持对具有门控Delta Net（Gated Delta Net）层的模型进行快速验证，我们推导了一种无需回滚的树验证算法，并在SGLang中实现了优化的CUDA内核。通过结合这些模型与系统层面的贡献，我们相比自回归解码实现了4.08倍的加速。

    arXiv:2607.06763v3 Announce Type: replace-cross  Abstract: Speculative decoding greatly increases the interactivity of autoregressive language models by trading off computation for extra tokens generated in a single forward pass. Factorized draft models are especially efficient because they predict future-token marginals in parallel, but their independence assumption causes acceptance rates to degrade sharply as the speculative budget grows. We analyze this limitation and introduce Weaver, a lightweight autoregressive adapter that constructs proposal trees from the top-K marginals of a factorized drafter. Weaver restores conditional dependencies between proposed tokens while avoiding a full-vocabulary projection. To support fast verification for models with Gated Delta Net layers, we derive a rollback-free tree-verification algorithm and implement optimized CUDA kernels in SGLang. By combining these model and systems contributions we achieve a 4.08-fold speedup over autoregressive deco
    
[^290]: TESSERA v2：扩展像素级地球观测基础模型

    TESSERA v2: Scaling Pixel-wise Earth Foundation Models

    [https://arxiv.org/abs/2607.03949](https://arxiv.org/abs/2607.03949)

    本文通过迄今最大规模的地球观测基础模型受控缩放研究（395次训练、15个下游任务），揭示预训练损失无法预测下游性能，并推导出编码器与数据随预算同步增长而投影器宽度固定的缩放法则，据此训练了最大2B参数的像素级教师模型并蒸馏为紧凑学生模型。

    

    像素级地球观测（EO）基础模型目前通过生成逐像素嵌入实现了最先进的性能。然而，这些模型如何扩展以及如何最优地使用固定的预训练预算仍鲜为人知。我们提出了据我们所知迄今规模最大的EO受控缩放研究：在固定的像素级Barlow Twins模型族内进行了395次训练运行，每次都在15个多样化的下游任务上进行评估。研究发现，预训练损失几乎无法预测下游性能（|Pearson r| < 0.2）。若以损失而非下游得分来选择训练结果，达到相同得分需要大约2-5倍的计算量，且这一优势在14个未用于选择的任务上依然成立。在我们扫描的计算量范围内，编码器和数据随预算一同增长，而投影器宽度保持大致固定。基于这一规律进行外推，我们训练了一个像素级教师模型族（0.5B、1B和2B参数），并将最大的教师模型蒸馏为紧凑的学生模型……

    arXiv:2607.03949v3 Announce Type: replace-cross  Abstract: Pixel-wise Earth-observation (EO) foundation models now achieve state-of-the-art performance by producing per-pixel embeddings. However, how these models scale and how best to spend a fixed pretraining budget remain poorly understood. We present, to our knowledge, the largest controlled scaling study for EO to date: 395 training runs within a fixed pixel-wise Barlow Twins family, each evaluated on 15 diverse downstream tasks. Pretraining loss barely predicts downstream performance (|Pearson r| < 0.2). Selecting runs by loss instead of downstream score needs roughly 2-5x the compute for the same score, and the advantage holds on 14 tasks not used for selection. Within the compute range we sweep, the encoder and the data grow together with the budget while the projector width stays roughly fixed. Extrapolating this rule, we train a family of pixel-wise teachers (0.5B, 1B, and 2B) and distil the largest into compact students for e
    
[^291]: ACPO：基于模态局部熵代理的非对称信用策略优化

    ACPO: Asymmetric Credit Policy Optimization via Mode-Local Entropy Surrogate

    [https://arxiv.org/abs/2607.03126](https://arxiv.org/abs/2607.03126)

    ACPO用top-token概率的补数替代全局熵作为模态局部代理，并通过不匹配路由与饱和校正实现非对称的token级信用分配，从而更精细地刻画各token在推理中的不同贡献。

    

    结果监督强化学习可以扩展到可验证的推理任务，但轨迹级别的奖励会将相同的结果信号分配给所有采样的token，忽略了它们对推理过程的贡献并不均等。熵为模型的决策状态提供了自然的指标，但将其用于token级别的信用分配面临两个关键挑战：大词表中的长尾概率会同时破坏熵值和梯度，且不确定性在正优势与非正优势轨迹上具有不同的语义。我们提出非对称信用策略优化，用top-token概率的补数替代全局熵，作为模态局部的代理指标。在梯度分析的指导下，ACPO引入不匹配路由与饱和校正机制，将策略更新塑造成所需的非对称形式，即在正优势轨迹上强调不确定的决策，同时对非正优势轨迹……（原文摘要在此处截断）

    arXiv:2607.03126v4 Announce Type: replace-cross  Abstract: Outcome-supervised reinforcement learning scales to verifiable reasoning tasks, but trajectory-level rewards assign the same outcome signal to all sampled tokens, overlooking their unequal contributions to the reasoning process. Entropy provides a natural indicator of the model's decision state, yet using it for token-level credit assignment presents two key challenges: long-tail probabilities in large vocabularies corrupt both entropy values and gradients, and uncertainty carries distinct semantics across positive- and non-positive-advantage trajectories. We propose Asymmetric Credit Policy Optimization (ACPO), which replaces global entropy with the complement of the top-token probability as a mode-local proxy. Guided by gradient analysis, ACPO incorporates mismatch routing and saturation correction to shape policy updates into the desired asymmetric form, emphasizing uncertain decisions on positive trajectories while penalizi
    
[^292]: 基于LeJEPA的掩码监督以对象为中心的表征学习

    Mask-supervised Object-centric Representation Learning with LeJEPA

    [https://arxiv.org/abs/2607.02404](https://arxiv.org/abs/2607.02404)

    该论文提出掩码监督的以对象为中心的自监督预训练方法，通过将无负样本的LeJEPA目标扩展到逐物体表征对齐，利用其分布抗坍塌正则化器替代需要类别定义的负样本物体，从而在不依赖对比负样本的情况下从每张图像中提取更多训练信号。

    

    自监督图像编码器能够为下游任务提供强大的特征，但其训练需要大量图像。一个自然的补救方法是让每张图像发挥更大的作用。一个场景中包含许多物体，在给定来自人工标注者或现成分割模型的掩码的情况下，预训练可以专注于对齐逐物体的表征而非整幅图像的表征，从而从每张图像中提取更多信号。现有的掩码监督方法通过重建损失或利用负样本物体的对比损失来实现这一点。我们则改用两个独立的投影空间来进行对齐：在语义空间中，不同视角下同一物体的表征被对齐。为避免表征坍塌，我们不再使用需要类别定义的负样本物体，而是扩展了无负样本的LeJEPA目标，并证明其分布抗坍塌正则化器可以自然地从整幅图像迁移到大小可变的物体集合上。

    arXiv:2607.02404v3 Announce Type: replace-cross  Abstract: Self-supervised image encoders deliver strong features for downstream tasks but need many images for training. A natural remedy to counter this is to make each image count for more. A scene contains many objects, and given masks from human annotators or an off-the-shelf segmentation model, pre-training can focus on aligning per-object rather than image-wide representations, extracting more signal from every image. Existing mask-supervised methods do this through reconstruction or contrastive losses that leverage negative objects. We instead use two separate projection spaces for the alignment. In a semantic space, per-object representations from different views are aligned. To avoid collapse, instead of using negative objects, which requires category definitions, we extend the negative-free LeJEPA objective and show that its distributional anti-collapse regularizer ports naturally from whole images to the variable-sized set of 
    
[^293]: 纯化OPSD：不丧失思维能力的同策略自蒸馏

    Purified OPSD: On-Policy Self-Distillation Without Losing How to Think

    [https://arxiv.org/abs/2607.02234](https://arxiv.org/abs/2607.02234)

    该论文通过新颖的监督信号分解诊断出OPSD在长思维链推理模型上失效的根源——教师监督被参考诱导的死记硬背成分所主导，并提出通过构建仅参考教师等两步方案纯化监督信号，从而在不损害模型反思性推理能力的前提下提升推理表现。

    

    同策略自蒸馏（OPSD）已成为提升大语言模型推理能力的一种有前景的范式，其中一个可访问参考解答的特权教师在学生自身生成的轨迹上提供词元级别的监督。然而，我们发现OPSD在长思维链（long-CoT）推理模型上始终失效，最多只能带来边际收益，同时还会破坏这些模型所依赖的反思性推理能力。通过对教师监督信号进行新颖的分解，我们找到了根本原因：教师监督被一个参考诱导的成分所主导，该成分促使模型死记硬背参考答案特有的捷径，而问题条件化的、可迁移于推理的成分则被忽视甚至被主动对抗。基于这一诊断，我们提出了一个两步解决方案。首先，我们构建一个仅参考教师（即同一模型仅以参考答案为条件而不包含问题）……

    arXiv:2607.02234v2 Announce Type: replace  Abstract: On-policy self-distillation (OPSD) has emerged as a promising paradigm for improving LLM reasoning, where a privileged teacher with access to reference solutions provides token-level supervision on the student's own generated trajectories. However, we find that OPSD consistently fails on long chain-of-thought (long-CoT) reasoning models, yielding at best marginal gains while destabilizing the reflective reasoning capability these models depend on. Through a novel decomposition of the teacher's supervision signal, we identify the root cause: the teacher's supervision is dominated by a reference-induced component that drives rote memorization of reference-specific shortcuts, while the question-conditioned, inference-transferable component is ignored or actively opposed. Based on this diagnosis, we propose a two-step solution. First, we construct a reference-only teacher (the same model conditioned on the reference without the question)
    
[^294]: 随机动态系统中Adam算法的分析

    Analysis of Adam Algorithms for Stochastic Dynamic Systems

    [https://arxiv.org/abs/2606.28879](https://arxiv.org/abs/2606.28879)

    该论文突破了传统独立同分布数据假设的限制，为时变、非平稳的随机动态系统中的Adam算法建立了理论分析基础。

    

    自适应矩估计算法（Adam）因其较低的每次迭代复杂度和强大的实证性能，被广泛应用于现代机器学习中。尽管应用普遍，Adam在时变和非平稳系统中的理论基础在很大程度上仍待探索。事实上，现有的Adam类算法理论分析主要关注时不变的模型参数，并显式或隐式地依赖独立同分布数据假设，在此假设下，学习任务可以被表述为最小化一个具有静态最优解的固定期望目标函数。然而，这些假设在时变和非平稳系统中常常不成立，因此需要超越传统但理想化的独立同分布设定进行理论研究。本文的主要目标是通过建立一个一般性理论来解决这一具有挑战性的问题。

    arXiv:2606.28879v2 Announce Type: replace  Abstract: The adaptive moment estimation algorithm, known as Adam, is widely used in modern machine learning, owing to its low per-iteration complexity and strong empirical performance. Despite its prevalent use, the theoretical foundation of Adam remains largely unexplored for time-varying and nonstationary systems. In fact, the existing theoretical analyses of Adam-type algorithms are primarily concerned with time-invariant model parameters and explicitly or implicitly rely on independent and identically distributed (i.i.d.) data assumptions, under which the learning task can be formulated as minimizing a fixed expected objective with a static minimizer. However, such assumptions are often violated in time-varying and nonstationary systems, thereby calling for a theoretical investigation beyond the conventional yet idealized i.i.d. setting. The main objective of this paper is to solve this challenging problem by establishing a general theory
    
[^295]: 重尾情形下协方差估计器的决策感知评估及其在最小方差投资组合中的应用

    Decision-Aware Evaluation of Covariance Estimators under Heavy Tails, with Application to Minimum-Variance Portfolios

    [https://arxiv.org/abs/2606.27462](https://arxiv.org/abs/2606.27462)

    该文在重尾收益（尾部指数介于2与4）下研究统计精度准则与决策质量准则对协方差估计器何时产生分歧，刻画了极端观测影响全局最小方差组合决策损失的机制，并证明典型决策损失与期望损失具有不同的衰减速率。

    

    决策系统中的预测模型通常依据统计精度准则来选择，而非依据其产生的决策质量。我们研究了在日收益率尾部指数 κ 介于 2 与 4 之间时，针对用于构建全局最小方差（GMV）投资组合的协方差估计器，这两种准则何时会产生分歧，以及应如何比较决策损失。GMV 决策对余维数为 p−1 的线性子空间中的估计误差不敏感；单个极端观测的代价取决于其大小以及其白化方向与市场方向之间的夹角——当该观测使所有资产发生相同幅度的变动，或当 GMV 组合在该观测处收益为零时，其代价为零。在固定维度下，样本协方差的典型决策损失以 n^{-2(κ-2)/κ} 的速率衰减，并具有一个无均值的极限分布，而其期望损失则以 n^{-(κ-2)/2} 的速率衰减。

    arXiv:2606.27462v2 Announce Type: replace-cross  Abstract: A predictive model inside a decision system is usually selected by a statistical accuracy criterion, not by the quality of the decisions it produces. We study when the two criteria disagree, and how decision losses should be compared, for a covariance estimator that feeds the global minimum-variance (GMV) portfolio when daily returns have tail index $\kappa$ between two and four. The GMV decision does not respond to estimation errors in a linear subspace of codimension $p-1$, and the cost of one extreme observation depends on its size and on the angle between its whitened direction and the market direction; the cost is zero when the observation moves all assets by the same amount or when the GMV portfolio has zero return at it. At fixed dimension, the typical decision loss of the sample covariance decays as $n^{-2(\kappa-2)/\kappa}$ and has a limit law with no mean, whereas the expected loss decays as $n^{-(\kappa-2)/2}$, also 
    
[^296]: PaRSEN：一种基于面板的表征学习框架，用于基于脑电图的轻度认知障碍检测

    PaRSEN: A Panel-Based Representation Learning Framework for EEG-Based Mild Cognitive Impairment Detection

    [https://arxiv.org/abs/2606.25434](https://arxiv.org/abs/2606.25434)

    PaRSEN提出了一种可解释的面板化表征学习框架，将睡眠脑电图及人口学特征按预定义面板结构组织，并结合多项式扩展与FourierKAN分类，有效提升了轻度认知障碍的检测能力。

    

    轻度认知障碍（MCI）患病率高但筛查不足。睡眠脑电图（EEG）为认知状态分类提供了一种低成本、无创的信号来源。现有的脑电分类器通常将异质性描述符当作单一特征向量处理，而未保留其预定义的特征族结构。本研究旨在开发一种可解释的、基于面板的表征学习框架，用于基于睡眠脑电图的MCI检测。我们提出了面板感知的结构化扩展表征网络（PaRSEN），它将1,379个脑电导出特征和人口统计学特征组织到十个预定义的面板中，通过分类目标学习紧凑的面板表征，并将可配置的多项式扩展与FourierKAN分类相结合。PaRSEN在骨质疏松性骨折研究（SOF）队列的372名参与者（其中42名MCI阳性）上，采用分层10折交叉验证进行了评估。

    arXiv:2606.25434v2 Announce Type: replace-cross  Abstract: Mild cognitive impairment (MCI) is prevalent but under-screened. Sleep electroencephalography (EEG) offers a low-cost, non-invasive signal source for cognitive-status classification. Existing EEG classifiers typically treat heterogeneous descriptors as a single feature vector without preserving their predefined feature-family structure. This study aims to develop an interpretable panel-based representation learning framework for sleep EEG-based MCI detection. We propose the Panel-aware Representation with Structured Expansions Network (PaRSEN), which organizes 1,379 EEG-derived and demographic features into ten predefined panels, learns compact panel representations through the classification objective, and integrates configurable polynomial expansion with FourierKAN classification. PaRSEN was evaluated using stratified 10-fold cross-validation on 372 participants from the Study of Osteoporotic Fractures cohort (42 MCI-positive
    
[^297]: 面向时空信号插值的缓慢时变图低秩更新方法

    Low-rank Updates in Slowly Time-varying Graphs for Spatial-Temporal Signal Interpolation

    [https://arxiv.org/abs/2606.24011](https://arxiv.org/abs/2606.24011)

    该论文提出将缓慢时变图中相邻时刻邻接矩阵之差建模为低秩矩阵，通过图信号平滑先验与低秩先验的交替优化，联合实现时空图信号插值和时变图结构的估计。

    

    图信号处理（GSP）中的一个关键假设是存在一个底层图来捕捉节点之间的成对相似性，从而能够基于该图设计滤波器来完成去噪等任务。然而，对于节点间相似性随时间演化的时空数据，静态空间图是不够的。在本文中，为了表示缓慢时变的成对关系，我们将两个连续邻接矩阵之间的图变化 $P = W^{(t+1)} - W^{(t)}$ 建模为低秩矩阵。具体而言，给定时刻 $t$ 的初始邻接矩阵 $W^{(t)}$，我们利用图信号平滑先验（针对 $x_{t+1}$）和低秩先验（针对 $P$），联合插值信号 $x_{t+1}$ 并估计 $t+1$ 时刻的 $W^{(t+1)}$。我们采用交替优化的方式进行求解：当 $W^{(t+1)}$ 固定时，$x_{t+1}$ 通过求解线性系统进行插值；反之，当 $x_{t+1}$ 固定时，$W^{(t+1)}$ 则……

    arXiv:2606.24011v2 Announce Type: replace-cross  Abstract: A crucial assumption in graph signal processing (GSP) is the existence of an underlying graph that captures the pairwise similarities between nodes, allowing filters to be designed based on this graph for tasks such as denoising. For spatial-temporal data in which node-to-node similarities evolve over time, a static spatial graph is insufficient. In this paper, to represent slowly time-varying pairwise relationships, we model the graph changes in two consecutive adjacency matrices $P = W^{(t+1)} - W^{(t)}$ across time as a low-rank matrix. Specifically, given an initial adjacency matrix $W^{(t)}$ at time $t$, we jointly interpolate a signal $x_{t+1}$ and estimate $W^{(t+1)}$ at $t+1$ using both a graph signal smoothness prior for $x_{t+1}$ and a low-rank prior on $P$. We alternate optimization steps. With $W^{(t+1)}$ fixed, $x_{t+1}$ is interpolated by solving a linear system. Conversely, holding $x_{t+1}$ fixed, $W^{(t+1)}$ is
    
[^298]: 扩展的陷阱：揭示并缓解基于Transformer的推荐系统扩展中流行度偏差的放大

    The Pitfall of Scaling Up: Uncovering and Mitigating Popularity Bias Amplification in Scaling Transformer-based Recommenders

    [https://arxiv.org/abs/2606.21911](https://arxiv.org/abs/2606.21911)

    本文发现增大基于Transformer的推荐模型规模会放大流行度偏差，其根源在于模型加深时注意力聚合与前馈投影协同引发预测的谱坍缩，并据此提出了缓解方案以实现可持续的模型扩展。

    

    我们在扩展基于Transformer的序列推荐系统中发现了一个关键陷阱：虽然增大模型规模可以提升推荐准确率，但同时也会放大流行度偏差。这种偏差驱使系统过度推荐热门商品而牺牲冷门商品，不仅损害了公平性，还通过加剧马太效应和过滤气泡而恶化整个推荐生态系统。因此，这种偏差放大成为可持续模型扩展的根本障碍。通过全面的理论与实证分析，我们揭示了这种放大的根本原因。研究结果表明，随着模型深度的增加，Transformer架构的两个核心组件——注意力聚合和前馈投影——会协同导致模型预测中出现严重的谱坍缩，这直接转化为流行度偏差的放大。为解决这一挑战……

    arXiv:2606.21911v2 Announce Type: replace-cross  Abstract: We identify a critical pitfall in scaling transformer-based sequential recommenders: while increasing model size improves recommendation accuracy, it simultaneously amplifies popularity bias. This bias drives systems to over-recommend popular items at the expense of niche ones, which not only undermines fairness but also degrades the broader ecosystem by reinforcing the Matthew effect and filter bubbles. Consequently, this bias amplification emerges as a fundamental obstacle to sustainable model scaling.   Through comprehensive theoretical and empirical analyses, we uncover the root cause of this amplification. Our findings reveal that as model depth increases, the two core components of the transformer architecture, i.e., attention aggregation and feed-forward projections, synergistically induce severe spectral collapse in model predictions, which directly translates to the amplification of popularity bias. To address this cha
    
[^299]: 准确率与梯度余弦相似度遗漏了什么：通过尺度稳定性、参考有效性与深度效用评估反馈对齐

    What Accuracy and Gradient Cosine Miss: Evaluating Feedback Alignment via Scale Stability, Reference Validity, and Depth Utility

    [https://arxiv.org/abs/2606.21126](https://arxiv.org/abs/2606.21126)

    该论文揭示传统准确率与梯度余弦评估会以测量退化和聚合坍缩两种静默方式掩盖反馈对齐在深层残差网络上的失效，并提出由尺度稳定性、参考有效性和深度效用三项检查组成的评估协议及逐层余弦分析来更可靠地评估此类方法。

    

    反馈对齐（FA）方法用固定的随机矩阵替换反向传播（BP）中前向权重的转置，从而放宽了权重传输约束，并且在直接反馈对齐（DFA）中还放宽了反向锁定。标准评估依赖于任务准确率以及信用信号与BP梯度之间的余弦相似度。我们证明这一对指标会通过两种“静默”模式遗漏深层残差网络上的失效：（1）测量退化，即在末端LayerNorm架构中残差尺度的增长使BP参考梯度低于余弦分母的下限截断，导致所报告的数值由该截断决定；（2）聚合坍缩，即全局平均余弦会隐藏集中在网络某一端的对齐现象。我们引入一个包含三项检查的评估协议——尺度稳定性、参考有效性，以及相对于与方法匹配的随机特征对照的深度效用——并配合逐层余弦相似度与置信区间进行分析。

    arXiv:2606.21126v2 Announce Type: replace  Abstract: Feedback alignment (FA) methods replace the transposed forward weights of backpropagation (BP) with fixed random matrices. They relax weight transport and, in direct feedback alignment (DFA), backward locking. Standard evaluation relies on task accuracy and cosine similarity between the credit signal and the BP gradient. We show that this pair misses failures on deep residual networks through two silent modes: (1) measurement degeneracy, where residual-scale growth in terminal-LayerNorm architectures drives the BP reference gradient below the cosine denominator clamp so the clamp sets the reported value; and (2) aggregation collapse, where a global mean cosine hides alignment concentrated at one end of the network. We introduce a three-check evaluation protocol -- scale stability, reference validity, and depth utility against a method-matched random-features control -- paired with per-layer cosines and confidence intervals. On the au
    
[^300]: 鲁棒半空间学习中重加权铰链方法的平方和度数障碍：克里斯托弗函数刻画

    Sum-of-Squares Degree Barriers for the Reweighted-Hinge Method in Robust Halfspace Learning: A Christoffel-Function Characterization

    [https://arxiv.org/abs/2606.17215](https://arxiv.org/abs/2606.17215)

    本文通过克里斯托弗函数精确刻画了平方和证书在鲁棒半空间学习中的度数限制，揭示了隐藏污染的最大质量与证书度数之间的关系。

    

    arXiv:2606.17215v2 公告类型：替换  摘要：一个去除异常值的证书仅通过其低阶矩观察数据，而对手恰好利用这一点，将污染隐藏在干净数据看起来已经典型的地方，即任何有界度数测试都无法解决的盲区。该盲区具有精确大小：干净边际分布的克里斯托弗函数，这是数据分析用于检测异常值的阈值量，这里从对手的角度解读为证书无法去除的污染量。我们将这种反转转化为重加权铰链方法在恶意噪声下鲁棒学习γ-间隔半空间（Shen 2025; Zeng-Shen 2025）的组织原则：主导资源是证书的平方和度数，分辨率原则指出，在中心c处，可从度数-2t证书中隐藏的最大污染质量恰好是克里斯托弗函数λ_{t+1}(c)。三个推论随之而来，均针对中心...

    arXiv:2606.17215v2 Announce Type: replace  Abstract: A certificate that removes outliers sees the data only through its low-degree moments, and an adversary exploits exactly this, hiding corruption where the clean data already looks typical, in the blind spot no bounded-degree test resolves. That blind spot has an exact size: the Christoffel function of the clean marginal, the quantity data analysis thresholds to detect outliers, here read from the adversary's side as the corruption a certificate cannot remove. We turn this inversion into the organizing principle of the reweighted-hinge approach to robustly learning $\gamma$-margin halfspaces under malicious noise (Shen 2025; Zeng-Shen 2025): the governing resource is the Sum-of-Squares degree of the certificate, and the resolution principle states that the maximal corruption mass hideable at a center $c$ from a degree-$2t$ certificate is exactly the Christoffel function $\lambda_{t+1}(c)$. Three consequences follow, all against the ce
    
[^301]: 多保真度SINDy：基于保真度加权测量的非线性动力系统稀疏发现

    Multi-Fidelity SINDy: Sparse Discovery of Nonlinear Dynamical Systems with Fidelity-Weighted Measurements

    [https://arxiv.org/abs/2606.15690](https://arxiv.org/abs/2606.15690)

    本文提出多保真度SINDy框架，通过基于广义最小二乘的协方差感知回归将测量不确定性直接融入稀疏系统辨识过程，并整合Ensemble SINDy与Weak SINDy，在多个ODE/PDE基准系统上实现非线性动力系统的可解释代理模型构建。

    

    来自仿真和实验的数据很少是无噪声的，且往往呈现出异构的保真度水平。测量不确定性可能因重复观测、传感设备的不同，甚至同一实验内部的变化而有所不同。本工作引入了一个多保真度稀疏系统辨识框架，用于非线性动力系统的可解释代理模型构建。在非线性动力学稀疏辨识框架的基础上，所提出的方法通过基于广义最小二乘的协方差感知回归形式，将测量不确定性直接纳入稀疏辨识过程，并集成了集成SINDy（Ensemble SINDy）与弱SINDy（Weak SINDy）。该方法在涵盖常微分方程和偏微分方程的六个基准系统上进行了验证，包括Burgers方程、等温可压缩流以及二维涡量流，以评估其模型辨识能力。

    arXiv:2606.15690v2 Announce Type: replace  Abstract: Data from simulations and experiments are rarely noise-free and often exhibit heterogeneous levels of fidelity. Measurement uncertainty may vary across repeated observations, sensing devices, or even within a single experiment. This work introduces a framework for multi-fidelity sparse system identification and the construction of interpretable surrogate models of nonlinear dynamical systems. Building upon the Sparse Identification of Nonlinear Dynamics (SINDy) framework, the proposed methodology incorporates measurement uncertainty directly into the sparse identification process through a covariance-aware regression formulation based on generalized least squares, integrating Ensemble SINDy and Weak SINDy. The methodology is validated on six benchmark systems spanning ordinary and partial differential equations, including Burgers' equation, an isothermal compressible flow, and a two-dimensional vorticity flow, to assess its model dis
    
[^302]: XLGoBench：用算法任务检测跨语言技能差距

    XLGoBench: Detecting cross-lingual skill gaps with algorithmic tasks

    [https://arxiv.org/abs/2605.30788](https://arxiv.org/abs/2605.30788)

    提出了XLGoBench基准，利用可扩展、可量化且透明的合成算法任务检测大语言模型的跨语言能力差距，并通过大量实验揭示了多个最先进模型中持续存在的跨语言差距。

    

    我们引入了一组合成的算法任务，用于检测大语言模型能力中的跨语言差距。我们的基准具有跨语言可比性，因为它要求模型在不同语言中执行相同的底层任务；具有可扩展性，因为每个任务都能以不同的复杂度级别生成，从而适配具有不同能力的模型；具有可量化性，因为每个任务都有客观的正确性标准；并且具有透明性，因为任务由简单的模板生成，便于对翻译错误进行审计。由于我们的基准专注于算法任务，性能差异是跨语言差距的充分——但非必要——指标。尽管如此，我们通过大量实验表明，该基准揭示了多个最先进模型中持续存在的跨语言差距。

    arXiv:2605.30788v2 Announce Type: replace-cross  Abstract: We introduce a set of synthetic algorithmic tasks to detect cross-lingual gaps in the abilities of large language models. Our benchmark is commensurate across languages, since it requires models to perform the same underlying task in different languages; scalable, since each task can be generated at varying levels of complexity allowing it to be adapted to models with different capabilities; quantifiable, since every task admits an objective notion of correctness; and transparent, since tasks are generated from simple templates that can be readily audited for translation errors. Because our benchmark focuses on algorithmic tasks, differential performance is a sufficient -- but not necessary -- indicator of cross-lingual gaps. Nevertheless, we show through extensive experiments that our benchmark exposes persistent cross-lingual gaps in multiple state-of-the-art models.
    
[^303]: TSFMAudit：时间序列基础模型预测中的数据污染审计

    TSFMAudit: Data Contamination Auditing in Forecasting Time Series Foundation Models

    [https://arxiv.org/abs/2605.26161](https://arxiv.org/abs/2605.26161)

    该论文提出TSFMAudit方法，通过短时微调探针的适配动态（即更快的损失下降伴随更小的骨干网络变动）来审计时间序列基础模型中的预训练数据污染问题。

    

    时间序列基础模型越来越多地在大型语料库上进行预训练，这引发了人们的担忧：评估数据集可能在预训练期间已被模型接触过（即数据污染），从而导致过于乐观的性能估计。在时间序列领域，审计此类污染极具挑战性，因为信号是连续且异构的，并且往往缺乏语料库文档记录。我们为时间序列基础模型的预训练源暴露审计问题进行了形式化定义，并提出了TSFMAudit，一种基于探针适配动态的方法。我们的关键假设是：先前的数据暴露可以支持更高效的适配——短时间的微调探针可能以更小的骨干网络变动实现更快的损失下降。通过候选模型与参考模型之间的差异和比率，可以在异构的预测模型之间比较这种行为。我们使用有据可查的训练源证据，在六个时间序列基础模型和137个数据集上评估了TSFMAudit，并在50个TIME数据集上进行了单独评估。相对于基于文档得出的……（摘要截断）

    arXiv:2605.26161v2 Announce Type: replace-cross  Abstract: Time series foundation models (TSFMs) are increasingly pretrained on large corpora, raising concerns that evaluation datasets may have been exposed during pretraining and thus yield overly optimistic performance estimates. Auditing such contamination is challenging in time series because signals are continuous and heterogeneous, and often lack corpus documentation. We formalize pretraining source-exposure auditing for TSFMs and propose TSFMAudit, a method based on probe adaptation dynamics. Our key hypothesis is that prior exposure can support efficient adaptation: a short fine-tuning probe may achieve faster loss reduction with smaller backbone movement. Candidate-to-reference differences and ratios compare this behavior across heterogeneous forecasters. We evaluate TSFMAudit on six TSFMs and 137 datasets using documented training-source evidence, with a separate evaluation on 50 TIME datasets. Against documentation-derived la
    
[^304]: AMUSE：具有稳定梯度评估的随时Muon优化器

    AMUSE: Anytime Muon with Stable Gradient Evaluation

    [https://arxiv.org/abs/2605.22432](https://arxiv.org/abs/2605.22432)

    该论文提出AMUSE优化器，通过“河谷”损失景观理论揭示了Muon正交化虽加速主体方向进展但会放大支配方向噪声引发振荡的问题，并结合稳定梯度评估与随时调度能力来加以改进。

    

    现代深度学习通常依赖于AdamW和预设的学习率调度，但近期的研究对这两个组件都提出了挑战：Schedule-Free优化通过迭代平均去除了显式调度，而Muon通过对矩阵参数的动量进行正交化来改进更新的几何结构。尽管Muon具有出色的实证性能，但其底层机制仍未被完全理解。我们通过“河谷”损失景观来研究Muon：在该景观中，有效的训练进展沿着平坦、低曲率的主体子空间（河流）进行，而高曲率的支配方向则形成陡峭的谷壁并引发振荡。我们通过实证表明，虽然Muon的正交化通过增加主体分量来加速河流进展，但它同时也放大了支配方向的噪声，导致轨迹出现振荡。基于这一发现，我们提出了具有稳定梯度评估的随时Muon优化器（AMUSE），该方法集成了Muon的快速主体……

    arXiv:2605.22432v3 Announce Type: replace  Abstract: Modern deep learning commonly relies on AdamW with prescribed learning rate schedules, but recent works challenge both components: Schedule-Free optimization removes explicit schedules via iterate averaging, and Muon improves the update geometry by orthogonalizing momentum for matrix parameters. Despite Muon's strong empirical performance, its underlying mechanism remains partially understood. We study Muon through the river-valley loss landscape, where useful training progress occurs along a flat, low-curvature bulk subspace (the river), while high-curvature dominant directions form steep valley walls that induce oscillations. We empirically show that while Muon's orthogonalization accelerates river progress by increasing the bulk component, it also amplifies dominant-direction noise, causing oscillatory trajectories. Building on this, we propose Anytime MUon with Stable gradient Evaluation (AMUSE), which integrates Muon's rapid bul
    
[^305]: 广义函数方差分析的结构刻画

    A Structural Characterization of Generalized Functional ANOVA

    [https://arxiv.org/abs/2605.18422](https://arxiv.org/abs/2605.18422)

    该论文首次对依赖输入情形下广义函数方差分析分解的各分量给出显式结构刻画，证明每个分量所在空间是一个与分布无关的固定参考空间除以相应边缘密度，并构造了显式 Riesz 基使各分量获得唯一且稳定的展开。

    

    函数方差分析是非参数统计与可解释机器学习中的一种基本工具：它将任意平方可积函数分解为阶数递增的效应。对于独立输入，这种分解几十年来已被充分理解。而对于实际中最常见的依赖输入情形，其各分量仅通过正交性约束来定义，现有方法只能通过约束优化、截断或离散化来近似它们。在这项工作中，我们对比于 $[0,1]^d$ 上且密度上方有界并远离零的输入，对这些分量进行了显式刻画。我们证明，包含每个分量的空间是一个固定的“参考”空间，该空间与分布无关，仅需除以相应的边缘密度，并且该权重在相差一个尺度因子的意义下是唯一的。随后，我们构造了一个显式的 Riesz 基，使得每个分量在其中具有唯一且稳定的展开……

    arXiv:2605.18422v3 Announce Type: replace-cross  Abstract: Functional ANOVA is a fundamental tool in nonparametric statistics and interpretable machine learning: it decomposes any square-integrable function into effects of increasing order. For independent inputs, this decomposition has been well understood for decades. For dependent inputs, the most common situation in practice, the components are defined only through orthogonality constraints, and existing methods can only approximate them by constrained optimization, truncation or discretization. In this work, we characterize these components explicitly for inputs supported on $[0,1]^d$ whose density is bounded above and away from zero. We prove that the space containing each component is a fixed \emph{reference} space, independent of the distribution, divided by the corresponding marginal density, and that this weight is unique up to scale. We then construct an explicit Riesz basis in which every component has a unique and stable e
    
[^306]: MixCount数据集：面向开放词汇目标计数的大规模精确标注

    The MixCount Dataset: Exact Annotations at Scale for Open-Vocabulary Object Counting

    [https://arxiv.org/abs/2605.18063](https://arxiv.org/abs/2605.18063)

    本文提出MixCount数据集与基准，通过自动化流水线大规模合成图像、细粒度文本描述及构建即精确的标注，解决了现有目标计数数据集标注错误多、真实数据难标注的问题，并揭示现有最先进模型在此基准上性能严重退化。

    

    目标计数是一项基础性视觉任务，已历经十余年的专门研究，然而最先进的模型在评估包含高总数目标、混合物体或复杂背景的真实世界数据时仍会系统性地失败。我们证明了使用精确标注的训练数据能够显著减少这些失败。标注真实数据恰恰在其最重要的地方最为困难，因为密集场景需要逐个实例进行标注，且现有数据集包含大量错误。合成替代方案虽然消除了标注成本，但缺乏多样性和真实性。我们通过MixCount来解决这一问题，这是一个目标计数数据集和基准，其标注在构建过程中即保证精确。一个自动化流水线能够大规模合成图像、细粒度文本描述和标注，消除了困扰先前数据集的标注错误。在最先进模型上对MixCount进行评估，暴露了严重的性能退化……

    arXiv:2605.18063v2 Announce Type: replace-cross  Abstract: Object counting is a foundational vision task with over a decade of dedicated research, yet state-of-the-art models still fail systematically when evaluated on real-world data with high total count, mixed objects, or a complex background. We show that training data with exact annotations substantially reduces these failures. Annotating real data is hardest exactly where it matters most, since a dense scene has to be labeled instance by instance, and existing datasets contain numerous errors. Synthetic alternatives remove the annotation cost but lack diversity and realism. We address this with MixCount, a dataset and benchmark for object counting whose annotations are exact by construction. An automatic pipeline synthesizes images, fine-grained textual descriptions and annotations at scale, eliminating the labeling errors that plague prior datasets. Evaluating state-of-the-art models on MixCount exposes severe degradation and pr
    
[^307]: ProxyKV：面向高效长上下文大语言模型推理的跨模型代理剪枝框架

    ProxyKV: Cross-Model Proxy Pruning for Efficient Long-Context LLM Inference

    [https://arxiv.org/abs/2605.16360](https://arxiv.org/abs/2605.16360)

    ProxyKV提出跨模型代理剪枝框架，将KV缓存重要性评分异步卸载至轻量级同家族小模型代理，并通过HybridAxialMapper与多粒度混合损失实现跨模型对齐，从而兼顾低延迟与高精度，突破KV缓存内存墙限制、实现高效长上下文LLM推理。

    

    大语言模型（LLM）的高效长上下文推理严重受限于键值缓存内存墙，然而现有的剪枝方法迫使研究者在牺牲精度的低延迟启发式方法与产生极高预填充开销的高精度重建方法之间做出抉择。为弥合这一评分成本与精度之间的差距，我们提出了ProxyKV，这是一个跨模型代理剪枝框架，它将重要性评分任务卸载至一个轻量级的同家族小模型代理，该代理与大型目标模型异步执行。为弥合异构模型之间的架构鸿沟，我们设计了HybridAxialMapper，将时间特征提取与跨注意力头对齐解耦，并辅以多粒度混合损失，将学习目标从僵化的回归转向相对排序一致性。在涵盖从7B起步目标模型的Llama-3.1、Qwen-2.5和Qwen-3家族上的实验表明（摘要在此处截断）

    arXiv:2605.16360v2 Announce Type: replace-cross  Abstract: Efficient long-context inference in Large Language Models (LLMs) is severely constrained by the Key-Value (KV) cache memory wall, yet existing pruning methods force a choice between   low-latency heuristics that sacrifice precision and high-precision reconstruction methods that incur prohibitive prefilling overhead. To bridge this scoring-cost--accuracy gap, we propose   ProxyKV, a cross-model proxy pruning framework that offloads importance scoring to a lightweight intra-family Small-Model Proxy executed asynchronously to the Large-Model Target. To bridge   the architectural gap between heterogeneous models, we design the HybridAxialMapper, which disentangles temporal feature extraction from cross-head alignment, together with a   Multi-Granularity Hybrid Loss that shifts the learning objective from rigid regression to relative ranking consistency. Across the Llama-3.1, Qwen-2.5, and Qwen-3 families spanning targets   from 7B 
    
[^308]: 持续离散化：用于贝叶斯推断的均值漂移相互作用粒子系统

    To discretize continually: Mean shift interacting particle systems for Bayesian inference

    [https://arxiv.org/abs/2605.14142](https://arxiv.org/abs/2605.14142)

    本文提出了基于均值漂移的相互作用粒子系统，通过最小化与目标分布的最大均值差异（MMD）构建少量加权样本的求积规则来近似贝叶斯积分，该方法对未知归一化常数不变，支持无梯度与梯度引导两种实现，收敛快且能处理各向异性、多模态及高维问题。

    

    在给定未归一化密度的情况下，关于概率分布进行积分是贝叶斯推断及其他领域的核心任务。我们提出了通过少量加权样本（即求积规则）来近似此类期望的新方法，该方法由一个相互作用粒子系统构建，该系统最小化与目标分布之间的最大均值差异（MMD）。这些方法将经典的均值漂移算法以及近期针对经验分布的最优量化算法扩展到了连续分布的情形。关键的是，我们的方法所创建的MMD最小化动力学对未知的归一化常数具有不变性，同时还支持无梯度和梯度引导两种实现方式。由此得到的均值漂移相互作用粒子系统收敛迅速，能够捕获各向异性和多模态特性，避免模式坍塌，并且可扩展到高维情形。我们展示了它们的……

    arXiv:2605.14142v2 Announce Type: replace-cross  Abstract: Integration against a probability distribution given its unnormalized density is a central task in Bayesian inference and other fields. We introduce new methods for approximating such expectations with a small set of weighted samples---i.e., a quadrature rule---constructed via an interacting particle system that minimizes maximum mean discrepancy (MMD) to the target distribution. These methods extend the classical mean shift algorithm, as well as recent algorithms for optimal quantization of empirical distributions, to the case of continuous distributions. Crucially, our approach creates dynamics for MMD minimization that are invariant to the unknown normalizing constant; they also admit both gradient-free and gradient-informed implementations. The resulting mean shift interacting particle systems converge quickly, capture anisotropy and multi-modality, avoid mode collapse, and scale to high dimensions. We demonstrate their per
    
[^309]: softmax自注意力中临界逆温度背后的模型无关缩放规则

    A model-agnostic scaling rule behind the critical inverse temperature in softmax self-attention

    [https://arxiv.org/abs/2605.12697](https://arxiv.org/abs/2605.12697)

    该论文提出了一个模型无关的通用理论，证明softmax自注意力的临界逆温度尺度由注意力行的间隙计数函数 $N_n$ 决定，从而统一解释了此前不同缩放定律（$(\log n)^{1/2}$、$\log n$、$(\log n)^2$）之间的差异，并为注意力得分族提供了直接的诊断工具。

    

    基于长度的logit重新缩放被广泛用于稳定长上下文自注意力，但现有分析和方法针对上下文长度 $n$ 提出了不同的逆温度定律，范围从 $(\log n)^{1/2}$ 到 $\log n$ 再到 $(\log n)^2$。我们提供了一个通用理论，表明临界尺度由每个注意力行的间隙计数函数 $N_n$ 决定，而无需指定模型结构的具体细节。通过计算从最大值开始的每个间隙内有多少竞争者，我们定义了一个上尾累积尺度，并证明它给出了softmax集中现象的临界逆温度尺度：低于该尺度时，顶级竞争者仍未被分离；高于该尺度时，注意力熵发生坍缩。该框架为缩放定律如何随 $N_n$ 变化提供了一个模型无关的更高层次解释，并为注意力得分族提供了直接的诊断工具，涵盖从理想化的理论……（原文摘要在此处截断）

    arXiv:2605.12697v2 Announce Type: replace-cross  Abstract: Length-dependent logit rescaling is widely used to stabilize long-context self-attention, but existing analyses and methods suggest different inverse-temperature laws for the context length $n$, ranging from $(\log n)^{1/2}$ to $\log n$ and $(\log n)^2$. We provide a general theory showing that the critical scale is determined by the gap-counting function $N_n$ of each attention row, without specifying the details of the model structure. Counting how many competitors lie within each gap from the maximum, we define an upper-tail accumulation scale and prove that it gives the critical inverse-temperature scale for softmax concentration: below this scale, the top competitors remain unseparated, whereas above it, the attention entropy collapses. This framework provides a model-agnostic, higher-level explanation of how scaling laws vary with $N_n$, and yields a direct diagnostic for attention-score families, from idealized theoretic
    
[^310]: $\xi$-DPO：通过比率奖励边际的直接偏好优化

    $\xi$-DPO: Direct Preference Optimization via Ratio Reward Margin

    [https://arxiv.org/abs/2605.10981](https://arxiv.org/abs/2605.10981)

    该论文深入分析了SimPO中超参数$\beta$和$\gamma$的作用机制，发现$\beta$主要用于过滤噪声样本且$\gamma$的语义与扩大奖励差距不对齐，并据此提出了通过比率奖励边际改进的$\xi$-DPO方法。

    

    无参考的偏好优化已成为从人类反馈中进行强化学习（RLHF）的一种高效替代方案，其中简单偏好优化通过一个简单的目标消除了显式的参考模型，展现出强大的性能。然而，SimPO中超参数$\beta$和$\gamma$的联合调整仍然是一个核心挑战。我们认为这一困难源于SimPO中的边际公式在具有不同奖励差距结构的数据集之间不易解释。为了更好地理解这一问题，我们对SimPO进行了全面分析，发现$\beta$不仅仅是作为奖励缩放因子，其主要功能是过滤噪声样本，而SimPO定义的奖励边际$\gamma$在语义上并未与显式扩大被选择和被拒绝响应之间的奖励差距很好地对齐。受这些观察的启发，我们（摘要在此处被截断）

    arXiv:2605.10981v2 Announce Type: replace-cross  Abstract: Reference-free preference optimization has emerged as an efficient alternative to reinforcement learning from human feedback, with Simple Preference Optimization(SimPO) demonstrating strong performance by eliminating the explicit reference model through a simple objective. However, the joint tuning of the hyperparameters $\beta$ and $\gamma$ in SimPO remains a central challenge. We argue that this difficulty arises because the margin formulation in SimPO is not easily interpretable across datasets with different reward gap structures. To better understand this issue, we conduct a comprehensive analysis of SimPO and find that $\beta$, rather than merely serving as a reward scaling factor, primarily functions to filter noisy samples, while the reward margin $\gamma$ defined by SimPO is not semantically well aligned with explicitly enlarging the reward gap between chosen and rejected responses. Motivated by these observations, we 
    
[^311]: STEPS：面向推理的选择性同策略自蒸馏方法

    STEPS: Selective On-Policy Self-Distillation for Reasoning

    [https://arxiv.org/abs/2605.10194](https://arxiv.org/abs/2605.10194)

    STEPS通过选择性地控制自蒸馏的位置、方向与持续时间——对关键片段施加前向KL、对错误片段施加反向KL，并在短暂蒸馏后过渡到纯GRPO——在多个模型的数学推理强化学习训练中显著超越GRPO。

    

    同策略自蒸馏（OPSD）让模型在特权上下文下充当自己的教师，为模型自身的推理轨迹提供token级别的监督。然而，在我们的数学强化学习场景中，持续的全token指导可能会损害训练效果——这种指导可能不必要地约束非关键token，并强化由推理时不可获得的特权信息所引入的偏差。基于这些风险，我们提出了STEPS，一个选择性的OPSD框架，用于控制蒸馏的位置、方向和持续时间。STEPS识别学生模型生成轨迹中的关键片段，对关键片段应用前向KL散度、对错误片段应用反向KL散度，并在短暂的蒸馏阶段后逐渐过渡到纯GRPO训练。在来自三个模型家族的四个模型上，STEPS的平均准确率均优于GRPO。在Qwen3-8B上，使用强标注器时，STEPS在四个数学基准和GPQA-Diamond上的平均准确率实现了2.76%的绝对提升。

    arXiv:2605.10194v2 Announce Type: replace  Abstract: On-policy self-distillation (OPSD) uses a model as its own teacher under privileged context, providing token-level supervision on the model's own reasoning trajectories. However, persistent all-token guidance can degrade training in our math RL setting. Such guidance may unnecessarily constrain non-critical tokens and reinforce biases induced by privileged information unavailable at inference. Motivated by these risks, we propose STEPS, a selective OPSD framework that controls the location, direction, and duration of distillation. STEPS identifies critical spans in student rollouts, applies forward KL to key spans or reverse KL to error spans, and gradually transitions to pure GRPO after a short distillation phase. Across four models from three families, STEPS improves mean accuracy over GRPO. On Qwen3-8B, it raises average accuracy across four math benchmarks and GPQA-Diamond by an absolute 2.76% with a strong annotator. Using the t
    
[^312]: 归一化残差网络中缩放行为的定性测试风险机制

    A Qualitative Test-Risk Mechanism for Scaling Behavior in Normalized Residual Networks

    [https://arxiv.org/abs/2605.08297](https://arxiv.org/abs/2605.08297)

    本文提出了一个统一理论框架，将归一化残差网络深度扩展带来的缩放行为分解为表示增益、优化增益和泛化迁移，并证明了在零初始化一阶下降条件下扩展后的模型能以高概率获得严格更优的测试风险。

    

    缩放行为，即测试性能通常随着模型规模和数据量的增加而提升，是现代深度学习中的核心经验现象，但其理论基础仍不完整。在本文中，我们研究归一化残差网络中的深度扩展问题：从一个在旧假设类中训练好的模型出发，我们在中间层插入一个新的残差块，并探讨这种扩展何时能够带来可证明的测试风险改进。我们开发了一个统一框架，将该问题分解为表示增益、优化增益和泛化迁移三个部分。首先，在零初始化附近的一阶下降条件下，我们证明扩展后的假设类以高概率包含一个辅助跳板模型，其测试风险严格小于原始模型。其次，在针对后归一化残差架构量身定制的范数控制条件下，我们建立了基于范数的R……

    arXiv:2605.08297v2 Announce Type: replace-cross  Abstract: The scaling behavior, in which test performance often improves as model size and data increase, is a central empirical phenomenon in modern deep learning, yet its theoretical basis remains incomplete. In this paper, we study depth expansion in normalized residual networks: starting from a trained model in an old hypothesis class, we insert a new residual block at an intermediate layer and ask when such an expansion can yield a provable improvement in test risk. We develop a unified framework that decomposes this question into representational gain, optimization gain, and generalization transfer. First, under a first-order descent condition near zero initialization, we prove that the expanded hypothesis class contains an auxiliary jumpboard model with strictly smaller test risk than the original model with high probability. Second, under norm control tailored to post-normalized residual architectures, we establish a norm-based R
    
[^313]: 模型合并：基础与算法

    Model Merging: Foundations and Algorithms

    [https://arxiv.org/abs/2605.01580](https://arxiv.org/abs/2605.01580)

    本论文提出模型合并作为深度学习的替代范式，直接在权重空间合并独立训练的神经网络而无需优化或原始训练数据，并引入了基于Frank-Wolfe优化的循环一致合并算法C²M³，可将多个网络对齐至无参考的共享参数空间。

    

    现代深度学习通常将模型视为独立的产物：独立训练、针对特定目的进行专业化，并在出现更好的版本时被替换。本论文研究模型合并作为一种替代范式：直接在权重空间中合并独立训练的神经网络，几乎不需要或完全不需要优化，也无需访问原始训练数据。本论文考虑两种主要情形。在单任务设置中，模型共享相同目标但初始化不同，我们提出了C²M³，一种基于Frank-Wolfe优化的循环一致合并算法。C²M³将多个网络对齐到一个共享的、无参考的参数空间中，使权重平均变得有意义，而不偏向任何单个模型。在多任务设置中，模型从相同的预训练初始化出发针对不同下游任务进行微调，我们首先发展了一个理论……（摘要原文在此处截断）

    arXiv:2605.01580v2 Announce Type: replace-cross  Abstract: Modern deep learning usually treats models as separate artifacts: trained independently, specialized for particular purposes, and replaced when improved versions appear. This thesis studies model merging as an alternative paradigm: combining independently trained neural networks directly in weight space, with little or no optimization and without requiring access to the original training data.   The thesis considers two main regimes. In the single-task setting, where models share an objective but differ in initialization, we introduce C$^2$M$^3$, a cycle-consistent merging algorithm based on Frank-Wolfe optimization. C$^2$M$^3$ aligns multiple networks into a shared, reference-free parameter space, making weight averaging meaningful without privileging any individual model.   In the multi-task setting, where models are fine-tuned for different downstream tasks from a common pretrained initialization, we first develop a theoreti
    
[^314]: 解耦下降：通过近似消息传递实现测试误差的精确追踪

    Decoupled Descent: Exact Test Error Tracking Via Approximate Message Passing

    [https://arxiv.org/abs/2604.27883](https://arxiv.org/abs/2604.27883)

    该论文提出了解耦下降（DD）训练算法，利用近似消息传递理论迭代消除数据复用带来的偏差，使训练误差能够渐近精确追踪测试误差，从而实现零成本验证和100%的数据利用率。

    

    在高维模型训练中，全批量梯度下降（及其变体）由于对训练数据精确实现的偏向逐渐增强而受到影响；这引发了系统性的“泛化鸿沟”，使得训练误差成为测试误差的不可靠代理指标。现有方法要么通过复杂的分析论证这一鸿沟是无害的，要么牺牲部分数据用作验证集。与之相反，我们提出了“解耦下降”（DD），一种新颖的基于理论的训练算法，它满足一个训练-测试恒等式——即使底层损失函数是非凸的，DD也能强制训练误差渐近地追踪测试误差（针对风格化的高斯混合模型）。在这一特定情形下，DD利用近似消息传递理论，迭代地消除因数据复用而产生的偏差，严格证明了零成本验证和100%数据利用率的可行性。此外，DD由一个低维状态演化方程所支配（摘要在此处被截断，后续内容不完整）。

    arXiv:2604.27883v2 Announce Type: replace-cross  Abstract: In high dimensional model training, full-batch gradient descent (and its variants) suffers due to progressively stronger biasing towards the exact realization of training data; this drives the systematic "generalization gap", where the train error becomes an unreliable proxy for test error. Existing approaches either argue this gap is benign through complex analysis or sacrifice data to a validation set. In contrast, we introduce decoupled descent (DD), a novel theory-based training algorithm that satisfies a train-test identity--enforcing the train error to asymptotically track the test error for stylized Gaussian mixture models, even when the underlying loss is non-convex. Within this specific regime, leveraging approximate message passing theory, DD iteratively cancels the biases due to data reuse, rigorously demonstrating the feasibility of zero-cost validation and 100% data utilization. Moreover, DD is governed by a low-di
    
[^315]: 基于得分函数的状态依赖迁移率有效朗之万动力学建模

    Score-Based Modeling of Effective Langevin Dynamics with State-Dependent Mobility

    [https://arxiv.org/abs/2604.23952](https://arxiv.org/abs/2604.23952)

    该论文将基于得分的随机降阶朗之万建模框架从恒定迁移率推广至状态依赖迁移率，利用广义涨落-耗散定理的精确有限时滞形式，通过仅依赖稳态得分的最小二乘问题进行校准，使模型能够再现系统的稳态密度与目标观测量的有限时滞关联函数。

    

    在先前的工作 [L. T. Giorgini, Phys. Rev. E 114, L012102 (2026)] 中，我们引入了一类随机降阶模型，该模型通过构造方式再现观测变量的稳态密度与短时关联，其采用的是恒定迁移率矩阵以及得分（score），即该密度的对数梯度。本文将该框架推广至状态依赖的迁移率情形，并对其进行校准，使模型还能再现所选目标观测量的有限时滞关联函数。校准利用了广义涨落-耗散定理的精确有限时滞形式，该形式将滞后关联的时间导数表示为对观测态对的平均值，且关于迁移率是线性的。当迁移率在已知场构成的基上展开时，其系数可通过仅涉及稳态得分的最小二乘问题求得，而观测量与基函数则通过数据驱动的诊断方法加以选择。

    arXiv:2604.23952v4 Announce Type: replace-cross  Abstract: In a previous work [L. T. Giorgini, Phys. Rev. E 114, L012102 (2026)], we introduced stochastic reduced-order models that reproduce by construction the stationary density and short-time correlations of the observed variables, using a constant mobility matrix and the score, the gradient of the logarithm of this density. Here we generalize the framework to state-dependent mobilities, calibrated so that the model also reproduces the finite-lag correlation functions of chosen target observables. The calibration uses exact finite-lag forms of the generalized fluctuation-dissipation theorem, which express time derivatives of lagged correlations as averages over observed pairs of states and are linear in the mobility. When the mobility is expanded on a basis of known fields, its coefficients follow from a least-squares problem involving only the stationary score, and the observables and basis are selected by data-driven diagnostics. O
    
[^316]: 一步式基于分数的密度比估计

    One-Step Score-Based Density Ratio Estimation

    [https://arxiv.org/abs/2604.10672](https://arxiv.org/abs/2604.10672)

    提出了一种部分解析、无需求解器的一步式分数密度比估计框架OS-DRE，通过将时间分数分解为空间分量并用解析径向基函数表示时间分量，在保持估计精度的同时大幅提升计算效率。

    

    密度比估计（DRE）是量化概率分布之间差异的一种有用工具，但现有方法通常需要在估计质量与计算效率之间进行权衡。经典的直接DRE方法在推理阶段通常效率较高，但当分布之间的差异较大时，其性能可能会严重下降。相比之下，基于分数（score-based）的DRE方法在这类场景中往往能给出更准确的估计，但它们通常需要大量重复的函数求值和数值积分。我们提出了一步式基于分数的密度比估计（OS-DRE），这是一个部分解析且无需求解器的框架，旨在结合这两类方法的互补优势。OS-DRE将时间分数分解为空间分量与时间分量，并用解析的径向基函数（RBF）框架来表示后者。这一形式将原本难以处理的（摘要在此处被截断）

    arXiv:2604.10672v3 Announce Type: replace-cross  Abstract: Density ratio estimation (DRE) is a useful tool for quantifying discrepancies between probability distributions, but existing approaches often involve a trade-off between estimation quality and computational efficiency. Classical direct DRE methods are usually efficient at inference time, yet their performance can seriously deteriorate when the discrepancy between distributions is large. In contrast, score-based DRE methods often yield more accurate estimates in such settings, but they typically require considerable repeated function evaluations and numerical integration. We propose One-step Score-based Density Ratio Estimation (OS-DRE), a partly analytic and solver-free framework designed to combine these complementary advantages. OS-DRE decomposes the time score into spatial and temporal components, representing the latter with an analytic radial basis function (RBF) frame. This formulation converts the otherwise intractable 
    
[^317]: 一种用于高维系统贝叶斯推断的张量链框架：在MIMO检测与信道解码中的应用

    A Tensor-Train Framework for Bayesian Inference in High-Dimensional Systems: Applications to MIMO Detection and Channel Decoding

    [https://arxiv.org/abs/2604.05890](https://arxiv.org/abs/2604.05890)

    该论文提出了一种张量链（TT）贝叶斯推断框架，利用联合对数后验概率的精确低秩TT表示及基于截断泰勒级数初始化的TT-cross算法，实现高维离散输入加性噪声模型中可处理的近似最优推断，并成功应用于MIMO检测与信道解码两大经典通信问题。

    

    arXiv:2604.05890v2 公告类型：replace-cross 摘要：高维离散输入加性噪声模型中的贝叶斯推断是通信系统中的一项根本性挑战，因为所需的联合后验概率（APP）质量函数的支撑集随未知变量数量的增加呈指数级增长。在本工作中，我们提出了一种张量链（TT）框架，用于在离散输入加性噪声模型中进行可处理的、近似最优的贝叶斯推断。其核心洞察在于，联合对数APP质量函数在TT格式下具有精确的低秩表示，从而实现紧凑的存储与高效的计算。为了恢复符号级的APP边缘分布，我们开发了一种实用的推断流程，该流程使用以截断泰勒级数初始化的TT-cross算法来近似对数后验的指数函数。为展示该方法的通用性，我们针对两个经典的通信问题——线性观测模型...（摘要被截断）

    arXiv:2604.05890v2 Announce Type: replace-cross  Abstract: Bayesian inference in high-dimensional discrete-input additive noise models is a fundamental challenge in communication systems, as the support of the required joint a posteriori probability (APP) mass function grows exponentially with the number of unknown variables. In this work, we propose a tensor-train (TT) framework for tractable, near-optimal Bayesian inference in discrete-input additive noise models. The central insight is that the joint log-APP mass function admits an exact low-rank representation in the TT format, enabling compact storage and efficient computations. To recover symbol-wise APP marginals, we develop a practical inference procedure that approximates the exponential of the log-posterior using a TT-cross algorithm initialized with a truncated Taylor-series. To demonstrate the generality of the approach, we derive explicit low-rank TT constructions for two canonical communication problems: the linear observ
    
[^318]: PaperRecon：通过论文重构刻画AI智能体的科学写作能力

    PaperRecon: Characterizing Scientific Writing Capabilities of AI Agents through Paper Reconstruction

    [https://arxiv.org/abs/2604.01128](https://arxiv.org/abs/2604.01128)

    PaperRecon提出了一种新颖的论文重构评估框架，通过让AI智能体依据已有论文的结构化概要重构完整论文并与原文对比，从内容覆盖度和幻觉两个维度全面刻画智能体的科学写作能力。

    

    随着编码智能体（coding agents）已经能够生成完整的研究论文，评估其实际写作质量与潜在风险变得至关重要。现有的评估主要依赖整体评审分数，这种方式衡量的是论文是否达到录用水准，但对各个智能体具体如何写作缺乏深入洞察。我们提出了论文重构评估（Paper Reconstruction Evaluation，简称PaperRecon），这是一个从多个角度刻画科学写作能力的新型框架。PaperRecon将科学写作任务形式化为一个重构问题：给定源自一篇已有论文的结构化概要及相关辅助资源，智能体需要重构出完整论文，随后将其与原论文直接对比。我们评估科学写作的两个核心方面：内容覆盖度通过针对各章节的评分标准衡量重构论文对预期科学内容的捕捉程度，而幻觉分析……（摘要原文在此处截断）

    arXiv:2604.01128v2 Announce Type: replace-cross  Abstract: As coding agents become capable of generating entire research papers, assessing their actual writing quality and risks has become critical. Existing evaluations primarily rely on overall review scores, which assess acceptance-worthiness but provide limited insight into how individual agents write. We introduce $\textbf{Paper Reconstruction Evaluation}$ (PaperRecon), a novel framework for characterizing scientific writing capabilities from multiple perspectives. PaperRecon formulates scientific writing as a reconstruction task. Given a structured overview and supporting resources derived from an existing paper, an agent reconstructs the full paper, which is then directly compared with the original. We evaluate two core aspects of scientific writing. $\textbf{Content Coverage}$ measures how well the reconstructed paper captures the intended scientific content using section-specific rubrics, while $\textbf{Hallucination}$ analysis
    
[^319]: 谱紧凑训练：通过永久截断SVD和Stiefel流形QR回缩实现内存高效训练，以及在预训练模型上的负面结果

    Spectral Compact Training: Memory-Efficient Training via Permanent Truncated SVD and Stiefel QR Retraction, with Negative Results on Pretrained Models

    [https://arxiv.org/abs/2604.00733](https://arxiv.org/abs/2604.00733)

    谱紧凑训练（SCT）通过将权重矩阵永久存储为截断SVD因子并在Stiefel流形上做QR回缩，实现了极致的内存效率（每层MLP内存减少199倍，可在16GB设备上运行70B规模模型的训练步骤），但负面结果表明该方法无法有效微调预训练模型。

    

    谱紧凑训练（SCT）将每个权重矩阵永久存储为截断SVD因子（W = U diag(s) V^T），从不构建稠密矩阵，并在每次优化器更新后通过QR分解将U和V回缩到Stiefel流形上。本修订版（v3）保留了原有的内存基准测试结果，纠正了我们此前对收敛差距的解读，并补充了后续实验。（1）内存方面的结论得到复现：在秩为32时，每个MLP层的训练内存减少199.1倍；一个70B规模形状的模型的完整训练步骤可以在16 GB的Steam Deck上运行，其参数和优化器状态仅占用7.2 GB（由元素数量计算得出），而稠密FP32 Adam需要1,245 GB；另一次独立运行测得FP64下的峰值常驻内存为13.4 GB。这是单步训练的内存测试，而非训练完成的模型。（2）质量方面的结论在预训练模型上不成立。使用SCT微调SmolLM2-1.7B时，无论秩取32到256之间的任何值，损失都停滞在4.2至4.5，而稠密训练可达到1.29。版本……

    arXiv:2604.00733v3 Announce Type: replace-cross  Abstract: Spectral Compact Training (SCT) stores every weight matrix as permanent truncated SVD factors, W = U diag(s) V^T, never builds the dense matrix, and retracts U and V onto the Stiefel manifold by QR after each optimizer step. This revision (v3) keeps the original memory benchmarks, corrects our earlier reading of the convergence gap, and adds follow-up experiments. (1) The memory claim reproduces: 199.1x less training memory per MLP layer at rank 32, and one full training step of a 70B-shaped model runs on a 16 GB Steam Deck, with 7.2 GB of parameter and optimizer state (computed from element counts) against 1,245 GB for dense FP32 Adam; a separate run measured 13.4 GB peak resident memory in FP64. This is a memory test on one step, not a trained model. (2) The quality claim does not hold on pretrained models. Fine-tuning SmolLM2-1.7B with SCT plateaus at loss 4.2 to 4.5 against 1.29 dense at every rank from 32 to 256. Versions 
    
[^320]: 电路启发的高阶神经网络：推进人工神经元动力学研究

    Advancing Artificial Neuron Dynamics in Circuit-inspired High-order Neural Networks

    [https://arxiv.org/abs/2603.23977](https://arxiv.org/abs/2603.23977)

    该论文提出电路启发的高阶神经网络（CHONN），通过在计算模块内级联遵循基尔霍夫电路定律的神经元 compartments，建立了级联深度与动力学阶数之间的数学关系，使高阶动力学能够独立于网络深度构建，并证明级联结构在精度与效率上均优于并行结构。

    

    神经网络的设计大多聚焦于人工神经元之间的连接方式，而其内部动力学的计算潜力仍未得到充分探索。受神经元间电学耦合的启发，我们提出了电路启发的高阶神经网络（CHONN），该方法在计算模块内部直接级联受基尔霍夫电路定律支配的神经元 compartments。我们建立了 compartment 级联深度与动力学阶数之间的数学关系，使结构化的高阶动力学可以独立于网络深度进行构建。受控实验表明，与模块间堆叠相比，模块内级联在多个阶数上降低了导数误差，并增强了局部扰动对远处视觉特征的影响。在相同计算成本下，级联结构也优于并行结构。在偏微分方程等任务上的实验（摘要原文在此处截断）……

    arXiv:2603.23977v3 Announce Type: replace-cross  Abstract: Neural network design has largely focused on how artificial neurons are connected, while the computational potential of their internal dynamics remains underexplored. Inspired by electrical coupling between neuronal compartments, we introduce circuit-inspired high-order neural networks (CHONN), which directly cascade compartments governed by Kirchhoff's circuit laws within a computational block. We establish a mathematical relationship between compartment cascade depth and dynamical order, enabling structured higher-order dynamics to be constructed independently of network depth. Controlled experiments show that intra-block cascades reduce derivative errors across multiple orders compared with inter-block stacking and strengthen the effects of local perturbations on distant visual features. Cascaded structures also outperform parallel counterparts at the same computational cost. Experiments on partial differential equations and
    
[^321]: 双门控认知时间膨胀：异步多智能体强化学习中的自主计算调节

    Dual-Gated Epistemic Time-Dilation: Autonomous Compute Modulation in Asynchronous MARL

    [https://arxiv.org/abs/2603.23722](https://arxiv.org/abs/2603.23722)

    该论文提出ETD-MAPPO，通过融合策略熵（偶然不确定性）与双评论家状态值分歧（认知不确定性）的双门控认知触发器，使智能体在异步MARL中自主调节推理频率，突破边缘设备计算预算的部署瓶颈。

    

    尽管多智能体强化学习（MARL）算法在复杂连续域中取得了前所未有的成功，但其标准部署严格遵循同步操作范式。在该范式下，智能体普遍被迫在每一个微帧都执行深度神经网络推理，而不论其是否具有即时必要性。这种密集的吞吐量成为在热预算和代谢预算高度受限的边缘设备上进行物理部署的根本性障碍。我们提出了认知时间膨胀MAPPO（ETD-MAPPO），并为其增强了双门控认知触发器。智能体不再依赖僵化的帧跳过机制（宏动作），而是通过解读偶然不确定性（通过其策略的香农熵）和认知不确定性（通过双评论家架构中的状态值分歧）来自主调节其执行频率。为实现这一点，我们将环境构建为一个Se……

    arXiv:2603.23722v3 Announce Type: replace-cross  Abstract: While Multi-Agent Reinforcement Learning (MARL) algorithms achieve unprecedented successes across complex continuous domains, their standard deployment strictly adheres to a synchronous operational paradigm. Under this paradigm, agents are universally forced to execute deep neural network inferences at every micro-frame, regardless of immediate necessity. This dense throughput acts as a fundamental barrier to physical deployment on edge-devices where thermal and metabolic budgets are highly constrained. We propose Epistemic Time-Dilation MAPPO (ETD-MAPPO), augmented with a Dual-Gated Epistemic Trigger. Instead of depending on rigid frame-skipping (macro-actions), agents autonomously modulate their execution frequency by interpreting aleatoric uncertainty (via Shannon entropy of their policy) and epistemic uncertainty (via state-value divergence in a Twin-Critic architecture). To format this, we structure the environment as a Se
    
[^322]: 从先验到专家：通过分布收缩强化学习微调实现高效技能掌握

    From Prior to Pro: Efficient Skill Mastery via Distribution Contractive RL Finetuning

    [https://arxiv.org/abs/2603.10263](https://arxiv.org/abs/2603.10263)

    该论文提出DICE-RL框架，将强化学习视为“分布收缩”算子，通过结合选择性行为正则化与价值引导动作选择的稳定残差离策略微调方法，把预训练的扩散/流生成式机器人策略从宽泛的行为先验精炼为高性能专家策略，实现从高维像素输入直接掌握复杂长时程操作技能。

    

    我们提出了分布收缩强化学习，这是一个将强化学习（RL）用作“分布收缩”算子来精炼预训练生成式机器人策略的框架。DICE-RL通过放大来自在线反馈中的高成功率行为，将预训练的行为先验转化为高性能的“专家”策略。我们首先预训练一个基于扩散或流的策略以获得广泛的行为覆盖，然后使用一个稳定且样本高效的残差离策略RL框架对其进行微调，该框架将选择性行为正则化与价值引导的动作选择相结合。大量实验与分析表明，DICE-RL能够可靠地提升性能，并具有出色的稳定性和样本效率。它能够在仿真和真实机器人上，直接从高维像素输入掌握复杂的长时程操作技能。项目网站：https://zhanyisun.github.io/dice.rl.2026/。

    arXiv:2603.10263v3 Announce Type: replace-cross  Abstract: We introduce Distribution Contractive Reinforcement Learning (DICE-RL), a framework that uses reinforcement learning (RL) as a "distribution contraction" operator to refine pretrained generative robot policies. DICE-RL turns a pretrained behavior prior into a high-performing "pro" policy by amplifying high-success behaviors from online feedback. We pretrain a diffusion- or flow-based policy for broad behavioral coverage, then finetune it with a stable, sample-efficient residual off-policy RL framework that combines selective behavior regularization with value-guided action selection. Extensive experiments and analyses show that DICE-RL reliably improves performance with strong stability and sample efficiency. It enables mastery of complex long-horizon manipulation skills directly from high-dimensional pixel inputs, both in simulation and on a real robot. Project website: https://zhanyisun.github.io/dice.rl.2026/.
    
[^323]: 轨迹即状态：LLM智能体团队的精确信用分配

    The Trace Is the State: Exact Credit Assignment for LLM Agent Teams

    [https://arxiv.org/abs/2603.06859](https://arxiv.org/abs/2603.06859)

    提出C3方法，通过在决策点替换单条消息并继续运行至最终奖励来执行反事实，从而为LLM智能体团队实现无偏且精确的信用分配，其估计方差与智能体数量无关。

    

    对于LLM智能体团队的信用分配——即每条消息的价值几何——大多被视为预测问题：用学习到的评论家、轨迹级评分或智能体消融来代替定义信用的反事实，而反事实很少被真正执行。通过共享上下文通信的团队则不同：当下游智能体读取的所有内容都写入轨迹时，轨迹就是状态，该反事实便可以被实际执行。此时信用信号可以像任何估计器一样被评判：通过偏差、方差以及与独立参考的一致性。C3（通过反事实延续进行信用分配）在决策点替换一条消息并继续运行至最终奖励，因此其信用是无偏的，且精确到蒙特卡洛误差。在给定采样替代方案的情况下，该误差的方差遵循一个推导出的定律，其中不包含智能体数量的项，且在6个由2个到（原文在此处截断）智能体组成的工作流上观察到的噪声符合该定律。

    arXiv:2603.06859v4 Announce Type: replace  Abstract: Credit assignment for a team of LLM agents, what each message was worth, has mostly been treated as prediction: a learned critic, a trajectory-level score, or an agent ablation stands in for the counterfactual that defines credit, which is rarely run. Teams that communicate through a shared context are different: when everything a downstream agent reads is written into the trace, the trace is the state, and that counterfactual can be executed. A credit signal can then be judged as any estimator is: by bias, variance, and agreement with an independent reference. C3, credit assignment by counterfactual continuation, substitutes one message at a decision point and continues the run to the terminal reward, so its credit is unbiased, exact up to Monte Carlo error. Given the sampled alternatives, that error's variance follows a derived law with no term for the number of agents, and the observed noise follows the law on 6 workflows of 2 to 
    
[^324]: 缓解实例依赖偏标签学习中的实例纠缠问题

    Mitigating Instance Entanglement in Instance-Dependent Partial Label Learning

    [https://arxiv.org/abs/2603.04825](https://arxiv.org/abs/2603.04825)

    提出了基于类别特定增强的解纠缠框架（CAD），通过类内特征增强对齐与类间调节相结合，有效缓解了实例依赖偏标签学习中的实例纠缠问题。

    

    偏标签学习是一种重要的弱监督分类任务，其中每个训练实例都被一组候选标签模糊地标注。在真实场景中，候选标签往往受实例特征的影响，由此产生了实例依赖偏标签学习（ID-PLL）这一设定，它能更准确地反映这种关系。ID-PLL 中的一个重大挑战是实例纠缠，即来自相似类别的实例共享重叠的特征和候选标签，从而加剧类别混淆。为了解决这一问题，我们提出了一种新颖的基于类别特定增强的解纠缠（CAD）框架，通过类内和类间两种调节手段来应对实例纠缠。在类内调节方面，CAD 放大类别特定特征以生成类别级增强，并对齐不同实例之间的同类增强。在类间调节方面，CAD 引入了……

    arXiv:2603.04825v2 Announce Type: replace-cross  Abstract: Partial label learning is a prominent weakly supervised classification task, where each training instance is ambiguously labeled with a set of candidate labels. In real-world scenarios, candidate labels are often influenced by instance features, leading to the emergence of instance-dependent PLL (ID-PLL), a setting that more accurately reflects this relationship. A significant challenge in ID-PLL is instance entanglement, where instances from similar classes share overlapping features and candidate labels, resulting in increased class confusion. To address this issue, we propose a novel Class-specific Augmentation based Disentanglement (CAD) framework, which tackles instance entanglement by both intra- and inter-class regulations. For intra-class regulation, CAD amplifies class-specific features to generate class-wise augmentations and aligns same-class augmentations across instances. For inter-class regulation, CAD introduces 
    
[^325]: 面向生成式推荐的Trie感知Transformer

    Trie-Aware Transformers for Generative Recommendation

    [https://arxiv.org/abs/2602.21677](https://arxiv.org/abs/2602.21677)

    TrieRec通过引入Trie感知的位置编码为Transformer注入结构归纳偏置，使生成式推荐模型能够利用物品层次化token所构成的前缀树拓扑结构，克服了传统方法将物品token扁平化为线性序列的局限。

    

    生成式推荐（GR）通过将下一物品预测视为token级别的生成任务而非基于评分的排序，与生成式AI的最新进展相契合。大多数生成式推荐方法采用两阶段流程：一是物品分词，将每个物品映射为离散的、层次化组织的token序列；二是自回归生成，基于用户交互历史的token来预测下一个物品的token。尽管层次化分词会在物品之上构建出一棵前缀树，但使用传统Transformer的标准自回归建模通常将物品token扁平化为线性序列，从而忽视了底层的拓扑结构。为解决这一问题，我们提出了TrieRec，一种感知前缀树的生成式推荐方法，它通过两种位置编码为Transformer注入结构归纳偏置。首先，一种Trie感知的绝对位置编码聚合了token的（节点……（摘要至此被截断）

    arXiv:2602.21677v2 Announce Type: replace-cross  Abstract: Generative recommendation (GR) aligns with advances in generative AI by casting next-item prediction as token-level generation rather than score-based ranking. Most GR methods adopt a two-stage pipeline: (i) \textit{item tokenization}, which maps each item to a sequence of discrete, hierarchically-organized tokens; and (ii) \textit{autoregressive generation}, which predicts the next item's tokens conditioned on the tokens of user's interaction history. Although hierarchical tokenization induces a prefix tree (trie) over items, standard autoregressive modeling with conventional Transformers often flattens item tokens into a linear stream and overlooks the underlying topology. To address this, we propose TrieRec, a trie-aware generative recommendation method that augments Transformers with structural inductive biases via two positional encodings. First, a \textit{trie-aware absolute positional encoding} aggregates a token's (node
    
[^326]: 图上的几何诱导扩散：为图神经网络学习任务自适应的传播机制

    Geometry-Induced Diffusion on Graphs: Learning Task-Adaptive Propagation for GNNs

    [https://arxiv.org/abs/2602.18141](https://arxiv.org/abs/2602.18141)

    该论文提出一种可学习的节点函数 μ 来诱导加权图拉普拉斯算子，通过重塑扩散算子的谱使 GNN 的传播几何自适应任务，从而在保留原始图拓扑的前提下缓解长程传播中的过平滑与过挤压问题，并由此构造出新颖的 μ-ChebNet 层。

    

    在图神经网络（GNN）中，长程信息传播仍然是一个挑战，重复的局部聚合可能导致过平滑和过挤压问题。现有方法通常依赖全局注意力机制，或通过重连修改图拓扑结构，这可能增加计算或架构上的复杂性。我们引入了一个可学习的逐节点函数 μ，它诱导出加权图拉普拉斯算子 $L_\mu$，使传播几何能够适应任务需求，同时保留原始图拓扑结构。这一构造并不局限于特定的图神经网络架构，但我们在切比雪夫谱卷积中对其进行了实例化，得到了一种新颖的 μ-ChebNet 层。我们证明，学习 μ 会重塑扩散算子的谱，改变不同的图信号分量在传播过程中的持续程度，从而改变过平滑发生的时间尺度。

    arXiv:2602.18141v3 Announce Type: replace  Abstract: Long-range information propagation remains challenging in Graph Neural Networks (GNNs), where repeated local aggregation can lead to oversmoothing and oversquashing. Existing approaches often rely on global attention mechanisms or modify the graph topology through rewiring, potentially increasing computational or architectural complexity. We introduce a learnable node-wise function $\mu$ that induces a weighted graph Laplacian $L_\mu$, allowing the propagation geometry to adapt to the task while preserving the original graph topology. This construction is not specific to a particular GNN architecture, but we instantiate it within Chebyshev spectral convolutions, yielding a novel $\mu$-ChebNet layer. We show that learning $\mu$ reshapes the spectrum of the diffusion operator, modifying how long different graph signal components persist during propagation and thus the timescale over which oversmoothing occurs. We further characterize h
    
[^327]: 面向离线强化学习的流Actor-Critic方法

    Flow Actor-Critic for Offline Reinforcement Learning

    [https://arxiv.org/abs/2602.18015](https://arxiv.org/abs/2602.18015)

    该论文提出Flow Actor-Critic方法，通过将流模型同时用于actor设计和基于流式行为代理模型的critic正则化，在D4RL和OGBench等基准上实现了离线强化学习新的最优性能。

    

    离线强化学习（RL）中的数据集分布通常呈现复杂的多模态分布，因此需要超越广泛使用的高斯策略、更具表达能力的策略来捕捉这类分布。为了处理这种复杂的多模态数据集，本文基于近期的流策略，提出了一种新的离线RL的actor-critic方法——Flow Actor-Critic。所提出的方法不仅像以往的流策略那样将流模型用于actor，还利用具有强表达能力的流模型来获取保守的critic，以防止数据分布之外区域的Q值爆炸。为此，我们基于流式行为代理模型提出了一种新形式的critic正则化器，而该代理模型是流式actor设计过程的副产品。通过这种联合方式利用流模型，我们在离线RL的测试数据集（包括D4RL和最新的OGBench基准）上取得了新的最先进性能。

    arXiv:2602.18015v2 Announce Type: replace-cross  Abstract: The dataset distributions in offline reinforcement learning (RL) often exhibit complex and multi-modal distributions, necessitating expressive policies to capture such distributions beyond widely-used Gaussian policies. To handle such complex and multi-modal datasets, in this paper, we propose Flow Actor-Critic, a new actor-critic method for offline RL, based on recent flow policies. The proposed method not only uses the flow model for actor as in previous flow policies but also exploits the expressive flow model for conservative critic acquisition to prevent Q-value explosion in out-of-data regions. To this end, we propose a new form of critic regularizer based on the flow behavior proxy model obtained as a byproduct of flow-based actor design. Leveraging the flow model in this joint way, we achieve new state-of-the-art performance for test datasets of offline RL including the D4RL and recent OGBench benchmarks.
    
[^328]: 视觉虫洞：异构多智能体系统中的潜空间通信

    Vision Wormhole: Latent-Space Communication in Heterogeneous Multi-Agent Systems

    [https://arxiv.org/abs/2602.15382](https://arxiv.org/abs/2602.15382)

    该论文提出“视觉虫洞”，将视觉-语言模型的视觉输入接口重新用于通信通道，通过通用视觉编解码器和共享参考空间，使冻结的异构多智能体之间能够以仅需O(N)组件的架构进行潜空间连续通信。

    

    异构多智能体系统通过统一的通信接口将具有不同能力的模型组合在一起。直接交换内部状态需要在模型特定的表示之间进行转换，并控制中间计算过程。我们提出了“视觉虫洞”，它将视觉-语言模型的视觉输入接口重新用于冻结的异构智能体之间的连续通信。通用视觉编解码器将每个发送方的潜空间推演编码为固定大小的消息，通过共享参考空间进行映射，并将接收到的消息解码到接收方的图像标记区间中。每模型的编解码器和仿射参考映射构成一个枢纽-辐射架构，对于N个模型仅需O(N)个组件。每个模型通过在锚文本上进行自蒸馏来独立学习其编解码器，而共享锚点的对齐使编解码器可在不同通信伙伴之间复用。在四个VLM家族、六种团队配置上（原文在此处截断）……

    arXiv:2602.15382v3 Announce Type: replace  Abstract: Heterogeneous multi-agent systems combine models with different capabilities through a common communication interface. Exchanging internal states directly requires translating between model-specific representations and controlling intermediate computation. We introduce the Vision Wormhole, which repurposes the visual input interface of Vision-Language Models (VLMs) for continuous communication between frozen heterogeneous agents. A Universal Visual Codec encodes each sender's latent rollout into a fixed-size message, maps it through a shared reference space, and decodes received messages into the receiver's image-token span. Per-model codecs and affine reference maps form a hub-and-spoke architecture with $O(N)$ components for $N$ models. Each model learns its codec independently through self-distillation on anchor texts, and shared-anchor alignment enables reuse across communication partners. Across four VLM families, six team confi
    
[^329]: 通过生成式模糊性建模的分布鲁棒优化

    Distributionally Robust Optimization via Generative Ambiguity Modeling

    [https://arxiv.org/abs/2602.08976](https://arxiv.org/abs/2602.08976)

    本文提出基于生成模型模糊集的分布鲁棒优化算法GAS-DRO，在保持与名义分布一致的同时捕捉名义支撑空间外的多样对抗分布，并通过在参数化生成模型空间上求解内层最大化实现可求解性，且证明了其平稳收敛性能。

    

    本文研究分布鲁棒优化（DRO），这是增强统计学习与优化的鲁棒性和泛化能力的一个基本框架。一个有效的DRO模糊集必须包含与名义分布保持一致、同时足够多样化以涵盖各种潜在场景的分布。此外，它还应能导出易于求解的DRO解。为此，我们提出了基于生成模型的模糊集，能够捕捉名义支撑空间之外的各种对抗性分布，同时保持与名义分布的一致性。基于这种生成式模糊性建模，我们提出了带生成式模糊集的分布鲁棒优化（GAS-DRO），这是一种易于求解的DRO算法，其通过在参数化生成模型空间上求解内层最大化问题来得到解。我们正式建立了GAS-DRO的平稳收敛性能。我们使用扩散模型实现了GAS-DRO（摘要在此处截断）。

    arXiv:2602.08976v2 Announce Type: replace  Abstract: This paper studies Distributionally Robust Optimization (DRO), a fundamental framework for enhancing the robustness and generalization of statistical learning and optimization. An effective ambiguity set for DRO must involve distributions that remain consistent to the nominal distribution while being diverse enough to account for a variety of potential scenarios. Moreover, it should lead to tractable DRO solutions. To this end, we propose generative model-based ambiguity sets that capture various adversarial distributions beyond the nominal support space while maintaining consistency with the nominal distribution. Building on this generative ambiguity modeling, we propose DRO with Generative Ambiguity Set (GAS-DRO), a tractable DRO algorithm that solves the inner maximization over the parameterized generative model space. We formally establish the stationary convergence performance of GAS-DRO. We implement GAS-DRO with a diffusion mo
    
[^330]: 用大规模多模态预训练赋能时间序列分析

    Empowering Time Series Analysis with Large-Scale Multimodal Pretraining

    [https://arxiv.org/abs/2602.05646](https://arxiv.org/abs/2602.05646)

    该论文提出了一种融合时间序列内生模态（衍生图像和文本）与外生知识（真实世界新闻）的多模态预训练范式，并通过自动化数据构建流水线构建了大规模多模态时间序列语料库MM-TS，为时间序列分析的多模态基础模型发展迈出关键一步。

    

    现有的时间序列基础模型主要依赖大规模单模态预训练，缺乏能够增强时间序列理解的互补模态。构建多模态基础模型是自然的发展方向，但面临两大关键挑战：1）缺乏面向时间序列分析的统一多模态预训练范式和大规模多模态语料库；2）如何有效整合异构模态并提升模型泛化能力。为应对这些挑战，我们朝着面向时间序列分析的多模态基础模型迈出了早期一步。我们首先提出了一种多模态预训练范式，该范式利用时间序列的内生模态（衍生的图像和文本）以及外生知识（真实世界新闻），为时间序列分析提供全面的多视角视角。为支持这一范式，我们开发了一套自动化数据构建流水线，构建了MM-TS——一个大规模多模态时间序列语料库。

    arXiv:2602.05646v2 Announce Type: replace  Abstract: While existing time series foundation models primarily rely on large-scale unimodal pretraining, they lack complementary modalities to enhance time series understanding. Building multimodal foundation models is a natural next step, but it faces key challenges: 1) lack of a unified multimodal pretraining paradigm and large-scale multimodal corpora for time series analysis; 2) how to effectively integrate heterogeneous modalities and enhance model generalization. To address these challenges, we take an early step toward multimodal foundation models for time series analysis. We first propose a multimodal pretraining paradigm that leverages time series with endogenous modalities (derived images and text) and exogenous knowledge (real-world news), providing a comprehensive multi-view perspective for time series analysis. To support this, we develop an automated data construction pipeline to curate MM-TS, a large-scale multimodal time seri
    
[^331]: 通过超网络将分子表示为3D神经场

    Representing Molecules as 3D Neural Fields via Hypernetworks

    [https://arxiv.org/abs/2601.22327](https://arxiv.org/abs/2601.22327)

    该论文提出将分子学习重新表述为函数空间中的学习，通过基于超网络的 MolField 框架为每个分子生成定义在规范化坐标上的连续3D神经场，以替代传统的离散分子表示方法。

    

    分子表示从根本上决定了机器学习系统如何对分子结构和物理性质进行推理。大多数现有方法采用离散的处理流程：分子被编码为序列、图或点云，映射为固定维度的嵌入向量，然后用于特定任务的预测。尽管分子本质上具有连续且类似场的物理特性，但这一范式却将分子视为离散对象。我们主张，分子学习可以被重新表述为在函数空间中的学习。具体而言，我们将每个分子建模为三维（3D）空间上的连续函数，并将这种分子场作为表示的核心对象。我们通过 MolField 实例化了这一表述，这是一个基于超网络的框架，能够为每个分子生成一个神经场。为了确保在刚性运动下的一致性，这些函数定义在规范化的坐标上，从而...

    arXiv:2601.22327v2 Announce Type: replace  Abstract: Molecular representations fundamentally shape how machine learning systems reason about molecular structure and physical properties. Most existing approaches adopt a discrete pipeline: molecules are encoded as sequences, graphs, or point clouds, mapped to fixed-dimensional embeddings, and then used for task-specific prediction. This paradigm treats molecules as discrete objects, despite their intrinsically continuous and field-like physical nature. We argue that molecular learning can instead be formulated as learning in function space. Specifically, we model each molecule as a continuous function over three-dimensional (3D) space and treat this molecular field as the primary object of representation. We instantiate this formulation with MolField, a hypernetwork-based framework that generates a neural field for each molecule. To ensure consistency under rigid motions, these functions are defined over canonicalized coordinates, yieldi
    
[^332]: 从短视到远见：LLM智能体中的长时程规划

    From Myopic to Foresighted: Long-Horizon Planning in LLM Agents

    [https://arxiv.org/abs/2601.22311](https://arxiv.org/abs/2601.22311)

    该论文揭示了LLM智能体短视逐步推理导致长时程规划失败的根源，并提出FLARE方法，通过显式前瞻、反向价值传播和有限承诺机制实现未来感知的长时程规划。

    

    基于大语言模型（LLM）的智能体在短时程内展现出强大的逐步推理能力，但在长时程规划中往往难以保持连贯的行为。这种失败反映了一个根本性的不匹配：逐步推理会诱导出一种短视的、逐步贪心的策略，该策略足以应对短时程任务，但在长时程规划中会失效。从这一以规划为中心的视角出发，我们研究了处于确定性、完全结构化、具有显式状态转移和评估信号的环境中的LLM智能体。我们的分析揭示了短视策略的一个核心失败模式：由逐步评分诱导的局部最优选择会导致过早的承诺，这些承诺会随时间被系统性放大且难以恢复。我们提出了FLARE（未来感知前瞻与奖励估计，Future-aware LookAhead with Reward Estimation），作为未来感知规划的最小化实现，以强制执行显式前瞻、反向价值传播和有限承诺。

    arXiv:2601.22311v2 Announce Type: replace  Abstract: Large language model (LLM)-based agents exhibit strong step-by-step reasoning capabilities over short horizons, yet often fail to sustain coherent behavior over long planning horizons. This failure reflects a fundamental mismatch: step-wise reasoning induces a myopic, step-wise greedy policy that is adequate for short horizons but fails in long-horizon planning. From this planning-centric perspective, we study LLM-based agents in deterministic, fully structured environments with explicit state transitions and evaluation signals. Our analysis reveals a core failure mode of myopic policies: locally optimal choices induced by step-wise scoring lead to early commitments that are systematically amplified over time and difficult to recover from. We introduce FLARE (Future-aware LookAhead with Reward Estimation) as a minimal instantiation of future-aware planning to enforce explicit lookahead, backward value propagation, and limited commitm
    
[^333]: 极限意义下的安全语言生成

    Safe Language Generation in the Limit

    [https://arxiv.org/abs/2601.08648](https://arxiv.org/abs/2601.08648)

    本工作首次形式化了极限意义下的安全语言生成，证明了安全语言识别在一般情况下不可实现，并将安全生成的可解性刻画为等价于在极限下判断安全语言是有限还是无限。

    

    关于极限下学习语言的最新结果表明，尽管语言识别在一般情况下是不可能实现的，但对于可数个无限语言的集合而言，语言生成是可行的。随着这一基础性研究领域的不断扩展，我们需要考虑语言生成在现实场景中的影响。本工作首次对极限意义下的“安全”语言生成进行了形式化。基于极限学习的计算范式，我们形式化了安全语言识别与安全语言生成这两项任务。我们证明了一般情况下安全语言识别是不可能的，并且安全语言生成的难度至少与（普通）语言识别相当。我们对安全生成的可解性进行了刻画，表明其等价于在极限意义下学习安全语言是有限的还是无限的。

    arXiv:2601.08648v3 Announce Type: replace  Abstract: Recent results in learning a language in the limit have shown that, although language identification is impossible in general, language generation is possible for countable collections of infinite languages. As this foundational area expands, we need to consider the implications of language generation in real-world settings.This work offers the first formalization of \emph{safe} language generation in the limit. Building on the computational paradigm of learning in the limit, we formalize the tasks of safe language identification and generation. We prove that safe language identification is impossible in general and that safe language generation is at least as hard as (vanilla) language identification. We characterize the solvability of safe generation, showing that it is equivalent to learning whether the safe language is finite or infinite in the limit.
    
[^334]: 当相同的系数抵达不同的地方：大语言模型间分词器移植中的非对称可实现性

    When the Same Coefficients Reach Different Places: Asymmetric Realizability in Transplanting Tokenizers across Large Language Models

    [https://arxiv.org/abs/2601.00065](https://arxiv.org/abs/2601.00065)

    该论文揭示了大语言模型分词器移植中的一种“非对称可实现性”安全漏洞——同一系数向量在捐赠模型中统计惰性却在基础模型中产生高显著重构，据此可构造能通过权重合并且在LoRA微调下依然存活的“破坏者词元”后门。

    

    摘要（arXiv:2601.00065v4，公告类型：replace-cross）：在跨词表模型组合中的分词器移植（tokenizer transplant）方法将仅存在于捐赠模型中的嵌入行重构为共享词汇锚点上的加权组合，并在基础模型上复用这些系数。我们识别出这种重构的一个结构性几何性质：同一系数向量在捐赠模型与基础模型的锚点张成空间中会到达不同的集合，形成一种“非对称可实现性”（asymmetric realizability）差距。在65个捐赠-基础模型对上使用OMP，并通过CLP、WECHSEL和FOCUS进行跨算子验证，我们构造了“破坏者词元”（breaker tokens）：这种单一系数向量在捐赠模型锚点张成空间中保持统计惰性，却在基础模型中产生高显著性的重构。同一个Gemma-2-2B捐赠检查点可以对来自五个模型家族的13个不同下游基础模型实现这一构造。植入的方向能够通过权重合并，且干净的参考保持不变。在一个部署者案例研究中，标准的LoRA微调抑制了（原文摘要至此截断）

    arXiv:2601.00065v4 Announce Type: replace-cross  Abstract: Tokenizer transplant in cross-vocabulary model composition reconstructs donor-only embedding rows as weighted combinations over shared lexical anchors and reuses those coefficients on the base. We identify a structural geometric property of this reconstruction: the same coefficient vector reaches different sets in the donor and base anchor spans, an \emph{asymmetric realizability} gap. Across 65 donor-base pairs under OMP, with cross-operator validation on CLP, WECHSEL, and FOCUS, we construct \textit{breaker tokens}: single coefficient vectors that remain statistically inert in the donor anchor span while producing a high-salience reconstruction in the base. The same Gemma-2-2B donor checkpoint admits this construction against 13 different downstream bases drawn from five model families. The planted direction passes weight-merging with a clean reference unchanged. In a deployer case study, standard LoRA fine-tuning suppresses 
    
[^335]: 具有概率触发臂的混合组合多臂老虎机

    Hybrid Combinatorial Multi-armed Bandits with Probabilistically Triggered Arms

    [https://arxiv.org/abs/2512.21925](https://arxiv.org/abs/2512.21925)

    该论文提出了混合CMAB-T新框架及混合CUCB算法，通过有原则地整合离线数据与在线交互，利用离线数据引导探索、加速收敛，并以在线交互弥补离线数据覆盖不足和分布偏差的缺陷。

    

    概率触发臂的组合多臂老虎机（CMAB-T）问题已被广泛研究。现有工作主要集中于两种设置：一种是在线设置，即智能体通过迭代交互来学习未知环境；另一种是离线设置，即仅从记录数据中学习策略。然而，这两种范式各自存在固有局限性：在线算法面临交互成本高和适应缓慢的问题，而离线方法则受限于数据集质量且缺乏探索能力。为了解决这些互补的弱点，我们提出了混合CMAB-T，这是一个以有原则的方式将离线数据与在线交互相整合的新框架。我们提出的混合CUCB算法利用离线数据来引导探索并加速收敛，同时策略性地引入在线交互以缓解数据覆盖不足或分布……（原文摘要在此处截断）

    arXiv:2512.21925v2 Announce Type: replace  Abstract: The problem of combinatorial multi-armed bandits with probabilistically triggered arms (CMAB-T) has been extensively studied. Prior work primarily focuses on either the online setting where an agent learns about the unknown environment through iterative interactions, or the offline setting where a policy is learned solely from logged data. However, each of these paradigms has inherent limitations: online algorithms suffer from high interaction costs and slow adaptation, while offline methods are constrained by dataset quality and lack of exploration capabilities. To address these complementary weaknesses, we propose hybrid CMAB-T, a new framework that integrates offline data with online interaction in a principled manner. Our proposed hybrid CUCB algorithm leverages offline data to guide exploration and accelerate convergence, while strategically incorporating online interactions to mitigate the insufficient coverage or distributiona
    
[^336]: 通过轮次级重要性采样与截断触发归一化稳定长时程LLM智能体的离策略训练

    Stabilizing Off-Policy Training for Long-Horizon LLM Agent via Turn-Level Importance Sampling and Clipping-Triggered Normalization

    [https://arxiv.org/abs/2511.20718](https://arxiv.org/abs/2511.20718)

    该论文提出SORL方法，通过轮次级重要性采样与截断触发的归一化机制，使策略优化与多轮交互结构对齐并抑制不可靠的离策略梯度更新，从而稳定长时程LLM智能体的离策略强化学习训练，防止性能崩溃。

    

    诸如PPO和GRPO等强化学习（RL）算法被广泛用于训练大语言模型（LLM）以完成多轮智能体任务。然而，在离策略训练流程中，这些方法可能表现出不稳定的优化动态，并容易发生性能崩溃。通过实证分析，我们识别出该设置下两个根本性的不稳定性来源：（1）token级策略优化与轮次结构化交互之间的粒度不匹配；（2）由离策略重要性采样和不准确优势估计所引起的高方差、不可靠的梯度更新。为应对这些挑战，我们提出了SORL（Stabilizing Off-Policy Reinforcement Learning for Long-Horizon Agent Training，面向长时程智能体训练的稳定离策略强化学习方法）。SORL引入了使策略优化与多轮交互结构对齐的机制，并自适应地抑制不可靠的离策略更新，从而带来更加保守和稳健的优化过程。

    arXiv:2511.20718v3 Announce Type: replace-cross  Abstract: Reinforcement learning (RL) algorithms such as PPO and GRPO are widely used to train large language models (LLMs) for multi-turn agentic tasks. However, in off-policy training pipelines, these methods can exhibit unstable optimization dynamics and are prone to perfor- mance collapse. Through empirical analysis, we identify two fundamental sources of instability in this setting: (1) a granularity mismatch between token-level policy optimization and turn- structured interactions, and (2) high-variance and unreliable gradient updates induced by off- policy importance sampling and inaccurate advantage estimation. To address these challenges, we propose SORL, Stabilizing Off-Policy Reinforcement Learning for Long-Horizon Agent Train- ing. SORL introduces mechanisms that align policy optimization with the structure of multi- turn interactions and adaptively suppress unreliable off-policy updates, yielding more conserva- tive and robu
    
[^337]: 复变分自编码器可以具有Kähler（凯勒）结构

    Complex variational autoencoders can admit K\"ahler structure

    [https://arxiv.org/abs/2511.15172](https://arxiv.org/abs/2511.15172)

    该论文证明具有复潜在空间的变分自编码器可展现出Kähler几何结构，并在多重调和假设下证明其Fisher信息度量可由Kähler势的Wirtinger Hessian精确刻画，从而成为Kähler度量。

    

    人们已经发现，具有欧几里得潜在空间的变分自编码器（VAE）在各种意义上具有黎曼结构。我们将这些论证适配到具有复潜在层的复变分自编码器上。我们证明，复变分自编码器在一定程度上展现出Kähler几何结构。我们的方法针对解码器几何进行了定制。我们在具有平凡关系矩阵的潜在复高斯分布下，推导了复情形下的Fisher信息度量。根据统计信息理论的著名结论，Fisher信息与Kullback-Leibler（KL）散度的Hessian矩阵相一致。一般而言，Fisher度量仅是埃尔米特的。在多重调和假设下（由于激活函数的选择，该假设在经验上几乎是合理的），在相对熵的一个特殊情形下，度量与Kähler势的Wirtinger Hessian关系被精确实现，因此该Fisher度量是Kähler的。我们提出了一种Kähler势的推导方法（摘要在此处截断）。

    arXiv:2511.15172v5 Announce Type: replace  Abstract: It has been discovered that latent-Euclidean variational autoencoders (VAEs) admit, in various capacities, Riemannian structure. We adapt these arguments but for complex VAEs with a complex latent stage. We show that complex VAEs reveal to some level K\"ahler geometric structure. Our methods will be tailored for decoder geometry. We derive the Fisher information metric in the complex case under a latent complex Gaussian with trivial relation matrix. It is well known from statistical information theory that the Fisher information coincides with the Hessian of the Kullback-Leibler (KL) divergence. In general, a Fisher metric is only Hermitian. Under a pluriharmonic assumption, which is almost reasonable empirically due to choice of activation, the metric and K\"ahler potential Wirtinger Hessian relation is exactly achieved under a special case of relative entropy, so the Fisher metric is K\"ahler. We propose a K\"ahler potential deriva
    
[^338]: 射频指纹识别的通用机器学习框架：综述

    A Generic Machine Learning Framework for Radio Frequency Fingerprinting: A Review

    [https://arxiv.org/abs/2510.09775](https://arxiv.org/abs/2510.09775)

    本综述提出了一种通用的机器学习射频指纹识别框架，该框架不依赖特定辐射源或信号类型，能够自动学习复杂指纹，性能优于传统方法。

    

    射频（RF）发射器的指纹识别通常涉及从其接收信号中提取独特的特征。对射频指纹识别（RFF）精细度要求最高的下游任务被称为特定辐射源识别（SEI），其目标是识别每一个单独的发射机。RFF和SEI拥有悠久的历史，在民用和国防领域有着众多应用，例如无线设备的物理层认证、射频取证、电子支援、电磁战等。近年来，机器学习（ML）RFF技术因其能够自动学习复杂指纹而日益流行。这类方法通常与辐射源或信号类型无关，与往往劳动密集、缺乏灵活性、且仅适用于特定辐射源类型或传输方案的传统RFF方法相比，具有更优越的性能。在本文中，我们……

    arXiv:2510.09775v4 Announce Type: replace  Abstract: Fingerprinting radio frequency (RF) emitters typically involves finding unique characteristics that are featured in their received signal. The downstream task that requires the most meticulous RF fingerprinting (RFF) is known as specific emitter identification (SEI), which entails recognising each \textit{individual} transmitter. RFF and SEI have a long history with numerous civilian and defence applications such as physical-layer authentication of wireless devices, RF forensics, electronic support, electromagnetic warfare, to name a few. In recent years, Machine Learning (ML) RFF techniques have become popular due to their ability to automatically learn intricate fingerprints. They are generally emitter or signal-type agnostic and deliver superior performance when compared to traditional RFF methods that are often labour-intensive, inflexible, and only applicable to a particular emitter type or transmission scheme. In this paper, we
    
[^339]: 因果抽象网络：一个层论框架

    Networks of Causal Abstractions: A Sheaf-theoretic Framework

    [https://arxiv.org/abs/2509.25236](https://arxiv.org/abs/2509.25236)

    提出了因果抽象网络（CAN）这一层论框架，将网络上异构智能体的局部混合因果模型及其因果知识通过构造性线性因果抽象映射相联系，把信号处理从向量值测量扩展到编码因果机制知识的分布信号。

    

    我们考虑通过网络相互关联的多个智能体，每个智能体对感兴趣的现象都拥有一个局部的、依赖于视角的混合因果模型（MCM）。局部模型在分辨率和因果变量方面是异构的，反映了智能体对环境的有限访问。每个混合因果模型都会诱导出一个由观察、干预和反事实分布组成的凸集，即该智能体的因果知识（CK）。我们引入了因果抽象网络（CAN），这是一个层论框架，其茎承载着智能体的因果知识，其映射是跨分辨率关联智能体的构造性线性因果抽象和嵌入。因此，CAN 上的信号是概率分布的集合，每个智能体对应一个分布：我们从图信号处理（GSP）和层信号处理（SSP）的向量值测量，转向编码关于生成这些测量的机制知识的信号。我们首先形式化了 CAN 扩散算子。

    arXiv:2509.25236v4 Announce Type: replace  Abstract: We consider multiple agents related over a network, each having a local and perspective-dependent mixture causal model (MCM) of a phenomenon of interest. Local models are heterogeneous in resolution and causal variables, reflecting the limited access of the agents to the environment. Each MCM induces a convex set of observational, interventional, and counterfactual distributions, the agent's causal knowledge (CK). We introduce the causal abstraction network (CAN), a sheaf-theoretic framework whose stalks carry the agents' CK and whose maps are constructive linear causal abstractions and embeddings relating agents across resolutions. A signal on a CAN is thus a collection of probability distributions, one per agent: we move from the vector-valued measurements of graph (GSP) and sheaf signal processing (SSP) to signals that encode knowledge about the mechanisms generating those measurements. We first formalize the CAN diffusion operato
    
[^340]: 基于距离的分布式无源目标定位与传感器位置估计

    Distributed Range-Based Passive Target Localization with Sensor Position Estimation

    [https://arxiv.org/abs/2509.18213](https://arxiv.org/abs/2509.18213)

    本文提出SP-ADMM-PTL算法，在锚节点位置未知且传感器感知范围有限的无线传感器网络中，通过联合估计目标与非锚节点传感器位置实现多无源目标的分布式定位，并证明了算法收敛到KKT点。

    

    本文研究了无线传感器网络中多个无源目标的分布式基于距离的定位问题，其中仅有一部分传感器（锚节点）的位置是已知的，且每个传感器的感知范围有限。为了减轻传感器校准误差对目标定位的影响，我们利用传感器间距离和传感器—目标距离，在统一的非线性最小二乘框架下联合估计目标位置和非锚节点传感器的位置。通过引入每个目标位置的本地副本并强制相邻传感器之间达成一致性，我们提出了一种用于无源目标定位的缩放近端交替方向乘子法（SP-ADMM-PTL），该方法具有闭式更新，且完全在物理传感器网络上运行。我们证明了SP-ADMM-PTL收敛到重构问题的Karush–Kuhn–Tucker（KKT）点，并给出了平方驻留残差的最优迭代O(1/T)界的收敛保证。

    arXiv:2509.18213v3 Announce Type: replace-cross  Abstract: This paper addresses the distributed range-based localization of multiple passive targets in wireless sensor networks, where the position of only a subset of sensors (anchors) is known and each sensor has a limited sensing range. To mitigate the impact of sensor calibration errors on target localization, we jointly estimate target and non-anchor sensor positions using inter-sensor and sensor--target ranges in a unified nonlinear least-squares formulation. By introducing local copies of each target position and enforcing agreement across neighboring sensors, we develop a scaled proximal alternating direction method of multipliers for passive target localization (SP-ADMM-PTL), which admits closed-form updates and operates entirely over the physical sensor network. We establish the convergence of SP-ADMM-PTL to a Karush--Kuhn--Tucker point of the reformulated problem, with an O(1/T) best-iterate bound on the squared stationarity r
    
[^341]: 广义机器学习用于基于智能体流行病模型的快速校准

    Generalized Machine Learning for Fast Calibration of Agent-Based Epidemic Models

    [https://arxiv.org/abs/2509.07013](https://arxiv.org/abs/2509.07013)

    DeepIMC框架利用双向LSTM神经网络直接学习流行病时间序列到流行病学参数的逆映射，实现了基于智能体流行病模型的快速校准，相比传统ABC方法显著降低了计算成本。

    

    基于智能体的模型（ABMs）被广泛用于研究传染病动力学，但其校准通常计算量巨大，限制了其在时间敏感的公共卫生场景中的应用。我们提出了DeepIMC（深度逆映射校准），这是一种基于机器学习的校准框架，可直接学习从流行病时间序列到流行病学参数的逆映射。DeepIMC在由基于智能体的模型（如易感-感染-康复（SIR）模型）生成的合成流行病轨迹上训练双向长短期记忆（BiLSTM）神经网络，无需在推理阶段进行重复模拟即可实现快速参数估计。我们通过一项包含5,000个异构流行病场景的大规模模拟研究评估了DeepIMC，并将其性能与采用无似然马尔可夫链蒙特卡罗的近似贝叶斯计算（ABC）进行基准对比。结果表明...

    arXiv:2509.07013v4 Announce Type: replace  Abstract: Agent-based models (ABMs) are widely used to study infectious disease dynamics, but their calibration is often computationally intensive, limiting their applicability in time-sensitive public health settings. We propose DeepIMC (Deep Inverse Mapping Calibration), a machine learning-based calibration framework that directly learns the inverse mapping from epidemic time series to epidemiological parameters. DeepIMC trains a bidirectional Long Short-Term Memory (BiLSTM) neural network on synthetic epidemic trajectories generated from agent-based models such as the Susceptible-Infected-Recovered (SIR) model, enabling rapid parameter estimation without repeated simulation at inference time. We evaluate DeepIMC through an extensive simulation study comprising 5,000 heterogeneous epidemic scenarios and benchmark its performance against Approximate Bayesian Computation (ABC) using likelihood-free Markov Chain Monte Carlo. The results show th
    
[^342]: 知识蒸馏即条件生成

    Knowledge Distillation as Conditional Generation

    [https://arxiv.org/abs/2507.14503](https://arxiv.org/abs/2507.14503)

    本文提出CondKD，将知识蒸馏重新表述为条件生成问题，通过建模学生表示条件下教师表示的条件分布来捕捉知识传递中的条件不确定性，并结合分词化策略与分布收缩技术解决了高维优化和语义监督缺失的挑战。

    

    知识蒸馏（KD）通常通过匹配成对的教师与学生表示或预测来传递知识，而忽视了从学生表示预测教师知识这一过程本身可能存在的不确定性差异。在本文中，我们将知识蒸馏重新表述为一个条件生成问题，并提出了用于知识蒸馏的条件生成方法（CondKD），该方法对给定学生表示条件下教师表示的条件分布进行建模，为捕捉知识传递过程中的条件不确定性提供了一个灵活的框架。然而，直接将条件生成应用于知识蒸馏面临两大挑战：高维优化的诅咒以及缺乏来自标签的语义监督。为解决这些问题，我们引入了一种分词化策略，实现了稳定且有效的无监督知识蒸馏。此外，我们还开发了分布收缩技术，用于整合标签信息……

    arXiv:2507.14503v2 Announce Type: replace  Abstract: Knowledge distillation (KD) typically transfers knowledge by matching paired teacher and student representations or predictions, overlooking potential variations in the predictability of teacher knowledge from student representations. In this paper, we reformulate KD as a conditional generative problem and propose Conditional Generation for Knowledge Distillation (CondKD), which models the conditional distribution of teacher representations given student representations, providing a flexible framework for capturing conditional uncertainty in knowledge transfer. However, directly applying conditional generation to KD faces two challenges: the curse of high-dimensional optimization and the lack of semantic supervision from labels. To address these issues, we introduce a Split Tokenization (SplitTok) strategy, achieving stable and effective unsupervised KD. Additionally, we develop the Distribution Contraction technique to integrate lab
    
[^343]: 基于深度学习的乳腺X线摄影乳腺癌检测：泰国人群的多中心验证研究

    Deep Learning-Based Breast Cancer Detection in Mammography: A Multi-Center Validation Study in Thai Population

    [https://arxiv.org/abs/2506.03177](https://arxiv.org/abs/2506.03177)

    本研究开发了一种基于改进EfficientNetV2-S架构与增强注意力机制的深度学习系统，用于乳腺X线摄影乳腺癌检测，并通过泰国人群的多中心数据集验证了其检测性能与跨医院泛化能力。

    

    本研究提出了一种用于乳腺X线摄影乳腺癌检测的深度学习系统，该系统采用改进的EfficientNetV2-S架构并增强了注意力机制。模型在泰国一家大型医疗中心的乳腺X线片上进行训练，并在三个不同的数据集上进行了验证：域内测试集（9,421例）、活检确诊集（883例）以及从两个不同医院网络收集的域外泛化集（761例）。该模型在域内数据集中检测放射科医生评估的可疑病灶时AUROC为0.89，在活检确诊癌症中为0.96，在域外数据集中为0.94；这些数值反映了三种不同的研究终点和病例构成，而非性能的递进提升。系统的病灶定位能力通过病灶定位分数（LLF）和非病灶定位分数（NLF）进行评估，在识别可疑病灶方面表现出稳健的性能。

    arXiv:2506.03177v3 Announce Type: replace-cross  Abstract: This study presents a deep learning system for breast cancer detection in mammography, developed using a modified EfficientNetV2-S architecture with enhanced attention mechanisms. The model was trained on mammograms from a major Thai medical center and validated on three distinct datasets: an in-domain test set (9,421 cases), a biopsy-confirmed set (883 cases), and an out-of-domain generalizability set (761 cases) collected from two different hospital networks. The model achieved AUROCs of 0.89 for detecting radiologist-assessed suspicious findings in the in-domain set, 0.96 for biopsy-confirmed cancer, and 0.94 for the out-of-domain set; these reflect three different endpoints and case mixes rather than a performance progression. The system's lesion localization capability, evaluated using the Lesion Localization Fraction (LLF) and Non-Lesion Localization Fraction (NLF), demonstrated robust performance in identifying suspiciou
    
[^344]: 先对齐，再适配：面向新被试的少样本fMRI视觉重建

    Align, Then Adapt: Few-Shot fMRI Visual Reconstruction For New Subjects

    [https://arxiv.org/abs/2505.01670](https://arxiv.org/abs/2505.01670)

    提出一种分阶段的Adapter Alignment训练流程，先将轻量级被试专属适配器显式对齐到预训练参考被试、再在保持对齐的情况下整体微调，从而在少样本低数据条件下将新被试的fMRI视觉重建指标最高提升8%。

    

    从fMRI数据重建视觉图像是神经科学中一个核心但极具挑战性的问题。尽管近期已有诸多进展，现有方法在数据和计算资源受限时表现不佳——而这恰恰是该任务最为关键的应用场景。我们提出了Adapter Alignment（适配器对齐），这是一种分阶段的、与架构无关的训练流程，用于在数据量极少的情况下将预训练的重建模型适配到新被试。与让共享表征空间隐式涌现的做法不同，该方法首先在一小批共享校准图像上，将轻量级的被试专属适配器显式对齐到一个预训练的参考被试，然后在保持这种对齐的前提下对整个流程进行微调。由此得到的表征不仅能将不同被试置于同一共享空间中，还能实现语义层面的对齐。我们的结果表明，该方法在低数据量情形下取得了显著收益，重建指标最高提升了8%。

    arXiv:2505.01670v3 Announce Type: replace-cross  Abstract: Reconstructing visual images from fMRI data is a central but challenging problem in neuroscience. Despite recent progress, current methods fall short when data and computation are limited-precisely the conditions under which this task is most critical. We introduce Adapter Alignment, a staged, architecture-agnostic training procedure for adapting a pre-trained reconstruction model to a new subject with little data. Rather than letting a shared representation space emerge implicitly, lightweight subject-specific adapters are first explicitly aligned to a pre-trained reference subject on a small set of shared calibration images, and the full pipeline is then fine-tuned while preserving this alignment. The resulting representations not only place different subjects in a shared space but also align them semantically. Our results demonstrate significant gains in low-data regimes, improving reconstruction metrics by up to 8%, and pre
    
[^345]: 加性潜在位移假设下扰动建模的外推保证

    Extrapolation Guarantees for Perturbation Modeling Under the Additive Latent Shift Assumption

    [https://arxiv.org/abs/2504.18522](https://arxiv.org/abs/2504.18522)

    本文提出扰动分布自编码器（PDAE），在加性潜在位移假设下证明了扰动表示和效应在正交变换意义下可辨识，并为可表示为已见扰动线性组合的未见扰动提供了外推泛化保证。

    

    我们研究对基因敲除等扰动在单细胞RNA计数等测量数据上所产生影响进行建模的问题。给定某些扰动的数据，我们的目标是预测新扰动组合下测量数据的分布。为了解决这一具有挑战性的外推任务，我们假设扰动在一个合适的未知嵌入空间中以加性方式发挥作用。我们将数据生成过程形式化为一个潜变量模型，其中扰动等价于潜空间中的均值平移，并且可以加性地组合。随后我们证明，在训练扰动足够多样化的条件下，表示和扰动效应在正交变换意义下是可辨识的，并利用这一点为那些可以表示为已见扰动线性组合的未见扰动推导出外推保证。为了从数据中估计该模型，我们提出了扰动分布自编码器（PDAE）。

    arXiv:2504.18522v4 Announce Type: replace-cross  Abstract: We consider the problem of modeling the effects of perturbations like gene knockouts on measurements such as single-cell RNA counts. Given data for some perturbations, we aim to predict the distribution of measurements for new combinations of perturbations. To address this challenging extrapolation task, we posit that perturbations act additively in a suitable, unknown embedding space. We formulate the data-generating process as a latent variable model, in which perturbations amount to mean shifts in latent space and can be combined additively. We then prove that, given sufficiently diverse training perturbations, the representation and perturbation effects are identifiable up to orthogonal transformation and use this to derive extrapolation guarantees for unseen perturbations that can be expressed as linear combinations of seen ones. To estimate the model from data, we propose the perturbation distribution autoencoder (PDAE), 
    
[^346]: 受人类启发的轻数据文化对齐方法用于自动驾驶车辆的跨区域部署

    Human-inspired Data-light Cultural Alignment for Cross-regional Deployment of Autonomous Vehicles

    [https://arxiv.org/abs/2504.11506](https://arxiv.org/abs/2504.11506)

    该论文提出了一种受人类启发的轻数据学习框架，将驾驶行为分解为可迁移的驾驶元类型和区域特定的驾驶文化两个组成部分，使自动驾驶车辆仅需有限的本地数据即可实现对当地驾驶文化的对齐，从而解决数据稀缺地区的跨区域部署难题。

    

    人类驾驶员能够快速适应不同地区的驾驶行为，而这种跨文化适应能力对自动驾驶车辆（AVs）而言仍然是一个挑战。现有的本地化策略通常依赖于大量的本地驾驶数据，将跨区域部署视为一个数据密集型的再训练问题。然而，一个根本性的挑战依然存在：如果本地数据不足怎么办？这一局限在欠发达地区尤为关键，因为数据稀缺可能阻碍自动驾驶车辆部署的公平性和可扩展性。在此，我们提出了一种受人类启发、轻数据的学习框架，使自动驾驶车辆能够利用有限的本地数据与特定区域的驾驶文化对齐。受人类驾驶的启发，我们将驾驶行为分解为两个互补的组成部分：一个可迁移的驾驶元类型（driving metatype），用于捕捉一般驾驶能力；以及一个特定区域的驾驶文化，用于支配本地行为偏好。基于这一分解……

    arXiv:2504.11506v3 Announce Type: replace  Abstract: Human drivers rapidly adapt their driving behavior across regions, whereas such cross-cultural adaptability remains challenging for autonomous vehicles (AVs). Existing localization strategies typically depend on extensive local driving data, treating cross-regional deployment as a data-intensive retraining problem. Yet a fundamental challenge persists: what if local data are insufficient? This limitation is particularly consequential in underdeveloped regions, where data scarcity may hinder equitable and scalable AV deployment. Here we propose a human-inspired, data-light learning framework that enables AVs to align with region-specific driving cultures using limited local data. Inspired by human driving, we decompose driving behavior into two complementary components: a transferable driving metatype capturing general driving competence, and a region-specific driving culture governing local behavioral preferences. Based on this decom
    
[^347]: 基于可解释机器学习精选重要特征的精确带隙预测模型

    Accurate predictive model of band gap with selected important features based on explainable machine learning

    [https://arxiv.org/abs/2503.04492](https://arxiv.org/abs/2503.04492)

    该研究利用置换特征重要性和SHAP等可解释机器学习技术筛选关键特征，构建了仅含五个最重要特征的紧凑支持向量回归模型，在GW级带隙预测中达到与18特征原始模型相当的精度（0.254 vs. 0.247 eV），同时具有更好的泛化能力。

    

    在快速发展的材料信息学领域，非线性机器学习模型对材料性质已展现出卓越的预测能力。然而，其黑箱特性限制了可解释性，且模型中可能包含对性能无贡献甚至有损性能的特征。本研究采用可解释机器学习（XML）技术，包括置换特征重要性和SHapley Additive exPlanation（SHAP），应用于一个使用18个输入特征来预测GW级带隙的原始支持向量回归模型。在XML得出的个体特征重要性指导下，提出了一个简单框架来构建精简特征的预测模型。模型评估表明，由前五个特征构成的XML引导紧凑模型在域内数据集上取得了与原始模型相当的精度（0.254 eV vs. 0.247 eV），同时展现出更优的泛化能力。

    arXiv:2503.04492v4 Announce Type: replace-cross  Abstract: In the rapidly advancing field of materials informatics, nonlinear machine learning models have demonstrated exceptional predictive capabilities for material properties. However, their black-box nature limits interpretability, and they may incorporate features that do not contribute to -- or even deteriorate -- model performance. This study employs explainable ML (XML) techniques, including permutation feature importance and the SHapley Additive exPlanation, applied to a pristine support vector regression model designed to predict band gaps at the GW level using 18 input features. Guided by XML-derived individual feature importance, a simple framework is proposed to construct reduced-feature predictive models. Model evaluations indicate that an XML-guided compact model, consisting of the top five features, achieves comparable accuracy to the pristine model on in-domain datasets (0.254 vs. 0.247 eV) while showing improved genera
    
[^348]: MASK基准：解耦AI系统中的诚实性与准确性

    The MASK Benchmark: Disentangling Honesty From Accuracy in AI Systems

    [https://arxiv.org/abs/2503.03750](https://arxiv.org/abs/2503.03750)

    该论文提出了MASK基准，通过一个大规模人工精选的真实数据集直接测量模型“主动撒谎”的行为，首次实现了将AI系统的诚实性与准确性真正解耦。

    

    随着大语言模型（LLM）能力的提升和智能体化，对其输出的信任要求显著增长，与此同时，人们越来越担心模型可能会为了追求自身目标而学会撒谎。为应对这些担忧，围绕LLM“诚实性”这一概念的研究逐渐兴起，并出现了一系列旨在缓解欺骗行为的干预方法。然而，一些声称测量诚实性的基准实际上只是变相测量准确性——即模型信念的正确性。此外，目前尚不存在能直接测量语言模型在压力下是否会与经过稳健引导所形成的信念相矛盾的基准。在本工作中，我们引入了一个真实、大规模、由人工精心整理的数据集，用于直接测量“主动撒谎”行为，从而使我们能够将准确性与诚实性区分开来。在多样化的LLM中，我们发现虽然更大的模型在我们的基准上获得了更高的准确性

    arXiv:2503.03750v4 Announce Type: replace-cross  Abstract: As large language models (LLMs) become more capable and agentic, the requirement for trust in their outputs grows significantly, yet at the same time concerns have been mounting that models may learn to lie in pursuit of their goals. To address these concerns, a body of work has emerged around the notion of "honesty" in LLMs, along with interventions aimed at mitigating deceptive behaviors. However, some benchmarks claiming to measure honesty in fact simply measure accuracy--the correctness of a model's beliefs--in disguise. Moreover, no benchmarks currently exist for directly measuring whether language models contradict a robustly elicited belief under pressure. In this work, we introduce a realistic, large-scale human-curated dataset for directly measuring lies of commission, allowing us to disentangle accuracy from honesty. Across a diverse set of LLMs, we find that while larger models obtain higher accuracy on our benchmark
    
[^349]: 基于自适应感知损失函数的顺序有损压缩

    Sequential Lossy Compression with Self-Adaptive Perception Loss Function

    [https://arxiv.org/abs/2502.10628](https://arxiv.org/abs/2502.10628)

    本文提出了一种自适应感知损失函数（PLF-SA），通过考虑当前源帧与先前重建结果之间的联合分布，在因果低延迟顺序有损压缩中同时避免误差持续现象并更好地利用高质量重建结果之间的时间相关性。

    

    本文研究了因果的、低延迟的顺序有损压缩，以均方误差（MSE）作为失真损失，并使用感知损失函数（PLF）来增强重建结果的真实感。作为主要贡献，我们提出并分析了一种新的感知损失函数，该函数考虑了当前源帧与先前重建结果之间的联合分布。我们为第一阶马尔可夫源提供了率-失真-感知区域的内界和外界，并详细分析了高斯模型。从定性角度来看，所提出的损失函数能够同时避免误差持续（error-permanence）现象，并更好地利用高质量重建结果之间的时间相关性。所提出的损失函数被称为自适应感知损失函数（PLF-SA），因为其行为会根据重建帧的质量进行自适应调整。我们对所提出的感知损失函数与以往的（方法）进行了详细比较。

    arXiv:2502.10628v2 Announce Type: replace  Abstract: This paper considers causal, low-latency, sequential lossy compression, with mean squared error (MSE) as the distortion loss, and a perception loss function (PLF) to enhance the realism of reconstructions. As the main contribution, we propose and analyze a new PLF that considers the joint distribution between the current source frame and the previous reconstructions. We provide inner and outer bounds on the rate-distortion-perception region for first-order Markov sources and analyze the Gaussian model in detail. From a qualitative perspective, the proposed loss can simultaneously avoid the error-permanence phenomenon and also better exploit the temporal correlation between high-quality reconstructions. The proposed loss is referred to as self-adaptive perception loss function (PLF-SA), as its behavior adapts to the quality of reconstructed frames. We provide a detailed comparison of the proposed perception loss function with previous
    
[^350]: 一种用于材料生成的周期性贝叶斯流

    A Periodic Bayesian Flow for Material Generation

    [https://arxiv.org/abs/2502.02016](https://arxiv.org/abs/2502.02016)

    提出了CrysBFN，一种基于周期性贝叶斯流的新型晶体生成方法，其通过非单调的熵动力学将贝叶斯流网络扩展到非欧几里得流形上的晶体结构建模。

    

    由于晶体具有独特的周期性物理对称性，晶体数据分布的生成建模是一项重要且具有挑战性的任务。基于扩散的方法在建模晶体分布方面已显示出早期的潜力。最近，贝叶斯流网络（Bayesian Flow Networks）被引入用于聚合带噪声的潜在变量，从而产生方差减小的参数空间，该方法已被证明在建模具有结构约束的欧几里得数据分布方面具有优势（Song 等，2023）。受此启发，我们试图通过克服具有挑战性的理论问题，释放其在建模位于非欧几里得流形上的变量（例如晶体结构中的变量）方面的潜力。我们提出了CrysBFN，一种新颖的晶体生成方法，其核心是提出了周期性贝叶斯流，该流通过展现非单调的熵动力学，与最初基于高斯的BFN存在本质区别。

    arXiv:2502.02016v2 Announce Type: replace-cross  Abstract: Generative modeling of crystal data distribution is an important yet challenging task due to the unique periodic physical symmetry of crystals. Diffusion-based methods have shown early promise in modeling crystal distribution. More recently, Bayesian Flow Networks were introduced to aggregate noisy latent variables, resulting in a variance-reduced parameter space that has been shown to be advantageous for modeling Euclidean data distributions with structural constraints (Song et al., 2023). Inspired by this, we seek to unlock its potential for modeling variables located in non-Euclidean manifolds e.g. those within crystal structures, by overcoming challenging theoretical issues. We introduce CrysBFN, a novel crystal generation method by proposing a periodic Bayesian flow, which essentially differs from the original Gaussian-based BFN by exhibiting non-monotonic entropy dynamics. To successfully realize the concept of periodic B
    
[^351]: 同质性偏差仅在西班牙裔美国人和女性方面于七个语言模型中表现一致

    Homogeneity Bias Is Consistent Across Seven Language Models Only for Hispanic Americans and Women

    [https://arxiv.org/abs/2501.02211](https://arxiv.org/abs/2501.02211)

    本研究在约730种分析组合下测试七个开放聊天模型，发现同质性偏差仅在西班牙裔美国人和女性两个群体上跨模型一致存在，而非裔和亚裔美国人相关的偏差因模型而异，且主要由名字引起。

    

    此前有报告称，语言模型在描写少数族裔和女性时，比描写美国白人和男性时缺乏多样性，这种模式被称为同质性偏差。但大多数报告只测试了单一模型。本研究测试了七个开放的聊天模型，使用明确提及群体名称的请求，并对每个模型在大约730种分析选择组合下进行了检验。在标准设置下，关于西班牙裔美国人和女性的文本在所有七个模型中都更加同质化，即使隐藏名字后仍然如此，尽管性别效应较小。对于非裔和亚裔美国人，偏差的方向则因模型而异。对于非裔美国人而言，这些差异主要来自模型文本中的名字；在隐藏名字后，模型对非裔美国人的估计不再表现出可检测的差异。此外，聊天模型还会用一种共享的身份词汇来描述少数族裔群体，而标准测量方法无法捕捉到这一点。只有关于西班牙裔和性别的模式可以预期在其他情况下依然成立。

    arXiv:2501.02211v4 Announce Type: replace-cross  Abstract: Language models have been reported to write about racial minorities and women with less variety than about White Americans and men, a pattern called homogeneity bias. Most reports tested one model. We tested seven open chat models, with requests that name the group, under about 730 combinations of analysis choices per model. At standard settings, text about Hispanic Americans and about women was more uniform in all seven models, even with first names hidden, although the gender effect was small. For African and Asian Americans, the direction depended on the model. For African Americans, these differences came mainly from the first names in the models' texts. With names hidden, the models' estimates for African Americans no longer differed detectably. Chat models also described minority subjects with a shared identity vocabulary that the standard measure misses. Only the Hispanic and gender patterns can be expected to hold in ot
    
[^352]: 基于守恒定律的图学习用于时空动力学预测

    Conservation-informed Graph Learning for Spatiotemporal Dynamics Prediction

    [https://arxiv.org/abs/2412.20962](https://arxiv.org/abs/2412.20962)

    本文提出守恒信息图神经网络（CiGNN），通过对称性将广义守恒定律嵌入多尺度图网络并结合潜在时间推进策略，实现了有限数据下可解释的时空动力学预测。

    

    以数据为中心的方法在理解和预测时空动力学方面展现出巨大潜力，能够更好地设计和控制目标系统。然而，深度学习模型往往缺乏可解释性、无法遵循内在物理规律，且难以应对多样化的领域。尽管基于几何的方法（如图神经网络GNN）已被提出以进一步应对这些挑战，它们仍需要从大型数据集中挖掘隐含的物理定律，并过度依赖丰富的标注数据。本文提出了守恒信息图神经网络（CiGNN），这是一种端到端可解释的学习框架，能够在有限训练数据的基础上学习时空动力学。该网络通过对称性设计以遵循广义守恒定律，其中守恒与非守恒信息在由潜在时间推进策略所增强的多尺度空间中进行传递。

    arXiv:2412.20962v4 Announce Type: replace-cross  Abstract: Data-centric methods have shown great potential in understanding and predicting spatiotemporal dynamics, enabling better design and control of the object system. However, deep learning models often lack interpretability, fail to obey intrinsic physics, and struggle to cope with the various domains. While geometry-based methods, e.g., graph neural networks (GNNs), have been proposed to further tackle these challenges, they still need to find the implicit physical laws from large datasets and rely excessively on rich labeled data. In this paper, we herein introduce the conservation-informed GNN (CiGNN), an end-to-end explainable learning framework, to learn spatiotemporal dynamics based on limited training data. The network is designed to conform to the general conservation law via symmetry, where conservative and non-conservative information passes over a multiscale space enhanced by a latent temporal marching strategy. The effi
    
[^353]: 基于抑制局部熵下降的零样本神经架构搜索

    Zero-Shot NAS via the Suppression of Local Entropy Decrease

    [https://arxiv.org/abs/2411.06236](https://arxiv.org/abs/2411.06236)

    本文提出了一种无需数据且无需运行网络的零成本代理SED，通过架构拓扑量化局部熵下降的抑制程度，证明了特定拓扑会降低特征图局部熵从而损害网络性能，并在架构选择上超越大多数现有最先进代理。

    

    架构性能评估是神经架构搜索（NAS）中最耗时的部分。零样本NAS通过使用零成本代理替代训练来加速评估过程。尽管行之有效，现有的零成本代理需要调用反向传播或在输入数据上运行网络，这使得进一步加速代理计算变得困难。为了缓解这一问题，本研究使用架构拓扑来评估网络性能。我们证明了特定的架构拓扑会降低特征图的局部熵，将特定特征退化为偏置，从而降低网络性能。基于这一证明，架构拓扑被用来量化局部熵下降的抑制程度（SED），作为一种无需数据、无需运行的代理。实验结果表明，SED在五个基准上的架构选择方面优于大多数最先进的代理方法。

    arXiv:2411.06236v4 Announce Type: replace  Abstract: Architecture performance evaluation is the most time-consuming part of neural architecture search (NAS). Zero-Shot NAS accelerates the evaluation by utilizing zero-cost proxies instead of training. Though effective, existing zero-cost proxies require invoking backpropagations or running networks on input data, making it difficult to further accelerate the computation of proxies. To alleviate this issue, architecture topologies are used to evaluate the performance of networks in this study. We prove that particular architectural topologies decrease the local entropy of feature maps, which degrades specific features to a bias, thereby reducing network performance. Based on this proof, architectural topologies are utilized to quantify the suppression of local entropy decrease (SED) as a data-free and running-free proxy. Experimental results show that SED outperforms most state-of-the-art proxies in terms of architecture selection on fiv
    
[^354]: 基于Transformer分层融合网络的多模态音频疾病预测

    Multimodal Audio-based Disease Prediction with Transformer-based Hierarchical Fusion Network

    [https://arxiv.org/abs/2410.09289](https://arxiv.org/abs/2410.09289)

    提出了一种基于Transformer的分层融合网络，通过同时进行模态内和模态间的分层融合，充分利用多模态音频数据的互补特性，从而提升音频疾病预测的诊断性能。

    

    基于音频的疾病预测正在成为传统医学诊断方法的一种有前景的补充，有助于实现早期、便捷且无创的疾病检测与预防。多模态融合通过整合生物声学模态内部或跨模态的不同域特征，已被证明能够有效提升诊断性能。然而，该领域大多数现有方法采用单边融合策略，仅关注模态内融合或模态间融合。这种方式限制了对不同声学特征域与生物声学模态之间互补特性的充分利用。此外，对模态特定空间与模态共享空间中潜在依赖关系的探索不足且相互孤立，削弱了这些方法处理多模态数据固有异质性的能力。为填补这些空白，我们提出了一种基于Transformer的分层融合网络，旨在……（摘要不完整）

    arXiv:2410.09289v3 Announce Type: replace-cross  Abstract: Audio-based disease prediction is emerging as a promising supplement to traditional medical diagnosis methods, facilitating early, convenient, and non-invasive disease detection and prevention. Multimodal fusion, which integrates features from various domains within or across bio-acoustic modalities, has proven effective in enhancing diagnostic performance. However, most existing methods in the field employ unilateral fusion strategies that focus solely on either intra-modal or inter-modal fusion. This approach limits the full exploitation of the complementary nature of diverse acoustic feature domains and bio-acoustic modalities. Additionally, the inadequate and isolated exploration of latent dependencies within modality-specific and modality-shared spaces curtails their capacity to manage the inherent heterogeneity in multimodal data. To fill these gaps, we propose a transformer-based hierarchical fusion network designed for 
    
[^355]: 具有直接体积信息传递与特征增强的时空图学习

    Spatiotemporal Graph Learning with Direct Volumetric Information Passing and Feature Enhancement

    [https://arxiv.org/abs/2409.18013](https://arxiv.org/abs/2409.18013)

    该论文提出了单元嵌入与特征增强图神经网络，通过在节点-边消息传递中嵌入可学习单元属性并将局部聚合从一阶提升到更高阶，从而更好地捕捉时空动力学中区域特征的空间依赖性。

    

    数据驱动的物理系统学习引起了广泛关注，许多神经模型已被开发出来。特别是，基于网格的图神经网络在跨任意几何域建模时空动力学方面展现出了显著潜力。然而，现有GNN中的节点-边消息传递与聚合机制限制了其表示学习能力。在本文中，我们提出了一个双模块框架——单元嵌入与特征增强图神经网络，用于学习时空动力学。具体而言，我们在常见的节点-边消息传递过程中嵌入了可学习的单元属性，从而更好地捕捉区域特征的空间依赖性。这种策略本质上将局部聚合方案从一阶（例如，从边到节点）提升到更高阶（例如，从体积和边到节点），从而利用体积信息……（原文截断）

    arXiv:2409.18013v3 Announce Type: replace  Abstract: Data-driven learning of physical systems has kindled significant attention, where many neural models have been developed. In particular, mesh-based graph neural networks (GNNs) have demonstrated significant potential in modeling spatiotemporal dynamics across arbitrary geometric domains. However, the existing node-edge message-passing and aggregation mechanism in GNNs limits the representation learning ability. In this paper, we proposed a dual-module framework, Cell-embedded and Feature-enhanced Graph Neural Network (aka, CeFeGNN), for learning spatiotemporal dynamics. Specifically, we embed learnable cell attributions to the common node-edge message passing process, which better captures the spatial dependency of regional features. Such a strategy essentially upgrades the local aggregation scheme from first order (e.g., from edge to node) to a higher order (e.g., from volume and edge to node), which takes advantage of volumetric in
    
[^356]: 用于分析学习与培训环境的多模态方法：一项系统性文献综述

    Multimodal Methods for Analyzing Learning and Training Environments: A Systematic Literature Review

    [https://arxiv.org/abs/2408.14491](https://arxiv.org/abs/2408.14491)

    该论文通过对122项研究的系统性文献综述，提出了一个涵盖从数据感知到反馈全流程的多模态学习分析（MMLA）自下而上框架与分类体系，为研究人员设计和开展多模态研究提供了指导。

    

    多模态机器学习（包括大型语言模型）的最新进展，扩展了我们在学习与培训情境中收集和分析多模态数据（如语音、视频和眼动注视）的能力。以往的综述仅关注流程中的个别环节（如概念模型、数据融合），而缺乏对应用型多模态环境中实证方法的全面综述。为此，本综述对122项研究进行了回顾，并做出了四项贡献。首先，我们推导出一个自下而上的多模态学习分析（MMLA）框架与分类体系，涵盖从数据感知到反馈的完整流程，可为研究人员设计多模态研究提供指导。该框架包含四个组成部分，每个部分均有对应的分类体系：学习或培训环境；多模态数据，被划分为五个模态组（自然语言、视觉、生理信号、以人为中心的证据和环境日志）；

    arXiv:2408.14491v3 Announce Type: replace  Abstract: Recent advances in multimodal machine learning, including large language models (LLMs), have expanded our ability to collect and analyze multimodal data such as speech, video, and eye gaze in learning and training contexts. Prior reviews have addressed individual pipeline components (e.g., conceptual models, data fusion), but a comprehensive review of empirical methods in applied multimodal environments is lacking. In response, this review of 122 studies makes four contributions. First, we derive a bottom-up framework and taxonomy for multimodal learning analytics (MMLA) that span the full pipeline from sensing to feedback and serve as a guideline for researchers designing multimodal studies. The framework has four components, each with a taxonomy: the learning or training environment; multimodal data, organized into five modality groups (Natural Language, Vision, Physiological Signals, Human-Centered Evidence, and Environment Logs);
    
[^357]: 自适应参数化激活函数：跨任务统一与泛化激活函数

    Adaptive Parametric Activation: Unifying and Generalising Activation Functions Across Tasks

    [https://arxiv.org/abs/2407.08567](https://arxiv.org/abs/2407.08567)

    该论文提出自适应参数化激活函数（APA），通过单一公式统一了大多数常见激活函数，并能与数据分布自适应匹配，在平衡与不平衡分类任务的中间层和注意力层中均显著优于现有最先进方法。

    

    arXiv:2407.08567v4 公告类型：replace-cross 摘要：激活函数在模型优化中扮演着至关重要的角色，然而其最优选择仍不明确。例如，Sigmoid 激活函数是平衡分类任务中的默认选择，但在不平衡分类中，由于其对高频类别的偏向，它被证明并不合适。在这项工作中，我们通过对平衡和不平衡网络的分类层及中间层进行全面的统计分析，深入研究了这一现象，并通过实验证明，使激活函数与数据分布相匹配，能够在平衡和不平衡任务中都提升性能。为此，我们提出了自适应参数化激活函数（APA），这是一种新颖且通用的激活函数，将大多数常见的激活函数统一在单一公式之下。APA 可以应用于中间层和注意力层，显著超越了当前最先进（state-of-the-art）的……（原文在此处截断）

    arXiv:2407.08567v4 Announce Type: replace-cross  Abstract: The activation function plays a crucial role in model optimisation, yet the optimal choice remains unclear. For example, the Sigmoid activation is the de-facto activation in balanced classification tasks, however, in imbalanced classification, it proves inappropriate due to bias towards frequent classes. In this work, we delve deeper in this phenomenon by performing a comprehensive statistical analysis in the classification and intermediate layers of both balanced and imbalanced networks and we empirically show that aligning the activation function with the data distribution, enhances the performance in both balanced and imbalanced tasks. To this end, we propose the Adaptive Parametric Activation (APA) function, a novel and versatile activation function that unifies most common activation functions under a single formula. APA can be applied in both intermediate layers and attention layers, significantly outperforming the state-
    
[^358]: 词元空间：一个用于AI计算的范畴论框架

    Token Space: A Category Theory Framework for AI Computations

    [https://arxiv.org/abs/2404.11624](https://arxiv.org/abs/2404.11624)

    本文提出了词元空间这一用于AI计算的范畴论框架，并证明通过代数词元化方法可将各类有限性结构对象范畴完全忠实地嵌入其中，同时保持二元乘积和等化子，为AI计算提供了坚实的数学基础。

    

    我们引入了词元空间，这是一个用于AI计算的范畴论框架。一个词元是一个有限元组，其条目为承载集合的元素或固定核心的符号；词元类是一个集合连同此类词元的一个堆，而词元映射是保持每个词元的函数。词元空间是通过在集合范畴上添加单位集范畴、构造乘积并取子集扩张而构建的。我们证明所得到的范畴拥有所有有限极限、有限余积和指数对象，但与集合范畴Set不同，它们不是拓扑斯。随后我们引入了代数词元化方法：将结构化集合的常量、关系以及运算的图记录为以核心符号为头的词元。这使得每一个有限性结构对象范畴（如带点集合、序、图、环、向量空间）都能完全忠实地嵌入到词元空间中，并同时保持二元乘积和等化子；拓扑……

    arXiv:2404.11624v2 Announce Type: replace-cross  Abstract: We introduce the Token Space, a categorical framework for AI computations. A Token is a finite tuple whose entries are elements of a carrier set or symbols of a fixed core; a Token class is a set together with a heap of such Tokens, and Token maps are the functions preserving every Token. The Token Space is built from the category of sets by adjoining identity set categories, forming products and taking a subsets extension. We prove that the resulting categories have all finite limits, finite coproducts and exponentials, but, unlike Set, are not topoi. We then introduce algebraic tokenization: the constants, relations and graphs of operations of a structured set are recorded as Tokens headed by a core symbol. This gives a full and faithful embedding of every finitary category of structured objects (pointed sets, orders, graphs, rings, vector spaces) into the Token Space which preserves binary products and equalizers; topologica
    
[^359]: 重新思考基于偏差-方差分解的半监督不平衡节点分类问题

    Rethinking Semi-Supervised Imbalanced Node Classification from Bias-Variance Decomposition

    [https://arxiv.org/abs/2310.18765](https://arxiv.org/abs/2310.18765)

    本文提出了一种新的方法来解决图神经网络中的类别不平衡问题。该方法将不平衡节点分类和偏差-方差分解相结合，利用图扩充技术估计方差，并通过正则项减轻不平衡的影响。在多个基准数据集上进行的测试结果表明，该方法在各种不平衡场景中优于现有最先进的方法，并为解决GNN中的不平衡节点分类问题提供了一种新颖的理论视角。

    

    本文介绍了一种新的方法来解决图神经网络（GNN）中的类别不平衡问题。我们的方法将不平衡节点分类和偏差-方差分解相结合，建立了一个将数据不平衡与模型方差密切相关的理论框架。我们还利用图扩充技术来估计方差，并设计了一个正则项来减轻不平衡的影响。我们在多个基准数据集上进行了详尽的测试，包括自然不平衡的数据集和公开划分的类别不平衡数据集，结果表明我们的方法在各种不平衡场景中优于现有最先进的方法。该工作为解决GNN中的不平衡节点分类问题提供了一种新颖的理论视角。

    This paper introduces a new approach to address the issue of class imbalance in graph neural networks (GNNs) for learning on graph-structured data. Our approach integrates imbalanced node classification and Bias-Variance Decomposition, establishing a theoretical framework that closely relates data imbalance to model variance. We also leverage graph augmentation technique to estimate the variance, and design a regularization term to alleviate the impact of imbalance. Exhaustive tests are conducted on multiple benchmarks, including naturally imbalanced datasets and public-split class-imbalanced datasets, demonstrating that our approach outperforms state-of-the-art methods in various imbalanced scenarios. This work provides a novel theoretical perspective for addressing the problem of imbalanced node classification in GNNs.
    
[^360]: 一种基于矩匹配的可测试学习方法及Rademacher复杂度的新刻画

    A Moment-Matching Approach to Testable Learning and a New Characterization of Rademacher Complexity

    [https://arxiv.org/abs/2211.13312](https://arxiv.org/abs/2211.13312)

    本文提出基于矩匹配与概率度量距离的新方法，为所有允许低度夹逼多项式的概念类构建高效可测试学习器，并作为推论恢复了Rubinfeld-Vasilyan的结果且加以改进。

    

    arXiv:2211.13312v2 公告类型：替换 摘要：Rubinfeld和Vasilyan（STOC 2023）近期的一篇杰出论文开创了“可测试学习”（testable learning）的研究方向，其目标是用可高效验证的假设来替代难以验证的分布假设（如高斯性），并要求学习器在未知分布通过相应测试时能够保证成功。在该模型下，他们给出了在可被高斯分布证明满足的可测试假设下学习半空间的高效算法。本文提出了一种开发可测试学习算法的强大新方法，利用了矩匹配以及概率空间中度量距离的工具。我们为任何允许低度“夹逼多项式”（sandwiching polynomials）的概念类获得了高效的可测试学习器，这涵盖了我们所拥有普通不可知学习器的大多数重要例子。作为我们技术的推论，我们恢复了Rubinfeld和Vasilyan的结果，同时取得了改进（摘要在此处截断）。

    arXiv:2211.13312v2 Announce Type: replace  Abstract: A remarkable recent paper by Rubinfeld and Vasilyan (STOC 2023) initiated the study of \emph{testable learning}, where the goal is to replace hard-to-verify distributional assumptions (such as Gaussianity) with efficiently testable ones and to require that the learner succeed whenever the unknown distribution passes the corresponding test. In this model, they gave an efficient algorithm for learning halfspaces under testable assumptions that are provably satisfied by Gaussians.   In this paper we give a powerful new approach for developing algorithms for testable learning using tools from moment matching and metric distances in probability. We obtain efficient testable learners for any concept class that admits low-degree \emph{sandwiching polynomials}, capturing most important examples for which we have ordinary agnostic learners. We recover the results of Rubinfeld and Vasilyan as a corollary of our techniques while achieving impro
    
[^361]: 贝叶斯神经网络：导论与综述

    Bayesian Neural Networks: An Introduction and Survey

    [https://arxiv.org/abs/2006.12024](https://arxiv.org/abs/2006.12024)

    本文对贝叶斯神经网络及其开创性研究进行了介绍和综述，比较了不同的近似推理方法，并指出了未来研究可以改进现有方法的方向。

    

    神经网络（NNs）在许多具有挑战性的机器学习任务中提供了最先进的结果，例如计算机视觉、语音识别和自然语言处理领域的检测、回归和分类。尽管取得了成功，但神经网络通常以频率学派的方式实现，这意味着它们无法对其预测中的不确定性进行推理。本文介绍了贝叶斯神经网络（BNNs）及其实现方面的开创性研究，比较了不同的近似推理方法，并以此来突出未来研究可以在哪些方面改进现有方法。

    arXiv:2006.12024v4 Announce Type: replace-cross  Abstract: Neural Networks (NNs) have provided state-of-the-art results for many challenging machine learning tasks such as detection, regression and classification across the domains of computer vision, speech recognition and natural language processing. Despite their success, they are often implemented in a frequentist scheme, meaning they are unable to reason about uncertainty in their predictions. This article introduces Bayesian Neural Networks (BNNs) and the seminal research regarding their implementation. Different approximate inference methods are compared, and used to highlight where future research can improve on current methods.
    
[^362]: 面向斗地主的组合Q学习

    Combinatorial Q-Learning for Dou Di Zhu

    [https://arxiv.org/abs/1901.08925](https://arxiv.org/abs/1901.08925)

    本文提出组合Q学习（CQL）方法，通过两阶段网络缩减动作空间并结合顺序不变的max池化操作提取基本动作间关系，有效解决了斗地主中巨大组合动作空间的挑战，其性能优于朴素Q学习和A3C等基线算法。

    

    近年来，深度强化学习（DRL）受到了广泛关注，并已被证明能够在Atari游戏和围棋中达到甚至超越人类水平。然而，这些游戏通常被假设具有少量固定的动作数量，并且可以用简单的CNN网络进行训练。在本文中，我们研究了一类在亚洲流行的特殊纸牌游戏——斗地主，在该游戏中，两个对抗性的智能体组在每个时间步都必须考虑大量的出牌组合，从而导致动作数量巨大。我们提出了一种处理组合动作的新颖方法，称之为组合Q学习（CQL）。我们采用两阶段网络来缩减动作空间，并利用顺序不变的max池化操作来提取基本动作之间的关系。实验结果表明，我们的方法优于其他基线学习算法，如朴素Q学习和A3C。我们还开发了一个易于使用的纸牌游戏环境……

    arXiv:1901.08925v3 Announce Type: replace-cross  Abstract: Deep reinforcement learning (DRL) has gained a lot of attention in recent years, and has been proven to be able to play Atari games and Go at or above human levels. However, those games are assumed to have a small fixed number of actions and could be trained with a simple CNN network. In this paper, we study a special class of Asian popular card games called Dou Di Zhu, in which two adversarial groups of agents must consider numerous card combinations at each time step, leading to huge number of actions. We propose a novel method to handle combinatorial actions, which we call combinatorial Q-learning (CQL). We employ a two-stage network to reduce action space and also leverage order-invariant max-pooling operations to extract relationships between primitive actions. Results show that our method prevails over other baseline learning algorithms like naive Q-learning and A3C. We develop an easy-to-use card game environments and tr
    
[^363]: 完美对齐可能对图形对比学习产生负面影响

    Perfect Alignment May be Poisonous to Graph Contrastive Learning. (arXiv:2310.03977v1 [cs.LG])

    [http://arxiv.org/abs/2310.03977](http://arxiv.org/abs/2310.03977)

    本研究探讨了图形对比学习中增强方法和下游性能的关系，并发现图形对比学习主要通过分离不同类别的节点来为下游任务做出贡献。

    

    图形对比学习旨在通过对齐正样本和分离负样本来学习节点表示。然而，在基于图形的学习中，对于特定增强方法背后的内在规律的研究有限。什么样的增强方法可以提高下游性能？对比学习如何实际影响下游任务？为什么增强的幅度很重要？本文试图通过建立增强方法和下游性能之间的联系，以及对对比学习的泛化性进行研究来回答这些问题。我们的发现表明，图形对比学习主要通过分离不同类别而不是聚集同一类别的节点来为下游任务做出贡献。因此，无法解释对比学习的成功，即全部样本完美对齐和增强重叠。为了理解增强如何辅助对比学习过程，我们进行了进一步的研究。

    Graph Contrastive Learning (GCL) aims to learn node representations by aligning positive pairs and separating negative ones. However, limited research has been conducted on the inner law behind specific augmentations used in graph-based learning. What kind of augmentation will help downstream performance, how does contrastive learning actually influence downstream tasks, and why the magnitude of augmentation matters? This paper seeks to address these questions by establishing a connection between augmentation and downstream performance, as well as by investigating the generalization of contrastive learning. Our findings reveal that GCL contributes to downstream tasks mainly by separating different classes rather than gathering nodes of the same class. So perfect alignment and augmentation overlap which draw all intra-class samples the same can not explain the success of contrastive learning. Then in order to comprehend how augmentation aids the contrastive learning process, we conduct 
    
[^364]: 约束条件下的策略优化用于多功能安全强化学习

    Constraint-Conditioned Policy Optimization for Versatile Safe Reinforcement Learning. (arXiv:2310.03718v1 [cs.LG])

    [http://arxiv.org/abs/2310.03718](http://arxiv.org/abs/2310.03718)

    这个论文提出了一种约束条件下的策略优化框架，用于训练多功能安全强化学习智能体。通过引入多功能值估计和有条件的变分推理模块，该框架在训练效率和零-shot适应能力方面表现优于基准方法。

    

    安全强化学习（RL）专注于训练在预定义安全约束条件下能够最大化奖励的智能体。然而，在部署过程中，学习能够适应不同安全约束要求且无需重新训练的多功能安全策略仍然是一个较为未开发和具有挑战性的领域。在这项工作中，我们提出了多功能安全强化学习问题，并考虑了两个主要需求：训练效率和零-shot适应能力。为了解决这些问题，我们引入了Conditioned Constrained Policy Optimization（CCPO）框架，包括两个关键模块：（1）多功能值估计（VVE），用于在未见过的阈值条件下近似值函数，并且（2）有条件的变分推理（CVI），用于在策略优化中编码任意约束阈值。我们的大量实验表明，CCPO在安全和任务性能方面优于基准，并保持了对不同约束的零-shot适应能力。

    Safe reinforcement learning (RL) focuses on training reward-maximizing agents subject to pre-defined safety constraints. Yet, learning versatile safe policies that can adapt to varying safety constraint requirements during deployment without retraining remains a largely unexplored and challenging area. In this work, we formulate the versatile safe RL problem and consider two primary requirements: training efficiency and zero-shot adaptation capability. To address them, we introduce the Conditioned Constrained Policy Optimization (CCPO) framework, consisting of two key modules: (1) Versatile Value Estimation (VVE) for approximating value functions under unseen threshold conditions, and (2) Conditioned Variational Inference (CVI) for encoding arbitrary constraint thresholds during policy optimization. Our extensive experiments demonstrate that CCPO outperforms the baselines in terms of safety and task performance while preserving zero-shot adaptation capabilities to different constraint 
    
[^365]: UNREAL: 用于重度不平衡节点分类的未标记节点检索和标记方法

    UNREAL:Unlabeled Nodes Retrieval and Labeling for Heavily-imbalanced Node Classification. (arXiv:2303.10371v1 [cs.LG])

    [http://arxiv.org/abs/2303.10371](http://arxiv.org/abs/2303.10371)

    本文提出了一种用于重度不平衡节点分类的迭代过采样方法UNREAL，通过添加未标记节点而不是合成节点，解决了特征和邻域生成的难题，并利用节点嵌入空间中的无监督学习进行几何排名来有效地校准伪标签分配。

    

    在现实世界的节点分类任务中，极度倾斜的标签分布很常见。如果不合适地处理，这对少数类别的GNNs性能会有极大的影响。由于其实用性，最近一系列的研究都致力于解决这个难题。现有的过采样方法通过产生“假”的少数节点和合成其特征和局部拓扑来平滑标签分布，这在很大程度上忽略了图上未标记节点的丰富信息。在本文中，我们提出了UNREAL，一种迭代过采样方法。第一个关键区别在于，我们只添加未标记节点而不是合成节点，这消除了特征和邻域生成的挑战。为了选择要添加的未标记节点，我们提出了几何排名来对未标记节点进行排名。几何排名利用节点嵌入空间中的无监督学习来有效地校准伪标签分配。最后，我们确定了问题。

    Extremely skewed label distributions are common in real-world node classification tasks. If not dealt with appropriately, it significantly hurts the performance of GNNs in minority classes. Due to its practical importance, there have been a series of recent research devoted to this challenge. Existing over-sampling techniques smooth the label distribution by generating ``fake'' minority nodes and synthesizing their features and local topology, which largely ignore the rich information of unlabeled nodes on graphs. In this paper, we propose UNREAL, an iterative over-sampling method. The first key difference is that we only add unlabeled nodes instead of synthetic nodes, which eliminates the challenge of feature and neighborhood generation. To select which unlabeled nodes to add, we propose geometric ranking to rank unlabeled nodes. Geometric ranking exploits unsupervised learning in the node embedding space to effectively calibrates pseudo-label assignment. Finally, we identify the issu
    

