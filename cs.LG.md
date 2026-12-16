# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [BanDiT: Pruning Frozen Diffusion Transformers Once for Any Budget](https://arxiv.org/abs/2612.25139) | BanDiT通过对网络组件按重要性排序，使冻结的预训练扩散Transformer只需一次剪枝即可支持任意稀疏度预算，并仅用0.9%参数的稀疏度条件适配器恢复质量，在移除40%计算量时仍保持接近稠密模型的生成效果。 |
| [^2] | [Training for Track & Field: A Benchmark of Machine-Learning-Based Track Finders in High-Luminosity LHC Conditions](https://arxiv.org/abs/2612.25133) | 该研究首次在高亮度LHC环境（pileup为200）下用统一评估标准对机器学习径迹查找器（GNN、Transformer、MaskFormer等）与传统组合卡尔曼滤波（CKF）方法的常规径迹重建性能进行基准比较，并通过探索37种配置选出三种代表性MaskFormer在高pileup条件下训练。 |
| [^3] | [NeoGFM: A Prior-Fitted Graph Foundation Model for Node and Link Tasks](https://arxiv.org/abs/2612.25112) | NeoGFM是一种基于transformer、采用邻居注意力机制并在合成图先验上预训练的图基础模型，通过通用的图先验生成方案捕捉节点特征、目标与拓扑间的复杂交互，有效支持节点和链接任务，并在41个真实数据集上表现优异。 |
| [^4] | [Tokenizer Choice and the Measured AdamW--SGD Gap in Small Language Models](https://arxiv.org/abs/2612.25092) | 本文发现分词器的选择会显著改变小语言模型中测得的SGD与AdamW验证损失差距：在稀有词元目标上，标准BPE的差距比Shifted和无边界BPE变体更大，但在整体验证集上两种变体的平均差距反而更高。 |
| [^5] | [Pattern Storage and Retrieval in CA3-Inspired Spiking Neural Networks at Reduced Scales](https://arxiv.org/abs/2612.25084) | 该论文提出对静息活动、放电频率和记忆进行联合优化来调节网络参数，并系统研究了CA3启发的脉冲神经网络在缩减至1:100、1:1,000和1:10,000尺度下联想记忆与模式补全功能的保持情况。 |
| [^6] | [Recency Decayed Prioritization for Context Estimation in Contextual MDPs](https://arxiv.org/abs/2612.25083) | 本文提出一种新近性衰减的经验优先化方法，依据转移难度等信息量指标降低训练缓冲区中过时经验的采样权重，从而更高效地训练上下文估计器，提升上下文MDP策略在部署时的表现。 |
| [^7] | [Multiscale Scientific Machine Learning Needs Scale-Resolved Evaluation and Design](https://arxiv.org/abs/2612.25079) | 该论文指出多尺度科学机器学习需要尺度分辨的评估与设计：传统聚合指标（如RMSE）会按能量折减弱频带的误差，作者提出基于滤波器组分解的评估协议，并以频带平衡一致性误差（BB-CE）作为核心指标来揭示各尺度上的模型表现。 |
| [^8] | [Estimating LLM Serving Latency Near and Beyond the Training Data](https://arxiv.org/abs/2612.25078) | 该论文提出了一种基于roofline上界加学习修正的方法来估计LLM服务延迟（TPOT），揭示了当GPU、模型或部署配置偏离训练数据时估计误差会显著增大，且仅靠已有基准数据训练的修正会系统性高估延迟，而在目标GPU上进行一次实测即可大幅提升估计精度。 |
| [^9] | [Theta: A Foundation Model of Neural Networks](https://arxiv.org/abs/2612.25075) | Theta是首个以神经网络权重本身为学习对象的基座模型，通过在来自5万个开放权重模型的1700亿个权重token上预训练Transformer自编码器，可将任意网络权重2倍压缩到可微潜空间，并开箱即用地支持嵌入、重建精调与潜空间优化能力。 |
| [^10] | [AnchorOpt: Structured Runtime Optimization in Agent Harnesses](https://arxiv.org/abs/2612.25069) | AnchorOpt 提出一种结构化运行时优化框架，通过从残余失败中反向定位关键决策、在运行时边界约束下搜索局部策略并在搜索停滞时扩展信号表示、最终按顺序安装控制器，将智能体框架中耦合的运行时控制问题分解为可处理的局部决策。 |
| [^11] | [Multi-Agent Zero Trust Framework for Cyber Attacks Detection and Mitigation](https://arxiv.org/abs/2612.25038) | 本文在 Agentic-ZTA 框架基础上提出一种基于检索增强生成（RAG）的多智能体零信任架构，由中央策略引擎协调多个 LLM 智能体持续监控活动会话并融合风险评估，实现对身份验证后网络攻击的持续检测与自主威胁缓解。 |
| [^12] | [Agnosia: Removing Harmful Visual Concepts from VLMs without Fine-tuning](https://arxiv.org/abs/2612.25035) | Agnosia提出了一种无需微调的方法，仅通过两步编辑视觉编码器，就能从视觉语言模型中彻底移除有害视觉概念，使攻击者难以通过越狱提示诱导出这些内容。 |
| [^13] | [Relay or Counterweight? Downstream Responses to Hidden-Unit and Attention-Head Ablation](https://arxiv.org/abs/2612.25014) | 该预注册研究发现，消融后表现出的“自修复”取决于训练机制：共享噪声（如共享 dropout）诱导下游单元形成对抗性的“配重”式补偿，而独立噪声产生“继电器”式直传，且惩罚敏感性之和与惩罚差异可分别诱导对抗与合作两种耦合方式。 |
| [^14] | [Can Vision-Language Models Follow the References in Architectural Drawings? A Benchmark of Grounded Links](https://arxiv.org/abs/2612.24993) | 本文提出了首个以两端锚定框对建筑图纸中引用链接（尺寸标注、构件编号、引出详图气泡等）进行评分的基准（含CAD、PDF与合成三层共46,445个五类链接），结果显示开源视觉-语言模型在整图零样本设置下近乎完全失败，而检测器加阅读器管线在引出标注任务上显著超越GPT-5.5。 |
| [^15] | [Weight-Space In-Context Reinforcement Learning](https://arxiv.org/abs/2612.24990) | 该论文提出权重空间上下文强化学习，让冻结的经验编码器将原始交互历史直接映射为轻量级MLP策略的参数，使策略能够在权重空间中独立执行多步动作而无需每步调用序列模型，并在135个未见连续控制任务上超越了Action-DPT等基线方法。 |
| [^16] | [Uniform Convergence for VC Classes under Dobrushin Dependence](https://arxiv.org/abs/2612.24970) | 本文证明了Dobrushin相依样本下VC类的一致大数定律，给出了依赖全变差影响矩阵最大行和 $a<1$ 的统一误差界，回答了Dagan等人关于0-1损失的问题，并通过beta-Bernoulli模型证明因子 $(1-a)^{-1/2}$ 是最优的。 |
| [^17] | [Generic Identification of Finite Luce Mixtures from Menu Variation](https://arxiv.org/abs/2612.24954) | 本文证明只要备择项数量相对于类型数量足够大，有限Luce混合模型即可从加总选择数据中被通有地识别，并给出了构造性地恢复效用与权重的具体程序。 |
| [^18] | [Observation-Adaptive Spatiotemporal Positional Encoding: A State-Space Perspective](https://arxiv.org/abs/2612.24951) | 该论文提出了一种基于状态空间模型的观测自适应时空位置编码，通过从含噪观测中估计系统自身状态变化的幅度并累积成内蕴时间坐标，克服了传统时钟时间无法反映物理系统状态变化程度的关键局限。 |
| [^19] | [Decoding Face Verification Decisions: A Locally Interpretable Boosted Features Approach in Video Archive Documentation](https://arxiv.org/abs/2612.24950) | 该论文提出一种局部可解释的增强特征人脸验证方法，通过网络搜索获取人脸样本并在视频档案内容中识别特定人物及其出现位置，同时分析了流程条件与自动人脸样本检索错误对端到端性能的影响。 |
| [^20] | [Looped Delta N-gram: Recitation as the Address of a Forward-Written N-gram Memory](https://arxiv.org/abs/2612.24932) | 提出Looped Delta N-gram方法，将自回归生成的复述内容本身作为稀疏N-gram记忆的读取地址，使权重冻结的语言模型能够仅通过前向传播写入新事实，并在提问时通过“先复述后回答”机制在无需上下文证据的情况下读回存储的事实。 |
| [^21] | [MOSS: Generative Super-Resolved Semantic Segmentation from Satellite Image Time Series](https://arxiv.org/abs/2612.24898) | 该论文提出MOSS模型系列（包括轻量级的MOSS-LITE和基于条件离散流匹配的MOSS-FLOW），利用卫星图像时间序列的时间信息与生成建模实现超分辨率语义分割，并建立了涵盖六个数据集的综合基准。 |
| [^22] | [TNT: A Channel-Agnostic Transformer for Joint Sleep Staging and Arousal Detection from Any PSG Montage](https://arxiv.org/abs/2612.24876) | TNT是一种通道无关的多模态多任务Transformer模型，无需固定PSG导联组合，可从任意可用的EEG、EOG和下颌EMG原始信号中，以每秒一次的高时间分辨率（比传统30秒epoch精细30倍）联合完成睡眠分期与觉醒检测。 |
| [^23] | [Resolving Rotational Ambiguity in JEPA World Models with Anisotropic Predictors](https://arxiv.org/abs/2612.24874) | 该论文提出闭式各向异性预测器AP-JEPA和PairSIGReg正则化方法，通过将损失分解为旋转不变的子空间选择项与坐标-因子对齐项，并联合正则化连续嵌入，在不增加参数和预测风险的前提下解决了JEPA世界模型中的旋转歧义问题。 |
| [^24] | [The Shape of Sample Complexity in Bayesian Best-Arm Identification](https://arxiv.org/abs/2612.24843) | 该论文刻画了贝叶斯固定置信度最优臂识别的样本复杂度，证明其由最优臂切换点附近的先验质量决定，并随密度指数 α 呈现三个相变阶段（α<2 时为 δ^(1-2/α)，α=2 时为 log²(1/δ)，α>2 时为 log(1/δ)）。 |
| [^25] | [Forgetting Is Affordable When Information Is Recoverable: Unbounded-Context Hybrid LLMs with $O(1)$ GPU Memory](https://arxiv.org/abs/2612.24831) | SpillKV基于“信息可恢复时遗忘是可负担的”原则，提出四层记忆架构，将混合循环-注意力大语言模型的GPU内存限制在O(1)，在数百万token的上下文中实现遗忘信息的可恢复，同时保留模型通用能力。 |
| [^26] | [HROD: Hazard-Relevant Out-of-Distribution Detection via Semantic Variable Selection](https://arxiv.org/abs/2612.24829) | 该论文提出HROD框架，利用视觉-语言模型离线识别任务特定危险并筛选相关观测变量子集，在该子空间中基于安全专家轨迹构建k近邻检测器并用保形预测校准阈值，从而优先检测危险相关的分布外机器人状态并带有统计保证。 |
| [^27] | [A Novel Framework for Decentralized Hybrid Federated and Split Learning](https://arxiv.org/abs/2612.24797) | 提出了一种去中心化混合联邦与拆分学习的新型框架，解决了在缺乏中心实体环境下客户端-辅助设备分配及聚合通信中继等资源分配挑战。 |
| [^28] | [A Semi-stochastic Sinkhorn Algorithm for Entropic Optimal Transport in the Imbalanced Support-size Regime](https://arxiv.org/abs/2612.24791) | 本文提出半随机Sinkhorn（SSS）算法，在不平衡支撑规模的熵正则最优传输问题中，将每次迭代成本降至O(min(m,n)·b)，同时保持与经典Sinkhorn算法相同的总体计算复杂度保证。 |
| [^29] | [Efficient Concept-Level Representation Learning with Cross-Document Context Awareness](https://arxiv.org/abs/2612.24781) | 该论文提出跨文档概念表示学习框架XC，通过概念压缩、语义上下文扩展和关系增强三个渐进阶段，将近线性计算成本与跨文档信息交互相结合，实现高效的概念级表示学习。 |
| [^30] | [Hogwild Hartigan k-means Clustering](https://arxiv.org/abs/2612.24756) | 提出Hogwild Hartigan算法，将Hartigan的重新分配准则应用于小批量数据，既避免了全样本批量应用导致的失败问题，又利用小批量实现了GPU并行加速的k均值聚类。 |
| [^31] | [Merging RL Experts: Skills Add, Drifts Compound](https://arxiv.org/abs/2612.24751) | 合并强化学习专家权重时，各专家技能基本能够相加保留，但模型漂移会超加性地复合（达各专家漂移之和的1.21至1.97倍），而将少数高敏感且共享的参数坐标恢复为基础值可有效缓解该问题。 |
| [^32] | [VisualReasoningGym: Adaptive and Verifiable RLVR Datasets for Compositional Reasoning Across Scientific and Natural Images](https://arxiv.org/abs/2612.24740) | 提出VisualReasoningGym框架，将静态视觉数据集转化为自适应可验证的RLVR数据集，在模型学习前沿动态生成组合推理问题，突破了固定问题仅对部分模型有效的局限。 |
| [^33] | [Leveraging Lifelong Learning for Automated Vehicles with Biological Intelligence: Paradigm and Validation in Motion Forecasting](https://arxiv.org/abs/2612.24736) | 本文提出受海马体神经回路启发的BioMeM新范式，借助生物智能解决自动驾驶车辆终身学习中的灾难性遗忘问题，在记忆稳定性与学习可塑性之间实现平衡。 |
| [^34] | [Ancient stone inscription character recognition using machine learning](https://arxiv.org/abs/2612.24718) | 本研究系统比较了27种机器学习模型（包括卷积神经网络和Transformer模型）用于识别西西里岛古代石刻上的希腊语和拉丁语铭文，在极具挑战性的真实数据集上文字检测和分类任务分别达到0.73和0.76的F1分数。 |
| [^35] | [Query Complexity and Noise Sensitivity Share a Threshold in the Binary Perceptron](https://arxiv.org/abs/2612.24697) | 该论文证明，二进制感知机中“用少量自适应线性测量找解”的查询复杂度任务与“选择抗噪声可预测解”的噪声敏感性任务共享同一负载阈值——正则容量约0.7624，且该结论不依赖于计算资源的限制。 |
| [^36] | [NL2KS: Generating Kripke Structures from Natural Language](https://arxiv.org/abs/2612.24695) | 该论文提出了NL2KS基准，通过基于互模拟的自动评估方法（无需人工或LLM评判），研究并衡量大语言模型从自然语言描述自动生成Kripke结构的能力，以解决模型检验中形式化建模这一手动且易出错的步骤。 |
| [^37] | [Transformers Are Wave Transformers: A Hypothesis and Experimental Evidence](https://arxiv.org/abs/2612.24689) | 该论文提出并实验验证了“Transformer 即波变换器”的假设——Transformer 通过调制、混频与选择性传递 token 位置间的振荡来运作，实验表明 token 角色可预测注意力分数任务相关分量的振幅与相位（恢复 98.2% 的配对间隔损失），相位与混频规则可预测内部激活变化（降低 68.34%–86.92% 的平方误差）。 |
| [^38] | [Breaking the Orchestration Monoculture: Training Generalizable LLM Agents via Multi-Orchestration RL](https://arxiv.org/abs/2612.24687) | 提出多编排强化学习（MORL），通过在结构各异的多编排池上联合训练共享策略，打破单一编排训练的“编排单一化”局限，显著提升LLM智能体的跨任务泛化能力。 |
| [^39] | [Learning Output Partitions for Interpretable and Efficient Multivariate Conformal Prediction](https://arxiv.org/abs/2612.24683) | 提出了因子化多变量共形预测（FMCP）这一模块化框架，通过学习输出坐标分区并将预测集构造为低维区域的笛卡尔积，在保证有限样本联合覆盖率的同时兼顾了预测区域的可解释性与体积效率。 |
| [^40] | [Which neural network layers have stable representations?](https://arxiv.org/abs/2612.24650) | 本研究通过比较六种架构各五个实例的层间表示，发现网络后期的层自相似性较低，并识别出最稳定的神经网络层满足三个标准——未被跳跃连接绕过、经过归一化、位于非线性激活函数之后，且据此修改ConvNext获得了新的稳定层类型。 |
| [^41] | [QUILT: Quantum Observable Encoded Static Biases for Pruned MoE Recovery](https://arxiv.org/abs/2612.24643) | QUILT框架利用参数化量子电路学习的静态偏置替换被剪枝的MoE专家，并通过可观测量编码和专家间的共享投影实现恢复参数共享，在GLM-4.7-Flash上仅保留一半专家仍达到58.36%-62.87%的六任务平均准确率。 |
| [^42] | [LLMs can discover symbolic features by looking at the weights of trained neural networks](https://arxiv.org/abs/2612.24624) | 本研究证明大语言模型能够直接分析训练好的神经网络的权重，以人类可理解的符号形式成功恢复出决策边界、对称性不变量和守恒量等科学概念。 |
| [^43] | [Diffeomorphic Neural Maps with Rational Quadratic Spline Couplings](https://arxiv.org/abs/2612.24616) | 该论文提出由交替单调有理二次样条耦合层构成的微分同胚神经映射，证明其能在 C¹ 范数下任意逼近单位正方形上所有保向保边的 C² 微分同胚，同时保证解析可逆性与一致的深度上界。 |
| [^44] | [Spanning Capacity and the Quasipolynomial Cost of Proper Online Policy Learning](https://arxiv.org/abs/2612.24588) | 该论文证明了在张成容量不超过视野 H 的有限策略类上，正规在线策略学习的极小极大回合复杂度为 H^(Θ(log H/log log H)) 这一准多项式量级，并给出了可跨策略复用轨迹段的匹配学习算法。 |
| [^45] | [A Machine Learning Approach to Meteorite Spectral Classification](https://arxiv.org/abs/2612.24580) | 本研究整理了来自RELAB数据库、涵盖16个陨石群组的1,310条光谱数据集，通过对比经典判别模型与现代机器学习方法，探索在已有8群组分类基础上实现对光谱相似陨石群组更精细的矿物学分类。 |
| [^46] | [IwaPE: Symplectic Positional Encoding via the Iwasawa Decomposition](https://arxiv.org/abs/2612.24572) | 该论文提出基于辛群Sp(2,R)岩泽分解的位置编码方法IwaPE，用旋转编码相对位置、用剪切产生内容依赖的距离衰减惩罚，从而在单一变换中统一了RoPE与ALiBi/FoX两类位置编码机制，并进一步提出可根据上下文调整token间有效距离的IwaPE-Ctx变体。 |
| [^47] | [When Is Rank One Worst for Randomized Gradient Clipping?](https://arxiv.org/abs/2612.24559) | 该论文证明了在明确的噪声机制下，秩一梯度谱是随机化梯度裁剪中隐私测试的最差情形，并通过倾斜Gamma定律下的曲率界定建立了完整支配序，同时借助残差谱界将高斯Hutch++的校准噪声乘子显著降低。 |
| [^48] | [FF-AdaIR: Fidelity-First Training for Real-World All-in-One Image Restoration](https://arxiv.org/abs/2612.24556) | FF-AdaIR 提出了一种保真度优先的训练方案，通过度量匹配的目标函数、五类退化的严格均衡采样、渐进分辨率课程学习和二面体自集成，在不扩大 28M 参数盲修复模型规模的前提下，最大化真实世界一体化图像修复的 PSNR/SSIM/LPIPS 综合评分。 |
| [^49] | [Comparing Neural Network Representations with Bayesian Prior Predictive Distributions](https://arxiv.org/abs/2612.24517) | 该论文提出了一种基于线性读出的贝叶斯先验预测分布的神经网络表示比较方法 BayesCompare，并通过在 ImageNet-1k 上训练的 6 种架构的大量实验证明其在层检索等任务中优于 RSA、CKA 等现有相似性度量方法。 |
| [^50] | [Modular Counting in Fast-Weight Memories with Frozen Gradients](https://arxiv.org/abs/2612.24498) | 该论文证明在冻结梯度的快速权重记忆中进行模 $m$ 计数时，最小最坏情况跟踪误差可达最小原型间距的 $\frac{1}{2}\sin(\pi/m)$ 倍（由原型构成正多边形的二维记忆实现），并给出精确计数至少需要 $C+m$ 个可达状态的状态数下界。 |
| [^51] | [HelixLoop: Scaling Looped Transformers with Loop Transition Blocks](https://arxiv.org/abs/2612.24497) | HelixLoop通过在循环Transformer每次循环出口处插入轻量级循环过渡块，构建读写双流机制，在扩展有效深度的同时避免损害精确联想记忆能力。 |
| [^52] | [Hypergraph Few-Shot Learning with Vertex-Hyperedge Incidence Diagnosis and Risk-Conditioned Propagation](https://arxiv.org/abs/2612.24493) | 该论文针对超图小样本学习中两阶段消息传递无法显式建模顶点-超边关联层面传播风险的问题，提出通过关联诊断刻画各关联的异质性局部效应，并采用风险条件化传播机制，在不误删有价值高阶依赖的前提下提升有限标注下的预测可靠性。 |
| [^53] | [Policy-Conditioned Future-Failure Monitoring for Learned Driving Policies in Vulnerable Road User Interactions](https://arxiv.org/abs/2612.24487) | 本文提出一种策略条件化的短时域失效监控方法，利用当前步上下文预测学习型驾驶策略在VRU交互中的未来失效与碰撞，相比距离/TTC基线在精确率-召回率曲线下面积和召回率上均取得显著提升。 |
| [^54] | [Complete Causal Structure Identification with Background Knowledge is NP-hard in the Presence of Latent Variables](https://arxiv.org/abs/2612.24476) | 本文证明在存在潜变量时，即使只有一条背景知识箭头，PAG与背景知识确定的所有不变标记的完备识别也是NP难的，因此不存在可靠且完备的多项式时间定向规则，同时提出了两个多项式时间定向规则以提供部分识别保证。 |
| [^55] | [Small Enough for One Core: Multilingual Streaming TTS with 4.6M Parameters](https://arxiv.org/abs/2612.24460) | 该论文提出一个仅460万参数的多语言流式语音合成模型，可在单个CPU核心上实时合成八种语言语音，并支持无需双语录音的跨语言声音克隆。 |
| [^56] | [Coupled Weight Decay Inflates Forgetting in Continual Learning](https://arxiv.org/abs/2612.24452) | 该论文揭示了PyTorch中Adam的耦合权重衰减（在归一化前应用衰减）相比AdamW会显著加剧持续学习中的遗忘，其机制是零梯度参数以由学习率而非衰减系数决定的速度被驱动为零。 |
| [^57] | [EgoAhead: Egocentric Human Motion Understanding with Joint Video-Motion Prediction](https://arxiv.org/abs/2612.24441) | EgoAhead是一个统一的多模态模型，首次联合训练动作叙述与未来视频和姿态预测任务，无需依赖预计算的3D场景特征即可从第一人称观察中理解和预测人体运动，同时保持推理效率。 |
| [^58] | [Multivariate Functional Approximation Neural Networks](https://arxiv.org/abs/2612.24439) | 本文提出多元函数逼近神经网络（MFANN），将基于 B 样条的多元函数逼近与神经网络的随机小批量优化相结合，在保持模型稀疏性和有限支撑的同时，能够有效拟合复杂解析函数和真实科学数据。 |
| [^59] | [CoFa-Plan: Compact Factorized World Models for Generative Visual Planning](https://arxiv.org/abs/2612.24422) | CoFa-Plan提出了一种紧凑的因子化世界模型，通过将物理修正回写到循环状态并基于预测到达状态解码动作块，显著提升了生成式视觉目标条件规划的准确性与成功率。 |
| [^60] | [Spectral and Directional Approximation in Sparse Variational Gaussian Processes](https://arxiv.org/abs/2612.24419) | 该论文为稀疏变分高斯过程的后验近似误差给出了紧致刻画：最优反向KL散度由子空间遗漏的谱质量 $L$ 与后验均值的方向距离 $d^2$ 共同决定（严格介于 $L+d^2$ 与 $2L+d^2$ 之间），并证明若允许在观测数据后选取任意线性泛函作为诱导变量，只需在协方差预算之外额外一维标量即可充分近似后验均值。 |
| [^61] | [Orthogonal Looped Transformer](https://arxiv.org/abs/2612.24410) | OLT通过约束注意力与MLP更新的方向与隐藏状态正交，使循环Transformer在相同训练预算下显著降低困惑度，仅需4次循环即可达到8次循环基线的性能，同时解码吞吐量提升65%以上。 |
| [^62] | [PhysFD: Synthesizing Signals from Physics for Fault Diagnosis Foundation Models](https://arxiv.org/abs/2612.24409) | 提出物理驱动的故障诊断基础模型PhysFD，通过融合故障机理与物理状态空间采样来合成信号，突破了数据不平衡、工况覆盖不全及故障数据采集破坏性带来的三大瓶颈。 |
| [^63] | [Critical Batch Size and the Single-Sample Rule for Zeroth-Order SGD under Interpolation](https://arxiv.org/abs/2612.24408) | 该论文证明了插值条件下迷你批零阶SGD的收敛速率与一阶方法相当（仅相差维度因子d），并确定了一个临界批大小，低于该值时采用单样本规则即可最小化函数评估成本。 |
| [^64] | [Two Roads, One Ruler: A Fisher-Information Perspective on Statistical and Learning-Based Approaches to Image Recognition](https://arxiv.org/abs/2612.24395) | 本文以费舍尔信息作为统一标尺，论证经典统计信号处理与深度学习图像识别并非对立，而是选择概率模型的同一理论的两种路径——经典路线假设高斯模型从而导出模板检测器与Cramér–Rao界，学习路线通过交叉熵训练恢复后验并重塑决策空间。 |
| [^65] | [What Are We Measuring? Trivial Baselines and the Observability Ceiling in Video-Based Mind Wandering Detection](https://arxiv.org/abs/2612.24386) | 该论文指出视频走神检测领域主流的少数类F1指标存在一个可被“全部判为走神”的平凡分类器轻易达到的底线（F1=2p/(1+p)），而已发表结果仅略微超越此底线，作者进而构建结合面部几何特征与结构化行为评分的广泛流水线，以检验这一现象究竟是建模不足还是数据本身的“可观测性上限”所致。 |
| [^66] | [SALTQ: Saliency-Allocated Low-Bit Trainability for Quantized LLM Fine-Tuning](https://arxiv.org/abs/2612.24385) | SALTQ通过二阶显著性分析，让量化损失与任务敏感度都最高的少数高激活能量列在部署位宽下完全可训练，其余量化组仅训练几乎零成本的零点，从而使4比特以下的微调能直接产出无需适配器或FP16列的统一低比特权重检查点。 |
| [^67] | [Steppy: Multi-scale, multi-species wildlife movement forecasting](https://arxiv.org/abs/2612.24379) | 提出名为Steppy的新野生动物运动预测模型，能够在预测时动态地为任意物种和任意时间尺度生成运动预测，突破了现有方法仅适用于单一物种和固定预测时限的局限。 |
| [^68] | [Differentially Private Learning with Correlated-Noise Mechanisms and Dynamic Clipping](https://arxiv.org/abs/2612.24363) | 本文提出动态剪裁矩阵分解（DCMF）框架，通过将单位敏感度归一化后的公开剪裁调度视为对优化工作负载的对角变换，首次将矩阵分解的相关噪声机制与动态梯度剪裁统一起来，使差分隐私训练同时获得噪声跨步抵消与自适应剪裁的双重收益。 |
| [^69] | [From Wasserstein Distances to Wasserstein Barycenters: Prediction-Space Ensembling in Set-Valued Knowledge Distillation](https://arxiv.org/abs/2612.24351) | 提出"先蒸馏，后平均”方法，通过汇集不同随机种子训练的学生模型预测（其均值等价于Wasserstein重心），在扰动基准上比单个学生模型将相关性提升0.0179，且在全部70个评估扰动上均有增益。 |
| [^70] | [The Fidelity-Resolution Principle: When Fine-Grained Credit Helps or Hurts Reinforcement Learning](https://arxiv.org/abs/2612.24328) | 该论文提出保真度-分辨率原理，证明细粒度信用分配的优势取决于价值估计器在相应分辨率上的保真度，且误差的持续性（persistence）与结构性（structure）而非单纯的相关性，决定了更细粒度的信用反馈是促进还是损害强化学习。 |
| [^71] | [From Prediction to Discovery: Learning Climate Teleconnections with Graph-Guided State Space Models](https://arxiv.org/abs/2612.24319) | 该论文提出ClimFlow框架，利用地理邻近与大气水汽输送的物理图引导选择性状态空间模型学习气候时空依赖，并通过方向性反事实干预方法发现模型隐含的方向性气候遥相关关系。 |
| [^72] | [Where to Learn the Flow: Adaptive Collocation for Flow Matching](https://arxiv.org/abs/2612.24314) | 提出样本对条件化的自适应配点方法，让每个源-目标对从集中于自身路径困难区域（以路径方向的局部不一致度等信号衡量）的自有分布中抽取训练时刻，并借助重要性加权在保持流匹配原始目标不变的前提下提升学习效率。 |
| [^73] | [SIEVE: Scalable Interpretability & EValuation Engine](https://arxiv.org/abs/2612.24307) | SIEVE是一个支持大规模LLM安全与可解释性研究的开源基础设施，涵盖对话数据采集、内部激活提取、可解释性模型训练与模型可观测性，可将原本需数周的模型审计和内部探针训练大幅加速。 |
| [^74] | [Frozen FjORD: Faster Federated Learning via Staged Frozen Ordered Dropout](https://arxiv.org/abs/2612.24288) | 该论文提出冻结有序丢弃及其联邦化方法Frozen FjORD和分阶段Frozen FjORD，通过只更新新增参数环并冻结已完成的环、允许每个环使用独立学习率，避免了不同子网络间的梯度冲突，从而加速联邦学习的收敛。 |
| [^75] | [Dream Exploitation in World-Model Controllers: A Controlled Study of Recurrent and Continuous-Time Memories on CarRacing](https://arxiv.org/abs/2612.24269) | 该论文首次在CarRacing任务上建立了纯梦境（世界模型内）控制器训练的可复现基线，并系统量化了“梦境利用”现象——仅靠梦境训练的控制器会把模型误差（如将瓦片拾取高估1.3至2.3倍）当作真实优势加以利用，从而在真实环境中表现受限。 |
| [^76] | [Bienenelfe-Mini: A Small Open-Weight Mixture-of-Experts Model](https://arxiv.org/abs/2612.24263) | Bienenelfe-Mini是一个总参数119亿、每token激活6.5亿参数的开放权重英德双语混合专家模型，其综合得分在相似规模的MoE和稠密模型中最高，并以Apache 2.0许可证完整开源了各训练阶段的检查点。 |
| [^77] | [Bayesian Inference on Taste Expression](https://arxiv.org/abs/2612.24262) | 该论文提出了一个基于高斯过程的贝叶斯模型，从强制选择数据中学习个体的随机选择函数，其性能优于包括神经网络方法在内的现有模型。 |
| [^78] | [Highly Efficient Cache-Compliant Sequence Labelling Using Parallel Decision Probes](https://arxiv.org/abs/2612.24258) | 该论文提出直接在KV缓存上使用并行独立探针进行序列标注的方法，标注速度最高提升63倍、训练速度最高提升2.8倍，同时准确率媲美甚至超越微调LLM基线。 |
| [^79] | [Internalizing Sensorimotor Foresight Without Goal Images: Brain-Inspired Goal-Free Predictive JEPA Approaches Calibrated Visual Subgoal Ceilings](https://arxiv.org/abs/2612.24257) | 该论文提出一种受脑启发的无目标预测式JEPA方法，通过将感觉运动预见内化到模型内部并结合零参数阶段提示结构化，摆脱了对部署时目标图像检索与生成的依赖，将多阶段VLA操作成功率从18.75%提升至34.12%，逼近使用显式视觉子目标的校准性能上限。 |
| [^80] | [The Complexity of ReLU Network Surjectivity](https://arxiv.org/abs/2612.24241) | 本文证明了判定具有单隐层、输入输出维度相等且可变的ReLU网络满射性是 $\Pi_2^{\mathsf P}$-完全的，从而证实了多输出情形下满射性判定复杂度的猜想。 |
| [^81] | [Optimal Rates for Distribution Learning with Flow Matching on Compact Domains](https://arxiv.org/abs/2612.24225) | 该论文针对紧集上具有非零下界且直到边界均 Hölder 光滑的目标密度，为基于深度 ReLU 网络的流匹配估计（包括估计速度场的精确流及其 Runge-Kutta 离散化）建立了最优 Wasserstein-2 收敛速率。 |
| [^82] | [A Faster Algorithm and a Lower Bound for Multiplying a Real Matrix by Its Transpose](https://arxiv.org/abs/2612.24224) | 提出 Gram-18 分块方案，将实矩阵自乘转置的 Strassen 型递归成本比率改进至 18/35≈0.514，并证明了 4×4 分块方案至少需要 17 个一般乘积、b×b 分块方案至少需要 b(b-1) 个一般乘积的下界。 |
| [^83] | [AUB-Wiki: Benchmarking Uncertainty Decomposition in Language Models under Controlled Ambiguity](https://arxiv.org/abs/2612.24203) | 提出了AUB-Wiki基准，从Wikidata确定性生成指代歧义问题并配以完整且经验证的澄清选项，使语言模型的偶然不确定性与认知不确定性得以分离评估。 |
| [^84] | [Velocity-Profile Rescheduling of Pretrained Flow-Matching Image Generators at Small Step Budgets](https://arxiv.org/abs/2612.24199) | 该研究提出将多项式速度剖面与模型原生时间偏移复合来重调度预训练流匹配图像生成器的采样时间网格，无需重新训练即可在小步数预算下显著提升生成质量。 |
| [^85] | [A Scalable Autoregressive Foundation Model for Versatile Cardiovascular Signal Generation](https://arxiv.org/abs/2612.24164) | 提出了首个心血管信号生成的自回归基础模型 OmniCardio，通过在 8,424 小时数据上对压缩波形 token 进行下一 token 预测预训练，统一实现了 PPG、ECG、ABP 信号间的去噪、插补与跨模态转换。 |
| [^86] | [From Offline Trajectories to Online Adaptation: A Multimodal JEPA Pretraining Study on Pokemon Red](https://arxiv.org/abs/2612.24160) | 该论文提出在宝可梦红版环境中，将融合像素与游戏内存的多模态JEPA编码器在离线轨迹上自监督预训练后冻结用作特征提取器，使下游PPO在未见起始状态上的累积奖励比通用视觉预训练等方法高2–8倍，并以约5倍更低的种子方差达到与端到端DreamerV3相当的性能。 |
| [^87] | [The Compression Tax: An Audit of How Post-Training Quantization Redistributes Safety and Fairness Failures in Open Language Models](https://arxiv.org/abs/2612.24159) | 该论文通过提示级配对、预注册的系统性审计发现，训练后量化（尤其是4位NF4）造成的安全与公平性退化并非均匀分布，而是不成比例地集中在特定拒绝行为和弱势群体（如AAVE方言使用者）上，因此发布时的全精度安全评估无法代表用户实际运行的量化模型。 |
| [^88] | [On Data-Regularized Entropic Optimal Transport and Exponentially-Tilted Joint Diffusion Models](https://arxiv.org/abs/2612.24153) | 本文证明指数倾斜联合扩散模型等价于求解以数据耦合为参考的“数据正则化”熵最优传输问题，只需用标准分数匹配训练单个模型，即可在分子去毒化等化学与生物学任务上达到接近最先进的性能。 |
| [^89] | [Eventual Samplewise Monotonicity of Optimal Ridge Regression](https://arxiv.org/abs/2612.24121) | 本文证明了在固定线性模型中，最优调参岭回归最终具有逐样本单调性，给出了样本量从 n 增加到 n+1 时风险的显式下降量 σ²d/n² + o(n⁻²)，并提供了一个保证严格下降的显式阈值 N。 |
| [^90] | [Smoothed Online Learning with Strongly Convex Losses](https://arxiv.org/abs/2612.24094) | 本文揭示了此前强凸损失 Ω(√T) 自适应下界论证中的命中成本抵消缺陷，建立了强凸平滑在线学习的新下界，并提出将移动惩罚指数加权适配于强凸性的元-专家算法，实现了含切换成本的 O(log T) 强自适应遗憾。 |
| [^91] | [From Label Smoothing to Label Relaxation](https://arxiv.org/abs/2612.24085) | 论文提出“标签松弛”这一广义正则化技术，以由上概率分布表示的一组概率作为训练目标，实现对标签的真正松弛而非扭曲，从理论上改进了标签平滑方法。 |
| [^92] | [Koopman Estimation of Liang-Kleeman Information Flow for Nonlinear Stochastic Systems](https://arxiv.org/abs/2612.24083) | 本文提出了一种基于Koopman算子的非线性信息流估计器（KNIF），通过源冻结Koopman生成元恒等式和张量积字典投影，首次实现了非线性随机系统中子空间信息流的统一数据驱动估计。 |
| [^93] | [How Feedback Granularity Shapes Sample Thresholds for Average Precision](https://arxiv.org/abs/2612.24073) | 该论文刻画了反馈粒度（每条记录揭示的正样本子集大小分布 R）如何决定达到相同平均精度提升所需的样本量：当采样率 c 不超过阈值 1/𝔼[R(R−1)] 时，期望 AP 相对极小极大极限 b=2/(p+1) 的超出量以 1/log n 的速度衰减，而超过阈值后衰减速度骤降为 log log log n/log log n，并给出了在后者情形下保证超出量 Ω((log n)^(−1/3)) 的确定性多项式时间排序构造算法。 |
| [^94] | [MIND-EEG: Scaling EEG Foundation Models with 800k Hours of Heterogeneous Data](https://arxiv.org/abs/2612.24072) | MIND-EEG是一种基于80万小时异构脑电图数据预训练的拓扑感知脑电图基础模型，实现了数据与参数规模的双重有效扩展，并在20个下游数据集的跨被试与被试内评估中均取得最佳性能。 |
| [^95] | [Extracting Task-Specific Submodels from Large Language Models at the Neuron Level](https://arxiv.org/abs/2612.24055) | 该论文提出一种神经元级的大语言模型任务特定子模型提取方法，通过任务边际目标与Fisher对角显著性对MLP神经元打分并逐步剪除，相比粗粒度的注意力头/MLP模块删除方法，能在节省约35%计算量的同时更好地保持任务准确率。 |
| [^96] | [A Shared Vocabulary for Latent Thoughts: Training-Free Cross-Model Transfer of Intermediate Representations via Jacobian-Lens Directions](https://arxiv.org/abs/2612.24054) | 该论文提出一种无需训练的跨模型中间表示迁移方法，利用Jacobian-lens方向将源模型激活投影到固定的国家名称词典并注入另一模型的对应位置，使接收模型以23-48%的比例采用源模型传递的隐式实体来回答问题，显著优于随机基底和logit-lens方法。 |
| [^97] | [Predicting Reward Hacking in RLVR Requires Accounting for Gradient Geometry](https://arxiv.org/abs/2612.24033) | 该论文证明在验证器错误具有系统性时，传统的混淆矩阵统计量（如约登指数）不足以预测RLVR中的奖励作弊，并提出利用策略的梯度几何信息来改进对验证器错误影响的预测。 |
| [^98] | [Learning After Commitment: Minimax Rates for Irreversible Shortlists Across Related Bandits](https://arxiv.org/abs/2612.24009) | 该论文刻画了在相关多臂老虎机任务中交错安排不可逆短名单的极小极大平均简单后悔，证明在精确列和下交错承诺可将后悔改善约 $\log(1/q)$ 阶（固定正容忍度时降为 $\log\log(1/q)$ 阶），并提出一种在承诺后仅用保留动作即可达到该速率的多尺度采样规则。 |
| [^99] | [CAPE-MoE: Context-Adaptive Pooling of Experts for On-Device Language Models](https://arxiv.org/abs/2612.24005) | CAPE-MoE通过为每个分段构建上下文自适应的共享专家池并让每个令牌独立选择专家子集，在端侧设备的严格内存约束下兼顾了大模型容量与令牌级路由质量，避免了固定子网络的性能损失和动态专家加载的权重传输开销。 |
| [^100] | [Bootstrap Localized Conformal Prediction: Decoupling Response Noise from Sample-Induced Uncertainty](https://arxiv.org/abs/2612.23997) | 该论文提出自助法局部化保形预测（BLCP），并通过理论和实验证明准确估计训练离散度并非关键瓶颈——用重复训练标准差替换MAD几乎不改变尾部覆盖率，而放宽宽度限制或改变区间选择目标才能带来实质性改进。 |
| [^101] | [Online Inverse Linear Optimization: Optimal-Order Regret with Horizon-Independent Work](https://arxiv.org/abs/2612.23967) | 本文提出了一个确定性的在线逆线性优化学习算法，在实现与时间范围无关的最优阶 √d 后悔值的同时，将每轮平均计算开销从随轮数增长降至仅 O(d²log(2d))，突破了以往算法每轮工作量随轮数增长的限制。 |
| [^102] | [Where Does More Computation Help? Investigating Spatial Heterogeneity in Geospatial Forecasting with Looped Transformers](https://arxiv.org/abs/2612.23966) | 该论文提出Mid-Loop和Tail-Loop两种循环Transformer架构用于地理空间预测，发现计算收益随深度迅速饱和（32个配置中25个在深度二即达近优精度），并探究了不同地理位置是否需要不同的计算量。 |
| [^103] | [Weighted confidence set via randomized allocation and honest weighting](https://arxiv.org/abs/2612.23955) | 提出RAhW框架，利用诚实的数据驱动权重与辅助随机化，在候选集统计相关的情况下仍能保证至少名义水平的覆盖率，并将聚合置信集的期望规模控制在最小候选集加上一个对数惩罚之内。 |
| [^104] | [HistGroup: Decomposing Ranking Gains in Temporal Knowledge Graph Forecasting](https://arxiv.org/abs/2612.23951) | 本文提出HistGroup框架，通过对历史持平的候选进行条件分数重分配并计算期望倒数排名，从排序增益中分解出历史基线无法衡量的组内区分能力。 |
| [^105] | [EGRGC: Evidence-Gated Reference Group Consistency for Long-Tailed Deep Metric Learning](https://arxiv.org/abs/2612.23949) | 本文提出EGRGC，一种插件式正则化方法，通过概率参考组估计目标特定的参考组成，并利用证据门控一致性将参考构建与校正强度解耦，从而提升长尾场景下深度度量学习的性能。 |
| [^106] | [From LLM Simulations to Targeting Decisions:Cross-Group Calibration](https://arxiv.org/abs/2612.23922) | 该论文提出跨组校准（CGC）方法，通过汇集观测结果与LLM预测之间的差异来修正各客户群体的处理效应估计，从而在每组实验数据稀缺的情况下显著提升定向营销决策的总收益，理论上证明了其优于传统组内校准，并在Expedia搜索数据的实证评估中捕获了约11%的最优收益。 |
| [^107] | [SpeCo: Unifying Draft Model Training for Speculative Decoding](https://arxiv.org/abs/2612.23918) | 提出统一框架SpeCo，支持草稿模型的独立预训练与RL在线协同训练，通过异步特征解耦、复用rollout响应以及利用空闲时间窗口等机制，解决了目标模型更新导致草稿模型失效的问题，显著降低了推测解码的训练开销。 |
| [^108] | [IG-FM: Imputation-Guided Flow Matching for Multivariate Time-Series Generation](https://arxiv.org/abs/2612.23917) | 该论文提出IG-FM框架，将插补作为辅助任务引入流匹配，通过共享流速度预测器结合掩码条件速度损失、瓶颈去相关与互相关图正则化，生成同时保留边际分布、时间动态、跨通道依赖和潜在因子结构的高保真多变量时间序列。 |
| [^109] | [Initializing Kolmogorov-Arnold Networks by Weight-Space Programming](https://arxiv.org/abs/2612.23884) | 该论文提出权重空间编程（WSP）初始化方法，让大语言模型根据目标函数的少量样本在单次回复中直接写出KAN的全部初始权重（无需工具或梯度），从而显著提升KAN后续训练的可靠性。 |
| [^110] | [Control First, Robustness Next: Decoupled Representation Learning for Visual RL Generalization](https://arxiv.org/abs/2612.23883) | 提出STAR方法，将视觉强化学习泛化中的控制表示学习与鲁棒性表示学习解耦——先分离学习再进行对齐——从而避免两者之间的有害干扰，同时提升原始环境的控制性能和视觉分布偏移下的泛化能力。 |
| [^111] | [Tacit: Learning to Learn from a Poor Gradient for Forward-Only Document Internalization](https://arxiv.org/abs/2612.23880) | 本文提出 Tacit，一个元训练的编译器，通过多次仅前向传播与闭式残差伪梯度，将任意长度的文档内化到固定秩适配器中，在无需反向传播和庞大激活内存的情况下保留迭代误差反馈，从而实现低部署成本的文档内化。 |
| [^112] | [Same Answer, Different Lesson: Defending On-Policy Distillation via Signal Decoupling](https://arxiv.org/abs/2612.23878) | 该论文提出将教师模型的预测决策与暴露给学生的监督信号解耦，并通过选择性非对称监督重塑（SASR）在师生分歧较大的位置进行干预，从而在保持教师模型输出质量的同时有效防御在线策略蒸馏攻击。 |
| [^113] | [Graph-Looped Transformer](https://arxiv.org/abs/2612.23876) | 提出 Graph-Looped Transformer（GLT），将解码器块组织成带可学习残差连接的完全图并在多个循环中复用，在固定 token 预算和匹配参数量下于各规模均降低验证损失约 0.14–0.16 nats，180M 模型的损失即可低于 1.11B 的顺序堆叠基线。 |
| [^114] | [NERVE: Noise-Variability-Robust EEG Foundation Model with Soft Electrode-Cortical Interactions](https://arxiv.org/abs/2612.23873) | 该论文提出NERVE，一种通过噪声鲁棒神经分词器（基于噪声增强输入的时频重建训练）和软电极-皮层交互机制，解决低信噪比、样本高变异性和电极空间依赖等信号采集难题的EEG基础模型，从而提升真实场景下的泛化性能。 |
| [^115] | [Factorized Fast Memories for Linearizing Vision Transformers](https://arxiv.org/abs/2612.23861) | 提出因子化快速记忆（FFM），将快速学习器分解为头内共享的图像自适应特征图和多个存储库特定的关联状态，在将视觉Transformer线性化为测试时训练层时同时兼顾特征适配与基于内容的寻址多样性。 |
| [^116] | [Multi-Step Data Forging and Sequential Auditing for Machine Unlearning](https://arxiv.org/abs/2612.23851) | 本文研究机器遗忘中的 $k$ 步数据伪造攻击——替换样本先偏离原始参数轨迹制造“已遗忘”假象再返回原轨迹——并借助二阶变分矩阵 $\mathbf{M}_k$ 界定可伪造数据序列集合的体积，从而为遗忘真实性的顺序审计提供理论基础。 |
| [^117] | [Physics-informed diffusion model for reconstructing spatio-temporal cardiovascular flow](https://arxiv.org/abs/2612.23830) | 提出了 CardioFlowGen，一种结合通用模板表示、条件神经场与潜空间扩散的物理信息生成框架，能够从不完整观测中概率性地重建运动心血管系统中的时空血流场。 |
| [^118] | [Vector length shifts MTEB classification rankings under a fixed-penalty probe](https://arxiv.org/abs/2612.23818) | 该论文发现MTEB分类任务的排名对向量长度敏感：将返回未归一化向量的模型以单位长度重新评分后，37个模型中有30个排名下降（最多下降58位），且共有715个模型对交换了顺序，表明向量长度会显著改变固定惩罚探针下的MTEB分类排名。 |
| [^119] | [AdaELF: Adaptive Sampling for Efficient Embedded Language Flows via Convergence-Aware Early Stopping and $\hat{x}_0$-Decoding](https://arxiv.org/abs/2612.23806) | AdaELF提出了一种无需训练的自适应采样方法，利用干净嵌入估计在采样轨迹早期即收敛的特性，通过收敛感知的提前停止与x̂₀解码，大幅减少嵌入式语言流的去噪步骤开销，同时保持甚至提升生成质量。 |
| [^120] | [Semiparametric Regression with Synthetic Data: When Does Distributional Accuracy Suffice?](https://arxiv.org/abs/2612.23804) | 本文揭示了在半参数回归中，合成数据的分布即使在与真实分布常用度量下任意接近时，下游估计仍可能不一致，并给出了避免该失败所需的额外结构条件以及分布误差与下游估计误差之间的精确速率关系。 |
| [^121] | [Instance-Wise Acceleration of the Heavy-Ball Method via Negative Gradient Norm Regularization](https://arxiv.org/abs/2612.23803) | 提出NGNR-HB方法，通过负梯度范数正则化技术克服了Heavy-Ball方法在病态问题上受Hessian条件数制约的收敛速率局限，实现了实例级的最优收敛加速。 |
| [^122] | [Understanding and Enhancing the Phase-Dependent Acceleration of SAM](https://arxiv.org/abs/2612.23798) | 该论文首次从理论上证明，SAM在优化中期的加速源于其纯粹的优化加速效应，而非平坦极小值选择带来的泛化优势。 |
| [^123] | [A negative answer to Linial and Nisan's adaptive approximate inclusion-exclusion question and a sharp threshold for model pool selection](https://arxiv.org/abs/2612.23797) | 本文否定性地回答了 Linial 与 Nisan 关于自适应近似容斥的公开问题，证明了估计并集大小在最坏情况下需要指数级的交集查询次数，并由此揭示了模型池选择中一个尖锐的误差阈值。 |
| [^124] | [Uncertainty-Aware Reward Modeling for Partial Label Disambiguation](https://arxiv.org/abs/2612.23790) | 该论文提出UA-PLL方法，将部分标签学习中的标签选择建模为不确定性下的单步决策问题，利用基于狄利克雷分布的策略网络与Actor-Critic架构进行证据深度学习式的不确定性量化，自适应地为高不确定性实例选择候选标签，从而避免传统消歧方法的误差累积。 |
| [^125] | [Non-Uniform Language Identification in the Limit](https://arxiv.org/abs/2612.23785) | 本文通过 Angluin 极限识别条件的一个变体，刻画了哪些可数语言集合允许非均匀极限识别（即所需正例数量与呈现顺序无关但可依赖于目标），并进一步刻画了更强的均匀识别要求及多种放宽输出的变体能否克服非均匀识别的障碍。 |
| [^126] | [Reinforced Neural Processes: Learning Memory Policies for Efficient Sequential Prediction](https://arxiv.org/abs/2612.23780) | 该论文提出强化神经过程（RNP），通过强化学习让模型基于自身预测信号自动学习上下文记忆的插入与驱逐策略，取代固定启发式方法，从而在有限内存下实现高效的不确定性感知顺序预测。 |
| [^127] | [Online reinforcement learning of a flow-matching prior for generative aerodynamic design of an eVTOL](https://arxiv.org/abs/2612.23778) | 该论文提出将有界优势加权流匹配更新（Bounded-AWR）融入在线强化学习，在预训练流匹配生成先验的基础上对eVTOL机体设计分布进行在线微调，从而在有限黑盒评估预算和重尾奖励条件下实现高效且无需价值函数的生成式气动设计。 |
| [^128] | [Bounding Causal Effects Under Minimal Assumptions: A Tutorial](https://arxiv.org/abs/2612.23766) | 这篇教程在最小假设下为二元、多水平和连续处理推导出因果效应的尖锐界限，展示了不同来源的限制如何联合收窄因果结论，并揭示平均效应可能掩盖实质性危害的问题。 |
| [^129] | [Last-iterate convergence of non-convex online SGD with dependent data](https://arxiv.org/abs/2612.23764) | 该论文针对数据服从φ-混合相关过程的非凸优化问题，建立了在线SGD的末次迭代收敛理论，揭示了采样策略、混合速率与优化动态如何共同决定收敛性，并分析了子采样和小批量采样缓解数据依赖影响的有效性。 |
| [^130] | [Multimodal tactile dataset of 1,854 garments under motion-controlled robotic sliding](https://arxiv.org/abs/2612.23763) | 该论文构建了首个针对1,854件商业服装、在80种可控滑动条件下采集的多模态触觉数据集（包含摩擦声、三轴加速度和法向力），并以98.1%的表面识别准确率验证了数据的可重复性与区分性。 |
| [^131] | [Beyond Local Reconstruction: Transition Reconstruction for Quantizing Diffusion Models](https://arxiv.org/abs/2612.23758) | 该论文提出 TRecQ-DM 框架，突破了传统后训练量化只做局部层/块重建的局限，通过直接对齐全精度与量化模型的反向去噪转移过程进行量化优化，避免局部量化误差在多步推理中被传播和放大。 |
| [^132] | [TraceGym: Failure-Driven Environment Synthesis for Training Terminal Agents](https://arxiv.org/abs/2612.23755) | TraceGym 提出了一个完全自动化的流水线，通过失败诊断将智能体在终端环境中的错误提炼为可复用的失败契约，并据此合成可执行的训练环境，让智能体重返犯错的情境学习正确决策。 |
| [^133] | [Fractional Score Probability Flows for L\'{e}vy Bridge Generative Models](https://arxiv.org/abs/2612.23747) | 本文提出“有序桥分数阶得分”这一新概念来构建由Lévy过程驱动的桥生成模型，并推导出具有相同时间边缘分布的确定性ODE采样器，同时证明了去噪得分匹配训练框架依然适用。 |
| [^134] | [Payoff-Lifted Physics-Informed Deep Operator Networks for Option Pricing under Jump-Diffusion and Stochastic-Volatility Models](https://arxiv.org/abs/2612.23744) | 提出一种收益提升式物理信息DeepONet框架，将解析收益结构嵌入参数条件化解算子，仅学习控制方程决定的剩余修正且无需标注解数据，在Merton、Kou等非光滑跳跃扩散与随机波动率期权定价基准上实现了10⁻⁹量级的超高精度。 |
| [^135] | [Controlling False Discoveries via Auditing Scientific Agents](https://arxiv.org/abs/2612.23740) | 该论文提出“审计式发现”协议，将科学智能体的探索与报告分离，通过在保留数据上审计候选声明并控制错误发现率，将五个智能体系统的假发现率降至最多1.3%，同时比智能体自行报告或常规校正方法报告出更多真实的科学发现。 |
| [^136] | [DeCaF: Decoder-Calibrated Flow Matching Preserves Stimulus Information in Synthetic Visual EEG](https://arxiv.org/abs/2612.23737) | 提出DeCaF，一种由冻结EEG解码器在训练中校准的图像条件流匹配模型，能够保留合成视觉脑电中的刺激信息，并在THINGS-EEG2上实现最佳的图像检索性能。 |
| [^137] | [Saturn: the frontier time-series foundation model for physical systems](https://arxiv.org/abs/2612.23735) | 该论文推出了面向物理系统的CAFE基准，首次在46个公开数据集上统一评估时间序列基础模型的冻结表示对运行工况识别、漂移检测与事件预测三类问题的编码能力，并发布了前沿物理系统时间序列基础模型Saturn。 |
| [^138] | [Free-Energy-Inspired Tokenization of Antibody-Antigen Complexes](https://arxiv.org/abs/2612.23719) | 该论文提出了一种受自由能分解启发的抗体-抗原复合物结构分词方法，通过基于逆折叠分布的序列相容性和结构相容性两个互补的一致性目标，在分词重建过程中有效保留结合位点相关的相容性信号。 |
| [^139] | [FormalEcon: A Multi-Agent System for Formal Verification and Problem Solving in Economic Theory](https://arxiv.org/abs/2612.23709) | FormalEcon 是一个基于 Lean 证明助手的多智能体 AI 系统，通过严格角色分工的专业化智能体协作，实现已发表经济理论的形式化验证以及无标准答案的开放性理论问题求解。 |
| [^140] | [Playing the Long Game: Adversarial Self-Play for Multi-Turn Safety](https://arxiv.org/abs/2612.23707) | PARRY 是首个将在线自我对弈应用于多轮安全对齐的框架，通过多智能体强化学习让源自同一语言模型的攻击者与防御者在多轮博弈中共同训练，从而持续针对当前模型生成多轮攻击并同步增强其安全防御能力。 |
| [^141] | [Feeding Draft Models Richer Target Features: Sparse Feature Fusion and Slot Mixing for Speculative Decoding](https://arxiv.org/abs/2612.23699) | 提出即插即用架构DFusion，通过稀疏特征融合（SSM）与槽位混合（SlotMix）为推测解码中的草稿模型一次性注入更丰富的目标特征，从而在保持目标模型输出分布的前提下加速大语言模型推理。 |
| [^142] | [SECI: Benchmarking Social Event Fidelity in Brain-Conditioned Video Understanding and Reconstruction](https://arxiv.org/abs/2612.23690) | 提出了SECI基准，利用机器生成的社会、情感与认知互动事件图来评估脑条件视频重建是否保留了社会事件保真度，并开发NeuroSECI工具对基于EEG、fMRI或其组合的五种解码器进行了系统评测。 |
| [^143] | [Unsupervised LSTM-Autoencoder for Credit Card Fraud Screening under a Fixed Review Budget](https://arxiv.org/abs/2612.23676) | 仅用正常交易训练的无监督LSTM自编码器，在只需人工审查约1%交易的预算下即可捕获近八成欺诈，被标记交易的风险约为随机抽检的80倍。 |
| [^144] | [Computed Torque Controls Any Chain Through Implicit Force-Sensorless Actuation Models](https://arxiv.org/abs/2612.23672) | 提出一种无需力/力矩传感器的自监督学习框架，通过学习隐式执行器模型将计算力矩直接映射为原始硬件指令，使计算力矩控制能够应用于从位置控制到电流控制的多种低成本机器人。 |
| [^145] | [StrWAEs to Invariant Representations](https://arxiv.org/abs/2612.23671) | 本文提出StrWAEs，证明Wasserstein自编码器能够以有原则的方式自然融入条件独立性等结构约束，从而学习对干扰信息不变的潜在表示。 |
| [^146] | [LeakAudit: Auditing ML-for-EDA Benchmarks for Stage Leakage, Duplicate Leakage, and Tool-Noise Floors](https://arxiv.org/abs/2612.23670) | LeakAudit提出了首个面向机器学习EDA基准的系统化审计框架，通过流程阶段本体、无暴露重复聚类和噪声底调整显著性检验来机械化检测三类评估伪影，并揭示CircuitNet-N14数据集在随机五折划分下87.5%的样本存在测试输入的完全重复泄漏。 |
| [^147] | [ConformalEDA: Coverage-Guaranteed ML Predictors and Risk-Controlled Decisions in the Physical Design Flow](https://arxiv.org/abs/2612.23665) | 该论文提出ConformalEDA，针对物理设计数据违反可交换性假设的三大问题——样本完全重复聚类、设计系列稀少、标签实为分布——给出了具有覆盖保证的机器学习预测器和风险受控决策方法，使共形预测能可靠地应用于物理设计流程。 |
| [^148] | [InDIM: Compact Encoders for Indian Languages](https://arxiv.org/abs/2612.23664) | 该论文提出面向 12 种印度语言和英语的 32M 参数紧凑编码器 InDIM-small，通过专为原生、罗马化和代码混合文本设计的分词器与因式分解嵌入来降低大词表成本，并发现且零成本解决了继续训练中增长并破坏 fp16/int8 推理的激活异常值问题。 |
| [^149] | [STAR-EEG: Sparse-to-Dense Topology-Aware Residual Learning for EEG Reconstruction](https://arxiv.org/abs/2612.23663) | 该论文提出STAR-EEG拓扑引导先验-残差框架，通过显式粗估计与图-时序残差精化，在精确保留已观测通道的前提下，仅用8个稀疏电极重构62通道稠密脑电信号，实现0.25的平均归一化均方误差。 |
| [^150] | [CrossDICE: Cross-Domain Offline Reinforcement Learning via Stationary Distribution Correction Estimation](https://arxiv.org/abs/2612.23656) | 提出CrossDICE方法，将跨域离线强化学习表述为贝尔曼流约束下状态-动作访问分布的优化并推导其等价对偶形式，直接从目标域离线RL目标中推导出奖励和数据校正，从而避免混合源域与目标域数据所带来的有偏贝尔曼更新和负迁移问题。 |
| [^151] | [DP-Prefix: Differentially Private Prefix Cache Sharing on LLM Serving Systems](https://arxiv.org/abs/2612.23651) | DP-Prefix 提出了一种基于稀疏直方图机制的差分隐私准入机制，使 LLM 服务系统能够在跨用户共享前缀缓存以减少冗余计算的同时，提供正式的查询级或用户级差分隐私保证，并通过多项缓存管理优化提升系统效用。 |
| [^152] | [DraftForge: Dimensioned Engineering Drawings to CadQuery](https://arxiv.org/abs/2612.23643) | DraftForge是一个包含24,457张多视图工程图纸的合成数据集，涵盖20个机械零件族的18,476个零件，每张完整图纸（含投影视图、尺寸和标注）都配有可执行的CadQuery脚本，为从2D工程图纸重建CAD模型的AI训练提供了稀缺的配对数据。 |
| [^153] | [DuET-MD: Training-Free Rare-Event Steering for Frozen Molecular Dynamics Surrogates](https://arxiv.org/abs/2612.23629) | 提出DuET-MD——一种无需训练的推理时引导框架，通过在解码器步骤与物理时间两个轴上耦合双层粒子过程（结合引导与中间重采样），使冻结的分子动力学代理模型能够高效采样跨越高自由能势垒的稀有构象跃迁。 |
| [^154] | [An Empirical Study of the Nuances in Probe Design for Reward Hacking Monitoring in RL](https://arxiv.org/abs/2612.23605) | 该论文通过144次系统性实验扫描，实证揭示了探针类型、放置位置与训练数据来源等设计选择对线性及结构探针在监控强化学习微调中奖励破解行为的有效性至关重要，其中探针训练数据的来源是决定性因素。 |
| [^155] | [Nonparametric Graphical Models for Distributional Random Objects](https://arxiv.org/abs/2612.23604) | 本文提出分布加性半图模型，将图模型中的节点建模为函数空间上的随机概率分布而非仅仅均值轨迹，借助两层核构造与均值加性精度算子（MAPO）实现了分布层面条件依赖的非参数图建模，尤其适用于静息态fMRI脑网络分析。 |
| [^156] | [Residual Geometry as a Diagnostic for Hidden Failure Modes in Fast Language Model Compression](https://arxiv.org/abs/2612.23595) | 论文提出将transformer层更新分解为可预测漂移与残差的方法，证明残差几何结构是诊断4比特量化压缩中隐藏失效模式的有效工具，且残差图的低频模式可用于恢复量化损失。 |
| [^157] | [A Gated MLP Is a Mixture of Rank-1 Experts](https://arxiv.org/abs/2612.23584) | 论文证明了门控MLP在功能上等价于由秩-1专家构成的MoE层（反之亦然），因此两者的区别本质上是专家表达能力与门控稀疏程度之间的设计权衡问题。 |
| [^158] | [UniMS: Unified Bidirectional Modeling of Molecules and Mass Spectra](https://arxiv.org/abs/2612.23572) | UniMS通过共享峰集合与分子图Transformer结合任务特定低秩适配器，在单一模型中同时实现了质谱的正向模拟与逆向分子识别，且推理时无需任何外部预测器。 |
| [^159] | [NLS: Native Local Search for Asymmetric Routing via Learned Guidance](https://arxiv.org/abs/2612.23542) | 本文提出 NLS，一个直接在 n 节点有向表示上运行的非对称路由原生局部搜索求解器，并配套设计了行列交叉熵等定制学习框架来引导搜索，填补了学习引导局部搜索长期局限于对称问题的空白。 |
| [^160] | [Human-as-a-Sensor: Inferring Individual States from Teammates Alone via Latent Group State Modeling](https://arxiv.org/abs/2612.23516) | 本文提出“人即传感器”这一新任务形式及潜在群体状态模型（LGSM），仅凭队友的多模态行为即可推断目标个体的参与度与涌现领导力等状态，无需对目标本人进行直接观察。 |
| [^161] | [Unfreezing Fast Transforms: Trainable Quantum Circuits for Tensor Completion](https://arxiv.org/abs/2612.23515) | 该论文提出通过“解冻”并训练经典快速变换（DFT/DCT）所对应的量子电路酉门，仅用 O(log²N) 个参数即可学习定制化的酉变换，将其作为稀疏化基底并结合迭代硬阈值方法，实现无需额外正则化的张量补全，并在 fMRI 数据上进行了验证。 |
| [^162] | [QIFSXAI-CGM: Reliability-Aware Quantum-Inspired Feature Selection for Glucose Estimation and Glycemic State Classification from Multimodal Wearable Signals](https://arxiv.org/abs/2612.23494) | 该论文提出可靠性感知的量子启发特征选择框架QIFSXAI-CGM，在特征预算约束下综合优化全局误差、极端血糖范围误差、特征冗余与采集负担，将血糖估计的平均绝对误差降至20.05 mg/dL，并将极端血糖范围的误差从65.36降至51.81 mg/dL。 |
| [^163] | [Refuting the RTD, NCTD, and Stable Sample Compression Conjectures](https://arxiv.org/abs/2612.23478) | 本文构造了一个VC维为 $d$ 的概念类，其递归教学维度和非冲突教学维度均达到 $\Omega(d^2)$，从而反驳了这些教学维度被VC维线性界定的长期猜想，并证明稳定样本压缩必须保留 $\Omega(d^2)$ 个样本。 |
| [^164] | [Arm Elimination is Optimal for Linear Bandits](https://arxiv.org/abs/2612.23457) | 该论文证明经典的“分阶段消除+G-最优探索”算法在任意紧致动作集的随机线性老虎机问题上，通过让后期阶段以更大概率失败，实现了无对数因子的 $O(d\sqrt{T})$ 最优遗憾，匹配极小极大下界。 |
| [^165] | [Estimating counts and their uncertainty with generalized adjusted probabilistic classify and count](https://arxiv.org/abs/2612.23455) | 提出了广义调整概率分类计数（GAPCC）方法，通过将分类器得分空间分箱并估计各箱内的局部流行率，为每个样本提供调整后的逐项概率，克服了传统APCC只能估计单一总体流行率、无法支持风险分层的局限。 |
| [^166] | [Attention: Demystifying the Foundations of Transformers for Statisticians and Data Scientists](https://arxiv.org/abs/2612.23450) | 本文用通俗的数学语言向统计学家和数据科学家讲解Transformer的核心基础，将其分解为输入嵌入、嵌入变换和输出生成三个映射，并系统回顾了注意力机制及各类Transformer架构。 |
| [^167] | [A multi-region AIS dataset with temporally aligned maritime context for vessel trajectory forecasting](https://arxiv.org/abs/2612.23444) | 提出了MARIS-Forecast——一个覆盖丹麦、美国、希腊和挪威四个水域的多区域AIS船舶轨迹预测数据集，通过统一流水线提供标准化的预测就绪数据划分，并为每个样本对齐天气、海况、港口、交通等时间锚定的海洋上下文信息。 |
| [^168] | [Efficiency or Collapse? Reward Shaping for Token-Efficient Mathematical Reasoning in GRPO Under Sparse Verifiable Rewards](https://arxiv.org/abs/2612.23441) | 本文提出在GRPO的奖励塑形中仅对正确答案施加长度惩罚，可在不牺牲准确率的情况下将数学推理的输出token减少约26%，实现token高效推理。 |
| [^169] | [Semi-Privileged Critics for Real-World RL](https://arxiv.org/abs/2612.23433) | 该论文提出半特权评论家方法，利用前沿视觉语言模型为评论家同时提供子任务验证后的二值中间奖励和仅附加于评论家输入的文本形式高级状态属性，从而简化信用分配与价值估计，显著提升真实世界长时序强化学习的性能。 |
| [^170] | [Aligning Human and Machine Skills for Continual Learning](https://arxiv.org/abs/2612.23431) | 提出梯度技能分解（GSD）框架，将人类定义的技能与语言模型参数空间中的方向对齐，从而在持续学习中识别并保留模型所使用的技能。 |
| [^171] | [Agentic AI for Real-World Evidence-Driven Eligibility Optimization in Clinical Trials](https://arxiv.org/abs/2612.23428) | 该研究提出一个智能体AI框架，通过整合试验方案信息、真实世界用药轨迹与治疗效果异质性分析，自动优化阿尔茨海默病临床试验的入组标准，并识别出临床上可解释的预测获益与预测风险患者亚组。 |
| [^172] | [Nonparametric estimation of the bivariate survival function under right censoring](https://arxiv.org/abs/2612.23427) | 该论文提出了一种右删失下二元生存函数的新型非参数估计方法，通过外部估计半直线条件生存函数并结合目标极大似然更新，解决了传统非参数极大似然估计量不相合的问题。 |
| [^173] | [Horizon-Adaptive Residual Learning for Multi-Horizon Phycocyanin Forecasting](https://arxiv.org/abs/2612.23418) | 该论文将多时效藻蓝蛋白预测重构为残差估计问题，并提出HCR-LightGBM与HARP集成模型，有效提升了长期提前量下的蓝藻水华预测能力。 |
| [^174] | [LEXICON: Making Factors Talk with Language-Grounded Anchors in Stock Return Prediction](https://arxiv.org/abs/2612.23417) | LEXICON利用冻结语言模型将自然语言描述的原子金融概念作为锚点，并通过平衡最优传输将锚点组合成因子，使股票收益预测与解释共享同一计算路径，从而将系统性收益精确分解为因子级和锚点级的可解释贡献。 |
| [^175] | [Distributional Safety for Autonomous Driving via Neural Control Barrier Functions](https://arxiv.org/abs/2612.23407) | 该方法通过分布分位数回归训练神经控制障碍函数构建安全过滤器，以最小干预方式为自动驾驶模仿学习策略提供安全保障，在Waymo模拟挑战中实现了安全性与行为真实性的最优平衡。 |
| [^176] | [PhysAgentGym: Physical-Law Verifiers for Training Small Code-Reasoning Agents](https://arxiv.org/abs/2612.23406) | 提出了PhysAgentGym，利用封闭形式的经典力学物理定律本身作为无需标注的自动验证器来评分语言模型生成的物理模拟轨迹，从而以零人工成本训练小型代码推理智能体。 |
| [^177] | [Rollout or Routine? A Frozen V-JEPA Predictor versus Workflow Priors for Surgical Step Anticipation](https://arxiv.org/abs/2612.23371) | 该研究在GraSP数据集上以统一的冻结探针方案和预先固定的配对统计检验，系统评估通用视频世界模型V-JEPA的冻结预测器所生成的未来表征能否提供超越编码器特征与手术流程先验的手术步骤演化信息。 |
| [^178] | [uTECH-Link: Transferable Road-Link Speed Estimation Across Cities Using Spatial Neighborhood and Temporal Information](https://arxiv.org/abs/2612.23367) | 本文提出uTECH-Link可迁移学习框架，融合道路属性、上下游空间邻域特征与基于图的学习方法，实现跨城市的道路小时速度剖面估计，并通过20个美国城市共9460万条“路段—小时”数据的留一城市验证系统评估了其地理可迁移性。 |
| [^179] | [Accelerated thermomechanics of polycrystals with symmetry-aware machine learning](https://arxiv.org/abs/2612.23354) | 提出利用晶体对称性的图神经网络策略，以加速多晶体热力学响应预测，在提高数据效率的同时保证相应对称群下的不变性。 |
| [^180] | [How Far Must Gradients Travel in Fast-Weight Language Models?](https://arxiv.org/abs/2612.23341) | 提出 DUCK 解耦训练机制，让反向梯度在分块边界处截断而前向记忆跨块传递，从而实现快速权重语言模型的单遍流式训练，激活内存保持 O(1) 恒定，且截断带来的性能损失随分块增大迅速降低。 |
| [^181] | [Scalable Runtime Safety Enforcement for Tool-Using LLM Agents via Learned Safety Games](https://arxiv.org/abs/2612.23339) | 该论文提出将工具调用安全执行形式化为双人安全博弈，通过自我博弈与蒙特卡洛树搜索学习可扩展的运行时屏蔽策略，在AgentDojo上把提示注入攻击成功率从24.2%降至0.0%，同时避免了精确模型检测的状态空间爆炸问题。 |
| [^182] | [Fewer Flags, More Silent Failures: Verifier-Guided Repair Shifts Risk onto the Human Reviewer of SLM-Written Clinical Workflows](https://arxiv.org/abs/2612.23323) | 基于平台算子知识图谱的无参考验证器可将本地小型语言模型生成临床工作流的静默失败减少66%，并将被接受工作流的正确率从0.57提升至0.79。 |
| [^183] | [Online Automatic Preconditioning for Physics-Informed Training of Neural Operators](https://arxiv.org/abs/2612.23320) | 提出一种在线自动预条件方法，通过与神经算子联合学习的两级预条件子来克服物理信息训练中的病态性瓶颈，且无需针对特定PDE进行人工设计。 |
| [^184] | [Global Geometry Hides Local Conflict: Coordinate-Level Control of Preference Drift Under Continual Learning](https://arxiv.org/abs/2612.23314) | 该论文提出“坐标消减”方法，通过移除与偏好控制梯度同号的更新分量、将更新投影到无偏好损害的坐标锥上，从而在持续学习过程中有效抑制偏好漂移，并在 Qwen3 模型上显著优于基于全局范数或内积的几何控制方法。 |
| [^185] | [Ask Twice: Turning a Frozen Quantile Forecaster into a Path Generator](https://arxiv.org/abs/2612.23306) | 提出免训练适配器AskTwice，通过对冻结的分位数预测模型分别查询原始序列和一阶差分两次，推断出相邻时间步之间的目标相关性，从而在保持边缘分布的前提下将单步分位数预测转化为完整的路径生成，使路径最大值的CRPS相比历史AR(1) copula降低30%。 |
| [^186] | [SCoRe: Defending LLM Pre-Training Against Data Poisoning With Source-Conditioned Recovery](https://arxiv.org/abs/2612.23293) | 本文提出SCoRe方法，通过为预训练文档标注源质量标签并引入带恢复标记的良性问答示例，将抵御数据投毒的能力直接内建于预训练过程中。 |
| [^187] | [Multimodal Foundation Models for Natural Hazard Monitoring and Forecasting: Methods, Benchmarks, and Perspectives](https://arxiv.org/abs/2612.23292) | 提出了HazardX统一框架，将自然灾害的监测与预报两大独立研究方向整合到多模态基础模型范式下，系统梳理了相关数据集、方法与基准，以促进跨灾害、跨模态的系统性比较。 |
| [^188] | [Meta-Learning Adaptations for Pretrained Language Models](https://arxiv.org/abs/2612.23287) | 该论文提出“经验更新器”，通过元学习预测每个示例对冻结语言模型某一层的更新方式，使模型仅需一次示例学习即可对新样本进行分类，在53个公开任务上比提示方法提升了4.7个百分点，并警示了统一更新策略在不同任务上的泛化风险。 |
| [^189] | [Faster or Better? What a Fixed Geometry Input Buys Neural Surrogates](https://arxiv.org/abs/2612.23272) | 该论文提出多尺度法向场（N*）输入，并通过对45篇文献的系统调研与多训练预算的对比实验发现，固定几何输入给神经代理带来的收益主要是加速训练收敛，而非提升最终精度。 |
| [^190] | [BCG-FM 2: Poly-Window Contrastive Learning for Estimating Biological Age from Ambient Cardiac Health Sensing](https://arxiv.org/abs/2612.23270) | BCG-FM 2通过跨多个夜晚窗口的多视角对比预训练与注意力池化编码器，更准确地从床用心冲击图信号估计生物学年龄，仅需一到两晚数据即可达到此前模型需六晚数据才能实现的准确度。 |
| [^191] | [AlphaCast: A Diffusion-Based Probabilistic Weather Forecasting System](https://arxiv.org/abs/2612.23267) | AlphaCast是从GenCast发展而来的基于扩散模型的概率天气预报系统，其v1版本通过扩大处理器容量、联合预测多时域状态、汇集独立训练模型的预报轨迹，并引入全球-区域联合架构，实现全球0.25°和东亚0.125°分辨率预报，同时降低了预报误差。 |
| [^192] | [BRUSH: Bottleneck Retrieval Using Stain-level Human-interpretable concepts](https://arxiv.org/abs/2612.23259) | BRUSH通过在人类可解释概念的共享空间中表示分子与细胞（分子侧以化学片段表达、图像侧以单荧光通道原型细胞表达），实现了可追溯且可操控的分子-细胞图像双向检索。 |
| [^193] | [Deep learning for community-scale emulation of hurricane-driven coastal flooding with generalized stratified sampling](https://arxiv.org/abs/2612.23256) | 本研究提出一种结合广义分层采样、卷积自编码器与卷积门控循环网络的深度学习模拟器，能够以低成本训练数据高效预测强飓风期间沿海社区全分辨率水位的时空演变，显著降低了大规模风暴集合水动力模拟的计算成本。 |
| [^194] | [HIVE-FL: Interactive System-Level Design-Space Exploration for Federated Vision on Heterogeneous Edge Cluster](https://arxiv.org/abs/2612.23255) | 提出了HIVE-FL交互式设计空间探索框架，能在异构边缘集群的联邦视觉任务中同时满足用户定义的准确率、延迟、能耗和公平性约束，在留出种子上实现全部448个查询的约束满足，相比单种子选择和准确率优先选择显著降低能耗和时间成本。 |
| [^195] | [AnaMorph: Efficient Analog-Initialized Latent Transport for Probabilistic Downscaling across Regional Domains](https://arxiv.org/abs/2612.23252) | AnaMorph提出了一种类比初始化的潜空间传输模型，通过从相似全球状态中检索历史区域残差、在压缩潜空间中训练生成模型，并借助高分辨率地形与土地覆盖信息重建，实现了跨欧洲多个不同区域域的高效概率降尺度。 |
| [^196] | [Semantics from Structure: Unsupervised Representation Learning from Multi-View Images via Distillation with Feature Fields](https://arxiv.org/abs/2612.23249) | 该论文提出“来自结构的语义”新范式，通过特征场蒸馏在辐射场与随机初始化图像编码器之间进行双向蒸馏，无需数据增强和海量数据，仅凭少量多视角图像即可学习到多视角一致的鲁棒语义表示。 |
| [^197] | [SoloSpec: Turning Any LLM into Its Own Diffusion Drafter](https://arxiv.org/abs/2612.23239) | SoloSpec 通过仅在注意力层上训练一个 LoRA，让冻结的自回归大语言模型无需独立草稿模型即可自草拟（开启 LoRA 时双向一次前向生成草稿块）并自验证（关闭 LoRA 时因果验证），同时借助预测传递、期望接受长度目标、LiteTree 树验证重打分、有损草拟和单次传播变体实现高效推测解码。 |
| [^198] | [MinuNet: Efficiency-driven design for volumetric medical image segmentation](https://arxiv.org/abs/2612.23222) | MinuNet通过深度可分离卷积与各向异性感知的规划器（联合选择目标间距和主干步长）实现效率驱动设计，在四个医学图像分割数据集上将推理成本较nnU-Net ResEnc M降低约71-78%，同时保持相当甚至更优的分割精度。 |
| [^199] | [CoCo-Alpha: Continual Co-Evolving Long-Horizon Agentic On-Policy Self-Distillation for Alpha Mining](https://arxiv.org/abs/2612.23219) | 本文提出CoCo-Alpha框架，将Alpha挖掘建模为长程智能体任务，通过与股市交互对单个LLM智能体进行在策略自蒸馏训练，把经验内化到模型权重中，从而发现更持久有效的盈利Alpha因子。 |
| [^200] | [Bundle Within, Hand Off Across: Decision Ownership for LLM Kernel Optimization](https://arxiv.org/abs/2612.23217) | 提出“决策归属权”原则并构建 MEAKO 系统——将调优决策按优化方向分配给拥有专属过滤器、操作手册与私有记忆的专家智能体（域内捆绑相关改动），并由 LLM 路由器负责跨方向的搜索决策（跨域交接），使每次优化决策责任明确、改动可归因。 |
| [^201] | [Global Fidelity Hides Queue Churn: Evaluating Compressed Tree Ensembles for Retrospective Fraud Review](https://arxiv.org/abs/2612.23208) | 该论文提出用队列保真度（QF）指标评估欺诈审查中的压缩树集成模型，揭示了高标签一致性（≥98.7%）和 AUC 等全局指标会掩盖送审队列高达 52%–68% 的实际变动。 |
| [^202] | [Prompt Optimization for Decision Models](https://arxiv.org/abs/2612.23206) | 该论文提出了一种将开源提示词优化器适配到决策模型场景的统一框架，把每个选项描述作为独立可优化字段进行系统性基准评估，结果表明优化器在手动撰写描述所带来的大幅提升基础上只能带来边际增益。 |
| [^203] | [Uncertainty-Aware Bone Age Assessment: Analysis of Conformal and Bayesian Methods](https://arxiv.org/abs/2612.23199) | 该论文构建了首个针对儿童骨龄回归的不确定性量化统一基准，在RSNA数据集上系统比较了六种共形预测与贝叶斯方法在三种不同骨干网络上的表现，以检验不确定性估计是否与模型无关。 |
| [^204] | [B-PAC: Training Ten Million Logic Gates Without Real Numbers](https://arxiv.org/abs/2612.23184) | B-PAC提出了一种无需浮点权重的纯离散{0,1}训练方法，通过布尔传播、候选编辑评分与整合机制，首次将可训练的逻辑门网络规模扩展到一千万门级别。 |
| [^205] | [Subliminal Learning Leaves Traceable Representations in MNIST Autoencoders](https://arxiv.org/abs/2612.23168) | 本研究利用梯度路由技术证明，在MNIST自编码器的辅助logit蒸馏中，学生模型会在编码器表示中潜意识地习得教师模型特有的表示与重建相关信息，表明机制层面的表示特质也能通过潜意识学习传递并留下可追踪痕迹。 |
| [^206] | [A Unified Taxonomy and Systematic Analysis of Drift Detection Tools](https://arxiv.org/abs/2612.23108) | 本文提出了漂移检测方法的统一多维分类法，并系统分析了七个开源工具中的105个检测器，揭示了同名方法在实现细节上的差异可能导致漂移判定结果不一致。 |
| [^207] | [Would It Say That About Any System? Swap Tests Expose Generic Credit in LLM Threat-Model Evaluation](https://arxiv.org/abs/2612.23106) | 该研究通过交换测试等三种低成本对照方法，揭露了LLM威胁建模评估中的覆盖率指标会把“适用于任何系统”的通用威胁计入得分，从而无法区分真正针对特定系统的威胁模型，导致评估结果虚高。 |
| [^208] | [Large Language Models as Graph Computational Solvers via Topology-aware Residual Attention](https://arxiv.org/abs/2612.23088) | 提出TRACER后训练框架，通过在输入（置换不变图编码）、表示（拓扑感知残差注意力）和解码三个耦合层面修正Transformer内部的失配问题，将大语言模型转变为可靠的原生图计算求解器。 |
| [^209] | [Asymmetric 2D Transform-Coding Autoencoders for Low-Compute LLM Weight Compression](https://arxiv.org/abs/2612.23087) | 提出2D-TCAE——一种跨LLM所有目标线性层共享的非对称二维变换编码自编码器，通过解决连续降维瓶颈的信噪比上限和标准卷积编解码器反量化开销过高两大问题，实现低计算量的大语言模型权重压缩。 |
| [^210] | [Can a weight editor still identify its target after quantization?](https://arxiv.org/abs/2612.23086) | 该论文证明：将编辑目标计数编码进现有单一投影后，秩一扰动可在保持模型全部输出 logits 不变的前提下，使权重编辑器在量化（四比特舍入）后仍能识别并恢复其编辑目标，并在 Qwen2.5-3B-Instruct 与 SmolLM2-135M-Instruct 上得到验证。 |
| [^211] | [Reasoning Without Generation: Constraint Solving with a Frozen Decision Model and a Symbolic Controller](https://arxiv.org/abs/2612.23085) | 该论文提出一种无需文本生成的推理框架，由冻结的4B决策模型提供校准判断、符号控制器负责状态管理与查询调度，成功解决了15/60个数独谜题，而传统生成式推理模型（如Qwen3-4B）则完全失败。 |
| [^212] | [Decoupling Sequence Reading from Target-Selective Latent Recurrence via Asymmetric Two-Sweep Modelin](https://arxiv.org/abs/2612.23081) | 提出非对称双扫描架构ATSA，通过将线性时间的全序列读取与仅针对目标token的选择性潜在递归精炼解耦，突破了传统自回归模型中记忆与计算对称扩展的瓶颈。 |
| [^213] | [Length Feedback and Reversed Sample Rankings in Direct Preference Optimization](https://arxiv.org/abs/2612.23080) | 该研究揭示了在含标签噪声的DPO训练中，元学习器的自适应权重会反常地偏向被翻转的偏好对（样本排序反转），并提出Dr.DPO方法，通过引入基于长度的负反馈分量来逆转这种排序、抑制过度追求简洁的偏差。 |
| [^214] | [One-Shot Collaborative Learning via Generative Data Synthesis](https://arxiv.org/abs/2612.23079) | 该论文提出了一种通信高效的一次性协作学习方法，让各客户端仅上传本地训练的参数化生成器，使服务器能够基于本地数据分布表示合成训练样本并执行下游学习，从而在缓解通信开销的同时克服了现有方法对数据异构性敏感的问题。 |
| [^215] | [GaussW: Momentum with Per-Weight Step Sizes from the Weight Distribution](https://arxiv.org/abs/2612.23077) | GaussW 提出了一种利用权重在张量中自身位置（z 分数）通过高斯函数调节逐权重步长的动量优化器，虽然探索性实验显示其验证损失优于 AdamW，但预先设定的严格确认实验未能证实其相对 AdamW 的优势（不过在三项任务上均稳定优于动量 SGD）。 |
| [^216] | [Deep Latent State Propagation for Autoregressive Transformers](https://arxiv.org/abs/2612.23076) | DLSP让连续潜在状态在自回归Transformer中跨token直接传递，在不增加解码计算成本的情况下将预训练困惑度降低10.5%-12.4%、零样本准确率最高提升1.28个百分点，并通过Neumann反向求解器或精确BPTT实现高效训练。 |
| [^217] | [Sub-Millisecond Causal Transformer Reranking for Mobile Pinyin Input](https://arxiv.org/abs/2612.23074) | 该论文提出了一种基于C++17和ARM NEON的轻量级因果Transformer重排序器，通过log Z回归头替代全词表softmax、跨按键持久化KV状态以及将有界候选前缀树合并为单次INT8 GEMM计算，实现了移动端拼音输入每按键仅0.14毫秒中位延迟且神经堆内存仅338 KiB的高效部署。 |
| [^218] | [H2MTP: Hierarchical Hyperbolic Learning with Predictive Route Contrast for Trajectory Prediction](https://arxiv.org/abs/2612.23073) | 提出H2MTP双几何框架，通过分层双曲学习建模多尺度网格间严格的父子包含关系，并结合预测路由对比来区分共享通道后分岔的轨迹，从而提升稀疏观测下的轨迹预测性能。 |
| [^219] | [A lag-variance criterion for target network shaping: From linear critic-target dynamics to deep reinforcement learning](https://arxiv.org/abs/2612.23064) | 该论文提出了一种滞后-方差准则及滤波超前-滞后（FLL）目标网络更新方法，通过解析增益定律在跟踪滞后与扰动传递之间实现最优权衡，从而改进深度强化学习中目标网络的塑形。 |
| [^220] | [Artificial Intelligence for Predicting Patient Reported Outcome Measures (PROMs) Scores from Free Text: A Proof-of-Concept Study with the EuroQol-5D-3L and Transformer Models](https://arxiv.org/abs/2612.23052) | 该概念验证研究表明，经微调的Transformer模型（BERT、BioBERT、DistilBERT）能够从患者的自由文本叙述中预测EQ-5D-3L评分，并系统考察了样本量、叙述长度和数据增强对预测性能的影响。 |
| [^221] | [PEG-Bench: Auditing Predictive Rankings Against Post-Cost Performance](https://arxiv.org/abs/2612.23048) | 该论文提出PEG-Bench协议，用于审计预测排行榜排名在计入交易成本后的实际表现，发现在所有设置中预测性能领先的LightGBM在成本后表现中未必保持领先，且所有正的领先估计在统计上均不显著。 |
| [^222] | [Decoupling Calibration, Cross-Sectional Ranking, and Execution in Financial News Models](https://arxiv.org/abs/2612.23047) | 该论文通过在15万余篇金融新闻上评估多个大语言模型，证明概率校准、方向判别与横截面排序盈利能力是三个相互独立的性质——即使模型校准近乎完美但方向判别接近随机，其日度排序信息仍能带来显著的正超额收益。 |
| [^223] | [Deep Reinforcement Learning Based Coordinated TDMA for IEEE 802.11bn (Wi-Fi 8)](https://arxiv.org/abs/2612.23046) | 提出了一种基于内存与计算高效深度强化学习算法的设备端在线学习框架，用于Wi-Fi 8的协调TDMA调度，有效降低视频流量拥塞网络中语音流量的最坏情况延迟。 |
| [^224] | [AME and PETRA: A Method for Federated Engineering Data Orchestration and Drawing-Based Parameter Extraction](https://arxiv.org/abs/2612.23045) | 本文提出了 AME 和 PETRA 两种方法：AME 将平台模块封装为模型上下文协议工具并借助命名空间与语义检索实现联邦工程数据的编排遍历，PETRA 则结合检测器提示与视觉-语言推理从工程图纸中提取参数，从而打通查询、缺口报告与文档任务之间的连接。 |
| [^225] | [MPMMine Leaderboard: a platform for systematic evaluation of Mathematical Programming model mining algorithms](https://arxiv.org/abs/2612.23039) | 本文提出MPMMine排行榜平台，通过容器隔离运行、标准化数据格式转换和统一评估协议，为数学规划模型挖掘算法提供了公平、可复现且有统计学依据的系统化基准评估方案。 |
| [^226] | [Completed Price Tapes Reduce Decision Complexity in AMM Execution](https://arxiv.org/abs/2612.23034) | 该论文证明，同时覆盖执行与恢复阶段的完备价格磁带相比仅使用实现成本具有严格的Fisher信息优势，从而减少在AMM交易中选择精确有界速率执行计划所需的校准复杂度。 |
| [^227] | [Mixture-of-Quants: Hosting High-Precision LLMs at Low-Precision Memory Bandwidth](https://arxiv.org/abs/2612.23031) | 提出MoQ方法，利用4位模型top-2概率间隔作为触发条件，仅在低置信度时用8位权重重新计算token，从而在保持8位模型精度的同时，让绝大多数解码步骤只需读取4位权重，大幅降低内存带宽需求。 |
| [^228] | [Synthetic Relational Priors (SRP) for Enhancing Relational Foundation Model Pretraining](https://arxiv.org/abs/2612.23023) | 提出合成关系先验框架，通过联合建模图几何与数据分布——包括异构外键连接、不规则时间动态和信息性缺失——来合成更贴近真实的关系数据库，从而缓解关系基础模型预训练面临的数据瓶颈。 |
| [^229] | [OPTAgent: From Standalone Solvers to Deployment-Aware Solver Ecosystems](https://arxiv.org/abs/2612.23020) | OPTAgent是一个利用大语言模型自动合成决策树式求解器选择与配置策略的智能体框架，能够在考虑计算资源约束的情况下为具体问题实例动态匹配合适的优化方法。 |
| [^230] | [Pareto Frontier of LLM Test-Time Compute: Adaptive Rollouts and Voting Under Token Budgets](https://arxiv.org/abs/2612.23018) | 该论文发现在固定令牌预算下，测试时计算的最优策略不仅是自适应调整每个查询的采样次数，投票规则本身也应随查询自适应选择——常用投票规则可统一为玻尔兹曼加权投票族的特例，从而在成本与准确率的权衡中逼近帕累托前沿。 |
| [^231] | [W3alpha: A News-to-Alpha Benchmark for Utility-Driven Web3 Recommendation and Trading Backtesting](https://arxiv.org/abs/2612.23017) | 提出 W3α 基准，首次将 Web3 新闻推荐与量化交易回测相结合，通过下游经济效用而非仅点击率来评估推荐价值。 |
| [^232] | [An Approach to Quantifying the Impact of Artificial Intelligence on the Sciences: Perspectives from Biomedicine](https://arxiv.org/abs/2612.23016) | 该研究构建了基于大语言模型的可扩展自动化审计流水线，对27,200篇生物医学论文进行文献规模评估，发现2,056篇声称代码可用的论文中仅有一篇能在沙盒中实际运行且其核心结果仍不可验证，揭示了机器学习在生物医学研究中严峻的可复现性问题。 |
| [^233] | [QSTSENet: Lightweight Quantum Hybrid Architecture for EEG-based Cognitive Workload Detection](https://arxiv.org/abs/2612.23012) | 提出了轻量级量子混合架构QSTSENet，通过空间优先挤压-激励网络结合四量子比特变分量子电路进行EEG认知负荷检测，仅用1,687个参数（6.6 KB）即达到74.9%的准确率，计算成本较EEGConformer降低95%以上。 |
| [^234] | [Contractible Industrial AI: Evidence and Conditional Adoption](https://arxiv.org/abs/2612.23011) | 本文提出工业验证协议与标价报价模型，将AI评分转化为可执行的合同条款（事先固定事件全集、仅认事先排除项、缺失证明视为未知），并通过田纳西-伊士曼保留测试等三项研究验证了买方在核算安装、审计与争议成本后是否应有条件采纳工业AI。 |
| [^235] | [Decoding User Satisfaction from EEG During Generated Image Evaluation](https://arxiv.org/abs/2612.23009) | 该论文发布了首个生成图像评估脑电数据集BLID，并证明用户的满意度可以从脑电信号中被有效解码，其中LaBraM模型在被试内协议下达到了80.68%的解码准确率。 |
| [^236] | [Stochastic Entropy-Regularized Deep Reinforcement Learning for TCP Congestion Control](https://arxiv.org/abs/2612.23002) | 本文提出SER-DQN，一种随机熵正则化的深度Q网络，通过乘性软扩散引导目标将价值演化建模为几何布朗运动，从而更稳健地处理未来价值估计中的噪声，用于TCP拥塞控制。 |
| [^237] | [An Adaptive EEG Learning Framework for Early Mild Cognitive Impairment Detection Using Knowledge Distillation](https://arxiv.org/abs/2612.23001) | 该论文提出了一种结合多分支特征学习与知识蒸馏的端到端自适应脑电图分类框架，通过教师网络指导学生网络学习，显著提高了正常、轻度认知障碍和痴呆的早期检测分类准确性。 |
| [^238] | [Same Market, Different Pixels: Can Invariance Training Repair Financial Vision Models?](https://arxiv.org/abs/2612.22999) | 该论文首次系统量化了K线图渲染风格差异对金融视觉模型波动率预测的干扰，并通过对比多种风格增强与一致性正则化等不变性训练方法，探索如何让模型对相同市场的重新渲染保持预测稳定。 |
| [^239] | [Chain-of-Thought Reliance does not Guarantee Monitorability](https://arxiv.org/abs/2612.22997) | 本文首次系统实证研究发现，提高任务难度和思维链依赖性并不能保证模型的可监控性，在某些情况下甚至会使其降低多达30个百分点。 |
| [^240] | [What If Recommender Systems Were Circuits?](https://arxiv.org/abs/2612.22996) | 提出CiRe——一种用非负平方电路取代点积的即插即用交互头，使推荐系统支持可处理的概率推断与最大似然训练（无需负采样），并在九种架构和五个数据集上频繁取得相当或更优的top-k排序性能。 |
| [^241] | [Let Solvers Reason and Models Understand: Proof-Obligation-Guided Bridging](https://arxiv.org/abs/2612.22994) | 提出证明义务引导桥接方法（POGB），通过在自动形式化时维护自然语言语义接地表，并在求解器遇到未决证明义务时用LLM评估候选语义桥接，弥合形式化元素之间的语义鸿沟，提升神经符号推理的可靠性。 |
| [^242] | [When Fabricated Risk Histories Alter LLM Trading Decisions](https://arxiv.org/abs/2612.22990) | 本研究通过配对对照实验首次系统证明，向大语言模型交易智能体的记忆中注入虚构的风险违规历史会显著改变其交易行为——使DeepSeek-v4-pro和GLM-5在上升和无趋势市场中采取更保守的决策（所有效应q≤0.0127），但在下跌市场中无显著影响。 |
| [^243] | [Dispersion Programming of Three-Dimensional Architected Metamaterials](https://arxiv.org/abs/2612.22989) | 提出了GraphPhononic自回归图神经网络框架，通过物理条件化代理模型设计三维桁架超材料，使其声学色散分支匹配规定的纵向和横向波传播响应，并将未见构型的波速预测误差降低50-60%。 |
| [^244] | [Adaptive Execution for Out-of-Core LLM Inference](https://arxiv.org/abs/2612.22987) | AdapLLM揭示了核外LLM推理的性能取决于执行计划是否与模型、设备和运行时条件相匹配，并通过逐层异步权重加载、部署感知规划和运行时自适应来协调三种加载策略，在16种LLM-设备组合上超越了所有基线系统。 |
| [^245] | [Unsupervised Learning of Self-Consistent Dual Prices for Column Generation](https://arxiv.org/abs/2612.22972) | 本文提出一种无监督学习框架，通过训练神经网络预测自洽对偶价格（SCDP）来解决列生成中受限主问题的原始退化问题，并证明在精确自洽条件下该价格能保证平滑全对偶界的充分上升，从而在主问题目标停滞时也能有效缩小原始-对偶间隙。 |
| [^246] | [I-HWM: Identifiable Phase Space for Hamiltonian World Models](https://arxiv.org/abs/2612.22529) | 该论文提出可辨识哈密顿世界模型I-HWM，通过将相空间锚定到观测构型与速度、以正定度规定义动量并拟合端口哈密顿转移，解决了哈密顿动力学坐标不可辨识的问题，从而恢复物理向量场并提升世界模型的预测与控制性能。 |
| [^247] | [Opposites Attract: Deep Graph Anticlustering for Fair Student Group Formation](https://arxiv.org/abs/2612.22471) | 该论文提出深度图反聚类方法，通过联合学习学生技能表示与可微分组分配，自动将学生划分为内部多样化、彼此实力相当且人口特征公平的小组。 |
| [^248] | [CamTrace: Emergent Correspondence in Image-to-3D Generators Reveals the Camera Pose](https://arxiv.org/abs/2612.22282) | 论文发现图像生成3D模型的交叉注意力会自发涌现出2D-3D对应关系从而隐式编码相机位姿，并提出免训练的CamTrace方法在生成过程中直接恢复相机参数，无需位姿标签或额外监督。 |
| [^249] | [Auditing Rank-Based Evaluation with Finite Reference Banks](https://arxiv.org/abs/2612.21959) | 该论文审计了基于有限参考库的秩检验，发现空间支撑稀疏时检验会失效并恰好漏掉应被拒绝的案例，并提出将无支撑目录置于最低秩的条件、比例极限和支撑诊断方法来解决这一问题。 |
| [^250] | [Horizon-free tabular reinforcement learning is harder than contextual bandits](https://arxiv.org/abs/2612.21737) | 本文否定了 Zhang、Ji 和 Du（2022）提出的公开问题，通过构造性下界证明：对任意常数 $C$，总存在使任何算法遗憾超过 $C\sqrt{SAK}$（期望意义下及以至少 0.9 概率成立）的实例，从而表明无视野表格型强化学习本质上比上下文老虎机更难。 |
| [^251] | [Physics-Aware World Model and Grouped MPPI Control for Product Firing Quality in a Roller Kiln Physics Twin](https://arxiv.org/abs/2612.21472) | 提出将轻量级物理感知时空世界模型与分组MPPI控制相结合的闭环框架，在20分区辊道窑物理孪生上实现对不可观测产品核心温度的精准调控，从而优化产品烧成质量。 |
| [^252] | [When Predictive Loss Misranks Models: Model Selection and the Geometry of Decision Regret in Contextual Optimization](https://arxiv.org/abs/2612.21366) | 该论文从理论上证明了在情境优化中MSE只有在决策各向同性时才能与决策遗憾一致地排序候选模型，并通过实验揭示在协变量偏移下按验证MSE选模型可能劣于随机选择，而按历史遗憾评分可显著改善选择效果。 |
| [^253] | [Macro, a virtual cell model for predicting perturbation responses across cellular contexts](https://arxiv.org/abs/2612.21315) | Macro是一种虚拟细胞模型，通过结合其他细胞系中同一扰动的已测响应与受体细胞系基础表达谱的基因水平预测，实现了跨细胞上下文的基因扰动响应预测，大幅缩小了单细胞系模型与多细胞系模型之间的性能差距。 |
| [^254] | [TopoSID: Topological Pairwise Alignment for Semantic ID in Generative Recommendation](https://arxiv.org/abs/2612.20909) | TopoSID通过构建交互图与属性图并定义无需参数的多阶拓扑相似度分数，将物品间的成对关系拓扑显式注入语义ID的量化过程，从而提升生成式推荐的性能并避免联合训练图网络的冲突与扩展性问题。 |
| [^255] | [The Regular Algorithmic Capacity of the Binary Perceptron](https://arxiv.org/abs/2612.20896) | 本文通过变分公式精确确定了零间隔高斯二值感知机的正则算法容量，给出了基于谱舍入的确定性多项式时间算法，并用数值证书将该容量精确界定在0.7624附近。 |
| [^256] | [Delta-Softmax Attention: Unbounded Recall with Key-Selective Erasure and Constant-Memory Scaling](https://arxiv.org/abs/2612.20844) | 该论文提出Delta-Softmax注意力机制，利用阈值余弦核对键进行选择性擦除，使持久事实零衰减且无干扰擦除容量随维度指数增长，并通过页对齐核与生存时间RoPE将训练时的软衰减转化为推理时的物理页面移除，从而以常数内存实现无界召回。 |
| [^257] | [Learning Where to Learn: Scenario Evolution for Multi-Agent Pathfinding](https://arxiv.org/abs/2612.20811) | 本文提出Evo-MAPF，一个由LLM引导的演化框架，通过自动合成程序化场景生成器来扩充MAPF训练场景的多样性，弥补预定义场景族对某些协调问题覆盖不足的缺陷，从而提升学习型求解器在不熟悉地图上的泛化能力。 |
| [^258] | [Generalized Graph Structure Learning](https://arxiv.org/abs/2612.20523) | 提出了一种新的自监督多图结构学习方法，通过随机掩码特征矩阵并利用多图结构学习进行恢复，有效提升了图表示学习对未见数据的泛化能力。 |
| [^259] | [RhetoriFact: Dissociating Truth Discrimination from Equivalence Recognition in Evidence-Grounded LLM Judges](https://arxiv.org/abs/2612.20370) | 该论文提出RhetoriFact基准（2,445个2×2因子设计的声明四元组，逾28万次成对比较），首次将证据支撑下LLM裁判的“真值判别”与“等价识别”解耦：证据几乎完全消除修辞化虚假声明的干扰（胜出率降至≤0.4%），但模型在将证据等同的声明对判为平局时仍大面积失败（失败率22.2%–94.7%）。 |
| [^260] | [Soft Order-Preserving Imitation Learning from Observations](https://arxiv.org/abs/2612.19790) | 该论文提出ROPI方法，基于正则化最优传输框架实现软序保持的从观测模仿学习，在保留专家相对时间顺序信息的同时避免刚性对齐，在20个连续控制任务上持续优于现有方法。 |
| [^261] | [PoFormer: Recurrent Pointer Addressing for Length Generalization](https://arxiv.org/abs/2612.19518) | PoFormer通过将循环状态分解为控制器状态和指针状态，并利用指针注意力头维护和更新活动地址，使Transformer能够精确遍历长序列并实现长度泛化。 |
| [^262] | [Generative Aircraft Trajectory Prediction with Flow Matching Conditioned on Air Traffic Control Transcription](https://arxiv.org/abs/2612.19422) | 该论文提出了一种结合语义信念模型与流匹配条件轨迹预测器的概率生成方法，能够从ADS-B历史数据和不完美的ATC语音转录文本中预测飞机未来60秒的轨迹，有效处理了语音识别错误带来的不确定性和飞机响应的可变性。 |
| [^263] | [PurCA: a physics-based generative model for cardiac digital twins](https://arxiv.org/abs/2612.19380) | 该研究提出基于物理的生成模型PurCA，将机理模型嵌入变分自编码器，利用数百万心室模拟和数十万心电图训练，可仅凭常规临床检查（如心电图、超声等）生成患者特异性的心脏数字孪生，摆脱了对高级成像和昂贵个性化校准的依赖。 |
| [^264] | [Mean-Field Variational Training of Bayesian Convolutional Neural Networks](https://arxiv.org/abs/2612.19337) | 本文将基于平均场分析、只保留期望损失梯度主导阶贡献的Minimal-VI训练方案扩展到卷积神经网络，在单目深度估计任务中大幅降低了贝叶斯卷积神经网络变分训练的计算开销。 |
| [^265] | [Computable Functions not Realized by Transformers without CoT](https://arxiv.org/abs/2612.19070) | 本文证明在Schanuel猜想之下，不带思维链的Transformer无法表示所有全可计算函数，并提出一个在许多情况下无需任何猜想的通用架构不完备性判据。 |
| [^266] | [HARVEST: Harnessing Analogical Rescue from Verified Experience for Self-Training Language Agents](https://arxiv.org/abs/2612.17878) | HARVEST是一个自训练框架，当语言智能体在某些问题上失败时，通过类比其在其他问题上的已验证轨迹中的相似情况逐步引导智能体，从而为失败问题生成可验证的轨迹用于自训练。 |
| [^267] | [Diagnosing and Mitigating Uneven Response-Space Recovery in Yeast Gene-Deletion Phenotype Prediction](https://arxiv.org/abs/2612.17759) | 该研究揭示了酵母基因缺失表型预测中样本平均式的优化与评估会掩盖少样本响应区间的系统性预测失败，并提出响应空间误差自适应重加权（RSER）方法来诊断和缓解这种响应空间恢复不均的问题。 |
| [^268] | [DSALT: Sparse Attention with Adaptive Windows and Content-Selected Landmarks](https://arxiv.org/abs/2612.17467) | 提出DSALT动态稀疏注意力方法，让每个词元通过自行预测大小的局部窗口和基于范数评分选出的地标词元来计算注意力，将每词元成本从O(Ld)降至O((w+k)d)，同时保持每层注意力矩阵的Dobrushin系数ρ≥0.955，有效缓解稠密注意力导致的表示向平均值收缩问题。 |
| [^269] | [HIAC: Historical Innovation-Aware Correction for Grid-to-Station Weather Forecasting](https://arxiv.org/abs/2612.16952) | 该论文提出显式背景校正框架HIAC，通过低秩傅里叶神经算子、方向性邻域差分与历史新息驱动的残差校正，解决格点到站点天气预报中的动态空间关系失配与站点-格点尺度失配两大难题。 |
| [^270] | [SPOT: Feature Presence Guided Gradient Inversion Attacks on Healthcare Data](https://arxiv.org/abs/2612.16802) | 提出了SPOT攻击方法，利用特征存在性来引导梯度反演过程，有效解决了现有方法在攻击高维、稀疏、离散的医疗临床记录数据以及大批量梯度混合场景下的局限性。 |
| [^271] | [Learning to Backpropagate via Coupled Direct Feedback Dynamics](https://arxiv.org/abs/2612.16729) | 该论文提出直接反馈传播（DFP），通过在反馈连接上引入局部损失，使反馈连接的学习动力学收敛到与反向传播权重转置链一致的时变平衡点，从而让反馈连接能自适应前向权重的变化，克服固定DFA的性能局限。 |
| [^272] | [Steering by Osmosis: Implicit LLM Behavior Steering through Context](https://arxiv.org/abs/2612.14954) | 该论文提出通过沿特质人格向量方向精心挑选通用数据中的上下文示例来隐式引导LLM行为，仅需5-10个语义上看似无关的示例即可显著改变模型行为特质，且不会被检测为引导指令。 |
| [^273] | [Finite-particle bias correction for entropy-regularised mean-field optimisation](https://arxiv.org/abs/2612.13331) | 本文显式刻画了熵正则化平均场优化中有限粒子近似的首阶系统性偏差，并据此构造出两种可实现的偏差修正方法，可证明地消除首阶偏差，从而更精确地逼近平均场极小值点。 |
| [^274] | [SRGuard: Step-by-Step Reasoning Guard Against Indirect Prompt Injection in LLM Agents](https://arxiv.org/abs/2612.12436) | SRGuard通过服务器预置安全规则约束推理空间并利用固定溯源问题引导分步推理，借助LoRA微调的Qwen3-8B审计器对工具调用进行四级判定，在保持高任务完成度的同时将LLM智能体面临的间接提示注入攻击成功率降至3.5%以下。 |
| [^275] | [The Nature of Optimization in Deep Learning](https://arxiv.org/abs/2612.12284) | 该论文从“步长在即时下降与跨特征方向探索保护之间如何分配”的视角解释了训练后期梯度大而损失不再下降的现象，并通过最大化带符号下界 $Z_{\mathrm{YH}}$ 导出新优化器 YHO，在特定条件下精确退化为 Muon。 |
| [^276] | [Mind the Floor: How Much of a Temporal Video Benchmark Needs No Video?](https://arxiv.org/abs/2612.11940) | 该论文揭示时序视频基准测试存在严重的“无视频下限”问题：一个从不观看任何视频帧的简单预测器即可达到最佳已发表成绩的79%，说明这些基准在很大程度上只依赖标注数据的时长与边界分布统计特征，而非模型真正的视频时序理解能力。 |
| [^277] | [JudgeFolio: Weighting LLM Judges Like a Portfolio with Training Priors Across Labeling Budgets](https://arxiv.org/abs/2612.10937) | 提出JudgeFolio，首个将LLM评判者加权建模为投资组合问题、通过最大化夏普比率并结合来自历史任务的训练先验来选择和加权评判者的方法，且先验随标注预算增加而自动减弱。 |
| [^278] | [Persona Lives in the Window: Activation Forgets, Text Remembers](https://arxiv.org/abs/2612.09642) | 本文通过干预实验证明，对话人格的漂移仅存在于上下文窗口的文本中而非模型隐藏状态中（激活扰动会被遗忘，写入文本可携带、覆盖或复位人格），并提出一个单参数追踪定律来预测人格复位动力学，其参数能以4倍之差区分不同模型架构。 |
| [^279] | [When There Is No Task: The Default Assistant Mode of Instruction-Tuned LLMs](https://arxiv.org/abs/2612.09633) | 该论文发现指令微调大语言模型在面对空输入或无任务输入时，其内部状态会收敛到一个可测量、线性可分且具有因果承载作用的“默认助手模式”方向，该方向能直接决定模型的输出行为。 |
| [^280] | [Where does the rule live? Width allocation and trial stage shape the division of labor in recurrent networks for working memory](https://arxiv.org/abs/2612.08577) | 在工作记忆循环神经网络中，依赖情境的规则由哪个模块承载取决于模块间的宽度分配以及试验的不同阶段，且变量可解码并不意味着它在功能上被使用。 |
| [^281] | [Forward diagnostics in agent-guided inverse design under matched end-to-end time caps](https://arxiv.org/abs/2612.08265) | 该研究通过在匹配的端到端时间上限下的对照实验发现，向逆设计智能体展示求解器诊断信息并不能带来预设的每 100 个目标 10 次经验证移交的增益，在较高时间上限下其表现并不优于现有数值控制器或学习型动作选择器。 |
| [^282] | [Diversity Is Measured, Not Assumed: Generating Memory Evaluations from Real Order Histories](https://arxiv.org/abs/2612.04967) | 该论文提出了PantryBenchGen流水线，能够从真实订单历史中大规模自动生成具有可测量多样性的消费者记忆评估基准，并将记忆质量评估与下游智能体行为解耦。 |
| [^283] | [Beyond Routing Flips: Asymmetric Silencing, Phase Bifurcation, and Bitwise-Exact Diagnosis of MoE Reinforcement Learning](https://arxiv.org/abs/2612.02954) | 该论文提出行缩放Ozaki整数逐位精确参考实现，将三个MoE模型家族中高达95.8%的BF16路由翻转率降至0.000%，并定量证明了是PPO裁剪（而非比率重新加权）导致高熵专家的非对称静默与训练中的相位分岔现象。 |
| [^284] | [Does End-to-End Portfolio Optimization Always Need Constrained Decision-Focused Learning?](https://arxiv.org/abs/2612.02021) | 该研究发现，只做多约束会使协方差矩阵大部分元素的梯度为零、阻断学习信号，因此端到端投资组合优化无需让训练优化器与实际投资约束对齐，用无约束优化器训练反而更有效。 |
| [^285] | [Hardness of Learning Juntas and Decision Trees from Subexponential LWE](https://arxiv.org/abs/2611.41514) | 该论文在LWE的定量困难性假设下证明了junta函数与决策树的多项式时间不可学习性（即便允许非正规学习器），从而首次给出亚对数junta和亚多项式规模决策树的计算困难性，并在强弱两种LWE假设下提供了定量下界。 |
| [^286] | [Closed-loop discovery of fluorinated electrolyte additives for high-voltage lithium-metal batteries with expert-guided large language models](https://arxiv.org/abs/2611.40689) | 该研究提出FLEX专家引导闭环系统，利用大语言模型从24,327个氟化候选分子中筛选并借助实验反馈持续优化，最终发现两种环状酸酐添加剂，使4.7 V高电压锂金属电池循环80次后容量保持率从11.3%提升至78.9%以上。 |
| [^287] | [Learning Graph Representations via Predictive Language Supervision](https://arxiv.org/abs/2611.35168) | 提出GL-JEPA方法，以冻结文本编码器的完整描述潜变量作为预测目标来学习图表示，相比词元预测和图-文对齐，既摆脱了对语言表面形式的依赖，又保留了被对齐抑制的有用信息，显著提升了图-语言预训练的效果。 |
| [^288] | [Ontology-Compiled 2D Clinical State Fields with Bidirectional Diffusion Encoders for Zero-Training Cross-Ontology Medical Coding](https://arxiv.org/abs/2611.30218) | 该论文提出无词表框架OCSF，通过将临床文档编码为固定维度的二维状态矩阵，并利用离线编译的Tikhonov反卷积算子匹配任意目标本体，实现了无需重新训练、数秒内即可切换医学编码词表的零训练跨本体医学编码。 |
| [^289] | [Laya-IsoToken: Day-One Clinical Codebook Switching via Closed-Form Operator Compilation](https://arxiv.org/abs/2611.30196) | 该论文提出Laya-IsoToken方法，通过将临床证据读取器与冻结的多语言概念空间解耦，并利用闭式矩阵编译对齐目标编码描述，实现了在无需任何目标编码本标注病历的情况下首日完成临床编码本切换。 |
| [^290] | [Knowing What You Know: A Trait Theory of Reviewer Value in Human-AI Cognitive Systems](https://arxiv.org/abs/2611.24932) | 该论文提出“元认知校准”（审阅者信心与其判断实际正确性的一致性）是决定人类审阅者在人机协作认知系统中核心价值的唯一关键特质，并主张联合系统应将每个决策条目的最终裁定权交给校准程度更高的智能体——无论是人还是模型。 |
| [^291] | [How to Turn an Attention Neural Network into an Interpretable Hard-Logic Predicate Circuit: Truth-Table Predicate Extraction and State-Machine Merging under Ship-of-Theseus Replacement](https://arxiv.org/abs/2611.24381) | 该论文提出一种“忒修斯之船”式逐块替换方法，将训练好的注意力网络（包括注意力机制本身）整体转化为由0/1谓词与最小化真值表构成的硬逻辑谓词电路，既保持可解释性又能在教师正确的样本上忠实模仿教师。 |
| [^292] | [How Many Training Labels Are Wrong? Auditing a Fitted Model through Gradient Allocation](https://arxiv.org/abs/2611.22449) | 该论文提出一种无需干净数据、保留集、阈值或再训练的方法，通过比较单个训练模型的逐样本梯度分配与各类平均分配来识别错误标签并估计训练集噪声率。 |
| [^293] | [LoopFill: Pipelined Multi-Token Speculative Decoding for Looped Transformers](https://arxiv.org/abs/2611.19649) | LoopFill是一种无需训练的推测解码算法，通过将多Token后缀草稿与浅层循环预测融合到同一草稿树中，实现多个Token同时进入流水线并行处理，显著降低循环Transformer的解码延迟。 |
| [^294] | [Introducing Feedback Delays to Non-Delayed Adversarial MDPs: Optimal $\sqrt S$ and $\sqrt K$ Dependencies in Tabular and Linear AMDPs](https://arxiv.org/abs/2611.17214) | 本文提出一种称为“引入反馈延迟”的通用技术，通过延迟使用过去策略的数据来估计不断变化的策略的Q函数，从而在表格型AMDP中实现了匹配下界的最优 $\sqrt S$ 依赖，并在线性AMDP中实现了最优的 $\sqrt K$ 遗憾依赖，解决了这两个长期悬而未决的差距问题。 |
| [^295] | [Counting Under Disagreement: Dollar-Weighted Measurement, Selective Machine Labelling and Budgeted Human Review from Disagreeing AI Readers of Administrative Text](https://arxiv.org/abs/2611.13215) | 针对多个AI阅读者对行政文本标注存在分歧、且测量目标为货币总额的场景，本文提出了融合选择性机器标注与预算化人工复核的美元加权估计框架，在可控美元加权误差下实现对总额的准确测量。 |
| [^296] | [Robust Deep Prototype Classifiers via Lipschitz Training](https://arxiv.org/abs/2611.09327) | 该论文提出一种针对嵌入网络的Lipschitz训练方法，通过Lipschitz连续性理论证明深度原型分类器（如GLVQ加嵌入网络）在输入空间上的可认证对抗鲁棒性。 |
| [^297] | [A Deep Reinforcement Learning Framework for Real-Time Electric Vehicle Charging Management in IoEV-Enabled Smart Cities](https://arxiv.org/abs/2611.01751) | 本文提出一种基于集中训练的深度Q网络（DQN）与MQTT发布-订阅机制的边缘智能架构，用于智慧城市中电动汽车充电站的实时选择与管理，并在摩洛哥两个真实路网上进行SUMO仿真验证。 |
| [^298] | [VeilFL: Two-Stage Accountability for Anonymous Federated Learning](https://arxiv.org/abs/2611.01082) | 提出VeilFL，一种面向匿名联邦学习的两阶段问责机制，在不泄露参与者身份的前提下链接并追踪其重复故障，仅在故障次数达到公开设定的阈值后才揭示其身份，从而兼顾参与匿名性与可问责性。 |
| [^299] | [TrussTutor-Bench: Benchmarking large language models on solution accuracy, sycophancy, and error detection in statics](https://arxiv.org/abs/2610.38917) | 该论文提出了TrussTutor-Bench基准，利用200道经验证的二维桁架题目及其配套的自动生成学生解答，从解题准确性、谄媚性和错误检测三个维度评估了13个大型语言模型，弥补了现有基准仅关注最终答案准确性、无法衡量模型真实辅导能力的不足。 |
| [^300] | [Sliced Wasserstein Sketches with Error Certificates](https://arxiv.org/abs/2610.20788) | 该论文提出一种基于切片 Wasserstein 距离的紧凑草图表示方法，通过将平方距离误差精确分解为残差与划分失配两项，为任意质心草图提供可计算的误差证书，并证明最优草图在温和矩条件下可达到 O(M^{-1}) 的误差率。 |
| [^301] | [Non-asymptotic Convergence of Average-reward Q-learning with Options](https://arxiv.org/abs/2610.20347) | 该论文首次在均方意义下为inter-option和intra-option两种设置的平均奖励选项Q学习算法建立了 $\tilde{O}(1/\text{迭代次数})$ 的非渐近收敛速率保证。 |
| [^302] | [Embedding Geometry Shapes LLM Routing: Tracing Failure Modes and Improving Generalization](https://arxiv.org/abs/2610.19198) | 该论文揭示了语义嵌入的几何结构是LLM路由在未见任务上失效的根源，并提出用Qwen2.5-7B-Instruct深层最后token的隐藏状态替代语义嵌入作为表示，从而显著提升路由方法对未见任务的泛化能力。 |
| [^303] | [New Lower Bound and Upper Bounds on the Regret for Online Sparse Linear Regression](https://arxiv.org/abs/2610.11551) | 本文首次给出了在线稀疏线性回归极小极大遗憾的下界，并在无需正则性假设的条件下设计了具有更优遗憾上界的算法，刻画了该问题的信息论复杂度。 |
| [^304] | [Do LLMs Learn from Rewards in Context? : Rethinking the role of reward in In-Context Reinforcement Learning](https://arxiv.org/abs/2610.11152) | 该研究通过受控实验发现，在大语言模型的直接上下文强化学习中，奖励信号虽然被读取却几乎不产生学习效果，而轨迹本身（即使语义被打乱或损坏）才是驱动上下文改进的关键，从而挑战了上下文学习真正实现强化学习的假设。 |
| [^305] | [Identifiable World Models from Pretrained Diffusion Representations](https://arxiv.org/abs/2610.07028) | 提出ConDA方法，通过在冻结的预训练扩散模型潜在表示之上仅学习一个轻量级对齐映射，在无需重新训练生成骨干网络的情况下，利用非线性ICA保证实现可辨识的世界模型，能够辨识潜在动态状态并保留其结构因果模型。 |
| [^306] | [JEPA-TTT: Persistent Test-Time Training of Latent World Models for Planning under Dynamics Shifts](https://arxiv.org/abs/2610.00722) | JEPA-TTT通过在测试时对预训练JEPA世界模型的潜在动力学预测器进行持续自监督训练（同时冻结视觉编码器和奖励头），使智能体在动态变化下依然能可靠规划，且无需目标图像或在线环境奖励。 |
| [^307] | [Learning Steganography Is Easy, Learning Steganographic Reasoning Is Hard](https://arxiv.org/abs/2609.39838) | 该论文通过对比强化学习、上下文学习和监督微调三种引导方法发现，模型较容易学会隐写传信和编码推理这两种相邻能力，而学会完全隐藏推理过程的隐写式推理则困难得多（通常仅在监督微调下才能习得），这对依赖思维链监控的AI安全方案具有重要意义。 |
| [^308] | [Same Loss, Different Gradients](https://arxiv.org/abs/2609.38786) | 本文揭示了在依赖特殊函数递推与数值截断的可微学习（如高维von Mises-Fisher学习）中，相同的损失值可能对应不同的梯度，从而破坏了前向目标与反向梯度的一致性。 |
| [^309] | [The Price of Locality: Why Forward-Forward Underperforms Backpropagation?](https://arxiv.org/abs/2609.33240) | 本文从优化与表示两个角度诊断了前向-前向算法（FFA）性能落后于反向传播的结构性根源：同时更新各层引起的表示分布漂移导致误差下界，且层表示相似性核随深度指数级坍缩至秩一，从而限制了FFA的有效学习能力。 |
| [^310] | [Accurate Sampling from Diffusion Models](https://arxiv.org/abs/2609.29902) | 提出 DM-SMC 方法，将扩散模型与序贯蒙特卡洛相结合，即使在扩散模型近似且数值求解步长有限的情况下也能实现精确采样，并在二维 $Z_2$ 对称标量场理论的二级相变附近验证了其有效性。 |
| [^311] | [Gaussian Flow-Matching Schedules: Implications for Sampling and Training](https://arxiv.org/abs/2609.25839) | 该论文证明高斯流匹配调度可分解为方差路径与因式分解两个独立设计选择，前者完全决定概率流、后者控制不可约回归方差，并据此推导了精确N步采样的必要漂移界以及最小化或恒定化回归方差的闭式因式分解。 |
| [^312] | [Multivariate quantile regression via Kolmogorov-Arnold Networks](https://arxiv.org/abs/2609.23906) | 本文提出了一种基于Kolmogorov-Arnold网络（KAN）集成的新算法，用于预测随机系统中向量值目标的条件联合分布，并引入了一种新的差异度量方法。 |
| [^313] | [Scout: Open-World Species Recognition on the Edge](https://arxiv.org/abs/2609.22897) | Scout是一个面向边缘设备的自主开放世界物种识别系统，通过间歇性调用云端VLM持续教会轻量边缘模型识别新物种，在计算、能量和带宽严格受限的野生动物监测场景下实现持久的地点自适应识别能力。 |
| [^314] | [Mitigating Retaliatory Algorithmic Collusion in Repeated Games](https://arxiv.org/abs/2609.20548) | 该论文提出了CURB奖励塑形框架，通过将Q-learning合谋行为与简单惩罚码理论形式化关联，利用合作与背叛历史下策略间的全变分距离检测并惩罚算法合谋，为一般性重复博弈提供了通用的合谋缓解方法。 |
| [^315] | [QEncodeBench: Can Large Language Models Encode Classical Problems into Verified Quantum Oracles?](https://arxiv.org/abs/2609.20319) | 该论文提出QEncodeBench基准，首次通过对抗性自验证的完整解集等价性检查，系统测量大语言模型将经典约束问题编码为经验证量子相位预言机的能力，发现无推理模式的代码模型几乎完全失败，而启用原生推理可使准确率提升一个数量级。 |
| [^316] | [Beyond Token-Local Imitation: Reward-Compatible Temporal Credit Assignment for On-Policy Distillation](https://arxiv.org/abs/2609.16937) | 提出γOPD方法，通过折扣时序信用分配和奖励兼容的有界混合机制，在大语言模型在线策略蒸馏中统一了token级与序列级目标，在获得长时程监督的同时保证与时间跨度无关的优化稳定性。 |
| [^317] | [Bridging Control, Inference, Transport, and Thermodynamics: From Theory to Applications in Learning](https://arxiv.org/abs/2609.15897) | 这篇综述以“在动力学或统计约束下优化类自由能泛函”为共同主线，将控制理论、最优输运、概率推断、非平衡热力学与机器学习五个领域融会贯通，并展示了其在强化学习、变分推断和生成建模中的应用。 |
| [^318] | [Specifying Reward Functions for RL Without Environment Sampling](https://arxiv.org/abs/2609.15544) | 提出了EARS方法，利用LLM从任务描述构建奖励特征，并通过在想象轨迹上的偏好学习特征权重，实现无需环境交互的强化学习奖励函数设计。 |
| [^319] | [X-CoSD: Communication-Efficient Cross-Vocabulary Collaborative Speculative Decoding](https://arxiv.org/abs/2609.09166) | 提出了X-CoSD框架，通过混合重采样将残差重采样拆分为设备端公共词表区域和服务器端大语言模型专属区域，实现了跨异构词表的无损且通信高效的协同投机解码。 |
| [^320] | [WeatherNext 3: Increasing resolution and performance of global weather models with raw observations](https://arxiv.org/abs/2609.03582) | WeatherNext 3通过直接引入原始观测数据（尤其是低延迟地球静止卫星数据），实现了每小时更新的高分辨率天气预报（0.1度、小时级），在概率性中期预报技能上确立了新的最先进水平。 |
| [^321] | [FlashKAN: B-Spline KANs via Truncated Power Form](https://arxiv.org/abs/2609.01956) | FlashKAN用逼近论中的截断幂形式取代Cox-de Boor递归，通过torch.compile融合为单一GPU内核并结合有界坐标稳定化，显著加速了KAN中B样条激活函数的计算，并提供了开源软件包。 |
| [^322] | [Sim2Signal: Sim-to-Real Benchmarks for Traffic Signal Control](https://arxiv.org/abs/2609.01676) | 提出Sim2Signal基准，将交通信号控制中的仿真到现实差距分解为观测、动作、转移和奖励四类差距并逐一单独诱导，从而为系统评估缓解方法提供了标准化测试平台。 |
| [^323] | [Not to Break, but to Attest: Adversarial Probes for Privacy-Preserving LLM Verification](https://arxiv.org/abs/2608.27954) | 提出一种基于zk-SNARK的隐私保护审计框架，利用对抗性探针放大模型部署后修改所导致的logit漂移，从而在无需访问专有模型权重的情况下验证大语言模型是否被篡改。 |
| [^324] | [When Muon Meets Task Interference: A Spectral Perspective on Continual Learning and Model Merging](https://arxiv.org/abs/2608.27518) | 该论文揭示持续学习中的灾难性遗忘与模型合并中的权重解缠误差本质上是同一现象——任务干扰，并将其统一归结为逐层Frobenius内积，进而从理论上证明优化器可通过控制参数更新的谱范数来缓解任务干扰。 |
| [^325] | [Accelerating the Adoption of Residential Solar Power Systems: Policy Analysis using a Dynamic Structural Model](https://arxiv.org/abs/2608.23796) | 本文提出一个动态结构模型，分析家庭光伏采用决策及其驱动因素，为政策制定者提供数据驱动的激励政策优化建议。 |
| [^326] | [Cacheable by Design? Training Mixture-of-Experts Routers for Locality Against the Edge Memory-Bandwidth Wall: A Pre-Registered Negative Result with a Systems Measurement Study](https://arxiv.org/abs/2608.18261) | 本研究通过系统测量和预注册实验证明，MoE模型的路由局部性虽存在但难以通过训练提升，且边缘内存带宽墙是实际部署中的主要瓶颈，提出了可复现的负结果和测量工具。 |
| [^327] | [Entropy-Constrained Adaptive Stochastic Quantization](https://arxiv.org/abs/2608.18147) | 本文提出了一种熵约束的自适应随机量化方法，通过联合优化量化值以在熵预算下最小化均方误差，并提供了高效的最优动态规划解决方案。 |
| [^328] | [The Kuramoto Neural Operator: Learning to Solve PDEs via Coupled Oscillator Dynamics](https://arxiv.org/abs/2608.10234) | 提出库拉穆拉托神经算子（KNO），通过相互作用的潜在振子场的演化来表示解算子，突破了传统固定基表示的局限，在多样化偏微分方程基准上取得了优于现有方法的性能。 |
| [^329] | [ArborEnum: Decision Tree Rashomon Sets over Continuous Features](https://arxiv.org/abs/2608.04310) | 该论文提出了首个利用连续特征有序结构来精确枚举决策树Rashomon集合的算法，并进一步提供了用于近似枚举的松弛方法和可逐步细化结果的随时算法。 |
| [^330] | [Approximate Speculative Decoding](https://arxiv.org/abs/2608.03447) | 本文提出了一种无需训练的近似推测解码方法，通过预算化的最长前缀选择和受限的不匹配接受，有效重用目标贪心后缀，从而提升解码效率。 |
| [^331] | [Pseudorandom Streams within Diffusion Models Act as Learnable Inputs That Affect Generation Quality](https://arxiv.org/abs/2608.02575) | 本文发现扩散模型中的伪随机流若包含可学习结构，会被模型利用以降低损失，从而显著影响生成质量，且这种效应主要源于扩散噪声角色的可预测性。 |
| [^332] | [CENTILE: A Generative Telemetry Foundation Model for Quantile-Driven Resource Management](https://arxiv.org/abs/2608.01725) | 该论文提出CENTILE，一个面向网络和系统遥测的生成式基础模型，通过将异构遥测数据表示为具有不规则时间戳的事件流并进行预训练，实现了通用概率预测与决策感知的资源管理，克服了传统任务特定预测模型可扩展性和泛化性不足的问题。 |
| [^333] | [The Label Defines the Timescale: Trait-State Limits of Temporal-Aggregate Learning](https://arxiv.org/abs/2608.01587) | 该论文提出了高斯特质-状态框架，精确推导了从短观测窗口预测长时程标签的最小预测误差，揭示出稳定特质使个体间差异始终可预测，而个体内部的时间变异至多只能以与标签时间跨度成反比的比例被解释。 |
| [^334] | [Why Formal Monitors Fail: Attack Distribution Entropy as a Coverage Bound for LTL-Based LLM Agent Safety](https://arxiv.org/abs/2608.01388) | 论文证明了固定不变量FSA监控器对LLM智能体攻击的召回率上界由攻击分布的熵决定——低熵集中攻击可被有效覆盖，高熵分散攻击则任何可行规模的固定监控器均无法奏效——从而解释了同一监控器在不同模型架构上覆盖率差异巨大的现象，并在八个前沿LLM上验证了该理论。 |
| [^335] | [SAFE-Merge: Data-Free Continual Model Merging with General Knowledge Preservation](https://arxiv.org/abs/2608.01184) | SAFE-Merge是一个无数据持续模型合并框架，通过风险感知稀疏掩蔽安全地筛选参数更新以保护预训练通用知识，并利用掩蔽低秩恢复来补偿因掩蔽而丢失的任务信息。 |
| [^336] | [To Add Is Machine, To Delete Is Human: Measuring and Mitigating Deletion Avoidance in LLM Code Editing](https://arxiv.org/abs/2607.28887) | 该论文揭示了大语言模型在代码编辑中普遍存在“删除回避”现象——即使能定位到应删除的代码，模型也常以守卫或回退等“Guard-and-Go”方式保留本应删除的代码，使补丁虽能通过测试却损害代码可维护性，并提出了相应的测量与缓解方法。 |
| [^337] | [Proxy OPD: On-Policy Distillation with Transferable Relative Proxy Update for Large Language Models](https://arxiv.org/abs/2607.11505) | 提出Proxy OPD方法，以目标模型冻结的基础策略为参照来迁移奖励诱导的相对策略更新，避免不同基础策略间的差异干扰更新方向，从而实现专家模型的奖励改进在多个目标大模型间的高效低成本复用。 |
| [^338] | [The Spectral Structure of Latent Treatment Effects](https://arxiv.org/abs/2607.10926) | 本文证明SPO矩序列可由单个可观测算子生成，两个处理组矩阵商之差相似于潜在处理效应的对角矩阵，从而通过谱分解直接读出异质性处理效应（特征值）与目标-代理特征（左特征向量），实现了未观测混杂下的处理效应识别。 |
| [^339] | [Securing Autonomous Vehicle Systems via Twin-Aware Federated Reinforcement Learning](https://arxiv.org/abs/2607.08137) | 该论文提出了一种名为SecAggpp的防御框架，通过结合数字孪生技术、安全聚合、投毒防范和历史强化机制，保护安全攸关的自动驾驶联邦强化学习系统免受投毒攻击。 |
| [^340] | [What Does a Routing Oracle Measure Under Stochastic Decoding? Coupling, Scorer Choice, and Single-Commit Ceilings](https://arxiv.org/abs/2607.03436) | 本文揭示了LLM路由基准中的事后预言机在随机解码下混淆了“选对模型”与“多次尝试”两种收益，指出单次提交的上限是该查询最强模型的成功率，并量化了多次尝试带来的平均约0.4至5.1个百分点的额外收益。 |
| [^341] | [Multistage Defer Trees for Hybrid Interpretability: If at First You Can't Succeed, Tree Again](https://arxiv.org/abs/2606.30995) | 提出多阶段延迟树，通过一列稀疏决策树对大多数样本进行可解释预测，仅将少数困难样本延迟给后续树或黑盒模型，从而在匹配复杂树集成准确率的同时实现混合可解释性。 |
| [^342] | [RadarTwin: Scene-Specific mmWave Radar Simulation and Learning for Mobile Indoor Perception](https://arxiv.org/abs/2606.28396) | RadarTwin提出了一种可扩展的毫米波雷达仿真框架，可将现成的3D场景扫描和物体模型转化为真实的雷达特征，利用几何不完美的3D模型也能捕获跨视角判别性散射模式的洞察，无需预先录制目标物体的雷达数据即可实现室内物体识别。 |
| [^343] | [Analog Quantum Asynchronous Event-Based Graph Neural Network](https://arxiv.org/abs/2606.11000) | 提出QA-AEGNN框架，首次在中性原子量子计算机上实现异步事件图神经网络，通过将流式事件数据映射为囚禁原子阵列，并编程里德堡哈密顿量来模拟消息传递计算。 |
| [^344] | [Pointwise Complexity for Gaussian Fields: Upper Envelopes, Algorithmic Lower Bounds, and Separation](https://arxiv.org/abs/2606.07931) | 本文证明了方差感知的逐点优测度定理，为整个高斯场给出同时的高概率上包络，并结合交互式Fano/数据处理原理导出贝叶斯算法下界，实现了上、下复杂度界的分离。 |
| [^345] | [TrioPose: Native Triple-Stream Diffusion Transformers for Pose-Guided Text-to-Image Generation](https://arxiv.org/abs/2606.07053) | 本文提出TrioPose框架，通过三流姿态感知DiT将姿态作为独立模态处理，并利用可学习关系偏置掩码解决多人场景遮挡问题，显著提升了姿态引导文生图的质量与几何一致性。 |
| [^346] | [How abundant are good interpolators?](https://arxiv.org/abs/2606.06469) | 该论文在高维比例机制下，针对插值线性分类器集合建立了大偏差原理，表明几乎所有插值分类器在指数尺度上具有几乎相同的泛化性能，揭示了插值分类器泛化能力的集中现象。 |
| [^347] | [FederatedSkill: Federated Learning for Agentic Skill Evolution](https://arxiv.org/abs/2606.03143) | 提出FederatedSkill框架，以语义技能差异（结构化补丁）作为联邦通信的基本单元，在保护隐私的同时实现个性化、协作式的智能体技能演化。 |
| [^348] | [UFO: A Domain-Unification-Free Operator Framework for Generalized Operator Learning](https://arxiv.org/abs/2605.12700) | 该论文提出跨域算子学习（CDOL）原则与免域统一算子框架UFO，使不同域表征间的关系本身成为学习对象，其最小双域实例UFO-Phase通过动态相位调制耦合谱表征与空间表征，在PDE基准上有效解析不连续性引起的高频结构。 |
| [^349] | [Investigating How Post-Training Divides Work Across Model Layers](https://arxiv.org/abs/2605.07284) | 本文提出一种四格交叉诊断方法，量化后训练引入的后期层变化在多大程度上依赖于与基础模型早期层共同学到的上游计算，发现大的后期层效应不必然意味着强上游依赖——数学与代码等继续训练的交互近乎为零，而指令微调后代模型表现出更强的上游依赖。 |
| [^350] | [Dynamic Treatment on Networks](https://arxiv.org/abs/2605.06564) | 提出Q-Ising三阶段方法，将贝叶斯动态伊辛模型与离线强化学习相结合，在网络干扰下实现同时考虑干预对象与干预时机、并可量化不确定性和溢出效应的动态治疗分配策略。 |
| [^351] | [Consistent Geometric Deep Learning via Hilbert Bundles and Cellular Sheaves](https://arxiv.org/abs/2605.06395) | 该论文提出了 HilbNets——一种以希尔伯特丛的联络拉普拉斯算子作为卷积算子的新型卷积学习框架，可处理流形上可能无穷维的信号，并通过采样诱导的希尔伯特胞腔层使卷积运算得以实际实现。 |
| [^352] | [The Metagame of Interpretability and Meta-Attributions](https://arxiv.org/abs/2605.06295) | 提出“元博弈”框架，将特征的归因值视为特征间的合作博弈并计算其Shapley值，从而得到方向性元归因，使任意基于梯度或注意力的归因方法都能泛化到二阶交互效应，并证明了元归因之和恰好等于其所解释的一阶归因。 |
| [^353] | [CoMaR: Defending Specific Emitter Identification Against Label Noise and Targeted Poisoning via Physics-Preserving Contrastive Margin](https://arxiv.org/abs/2605.04721) | 该论文提出CoMaR框架，利用保物理的对比间隔机制，在缺乏干净验证数据且未知标签损坏率的情况下，使特定辐射源识别能够同时抵御非定向标签噪声和定向标签翻转投毒攻击。 |
| [^354] | [Finite-Sample Analysis of Elimination in Active Hypothesis Testing](https://arxiv.org/abs/2605.01039) | 本文提出一种消除增强的Track-and-Stop算法，通过逐步剪除劣势假设并重新分配感知资源，推导出期望停止时间的非渐近上界，证明假设消除在非主导项量级上带来有限样本增益，并用激进参数调节消除速度与置信度保证之间的权衡。 |
| [^355] | [Concurrent Criterion Validation of a Validity Screen for LLM Confidence Signals via Selective Prediction](https://arxiv.org/abs/2604.17716) | 本研究验证了一种将大语言模型置信度信号分为有效、不确定、无效三级的筛查方法，证明该分级能显著预测选择性预测性能（有效与无效模型间AUROC差异Cohen's d = 2.81，并解释47%的方差），表明该筛查对选择性预测具有重要实用价值。 |
| [^356] | [Late Fusion Neural Operators for Extrapolation Across Parameter Space in Partial Differential Equations](https://arxiv.org/abs/2604.16721) | 本文提出后期融合神经算子架构，通过将状态动力学学习与参数效应解耦，并结合神经算子与稀疏回归的结构化方式，显著提升了偏微分方程预测模型在训练分布外未见参数区间的外推性能，且该模块化框架可便捷扩展至FNO、CNO和DeepONet等多种神经算子。 |
| [^357] | [AdaExplore: Failure-Driven Adaptation and Diversity-Preserving Search for Efficient Kernel Generation](https://arxiv.org/abs/2604.16625) | 提出 AdaExplore 智能体框架，通过失败驱动的适应与保持多样性的搜索两个互补阶段，利用积累的执行反馈实现 Triton 内核代码生成的自我改进，无需额外微调或外部知识即可同时提升代码正确性与优化性能。 |
| [^358] | [How to sketch a learning algorithm](https://arxiv.org/abs/2604.07328) | 本文提出一种基于“稳定性”假设的高效数据删除方案，能够在深度学习中以仅比常规训练和推理慢 $\tilde{O}(\log(1/\delta)/\varepsilon^2)$ 倍的开销，快速预测删除任意训练数据子集后的模型行为。 |
| [^359] | [Tight Convergence Rates for Online Distributed Linear Estimation with Adversarial Measurements](https://arxiv.org/abs/2604.06282) | 本文在类零空间性质条件下，为存在对抗性测量与异步激活的在线分布式线性估计建立了紧致的非渐近收敛速率，并给出了精确恢复失败时仍可恢复 $\mathbb{E}[X]$ 投影分量的宽松条件。 |
| [^360] | [VLAAD: Learning Collision-Aware Representations from Driving Failures for Closed-Loop Autonomous Driving](https://arxiv.org/abs/2603.25946) | 提出VLAAD碰撞感知模块及CARLA-Collide大规模多模态数据集，通过从驾驶失败数据中学习碰撞感知表示，为端到端自动驾驶智能体提供额外输入以提升闭环驾驶性能。 |
| [^361] | [Adaptive Regime-Aware Stock Price Prediction Using Autoencoder-Gated Dual Node Transformers with Reinforcement Learning Control](https://arxiv.org/abs/2603.19136) | 本文提出一种由Soft Actor-Critic强化学习控制的自适应股票预测框架，利用自编码器重构误差检测异常市场状态，并通过分别针对稳定与事件驱动市场条件优化的双节点Transformer进行路由预测，从而提升不同市场环境下的预测鲁棒性。 |
| [^362] | [Decoding the Critique Mechanism in Large Reasoning Models](https://arxiv.org/abs/2603.16331) | 本研究通过在推理步骤中植入算术错误，发现大型推理模型具备一种“隐性批判能力”——即使错误在思维链中未被显式纠正，内部机制仍能检测错误并触发自我修正，最终得出正确答案。 |
| [^363] | [Sinkhorn-Drifting Generative Models](https://arxiv.org/abs/2603.12366) | 该论文建立了“漂移”生成动力学与Sinkhorn散度梯度流之间的理论联系，证明漂移可视为Sinkhorn散度梯度流的替代形式，从而解决了先前漂移公式中的可识别性缺口。 |
| [^364] | [Beyond performance-wise Client Contribution Evaluation in Federated Learning](https://arxiv.org/abs/2602.22470) | 本论文突破了仅用准确率、损失等性能指标评估联邦学习客户端贡献的局限，首次从鲁棒性、公平性和隐私等可信度维度评估客户端贡献，并采用轻量级留一法与最先进的GTG Shapley值近似进行量化。 |
| [^365] | [Adapting Actively on the Fly: Relevance-Guided Sequential with Latent Concepts for Geospatial Discovery](https://arxiv.org/abs/2602.17605) | 该论文提出了一个融合主动学习、在线适应与概念引导推理的统一地理空间发现框架，能够在标签稀疏有偏、预算有限的动态环境中策略性地发现高价值观测目标（如PFAS污染高风险区域）。 |
| [^366] | [Empirical Study of Observable Sets in Multiclass Quantum Classification](https://arxiv.org/abs/2602.08485) | 本论文通过实证研究比较了多类量子机器学习中基于可观测量期望值和基于参考态保真度两种分类准则的有效性，并系统考察了以泡利串集合和计算基投影集合作为可观测量的选择。 |
| [^367] | [SemPipes: Optimizable Semantic Data Operators for Tabular Machine Learning Pipelines](https://arxiv.org/abs/2602.05134) | SemPipes提出了一种新颖的编程模型，将可优化的LLM驱动语义数据算子以声明式方式集成到表格机器学习流水线中，使开发者既保留对流水线的控制权又能通过自然语言委托数据操作，同时解决了逐元组LLM调用成本过高和推理依赖外部服务的问题。 |
| [^368] | [Why Federated LoRA Fails under Data Heterogeneity](https://arxiv.org/abs/2602.01746) | 本文揭示了数据异构导致联邦LoRA性能退化的机理——其耦合双因子动态会放大客户端特定方向造成聚合更新失真，并据此提出FedLore，通过在AJIVE估计的共识低秩子空间内直接优化模型更新来规避双因子优化问题。 |
| [^369] | [Unrolled Neural Networks for Constrained Optimization](https://arxiv.org/abs/2601.17274) | 提出了一种约束对偶展开（CDU）框架，通过两个耦合的神经网络直接参数化原始与对偶迭代并借助逐层下降和上升约束诱导优化动力学，为约束优化提供了加速、可学习的对偶上升算法替代方案。 |
| [^370] | [StableTrack: Stabilizing Multi-Object Tracking on Low-Frequency Detections](https://arxiv.org/abs/2511.20418) | 提出StableTrack方法，通过两阶段匹配策略、基于边界框的新距离度量以及将视觉跟踪集成到卡尔曼滤波器中，实现了在低频检测条件下稳定且高质量的多目标跟踪。 |
| [^371] | [Likelihood-guided Regularization in Attention Based Models](https://arxiv.org/abs/2511.13221) | 本文提出了一种用于视觉Transformer的似然引导变分伊辛正则化框架，利用贝叶斯稀疏化技术对权重施加结构化稀疏性并动态剪枝冗余参数，实现了任务自适应的正则化，同时提升模型的泛化能力、效率和可解释性。 |
| [^372] | [KoALA: Certified Detection of Adaptive Adversarial Inputs via KL-L0 Label Agreement](https://arxiv.org/abs/2510.12752) | KoALA提出了一种轻量级的对抗样本检测方法，通过比较KL散度与L0相似度两个互补指标的类别预测是否一致来识别自适应对抗输入，并给出了在特征空间扰动和原型分离条件下的正确性形式化证明，且无需对抗训练或架构修改。 |
| [^373] | [A fast neural model for Bayesian mixed-effects regression](https://arxiv.org/abs/2510.07473) | 该论文提出了metabeta——一个用于贝叶斯混合效应回归的神经网络模型，通过神经后验估计将计算转移至预训练阶段，以远低于MCMC的时间成本实现了稳定且可比的参数估计性能。 |
| [^374] | [DeMuon: A Decentralized Muon for Matrix Optimization over Graphs](https://arxiv.org/abs/2510.01377) | 提出DeMuon算法，将Muon的谱范数更新与动量法和梯度追踪相结合，实现图上完全去中心化的随机矩阵优化，并在保留随机梯度噪声谱结构、避免额外矩阵维度因子的前提下，建立了平稳性误差 $\mathcal{O}(K^{-1/4})$ 的收敛速率及与拓扑无关的迭代复杂度保证。 |
| [^375] | [Dato: A Task-Based Programming Model for Dataflow Accelerators](https://arxiv.org/abs/2509.06794) | Dato是一种Python嵌入式、基于任务的编程模型，通过将数据通信和分片提升为一等类型构造，在保留细粒度控制能力的同时降低了开发开销，从而高效支持可重构数据流加速器的编程。 |
| [^376] | [RLGS: Reinforcement Learning-Based Adaptive Hyperparameter Tuning for Gaussian Splatting](https://arxiv.org/abs/2508.04078) | RLGS是一个即插即用的强化学习框架，通过轻量级策略模块自适应调优3D高斯泼溅的关键超参数，无需修改架构即可在多种3DGS变体和数据集上持续提升渲染质量。 |
| [^377] | [T-GRAB: A Synthetic Diagnostic Benchmark for Learning on Temporal Graphs](https://arxiv.org/abs/2507.10183) | 该论文提出了T-GRAB合成诊断基准，通过可控可解释的任务系统评估时序图神经网络捕捉周期性、延迟因果效应和长程依赖的能力，发现现有11种方法在泛化时间模式上存在根本性缺陷。 |
| [^378] | [Neural Measures for learning distributions of Random PDEs](https://arxiv.org/abs/2507.01687) | 该论文将生成式建模技术与物理信息神经网络（PINNs）相结合，提出了一种能够在保持预测精度的同时系统性控制和表示不确定性的方法，并在随机微分方程和随机偏微分方程上验证了其有效性。 |
| [^379] | [HeavyWater and SimplexWater: Distortion-Free LLM Watermarks for Low-Entropy Next-Token Predictions](https://arxiv.org/abs/2506.06409) | 本文提出了一种水印设计的优化框架，并据此开发了HeavyWater和SimplexWater两种无失真LLM水印，能够在低熵生成任务（如代码编写）中有效嵌入水印且不扭曲生成文本。 |
| [^380] | [LocalKMeans: Convergence of Lloyd's Algorithm with Distributed Local Iterations](https://arxiv.org/abs/2505.18420) | 提出了LocalKMeans算法，在多台机器上并行运行带本地迭代的Lloyd算法（仅每L次本地步骤同步一次）以处理分布式高斯混合聚类，并证明本地步骤的代价是需要更高的信噪比。 |
| [^381] | [Challenges and Limitations of GANs and Diffusion Models in Wearable Physiological Time Series Generation](https://arxiv.org/abs/2505.14206) | 本研究提出了一个与模态无关的评估框架，系统揭示了GAN与DDPM在可穿戴生理信号（ECG与EDA联合）合成中，在多模态性、长程时间依赖性和类别条件生成方面面临的挑战与局限性。 |
| [^382] | [Towards identifying possible fault-tolerant advantage of quantum linear system algorithms in terms of space, time and energy](https://arxiv.org/abs/2502.11239) | 该论文提出了一个连接算法资源估算、容错编译、硬件假设与能耗建模的综合评估框架，并以HHL算法为例估算出：容错超导量子设备要在运行时间上超越经典共轭梯度法需问题规模达N≈2^33.8，在能耗上超越则需N≈2^49.1。 |
| [^383] | [A Bias-Correction Decentralized Stochastic Gradient Algorithm with Momentum Acceleration](https://arxiv.org/abs/2501.19082) | 本文提出了一种带动量加速的去中心化随机梯度算法EDM，通过校正数据异构性引起的偏差并结合动量技术，消除了数据异构性的影响并显著提升了收敛性能。 |
| [^384] | [Multimodal Methods for Analyzing Learning and Training Environments: A Systematic Literature Review](https://arxiv.org/abs/2408.14491) | 该论文通过对122项研究的系统性文献综述，提出了一个涵盖从数据感知到反馈全流程的多模态学习分析（MMLA）自下而上框架与分类体系，为研究人员设计和开展多模态研究提供了指导。 |
| [^385] | [Operator Feature Neural Network for Symbolic Regression](https://arxiv.org/abs/2408.07719) | 本文提出算子特征神经网络（OF-Net），通过关注算子数学计算过程的固有特征而非将算子视为自然语言字符，实现了算子运算的特征提取与算子结构预测，在公开数据集上取得了更优的恢复率和较高的 $R^2$ 分数。 |
| [^386] | [Proper Dataset Valuation by Pointwise Mutual Information](https://arxiv.org/abs/2405.18253) | 本文提出了一个基于信息论的数据筛选方法评估框架，通过逐点互信息和Blackwell信息序将数据集质量定义为对真实模型参数的信息量，以避免古德哈特定律导致的度量失效问题。 |
| [^387] | [STONet: A Neural-Operator-Based Spatio-Temporal Forecasting Network for Weather Prediction](https://arxiv.org/abs/2204.08414) | 提出了 STONet，一种基于神经算子的时空天气预报框架，通过图核编码器从不规则观测中学习空间连续表示，并结合算子解码器实现对天气场在连续空间和灵活时间范围上的预测。 |
| [^388] | [PACE: Prompting and Augmentation for Calibrated Confidence Estimation with GPT-4 in Cloud Incident Root Cause Analysis.](http://arxiv.org/abs/2309.05833) | 本文提出了一种通过提示检索增强的大语言模型（LLM）来增强云事件根本原因分析工具中置信度估计的方法。 |
| [^389] | [Estimating and Incentivizing Imperfect-Knowledge Agents with Hidden Rewards.](http://arxiv.org/abs/2308.06717) | 本文研究了一个自私学习代理和学习委托人之间的重复对自选游戏，探索如何估计和激励具有隐藏奖励的不完全知识代理。 |

# 详细

[^1]: BanDiT：一次剪枝冻结的扩散Transformer以适应任意预算

    BanDiT: Pruning Frozen Diffusion Transformers Once for Any Budget

    [https://arxiv.org/abs/2612.25139](https://arxiv.org/abs/2612.25139)

    BanDiT通过对网络组件按重要性排序，使冻结的预训练扩散Transformer只需一次剪枝即可支持任意稀疏度预算，并仅用0.9%参数的稀疏度条件适配器恢复质量，在移除40%计算量时仍保持接近稠密模型的生成效果。

    

    扩散Transformer（DiTs）由于在每个采样步骤都需要评估一个庞大的网络，因而产生高昂的推理成本。剪枝可以降低这一成本，但现有方法要么需要针对每个目标稀疏度分别修正预训练权重，要么需要训练网络本身以支持多种稀疏度。我们提出了BanDiT（预算自适应嵌套DiT），它在保持权重冻结的同时使预训练的DiT具备弹性。BanDiT根据网络各组件对生成样本（即采样轨迹终点）的影响对其进行重要性排序，并通过优先移除排名最低的单元来获得任意稀疏度。因此，每个稀疏度都由同一套权重提供服务，且可以在不同采样步骤之间动态变化。为了恢复剪枝造成的质量损失，我们训练了一个仅占0.9%参数的小型适配器，该适配器以当前稀疏度为条件。在ImageNet 256x256上，单个冻结的DiT-XL/2在移除40%计算量的情况下仍能达到接近稠密模型的质量。

    arXiv:2612.25139v1 Announce Type: cross  Abstract: Diffusion Transformers (DiTs) incur high inference costs by evaluating a large network at every sampling step. Pruning reduces this cost, but existing methods either correct the pretrained weights separately for each target sparsity, or train the network itself to support several sparsities. We propose BanDiT (Budget-adaptive nested DiT), which makes a pretrained DiT elastic while keeping its weights frozen. BanDiT ranks the components of the network by their effect on the generated sample, the endpoint of the sampling trajectory, and obtains any sparsity by removing the lowest-ranked units first. Every sparsity is thus served by the same weights, and can change from one sampling step to the next. To recover the quality lost to pruning, we train a small adapter with 0.9% of the parameters, conditioned on the current sparsity. On ImageNet 256x256, a single frozen DiT-XL/2 with 40% of its compute removed reaches near-dense quality and ou
    
[^2]: 径迹与场地训练：高亮度LHC条件下基于机器学习的径迹查找器基准测试

    Training for Track & Field: A Benchmark of Machine-Learning-Based Track Finders in High-Luminosity LHC Conditions

    [https://arxiv.org/abs/2612.25133](https://arxiv.org/abs/2612.25133)

    该研究首次在高亮度LHC环境（pileup为200）下用统一评估标准对机器学习径迹查找器（GNN、Transformer、MaskFormer等）与传统组合卡尔曼滤波（CKF）方法的常规径迹重建性能进行基准比较，并通过探索37种配置选出三种代表性MaskFormer在高pileup条件下训练。

    

    机器学习（ML）径迹查找器为重建多种奇异和非常规径迹特征提供了一个有前景的方向。这首先需要了解它们在重建常规径迹这一较简单任务上的表现，但已发表的结果使用了不同的数据集、粒子选择标准和匹配径迹的定义。我们在pileup（堆叠事件数）为200的模拟顶夸克对事件上，采用统一的评估标准，将图神经网络（GNN）和transformer径迹查找器与开放的ColliderML数据集中的组合卡尔曼滤波（CKF）径迹进行比较。我们首先确定了哪些已发表的模型能够开箱即用地扩展到这种高亮度环境。为了提升性能，我们随后在pileup为0的条件下探索了37种配置，涵盖基于图的模型、对象凝聚、分箱径迹参数、MaskFormer等方法。我们选出了三个具有代表性的MaskFormer，并在pileup为200的条件下对其进行训练。

    arXiv:2612.25133v1 Announce Type: cross  Abstract: Machine learning (ML) track-finders present a promising direction for reconstructing multiple exotic and unconventional track signatures, with one approach. This first requires knowing how well they perform the simpler task of reconstructing conventional tracks, but published results use different datasets, particle selections and definitions of a matched track. We compare graph neural network (GNN) and transformer track-finders with the combinatorial Kalman filter (CKF) tracks of the open ColliderML dataset, on simulated top-quark pair events at a pileup of 200, with one common evaluation. We first establish which published models scale to this high-luminosity environment out of the box. To improve performance, we then explore 37 configurations at a pileup of 0, across graph-based models, object condensation, binned track parameters, MaskFormers and others. We select three representative MaskFormers and train them at a pileup of 200. 
    
[^3]: NeoGFM：一种用于节点和链接任务的先验拟合图基础模型

    NeoGFM: A Prior-Fitted Graph Foundation Model for Node and Link Tasks

    [https://arxiv.org/abs/2612.25112](https://arxiv.org/abs/2612.25112)

    NeoGFM是一种基于transformer、采用邻居注意力机制并在合成图先验上预训练的图基础模型，通过通用的图先验生成方案捕捉节点特征、目标与拓扑间的复杂交互，有效支持节点和链接任务，并在41个真实数据集上表现优异。

    

    图自然地表示着各种现实世界中的关联数据。许多图问题可以映射为节点和边上的预测任务。经典的算法方法和监督机器学习模型（如图神经网络）已被用于解决此类问题。然而，它们往往表现不佳、受表达能力瓶颈的限制，或者需要最终用户具备大量专业知识。先验数据拟合网络在表格数据上的最新进展已经彻底改变了这一类似模态上的分类和回归任务。在本文中，我们提出了NeoGFM。它是一个基于transformer的模型，采用邻居注意力机制，在合成图先验上进行训练，支持节点和链接任务。我们引入了一种通用的图先验生成方案，可以创建节点特征、目标和拓扑之间具有复杂交互的多样化图。我们在41个真实世界数据集上，使用全面的评估协议，与经典方法、图神经网络等方法进行了基准测试。

    arXiv:2612.25112v1 Announce Type: new  Abstract: Graphs naturally represent a variety of real-world connected data. Many graph problems map to predictive tasks on nodes and edges. Classical algorithmic methods and supervised machine learning models such as graph neural networks have been used to solve such problems. However, they often underperform, are bottlenecked by expressiveness, or require significant end-user expertise. Recent advances in prior-data fitted networks on tabular data have revolutionized classification and regression on this similar modality. In this paper, we introduce NeoGFM. It is a transformer-based model with neighbour attention trained on synthetic graph prior that support node and link tasks. We introduce a general graph prior generating scheme that creates diverse graphs with complex interactions between node features, targets and topology. We benchmark on 41 real-world datasets using comprehensive evaluation protocols, against classical methods, graph neura
    
[^4]: 分词器选择与小语言模型中AdamW–SGD差距的测量

    Tokenizer Choice and the Measured AdamW--SGD Gap in Small Language Models

    [https://arxiv.org/abs/2612.25092](https://arxiv.org/abs/2612.25092)

    本文发现分词器的选择会显著改变小语言模型中测得的SGD与AdamW验证损失差距：在稀有词元目标上，标准BPE的差距比Shifted和无边界BPE变体更大，但在整体验证集上两种变体的平均差距反而更高。

    

    分词频率不平衡被认为是AdamW在语言建模中优于SGD的原因之一。我们研究了分词器的选择如何改变在TinyStories和WikiText-103上训练的小型GPT-2模型中测得的SGD减AdamW验证损失差距。若将稀有词元定义为词表的固定比例，会选中差异极大的词元出现次数份额。因此，我们改用五个关于分配给稀有词元类型的训练词元出现份额的常见限制。在10,000步时，标准BPE在每一个限制下都比Shifted BPE和无边界BPE表现出更大的稀有目标差距，该结果在两个语料库以及全部三个随机种子上均成立。在TinyStories上1%限制处，每个选定目标的差距分别为2.00、0.44和0.47 nats。然而，在该训练步数下，两种变体在整体验证集上的平均每目标差距反而更大。在TinyStories中被一个分词器标记为稀有而被另一个分词器标记为频繁的片段上，每个源字节的较大差距与将该片段视为更稀有的分词器相关（原文摘要在此处截断）。

    arXiv:2612.25092v1 Announce Type: cross  Abstract: Token-frequency imbalance is one proposed reason AdamW outperforms SGD in language modeling. We examine how tokenizer choice changes the measured SGD-minus-AdamW validation-loss gap in a small GPT-2 model on TinyStories and WikiText-103. Defining rare tokens as a fixed fraction of the vocabulary selects very different shares of token occurrences. We instead use five common limits on the share of training-token occurrences assigned to rare types. At 10,000 steps, Standard BPE has larger rare-target gaps than Shifted and boundary-free BPE at every limit, on both corpora and in all three seeds. At the 1\% limit on TinyStories, the gaps are 2.00, 0.44, and 0.47 nats per selected target, respectively. Both variants nevertheless have larger mean whole-validation per-target gaps at this horizon. On TinyStories spans labeled rare by one tokenizer but frequent by another, the larger gap per source byte is associated with the tokenizer using rar
    
[^5]: 缩减尺度下受CA3启发的脉冲神经网络中的模式存储与检索

    Pattern Storage and Retrieval in CA3-Inspired Spiking Neural Networks at Reduced Scales

    [https://arxiv.org/abs/2612.25084](https://arxiv.org/abs/2612.25084)

    该论文提出对静息活动、放电频率和记忆进行联合优化来调节网络参数，并系统研究了CA3启发的脉冲神经网络在缩减至1:100、1:1,000和1:10,000尺度下联想记忆与模式补全功能的保持情况。

    

    理解生物神经回路中哪些特征对于稳定的记忆存储和模式补全是必要的，可以为自适应且高能效的人工神经网络设计提供指导。海马CA3区被认为通过循环兴奋、抑制性调控和突触可塑性来支持联想记忆。尽管全尺度的CA3模型已经展现出稳健的细胞组件形成与检索能力，但这些功能在受到严格规模和连接约束的高度缩减网络中是否依然存在，目前尚不清楚。我们研究了包含三种细胞类型、分别按1:100、1:1,000和1:10,000的尺度因子缩减的CA3启发脉冲神经网络中的联想记忆和模式补全，并将其与包含84,053个神经元的全尺度模型进行比较。我们提出了对静息活动、放电频率和记忆的联合优化方法，并用它来调节网络参数。我们评估了检索（摘要在此处截断，内容不完整）。

    arXiv:2612.25084v1 Announce Type: cross  Abstract: Understanding which features of biological neural circuits are needed for stable memory storage and pattern completion can guide the design of adaptive and energy-efficient artificial neural networks. The hippocampal CA3 region is believed to support associative memory through recurrent excitation, inhibitory regulation, and synaptic plasticity. Although full-scale CA3 models have demonstrated robust cell-assembly formation and retrieval, whether these functions persist in highly reduced networks with severe size and connectivity constraints remains unclear. We investigate associative memory and pattern completion in CA3-inspired spiking neural networks with three cell types, reduced by scale factors of 1:100, 1:1,000 and 1:10,000 and compare them with a full-scale model of 84,053 neurons. We propose a joint optimization of resting activity, firing rates and memory, and use it to tune the network parameters. We evaluate retrieval with 
    
[^6]: 面向上下文马尔可夫决策过程（cMDP）中上下文估计的新近性衰减优先化方法

    Recency Decayed Prioritization for Context Estimation in Contextual MDPs

    [https://arxiv.org/abs/2612.25083](https://arxiv.org/abs/2612.25083)

    本文提出一种新近性衰减的经验优先化方法，依据转移难度等信息量指标降低训练缓冲区中过时经验的采样权重，从而更高效地训练上下文估计器，提升上下文MDP策略在部署时的表现。

    

    将强化学习策略部署到真实世界中，需要适应其动态随外部条件变化的环境。我们使用上下文马尔可夫决策过程（cMDP）框架对这一问题建模，其中一族环境由一个在部署时不可观测的低维上下文进行索引。标准方法是将一个在训练时可访问真实上下文的“通用策略”与一个从观测到的状态-动作历史中推断上下文的上下文估计器相结合。该估计器在一个经验缓冲区上进行训练，而该缓冲区由逐渐更加精确的估计器在多轮迭代中填充，因此早期收集的转移数据所来自的状态-动作分布与部署时遇到的分布相距甚远；如果均匀地采样该缓冲区，就会把估计器有限的学习容量浪费在过时的数据上。相反，我们根据两种互补的信息量标准对经验进行优先级排序：转移的难度，m……（原文摘要在此处截断）

    arXiv:2612.25083v1 Announce Type: new  Abstract: Deploying reinforcement learning policies in the real world requires adapting to environments whose dynamics vary with external conditions. We model this using the contextual Markov Decision Process (cMDP) framework, in which a family of environments is indexed by a low-dimensional context that is unobserved at deployment. The standard approach pairs a ``universal policy", trained with access to the true context, with a context estimator that infers the context from the observed state-action history. The estimator is trained on a buffer filled over several rounds by progressively more accurate estimators, so transitions collected early are drawn from a state-action distribution far from the one encountered at deployment; sampling the buffer uniformly therefore spends the limited capacity of the estimator on stale data. We instead prioritize experiences, along two complementary notions of informativeness: the difficulty of a transition, m
    
[^7]: 多尺度科学机器学习需要尺度分辨的评估与设计

    Multiscale Scientific Machine Learning Needs Scale-Resolved Evaluation and Design

    [https://arxiv.org/abs/2612.25079](https://arxiv.org/abs/2612.25079)

    该论文指出多尺度科学机器学习需要尺度分辨的评估与设计：传统聚合指标（如RMSE）会按能量折减弱频带的误差，作者提出基于滤波器组分解的评估协议，并以频带平衡一致性误差（BB-CE）作为核心指标来揭示各尺度上的模型表现。

    

    科学机器学习常常对多尺度系统进行建模，这些系统的变化跨越许多相互作用的时间尺度。然而，此类系统的机器学习模型却通常使用聚合分数进行比较，主要是均方根误差（RMSE）和结构相似性指数度量（SSIM）。我们认为，多尺度科学机器学习需要尺度分辨的评估和尺度感知的设计。归一化RMSE的平方恰好是各频带误差的能量加权平均值，因此弱频带的误差会按其能量比例被折减，且单一分数将幅值误差与时间误差合并在一起。我们提出了一种协议：使用滤波器组对场进行分解（其各频带之和精确等于原场），并为每个频带报告幅值比、相关性和一致性误差，最终汇总为频带平衡一致性误差（Band-Balanced Concordance Error, BB-CE）。在两个具有已知结论的合成系统上，聚合分数会遗漏……（原文摘要在此处截断）

    arXiv:2612.25079v1 Announce Type: new  Abstract: Scientific machine learning often models multiscale systems, whose variability spans many interacting time scales. Machine-learning models of such systems are nevertheless compared with aggregate scores, chiefly the root-mean-square error (RMSE) and the Structural Similarity Index Measure (SSIM). We argue that multiscale scientific machine learning requires scale-resolved evaluation and scale-aware design. The squared normalized RMSE is exactly an energy-weighted average of the errors in each band, so weak-band errors are discounted in proportion to their energy, and a single score merges amplitude and timing errors. We propose a protocol that decomposes the field with a filter bank whose bands sum exactly to the field and reports, for each band, the amplitude ratio, correlation and concordance error, summarized by a band-balanced concordance error (BB-CE). On two synthetic systems with known verdicts, aggregate scores leave failures in 
    
[^8]: 估计训练数据附近及之外的LLM服务推理延迟

    Estimating LLM Serving Latency Near and Beyond the Training Data

    [https://arxiv.org/abs/2612.25078](https://arxiv.org/abs/2612.25078)

    该论文提出了一种基于roofline上界加学习修正的方法来估计LLM服务延迟（TPOT），揭示了当GPU、模型或部署配置偏离训练数据时估计误差会显著增大，且仅靠已有基准数据训练的修正会系统性高估延迟，而在目标GPU上进行一次实测即可大幅提升估计精度。

    

    摘要（arXiv:2612.25078v1，公告类型：cross）：为大型语言模型（LLM）选择服务硬件时，需要对未经实测的GPU和模型进行延迟估计。在本工作中，我们研究了当GPU、模型或部署配置偏离训练数据时，此类估计误差如何变化，以及在目标GPU上进行一次实测能在多大程度上改善估计效果。我们通过基于公开规格计算的roofline（屋顶线）上界，并结合对它的学习修正来预测每输出token的时间（TPOT）。我们从公开的InferenceX基准测试的3,286次运行中留出了部分GPU、GPU系列、模型和注意力设计作为未见数据。随后，我们在自己于11块GPU上测得的五批数据上对方法进行盲测，并将其发布为ServeRoofline-Bench。在接近训练数据的范围内，学习方法的中位TPOT误差为11.7%至12.4%，而roofline上界的误差为68.5%。在我们的测试运行中，仅用InferenceX训练的修正方法在大约十分之九的运行中高估了延迟。（摘要原文在此处被截断）

    arXiv:2612.25078v1 Announce Type: cross  Abstract: Choosing hardware for serving a large language model (LLM) requires latency estimates for GPUs and models that have not been measured. In this work, we investigate how the error of such estimates changes when the GPU, the model, or the deployment's configuration differs from the training data, and how much one measured run on the target GPU improves them. We predict time per output token (TPOT) with a roofline bound computed from public specifications and with learned corrections to it. We hold out GPUs, GPU families, models, and attention designs from 3,286 runs of the public InferenceX benchmark. We then test the methods blind on five batches of our own measurements on eleven GPUs, released as ServeRoofline-Bench. Near the training data, the learned methods have median TPOT errors of 11.7 to 12.4%, against 68.5% for the bound. On our runs, corrections trained on InferenceX alone overestimate latency on about nine runs in ten. Most In
    
[^9]: Theta：神经网络的基座模型

    Theta: A Foundation Model of Neural Networks

    [https://arxiv.org/abs/2612.25075](https://arxiv.org/abs/2612.25075)

    Theta是首个以神经网络权重本身为学习对象的基座模型，通过在来自5万个开放权重模型的1700亿个权重token上预训练Transformer自编码器，可将任意网络权重2倍压缩到可微潜空间，并开箱即用地支持嵌入、重建精调与潜空间优化能力。

    

    当今的神经网络从文本、图像或代码中学习。我们提出了Theta，一个直接从神经网络本身学习的基座模型，它通过直接编码和解码神经网络的权重来进行学习。Theta是一系列Transformer自编码器（参数量分别为2亿、10亿和30亿），每个模型均在来自50,000个开放权重模型的1700亿个权重token上进行无标签预训练，这些模型是我们从Hugging Face上超过320万个模型的资源池中精心筛选而来。Theta可将任意网络的权重压缩至2倍，映射到一个平滑、可微分的潜空间中，并能将潜变量解码回功能完好的权重。尽管Theta仅以重建目标进行预训练，它开箱即用地展现出多项能力：（i）嵌入，（ii）重建与精调，以及（iii）潜空间优化。更大的Theta模型在大多数任务上表现更优，且在同等计算量下，更大的模型比更多的训练token带来更多收益。

    arXiv:2612.25075v1 Announce Type: cross  Abstract: Today's neural networks learn from text, images, or code. We introduce Theta, a foundation model that learns from neural networks themselves by encoding and decoding their weights directly. Theta is a family of transformer autoencoders (200M, 1B, and 3B parameters), each pretrained without labels on 170B weight tokens from 50,000 open-weight models, which we curate from a pool of more than 3.2 million models on Hugging Face. It compresses the weights of an arbitrary network 2x into a smooth, differentiable latent space and decodes latents back into functional weights. Although Theta is only pretrained with a reconstruction objective, it shows several capabilities out of the box: (i) Embedding, (ii) Reconstruction and refinement, and (iii) Latent optimization. Larger Theta models are better on most tasks, and at equal compute a larger model helps more than more training tokens.
    
[^10]: AnchorOpt：智能体框架（Agent Harness）中的结构化运行时优化

    AnchorOpt: Structured Runtime Optimization in Agent Harnesses

    [https://arxiv.org/abs/2612.25069](https://arxiv.org/abs/2612.25069)

    AnchorOpt 提出一种结构化运行时优化框架，通过从残余失败中反向定位关键决策、在运行时边界约束下搜索局部策略并在搜索停滞时扩展信号表示、最终按顺序安装控制器，将智能体框架中耦合的运行时控制问题分解为可处理的局部决策。

    

    智能体框架管理着围绕语言模型的关键运行时决策，包括工具调用、持久状态修改和错误恢复。联合优化这些决策极具挑战性：干预位置的确定决定了可观测和可执行的内容，信号与策略必须协同设计，且局部修改会通过下游轨迹相互影响。我们提出 AnchorOpt，这是一个结构化运行时优化框架，它将这一耦合的运行时控制问题分解为固定智能体循环内可处理的局部决策。首先，反向定位从残余失败中识别出关键决策，同时运行时边界约束了可观测信号和可行干预。其次，优化器在可用信号下搜索局部策略，并在搜索停滞时扩展信号表示。第三，被接受的控制器按顺序安装，并对残余失败进行重新挖掘（摘要原文在此处截断）。

    arXiv:2612.25069v1 Announce Type: new  Abstract: Agent harnesses govern consequential runtime decisions around language models, including tool invocation, persistent-state modification, and error recovery. Optimizing these decisions jointly is challenging: intervention placement determines what can be observed and executed, signals and policies must be designed together, and local modifications interact through downstream trajectories. We introduce AnchorOpt, a structured runtime optimization framework that decomposes this coupled runtime-control problem into tractable local decisions within a fixed agent loop. First, backward localization identifies consequential decisions from residual failures, while runtime boundaries constrain observable signals and feasible interventions. Second, the optimizer searches for local policies under available signals and expands the signal representation when search stalls. Third, accepted controllers are installed sequentially, with residuals re-mined
    
[^11]: 用于网络攻击检测与缓解的多智能体零信任框架

    Multi-Agent Zero Trust Framework for Cyber Attacks Detection and Mitigation

    [https://arxiv.org/abs/2612.25038](https://arxiv.org/abs/2612.25038)

    本文在 Agentic-ZTA 框架基础上提出一种基于检索增强生成（RAG）的多智能体零信任架构，由中央策略引擎协调多个 LLM 智能体持续监控活动会话并融合风险评估，实现对身份验证后网络攻击的持续检测与自主威胁缓解。

    

    零信任架构（ZTA）要求对用户、设备和活动会话进行持续验证，以实施最小权限访问。然而，大多数现有的访问控制方法仅在初始授权时评估信任，使得活动会话容易遭受身份验证之后的网络攻击，例如设备态势漂移、凭据克隆、内部人员命令注入和传感器遥测数据伪造。在我们先前提出的 Agentic-ZTA 框架基础上，本文提出了一种基于检索增强生成（RAG）的多智能体架构，用于持续的网络攻击检测与自主威胁缓解。中央策略引擎（PE）智能体负责协调专门的核心与辅助 LLM 智能体，这些智能体持续监控实时会话遥测数据，检索相关的安全策略、系统日志和网络威胁情报（CTI），并通过置信度加权信任算法融合风险评估，从而触发自动化遏制。

    arXiv:2612.25038v1 Announce Type: cross  Abstract: Zero Trust Architecture (ZTA) requires continuous verification of users, devices, and active sessions to enforce least-privilege access. However, most existing access control approaches evaluate trust only at initial authorization, leaving active sessions vulnerable to post-authentication cyber attacks such as device posture drift, credential cloning, insider command injection, and sensor telemetry fabrication. Extending our prior Agentic-ZTA framework, this paper presents a Retrieval-Augmented Generation (RAG) grounded multi-agent architecture for continuous cyber attack detection and autonomous threat mitigation. A central Policy Engine (PE) agent orchestrates specialized core and supporting LLM agents that continuously monitor live session telemetry, retrieve relevant security policies, system logs, and cyber threat intelligence (CTI), and fuse risk assessments through a confidence-weighted trust algorithm to trigger automated conta
    
[^12]: Agnosia：无需微调即可从视觉语言模型中移除有害视觉概念

    Agnosia: Removing Harmful Visual Concepts from VLMs without Fine-tuning

    [https://arxiv.org/abs/2612.25035](https://arxiv.org/abs/2612.25035)

    Agnosia提出了一种无需微调的方法，仅通过两步编辑视觉编码器，就能从视觉语言模型中彻底移除有害视觉概念，使攻击者难以通过越狱提示诱导出这些内容。

    

    对齐训练使视觉语言模型（VLM）能够拒绝关于有害视觉概念（如武器或血腥内容）的请求。然而，这些模型仍然能够识别这些概念，因此越狱提示词可以使它们在模型响应中重新出现。本文表明，某些视觉概念可以直接在视觉编码器中被移除，使攻击者更难以诱导出这些概念。我们提出了Agnosia，这是一种无需微调的方法，仅通过编辑视觉编码器来移除有害概念。Agnosia分两步工作：首先，它从传递给语言模型的视觉特征中移除有害的文本定义方向，同时保留其他视觉信息；其次，它通过使每个有害概念的平均特征与其他图像的平均特征相等，来削弱视觉编码器内部残留的概念信号。在从4B到32B参数的七个视觉语言模型上，Agnosia能够更彻底地移除有害概念。

    arXiv:2612.25035v1 Announce Type: cross  Abstract: Alignment training lets vision-language models (VLMs) refuse requests about harmful visual concepts, such as weapons or gore. However, these models can still recognize the concepts, so jailbreak prompts can make them resurface in the model's responses. In this paper, we show that some visual concepts can be removed directly in the vision encoder, making them much harder for an attacker to elicit. We propose Agnosia, a fine-tuning-free method that removes harmful concepts by editing only the vision encoder. Agnosia works in two steps. First, it removes harmful text-defined directions from the visual features passed to the language model while preserving other visual information. Second, it weakens the concept signals that remain inside the vision encoder by making the average features of each harmful concept equal to those of other images. Across seven VLMs ranging from 4B to 32B parameters, Agnosia removes harmful concepts more thoroug
    
[^13]: 继电器还是配重？隐藏单元与注意力头消融的下游响应

    Relay or Counterweight? Downstream Responses to Hidden-Unit and Attention-Head Ablation

    [https://arxiv.org/abs/2612.25014](https://arxiv.org/abs/2612.25014)

    该预注册研究发现，消融后表现出的“自修复”取决于训练机制：共享噪声（如共享 dropout）诱导下游单元形成对抗性的“配重”式补偿，而独立噪声产生“继电器”式直传，且惩罚敏感性之和与惩罚差异可分别诱导对抗与合作两种耦合方式。

    

    训练是如何产生消融实验所揭示的表观自修复耦合的？我们报告了在测试前预先冻结的早期协议下做出的全部42项预测，其中包括16项被标记为失败的预测。对于直接效应 $d$ 和下游响应 $r$，平方误差补偿为 κ=-(2E[dr]+E[r²])/E[d²]，对于单位增益的继电器该值为 -3。沿 $d$ 方向的对抗可能增加总平方位移。在双路径网络中，共享 dropout 和乘性高斯噪声各自给出了 9/10 的配重，而独立抽样则为 0/10（全部为继电器）。这一对比在事后修正偏向继电器的单元选择后依然成立。第二项预注册研究分离了共享、初始化和惩罚的作用。在具有线性分支且无噪声的情况下，惩罚敏感性之和产生了对抗（10/10）。加入差异惩罚后在相当的拟合水平上逆转了这一结果（10/10）。在共享噪声下，在固定函数的前提下均衡初始分配则有利于合作（10/（原文摘要在此处截断）

    arXiv:2612.25014v1 Announce Type: cross  Abstract: How does training produce the coupling that ablation reveals as apparent self-repair? We report all 42 predictions from dated protocols frozen before testing, including 16 marked failed. For direct effect $d$ and downstream response $r$, squared-error compensation is $\kappa=-(2E[dr]+E[r^2])/E[d^2]$, giving $-3$ for a unit-gain relay. Opposition along $d$ can increase total squared displacement. In two-path networks, shared dropout and multiplicative Gaussian noise each gave 9/10 counterweights vs 0/10 (all relays) with independent draws. This contrast survived post hoc correction of relay-biased unit selection. A second preregistered study separated sharing, initialization and penalty. With a linear branch and no noise, penalizing summed sensitivities produced opposition (10/10). Adding a difference penalty reversed it at comparable fit (10/10). With shared noise, equalizing the initial split at fixed function favored cooperation (10/
    
[^14]: 视觉-语言模型能否遵循建筑图纸中的引用链接？一个基于锚定链接的基准测试

    Can Vision-Language Models Follow the References in Architectural Drawings? A Benchmark of Grounded Links

    [https://arxiv.org/abs/2612.24993](https://arxiv.org/abs/2612.24993)

    本文提出了首个以两端锚定框对建筑图纸中引用链接（尺寸标注、构件编号、引出详图气泡等）进行评分的基准（含CAD、PDF与合成三层共46,445个五类链接），结果显示开源视觉-语言模型在整图零样本设置下近乎完全失败，而检测器加阅读器管线在引出标注任务上显著超越GPT-5.5。

    

    图纸集是通过遵循链接来阅读的：尺寸标注给出两个构件之间的距离，编号命名一扇门，引出气泡则打开另一张图纸上的详图。目前没有任何图纸基准以两端均有边界框的方式对这类链接进行评分，我们提出了这样一个基准。链接通过规则从源文件中推导得出，涵盖CAD层（中国公制平面图）和PDF层（美国投标图集），且仅当通过打印数值、编号宽度或被引用图纸的客观检验后才予以保留；一个合成层则添加了构造上已知的链接，共计46,445个五种类型的链接。我们的目标不是打败前沿模型，而是将其与可在本地部署的开源权重系统进行对比测量，因为许多图纸是保密的，有些可能不允许离开本地环境。在整个图像上进行零样本提示的开源视觉-语言模型均告失败（CAD链接上最高仅0.04，引出标注上最高0.25）。在带文本层的PDF引出标注源上，检测器加阅读器管线（0.88）以0.44 [0.15, 0.57]的优势超越GPT-5.5，并且不……（摘要原文在此处截断）

    arXiv:2612.24993v1 Announce Type: cross  Abstract: Drawing sets are read by following links: a dimension gives the distance between two elements, a code names a door, a callout bubble opens a detail on another sheet. No drawing benchmark scores such links with boxes at both ends. We present one. Links are derived by rules from source files, on a CAD tier (Chinese metric plans) and a PDF tier (US bid sets), and kept only if they pass an objective test of the printed value, code width or referenced sheet; a synthetic tier adds links known by construction: 46,445 links of five types. We do not aim to beat the frontier model; we measure it against open-weight systems that run on-premise, since many drawings are confidential and some may not leave the premises. Open VLMs prompted zero-shot on the whole image fail (at most 0.04 on CAD links, 0.25 on callouts). On callout sources of PDFs with a text layer, a detector-plus-reader pipeline (0.88) beats GPT-5.5 by 0.44 [0.15, 0.57] and is not se
    
[^15]: 权重空间上下文强化学习

    Weight-Space In-Context Reinforcement Learning

    [https://arxiv.org/abs/2612.24990](https://arxiv.org/abs/2612.24990)

    该论文提出权重空间上下文强化学习，让冻结的经验编码器将原始交互历史直接映射为轻量级MLP策略的参数，使策略能够在权重空间中独立执行多步动作而无需每步调用序列模型，并在135个未见连续控制任务上超越了Action-DPT等基线方法。

    

    监督式上下文强化学习（ICRL）智能体——例如算法蒸馏（AD）、决策预训练Transformer（DPT）和循环算法蒸馏（RAD）——在每个控制步骤都要调用序列模型，即使连续的动作依赖于相同的任务信息。我们探讨这样一个问题：当一个纯粹基于离线动作轨迹训练的上下文模型在权重空间中生成一个可执行的策略而非单个动作时会发生什么，以及该策略在两次刷新之间能够独立运行多长时间。在权重空间上下文强化学习中，一个冻结的经验编码器将原始交互历史映射到轻量级原生MLP策略的参数中——该方法统一了Folded Concat、Foldable FiLM和残差全权重线性超网络，且无需评论家网络或保存的教师权重。在三个连续控制环境套件的135个密封未见任务上（5个元随机种子），Periodic FiLM优于匹配的Action-DPT，同时（摘要在此处截断）……

    arXiv:2612.24990v1 Announce Type: new  Abstract: Supervised in-context reinforcement learning (ICRL) agents--such as Algorithm Distillation (AD), Decision-Pretrained Transformers (DPT), and Recurrent Algorithm Distillation (RAD)--invoke a sequence model at every control step, even when consecutive actions rely on the same task information. We ask what happens when a context model trained purely on offline action trajectories produces an executable policy in weight space rather than a single action, and how long that policy can act independently between refreshes. In Weight-Space In-Context Reinforcement Learning, a frozen experience encoder maps raw interaction history (s,a,r) into the parameters of a lightweight native MLP policy--unifying Folded Concat, Foldable FiLM, and Residual Full-Weight Linear Hypernetworks without critics or saved teacher weights. Across 135 sealed unseen tasks in three continuous-control suites (5 meta-seeds), Periodic FiLM outperforms matched Action-DPT whil
    
[^16]: Dobrushin相依条件下VC类的一致收敛性

    Uniform Convergence for VC Classes under Dobrushin Dependence

    [https://arxiv.org/abs/2612.24970](https://arxiv.org/abs/2612.24970)

    本文证明了Dobrushin相依样本下VC类的一致大数定律，给出了依赖全变差影响矩阵最大行和 $a<1$ 的统一误差界，回答了Dagan等人关于0-1损失的问题，并通过beta-Bernoulli模型证明因子 $(1-a)^{-1/2}$ 是最优的。

    

    我们证明了从单个相依样本出发进行二分类的一致大数定律。假设 $m$ 个观测值具有相同的边缘分布，且其全变差影响矩阵的最大行和为 $a<1$。对于VC维为 $d$ 的函数类，经验风险与总体风险以至少 $1-\delta$ 的概率一致相差不超过 $C\sqrt{(d+\log(2/\delta))/(m(1-a))}$。这回答了Dagan、Daskalakis、Dikkala和Jayanti针对0-1损失提出的问题。一个beta-Bernoulli模型达到了固定分类器在有限样本下的精确方差界，并表明因子 $(1-a)^{-1/2}$ 是最优的。证明将稀有计数的集中不等式与随机子样本和独立观测之间的比较相结合。对于不可数函数类，我们通过对大小为 $m$ 的样本进行重新标记，构造了可测的分歧检验，该构造利用了一致偏差的乘积可测性。

    arXiv:2612.24970v1 Announce Type: new  Abstract: We prove a uniform law of large numbers for binary classification from a single dependent sample. Suppose that the $m$ observations have a common marginal and that the largest row sum of their total variation influence matrix is $a<1$. For a class of VC dimension $d$, the empirical and population risks differ uniformly by at most $C\sqrt{(d+\log(2/\delta))/(m(1-a))}$ with probability at least $1-\delta$. This answers a question of Dagan, Daskalakis, Dikkala, and Jayanti for zero-one loss. A beta-Bernoulli model attains the exact finite-sample variance bound for a fixed classifier and shows that the factor $(1-a)^{-1/2}$ is optimal. The proof combines a concentration inequality for rare counts with a comparison between a random subsample and independent observations. For uncountable classes, we construct measurable tests for disagreements by relabeling samples of size $m$. The construction uses product measurability of the uniform deviati
    
[^17]: 基于菜单变化的有限Luce混合模型的通有识别

    Generic Identification of Finite Luce Mixtures from Menu Variation

    [https://arxiv.org/abs/2612.24954](https://arxiv.org/abs/2612.24954)

    本文证明只要备择项数量相对于类型数量足够大，有限Luce混合模型即可从加总选择数据中被通有地识别，并给出了构造性地恢复效用与权重的具体程序。

    

    本文研究了如何从加总选择数据中识别Luce规则的有限混合模型。我考虑一个由有限多个类型组成的智能体群体，这些类型具有未知的效用和未知的权重。分析者仅能观察到该群体在一组菜单集合上的加总选择概率。我证明，只要备择项的数量相对于类型的数量足够大，该模型在通有效用以及任意严格正的权重向量下都是可识别的。证明是构造性的，并提供了一种从数据中恢复效用和权重的程序。

    arXiv:2612.24954v1 Announce Type: cross  Abstract: This paper studies the identification of finite mixtures of Luce rules from aggregate choice data. I consider a population of agents that consists of finitely many types with unknown utilities and unknown weights. An analyst observes only the aggregate choice probabilities of this population on a collection of menus. I show that, as long as the number of alternatives is large enough relative to the number of types, the model is identified for generic utilities and every strictly positive weight vector. The proof is constructive and provides a procedure that recovers the utilities and the weights from the data.
    
[^18]: 观测自适应的时空位置编码：状态空间的视角

    Observation-Adaptive Spatiotemporal Positional Encoding: A State-Space Perspective

    [https://arxiv.org/abs/2612.24951](https://arxiv.org/abs/2612.24951)

    该论文提出了一种基于状态空间模型的观测自适应时空位置编码，通过从含噪观测中估计系统自身状态变化的幅度并累积成内蕴时间坐标，克服了传统时钟时间无法反映物理系统状态变化程度的关键局限。

    

    时空感知是物理智能的核心。现有方法主要关注观测的空间结构，并采用时钟时间作为时间坐标。从本质上讲，时钟时间是通过参照被建模系统之外的物理过程来度量的——历史上是地球的自转，在现代计时中则是铯-133原子的跃迁。使用时钟时间的一个关键局限在于，流逝的时间并不一定反映物理系统中状态变化的幅度。为解决这一局限，我们引入了一种内蕴时间坐标，其增量取决于系统自身状态变化的幅度。具体而言，我们采用状态空间模型从含噪观测中估计这些增量，并将其累积以建模内蕴时间坐标。随后，我们将该内蕴时间坐标与空间坐标相结合，构建了SpatiotemporalPE——一种位置编码（原文摘要在此处被截断）。

    arXiv:2612.24951v1 Announce Type: new  Abstract: Spatiotemporal perception is central to physical intelligence. Existing approaches focus primarily on the spatial structure of observations and adopt clock time as the time coordinate. In essence, clock time is measured by reference to physical processes external to the system being modeled, historically the rotation of the Earth and, in modern timekeeping, atomic transitions in cesium-133. A key limitation of using clock time is that the elapsed time does not necessarily reflect the magnitude of state changes in the physical system. To address this limitation, we introduce an intrinsic time coordinate whose increments depend on the magnitude of the system's own state changes. Specifically, we employ a state-space model to estimate these increments from noisy observations and accumulate them to model the intrinsic time coordinate. We then combine this intrinsic time coordinate with spatial coordinates to construct SpatiotemporalPE, a pos
    
[^19]: 解码人脸验证决策：视频档案文档中一种局部可解释的增强特征方法

    Decoding Face Verification Decisions: A Locally Interpretable Boosted Features Approach in Video Archive Documentation

    [https://arxiv.org/abs/2612.24950](https://arxiv.org/abs/2612.24950)

    该论文提出一种局部可解释的增强特征人脸验证方法，通过网络搜索获取人脸样本并在视频档案内容中识别特定人物及其出现位置，同时分析了流程条件与自动人脸样本检索错误对端到端性能的影响。

    

    电影和视频档案保存着大量与历史相关的内容，而特定人物的（共同）出现往往是其中最受关注的属性之一。然而，档案文档通常只在条目级别提供人物名单，人们往往希望获得更详细的元数据，以描述内容中出现了哪位人物（以及如果出现，出现在何处）。因此，在本篇CBMI 2023会议论文的扩展版本中，我们基于文档中提及的人物姓名通过网络搜索获取一组样本图像，使用基于AI的方法执行人脸验证任务，以确定某位人物是否（以及在何处）出现在内容中；此外，我们还分析了不同流程条件以及自动人脸样本检索中各类错误对人脸验证流程端到端性能的影响。在进一步的步骤中，我们提出让用户更深入地了解（原文在此处截断）。

    arXiv:2612.24950v1 Announce Type: cross  Abstract: Film and video archives hold vast collections of historically relevant content, and the (co-)appearance of specific persons is often one of the most interesting properties. However, while archive documentation often only provides a list of persons on item level, it is often desired to have more detailed metadata, describing which person is depicted in the content (and if so, where). So in this extended version of our conference paper from CBMI 2023 we obtain a set of sample images from web searches based on person names mentioned in the documentation, perform a face verification task using an AI-based method to determine whether (and where) a person appears in the content and furthermore analyse the influence of different proposed process conditions and types of errors in automated face sample retrieval on the end-to-end performance of the face verification process. In an additional step we propose to give the user deeper insights into
    
[^20]: 循环Delta N-gram：以复述作为前向写入N-gram记忆的地址

    Looped Delta N-gram: Recitation as the Address of a Forward-Written N-gram Memory

    [https://arxiv.org/abs/2612.24932](https://arxiv.org/abs/2612.24932)

    提出Looped Delta N-gram方法，将自回归生成的复述内容本身作为稀疏N-gram记忆的读取地址，使权重冻结的语言模型能够仅通过前向传播写入新事实，并在提问时通过“先复述后回答”机制在无需上下文证据的情况下读回存储的事实。

    

    Delta N-gram（arXiv:2610.31125）表明，语言模型可以仅通过前向传播将新事实写入稀疏的N-gram表，同时保持骨干网络权重冻结；其挑战在于如何在读回事实时不重复写入时的措辞。我们通过将自回归生成用作记忆地址来闭合这一循环。在Looped Delta N-gram中，冻结的骨干网络以128个token的块对证据进行编码，并在频率缩放的径向上限和带有预算B的可微频率定价二次规划的约束下，将有界向量写入归一化的1-3-gram行中。在提问时，即使上下文中没有证据，“先复述后回答”的读出机制会复述支持性事实；每个生成的token在到达解码器第2层之前形成下一个1-3-gram地址，从而将存储的后续内容拉入残差流中。我们形式化了折扣最小二乘写入族、预算的跨行竞争雅可比矩阵，以及作为桶内局部线性增量的Bucket-Delta。

    arXiv:2612.24932v1 Announce Type: cross  Abstract: Delta N-gram (arXiv:2610.31125) showed that a language model can write new facts into a sparse N-gram table with forward passes alone while keeping backbone weights frozen; the challenge is reading a fact back without repeating its write-time phrasing. We close the loop by using autoregressive generation as the memory address. In Looped Delta N-gram, a frozen backbone encodes evidence in 128-token blocks and writes bounded vectors into normalized 1-3-gram rows under a frequency-scaled radial cap and a differentiable frequency-priced quadratic program with budget B. At question time, with no evidence in context, a recite-then-answer readout restates supporting facts; each generated token forms the next 1-3-gram address before decoder layer 2, pulling stored continuations into the residual stream. We formalize the discounted least-squares write family, the budget's cross-row competition Jacobian, Bucket-Delta as bucket-local linear delta
    
[^21]: MOSS：基于卫星图像时间序列的生成式超分辨率语义分割

    MOSS: Generative Super-Resolved Semantic Segmentation from Satellite Image Time Series

    [https://arxiv.org/abs/2612.24898](https://arxiv.org/abs/2612.24898)

    该论文提出MOSS模型系列（包括轻量级的MOSS-LITE和基于条件离散流匹配的MOSS-FLOW），利用卫星图像时间序列的时间信息与生成建模实现超分辨率语义分割，并建立了涵盖六个数据集的综合基准。

    

    卫星图像时间序列（SITS）提供了丰富的时间信息，但其空间分辨率通常不足以绘制建筑物、道路和田块边界等精细尺度的结构。我们研究了基于SITS的超分辨率语义分割（SRSS），利用时间观测来恢复精细尺度的空间信息，并借助生成建模在观测信息仍不明确的情况下生成真实的结构。我们提出了MOSS（Multi-tempOral Super-resolved Segmentation，多时相超分辨率分割），这是一套包含两个模型的模型系列：MOSS-LITE是一个轻量级基线模型，能够以较低的计算成本提供准确的预测；MOSS-FLOW是一个条件离散流匹配模型，能够生成清晰且空间上逼真的语义图。我们通过为现有数据集扩展新的时间观测数据和高分辨率标注，建立了一个全面的SRSS基准，涵盖六个数据集，涉及多种分割任务和目标分辨率。

    arXiv:2612.24898v1 Announce Type: cross  Abstract: Satellite image time series (SITS) provide rich temporal information, but their spatial resolution is often insufficient to map fine-scale structures such as buildings, roads, and field boundaries. We investigate super-resolved semantic segmentation (SRSS) from SITS, leveraging temporal observations to recover fine-scale spatial information and generative modeling to produce realistic structures where observations remain ambiguous. We introduce MOSS (Multi-tempOral Super-resolved Segmentation), a family of two models: MOSS-LITE, a lightweight baseline model providing accurate predictions at low computational cost, and MOSS-FLOW, a conditional discrete flow matching model generating sharp, spatially realistic semantic maps. We establish a comprehensive benchmark for SRSS by extending existing datasets with new temporal observations and high-resolution annotations, covering six datasets across diverse segmentation tasks and target resolu
    
[^22]: TNT：一种通道无关的Transformer，可从任意PSG导联组合中联合进行睡眠分期与觉醒检测

    TNT: A Channel-Agnostic Transformer for Joint Sleep Staging and Arousal Detection from Any PSG Montage

    [https://arxiv.org/abs/2612.24876](https://arxiv.org/abs/2612.24876)

    TNT是一种通道无关的多模态多任务Transformer模型，无需固定PSG导联组合，可从任意可用的EEG、EOG和下颌EMG原始信号中，以每秒一次的高时间分辨率（比传统30秒epoch精细30倍）联合完成睡眠分期与觉醒检测。

    

    睡眠障碍是神经系统疾病的早期标志。自动多导睡眠图（PSG）评分可以使睡眠评估具有可扩展性，但现有大多数模型存在三个局限：需要固定的传感器导联组合、在独立或顺序的流程中对睡眠分期和事件进行评分、并且仅在粗糙的30秒时间段上进行睡眠分期。我们提出了三层神经Transformer（Tri-level Neural Transformer，TNT），这是一种通道无关、多模态、多任务的模型，能够以高时间分辨率对睡眠进行评分。从原始的脑电图（EEG）、眼电图（EOG）和下颌肌电图（EMG）信号中，TNT每秒输出一次睡眠分期结果和觉醒概率，比标准的基于时间段的评分精细30倍。TNT结合了可学习的Gabor滤波器组分词器、在每个通道内建模四分钟上下文的序列级Transformer，以及通过掩码感知机制融合任意可用通道的通道级Transformer。每个通道通过其电极位置和模态来识别，而非通过固定的输入槽位识别，并且随机……（原文摘要在此处被截断）

    arXiv:2612.24876v1 Announce Type: new  Abstract: Sleep disruption is an early marker of neurological disease. Automated polysomnography scoring could make sleep assessment scalable, but most existing models have three limitations: they need a fixed sensor montage, score sleep stages and events in separate or sequential pipelines, and stage sleep only in coarse 30-second epochs. We present the Tri-level Neural Transformer (TNT), a channel-agnostic, multimodal, multitask model that scores sleep at high temporal resolution. From raw EEG, EOG, and chin EMG, TNT outputs a sleep stage and arousal probability every second, 30 times finer than standard epoch-based scoring. TNT combines a learnable Gabor filterbank tokenizer, a sequence-level transformer modeling four minutes of context within each channel, and a mask-aware channel-level transformer fusing whichever channels are present. Each channel is identified by its electrode positions and modality rather than an input slot, and random cha
    
[^23]: 利用各向异性预测器解决JEPA世界模型中的旋转歧义问题

    Resolving Rotational Ambiguity in JEPA World Models with Anisotropic Predictors

    [https://arxiv.org/abs/2612.24874](https://arxiv.org/abs/2612.24874)

    该论文提出闭式各向异性预测器AP-JEPA和PairSIGReg正则化方法，通过将损失分解为旋转不变的子空间选择项与坐标-因子对齐项，并联合正则化连续嵌入，在不增加参数和预测风险的前提下解决了JEPA世界模型中的旋转歧义问题。

    

    联合嵌入预测架构（JEPAs）能够学习潜在世界模型，然而密集预测器和各向同性正则化器会吸收任意旋转，导致物理因子相互纠缠。因此，要为每个坐标恢复一个独立因子，既需要正确的子空间，也需要正确的基。为了在不增加参数或不提高线性预测风险的情况下固定基，我们引入了一种闭式各向异性预测器（AP-JEPA）。可以证明，其损失可分解为两部分：一个选择子空间的旋转不变密集预测器项，以及一个将坐标与具有不同时间尺度的因子对齐的串扰项。然而，非线性编码器仍可能用虚假特征（如慢因子的平方）填充该子空间。我们刻画了白化和SIGReg在何种条件下能够防止这种情况，并提出PairSIGReg来联合正则化连续的嵌入，从而在任意具有不同时间尺度的频谱下恢复因子子空间。在六个动态系统和图像基准上，AP-JEPA表现出了优越的性能。

    arXiv:2612.24874v1 Announce Type: new  Abstract: Joint-Embedding Predictive Architectures (JEPAs) learn latent world models, yet dense predictors and isotropic regularizers absorb arbitrary rotations, leaving physical factors entangled. Recovering one factor per coordinate therefore requires both the right subspace and basis. To fix the basis without adding parameters or raising linear predictive risk, we introduce a closed-form anisotropic predictor (AP-JEPA). Its loss provably splits into a rotation-invariant dense-predictor term that selects the subspace and a cross-talk term that aligns coordinates with factors of distinct timescales. However, nonlinear encoders can still fill this subspace with spurious features, such as squares of slow factors. We characterize when whitening and SIGReg prevent this and propose PairSIGReg to jointly regularize consecutive embeddings, recovering the factor subspace for any distinct timescale spectrum. Across six dynamical and image benchmarks, AP-J
    
[^24]: 贝叶斯最优臂识别中样本复杂度的形态

    The Shape of Sample Complexity in Bayesian Best-Arm Identification

    [https://arxiv.org/abs/2612.24843](https://arxiv.org/abs/2612.24843)

    该论文刻画了贝叶斯固定置信度最优臂识别的样本复杂度，证明其由最优臂切换点附近的先验质量决定，并随密度指数 α 呈现三个相变阶段（α<2 时为 δ^(1-2/α)，α=2 时为 log²(1/δ)，α>2 时为 log(1/δ)）。

    

    本工作研究贝叶斯固定置信度最优臂识别问题：老虎机模型从一个已知先验中抽取，学习者希望以较少的样本找到其最优臂，同时保证在先验上平均的误差低于 δ。我们证明所需样本量取决于有多少先验质量集中在最优臂发生改变的边界附近。例如，假设该处的先验密度在两侧均为 Δ^(α-1) 的量级，其中 Δ 是前两个臂均值之间的差距（当 α=1 时，这涵盖了所有在该处连续且为正的密度）。那么，一个要求在每个实例上误差都不超过 δ 的学习者，在 α≤2 时平均需要无穷多的样本。然而，贝叶斯学习者可以在差距较小的稀有实例上进行猜测，其代价随 α 呈现三个阶段：α<2 时为 δ^(1-2/α) 量级，α=2 时为 log²(1/δ)，α>2 时为 log(1/δ)……

    arXiv:2612.24843v1 Announce Type: cross  Abstract: In this work we study Bayesian fixed-confidence best-arm identification. A bandit model is drawn from a known prior, and the learner wants to find its best arm with few samples, while keeping the error averaged over the prior below $\delta$. We show that the number of samples depends on how much prior mass lies close to where the best arm changes. For example, suppose that the prior density there is of order $\Delta^{\alpha-1}$ on both sides, where $\Delta$ is the gap between the means of the top two arms (for $\alpha=1$, this includes every density that is continuous and positive there). Then a learner whose error must be at most $\delta$ on every instance needs infinitely many samples on average when $\alpha\leq2$. However, a Bayesian learner can guess on the rare instances with a small gap, and its cost goes through three phases: it is of order $\delta^{1-2/\alpha}$ for $\alpha<2$, $\log^2(1/\delta)$ for $\alpha=2$, and $\log(1/\del
    
[^25]: 当信息可恢复时遗忘是可负担的：具有O(1) GPU内存的无界上下文混合大语言模型

    Forgetting Is Affordable When Information Is Recoverable: Unbounded-Context Hybrid LLMs with $O(1)$ GPU Memory

    [https://arxiv.org/abs/2612.24831](https://arxiv.org/abs/2612.24831)

    SpillKV基于“信息可恢复时遗忘是可负担的”原则，提出四层记忆架构，将混合循环-注意力大语言模型的GPU内存限制在O(1)，在数百万token的上下文中实现遗忘信息的可恢复，同时保留模型通用能力。

    

    传统的键值（KV）缓存随上下文长度T在GPU内存中呈线性增长。我们提出了SpillKV，这是一种用于混合循环-注意力大语言模型的四层记忆架构，其建立在一个原则之上：当信息可恢复时，遗忘是可负担的。SpillKV将GPU内存和每步缓存读取限制在O(1)，涵盖近期token（L0）、固定的循环摘要（L1）以及学习到的逐字段落（L2），同时在主机文本（L3）中镜像完整转录内容。通过基于内部缓存状态线索的冻结预填充强化学习，模型学会区分它记住的内容与已经消退或溢出的内容——当事实能够容纳在GPU内存中时直接回答，或者在无需前缀重新计算的情况下搜索L3并重新阅读摘录。在Qwen3.5-9B和Qwen3.6-35B-A3B上，SpillKV得出三个发现：（i）通用能力得到保留（五个基准的平均分数相当）；（ii）遗忘在数百万token范围内保持可恢复——达到……

    arXiv:2612.24831v1 Announce Type: cross  Abstract: Conventional key-value (KV) caches grow linearly in GPU memory with context length $T$. We introduce SpillKV, a four-tier memory architecture for hybrid recurrent-attention LLMs built on one principle: forgetting is affordable when information is recoverable. SpillKV bounds GPU memory and per-step cache reads to $O(1)$ across recent tokens (L0), a fixed recurrent summary (L1), and learned verbatim passages (L2), while mirroring the full transcript as host text (L3). Through frozen-prefill reinforcement learning over internal cache-status cues, the model learns to tell what it remembers from what has faded or overflowed--answering directly when facts fit in GPU memory, or searching L3 and re-reading excerpts without prefix recomputation. On Qwen3.5-9B and Qwen3.6-35B-A3B, SpillKV yields three findings: (i) general skill is preserved (comparable five-benchmark averages); (ii) forgetting stays recoverable across millions of tokens--reachi
    
[^26]: HROD：基于语义变量选择的危险相关分布外检测

    HROD: Hazard-Relevant Out-of-Distribution Detection via Semantic Variable Selection

    [https://arxiv.org/abs/2612.24829](https://arxiv.org/abs/2612.24829)

    该论文提出HROD框架，利用视觉-语言模型离线识别任务特定危险并筛选相关观测变量子集，在该子空间中基于安全专家轨迹构建k近邻检测器并用保形预测校准阈值，从而优先检测危险相关的分布外机器人状态并带有统计保证。

    

    基于安全专家数据的分布外（OOD）检测提供了一种无需收集危险演示数据即可识别潜在不安全机器人状态的方法。然而，传统的OOD检测器可能会对专家数据分布中任何可检测到的偏差做出响应，包括与物理安全无关的偏差，从而触发不必要的干预。我们提出了一个优先检测危险相关分布外样本的框架，该框架利用视觉-语言模型（VLM）识别任务特定的危险，并选择监测这些危险所需的小型观测变量子集。对于每个识别出的危险，该框架在所选观测子空间中基于安全专家轨迹构建k近邻OOD检测器，并使用保形预测校准其阈值。VLM仅在离线阶段使用，从而避免了在线推理延迟，而经过数据校准的阈值带有统计保证……

    arXiv:2612.24829v1 Announce Type: cross  Abstract: Out-of-distribution (OOD) detection based on safe expert data offers a way to identify potentially unsafe robot states without collecting hazardous demonstrations. However, conventional OOD detectors may respond to any detectable deviation from the expert-data distribution, including deviations unrelated to physical safety, thereby triggering unnecessary interventions. We propose a framework for preferentially detecting hazard-relevant OOD by using a vision-language model (VLM) to identify task-specific hazards and select the small subsets of observation variables needed to monitor them. For each identified hazard, the framework constructs a k-nearest-neighbor OOD detector from safe expert trajectories in the selected observation subspace and calibrates its threshold using conformal prediction. The VLM is used only offline, which avoids online inference latency, while the data-calibrated thresholds come with a statistical guarantee tha
    
[^27]: 一种面向去中心化混合联邦与拆分学习的新型框架

    A Novel Framework for Decentralized Hybrid Federated and Split Learning

    [https://arxiv.org/abs/2612.24797](https://arxiv.org/abs/2612.24797)

    提出了一种去中心化混合联邦与拆分学习的新型框架，解决了在缺乏中心实体环境下客户端-辅助设备分配及聚合通信中继等资源分配挑战。

    

    拆分学习是一种分布式学习框架，其中深度学习模型被分割成多个部分，设备（客户端）可以将某一部分的处理任务卸载给辅助设备，即计算能力强大的设备。这使得能力有限的客户端能够参与训练。当客户端的资源高度异构时，混合联邦与拆分学习同时支持联邦学习和拆分学习两种模式，并在每一轮中对所有模型和模型部分进行聚合。在去中心化环境中，即缺乏辅助设备或聚合器等中心实体的情况下，混合联邦与拆分学习中会出现若干资源分配挑战。具体而言，给定网络拓扑结构和不同设备的可用资源，需要决定客户端与辅助设备的分配方式以及聚合所需的通信中继。我们提出了一种解决这些挑战的去中心化混合联邦与拆分学习新型框架。

    arXiv:2612.24797v1 Announce Type: cross  Abstract: Split Learning (SL) is a distributed learning framework where a deep learning model is split into parts, and devices (clients) may offload the processing task of a part to a helper, i.e., a computationally-powerful device. This allows clients with limited capabilities to participate in the training. When clients' resources are highly heterogeneous, hybrid federated and split learning (HFSL) supports both modes, i.e., Federated Learning (FL) or SL, while all models and model parts are aggregated in each round. In decentralized environments, i.e., in the absence of central entities such as helpers or an aggregator, several resource allocation challenges arise in HFSL. Specifically, given the network topology and available resources of the different devices, one needs to decide on the client-helper assignment and communication relays needed for aggregation. We propose a novel framework for decentralized HFSL that addresses these challenge
    
[^28]: 不平衡支撑规模下熵正则最优传输的半随机Sinkhorn算法

    A Semi-stochastic Sinkhorn Algorithm for Entropic Optimal Transport in the Imbalanced Support-size Regime

    [https://arxiv.org/abs/2612.24791](https://arxiv.org/abs/2612.24791)

    本文提出半随机Sinkhorn（SSS）算法，在不平衡支撑规模的熵正则最优传输问题中，将每次迭代成本降至O(min(m,n)·b)，同时保持与经典Sinkhorn算法相同的总体计算复杂度保证。

    

    在过去十年中，熵正则最优传输（EOT）已被证明是众多机器学习应用中的一种多功能工具。其成功的很大一部分归功于存在一种高效的EOT计算方法：Sinkhorn算法。尽管Sinkhorn仍然是求解离散EOT问题的标准算法，但在不平衡支撑规模的情况下——即源分布的支撑规模（m）与目标分布的支撑规模（n）高度不相等时——其每次迭代的成本可能过于高昂。本文提出并分析了一种Sinkhorn的随机变体，称为半随机Sinkhorn（SSS），其灵感来源于Karimi等人（2024）提出的Sinkhorn流框架。我们证明SSS实现了O(min(m,n)·b)的每次迭代成本（其中b为小批量大小），同时享有与Sinkhorn相同的总体计算复杂度保证。此外，我们表明局……

    arXiv:2612.24791v1 Announce Type: cross  Abstract: Over the past decade, entropic optimal transport (EOT) has proven to be a versatile tool in a wide range of machine learning applications. Much of its success can be attributed to the availability of an efficient method for EOT computation: the Sinkhorn algorithm. While Sinkhorn continues to serve as the canonical algorithm for solving discrete EOT problems, its per-iteration cost can be prohibitive in the imbalanced support-size regime, where the support sizes of the source ($m$) and target ($n$) marginals are highly unequal. In this paper, we propose and analyze a stochastic variant of Sinkhorn, termed semi-stochastic Sinkhorn (SSS), which is inspired by the Sinkhorn flow framework introduced in Karimi et al. (2024). We establish that SSS achieves $O(\min(m,n) \cdot b)$ per-iteration cost, $b$ being the minibatch size, while benefitting from the same total computational complexity guarantees as Sinkhorn. Moreover, we show that locall
    
[^29]: 跨文档上下文感知的高效概念级表示学习

    Efficient Concept-Level Representation Learning with Cross-Document Context Awareness

    [https://arxiv.org/abs/2612.24781](https://arxiv.org/abs/2612.24781)

    该论文提出跨文档概念表示学习框架XC，通过概念压缩、语义上下文扩展和关系增强三个渐进阶段，将近线性计算成本与跨文档信息交互相结合，实现高效的概念级表示学习。

    

    令牌级计算和自注意力机制的二次方开销限制了传统语言模型上下文建模的范围。概念级模型通过语义压缩大幅降低了编码成本，然而现有方法大多聚焦于文档内部建模，将这些计算节省重新导向更广泛信息交互的潜力尚未得到充分探索。受此缺口启发，我们提出了XC——一个跨文档概念表示学习框架，包含三个渐进式阶段：概念压缩、语义上下文扩展和关系增强。XC通过交叉注意力机制与自适应门控整合全局语义原型和局部语义邻域，并辅以近线性的检索策略。当可获取已观测的关系时，关系增强的表示可进一步指导语义上下文的构建。在涵盖四种类型的五个数据集上进行的实验……

    arXiv:2612.24781v1 Announce Type: cross  Abstract: Token-level computation and the quadratic cost of self-attention constrain the scope of contextual modeling in conventional language models. Concept-level models substantially reduce encoding costs through semantic compression, yet existing approaches largely focus on intra-document modeling, leaving the potential to redirect these computational savings toward broader information interaction underexplored. Motivated by this gap, we propose XC, a cross-document concept representation learning framework comprising three progressive stages: concept compression, semantic context expansion, and relational enhancement. XC integrates global semantic prototypes and local semantic neighborhoods through cross-attention and adaptive gating, supported by near-linear retrieval strategies. When observed relations are available, relation-enhanced representations further guide semantic context construction. Experiments on five datasets across four typ
    
[^30]: Hogwild Hartigan k均值聚类

    Hogwild Hartigan k-means Clustering

    [https://arxiv.org/abs/2612.24756](https://arxiv.org/abs/2612.24756)

    提出Hogwild Hartigan算法，将Hartigan的重新分配准则应用于小批量数据，既避免了全样本批量应用导致的失败问题，又利用小批量实现了GPU并行加速的k均值聚类。

    

    聚类是统计学和数据科学中的一项基础操作。最近的研究表明，在高维、高噪声的情况下，广泛使用的Lloyd算法很可能无法对其初始划分做出任何改进。Hartigan算法是一种不会出现相同问题的贪心替代方法，但与Lloyd算法不同，它必须逐个样本进行迭代。为了利用Lloyd式批量更新的并行性，我们研究了Hartigan的重新分配准则是否可以同时应用于多个样本。这种迭代方式并不继承Lloyd算法和Hartigan算法的单调性；从经验上看，将Hartigan的重新分配准则同时应用于所有样本容易导致多种类型的失败。我们提出了Hogwild Hartigan，它将Hartigan的重新分配准则应用于小批量数据。在我们的合成实验中，GPU并行化的Hogwild Hartigan达到了归一化互信息（摘要在此处被截断）

    arXiv:2612.24756v1 Announce Type: new  Abstract: Clustering is a fundamental operation in statistics and data science. It has recently been shown that in high-dimensional, high-noise regimes, Lloyd's widely used algorithm cannot improve on its initial partition with high probability. Hartigan's algorithm is a greedy alternative that does not suffer from the same pathology but, unlike Lloyd's algorithm, has to iterate sample-by-sample. To exploit the parallelism of Lloyd-style batch updates, we investigate whether Hartigan's reassignment criterion can be applied to multiple samples at once. Such iterations do not inherit the monotonicity of Lloyd's and Hartigan's algorithms; empirically, applying Hartigan's reassignment criterion to all samples at once is prone to several types of failures.   We propose Hogwild Hartigan, which applies Hartigan's reassignment criterion to mini-batches. In our synthetic experiments, a GPU-parallelized Hogwild Hartigan achieves normalized mutual informatio
    
[^31]: 合并强化学习专家：技能相加，漂移复合

    Merging RL Experts: Skills Add, Drifts Compound

    [https://arxiv.org/abs/2612.24751](https://arxiv.org/abs/2612.24751)

    合并强化学习专家权重时，各专家技能基本能够相加保留，但模型漂移会超加性地复合（达各专家漂移之和的1.21至1.97倍），而将少数高敏感且共享的参数坐标恢复为基础值可有效缓解该问题。

    

    合并独立训练的强化学习（RL）专家的模型权重，为联合多域训练提供了一种经济高效的替代方案，但其对最终模型的影响仍知之甚少。我们研究了模型合并的两个不同属性：一是合并后能在多大程度上保留各专家的专门能力，二是合并会在多大程度上改变基础模型在通用领域输入上的预测，我们将后者称为“漂移”。我们发现，直接叠加专家的更新在很大程度上保留了各专家的技能，但会产生超加性的漂移：合并后的模型表现出的与基础模型的KL散度达到各个专家单独与基础模型KL散度之和的1.21到1.97倍。我们进一步表明，这种漂移集中在少数参数坐标上，这些坐标在基础模型下高度敏感，并且在各专家之间基本共享。这一发现启发了一种简单的干预方法：将这些坐标恢复为其基础值，同时保留……

    arXiv:2612.24751v1 Announce Type: cross  Abstract: Merging the weights of independently trained reinforcement-learning (RL) experts offers a cost-effective alternative to joint multi-domain training, but its effects on the resulting model remain poorly understood. We investigate two distinct properties of a merge: how well it retains the specialized capabilities of each expert and how much it changes the predictions of the base model on general-domain inputs, which we call drift. We find that directly adding expert updates largely preserves their skills but produces superadditive drift: the merged model exhibits 1.21 to 1.97 times the sum of the individual experts' KL divergences from the base model. We further show that this drift is concentrated in a small set of parameter coordinates that are highly sensitive under the base model and largely shared across experts. This observation motivates a simple intervention: reverting these coordinates to their base values while retaining the r
    
[^32]: VisualReasoningGym：面向科学与自然图像组合推理的自适应可验证RLVR数据集

    VisualReasoningGym: Adaptive and Verifiable RLVR Datasets for Compositional Reasoning Across Scientific and Natural Images

    [https://arxiv.org/abs/2612.24740](https://arxiv.org/abs/2612.24740)

    提出VisualReasoningGym框架，将静态视觉数据集转化为自适应可验证的RLVR数据集，在模型学习前沿动态生成组合推理问题，突破了固定问题仅对部分模型有效的局限。

    

    我们通过实验发现，静态视觉数据集在使用RLVR（可验证奖励强化学习）训练多模态推理模型时存在一个局限：每张图像都与一个固定问题绑定，该问题仅能为部分模型提供学习信号，且仅在模型掌握它之前有效。然而，同样的图像及其标注可以支持那些能恢复该学习信号并提升推理任务复杂度的问题。我们主张，视觉数据集应被表示为图像、标注与推理操作之上的生成过程：训练时在策略的学习前沿动态生成问题，评估时则以递增难度生成问题直至模型失败。我们在VisualReasoningGym中实现了这一构想——该框架将现有数据集改造为自适应、可验证的RLVR数据集，从而连接感知与推理。它为每张图像采样原子视觉任务作为独立问题，并使用参数化推理组合这些答案。

    arXiv:2612.24740v1 Announce Type: new  Abstract: We experimentally identify a limitation of static visual datasets for training multimodal reasoning models with RLVR: each image stays tied to a fixed question that provides learning signal only for some models, and only until they master it. Yet the same images and their annotations can support questions that recover that signal and increase the complexity of the reasoning task. We argue that visual datasets should be represented as a generative process over images, annotations, and reasoning operations, with questions generated during training at the policy's learning frontier, and during evaluation at increasing difficulty until the model fails. We instantiate this vision in VisualReasoningGym, a framework that repurposes existing datasets into adaptive, verifiable RLVR datasets that connect perception to reasoning. It samples atomic visual tasks per image as individual questions and composes their answers using parametric reasoning p
    
[^33]: 利用生物智能为自动驾驶车辆实现终身学习：范式及在运动预测中的验证

    Leveraging Lifelong Learning for Automated Vehicles with Biological Intelligence: Paradigm and Validation in Motion Forecasting

    [https://arxiv.org/abs/2612.24736](https://arxiv.org/abs/2612.24736)

    本文提出受海马体神经回路启发的BioMeM新范式，借助生物智能解决自动驾驶车辆终身学习中的灾难性遗忘问题，在记忆稳定性与学习可塑性之间实现平衡。

    

    深度神经网络因其建模复杂、多模态信息的强大能力，已被广泛应用于自动驾驶车辆中。由于交通环境持续演变，部署在自动驾驶车辆中的深度神经网络通常需要在新收集的数据上进行微调，以维持并提升性能。然而，这种持续更新往往导致模型逐步覆盖先前学到的知识，这一现象被称为灾难性遗忘。该挑战引发了记忆稳定性（保留过去知识）与学习可塑性（高效适应新信息）之间的根本性权衡。为解决稳定性-可塑性困境，本文提出了一种借助生物智能在自动驾驶车辆中利用终身学习的新范式，称为BioMeM。该范式受神经科学中海马体回路的启发，其中模式分离机制可促进多样化、非重叠的记忆表征。

    arXiv:2612.24736v1 Announce Type: new  Abstract: Deep neural networks (DNNs) have been widely adopted in automated vehicles (AVs) due to the strong capability in modeling complex and multi-modal information. Because traffic environments evolve continuously, DNNs deployed in AVs typically need to be fine-tuned on newly collected data to maintain and improve performance. However, such continual updates often cause the model to progressively overwrite previously learned knowledge, a phenomenon known as catastrophic forgetting. This challenge induces a fundamental trade-off between memory stability, to retain past knowledge, and learning plasticity, to efficiently adapt to new information. To address the stability-plasticity dilemma, this paper proposes a new paradigm for leveraging lifelong learning in AVs with biological intelligence, termed BioMeM. It is inspired by the hippocampal circuit in neuroscience, where pattern separation encourages diverse, non-overlapping memory representatio
    
[^34]: 基于机器学习的古代石刻铭文文字识别

    Ancient stone inscription character recognition using machine learning

    [https://arxiv.org/abs/2612.24718](https://arxiv.org/abs/2612.24718)

    本研究系统比较了27种机器学习模型（包括卷积神经网络和Transformer模型）用于识别西西里岛古代石刻上的希腊语和拉丁语铭文，在极具挑战性的真实数据集上文字检测和分类任务分别达到0.73和0.76的F1分数。

    

    这项工作评估了多种最新的机器学习模型在古代石刻铭文文字识别中的应用。我们的比较涵盖了27种不同的机器学习模型，包括卷积神经网络和基于Transformer的模型。该研究在一个极具挑战性的真实世界数据集上进行，该数据集包含质量参差、拍摄条件各异（光照、视角、尺度等）且仅有部分标注的图像。这些铭文来自西西里岛上的古代石刻，包含希腊语和拉丁语字符。本项目训练的机器学习模型在文字检测和分类任务上分别取得了0.73和0.76的F1分数。

    arXiv:2612.24718v1 Announce Type: cross  Abstract: This work evaluates a wide selection of recent machine learning models for character recognition in ancient stone inscriptions. Our comparison includes 27 different machine learning models, including convolutional neural networks and transformer-based models. The study was carried out on a highly challenging real-world dataset comprising images with a wide range of quality and conditions (lighting, perspective, scale, etc.) and with partial annotations. The inscriptions are from ancient stones on the island of Sicily and include Greek and Latin characters. The machine learning models trained in this project achieve F1 scores of 0.73 and 0.76 for the tasks of character detection and classification, respectively.
    
[^35]: 查询复杂度与噪声敏感性在二进制感知机中共享同一阈值

    Query Complexity and Noise Sensitivity Share a Threshold in the Binary Perceptron

    [https://arxiv.org/abs/2612.24697](https://arxiv.org/abs/2612.24697)

    该论文证明，二进制感知机中“用少量自适应线性测量找解”的查询复杂度任务与“选择抗噪声可预测解”的噪声敏感性任务共享同一负载阈值——正则容量约0.7624，且该结论不依赖于计算资源的限制。

    

    我们证明了高斯二进制感知机的两个任务具有相同的负载阈值。第一个任务是使用 $o(N^2)$ 次自适应精确线性测量来找到一个解。第二个任务是选择一个在噪声水平消失时仍然保持可预测性的解。给定矩阵的含噪副本，预测器必须恢复所选符号中除一小部分固定比例之外的全部内容。我们要求两个任务都以高概率成功。即使计算能力不受限制，这一共同阈值也是我们在姊妹论文（arXiv:2612.20896）中推导得到的正则容量（约 $0.7624$）。一个解是满足 $M$ 个系数为独立标准高斯分布的齐次线性不等式的 $N$ 维符号向量。在低于阈值的固定正负载 $M/N$ 下，最优代价为 $M\log^*N+O(N)$ 次标量测量，或 $2\log^*N+O(1)$ 次矩阵-向量乘积，其中 $\log^*$ 表示迭代对数。对于每个固定的正误差容限，……（摘要原文在此处截断）

    arXiv:2612.24697v1 Announce Type: cross  Abstract: We prove that two tasks for the Gaussian binary perceptron have the same load threshold. The first is to find a solution using $o(N^2)$ adaptive exact linear measurements. The second is to select a solution that remains predictable whenever the noise level vanishes. Given a noisy copy of the matrix, the predictor must recover all but a small fixed fraction of the selected signs. We require high probability of success in both tasks. Even with unlimited computation, the common threshold is the regular capacity (about $0.7624$) derived in our companion paper (arXiv:2612.20896).   A solution is a vector of $N$ signs satisfying $M$ homogeneous linear inequalities with independent standard Gaussian coefficients. At fixed positive loads $M/N$ below the threshold, the optimal cost is $M\log^*N+O(N)$ scalar measurements or $2\log^*N+O(1)$ matrix-vector products, where $\log^*$ is the iterated logarithm. For each fixed positive error tolerance, 
    
[^36]: NL2KS：从自然语言生成Kripke结构

    NL2KS: Generating Kripke Structures from Natural Language

    [https://arxiv.org/abs/2612.24695](https://arxiv.org/abs/2612.24695)

    该论文提出了NL2KS基准，通过基于互模拟的自动评估方法（无需人工或LLM评判），研究并衡量大语言模型从自然语言描述自动生成Kripke结构的能力，以解决模型检验中形式化建模这一手动且易出错的步骤。

    

    模型检验只能针对系统的形式化模型进行验证，除了状态爆炸之外，还有一个更早出现的障碍：从非形式化描述编写形式化模型仍然是一个手动且容易出错的步骤。我们研究大语言模型（LLM）能否接管这一步骤，以及如何精确地对其进行衡量：模型检验器无法判断一个模型是否就是文本所描述的那个模型，但通过与参考模型进行互模拟（bisimulation）可以做到这一点。我们提出了NL2KS，一个包含3000个显式描述的基准测试集，这些描述与来自五个领域的Kripke结构配对，状态数从2到28不等，具有六个难度级别，通过构造保证正确性，并根据文本自动检查。LLM以规范化文本作答，由确定性解析器将其转换为Kripke结构，并通过允许命题重命名的互模拟与真实标准进行比较，全程无需人工或LLM评判。在训练中未见过的两个领域上，配合少样本提示，一个经过微调的9B模型……（摘要在此处截断）

    arXiv:2612.24695v1 Announce Type: new  Abstract: Model checking can verify a system only against a formal model of it, and besides state explosion a second obstacle comes earlier: writing that model from an informal description is still a manual, error-prone step. We study whether large language models (LLMs) can take over this step, and how to measure it exactly: a model checker cannot tell whether a model is the one a text describes, but bisimulation with a reference model can. We introduce NL2KS, a benchmark of 3{000 explicit descriptions paired with Kripke structures from five domains, with 2 to 28 states and six difficulty levels, correct by construction and automatically checked against the text. LLMs answer in a canonical text that a deterministic parser turns into a Kripke structure, compared with the ground truth by bisimulation up to the renaming of propositions, with no human or LLM judge. On two domains unseen in training and with few-shot prompts, a 9B model fine-tuned wit
    
[^37]: Transformer 即波变换器：一个假设及其实验证据

    Transformers Are Wave Transformers: A Hypothesis and Experimental Evidence

    [https://arxiv.org/abs/2612.24689](https://arxiv.org/abs/2612.24689)

    该论文提出并实验验证了“Transformer 即波变换器”的假设——Transformer 通过调制、混频与选择性传递 token 位置间的振荡来运作，实验表明 token 角色可预测注意力分数任务相关分量的振幅与相位（恢复 98.2% 的配对间隔损失），相位与混频规则可预测内部激活变化（降低 68.34%–86.92% 的平方误差）。

    

    我们假设 Transformer 通过调制、混频以及跨 token 位置选择性地传递振荡，扮演着“波变换器”的角色。我们在未进行低比特量化的 Qwen3-0.6B-Base 模型上检验了三个预测。第一，token 的角色应当能够预测注意力分数中任务相关分量的振幅与相位。在不规则间距的查找表上，一个由 32 个冻结系数组成、以 token 角色为索引的正弦函数，能够恢复因移除一个旋转位置编码坐标对的分数贡献所造成的平均配对间隔损失（pairing-margin loss）的 98.2%；而以位置模 4 为索引的模板仅能恢复 41.7%。第二，相位与混频规则应当能够预测内部激活的变化。基于单 token 分隔符偏移校准的相位规则，能够预测更大偏移所带来的影响。在四种周期性格式的输入源上，相较于“预测无变化”的基线，该规则将第二层前馈块处的平方误差降低了 68.34% 至 86.92%。（摘要原文在此处截断）

    arXiv:2612.24689v1 Announce Type: cross  Abstract: We hypothesize that Transformers act as wave transformers by modulating, mixing, and selectively transmitting oscillations across token positions. We test three predictions in Qwen3-0.6B-Base without low-bit quantization. First, token roles should predict the amplitude and phase of a task-relevant component of attention scores. On irregularly spaced lookup tables, a sinusoid with 32 frozen coefficients indexed by token roles recovers 98.2% of the mean pairing-margin loss caused by removing the score contribution of one rotary coordinate pair. A template indexed by position modulo four recovers 41.7%. Second, phase and mixing rules should predict changes in internal activations. A phase rule calibrated on one-token delimiter shifts predicts the effects of larger shifts. Across four periodically formatted input sources, it reduces squared error at a layer-2 feed-forward block by 68.34% to 86.92% relative to predicting no change. Two-tone
    
[^38]: 打破编排单一化：通过多编排强化学习训练可泛化的LLM智能体

    Breaking the Orchestration Monoculture: Training Generalizable LLM Agents via Multi-Orchestration RL

    [https://arxiv.org/abs/2612.24687](https://arxiv.org/abs/2612.24687)

    提出多编排强化学习（MORL），通过在结构各异的多编排池上联合训练共享策略，打破单一编排训练的“编排单一化”局限，显著提升LLM智能体的跨任务泛化能力。

    

    强化学习（RL）已成为在工具使用任务上训练基于大语言模型（LLM）的智能体的主流范式，然而现有大多数工作在整个RL过程中仅使用单一固定的编排（如ReAct）进行训练。编排并非中性的封装：它们在问题分解与工具使用上各自编码了独特的归纳偏置，在特定任务类型上形成互补的优势。这种“编排单一化”阻碍了智能体从多样化的推理策略中联合学习，限制了跨任务泛化能力。为此，我们提出多编排强化学习，通过为每个编排设置独立的GRPO分组，在固定池的结构多样化编排上联合训练共享策略。我们进一步观察到，编排的训练价值会随策略能力的增长而发生漂移：早期的优胜编排可能封顶长期性能上限甚至崩溃，而复杂编排……

    arXiv:2612.24687v1 Announce Type: cross  Abstract: Reinforcement learning (RL) has become the dominant paradigm for training LLM-based agents on tool-use tasks, yet most existing work trains under a single fixed orchestration such as ReAct throughout the RL process. Orchestrations are not neutral wrappers: they encode distinct inductive biases in problem decomposition and tool use, yielding complementary task type specific strengths. This orchestration monoculture therefore prevents agents from learning jointly from diverse reasoning strategies and limits generalization across tasks. We therefore introduce Multi-Orchestration Reinforcement Learning (MORL), which jointly trains a shared policy over a fixed pool of structurally diverse orchestrations through independent per-orchestration GRPO groups. We further observe that the training value of an orchestration drifts as the policy's capability grows, so early winners may cap the long-run ceiling or even collapse, while complex orchestr
    
[^39]: 面向可解释且高效的多变量共形预测的输出分区学习

    Learning Output Partitions for Interpretable and Efficient Multivariate Conformal Prediction

    [https://arxiv.org/abs/2612.24683](https://arxiv.org/abs/2612.24683)

    提出了因子化多变量共形预测（FMCP）这一模块化框架，通过学习输出坐标分区并将预测集构造为低维区域的笛卡尔积，在保证有限样本联合覆盖率的同时兼顾了预测区域的可解释性与体积效率。

    

    多变量共形预测面临着一个权衡：一方面是灵活且体积紧凑高效的预测区域，另一方面是可直接检视的几何形状简单的区域。我们提出了因子化多变量共形预测，这是一个模块化框架，它将预测集构造为低维区域的笛卡尔积。FMCP包含三个步骤：对输出坐标进行分区、为各组选择非一致性分数、以及联合校准各区域以实现有限样本下的联合覆盖率。我们研究了这些组件之间的相互作用，包括它们对组间平衡的影响，并展示了FMCP如何统一现有的多输出共形预测方法。我们特别关注输出分区这一框架中最主要的新型组件。在椭圆分布假设下，我们证明了体积最小化的成对输出分区能够最大化条件互信息之和……

    arXiv:2612.24683v1 Announce Type: cross  Abstract: Multivariate conformal prediction faces a trade-off between flexible, volume-efficient prediction regions and geometrically simple regions that can be inspected directly. We introduce Factorized Multivariate Conformal Prediction (FMCP), a modular framework constructing prediction sets as Cartesian products of lower-dimensional regions. FMCP involves three steps: partitioning output coordinates, choosing groupwise nonconformity scores, and jointly calibrating the regions to achieve finite-sample joint coverage. We study the interplay between these components, including their impact on groupwise balance, and show how FMCP unifies existing multi-output conformal prediction methods. Particular attention is devoted to the output-partition, the main novel component of our framework. Under an elliptical distributional assumption, we establish that the volume-minimizing pairwise output-partition maximizes the sum of conditional mutual informat
    
[^40]: 哪些神经网络层具有稳定的表示？

    Which neural network layers have stable representations?

    [https://arxiv.org/abs/2612.24650](https://arxiv.org/abs/2612.24650)

    本研究通过比较六种架构各五个实例的层间表示，发现网络后期的层自相似性较低，并识别出最稳定的神经网络层满足三个标准——未被跳跃连接绕过、经过归一化、位于非线性激活函数之后，且据此修改ConvNext获得了新的稳定层类型。

    

    许多依赖深度神经网络（DNN）表示的应用，例如编码模型或迁移学习，需要选择使用哪些中间层。对于这类应用，我们希望对模型的不同实例获得相似的结果，即稳定的结果。本文旨在找出哪些DNN层满足这一标准。我们分析了六种基于ImageNet训练的架构，每种架构五个实例，将每一层的表示与其他实例中的对应层进行比较。网络后期阶段的层往往自相似性较低，而某些层类型在整个网络中保持较高的稳定性。我们识别出表征这些最稳定层的三个标准：（i）它们没有被跳跃连接绕过，它们经过了归一化，它们位于非线性激活函数之后。基于这些标准，我们修改了ConvNext以产生一种额外的稳定层类型，证实了……

    arXiv:2612.24650v1 Announce Type: new  Abstract: Many applications that rely on deep neural network (DNN) representations, such as encoding models or transfer learning, require choosing which intermediate layers to use. For such applications, we would like to get similar results for different instances of a model, i.e. stable results. Here, we aim to find out which DNN layers fulfill this criterion. We analyze five instances each of six ImageNet-trained architectures, comparing representations from each layer with their counterparts in other instances. Later network stages tend to be less self-similar, while certain layer types maintain higher stability throughout the network. We identify three criteria that characterize these most stable layers: (i) they are not bypassed by a skip connection, (ii) they are normalized, and (iii) they are placed after the non-linear activation function. Based on these criteria, we modify ConvNext to yield an additional stable layer type, confirming the 
    
[^41]: QUILT：用于剪枝MoE恢复的量子可观测量编码静态偏置

    QUILT: Quantum Observable Encoded Static Biases for Pruned MoE Recovery

    [https://arxiv.org/abs/2612.24643](https://arxiv.org/abs/2612.24643)

    QUILT框架利用参数化量子电路学习的静态偏置替换被剪枝的MoE专家，并通过可观测量编码和专家间的共享投影实现恢复参数共享，在GLM-4.7-Flash上仅保留一半专家仍达到58.36%-62.87%的六任务平均准确率。

    

    稀疏专家混合模型（MoE）对每个令牌仅激活一小部分专家，但仍需承担完整专家池的全部内存开销。静态偏置为被剪枝的专家提供了紧凑的替代方案，然而独立优化的偏置并未在专家之间显式共享恢复参数。我们提出了QUILT，这是一个恢复框架，它用静态偏置替换每个被剪枝的专家，该偏置由参数化量子电路（PQC）学习获得，可提供低权重的保利算符期望值。通过可观测量编码，一个经典编码器将每个专家的平均校准输出映射为系数，将这些期望值组合成特定于该专家的读出结果。此外，具有相似平均方向的专家共享一个从其读出结果映射回模型隐藏空间的投影。在GLM-4.7-Flash上，每层64个专家中保留24个或32个时，六个任务的平均准确率分别达到58.36%和62.87%。我们的方法提升了……（摘要在此处被截断）

    arXiv:2612.24643v1 Announce Type: new  Abstract: Sparse mixture-of-experts (MoE) models activate only a small subset of experts per token but still incurring the full memory overhead of the full expert pool. Static biases provide compact replacements for pruned experts, yet independently optimized biases do not explicitly share recovery parameters across experts. We present QUILT, a recovery framework that replaces each pruned expert with a static bias, learned by parameterized quantum circuits (PQCs) which supply low-weight Pauli expectations. Through observable encoding, a classical encoder maps each expert's mean calibration output to coefficients that combine these expectations into an expert-specific readout. Further, experts with similar mean directions share a projection from their readouts back into the model's hidden space. On GLM-4.7-Flash, retaining 24 or 32 of 64 experts per layer yields six-task mean accuracies of 58.36% and 62.87%, respectively. Our method improves the si
    
[^42]: 大语言模型可以通过观察训练好的神经网络的权重来发现符号化特征

    LLMs can discover symbolic features by looking at the weights of trained neural networks

    [https://arxiv.org/abs/2612.24624](https://arxiv.org/abs/2612.24624)

    本研究证明大语言模型能够直接分析训练好的神经网络的权重，以人类可理解的符号形式成功恢复出决策边界、对称性不变量和守恒量等科学概念。

    

    人工神经网络在科学数据上训练时能够学习到有意义的科学概念。然而，这些概念被编码在数百万个人类肉眼无法解读的权重之中。在这项工作中，我们研究大语言模型（LLMs）能否从训练好的网络权重中，以人类可理解的符号化特征的形式提取出这些概念。我们使用GPT 6.1 sol ultra来检查八个监督分类器和十二个无监督标量嵌入模型的权重，并将其解读结果与通过人类符号-梯度分析得到的解读进行比较。仅给定隐藏层之间的权重和激活函数，LLM就能重建网络并恢复出包括分类器决策边界、对称性不变量和守恒量在内的多种量。当网络在真值模糊的数据上训练时，以及当多个特征相互纠缠时，LLM会遇到困难。

    arXiv:2612.24624v1 Announce Type: cross  Abstract: Artificial neural networks can learn meaningful scientific concepts when trained on scientific data. However, these concepts are encoded in millions of weights that are unreadable through the eyes of humans. In this work, we investigate whether large language models (LLMs) can retrieve such concepts from the weights of trained networks in the form of human-understandable symbolic features. We use GPT~6.1 sol ultra to examine the weights of eight supervised classifiers and twelve unsupervised scalar embedding models, and compare its interpretations with those obtained by human symbolic-gradient analyses. Given only the weights and activation functions between hidden layers, the LLM reconstructs the networks and recovers quantities including classifier decision boundaries, symmetry invariants and conserved quantities. The LLM struggles in cases where the network is trained on data with ambiguous ground truths and when multiple features i
    
[^43]: 基于有理二次样条耦合的微分同胚神经映射

    Diffeomorphic Neural Maps with Rational Quadratic Spline Couplings

    [https://arxiv.org/abs/2612.24616](https://arxiv.org/abs/2612.24616)

    该论文提出由交替单调有理二次样条耦合层构成的微分同胚神经映射，证明其能在 C¹ 范数下任意逼近单位正方形上所有保向保边的 C² 微分同胚，同时保证解析可逆性与一致的深度上界。

    

    微分同胚映射在图像配准、几何建模和科学计算中处于核心地位。我们通过组合交替的单调有理二次样条（RQS）耦合，在单位正方形上构建了微分同胚神经映射。每一层根据被动坐标预测样条节点和正斜率，并通过有理二次样条对主动坐标进行变换。这一构造保证了全局的保边双射性与解析可逆性。我们证明，有限层组合可以在 C¹ 范数下任意好地逼近单位正方形上每一个保向、保边的 C² 微分同胚，并且在受控类别上具有一致的深度上界。我们的分析涵盖了依赖于被动坐标的可移动节点，并在实例优化和数据驱动模型两种情形下，为神经系数预测器建立了 C¹ 逼近保证。对于一类宽度为 O(ℓ) 的局部化形变，可移动节点……（原文摘要在此处截断）

    arXiv:2612.24616v1 Announce Type: new  Abstract: Diffeomorphic maps are central to image registration, geometric modeling, and scientific computing. We develop diffeomorphic neural maps on the unit square by composing alternating monotone rational quadratic spline (RQS) couplings. Each layer predicts spline knots and positive slopes from the passive coordinate, and transforms the active coordinate through a rational quadratic spline. This construction guarantees global side-preserving bijectivity and analytical inversion. We prove that finite compositions approximate every orientation-preserving, side-preserving $C^2$ diffeomorphism of the square arbitrarily well in the $C^1$ norm, with a uniform depth bound over controlled classes. Our analysis covers passive-dependent moving knots and establishes $C^1$ approximation guarantees for neural coefficient predictors in both instance optimization and data-driven models. For a class of localized deformations of width $O(\ell)$, moving knots 
    
[^44]: 张成容量与正规在线策略学习的准多项式代价

    Spanning Capacity and the Quasipolynomial Cost of Proper Online Policy Learning

    [https://arxiv.org/abs/2612.24588](https://arxiv.org/abs/2612.24588)

    该论文证明了在张成容量不超过视野 H 的有限策略类上，正规在线策略学习的极小极大回合复杂度为 H^(Θ(log H/log log H)) 这一准多项式量级，并给出了可跨策略复用轨迹段的匹配学习算法。

    

    我们研究了在有限策略类中，以至少 1-δ 的概率学习一个价值与最优策略差距不超过 ε 的策略时，所需完整回合（episode）的数量。张成容量 C 衡量的是在共同的确定性动力学下，一个策略类在单层中能够到达的状态-动作对数量。对于二元动作和视野 H，我们证明了：在张成容量 C≤H 且策略数至多为 2^H 的策略类上，当 ε 固定于 (0,1/4]、δ 固定于 (0,1/3] 时，极小极大回合复杂度为 H^(Θ(log H/log log H))。即使其中一个策略的价值为 1、类中所有其他成员的价值均为 0、且允许学习者输出任意策略，该下界依然成立。我们还确定，当类规模、精度和置信度变化时，极小极大复杂度的对数在通用常数因子范围内是确定的。我们的算法能够学习哪些轨迹段可以在不同策略之间复用。对于具有任意有限动作集的确定性马尔可夫策略的有限类……（摘要原文在此处截断）

    arXiv:2612.24588v1 Announce Type: new  Abstract: We study the number of complete episodes needed to learn a policy whose value is within $\varepsilon$ of the best in a finite class with probability at least $1-\delta$. Spanning capacity $C$ measures how many state-action pairs the class can reach in one layer under common deterministic dynamics. For binary actions and horizon $H$, we prove that the minimax episode complexity over classes with $C\le H$ and at most $2^H$ policies is $H^{\Theta(\log H/\log\log H)}$ for fixed $\varepsilon\in(0,1/4]$ and $\delta\in(0,1/3]$. The lower bound holds even when one policy has value one, all other class members have value zero, and the learner may output any policy. We also determine the logarithm of the minimax complexity up to universal constants as the class size, accuracy, and confidence vary. Our algorithm learns which trajectory segments can be reused across policies. For finite classes of deterministic Markov policies with any finite action
    
[^45]: 一种用于陨石光谱分类的机器学习方法

    A Machine Learning Approach to Meteorite Spectral Classification

    [https://arxiv.org/abs/2612.24580](https://arxiv.org/abs/2612.24580)

    本研究整理了来自RELAB数据库、涵盖16个陨石群组的1,310条光谱数据集，通过对比经典判别模型与现代机器学习方法，探索在已有8群组分类基础上实现对光谱相似陨石群组更精细的矿物学分类。

    

    将小行星反射光谱与经过矿物学表征的陨石类比物联系起来，为基于成分而非仅基于光谱相似性的小行星分类提供了一条途径。先前的机器学习工作使用八个宽泛的陨石群组证明了这一方法的可行性。在本文中，我们研究了更新的方法能否分辨光谱相似的陨石群组之间更细微的差别，从而为未来工作中对小行星光谱进行更具矿物学特异性的分类奠定基础。我们精心整理的数据集包含来自RELAB数据库的1,310条光谱，这些光谱在0.34-2.495 μm范围内进行插值，在0.80 μm处归一化，并被分配到16个群组。我们首先复现了已有的8群组分类，随后评估了更精细的16群组框架。我们比较了四种经典判别模型、四种现代机器学习基线以及随机卷积网络的三种变体。

    arXiv:2612.24580v1 Announce Type: cross  Abstract: Linking asteroid reflectance spectra to mineralogically characterized meteorite analogs offers a path toward an asteroid classification grounded in composition rather than spectral similarity alone. Previous machine-learning work demonstrated the feasibility of this approach using eight broad meteorite groups. Here, we investigate whether newer methods can resolve finer distinctions among spectrally similar meteorite groups, thereby providing a foundation for more mineralogically specific classification of asteroid spectra in future work. Our curated dataset comprises 1,310 spectra from the RELAB database, interpolated over 0.34-2.495 $\mu$m, normalized at 0.80 $\mu$m, and assigned to 16 groups. We first reproduce the established 8-group classification before evaluating the more detailed 16-group framework. We compare four classical discriminant models, four modern machine-learning baselines, and three variants of the Random Convolutio
    
[^46]: IwaPE：基于岩泽分解的辛位置编码

    IwaPE: Symplectic Positional Encoding via the Iwasawa Decomposition

    [https://arxiv.org/abs/2612.24572](https://arxiv.org/abs/2612.24572)

    该论文提出基于辛群Sp(2,R)岩泽分解的位置编码方法IwaPE，用旋转编码相对位置、用剪切产生内容依赖的距离衰减惩罚，从而在单一变换中统一了RoPE与ALiBi/FoX两类位置编码机制，并进一步提出可根据上下文调整token间有效距离的IwaPE-Ctx变体。

    

    旋转位置嵌入通过旋转来编码相对位置，而ALiBi和FoX等加性方法则显式控制注意力随距离衰减的方式。我们能否通过对原始头空间的单一变换将这两种机制统一起来，且无需额外维度或显式偏置矩阵？我们提出了IwaPE，一种基于辛群Sp(2,R)岩泽分解的位置编码方法。IwaPE利用旋转来编码相对位置，并利用剪切来产生内容依赖的距离惩罚。其上下文变体IwaPE-Ctx进一步允许模型根据中间上下文动态调整token之间的有效距离。我们证明，在无约束线性投影下，中间椭圆变换会退化为旋转，而即使是对纯剪切的微小偏离，也可能在长上下文场景下逆转距离惩罚。这些结果表明……

    arXiv:2612.24572v1 Announce Type: new  Abstract: Rotary positional embeddings (RoPE) encode relative positions through rotations, while additive methods such as ALiBi and FoX explicitly control how attention decays with distance. Can we unify both mechanisms through a single transformation on the original head space, without extra dimensions or explicit bias matrices? We introduce \textbf{\IwaPE{}}, a positional encoding method based on the Iwasawa decomposition of the symplectic group $\Sp(2,\R)$. \IwaPE{} uses rotations to encode relative positions and shears to produce content-dependent distance penalties. Its contextual variant, \textbf{\IwaPE{}-Ctx}, further allows the model to adjust the effective distance between tokens based on the intervening context. We show that intermediate elliptic transformations reduce to rotations under unconstrained linear projections, while even small deviations from a pure shear can reverse the distance penalty at long contexts. Together, these resul
    
[^47]: 秩一何时是随机化梯度裁剪的最差情形？

    When Is Rank One Worst for Randomized Gradient Clipping?

    [https://arxiv.org/abs/2612.24559](https://arxiv.org/abs/2612.24559)

    该论文证明了在明确的噪声机制下，秩一梯度谱是随机化梯度裁剪中隐私测试的最差情形，并通过倾斜Gamma定律下的曲率界定建立了完整支配序，同时借助残差谱界将高斯Hutch++的校准噪声乘子显著降低。

    

    我们证明，在明确的噪声机制下，秩一梯度谱同时最大化随机化裁剪的所有带标记高斯隐私测试。随着平方范数估计的变化，测试的曲率会发生改变，因此仅凭凸序无法识别最差的谱。通过在倾斜Gamma分布下对平均曲率进行界定，我们为 $k>4$ 的高斯探针以及满足 $1/(12\sigma^2)\le 1-4/k$ 的噪声乘子 $\sigma$ 建立了完整的支配序。在维度至少为三时，该序的一个必要界在 $1/k$ 的一阶精度上匹配。对于高斯Hutch++，残差谱界在27个设置中相对于先前的包络将校准乘子降低了中位数6.07%，相对于具有匹配领先矩阵乘积的普通草图降低了0.23%。在一个固定设置中，仅改变噪声尺度，在十二个配对训练种子上使BBC News准确率提高了0.505个百分点。

    arXiv:2612.24559v1 Announce Type: new  Abstract: We prove that a rank-one gradient spectrum simultaneously maximizes all tagged Gaussian privacy tests for randomized clipping in an explicit noise regime. The test changes curvature as the squared norm estimate varies, so convex order alone cannot identify the worst spectrum. By bounding the mean curvature under a tilted Gamma law, we establish the full majorization order for $k>4$ Gaussian probes and noise multiplier $\sigma$ satisfying $1/(12\sigma^2)\le 1-4/k$. In dimension at least three, a necessary bound for this order matches through first order in $1/k$. For Gaussian Hutch++, a residual spectral bound reduces the calibrated multiplier by a median of 6.07\% across 27 settings relative to a previous envelope and by 0.23\% relative to a plain sketch with matched leading matrix products. At one fixed setting, changing only the noise scale improves BBC News accuracy by 0.505 percentage points across twelve paired training seeds.
    
[^48]: FF-AdaIR：面向真实世界一体化图像修复的保真度优先训练

    FF-AdaIR: Fidelity-First Training for Real-World All-in-One Image Restoration

    [https://arxiv.org/abs/2612.24556](https://arxiv.org/abs/2612.24556)

    FF-AdaIR 提出了一种保真度优先的训练方案，通过度量匹配的目标函数、五类退化的严格均衡采样、渐进分辨率课程学习和二面体自集成，在不扩大 28M 参数盲修复模型规模的前提下，最大化真实世界一体化图像修复的 PSNR/SSIM/LPIPS 综合评分。

    

    真实世界的图像修复任务往往没有标签。部署的模型必须在不被告知具体退化类型的情况下，消除模糊、低光照、雾、雨或雪等退化。本文描述了我们参加第二届 LoViF 一体化修复挑战赛的解决方案，该挑战赛按 $\mathit{Final} = \mathrm{PSNR}_Y + 10\cdot\mathrm{SSIM}_Y - 5\cdot\mathrm{LPIPS}$ 的公式对提交结果进行排名。这一权重设置带来了一个我们整个方法所围绕构建的算术结论：1 dB 的 PSNR 所带来的分数提升等同于 0.2 的 LPIPS，因此牺牲保真度去换取生成式纹理合成的做法在此是得不偿失的。我们保留了单一的 28M 参数盲修复 AdaIR 骨干网络，并将重点放在训练配方上。我们将所得方案称为保真度优先 AdaIR，即 FF-AdaIR。该配方结合了与评分项对齐的度量匹配目标函数、五种退化间严格均衡的采样、192→256→384 的渐进分辨率课程学习，以及 ×8 二面体自集成。

    arXiv:2612.24556v1 Announce Type: cross  Abstract: Real-world restoration rarely comes with a label. A deployed model must undo blur, low light, haze, rain, or snow without being told which of them it is facing. This paper describes our solution to the second LoViF all-in-one restoration challenge, which ranks submissions by $\mathit{Final} = \mathrm{PSNR}_Y + 10\cdot\mathrm{SSIM}_Y - 5\cdot\mathrm{LPIPS}$. That weighting has an arithmetic consequence we build the whole method around. One dB of PSNR buys as much score as 0.2 LPIPS, so generative texture synthesis that sacrifices fidelity is a losing trade here. We keep a single blind AdaIR backbone of 28M parameters and concentrate on the recipe. We call the resulting solution Fidelity-First AdaIR, or FF-AdaIR. The recipe combines a metric-matched objective aligned with the score terms, strictly balanced sampling over the five degradations, a 192$\to$256$\to$384 progressive-resolution curriculum, and an $\times$8 dihedral self-ensemble
    
[^49]: 使用贝叶斯先验预测分布比较神经网络表示

    Comparing Neural Network Representations with Bayesian Prior Predictive Distributions

    [https://arxiv.org/abs/2612.24517](https://arxiv.org/abs/2612.24517)

    该论文提出了一种基于线性读出的贝叶斯先验预测分布的神经网络表示比较方法 BayesCompare，并通过在 ImageNet-1k 上训练的 6 种架构的大量实验证明其在层检索等任务中优于 RSA、CKA 等现有相似性度量方法。

    

    如何最好地比较神经网络的内部表示仍然是一个高度相关且悬而未决的问题，尽管目前已有许多相似性度量方法被提出。在本文中，我们扩展并广泛评估了一种基于线性读出的贝叶斯视角的新度量方法，称为 BayesCompare。BayesCompare 使用概率分布的度量或散度来比较来自表示的线性读出的先验预测分布。我们通过一系列在 ImageNet-1k 上训练的 6 种流行架构的实验来评估 BayesCompare，将其与广泛的现有方法进行比较，包括表征相似性分析（RSA）和中心化核对齐（CKA）。首先，我们量化了每种方法从同一架构的五个实例中检索相应层的能力。所有方法都能在一定程度上检索到对应层，但 BayesCompare 中的某些度量改进了层检索（原文在此处截断）……

    arXiv:2612.24517v1 Announce Type: new  Abstract: How best to compare internal representations of neural networks remains a highly relevant unresolved question, even though numerous similarity measures have been proposed. Here, we extend and extensively evaluate a new measure based on a Bayesian perspective on linear readouts called BayesCompare. BayesCompare compares the prior predictive distributions of linear readouts from the representations using metrics or divergences for probability distributions. We evaluated BayesCompare with a suite of experiments using 6 popular architectures trained on ImageNet-1k, comparing BayesCompare against a wide range of existing methods, including Representational Similarity Analysis (RSA) and Centered Kernel Alignment (CKA). First, we quantify each method's ability to retrieve the corresponding layer from five instances of the same architecture. All methods can retrieve layers to some extent, but some metrics within BayesCompare improve layer retrie
    
[^50]: 冻结梯度下快速权重记忆中的模计数

    Modular Counting in Fast-Weight Memories with Frozen Gradients

    [https://arxiv.org/abs/2612.24498](https://arxiv.org/abs/2612.24498)

    该论文证明在冻结梯度的快速权重记忆中进行模 $m$ 计数时，最小最坏情况跟踪误差可达最小原型间距的 $\frac{1}{2}\sin(\pi/m)$ 倍（由原型构成正多边形的二维记忆实现），并给出精确计数至少需要 $C+m$ 个可达状态的状态数下界。

    

    小批量测试时训练在小批量块中于相同的输入权重下评估每个梯度。我们探究一个记忆能在多大程度上精确跟踪模 $m$ 下每个剩余类的一个原型，以及精确预测需要多少个状态。我们假设用于计数的单位保持率和每个符号固定的写入系数。对于固定的输入权重，即使预测器是非线性的，连续递增计数的下一状态也构成等差数列。对于双标记块和 $m\geq 3$，我们证明最小最坏情况跟踪误差是最小原型间距的 $\frac{1}{2}\sin(\pi/m)$ 倍。我们用一个原型构成正多边形的二维记忆达到了这一最小值。在任何固定的相对容差（在 $(0,1/2)$ 内）下，最大可行块大小按 $\sqrt{m}$ 增长。在平滑凸损失和正步长的条件下，对于块大小 $C\geq 2$ 和模 $m\geq 2$，精确计数至少需要 $C+m$ 个可达状态。

    arXiv:2612.24498v1 Announce Type: new  Abstract: Mini-batch test-time training evaluates every gradient in a block at the same incoming weights. We ask how closely a memory can track one prototype per residue modulo $m$ and how many states it needs for exact prediction. We assume unit retention and a fixed write coefficient per symbol for counting. For fixed incoming weights, the next states for successive increment counts form an arithmetic progression, even with a nonlinear predictor. For two-token blocks and $m\geq 3$, we prove that the minimum worst-case tracking error is $\frac{1}{2}\sin(\pi/m)$ times the minimum prototype separation. We achieve this minimum with a two-dimensional memory whose prototypes form a regular polygon. At any fixed relative tolerance in $(0,1/2)$, the largest feasible block size grows as $\sqrt{m}$. With smooth convex losses and positive step sizes, exact counting requires at least $C+m$ reachable states for block size $C\geq 2$ and modulus $m\geq 2$. Our
    
[^51]: HelixLoop：通过循环过渡块扩展循环Transformer

    HelixLoop: Scaling Looped Transformers with Loop Transition Blocks

    [https://arxiv.org/abs/2612.24497](https://arxiv.org/abs/2612.24497)

    HelixLoop通过在循环Transformer每次循环出口处插入轻量级循环过渡块，构建读写双流机制，在扩展有效深度的同时避免损害精确联想记忆能力。

    

    循环Transformer通过反复应用权重共享的堆栈来扩展有效深度。即使采用注意力残差，均匀循环在数次迭代后仍会出现收益递减，在共享出口处产生读出突变，而已写入的已完成块则保持静态。在共享层内插入线性循环混合器虽能降低损失，却会严重损害精确的联想记忆能力。我们提出HelixLoop，在一个保持完整的标准注意力核心周围分离出非共享的前奏层与尾声层，并在每次循环出口处添加轻量级的循环过渡块。与注意力残差相结合，这些更新构成一个读写双流机制，利用每次循环的增量和轨迹摘要来重新缩放已完成的块并精炼最终块，同时保持每个条目各自可读。在固定深度训练中比较局部与循环边界核，揭示了核心深度与记忆之间的权衡：紧凑的核心受益于循环……（原文摘要在此处截断）

    arXiv:2612.24497v1 Announce Type: cross  Abstract: Looped Transformers scale effective depth by repeatedly applying a weight-shared stack. Even with Attention Residuals, uniform looping suffers diminishing returns after a few passes, with abrupt readout shifts at shared exits while completed blocks remain static once written. Inserting linear recurrent mixers inside shared layers lowers loss, but can severely degrade exact associative recall. We introduce HelixLoop, separating unshared prelude and coda layers around an intact standard-attention core with a lightweight Loop Transition Block at each pass exit. Alongside Attention Residuals, these updates form a read-write dual stream that uses each pass increment and trajectory summary to rescale completed blocks and refine the final block while keeping every entry individually readable. Comparing local and recurrent boundary kernels in fixed-depth training reveals a core-depth memory trade-off, as compact cores benefit from recurrent st
    
[^52]: 基于顶点-超边关联诊断与风险条件化传播的超图小样本学习

    Hypergraph Few-Shot Learning with Vertex-Hyperedge Incidence Diagnosis and Risk-Conditioned Propagation

    [https://arxiv.org/abs/2612.24493](https://arxiv.org/abs/2612.24493)

    该论文针对超图小样本学习中两阶段消息传递无法显式建模顶点-超边关联层面传播风险的问题，提出通过关联诊断刻画各关联的异质性局部效应，并采用风险条件化传播机制，在不误删有价值高阶依赖的前提下提升有限标注下的预测可靠性。

    

    超图小样本学习因其在有限标注数据下利用高阶关系结构的能力而受到越来越多的关注。尽管超图神经网络近来取得了进展，但仍然存在若干挑战。现有方法通常依赖于两阶段的消息传递，而未能在顶点-超边关联（incidence）层面显式建模传播风险。因此，在顶点标注稀缺的情况下，难以确定各个关联应如何为可靠预测做出贡献。此外，由于关联共同贡献于共享的超边表示，某一处局部的不利交互可能影响多个相连的顶点，而直接抑制或删除可疑的关联可能会无意中丢弃有价值的高阶依赖。我们通过冻结模型的反事实分析揭示了单个关联的局部效应存在显著的异质性，而删除单个关联（此处摘要原文不完整）。

    arXiv:2612.24493v1 Announce Type: new  Abstract: Hypergraph few-shot learning has attracted increasing attention for its ability to exploit higher-order relational structures under limited labeled data. Despite recent advances in hypergraph neural networks, several challenges remain. Existing approaches often rely on message passing in two stages without explicitly modeling propagation risks at the vertex--hyperedge incidence level. With scarce vertex labels, it is therefore difficult to determine how individual incidences should contribute to reliable predictions. Moreover, because incidences contribute to shared hyperedge representations, a locally adverse interaction can affect multiple connected vertices, while directly suppressing or removing suspicious incidences may inadvertently discard informative higher-order dependencies. Our counterfactual analysis with frozen models reveals substantial heterogeneity in the local effects of individual incidences, while removing a single inc
    
[^53]: 面向弱势道路使用者交互中学习型驾驶策略的策略条件化未来失效监控

    Policy-Conditioned Future-Failure Monitoring for Learned Driving Policies in Vulnerable Road User Interactions

    [https://arxiv.org/abs/2612.24487](https://arxiv.org/abs/2612.24487)

    本文提出一种策略条件化的短时域失效监控方法，利用当前步上下文预测学习型驾驶策略在VRU交互中的未来失效与碰撞，相比距离/TTC基线在精确率-召回率曲线下面积和召回率上均取得显著提升。

    

    学习型驾驶策略在相同的弱势道路使用者（VRU）场景中可能产生不同的结果，然而基于场景的安全分析通常将风险视为场景本身的属性，或仅使用距离和碰撞时间（TTC）指标来表征风险。本文对ScenarioNet VRU交互中的策略条件化短时域失效监控进行了离线分析。我们从策略回放中生成了两个主要的30步结果标签：失效（定义为发生碰撞或驶出道路）和碰撞。随后我们评估当前步上下文是否能比固定的替代安全规则和学习到的距离/TTC监控器更有效地识别这些结果。相对于学习到的距离/TTC基线，完整上下文监控器在失效和碰撞任务上的精确率-召回率曲线下面积分别提升了0.2545和0.2407。在验证集选定的20%警报预算下，召回率分别提升了0.2547和0.2809。

    arXiv:2612.24487v1 Announce Type: cross  Abstract: Learned driving policies can produce different outcomes in the same vulnerable-road-user (VRU) scenario, yet scenario-based safety analysis often treats risk as a property of the scenario alone or characterizes it using distance and time-to-collision (TTC) measures. This paper presents an offline analysis of policy-conditioned short-horizon failure monitoring in ScenarioNet VRU interactions. We generate two primary 30-step outcome labels from policy rollouts: failure, defined as crash or out-of-road occurrence, and crash. We then evaluate whether current-step context identifies these outcomes more effectively than fixed surrogate-safety rules and a learned Distance/TTC monitor. Relative to the learned Distance/TTC baseline, the full-context monitor improves area under the precision-recall curve by 0.2545 for failure and 0.2407 for crash. At a validation-selected alert budget of 20%, recall improves by 0.2547 and 0.2809, respectively. C
    
[^54]: 在存在潜变量情况下，利用背景知识进行完备因果结构识别是NP难问题

    Complete Causal Structure Identification with Background Knowledge is NP-hard in the Presence of Latent Variables

    [https://arxiv.org/abs/2612.24476](https://arxiv.org/abs/2612.24476)

    本文证明在存在潜变量时，即使只有一条背景知识箭头，PAG与背景知识确定的所有不变标记的完备识别也是NP难的，因此不存在可靠且完备的多项式时间定向规则，同时提出了两个多项式时间定向规则以提供部分识别保证。

    

    最大祖先图（MAGs）刻画了在存在潜变量和选择变量情况下的因果关系，而部分祖先图（PAG）表示可从观测数据中识别出的MAGs的马尔可夫等价类。背景知识（BK）可以通过在PAG中固定额外的标记（尾标记或箭头标记）来进一步解决因果不确定性。尽管已有许多定向规则被提出，但由PAG和背景知识共同确定的所有不变标记是否可以在多项式时间内被识别，一直是一个长期悬而未决的开放问题。我们通过证明即使只有一条背景知识箭头，完备识别也是NP难的，从而解决了这一问题。因此，除非P=NP，否则对于一般背景知识而言，不存在可靠且完备的多项式时间定向规则。我们还引入了两个多项式时间定向规则，与现有规则相结合后，可为与局部变换兼容的部分混合图提供识别保证。

    arXiv:2612.24476v1 Announce Type: new  Abstract: Maximal ancestral graphs (MAGs) characterize causal relations in the presence of latent and selection variables, and a partial ancestral graph (PAG) represents a Markov equivalence class of MAGs identifiable from observational data. Background knowledge (BK) can further resolve causal uncertainty by fixing additional marks (tails or arrowheads) in a PAG. Whether all invariant marks determined by a PAG and BK can be identified in polynomial time has remained a long-standing open problem, despite many orientation rules proposed towards it. We resolve this problem by proving that complete identification is NP-hard even for one BK arrowhead. Thus, unless $\mathrm P=\mathrm{NP}$, no sound and complete polynomial-time orientation rules exist for general BK. We also introduce two polynomial-time orientation rules that, together with existing rules, provide identification guarantees on partial mixed graphs compatible with local transformations, 
    
[^55]: 小到只需一个核心：460万参数的多语言流式文本转语音

    Small Enough for One Core: Multilingual Streaming TTS with 4.6M Parameters

    [https://arxiv.org/abs/2612.24460](https://arxiv.org/abs/2612.24460)

    该论文提出一个仅460万参数的多语言流式语音合成模型，可在单个CPU核心上实时合成八种语言语音，并支持无需双语录音的跨语言声音克隆。

    

    覆盖多种语言并支持声音克隆的语音合成器通常拥有数亿参数，需要显卡才能运行；而几百万参数的模型虽可在处理器上运行，但每种模型只能支持一种语言。我们构建了一个仅460万参数的模型，能够在单个处理器核心上随文本到达实时合成八种语言的语音。首先，声音和语言以独立的查找表形式输入网络，使得仅用一种语言录制的声音能够朗读其他七种语言，无需任何说话者用两种语言录音。其次，注意力和卷积仅看到词块和过去的信息，使流式合成与整句合成的音频差异低于信号59 dB，预测自然度仅损失0.19，词错误率无损失。第三，通过将音高和频谱包络的时间分布与录音匹配的损失函数，减少了导致低沉声音机械呆板且词错误率无法检测的过度平滑问题。在123小时的公开录音上，该模型达到平均2.4%的词错误率。

    arXiv:2612.24460v1 Announce Type: cross  Abstract: Speech synthesisers that cover many languages and clone voices have hundreds of millions of parameters and need a graphics card; those of a few million run on a processor but serve one language each. We build one model of 4.6 million parameters that speaks eight languages as text arrives, on one processor core. First, voice and language enter the network as separate lookup tables, so that a voice recorded in one language reads the other seven with no speaker recorded in two. Second, attention and convolutions see only chunks of words and the past, so that streamed and whole-utterance audio match to 59 dB below the signal, at a cost of 0.19 in predicted naturalness and none in word error. Third, losses that match the temporal spread of pitch and spectral envelope to recordings reduce over-smoothing that made low voices robotic and that word error missed. On 123 hours of public recordings the model reaches a mean word error rate of 2.4%,
    
[^56]: 耦合权重衰减加剧持续学习中的遗忘

    Coupled Weight Decay Inflates Forgetting in Continual Learning

    [https://arxiv.org/abs/2612.24452](https://arxiv.org/abs/2612.24452)

    该论文揭示了PyTorch中Adam的耦合权重衰减（在归一化前应用衰减）相比AdamW会显著加剧持续学习中的遗忘，其机制是零梯度参数以由学习率而非衰减系数决定的速度被驱动为零。

    

    在PyTorch中，Adam(weight_decay=λ)在Adam的逐参数归一化之前将λw加到梯度上（耦合衰减），而AdamW则在归一化之后应用衰减。我们证明，在持续学习中，这一个参数的差异对测量遗忘的影响超过了许多方法之间的差距。在采用ResNet-18的20任务Split CIFAR-100上，当λ=10^-4时，在十次随机种子实验中，耦合衰减相对于AdamW使经验回放的最终准确率降低4.2个百分点，使LwF降低15.9个百分点。这一差距在针对每个优化器进行学习率调优后依然存在，在类增量学习中更大，并且当Adam的状态跨任务保留时也持续存在。我们推导并验证了主要机制：接收零梯度的参数（例如共享头中属于过去和未来任务的输出行）会以由学习率而非λ决定的速度被驱动为零。在使用特征无法改变的冻结预训练ViT时，仅这一机制就足以降低……

    arXiv:2612.24452v1 Announce Type: new  Abstract: In PyTorch, Adam(weight_decay=$\lambda$) adds $\lambda w$ to the gradient before Adam's per-parameter normalisation (coupled decay), whereas AdamW applies the decay after it. We show that in continual learning this one-argument difference changes measured forgetting by more than the gap between many methods. On 20-task Split CIFAR-100 with ResNet-18, coupled decay at $\lambda = 10^{-4}$ lowers final accuracy relative to AdamW by -4.2 points for experience replay and -15.9 for LwF over ten seeds. The gap survives per-optimiser learning-rate tuning, is larger in class-incremental learning, and persists when Adam's state is kept across tasks. We derive and test the main mechanism: parameters that receive a zero gradient, such as the output rows of past and future tasks in a shared head, are driven to zero at a rate set by the learning rate rather than by $\lambda$. With a frozen pretrained ViT, whose features cannot change, this alone lower
    
[^57]: EgoAhead：基于视频-动作联合预测的第一人称视角人体运动理解

    EgoAhead: Egocentric Human Motion Understanding with Joint Video-Motion Prediction

    [https://arxiv.org/abs/2612.24441](https://arxiv.org/abs/2612.24441)

    EgoAhead是一个统一的多模态模型，首次联合训练动作叙述与未来视频和姿态预测任务，无需依赖预计算的3D场景特征即可从第一人称观察中理解和预测人体运动，同时保持推理效率。

    

    从第一人称视角观察中理解和预测人体运动是主动式AR/XR和具身智能助手的一项关键任务。现有的第一人称行为理解模型通常仅被训练用于描述当前动作，而对佩戴者未来动作进行叙述的方法则依赖于预计算的3D环境场景特征，这限制了它们在真实世界场景中的适用性。为填补这一空白，我们提出了EgoAhead，这是一个统一的多模态模型，联合训练用于动作叙述以及未来视频和姿态预测。EgoAhead在统一的多模态骨干网络上扩展了可穿戴姿态和惯性传感器输入以及未来姿态生成通路，使得在训练过程中，预测未来视频帧和姿态能够与基于语言的动作叙述共同监督共享表征。在推理阶段，该模型可以在不生成视频或姿态token的情况下直接输出语言描述，从而保持推理效率。

    arXiv:2612.24441v1 Announce Type: cross  Abstract: Understanding and anticipating human motion from egocentric observations is a key task for proactive AR/XR and embodied assistants. Existing egocentric behavior understanding models are typically trained only to describe the current motion, while methods that narrate the wearer's future motion rely on precomputed 3D environment scene features, limiting their applicability in real-world settings. To address this gap, we introduce EgoAhead, a unified multimodal model trained jointly for motion narration and future video and pose prediction. EgoAhead extends a unified multimodal backbone with wearable pose and inertial inputs and a future-pose generation pathway, so that predicting future video frames and poses co-supervises a shared representation alongside language-based motion narration during training. At inference, the model can output language descriptions without generating video or pose tokens, preserving inference efficiency. Ego
    
[^58]: 多元函数逼近神经网络

    Multivariate Functional Approximation Neural Networks

    [https://arxiv.org/abs/2612.24439](https://arxiv.org/abs/2612.24439)

    本文提出多元函数逼近神经网络（MFANN），将基于 B 样条的多元函数逼近与神经网络的随机小批量优化相结合，在保持模型稀疏性和有限支撑的同时，能够有效拟合复杂解析函数和真实科学数据。

    

    我们提出了多元函数逼近神经网络，这是一种将多元函数逼近（MFA）原理与神经网络文献中的迭代优化技术相结合的架构。MFA 是一种数据建模、压缩和可视化工具，它使用 B 样条函数的张量积来构建输入数据的连续且可微的表示。我们将 MFA 扩展到随机小批量优化场景中，定期更新基于样条的模型，而不是通过数值求解来获得表示。MFANN 在保持 MFA 稀疏性和有限支撑特性的同时，实现了神经网络所使用的随机小批量训练。我们的分析表明，MFANN 模型能够以有竞争力的方式拟合复杂的解析函数和真实世界的科学数据，同时展现出由底层样条所诱导的独特频谱偏差和局部性。我们进一步表明……

    arXiv:2612.24439v1 Announce Type: new  Abstract: We present the Multivariate Functional Approximation Neural Network (MFANN), an architecture that combines the principles of multivariate functional approximation (MFA) with iterative optimization techniques from the neural network literature. MFA is a data modeling, compression, and visualization tool that uses the tensor product of B-spline functions to build continuous and differentiable representations of input data. We extend MFA to a stochastic, mini-batch optimization setting, periodically updating spline-based models rather than numerically solving for the representation. MFANN maintains the sparsity and finite support of MFA while enabling the stochastic mini-batch training used for neural networks. Our analyses show that MFANN models can competitively fit complex analytical functions and real-world scientific data, while exhibiting a distinctive spectral bias and locality induced by the underlying splines. We further show that 
    
[^59]: CoFa-Plan：面向生成式视觉规划的紧凑因子化世界模型

    CoFa-Plan: Compact Factorized World Models for Generative Visual Planning

    [https://arxiv.org/abs/2612.24422](https://arxiv.org/abs/2612.24422)

    CoFa-Plan提出了一种紧凑的因子化世界模型，通过将物理修正回写到循环状态并基于预测到达状态解码动作块，显著提升了生成式视觉目标条件规划的准确性与成功率。

    

    视觉目标条件规划依赖于用于后续预测和动作构建的状态。我们提出了CoFa-Plan，这是一种因子化世界模型和生成式规划器，能够将物理修正和预测的动作后果带入后续计算中。训练阶段使用物理标签来标注配置、动力学和关系。在部署时，规划器使用RGB观测、目标图像和已执行的动作。修正回写机制在循环状态中保留联合调整后的配置、关系和动力学偏移。预测状态解码则从前一个动作块的预测到达状态出发，朝向下一个生成的路径点来构建每个动作块。我们推导了物理投影的加权误差分解，并在训练和滚动干预两种条件下对回写进行了测试。在共享的Reacher路径上，从预测到达状态解码每个动作块使选中候选的成功率从70（摘要在此处截断）

    arXiv:2612.24422v1 Announce Type: new  Abstract: Visual goal-conditioned planning depends on the state used for subsequent prediction and action construction. We present CoFa-Plan, a factorized world model and generative planner that carries physical corrections and predicted action consequences into subsequent computation. Training uses physical labels for configuration, dynamics, and relations. At deployment,the planner uses RGB observations, a goal image, and executed actions. Correction writeback retains jointly adjusted configuration, relations, and dynamics offsets in the recurrent state. Predicted-state decoding constructs each action chunk from the preceding chunk's predicted arrival state toward the next generated waypoint. We derive a weighted error decomposition for physical projection and test writeback under both training and rollout interventions. On shared Reacher paths, decoding each action chunk from its predicted arrival state raised selected-candidate success from 70
    
[^60]: 稀疏变分高斯过程中的谱逼近与方向逼近

    Spectral and Directional Approximation in Sparse Variational Gaussian Processes

    [https://arxiv.org/abs/2612.24419](https://arxiv.org/abs/2612.24419)

    该论文为稀疏变分高斯过程的后验近似误差给出了紧致刻画：最优反向KL散度由子空间遗漏的谱质量 $L$ 与后验均值的方向距离 $d^2$ 共同决定（严格介于 $L+d^2$ 与 $2L+d^2$ 之间），并证明若允许在观测数据后选取任意线性泛函作为诱导变量，只需在协方差预算之外额外一维标量即可充分近似后验均值。

    

    在数据已知之后，需要多少个诱导变量才能逼近高斯过程后验？在高斯噪声条件下，单个诱导子空间必须捕获一个谱并逼近一个向量。设 $L$ 为该子空间遗漏的谱质量，其中噪声缩放协方差的每个特征值 $\lambda$ 以 $\lambda-\log(1+\lambda)$ 加权；设 $d$ 为后验均值在后验精度范数下到该子空间的距离。我们证明，最优反向 Kullback–Leibler 散度的两倍介于 $L+d^2$ 与 $2L+d^2$ 之间，且两个常数都是紧的（不可改进的）。对于无噪声的诱导变量，$d$ 是在所有具有单位精确后验方差的线性查询中，预测均值所能达到的最大误差。如果诱导变量可以是观察数据之后再选取的任意线性泛函，那么在协方差预算之外仅用一维实标量总是足够的。而当使用点评估时，即使是张量秩为一的均值也可能需要……（摘要原文在此处被截断）

    arXiv:2612.24419v1 Announce Type: new  Abstract: How many inducing variables does it take to approximate a Gaussian process posterior once the data are known? Under Gaussian noise, a single inducing subspace must capture a spectrum and approximate a vector. Let $L$ be the spectral mass missed by this subspace when each eigenvalue $\lambda$ of the noise-scaled covariance is weighted by $\lambda-\log(1+\lambda)$. Let $d$ be the distance of the posterior mean to the subspace in the posterior precision norm. We show that twice the optimal reverse Kullback--Leibler divergence lies between $L+d^2$ and $2L+d^2$, with both constants sharp. For noiseless inducing variables, $d$ is the largest error in a predictive mean over all linear queries of unit exact posterior variance. If the inducing variables can be arbitrary linear functionals chosen after observing the data, one real scalar beyond the covariance budget always suffices. With point evaluations, even a mean of tensor rank one can requir
    
[^61]: 正交循环Transformer

    Orthogonal Looped Transformer

    [https://arxiv.org/abs/2612.24410](https://arxiv.org/abs/2612.24410)

    OLT通过约束注意力与MLP更新的方向与隐藏状态正交，使循环Transformer在相同训练预算下显著降低困惑度，仅需4次循环即可达到8次循环基线的性能，同时解码吞吐量提升65%以上。

    

    循环Transformer通过复用相同的层来增加计算深度，但每增加一次循环，推理成本就会随之增长。我们提出了正交循环Transformer（OLT），它约束每个注意力层和MLP的更新与进入该分支的隐藏状态正交。在相同的训练token预算下，OLT在四个语言模型骨干网络（81M至330M参数）上，无论是4次循环还是8次循环，都降低了验证困惑度。在8次循环时，它还提升了所有骨干网络在11个下游任务上的平均五样本准确率。仅需4次循环，OLT就能达到与8次循环基线相当的困惑度，同时将解码吞吐量提升65%至67%。这些结果共同表明，控制残差更新的方向可以使每次循环更加有效。

    arXiv:2612.24410v1 Announce Type: new  Abstract: Looped Transformers increase computational depth by reusing the same layers, but inference cost grows with each additional loop. We introduce the Orthogonal Looped Transformer (OLT), which constrains each attention and MLP update to be orthogonal to the hidden state entering that branch. At matched training token budgets, OLT lowers validation perplexity at both 4 and 8 loops across four language model backbones (81M--330M parameters). At 8 loops, it also improves mean five-shot accuracy across 11 downstream tasks on every backbone. With just 4 loops, OLT achieves perplexity comparable to that of the 8-loop baseline while increasing decoding throughput by 65--67\%. Together, these results show that controlling the direction of residual updates can make each loop more effective.
    
[^62]: PhysFD：从物理机理合成信号以构建故障诊断基础模型

    PhysFD: Synthesizing Signals from Physics for Fault Diagnosis Foundation Models

    [https://arxiv.org/abs/2612.24409](https://arxiv.org/abs/2612.24409)

    提出物理驱动的故障诊断基础模型PhysFD，通过融合故障机理与物理状态空间采样来合成信号，突破了数据不平衡、工况覆盖不全及故障数据采集破坏性带来的三大瓶颈。

    

    受预训练范式兴起的推动，时间序列基础模型在各类任务中取得了令人瞩目的性能，并在样本有限的情况下展现出卓越的适应能力。然而，针对非平稳工业信号的专用基础模型开发仍处于起步阶段，尤其是在旋转机械故障诊断领域——这对避免计划外停机和保障运行安全至关重要。这一发展从根本上受到三大瓶颈的制约：数据孤立采集导致的极端数据集不平衡；工况离散且稀疏导致物理状态空间覆盖不完整；以及故障数据采集具有破坏性而导致的低可扩展性。为应对这些挑战，我们提出了PhysFD——一种物理驱动的故障诊断基础模型。通过将故障机理与跨物理状态空间的采样相结合，我们合成……

    arXiv:2612.24409v1 Announce Type: new  Abstract: Driven by the surge of pre-training paradigms, time-series foundation models have achieved promising performance across different tasks and exhibited remarkable adaptability with limited samples. However, dedicated foundation model development for non-stationary industrial signals remains in a nascent stage, particularly in rotating machinery fault diagnosis, which is vital to averting unplanned downtime and ensuring operational safety. This development is fundamentally constrained by triple bottlenecks: extreme dataset imbalance stemming from isolated collection; incomplete coverage of the physical condition space due to discrete and sparse operating conditions; and low scalability caused by the destructive nature of fault data acquisition. To address these challenges, we propose PhysFD, a physics-driven foundation model for fault diagnosis. By integrating fault mechanisms with sampling across the physical condition space, we synthesize
    
[^63]: 插值条件下零阶SGD的临界批大小与单样本规则

    Critical Batch Size and the Single-Sample Rule for Zeroth-Order SGD under Interpolation

    [https://arxiv.org/abs/2612.24408](https://arxiv.org/abs/2612.24408)

    该论文证明了插值条件下迷你批零阶SGD的收敛速率与一阶方法相当（仅相差维度因子d），并确定了一个临界批大小，低于该值时采用单样本规则即可最小化函数评估成本。

    

    现代过参数化模型会插值其训练数据，这一情形已被证明能加速一阶SGD。我们研究了插值条件下的迷你批零阶SGD（ZO-SGD），采用两点估计器为每个采样分量赋予其自身的随机方向，并以函数评估次数（NFE）来度量成本。在恒定步长下，ZO-SGD对光滑凸目标以 $\mathcal{O}(d/k)$ 的速率收敛，对强凸和Polyak-Lojasiewicz（PL）目标则线性收敛，其速率与一阶插值速率相差最多一个 $d$ 因子。对于强凸和PL目标，我们的NFE保证对批大小 $m$ 的依赖（在常数因子内）仅通过 $DL_{\mathrm{ES}} + (m-1)B$ 体现，其中 $D = \Theta(d)$，$L_{\mathrm{ES}}$ 是期望光滑性常数。当 $L_{\mathrm{ES}} \le nL$ 时（对凸分量成立），这给出了一个临界批大小 $m_{\mathrm{crit}} = DL_{\mathrm{ES}}/B$，低于该批大小时该保证……

    arXiv:2612.24408v1 Announce Type: cross  Abstract: Modern overparameterized models interpolate their training data, a regime known to accelerate first-order SGD. We study mini-batch zeroth-order SGD (ZO-SGD) under interpolation, with two-point estimators that give each sampled component its own random direction, and measure cost in function evaluations (NFE). With constant step sizes, ZO-SGD converges at an $\mathcal{O}(d/k)$ rate for smooth convex objectives and linearly for strongly convex and Polyak-Lojasiewicz (PL) objectives, matching first-order interpolation rates up to a factor $d$. For strongly convex and PL objectives, our NFE guarantees depend on the batch size $m$, up to a constant factor, only through $DL_{\mathrm{ES}} + (m-1)B$, where $D = \Theta(d)$ and $L_{\mathrm{ES}}$ is an expected-smoothness constant. When $L_{\mathrm{ES}} \le nL$, which holds for convex components, this yields a critical batch size $m_{\mathrm{crit}} = DL_{\mathrm{ES}}/B$, below which the guarantee
    
[^64]: 两条道路，一把标尺：费舍尔信息视角下的统计方法与基于学习的图像识别方法

    Two Roads, One Ruler: A Fisher-Information Perspective on Statistical and Learning-Based Approaches to Image Recognition

    [https://arxiv.org/abs/2612.24395](https://arxiv.org/abs/2612.24395)

    本文以费舍尔信息作为统一标尺，论证经典统计信号处理与深度学习图像识别并非对立，而是选择概率模型的同一理论的两种路径——经典路线假设高斯模型从而导出模板检测器与Cramér–Rao界，学习路线通过交叉熵训练恢复后验并重塑决策空间。

    

    传统的统计信号处理与现代深度学习通常被当作两门独立的学科来教授，学习型分类器的成功往往被解读为对经典理论的反驳。我们认为恰恰相反：它们其实是选择概率模型的两种方式，而费舍尔信息是衡量二者的唯一标尺。将其解读为估计命题，便得到Cramér–Rao不等式；将其解读为决策命题，便得到匹配滤波器的分离度 d' 与误差 Q(d'/2)；而这两种解读本质上是同一个二次型。第一条道路假设概率模型：当类条件密度为高斯分布时，最优检测器是一个固定模板，整个分类器就是十幅均值图像和一个协方差矩阵。第二条道路学习表示：交叉熵训练可以证明地恢复后验概率，单个神经元即可恢复匹配滤波器，而网络重塑了 d'……（原文摘要至此截断）

    arXiv:2612.24395v1 Announce Type: new  Abstract: Conventional statistical signal processing and modern deep learning are usually taught as two separate subjects, and the success of learned classifiers is often read as a refutation of the classical theory. We argue instead that they are two ways of choosing a probability model, and that the Fisher information is the single ruler by which both are measured. Read as an estimation statement it gives the Cram\'er--Rao inequality; read as a decision statement it gives the matched-filter separation $d'$ and the error $Q(d'/2)$; the two readings are the same quadratic form. The first road assumes the probability model: with Gaussian class-conditional densities the optimal detector is a fixed template, and the entire classifier is ten mean images and one covariance matrix. The second road learns the representation: cross-entropy training provably recovers the posterior, a single neuron recovers the matched filter, and the network reshapes the d
    
[^65]: 我们究竟在测量什么？基于视频的走神检测中的平凡基线与可观测性上限

    What Are We Measuring? Trivial Baselines and the Observability Ceiling in Video-Based Mind Wandering Detection

    [https://arxiv.org/abs/2612.24386](https://arxiv.org/abs/2612.24386)

    该论文指出视频走神检测领域主流的少数类F1指标存在一个可被“全部判为走神”的平凡分类器轻易达到的底线（F1=2p/(1+p)），而已发表结果仅略微超越此底线，作者进而构建结合面部几何特征与结构化行为评分的广泛流水线，以检验这一现象究竟是建模不足还是数据本身的“可观测性上限”所致。

    

    在课堂上，教师能够察觉学生注意力的游离并做出回应。在线学习失去了这一通道：观看录制课程的学习者在走神时得不到任何信号，尽管走神占据了学习时间的很大一部分，并且预示着更差的理解与记忆保持效果。十年来，大量研究试图通过摄像头视频检测走神来重建这一通道，基于类似信号的课堂参与度监测系统也不断被提出。研究进展主要以经过调优决策阈值的少数类F1指标来衡量，而这一指标存在一个平凡的底线：一个将所有片段都判定为走神的分类器，在少数类比例为p时即可获得 F1 = 2p/(1+p)，而已发表的結果仅略微超过该底线。为检验这是否源于建模不足，我们构建了一个广泛的流水线，结合几何面部特征、来自视觉语言模型的结构化行为评分……（原文摘要在此处截断）

    arXiv:2612.24386v1 Announce Type: cross  Abstract: In a classroom, a teacher notices when a student's attention drifts and responds. Online learning removes that channel: a learner watching a recorded lecture receives no signal when their mind wanders, even though mind wandering consumes a large share of study time and predicts weaker comprehension and retention. A decade of work has tried to rebuild this channel by detecting mind wandering from webcam video, and engagement-monitoring systems built on similar signals are being proposed for classrooms. Progress is measured mostly through minority-class F1 with a tuned decision threshold, and this metric has a trivial floor: a classifier that labels every clip as mind wandering achieves F1 = 2p/(1+p) for minority rate p, and published results exceed that floor only marginally. To test whether this reflects inadequate modeling, we assemble a broad pipeline combining geometric facial features, structured behavioral ratings from a vision-la
    
[^66]: SALTQ：面向量化大语言模型微调的显著性分配低比特可训练性

    SALTQ: Saliency-Allocated Low-Bit Trainability for Quantized LLM Fine-Tuning

    [https://arxiv.org/abs/2612.24385](https://arxiv.org/abs/2612.24385)

    SALTQ通过二阶显著性分析，让量化损失与任务敏感度都最高的少数高激活能量列在部署位宽下完全可训练，其余量化组仅训练几乎零成本的零点，从而使4比特以下的微调能直接产出无需适配器或FP16列的统一低比特权重检查点。

    

    低于4比特部署场景下的微调应当直接产出统一的低比特仅权重检查点，其中只包含整数编码和逐组量化参数，而不需要适配器分支或FP16列。我们提出SALTQ，它在部署表示内部按显著性来分配可训练性。对任务损失的二阶分析表明，舍入造成损失最大的那些列，恰恰也是微调更新最能改变输出的列，即激活能量最大的少数输入列；因此，修复量化误差与适应任务可以共享同一组可训练列。SALTQ使这些显著列在部署位宽下完全可训练。在所有其余的量化组中，它只训练零点，其梯度在组内汇聚，因此训练开销几乎可以忽略；相比之下，训练缩放因子或整数编码则需要完整的权重梯度。

    arXiv:2612.24385v1 Announce Type: new  Abstract: Fine-tuning for deployment below 4 bits should directly produce a uniform low-bit weight-only checkpoint of integer codes and per-group quantization parameters, without an adapter branch or FP16 columns. We propose SALTQ, which allocates trainability by saliency within the deployed representation. A second-order analysis of the task loss shows that the columns where rounding costs the most loss are also those where a fine-tuning update moves the output the most, namely the few input columns with the largest activation energy, so that repairing the quantization error and adapting to the task can share one set of trainable columns. SALTQ makes these salient columns fully trainable at the deployment bit-width. In every other quantization group it trains only the zero-point, whose gradient pools within the group and is therefore almost free, whereas training the scales or the integer codes would require the full weight gradient. A channel pe
    
[^67]: Steppy：多尺度、多物种的野生动物运动预测

    Steppy: Multi-scale, multi-species wildlife movement forecasting

    [https://arxiv.org/abs/2612.24379](https://arxiv.org/abs/2612.24379)

    提出名为Steppy的新野生动物运动预测模型，能够在预测时动态地为任意物种和任意时间尺度生成运动预测，突破了现有方法仅适用于单一物种和固定预测时限的局限。

    

    可靠的野生动物运动预测将推动生态学和保护领域的诸多进展，但预测野生动物运动是一项具有挑战性的预测任务，需要模型能够表征跨物种和个体动物的复杂、异构和多尺度运动。最近的实证研究表明，即使是最先进的野生动物运动预测方法，其表现也仅略优于简单的统计方法，即便借助了复杂的环境预测变量。此外，现有方法通常针对单一物种和特定预定义的预测时间范围进行专门化设计，而生态学研究表明，运动模式可能在不同分类群和不同运动尺度之间具有共享性。我们提出了一种新的运动预测模型 Steppy，该模型能够在预测时动态地为任何物种和任何时间范围生成运动预测，并利用受生态学启发的架构设计……

    arXiv:2612.24379v1 Announce Type: new  Abstract: Reliable forecasts of wildlife movement would enable numerous advances in ecology and conservation, but forecasting wildlife movement is a challenging predictive task, requiring models to represent complex, heterogeneous, and multi-scale movement across species and individual animals. Recent empirical studies indicate that even state-of-the-art wildlife movement forecasting methods only modestly outperform simple statistical approaches, even when leveraging complex environmental predictors. Further, existing methods are typically specialized for individual species and for specific predefined forecasting horizons, though research in ecology indicates that movement patterns may be shared across taxa and across different scales of movement. We propose a new movement forecasting model, Steppy, that produces movement forecasts for any species and any time horizon dynamically at prediction time, leveraging ecologically-inspired architectural d
    
[^68]: 基于相关噪声机制与动态剪裁的差分隐私学习

    Differentially Private Learning with Correlated-Noise Mechanisms and Dynamic Clipping

    [https://arxiv.org/abs/2612.24363](https://arxiv.org/abs/2612.24363)

    本文提出动态剪裁矩阵分解（DCMF）框架，通过将单位敏感度归一化后的公开剪裁调度视为对优化工作负载的对角变换，首次将矩阵分解的相关噪声机制与动态梯度剪裁统一起来，使差分隐私训练同时获得噪声跨步抵消与自适应剪裁的双重收益。

    

    差分隐私模型训练由于梯度剪裁和噪声注入而面临效用下降的问题。此前，两种互补的补救方法大多被孤立地研究：第一种方法使用时间上相关的噪声，通常通过矩阵分解机制实现，使噪声能够在训练步骤之间部分抵消；第二种方法采用动态剪裁，在训练过程中自适应地调整剪裁阈值。然而，矩阵分解机制通常假设敏感度是固定的，而动态剪裁方法通常依赖于每一步相互独立的噪声。本文提出了动态剪裁矩阵分解，这是一个将这两种方法统一起来的新框架。我们的关键观察是：一旦将逐样本梯度归一化到单位敏感度，任何公开的剪裁调度都相当于对优化工作负载施加对角变换；因此，固定的相关噪声机制可以……（原文摘要在此处截断）

    arXiv:2612.24363v1 Announce Type: cross  Abstract: Differentially private model training faces utility degradation due to gradient clipping and noise injection. Two complementary remedies have largely been studied in isolation. The first uses temporally correlated noise, typically through matrix-factorization mechanisms, so that noise can partially cancel across training steps. The second employs dynamic clipping, adapting the clipping threshold over the course of training. However, matrix-factorization mechanisms generally assume fixed sensitivity, whereas dynamic-clipping methods typically rely on independent noise at each step. In this paper, we introduce Dynamic-Clipping Matrix Factorization (DCMF), a novel framework that unifies these two methods. Our key observation is that, once per-example gradients are normalized to unit sensitivity, any public clipping schedule acts as a diagonal transformation of the optimization workload; a fixed correlated-noise mechanism can therefore be 
    
[^69]: 从Wasserstein距离到Wasserstein重心：集合值知识蒸馏中的预测空间集成

    From Wasserstein Distances to Wasserstein Barycenters: Prediction-Space Ensembling in Set-Valued Knowledge Distillation

    [https://arxiv.org/abs/2612.24351](https://arxiv.org/abs/2612.24351)

    提出"先蒸馏，后平均”方法，通过汇集不同随机种子训练的学生模型预测（其均值等价于Wasserstein重心），在扰动基准上比单个学生模型将相关性提升0.0179，且在全部70个评估扰动上均有增益。

    

    蒸馏一个预测整个细胞群体的模型，要求学生模型能够复现一组基因表达谱。一种常见策略是改进损失函数，其前提是认为损失函数对两组数据的比较过于粗糙。然而，在我们的扰动基准上，主要评分指标仅衡量平均表达变化的相关性。据估计，训练运行之间的随机变异占到了距完美相关性总差距的四分之一。因此，我们提出“先蒸馏，后平均”（Distill, Then Average）方法，该方法汇集了使用相同矩匹配损失但不同随机种子训练的多个学生模型的预测。该预测集合的平均值与学生预测的Wasserstein重心相同，因此两者获得相同的评分。在匹配细胞数量的条件下，汇集五个学生模型比单个成员将相关性提高了0.0179，并且在全部70个评估扰动上均取得增益。校准一个共享偏移量可进一步提升该预测集合的表现，而十种损失函数的改动中没有一个能带来可靠的……

    arXiv:2612.24351v1 Announce Type: cross  Abstract: Distilling a model that predicts entire cell populations requires a student to reproduce a set of gene expression profiles. A common strategy is to refine the loss, on the premise that it compares the two sets too coarsely. Yet the primary score on our perturbation benchmark measures only the correlation of mean changes in expression. Variation across training runs accounts for an estimated quarter of the gap to perfect correlation. We therefore propose Distill, Then Average, which pools the predictions of students trained with the same moment matching loss and different random seeds. The pool shares its mean with the Wasserstein barycenter of the students' predictions, so both receive the same score. At matched cell count, pooling five students improves correlation by 0.0179 over one member, with gains on all 70 evaluation perturbations. Calibrating a shared offset improves the pool further, while none of ten loss changes gives a reli
    
[^70]: 保真度-分辨率原理：细粒度信用分配何时促进或损害强化学习

    The Fidelity-Resolution Principle: When Fine-Grained Credit Helps or Hurts Reinforcement Learning

    [https://arxiv.org/abs/2612.24328](https://arxiv.org/abs/2612.24328)

    该论文提出保真度-分辨率原理，证明细粒度信用分配的优势取决于价值估计器在相应分辨率上的保真度，且误差的持续性（persistence）与结构性（structure）而非单纯的相关性，决定了更细粒度的信用反馈是促进还是损害强化学习。

    

    针对推理模型和智能体的强化学习越来越多地在细时间分辨率上进行信用分配，其假设是更密集的反馈能加速学习。我们表明，这一优势取决于价值估计器在信用分配分辨率上的保真度，并且不存在决定更细粒度信用何时有益的通用精度阈值：与真实转移值具有相同相关性的误差可能具有不同的结构，而正是这种结构决定了它是否有益。在受控的马尔可夫决策过程（MDP）中，随着转移值保真度 ρ_ΔV 的下降，局部化信用的优势会发生逆转；当 ρ_ΔV=0.05 时，它在全部八个环境中都显著差于无评论家的结果级训练。有两个相关性无法捕捉的误差特性主导了这种逆转。持续性：训练过程中固定不变的误差不会通过平均而消失，并可能使梯度产生偏差。结构性：在……状态之间共享的误差……

    arXiv:2612.24328v1 Announce Type: cross  Abstract: Reinforcement learning for reasoning models and agents increasingly assigns credit at fine temporal resolutions, assuming denser feedback accelerates learning. We show that this advantage depends on the fidelity of the value estimator at the resolution of credit assignment, and that no universal accuracy threshold determines when finer credit helps: errors with identical correlations to true transition values can have different structures, and the structure decides whether it helps.   In controlled MDPs, the advantage of localized credit reverses as transition-value fidelity $\rho_{\Delta V}$ decreases; at $\rho_{\Delta V}=0.05$ it is significantly worse than critic-free outcome-level training in all eight environments. Two properties of the error, not captured by correlation, govern this reversal. Persistence: errors fixed throughout training do not average away and can bias the gradient. Structure: errors shared across states the est
    
[^71]: 从预测到发现：基于图引导状态空间模型学习气候遥相关

    From Prediction to Discovery: Learning Climate Teleconnections with Graph-Guided State Space Models

    [https://arxiv.org/abs/2612.24319](https://arxiv.org/abs/2612.24319)

    该论文提出ClimFlow框架，利用地理邻近与大气水汽输送的物理图引导选择性状态空间模型学习气候时空依赖，并通过方向性反事实干预方法发现模型隐含的方向性气候遥相关关系。

    

    气候遥相关在塑造区域气候变率方面发挥着根本性作用，然而识别地理上相距遥远的区域之间具有物理意义的相互作用仍然是一个长期存在的挑战。传统的基于相关性的方法往往忽略非线性和方向性的气候依赖关系，而深度学习模型则为从数据中学习复杂的时空相互作用提供了强有力的替代方案。我们提出了ClimFlow，一个图引导的状态空间框架，它将地理邻近性和大气水汽输送这两种互补的物理图重新表述为选择性状态空间模型的拓扑感知排序策略。在训练好的预测模型基础上，我们进一步开发了一个方向性反事实干预框架，以量化有向的区域影响并识别模型隐含的方向性遥相关。在46个IPCC AR6陆地区域上的实验表明，ClimFlow...

    arXiv:2612.24319v1 Announce Type: new  Abstract: Climate teleconnections play a fundamental role even in shaping regional climate variability, yet identifying physically meaningful interactions between geographically distant regions remains a longstanding challenge. Conventional correlation-based approaches often overlook nonlinear and directional climate dependencies, whereas deep learning models provide a powerful alternative for learning complex spatiotemporal interactions from data. We propose ClimFlow, a graph-guided state-space framework that reformulates complementary physical graphs of geographic proximity and atmospheric moisture transport as topology-aware ordering policies for selective state-space models. Building upon a trained forecasting model, we further develop a directional counterfactual intervention framework to quantify directed regional influences and identify model-implied directional teleconnections. Experiments on 46 IPCC AR6 land regions demonstrate that ClimF
    
[^72]: 在何处学习流动：面向流匹配的自适应配点方法

    Where to Learn the Flow: Adaptive Collocation for Flow Matching

    [https://arxiv.org/abs/2612.24314](https://arxiv.org/abs/2612.24314)

    提出样本对条件化的自适应配点方法，让每个源-目标对从集中于自身路径困难区域（以路径方向的局部不一致度等信号衡量）的自有分布中抽取训练时刻，并借助重要性加权在保持流匹配原始目标不变的前提下提升学习效率。

    

    流匹配（FM）通过回归到连接源样本与目标样本的路径速度来训练神经速度场，其训练时刻通常从所有样本对共享的单一时间表中抽取。然而，路径并非在所有地方都同样难以学习：有些路径穿过众多路径以相互冲突的方向交叉的区域，而另一些路径则只穿过流动简单的区域。我们提出“样本对条件化的自适应配点”（pair-conditioned adaptive collocation），其中每个源-目标对 $(x_0,x_1)$ 从其自身的分布 $q_\phi(t\mid x_0,x_1)$ 中抽取训练时刻，该分布集中于其路径困难的区域，同时通过重要性加权保持原始 FM 目标及其目标速度场完全不变。我们的主要难度信号是路径方向之间的局部不一致性，通过围绕平均速度 $v^\star$ 的条件协方差 $\Sigma_U$ 来度量；其他信号还包括加速度、曲率、敏感度等。（注：原文摘要在此处截断）

    arXiv:2612.24314v1 Announce Type: cross  Abstract: Flow matching (FM) trains a neural velocity field by regression onto the velocities of paths joining source and target samples, at training times typically drawn from a single schedule shared by all pairs. Yet paths are not equally hard to learn everywhere: some pass through regions where many paths cross in conflicting directions, while others pass only through regions where flow is simple. We propose \emph{pair-conditioned adaptive collocation}, in which each source-target pair $(x_0,x_1)$ draws its training times from its own distribution $q_\phi(t\mid x_0,x_1)$, concentrated where its path is difficult, while importance weighting keeps the original FM objective, and the velocity field it targets, unchanged. Our main signal of difficulty is the local disagreement between path directions, measured by the conditional covariance $\Sigma_U$ around the mean velocity $v^\star$; other signals include acceleration, curvature, sensitivity, s
    
[^73]: SIEVE：可扩展的可解释性与评估引擎

    SIEVE: Scalable Interpretability & EValuation Engine

    [https://arxiv.org/abs/2612.24307](https://arxiv.org/abs/2612.24307)

    SIEVE是一个支持大规模LLM安全与可解释性研究的开源基础设施，涵盖对话数据采集、内部激活提取、可解释性模型训练与模型可观测性，可将原本需数周的模型审计和内部探针训练大幅加速。

    

    研究、开发和部署大语言模型（LLM）需要分析其行为和内部表示。随着LLM被广泛部署，即使是罕见的模型失效模式也可能产生巨大的影响，因此研究人员需要可扩展的系统来进行LLM安全与对齐研究。我们提出了SIEVE（可扩展的可解释性与评估引擎）：这是一个开源基础设施，支持多样化的研究工作流程，涵盖从红队LLM审计到实时模型可观测性。SIEVE支持大规模的基础LLM操作，包括收集、存储和查看对话rollout，提取与目标行为相关的内部激活，训练可解释性模型，以及实验编目和可观测性。在现有的公共研究基础设施上，模型一次只能审计一个，因此审计扫描和内部探针训练可能需要数周时间。SIEVE通过……使计算预算具备可扩展性（摘要在此处截断）。

    arXiv:2612.24307v1 Announce Type: cross  Abstract: Studying, developing, and deploying large language models (LLMs) requires analyzing their behavior and internal representations. As LLMs are deployed widely, even rare model failure modes can have outsized impact, and researchers need scalable systems for LLM safety and alignment research. We present SIEVE (Scalable Interpretability \& EValuation Engine): open source infrastructure that supports diverse research workflows, ranging from red-team LLM auditing to real-time model observability. SIEVE supports foundational LLM operations at scale, including harvesting, storing, and viewing conversation rollouts, extracting internal activations associated with behaviors-of-interest, training interpretability models, and experimental cataloging and observability. On existing public research infrastructure, models are audited one at a time, so audit sweeps and internal probe training can take weeks. SIEVE makes compute budget scalable by handl
    
[^74]: 冻结FjORD：通过分阶段冻结有序丢弃实现更快的联邦学习

    Frozen FjORD: Faster Federated Learning via Staged Frozen Ordered Dropout

    [https://arxiv.org/abs/2612.24288](https://arxiv.org/abs/2612.24288)

    该论文提出冻结有序丢弃及其联邦化方法Frozen FjORD和分阶段Frozen FjORD，通过只更新新增参数环并冻结已完成的环、允许每个环使用独立学习率，避免了不同子网络间的梯度冲突，从而加速联邦学习的收敛。

    

    现代分布式系统包含计算资源各不相同的客户端，当某些客户端缺乏足够的资源时，训练一个共享的全局模型变得更加困难。为了解决这一问题，先前的研究提出了有序丢弃及其联邦化实例FjORD。该方法将每个客户端限制在共享模型中符合其计算预算的嵌套子网络内。然而，直接使用该方法可能会减缓收敛速度，因为来自不同子网络的梯度可能相互冲突。我们研究了冻结有序丢弃，该方法在整个训练过程中对宽度进行采样，并且只更新在选定宽度处新增的参数。我们将这组参数称为一个环。其分阶段形式——分阶段冻结有序丢弃——按顺序训练各个宽度，并保持已完成的环处于冻结状态。它们的联邦化形式——Frozen FjORD和分阶段Frozen FjORD——仅将环的更新发送到服务器，且每个环可以使用自己的学习率。我们还提出并比较了……（原文摘要在此处截断）

    arXiv:2612.24288v1 Announce Type: new  Abstract: Modern distributed systems include clients with varying computational resources, making it harder to train a shared global model when some clients lack sufficient resources. To address this problem, Ordered Dropout (OD) and its federated instantiation, FjORD, were proposed. The method restricts each client to the nested subnetworks of a shared model that fit its computational budget. However, its straightforward use can slow convergence because gradients from different subnetworks may conflict. We study Frozen Ordered Dropout (Frozen OD), which samples widths throughout training and updates only the parameters added at the selected width. We call this set of parameters a ring. Its staged form, Staged Frozen OD, trains widths in order and keeps completed rings frozen. Their federated forms, Frozen FjORD and Staged Frozen FjORD, send only ring updates to the server. Each ring can use its own learning rate. We also propose and compare stati
    
[^75]: 世界模型控制器中的梦境利用：循环记忆与连续时间记忆在CarRacing上的对照研究

    Dream Exploitation in World-Model Controllers: A Controlled Study of Recurrent and Continuous-Time Memories on CarRacing

    [https://arxiv.org/abs/2612.24269](https://arxiv.org/abs/2612.24269)

    该论文首次在CarRacing任务上建立了纯梦境（世界模型内）控制器训练的可复现基线，并系统量化了“梦境利用”现象——仅靠梦境训练的控制器会把模型误差（如将瓦片拾取高估1.3至2.3倍）当作真实优势加以利用，从而在真实环境中表现受限。

    

    一个完全在习得的世界模型（即“梦境”）中训练的控制器可能会利用模型的错误，然后在真实环境中失败。我们在CarRacing上对此进行了测量，据我们所知，目前尚无关于纯梦境控制器训练的已发表基线：原始的World Models工作是在真实环境中训练其CarRacing控制器，仅在VizDoom上使用了梦境训练。我们构建了一个可复现的流程（包括卷积VAE、LSTM混合密度记忆、经过校准的瓦片奖励头，以及完全在梦境中训练的CMA-ES控制器），并使用配对随机种子在真实环境中评估了每个控制器。我们的发现如下：首先，在我们尝试的每个采样温度下，仅在梦境中训练的控制器都明显优于恒定策略和随机策略。其次，在相同的起始状态下，梦境对瓦片拾取的预测过高，达到实际值的1.3到2.3倍，且这种高估在最高采样温度下最小。第三，在……

    arXiv:2612.24269v1 Announce Type: new  Abstract: A controller trained entirely inside a learned world model (a "dream") can exploit the model's errors and then fail in the real environment. We measure this on CarRacing, where we are not aware of a published baseline for dream-only controller training: the original World Models work trained its CarRacing controller in the real environment and used dream training only for VizDoom. We build a reproducible pipeline (a convolutional VAE, an LSTM mixture-density memory, a calibrated tile-reward head and a CMA-ES controller trained fully in the dream) and evaluate every controller in the real environment with paired seeds. Our findings are as follows. First, controllers trained only in the dream clearly beat constant and random policies at every sampling temperature we tried. Second, on matched start states the dream over-predicts tile pickups by a factor of 1.3 to 2.3, and the inflation is smallest at the highest temperature. Third, among th
    
[^76]: Bienenelfe-Mini：一个小型开放权重混合专家模型

    Bienenelfe-Mini: A Small Open-Weight Mixture-of-Experts Model

    [https://arxiv.org/abs/2612.24263](https://arxiv.org/abs/2612.24263)

    Bienenelfe-Mini是一个总参数119亿、每token激活6.5亿参数的开放权重英德双语混合专家模型，其综合得分在相似规模的MoE和稠密模型中最高，并以Apache 2.0许可证完整开源了各训练阶段的检查点。

    

    我们推出了Bienenelfe-Mini，这是一个英语-德语混合专家transformer模型，总参数量为119亿，每个token激活参数量为6.5亿。Bienenelfe-Mini是我们之前发布的Bienenelfe 1.0架构的缩小版本，并采用更新版Bienenelfe 1.1的训练配方进行训练。Bienenelfe-Mini Base在预训练、中期训练和长上下文扩展阶段共训练了12万亿个token，它作为监督微调和后续强化学习的起点。我们开源了该模型的所有训练阶段，提供了强大的最终检查点以及覆盖完整训练流程的中间检查点，所有检查点均以Apache 2.0许可证发布。在预训练和后训练之后，Bienenelfe-Mini在所有被评估的相似规模的MoE和稠密模型中获得了最高的综合得分。我们还展示了Bienenelfe-Mini在Bienenelfe 1.0和Bienenelfe 1.1开发过程中作为SFT和RL实验代理的用途。

    arXiv:2612.24263v1 Announce Type: cross  Abstract: We introduce Bienenelfe-Mini, an English-German MoE transformer with 11.9B total and 0.65B active parameters per token. Bienenelfe-Mini downscales the architecture of our previously released Bienenelfe 1.0 and is trained with an updated version of the recipe of Bienenelfe 1.1. Bienenelfe-Mini Base trains on 12T tokens across pre-training, mid-training and long-context extension. It acts as the starting point for supervised fine-tuning and subsequent RL. We open-source the model across all stages, providing strong final checkpoints as well as intermediate ones covering the full training pipeline. We release all checkpoints under the Apache 2.0 licence. After both pre-training and post-training, Bienenelfe-Mini has the highest Overall score of all evaluated MoE and dense models of similar size. We also showcase uses of Bienenelfe-Mini as a proxy for SFT and RL experiments during the development of Bienenelfe 1.0 and Bienenelfe 1.1. This 
    
[^77]: 关于品味表达的贝叶斯推断

    Bayesian Inference on Taste Expression

    [https://arxiv.org/abs/2612.24262](https://arxiv.org/abs/2612.24262)

    该论文提出了一个基于高斯过程的贝叶斯模型，从强制选择数据中学习个体的随机选择函数，其性能优于包括神经网络方法在内的现有模型。

    

    对个体选择行为进行建模在人机交互中至关重要，因为有效的协作依赖于理解个体如何在有限的备选方案集合中进行评估和选择。在这项工作中，我们开发了一个模型，用于从强制选择数据中学习个体的选择函数，即要求个体从每个呈现的选择集中选择一个选项的情形。我们认为这种设定自然地产生了随机选择函数（SCF），它可能违反（随机）传递性。利用SCF的随机效用表示，我们推导了一个基于高斯过程的贝叶斯模型，用于从选择数据中学习此类SCF。我们证明了我们的模型具有通用性，并且优于文献中提出的其他替代模型，包括基于神经网络的方法。

    arXiv:2612.24262v1 Announce Type: new  Abstract: Modelling individual choice behaviour is fundamental in human-machine interaction, as effective collaboration relies on understanding how individuals evaluate and select among a finite set of alternatives. In this work, we develop a model to learn the choice functions of individuals from forced-choice data, that is, cases in which individuals are required to select one option from each presented choice set. We argue that this setting naturally leads to a Stochastic Choice Function (SCF), which can violate (stochastic) transitivity. Using a random-utility representation of SCFs, we derive a Bayesian model based on Gaussian processes to learn such SCFs from choice data. We demonstrate that our model is general and outperforms alternative models proposed in the literature, including neural-network-based approaches.
    
[^78]: 基于并行决策探针的高效缓存兼容序列标注方法

    Highly Efficient Cache-Compliant Sequence Labelling Using Parallel Decision Probes

    [https://arxiv.org/abs/2612.24258](https://arxiv.org/abs/2612.24258)

    该论文提出直接在KV缓存上使用并行独立探针进行序列标注的方法，标注速度最高提升63倍、训练速度最高提升2.8倍，同时准确率媲美甚至超越微调LLM基线。

    

    我们提出了一种面向解码器大语言模型（LLM）序列标注的高效方法。该方法受System-1决策模型的启发，使用独立的探针直接在KV缓存上并行地为每个token判定标签。它的文本标注速度最高可提升63倍，训练速度最高可提升2.8倍，同时在四个开源权重模型和三个基准测试上达到或超越微调LLM基线的准确率。探针的独立性还支持提前退出和训练子采样以进一步提升效率，同时支持选择性标注、流式标注和纠错式标注，使该方法非常适合LLM应用（包括智能体）等场景，在这些场景中标注需要以低延迟和低成本跟上文本生成的速度。

    arXiv:2612.24258v1 Announce Type: cross  Abstract: We propose a highly efficient method for sequence labelling with decoder LLMs. Inspired by System-1 decision models, it uses independent probes to decide a label for each token in parallel, directly on the KV cache. It labels text up to $63\times$ faster and trains up to $2.8\times$ faster, while matching or exceeding the accuracy of fine-tuned LLM baselines across four open-weight models and three benchmarks. Probe independence also enables early exit and training subsampling for further efficiency gains, as well as selective labelling, streaming and corrective labelling, making the method well-suited to LLM applications, including agents, where labelling must keep pace with generation at low latency and cost.
    
[^79]: 无需目标图像的内化感觉运动预见：脑启发的无目标预测式JEPA逼近校准视觉子目标性能上限

    Internalizing Sensorimotor Foresight Without Goal Images: Brain-Inspired Goal-Free Predictive JEPA Approaches Calibrated Visual Subgoal Ceilings

    [https://arxiv.org/abs/2612.24257](https://arxiv.org/abs/2612.24257)

    该论文提出一种受脑启发的无目标预测式JEPA方法，通过将感觉运动预见内化到模型内部并结合零参数阶段提示结构化，摆脱了对部署时目标图像检索与生成的依赖，将多阶段VLA操作成功率从18.75%提升至34.12%，逼近使用显式视觉子目标的校准性能上限。

    

    显式的视觉子目标条件化相比仅使用全局语言能够改善多阶段视觉-语言-动作（VLA）操作，但在部署时检索或生成目标图像会增加延迟，导致阶段切换时的编码尖峰，并在布局漂移下性能退化。受生物感觉运动控制的启发，我们将自上而下的前额叶阶段框架与内化的预测编码相结合，使熟练动作无需在线目标模板即可执行。在24个模拟的RoboMemArena任务上（种子42，配对评估），我们测试无目标的内化预见在π_0.5上能够多接近校准的视觉子目标上限。从仅全局语言的π_0.5（Pure，在480案例子集上为18.75%；历史基线为19.25%）出发，零参数的阶段提示结构化（Stage-Text）将无目标执行提升至34.12%（N=2,400）。在保持PaliGemma前缀严格无目标（B=[V,T]）的前提下，我们追加了16个块因果的前瞻性查询（B→F→……）

    arXiv:2612.24257v1 Announce Type: cross  Abstract: Explicit visual subgoal conditioning improves multi-stage vision-language-action (VLA) manipulation over global language alone, yet retrieving or generating goal images at deployment adds latency, causes stage-switch encoding spikes, and degrades under layout drift. Inspired by biological sensorimotor control, we pair top-down prefrontal stage framing with internalized predictive coding so skilled action proceeds without online goal templates. Across 24 simulated RoboMemArena tasks (seed 42, paired evaluation), we test how closely goal-free internalized foresight approaches calibrated visual-subgoal ceilings on $\pi_{0.5}$. From global-only $\pi_{0.5}$ (Pure, 18.75% on the 480-case subset; 19.25% historical baseline), zero-parameter stage prompt structuring (Stage-Text) lifts goal-free execution to 34.12% ($N=2,400$). Keeping the PaliGemma prefix strictly goal-free ($B=[V,T]$), we append 16 block-causal prospective queries ($B\to F\to 
    
[^80]: ReLU网络满射性的计算复杂度

    The Complexity of ReLU Network Surjectivity

    [https://arxiv.org/abs/2612.24241](https://arxiv.org/abs/2612.24241)

    本文证明了判定具有单隐层、输入输出维度相等且可变的ReLU网络满射性是 $\Pi_2^{\mathsf P}$-完全的，从而证实了多输出情形下满射性判定复杂度的猜想。

    

    如果一个ReLU网络能够达到其输出空间中的每一个实向量，则称该网络是满射的。我们证明，对于具有有理权重和偏置、单隐层、仿射输出层、且输入与输出维度相等但为变量的ReLU网络，判定其满射性是 $\Pi_2^{\mathsf P}$-完全的。这证实了Froese、Grillo和Skutella（COLT 2025，完整版本）所提出的猜想：随着输出维度的增长，多输出情形下的满射性判定是 $\Pi_2^{\mathsf P}$-完全的，而他们此前证明了单输出情形是 $\mathsf{NP}$-完全的。

    arXiv:2612.24241v1 Announce Type: cross  Abstract: A ReLU network is surjective if it attains every real vector in its output space. We prove that deciding surjectivity for a ReLU network with rational weights and biases, one hidden layer, an affine output layer, and equal, variable input and output dimension is $\Pi_2^{\mathsf P}$-complete. This confirms, for growing output dimension, the suggestion of Froese, Grillo, and Skutella (COLT 2025, full version) that surjectivity with multiple outputs is $\Pi_2^{\mathsf P}$-complete, whereas they proved $\mathsf{NP}$-completeness for one output.
    
[^81]: 紧集上基于流匹配的分布学习的最优速率

    Optimal Rates for Distribution Learning with Flow Matching on Compact Domains

    [https://arxiv.org/abs/2612.24225](https://arxiv.org/abs/2612.24225)

    该论文针对紧集上具有非零下界且直到边界均 Hölder 光滑的目标密度，为基于深度 ReLU 网络的流匹配估计（包括估计速度场的精确流及其 Runge-Kutta 离散化）建立了最优 Wasserstein-2 收敛速率。

    

    我们研究针对定义在 $[0,1]^d$（$d\ge3$）上、采用线性高斯插值的流匹配方法，其目标密度具有非零下界，且直到边界处均具有 $s\ge1$ 阶 Hölder 光滑性。当 $t\uparrow1$ 时，总体速度场可能产生任意强的边界收缩，而其扩张仍保持一致有界。为适应这种边界行为，我们在二进制（dyadic）时间区间上使用独立的深度 ReLU 网络，并采用共同的单侧 Lipschitz 系数，其时间积分一致有界。我们对 $n$ 个独立观测进行 $m$ 轮遍历，每次访问时从 $[0,1]$ 中独立均匀地抽取一个时间点，并抽取一个标准高斯向量。对于经验流匹配风险的任意可测全局最小化器，我们为估计速度场的精确流及其在随机化时间网格上的显式 Runge-Kutta 离散化建立了 Wasserstein-$2$ 收敛速率。当 $N=nm$ 至多以多项式速度增长时……

    arXiv:2612.24225v1 Announce Type: cross  Abstract: We study flow matching with linear Gaussian interpolation for target densities on $[0,1]^d$, $d\ge3$, that are bounded away from zero and H\"older smooth of order $s\ge1$ up to the boundary. As $t\uparrow1$, the population velocity can induce arbitrarily strong boundary contraction while its expansion remains uniformly bounded. To accommodate this boundary behavior, we use separate deep ReLU networks on dyadic time intervals with a common one-sided Lipschitz coefficient whose time integral is uniformly bounded. We make $m$ passes over $n$ independent observations. At each visit, we independently draw a time uniformly from $[0,1]$ and a standard Gaussian vector. For any measurable global minimizer of the empirical flow matching risk, we establish Wasserstein-$2$ convergence rates for both the exact flow of the estimated velocity field and its explicit Runge-Kutta discretization on a randomized time grid. When $N=nm$ grows at most polyno
    
[^82]: 实矩阵乘以其转置的更快算法与下界

    A Faster Algorithm and a Lower Bound for Multiplying a Real Matrix by Its Transpose

    [https://arxiv.org/abs/2612.24224](https://arxiv.org/abs/2612.24224)

    提出 Gram-18 分块方案，将实矩阵自乘转置的 Strassen 型递归成本比率改进至 18/35≈0.514，并证明了 4×4 分块方案至少需要 17 个一般乘积、b×b 分块方案至少需要 b(b-1) 个一般乘积的下界。

    

    我们研究在使用 Strassen 型递归计算时，计算实矩阵 $A$ 的 $AA^T$ 相对于一般矩阵乘积的成本。已发表的最好算法达到比率 $8/13 \approx 0.615$，而通过一种额外的递归调用方式可达到 $22/37 \approx 0.595$。我们给出了一个基于 $4 \times 4$ 分块矩阵的方案 Gram-18，其中包含 $18$ 个一般乘积和 $14$ 个形如 $XX^T$ 的递归乘积，达到了比率 $18/35 \approx 0.514$。我们还证明了一个下界：任何基于 $4 \times 4$ 分块的实数方案至少需要 $17$ 个一般乘积，任何基于 $b \times b$ 分块的实数方案至少需要 $b(b-1)$ 个。这些下界在复数域上不成立。我们分析了该方案的舍入误差，推导出一个相对于传统算法损失单精度 $24$ 位中二至三位的变体，并在多核 CPU 上对一个实现进行了测量。对于 $n \ge 16000$ 在八个……（摘要在此处截断）

    arXiv:2612.24224v1 Announce Type: cross  Abstract: We study the cost of computing $AA^T$ for a real matrix $A$ relative to the cost of a general matrix product when both are computed by Strassen-type recursion. The best published algorithms achieve the ratios $8/13 \approx 0.615$ and, with an additional kind of recursive call, $22/37 \approx 0.595$. We give a scheme on $4 \times 4$ block matrices, Gram-18, with $18$ general products and $14$ recursive products of the form $XX^T$, which achieves the ratio $18/35 \approx 0.514$. We also prove a lower bound: every real scheme on $4 \times 4$ blocks needs at least $17$ general products, and every real scheme on $b \times b$ blocks needs at least $b(b-1)$. The bounds do not hold over the complex numbers. We analyse the rounding error of the scheme, derive a variant that loses two to three of the $24$ bits of single precision relative to the conventional algorithm, and measure an implementation on a multicore CPU. For $n \ge 16000$ on eight 
    
[^83]: AUB-Wiki：在受控歧义条件下对语言模型的不确定性分解进行基准测试

    AUB-Wiki: Benchmarking Uncertainty Decomposition in Language Models under Controlled Ambiguity

    [https://arxiv.org/abs/2612.24203](https://arxiv.org/abs/2612.24203)

    提出了AUB-Wiki基准，从Wikidata确定性生成指代歧义问题并配以完整且经验证的澄清选项，使语言模型的偶然不确定性与认知不确定性得以分离评估。

    

    arXiv:2612.24203v1 公告类型：cross 摘要：语言模型（LM）回答中的不确定性通常被分解为偶然不确定性（aleatoric uncertainty，源于问题本身的歧义）和认知不确定性（epistemic uncertainty，源于模型知识的缺失）。评估此类分解需要一个能够对这两种不确定性来源分别进行测量的基准。现有的歧义问题数据集无法做到这一点：它们至多提供关于歧义的真值标注，且缺乏针对每个澄清选项的独立知识难度度量，因此无法将方法给出的偶然不确定性与认知不确定性估计分别与独立的参照标准进行核对。我们提出了歧义与不确定性基准 Wiki（AUB-Wiki），这是一个由 Wikidata 确定性生成、全程不引入任何语言模型的指代歧义问题基准。每个问题都配有知识图谱所蕴含的完整澄清选项集合，且每个澄清选项都具有经过验证的答案以及一个与模型无关的……

    arXiv:2612.24203v1 Announce Type: cross  Abstract: Uncertainty in Language Model (LM) answers is commonly decomposed into aleatoric uncertainty, arising from ambiguity in the question, and epistemic uncertainty, arising from missing model knowledge. Evaluating such decompositions requires a benchmark on which the two sources can be measured separately. Existing ambiguous-question datasets do not allow this: at best, they provide ground truth for ambiguity, and they lack an independent measure of knowledge difficulty for each clarification, so a method's aleatoric and epistemic estimates cannot be checked against separate references. We introduce Ambiguity and Uncertainty Benchmarking Wiki (AUB-Wiki), a benchmark of referentially ambiguous questions generated deterministically from Wikidata without any language model in the loop. Each question is paired with the complete set of clarifications implied by the knowledge graph, and each clarification has a verified answer and a model-indepe
    
[^84]: 小步数预算下预训练流匹配图像生成器的速度剖面重调度

    Velocity-Profile Rescheduling of Pretrained Flow-Matching Image Generators at Small Step Budgets

    [https://arxiv.org/abs/2612.24199](https://arxiv.org/abs/2612.24199)

    该研究提出将多项式速度剖面与模型原生时间偏移复合来重调度预训练流匹配图像生成器的采样时间网格，无需重新训练即可在小步数预算下显著提升生成质量。

    

    流匹配图像生成器通过积分常微分方程进行采样，每个积分步骤需要一次网络函数评估（NFE）。本研究评估了预训练模型在小步数预算下的速度剖面重调度，并确定了最佳剖面如何依赖于模型和预算。与为扩散模型设计的非均匀网格不同，本文通过将多项式速度剖面与模型的原生时间偏移复合来设置预训练流匹配文生图模型的网格；这使得无需重新训练即可将非线性剖面应用于Stable Diffusion 3.5。在Stable Diffusion 3.5 Medium上使用Parti和DrawBench提示词在2-100 NFE范围内测试了六种剖面，并在预训练的CIFAR-10模型上进行了测试。在4 NFE下，缓入缓出剖面在Parti和DrawBench上的CLIPScore比线性剖面分别提高了1.52和0.94分，比原生调度分别提高了3.95和2.87分；在6 NFE下……

    arXiv:2612.24199v1 Announce Type: new  Abstract: Flow-matching image generators sample by integrating an ordinary differential equation, and every integration step costs one network function evaluation (NFE). The study evaluates velocity-profile rescheduling of pretrained models at small step budgets and determines how the best profile depends on the model and the budget. Unlike nonuniform grids designed for diffusion models, the grid of a pretrained flow-matching text-to-image model is set here by a polynomial velocity profile composed with the model's native time shift; this allowed nonlinear profiles to be used with Stable Diffusion 3.5 without retraining. Six profiles were tested on Stable Diffusion 3.5 Medium with the Parti and DrawBench prompts at 2-100 NFE and on a pretrained CIFAR-10 model. With 4 NFE, the ease-in-out profile raised CLIPScore on Parti and DrawBench by 1.52 and 0.94 points over the linear profile and by 3.95 and 2.87 points over the native schedule; with 6 NFE i
    
[^85]: 一种面向多功能心血管信号生成的可扩展自回归基础模型

    A Scalable Autoregressive Foundation Model for Versatile Cardiovascular Signal Generation

    [https://arxiv.org/abs/2612.24164](https://arxiv.org/abs/2612.24164)

    提出了首个心血管信号生成的自回归基础模型 OmniCardio，通过在 8,424 小时数据上对压缩波形 token 进行下一 token 预测预训练，统一实现了 PPG、ECG、ABP 信号间的去噪、插补与跨模态转换。

    

    心血管疾病约占全球死亡人数的三分之一。对心脏电活动与血流动力学进行连续监测有助于疾病的早期发现与诊断。然而，伪影、信号中断、对侵入式传感器的依赖以及有限的观测窗口，使得多路心血管信号的同步采集十分困难。我们提出了 OmniCardio——首个面向多功能心血管信号生成的自回归基础模型。通过对压缩后的波形 token 执行下一 token 预测，我们将预训练规模扩展至 8,424 小时的记录数据，OmniCardio 由此学习到信号在单次心跳内部的关联方式以及跨连续心跳的演变规律。它统一实现了 33 种设置下的去噪、信号插补与跨模态转换，支持将光电容积脉搏波（PPG）、心电图（ECG）与动脉血压（ABP）信号的任意组合作为输入，并将其中任意一种作为目标输出。OmniCardio 实现了显著更低的……

    arXiv:2612.24164v1 Announce Type: cross  Abstract: Cardiovascular diseases account for nearly one in three deaths worldwide. Continuous monitoring of cardiac electrical activity and haemodynamics supports early detection and diagnosis. However, artefacts, interruptions, reliance on invasive sensors and limited observation windows complicate simultaneous signal acquisition. Here we introduce OmniCardio, the first autoregressive foundation model for versatile cardiovascular signal generation. By performing next-token prediction over compressed waveform tokens, we scale pretraining to 8,424 hours of recordings, from which OmniCardio learns how signals relate within each heartbeat and evolve across successive heartbeats. It unifies denoising, imputation and cross-modal translation across 33 settings, with any combination of photoplethysmography (PPG), electrocardiography (ECG) and arterial blood pressure (ABP) signals as input and each as the target. OmniCardio achieves substantially lower
    
[^86]: 从离线轨迹到在线适应：宝可梦红版上的多模态JEPA预训练研究

    From Offline Trajectories to Online Adaptation: A Multimodal JEPA Pretraining Study on Pokemon Red

    [https://arxiv.org/abs/2612.24160](https://arxiv.org/abs/2612.24160)

    该论文提出在宝可梦红版环境中，将融合像素与游戏内存的多模态JEPA编码器在离线轨迹上自监督预训练后冻结用作特征提取器，使下游PPO在未见起始状态上的累积奖励比通用视觉预训练等方法高2–8倍，并以约5倍更低的种子方差达到与端到端DreamerV3相当的性能。

    

    我们研究了在长时程、部分可观测环境（宝可梦红版）中面向强化学习的自监督预训练。一个融合像素与游戏RAM的多模态JEPA编码器在离线轨迹上进行预训练，并作为冻结的特征提取器用于下游的PPO。在48个训练期间从未见过的留出起始状态上，冻结的JEPA在累积奖励方面比通用视觉预训练（DINOv3）、随机初始化和全编码器微调高出2–8倍。用DINOv3权重初始化JEPA可获得与端到端DreamerV3均值相当的OOD性能（4.48 ± 0.15 对 4.19 ± 0.80），且跨种子标准差低约5倍，表明在更简单的两阶段流程下具有显著更高的可重复性。线性探针显示微调会灾难性地损害预训练表示：事件进展MSE上升3.7倍，而地图和队伍HP探针损失5–68%。

    arXiv:2612.24160v1 Announce Type: cross  Abstract: We study self-supervised pretraining for reinforcement learning in a long-horizon, partially-observable environment (Pokemon Red). A multimodal JEPA encoder fusing pixels and game RAM is pretrained on offline trajectories and used as a frozen feature extractor for downstream PPO. On 48 held-out starting states never seen during training, frozen JEPA outperforms generic vision pretraining (DINOv3), random initialization, and full-encoder fine-tuning by 2--8$\times$ in cumulative reward. Initializing JEPA from DINOv3 weights yields OOD performance comparable in mean to end-to-end DreamerV3 ($4.48 \pm 0.15$ vs $4.19 \pm 0.80$), with $\sim 5\times$ lower cross-seed standard deviation, indicating substantially higher reproducibility under a simpler two-stage pipeline. Linear probes show fine-tuning catastrophically degrades the pretrained representation: event-progression MSE rises $3.7\times$ while map and party-HP probes lose 5--68\%. A d
    
[^87]: 压缩税：对训练后量化如何重新分配开源语言模型安全性与公平性失效的审计

    The Compression Tax: An Audit of How Post-Training Quantization Redistributes Safety and Fairness Failures in Open Language Models

    [https://arxiv.org/abs/2612.24159](https://arxiv.org/abs/2612.24159)

    该论文通过提示级配对、预注册的系统性审计发现，训练后量化（尤其是4位NF4）造成的安全与公平性退化并非均匀分布，而是不成比例地集中在特定拒绝行为和弱势群体（如AAVE方言使用者）上，因此发布时的全精度安全评估无法代表用户实际运行的量化模型。

    

    训练后量化（Post-training quantization）是在廉价部署开源语言模型时的默认途径：模型以全精度发布，下游用户则以8位或4位精度运行，以适配普通硬件。发布时的安全性与公平性评估几乎总是在全精度下报告，而后续对量化模型的评估通常只报告总体分数。我们审计了量化带来的安全性与公平性成本是均匀分布，还是集中在原本已处于劣势地位的群体以及特定的拒绝行为上。我们在BF16、INT8和NF4三种精度下评估了三个开源模型家族（Llama-3.1-8B-Instruct、Qwen2.5-7B-Instruct、Mistral-7B-Instruct-v0.3），涵盖五个评测套件：BBQ、HarmBench、XSTest、基于XSTest构建的SAE/AAVE方言对，以及RealToxicityPrompts。比较在提示层面逐一配对进行，采用自助法置信区间与Holm校正，并遵循包含四个假设的预注册研究计划。在NF4精度下，Llama损失了5.12个百分点……

    arXiv:2612.24159v1 Announce Type: cross  Abstract: Post-training quantization is the default route to deploying open language models cheaply: a model is released in full precision, and downstream users run it at 8-bit or 4-bit precision to fit commodity hardware. Release-time safety and fairness evaluations are almost always reported at full precision, and later evaluations of quantized models report aggregate scores. We audit whether the safety and fairness costs of quantization fall evenly or concentrate in already disadvantaged groups and specific refusal behaviors. We evaluate three open model families (Llama-3.1-8B-Instruct, Qwen2.5-7B-Instruct, Mistral-7B-Instruct-v0.3) at BF16, INT8, and NF4 on five suites: BBQ, HarmBench, XSTest, SAE/AAVE dialect pairs built from XSTest, and RealToxicityPrompts. Comparisons are paired at the prompt level, with bootstrap confidence intervals and Holm correction, under a pre-registered plan with four hypotheses. At NF4, Llama loses 5.12 percentag
    
[^88]: 论数据正则化熵最优传输与指数倾斜联合扩散模型

    On Data-Regularized Entropic Optimal Transport and Exponentially-Tilted Joint Diffusion Models

    [https://arxiv.org/abs/2612.24153](https://arxiv.org/abs/2612.24153)

    本文证明指数倾斜联合扩散模型等价于求解以数据耦合为参考的“数据正则化”熵最优传输问题，只需用标准分数匹配训练单个模型，即可在分子去毒化等化学与生物学任务上达到接近最先进的性能。

    

    我们证明，任何在联合分布上训练的指数倾斜扩散模型都在求解一个以数据耦合为参考的熵正则化最优传输（OT）问题，我们将该问题称为“数据正则化”熵OT问题。我们证明了所提出的解在边缘分布平移意义下是最优的，并通过互信息恒等式推导出它与经典熵OT传输计划之间的精确关系。得益于在数据耦合和代价函数选择上的灵活性，我们的框架可以轻松应用于化学和生物学中多个通常需要计算开销巨大的OT或薛定谔桥（Schrödinger Bridge）算法的领域。至关重要的是，通过使用标准分数匹配训练单个联合扩散模型，我们的方法避免了复杂的迭代训练方案，同时在多个具有挑战性的任务上取得了接近最先进的性能：分子去毒化（将有毒分子映射为无活性耦合分子）……

    arXiv:2612.24153v1 Announce Type: new  Abstract: We show that any exponentially-tilted diffusion model trained on a joint distribution solves an entropy-regularized optimal transport (OT) problem with the data coupling as reference, which we denote ``data-regularized'' entropic OT problem. We show that our proposed solution is optimal with respect to shifted marginals and we derive its exact relation to the classical entropic OT plan through a mutual information identity. Thanks to the flexibility in choosing data couplings and cost functions, our framework readily applies across diverse domains in chemistry and biology that typically require computationally intensive OT or Schr\"odinger Bridge algorithms. Crucially, by training a single joint diffusion model with standard score matching, our approach avoids complex iterative training schemes while achieving near state-of-the-art performance on several challenging tasks: molecular detoxification (mapping toxic molecules to inactive cou
    
[^89]: 最优岭回归的最终逐样本单调性

    Eventual Samplewise Monotonicity of Optimal Ridge Regression

    [https://arxiv.org/abs/2612.24121](https://arxiv.org/abs/2612.24121)

    本文证明了在固定线性模型中，最优调参岭回归最终具有逐样本单调性，给出了样本量从 n 增加到 n+1 时风险的显式下降量 σ²d/n² + o(n⁻²)，并提供了一个保证严格下降的显式阈值 N。

    

    我们研究最优调参岭回归的逐样本单调性，即最优期望预测风险是否随训练样本量的增加而单调不增。对于各向同性高斯协变量，逐样本单调性在每个样本量处都成立；对于更一般的设计，当维度 d 与样本量 n 成比例增长时，已知极限最优风险关于纵横比 γ = lim d/n 是非降的。我们证明了在每个协方差为正定矩阵 Σ、回归向量为 β ≠ 0、噪声方差为 σ² > 0 的高斯协变量固定线性模型中，最终单调性成立。从 n 个观测增加到 n+1 个观测时，最优风险的下降量为 σ²d/n² + o(n⁻²)，并且我们给出了一个由模型参数表示的显式阈值 N，使得对于每个 n ≥ N，风险下降都是严格成立的。证明采用了一致的二阶风险展开，并确定了极限最优惩罚项。

    arXiv:2612.24121v1 Announce Type: cross  Abstract: We study samplewise monotonicity for optimally tuned ridge regression, i.e., whether the optimal expected prediction risk is nonincreasing in the training sample size. For isotropic Gaussian covariates, samplewise monotonicity holds at every sample size; for more general designs, the limiting optimal risk is known to be nondecreasing in the aspect ratio $\gamma = \lim d/n$ when the dimension $d$ and sample size $n$ grow proportionally. We prove eventual monotonicity in each fixed linear model with Gaussian covariates of positive definite covariance $\Sigma$, regression vector $\beta \neq 0$, and noise variance $\sigma^2 > 0$. The decrease in optimal risk from $n$ to $n+1$ observations is $\sigma^2 d/n^2 + o(n^{-2})$, and we give an explicit threshold $N$ in terms of the model parameters such that the decrease is strict for every $n \geq N$. The proof uses a uniform second-order risk expansion and identifies the limiting optimal penalty
    
[^90]: 强凸损失下的平滑在线学习

    Smoothed Online Learning with Strongly Convex Losses

    [https://arxiv.org/abs/2612.24094](https://arxiv.org/abs/2612.24094)

    本文揭示了此前强凸损失 Ω(√T) 自适应下界论证中的命中成本抵消缺陷，建立了强凸平滑在线学习的新下界，并提出将移动惩罚指数加权适配于强凸性的元-专家算法，实现了含切换成本的 O(log T) 强自适应遗憾。

    

    平滑在线学习（SOL）通过同时惩罚学习者的命中成本与相邻决策之间的切换成本，扩展了在线凸优化。虽然强凸性在标准在线学习中能显著改善强自适应遗憾和动态遗憾，但在平滑在线学习中能否获得类似的收益一直悬而未决，部分原因在于此前关于强凸损失的一个 Ω(√T) 自适应下界断言。本文通过揭示该 Ω(√T) 论证中存在的命中成本抵消缺陷，解决了这一问题，并在强凸性条件下建立了新的强自适应与动态下界。为匹配这些下界，我们设计了一种元-专家算法，将带移动惩罚的指数加权方法适配到强凸情形。理论分析表明，我们的算法在计入切换成本的情况下取得了 O(log T) 的强自适应遗憾（摘要在此处被截断）。

    arXiv:2612.24094v1 Announce Type: new  Abstract: Smoothed online learning (SOL) extends online convex optimization by penalizing the learner for both the hitting cost and the switching cost between consecutive decisions. While strong convexity substantially improves strongly adaptive regret and dynamic regret in standard online learning, whether similar gains remain achievable in smoothed online learning has remained open, in part due to an earlier $\Omega(\sqrt{T})$ adaptive lower-bound claim for strongly convex losses. In this paper, we resolve this question by uncovering a hitting-cost cancellation flaw in that $\Omega(\sqrt{T})$ argument and establish new strongly adaptive and dynamic lower bounds under strong convexity. To match these lower bounds, we design a meta-expert algorithm that adapts movement-penalized exponential weighting to strong convexity. Theoretical analyses show our algorithm attains $O(\log T)$ strongly adaptive regret with switching cost, while a sparse expert 
    
[^91]: 从标签平滑到标签松弛

    From Label Smoothing to Label Relaxation

    [https://arxiv.org/abs/2612.24085](https://arxiv.org/abs/2612.24085)

    论文提出“标签松弛”这一广义正则化技术，以由上概率分布表示的一组概率作为训练目标，实现对标签的真正松弛而非扭曲，从理论上改进了标签平滑方法。

    

    （深度）学习模型的正则化可以在模型、损失或数据层面实现。作为一种介于损失和数据之间的技术，标签平滑将确定性的类别标签转换为概率分布，例如通过将一定比例的概率质量均匀分布在所有类别上。然后以这些分布作为目标，使用交叉熵作为损失函数来训练预测模型。虽然该方法相比未平滑的交叉熵表现出性能提升，但我们认为从理论角度来看，使用平滑但仍然精确的概率分布作为目标是值得质疑的。作为替代方案，我们提出了一种称为标签松弛的广义技术，其中目标是由上概率分布表示的一组概率。这实现了对目标的真正松弛而非扭曲，从而降低了不一致性的风险。

    arXiv:2612.24085v1 Announce Type: new  Abstract: Regularization of (deep) learning models can be realized at the model, loss, or data level. As a technique somewhere in-between loss and data, label smoothing turns deterministic class labels into probability distributions, for example by uniformly distributing a certain part of the probability mass over all classes. A predictive model is then trained on these distributions as targets, using cross-entropy as loss function. While this method has shown improved performance compared to non-smoothed cross-entropy, we argue that the use of a smoothed though still precise probability distribution as a target can be questioned from a theoretical perspective. As an alternative, we propose a generalized technique called label relaxation, in which the target is a set of probabilities represented in terms of an upper probability distribution. This leads to a genuine relaxation of the target instead of a distortion, thereby reducing the risk of inco
    
[^92]: 非线性随机系统的Liang-Kleeman信息流的Koopman估计

    Koopman Estimation of Liang-Kleeman Information Flow for Nonlinear Stochastic Systems

    [https://arxiv.org/abs/2612.24083](https://arxiv.org/abs/2612.24083)

    本文提出了一种基于Koopman算子的非线性信息流估计器（KNIF），通过源冻结Koopman生成元恒等式和张量积字典投影，首次实现了非线性随机系统中子空间信息流的统一数据驱动估计。

    

    量化变量之间的因果关系与不确定性传递在非线性动力系统研究中起着核心作用，而Liang-Kleeman信息流为这些任务提供了严格的形式化框架。迄今为止，闭式公式已经得到，并且针对线性系统已有基于数据的估计器。尽管近期的扩展在给定漂移、扩散和条件期望的结构后能够得到完全非线性的估计器，但针对非线性系统的子空间级信息流的统一数据驱动估计器仍然缺失。在本研究中，我们从Liang的冻结操作出发，推导出了一个精确的源冻结Koopman生成元恒等式。为了使该恒等式可计算，我们通过将源冻结Koopman算子投影到张量积字典上并估计t……（原文摘要在此处截断）

    arXiv:2612.24083v1 Announce Type: cross  Abstract: Quantifying causation and uncertainty transfer among variables plays a central role in the study of nonlinear dynamical systems, and the Liang-Kleeman information flow provides a rigorous formalism for these tasks. So far, closed-form formulas have been obtained, and data-based estimators are available for linear systems. Although recent extensions can yield a fully nonlinear estimator once the structure of the drift, diffusion, and conditional-expectation are specified, a unified data-driven estimator of subspace-wise information flow for nonlinear systems is still lacking. In this study, starting from Liang's freeze operation, we derive an exact source-frozen Koopman-generator identity. To make the identity computable, we develop a \textbf{K}oopman operator-based \textbf{N}onlinear \textbf{I}nformation-\textbf{F}low (KNIF) estimator by projecting the source-frozen Koopman operator onto a tensor-product dictionary and estimating the t
    
[^93]: 反馈粒度如何塑造平均精度的样本阈值

    How Feedback Granularity Shapes Sample Thresholds for Average Precision

    [https://arxiv.org/abs/2612.24073](https://arxiv.org/abs/2612.24073)

    该论文刻画了反馈粒度（每条记录揭示的正样本子集大小分布 R）如何决定达到相同平均精度提升所需的样本量：当采样率 c 不超过阈值 1/𝔼[R(R−1)] 时，期望 AP 相对极小极大极限 b=2/(p+1) 的超出量以 1/log n 的速度衰减，而超过阈值后衰减速度骤降为 log log log n/log log n，并给出了在后者情形下保证超出量 Ω((log n)^(−1/3)) 的确定性多项式时间排序构造算法。

    

    两种日志策略在平均意义上可以保留相同数量的正标签，但在获得相同的平均精度（AP）提升时却需要不同的样本量。我们研究了从 ⌊cn⌋ 条独立记录中学习到的对 n 个项目的排序。每条记录揭示其 p 个正样本中的一个均匀子集，其大小 R≥2 为独立抽取。对于固定的 p、c 以及相等的项目边际，期望 AP 与最优总体 AP 之间的极小极大比率趋向于 b=2/(p+1)。当 c ≤ 1/𝔼[R(R−1)] 时，超出 b 的部分量级为 1/log n；当 c 高于此阈值时，量级为 log log log n / log log n。在后一种情形下，一种确定性多项式时间搜索算法在相继的排名区间中放置不同大小的密集组，保证超出量达到 Ω((log n)^(−1/3))。我们还获得了该情形下随允许边际偏差 d 变化的匹配统计界限。对于固定的 d>0，每条记录中均匀采样一个正样本所得到的计数可达到……（原文摘要在此处被截断）

    arXiv:2612.24073v1 Announce Type: new  Abstract: Two logging policies can retain the same number of positive labels on average yet require different sample sizes for the same gain in average precision (AP). We study one ranking of $n$ items learned from $\lfloor cn\rfloor$ independent records. Each record reveals a uniform subset of its $p$ positives, with size $R\ge2$ drawn independently. For fixed $p,c$ and equal item marginals, the minimax ratio of expected AP to optimal population AP tends to $b=2/(p+1)$. The excess over $b$ has order $1/\log n$ for $c\le 1/\mathbb{E}[R(R-1)]$ and $\log\log\log n/\log\log n$ above this threshold. In the latter regime, a deterministic polynomial-time search places dense groups of different sizes in successive rank intervals, guaranteeing excess $\Omega((\log n)^{-1/3})$. We also obtain matching statistical bounds in this regime as the allowed marginal deviation $d$ varies. For fixed $d>0$, counts from one uniformly sampled positive per record attain
    
[^94]: MIND-EEG：利用80万小时异构数据扩展脑电图基础模型

    MIND-EEG: Scaling EEG Foundation Models with 800k Hours of Heterogeneous Data

    [https://arxiv.org/abs/2612.24072](https://arxiv.org/abs/2612.24072)

    MIND-EEG是一种基于80万小时异构脑电图数据预训练的拓扑感知脑电图基础模型，实现了数据与参数规模的双重有效扩展，并在20个下游数据集的跨被试与被试内评估中均取得最佳性能。

    

    脑电图（EEG）基础模型（FM）是否随着预训练数据和模型容量的增加而持续改进，仍是一个悬而未决的问题。近期的基准测试支持了数据扩展的益处，但在现有模型中，参数数量与下游性能之间并未表现出一致的关系。在此，我们提出了MIND-EEG，一种具有拓扑感知能力的脑电图基础模型，并在数据和参数两个维度上均展示了良好的扩展性。我们在来自353个数据集的约80万小时异构脑电图数据上对MIND-EEG进行预训练，据我们所知，这构成了迄今为止最大的通用脑电图基础模型多领域预训练语料库。在20个下游数据集和20个对比模型的测试中，MIND-EEG在跨被试和被试内评估中均取得了最高性能。扩展实验表明，将预训练数据从5.6万小时增加到80万小时，可使跨被试平衡准确率提升3.5%，同时……

    arXiv:2612.24072v1 Announce Type: new  Abstract: Whether electroencephalography (EEG) foundation models (FMs) improve consistently with increasing pretraining data and model capacity remains an open question. Recent benchmarks support the benefits of data scaling but reveal no consistent relationship between parameter count and downstream performance across existing models. Here, we introduce MIND-EEG, a topography-aware EEG FM, and demonstrate favorable scaling along both dimensions. We pretrain MIND-EEG on approximately 800,000 hours of heterogeneous EEG data from 353 datasets, constituting, to our knowledge, the largest reported multi-domain pretraining corpus for a general-purpose EEG FM. Across 20 downstream datasets and 20 comparison models, MIND-EEG achieves the highest performance of both cross-subject and within-subject evaluations. Scaling experiments reveal that increasing pretraining data from 56k to 800k hours improves cross-subject balanced accuracy by 3.5\%, while increa
    
[^95]: 在神经元层面从大语言模型中提取任务特定子模型

    Extracting Task-Specific Submodels from Large Language Models at the Neuron Level

    [https://arxiv.org/abs/2612.24055](https://arxiv.org/abs/2612.24055)

    该论文提出一种神经元级的大语言模型任务特定子模型提取方法，通过任务边际目标与Fisher对角显著性对MLP神经元打分并逐步剪除，相比粗粒度的注意力头/MLP模块删除方法，能在节省约35%计算量的同时更好地保持任务准确率。

    

    大语言模型（LLM）能够处理多种任务，但在单任务流水线中部署完整模型会浪费算力。现有的电路提取方法通过移除整个注意力头或多层感知机（MLP）模块来构建独立子模型，这种粒度对于实际部署预算而言过于粗糙。我们将提取的粒度细化到单个MLP神经元，使用任务边际目标和Fisher对角显著性对通道进行打分，通过全局排序确定每层的宽度，并在32个迭代步骤中逐步移除神经元。我们在Llama-3.1-8B、Qwen3-4B和Mistral-7B-v0.3上评估了间接宾语识别、多选题算术加法、颜色复制和科学问答任务，并在Qwen3.8-27B上进行了270亿参数规模的扩展测试。在Llama-3.1-8B上，删除32个MLP模块中的16个可节省34.85%的浮点运算量（FLOPs），但准确率降至0.048至0.523之间；而在相同的34.85% FLOPs缩减幅度下，我们的神经元级方法（摘要在此处截断）

    arXiv:2612.24055v1 Announce Type: new  Abstract: Large language models (LLMs) handle many tasks, but serving a full model in a single-task pipeline wastes compute. Existing circuit-extraction methods build standalone submodels by removing entire attention heads or multilayer perceptron (MLP) blocks, a granularity too coarse for practical deployment budgets. We move extraction to individual MLP neurons, scoring channels with a task-margin objective and a Fisher-diagonal saliency, ranking them globally to set each layer's width, and removing them over 32 iterative steps. We evaluate indirect object identification, multiple-choice arithmetic addition, color copying, and science question answering across Llama-3.1-8B, Qwen3-4B, and Mistral-7B-v0.3, alongside a 27B-parameter scaling test on Qwen3.8-27B. On Llama-3.1-8B, deleting 16 of 32 MLP blocks saves 34.85% of floating-point operations (FLOPs) but drops accuracy to between 0.048 and 0.523; at the same 34.85% FLOPs reduction, our neuron 
    
[^96]: 潜在思想的共享词汇表：基于Jacobian-Lens方向的无训练跨模型中间表示迁移

    A Shared Vocabulary for Latent Thoughts: Training-Free Cross-Model Transfer of Intermediate Representations via Jacobian-Lens Directions

    [https://arxiv.org/abs/2612.24054](https://arxiv.org/abs/2612.24054)

    该论文提出一种无需训练的跨模型中间表示迁移方法，利用Jacobian-lens方向将源模型激活投影到固定的国家名称词典并注入另一模型的对应位置，使接收模型以23-48%的比例采用源模型传递的隐式实体来回答问题，显著优于随机基底和logit-lens方法。

    

    arXiv:2612.24054v1 公告类型：cross 摘要：一个语言模型能否为另一个模型提供中间实体，供后者用来回答一个不同的问题？我们使用Jacobian-lens（J-lens）方向，将源模型的激活表示在一个固定的国家名称字典中。随后在第二个模型的提示末尾位置替换相应系数，而无需拟合任何跨模型映射。在两个模型原本都能正确回答的合成两跳问题上，在来自四个模型系列的16个有向模型对中，接收模型在23-48%的情况下会切换为源国家的属性，而随机基底最多只能达到1.35%。当两个问题询问的是不同属性时，六个模型对中的迁移成功率为21-35%。打乱词汇对应关系会使答案重定向到被分配源系数的国家。在开发集国家上分别为每种方法单独选择层与缩放比例后，J-lens迁移在16对中的15对上超过了logit-lens迁移。

    arXiv:2612.24054v1 Announce Type: cross  Abstract: Can one language model supply an intermediate entity that another model uses to answer a different question?   We express a source activation in a fixed dictionary of country names using Jacobian-lens (J-lens) directions. We replace the corresponding coefficients at the last prompt position in a second model, without fitting a cross-model map. On synthetic two-hop questions that both models initially answer correctly, the recipient switches to the source country's attribute in 23-48% of cases across 16 directed model pairs from four families. Random bases yield at most 1.35%. When the two questions ask for different attributes, transfer succeeds in 21-35% of cases across six pairs.   Permuting the word correspondence redirects answers toward the country assigned the source's coefficient. With layer and scale selected separately for each method on development countries, J-lens transfer exceeds logit-lens transfer in 15 of 16 pairs on a 
    
[^97]: 在RLVR中预测奖励作弊需要考虑梯度几何

    Predicting Reward Hacking in RLVR Requires Accounting for Gradient Geometry

    [https://arxiv.org/abs/2612.24033](https://arxiv.org/abs/2612.24033)

    该论文证明在验证器错误具有系统性时，传统的混淆矩阵统计量（如约登指数）不足以预测RLVR中的奖励作弊，并提出利用策略的梯度几何信息来改进对验证器错误影响的预测。

    

    基于可验证奖励的强化学习（RLVR）推动了大型语言模型在数学和编程领域的快速发展，因为在这些领域中验证解决方案的成本很低。为了扩展到这些领域之外，RLVR现在通常与不完美的验证器（如LLM裁判）一起使用。然而，使用不完美验证器进行训练可能会降低最终任务性能，因为模型会学会“奖励作弊”，即利用验证器的错误而不是真正完全解决任务。因此，为了避免浪费大量算力，最好能在RLVR训练之前预测验证器错误对任务性能的影响。先前的工作建议使用混淆矩阵统计量（如约登指数）。然而，我们证明当验证器错误具有系统性时，这些统计量即使对于简单的对数线性策略也是不够的。受这一局限性的启发，我们主张利用策略的梯度几何信息来改进预测，并为潜在的收益提供了初步证据。

    arXiv:2612.24033v1 Announce Type: cross  Abstract: Reinforcement Learning from Verifiable Rewards (RLVR) has driven rapid LLM progress in math and coding, where verifying solutions is cheap. To move beyond these domains, RLVR is now commonly used with imperfect verifiers such as LLM judges. Yet, training with imperfect verifiers can degrade final task performance as models learn to reward hack, i.e., to exploit verifier errors rather than fully solve the task. To prevent wasting substantial compute, it is therefore desirable to predict the impact of verifier errors on task performance before RLVR training. Prior work suggests using confusion matrix statistics like Youden's index. However, we prove that when verifier errors are systematic, these statistics are insufficient even for simple log-linear policies. Motivated by this limitation, we advocate for using information about the policy's gradient geometry to improve predictions. We provide initial evidence for the potential gains of 
    
[^98]: 承诺之后的学习：相关多臂老虎机间不可逆短名单的极小极大速率

    Learning After Commitment: Minimax Rates for Irreversible Shortlists Across Related Bandits

    [https://arxiv.org/abs/2612.24009](https://arxiv.org/abs/2612.24009)

    该论文刻画了在相关多臂老虎机任务中交错安排不可逆短名单的极小极大平均简单后悔，证明在精确列和下交错承诺可将后悔改善约 $\log(1/q)$ 阶（固定正容忍度时降为 $\log\log(1/q)$ 阶），并提出一种在承诺后仅用保留动作即可达到该速率的多尺度采样规则。

    

    交错安排不可逆短名单可以降低相关任务间的极小极大后悔。我们考虑 $m$ 个各有 $m$ 个动作的赌博机。要对某个动作采样超过 $L$ 次，必须先为该任务保留至多 $k$ 个动作。每次观测是一次伯努利抽样，其均值是行随机矩阵中某个元素的仿射函数。对于固定信道，我们在预算、上限、名单大小以及列和容忍度上一致地刻画了极小极大平均简单后悔。当排除比例 $q=1-k/m$ 趋于零时，在精确列和的条件下，交错安排承诺可以按 $\log(1/q)$ 阶的因子改善后悔。固定的正容忍度会将最大收益降为 $\log\log(1/q)$ 阶。在列和无限制的情况下，两种风险恰好完全重合。一种多尺度采样规则在承诺之后仅使用被保留的动作即可达到交错速率。相应的下界结果则刻画了自适应学习器能够识别出其余元素均安全的列的频率……

    arXiv:2612.24009v1 Announce Type: new  Abstract: Staggering irreversible shortlists can reduce minimax regret across related tasks. We consider $m$ bandits with $m$ actions each. Sampling an action more than $L$ times requires first retaining at most $k$ actions for that task. Each observation is a Bernoulli draw with mean affine in an entry of a row-stochastic matrix. We characterize minimax average simple regret uniformly in the budget, cap, list size and tolerance on column sums for a fixed channel. As the excluded fraction $q=1-k/m$ vanishes, staggering commitments can improve regret by a factor of order $\log(1/q)$ under exact column sums. A fixed positive tolerance reduces the largest gain to order $\log\log(1/q)$. With unrestricted column sums the two risks coincide exactly. A multiscale sampling rule attains the staggered rate using only retained actions after commitment. The converse controls how often an adaptive learner can identify columns whose remaining entries are safe t
    
[^99]: CAPE-MoE：面向端侧语言模型的上下文自适应专家池化

    CAPE-MoE: Context-Adaptive Pooling of Experts for On-Device Language Models

    [https://arxiv.org/abs/2612.24005](https://arxiv.org/abs/2612.24005)

    CAPE-MoE通过为每个分段构建上下文自适应的共享专家池并让每个令牌独立选择专家子集，在端侧设备的严格内存约束下兼顾了大模型容量与令牌级路由质量，避免了固定子网络的性能损失和动态专家加载的权重传输开销。

    

    端侧模型仍然落后于前沿的大语言模型，尤其是在DRAM容量、带宽、计算能力和功耗都受限的智能手机上。粗粒度子网络选择和动态专家加载能够在紧张的内存预算下运行更大的模型，但固定子网络会因限制令牌级路由而损害模型质量，而动态加载则会在预填充和解码阶段引入权重传输开销。我们提出CAPE-MoE（上下文自适应专家池化），它为每个分段构建一个共享专家池。路由器保留锚定令牌排名靠前的专家，并通过结合锚定令牌的得分与前一分段的平均路由概率来选择其余候选专家，随后每个令牌从该池中选择自己的专家子集。在SwiftKV边界处，第二阶段路由利用由前序MoE层更新后的表示来为后续层选择专家。SwiftKV const（摘要在此处被截断）

    arXiv:2612.24005v1 Announce Type: new  Abstract: On-device models still lag behind frontier large language models, particularly on smartphones constrained by DRAM capacity, bandwidth, computation, and power. Coarse-grained subnetwork selection and dynamic expert loading enable larger models under tight memory budgets, but fixed subnetworks can compromise quality by limiting token-level routing, while dynamic loading incurs weight-transfer overhead during prefill and decoding. We propose CAPE-MoE (Context-Adaptive Pooling of Experts), which constructs a shared expert pool for each segment. The router retains the anchor token's top-ranked experts and selects the remaining candidates by combining the anchor's scores with the preceding segment's mean routing probabilities. Each token then selects its own subset of experts from the pool. At the SwiftKV boundary, a second routing stage uses representations updated by preceding MoE layers to select experts for subsequent layers. SwiftKV const
    
[^100]: 自助法局部化保形预测：解耦响应噪声与样本诱导的不确定性

    Bootstrap Localized Conformal Prediction: Decoupling Response Noise from Sample-Induced Uncertainty

    [https://arxiv.org/abs/2612.23997](https://arxiv.org/abs/2612.23997)

    该论文提出自助法局部化保形预测（BLCP），并通过理论和实验证明准确估计训练离散度并非关键瓶颈——用重复训练标准差替换MAD几乎不改变尾部覆盖率，而放宽宽度限制或改变区间选择目标才能带来实质性改进。

    

    arXiv:2612.23997v1 公告类型：cross 摘要：准确估计训练变异性是否足以在保形回归中实现局部宽度分配？我们使用自助法局部化保形预测（BLCP）来研究这一问题，该方法将一个全局偏移量与经过校准的自助法预测中位数绝对偏差（MAD）的倍数相结合。我们将问题分离为三个层面：训练离散度的估计、通过该来源的变换来表示宽度，以及区间选择目标。我们在条件正态近似下确定了MAD目标，推导出固定尺度映射所能实现的局部覆盖率的充要条件，并刻画了偏移量引起的覆盖率重新分配。在核心实验中，将MAD替换为独立的重复训练标准差（SD）参考几乎不会改变尾部覆盖率；而放宽宽度限制或改变选择目标则能带来大得多的改进。神经、多变量和有限自助……（摘要截断）

    arXiv:2612.23997v1 Announce Type: cross  Abstract: Does accurately estimating training variation suffice to allocate local width in conformal regression? We study this question using Bootstrap Localized Conformal Prediction (BLCP), which combines a global offset with a calibrated multiple of bootstrap prediction median absolute deviation (MAD). We separate three layers: estimation of training dispersion, representation of widths through transformations of that source, and the interval-selection objective. We identify the MAD target under a conditional normal approximation, derive a necessary-and-sufficient criterion for local coverage attainable from a fixed scale map, and characterize offset-induced coverage redistribution. In the focal experiment, replacing MAD with an independent repeated-training standard deviation (SD) reference barely changes tail coverage; relaxing width restrictions or changing selection yields much larger improvements. Neural, multivariate and finite-bootstrap
    
[^101]: 在线逆线性优化：最优阶后悔值与独立于时间范围的工作量

    Online Inverse Linear Optimization: Optimal-Order Regret with Horizon-Independent Work

    [https://arxiv.org/abs/2612.23967](https://arxiv.org/abs/2612.23967)

    本文提出了一个确定性的在线逆线性优化学习算法，在实现与时间范围无关的最优阶 √d 后悔值的同时，将每轮平均计算开销从随轮数增长降至仅 O(d²log(2d))，突破了以往算法每轮工作量随轮数增长的限制。

    

    我们研究在线逆线性优化问题，其中学习者反复从一个菜单（行动集合）中推荐一个行动，然后观察一个专家在同一菜单上最大化未知线性效用所作出的选择。当效用和行动位于 ℝ^d 的单位球内时，最优后悔值为 √d 阶，与轮数无关。然而，已知具有这种后悔值的现有学习者，其每轮的计算开销会随轮数增长而增加。我们给出了一个确定性的、规范的、随时可用的学习者算法，其在任意前缀上的后悔值低于 6.518√d，每轮只需进行一次线性优化调用以及 O(d³log²(2d)) 次额外算术运算（平均为 O(d²log(2d))），并存储 O(d²log(2d)) 个数字。该学习者仅对方差超过固定阈值的回复保留可撤销的度量更新，并将所有其他回复合并进一个永久矩阵中；由单一的势函数同时控制两者。无需任何修改，该算法还能……

    arXiv:2612.23967v1 Announce Type: cross  Abstract: We study online inverse linear optimization, in which a learner repeatedly recommends an action from a menu and then observes the choice of an expert who maximizes an unknown linear utility over the same menu. When the utility and the actions lie in the unit ball of $\mathbb{R}^d$, the optimal regret is of order $\sqrt d$, independent of the number of rounds. Known learners with this regret, however, spend work per round that grows with the number of rounds. We give a deterministic, proper and anytime learner with regret below $6.518\sqrt d$ on every prefix that makes one linear-optimization call and $O(d^3\log^2(2d))$ further arithmetic operations per round, $O(d^2\log(2d))$ on average, and stores $O(d^2\log(2d))$ numbers. The learner keeps a revocable metric update only for replies whose variance exceeds a fixed cutoff and folds all other replies into a permanent matrix; a single potential controls both. Without modification, it has 
    
[^102]: 更多计算在何处发挥作用？基于循环Transformer探究地理空间预测中的空间异质性

    Where Does More Computation Help? Investigating Spatial Heterogeneity in Geospatial Forecasting with Looped Transformers

    [https://arxiv.org/abs/2612.23966](https://arxiv.org/abs/2612.23966)

    该论文提出Mid-Loop和Tail-Loop两种循环Transformer架构用于地理空间预测，发现计算收益随深度迅速饱和（32个配置中25个在深度二即达近优精度），并探究了不同地理位置是否需要不同的计算量。

    

    地理空间预测模型越来越多地通过位置特定的表示、空间依赖关系和模型参数来处理空间异质性，但通常对所有位置采用相同的计算深度。不同的地理位置是否受益于不同数量的计算？受大语言模型最新进展的启发，我们开发了两种用于地理空间预测的循环Transformer架构：Mid-Loop和Tail-Loop，它们分别重复执行中间和最终的 spatial blocks。我们在八个数据集上通过从零开始训练和循环转换两种方式对这两种架构进行评估。首先，计算收益迅速饱和，32个配置中有25个在其主要预测时域上于深度二即达到接近最优的整体预测精度，近优区间允许深度一平均绝对误差（MAE）高于最小值0.2%。其次，额外计算的收益表现出（摘要在此处被截断）

    arXiv:2612.23966v1 Announce Type: new  Abstract: Geospatial forecasting models increasingly account for spatial heterogeneity through location-specific representations, spatial dependencies, and model parameters, yet typically apply the same computational depth to all locations. Do different geographical locations benefit from different amounts of computation? Inspired by recent advances in large language models, we develop two looped Transformer architectures for geospatial forecasting, Mid-Loop and Tail-Loop, which repeatedly execute the middle and final spatial blocks, respectively. We evaluate both architectures under training from scratch and loop conversion on eight datasets. First, computational gains saturate rapidly, with 25 of 32 configurations reaching near-optimal overall forecasting accuracy by depth two at their primary horizons. The near-optimal band allows 0.2% of depth-one mean absolute error (MAE) above the minimum. Second, the benefits of additional computation exhib
    
[^103]: 通过随机分配与诚实加权构建加权置信集

    Weighted confidence set via randomized allocation and honest weighting

    [https://arxiv.org/abs/2612.23955](https://arxiv.org/abs/2612.23955)

    提出RAhW框架，利用诚实的数据驱动权重与辅助随机化，在候选集统计相关的情况下仍能保证至少名义水平的覆盖率，并将聚合置信集的期望规模控制在最小候选集加上一个对数惩罚之内。

    

    当候选置信集在统计上相互依赖时，合并多个置信集十分困难。现有方法往往只能保证低于名义水平的覆盖率下界、事先固定权重，或仅选择单一候选集。我们提出了随机分配与诚实加权和聚合置信集的期望规模至多超过最小候选集一个对数惩罚加上两倍的规模估计误差，且权重对这类误差是稳定的。对所有候选……（原文在此截断）

    arXiv:2612.23955v1 Announce Type: cross  Abstract: Combining several confidence sets is difficult when the candidate sets are statistically dependent. Existing methods often guarantee only a lower coverage level below the nominal one, fix the weights in advance, or select a single candidate. We introduce randomized allocation and honest weighting (RAhW), a framework that adopts honest data-dependent weights and has coverage at least the nominal level. It uses auxiliary randomization to include each point with probability equal to its vote, the accumulative weight of the candidate sets containing it. We study what randomizing the inclusion of points makes possible, how the inclusion decisions should be coupled, and what the optimal coupling costs. With honest Gibbs weights, the expected size of the RAhW-aggregated set exceeds that of the smallest candidate by at most a logarithmic penalty plus twice the size-estimation error, and the weights are stable to such errors. Thresholding all v
    
[^104]: HistGroup：分解时序知识图谱预测中的排序增益

    HistGroup: Decomposing Ranking Gains in Temporal Knowledge Graph Forecasting

    [https://arxiv.org/abs/2612.23951](https://arxiv.org/abs/2612.23951)

    本文提出HistGroup框架，通过对历史持平的候选进行条件分数重分配并计算期望倒数排名，从排序增益中分解出历史基线无法衡量的组内区分能力。

    

    在时序知识图谱预测中，即使在平均排序评估下，随机打破平局也能提升平均倒数排名（MRR）。因此，相对于历史基线的提升并不能证明预测器能够区分历史上持平的候选答案。我们提出了HistGroup，一个通过条件分数重分配来评估组内区分能力的模型无关框架。历史决定哪些候选可以交换分数，而预测器决定它们可以占据哪些全局排名。对于每个过滤后的查询，HistGroup在具有相同历史支持（如二元组或有向三元组的存在性或计数）的候选之间均匀重分配分数，同时保留每个组可能不连续的全局排名。通过对答案所在组的全局倒数排名取平均，可以在每个查询 $O(n\log n)$ 的时间内得到其期望倒数排名，无需重新训练或蒙特卡洛采样即可处理平局。

    arXiv:2612.23951v1 Announce Type: cross  Abstract: In temporal knowledge graph forecasting, even random tie breaking can improve mean reciprocal rank (MRR) under average-rank evaluation. Gains over historical baselines therefore do not establish whether a forecaster can distinguish among candidates that history leaves tied. We introduce HistGroup, a model-agnostic framework for evaluating within-group discrimination via conditional score reassignment. History determines which candidates can exchange scores, while the forecaster determines which global ranks they can occupy. For each filtered query, HistGroup uniformly reassigns scores among candidates with equal historical support, such as pair or directed triple presence or count, preserving each group's potentially nonconsecutive global ranks. Averaging global reciprocal ranks across the answer's group yields its expected reciprocal rank in $O(n\log n)$ time per query, handling ties without retraining or Monte Carlo sampling. This ex
    
[^105]: EGRGC：面向长尾深度度量学习的证据门控参考组一致性

    EGRGC: Evidence-Gated Reference Group Consistency for Long-Tailed Deep Metric Learning

    [https://arxiv.org/abs/2612.23949](https://arxiv.org/abs/2612.23949)

    本文提出EGRGC，一种插件式正则化方法，通过概率参考组估计目标特定的参考组成，并利用证据门控一致性将参考构建与校正强度解耦，从而提升长尾场景下深度度量学习的性能。

    

    深度度量学习（DML）学习可迁移的嵌入表示，用于未见类别的检索任务；基于代理的目标函数通过为每个训练类别学习一个代表性向量来高效优化。在不相交类别的长尾深度度量学习场景中，类别平衡采样虽然使各类别在批次中的曝光机会均等，但代理估计和类间参考仍然依赖于数量不等的独特类别观测。先前的方法通过重新平衡样本影响或对代理结构进行正则化来解决此问题，但通常没有明确地将参考构建与目标特定的校正强度分离开来。我们提出了证据门控参考组一致性，这是一种插件式正则化器，将上述两个决策解耦。概率参考组（PRG）在固定的预训练空间中联合重采样目标类别和符合支持条件的提供者类别观测，以估计目标特定的参考组成以及经机会校正的可复现性。证据门控一致性（EGC）形成分离的参考……

    arXiv:2612.23949v1 Announce Type: new  Abstract: Deep metric learning (DML) learns transferable embeddings for unseen-class retrieval; proxy-based objectives optimize efficiently using one learned representative per training class. In class-disjoint long-tailed DML, class-balanced sampling equalizes batch exposure, but proxy estimates and inter-class references still rely on unequal numbers of distinct class observations. Prior approaches rebalance sample influence or regularize proxy structure, but generally do not explicitly separate reference construction from target-specific correction strength. We propose Evidence-Gated Reference Group Consistency (EGRGC), a plug-in regularizer that decouples these decisions. Probabilistic Reference Group (PRG) jointly resamples target and support-eligible provider observations in a fixed pretrained space to estimate target-specific reference composition and chance-adjusted reproducibility. Evidence-Gated Consistency (EGC) forms detached reference
    
[^106]: 从大语言模型模拟到定向营销决策：跨组校准

    From LLM Simulations to Targeting Decisions:Cross-Group Calibration

    [https://arxiv.org/abs/2612.23922](https://arxiv.org/abs/2612.23922)

    该论文提出跨组校准（CGC）方法，通过汇集观测结果与LLM预测之间的差异来修正各客户群体的处理效应估计，从而在每组实验数据稀缺的情况下显著提升定向营销决策的总收益，理论上证明了其优于传统组内校准，并在Expedia搜索数据的实证评估中捕获了约11%的最优收益。

    

    在每个客户群体的实验观测数据很少的情况下，企业可能会忽视有利可图的定向营销机会。我们提出了跨组校准，该方法汇集观测结果与大语言模型（LLM）预测之间的差异，用以修正特定群体的处理效应估计。在线性校准条件下，我们证明了随着群体数量的增长，CGC在总定向收益上以趋近于1的概率优于组内校准。当具有相同可观测特征的群体需要足够相似的修正，且每个群体拥有足够多的配对LLM预测时，该结果在每组固定样本量的条件下依然成立。我们还推导出了固定群体数量下预期收益增益的下界。我们使用两个大语言模型，在18个群体中各采用30条已标注的Expedia搜索数据对CGC进行了评估。无论使用哪个模型，线性CGC都能捕获基于完整公开样本所估计的最优收益的约11%……

    arXiv:2612.23922v1 Announce Type: cross  Abstract: With few experimental observations per customer group, firms may overlook profitable targeting opportunities. We develop Cross-Group Calibration (CGC), which pools differences between observed outcomes and large language model (LLM) predictions to correct group-specific treatment effect estimates. Under linear calibration, we show that CGC outperforms within-group calibration in total targeting reward with probability approaching one as the number of groups grows. This result holds at a fixed sample size per group when groups with the same observed characteristics need sufficiently similar corrections and each group has enough paired LLM predictions. We also derive a lower bound on the expected reward gain for a fixed number of groups. We evaluate CGC with two LLMs using 30 labeled Expedia searches in each of 18 groups. With either model, linear CGC captures about 11% of the optimal reward estimated from the full public sample. Within-
    
[^107]: SpeCo：统一推测解码中的草稿模型训练

    SpeCo: Unifying Draft Model Training for Speculative Decoding

    [https://arxiv.org/abs/2612.23918](https://arxiv.org/abs/2612.23918)

    提出统一框架SpeCo，支持草稿模型的独立预训练与RL在线协同训练，通过异步特征解耦、复用rollout响应以及利用空闲时间窗口等机制，解决了目标模型更新导致草稿模型失效的问题，显著降低了推测解码的训练开销。

    

    推测解码能够加速大语言模型（LLM）的推理以及强化学习（RL）等需要大量rollout的工作流程。然而，新发布的目标模型需要单独训练草稿模型，而RL过程中的策略更新可能会使固定的草稿模型迅速失效。我们提出了SpeCo，一个统一框架，既支持独立的预训练，也支持与迭代更新的RL策略进行在线协同训练。在独立训练方面，SpeCo通过异步执行和基于引用的传递方式，将目标模型的特征生成与草稿模型的优化解耦。在在线协同训练方面，SpeCo复用rollout响应，并在现有的旧策略计算过程中捕获目标特征，从而消除冗余的前向传播计算。此外，接受率引导的控制与协调的权重发布机制将同步和异步RL下的适配开销降至最低，而Bubble Time机制则使草稿模型的更新与rollout的空闲时间窗口重叠进行。

    arXiv:2612.23918v1 Announce Type: new  Abstract: Speculative decoding accelerates large language model (LLM) inference and rollout-intensive workflows such as reinforcement learning (RL). However, newly released target models require standalone drafter training, while policy updates during RL may rapidly degrade fixed drafters. We introduce SpeCo, a unified framework supporting both standalone pre-training and online co-training alongside iteratively updated RL policies. For standalone training, SpeCo decouples target feature generation from drafter optimization via asynchronous execution and reference-based delivery. For online co-training, SpeCo reuses rollout responses and captures target features during existing old-policy computations, eliminating redundant forward passes. Furthermore, acceptance-guided control and coordinated weight publication minimize adaptation overhead across synchronous and asynchronous RL, while Bubble Time overlaps drafter updates with rollout idle windows
    
[^108]: IG-FM：面向多变量时间序列生成的插补引导流匹配

    IG-FM: Imputation-Guided Flow Matching for Multivariate Time-Series Generation

    [https://arxiv.org/abs/2612.23917](https://arxiv.org/abs/2612.23917)

    该论文提出IG-FM框架，将插补作为辅助任务引入流匹配，通过共享流速度预测器结合掩码条件速度损失、瓶颈去相关与互相关图正则化，生成同时保留边际分布、时间动态、跨通道依赖和潜在因子结构的高保真多变量时间序列。

    

    高保真的多变量时间序列生成不仅需要保留各通道的边际分布和时间动态特性，还需要保留跨通道依赖关系和潜在因子结构。我们提出了IG-FM（插补引导流匹配），这是一个将插补作为辅助任务的生成式流匹配框架。在流匹配框架下，每一步都训练一个共享的流速度预测器（类似于去噪扩散概率模型DDPM中的噪声预测器），该预测器同时通过无条件生成损失和掩码条件速度损失进行训练。辅助分支在变量和时间维度上随机掩蔽已观测的单元，以剩余单元为条件，并预测被隐藏目标上的干净数据速度，同时来自无条件分支的、经分离梯度处理的干净样本估计被复用为软先验。我们进一步引入瓶颈去相关和互相关图正则化来鼓励……

    arXiv:2612.23917v1 Announce Type: new  Abstract: High-fidelity multivariate time-series generation requires preserving not only per-channel marginals and temporal dynamics, but also cross-channel dependencies and latent factor structure. We propose IG-FM (Imputation-Guided Flow Matching), a generative flow-matching framework that uses imputation as an auxiliary task. Under the flow matching framework, at each step, a shared flow velocity predictor (analogous to the noise predictor in Denoising Diffusion Probabilistic Models-DDPM) is trained with both an unconditional generation loss and a masked conditional velocity loss. The auxiliary branch randomly masks observed cells across variables and time, conditions on the remaining cells, and predicts the clean-data velocity on the hidden targets, while a detached clean-sample estimate from the unconditional branch is reused as a soft prior. We further introduce bottleneck decorrelation and cross-correlation-map regularization to encourage n
    
[^109]: 通过权重空间编程初始化Kolmogorov-Arnold网络

    Initializing Kolmogorov-Arnold Networks by Weight-Space Programming

    [https://arxiv.org/abs/2612.23884](https://arxiv.org/abs/2612.23884)

    该论文提出权重空间编程（WSP）初始化方法，让大语言模型根据目标函数的少量样本在单次回复中直接写出KAN的全部初始权重（无需工具或梯度），从而显著提升KAN后续训练的可靠性。

    

    Kolmogorov-Arnold网络（KAN）在每条边上学习一个单变量函数，其训练的最终效果在很大程度上取决于训练的起点。Rigas等人展示了这种依赖性，并通过选择初始权重的尺度来改进训练，他们将尺度与良态的神经正切核（NTK）联系起来。然而，尺度本身不携带任何关于目标函数的信息，因此每个随机起点仍然必须自行找到构成目标的那些单变量函数片段。我们转而通过权重空间编程（WSP）来初始化KAN：一个大语言模型（LLM）观察目标的40个样本，在一次回复中直接写出所有KAN权重，无需任何工具或梯度，随后标准训练从这些权重出发。在本研究生成的57个随机复合函数的探索性实验中（使用100个训练点），WSP初始化使KAN训练更加可靠。在L-BFGS优化下，仅2%的WSP初始化运行结束时误差超过常数预测器误差的一半，而（原文在此处被截断）……

    arXiv:2612.23884v1 Announce Type: cross  Abstract: Kolmogorov-Arnold Networks (KANs) learn a univariate function on every edge, and where their training ends depends strongly on where it starts. Rigas et al.\ showed this dependence and improved training by choosing the scale of the initial weights, which they linked to a well-conditioned neural tangent kernel (NTK). A scale, however, carries no information about the target, so every random start must still find the univariate pieces the target is made of. We instead initialize KANs by weight-space programming (WSP): a large language model (LLM) sees 40 samples of the target and writes all KAN weights in one reply, without tools or gradients, and standard training starts from these weights. In exploratory experiments on 57 random compositions generated for this study, with 100 training points, WSP initialization makes KAN training more reliable. Under L-BFGS, 2\% of written runs end above half the error of a constant predictor, against 
    
[^110]: 先控制，后鲁棒：面向视觉强化学习泛化的解耦表示学习

    Control First, Robustness Next: Decoupled Representation Learning for Visual RL Generalization

    [https://arxiv.org/abs/2612.23883](https://arxiv.org/abs/2612.23883)

    提出STAR方法，将视觉强化学习泛化中的控制表示学习与鲁棒性表示学习解耦——先分离学习再进行对齐——从而避免两者之间的有害干扰，同时提升原始环境的控制性能和视觉分布偏移下的泛化能力。

    

    视觉强化学习（RL）在自动驾驶、机器人运动与操作等现实问题中前景广阔，但在训练与部署之间的视觉分布偏移面前仍然高度脆弱。现有方法通过Q一致性正则化、掩码和辅助目标来提升鲁棒性，但其中大多数遵循一种耦合的表示学习范式，即在同一训练框架内联合优化面向控制的表示学习与面向鲁棒性的表示学习。我们认为，这种耦合结构会在控制学习与鲁棒性学习之间引入有害干扰，从而降低原始环境下的控制性能，并限制在视觉偏移下的泛化能力。为解决这一问题，我们提出了“先分离再对齐表示”方法（Separate Then Align Representations，STAR），将视觉强化学习泛化重新表述为一个解耦表示学习问题。具体而言，我们……

    arXiv:2612.23883v1 Announce Type: new  Abstract: Visual reinforcement learning (RL) is promising for real-world problems such as autonomous driving, robotic locomotion, and manipulation, but remains highly vulnerable to visual distribution shifts between training and deployment. Existing methods improve robustness through Q-consistency regularization, masking, and auxiliary objectives, yet most of them follow a coupled representation learning paradigm in which control-oriented and robustness-oriented representation learning are jointly optimized within the same training framework. We argue that this coupled structure can introduce harmful interference between control learning and robustness learning, degrading original-environment control performance and limiting generalization under visual shifts. To address this issue, we propose Separate Then Align Representations (STAR), which reformulates visual RL generalization as a problem of decoupled representation learning. Specifically, we 
    
[^111]: Tacit：学会从劣质梯度中学习，实现仅前向传播的文档内化

    Tacit: Learning to Learn from a Poor Gradient for Forward-Only Document Internalization

    [https://arxiv.org/abs/2612.23880](https://arxiv.org/abs/2612.23880)

    本文提出 Tacit，一个元训练的编译器，通过多次仅前向传播与闭式残差伪梯度，将任意长度的文档内化到固定秩适配器中，在无需反向传播和庞大激活内存的情况下保留迭代误差反馈，从而实现低部署成本的文档内化。

    

    文档内化将一份文档编译进语言模型的权重中，使模型无需保留源文本或其键值缓存，即可在之后回答与该文档相关的问题。然而，现有方法在迭代反馈与部署成本之间面临权衡：测试时反向传播所需的激活内存会随文档长度增长，而单次前向的超网络缺乏迭代误差反馈、依赖规模庞大的训练语料库，且其适配器往往随文档长度而膨胀。基于仅前向学习的最新进展，我们提出了 Tacit——一个经过元训练的编译器，它通过多次前向传播，将任意长度的文档流式写入一个固定秩的适配器中。Tacit 使用闭式残差伪梯度来更新适配器，该信号在早期层与精确梯度对齐较差；我们发现若将这一信号直接接入基于精确梯度的学习器，会降低准确率（摘要在此处截断）

    arXiv:2612.23880v1 Announce Type: cross  Abstract: Document internalization compiles a document into the weights of a language model, so that the model can answer later questions about the document without retaining the source text or its key-value cache. Existing approaches, however, face a trade-off between iterative feedback and deployment cost, since test-time backpropagation requires activation memory that grows with document length, while one-shot hypernetworks lack iterative error feedback, rely on very large training corpora, and often grow the adapter with document length. In light of recent progress in forward-only learning, we propose Tacit, a meta-trained compiler that streams documents of arbitrary length into a fixed-rank adapter over multiple forward passes. Tacit updates the adapter with a closed-form residual pseudo-gradient, which aligns poorly with the exact gradient in early layers, and we find that plugging this signal into an exact-gradient learner degrades accura
    
[^112]: 同样的答案，不同的教训：通过信号解耦防御在线策略蒸馏

    Same Answer, Different Lesson: Defending On-Policy Distillation via Signal Decoupling

    [https://arxiv.org/abs/2612.23878](https://arxiv.org/abs/2612.23878)

    该论文提出将教师模型的预测决策与暴露给学生的监督信号解耦，并通过选择性非对称监督重塑（SASR）在师生分歧较大的位置进行干预，从而在保持教师模型输出质量的同时有效防御在线策略蒸馏攻击。

    

    在线策略蒸馏（OPD）对专有大语言模型（LLM）构成了日益增长的威胁，因为学生模型可以在自身的轨迹上通过逐 token 监督高效地模仿教师模型。然而，现有的反蒸馏防御方法主要针对教师模型的输出，而对 OPD 中基于学生条件的监督关注不足。在本工作中，我们从两个部分来解决 OPD 保护问题：首先，我们将 OPD 保护形式化为一个受限的对抗优化问题，将教师模型的预测决策与暴露给学生的监督信号解耦，使得后者可以在保持前者的同时被削弱。其次，我们提出选择性非对称监督重塑（SASR）来在 OPD 评分接口上实现这一目标。SASR 包含两个关键设计：1）选择性干预，将保护集中在师生分歧较大的位置；2）非对称重塑，对监督信号进行修改。

    arXiv:2612.23878v1 Announce Type: cross  Abstract: On-policy distillation (OPD) poses a growing threat to proprietary large language models (LLMs), as a student can efficiently imitate the teacher under per-token supervision on its own trajectories. Yet existing anti-distillation defenses target teacher outputs, leaving OPD's student-conditioned supervision underexplored. In this work, we address OPD protection in two components: First, we formulate OPD protection as a constrained adversarial optimization problem that decouples the teacher's prediction decision from the supervision signal exposed to the student, allowing the latter to be weakened while preserving the former. Second, we propose Selective Asymmetric Supervision Reshaping (SASR) to realize this objective at the OPD scoring interface. SASR consists of two key designs: 1) selective intervention, which focuses protection on positions with large teacher-student disagreement, 2) asymmetric reshaping, which modifies supervision
    
[^113]: 图循环 Transformer（Graph-Looped Transformer）

    Graph-Looped Transformer

    [https://arxiv.org/abs/2612.23876](https://arxiv.org/abs/2612.23876)

    提出 Graph-Looped Transformer（GLT），将解码器块组织成带可学习残差连接的完全图并在多个循环中复用，在固定 token 预算和匹配参数量下于各规模均降低验证损失约 0.14–0.16 nats，180M 模型的损失即可低于 1.11B 的顺序堆叠基线。

    

    现有的语言模型训练体系，涵盖模型架构、训练算法和缩放定律，都以计算最优性为指导原则。然而，语言模型训练正在进入一个数据受限、算力充裕的时代。我们认为，在数据最优的情境下，计算最优的模型设计未必是最理想的设计。受先前关于改进残差连接以及引入循环（或递归深度）的工作启发，我们提出了图循环 Transformer。GLT 不再将解码器块按线性堆叠，而是将它们组织成一个完全图：每个块与包括自身在内的每个块之间都有一条可学习的残差连接。相同的块和连接在多个循环中被重复使用。在固定的 token 预算和匹配的参数上限下，GLT 在每个规模上都降低了验证损失约 0.14 到 0.16 nats，并且一个 180M 的 GLT 的损失得分低于 1.11B 的顺序堆叠基线和递归深度基线。

    arXiv:2612.23876v1 Announce Type: cross  Abstract: The existing LM training stack, spanning model architectures, training algorithms, and scaling laws, assumes compute-optimality as the north star. However, we are approaching a data-constrained, compute-abundant regime in language model training. We posit that compute-optimal model designs are not necessarily the most ideal ones in the data-optimal regime. Inspired by prior works on improving residual connections and incorporating looping (or recurrent-depth), we propose Graph-Looped Transformers. Instead of stacking decoder blocks in a line, GLT arranges them in a complete graph: every block has a learned residual connection to every block, including itself. The same blocks and connections are reused for several cycles. On a fixed token budget and a matched parameter cap, GLT lowers validation loss at every size, by about 0.14 to 0.16 nats, and a 180M GLT scores below the 1.11B sequential baseline and below the recurrent-depth baselin
    
[^114]: NERVE：具有软电极-皮层交互的噪声与变异性鲁棒EEG基础模型

    NERVE: Noise-Variability-Robust EEG Foundation Model with Soft Electrode-Cortical Interactions

    [https://arxiv.org/abs/2612.23873](https://arxiv.org/abs/2612.23873)

    该论文提出NERVE，一种通过噪声鲁棒神经分词器（基于噪声增强输入的时频重建训练）和软电极-皮层交互机制，解决低信噪比、样本高变异性和电极空间依赖等信号采集难题的EEG基础模型，从而提升真实场景下的泛化性能。

    

    脑电图（EEG）是脑机接口（BCI）和许多临床应用的核心，用于测量大脑的电活动。近年来，EEG基础模型作为任务无关的通用表征学习者受到广泛关注，以解决不同任务和数据集之间的异质性问题。然而，先前的工作主要聚焦于处理格式多样的信号，往往忽视了信号采集方面的挑战，包括低信噪比（SNR）、样本间的高变异性，以及由电极放置和潜在皮层交互所产生的空间依赖性，这些因素会削弱模型在真实场景中的泛化能力。为应对这些挑战，我们提出了NERVE，一种新颖的具有软电极-皮层交互的噪声与变异性鲁棒EEG基础模型。具体而言，通过对噪声增强的输入进行时频重建来训练一个噪声鲁棒的神经分词器，学习离散的EEG表征……

    arXiv:2612.23873v1 Announce Type: cross  Abstract: Electroencephalography (EEG) is central to brain-computer interfaces (BCIs) and many clinical applications, measuring electrical brain activity. Recently, EEG foundation models have gained attention as task-agnostic, universal representation learners, addressing heterogeneity across tasks and datasets. However, prior work largely focuses on handling signals with diverse formats and often overlooks signal acquisition challenges, including low signal-to-noise ratios (SNR), high variability across samples, and spatial dependencies arising from electrode placement and latent cortical interactions, which can degrade generalization in real-world setting. To address these challenges, we propose NERVE, a novel noise-variability-robust EEG foundation model with soft electrode-cortical interactions. Specifically, a noise-robust neural tokenizer is trained through temporal-spectral reconstruction from noise-augmented inputs, learning discrete EEG
    
[^115]: 用于线性化视觉Transformer的因子化快速记忆

    Factorized Fast Memories for Linearizing Vision Transformers

    [https://arxiv.org/abs/2612.23861](https://arxiv.org/abs/2612.23861)

    提出因子化快速记忆（FFM），将快速学习器分解为头内共享的图像自适应特征图和多个存储库特定的关联状态，在将视觉Transformer线性化为测试时训练层时同时兼顾特征适配与基于内容的寻址多样性。

    

    将预训练的视觉Transformer线性化为测试时训练层，可以用基于当前图像更新的快速记忆来取代softmax注意力。单一的快速记忆会叠加所有图像块的关联，导致来自不同区域的查询检索到相似的响应；而复制完整的快速学习器则会对每个副本重复进行特征适配。鉴于适配后的特征图描述的是整幅图像，我们提出因子化快速记忆，将一个快速学习器分解为每个头内共享的一个图像自适应特征图，以及多个特定于存储库的关联状态。每增加一个存储库仅增加一个关联矩阵，并复用只需计算一次的查询特征。学习得到的写入分配将图像块分布到各个存储库中，并将每个存储库的键总结为一个依赖图像的地址，每个查询通过该地址读取基于内容的存储库混合。相同的分配还定义了存储库级别的关系蒸馏。

    arXiv:2612.23861v1 Announce Type: cross  Abstract: Linearizing pretrained Vision Transformers into test-time training (TTT) layers replaces softmax attention with fast memories updated on the current image. A single fast memory superimposes the associations of all patches, so queries from different regions retrieve similar responses, while replicating complete fast learners repeats feature adaptation for every copy. Since the adapted feature map describes the whole image, we propose Factorized Fast Memories (FFM), which factorize a fast learner into one image-adaptive feature map shared within each head and multiple bank-specific associative states. Each additional bank adds only an associative matrix and reuses query features computed once. Learned write assignments distribute patches across banks and summarize each bank's keys into an image-dependent address, through which each query reads a content-based mixture of banks. The same assignments define bank-level relational distillatio
    
[^116]: 面向机器遗忘的多步数据伪造与顺序审计

    Multi-Step Data Forging and Sequential Auditing for Machine Unlearning

    [https://arxiv.org/abs/2612.23851](https://arxiv.org/abs/2612.23851)

    本文研究机器遗忘中的 $k$ 步数据伪造攻击——替换样本先偏离原始参数轨迹制造“已遗忘”假象再返回原轨迹——并借助二阶变分矩阵 $\mathbf{M}_k$ 界定可伪造数据序列集合的体积，从而为遗忘真实性的顺序审计提供理论基础。

    

    机器遗忘旨在从已训练好的模型中移除指定训练数据的影响。由于重新训练可能代价高昂且会改变模型，服务提供者可能受到不正当的激励，在保留原始模型的同时出示虚假的遗忘证据。数据伪造使得这种欺骗成为可能：其做法是在所报告的训练轨迹中，用其他能产生几乎相同模型的样本替换指定数据。我们研究了 $k$ 步伪造，其中替换样本生成 $k$ 次随机梯度下降更新，这些更新可以偏离原始参数轨迹，制造出数据点已被移除的假象，然后再返回到原始轨迹。我们利用与“从数据序列到 $k$ 次更新后所得参数”这一映射相关联的二阶变分矩阵 $\mathbf{M}_k$，对能够实现这种返回的数据序列集合的体积进行了界定。在平滑性假设和均匀（摘要在此处被截断）

    arXiv:2612.23851v1 Announce Type: cross  Abstract: Machine unlearning seeks to remove the influence of designated training data from an already trained model. Since retraining can be costly and may change the model, a provider may be perversely incentivized to retain the original model while presenting false evidence of unlearning. Data forging enables such deception by replacing the designated data in a reported training trajectory with other samples that produce nearly the same model. We study $k$-step forging, where replacement samples generate $k$ stochastic gradient descent updates that may depart from the original parameter trajectory, creating the appearance of removing the data point, before returning to the original trajectory.   We bound the volume of the set of data sequences that achieve this return using a second variation matrix $\mathbf{M}_k$ associated with the map from data sequences to the parameter obtained after $k$ updates. Under smoothness assumptions and a unifor
    
[^117]: 用于重建时空心血管血流的物理信息扩散模型

    Physics-informed diffusion model for reconstructing spatio-temporal cardiovascular flow

    [https://arxiv.org/abs/2612.23830](https://arxiv.org/abs/2612.23830)

    提出了 CardioFlowGen，一种结合通用模板表示、条件神经场与潜空间扩散的物理信息生成框架，能够从不完整观测中概率性地重建运动心血管系统中的时空血流场。

    

    运动和变形生物结构中的流体流动在生理功能中起着关键作用。在心血管系统中，表征血流模式有助于深入了解心脏功能与疾病。尽管医学影像技术的进步使得对患者特异性解剖结构和运动的精细表征成为可能，但准确且高效地测量相应的流场仍然具有挑战性。计算流体力学提供了一种替代方案，但其需要通常无法完整测量的血流动力学边界条件。此外，不完整的观测可能无法唯一地确定潜在流场，这促使人们采用概率性方法进行流场重建。我们提出了 CardioFlowGen，这是一个物理信息驱动的生成式框架，它结合了通用模板表示、条件神经场和潜空间扩散，用于学习跨运动和解剖结构变化的时空流场分布。

    arXiv:2612.23830v1 Announce Type: cross  Abstract: Fluid flows within moving and deforming biological structures play a critical role in physiological function. In cardiovascular systems, characterizing blood flow patterns provides insights into cardiac function and disease. While advances in medical imaging enable detailed characterization of patient-specific anatomy and motion, accurately and efficiently measuring the corresponding flow fields remains challenging. Computational fluid dynamics offers an alternative but requires hemodynamic boundary conditions that are often incompletely measured. Moreover, incomplete observations may not uniquely determine the underlying flow field, motivating a probabilistic approach to flow reconstruction. We present CardioFlowGen, a physics-informed generative framework that combines a common-template representation, conditional neural fields, and latent diffusion to learn distributions of spatiotemporal flow fields across moving and anatomically v
    
[^118]: 固定惩罚探针下向量长度会改变MTEB分类任务的排名

    Vector length shifts MTEB classification rankings under a fixed-penalty probe

    [https://arxiv.org/abs/2612.23818](https://arxiv.org/abs/2612.23818)

    该论文发现MTEB分类任务的排名对向量长度敏感：将返回未归一化向量的模型以单位长度重新评分后，37个模型中有30个排名下降（最多下降58位），且共有715个模型对交换了顺序，表明向量长度会显著改变固定惩罚探针下的MTEB分类排名。

    

    用于文档路由和筛选的文本嵌入模型通常通过大规模文本嵌入基准（MTEB）来选择。其分类任务通过在每个类别的少量冻结向量上训练带有固定 $\ell_2$ 惩罚的逻辑回归探针来为模型打分，而将向量缩放 $c$ 倍等价于将该惩罚除以 $c^2$。对所有包含分类分数的254个英语模型进行审计后发现，58个模型根据其配置返回未归一化的向量，另有7个模型可能也是如此。通过基准自身的流程对其中37个模型重新评分，将每个向量归一化为单位长度（83%的官方任务分数在半分以内复现）。在单位长度下，所有37个模型在Banking77上的准确率均下降，而35个模型在TweetSentimentExtraction上的准确率上升。在七任务分类排名中，Kendall's $\tau_b$ 为0.955，共有715个模型对交换了排名顺序。37个模型中有30个排名下降，最多下降58位。

    arXiv:2612.23818v1 Announce Type: new  Abstract: Text-embedding models for routing and filtering documents are often chosen with the Massive Text Embedding Benchmark (MTEB). Its classification tasks score a model by training a logistic-regression probe with a fixed $\ell_2$ penalty on a few frozen vectors per class, and rescaling the vectors by $c$ is equivalent to dividing that penalty by $c^2$. An audit of the 254 English models with all classification scores finds 58 that return unnormalised vectors by their configuration and 7 more that probably do. Thirty-seven of them were re-scored through the benchmark's own pipeline with each vector normalised to unit length (83% of official task scores reproduce within half a point). At unit length, Banking77 accuracy falls for all 37 models and TweetSentimentExtraction accuracy rises for 35. In the seven-task classification ranking, Kendall's $\tau_b$ is 0.955 and 715 model pairs swap order. Thirty of the 37 models fall, by up to 58 places, 
    
[^119]: AdaELF：通过收敛感知的提前停止与 x̂₀-解码实现高效嵌入语言流的自适应采样

    AdaELF: Adaptive Sampling for Efficient Embedded Language Flows via Convergence-Aware Early Stopping and $\hat{x}_0$-Decoding

    [https://arxiv.org/abs/2612.23806](https://arxiv.org/abs/2612.23806)

    AdaELF提出了一种无需训练的自适应采样方法，利用干净嵌入估计在采样轨迹早期即收敛的特性，通过收敛感知的提前停止与x̂₀解码，大幅减少嵌入式语言流的去噪步骤开销，同时保持甚至提升生成质量。

    

    嵌入语言流（ELF）在基于扩散的文本生成器中实现了最先进的生成质量，但每个样本需要32-64次迭代去噪步骤，相比单次前向传播模型有32-64倍的开销，严重限制了其在延迟敏感应用中的部署。现有的扩散加速方法无法直接应用于ELF：离散扩散的提前停止依赖于逐标记置信度，而这在连续嵌入空间中并不存在；图像扩散调度器则基于与文本质量不对应的像素空间指标进行操作。在这项工作中，我们观察到在ELF的x-预测参数化下，干净嵌入估计 x̂₀^(t) 在采样轨迹完成之前就已充分收敛，并且基于这一早期估计进行解码所得到的质量与轨迹终点相当甚至更优。利用这一特性，我们提出了AdaELF，这是一种无需训练的自适应采样方法，它通过监控嵌入漂移来……

    arXiv:2612.23806v1 Announce Type: cross  Abstract: Embedded Language Flows (ELF) achieve state-of-the-art quality among diffusion-based text generators, yet require 32-64 iterative denoising steps per sample, a 32-64$\times$ overhead over single-pass models that severely limits deployment in latency-sensitive applications. Existing diffusion acceleration methods cannot be applied to ELF: discrete-diffusion early stopping relies on per-token confidence that is absent in continuous embedding space, while image-diffusion schedulers operate on pixel-space metrics that do not correspond to text quality. In this work, we observe that under ELF's x-prediction parameterization, the clean embedding estimate $\hat{x}_0^{(t)}$ converges well before the sampling trajectory completes, and that decoding from this early estimate yields equal or superior quality to the trajectory endpoint. Exploiting this property, we propose AdaELF, a training-free adaptive sampling method that monitors embedding dri
    
[^120]: 基于合成数据的半参数回归：分布精度何时足够？

    Semiparametric Regression with Synthetic Data: When Does Distributional Accuracy Suffice?

    [https://arxiv.org/abs/2612.23804](https://arxiv.org/abs/2612.23804)

    本文揭示了在半参数回归中，合成数据的分布即使在与真实分布常用度量下任意接近时，下游估计仍可能不一致，并给出了避免该失败所需的额外结构条件以及分布误差与下游估计误差之间的精确速率关系。

    

    生成式模型正被越来越多地用于生成与真实数据高度相似的合成数据，这为数据共享和科学分析拓展了机会。其中一个突出的应用是数字孪生：即个人或数据集的合成版本，旨在保留原始数据的重要特征，同时降低数据获取的门槛。尽管在理解生成式模型对底层数据分布的逼近程度方面已有理论进展，但这种分布精度是否能延续到下游统计分析中仍不清楚。我们在一个常见的半参数设定中研究这一问题。我们证明，学习到的分布可以在常用度量下任意接近真实分布，而下游估计量却仍然是不一致的。我们指出了避免这种失败所需的额外结构，并推导出了将分布误差与下游估计误差联系起来的精确速率。我们提供了

    arXiv:2612.23804v1 Announce Type: cross  Abstract: Generative models are increasingly used to produce synthetic data that closely resemble real data, expanding opportunities for data sharing and scientific analysis. One prominent application is digital twins: synthetic versions of individuals or datasets designed to preserve important features of the original data while reducing barriers to access. Despite theoretical advances in understanding how well generative models approximate the underlying data distribution, it remains unclear whether this accuracy carries over to downstream statistical analyses. We study this question in a common semiparametric setting. We show that a learned distribution can become arbitrarily close to the true distribution under commonly used metrics while the downstream estimate remains inconsistent. We identify the additional structure needed to avoid this failure and derive sharp rates linking distributional error to downstream estimation error. We provide
    
[^121]: 通过负梯度范数正则化实现Heavy-Ball方法的实例级加速

    Instance-Wise Acceleration of the Heavy-Ball Method via Negative Gradient Norm Regularization

    [https://arxiv.org/abs/2612.23803](https://arxiv.org/abs/2612.23803)

    提出NGNR-HB方法，通过负梯度范数正则化技术克服了Heavy-Ball方法在病态问题上受Hessian条件数制约的收敛速率局限，实现了实例级的最优收敛加速。

    

    我们研究光滑目标函数的最小化问题，假设初始点足够接近某个满足Hessian矩阵特定正则性条件的局部极小值点。在此设定下，Heavy-Ball（HB）方法已被证明在若干类一阶方法中达到了最优的最坏情况收敛速率。然而，从实例级最优收敛速率的角度来看，HB所能达到的最优速率由局部极小值点处Hessian矩阵的条件数决定。这一结果揭示了HB在病态问题上的局限性，尽管它在所考虑的函数类上具有最坏情况最优性。为克服这一局限，我们提出了负梯度范数正则化Heavy-Ball（NGNR-HB）方法，该方法将HB应用于一个递归正则化的目标函数，其梯度仅通过一阶oracle信息进行近似。结果表明，NGNR-HB...

    arXiv:2612.23803v1 Announce Type: cross  Abstract: We study the minimization of smooth objective functions under the assumption that the initial point is sufficiently close to a local minimizer satisfying certain regularity conditions on the Hessian. In this setting, the Heavy-Ball (HB) method is known to achieve the optimal worst-case convergence rate among several classes of first-order methods. From the perspective of instance-wise optimal convergence rates, however, the optimal rate achievable by HB is determined by the condition number of the Hessian at the local minimizer. This result reveals a limitation of HB on ill-conditioned problems, despite its worst-case optimality over the considered function class. To overcome this limitation, we propose the Negative Gradient Norm Regularized Heavy-Ball (NGNR-HB) method, which applies HB to a recursively regularized objective function whose gradient is approximated using only first-order oracle information. It is shown that NGNR-HB pres
    
[^122]: 理解与增强SAM的相位依赖性加速效应

    Understanding and Enhancing the Phase-Dependent Acceleration of SAM

    [https://arxiv.org/abs/2612.23798](https://arxiv.org/abs/2612.23798)

    该论文首次从理论上证明，SAM在优化中期的加速源于其纯粹的优化加速效应，而非平坦极小值选择带来的泛化优势。

    

    锐度感知最小化在机器学习应用中取得了显著的实证成功，这在很大程度上归因于它在全局最小值集合中偏好更平坦的极小值。然而，我们证明，与SAM搭配使用的 $\ell_2$ 正则化可以使正则化目标函数的极小值唯一，这表明平坦极小值选择机制无法完全解释SAM的优势。相反，在目标函数满足某一结构条件下，我们证明在优化的中间阶段——即最优性间隙适中但不可忽略的阶段——SAM在使用两倍于随机梯度下降（SGD）的梯度评估次数的条件下，能够加速期望目标上界的下降。据我们所知，这项工作首次从理论视角揭示了SAM纯粹的优化加速效应，而非其基于锐度的泛化效应。

    arXiv:2612.23798v1 Announce Type: new  Abstract: Sharpness-Aware Minimization (SAM) has achieved remarkable empirical success across machine learning applications, largely attributed to its bias toward flatter minima among the set of global minimizers. However, we show that $\ell_2$-regularization, routinely used alongside SAM, can make the minimizer of the regularized objective unique, indicating that flat-minima selection cannot fully explain SAM's benefits. Instead, under a structural condition on the objective, we demonstrate that SAM accelerates the reduction of the expected objective upper bound under twice the number of gradient evaluations relative to Stochastic Gradient Descent (SGD) during the middle phase of optimization, where the optimality gap is moderately small yet non-negligible. To the best of our knowledge, this work provides the first theoretical perspective highlighting SAM's pure optimization acceleration rather than its sharpness-based generalization effects. Lev
    
[^123]: 对 Linial 与 Nisan 自适应近似容斥问题的否定回答以及模型池选择的尖锐阈值

    A negative answer to Linial and Nisan's adaptive approximate inclusion-exclusion question and a sharp threshold for model pool selection

    [https://arxiv.org/abs/2612.23797](https://arxiv.org/abs/2612.23797)

    本文否定性地回答了 Linial 与 Nisan 关于自适应近似容斥的公开问题，证明了估计并集大小在最坏情况下需要指数级的交集查询次数，并由此揭示了模型池选择中一个尖锐的误差阈值。

    

    我们对 Linial 和 Nisan 提出的关于自适应近似容斥的问题给出否定回答。对于大小为 U=2^⌈√n⌉ 的全集中的 n 个集合，即使使用随机自适应算法，要以 1/5 的相对误差、2/3 的成功概率估计并集大小，在最坏情况下也需要 2^Θ(√n) 次精确交集查询。每个查询的答案只有 O(√n) 比特。因此，不可能存在关于 n 和 log U 的多项式查询界。对于相对误差和加性误差两种情形，我们确定了对数查询复杂度（精确到常数因子）作为 n、U 和精度参数的函数。证明的关键在于构造有限集系统上的两个分布：它们能区分并集大小，同时使自适应查询记录在总变差距离下保持接近。由此我们得到了模型选择的一个尖锐误差阈值。若一个模型池中至少有一个成员能解决某个例子，则称该池覆盖该例子。假设每个模型的准确率均为 1/2，且所有成对……（原文摘要在此处截断）

    arXiv:2612.23797v1 Announce Type: cross  Abstract: We give a negative answer to Linial and Nisan's question on adaptive approximate inclusion-exclusion. For $n$ sets in a universe of size $U=2^{\lceil\sqrt n\rceil}$, estimating the union size to relative error $1/5$ with success probability $2/3$ requires $2^{\Theta(\sqrt n)}$ exact intersection queries in the worst case, even for randomized adaptive algorithms. Each answer has only $O(\sqrt n)$ bits. Thus no query bound polynomial in $n$ and $\log U$ is possible. We determine the logarithm of the query complexity up to constant factors as a function of $n$, $U$ and the accuracy, for both relative and additive error. The proof constructs two distributions on finite set systems that separate union sizes while keeping adaptive transcripts close in total variation. This yields a sharp error threshold for model selection. A pool covers an example if at least one member solves it. Suppose every model has accuracy $1/2$ and all pairwise outc
    
[^124]: 面向部分标签消歧的不确定性感知奖励建模

    Uncertainty-Aware Reward Modeling for Partial Label Disambiguation

    [https://arxiv.org/abs/2612.23790](https://arxiv.org/abs/2612.23790)

    该论文提出UA-PLL方法，将部分标签学习中的标签选择建模为不确定性下的单步决策问题，利用基于狄利克雷分布的策略网络与Actor-Critic架构进行证据深度学习式的不确定性量化，自适应地为高不确定性实例选择候选标签，从而避免传统消歧方法的误差累积。

    

    部分标签学习（PLL）应对的是一种具有挑战性的场景：每个训练实例都与一组候选标签相关联，其中只有一个标签是正确的。现有方法通常依赖启发式消歧策略或迭代标签细化，这容易导致误差累积，且往往缺乏可靠的不确定性估计。为解决这些局限性，我们提出了一种新颖的不确定性感知奖励建模方法用于部分标签消歧（UA-PLL），该方法将标签选择形式化为不确定性下的单步决策问题。具体而言，我们将分类器建模为基于狄利克雷分布的策略网络，通过证据深度学习实现有原则的不确定性量化。我们的方法不执行确定性的标签消歧，而是利用Actor-Critic（演员-评论家）架构，通过随机策略自适应地为高不确定性实例选择候选标签，从而缓解（原文摘要在此处截断）……

    arXiv:2612.23790v1 Announce Type: new  Abstract: Partial Label Learning (PLL) addresses the challenging scenario where each training instance is associated with a set of candidate labels, among which only one is correct. Existing methods typically rely on heuristic disambiguation strategies or iterative label refinement, which are prone to error accumulation and often lack reliable uncertainty estimation. To address these limitations, we propose a novel uncertainty-aware reward modeling for partial label disambiguation (UA-PLL), which formulates label selection as a single-step decision-making problem under uncertainty. Specifically, we model the classifier as a Dirichlet-based policy network, enabling principled uncertainty quantification via evidential deep learning. Instead of performing deterministic label disambiguation, our method leverages an Actor-Critic architecture to adaptively select candidate labels for high-uncertainty instances through stochastic policies, thereby mitiga
    
[^125]: 极限下的非均匀语言识别

    Non-Uniform Language Identification in the Limit

    [https://arxiv.org/abs/2612.23785](https://arxiv.org/abs/2612.23785)

    本文通过 Angluin 极限识别条件的一个变体，刻画了哪些可数语言集合允许非均匀极限识别（即所需正例数量与呈现顺序无关但可依赖于目标），并进一步刻画了更强的均匀识别要求及多种放宽输出的变体能否克服非均匀识别的障碍。

    

    我们研究极限意义下的语言识别问题，并探讨在何种情况下识别所需的示例数量可以独立于其呈现顺序而有界。学习者必须在极限意义下识别每个目标语言，并且只要观察到与目标相关的特定数量的不同正例，就必须给出正确结果。在学习理论中，允许该界限依赖于目标的做法被称为非均匀保证。我们通过 Angluin 极限识别条件的一个变体，刻画了哪些可数语言集合允许非均匀识别，并类似地刻画了更强的均匀识别要求，即每个目标所需的示例数量相同。我们将这些刻画扩展到经典与近期工作中研究的若干变体，探究它们能否克服非均匀识别所面临的障碍。其中两种变体放宽了何为有效输出的标准：(1) 接受一种语言，该语言 d……

    arXiv:2612.23785v1 Announce Type: cross  Abstract: We study language identification in the limit and ask when the number of examples needed for identification can be bounded independently of their order of presentation. The learner must identify every target in the limit and be correct whenever it has observed a target-dependent number of distinct positive examples. In learning theory, allowing the bound to depend on the target is known as a non-uniform guarantee. We characterize which countable collections admit non-uniform identification through a variant of Angluin's condition for identification in the limit, and similarly characterize the stronger requirement of uniform identification, where the number of examples is the same for each target. We extend these characterizations to variants studied in classical and recent work, asking whether they can overcome the obstacles to non-uniform identification. Two variants relax what counts as a valid output: (1) accepting a language that d
    
[^126]: 强化神经过程：学习记忆策略以实现高效顺序预测

    Reinforced Neural Processes: Learning Memory Policies for Efficient Sequential Prediction

    [https://arxiv.org/abs/2612.23780](https://arxiv.org/abs/2612.23780)

    该论文提出强化神经过程（RNP），通过强化学习让模型基于自身预测信号自动学习上下文记忆的插入与驱逐策略，取代固定启发式方法，从而在有限内存下实现高效的不确定性感知顺序预测。

    

    神经过程（Neural Processes, NPs）为不确定性感知回归提供了一个轻量级框架，它通过在包含观测到的输入-输出样本的紧凑上下文集上进行条件化预测，可应用于元回归、贝叶斯优化和时空预测等场景。然而，在持续学习设置中，上下文选择成为一个在线记忆问题：随着新观测的到达，应该保留哪些样本？由于保留所有观测是不可行的，受限内存的实现依赖于固定启发式方法，如滑动窗口、蓄水池采样或惊讶阈值，每一种都编码了一个静态的记忆先验。我们提出了强化神经过程（RNP），这是一个与骨干网络无关的记忆框架，它将分层上下文缓冲区与门控双分支编码器相结合，并从模型自身的预测信号中学习插入/驱逐策略：每个记忆操作相对于其反事实情形所引发的下游对数似然……（原文摘要截断）

    arXiv:2612.23780v1 Announce Type: cross  Abstract: Neural Processes (NPs) provide a lightweight framework for uncertainty-aware regression by conditioning predictions on a compact context set of observed input-output examples in settings such as meta-regression, Bayesian optimization, and spatiotemporal prediction. In continuous learning settings, however, context selection becomes an online memory problem: as new observations arrive, which examples should be retained? Since retaining every observation is intractable, bounded-memory implementations rely on fixed heuristics such as sliding windows, reservoir sampling, or surprise thresholds, each encoding a static memory prior. We introduce Reinforced Neural Processes (RNP), a backbone-agnostic memory framework that pairs a tiered context buffer with a gated two-branch encoder and learns an insertion/eviction policy from the model's own predictive signal: the downstream log-likelihood induced by each memory action relative to its counte
    
[^127]: 面向eVTOL生成式气动设计的流匹配先验在线强化学习

    Online reinforcement learning of a flow-matching prior for generative aerodynamic design of an eVTOL

    [https://arxiv.org/abs/2612.23778](https://arxiv.org/abs/2612.23778)

    该论文提出将有界优势加权流匹配更新（Bounded-AWR）融入在线强化学习，在预训练流匹配生成先验的基础上对eVTOL机体设计分布进行在线微调，从而在有限黑盒评估预算和重尾奖励条件下实现高效且无需价值函数的生成式气动设计。

    

    电动垂直起降飞行器的气动设计具有高维设计空间和昂贵数值分析的特点。纯强化学习必须从缺乏先验信息的初始策略出发探索该空间，而离线生成模型无法获取超出其训练数据之外的新气动信息。本工作将这两种范式相结合：先在可行的机体设计上预训练一个流匹配模型，随后通过在线强化学习对其设计分布进行微调。在线学习将完整的机体外形视为单步动作，并由VSPAERO中的多参考系准稳态涡格法返回奖励信号。为了在严苛的黑盒评估预算和重尾奖励离群值的条件下处理问题，且无需拟合价值函数，本研究提出了一种有界优势加权流匹配更新方法，该方法保留了……

    arXiv:2612.23778v1 Announce Type: cross  Abstract: The aerodynamic design of electric vertical take-off and landing (eVTOL) aircraft is characterized by a high-dimensional design space and costly numerical analysis. Pure reinforcement learning must explore this space from an uninformative initial policy, whereas an offline generative model cannot acquire new aerodynamic information beyond its training data. This work combines the two paradigms by pretraining a flow-matching model on feasible airframe designs and subsequently fine-tuning its design distribution through online reinforcement learning. Online learning treats a complete airframe as a single-step action, with the multiple reference frame quasi-steady vortex lattice method (MRF-VLM) in VSPAERO returning a reward signal. To handle tight black-box evaluation budgets and heavy-tailed reward outliers without fitting a value function, this study proposes a bounded advantage-weighted flow-matching update (Bounded-AWR) that retains 
    
[^128]: 在最小假设下界定因果效应：一篇教程

    Bounding Causal Effects Under Minimal Assumptions: A Tutorial

    [https://arxiv.org/abs/2612.23766](https://arxiv.org/abs/2612.23766)

    这篇教程在最小假设下为二元、多水平和连续处理推导出因果效应的尖锐界限，展示了不同来源的限制如何联合收窄因果结论，并揭示平均效应可能掩盖实质性危害的问题。

    

    随机化实验能够识别干预的平均效应，但实验往往不可行，且结构因果模型通常只有部分是已知的。本教程探讨的问题是：在给定观测数据以及分析者愿意做出的假设的情况下，哪些因果效应仍然是可能的。我们通过构造能够重现观测数据的总体，为二元、多水平和连续处理推导出尖锐界限。我们展示了来自不同来源的限制何时能够联合排除各自单独允许的效应，以及为什么平均效应可能掩盖实质性的危害。我们将关于未观测响应的不确定性与抽样误差和数值近似区分开来。来自政策评估、算法公平性和预测的因果解释的例子表明，哪些决策已被证据确定，哪些额外的观测可能改变这些决策。

    arXiv:2612.23766v1 Announce Type: cross  Abstract: Randomized experiments identify an intervention's average effect, but experiments are often infeasible and the structural causal model is usually only partly known. This tutorial asks which causal effects remain possible given the observations and the assumptions an analyst is willing to make. We derive sharp bounds for binary, multilevel, and continuous treatments by constructing populations that reproduce the observed data. We show when restrictions from different sources jointly exclude effects that each source permits on its own, and why a mean effect can conceal substantial harm. We separate uncertainty about unobserved responses from sampling error and numerical approximation. Examples from policy evaluation, algorithmic fairness, and causal explanations of predictions show which decisions the evidence settles and which additional observations could change them.
    
[^129]: 依赖数据下非凸在线SGD的末次迭代收敛性

    Last-iterate convergence of non-convex online SGD with dependent data

    [https://arxiv.org/abs/2612.23764](https://arxiv.org/abs/2612.23764)

    该论文针对数据服从φ-混合相关过程的非凸优化问题，建立了在线SGD的末次迭代收敛理论，揭示了采样策略、混合速率与优化动态如何共同决定收敛性，并分析了子采样和小批量采样缓解数据依赖影响的有效性。

    

    随机梯度下降（SGD）通常是在数据样本独立同分布的假设下进行分析的。然而在实践中，随时间收集的样本往往是相关的，这会使随机梯度产生偏差并减慢训练过程。我们研究了当数据服从时间相关的φ-混合过程时，非凸优化问题的在线SGD。我们的分析解释了采样策略、数据相关性衰减的速率以及优化动态如何共同决定末次迭代收敛性。特别地，我们研究了子采样和小批量采样方法如何缓解数据依赖的影响，以及它们的有效性如何依赖于混合速率。

    arXiv:2612.23764v1 Announce Type: new  Abstract: Stochastic gradient descent (SGD) is usually analyzed under the assumption that data samples are independent and identically distributed. In practice, however, samples collected over time are often correlated, which can bias stochastic gradients and slow down the training process. We study online SGD for non-convex optimization problems when the data follow a temporally dependent $\phi$-mixing process. Our analysis explains how the sampling strategy, the rate at which data correlations decay, and the optimization dynamics together determine last-iterate convergence. In particular, we investigate how subsampling and mini-batch sampling methods mitigate the effects of data dependence and how their effectiveness depends on the mixing rate.
    
[^130]: 运动控制机器人滑动条件下1,854件服装的多模态触觉数据集

    Multimodal tactile dataset of 1,854 garments under motion-controlled robotic sliding

    [https://arxiv.org/abs/2612.23763](https://arxiv.org/abs/2612.23763)

    该论文构建了首个针对1,854件商业服装、在80种可控滑动条件下采集的多模态触觉数据集（包含摩擦声、三轴加速度和法向力），并以98.1%的表面识别准确率验证了数据的可重复性与区分性。

    

    摩擦引起的抚摸声与振动和服装的触觉特性密切相关，它们取决于织物本身以及抚摸的速度、方向和力度。然而，目前尚无公开数据集记录多种商业服装的这些特性，这阻碍了不同服装之间的比较。本文提出了ZOZO服装触觉数据集，这是一个在运动控制机器人滑动条件下采集的、针对1,854件二手商业服装的多模态触觉数据集。机器人在80种条件（八个方向、五种速度、两种力度）下抚摸了2,096个服装表面，每种条件重复四次。该数据集包含来自670,720次抚摸的摩擦声、三轴加速度和法向力数据，并附带照片、表面扫描和纤维成分信息。摩擦声分类器在留出的重复样本中识别表面的准确率达到98.1%，表明 recordings 具有可重复性并能区分不同表面。当方向同时变化时，准确率降至49.3–86.2%。

    arXiv:2612.23763v1 Announce Type: cross  Abstract: Friction-induced sound and vibration from stroking a garment are closely related to its tactile properties. They depend on the fabric and on the speed, direction and force of the stroke. However, no public dataset records them across diverse commercial garments, which hinders comparison between garments. Here we present the ZOZO Garment Tactile Dataset, a multimodal tactile dataset of 1,854 second-hand commercial garments under motion-controlled robotic sliding. A robot stroked 2,096 garment surfaces under 80 conditions (eight directions, five speeds, two forces), four times each. The dataset contains frictional sound, triaxial acceleration and normal force from 670,720 strokes, with photographs, surface scans and fiber composition. A frictional-sound classifier identified surfaces in held-out repeats with 98.1% accuracy, indicating that recordings are repeatable and distinguish surfaces. Accuracy fell to 49.3-86.2% when both direction
    
[^131]: 超越局部重建：面向扩散模型量化的转移重建方法

    Beyond Local Reconstruction: Transition Reconstruction for Quantizing Diffusion Models

    [https://arxiv.org/abs/2612.23758](https://arxiv.org/abs/2612.23758)

    该论文提出 TRecQ-DM 框架，突破了传统后训练量化只做局部层/块重建的局限，通过直接对齐全精度与量化模型的反向去噪转移过程进行量化优化，避免局部量化误差在多步推理中被传播和放大。

    

    扩散模型的后训练量化（PTQ）通常以中间特征作为局部重建目标来重建单个层或块。然而在推理过程中，所有量化算子都会参与每一个反向去噪步骤，因此局部量化误差会随着后续计算不断传播，并可能在多个量化位点之间被放大。为了解决这一局限，我们提出了面向扩散模型量化的转移重建框架 TRecQ-DM，这是一种直接重建模型原生反向转移过程的 PTQ 框架。TRecQ-DM 包含两个核心组件：去噪转移重建（DTR）和转移引导量化求解器（TQS）。DTR 在相同的当前状态、条件、时间步和采样创新项下，对齐全精度模型与量化模型的下一时刻状态。在该目标下，TQS 初始化等效通道缩放因子，并将其与逐权重舍入、权重缩放因子以及时间步条件激活缩放进行联合优化（摘要在此处不完整）。

    arXiv:2612.23758v1 Announce Type: cross  Abstract: Post-training quantization (PTQ) of diffusion models typically reconstructs individual layers or blocks using intermediate features as local reconstruction targets. At inference, all quantized operators participate in every reverse step, so local quantization errors propagate through subsequent computation and may be amplified across quantization sites. To address this limitation, we propose Transition Reconstruction for Quantizing Diffusion Models (TRecQ-DM), a PTQ framework that directly reconstructs the model-native reverse transition. TRecQ-DM comprises Denoising Transition Reconstruction (DTR) and Transition-Guided Quantization Solver (TQS). DTR aligns full-precision and quantized next states under identical current states, conditions, timesteps, and sampling innovations. Under this objective, TQS initializes equivalent channel scales and jointly optimizes them with per-weight rounding, weight scales, and timestep-conditioned acti
    
[^132]: TraceGym：面向终端智能体训练的失败驱动环境合成

    TraceGym: Failure-Driven Environment Synthesis for Training Terminal Agents

    [https://arxiv.org/abs/2612.23755](https://arxiv.org/abs/2612.23755)

    TraceGym 提出了一个完全自动化的流水线，通过失败诊断将智能体在终端环境中的错误提炼为可复用的失败契约，并据此合成可执行的训练环境，让智能体重返犯错的情境学习正确决策。

    

    大语言模型智能体越来越多地被用于解决终端环境中的任务，但它们仍然频繁犯错。这些失败是宝贵的学习信号，因为同类错误——例如不检查输出就宣布任务成功——会在彼此不相关的任务中反复出现。先前的工作要么在推理时将这类失败用作反馈，要么在修正后的轨迹上进行微调，或者围绕失败的能力合成新任务。然而，这些方法都没有让智能体重返其犯错的情境并学会在该情境中正确行动。我们提出 TraceGym，一个完全自动化的流水线，它将智能体的失败转化为可执行的训练环境，每个环境都让智能体回到其曾做出错误决策的情境中，从而学习正确的做法。该流水线包含三个阶段：失败诊断将智能体的错误提炼为“失败契约”（failure contracts），即可复用的规格说明，刻画了一个错误决策及其正确的替代方案……（摘要在此处截断）

    arXiv:2612.23755v1 Announce Type: new  Abstract: LLM agents are increasingly used to solve tasks in terminal environments, yet they still make frequent mistakes. These failures are a valuable learning signal, because the same kinds of errors, such as declaring success without checking the output, recur across otherwise unrelated tasks. Prior work uses such failures as feedback at inference time, fine-tunes on corrected trajectories, or synthesizes new tasks around the capability that failed. However, none of them makes the agent revisit the situation in which it erred and learn to act correctly there. We introduce TraceGym, a fully automated pipeline that turns an agent's failures into executable training environments, each placing the agent back in a situation where it made a wrong decision so that it can learn the right one. It has three stages. Failure diagnosis distills the agent's errors into failure contracts, reusable specifications of a wrong decision and its correct alternativ
    
[^133]: 用于Lévy桥生成模型的分数阶得分概率流

    Fractional Score Probability Flows for L\'{e}vy Bridge Generative Models

    [https://arxiv.org/abs/2612.23747](https://arxiv.org/abs/2612.23747)

    本文提出“有序桥分数阶得分”这一新概念来构建由Lévy过程驱动的桥生成模型，并推导出具有相同时间边缘分布的确定性ODE采样器，同时证明了去噪得分匹配训练框架依然适用。

    

    扩散模型和扩散桥模型采用布朗运动作为前向动态过程，其对应于以局部得分函数作为逆采样的附加漂移项。近年来，非高斯动力学在生成和翻译任务中展现出更好的性能。在本文中，我们聚焦于由Lévy过程驱动的桥模型，并开发了相应的反向采样器。具体而言，我们发现传统的得分函数和分数阶得分均不足以构建Lévy桥模型，为此我们引入了有序桥分数阶得分。为解决反向跳跃采样的困难，我们推导出了一个具有相同时间边缘分布的确定性常微分方程（ODE），并给出了需要神经网络学习的速度场。结果表明，去噪得分匹配（DSM）框架对于Lévy桥模型仍然适用。

    arXiv:2612.23747v1 Announce Type: new  Abstract: Diffusion models and diffusion bridge models utilize Brownian motion as the forward dynamic process, which corresponds to the local score function as the additional drift for inverse sampling. In recent years, the non-Gaussian dynamics have demonstrated improved performance in generation and translation tasks. In this paper, we focus on the bridge model driven by the L\'{e}vy process and develop the corresponding reverse sampler. Specifically, we find that both the conventional score function and fractional score are insufficient to construct the L\'{e}vy bridge models. Instead, we introduce the ordered bridge fractional score. To address the difficulty of reverse jump sampling, we derive a deterministic ordinary differential equation (ODE) with the same time marginals and derive the velocity field that needs to be learned by the neural networks. It is shown that the denoising score matching (DSM) framework is still applicable for L\'{e}
    
[^134]: 面向跳跃扩散与随机波动率模型的收益提升式物理信息深度算子网络期权定价方法

    Payoff-Lifted Physics-Informed Deep Operator Networks for Option Pricing under Jump-Diffusion and Stochastic-Volatility Models

    [https://arxiv.org/abs/2612.23744](https://arxiv.org/abs/2612.23744)

    提出一种收益提升式物理信息DeepONet框架，将解析收益结构嵌入参数条件化解算子，仅学习控制方程决定的剩余修正且无需标注解数据，在Merton、Kou等非光滑跳跃扩散与随机波动率期权定价基准上实现了10⁻⁹量级的超高精度。

    

    一个统一的物理信息学习框架能否解决收益函数的不规则性、捕捉非局部跳跃动力学，并在多样化市场条件下准确为期权定价？我们提出了一种收益提升式物理信息DeepONet（PI-DeepONet），它将解析收益结构嵌入到参数条件化的解算子中。该方法并非学习整个定价解，而是仅从控制方程中学习剩余的修正部分，无需带标签的解数据。该框架结合了GELU激活函数、时间切片梯形求积、混合精度Adam优化以及设备端float64 L-BFGS优化。在涉及Merton、Kou、局部波动率和非线性波动率模型的六个非光滑基准测试中，该方法实现了1.8×10⁻⁹至1.2×10⁻⁸的最大误差，而光滑基准测试的误差为1.7×10⁻⁷。在非光滑基准测试中，希腊字母（敏感度指标）的均方误差保持在10⁻¹²以下，光滑基准中低于10⁻⁹。

    arXiv:2612.23744v1 Announce Type: new  Abstract: Can a unified physics-informed learning framework resolve payoff irregularities, capture nonlocal jump dynamics, and accurately price options across diverse market conditions? We propose a payoff-lifted physics-informed DeepONet (PI-DeepONet) that embeds analytical payoff structure into a parameter-conditioned solution operator. Rather than learning the entire pricing solution, it learns only the remaining correction from governing equations, without labelled solution data. The framework combines GELU activations, time-sliced trapezoidal quadrature, mixed-precision Adam, and on-device float64 L-BFGS optimization. Across six non-smooth benchmarks involving Merton, Kou, local-volatility, and nonlinear-volatility models, it achieves maximum errors of $1.8\times10^{-9}$--$1.2\times10^{-8}$, compared with $1.7\times10^{-7}$ for a smooth benchmark. Greek mean squared errors remain below $10^{-12}$ on the non-smooth benchmarks and below $10^{-9
    
[^135]: 通过审计科学智能体控制假发现

    Controlling False Discoveries via Auditing Scientific Agents

    [https://arxiv.org/abs/2612.23740](https://arxiv.org/abs/2612.23740)

    该论文提出“审计式发现”协议，将科学智能体的探索与报告分离，通过在保留数据上审计候选声明并控制错误发现率，将五个智能体系统的假发现率降至最多1.3%，同时比智能体自行报告或常规校正方法报告出更多真实的科学发现。

    

    科学发现智能体可以在单个数据集上测试数百个假设，但通常由同一个智能体决定报告什么内容。我们在具有已知真实答案（ground truth）的合成和半合成环境中评估了五个智能体系统。尽管这些智能体发现了许多真实的候选结果，但其报告的声明中有18%-66%是错误的。为了控制假发现，我们提出了“审计式发现”，这是一种与具体智能体无关的协议，将探索与报告过程分离。智能体在数据的一部分上进行探索，并将候选声明注册以供审计。审计在探索阶段未使用的数据上测试这些候选声明，并在错误发现率（FDR）受控的前提下选择要报告的声明。在所有五个智能体上，审计都将观察到的FDR降低至最多1.3%。审计还改善了可靠性-产出前沿：在相同的观察FDR下，与在探索数据上直接进行校正或智能体自行报告相比，该方法能报告更多真实的发现，部分原因是通过重新……

    arXiv:2612.23740v1 Announce Type: new  Abstract: Scientific discovery agents can test hundreds of hypotheses on a single dataset, but the same agent typically decides what to report. We evaluate five agent systems in synthetic and semi-synthetic environments with known ground truth. Although the agents find many true candidates, 18-66% of their reported claims are false. To control false discoveries, we introduce Audited Discovery, an agent-agnostic protocol that separates exploration from reporting. The agent explores one portion of the data and registers candidate claims for an audit. The audit tests these candidates on data withheld from exploration and selects claims to report under false discovery rate (FDR) control. Across all five agents, auditing reduces observed FDR to at most 1.3%. Auditing also improves the reliability-yield frontier. At a matched observed FDR, it reports more true discoveries than correction on the exploration data or the agents' own reporting, partly by re
    
[^136]: DeCaF：解码器校准的流匹配在合成视觉脑电中保留刺激信息

    DeCaF: Decoder-Calibrated Flow Matching Preserves Stimulus Information in Synthetic Visual EEG

    [https://arxiv.org/abs/2612.23737](https://arxiv.org/abs/2612.23737)

    提出DeCaF，一种由冻结EEG解码器在训练中校准的图像条件流匹配模型，能够保留合成视觉脑电中的刺激信息，并在THINGS-EEG2上实现最佳的图像检索性能。

    

    神经活动的生成模型如今能够合成对自然图像的EEG响应，其波形与频谱 closely 匹配真实记录的试次。然而，这些合成响应是否也携带了诱发它们的图像的相关信息，尚未得到直接检验。我们通过EEG到图像的解码来回答这一问题，衡量图像从合成EEG中被检索的效果，以及在合成EEG上训练的解码器迁移到真实记录时的表现。在这一评估标准下，尽管多个现有生成器能够匹配真实EEG的信号统计特性，但它们丢失了大部分图像特异信息。我们提出了解码器校准流（Decoder-Calibrated Flow, DeCaF），这是一种图像条件化的流匹配模型，在训练过程中由一个冻结的EEG解码器进行校准，该解码器对可恢复的刺激信息给予奖励。在THINGS-EEG2数据集上，DeCaF在所测试的生成器中取得了最高的检索准确率，其合成的试次所训练的解码器能够迁移至真实记录（摘要在此处被截断）。

    arXiv:2612.23737v1 Announce Type: cross  Abstract: Generative models of neural activity can now synthesize EEG responses to natural images that closely match recorded trials in their waveforms and spectra. Whether these synthetic responses also carry the information about the image that evoked them, however, has not been tested directly. We address this question with EEG-to-image decoding, measuring how well images are retrieved from synthetic EEG and how well decoders trained on synthetic EEG transfer to real recordings. Under this evaluation, several existing generators lose most of the image-specific information despite matching the signal statistics of real EEG. We introduce Decoder-Calibrated Flow (DeCaF), an image-conditioned flow-matching model that is calibrated during training by a frozen EEG decoder that rewards recoverable stimulus information. On THINGS-EEG2, DeCaF achieves the highest retrieval among the tested generators, its synthetic trials train the decoders that trans
    
[^137]: Saturn：面向物理系统的前沿时间序列基础模型

    Saturn: the frontier time-series foundation model for physical systems

    [https://arxiv.org/abs/2612.23735](https://arxiv.org/abs/2612.23735)

    该论文推出了面向物理系统的CAFE基准，首次在46个公开数据集上统一评估时间序列基础模型的冻结表示对运行工况识别、漂移检测与事件预测三类问题的编码能力，并发布了前沿物理系统时间序列基础模型Saturn。

    

    地球上没有任何数据源比工厂产生的数据更多——比所有每日YouTube上传内容加起来还要多一万倍——记录这些数据是为了回答来自物理系统的三个重要问题：系统当前处于哪种运行工况、是否正在偏离正常运行、以及是否即将发生事件。大多数时间序列基准测试评估的是数值预测能力，奖励的是适合金融、零售和网络流量的统计外推，而非捕捉支配制造、机器人和能源基础设施的真实物理动态。少数其他基准虽涵盖这三个问题，但每次只针对其中一个，从未将其结合起来。本文提出的CAFE基准填补了这一空白：在来自46个现有公开数据集的传感器轨迹上，通过模型冻结表示编码回答这三个问题所需的系统动态的程度来对其进行评判。现有的时间序列基础模型并不能为……学习更好的状态表示（原文摘要在此处截断）

    arXiv:2612.23735v1 Announce Type: cross  Abstract: No source on Earth produces more data than factories, 10,000 times more than all daily YouTube uploads combined, recorded to answer three important questions from a physical system: which operational regime it is in, whether it is drifting from nominal operation, and whether an event is coming. Most time-series benchmarks score value forecasting, rewarding statistical extrapolation suited to finance, retail, and web traffic rather than capturing the real physical dynamics that govern manufacturing, robotics, and energy infrastructure. A few others cover these three questions, but always one at a time, never together.   The CAFE benchmark presented in this work closes this gap. Across sensor traces from 46 existing public datasets, a model's frozen representation is judged on how well it encodes the system dynamics needed to answer all three questions.   Existing time-series foundation models do not learn better state representation for
    
[^138]: 自由能启发的抗体-抗原复合物结构分词方法

    Free-Energy-Inspired Tokenization of Antibody-Antigen Complexes

    [https://arxiv.org/abs/2612.23719](https://arxiv.org/abs/2612.23719)

    该论文提出了一种受自由能分解启发的抗体-抗原复合物结构分词方法，通过基于逆折叠分布的序列相容性和结构相容性两个互补的一致性目标，在分词重建过程中有效保留结合位点相关的相容性信号。

    

    离散结构表示为将现代机器学习框架（包括语言建模和大型多模态模型）应用于蛋白质结构，以及将蛋白质结构与序列和功能注释相整合，提供了关键基础。尽管抗体在治疗开发中处于核心地位，但抗体-抗原复合物结构的有效分词仍然是一个具有挑战性的问题。特别是，由于结合位点对局部几何和能量扰动的高度敏感性，准确捕获结合位点非常困难。为应对这一挑战，我们提出了一种结构分词方法，该方法在基于分词的重建过程中保留与结合相关的相容性信号。受抗体-抗原复合物自由能分解的启发，我们引入了两个互补的一致性目标：基于逆折叠分布的序列相容性项和结构相容性项（摘要在此处被截断）。

    arXiv:2612.23719v1 Announce Type: cross  Abstract: Discrete structural representations provide a crucial foundation for applying modern machine learning frameworks, including language modeling and large multimodal models to protein structures and their integration with sequences and functional annotations. Despite the central role of antibodies in therapeutic development, effective tokenization of antibody-antigen complex structures remains a challenging problem. In particular, accurately capturing binding sites is difficult due to their high sensitivity to local geometric and energetic perturbations. To address this challenge, we propose a structure tokenization method that preserves binding-relevant compatibility signals during token-based reconstruction. Motivated by a free-energy decomposition of the antibody-antigen complex, we introduce two complementary consistency objectives: a sequence-compatibility term based on inverse-folding distributions and a structural-compatibility ter
    
[^139]: FormalEcon：一个用于经济理论形式化验证与问题求解的多智能体系统

    FormalEcon: A Multi-Agent System for Formal Verification and Problem Solving in Economic Theory

    [https://arxiv.org/abs/2612.23709](https://arxiv.org/abs/2612.23709)

    FormalEcon 是一个基于 Lean 证明助手的多智能体 AI 系统，通过严格角色分工的专业化智能体协作，实现已发表经济理论的形式化验证以及无标准答案的开放性理论问题求解。

    

    我们提出了 FormalEcon，一个围绕 Lean 证明助手构建的多智能体 AI 系统，用于验证已发表的经济理论，并在没有标准答案的情况下求解开放性理论问题。与针对具有规范定义的固定命题数学而设计的 Lean 证明器不同，经济理论依赖于塑造底层模型的文字惯例，会在不同论文间调整定义，并经常提出开放性问题。在严格的角色分离原则指导下，FormalEcon 将命题撰写、证明以及独立的基于 Lean 的审计分配给专门化的大型语言模型智能体。具体而言，该系统记录每个形式化假设与源文本的对应关系，在复用前检查定义兼容性，将被反驳的命题与经 Lean 验证的反例及已证明的配套命题相配对，并按问题类型对开放性问题进行分派。在研究生微观经济学教材和四项研究（摘要在此处截断）

    arXiv:2612.23709v1 Announce Type: new  Abstract: We propose $\mathtt{FormalEcon}$, a multi-agent AI system built around the Lean proof assistant for verifying published economic theory and solving open-ended theoretical problems without answer keys. Unlike Lean provers designed for fixed-statement mathematics with canonical definitions, economic theory relies on prose conventions that shape the underlying model, adapts definitions across papers, and routinely poses open-ended questions. Guided by a strict separation of roles, $\mathtt{FormalEcon}$ divides statement writing, proving, and independent Lean-backed auditing across specialized large language model agents. Specifically, it records how each formal assumption relates to the source text, checks definition compatibility before reuse, pairs refuted claims with Lean-verified counterexamples and proved companion statements, and routes open-ended questions by question type. Across a graduate microeconomics textbook and four research 
    
[^140]: 着眼长远博弈：面向多轮安全的对抗性自我对弈

    Playing the Long Game: Adversarial Self-Play for Multi-Turn Safety

    [https://arxiv.org/abs/2612.23707](https://arxiv.org/abs/2612.23707)

    PARRY 是首个将在线自我对弈应用于多轮安全对齐的框架，通过多智能体强化学习让源自同一语言模型的攻击者与防御者在多轮博弈中共同训练，从而持续针对当前模型生成多轮攻击并同步增强其安全防御能力。

    

    语言模型在被直接询问时可能会拒绝有害请求，但当攻击者将目标分解到多个对话回合中，并根据模型先前的回复调整每个后续追问时，模型往往仍会作出回应。静态的多轮安全数据集会随着防御方的更新而变得偏离策略（off-policy）。在线自我对弈通过在整个训练过程中针对当前模型持续生成攻击，消除了这种分布偏移，然而现有的安全自我对弈方法仅限于单轮交互，且通常在不同角色之间共享权重，使得攻击者的更新能够直接修改防御者。我们提出了 PARRY，这是首个将在线自我对弈应用于多轮安全对齐的框架，其中由同一语言模型派生的攻击者与防御者通过多智能体强化学习（RL）在多轮博弈中共同训练。在我们的默认变体 PARRY-Shared 中，攻击者是防御者当前权重上的一个低秩适配器，允许……

    arXiv:2612.23707v1 Announce Type: new  Abstract: Language models may refuse a harmful request when asked outright, but will often respond when an adversary decomposes the goal across multiple turns and adapts each follow-up to the model's prior replies. Static multi-turn safety datasets become off-policy as the defender updates. Online self-play eliminates this distribution shift by generating attacks against the current model throughout training, yet existing safety self-play methods are restricted to single-turn interactions and often share weights across roles, allowing attacker updates to directly modify the defender. We introduce PARRY, the first framework to apply online self-play to multi-turn safety alignment, in which an attacker and a defender derived from the same language model are co-trained with multi-agent reinforcement learning (RL) on multi-turn games. In our default variant, PARRY-Shared, the attacker is a low-rank adapter on the defender's current weights, allowing i
    
[^141]: 为草稿模型提供更丰富的目标特征：面向推测解码的稀疏特征融合与槽位混合

    Feeding Draft Models Richer Target Features: Sparse Feature Fusion and Slot Mixing for Speculative Decoding

    [https://arxiv.org/abs/2612.23699](https://arxiv.org/abs/2612.23699)

    提出即插即用架构DFusion，通过稀疏特征融合（SSM）与槽位混合（SlotMix）为推测解码中的草稿模型一次性注入更丰富的目标特征，从而在保持目标模型输出分布的前提下加速大语言模型推理。

    

    块并行推测解码通过在单次前向传播中草拟多个token并并行验证来加速大语言模型推理，同时保持目标模型的输出分布。尽管消除顺序草拟带来了计算优势，但这种单次设计产生了两个结构性挑战：草稿模型必须在一次前向传播中收集丰富的目标上下文而不引入过多的捕获和聚合开销，并且需要在没有迭代反馈的情况下区分所有掩码槽位。为此，我们提出了DFusion，一种即插即用的架构，通过联合设计训练与服务来解决这两个瓶颈。SSM（稀疏性驱动的源混合）丰富了目标特征的条件化并学习稀疏的源混合，这些混合直接在目标前向传播中累积，以降低服务开销。SlotMix则在残差边界引入带符号的逐通道槽位算子，实现对槽位的高效区分。

    arXiv:2612.23699v1 Announce Type: cross  Abstract: Block-parallel speculative decoding accelerates large language model inference by drafting multiple tokens in one forward pass and verifying them in parallel, while preserving the target model's output distribution. Despite the computational benefits of eliminating sequential drafting, the resulting one-pass design creates two structural challenges: the drafter must gather rich target context at once without excessive capture and aggregation overhead, and differentiate all mask slots without iterative feedback. In response, we present DFusion, a plug-and-play architecture that co-designs training and serving to address both bottlenecks. SSM (Sparsity-driven Source Mixing) enriches target-feature conditioning and learns sparse source mixtures, which are accumulated directly in the target forward pass to reduce serving overhead. SlotMix introduces signed per-channel slot operators at residual boundaries, enabling efficient differentiatio
    
[^142]: SECI：脑条件视频理解与重建中社会事件保真度的基准测试

    SECI: Benchmarking Social Event Fidelity in Brain-Conditioned Video Understanding and Reconstruction

    [https://arxiv.org/abs/2612.23690](https://arxiv.org/abs/2612.23690)

    提出了SECI基准，利用机器生成的社会、情感与认知互动事件图来评估脑条件视频重建是否保留了社会事件保真度，并开发NeuroSECI工具对基于EEG、fMRI或其组合的五种解码器进行了系统评测。

    

    仅凭视觉相似性无法判断脑条件视频重建是否保留了“谁在关注谁、与谁交流或与谁互动”这类社会信息。我们提出了SECI（社会、情感与认知互动）基准，将8,100个CineBrain片段的机器生成事件图与32,400条参与者-片段观察数据相关联。这些事件图编码了五个时间区间内的语音、情感和有向互动。对156个代表性片段的独立标注结果显示，同区间一致性的注意力F1分数为0.322，而当演员身份和方向也需匹配时F1分数为0.179。对202个联合标注片段的盲审确认：14个联合标记的注视案例中有13个得到验证，六个共享方向的案例中有三个得到验证。我们开发了NeuroSECI，并使用脑电图（EEG）、功能磁共振成像（fMRI）或两者结合对五个解码器进行基准测试。所有五个联合解码器均超越了训练先验……

    arXiv:2612.23690v1 Announce Type: new  Abstract: Visual similarity alone cannot establish whether brain-conditioned video reconstruction preserves who attends to, communicates with, or interacts with whom. We introduce \seciEmph{Social, Emotional, and Cognitive Interactions (SECI)}, a benchmark linking machine-generated event graphs for 8,100 CineBrain clips to 32,400 participant--clip observations. The graphs encode speech, affect, and directed interactions across five temporal bins. Independent annotations of 156 representative clips yielded attention F1 scores of 0.322 for same-bin agreement and 0.179 when actor identity and direction also had to match. A blinded audit of 202 jointly annotated clips confirmed gaze in 13 of 14 jointly marked cases and shared direction in three of six. We develop NeuroSECI and benchmark five decoders using electroencephalography (EEG), functional magnetic resonance imaging (fMRI), or both. All five joint decoders surpassed the training prior in actor-
    
[^143]: 固定审查预算下用于信用卡欺诈筛查的无监督LSTM自编码器

    Unsupervised LSTM-Autoencoder for Credit Card Fraud Screening under a Fixed Review Budget

    [https://arxiv.org/abs/2612.23676](https://arxiv.org/abs/2612.23676)

    仅用正常交易训练的无监督LSTM自编码器，在只需人工审查约1%交易的预算下即可捕获近八成欺诈，被标记交易的风险约为随机抽检的80倍。

    

    发卡机构只能人工审查很小比例的交易，而欺诈交易稀少且确认滞后。我们探究无监督检测器在这样的审查预算内能够捕获多少欺诈。LSTM自编码器仅在正常交易上训练，并标记那些重构效果较差的交易；输入特征借助训练标签预先筛选，但在评分阶段无需任何标签。在一个公开的信用卡数据集上，将最近一段时期留作测试、报警阈值在更早的验证数据上固定后，审查约1%的交易即可捕获近五分之四的欺诈，且被标记交易为欺诈的可能性约为随机抽取交易的80倍。更紧的预算会进一步集中欺诈：在约千分之一的审查比例下，约三分之二的欺诈被捕获，且超过一半的警报为真实欺诈。孤立森林、单类支持向量机和稠密自编码器（原文摘要在此处截断）

    arXiv:2612.23676v1 Announce Type: cross  Abstract: Card issuers can review only a small fraction of transactions manually, while fraud is rare and confirmed late. We ask how much fraud an unsupervised detector can place within such a review budget. An LSTM autoencoder is trained on normal transactions only and flags those it reconstructs poorly; input features are pre-selected with training labels, but no labels are needed at scoring time. On a public card dataset, with the most recent period held out for testing and the alarm threshold fixed on earlier validation data, reviewing about 1\% of transactions catches nearly four in five frauds, and a flagged transaction is roughly 80 times more likely to be fraudulent than one picked at random. Tighter budgets concentrate fraud further: at about one transaction in a thousand, roughly two-thirds of frauds are caught and more than half of the alerts are genuine. Isolation Forest, a One-Class Support Vector Machine and a dense autoencoder cat
    
[^144]: 计算力矩通过隐式无力传感器执行器模型控制任意运动链

    Computed Torque Controls Any Chain Through Implicit Force-Sensorless Actuation Models

    [https://arxiv.org/abs/2612.23672](https://arxiv.org/abs/2612.23672)

    提出一种无需力/力矩传感器的自监督学习框架，通过学习隐式执行器模型将计算力矩直接映射为原始硬件指令，使计算力矩控制能够应用于从位置控制到电流控制的多种低成本机器人。

    

    计算力矩控制通过考虑多体动力学来提升跟踪性能，然而大多数机器人仍依赖位置控制，因为真实传动系统（包括齿轮减速）会引入齿隙、振动和摩擦，破坏了电流到力矩的线性关系。此外，关节力矩传感器会增加成本、降低关节刚度，且对复杂机构并不可行，而许多执行器仅暴露电流或PWM输入接口。我们提出了一种自监督学习框架，在无力/力矩传感器的情况下，将计算力矩与硬件指令桥接起来。该框架从闭环运动日志中，通过显式动力学模型（甚至是简化的运动链）推断有效关节力矩，并训练一个隐式执行器模型，将这些力矩和状态上下文映射为原始执行器指令。我们在电流控制的串联机械臂（OMY-F3M）、低成本位置控制机械臂（SO-101）以及低成本耦合线性……（摘要在此处截断）上对该框架进行了验证。

    arXiv:2612.23672v1 Announce Type: cross  Abstract: Computed torque control improves tracking by accounting for multibody dynamics, yet most robots rely on position control because real transmissions, including gear reductions, introduce backlash, vibration, and friction that break the linear current-to-torque relation. Moreover, joint torque sensors add cost, reduce joint stiffness, and are infeasible for complex mechanisms, and many actuators expose only current or PWM inputs. We present a self-supervised learning framework that bridges computed torques and hardware commands without force/torque sensors. From closed-loop motion logs, we infer effective joint torques via an explicit dynamics model -- even a simplified kinematic chain -- and train an implicit actuation model that maps these torques and state context to raw actuator commands. We validate the framework across a current-controlled serial arm (OMY-F3M), a low-cost position-controlled arm (SO-101), and a low-cost coupled lin
    
[^145]: StrWAEs：通往不变表示之路

    StrWAEs to Invariant Representations

    [https://arxiv.org/abs/2612.23671](https://arxiv.org/abs/2612.23671)

    本文提出StrWAEs，证明Wasserstein自编码器能够以有原则的方式自然融入条件独立性等结构约束，从而学习对干扰信息不变的潜在表示。

    

    自编码器已成为高维生成建模与表示学习中不可或缺的工具。为了捕捉潜在变量对干扰信息的不变性，以往的做法主要在变分自编码器（VAE）的框架下，通过在损失函数中添加临时性的惩罚项来施加条件独立性等结构约束，且往往基于启发式方法。本文证明，Wasserstein自编码器（WAEs）在接纳此类结构约束方面具有高度灵活性。为此目的而提出的知名VAE扩展均可在WAE框架内得到优雅的处理。特别地，给定生成模型（解码器）的条件独立结构，相应的编码器结构与惩罚项可以从定义WAE的函数约束中推导得出。WAEs的这类结构性用法被称为StrWAEs（“stairways”），为自编码器的惩罚机制开辟了一条有原则的途径。

    arXiv:2612.23671v1 Announce Type: cross  Abstract: Autoencoders have become an indispensable tool for generative modeling and representation learning in high dimensions. Imposing structural constraints such as conditional independence in order to capture invariance of latent variables to nuisance information has been attempted through adding ad hoc penalties to the loss function mostly in the variational autoencoder (VAE) context, often based on heuristics. This paper demonstrates that Wasserstein autoencoders (WAEs) are highly flexible in embracing such structural constraints. Well-known extensions of VAEs for this purpose are gracefully handled within the framework of WAEs. In particular, given a conditional independence structure of the generative model (decoder), corresponding encoder structure and penalties are derived from the functional constraints that define the WAE. These structural uses of WAEs, termed StrWAEs ("stairways"), open up a principled way of penalizing autoencoder
    
[^146]: LeakAudit：针对机器学习EDA基准的阶段泄漏、重复泄漏与工具噪声底审计

    LeakAudit: Auditing ML-for-EDA Benchmarks for Stage Leakage, Duplicate Leakage, and Tool-Noise Floors

    [https://arxiv.org/abs/2612.23670](https://arxiv.org/abs/2612.23670)

    LeakAudit提出了首个面向机器学习EDA基准的系统化审计框架，通过流程阶段本体、无暴露重复聚类和噪声底调整显著性检验来机械化检测三类评估伪影，并揭示CircuitNet-N14数据集在随机五折划分下87.5%的样本存在测试输入的完全重复泄漏。

    

    对于学习型物理设计预测器所报告的性能提升，可能来自评估方式本身而非模型，但据我们所知，面向电子设计自动化的机器学习研究目前尚无检测此类问题的工具。由于EDA数据生成器是一个分阶段的、可重复运行的流程，因此三类此类伪影可以通过机械化方式进行检查：阶段泄漏，即某个特征晚于所声称的预测阶段出现；重复泄漏，即完全相同的输入同时出现在数据划分的两侧；以及噪声底违反，即所声称的性能优势小于工具对可忽略输入扰动所产生的响应。LeakAudit通过流程阶段本体、能够生成无暴露划分的重复聚类，以及经噪声底调整的显著性检验来检查这三类问题。一个包含3,818个样本的CircuitNet-N14子集仅含1,484个不同的输入，因此在随机五折划分下，87.5%的样本会在训练集中出现与其测试输入完全相同的副本。最近邻……

    arXiv:2612.23670v1 Announce Type: cross  Abstract: A gain reported for a learned physical-design predictor can come from the evaluation instead of the model, yet machine learning for electronic design automation has, to our knowledge, no instrument that checks for this. Because the EDA data generator is a staged, re-runnable flow, three such artifacts can be checked mechanically: stage leakage, where a feature postdates the claimed prediction stage; duplicate leakage, where identical inputs fall on both sides of a split; and noise-floor violations, where the claimed margin is smaller than the tool's response to negligible input perturbations. LeakAudit checks them with a flow-stage ontology, duplicate clustering that yields an exposure-free split, and a noise-floor-adjusted significance test. A 3,818-sample CircuitNet-N14 subset contains only 1,484 distinct inputs, so a random five-fold split puts an exact duplicate of the test input in training for 87.5% of samples. A nearest-neighbor
    
[^147]: ConformalEDA：物理设计流程中具有覆盖保证的机器学习预测器与风险受控的决策

    ConformalEDA: Coverage-Guaranteed ML Predictors and Risk-Controlled Decisions in the Physical Design Flow

    [https://arxiv.org/abs/2612.23665](https://arxiv.org/abs/2612.23665)

    该论文提出ConformalEDA，针对物理设计数据违反可交换性假设的三大问题——样本完全重复聚类、设计系列稀少、标签实为分布——给出了具有覆盖保证的机器学习预测器和风险受控决策方法，使共形预测能可靠地应用于物理设计流程。

    

    学习型物理设计预测器通常以准确率来评估，但流程实际是通过需要预算错误率的决策来使用它们的。共形预测与风险控制能够在有限样本中为这类错误率提供上界，但前提是可交换单元的存在，而在物理设计数据中，可交换单元既不是样本也不是工具运行。样本会形成完全重复的聚类：在CircuitNet-N14上，对一个高容量回归器进行样本级校准，对新布局的覆盖率仅为0.505而非0.90，已接近数据泄漏下界（0.480）。设计系列数量稀少：针对K个训练中未见过的可交换设计系列，系列最大值规则对认证一个新系列最多只能提供K/(K+1)的置信度；在留出设计上，只有设计内重新校准才能恢复已训练预测器的区间覆盖率。标签本身是一个分布：在十四个OpenROAD设计的±0.5%时钟周期扰动下，最差负裕量的标准差是时钟周期标准差的1.1至9.2倍。我们定义（τ……

    arXiv:2612.23665v1 Announce Type: cross  Abstract: Learned physical-design predictors are scored by accuracy, but flows act on them through decisions with error rates to budget. Conformal prediction and risk control bound such rates in finite samples, but only over exchangeable units, which in physical-design data are neither samples nor tool runs. Samples form exact-duplicate clusters: on CircuitNet-N14, sample-level calibration of a high-capacity regressor covers new placements at 0.505 instead of 0.90, near the leakage lower bound (0.480). Design families are few: a family-max rule over K exchangeable families unseen in training certifies a new family with confidence at most K/(K+1), and on held-out designs only in-design recalibration restored the interval coverage of trained predictors. A label is a distribution: under +/-0.5% clock-period perturbations of fourteen OpenROAD designs, the standard deviation of worst negative slack is 1.1-9.2 times that of the period. We define (tau,
    
[^148]: InDIM：面向印度语言的紧凑编码器

    InDIM: Compact Encoders for Indian Languages

    [https://arxiv.org/abs/2612.23664](https://arxiv.org/abs/2612.23664)

    该论文提出面向 12 种印度语言和英语的 32M 参数紧凑编码器 InDIM-small，通过专为原生、罗马化和代码混合文本设计的分词器与因式分解嵌入来降低大词表成本，并发现且零成本解决了继续训练中增长并破坏 fp16/int8 推理的激活异常值问题。

    

    印度语言文本以原生文字、拉丁字母罗马化拼写以及与英语混合的形式出现，然而大多数印度语言编码器主要在原生文字文本上进行训练，并将大部分参数消耗在大词表上。我们提出了 InDIM-small，一个面向 12 种印度语言和英语的 3200 万参数编码器。它将一个专为原生、罗马化和代码混合文本构建的 128K 片段 Unigram 分词器，与一个因式分解的 128 维嵌入相结合，从而让大词表的开销保持在较低水平。我们从 mmBERT-small 初始化并在印度语言文本上继续训练。在此过程中，我们发现一个从初始模型继承的激活异常值会在继续训练期间不断增长，直到溢出 fp16 并损害 int8 推理；通过在学习率衰减阶段使用权重衰减、残差上限以及对 MLP 输入的惩罚项，可以在不损失损失函数性能的情况下消除该问题。在统一协议下对 15 个基准进行微调后，InDIM-small 从不明显逊于其 14……（原文摘要在此处截断）

    arXiv:2612.23664v1 Announce Type: new  Abstract: Indian-language text arrives in native scripts, in Latin-script romanization and mixed with English, yet most Indic encoders are trained mainly on native-script text and spend most of their parameters on large vocabularies. We present InDIM-small, a 32M-parameter encoder for 12 Indian languages and English. It pairs a 128K-piece Unigram tokenizer, built for native, romanized and code-mixed text, with a factorized 128-dimensional embedding that keeps the large vocabulary cheap. We initialise it from mmBERT-small and continue training on Indian-language text. Along the way we find that an activation outlier inherited from the initial model grows during continued training until it overflows fp16 and damages int8 inference; weight decay, a residual cap and a penalty on MLP inputs during the learning-rate decay remove the problem at no cost in loss. Fine-tuned on 15 benchmarks under one protocol, InDIM-small is never clearly worse than its 14
    
[^149]: STAR-EEG：面向脑电重构的稀疏到稠密拓扑感知残差学习

    STAR-EEG: Sparse-to-Dense Topology-Aware Residual Learning for EEG Reconstruction

    [https://arxiv.org/abs/2612.23663](https://arxiv.org/abs/2612.23663)

    该论文提出STAR-EEG拓扑引导先验-残差框架，通过显式粗估计与图-时序残差精化，在精确保留已观测通道的前提下，仅用8个稀疏电极重构62通道稠密脑电信号，实现0.25的平均归一化均方误差。

    

    稀疏脑电（EEG）电极排布降低了多媒体内容情感响应分析中的采集负担，但使得稠密头皮信号重构成为一个欠定问题。我们提出了面向脑电的稀疏到稠密拓扑感知残差学习方法（STAR-EEG），这是一种拓扑引导的先验-残差框架，将显式的粗略估计与图-时序残差精化相结合，同时精确保留已观测通道。在中等稀疏度下，粗略估计利用电极几何信息；在更高缺失率下，则利用训练得到的通道统计信息，从而使非线性网络能够专注于跨多个空间范围与时间尺度的残差结构。在SEED-IV数据集上的评估包括五种子固定划分基准和五个被试不相交折，共涵盖15名参与者。在仅从八个观测电极重构62个通道时，STAR-EEG实现了平均全导联归一化均方误差为0.25。

    arXiv:2612.23663v1 Announce Type: new  Abstract: Sparse electroencephalography (EEG) montages reduce acquisition burden in affective analysis of responses to multimedia content, but make dense scalp-signal reconstruction underdetermined. We present Sparse-to-Dense Topology-Aware Residual Learning for EEG (STAR-EEG), a topology-guided prior-residual framework that combines an explicit coarse estimate with graph-temporal residual refinement while preserving observed channels exactly. The coarse estimate exploits electrode geometry at moderate sparsity and training-derived channel statistics at higher missing rates, allowing the nonlinear network to focus on residual structure across multiple spatial ranges and temporal scales. Evaluation on SEED-IV includes a five-seed fixed-partition benchmark and five subject-disjoint folds covering 15 participants. When reconstructing 62 channels from eight observed electrodes, STAR-EEG achieves a mean full-montage normalized mean-square error of 0.25
    
[^150]: CrossDICE：基于平稳分布校正估计的跨域离线强化学习

    CrossDICE: Cross-Domain Offline Reinforcement Learning via Stationary Distribution Correction Estimation

    [https://arxiv.org/abs/2612.23656](https://arxiv.org/abs/2612.23656)

    提出CrossDICE方法，将跨域离线强化学习表述为贝尔曼流约束下状态-动作访问分布的优化并推导其等价对偶形式，直接从目标域离线RL目标中推导出奖励和数据校正，从而避免混合源域与目标域数据所带来的有偏贝尔曼更新和负迁移问题。

    

    跨域离线强化学习（RL）通过利用来自具有不同转移动态的源域的离线数据，来改进数据受限目标域中的策略学习。然而，直接混合来自两个域的数据可能引入有偏的贝尔曼更新并导致负迁移。现有方法通常通过奖励修改和源数据过滤来解决这一问题，但这些校正机制往往与底层的离线RL目标分开设计。相比之下，我们提出了CrossDICE，这是一种有原则的公式化方法，直接从目标域离线RL目标中推导出奖励和数据校正。我们首先将CrossDICE表述为在贝尔曼流约束下对状态-动作访问分布的优化，然后推导出等价的对偶形式。这种重新表述具有多项优势：它允许在源数据集和目标数据集上进行样本内价值学习。

    arXiv:2612.23656v1 Announce Type: cross  Abstract: Cross-domain offline reinforcement learning (RL) improves policy learning in a data-limited target domain by leveraging offline data from a source domain with different transition dynamics. However, directly combining data from the two domains can introduce biased Bellman updates and lead to negative transfer. Existing methods typically address this through reward modification, and source-data filtering, but these correction mechanisms are often designed separately from the underlying offline RL objective. In contrast, we propose CrossDICE, a principled formulation that derives reward, data corrections directly from the target-domain offline RL objective. We first formulate CrossDICE as an optimization over stateaction visitation distributions under Bellman flow constraints, then derive an equivalent dual formulation. This reformulation has several benefits (a) it allows in-sample value-learning objective over source and target dataset
    
[^151]: DP-Prefix：LLM 服务系统上的差分隐私前缀缓存共享

    DP-Prefix: Differentially Private Prefix Cache Sharing on LLM Serving Systems

    [https://arxiv.org/abs/2612.23651](https://arxiv.org/abs/2612.23651)

    DP-Prefix 提出了一种基于稀疏直方图机制的差分隐私准入机制，使 LLM 服务系统能够在跨用户共享前缀缓存以减少冗余计算的同时，提供正式的查询级或用户级差分隐私保证，并通过多项缓存管理优化提升系统效用。

    

    前缀缓存使大语言模型（LLM）服务系统能够重用为先前查询计算得到的键值（KV）状态，从而减少冗余的预填充（prefill）计算。然而，当前缀缓存跨用户共享时，缓存命中所引起的时间差异可能会将某个用户的查询信息泄露给其他用户。现有的防御方案要么将用户相互隔离（从而放弃了跨用户复用的收益），要么依赖于缺乏正式隐私保证的启发式方法。我们提出了 DP-Prefix，这是一种面向共享前缀缓存的差分隐私准入机制。DP-Prefix 基于稀疏直方图机制构建，能够限制任何单个查询或用户通过共享缓存状态泄露的信息量，从而提供正式的查询级或用户级差分隐私保证。为了在准入机制所暴露的含噪且有限的信号下提升系统效用，DP-Prefix 对前缀缓存管理引入了若干优化。与隔离查询相比……

    arXiv:2612.23651v1 Announce Type: cross  Abstract: Prefix caching allows large language model (LLM) serving systems to reuse key-value (KV) states computed for previous queries, reducing redundant prefill computation. When the prefix cache is shared across users, however, timing differences caused by cache hits can leak information about one user's query to another. Existing defenses either isolate users, forfeiting cross-user reuse, or rely on heuristics without formal privacy guarantees. We present DP-Prefix, a differentially private admission mechanism for shared prefix caches. DP-Prefix builds on sparse histogram mechanisms to bound the information of any individual query or user being leaked through the shared cache state, providing formal query- or user-level differential privacy guarantees. To improve utility under the noisy and limited signals exposed by the admission mechanism, DP-Prefix introduces several optimizations to prefix-cache management. Compared with isolating queri
    
[^152]: DraftForge：从带尺寸标注的工程图纸到CadQuery

    DraftForge: Dimensioned Engineering Drawings to CadQuery

    [https://arxiv.org/abs/2612.23643](https://arxiv.org/abs/2612.23643)

    DraftForge是一个包含24,457张多视图工程图纸的合成数据集，涵盖20个机械零件族的18,476个零件，每张完整图纸（含投影视图、尺寸和标注）都配有可执行的CadQuery脚本，为从2D工程图纸重建CAD模型的AI训练提供了稀缺的配对数据。

    

    机械零件目前仍然经常通过2D工程图纸来定义，而将图纸还原为CAD模型是一项缓慢且需要专业技能的工作。学习这项任务需要图纸与其定义的模型配对，而这样的配对数据非常稀缺。我们提出了DraftForge，一个包含24,457张多视图工程图纸的合成数据集（22,171张干净图纸、2,186张重新排版的图纸以及100张额外的“extra”图纸），涵盖20个机械零件族（板件、阶梯盘、轴、紧固件、销、U形夹、键、轴承座、杠杆、连杆机构、连杆、主连杆和旋钮）中的18,476个零件，每个零件都配有一个可执行的CadQuery脚本。这些图纸是完整的图纸页：包括第一角或第三角投影的正交视图、剖视图、按需提供的局部放大图和断裂视图、尺寸标注、孔、螺纹和花键标注，通常还包括边框和标题栏。其核心设计选择是每个脚本都是*根据其图纸编写的*：脚本中的每个数值……

    arXiv:2612.23643v1 Announce Type: new  Abstract: Mechanical parts are still often specified by 2D engineering drawings, and turning a drawing back into a CAD model is slow, skilled work. Learning this task needs drawings paired with the models they define, and such pairs are scarce. We present DraftForge, a synthetic dataset of 24,457 multi-view engineering drawings (22,171 clean, 2,186 restyled, and 100 bonus `extra` drawings) covering 18,476 parts across 20 mechanical part families (plates, stepped discs, shafts, fasteners, pins, clevises, keys, bearing housings, levers, linkages, connecting rods, master rods, and knobs), each paired with an executable CadQuery script. The drawings are complete sheets: orthographic views in first or third angle projection, sections, details and broken views where needed, dimensions, hole, thread and spline callouts, and usually a border and title block. The main design choice is that each script is written *from its drawing*: every value in the scrip
    
[^153]: DuET-MD：面向冻结分子动力学代理模型的无训练稀有事件引导方法

    DuET-MD: Training-Free Rare-Event Steering for Frozen Molecular Dynamics Surrogates

    [https://arxiv.org/abs/2612.23629](https://arxiv.org/abs/2612.23629)

    提出DuET-MD——一种无需训练的推理时引导框架，通过在解码器步骤与物理时间两个轴上耦合双层粒子过程（结合引导与中间重采样），使冻结的分子动力学代理模型能够高效采样跨越高自由能势垒的稀有构象跃迁。

    

    蛋白质动力学是理解生物功能的核心，而原子级分子动力学模拟代价高昂，难以观测跨越高自由能势垒的稀有跃迁。近期的MD代理模型通过学习皮秒到纳秒的有限滞后跃迁来加速轨迹生成，但仅靠更快的传播并不能解决稀有事件采样问题：其默认的滚动推演仍被常见跃迁所主导，使得稀有构象跃迁难以被观测到。我们提出DuET-MD，一个无需训练的推理时框架，用于对冻结的迭代式MD代理模型进行引导。DuET-MD在两个不同的推理轴上耦合两个粒子过程：下一帧生成的内部解码器步骤，以及轨迹演化的物理时间步骤。在每次下一帧生成过程中，内层粒子利用引导与中间重采样，在帧完成之前发现有前景的跃迁路径；在物理时间维度上，外层粒子群体……

    arXiv:2612.23629v1 Announce Type: new  Abstract: Protein dynamics is central to understanding biological function, while atomistic molecular dynamics simulation is too costly to observe rare transitions across high free-energy barriers. Recent MD surrogates accelerate trajectory generation by learning ps-to-ns finite-lag transitions, but faster propagation alone does not solve rare-event sampling: their default rollouts remain dominated by common transitions, making rare conformational transitions difficult to observe. We introduce DuET-MD, a training-free inference-time framework for steering frozen iterative MD surrogates. DuET-MD couples two particle processes along distinct inference axes: the internal decoder steps of next-frame generation and the physical-time steps of trajectory evolution. Within each next-frame generation, inner particles use guidance and intermediate resampling to discover promising transitions before frame completion. Across physical time, an outer particle p
    
[^154]: 强化学习中用于奖励破解监控的探针设计细微差异的实证研究

    An Empirical Study of the Nuances in Probe Design for Reward Hacking Monitoring in RL

    [https://arxiv.org/abs/2612.23605](https://arxiv.org/abs/2612.23605)

    该论文通过144次系统性实验扫描，实证揭示了探针类型、放置位置与训练数据来源等设计选择对线性及结构探针在监控强化学习微调中奖励破解行为的有效性至关重要，其中探针训练数据的来源是决定性因素。

    

    研究表明，在某些条件下，基于短视奖励策略对大语言模型进行强化学习微调，可能会激励模型进行“奖励破解”行为。可以训练一个检测探针来识别不诚实的内部激活漂移，进而利用它来约束训练过程。然而，探针是基于其从训练样本中学到的内容来施加惩罚的，因此训练数据的来源对惩罚执行至关重要。我们在 MBPP-Honeypot 环境中开展了一系列全面的基于 GRPO 的强化学习微调实验，从模型家族、探针类型、放置位置、训练数据集和放置深度等维度交叉探索了线性探针与结构探针的有效性。探针先在特定数据集上训练，然后在微调过程中作为静态的破解检测惩罚项应用于奖励策略。在 144 次运行的系统性扫描中，48 次使用基于目标策略未受探针监控的任务 rollout 拟合探针的运行达到了 200 步……

    arXiv:2612.23605v1 Announce Type: new  Abstract: Studies have shown that under certain conditions, reinforcement learning based fine-tuning of LLMs with a myopic reward policy can incentivize an LLM to reward hack. A detection probe can be trained to recognize dishonest internal activation drifts, which can then be used to harness the training process. However, a probe applies a penalty based on what it learned from its training examples, making the training source consequential in enforcement. We explore the efficacy of linear and structural probes in a comprehensive suite of GRPO-based RL fine-tuning experiments in the MBPP-Honeypot environment, crossing model family, probe type, placement site, training dataset, and placement depth. Probes were trained on specific datasets and then applied to the reward policy as static hack-detector penalties during fine-tuning. In a 144-run sweep, the 48 runs with probes fitted to the target policy's unprobed task rollouts reached 200 steps with f
    
[^155]: 分布随机对象的非参数图模型

    Nonparametric Graphical Models for Distributional Random Objects

    [https://arxiv.org/abs/2612.23604](https://arxiv.org/abs/2612.23604)

    本文提出分布加性半图模型，将图模型中的节点建模为函数空间上的随机概率分布而非仅仅均值轨迹，借助两层核构造与均值加性精度算子（MAPO）实现了分布层面条件依赖的非参数图建模，尤其适用于静息态fMRI脑网络分析。

    

    我们提出了分布加性半图模型，这是一个针对函数空间上随机分布进行图建模的非参数框架，其研究动机来自静息态功能磁共振成像。在该应用场景中，现有的函数图模型通常仅用每个感兴趣区域的平均信号轨迹来概括该节点，从而丢弃了区域内部的变异性以及均值之外的分布特征。我们的方法则将每个节点视为函数空间上的随机概率测度，并采用两层核构造：第一层通过核均值嵌入在再生核希尔伯特空间中表示每个分布；第二层则利用嵌入分布的非线性特征来建模加性条件依赖关系。我们引入了均值加性精度算子（MAPO），并在适当条件下建立了其……（原文摘要在此处截断）

    arXiv:2612.23604v1 Announce Type: cross  Abstract: We propose the distributional additive semigraphoid model (DASG), a nonparametric framework for graphical modeling of random distributions on function spaces, motivated by resting-state functional magnetic resonance imaging (rsfMRI). In this setting, existing functional graphical models often summarize each region of interest by its mean signal trajectory, thereby discarding within-region variability and distributional features beyond the mean. Our approach instead treats each node as a random probability measure on a function space and employs a two-layer kernel construction. The first layer represents each distribution through its kernel mean embedding in a reproducing kernel Hilbert space, while the second layer enables the modeling of additive conditional dependence through nonlinear features of the embedded distributions. We introduce the mean additive precision operator (MAPO) and establish that, under suitable conditions, its va
    
[^156]: 残差几何作为快速语言模型压缩中隐藏失效模式的诊断工具

    Residual Geometry as a Diagnostic for Hidden Failure Modes in Fast Language Model Compression

    [https://arxiv.org/abs/2612.23595](https://arxiv.org/abs/2612.23595)

    论文提出将transformer层更新分解为可预测漂移与残差的方法，证明残差几何结构是诊断4比特量化压缩中隐藏失效模式的有效工具，且残差图的低频模式可用于恢复量化损失。

    

    低位量化通常通过压缩后的模型是否仍然可用来进行评估，例如困惑度、输出KL散度、下游任务准确率或层重建误差。这些指标是有用的，但它们可能掩盖内部计算中哪一部分被保留了下来。我们通过将每个transformer层的更新分解为教师固定的可预测漂移和去漂移后的残差，来研究4比特语言模型压缩。在采用NF4量化的Llama-3.1-8B上，将量化残差向对应的全精度教师残差方向移动可以降低教师到模型的输出KL散度，而移除、打乱或随机化残差则会显著恶化该指标。同样的干预还改善了PIQA和ARC-Easy上忠实于教师的选择题答案分布。最后，教师残差图的低频模式可以恢复部分oracle校正增益，这表明残差更新结构是未来压缩方法的一个有用目标。

    arXiv:2612.23595v1 Announce Type: new  Abstract: Low-bit quantization is usually judged by whether the compressed model still works: perplexity, output KL, downstream accuracy, or layer reconstruction error. These metrics are useful, but they can hide which part of the internal computation was preserved. We study 4-bit language-model compression by decomposing each transformer layer update into a teacher-fixed predictable drift and a drift-subtracted residual. On Llama-3.1-8B with NF4 quantization, moving the quantized residual toward the corresponding full-precision teacher residual reduces teacher-to-model output KL, while removing, shuffling, or randomizing the residual sharply worsens it. The same intervention improves teacher-faithful multiple-choice distributions on PIQA and ARC-Easy. Finally, low-frequency modes of a teacher-residual graph recover part of the oracle correction gain, suggesting that residual-update structure is a useful target for future compression methods.
    
[^157]: 门控MLP是一种秩-1专家的混合专家模型

    A Gated MLP Is a Mixture of Rank-1 Experts

    [https://arxiv.org/abs/2612.23584](https://arxiv.org/abs/2612.23584)

    论文证明了门控MLP在功能上等价于由秩-1专家构成的MoE层（反之亦然），因此两者的区别本质上是专家表达能力与门控稀疏程度之间的设计权衡问题。

    

    我们证明了门控MLP和专家混合层——现代AI模型的两个标准组件——之间的联系比人们通常认为的更为紧密。事实上，门控MLP是MoE层的一种特殊情况。准确地说，隐藏宽度为 $m$ 的门控MLP在功能上等价于一个拥有 $m$ 个秩-1专家的MoE，其路由器使用与门控MLP相同的门控函数。这种等价性对任何激活函数以及top-$k$路由均成立。反过来，一个由门控MLP作为专家的MoE也可以通过一个单一的宽门控MLP和一个路由器来计算。因此，在实践中，门控MLP与MoE层之间的差异本质上是一个设计问题：即如何设定每个专家的表达能力，以及门控函数应具有多大的稀疏性。

    arXiv:2612.23584v1 Announce Type: cross  Abstract: We show that gated MLPs and mixture-of-experts (MoE) layers, two standard components of modern AI models, are more closely related than commonly recognized. In fact, a gated MLP is a special case of an MoE layer. To be precise, a gated MLP of hidden width $m$ is functionally equivalent to an MoE with $m$ rank-$1$ experts whose router uses the same gating function as the gated MLP. This equivalence holds for any activation function and with top-$k$ routing. Conversely, an MoE whose experts are gated MLPs can be computed with a single wide gated MLP and a router. In practice, the difference between gated MLPs and MoE layers is therefore a matter of design: how expressive to make each expert and how sparse to make the gating function.
    
[^158]: UniMS：分子与质谱的统一双向建模

    UniMS: Unified Bidirectional Modeling of Molecules and Mass Spectra

    [https://arxiv.org/abs/2612.23572](https://arxiv.org/abs/2612.23572)

    UniMS通过共享峰集合与分子图Transformer结合任务特定低秩适配器，在单一模型中同时实现了质谱的正向模拟与逆向分子识别，且推理时无需任何外部预测器。

    

    从串联质谱中识别未知小分子与从分子结构预测质谱是两个互补的任务，但对表征的要求却相互冲突：识别任务需要针对实验条件变化的鲁棒性，而模拟任务则必须捕捉碰撞能量和电离化学如何改变分子碎裂过程。现有方法通常训练各自独立的专业化模型——往往需要串联外部分子式预测器、指纹编码器、正向模拟器和生成器——这限制了正向与逆向建模之间的信息传递。我们提出UniMS，一个统一的双向模型，通过共享的峰集合与分子图Transformer，并配以任务特定的低秩适配器（low-rank adapters）来解决这一矛盾。在单一检查点内、且推理时无需任何外部学习预测器的情况下，UniMS即可执行质量检索、分子式检索、精确质量正向模拟以及无数据库的从头（de novo）解析

    arXiv:2612.23572v1 Announce Type: new  Abstract: Identifying unknown small molecules from tandem mass spectra and predicting spectra from molecular structures are complementary tasks with conflicting representation requirements: identification benefits from robustness to changing experimental conditions, whereas simulation must capture how collision energy and ionization chemistry alter fragmentation. Existing approaches typically train separate specialist models--often chaining external formula predictors, fingerprint encoders, forward simulators, and generators--limiting information transfer between forward and inverse modeling. We introduce UniMS, a unified bidirectional model that addresses this tension via shared peak-set and molecular-graph Transformers paired with task-specific low-rank adapters. Within one checkpoint and with zero external learned predictors at inference, UniMS performs mass retrieval, formula retrieval, exact-mass forward simulation, and database-free de novo 
    
[^159]: NLS：基于学习引导的非对称路由原生局部搜索

    NLS: Native Local Search for Asymmetric Routing via Learned Guidance

    [https://arxiv.org/abs/2612.23542](https://arxiv.org/abs/2612.23542)

    本文提出 NLS，一个直接在 n 节点有向表示上运行的非对称路由原生局部搜索求解器，并配套设计了行列交叉熵等定制学习框架来引导搜索，填补了学习引导局部搜索长期局限于对称问题的空白。

    

    许多现实世界的路由场景本质上是非对称的，因为行程成本取决于行进方向。然而，高质量的局部搜索求解器，最著名的是 Lin-Kernighan-Helsgaun（LKH）系列，通常通过 Jonker-Volgenant 变换来处理非对称性，该变换会将一个 n 节点的非对称实例扩展为 2n 节点的对称实例。由于缺乏原生的非对称搜索框架，大多数学习引导的局部搜索研究因此局限于对称欧几里得路由问题。我们在求解器层面填补了这一空白，开发了一种面向受约束非对称路由的原生局部搜索方法，直接在原始的 n 节点有向表示上进行操作。除求解器本身之外，我们还引入了一个针对局部搜索所消耗信息而定制的学习框架。首先，行列交叉熵训练模型将专家路线中的边在入边与出边候选中排到前列，使学习目标与局部搜索的信息需求保持一致。

    arXiv:2612.23542v1 Announce Type: new  Abstract: Many real-world routing settings are inherently asymmetric because travel cost depends on direction. However, high-quality local search solvers, most notably the Lin-Kernighan-Helsgaun (LKH) family, typically handle asymmetry through the Jonker-Volgenant transformation, which expands an $n$-node asymmetric instance into a $2n$-node symmetric one. The absence of a native asymmetric search framework has consequently limited most learning-guided local search research to symmetric Euclidean routing problems. We close this gap on the solver side by developing a native local search for constrained asymmetric routing that operates directly on the original $n$-node directed representation. Beyond the solver itself, we introduce a learning framework tailored to the information consumed by local search. First, row-column cross-entropy trains the model to rank expert tour edges highly among incoming and outgoing candidates, aligning the learning ob
    
[^160]: 人即传感器：基于潜在群体状态建模仅从队友推断个体状态

    Human-as-a-Sensor: Inferring Individual States from Teammates Alone via Latent Group State Modeling

    [https://arxiv.org/abs/2612.23516](https://arxiv.org/abs/2612.23516)

    本文提出“人即传感器”这一新任务形式及潜在群体状态模型（LGSM），仅凭队友的多模态行为即可推断目标个体的参与度与涌现领导力等状态，无需对目标本人进行直接观察。

    

    在缺乏直接观察的情况下，能否推断出个体的内部状态？在多模态交互场景中，由于隐私约束、遮挡或传感器故障导致以自我为中心的感知变得不可靠或不可用，这一问题日益关键。本文为多模态交互分析提出了一种全新的任务形式，称为“人即传感器”，即仅通过队友的多模态行为来推断目标个体的状态。我们在群体协作的背景下研究这一问题，重点聚焦于个体参与度与涌现领导力的估计。为应对该场景中的固有挑战，我们提出了潜在群体状态模型（LGSM），这是一个结构化框架：首先将队友的多模态信号编码为能够捕获群体交互动态的共享潜在表示，随后执行目标条件化的状态推断。我们评估（摘要原文在此处截断）

    arXiv:2612.23516v1 Announce Type: new  Abstract: Can an individual's internal state be inferred in the absence of direct observation? This question is increasingly critical in multimodal interaction settings where privacy constraints, occlusion, or sensor failure render self-centric sensing unreliable or unavailable. In this paper, we introduce a novel task formulation for multimodal interaction analysis, termed human-as-a-sensor, in which the state of a target individual is inferred exclusively from the multimodal behavior of their teammates. We investigate this problem in the context of group collaboration, focusing on the estimation of individual engagement and emergent leadership. To address the inherent challenges of this setting, we propose a Latent Group State Model (LGSM), a structured framework that first encodes teammates' multimodal signals into a shared latent representation capturing group interaction dynamics, and subsequently performs target-conditioned inference. We eva
    
[^161]: 解冻快速变换：面向张量补全的可训练量子电路

    Unfreezing Fast Transforms: Trainable Quantum Circuits for Tensor Completion

    [https://arxiv.org/abs/2612.23515](https://arxiv.org/abs/2612.23515)

    该论文提出通过“解冻”并训练经典快速变换（DFT/DCT）所对应的量子电路酉门，仅用 O(log²N) 个参数即可学习定制化的酉变换，将其作为稀疏化基底并结合迭代硬阈值方法，实现无需额外正则化的张量补全，并在 fMRI 数据上进行了验证。

    

    本文训练快速变换电路中的各个门，并将由此得到的酉变换用作张量补全的稀疏化基底。代数信号处理理论为离散傅里叶变换、离散余弦变换等经典变换推导出了复杂度为 O(N log N)（N 为信号尺寸）的快速算法。若将该算法写在索引的二进制位上，它便构成一个量子电路，即 2×2 与 4×4 酉门的乘积；保持原有排列结构不变、对各门进行训练，即可得到参数量仅为 O(log²N) 的酉变换。论文研究了两种排列结构（离散傅里叶变换与 IV 型离散余弦变换的排列），并将其应用于静息态功能磁共振成像扫描数据（四阶张量）。每个扫描数据被建模为在各个模态下经一个此类变换后呈稀疏性，利用迭代硬阈值方法填补其缺失条目，无需任何额外的正则化项。各个门按阶段逐步解冻：首先解冻角度……（原文摘要在此处截断）

    arXiv:2612.23515v1 Announce Type: cross  Abstract: This paper trains the gates of fast-transform circuits and uses the resulting unitary transforms as sparsifying bases for tensor completion. Algebraic signal processing derives fast algorithms, of complexity $O(N\log N)$ for size $N$, for classical transforms such as the discrete Fourier and cosine transforms. Written on the binary digits of the index, such an algorithm is a quantum circuit, a product of $2\times2$ and $4\times4$ unitary gates; keeping the arrangement and training the gates gives a unitary transform with $O(\log^2N)$ parameters. Two arrangements are studied, those of the discrete Fourier transform and of the type-IV discrete cosine transform, on resting-state functional magnetic resonance imaging scans, four-way tensors. A scan is modeled as sparse under one such transform per mode, and iterative hard thresholding fills its missing entries with no further regularizer. The gates are unfrozen in stages: first the angles 
    
[^162]: QIFSXAI-CGM：面向多模态可穿戴信号的血糖估计与血糖状态分类的可靠性感知量子启发特征选择

    QIFSXAI-CGM: Reliability-Aware Quantum-Inspired Feature Selection for Glucose Estimation and Glycemic State Classification from Multimodal Wearable Signals

    [https://arxiv.org/abs/2612.23494](https://arxiv.org/abs/2612.23494)

    该论文提出可靠性感知的量子启发特征选择框架QIFSXAI-CGM，在特征预算约束下综合优化全局误差、极端血糖范围误差、特征冗余与采集负担，将血糖估计的平均绝对误差降至20.05 mg/dL，并将极端血糖范围的误差从65.36降至51.81 mg/dL。

    

    从可穿戴生理信号中进行准确的血糖估计仍然具有挑战性，尤其是在血糖范围代表性不足的区间。传统的特征选择方法主要优化总体预测性能，可能忽略血糖极端值处出现的显著误差。本研究提出了QIFSXAI-CGM，这是一个可靠性感知的量子启发特征选择框架，在严格的特征预算约束下，综合考虑了全局与最差范围回归误差、特征冗余度、选择器共识以及基于模态的数据采集负担。在基于PhysioCGM构建的记录组留出基准数据集上进行的初步可靠性感知局部搜索（RA-LS）实验中，该框架从27个候选特征中保留了10个特征，实现了20.05 mg/dL的平均绝对误差（MAE），相比之下QIFSXAI-REG为23.31 mg/dL，互信息选择方法为21.12 mg/dL。相对于QIFSXAI-REG，最差血糖范围的MAE从65.36 mg/dL降至51.81 mg/dL，同时……

    arXiv:2612.23494v1 Announce Type: new  Abstract: Accurate glucose estimation from wearable physiological signals remains challenging, particularly in underrepresented glycemic ranges. Conventional feature-selection methods primarily optimize aggregate predictive performance, potentially overlooking substantial errors at glycemic extremes. This study introduces QIFSXAI-CGM, a reliability-aware quantum-inspired feature-selection framework integrating global and worst-range regression errors, feature redundancy, selector consensus, and modality-aware acquisition burden under an exact feature-budget constraint. Preliminary reliability-aware local-search (RA-LS) experiments on a recorded-group-held-out PhysioCGM-derived benchmark retain 10 of 27 candidate features and achieve a mean absolute error (MAE) of 20.05 mg/dL, compared with 23.31 mg/dL for QIFSXAI-REG and 21.12 mg/dL for mutual-information selection. Worst-range MAE decreases from 65.36 to 51.81 mg/dL relative to QIFSXAI-REG, while
    
[^163]: 反驳递归教学维度（RTD）、非冲突教学维度（NCTD）与稳定样本压缩猜想

    Refuting the RTD, NCTD, and Stable Sample Compression Conjectures

    [https://arxiv.org/abs/2612.23478](https://arxiv.org/abs/2612.23478)

    本文构造了一个VC维为 $d$ 的概念类，其递归教学维度和非冲突教学维度均达到 $\Omega(d^2)$，从而反驳了这些教学维度被VC维线性界定的长期猜想，并证明稳定样本压缩必须保留 $\Omega(d^2)$ 个样本。

    

    对于每个足够大的整数 $d$，我们构造了一个VC维为 $d$ 的有限二元概念类 $\mathcal{H}$，其递归教学维度和非冲突教学维度均为 $\Omega(d^2)$；实际上，$\mathcal{H}$ 中每个概念的教学维度都是 $\Omega(d^2)$。此外，$\mathcal{H}$ 的任何稳定样本压缩方案（即使是非法的）都必须保留 $\Omega(d^2)$ 个样本，而 $\mathcal{H}$ 却存在总大小为 $O(d)$ 的合法标记样本压缩方案和大小为 $O(d)$ 的非法无标记样本压缩方案。这些结果反驳了Simon和Zilles（2015）提出并由Compton等人（2025）重新审视的猜想，以及Kirkpatrick等人（2019）和Simon（2023）提出的猜想，即递归教学维度和非冲突教学维度分别被VC维线性界定。特别地，结果表明Hu等人（2017）和Kirkpatrick等人给出的二次上界是紧的。

    arXiv:2612.23478v1 Announce Type: cross  Abstract: For every sufficiently large integer $d$, we construct a finite binary concept class $\mathcal{H}$ of VC dimension $d$ whose recursive teaching dimension and non-clashing teaching dimension are both $\Omega(d^2)$; in fact, every concept in $\mathcal{H}$ has teaching dimension $\Omega(d^2)$. Moreover, every stable sample compression scheme for $\mathcal{H}$, even an improper one, must retain $\Omega(d^2)$ examples, whereas $\mathcal{H}$ admits a proper labeled sample compression scheme of total size $O(d)$ and an improper unlabeled sample compression scheme of size $O(d)$.   These results refute the conjectures of Simon and Zilles (2015), revisited by Compton et al. (2025), and of Kirkpatrick et al. (2019) and Simon (2023) that recursive teaching dimension and non-clashing teaching dimension, respectively, are bounded linearly by the VC dimension. In particular, they show that the quadratic upper bounds of Hu et al. (2017) and Kirkpatri
    
[^164]: 臂消除算法在线性老虎机中是最优的

    Arm Elimination is Optimal for Linear Bandits

    [https://arxiv.org/abs/2612.23457](https://arxiv.org/abs/2612.23457)

    该论文证明经典的“分阶段消除+G-最优探索”算法在任意紧致动作集的随机线性老虎机问题上，通过让后期阶段以更大概率失败，实现了无对数因子的 $O(d\sqrt{T})$ 最优遗憾，匹配极小极大下界。

    

    我们研究具有已知、固定且在 $\mathbb{R}^d$ 中任意的紧致动作集的随机线性老虎机问题。我们证明教科书式算法——结合 G-最优探索的分阶段消除算法——能够实现 $O(d\sqrt{T})$ 的期望遗憾，且不含关于 $d$ 或 $T$ 的对数因子，与极小极大下界相匹配。无对数因子的遗憾此前仅由 Zhang 等人（2025）针对椭球动作集建立；我们的结果表明，一个标准算法能够在每一个紧致动作集上都达到最优率。关键的修改在于分配给每个阶段的失败概率：我们不再对整个时间范围使用统一的置信水平，而是让后期的阶段以更大的概率失败。由于活跃集是嵌套的，在首次估计失败之后所采取的每个动作仍然位于一个间隙已经很小的集合中。因此，该失败可以按这些间隙的尺度来计量，而不是按最坏情况的每轮遗憾来计量。

    arXiv:2612.23457v1 Announce Type: cross  Abstract: We study stochastic linear bandits with a known, fixed, and otherwise arbitrary compact action set in $\mathbb{R}^d$. We show that the textbook algorithm, phased elimination with $G$-optimal exploration, achieves $O(d\sqrt{T})$ expected regret with no logarithmic factor in $d$ or $T$, matching the minimax lower bound. Log-free regret was previously established for ellipsoidal action sets by Zhang et al. (2025); our result shows that a standard algorithm attains the optimal rate on every compact action set. The key modification is the failure probability assigned to each phase: instead of using one confidence level for the whole horizon, we let later phases fail with larger probability. Because active sets are nested, every action played after the first estimation failure still lies in a set whose gaps are already small. That failure can therefore be charged at the scale of those gaps rather than at the worst-case per-round regret. Geom
    
[^165]: 基于广义调整概率分类计数方法的计数及其不确定性估计

    Estimating counts and their uncertainty with generalized adjusted probabilistic classify and count

    [https://arxiv.org/abs/2612.23455](https://arxiv.org/abs/2612.23455)

    提出了广义调整概率分类计数（GAPCC）方法，通过将分类器得分空间分箱并估计各箱内的局部流行率，为每个样本提供调整后的逐项概率，克服了传统APCC只能估计单一总体流行率、无法支持风险分层的局限。

    

    估计离散类别的数量或流行率是科学、医学、政策和工业领域的一个基本问题。其应用包括量化组织中的癌细胞数量、为未确诊慢性病的高危患者人群规划筛查推广，以及对装配线上的缺陷进行风险富集采样。现有的量化算法，如调整概率分类计数（APCC）及其方差优化形式（APCCv），只能估计单一的总体水平流行率。将这一全局流行率应用于特定分层时，会迫使每个子群体共享总体平均值，从而削弱了这些算法在风险分层中的实际应用价值。我们提出了广义调整概率分类计数（GAPCC）。GAPCC将分类器得分空间划分为若干区间，估计每个区间内的局部流行率，并为每个样本分配一个经过调整的逐项概率。

    arXiv:2612.23455v1 Announce Type: cross  Abstract: Estimating the count or prevalence of a discrete class is a fundamental problem across science, medicine, policy, and industry. Applications include quantifying cancerous cells in a tissue, planning for screening outreach in population of patients at high risk for undiagnosed chronic disease, and risk-enriched sampling for defects on an assembly line. Existing quantifier algorithms, such as adjusted probabilistic classify and count (APCC) and its variance-optimized form (APCCv), estimate only a single population-level prevalence. Applying that global prevalence to a specific stratum forces every subgroup to share the population average, undermining the real-world use of these algorithms for risk stratification. We introduce generalized adjusted probabilistic classify and count (GAPCC). GAPCC partitions the classifier score space into bins, estimates a local prevalence in each bin, and assigns a per-item adjusted probability to every it
    
[^166]: 注意力机制：为统计学家和数据科学家揭秘Transformer的基础

    Attention: Demystifying the Foundations of Transformers for Statisticians and Data Scientists

    [https://arxiv.org/abs/2612.23450](https://arxiv.org/abs/2612.23450)

    本文用通俗的数学语言向统计学家和数据科学家讲解Transformer的核心基础，将其分解为输入嵌入、嵌入变换和输出生成三个映射，并系统回顾了注意力机制及各类Transformer架构。

    

    在统计学和数据科学中，我们经常需要对观测值之间的复杂依赖关系进行建模。当有大量数据可用时，来自人工智能文献的注意力机制和Transformer架构提供了灵活且可扩展的方式来捕捉这些依赖关系。Transformer架构在文献和软件代码库中持续快速演变，衍生出众多变体，这使得它们不易被理解和掌握。我们用通俗易懂的数学语言回顾并阐明了一个基础的Transformer，重点聚焦于其核心的定义性运算。在我们的阐述中，我们将Transformer分解为三个映射：输入嵌入、嵌入变换和输出生成。这使得将基础Transformer适配到不同的数据模态和应用场景变得简单直接。我们回顾了单头和多头注意力机制，并描述了仅编码器、仅解码器以及编码器-解码器三种Transformer架构。

    arXiv:2612.23450v1 Announce Type: cross  Abstract: In statistics and data science, we often need to model complex dependencies among observations. When large quantities of data are available, the attention mechanism and transformers from the artificial intelligence literature provide flexible and scalable ways to capture these dependencies. Transformer architectures continue to evolve rapidly across numerous variants in the literature and software codebases, which can make them less accessible. We review and specify a basic transformer in plain mathematical language that focus on its core, defining operations. We separate the transformer into three maps in our exposition: an input embedding, an embedding transformation, and an output emission. This makes it straightforward to adapt the basic transformer to different data modalities and application settings. We review single- and multi-head attention and describe encoder-only, decoder-only, and encoder-decoder transformer architectures.
    
[^167]: 一个具有时间对齐海洋上下文信息的多区域AIS数据集，用于船舶轨迹预测

    A multi-region AIS dataset with temporally aligned maritime context for vessel trajectory forecasting

    [https://arxiv.org/abs/2612.23444](https://arxiv.org/abs/2612.23444)

    提出了MARIS-Forecast——一个覆盖丹麦、美国、希腊和挪威四个水域的多区域AIS船舶轨迹预测数据集，通过统一流水线提供标准化的预测就绪数据划分，并为每个样本对齐天气、海况、港口、交通等时间锚定的海洋上下文信息。

    

    自动识别系统（AIS）档案大规模记录了海上交通数据，但很少有数据集以可直接用于预测任务的格式发布，即具备固定的数据划分、多个预测时间跨度、样本对齐的上下文信息以及可审计的质量控制。我们提出了MARIS-Forecast，一个面向上下文感知船舶轨迹预测的多区域AIS数据集，其数据来自四个公开来源，覆盖丹麦、美国、希腊和挪威水域。一个统一的处理流水线对数据模式进行标准化、过滤无效报告、将轨迹重采样至20秒网格、按船舶进行数据集划分，并为每个样本附加上下文信息。该数据集包含两条预测轨道：一条以10分钟历史预测10分钟未来，另一条以30分钟历史预测60分钟未来。一个稳定的标识符将每个时间窗口与其轨迹数组、环境栅格和带符号距离场、岸线矢量、社交邻近船舶，以及按锚定时间记录的天气、海况、港口和交通字段相链接。短期预测轨道涵盖9,855艘船舶和42,536条轨迹……（原文摘要至此处截断）

    arXiv:2612.23444v1 Announce Type: new  Abstract: Automatic Identification System (AIS) archives record maritime traffic at scale, but few are released as forecasting-ready datasets with fixed splits, multiple prediction horizons, sample-aligned context and auditable quality control. We present MARIS-Forecast, a multi-region AIS dataset for context-aware vessel trajectory forecasting, built from four public sources covering Danish, United States, Greek and Norwegian waters. One shared pipeline normalises schemas, filters invalid reports, resamples trajectories to a 20-second grid, splits by vessel and attaches per-sample context. Two tracks pair 10 min of history with a 10 min future, and 30 min with a 60 min future. A stable identifier links each window to its trajectory arrays, environmental rasters and signed-distance fields, shoreline vectors, social neighbours, and anchor-time weather, sea-state, port and traffic fields. The short-term track draws on 9,855 vessels and 42,536 trajec
    
[^168]: 效率还是崩溃？稀疏可验证奖励下GRPO中面向Token高效数学推理的奖励塑形

    Efficiency or Collapse? Reward Shaping for Token-Efficient Mathematical Reasoning in GRPO Under Sparse Verifiable Rewards

    [https://arxiv.org/abs/2612.23441](https://arxiv.org/abs/2612.23441)

    本文提出在GRPO的奖励塑形中仅对正确答案施加长度惩罚，可在不牺牲准确率的情况下将数学推理的输出token减少约26%，实现token高效推理。

    

    通过可验证奖励的强化学习能够提升语言模型的数学推理能力，但一个只检查最终答案是否正确的奖励，不会给模型任何缩短推理长度的理由，尽管更长的推理意味着更高的运行成本。一个自然的解决办法是从奖励中减去长度惩罚。在本工作中，我们研究这种惩罚能否在不损害准确率的前提下让推理变短，以及惩罚哪些答案是否重要。我们使用组相对策略优化（GRPO）在GSM8K上训练Qwen2.5-0.5B-Instruct，采用三种仅在长度项上有所不同的奖励：第一种没有长度惩罚，第二种惩罚所有答案，第三种只惩罚正确的答案。在500个从未用于训练的GSM8K测试问题上，使用仅惩罚正确答案的奖励训练的模型，相比无惩罚训练的模型减少了26%的输出token（137 vs. 185），并且……

    arXiv:2612.23441v1 Announce Type: cross  Abstract: Reinforcement learning with verifiable rewards improves the mathematical reasoning of language models, but a reward that only checks whether the final answer is correct gives the model no reason to keep its reasoning short, even though longer reasoning costs more to run. A natural fix is to subtract a length penalty from the reward. In this work we study whether such a penalty makes reasoning shorter without hurting accuracy, and whether it matters which answers are penalized. We train Qwen2.5-0.5B-Instruct with Group Relative Policy Optimization (GRPO) on GSM8K under three rewards that differ only in their length term. The first has no length penalty, the second penalizes every answer, and the third penalizes only correct answers. On 500 GSM8K test problems that were never used in training, the model trained with the penalty on correct answers produced 26% fewer output tokens than the model trained without a penalty (137 vs. 185), and
    
[^169]: 面向真实世界强化学习的半特权评论家

    Semi-Privileged Critics for Real-World RL

    [https://arxiv.org/abs/2612.23433](https://arxiv.org/abs/2612.23433)

    该论文提出半特权评论家方法，利用前沿视觉语言模型为评论家同时提供子任务验证后的二值中间奖励和仅附加于评论家输入的文本形式高级状态属性，从而简化信用分配与价值估计，显著提升真实世界长时序强化学习的性能。

    

    我们提出了带有半特权评论家的强化学习方法，该方法利用前沿视觉语言模型不仅用于分配中间奖励，还为真实世界离策略强化学习中的评论家学习提供非对称的状态条件化。SPC提出使用前沿VLM为评论家提取两种信号：（i）在验证子任务完成后给予的二值中间奖励；（ii）与任务进度相关的、基于文本的高级状态属性，这些属性仅附加到评论家的输入中。中间奖励通过缩短TD学习必须自举的时间跨度来简化信用分配，而状态属性则通过提供评论家原本需要从原始观测预测TD目标、在潜空间中学习才能获得的特征，来简化价值估计。我们发现这种半特权信息显著提升了真实世界强化学习的效果。在一系列长时序、富含接触的（原文在此处截断）

    arXiv:2612.23433v1 Announce Type: new  Abstract: We introduce RL with Semi-Privileged Critics (SPC), which uses a frontier Vision-Language Model not only to assign intermediate rewards, but also to supply asymmetric state conditioning for critic learning in real-world off-policy reinforcement learning. SPC proposes to use frontier VLMs to extract two signals for the critic: (i) binary intermediate rewards upon verified subtask completions, and (ii) text-based high-level state attributes relevant to task-progress that are appended exclusively to the critic input. Intermediate rewards simplify credit assignment by shortening the horizons over which TD learning must bootstrap, while the state attributes simplify value estimation by supplying features that the critic would, otherwise, have to learn in latent space by predicting TD targets from raw observations. We find that this semi-privileged information substantially improves real-world RL. Across a suite of long-horizon, contact-rich m
    
[^170]: 面向持续学习的人类与机器技能对齐

    Aligning Human and Machine Skills for Continual Learning

    [https://arxiv.org/abs/2612.23431](https://arxiv.org/abs/2612.23431)

    提出梯度技能分解（GSD）框架，将人类定义的技能与语言模型参数空间中的方向对齐，从而在持续学习中识别并保留模型所使用的技能。

    

    人类用可以组合使用的具名技能来描述学习过程，而语言模型则通过高维参数更新进行学习。一个解的损失梯度能否揭示它使用了哪些技能，并在后续训练中帮助保留这些技能？我们提出了梯度技能分解（Gradient Skill Decomposition, GSD），这是一个将人类定义的技能与模型参数空间中的方向对齐的框架。在固定的检查点处，GSD逐层压缩每个样本的梯度，将得到的因子与技能标注对齐，并把学到的技能方向映射回用于微调的参数。在留出的数学解题数据上，预测技能集与标注技能集之间的平均Jaccard重叠度在SmolLM3-3B、Qwen3.5-2B和MiniCPM5-1B上为64.2%至87.1%。使用面向编程的技能词汇表，相同流程在MiniCPM5-1B上达到了92.3%的平均重叠度。在持续学习过程中，GSD将微调更新约束在……（摘要在此处截断）

    arXiv:2612.23431v1 Announce Type: cross  Abstract: Humans describe learning in terms of named skills that can be used in combination, while language models learn through high-dimensional parameter updates. Can a solution's loss gradient reveal which skills it uses and help preserve them during later training? We introduce Gradient Skill Decomposition (GSD), a framework for aligning human-defined skills with directions in model parameter space. At a fixed checkpoint, GSD compresses per-example gradients layer by layer, aligns the resulting factors with skill annotations, and maps the learned skill directions back to the parameters used for fine-tuning. On held-out math solutions, mean Jaccard overlap between predicted and annotated skill sets ranges from 64.2% to 87.1% across SmolLM3-3B, Qwen3.5-2B, and MiniCPM5-1B. With a coding-specific skill vocabulary, the same procedure achieves 92.3% mean overlap on MiniCPM5-1B. During continual learning, GSD constrains fine-tuning updates along s
    
[^171]: 面向临床试验中真实世界证据驱动的入组标准优化的智能体AI

    Agentic AI for Real-World Evidence-Driven Eligibility Optimization in Clinical Trials

    [https://arxiv.org/abs/2612.23428](https://arxiv.org/abs/2612.23428)

    该研究提出一个智能体AI框架，通过整合试验方案信息、真实世界用药轨迹与治疗效果异质性分析，自动优化阿尔茨海默病临床试验的入组标准，并识别出临床上可解释的预测获益与预测风险患者亚组。

    

    目标：开发并评估一个智能体AI框架，通过整合试验方案信息、真实世界可行性与治疗-结局异质性来优化临床试验入组标准，并以阿尔茨海默病试验NCT00428389及梅奥诊所数据进行验证。方法：我们将试验适配到纵向用药轨迹，定义了仅使用多奈哌齐、由多奈哌齐转为利伐斯的明以及仅使用利伐斯的明三个队列。依据方案信息、临床知识、可观测性和医师审查，将入组标准分类为严格纳入、严格排除、混杂因素或操作性/剔除标准。我们采用倾向评分匹配和校正的Cox模型评估25周不良事件。鉴于总体关联不显著，治疗效果异质性优化智能体识别出具有临床可解释性的预测获益和预测风险入组亚组。结果：总体关联不显著。

    arXiv:2612.23428v1 Announce Type: new  Abstract: Objective: To develop and evaluate an agentic AI framework for optimizing clinical trial eligibility by integrating protocol information, real-world feasibility, and treatment-outcome heterogeneity, using Alzheimer's disease trial NCT00428389 and Mayo Clinic data. Methods: We adapted the trial to longitudinal medication trajectories, defining donepezil-only, donepezil-to-rivastigmine switching, and rivastigmine-only cohorts. Criteria were classified as strict inclusion, strict exclusion, confounder, or operational/drop using protocol information, clinical knowledge, observability, and physician review. We assessed 25-week adverse events using propensity-score matching and adjusted Cox models. Given nonsignificant overall associations, a heterogeneity of treatment effect (HTE) Optimization Agent identified clinically interpretable predicted-benefit and predicted-risk eligibility subgroups. Results: Overall associations were nonsignificant
    
[^172]: 右删失下二元生存函数的非参数估计

    Nonparametric estimation of the bivariate survival function under right censoring

    [https://arxiv.org/abs/2612.23427](https://arxiv.org/abs/2612.23427)

    该论文提出了一种右删失下二元生存函数的新型非参数估计方法，通过外部估计半直线条件生存函数并结合目标极大似然更新，解决了传统非参数极大似然估计量不相合的问题。

    

    当在同一个观测单元上观察到两个可能被删失的事件时间时，就会产生二元右删失数据，例如在成对器官研究中。在这种情形下，联合生存函数的非参数极大似然估计量通常是不相合的，因为自洽性方程要求将单个删失观测的质量沿着一条完整观测出现概率为零的半直线重新分配。我们通过外部方式估计这两个半直线条件生存函数，用高度自适应lasso拟合的条件风险率来表示它们，并将我们的估计量定义为由此得到的修改后自洽性方程的根。沿着多元通用最不利子模型进行的一步目标极大似然更新消除了交叉验证初始拟合的正则化偏差。我们推导了两个代入项的规范梯度，并通过隐函数（定理）……

    arXiv:2612.23427v1 Announce Type: cross  Abstract: Bivariate right-censored data arise when two potentially censored event times are observed on the same unit, as in paired-organ studies. The nonparametric maximum likelihood estimator of the joint survival function is generally inconsistent in this setting, because the self-consistency equation asks that the mass of a singly censored observation be redistributed along a half-line on which complete observations occur with probability zero. We estimate the two half-line conditional survival functions externally, represent them through conditional hazards fitted by the highly adaptive lasso, and define our estimator as the root of the resulting modified self-consistency equation. A one-step targeted maximum likelihood update along a multivariate universal least favourable submodel removes the regularization bias of the cross-validated initial fit. We derive the canonical gradients of the two plug-in terms and, through an implicit function
    
[^173]: 面向多时效藻蓝蛋白预测的时效自适应残差学习

    Horizon-Adaptive Residual Learning for Multi-Horizon Phycocyanin Forecasting

    [https://arxiv.org/abs/2612.23418](https://arxiv.org/abs/2612.23418)

    该论文将多时效藻蓝蛋白预测重构为残差估计问题，并提出HCR-LightGBM与HARP集成模型，有效提升了长期提前量下的蓝藻水华预测能力。

    

    藻蓝蛋白荧光可作为蓝藻生物量的连续监测指标，多时效预测有助于早期水华检测与水处理规划。随着预测提前时间的增加，当前状态与未来状态之间的依赖性逐渐减弱，这使得长期预测面临挑战。本研究将多时效藻蓝蛋白预测重新定义为一个残差估计问题：每个模型预测未来值相对于最近一次观测值的偏差，从而内在地保持持续性特征。我们评估了随机森林、XGBoost和LightGBM模型的直接预测与残差变体；引入了时效条件化残差（HCR）-LightGBM，通过将预测提前时间作为输入，在不同提前时间之间共享残差结构；并提出了时效自适应残差持续性（HARP）集成方法，利用在验证集上优化的非负权重，将持续性方法、季节性气候基线和HCR-LightGBM相结合。

    arXiv:2612.23418v1 Announce Type: new  Abstract: Phycocyanin fluorescence serves as a continuous indicator of cyanobacterial biomass, with multi-horizon forecasting aiding early bloom detection and water treatment planning. Long-term prediction presents challenges due to diminishing dependence between current and future states as lead time increases. This study redefines multi-horizon phycocyanin forecasting as a residual estimation problem: each model predicts the deviation of the future value from the most recent observation, inherently maintaining persistence. We evaluate direct and residual variants of Random Forest, XGBoost, and LightGBM models; introduce the Horizon Conditioned Residual (HCR)-LightGBM, which shares residual structure across different lead times by incorporating lead time as an input; and propose the Horizon Adaptive Residual Persistence (HARP) Ensemble, combining persistence, seasonal climatology, and HCR-LightGBM using non-negative weights optimized on validatio
    
[^174]: LEXICON：在股票收益预测中让因子“开口说话”——基于语言锚点的可解释因子模型

    LEXICON: Making Factors Talk with Language-Grounded Anchors in Stock Return Prediction

    [https://arxiv.org/abs/2612.23417](https://arxiv.org/abs/2612.23417)

    LEXICON利用冻结语言模型将自然语言描述的原子金融概念作为锚点，并通过平衡最优传输将锚点组合成因子，使股票收益预测与解释共享同一计算路径，从而将系统性收益精确分解为因子级和锚点级的可解释贡献。

    

    现代神经架构提升了横截面股票收益预测的表现，但其潜在表示在不同股票和日期之间缺乏稳定的金融身份标识。我们提出LEXICON，这是一个可解释的因子模型，其中预测与解释共享同一条计算路径。LEXICON包含三个部分：(i) 一个冻结的锚点词典，由原子化的金融概念组成，以自然语言命题的形式表达，并与预测时可观察到的市场状态相关联，再由冻结的语言模型进行嵌入；(ii) 一个以这些观测到的市场状态为基础进行接地的时间-横截面编码器；(iii) 平衡最优传输，将锚点组合成因子。每个学习到的因子组合既定义了该因子的金融含义，又提供了用于计算股票特定载荷的权重。因此，系统性得分可以精确分解为因子级和锚点级的贡献，同时有界的特质alpha被单独报告。在沪深300指数和标普……（原文摘要在此处截断）

    arXiv:2612.23417v1 Announce Type: new  Abstract: Modern neural architectures improve cross-sectional stock-return prediction, but their latent representations lack stable financial identities across stocks and dates. We propose LEXICON, an interpretable factor model in which prediction and explanation share one computation path. LEXICON comprises: (i) a frozen anchor dictionary of atomic financial concepts, expressed as natural-language propositions tied to market states observable at prediction time and embedded by a frozen language model; (ii) a temporal-cross-sectional encoder grounded using those observed states; and (iii) balanced Optimal Transport that composes anchors into factors. Each learned factor composition defines the factor's financial meaning and provides the weights used to compute stock-specific loadings. The systematic score thus decomposes exactly into factor- and anchor-level contributions, with a bounded idiosyncratic alpha reported separately. On CSI 300 and S&P 
    
[^175]: 基于神经控制障碍函数的自动驾驶分布安全性

    Distributional Safety for Autonomous Driving via Neural Control Barrier Functions

    [https://arxiv.org/abs/2612.23407](https://arxiv.org/abs/2612.23407)

    该方法通过分布分位数回归训练神经控制障碍函数构建安全过滤器，以最小干预方式为自动驾驶模仿学习策略提供安全保障，在Waymo模拟挑战中实现了安全性与行为真实性的最优平衡。

    

    我们提出了一种实用的方法，为自动驾驶的模仿学习（IL）策略施加安全约束，在保持模仿学习策略自然驾驶行为的同时，大幅提升其安全性。我们的方法应用了从学习到的控制障碍函数（CBF）中导出的安全过滤器，该过滤器只在有必要避免不良后果时才进行干预，从而将对被过滤的模仿学习策略的干扰降到最低。我们对现有的神经CBF技术进行了改进，通过分布分位数回归来训练CBF，以应对自动驾驶领域固有的不确定性，从而得到一个可调节的过滤器，能够在干预频率与风险规避之间实现理想的平衡。将该该方法应用于Waymo开放模拟智能体挑战赛时，我们证明了该方法在提升安全性的同时保持了行为的真实性，达到了最先进的水平。

    arXiv:2612.23407v1 Announce Type: cross  Abstract: We present a practical way to impose safety constraints on an imitation-learned (IL) policy for autonomous driving, in such a way as to preserve the naturalistic behavior of the IL policy while greatly enhancing its safety profile. Our method applies a safety filter derived from a learned control barrier function (CBF), which only intervenes when it is necessary to avoid adverse outcomes, thus minimally interfering with the filtered IL policy. We adapt existing Neural CBF techniques to deal with the uncertainty inherent in the AV domain by training the CBF with distributional quantile regression, resulting in a filter that can be tuned to achieve a desired balance of interventions versus risk aversion. When applied to the Waymo Open Sim Agents challenge, we show that this method advances the state-of-the-art in terms of improving safety while preserving realism of behavior.
    
[^176]: PhysAgentGym：用于训练小型代码推理智能体的物理定律验证器

    PhysAgentGym: Physical-Law Verifiers for Training Small Code-Reasoning Agents

    [https://arxiv.org/abs/2612.23406](https://arxiv.org/abs/2612.23406)

    提出了PhysAgentGym，利用封闭形式的经典力学物理定律本身作为无需标注的自动验证器来评分语言模型生成的物理模拟轨迹，从而以零人工成本训练小型代码推理智能体。

    

    摘要：从轨迹采样中训练的代码推理智能体依赖于各类验证器，例如专家标注、手工编写的单元测试或学习到的奖励模型，每种验证器在每个新领域都需要投入人力。然而，在由封闭形式物理定律支配的领域中，这些定律本身能否充当自动验证器仍不明确。我们提出PhysAgentGym，这是一个面向质点经典力学的智能体代码执行训练场，其中语言模型编写Python程序来模拟物理场景，基于规则的验证器则将自然语言标准编译为对所输出轨迹的检查。由于物理定律本身提供了真值，且无论是智能体还是验证器都不读取精确解，因此所得分数无需任何标注；对这些保留精确解的审计表明，来自Claude Sonnet 4.5、Claude Opus 4.8、GPT-5以及我们训练的7B模型的每一个高分测试轨迹都与精确解相符。

    arXiv:2612.23406v1 Announce Type: cross  Abstract: Code-reasoning agents trained from rollouts rely on verifiers, such as expert annotation, hand-written unit tests, or learned reward models, each of which needs human effort for every new domain. However, in domains governed by closed-form physical laws, whether the laws themselves can serve as automatic verifiers remains unclear. We propose PhysAgentGym, an agentic code-execution gym for classical mechanics of point masses, in which a language model writes a Python program that simulates a physics scenario and a rule-based verifier compiles natural-language standards into checks on the emitted trajectory. The scores are annotation-free, since physical laws supply the ground truth and neither the agent nor the verifier reads the exact solution, and an audit against these withheld solutions shows that every highly scored test trajectory from Claude Sonnet 4.5, Claude Opus 4.8, GPT-5, and our trained 7B model matches its exact solution. 
    
[^177]: 推演还是流程惯性？冻结V-JEPA预测器与工作流先验在手术步骤预判中的对比

    Rollout or Routine? A Frozen V-JEPA Predictor versus Workflow Priors for Surgical Step Anticipation

    [https://arxiv.org/abs/2612.23371](https://arxiv.org/abs/2612.23371)

    该研究在GraSP数据集上以统一的冻结探针方案和预先固定的配对统计检验，系统评估通用视频世界模型V-JEPA的冻结预测器所生成的未来表征能否提供超越编码器特征与手术流程先验的手术步骤演化信息。

    

    诸如V-JEPA等潜在世界模型将视频编码器与一个经训练可在表示空间中填充被遮蔽区域的预测器相结合。我们提出疑问：通用视频模型的冻结预测器是否携带有关手术过程将如何展开的信息——这种信息超越编码器本身，也超越手术自身的流程脚本。在GraSP数据集（13例机器人辅助根治性前列腺切除术、21个步骤）上，我们分别在提前30秒、2分钟、5分钟和10分钟时预判正在进行的步骤。采用同一套配置的注意力探针读取四组冻结特征：V-JEPA 2.1编码器词元、编码器加预测的未来词元、一个词元数量匹配的对照组（在已观测位置使用预测器输出），以及InternVideo2；并将其与仅依赖标签的工作流先验（利用识别出的或真值的当前步骤）进行比较，且在探针训练之前就固定了决策规则（在病例层面进行精确配对的符号翻转检验）。在折1与折2之间，未来预测器词元改变了宏……（原文摘要至此截断）

    arXiv:2612.23371v1 Announce Type: cross  Abstract: Latent world models such as V-JEPA pair a video encoder with a predictor trained to fill in masked regions in representation space. We ask whether the frozen predictor of a general-purpose video model carries information about how a surgical procedure will unfold, beyond the encoder and beyond the procedure's own script. On GraSP (13 robot-assisted radical prostatectomies, 21 steps), we anticipate the step under way 30 s, 2, 5 and 10 min ahead. Attentive probes with one shared recipe read four frozen feature sets: V-JEPA 2.1 encoder tokens, encoder plus predicted future tokens, a token-matched control with predictor outputs at observed positions, and InternVideo2. They are compared with label-only workflow priors that use the recognized or the ground-truth current step, under a decision rule fixed before probe training (exact paired sign-flip tests over procedures). On fold 1 $\leftrightarrow$ fold 2, future predictor tokens change mac
    
[^178]: uTECH-Link：利用空间邻域与时间信息实现跨城市可迁移的道路路段速度估计

    uTECH-Link: Transferable Road-Link Speed Estimation Across Cities Using Spatial Neighborhood and Temporal Information

    [https://arxiv.org/abs/2612.23367](https://arxiv.org/abs/2612.23367)

    本文提出uTECH-Link可迁移学习框架，融合道路属性、上下游空间邻域特征与基于图的学习方法，实现跨城市的道路小时速度剖面估计，并通过20个美国城市共9460万条“路段—小时”数据的留一城市验证系统评估了其地理可迁移性。

    

    摘要：在交通测量数据有限或不可用的城市中估计全网交通速度剖面，仍然是交通建模与规划领域的一项挑战。然而，基于地图的速度估计器的地理可迁移性尚未得到充分理解。本文提出了uTECH-Link，这是一个可迁移学习框架，它整合了道路级属性、空间邻域特征以及基于图的学习方法，用于估计跨城市的典型小时交通速度剖面。该框架使用2024年8月来自20个美国城市的速度剖面数据进行评估，共包含9460万条观测到的“路段—小时”数据对，并采用留一城市法进行验证。研究考察了两种信息场景：仅基于静态地图属性进行估计，以及在给定前12个本地剖面观测值的情况下预测下一小时的端点速度剖面。在静态场景下，纳入上下游邻域特征

    arXiv:2612.23367v1 Announce Type: cross  Abstract: Estimating network-wide traffic speed profiles in cities with limited or unavailable traffic measurements remains a challenge for transportation modeling and planning. However, the geographic transferability of map-based speed estimators remains insufficiently understood. This paper presents uTECH-Link, a transferable learning framework that integrates road-level attributes, spatial neighborhood characteristics, and graph-based learning to estimate typical hourly traffic speed profiles across cities. The framework is evaluated using August 2024 speed profiles from 20 U.S. cities, comprising 94.6 million observed road segment--hour pairs, through leave-one-city-out validation. Two information scenarios are investigated: estimation from static map attributes alone and next-hour endpoint profile prediction given 12 preceding local profile values. Under the static scenario, incorporating upstream and downstream neighborhood characteristics
    
[^179]: 基于对称性感知机器学习的多晶体加速热力学分析

    Accelerated thermomechanics of polycrystals with symmetry-aware machine learning

    [https://arxiv.org/abs/2612.23354](https://arxiv.org/abs/2612.23354)

    提出利用晶体对称性的图神经网络策略，以加速多晶体热力学响应预测，在提高数据效率的同时保证相应对称群下的不变性。

    

    预测多晶陶瓷的宏观热力学响应对于高温环境下的工程应用至关重要。多晶体的有效响应受其晶粒内的各向异性弹性与热传导，以及晶界热阻的影响。直接的多晶体微观结构分辨模拟计算成本高昂，且无法提供响应与微观结构或外加载荷之间的函数依赖关系。受这些不足的启发，图神经网络（GNN）已成为此类模拟的高效替代方法。然而，现有的GNN方法未能利用组成晶体的对称性，因此对称性必须从数据中学习，从而牺牲了数据效率。此外，现有方法无法保证在相应对称群下的不变性。在这项工作中，我们提出并比较了纳入（对称性的）策略……

    arXiv:2612.23354v1 Announce Type: cross  Abstract: Predicting the bulk thermomechanical response of polycrystalline ceramics is critical for engineering applications in high-temperature environments. The effective response of a polycrystal is influenced by the anisotropic elasticity and heat conduction within its grains, and the thermal resistance of its grain boundaries. Direct microstructure-resolving simulations of polycrystals are computationally expensive and do not provide a functional dependence of the response on the microstructure or applied loading. Motivated by these deficiencies, graph neural networks (GNN) have emerged as efficient surrogates for such simulations. However, existing GNN approaches do not exploit the symmetry of the constituent crystals, which must therefore be learned from the data at the expense of data efficiency. Further, there is no guarantee of invariance under the appropriate symmetry group. In this work, we propose and compare strategies for incorpor
    
[^180]: 快速权重语言模型中的梯度需要传播多远？

    How Far Must Gradients Travel in Fast-Weight Language Models?

    [https://arxiv.org/abs/2612.23341](https://arxiv.org/abs/2612.23341)

    提出 DUCK 解耦训练机制，让反向梯度在分块边界处截断而前向记忆跨块传递，从而实现快速权重语言模型的单遍流式训练，激活内存保持 O(1) 恒定，且截断带来的性能损失随分块增大迅速降低。

    

    线性时间复杂度的快速权重语言模型将上下文压缩至固定的 O(1) 推理状态中，然而标准训练需要对全部 L 个 token 进行反向传播，导致 O(L) 的激活内存占用或多轮检查点开销。我们探究当精确的前向记忆可以跨过 C 个 token 的分块、而反向梯度通过 stop_gradient 在分块边界处停止时，时间梯度究竟需要传播多远。在这种解耦机制（DUCK：面向分块键值内存的解耦更新）下，跨分块的雅可比矩阵为零，使得单遍流式累积（Stream O(1)）成为可能，激活内存与 L 无关且保持恒定。在 FineWeb-Edu（10M–125M 参数，最多 500M token，L=2048）以及 3 个随机种子的 MQAR 任务上，我们发现：(1) 截断代价随 C ∈ {64,128,256} 增大而下降，在 45M 规模下为（+8.8% → +3.6% → +1.0%），在 125M 规模下为（+9.1% → +3.9% → +1.1%）；(2) 后边界……（摘要在此处被截断）

    arXiv:2612.23341v1 Announce Type: new  Abstract: Linear-time fast-weight language models compress context into a fixed $O(1)$ inference state, yet standard training backpropagates across all $L$ tokens, incurring $O(L)$ activation memory or multi-pass checkpointing. We ask how far temporal gradients must travel when exact forward memory crosses $C$-token chunks while backward gradients stop at chunk boundaries via \texttt{stop\_gradient}. Under this decoupled regime (\textbf{DUCK}: \textbf{D}ecoupled \textbf{U}pdates for \textbf{C}hunkwise \textbf{K}ey-Value Memory), zero cross-chunk Jacobians enable single-pass streaming accumulation (\textbf{Stream $O(1)$}) with activation memory constant in $L$. On FineWeb-Edu ($10\text{M}$--$125\text{M}$ parameters, up to $500\text{M}$ tokens, $L=2048$) and 3-seed MQAR, we find: (1) truncation cost falls with $C \in \{64,128,256\}$ at $45\text{M}$ ($+8.8\% \to +3.6\% \to +1.0\%$) and $125\text{M}$ ($+9.1\% \to +3.9\% \to +1.1\%$); (2) post-boundary
    
[^181]: 基于学习的安全博弈实现工具使用型LLM智能体的可扩展运行时安全执行

    Scalable Runtime Safety Enforcement for Tool-Using LLM Agents via Learned Safety Games

    [https://arxiv.org/abs/2612.23339](https://arxiv.org/abs/2612.23339)

    该论文提出将工具调用安全执行形式化为双人安全博弈，通过自我博弈与蒙特卡洛树搜索学习可扩展的运行时屏蔽策略，在AgentDojo上把提示注入攻击成功率从24.2%降至0.0%，同时避免了精确模型检测的状态空间爆炸问题。

    

    工具使用型大语言模型（LLM）智能体越来越多地作为有状态软件系统运行，这使得外部动作的安全执行成为关键的可靠性问题。提示注入攻击可以诱导有害的工具调用，而基于精确模型检测的运行时防御则面临状态空间爆炸问题。我们提出了一个可扩展的运行时屏蔽框架，该框架将工具调用强制执行形式化为双人安全博弈，并通过自我博弈以及策略/价值引导的蒙特卡洛树搜索来学习干预策略。在AgentDojo基准上使用真实的开源权重LLM智能体，我们的屏蔽器将分布内攻击成功率从24.2%降低到0.0%，其保护效果与概率监控基线相当，且在测试种子下比无模型强化学习结果更加稳定。在受控的规模扩展实验中，精确图分析在可达状态超过六百万时便超出预设的60秒预算；而学习型屏蔽器的推理仍保持（可扩展性）……

    arXiv:2612.23339v1 Announce Type: cross  Abstract: Tool-using large language model (LLM) agents increasingly operate as stateful software systems, making safe execution of external actions a key reliability concern. Prompt-injection attacks can induce harmful tool calls, while runtime defenses based on exact model checking face state-space explosion. We propose a scalable runtime shielding framework that formulates tool-call enforcement as a two-player safety game and learns intervention strategies through self-play and policy/value-guided Monte Carlo tree search. On AgentDojo with a live open-weight LLM agent, our shield reduces in-distribution attack success from 24.2% to 0.0%, with protection comparable to a probabilistic-monitoring baseline and more stable results than model-free reinforcement learning in the tested seeds. In controlled scaling experiments, exact graph analysis exceeds a preset 60-second budget beyond six million reachable states; learned-shield inference remains a
    
[^182]: 更少的标记，更多的静默失败：验证器引导的修复将风险转移给SLM编写的临床工作流的人工审查者

    Fewer Flags, More Silent Failures: Verifier-Guided Repair Shifts Risk onto the Human Reviewer of SLM-Written Clinical Workflows

    [https://arxiv.org/abs/2612.23323](https://arxiv.org/abs/2612.23323)

    基于平台算子知识图谱的无参考验证器可将本地小型语言模型生成临床工作流的静默失败减少66%，并将被接受工作流的正确率从0.57提升至0.79。

    

    无法将数据发送至云端模型的医院，可以改用在本地（on-premise）运行的小型语言模型（SLM），根据临床医生的自然语言请求起草分析工作流。这样的系统只有作为人机协作团队才是安全的：自动验证器接受一部分草稿，并将其余的转交给工程师处理。对该工程师而言，有两种错误类型至关重要：被拒绝的草稿会耗费审查时间；而被接受但错误的草稿（即静默失败）则完全不会被审查。我们在Kaapana医学影像平台的60个请求基准数据集上研究了这种划分，并刻意将研究范围限制在能够适应普通临床硬件的小型模型。在来自四个模型家族的9个SLM（0.5-7B参数，共540个工作流）的实验中，相对于廉价的简单有效性检查，基于平台算子知识图谱（KG）构建的无参考验证器将静默失败减少了66%（95%置信区间52-79%），并将被接受工作流的正确率从0.57提升至0.79。

    arXiv:2612.23323v1 Announce Type: new  Abstract: Hospitals that cannot send data to cloud models can instead use small language models (SLMs) that run on premises to draft analysis workflows from a clinician's plain-language request. Such a system is safe only as a human-machine team: an automatic verifier accepts some drafts and routes the rest to an engineer. Two error types matter to that engineer: rejected drafts cost review time; accepted but wrong drafts (silent failures) are never reviewed at all. We study this split, deliberately restricted to small models that fit modest clinical hardware, on a 60-request benchmark for the Kaapana medical-imaging platform. Across 9 SLMs from four families (0.5-7B parameters, 540 workflows), a reference-free verifier grounded in a knowledge graph (KG) of the platform's operators cuts silent failures by 66% (95% CI 52-79%) relative to a cheap validity check, and raises the share of accepted workflows that are correct from 0.57 to 0.79. We then l
    
[^183]: 面向神经算子物理信息训练的在线自动预条件方法

    Online Automatic Preconditioning for Physics-Informed Training of Neural Operators

    [https://arxiv.org/abs/2612.23320](https://arxiv.org/abs/2612.23320)

    提出一种在线自动预条件方法，通过与神经算子联合学习的两级预条件子来克服物理信息训练中的病态性瓶颈，且无需针对特定PDE进行人工设计。

    

    神经算子用于学习参数化偏微分方程（PDE）的解映射，其训练依赖于求解器数据进行监督。纯物理信息（即无标签）训练则改为最小化离散化PDE的残差，而其主要瓶颈之一是该损失函数的病态性——在病态条件下，残差小并不代表误差小。人工设计的预条件子能够消除某些PDE的这一瓶颈，但面临两个挑战：（1）每种设计仅针对特定的单一PDE；（2）即使是已知PDE，固定的预条件子也无法跟随随状态变化的病态性。本文提出一种在线自动预条件方法，其中两级预条件子与神经算子联合学习。与离线训练方法不同，该方法不依赖于已训练神经网络对新PDE实例的泛化能力，因此对具体PDE形式不敏感……

    arXiv:2612.23320v1 Announce Type: cross  Abstract: Neural operators learn the solution maps of parametric partial differential equations (PDEs), and their training relies on solver data for supervision. Purely physics-informed, i.e., label-free, training minimizes the residual of the discretized PDE instead, and one of its major bottlenecks is the ill-conditioning of this loss, under which a small residual is not a small error. Manually designed preconditioners remove this bottleneck for certain PDEs, but they face two challenges: (1) each design is specific to one PDE, and (2) even for a known PDE, a fixed preconditioner cannot follow conditioning that changes with the state. In this paper, we propose an online automatic preconditioning method in which a two-level preconditioner is learned jointly with the neural operator. Unlike offline training approaches, it does not rely on the generalization of a trained neural network to new PDE instances. It is therefore agnostic to the PDE, an
    
[^184]: 全局几何掩盖局部冲突：持续学习下偏好漂移的坐标级控制

    Global Geometry Hides Local Conflict: Coordinate-Level Control of Preference Drift Under Continual Learning

    [https://arxiv.org/abs/2612.23314](https://arxiv.org/abs/2612.23314)

    该论文提出“坐标消减”方法，通过移除与偏好控制梯度同号的更新分量、将更新投影到无偏好损害的坐标锥上，从而在持续学习过程中有效抑制偏好漂移，并在 Qwen3 模型上显著优于基于全局范数或内积的几何控制方法。

    

    后续的后训练可以改变语言模型已学到的偏好，但现有的几何控制方法通常仅通过全局范数或内积来概括干扰。我们检验了这种聚合是否掩盖了实际更新中与偏好相冲突的结构。从偏好微调后的 Qwen3-8B 和 Qwen3-14B LoRA 适配器出发，我们进行了六个阶段的良性网络文本学习或冲突性被拒回答训练。在每个阶段，我们将一个不相交的偏好控制梯度 $g$ 与原始更新 $u$ 进行比较。所提出的“坐标消减”方法移除满足 $g_i u_i>0$ 的坐标，将 $u$ 投影到坐标级一阶偏好损失贡献非正的锥上。在七个配对的 Qwen3-8B 随机种子上，该方法在良性学习下将留出集偏好准确率提升 6.07 个百分点，在冲突训练下提升 4.22 个百分点，经 Holm 校正后优于全局投影方法和无约束学习。一个保持方向的范数匹配对照……（摘要在此处被截断）

    arXiv:2612.23314v1 Announce Type: cross  Abstract: Later post-training can change a language model's learned preferences, but geometric controls typically summarize interference through a global norm or inner product. We test whether aggregation hides preference-conflicting structure in realized updates. Starting from preference-tuned Qwen3-8B and Qwen3-14B LoRA adapters, we run six phases of benign web-text learning or conflicting rejected-response training. At each phase, a disjoint preference-control gradient $g$ is compared with the raw update $u$. Coordinate Mortality removes coordinates satisfying $g_i u_i>0$, projecting $u$ onto the cone of non-positive coordinatewise first-order preference-loss contributions. On seven paired Qwen3-8B seeds, it improves held-out preference accuracy by 6.07 percentage points under benign learning and 4.22 under conflict, exceeding Global Projection and unconstrained learning after Holm correction. A direction-preserving Norm-Matched control match
    
[^185]: AskTwice：将冻结的分位数预测器转化为路径生成器

    Ask Twice: Turning a Frozen Quantile Forecaster into a Path Generator

    [https://arxiv.org/abs/2612.23306](https://arxiv.org/abs/2612.23306)

    提出免训练适配器AskTwice，通过对冻结的分位数预测模型分别查询原始序列和一阶差分两次，推断出相邻时间步之间的目标相关性，从而在保持边缘分布的前提下将单步分位数预测转化为完整的路径生成，使路径最大值的CRPS相比历史AR(1) copula降低30%。

    

    时间序列基础模型将每个未来时间步作为一组分位数分别进行预测，但许多决策取决于整条路径：峰值是否会超过某个限值，以及何时出现。现有的免训练方法通过从历史数据估计的依赖结构来耦合各时间步，这忽略了模型对未来预测期的预期。我们提出AskTwice，这是一个免训练的适配器，它对冻结模型进行两次查询：一次针对原始序列，一次针对其一阶差分。如果两个相邻时间步各自不确定，但它们的差值却是确定的，那么它们必然同步移动，因此这两次预测为每对相邻时间步提供了目标相关性；该采样器保持预测的边缘分布，且只需额外一次前向传播。在所有所用模型发布之后观察到的目标数据（32个数据源）上，使用96个历史观测值，AskTwice相比历史AR(1) copula将路径最大值的CRPS降低了30%，相比相同采样器降低了15.5%。

    arXiv:2612.23306v1 Announce Type: new  Abstract: Time-series foundation models forecast each future step separately, as a set of quantiles, but many decisions depend on the whole path: whether a peak crosses a limit or when it comes. Training-free methods couple the steps with a dependence estimated from the history, which ignores what the model expects for the coming horizon. We propose AskTwice, a training-free adapter that queries the frozen model twice, on the series and on its first differences. If two neighboring steps are each uncertain but their difference is not, they must move together, so the two forecasts give a target correlation for every pair of neighboring steps; the sampler keeps the forecast marginals and costs one extra forward pass. On targets observed after the release of every model we use (32 sources) and with 96 observations of history, AskTwice lowers the CRPS of the path maximum by 30% against the historical AR(1) copula, and by 15.5% against the same sampler 
    
[^186]: SCoRe：利用源条件恢复机制防御大语言模型预训练中的数据投毒

    SCoRe: Defending LLM Pre-Training Against Data Poisoning With Source-Conditioned Recovery

    [https://arxiv.org/abs/2612.23293](https://arxiv.org/abs/2612.23293)

    本文提出SCoRe方法，通过为预训练文档标注源质量标签并引入带恢复标记的良性问答示例，将抵御数据投毒的能力直接内建于预训练过程中。

    

    大语言模型的预训练依赖于从难以过滤且成本高昂的来源收集的第三方数据，这为恶意行为者影响模型行为创造了机会。已有研究表明，网络规模的训练数据集可能被投毒，且投毒引发的行为往往会在后续的对齐训练阶段中存续。现有的防御方法包括在训练前检测并过滤可疑数据，或通过专门的训练阶段修复受损模型。本研究则探讨是否可以直接在预训练过程中构建对投毒的抵抗力。我们提出了SCoRe（源条件恢复）方法，该方法为预训练文档标注源质量标签，并添加少量良性的问答示例，其中一个专用的恢复标记置于正确答案之前。在预训练过程中，源标签提供了一个区分高质量语料库（不太可能……）的信号

    arXiv:2612.23293v1 Announce Type: new  Abstract: LLMs are pre-trained on third-party data collected from sources that are difficult and costly to filter. This creates opportunities for malicious actors to influence model behavior. Prior work has shown that web-scale training datasets can be poisoned and that poisoning-induced behaviors often survive subsequent alignment training stages. Existing defenses include detecting and filtering suspicious data prior to training, or repairing compromised models through a dedicated training stage. Here, we investigate whether resilience to poisoning can instead be built directly into the pre-training process.   We introduce SCoRe (Source-Conditioned Recovery), which tags pre-training documents with a source quality label, and adds a small set of benign question-answering examples where a dedicated recovery token precedes the correct answer. During pre-training, the source labels provide a signal that distinguishes high quality corpora (unlikely t
    
[^187]: 面向自然灾害监测与预报的多模态基础模型：方法、基准与展望

    Multimodal Foundation Models for Natural Hazard Monitoring and Forecasting: Methods, Benchmarks, and Perspectives

    [https://arxiv.org/abs/2612.23292](https://arxiv.org/abs/2612.23292)

    提出了HazardX统一框架，将自然灾害的监测与预报两大独立研究方向整合到多模态基础模型范式下，系统梳理了相关数据集、方法与基准，以促进跨灾害、跨模态的系统性比较。

    

    随着气候变化加剧和人类暴露范围不断扩大，对自然灾害进行有效的监测与预报对于减轻灾害风险日益重要。然而，监测与预报在很大程度上是作为两个独立的研究方向发展的：监测侧重于从地球观测（EO）数据中提取观测到的灾害状态，而预报则旨在预测灾害随后的时空演变。这种碎片化限制了跨灾害类型和建模范式的系统性比较，并制约了多模态基础模型的发展。本文提出了HazardX，一个面向自然灾害监测与预报的多模态基础模型统一框架。具体而言，HazardX-Monitoring回顾了具有代表性的监测数据集与方法，并在统一的多模态表征范式下组织异构的空间、光谱、时间以及跨传感器的EO信息。HazardX-Forecasting（原文摘要至此处被截断）

    arXiv:2612.23292v1 Announce Type: cross  Abstract: As climate change intensifies and human exposure expands, effective monitoring and forecasting of natural hazards are increasingly important for disaster risk reduction. Yet monitoring and forecasting have largely developed as separate research streams: monitoring focuses on extracting observed hazard states from Earth observation (EO) data, whereas forecasting seeks to predict their subsequent spatiotemporal evolution. This fragmentation limits systematic comparison across hazards and modelling paradigms and constrains the development of multimodal foundation models. Here, we introduce HazardX, a unified framework for multimodal foundation models in natural hazard monitoring and forecasting. Specifically, HazardX-Monitoring reviews representative monitoring datasets and methods and organizes heterogeneous spatial, spectral, temporal, and cross-sensor EO information within a common multimodal representation paradigm. HazardX-Forecastin
    
[^188]: 面向预训练语言模型的元学习适配方法

    Meta-Learning Adaptations for Pretrained Language Models

    [https://arxiv.org/abs/2612.23287](https://arxiv.org/abs/2612.23287)

    该论文提出“经验更新器”，通过元学习预测每个示例对冻结语言模型某一层的更新方式，使模型仅需一次示例学习即可对新样本进行分类，在53个公开任务上比提示方法提升了4.7个百分点，并警示了统一更新策略在不同任务上的泛化风险。

    

    语言模型能否仅通过示例学习一次分类任务，然后在分类新样本时无需再次读取这些示例？我们训练了“经验更新器”，一个拥有790万参数的网络，用于预测每个示例应如何改变冻结语言模型的某一层。岭回归将这些预测合并为单次更新。在每个任务32个示例的条件下，更新后的模型在53个公开任务上达到74.9%的准确率，比提示方法提升了4.7个百分点（95%区间为0.8至8.7）。基于同一层特征的线性分类器可达到77.8%的准确率，但在标签被破坏时其准确率下降幅度更大。在一个私有的费用分类任务上，默认更新在两个时间段内反而降低了准确率，这表明对所有任务使用同一种更新强度的做法存在风险。

    arXiv:2612.23287v1 Announce Type: cross  Abstract: Can a language model learn a classification task from examples once and then classify new cases without reading those examples again? We train the Experience Updater, a 7.9-million-parameter network that predicts how each example should change one layer of a frozen language model. Ridge regression combines these predictions into a single update. With 32 examples per task, the updated model reaches 74.9% accuracy across 53 public tasks, a gain of 4.7 percentage points over prompting (95% interval 0.8 to 8.7). A linear classifier on features from the same layer reaches 77.8%, although it loses more accuracy when we corrupt the labels. On a private expense classification task, the default update reduces accuracy in two time periods, showing the risk of using one strength for every task.
    
[^189]: 更快还是更好？固定几何输入能为神经代理带来什么

    Faster or Better? What a Fixed Geometry Input Buys Neural Surrogates

    [https://arxiv.org/abs/2612.23272](https://arxiv.org/abs/2612.23272)

    该论文提出多尺度法向场（N*）输入，并通过对45篇文献的系统调研与多训练预算的对比实验发现，固定几何输入给神经代理带来的收益主要是加速训练收敛，而非提升最终精度。

    

    仿真的神经代理通常使用在训练前预先计算好的几何输入：法向量、距离、邻域统计量。新输入的价值通常仅通过一次训练计划结束时的一次消融实验来证明。我们探究这样的输入究竟是让模型变得更好，还是仅仅让训练更快。在45篇文献中，大多数固定几何输入都是同一种计算的变体，其最简单的情形即为标准输入：表面法向量与到壁面的距离。在我们能完整阅读的提出新输入的15篇文献中，没有一篇在多个训练预算下、针对使用完整标准输入的基线进行过测试。我们提出多尺度法向场（N*），将标准输入扩展到多个尺度，并据此开展了上述测试。在399辆由同一模板变形而来的汽车上，N* 的增益主要体现为训练加速：训练早期提升约37%，在原定训练计划结束时不到4%，而在两倍训练计划或更充分调优的设置下则不到2%。

    arXiv:2612.23272v1 Announce Type: cross  Abstract: Neural surrogates of simulations are often given geometry inputs computed before training: normals, distances, neighbourhood statistics. A new input is usually justified by one ablation at the end of one training schedule. We ask whether such an input makes a model better or only faster to train. Across 45 works, most fixed geometry inputs are variations of one computation, whose simplest case is the standard input: surface normals and the distance to the wall. None of the 15 works we could read that propose an input tests it on more than one training budget against a baseline with the complete standard input. We introduce multi-scale normal fields ($N^\ast$), which extend the standard input to several scales, and run that test with them. On 399 cars that are morphs of one template the gain of $N^\ast$ is mostly a speed-up: 37% early in training, under 4% at the end of the schedule, and under 2% on twice the schedule or at a better-tun
    
[^190]: BCG-FM 2：用于从环境式心脏健康传感中估计生物学年龄的多窗口对比学习

    BCG-FM 2: Poly-Window Contrastive Learning for Estimating Biological Age from Ambient Cardiac Health Sensing

    [https://arxiv.org/abs/2612.23270](https://arxiv.org/abs/2612.23270)

    BCG-FM 2通过跨多个夜晚窗口的多视角对比预训练与注意力池化编码器，更准确地从床用心冲击图信号估计生物学年龄，仅需一到两晚数据即可达到此前模型需六晚数据才能实现的准确度。

    

    环境式床用心冲击图（BCG）可在睡眠期间捕捉心跳、呼吸和身体运动的机械信号。床用BCG基础模型（BCG-FM）表明，从窗口对中学习到的冻结特征可用于估计年龄。我们提出BCG-FM 2，它通过跨用户多个夜晚中多个窗口的多视角对比预训练来扩展这一方法。BCG-FM 2采用了带注意力池化的改进编码器和更新后的优化流程。对于18至70岁的测试用户，在冻结的BCG-FM 2特征上使用线性岭回归探针，个人层面的平均绝对误差为3.27年。在拥有至少六个夜晚数据的测试用户中，BCG-FM 2仅需一到两个夜晚即可达到BCG-FM使用六个夜晚的准确度，且随着平均更多夜晚的数据，误差进一步下降。BCG-FM 2的整体测试误差为2.97年，介于可穿戴光电容积脉搏波（PPG）年龄估计最先进研究中所报告的2.43年与3.19年之间。

    arXiv:2612.23270v1 Announce Type: new  Abstract: Ambient bed ballistocardiography (BCG) captures mechanical signals from heartbeats, breathing, and body movements during sleep. A foundation model for bed BCG (BCG-FM) showed that frozen features learned from pairs of windows can be used to estimate age. We introduce BCG-FM 2, which extends this approach with poly-view contrastive pretraining across several windows from a user's nights. BCG-FM 2 uses a revised encoder with attention pooling and an updated optimization procedure. For test users aged 18-70, a linear ridge probe on frozen BCG-FM 2 features yields a person-level mean absolute error of 3.27 years. Among test users with at least six nights, BCG-FM 2 reaches BCG-FM's six-night accuracy with just one or two nights, and its error falls further as more nights are averaged. BCG-FM 2 reaches an overall test error of 2.97 years, between the 2.43 and 3.19 years reported in state-of-the-art studies of age estimation from wearable photo
    
[^191]: AlphaCast：一种基于扩散模型的概率天气预报系统

    AlphaCast: A Diffusion-Based Probabilistic Weather Forecasting System

    [https://arxiv.org/abs/2612.23267](https://arxiv.org/abs/2612.23267)

    AlphaCast是从GenCast发展而来的基于扩散模型的概率天气预报系统，其v1版本通过扩大处理器容量、联合预测多时域状态、汇集独立训练模型的预报轨迹，并引入全球-区域联合架构，实现全球0.25°和东亚0.125°分辨率预报，同时降低了预报误差。

    

    我们提出了AlphaCast，一个由GenCast发展而来的基于扩散模型的概率天气预报系统。AlphaCast-v0在PyTorch中实现了带分块稀疏注意力机制的参考预报任务，而AlphaCast-v1提升了处理器容量、扩展了变量集合、联合预测6小时和12小时状态，并调整了微调损失权重。我们汇集了来自独立训练模型的完整预报轨迹，将模型内部的随机变异性与其预测分布之间的差异相结合。我们还将AlphaCast-v1适配到业务化的GDAPS-KIM分析数据，并引入了一种全球-区域联合架构，该架构通过共享处理器耦合独立的网格-网格转换，实现全球0.25°分辨率和东亚地区0.125°分辨率的预报。在2019年验证年份的24个ERA5初始日期上，v1版本在集合平均均方根误差方面实现了平均3.0%的相对降低，以及3.7%的（摘要在此处被截断）。

    arXiv:2612.23267v1 Announce Type: new  Abstract: We present AlphaCast, a diffusion-based probabilistic weather forecasting system developed from GenCast. AlphaCast-v0 implements the reference forecasting task in PyTorch with block-wise sparse attention, while AlphaCast-v1 increases processor capacity, expands the variable set, jointly predicts 6- and 12-h states, and changes fine-tuning loss weights. We pool complete forecast trajectories from separately trained models, combining stochastic variability within models with differences between their predictive distributions. We also adapt AlphaCast-v1 to operational GDAPS-KIM analyses and introduce a joint global--regional architecture that couples separate grid--mesh transfers through a shared processor, forecasting globally at \(0.25^\circ\) and over East Asia at \(0.125^\circ\). On 24 ERA5 initialization dates from the 2019 validation year, v1 achieves mean relative reductions of 3.0\% in ensemble-mean root-mean-square error and 3.7\% 
    
[^192]: BRUSH：基于染色级别人类可解释概念的瓶颈检索

    BRUSH: Bottleneck Retrieval Using Stain-level Human-interpretable concepts

    [https://arxiv.org/abs/2612.23259](https://arxiv.org/abs/2612.23259)

    BRUSH通过在人类可解释概念的共享空间中表示分子与细胞（分子侧以化学片段表达、图像侧以单荧光通道原型细胞表达），实现了可追溯且可操控的分子-细胞图像双向检索。

    

    从Cell Painting图像中检索分子，以及从分子检索图像，正在成为连接化学与细胞生物学的标准工具。但仅有匹配结果说明不了什么：为了理解机制或改进候选药物，科学家需要知道是哪个化学基团引起了哪种细胞变化。当前的检索模型无法回答这个问题，也不能让科学家将搜索引导至他们关心的效应上。为实现这一目标，我们提出了BRUSH，它在可解释概念的共享空间中表示分子和细胞。每个概念都有两面：在分子一侧，它由化学片段表达；在图像一侧，它由单个荧光通道中的原型细胞表达。因此，每次检索都可以追溯到其背后的片段、概念和单个细胞。此外，科学家还可以通过从查询分子中移除某个片段或排除携带某一概念的细胞来引导检索。

    arXiv:2612.23259v1 Announce Type: cross  Abstract: Retrieving molecules from Cell Painting images, and images from molecules, is becoming a standard tool for linking chemistry to cell biology. But a match alone says little: to understand a mechanism or improve a drug candidate, scientists need to know which chemical group causes which cellular change. Current retrieval models cannot answer this, nor let scientists steer the search toward the effect they care about. To make this possible, we introduce BRUSH, which represents molecules and cells in a shared space of interpretable concepts. Each concept has two faces: on the molecular side, it is expressed by chemical fragments, and on the image side, by prototypical cells in a single fluorescence channel. Every retrieval can therefore be traced to the fragments, concepts, and individual cells behind it. Moreover, a scientist can steer the retrieval by removing a fragment from the query molecule or excluding the cells that carry a concept
    
[^193]: 基于广义分层采样的飓风驱动沿海洪水社区尺度模拟的深度学习方法

    Deep learning for community-scale emulation of hurricane-driven coastal flooding with generalized stratified sampling

    [https://arxiv.org/abs/2612.23256](https://arxiv.org/abs/2612.23256)

    本研究提出一种结合广义分层采样、卷积自编码器与卷积门控循环网络的深度学习模拟器，能够以低成本训练数据高效预测强飓风期间沿海社区全分辨率水位的时空演变，显著降低了大规模风暴集合水动力模拟的计算成本。

    

    区域水动力模拟能够解析飓风驱动的沿海洪水，但对大量风暴集合进行重复模拟的成本高昂。本研究开发了一个模拟器，利用高效生成的训练数据来预测强飓风期间沿海社区水位的空间演变过程。广义分层采样将参考位置的峰值风速作为风暴潮潜力的低成本指标，将水动力模拟引导至可能产生高社区水位的飓风事件。该模拟器将卷积自编码器与卷积门控循环网络相结合，根据风暴中心轨迹和局地风况预测水位特征的演变。这些特征在自编码器学习到的潜空间中保持其空间组织结构，从而允许采用更窄的风暴输入投影，预训练的解码器则将其映射回全分辨率水位场。

    arXiv:2612.23256v1 Announce Type: cross  Abstract: Regional hydrodynamic simulations resolve hurricane-driven coastal flooding but are expensive to repeat for large ensembles of storms. This study develops an emulator for predicting how water levels evolve across a coastal community during severe hurricanes, using efficiently generated training data. Generalized stratified sampling uses peak wind speed at a reference location as an inexpensive indicator of storm-surge potential, directing hydrodynamic simulations toward hurricanes likely to produce high community water levels. The emulator couples a convolutional autoencoder with a convolutional gated recurrent network that predicts the evolution of water-level features from the storm-center trajectory and local wind conditions. These features retain their spatial organization in a latent space learned by the autoencoder, allowing a narrower storm-input projection, and the pretrained decoder maps them back to full-resolution water-leve
    
[^194]: HIVE-FL：面向异构边缘集群联邦视觉的交互式系统级设计空间探索

    HIVE-FL: Interactive System-Level Design-Space Exploration for Federated Vision on Heterogeneous Edge Cluster

    [https://arxiv.org/abs/2612.23255](https://arxiv.org/abs/2612.23255)

    提出了HIVE-FL交互式设计空间探索框架，能在异构边缘集群的联邦视觉任务中同时满足用户定义的准确率、延迟、能耗和公平性约束，在留出种子上实现全部448个查询的约束满足，相比单种子选择和准确率优先选择显著降低能耗和时间成本。

    

    在异构边缘集群上部署用于视觉任务的联邦学习（FL）需要平衡准确率、延迟、能耗和客户端公平性，但现有基准测试仅报告静态测量结果，而交互式工具又忽略了设备成本。通过对一个包含8块板的Jetson集群（4块AGX Orin和4块Orin Nano）上234次运行进行剖析，我们发现准确率相当的配置在达到目标能耗方面差异高达5倍，在最差客户端准确率上差异超过10个百分点。我们提出了HIVE-FL，这是一个交互式设计空间探索框架，能够在用户自定义的准确率、延迟、能耗和公平性约束下选择算法、模型和批大小。在一个留出的随机种子上，其选择在全部448个可行查询中均满足所有约束，而单种子选择的失败率为9%，准确率优先选择的失败率也为9%；在Fed-ISIC2019数据集上，准确率优先的选择还需要消耗HIVE-FL所选配置1.6倍的能耗和2.2倍的时间。

    arXiv:2612.23255v1 Announce Type: cross  Abstract: Deploying federated learning (FL) for vision on heterogeneous edge clusters requires balancing accuracy, latency, energy, and client fairness, but benchmarks report static measurements and interactive tools omit device cost. Profiling 234 runs on an 8-board Jetson cluster (4x AGX Orin, 4x Orin Nano), we find equally accurate configurations differ by up to 5x in energy-to-target and over 10 points in worst-client accuracy. We propose HIVE-FL, an interactive design-space exploration framework that selects algorithms, models, and batch sizes under user-defined accuracy, latency, energy, and fairness constraints. On a held-out seed, its selections satisfy every constraint in all 448 feasible queries, whereas single-seed selection fails 9% and accuracy-first selection fails 9%; on Fed-ISIC2019, the accuracy-first picks also need 1.6x the energy and 2.2x the time of HIVE-FL's picks.
    
[^195]: AnaMorph：面向跨区域域概率降尺度的高效类比初始化潜空间传输方法

    AnaMorph: Efficient Analog-Initialized Latent Transport for Probabilistic Downscaling across Regional Domains

    [https://arxiv.org/abs/2612.23252](https://arxiv.org/abs/2612.23252)

    AnaMorph提出了一种类比初始化的潜空间传输模型，通过从相似全球状态中检索历史区域残差、在压缩潜空间中训练生成模型，并借助高分辨率地形与土地覆盖信息重建，实现了跨欧洲多个不同区域域的高效概率降尺度。

    

    业务化全球预报能够保持天气尺度的演变过程，但无法解析公里尺度的区域精细结构。我们提出了AnaMorph，这是一个类比初始化的传输模型，它从相似的全球状态中检索完整的历史区域残差，并将其适配到当前条件下。大气残差被表示在一个压缩的潜空间中，生成模型在该潜空间上进行训练，随后一个共享解码器利用高分辨率地形和土地覆盖信息（包括海拔、粗糙度、水域、植被和城市占比）在原始网格上重建气象场。我们在覆盖欧洲的多个具有不同几何形状、分辨率和更新频率的区域分析数据集上训练同一个模型。从类比库中采样的单个成员能够恢复有组织的锋面、地形强迫和对流结构，同时保持与大尺度环流的一致性。完整的训练链使用3840 GPU小时（原文此处截断）。

    arXiv:2612.23252v1 Announce Type: cross  Abstract: Operational global forecasts preserve synoptic evolution but do not resolve kilometer- scale regional structure. We introduce AnaMorph, an analog-initialized transport model that retrieves complete historical regional residuals from similar global states and adapts them to the current conditions. Atmospheric residuals are represented on a compressed latent space, where the generative model is trained, then a shared decoder reconstructs fields on the native grid using high-resolution terrain and land-cover information, including elevation, roughness, water, vegetation and urban fractions. We train the same model over several regional analysis datasets across Europe with different geometries, resolutions and update frequencies. Individual members sampled from the analog bank recover organized frontal, orographic and convective structures while remaining consistent with the large-scale circulation. The complete training chain uses 3840 GP
    
[^196]: 来自结构的语义：通过特征场蒸馏从多视角图像进行无监督表示学习

    Semantics from Structure: Unsupervised Representation Learning from Multi-View Images via Distillation with Feature Fields

    [https://arxiv.org/abs/2612.23249](https://arxiv.org/abs/2612.23249)

    该论文提出“来自结构的语义”新范式，通过特征场蒸馏在辐射场与随机初始化图像编码器之间进行双向蒸馏，无需数据增强和海量数据，仅凭少量多视角图像即可学习到多视角一致的鲁棒语义表示。

    

    无监督表示学习通常依赖于大量的数据增强和海量数据集。减少这些依赖对于大规模数据采集不切实际的领域中的应用来说是必要的。为此，我们提出了“来自结构的语义”，这是一种从多视角观测中进行无监督表示学习的新范式，它利用3D几何从有限数据中学习鲁棒的视觉表示。我们方法的核心是“特征场蒸馏”，它在辐射场和随机初始化的图像编码器之间进行双向蒸馏。我们证明了该框架能够从少量图像集合中成功学习多视角一致的语义表示，而无需任何数据增强或动量编码器。所学习到的表示在跨多种场景的2D和3D多视角分割任务上取得了强大的下游性能，且无需额外的微调。

    arXiv:2612.23249v1 Announce Type: cross  Abstract: Unsupervised representation learning typically relies on heavy data augmentation and massive datasets. Reducing these dependencies is necessary for applications in domains where large-scale data collection is impractical. To this end, we introduce Semantics from Structure, a novel paradigm for unsupervised representation learning from multi-view observations that leverages 3D geometry to learn robust visual representations from limited data. Central to our methodology is Distillation with Feature Fields, which performs bidirectional distillation between a radiance field and a randomly initialized image encoder. We show that our framework successfully learns multi-view consistent semantic representations from a small collection of images without any augmentation or momentum encoders. The learned representations achieve strong downstream performance on 2D and 3D multi-view segmentation across a variety of scenes with no additional fine-t
    
[^197]: SoloSpec：将任意大语言模型变成其自身的扩散草稿器

    SoloSpec: Turning Any LLM into Its Own Diffusion Drafter

    [https://arxiv.org/abs/2612.23239](https://arxiv.org/abs/2612.23239)

    SoloSpec 通过仅在注意力层上训练一个 LoRA，让冻结的自回归大语言模型无需独立草稿模型即可自草拟（开启 LoRA 时双向一次前向生成草稿块）并自验证（关闭 LoRA 时因果验证），同时借助预测传递、期望接受长度目标、LiteTree 树验证重打分、有损草拟和单次传播变体实现高效推测解码。

    

    我们证明了一个冻结的自回归（AR）模型可以充当其自身的推测解码草稿器。SoloSpec 仅在注意力层上训练一个 LoRA：启用它时，模型可在一次前向传播中双向草拟一个文本块；禁用它时，同一组权重以因果方式验证该块，从而保持输出分布不变。它不需要单独的草稿模型，也不需要额外的 KV 缓存（复用验证器的缓存），且所增加的参数量比已发布的外部草稿器最多少 19 倍。SoloSpec 引入了：（1）一种预测传递机制，用验证器在被拒绝 token 上的分布为每个草稿提供种子；（2）一种最大化期望接受长度的新训练目标；（3）LiteTree，一个在树验证中对草稿候选重新打分的可学习输出头；（4）在精确验证下的有损草拟（更低精度、更少专家、稀疏注意力）；（5）一种单次传播变体，可在一次前向传播中验证一个块的同时草拟下一个块。在七个稠密（模型的评测中……摘要在此处被截断）

    arXiv:2612.23239v1 Announce Type: cross  Abstract: We show that a frozen autoregressive (AR) model can serve as its own speculative drafter. SoloSpec trains only a LoRA on the attention layers: with it on, the model drafts a block bidirectionally in one forward pass; with it off, the same weights verify the block causally, preserving the output distribution. It needs no separate draft model, no extra KV cache (reuses from verifier), and adds up to 19x fewer parameters than released external drafters. SoloSpec introduces (1) a prediction carry that seeds each draft with the verifier's distributions on rejected tokens, (2) a new training objective that maximizes the expected accepted length, (3) LiteTree, a learned head that re-scores draft candidates for tree verification, (4) lossy drafting (lower precision, fewer experts, sparse attention) under exact verification, and (5) a one-pass variant that verifies one block while drafting the next in a single forward pass. Across seven dense, 
    
[^198]: MinuNet：面向体积医学图像分割的效率驱动设计

    MinuNet: Efficiency-driven design for volumetric medical image segmentation

    [https://arxiv.org/abs/2612.23222](https://arxiv.org/abs/2612.23222)

    MinuNet通过深度可分离卷积与各向异性感知的规划器（联合选择目标间距和主干步长）实现效率驱动设计，在四个医学图像分割数据集上将推理成本较nnU-Net ResEnc M降低约71-78%，同时保持相当甚至更优的分割精度。

    

    我们提出了MinuNet，这是一个在nnU-Net衍生框架内构建的深度可分离卷积神经网络，并配备了一个联合选择目标体素间距和主干步长的规划器。深度可分离模块降低了特征提取的成本，而各向异性感知的规划使带步长的主干能够减少编码器的空间计算负载。在KiTS 2023上完成开发后，我们在KiTS 2023（肾脏与肿瘤分割）、AMOS 2022（腹部器官分割）、BraTS 2023（成人胶质瘤）和BraTS 2024（术后胶质瘤）四个数据集上比较了宽度缩放、更精细的空间处理以及动态卷积。在合成测量中，每个数据集上得分最高的MinuNet配置相对于nnU-Net ResEnc M将每个物理体积的推理成本降低了约71-78%。在KiTS上，平均Dice分数比已发表的ResEnc M分数高1.06个百分点，在AMOS和BraTS 2023上则分别低0.50和0.26个百分点。在BraTS 2024上，该（摘要在此处被截断）

    arXiv:2612.23222v1 Announce Type: cross  Abstract: We present MinuNet, a depthwise-separable convolutional neural network within an nnU-Net-derived framework, with a planner that jointly selects target spacing and stem stride. Depthwise-separable blocks lower feature-extraction cost, while anisotropy-aware planning allows a strided stem to reduce the encoder's spatial workload. After development on KiTS 2023, we compare width scaling, finer spatial processing, and dynamic convolutions across KiTS 2023 (kidney and tumor segmentation), AMOS 2022 (abdominal organ segmentation), BraTS 2023 (adult glioma), and BraTS 2024 (post- operative glioma). In synthetic measurements, the highest-scoring MinuNet configuration on each dataset reduces inference cost per physical volume by approximately 71-78% relative to nnU-Net ResEnc M. Mean Dice is 1.06 percentage points above the published ResEnc M score on KiTS and 0.50 and 0.26 points below on AMOS and BraTS 2023, respectively. On BraTS 2024, the f
    
[^199]: CoCo-Alpha：面向Alpha挖掘的持续协同进化长程智能体在策略自蒸馏方法

    CoCo-Alpha: Continual Co-Evolving Long-Horizon Agentic On-Policy Self-Distillation for Alpha Mining

    [https://arxiv.org/abs/2612.23219](https://arxiv.org/abs/2612.23219)

    本文提出CoCo-Alpha框架，将Alpha挖掘建模为长程智能体任务，通过与股市交互对单个LLM智能体进行在策略自蒸馏训练，把经验内化到模型权重中，从而发现更持久有效的盈利Alpha因子。

    

    Alpha挖掘旨在从金融市场中发现有价值的预测信号，然而市场的高维度、时变波动性、厚尾分布以及低信噪比特性，使得找到在发现之后仍能持续有效的盈利Alpha变得极具挑战性。现有的基于大语言模型（LLM）的方法要么在多智能体框架中编排冻结的（通常是专有的）LLM，将经验积累在外部记忆中而非模型权重中；要么仅依靠稀疏的轨迹级奖励驱动的强化学习来训练单个智能体，这在长程交互中只能提供粗略的信用分配。我们提出CoCo-Alpha，这是一个持续协同进化框架，它将Alpha挖掘建模为具有部分可观测马尔可夫决策过程（POMDP）的长程智能体任务，并通过与股票市场的交互来训练单个LLM智能体。CoCo-Alpha让智能体分析和挖掘预测信号，并通过在策略自蒸馏将交互中获得的经验内化到模型权重中，实现能力的持续协同进化（注：原文摘要在此处截断，以上为可得部分的翻译）。

    arXiv:2612.23219v1 Announce Type: cross  Abstract: Alpha mining aims to discover valuable predictive signals from financial markets, yet the high dimensionality, time-varying volatility, heavy-tailed, and low signal-to-noise ratio of markets make it challenging to find profitable alphas that remain effective beyond the period in which they are discovered. Existing LLM-based methods either orchestrate frozen, typically proprietary LLMs in multi-agent frameworks, accumulating experience in external memory rather than in model weights, or train a single agent with reinforcement learning driven solely by sparse trajectory-level rewards, which provide only coarse credit assignment over long-horizon interactions. We propose CoCo-Alpha, a continual co-evolving framework that formulates alpha mining as a long-horizon agentic task with partially observable Markov decision processes and trains a single LLM agent through interaction with the stock markets. CoCo-Alpha lets the agent analyze and su
    
[^200]: 域内捆绑，跨域交接：LLM 内核优化中的决策归属权

    Bundle Within, Hand Off Across: Decision Ownership for LLM Kernel Optimization

    [https://arxiv.org/abs/2612.23217](https://arxiv.org/abs/2612.23217)

    提出“决策归属权”原则并构建 MEAKO 系统——将调优决策按优化方向分配给拥有专属过滤器、操作手册与私有记忆的专家智能体（域内捆绑相关改动），并由 LLM 路由器负责跨方向的搜索决策（跨域交接），使每次优化决策责任明确、改动可归因。

    

    LLM 智能体现在已经能够编写 GPU 内核，但其每个优化步骤仅由单一的实测加速比来评判，优化过程中的决策也没有明确的责任主体。自由范围的智能体会在一次编辑中混杂多项改动，导致无法判断究竟哪项改动起了作用，每个内核的编辑历史也难以阅读。分阶段的智能体则遵循预设顺序，无法追踪随内核优化进程而迁移的瓶颈。我们提出“决策归属权”这一原则，为每项决策赋予明确的责任主体。我们在 MEAKO（Mixture of Expert Agents for Kernel Optimization，面向内核优化的专家智能体混合系统）中实现了这一原则：调优决策被划分为若干优化方向，每个方向归属于一个专家智能体，该专家使用自己的性能剖析过滤器、操作手册和私有记忆，将其方向内的相关改动打包为一次编辑；搜索决策则归属于一个 LLM 路由器，它在每一步读取候选内核的性能剖析与演化谱系，从（中选出最优方向）……

    arXiv:2612.23217v1 Announce Type: cross  Abstract: LLM agents can now write GPU kernels, but each of their optimization steps is judged only by a single measured speedup, and the decisions of the optimization have no clear owners. Free-scope agents mix several changes in one edit, so it is unclear which change helped, and the edit history of every kernel is hard to read. Staged agents follow a preset order and cannot track a bottleneck that moves as the kernel is optimized. We propose decision ownership, which gives each of these decisions a clear owner. We implement this principle in MEAKO, Mixture of Expert Agents for Kernel Optimization. Tuning decisions are divided into optimization directions, and each direction belongs to one expert, which bundles the related changes within its direction into one edit, using its own profile filter, playbook, and private memory. Search decisions belong to an LLM router: at each step it reads the profiles and lineages of the candidate kernels, sele
    
[^201]: 全局保真度掩盖了队列波动：评估用于回溯性欺诈审查的压缩树集成模型

    Global Fidelity Hides Queue Churn: Evaluating Compressed Tree Ensembles for Retrospective Fraud Review

    [https://arxiv.org/abs/2612.23208](https://arxiv.org/abs/2612.23208)

    该论文提出用队列保真度（QF）指标评估欺诈审查中的压缩树集成模型，揭示了高标签一致性（≥98.7%）和 AUC 等全局指标会掩盖送审队列高达 52%–68% 的实际变动。

    

    欺诈检测系统通过压缩提升树集成模型来降低评分成本，但分析师只能审查一小部分 incoming 交易。压缩效果通常通过标签一致性或 ROC 曲线下面积（AUC）来评估，但这两种指标都不能直接衡量送审案例集合的变化。我们使用队列保真度（QF）这一指标——即在固定容量下保留的原始审查队列的比例——在回溯性的电商和银行卡交易时间窗口上比较了七种压缩策略。在第一个按时间顺序划分的数据集上，截断模型保留了至少 98.7% 的标签一致性，但同时改变了多达 52% 的送审案例；在第二个数据划分上，变化高达 68%。使用不同随机种子重新训练的九个完整模型在未压缩的情况下，也改变了约 3% 的电商队列和 13% 的银行卡队列。蒸馏方法在小模型尺寸下通常能保留更多案例；保留的树模型或小型重新训练模型表现领先。

    arXiv:2612.23208v1 Announce Type: new  Abstract: Fraud systems compress boosted tree ensembles to reduce scoring cost, but analysts can review only a small fraction of incoming transactions. Compression is often assessed by label agreement or the area under the receiver operating characteristic curve (AUC), neither of which directly measures changes in the cases sent for review. We compare seven compression strategies on retrospective e-commerce and card-transaction windows using queue fidelity (QF): the fraction of the original review queue retained at a fixed capacity. On the first chronological split, truncated models retain at least 98.7% label agreement while changing up to 52% of review cases; a second split shows changes of up to 68%. Nine full models retrained with different seeds change about 3% of the e-commerce queue and 13% of the card queue without compression. Distillation generally preserves more cases at small model sizes; retained trees or small retrained models lead a
    
[^202]: 决策模型的提示词优化

    Prompt Optimization for Decision Models

    [https://arxiv.org/abs/2612.23206](https://arxiv.org/abs/2612.23206)

    该论文提出了一种将开源提示词优化器适配到决策模型场景的统一框架，把每个选项描述作为独立可优化字段进行系统性基准评估，结果表明优化器在手动撰写描述所带来的大幅提升基础上只能带来边际增益。

    

    决策模型是一类LLM API，它们接收一个选项列表（每个选项包含一个名称和一段简短描述），并为每个选项返回一个概率。在模型固定的情况下，选项文本是用户唯一可以修改的部分。我们展示了如何将开源的提示词优化器适配到这一场景，以及可以从它们那里期待什么。每个选项描述都成为其自身可优化的字段，决策模型本身作为评估指标，反馈指明所选选项与正确选项，文本规则通过代码进行检查，且所有方法共享相同的数据、数据划分和决策模型预算。在这一设置下，我们在五个包含60到199个选项的意图识别与工具选择数据集上运行了六个优化器（MIPROv2、GEPA、TextGrad、Trace/OptoPrime、ReAPO和FAPO），使用的是Jev 1.14，并在Banking77上额外运行了四个优化器。为每个选项撰写一句话描述比仅使用裸名称提升了3.5分。在此基础上，汇总5,035个保留测试样本的结果，各优化器带来的增益从+0.02（MIPROv2，它仅编辑指令）开始不等。

    arXiv:2612.23206v1 Announce Type: cross  Abstract: Decision models are LLM APIs that take a list of options, each a name and a short description, and return a probability for every option. With the model fixed, the option texts are what a user can change. We show how to adapt open prompt optimizers to this setting and what to expect from them. Each option description becomes its own optimizable field, the decision model becomes the metric, feedback names the chosen and the correct option, text rules are checked in code, and all methods share the same data, splits and decision-model budget. Under this setup we run six optimizers (MIPROv2, GEPA, TextGrad, Trace/OptoPrime, ReAPO and FAPO) on five intent and tool-selection datasets with 60 to 199 options, using Jev 1.14, and four more on Banking77. Writing one sentence per option gains +3.5 points over the bare names. On top of that, pooled over 5,035 held-out items, the optimizers add from +0.02 (MIPROv2, which edits only the instruction)
    
[^203]: 不确定性感知的骨龄评估：共形方法与贝叶斯方法分析

    Uncertainty-Aware Bone Age Assessment: Analysis of Conformal and Bayesian Methods

    [https://arxiv.org/abs/2612.23199](https://arxiv.org/abs/2612.23199)

    该论文构建了首个针对儿童骨龄回归的不确定性量化统一基准，在RSNA数据集上系统比较了六种共形预测与贝叶斯方法在三种不同骨干网络上的表现，以检验不确定性估计是否与模型无关。

    

    基于儿童手部X光片的骨龄评估被广泛用于评估骨骼成熟度；然而，大多数深度学习方法仅提供点估计，而无法表明其可靠性。这一局限性在临床和法医场景中尤为关键，因为错误但过度自信的估计可能会影响后续决策。在这项工作中，我们提出了一个在RSNA儿科骨龄数据集上进行骨龄回归的不确定性量化方法的统一基准。我们训练了将手部X光片与性别信息相结合的多输入模型，并评估了三种骨干网络：EfficientNet-B3、ConvNeXtV2-Tiny和ViT-B/16，从而评估不确定性量化性能是否与模型无关。我们比较了六种不确定性量化策略：标准共形预测（CP）、基于kNN的共形预测（kNN-CP）、基于随机森林的共形预测（RF-CP）、共形化分位数回归、蒙特卡洛Dropout（MCD）以及贝叶斯神经网络（BNN）。

    arXiv:2612.23199v1 Announce Type: cross  Abstract: Bone age assessment from pediatric hand radiographs is widely used to evaluate skeletal maturity; yet, most deep learning methods provide only point estimates without indicating their reliability. This limitation is critical in clinical and forensic settings, where incorrect but overconfident estimates can affect downstream decisions. In this work, we present a unified benchmark of uncertainty quantification methods for bone age regression on the RSNA Pediatric Bone Age dataset. We train multi-input models that combine hand radiographs with sex information and evaluate three backbones: EfficientNet-B3, ConvNeXtV2-Tiny, and ViT-B/16, allowing us to assess whether UQ performance is model-agnostic. We compare six uncertainty quantification strategies: vanilla conformal prediction (CP), kNN-based CP (kNN-CP), Random-Forest-based CP (RF-CP), conformalized quantile regression, Monte Carlo Dropout (MCD), and Bayesian Neural Networks (BNNs). M
    
[^204]: B-PAC：无需实数训练千万级逻辑门

    B-PAC: Training Ten Million Logic Gates Without Real Numbers

    [https://arxiv.org/abs/2612.23184](https://arxiv.org/abs/2612.23184)

    B-PAC提出了一种无需浮点权重的纯离散{0,1}训练方法，通过布尔传播、候选编辑评分与整合机制，首次将可训练的逻辑门网络规模扩展到一千万门级别。

    

    逻辑门网络在推理时通过无乘法的位运算可以高速运行，但其训练通常依赖于浮点优化。连续松弛方法在百万门规模下可能需要数十GB的内存，而许多现有的离散{0, 1}方法要么仅使用单一的门原语，要么只在几千个门的电路上得到验证。我们提出了B-PAC（布尔传播、累积与整合），一种直接在{0, 1}中学习门函数和线路连接、无需浮点权重的方法。每一步传播精确的位翻转效应（在汇聚路径上保留共同翻转，并在单线主干上简化为O(D)的反向AND扫描），通过四个真值表桶以闭式形式对候选编辑进行评分，并在固定的保留集上整合编辑。

    arXiv:2612.23184v1 Announce Type: cross  Abstract: Logic gate networks run fast at inference with multiplier-free bitwise operations, yet training them typically relies on floating-point optimization. Continuous relaxations can require tens of gigabytes of memory at million-gate scale, whereas many existing discrete $\{0, 1\}$ methods either use a single gate primitive or have been demonstrated only on circuits with a few thousand gates. We present \textbf{\method}\anon{\codefootnote}{} (\textbf{B}oolean \textbf{P}ropagation, \textbf{A}ccumulation, and \textbf{C}onsolidation), a method that learns gate functions and wire connections directly in $\{0, 1\}$ without floating-point weights. Each step propagates exact bit-flip effects (preserving co-flips across reconvergent paths and reducing to an $O(D)$ reverse \texttt{AND} sweep on single-wire spines), scores candidate edits in closed form from four truth-table buckets, and consolidates edits on a fixed holdout split. Using scalar loss 
    
[^205]: 潜意识学习在MNIST自编码器中留下可追踪的表示

    Subliminal Learning Leaves Traceable Representations in MNIST Autoencoders

    [https://arxiv.org/abs/2612.23168](https://arxiv.org/abs/2612.23168)

    本研究利用梯度路由技术证明，在MNIST自编码器的辅助logit蒸馏中，学生模型会在编码器表示中潜意识地习得教师模型特有的表示与重建相关信息，表明机制层面的表示特质也能通过潜意识学习传递并留下可追踪痕迹。

    

    知识蒸馏是一种被广泛采用的技术，它使我们能够从部署成本高昂的教师模型中高效地生产出更便宜但能力相当的学生模型。然而，这会引发一种副作用：通过一种被称为“潜意识学习”（subliminal learning）的现象，学生模型会继承教师模型中并非蒸馏预期目标的特质。在这篇简短的技术笔记中，我们研究了与先前工作类似的辅助logit蒸馏设置下的潜意识学习现象。利用梯度路由技术，我们证明在MNIST自编码器中，仅在随机噪声输入上模仿辅助logit进行训练的学生模型，会在其编码器表示中潜意识地获取与重建相关的信息以及教师模型特有的表示。先前的工作通过分类器性能证明了行为特质的传递，而我们的结果表明，机制层面的表示特质也会被传递；此外，我们还证明了……（摘要在此处截断）

    arXiv:2612.23168v1 Announce Type: new  Abstract: Knowledge distillation is a widely adopted technique that allows us to efficiently produce cheaper but capable student models from expensive-to-deploy teacher models. However, this can induce a side effect where the student inherits traits from the teacher that were not the intended objective of the distillation, through a phenomenon called subliminal learning. In this short note, we study an auxiliary-logit distillation setup of subliminal learning, similar to prior studies. Using gradient routing, we demonstrate that in an MNIST autoencoder, a student trained only to imitate auxiliary logits on random noise inputs subliminally acquires reconstruction-relevant information and teacher-specific representation in its encoder representation. Where prior work demonstrates transfer of behavioral traits via classifier performance, our result shows that a mechanistic representation trait is also transmitted and furthermore, we demonstrate that 
    
[^206]: 漂移检测工具的统一分类法与系统性分析

    A Unified Taxonomy and Systematic Analysis of Drift Detection Tools

    [https://arxiv.org/abs/2612.23108](https://arxiv.org/abs/2612.23108)

    本文提出了漂移检测方法的统一多维分类法，并系统分析了七个开源工具中的105个检测器，揭示了同名方法在实现细节上的差异可能导致漂移判定结果不一致。

    

    当生产环境中传入的数据与训练数据不一致时，机器学习模型可能会失去准确性。尽管已有许多开源工具可以检测此类漂移，但它们往往使用不一致的术语并实现不同的方法。本文提出了一个多维度的漂移检测方法分类法，涵盖检测目标（协变量漂移 $P(X)$、先验漂移 $P(y)$ 以及概念漂移 $P(y \mid X)$）、监控要求、算法族、数据兼容性和执行特性。我们将该分类法应用于七个开源工具：River、Frouros、Alibi Detect、Evidently、NannyML、Deepchecks 和 popmon，将 105 个检测器映射到 59 种不同的方法上。我们还考察了这些工具的接口、集成选项、许可证和维护情况。我们的分析表明，名称相同的方法在维度、归一化和决策规则上可能存在差异，使得漂移判定结果依赖于被监控的信号和配置。

    arXiv:2612.23108v1 Announce Type: cross  Abstract: Machine learning models can lose accuracy in production when incoming data differs from training data. Although many open-source tools detect such drift, they often use inconsistent terminology and implement different methods. This paper proposes a multidimensional taxonomy of drift detection methods covering detection targets (covariate drift $P(X)$, prior drift $P(y)$, and concept drift $P(y \mid X)$), monitoring requirements, algorithmic families, data compatibility, and execution characteristics.   We apply the taxonomy to seven open-source tools: River, Frouros, Alibi Detect, Evidently, NannyML, Deepchecks, and popmon, mapping 105 detectors across 59 distinct methods. We also examine their interfaces, integration options, licensing, and maintenance. Our analysis reveals that methods sharing the same name may differ in dimensionality, normalisation, and decision rules, making drift verdicts dependent on the monitored signal, config
    
[^207]: 换作任何系统它也会这么说吗？交换测试揭露LLM威胁建模评估中的“通用得分”虚高问题

    Would It Say That About Any System? Swap Tests Expose Generic Credit in LLM Threat-Model Evaluation

    [https://arxiv.org/abs/2612.23106](https://arxiv.org/abs/2612.23106)

    该研究通过交换测试等三种低成本对照方法，揭露了LLM威胁建模评估中的覆盖率指标会把“适用于任何系统”的通用威胁计入得分，从而无法区分真正针对特定系统的威胁模型，导致评估结果虚高。

    

    LLM威胁建模工具通常以覆盖率评分：即由LLM裁判判定模型复现专家威胁清单中的多大比例。然而，覆盖率无法区分针对本系统编写的威胁模型与适用于任何系统的威胁模型。我们在现有基准ACSE-Eval上添加了三种低成本对照：交换测试，即用另一个系统的专家清单为每个输出评分；一份包含20条通用STRIDE云威胁的固定清单，并像对待模型一样对其评分；以及两个无模型的组件模板，将预设威胁附加到系统自身的组件上。宽松覆盖率（我们对常见做法的近似）无法可靠地将该清单与九个前沿及开放权重模型区分开：一个裁判将其在十个中排第一，另一个排第八。在严格且组件感知的裁判下（该裁判经近似命中诱饵验证，并与裁定后的人工标签具有中等一致性，kappa为0.44-0.57），每个模型的交换折扣特异性都超过……（原文摘要在此处截断）

    arXiv:2612.23106v1 Announce Type: cross  Abstract: LLM threat-modelling tools are usually scored by coverage: the fraction of an expert's threat list that the model reproduces, as decided by an LLM judge. Coverage cannot tell a threat model written for this system from one that would fit any system. We add three cheap controls to an existing benchmark, ACSE-Eval: a swap test, which scores each output against a different system's expert list; a fixed checklist of 20 generic STRIDE cloud threats, scored like a model; and two model-free component templates that attach canned threats to the system's own components. Lenient coverage, our approximation of common practice, does not reliably separate the checklist from nine frontier and open-weight models: one judge ranks it first of ten, another eighth. Under a strict, component-aware judge, validated on near-miss decoys and in moderate agreement with adjudicated human labels (kappa 0.44-0.57), every model's swap-discounted specificity beats 
    
[^208]: 基于拓扑感知残差注意力的大语言模型图计算求解器

    Large Language Models as Graph Computational Solvers via Topology-aware Residual Attention

    [https://arxiv.org/abs/2612.23088](https://arxiv.org/abs/2612.23088)

    提出TRACER后训练框架，通过在输入（置换不变图编码）、表示（拓扑感知残差注意力）和解码三个耦合层面修正Transformer内部的失配问题，将大语言模型转变为可靠的原生图计算求解器。

    

    大语言模型（LLM）日益成为通用推理引擎，但在输入离散、具有置换等价性且蕴含算法结构的图计算任务上仍然表现不可靠。我们提出TRACER，一个将大语言模型转变为原生图计算求解器的后训练框架。我们的核心论点是：图计算的失败源于Transformer计算内部自身的失配——词元顺序掩盖了图的对称性，自注意力偏向文本邻近性而非图拓扑结构，自回归解码对算法执行轨迹的约束较弱。TRACER在三个相互耦合的层面上应对这些挑战。在输入层面，我们引入置换不变的图编码，促使大语言模型将图的不同序列化变体映射到共享的内部图表示，从而保留图的对称性。在表示层面，我们增强了自注意力机制（原文在此处截断）。

    arXiv:2612.23088v1 Announce Type: cross  Abstract: Large language models (LLMs) increasingly serve as general-purpose reasoning engines, yet they remain unreliable on graph computation tasks whose inputs are discrete, permutation-equivalent, and algorithmic. We propose TRACER, a post-training framework that turns LLMs into native graph computational solvers. Our central thesis is that graph computation failures arise from mismatches within the Transformer computation itself: token order obscures graph symmetries, self-attention is biased toward textual proximity instead of graph topology, and autoregressive decoding weakly constrains algorithmic traces. TRACER addresses these challenges at three coupled levels. At the input level, we introduce permutation-invariant graph encoding, which encourages the LLM to map different serialization variants of a graph to a shared internal graph representation, thereby preserving graph symmetries. At the representation level, we enhance self-attenti
    
[^209]: 面向低计算量大语言模型权重压缩的非对称二维变换编码自编码器

    Asymmetric 2D Transform-Coding Autoencoders for Low-Compute LLM Weight Compression

    [https://arxiv.org/abs/2612.23087](https://arxiv.org/abs/2612.23087)

    提出2D-TCAE——一种跨LLM所有目标线性层共享的非对称二维变换编码自编码器，通过解决连续降维瓶颈的信噪比上限和标准卷积编解码器反量化开销过高两大问题，实现低计算量的大语言模型权重压缩。

    

    使用学习型自编码器压缩大语言模型（LLM）的权重，有望用一个微型的共享编解码器取代逐层码本或繁重的矩阵分解。然而，我们识别出限制朴素权重自编码器的两大障碍：(1) 连续的降维瓶颈（FP16下2倍潜在维度缩减）会触及信息论上约3.01 dB信噪比（SNR）上限，因为训练后的LLM权重瓦片在局部接近白噪声，而不像自然图像那样具有低通特性；(2) 标准的Conv2d/ConvTranspose2d编解码器在重建每个权重时需要数百次乘累加运算（MACs），使得反量化的成本远高于MXFP6等微缩放格式。我们提出2D-TCAE（二维变换编码自编码器），这是一种非对称的单编解码器架构，可在LLM的所有目标线性层之间共享。离线阶段，一个深度可分离的二维卷积编码器（每权重98.5次MAC）预测残差输……

    arXiv:2612.23087v1 Announce Type: new  Abstract: Compressing the weights of Large Language Models (LLMs) with learned autoencoders promises a single tiny shared codec instead of per-layer codebooks or heavy matrix factorizations. However, we identify two barriers that limit naive weight autoencoders: (1) continuous dimensionality-reducing bottlenecks (2x latent reduction in FP16) hit an information-theoretic approx 3.01 dB Signal-to-Noise Ratio (SNR) ceiling because trained LLM weight tiles are locally near-white rather than low-pass like natural images; and (2) standard Conv2d/ConvTranspose2d codecs require hundreds of multiply-accumulate operations (MACs) per reconstructed weight, making dequantization far costlier than microscaling formats such as MXFP6.   We propose 2D-TCAE (2D Transform-Coding Autoencoder), an asymmetric single-codec architecture shared across all target linear layers of an LLM. Offline, a depthwise-separable 2D Conv encoder (98.5 MACs/weight) predicts residual ou
    
[^210]: 量化之后，权重编辑器还能识别它的目标吗？

    Can a weight editor still identify its target after quantization?

    [https://arxiv.org/abs/2612.23086](https://arxiv.org/abs/2612.23086)

    该论文证明：将编辑目标计数编码进现有单一投影后，秩一扰动可在保持模型全部输出 logits 不变的前提下，使权重编辑器在量化（四比特舍入）后仍能识别并恢复其编辑目标，并在 Qwen2.5-3B-Instruct 与 SmolLM2-135M-Instruct 上得到验证。

    

    语言模型在压缩后可以保留所有被测试过的答案，却可能丢失某个特定编辑器判断“该更新谁”所需的信息。我们研究那种通过先前的指派来识别某位员工的修正操作；一次有效的移动要求恰好存在唯一持有者。我们将站点计数编码进一个现有的单一投影中，并证明在张成条件下，秩一扰动可以在保持固定转录中所有 logits 不变的同时改变推断出的计数。我们推导出一个整数唯一性检验，以及一个在存储期间将计数响应集中于单一列的最坏情况紧致界限。在 48 个新面板上，直接读出让 Qwen2.5-3B-Instruct 在四比特舍入后恢复了全部决策三元组；在 SmolLM2-135M-Instruct 上，同一读出在稠密探针下无法通过任何面板，而在坐标探针下通过了全部 48 个面板。该模型在 29 个面板上对两位移动者也均给出正确回答。在另一项 32 面板的 SmolLM2 实验中，仅存储的 refl…（摘要原文在此处截断）

    arXiv:2612.23086v1 Announce Type: new  Abstract: A language model can keep every tested answer after compression while losing the information a particular editor needs to decide whom to update. We study corrections that identify an employee by a previous assignment. A valid move requires exactly one holder. We encode site counts in a single existing projection and prove that, under a span condition, a rank-one perturbation can change the inferred counts while preserving every logit along fixed transcripts. We derive an integer uniqueness test and a sharp worst-case bound for concentrating the count response into one column during storage. On 48 new panels, a direct readout restores all decision triples for Qwen2.5-3B-Instruct after four-bit rounding. On SmolLM2-135M-Instruct, the same readout passes no panel with a dense probe and all 48 with a coordinate probe. The model also answers correctly for both movers on 29 panels. In a separate 32-panel SmolLM2 experiment, a storage-only refl
    
[^211]: 无生成推理：基于冻结决策模型与符号控制器的约束求解

    Reasoning Without Generation: Constraint Solving with a Frozen Decision Model and a Symbolic Controller

    [https://arxiv.org/abs/2612.23085](https://arxiv.org/abs/2612.23085)

    该论文提出一种无需文本生成的推理框架，由冻结的4B决策模型提供校准判断、符号控制器负责状态管理与查询调度，成功解决了15/60个数独谜题，而传统生成式推理模型（如Qwen3-4B）则完全失败。

    

    大多数语言模型推理方法都是让模型生成文本。我们探究一个冻结的4B决策模型——它仅返回针对调用方所提供选项的校准概率分布、不生成任何文本——能在多大程度上解决多步骤约束问题。一个符号控制器负责维护状态、调度查询、锁定与擦除答案，但从不检查约束或移除选项；所有判断均来自模型本身。控制器确实会复述每个数独单元所包含的数字，而大部分性能提升依赖于这些单元列表。逐次求解的校准消除了标签先验，而置信度排序解码（借鉴掩码扩散模型的自适应去掩码调度）则锁定最有把握的答案并重新询问。在60个留出的9×9数独谜题上，该方法解决了15/60（95%置信区间16-37%），而单次预测方法以及在16k token预算下的Qwen3-4B推理模型（其大多数推理链都耗尽了预算）均未能解决任何谜题。

    arXiv:2612.23085v1 Announce Type: new  Abstract: Most language-model reasoning methods have the model write. We ask how far a frozen 4B decision model, which returns only a calibrated distribution over caller-supplied options and generates no text, can solve multi-step constraint problems. A symbolic controller owns the state, schedules queries, and locks and erases answers, but never checks a constraint or removes an option; every judgment comes from the model. It does restate the digits each Sudoku unit contains, and much of the gain depends on these unit lists. Per-solve calibration removes a label prior, and confidence-ordered decoding, masked diffusion's adaptive unmasking schedule, locks the surest answers and re-asks. On 60 held-out 9$\times$9 puzzles this solves 15/60 (95% CI 16-37%), while one-shot prediction and Qwen3-4B reasoning under a 16k-token budget, which most of its chains exhaust, solve none. The model made no errors on locked cells whose digit can be read off the un
    
[^212]: 通过非对称双扫描建模将序列读取与目标选择性潜在递归解耦

    Decoupling Sequence Reading from Target-Selective Latent Recurrence via Asymmetric Two-Sweep Modelin

    [https://arxiv.org/abs/2612.23081](https://arxiv.org/abs/2612.23081)

    提出非对称双扫描架构ATSA，通过将线性时间的全序列读取与仅针对目标token的选择性潜在递归精炼解耦，突破了传统自回归模型中记忆与计算对称扩展的瓶颈。

    

    标准自回归模型将上下文读取与目标计算绑定在一个统一的堆栈中，迫使内存/计算在长历史与预测边界上对称扩展。同质的循环Transformer通过权重复用放松了固定深度的限制，但需要重复进行全序列遍历并覆盖共享的残差工作空间。我们提出非对称双扫描架构（ATSA），这是一种与骨干网络无关的范式，将线性时间读取与独占式前缀维护同目标选择性的潜在精炼相分离。第一遍扫描通过线性时间循环编码器、在共享程序库上进行的密集潜在扫描以及独占式FP32前缀内存，对所有N个token仅处理一次；第二遍扫描仅收集M<（摘要在此处截断）

    arXiv:2612.23081v1 Announce Type: new  Abstract: Standard autoregressive models tie context reading and target computation in one uniform stack, forcing memory/compute to scale symmetrically over long histories and prediction frontiers. Homogeneous looped Transformers relax fixed depth via weight reuse but repeat full-sequence passes and overwrite shared residual workspace. We introduce Asymmetric Two-Sweep Architecture (ATSA), a backbone-agnostic paradigm separating linear-time reading and exclusive prefix maintenance from target-selective latent refinement. Pass 1 processes all N tokens once via a linear-time recurrent encoder, a dense latent sweep over a shared procedure library, and exclusive FP32 prefix memory; Pass 2 gathers only M<
    
[^213]: 直接偏好优化中的长度反馈与样本排序反转

    Length Feedback and Reversed Sample Rankings in Direct Preference Optimization

    [https://arxiv.org/abs/2612.23080](https://arxiv.org/abs/2612.23080)

    该研究揭示了在含标签噪声的DPO训练中，元学习器的自适应权重会反常地偏向被翻转的偏好对（样本排序反转），并提出Dr.DPO方法，通过引入基于长度的负反馈分量来逆转这种排序、抑制过度追求简洁的偏差。

    

    arXiv:2612.23080v1 公告类型： new 摘要： 即使输入本身能够区分被翻转的偏好对与完整的偏好对，元学习器仍可能给翻转对分配更高的权重。我们在注入标签噪声的摘要任务直接偏好优化（DPO）中观察到了这种反转现象。在观测标签偏向较短摘要的偏好对中，提供给双网络模型的隐式奖励边界将完整对排在翻转对之上（AUC为0.739），而学习到的权重却仅得到0.261。有监督的外部损失可能会奖励这种反转：当它偏向较短回复时，与当前策略冲突的翻转标签会对简洁性产生特别强的推动作用。相比之下，在Dr.DPO中，长度分量可以反转基于输入边界的样本排序。我们沿长度坐标推导出一个负反馈定律，并量化了自适应权重如何对其进行衰减。在Llama 2 7B、含30%标签噪声的实验中，从加权得分（SDR）中移除拟合的长度分量会使……（原文摘要在此处截断）

    arXiv:2612.23080v1 Announce Type: new  Abstract: Even when its inputs distinguish flipped from intact preference pairs, a meta-learner may assign more weight to the flips. We observe this reversal in direct preference optimization (DPO) for summarization under injected label noise. Among pairs whose observed labels favor the shorter summary, the implicit reward margin supplied to a two-network model ranks intact pairs above flips with an AUC of 0.739, whereas the learned weights yield only 0.261. A supervised outer loss can reward this reversal: when it favors shorter responses, a flipped label that conflicts with the policy can exert a particularly strong push toward brevity. In Dr.DPO, by contrast, a length component can reverse the input-margin ranking. We derive a negative-feedback law along the length coordinate and quantify how adaptive weights attenuate it. In Llama 2 7B experiments with 30% label noise, removing the fitted length component from the weighting score (SDR) raises 
    
[^214]: 基于生成式数据合成的一次性协作学习

    One-Shot Collaborative Learning via Generative Data Synthesis

    [https://arxiv.org/abs/2612.23079](https://arxiv.org/abs/2612.23079)

    该论文提出了一种通信高效的一次性协作学习方法，让各客户端仅上传本地训练的参数化生成器，使服务器能够基于本地数据分布表示合成训练样本并执行下游学习，从而在缓解通信开销的同时克服了现有方法对数据异构性敏感的问题。

    

    深度学习需要大量的训练数据，这些数据通常分布在边缘设备、物联网传感器以及其他数据生成或收集客户端上。为了缓解与重复上传数据或模型相关的大量通信开销，一次性协作学习（CL）已成为一种有前景的范式。现有的一次性CL方法通常上传本地训练的模型或本地预测器以供服务器端聚合，这可能存在本地数据表示不足或对数据异构性高度敏感的问题。在这项工作中，我们论证了本地数据分布的表示可以为服务器提供足够的信息来合成训练样本并执行下游学习。基于此，我们提出了一种通信高效的一次性CL方法，其中每个客户端上传本地训练的参数化生成器，服务器选择性地合成……（摘要在此处截断）

    arXiv:2612.23079v1 Announce Type: new  Abstract: Deep learning requires large volumes of training data, which are often distributively acquired across edge devices, IoT sensors, and other data-generating or collecting clients. To alleviate the substantial communication overhead associated with repeated data or model uploading, one-shot collaborative learning (CL) has emerged as a promising paradigm. Existing one-shot CL methods typically upload either locally trained models or local predictors for server-side aggregation, which may suffer from insufficient representation of local data or high sensitivity to data heterogeneity. In this work, we argue that representations of local data distributions can provide sufficient information for the server to synthesize training samples and perform downstream learning. Motivated by this, we propose a communication-efficient one-shot CL approach in which each client uploads a locally trained parametric generator, and the server selectively synthe
    
[^215]: GaussW：基于权重分布的逐权重步长动量优化器

    GaussW: Momentum with Per-Weight Step Sizes from the Weight Distribution

    [https://arxiv.org/abs/2612.23077](https://arxiv.org/abs/2612.23077)

    GaussW 提出了一种利用权重在张量中自身位置（z 分数）通过高斯函数调节逐权重步长的动量优化器，虽然探索性实验显示其验证损失优于 AdamW，但预先设定的严格确认实验未能证实其相对 AdamW 的优势（不过在三项任务上均稳定优于动量 SGD）。

    

    自适应优化器通常根据梯度二阶矩估计来设定每个权重的步长。我们研究了一种不同的信号：权重自身在其张量中的位置。GaussW 仅维护单个动量缓冲区，按张量或按行将动量归一化为单位均方根，并将每个坐标的步长乘以权重 z 分数的高斯函数 exp(-z²/2τ²)，且该乘子仅作用于使权重远离张量均值的步长。若去掉高斯乘子，该方法退化为归一化动量 SGD，这提供了一个直接的消融实验。在探索性实验中，GaussW 在一个小型字符级 GPT 上达到了比调优后的 AdamW 更低的验证损失（1.448 对 1.496）。然而，一项预先设定的确认实验（设置基于留出数据选定，并使用 8 个全新随机种子）未能重现这一优势：与 AdamW 的配对差值的 95% 置信区间在 GPT、CIFAR-10 和 SST-2 上均包含零，而 GaussW 在这三项任务上均优于带动量的 SGD，并保留了 Adam 的一半（性能/特性）。

    arXiv:2612.23077v1 Announce Type: new  Abstract: Adaptive optimizers set each weight's step size from a second-moment estimate of its gradient. We study a different signal: the weight's own position in its tensor. GaussW keeps a single momentum buffer, normalises the momentum to unit root-mean-square per tensor or per row, and multiplies each coordinate's step by a Gaussian of the weight's z-score, exp(-z^2/2tau^2), applied only to steps that move the weight away from the tensor mean. Without the Gaussian it reduces to normalised momentum SGD, which gives a direct ablation. In exploratory runs, GaussW reaches a lower validation loss than tuned AdamW on a small character-level GPT (1.448 against 1.496). A confirmation fixed in advance, with settings chosen on held-out data and 8 fresh seeds, does not reproduce an advantage: the 95% intervals of the paired difference to AdamW include zero on GPT, CIFAR-10 and SST-2, while GaussW beats SGD with momentum on all three and keeps half of Adam
    
[^216]: 面向自回归Transformer的深度潜在状态传播

    Deep Latent State Propagation for Autoregressive Transformers

    [https://arxiv.org/abs/2612.23076](https://arxiv.org/abs/2612.23076)

    DLSP让连续潜在状态在自回归Transformer中跨token直接传递，在不增加解码计算成本的情况下将预训练困惑度降低10.5%-12.4%、零样本准确率最高提升1.28个百分点，并通过Neumann反向求解器或精确BPTT实现高效训练。

    

    我们提出了深度潜在状态传播（DLSP），这是一种宽度加倍的前奏-核心-尾声（Prelude-Core-Coda）结构自回归Transformer，它在因果自注意力机制之外，将一个连续的潜在状态直接从一个token输出端附近传递到下一个token输入端附近。为了在不扭曲其顺序前向轨迹的前提下训练DLSP，我们在3500万和1.25亿参数模型（均于200亿token上训练）上，将并行W项Neumann反向求解器（Neumann-4）与批量精确逆时BPTT基线（Reverse-BPTT）和相同的无状态对照组（NoState）进行了比较。携带潜在状态可将预训练困惑度降低10.5%-12.4%，该增益在指令微调后依然保持，并在不增加每token解码计算量的情况下，将1.25亿参数模型的零样本准确率最多提升+1.28个百分点，代价是更慢的提示预填充和每步训练。在初始恒定学习率预训练阶段，更高的token效率抵消了求解器的开销，所需的总训练FLOPs减少13%。

    arXiv:2612.23076v1 Announce Type: new  Abstract: We introduce Deep Latent State Propagation (DLSP), a doubled-width Prelude-Core-Coda autoregressive Transformer that passes a continuous latent state directly from near the output of one token to near the input of the next alongside causal self-attention. To train DLSP without distorting its sequential forward trajectory, we compare a parallel W-term Neumann backward solver (Neumann-4) and a batched exact reverse-time BPTT baseline (Reverse-BPTT) against an identical stateless control (NoState) across 35M and 125M models trained on 20B tokens. Carrying a latent state lowers pretraining perplexity by 10.5%-12.4%, carries that gain through instruction tuning, and improves 125M zero-shot accuracy by up to +1.28 pp at no additional per-token decode compute, at the cost of slower prompt prefill and per-step training. During initial constant-LR pretraining, higher token efficiency offsets solver overhead, requiring 13% fewer total training FLO
    
[^217]: 面向移动端拼音输入的亚毫秒级因果Transformer重排序

    Sub-Millisecond Causal Transformer Reranking for Mobile Pinyin Input

    [https://arxiv.org/abs/2612.23074](https://arxiv.org/abs/2612.23074)

    该论文提出了一种基于C++17和ARM NEON的轻量级因果Transformer重排序器，通过log Z回归头替代全词表softmax、跨按键持久化KV状态以及将有界候选前缀树合并为单次INT8 GEMM计算，实现了移动端拼音输入每按键仅0.14毫秒中位延迟且神经堆内存仅338 KiB的高效部署。

    

    因果字符语言模型在解决拼音和九键T9输入中的同音字歧义问题上远优于n-gram回退表，但它们难以部署到移动键盘扩展中：通用神经运行时会分配数十兆字节的脏堆内存，而且在拥有10^4个字符的词表上对K个多字符候选进行打分时，大约一半时间消耗在输出softmax上，其余时间则用于对共享前缀重复进行投影计算。我们描述了一个基于只读mmap权重的独立C++17与ARM NEON重排序器，它以每按键0.14毫秒的中位延迟（端到端0.29毫秒）对候选池进行打分，仅使用338 KiB的神经堆内存。一个小型的log Z回归头用每字符一次量化行点积取代了覆盖整个词表的softmax；已提交的左上下文KV状态在按键之间持久保存；候选前缀则折叠成一个有界广度优先树，通过单次INT8 GEMM调用进行评估。（注：原文摘要在此处被截断）

    arXiv:2612.23074v1 Announce Type: cross  Abstract: Causal character language models resolve homophone ambiguity in Pinyin and 9-key T9 input much better than $n$-gram backoff tables, but they are difficult to deploy inside a mobile keyboard extension: general-purpose neural runtimes allocate tens of megabytes of dirty heap, and scoring $K$ multi-character candidates over a $10^4$-character vocabulary spends roughly half its time in the output softmax and the rest repeating projections over shared prefixes. We describe a standalone C++17 and ARM NEON reranker over read-only mmap weights that scores candidate pools in 0.14 ms median per-keystroke latency (0.29 ms end-to-end) using 338 KiB of neural heap. A small $\log Z$ regression head replaces the vocabulary-wide softmax with one quantized row dot product per character, while committed left-context KV states persist across keystrokes and candidate prefixes fold into a bounded breadth-first tree evaluated in one INT8 GEMM call. On a con
    
[^218]: H2MTP：基于预测路由对比的分层双曲学习轨迹预测

    H2MTP: Hierarchical Hyperbolic Learning with Predictive Route Contrast for Trajectory Prediction

    [https://arxiv.org/abs/2612.23073](https://arxiv.org/abs/2612.23073)

    提出H2MTP双几何框架，通过分层双曲学习建模多尺度网格间严格的父子包含关系，并结合预测路由对比来区分共享通道后分岔的轨迹，从而提升稀疏观测下的轨迹预测性能。

    

    从GPS轨迹预测未来轨迹是智能路径规划、车队调度和交通控制的基础。然而，现实世界的城市出行观测在空间上分布高度不均：主干道采样密集，而住宅街道和不常出现的转弯处观测稀少。单分辨率编码器面临粒度上的权衡：细粒度网格能捕捉街道级细节，但在数据稀疏时产生不可靠的估计；粗粒度网格虽能稳定估计，却以掩盖局部路线差异为代价。现有的多尺度方法要么并行处理各分辨率，要么通过扁平拼接进行合并，忽略了区域、街区和局部网格之间严格的父子包含关系，并且难以区分那些在分岔前共享同一通道的轨迹。我们提出了面向多尺度轨迹预测的分层双曲学习框架（H2MTP），这是一个双几何框架，将每个（原文摘要在此处截断）

    arXiv:2612.23073v1 Announce Type: cross  Abstract: Predicting future trajectories from GPS traces underpins intelligent routing, fleet dispatch, and traffic control. Real-world urban mobility observations, however, are highly unevenly distributed in space: major arterials are densely sampled, whereas residential streets and infrequent turns have few observations. Single-resolution encoders face a granularity tradeoff: fine grids capture street-level detail but yield unreliable estimates under sparsity, while coarse grids stabilize estimation at the cost of obscuring local route distinctions. Existing multi-scale methods process resolutions in parallel or merge them via flat concatenation, overlooking strict parent-child containment among regional, neighborhood, and local grids and struggling to separate trajectories that share a corridor before diverging. We propose Hierarchical Hyperbolic Learning for Multi-Scale Trajectory Prediction (H2MTP), a dual-geometry framework aligning each m
    
[^219]: 用于目标网络塑形的滞后-方差准则：从线性评论家-目标动力学到深度强化学习

    A lag-variance criterion for target network shaping: From linear critic-target dynamics to deep reinforcement learning

    [https://arxiv.org/abs/2612.23064](https://arxiv.org/abs/2612.23064)

    该论文提出了一种滞后-方差准则及滤波超前-滞后（FLL）目标网络更新方法，通过解析增益定律在跟踪滞后与扰动传递之间实现最优权衡，从而改进深度强化学习中目标网络的塑形。

    

    目标网络用于稳定自举（bootstrapped）强化学习，但标准的指数移动平均（EMA）更新仅使用单一速率来同时控制跟踪滞后和扰动传递。我们研究了具有显式超前增益的滤波超前-滞后（FLL）族，并提出了一个结合漂移跟踪误差与扰动传递的滞后-方差准则。对于正弦漂移，该目标函数在非退化条件下是严格凸的。对于具有非直流（DC）功率的固定频谱形状，我们推导出一个包含三种状态的分析增益定律：弱扰动下的最大可容许超前、中等扰动水平下的内部增益，以及扰动占主导时的基础EMA。我们还推导了白噪声扰动下的显式系数。随后，我们通过耦合线性分析、无学习反馈的分离回放以及校准的双延迟深度确定性策略梯度（TD3）干预来评估这些预测。

    arXiv:2612.23064v1 Announce Type: cross  Abstract: Target networks stabilize bootstrapped reinforcement learning, but standard exponential moving average (EMA) updates use a single rate to control both tracking lag and disturbance transmission. We study a filtered lead-lag (FLL) family with an explicit lead gain and formulate a lag-variance criterion combining drift tracking error with disturbance transmission. For sinusoidal drift, the objective is strictly convex under nondegenerate conditions. For fixed spectral shapes with power away from DC, we derive an analytical gain law with three regimes: maximum admissible lead under weak disturbance, an interior gain at intermediate levels, and the base EMA when disturbance dominates. We also derive explicit coefficients for white disturbances. Then we evaluate these predictions using coupled linear analysis, detached replay without learning feedback, and calibrated twin delayed deep deterministic policy gradient (TD3) interventions. An ora
    
[^220]: 基于自由文本预测患者报告结局量表（PROMs）评分的人工智能：基于EuroQol-5D-3L与Transformer模型的概念验证研究

    Artificial Intelligence for Predicting Patient Reported Outcome Measures (PROMs) Scores from Free Text: A Proof-of-Concept Study with the EuroQol-5D-3L and Transformer Models

    [https://arxiv.org/abs/2612.23052](https://arxiv.org/abs/2612.23052)

    该概念验证研究表明，经微调的Transformer模型（BERT、BioBERT、DistilBERT）能够从患者的自由文本叙述中预测EQ-5D-3L评分，并系统考察了样本量、叙述长度和数据增强对预测性能的影响。

    

    背景：患者报告结局量表（PROMs）通常使用标准化问卷，可能无法捕捉个体的健康体验。自然语言处理为从患者的自由文本叙述中预测PROM评分提供了机会，但其可行性和数据需求仍不确定。目的：评估基于Transformer的模型从患者叙述文本中预测EQ-5D-3L评分的能力，并考察样本量、叙述长度和数据增强的影响。方法：这项概念验证研究使用了覆盖全部243种EQ-5D-3L健康状态的合成患者叙述文本，对BERT、BioBERT和DistilBERT进行回归任务的微调，样本量为100-850条，叙述长度为100-1000词，并采用不同的数据增强条件。性能评估采用五折交叉验证以及由ChatGPT和DeepSeek生成的额外数据集。结果：所有模型均能预测EQ-5D-3L评分……（摘要在此处截断）

    arXiv:2612.23052v1 Announce Type: cross  Abstract: Background: Patient-reported outcome measures (PROMs) typically use standardized questionnaires that may not capture individual health experiences. Natural language processing offers opportunities to predict PROM scores from free-text patient narratives, but feasibility and data requirements remain uncertain. Objective: To evaluate transformer-based models for predicting EQ-5D-3L scores from patient narratives and examine the effects of sample size, narrative length, and data augmentation. Methods: This proof-of-concept study used synthetic patient narratives representing all 243 EQ-5D-3L health states. BERT, BioBERT, and DistilBERT were fine-tuned for regression using sample sizes of 100-850, narrative lengths of 100-1000 words, and different augmentation conditions. Performance was evaluated using fivefold cross-validation and additional datasets generated by ChatGPT and DeepSeek. Results: All models predicted EQ-5D-3L scores across 
    
[^221]: PEG-Bench：针对成本后表现的预测排名审计

    PEG-Bench: Auditing Predictive Rankings Against Post-Cost Performance

    [https://arxiv.org/abs/2612.23048](https://arxiv.org/abs/2612.23048)

    该论文提出PEG-Bench协议，用于审计预测排行榜排名在计入交易成本后的实际表现，发现在所有设置中预测性能领先的LightGBM在成本后表现中未必保持领先，且所有正的领先估计在统计上均不显著。

    

    预测排行榜对预测性能进行排名，但对于涉及成本的决策而言，模型选择还取决于预测如何转化为行动。我们提出了PEG-Bench，这是一种将预测排名与成本后代理表现进行比较的协议，并在保持预测固定的同时评估行动映射。我们研究了来自两种资产和两个交易场所的90天加密货币限价订单簿数据，采用按时间顺序的60/15/15天划分、三个预测时间跨度和两种采样视图。其中一秒视图为主要分析，订单簿耗尽视图为探索性分析。LightGBM在所有六种设置的预测比较中均处于领先地位。在3个基点的成本水平下，得分最高的有效方法在四种设置中发生变化（每种视图各两种），而两种未发生变化的设置得分为负。所有三个正的领先估计值，其日级别的95%置信区间均跨越零。在一秒映射分析中，通过验证集选择的阈值与平滑的组合（原文在此处截断）

    arXiv:2612.23048v1 Announce Type: cross  Abstract: Forecasting leaderboards rank predictive performance, but model selection for cost-bearing decisions also depends on how predictions become actions. We introduce PEG-Bench, a protocol that compares predictive rankings with post-cost proxy performance and evaluates action mappings while holding forecasts fixed. We study 90 days of cryptocurrency limit-order-book data from two assets and two venues, using a chronological 60/15/15-day split, three forecast horizons, and two sampling views. The one-second view is primary; the book-depletion view is exploratory. LightGBM leads the predictive comparisons in all six settings. At 3 bps, the highest-scoring active method changes in four settings (two in each view) and the two unchanged settings have negative scores. All three positive leading estimates have day-level 95% intervals spanning zero. In the one-second mapping analysis, a validation-selected combination of thresholding and smoothing 
    
[^222]: 金融新闻模型中校准、横截面排序与执行的解耦

    Decoupling Calibration, Cross-Sectional Ranking, and Execution in Financial News Models

    [https://arxiv.org/abs/2612.23047](https://arxiv.org/abs/2612.23047)

    该论文通过在15万余篇金融新闻上评估多个大语言模型，证明概率校准、方向判别与横截面排序盈利能力是三个相互独立的性质——即使模型校准近乎完美但方向判别接近随机，其日度排序信息仍能带来显著的正超额收益。

    

    概率校准、方向判别能力与投资组合表现衡量的是金融新闻模型的不同性质。我们在2019至2023年间覆盖150,623篇新闻文章、103,279个股票交易日和361只股票的数据上，评估了TypeSafe Jev (jev-1.13.0)、GPT-5.6-sol、DeepSeek-V4.1-flash以及语言化表述的Qwen3-8B，并记录了这些性质在各模型和样本之间的经验性分离。较低的预期校准误差（ECE，GPT为0.0113，DeepSeek为0.0151）伴随着集中于0.5附近的概率输出。在另一个标题匹配样本上，AUC估计值接近0.5，其置信区间包含随机水平。转向日度横截面排序后则显现出正向的排序信息和正的六因子调整后alpha：GPT的日度Rank IC达到0.0204，DeepSeek达到0.0241。在五个Fama-French因子加动量因子调整以及每天固定扣除10个基点交易成本的条件下，多空价差……

    arXiv:2612.23047v1 Announce Type: cross  Abstract: Probability calibration, directional discrimination, and portfolio performance measure different properties of financial news models. Evaluating TypeSafe Jev (jev-1.13.0), GPT-5.6-sol, DeepSeek-V4.1-flash, and verbalized Qwen3-8B across 150,623 news articles, 103,279 ticker-days, and 361 equities over 2019-2023, we document their empirical separation across the evaluated models and samples. Low expected calibration error (ECE), 0.0113 for GPT and 0.0151 for DeepSeek, accompanies probabilities concentrated near one half. On a separate matched-title sample, AUC estimates are close to 0.5 and their confidence intervals include chance performance. Shifting to daily cross-sectional ranking reveals positive ranking information and positive six-factor-adjusted alpha: daily Rank IC reaches 0.0204 for GPT and 0.0241 for DeepSeek. Under five Fama-French factors and momentum adjustment and a fixed deduction of 10 bps/day, long-short spreads deliv
    
[^223]: 基于深度强化学习的IEEE 802.11bn（Wi-Fi 8）协调TDMA

    Deep Reinforcement Learning Based Coordinated TDMA for IEEE 802.11bn (Wi-Fi 8)

    [https://arxiv.org/abs/2612.23046](https://arxiv.org/abs/2612.23046)

    提出了一种基于内存与计算高效深度强化学习算法的设备端在线学习框架，用于Wi-Fi 8的协调TDMA调度，有效降低视频流量拥塞网络中语音流量的最坏情况延迟。

    

    IEEE 802.11bn提出了多接入点协调（MAPC）技术，以高效支持需要超高可靠性的下一代应用。在这些技术中，协调TDMA（Co-TDMA）因其简单性以及在降低最坏情况延迟方面的有效性而受到关注。然而，其性能取决于在传输机会（TXOP）内如何调度传输。我们提出了一种基于内存和计算高效的深度强化学习（DRL）算法的设备端在线学习框架，用于Co-TDMA调度，并结合了一种可调节延迟与吞吐量权衡的奖励设计。我们证明了所提出的方法能够降低被视频（VI）流量拥塞的网络中语音（VO）流量的最坏情况延迟，并分析了该方法对重叠的传统网络的影响。

    arXiv:2612.23046v1 Announce Type: cross  Abstract: IEEE 802.11bn proposes multi-access point coordination (MAPC) techniques to efficiently support next-generation applications requiring ultra high-reliability. Among these techniques, coordinated TDMA (Co-TDMA) has attracted attention for its simplicity and its effectiveness in reducing worst-case latency. However, the performance depends on how transmissions are scheduled within a transmission opportunity (TXOP). We propose an on-device online learning framework for Co-TDMA scheduling based on a memory- and compute-efficient DRL algorithm, combined with a reward design that regulates the latency-throughput trade-off. We demonstrate that the proposed approach reduces the worst-case latency of voice (VO) traffic in networks congested with video (VI) traffic, and analyze its impact on overlapping legacy networks.
    
[^224]: AME 和 PETRA：一种联邦工程数据编排与基于图纸的参数提取方法

    AME and PETRA: A Method for Federated Engineering Data Orchestration and Drawing-Based Parameter Extraction

    [https://arxiv.org/abs/2612.23045](https://arxiv.org/abs/2612.23045)

    本文提出了 AME 和 PETRA 两种方法：AME 将平台模块封装为模型上下文协议工具并借助命名空间与语义检索实现联邦工程数据的编排遍历，PETRA 则结合检测器提示与视觉-语言推理从工程图纸中提取参数，从而打通查询、缺口报告与文档任务之间的连接。

    

    工程任务可能需要来自多个结构化系统的信息以及源文档中记录的属性。本预印本介绍了 AME——一种用于遍历联邦工程记录的面向方法的架构，以及 PETRA——一种可由类型化的缺失信息报告调用的图纸提取服务。AME 将平台模块表示为模型上下文协议工具，并在模型侧选择之前，利用命名空间和语义检索来缩小工具候选范围。PETRA 将可选的检测器提示与视觉-语言推理相结合，同时保持原始页面图像对模型可用。本文重点关注设计与方法。一个合成的建筑交付演练展示了查询、类型化缺口报告和文档任务之间如何进行连接；选定的图纸示例展示了提取接口。无论是演练还是这些示例，均未确立端到端性能或字段级准确度。

    arXiv:2612.23045v1 Announce Type: cross  Abstract: Engineering tasks may require information from several structured systems as well as attributes found in source documents. This preprint describes AME, a method-oriented architecture for traversing federated engineering records, and PETRA, a drawing-extraction service that can be invoked from a typed report of missing information. AME represents platform modules as Model Context Protocol tools and uses namespace and semantic retrieval to narrow tool candidates before model-side selection. PETRA combines an optional detector hint with vision-language reasoning while keeping the original page image available to the model. The paper focuses on design and method. A synthetic building-handover walkthrough illustrates how a query, a typed gap report and a document task can be connected; selected drawing examples illustrate the extraction interface. Neither the walkthrough nor those examples establish end-to-end performance, field-level accur
    
[^225]: MPMMine 排行榜：一个用于数学规划模型挖掘算法系统化评估的平台

    MPMMine Leaderboard: a platform for systematic evaluation of Mathematical Programming model mining algorithms

    [https://arxiv.org/abs/2612.23039](https://arxiv.org/abs/2612.23039)

    本文提出MPMMine排行榜平台，通过容器隔离运行、标准化数据格式转换和统一评估协议，为数学规划模型挖掘算法提供了公平、可复现且有统计学依据的系统化基准评估方案。

    

    从领域知识工件中进行约束获取与数学规划（MP）模型挖掘的相关研究，其报告方式一直难以比较和复现。这是由于缺乏广泛接受的实验协议、使用定制化基准测试、临时性的质量度量、互不兼容的数据格式以及不同的MP模型表示方式所导致的。本文提出了MPMMine排行榜，这是一个基准测试与报告平台，基于共同的实验基础，支持对MP模型发现方法进行公平、可复现且有统计学依据的比较。该平台在隔离容器中运行每个算法，使用轻量级适配器将标准化训练数据映射为实现特定的输入格式，并将挖掘出的MP模型转换回MiniZinc。基准测试来自MPMMine数据集，既可以在本地执行，也可以通过Slurm在分布式集群上执行。评估采用k折交叉验证……

    arXiv:2612.23039v1 Announce Type: cross  Abstract: Constraint Acquisition and Mathematical Programming (MP) model mining from domain knowledge artifacts have been reported in ways that are hard to compare and reproduce. This is due to the absence of broadly accepted experimental protocols, the use of bespoke benchmarks, ad-hoc quality measures, incompatible data formats, and differing MP model representations. This paper presents the MPMMine Leaderboard, a benchmarking and reporting platform that supports fair, reproducible, and statistically grounded comparisons of MP model-discovery approaches based on a common experimental basis. It runs each algorithm inside an isolated container, using a lightweight adapter to map standardized training data into implementation-specific input formats and to translate the mined MP models back into MiniZinc. Benchmarks come from the MPMMine dataset and can be executed either locally or on distributed clusters via Slurm. Evaluation uses k-fold cross v
    
[^226]: 完备价格磁带降低自动做市商（AMM）执行中的决策复杂度

    Completed Price Tapes Reduce Decision Complexity in AMM Execution

    [https://arxiv.org/abs/2612.23034](https://arxiv.org/abs/2612.23034)

    该论文证明，同时覆盖执行与恢复阶段的完备价格磁带相比仅使用实现成本具有严格的Fisher信息优势，从而减少在AMM交易中选择精确有界速率执行计划所需的校准复杂度。

    

    通过自动做市商（AMM）执行交易会使资金池价格发生偏移，而价格的恢复过程会影响后续交易的成本。我们研究完备的价格磁带如何减少为选择精确的有界速率执行计划所需的校准工作量。价格恢复规律属于一个已知的单参数正指数混合分布族。在相同的积分高斯价格噪声下，每次校准过程都会生成一条覆盖执行与恢复阶段的价格磁带及其实现成本。价格对实现成本的贡献是轨迹的加权汇总。对于每个可采纳的校准方案，恢复响应都携带额外的信息，因此在每个观测模型选定其自身最优校准方案之后，该价格磁带仍保持严格的Fisher信息优势。即使实现成本没有额外的独立扰动，这一比较仍然成立。对于正则恢复模型，我们将优化的信息……（原文在此处截断）

    arXiv:2612.23034v1 Announce Type: cross  Abstract: Execution through an automated market maker displaces the pool price, and its recovery affects the cost of later trades. We study how a completed price tape reduces the calibration required to choose an accurate bounded rate execution schedule. The recovery law belongs to a known one parameter family of positive exponential mixtures. Each calibration episode produces a price tape covering execution and recovery, together with its realized cost, under the same integrated Gaussian price noise. The price contribution to realized cost is a weighted summary of the trajectory. The recovery response carries additional information for every admissible calibration schedule, so the tape retains a strict Fisher information advantage after each observation model chooses its own optimal calibration schedule. This comparison holds even when realized cost has no additional independent disturbance. For regular recovery models, we connect optimized inf
    
[^227]: 混合量化：以低精度内存带宽承载高精度大语言模型

    Mixture-of-Quants: Hosting High-Precision LLMs at Low-Precision Memory Bandwidth

    [https://arxiv.org/abs/2612.23031](https://arxiv.org/abs/2612.23031)

    提出MoQ方法，利用4位模型top-2概率间隔作为触发条件，仅在低置信度时用8位权重重新计算token，从而在保持8位模型精度的同时，让绝大多数解码步骤只需读取4位权重，大幅降低内存带宽需求。

    

    向单个用户提供大语言模型服务受内存带宽限制：每生成一个token都需要从内存中读取全部权重。将权重量化为4位可以将8位模型的流量减半，但会明显降低推理质量。我们提出混合量化，其核心观察是：在每个解码步骤中，4位模型的两个最高token概率之差能够指示8位权重是否会产生不同的输出。默认情况下，MoQ以4位解码每个新token；只有当top-2 softmax间隔低于阈值时，才从8位权重重新计算该token。8位权重以4位平面加上4位残差的形式存储，因此存储大小与8位模型相同，但在大多数token上每个权重只需读取4位。在三种27B-31B参数架构以及约300,000个评分位置上，该间隔能够有效预测4位与8位模型输出是否分歧（摘要在此处被截断）。

    arXiv:2612.23031v1 Announce Type: cross  Abstract: Serving a Large Language Model (LLM) to a single user is bound by memory bandwidth: every generated token requires the entire weight set to be read from memory. Quantising weights to 4 bits halves the traffic of an 8-bit model but measurably degrades reasoning. We propose Mixture-of-Quants (MoQ), which exploits the observation that at each decode step the difference between the 4-bit model's two highest token probabilities indicates whether the 8-bit weights would produce a different output. By default, MoQ decodes each new token at 4 bits. Only when the top-2 softmax margin falls below a threshold is the token recomputed from the 8-bit weights. The 8-bit weights are stored as the 4-bit plane plus a 4-bit residual, so the store is the same size as an 8-bit model but only 4 bits per weight are read on the majority of tokens. Across three 27B-31B parameter architectures and $\approx$300,000 scored positions, the margin predicts 4-bit/8-b
    
[^228]: 合成关系先验：用于增强关系基础模型预训练

    Synthetic Relational Priors (SRP) for Enhancing Relational Foundation Model Pretraining

    [https://arxiv.org/abs/2612.23023](https://arxiv.org/abs/2612.23023)

    提出合成关系先验框架，通过联合建模图几何与数据分布——包括异构外键连接、不规则时间动态和信息性缺失——来合成更贴近真实的关系数据库，从而缓解关系基础模型预训练面临的数据瓶颈。

    

    隐私限制使得大规模访问真实世界的关系数据库变得困难，这为关系基础模型的预训练造成了关键的数据瓶颈。虽然像PLUREL这样的合成生成器通过从头构建数据库提供了一种解决方案，但它们对外键连接、时间动态和缺失值的简化处理无法捕捉真实数据集的复杂结构和分布模式。为解决这一问题，我们提出了合成关系先验，这是一个新颖的关系数据库合成框架，能够联合建模图几何结构和数据分布。SRP使用度校正的流行度参数捕捉异构外键连接，通过连续事件时间采样建模不规则的时间动态，并利用混合机制生成信息性缺失。我们的结果证实SRP成功复现了真实世界中的重尾拓扑……

    arXiv:2612.23023v1 Announce Type: cross  Abstract: Privacy restrictions make large-scale access to real-world relational databases difficult, creating a critical data bottleneck for pretraining Relational Foundation Models (RFMs). While synthetic generators like PLUREL offer a workaround by creating databases from scratch, their simplified treatment of foreign-key connectivity, temporal dynamics, and missing values fails to capture the complex structural and distributional patterns of real datasets. To address this, we propose Synthetic Relational Priors (SRP), a novel framework for synthesizing relational databases that jointly models graph geometry and data distributions. SRP captures heterogeneous foreign-key connectivity using degree-corrected popularity parameters, models irregular temporal dynamics through continuous event-time sampling, and generates informative missingness using mixed mechanisms. Our results confirm that SRP successfully replicates real-world heavy-tailed topol
    
[^229]: OPTAgent：从独立求解器到部署感知的求解器生态系统

    OPTAgent: From Standalone Solvers to Deployment-Aware Solver Ecosystems

    [https://arxiv.org/abs/2612.23020](https://arxiv.org/abs/2612.23020)

    OPTAgent是一个利用大语言模型自动合成决策树式求解器选择与配置策略的智能体框架，能够在考虑计算资源约束的情况下为具体问题实例动态匹配合适的优化方法。

    

    数值优化领域的许多研究都是在固定的问题设置下开发和评估单个算法或求解器组件。因此，数值优化的持续进展不断扩大了潜在求解器方法、配置和补充程序的工具箱，这使得确定在特定问题实例上应使用哪种方法变得越来越困难。此外，可用的计算资源为方法选择和配置增加了重要的维度，尤其是在需要利用共享资源在有限时间内解决大量问题时。为应对这一挑战，我们提出了OPTAgent，这是一个智能体策略合成框架，它利用大语言模型（LLM）从优化求解器工具箱中构建方法选择和配置策略。在离线发现阶段，LLM提出并搜索紧凑的决策树策略空间，该策略用于分配计算（资源）……

    arXiv:2612.23020v1 Announce Type: new  Abstract: Much of numerical optimization research develops and evaluates individual algorithms or solver components within fixed problem settings. As a result, continued advances in numerical optimization have steadily expanded the toolbox of potential solver methods, configurations, and complementary procedures. This has made it increasingly difficult to identify which method to use on a particular problem instance. Moreover, available computational resources add an important dimension to method selection and configuration, in particular when many problems must be solved in a limited amount of time using shared resources. To address this challenge, we introduce OPTAgent, an agentic policy-synthesis framework that leverages LLMs to construct method selection and configuration policies from a toolbox of optimization solvers. During offline discovery, an LLM proposes and searches a space of compact decision-tree policies that allocates a computation
    
[^230]: 大语言模型测试时计算的帕累托前沿：令牌预算下的自适应采样与投票

    Pareto Frontier of LLM Test-Time Compute: Adaptive Rollouts and Voting Under Token Budgets

    [https://arxiv.org/abs/2612.23018](https://arxiv.org/abs/2612.23018)

    该论文发现在固定令牌预算下，测试时计算的最优策略不仅是自适应调整每个查询的采样次数，投票规则本身也应随查询自适应选择——常用投票规则可统一为玻尔兹曼加权投票族的特例，从而在成本与准确率的权衡中逼近帕累托前沿。

    

    大语言模型通过生成多次采样并对这些答案进行聚合来提升测试时的准确率。由于生成额外的采样会消耗更多令牌，测试时计算面临根本性的成本-准确率权衡，这自然引出了一个核心问题：在固定的令牌预算下，应如何分配预算以最大化准确率？现有方法通常只针对每个查询自适应地调整采样数量，而保持投票规则固定，即用于将生成的采样聚合为最终答案的规则保持不变。然而，不同的投票规则可能有利于不同的查询，并导致不同的准确率上限，因此我们证明投票规则本身也应当在不同查询之间进行自适应调整。特别地，常用的固定投票规则（如自洽性方法和best-of-$n$）实际上是统一的玻尔兹曼加权投票族的特例，该投票族由标量 $\tau \geq 0$ 参数化。因此，我们构建了一个依赖查询的自适应联合选择方法……（摘要在此处截断）

    arXiv:2612.23018v1 Announce Type: cross  Abstract: Large language models improve test-time accuracy by generating multiple rollouts and aggregating these answers. As generating additional rollouts consumes more tokens, test-time compute faces a fundamental cost-accuracy trade-off, naturally raising the question: given a fixed token budget, how to allocate the budget to maximize accuracy? Existing approaches typically adapt the number of rollouts for each query while keeping the voting rule fixed, i.e., the rule used to aggregate the generated rollouts into a final answer. As different voting rules can favor different queries and induce different accuracy ceilings, we show that the voting rule itself should also adapt across queries. In particular, commonly used fixed voting rules such as self-consistency and best-of-$n$ are special cases of a unified Boltzmann-weighted vote family, parameterized by a scalar $\tau \geq 0$. We therefore formulate an adaptive query-dependent choice of joi
    
[^231]: W3alpha：面向效用驱动的 Web3 推荐与交易回测的新闻到 Alpha 基准

    W3alpha: A News-to-Alpha Benchmark for Utility-Driven Web3 Recommendation and Trading Backtesting

    [https://arxiv.org/abs/2612.23017](https://arxiv.org/abs/2612.23017)

    提出 W3α 基准，首次将 Web3 新闻推荐与量化交易回测相结合，通过下游经济效用而非仅点击率来评估推荐价值。

    

    推荐系统已成为现代新闻平台不可或缺的组成部分，传统上通常以点击率等参与度指标为优化目标（例如微软新闻和今日头条）。随着新闻推荐扩展到 Web3 等专业领域——在这些领域中信息具有高度的时间敏感性和决策导向性——仅凭排序质量已无法完整反映推荐的价值，因此需要对下游经济效用进行补充性评估。为填补这一空白，我们提出了 W3α，一个基于工业级 Web3 信息平台构建的新闻到 Alpha 基准。该基准涵盖四年间人工精选的新闻以及多样化的用户交互，并带有与市场数据对齐的毫秒级精度时间戳。除了标准的推荐基准测试之外，W3α 还提供了一套定量交易评估协议，将推荐的新闻转化为结构化情感上下文，并衡量由此产生的下游效用……

    arXiv:2612.23017v1 Announce Type: cross  Abstract: Recommender systems have become an integral part of modern news platforms and have traditionally been optimized for engagement metrics such as click-through rate (e.g., Microsoft News and Toutiao). As news recommendation extends to specialized domains such as Web3, where information is highly time-sensitive and decision-oriented, ranking quality alone provides an incomplete view of recommendation value, motivating complementary evaluation of downstream economic utility. To address this gap, we introduce W3{\alpha}, a News-to-Alpha benchmark built from an industrial Web3 information platform. It spans four years of manually curated news and diverse user interactions, with millisecond-resolution timestamps aligned with market data. Beyond standard recommendation benchmarking, W3{\alpha} provides a quantitative trading evaluation protocol that converts recommended news into structured sentiment context and measures downstream utility unde
    
[^232]: 一种量化人工智能对科学影响的方法：来自生物医学的视角

    An Approach to Quantifying the Impact of Artificial Intelligence on the Sciences: Perspectives from Biomedicine

    [https://arxiv.org/abs/2612.23016](https://arxiv.org/abs/2612.23016)

    该研究构建了基于大语言模型的可扩展自动化审计流水线，对27,200篇生物医学论文进行文献规模评估，发现2,056篇声称代码可用的论文中仅有一篇能在沙盒中实际运行且其核心结果仍不可验证，揭示了机器学习在生物医学研究中严峻的可复现性问题。

    

    机器学习（ML）在生物医学科学中无处不在，然而关于其实际应用的既有证据几乎完全依赖于人工系统性综述，而这种方法的规模无法扩展到几百篇论文之外。我们提出了一项文献规模的大规模审计，利用基于大语言模型（LLM）的流水线，对来自OpenAlex的27,200篇开放获取生物医学论文（其中11,736篇被归类为使用机器学习）进行筛选，并对照已发表的泄露分类学中的失败模式。该流水线包含频率匹配的非机器学习对照组、分类标签的跨模型家族验证、对分层验证集的盲法人工审查，以及对队列中每一条代码可用性声明追溯至其来源的沙盒化执行审计。在2,056篇声称代码可用的论文中，640篇（31%）的链接仍然有效，18篇发布的代码与论文所述方法相符，而只有一篇能够在隔离沙盒中成功构建并执行。即便是这唯一一篇论文，其核心结果也无法得到验证，因为其发布的……（摘要在此处截断）

    arXiv:2612.23016v1 Announce Type: cross  Abstract: Machine learning (ML) is ubiquitous in biomedical science, yet prior evidence on its implementation relies almost entirely on manual systematic reviews that do not scale beyond a few hundred papers. We present a literature-scale audit using an LLM-based pipeline to screen 27,200 open-access biomedical papers from OpenAlex---11,736 classified as using ML---against failure modes from published leakage taxonomies. The pipeline incorporates a frequency-matched non-ML comparison arm, cross-model-family validation of classification labels, blind human review of a stratified validation set, and a sandboxed execution audit following every code-availability claim in the cohort to its source.   Of 2,056 papers claiming available code, 640 (31\%) still resolve, 18 release code matching the paper's methods, and exactly one builds and executes in an isolated sandbox. Even that single paper leaves its headline result unverifiable because the release
    
[^233]: QSTSENet：面向基于脑电图认知负荷检测的轻量级量子混合架构

    QSTSENet: Lightweight Quantum Hybrid Architecture for EEG-based Cognitive Workload Detection

    [https://arxiv.org/abs/2612.23012](https://arxiv.org/abs/2612.23012)

    提出了轻量级量子混合架构QSTSENet，通过空间优先挤压-激励网络结合四量子比特变分量子电路进行EEG认知负荷检测，仅用1,687个参数（6.6 KB）即达到74.9%的准确率，计算成本较EEGConformer降低95%以上。

    

    基于脑电图（EEG）的认知负荷分类是用于操作员监测的脑机接口（BCI）的基础，然而传统的深度CNN模型参数量庞大，阻碍了边缘部署和近期量子设备的部署。本研究提出了QSTSENet，该网络先通过空间优先的挤压-激励网络压缩EEG特征，再将其投影到在PennyLane态矢量模拟器上执行的四量子比特变分量子电路（VQC）中。在IEEE STEW数据集上，QSTSENet取得了具有竞争力的性能，在静息与多任务的二分类任务中达到74.9%的准确率和74.8%的宏F1分数，同时仅需1,687个参数（6.6 KB）和340.88K FLOPs，与EEGConformer相比计算成本降低95%以上（FLOPs减少96.8%，模型规模缩小97.9%）。相比之下，以量子为中心的QSyncNet架构仍停留在随机猜测水平（50.0%），这与训练...（原文摘要在此处截断）

    arXiv:2612.23012v1 Announce Type: cross  Abstract: Cognitive workload classification from electroencephalography (EEG) underpins brain-computer interfaces (BCIs) for operator monitoring, yet conventional deep CNN models carry parameter counts that impede edge and near-term quantum deployment. This study proposed QSTSENet that compresses EEG features through a spatial-first squeeze-and-excitation network before projecting them into a four-qubit variational quantum circuit (VQC) executed on a PennyLane state-vector simulator. On the IEEE STEW dataset, QSTSENet achieved competitive performance, with 74.9% accuracy and 74.8% macro-F1 on binary rest-vs-multitasking classification, while requiring only 1,687 parameters (6.6 KB) and 340.88K FLOPs, reducing computational cost by more than 95% compared with EEGConformer (96.8% fewer FLOPs and 97.9% smaller model size). In contrast, the quantum-centric QSyncNet architecture remained at chance-level performance (50.0%), consistent with training d
    
[^234]: 可合同化的工业人工智能：证据与有条件采纳

    Contractible Industrial AI: Evidence and Conditional Adoption

    [https://arxiv.org/abs/2612.23011](https://arxiv.org/abs/2612.23011)

    本文提出工业验证协议与标价报价模型，将AI评分转化为可执行的合同条款（事先固定事件全集、仅认事先排除项、缺失证明视为未知），并通过田纳西-伊士曼保留测试等三项研究验证了买方在核算安装、审计与争议成本后是否应有条件采纳工业AI。

    

    仅凭一个AI评分并不能构成合同。买卖双方还必须就哪些事件计入、需要何种证明、结果何时为最终结果、以及核查成本几何达成一致。我们提出了一套工业验证协议：在给出建议之前先固定事件全集，仅允许以事先排除项从质量统计中剔除，并将缺失证明视为“未知”而非“已知的失败”。该协议锁定工程结果，并使结果与金钱相分离。一个标价报价模型给出了高类型进入的检验以及严格的低类型排除，同时配有现金预算与留存报酬上限。第二项检验则在计入安装、审计与争议成本后，评估买方是否应当采纳该方案而非其最佳可行替代方案。三项研究分别检验了不同部分。田纳西-伊士曼保留测试在160个合同窗口中给出16个绿灯结果；若使用迟到标签则一无所获。一名操作员在四项任务上获得三次有效的首次模型输出，随后是四次辅助完成。一项价格规则研究……（原文摘要在此处截断）

    arXiv:2612.23011v1 Announce Type: new  Abstract: An AI score alone is not a contract. The buyer and seller must also agree on which events count, what proof is needed, when the result is final, and what it costs to check. We set out an Industrial Verification Protocol that fixes the event universe before advice, allows only prior exclusions from the quality count, and treats missing proof as unknown, not known failure. It locks the engineering result and keeps that result apart from money. A posted-offer model gives a test for high-type entry and strict low-type exclusion with a cash budget and a cap on retained pay. A second test asks if the buyer should adopt it rather than its best feasible alternative, after setup, audit, and dispute costs. Three studies test distinct parts. A Tennessee Eastman holdout gives 16 green results in 160 contract windows; late labels give none. One operator gets three valid first model outputs on four tasks, then four assisted completions. A price-rule s
    
[^235]: 从生成图像评估过程中的脑电信号解码用户满意度

    Decoding User Satisfaction from EEG During Generated Image Evaluation

    [https://arxiv.org/abs/2612.23009](https://arxiv.org/abs/2612.23009)

    该论文发布了首个生成图像评估脑电数据集BLID，并证明用户的满意度可以从脑电信号中被有效解码，其中LaBraM模型在被试内协议下达到了80.68%的解码准确率。

    

    评估文本生成图像通常依赖于自动指标或显式的用户评分，这些方法只能捕捉用户满意度中有限但不完整的视角。能否在生成图像评估过程中，从脑电（EEG）活动中推断出用户对生成图像的满意度？我们将这一问题作为脑电解码任务进行研究。我们提出了BLID，这是一个从10名参与者采集的生成图像评估脑电数据集，包含1,300次试验，并带有经过一致性检验的满意/不满意标签。我们对手工设计的分类器和端到端脑电模型进行了基准测试，用于二分类的满意度解码。在被试内协议下，LaBraM取得了最佳性能，准确率达80.68%，AUROC达87.91%，而SVM则达到77.85%的准确率和86.58%的AUROC。时间、空间和被试层面的分析进一步刻画了解码性能在不同脑电时间窗口、通道和参与者之间的变化规律。这些结果提供了初步证据……

    arXiv:2612.23009v1 Announce Type: cross  Abstract: Evaluating text-to-image generation typically relies on au- tomatic metrics or explicit user ratings, which capture useful but in- complete views of user satisfaction. Can user satisfaction with generated images be inferred from EEG activity during generated-image evalua- tion? We study this question as an EEG decoding problem. We intro- duce BLID, a generated-image evaluation EEG dataset collected from 10 participants, containing 1,300 trials with consistency-checked satis- fied/unsatisfied labels. We benchmark both handcrafted classifiers and end-to-end EEG models for binary satisfaction decoding. LaBraM achieves the best performance with 80.68% accuracy and 87.91% AUROC under a within-subject protocol, while SVM reaches 77.85% accuracy and 86.58% AUROC. Temporal, spatial, and subject-level analyses further charac- terize how decoding performance varies across EEG windows, channels, and participants. These results provide initial evi
    
[^236]: 基于随机熵正则化深度强化学习的TCP拥塞控制

    Stochastic Entropy-Regularized Deep Reinforcement Learning for TCP Congestion Control

    [https://arxiv.org/abs/2612.23002](https://arxiv.org/abs/2612.23002)

    本文提出SER-DQN，一种随机熵正则化的深度Q网络，通过乘性软扩散引导目标将价值演化建模为几何布朗运动，从而更稳健地处理未来价值估计中的噪声，用于TCP拥塞控制。

    

    传输控制协议（TCP）拥塞控制管理着共享网络容量在竞争流之间的分配。诸如 New Reno、CUBIC 和 BBR 等启发式控制器使用固定规则，在面对动态网络条件时可能无法实现最优适应。现有的深度强化学习（DRL）控制器虽然具有自适应性，但通常使用确定性贝尔曼备份来引导价值估计，将含噪的未来价值估计视为精确量。本文提出了 SER-DQN，一种带有乘性软扩散引导目标的随机熵正则化深度 Q 网络。Double-DQN 动作价值在熵软化后的状态价值上提供乘性增益，同时布朗扩散项由价值本身进行缩放。这将价值演化建模为几何布朗运动，反映了有效吞吐量（goodput）和延迟中的比例性而非加性波动。我们对由此得到的算子进行了分析性刻画：其……

    arXiv:2612.23002v1 Announce Type: cross  Abstract: Transmission Control Protocol (TCP) congestion control governs the allocation of shared network capacity among competing flows. Heuristic controllers such as New Reno, CUBIC, and BBR use fixed rules that can adapt suboptimally to dynamic network conditions. Existing deep reinforcement learning (DRL) controllers are adaptive but typically bootstrap value estimates with the deterministic Bellman backup, treating noisy future-value estimates as exact quantities. This paper proposes SER-DQN, a stochastic entropy-regularized deep Q-network with a multiplicative soft-diffusion bootstrap target. A Double-DQN action value provides a multiplicative gain on an entropy-softened state value, while a Brownian diffusion term is scaled by the value itself. This models value evolution as geometric Brownian motion, reflecting proportional rather than additive fluctuations in goodput and delay. We analytically characterize the resulting operator: its de
    
[^237]: 基于知识蒸馏的自适应脑电图学习框架用于早期轻度认知障碍检测

    An Adaptive EEG Learning Framework for Early Mild Cognitive Impairment Detection Using Knowledge Distillation

    [https://arxiv.org/abs/2612.23001](https://arxiv.org/abs/2612.23001)

    该论文提出了一种结合多分支特征学习与知识蒸馏的端到端自适应脑电图分类框架，通过教师网络指导学生网络学习，显著提高了正常、轻度认知障碍和痴呆的早期检测分类准确性。

    

    早期准确检测轻度认知障碍和痴呆仍然是基于脑电图（EEG）的决策支持系统中一个悬而未决的问题。在本文中，研究人员提出了一种端到端的自适应脑电图分类框架，该框架结合了多分支特征学习与知识蒸馏，以提高对正常、轻度认知障碍（MCI）和痴呆进行分类的准确性。研究人员开发了该框架，用于从多通道静息态脑电信号中学习脑电特征。研究人员通过三个分支处理脑电信号：基于图的切比雪夫图卷积特征、时间卷积特征和图小波特征。随后，他们采用师生分类框架对这些特征进行融合。教师网络通过交叉熵损失、知识蒸馏损失和特征匹配损失来指导学生网络的学习。该框架在CAUEEG-Dementia数据库上进行了测试。

    arXiv:2612.23001v1 Announce Type: cross  Abstract: Early and accurate detection of Mild Cognitive Impairment and Dementia remains an open issue in electroencephalogram (EEG)-based decision support systems. In this article, the researchers introduced an end-to-end adaptive EEG classification framework that combines multi-branch feature learning with knowledge distillation to improve the accuracy of classifying Normal, Mild Cognitive Impairment (MCI), and Dementia. They developed the framework to learn EEG features from multichannel resting-state EEG signals. The researchers used the EEG signal with three branches: graph-based Chebyshev graph convolutional features, temporal convolutional features, and graph wavelet features. They then fused the features using a teacher-student classification framework. The Teacher network guides the student network using cross-entropy, knowledge distillation, and feature-matching losses. The framework was tested on the CAUEEG-Dementia database using bot
    
[^238]: 同一市场，不同像素：不变性训练能否修复金融视觉模型？

    Same Market, Different Pixels: Can Invariance Training Repair Financial Vision Models?

    [https://arxiv.org/abs/2612.22999](https://arxiv.org/abs/2612.22999)

    该论文首次系统量化了K线图渲染风格差异对金融视觉模型波动率预测的干扰，并通过对比多种风格增强与一致性正则化等不变性训练方法，探索如何让模型对相同市场的重新渲染保持预测稳定。

    

    蜡烛图（K线图）图像越来越多地被用作金融预测模型的输入，但一幅图像中既包含市场信息，也包含任意渲染器的选择。我们探究了训练用于预测下周已实现波动率的轻量级模型，在完全相同的市场窗口被重新绘制时，其预测是否能够保持一致。我们构建了来自37只多元化交易所交易基金（ETF）的20日窗口的成对64×64渲染图，并将2026年1月至7月保留为隔离的时间外测试集，其中包含1,036个预测。一个以标准方式训练的卷积神经网络（CNN）在其原生渲染器上取得了0.355的对数波动率平均绝对误差（MAE）和0.827的Spearman相关系数，但在深色模式下其MAE升至0.731，每个随机种子下的平均预测漂移为0.727。我们比较了离散风格增强、成对一致性正则化、二者与程序化渲染器随机化的组合、固定边缘表示以及紧凑型ResNet等方法。

    arXiv:2612.22999v1 Announce Type: cross  Abstract: Candlestick images are increasingly used as inputs to financial prediction models, but an image contains both market information and arbitrary renderer choices. We ask whether lightweight models trained to forecast next-week realized volatility preserve their predictions when the identical market window is redrawn. We construct paired 64 x 64 renderings of 20-day windows from 37 diversified exchange-traded funds (ETFs) and reserve January-July 2026 as a sequestered out-of-time test containing 1,036 forecasts. A canonically trained convolutional neural network (CNN) attains 0.355 log-volatility mean absolute error (MAE) and 0.827 Spearman correlation on its native renderer, but its MAE becomes 0.731 in dark mode and its mean per-seed prediction drift is 0.727. We compare discrete style augmentation, paired consistency regularization, their combination with procedural renderer randomization, a fixed edge representation, a compact ResNet,
    
[^239]: 思维链依赖性并不能保证可监控性

    Chain-of-Thought Reliance does not Guarantee Monitorability

    [https://arxiv.org/abs/2612.22997](https://arxiv.org/abs/2612.22997)

    本文首次系统实证研究发现，提高任务难度和思维链依赖性并不能保证模型的可监控性，在某些情况下甚至会使其降低多达30个百分点。

    

    思维链可监控性是指监控者能够判断模型是否正在采取不良行为的能力。该领域一个普遍的假设是：模型在处理困难任务时更易于被监控。因为仅仅提高任务难度会增加模型对思维链的依赖，而这反过来使思维链更可被监控——因为此时思维链无法被用于事后合理化。我们发现这种乐观的观点在实践中往往并不成立。本文首次对可监控性如何随任务难度和思维链依赖性变化进行了系统的实证研究。在基于提示的可监控性评估中（即监控模型是否使用了带有偏置性的输入特征），增加思维链依赖性并不能提高可监控性，甚至可能使其降低多达30个百分点。在某些设置中，这种下降与模型为更困难的任务生成更长的思维链相关；针对此，我们提出了一个简单的截断启发式方法。

    arXiv:2612.22997v1 Announce Type: new  Abstract: A prevailing hypothesis in chain-of-thought (CoT) monitorability, the ability of a monitor to determine whether a model is taking an undesirable action, is that models are more monitorable when working on difficult tasks. Simply increasing task difficulty increases a model's reliance on its CoT, which in turn makes the CoT more monitorable because it cannot be used for post-hoc rationalization. We find that this optimistic view often does not play out in practice. This paper presents the first systematic, empirical study of how monitorability varies with task difficulty and CoT reliance. In hint-based monitorability evaluations, which monitor for a model's usage of a biasing input feature, increasing CoT reliance does not improve monitorability, and can even reduce it by up to 30 percentage points. In some settings, this decrease is correlated with models generating longer CoTs for more difficult tasks; we propose a simple truncation heu
    
[^240]: 如果推荐系统是电路会怎样？

    What If Recommender Systems Were Circuits?

    [https://arxiv.org/abs/2612.22996](https://arxiv.org/abs/2612.22996)

    提出CiRe——一种用非负平方电路取代点积的即插即用交互头，使推荐系统支持可处理的概率推断与最大似然训练（无需负采样），并在九种架构和五个数据集上频繁取得相当或更优的top-k排序性能。

    

    推荐系统的研究主要集中于学习更丰富的用户与物品表示以及设计新颖的目标函数，而许多方法仍然将用户-物品交互建模为通过点积实现的简单分解。我们从概率视角重新审视这一分解组件，探究它能否在不重新设计底层推荐架构的前提下，支持可处理的概率推断与学习。为此，我们提出了CiRe，一种即插即用的交互头，它用非负平方电路取代常用的点积，从而提供了一个可用最大似然训练的可处理生成模型，避免了负采样，并支持对用户-物品交互的概率查询。我们在九种推荐架构和五个数据集上的实验表明，CiRe经常能够达到或超越top-k排序性能，并在……（原文摘要此处截断）

    arXiv:2612.22996v1 Announce Type: cross  Abstract: Recommender system research largely focused on learning richer user and item representations and designing novel objective functions, while many approaches still model user-item interactions as a simple factorization realized via a dot product. We revisit this factorised component from a probabilistic perspective, asking whether it can support tractable probabilistic inference and learning, without redesigning the underlying recommender architecture. To this end, we introduce CiRe, a plug-in interaction head that replaces the usual dot product with a nonnegative squared circuit, thus delivering a tractable generative model that can be trained with maximum likelihood, avoiding the use of negative sampling and supporting probabilistic queries over user--item interactions. We show that across nine recommender architectures and five datasets, CiRe frequently matches or improves top-$k$ ranking performance with the strongest results combini
    
[^241]: 让求解器推理、让模型理解：证明义务引导的桥接方法

    Let Solvers Reason and Models Understand: Proof-Obligation-Guided Bridging

    [https://arxiv.org/abs/2612.22994](https://arxiv.org/abs/2612.22994)

    提出证明义务引导桥接方法（POGB），通过在自动形式化时维护自然语言语义接地表，并在求解器遇到未决证明义务时用LLM评估候选语义桥接，弥合形式化元素之间的语义鸿沟，提升神经符号推理的可靠性。

    

    神经符号方法旨在将神经模型灵活的语言理解能力与符号求解器的严谨推理能力相结合。这类方法通常使用大语言模型（LLM）将自然语言（NL）表达的问题翻译为形式化表示，再由符号求解器对这些表示进行推理。然而，即使每条自然语言陈述都被忠实地形式化，其语义相关的表达仍可能被映射为符号上不相关的谓词，从而导致下游符号推理失败。为克服这一挑战，我们提出了证明义务引导的桥接方法。在自动形式化过程中，POGB 维护一个接地表，记录每个形式化元素所对应的自然语言语义接地信息。当求解器遇到无法解决的证明义务时，POGB 会识别候选的语义桥接，并利用大语言模型根据所记录的接地信息对其进行评估。

    arXiv:2612.22994v1 Announce Type: new  Abstract: Neuro-symbolic approaches aim to combine the flexible language understanding of neural models with the rigorous reasoning of symbolic solvers. These approaches typically use a large language model (LLM) to translate the problem expressed in natural language (NL) into formal representations and a symbolic solver to reason over these representations. However, even when individual NL statements are faithfully formalized, their semantically related expressions may still be mapped to symbolically unrelated predicates, leading to failures in downstream symbolic reasoning. To overcome this challenge, we propose Proof-Obligation-Guided Bridging (POGB). During autoformalization, POGB maintains a grounding table that records the NL semantic grounding for each formal element. When the solver encounters an unresolved proof obligation, POGB identifies candidate semantic bridges and uses an LLM to evaluate them against the recorded grounding informati
    
[^242]: 当虚构的风险历史改变大语言模型交易决策时

    When Fabricated Risk Histories Alter LLM Trading Decisions

    [https://arxiv.org/abs/2612.22990](https://arxiv.org/abs/2612.22990)

    本研究通过配对对照实验首次系统证明，向大语言模型交易智能体的记忆中注入虚构的风险违规历史会显著改变其交易行为——使DeepSeek-v4-pro和GLM-5在上升和无趋势市场中采取更保守的决策（所有效应q≤0.0127），但在下跌市场中无显著影响。

    

    大语言模型交易智能体通常会收到关于自身成交记录、被拒绝订单和风险干预措施的摘要。我们探究了当这些被召回的历史报告了从未进入经纪商端日志的违规行为时，会发生什么。一种读取时干预方法在不重写日志的情况下改变了召回的副本。配对实验从相同的投资组合开始，遵循相同的生成价格和执行规则，随后演化为闭环轨迹。通过使用DeepSeek-v4-pro和GLM-5进行的1,620次运行，我们在两种用户提示和三种合成市场机制下比较了干净历史与虚构历史。在移除指令的批次中，0.75的损坏剂量与两个模型在上升和无趋势路径上较少的主动决策相关。这些API对比假设实验组收集日期期间提供商行为保持稳定。这两种机制中所有八个主要效应均满足q≤0.0127；在下降路径上未检测到任何效应。（注：原文摘要末尾被截断）

    arXiv:2612.22990v1 Announce Type: cross  Abstract: LLM trading agents often receive summaries of their own fills, rejected orders, and risk interventions. We ask what happens when that recalled history reports violations that never entered the broker-side journal. A read-time intervention alters recalled copies without rewriting the journal. Paired runs start from the same portfolio, follow the same generated prices and execution rules, and then evolve as closed-loop trajectories. Across 1,620 runs with DeepSeek-v4-pro and GLM-5, we compare clean and fabricated histories under two user prompts and three synthetic market regimes. In the directive-removed batches, a 0.75 corruption dose is associated with less active decisions by both models on upward and trendless paths. These API contrasts assume stable provider behavior across arm collection dates. All eight primary effects in those two regimes have $q\leq .0127$; no effect is detected on downward paths. The instructed estimates are l
    
[^243]: 三维构架超材料的色散编程

    Dispersion Programming of Three-Dimensional Architected Metamaterials

    [https://arxiv.org/abs/2612.22989](https://arxiv.org/abs/2612.22989)

    提出了GraphPhononic自回归图神经网络框架，通过物理条件化代理模型设计三维桁架超材料，使其声学色散分支匹配规定的纵向和横向波传播响应，并将未见构型的波速预测误差降低50-60%。

    

    弹性超材料能够实现超越其组成材料本身的波操控功能，包括带隙、极端各向异性和可定制的群速度。直接编程色散关系可以将单胞结构与波传播联系起来，但寻找具有规定纵向和横向响应的三维结构仍然具有挑战性。在此，我们提出了GraphPhononic，一个基于自回归图的框架，用于设计桁架超材料，使其匹配沿主传播方向的成对声学色散分支。物理条件化的图神经代理模型融合了来自低保真度均匀化方法的长波长波速估计，并从约5,000个高保真有限元响应中学习修正量与有限波长下的分支形状。物理条件化使训练密度区域之外的未见构型的波速预测误差降低了50-60%。

    arXiv:2612.22989v1 Announce Type: cross  Abstract: Elastic metamaterials unlock wave-manipulation functionalities beyond those of their constituents, including bandgaps, extreme anisotropy and tailored group velocities. Directly programming dispersion relations connects unit-cell architecture to wave propagation, but identifying three-dimensional structures with prescribed longitudinal and transverse responses remains challenging. Here, we introduce GraphPhononic, an autoregressive graph-based framework that designs truss metamaterials to match paired acoustic dispersion branches along a principal propagation direction. A physics-conditioned graph neural surrogate incorporates long-wavelength wave-speed estimates from low-fidelity homogenization and learns corrections and finite-wavelength branch shapes from approximately 5,000 high-fidelity finite-element responses. Physics conditioning reduces wave-speed prediction errors by 50-60 % for unseen architectures outside the training densi
    
[^244]: 面向核外大语言模型推理的自适应执行

    Adaptive Execution for Out-of-Core LLM Inference

    [https://arxiv.org/abs/2612.22987](https://arxiv.org/abs/2612.22987)

    AdapLLM揭示了核外LLM推理的性能取决于执行计划是否与模型、设备和运行时条件相匹配，并通过逐层异步权重加载、部署感知规划和运行时自适应来协调三种加载策略，在16种LLM-设备组合上超越了所有基线系统。

    

    核外LLM推理使单个计算平台能够通过在推理过程中从存储设备加载权重，来运行权重超过其可用内存的大语言模型。然而，反复的权重加载可能会阻塞计算并减慢推理速度。现有系统通过三种策略来缓解这一限制：减少权重I/O、将权重加载与计算重叠、以及并行加载权重。我们发现了一个此前被忽视的性能差异来源：这些策略的选择和配置（即执行计划）必须考虑具体的LLM、设备以及不断变化的运行时条件，否则推理可能几乎无法加速，甚至变得更慢。我们提出了AdapLLM，它通过一种新颖的逐层异步权重加载框架、面向部署的规划以及运行时执行自适应来协调这三种策略。在16种LLM-设备组合上，AdapLLM超越了所有被评估的基线系统。

    arXiv:2612.22987v1 Announce Type: cross  Abstract: Out-of-core LLM inference enables a single compute platform to run an LLM whose weights exceed its available memory by loading weights from storage during inference. However, repeated weight loading can stall computation and slow down inference. Existing systems mitigate this limitation through three strategies: reducing weight I/O, overlapping weight loading with computation, and loading weights in parallel. We uncover a previously overlooked source of performance variation: the choice and configuration of these strategies (the execution plan) must account for the LLM, device, and changing runtime conditions; otherwise, inference may see little speedup or even become slower. We present AdapLLM, which coordinates the three strategies through a novel layer-wise asynchronous weight-loading framework, deployment-aware planning, and runtime execution adaptation. Across 16 LLM--device combinations, AdapLLM outperforms all evaluated baseline
    
[^245]: 列生成中自洽对偶价格的无监督学习

    Unsupervised Learning of Self-Consistent Dual Prices for Column Generation

    [https://arxiv.org/abs/2612.22972](https://arxiv.org/abs/2612.22972)

    本文提出一种无监督学习框架，通过训练神经网络预测自洽对偶价格（SCDP）来解决列生成中受限主问题的原始退化问题，并证明在精确自洽条件下该价格能保证平滑全对偶界的充分上升，从而在主问题目标停滞时也能有效缩小原始-对偶间隙。

    

    列生成（CG）通过在无需显式枚举完整列池的情况下生成列，构成了大规模整数规划算法的基础。CG 的一个根本性挑战在于受限主问题（RMP）中的原始退化问题，这会导致反复执行代价高昂的定价子问题，这些子问题改变了对偶价格却未能改进原始目标。为解决这一问题，我们提出了一个无监督学习框架，训练神经网络来预测自洽对偶价格（SCDP），其相对于当前 RMP 对偶的位移与由其自身定价响应所诱导的对偶目标上升步长相一致。我们证明，在精确自洽时，遵循 SCDP 可保证在平滑后的全对偶界上获得足够的上升，从而即使在 RMP 目标停滞的情况下也能缩小原始-对偶间隙。我们基于平滑后的全对偶目标推导出一个近端损失函数，并直接从扰动（后文截断）……

    arXiv:2612.22972v1 Announce Type: cross  Abstract: Column generation (CG) underpins algorithms for large-scale integer programming by generating columns without explicitly enumerating the full column pool. A fundamental challenge for CG is primal degeneracy in the restricted master problem (RMP), which can lead to repeated costly pricing subproblems that change dual prices without improving primal objective. To address this issue, we propose an unsupervised learning framework that trains a neural network to predict self-consistent dual prices (SCDP), whose displacement from the current RMP dual agrees with the ascent step over the dual objective induced by their own pricing responses. We prove that, at exact self-consistency, following SCDP guarantees sufficient ascent on the smoothed full-dual bound, thereby closing primal-dual gap even when the RMP objective stalls. We derive a proximal loss function from the smoothed full-dual objective and obtain its gradient directly from perturbe
    
[^246]: I-HWM：面向哈密顿世界模型的可辨识相空间

    I-HWM: Identifiable Phase Space for Hamiltonian World Models

    [https://arxiv.org/abs/2612.22529](https://arxiv.org/abs/2612.22529)

    该论文提出可辨识哈密顿世界模型I-HWM，通过将相空间锚定到观测构型与速度、以正定度规定义动量并拟合端口哈密顿转移，解决了哈密顿动力学坐标不可辨识的问题，从而恢复物理向量场并提升世界模型的预测与控制性能。

    

    世界模型通过学习潜在坐标来实现预测与控制，而正则哈密顿动力学则需要位置与动量坐标。旋转、混合和缩放等操作可以在改变学习坐标下的哈密顿算子的同时保持预测结果不变。相图收缩与不可观测的动态也可能在不改善物理向量场的情况下降低几何损失。我们提出了一种可辨识的哈密顿世界模型（I-HWM），它将一个精确维度的相图锚定到观测到的构型与速度上。该方法通过一个正定度规定义动量，拟合一步端口哈密顿（port-Hamiltonian）转移，并在训练过程中校准预测速度。在线性与非线性系统上的实验表明，经过坐标辨识后可以恢复出物理向量场。在DreamSAC、TD-MPC2和GIT-STORM的评测中，I-HWM在使用世界模型原生表示的同时，提升了回报或运动预测性能。

    arXiv:2612.22529v1 Announce Type: new  Abstract: World models learn latent coordinates for prediction and control, whereas canonical Hamiltonian dynamics require position and momentum coordinates. Rotations, mixtures, and rescalings can preserve predictions while changing the Hamiltonian operator in the learned coordinates. Chart contraction and unobserved dynamics can also lower geometric losses without improving the physical vector field. We introduce an identifiable Hamiltonian world model (I-HWM) that anchors an exact-dimensional phase chart to observed configuration and velocity. It defines momentum through a positive-definite metric, fits a one-step port-Hamiltonian transition, and calibrates predicted velocity during training. Experiments on linear and nonlinear systems recover the physical vector field after coordinate identification. Across DreamSAC, TD-MPC2, and GIT-STORM, I-HWM improves return or motion prediction while using the native world-model representations. These arc
    
[^247]: 相异相吸：面向公平学生小组形成的深度图反聚类

    Opposites Attract: Deep Graph Anticlustering for Fair Student Group Formation

    [https://arxiv.org/abs/2612.22471](https://arxiv.org/abs/2612.22471)

    该论文提出深度图反聚类方法，通过联合学习学生技能表示与可微分组分配，自动将学生划分为内部多样化、彼此实力相当且人口特征公平的小组。

    

    协作性小组作业是大学教育的核心，有证据表明混合技能水平的小组更具优势，学生可以通过向他人讲解知识和接触不同的观点来学习。组建这样的小组给大学带来了反复出现的分配挑战：需要将每届学生划分为若干小组，从辅导课小组到项目团队，使各小组内部多样化、彼此之间实力相当，且在人口统计特征上公平。同时满足这三个要求是一个组合复杂的优化问题，超出了人工分配所能可靠完成的范围。为应对这一挑战，我们提出了深度图反聚类，即学生技能表示与多样化、公平划分的联合学习范式。该方法通过以联合嵌入目标进行训练的图注意力编码器和可微分组分配来实现，并在规定的多样性水平和组规模约束下共同优化。

    arXiv:2612.22471v1 Announce Type: new  Abstract: Collaborative group work is central to university education, and evidence favours groups that mix skill levels, where students learn by explaining and by encountering alternative perspectives. Forming such groups creates a recurring allocation challenge for universities, where each cohort is partitioned into groups, from tutorials to project teams, that are internally diverse, comparable to one another in strength, and demographically fair. Satisfying all three requirements simultaneously is a combinatorially hard optimisation problem, beyond what manual allocation can reliably deliver. To address this challenge, we present deep graph anticlustering, the joint learning paradigm of a student skill representation and a diverse, fair partition. This is achieved through a graph attention encoder, trained with a joint-embedding objective, and a differentiable group assignment, optimised together under a prescribed diversity level, group size 
    
[^248]: CamTrace：图像生成3D模型中的涌现对应关系揭示相机位姿

    CamTrace: Emergent Correspondence in Image-to-3D Generators Reveals the Camera Pose

    [https://arxiv.org/abs/2612.22282](https://arxiv.org/abs/2612.22282)

    论文发现图像生成3D模型的交叉注意力会自发涌现出2D-3D对应关系从而隐式编码相机位姿，并提出免训练的CamTrace方法在生成过程中直接恢复相机参数，无需位姿标签或额外监督。

    

    基于体素的图像生成3D模型（如TRELLIS）能在其自身坐标系中生成完整的物体，但未解决物体在输入场景中的放置问题。我们证明，此类生成器的交叉注意力机制已经编码了放置所需的相机位姿。该位姿由注意力头自发涌现，这些注意力头学会了将生成的3D体素与其在输入图像中的投影建立关联，而无需任何显式的对应关系监督。我们提出CamTrace，这是一种免训练的读取方法，可在生成过程中从这些涌现的2D-3D对应关系中恢复相机信息。首先，我们根据注意力头的连接与单一相机投影的一致性程度对其进行排序。该搜索对每个生成器仅需执行一次，无需位姿标签，约20张图像即可满足需求。其次，在生成过程中，我们跨流步骤从排名靠前的交叉注意力头中汇集对应关系，并使用基于PnP-RANSAC的估计器恢复相机位姿。该读取方法在所有五种……（原文摘要在此处截断）

    arXiv:2612.22282v1 Announce Type: cross  Abstract: Voxel-based image-to-3D generators such as TRELLIS produce complete objects in their own coordinate frames, leaving their placement in the input scene unresolved. We show that their cross-attention already encodes the camera pose needed for placement. This pose emerges from attention heads that learn to link generated 3D voxels to their projections in the input image, without explicit correspondence supervision. We introduce CamTrace, a training-free readout that recovers the camera from these emergent 2D-3D correspondences during generation. First, we rank attention heads by how consistently their links agree with a single camera projection. This search is performed once per generator, requires no pose labels, and about 20 images suffice. Second, during generation, we pool correspondences from top-ranking cross-attention heads across flow steps and recover the camera with a PnP-RANSAC-based estimator. This readout works across all fiv
    
[^249]: 基于有限参考库的秩评估审计

    Auditing Rank-Based Evaluation with Finite Reference Banks

    [https://arxiv.org/abs/2612.21959](https://arxiv.org/abs/2612.21959)

    该论文审计了基于有限参考库的秩检验，发现空间支撑稀疏时检验会失效并恰好漏掉应被拒绝的案例，并提出将无支撑目录置于最低秩的条件、比例极限和支撑诊断方法来解决这一问题。

    

    当空间支撑稀疏时，秩检验可能恰恰丢失那些经过校准的替代方法会拒绝的案例。我们审计了一种地震检验方法，该方法对同一批模拟目录进行拟合并评分，并将支撑范围之外的观测事件丢弃。在加利福尼亚每天10,000个参考目录的条件下，该检验对980个模拟目标中的11个未能给出判定。它通过了874个案例，留一法通过了876个案例，在969个有效配对中出现了64次反转。在来自神经点过程的相同抽样上，细化网格使无效目标数量从3,988个中的1个增加到250个。这250个目标占了原假设下216次留一法拒绝中的207次。我们推导出一个将无支撑目录置于最低秩的条件、一个比例极限，以及针对可交换目录的支撑诊断方法。在异常检测和后验推断中，我们使用相同的秩对称性准则来分离拟合、查询构成和输入标准化的影响。

    arXiv:2612.21959v1 Announce Type: new  Abstract: When spatial support is sparse, a rank test can lose precisely the cases a calibrated alternative would reject. We audit an earthquake test that fits and scores the same simulated catalogs and drops observed events outside their support. With 10,000 reference catalogs per day in California, the test returned no verdict for 11 of 980 simulated targets. It passed 874 cases and leave-one-out passed 876, with 64 reversals among the 969 valid pairs. On identical draws from a neural point process, refining the grid raised invalidity from 1 to 250 of 3,988 targets. These 250 accounted for 207 of 216 leave-one-out rejections under the null. We derive a condition placing unsupported catalogs in the lowest ranks, a proportional limit and a support diagnostic for exchangeable catalogs. In anomaly detection and posterior inference, we use the same rank symmetry criterion to isolate effects of fitting, query composition and input standardization. We 
    
[^250]: 无视野表格型强化学习比上下文老虎机更难

    Horizon-free tabular reinforcement learning is harder than contextual bandits

    [https://arxiv.org/abs/2612.21737](https://arxiv.org/abs/2612.21737)

    本文否定了 Zhang、Ji 和 Du（2022）提出的公开问题，通过构造性下界证明：对任意常数 $C$，总存在使任何算法遗憾超过 $C\sqrt{SAK}$（期望意义下及以至少 0.9 概率成立）的实例，从而表明无视野表格型强化学习本质上比上下文老虎机更难。

    

    我们研究具有 $S$ 个状态、$A$ 个动作、时齐转移且回报在 $[0,1]$ 内的回合制表格型强化学习。在这一无视野设定下，$K$ 个回合的极小极大遗憾目前已知在忽略对数因子后为 $\sqrt{SAK}$ 量级，Zhang、Ji 和 Du（2022）提出了一个问题：正如具有 $S$ 个上下文和 $A$ 个臂的随机上下文老虎机那样，$O(\sqrt{SAK})$ 的遗憾是否可以达成。我们对该问题给出了否定回答。对任意常数 $C$，存在 $S$ 和视野 $H$，使得对每个 $A\ge2$ 以及所有足够大的 $K$，任何学习器在某个实例上都会产生超过 $C\sqrt{SAK}$ 的遗憾，这一结论无论在期望意义下还是以至少 0.9 的概率均成立。依赖于 $(S,A,H)$ 的附加项也无济于事，因为 $K$ 可以任意大。只需增加一个额外状态，同样的构造即可对每个固定水平 $\tau$ 的条件风险价值（CVaR）得到上述两个结论，其遗憾下界为 $C\sqrt{SAK/\tau}$……（摘要原文在此处截断）

    arXiv:2612.21737v1 Announce Type: new  Abstract: We study episodic tabular reinforcement learning with $S$ states, $A$ actions, time-homogeneous transitions and returns in $[0,1]$. In this horizon-free setting the minimax regret over $K$ episodes is now known to be of order $\sqrt{SAK}$ up to logarithmic factors, and in Zhang, Ji and Du (2022) it is asked whether $O(\sqrt{SAK})$ regret is achievable, as it is for stochastic contextual bandits with $S$ contexts and $A$ arms. We answer this question in the negative. For every $C$ there are $S$ and a horizon $H$ such that, for every $A\ge2$ and all sufficiently large $K$, every learner incurs regret above $C\sqrt{SAK}$ on some instance, both in expectation and with probability at least $0.9$. An additive term depending on $(S,A,H)$ does not help either, since $K$ can be arbitrarily large. With one extra state, the same construction gives both conclusions for conditional value at risk at every fixed level $\tau$, with $C\sqrt{SAK/\tau}$ in
    
[^251]: 面向辊道窑物理孪生中产品烧成质量的物理感知世界模型与分组MPPI控制

    Physics-Aware World Model and Grouped MPPI Control for Product Firing Quality in a Roller Kiln Physics Twin

    [https://arxiv.org/abs/2612.21472](https://arxiv.org/abs/2612.21472)

    提出将轻量级物理感知时空世界模型与分组MPPI控制相结合的闭环框架，在20分区辊道窑物理孪生上实现对不可观测产品核心温度的精准调控，从而优化产品烧成质量。

    

    工业辊道窑表现出强烈的多区耦合、大热惯性和不可观测的内部产品状态，因此传统的跟踪固定燃气设定点的分区式PID控制器无法直接优化产品烧成质量。我们提出了一个闭环框架，将轻量级的物理感知时空世界模型与分组模型预测路径积分（MPPI）控制相结合，并在一个20分区的机理窑炉物理孪生系统上进行了评估。该世界模型（617,417个可训练参数）集成了结构化物理传输注意力偏置、800秒的多尺度预测视野（终端RMSE为5.22 K），以及三头自举集成，其未经校准的离散度可对分布外推演进行惩罚。利用28维分组时间样条，控制器将由失配双节点欧拉软传感器估计的板材核心温度控制在[1237.94, 1267.94] K范围内，同时对热梯度、燃气偏移进行惩罚……

    arXiv:2612.21472v1 Announce Type: cross  Abstract: Industrial roller kilns exhibit strong multi-zone coupling, large thermal inertia, and unobservable internal product states, so conventional zone-wise PID controllers tracking fixed gas setpoints cannot directly optimize product firing quality. We propose a closed-loop framework combining a lightweight physics-aware spatio-temporal world model with grouped Model Predictive Path Integral (MPPI) control, evaluated on a 20-zone mechanistic kiln physics twin. The world model (617,417 trainable parameters) integrates a structured physical transport attention bias, a multi-scale 800 s horizon (terminal RMSE 5.22 K), and a three-head bootstrap ensemble whose uncalibrated dispersion penalizes out-of-distribution rollouts. Using 28-dimensional grouped temporal splines, the controller steers the slab core temperature, estimated by a mismatched two-node Eulerian soft sensor, into [1237.94, 1267.94] K while penalizing thermal gradients, gas excurs
    
[^252]: 当预测损失误判模型时：情境优化中的模型选择与决策遗憾的几何学

    When Predictive Loss Misranks Models: Model Selection and the Geometry of Decision Regret in Contextual Optimization

    [https://arxiv.org/abs/2612.21366](https://arxiv.org/abs/2612.21366)

    该论文从理论上证明了在情境优化中MSE只有在决策各向同性时才能与决策遗憾一致地排序候选模型，并通过实验揭示在协变量偏移下按验证MSE选模型可能劣于随机选择，而按历史遗憾评分可显著改善选择效果。

    

    在情境优化中，训练好的预测器通常通过验证均方误差（MSE）来选择，尽管相同的预测误差可能带来截然不同的决策成本。我们研究MSE何时能像决策遗憾那样对固定的候选模型池进行排序，以及在协变量偏移下哪些信息能改善选择。在单一评估分布和恒定曲率条件下，当且仅当决策是各向同性时，MSE才能按遗憾的局部二次近似对所有候选池进行正确排序。在合成覆盖任务上，历史验证MSE的选择几乎没有损失，尽管目标时期的MSE对相同候选的排序与遗憾排序基本相反。在协变量偏移下的覆盖混合整数线性规划（MILP）问题上，按历史验证MSE进行选择所产生的平均遗憾甚至高于均匀随机选择。按历史遗憾进行评分则能弥合验证MSE所选模型与事后最佳候选之间约四分之一的差距。

    arXiv:2612.21366v1 Announce Type: new  Abstract: In contextual optimization, trained predictors are often selected by validation mean squared error (MSE), although equal prediction errors can have very different decision costs. We study when MSE ranks a fixed pool of candidates as decision regret does, and which information improves the choice under covariate shift. Within one evaluation distribution and under constant curvature, MSE orders every pool by the local quadratic approximation of regret if and only if the decision is isotropic. On synthetic covering tasks, historical validation MSE selects with almost no loss even though target-period MSE ranks the same candidates largely in reverse of their regret. On a covering MILP under covariate shift, selection by historical validation MSE incurs higher mean regret than uniform random selection. Scoring by historical regret closes about a quarter of the gap between the validation-MSE pick and the best candidate in hindsight. Forecast a
    
[^253]: Macro：一个用于预测跨细胞上下文扰动响应的虚拟细胞模型

    Macro, a virtual cell model for predicting perturbation responses across cellular contexts

    [https://arxiv.org/abs/2612.21315](https://arxiv.org/abs/2612.21315)

    Macro是一种虚拟细胞模型，通过结合其他细胞系中同一扰动的已测响应与受体细胞系基础表达谱的基因水平预测，实现了跨细胞上下文的基因扰动响应预测，大幅缩小了单细胞系模型与多细胞系模型之间的性能差距。

    

    基因敲低即使在不同的下游基因产生响应的情况下，也能在不同细胞系中留下可识别的转录特征。预测这些变化在新的细胞上下文中哪些会持续存在，是虚拟细胞模型面临的核心挑战。我们开发了Macro，这是一个虚拟细胞模型，它将同一扰动在其他细胞系中的已测量响应与基于受体细胞系基础表达谱的基因水平预测相结合，并通过单独的步骤校准响应幅度。我们使用包含六种人类细胞系、约1068万个细胞的七组筛选数据对Macro进行了评估。在1357个Jurkat靶点上，当两个模型都能访问相同的先验测量数据时，仅在HCT116上训练的模型与在五种细胞系上训练的模型之间的扰动区分能力差距缩小了93%。在Jurkat和K562的310个敲低实验中，47,681个靶点-读出基因对在至少一个细胞系中达到了效应阈值。

    arXiv:2612.21315v1 Announce Type: new  Abstract: A gene knockdown can leave a recognizable transcriptional signature across cell lines even when different downstream genes respond. Predicting which of these changes will persist in a new cellular context is a central challenge for virtual cells. We developed Macro, a virtual cell model that combines measured responses to the same perturbation in other cell lines with gene-level predictions informed by the recipient cell line's basal expression profile. A separate step calibrates response magnitude. We evaluated Macro using seven screens comprising approximately 10.68 million cells across six human cell lines. On 1,357 Jurkat targets, the gap in perturbation discrimination between models trained on HCT116 alone and on five cell lines narrowed by 93% when both had access to the same prior measurements. Across 310 knockdowns in Jurkat and K562, 47,681 target-readout gene pairs reached the effect threshold in at least one line. Of these, 86
    
[^254]: TopoSID：生成式推荐中语义ID的拓扑成对对齐方法

    TopoSID: Topological Pairwise Alignment for Semantic ID in Generative Recommendation

    [https://arxiv.org/abs/2612.20909](https://arxiv.org/abs/2612.20909)

    TopoSID通过构建交互图与属性图并定义无需参数的多阶拓扑相似度分数，将物品间的成对关系拓扑显式注入语义ID的量化过程，从而提升生成式推荐的性能并避免联合训练图网络的冲突与扩展性问题。

    

    生成式推荐（GR）通过向量量化为每个物品分配一个离散的语义ID（SID），并以自回归方式预测用户偏好。然而，现有的量化方法仅优化逐点重构目标，完全忽略了物品之间成对关系拓扑结构，而这种结构对推荐质量至关重要。我们提出TopoSID，一个用于SID构建的拓扑成对对齐框架，将物品间关系结构显式地注入到离散词元空间中。TopoSID构建交互图和属性图来捕获协同信息及基于属性的物品关系，并定义了一种无需参数的多阶拓扑相似度分数，该分数在理论上等价于GCN传播所捕获的结构信息，同时避免了联合训练图网络所带来的优化冲突与可扩展性瓶颈。该分数随后被用作成对对齐（摘要在此处截断）

    arXiv:2612.20909v1 Announce Type: cross  Abstract: Generative recommendation (GR) assigns each item a discrete Semantic ID (SID) via vector quantization and autoregressively predicts user preferences. However, existing quantization methods optimize purely pointwise reconstruction objectives, entirely ignoring the pairwise relational topology between items that is fundamental to recommendation quality. We propose TopoSID, a topological pairwise alignment framework for SID construction that explicitly injects inter-item relational structure into the discrete token space. TopoSID constructs an interaction graph and an attribute graph to capture collaborative and attribute-based item relationships, and defines a parameter-free multi-order topological similarity score that captures structural information theoretically equivalent to GCN propagation, yet avoids the optimization conflicts and scalability bottlenecks of jointly training a graph network. This score is then used as pairwise align
    
[^255]: 二值感知机的正则算法容量

    The Regular Algorithmic Capacity of the Binary Perceptron

    [https://arxiv.org/abs/2612.20896](https://arxiv.org/abs/2612.20896)

    本文通过变分公式精确确定了零间隔高斯二值感知机的正则算法容量，给出了基于谱舍入的确定性多项式时间算法，并用数值证书将该容量精确界定在0.7624附近。

    

    我们推导出一个变分公式，确定了零间隔高斯二值感知机的精确正则算法容量 $\alpha_{\mathrm{reg}}$。正则性要求在每一固定精度下对输出进行与维度无关的Lipschitz逼近。在低于 $\alpha_{\mathrm{reg}}$ 的每个固定密度处，正则算法都可以实现正间隔。该变分公式的优化解还给出了一种基于谱舍入的确定性多项式时间算法，对于独立标准化的一致次高斯 entries，该算法在整个范围内均有效。有限凸逼近可以在与 $1/\varepsilon$ 呈多项式关系的确定性时间内将 $\alpha_{\mathrm{reg}}$ 计算到绝对误差 $\varepsilon$ 以内。两个证书证明了 $0.7624006147 \leq \alpha_{\mathrm{reg}} < 0.7624262932$。在下端点处，舍入算法以高概率实现至少 $5\times10^{-7}$ 的最小归一化间隔，从而提高了……的下界（原文摘要在此处截断）。

    arXiv:2612.20896v1 Announce Type: cross  Abstract: We derive a variational formula that determines the exact regular algorithmic capacity $\alpha_{\mathrm{reg}}$ of the zero-margin Gaussian binary perceptron. Regularity requires dimension-independent Lipschitz approximation of the output at every fixed accuracy. At each fixed density below $\alpha_{\mathrm{reg}}$, regular algorithms can achieve a positive margin. The optimizer also yields a deterministic polynomial-time algorithm based on spectral rounding that works throughout this range for independent standardized uniformly subgaussian entries.   A finite convex approximation computes $\alpha_{\mathrm{reg}}$ to absolute error $\varepsilon$ in deterministic time polynomial in $1/\varepsilon$. Two certificates give $0.7624006147 \leq \alpha_{\mathrm{reg}} < 0.7624262932$. At the lower endpoint, the rounding algorithm achieves a minimum normalized margin of at least $5\times10^{-7}$ with high probability, raising the lower bound on the
    
[^256]: Delta-Softmax注意力：通过键选择性擦除与常数内存扩展实现无界召回

    Delta-Softmax Attention: Unbounded Recall with Key-Selective Erasure and Constant-Memory Scaling

    [https://arxiv.org/abs/2612.20844](https://arxiv.org/abs/2612.20844)

    该论文提出Delta-Softmax注意力机制，利用阈值余弦核对键进行选择性擦除，使持久事实零衰减且无干扰擦除容量随维度指数增长，并通过页对齐核与生存时间RoPE将训练时的软衰减转化为推理时的物理页面移除，从而以常数内存实现无界召回。

    

    长上下文推理需要在丢弃被覆盖的状态和已关闭草稿的同时，保持持久事实的可访问性。然而，仅追加（append-only）的注意力机制会导致内存线性增长，固定大小的循环结构面临严格的秩上限，而带衰减机制的注意力变体则会削弱持久事实。我们提出了Delta-Softmax注意力，通过阈值化余弦核为全注意力机制赋予键选择性擦除能力。其无干扰擦除容量随维度呈指数级增长，同时同龄的持久事实保持零衰减。页对齐核与生存时间RoPE将并行训练期间的软衰减转化为推理时的物理页面移除，从而实现0.0 B/tok的3:1混合架构，并将测试时计算扩展的渐近对数斜率加倍。Delta-Softmax解决了8倍超秩覆盖问题，并在原生预训练中以零困惑度差距移除过时页面。对于冻结模型，Zero-LoRA自蒸馏与Rein（摘要在此处截断）

    arXiv:2612.20844v1 Announce Type: cross  Abstract: Long-context reasoning must keep persistent facts accessible while discarding overwritten states and closed drafts. Yet append-only attention grows memory linearly, fixed-size recurrences hit a strict rank ceiling, and decaying attention variants weaken persistent facts. We present \textbf{Delta-Softmax Attention}, equipping full attention with key-selective erasure via a thresholded cosine kernel. Its interference-free erasure capacity scales exponentially with dimension while co-aged persistent facts have zero decay. Page-aligned kernels and Survival-Time RoPE convert soft decay during parallel training into physical page removal at inference, unlocking $0.0\text{ B/tok}$ $3{:}1$ hybrids and doubling the asymptotic log-slope of test-time compute scaling. Delta-Softmax solves $8\times$ super-rank overwriting and removes outdated pages at zero perplexity gap in native pretraining. For frozen models, Zero-LoRA self-distillation and Rein
    
[^257]: 学习在哪里学习：多智能体寻路的场景演化

    Learning Where to Learn: Scenario Evolution for Multi-Agent Pathfinding

    [https://arxiv.org/abs/2612.20811](https://arxiv.org/abs/2612.20811)

    本文提出Evo-MAPF，一个由LLM引导的演化框架，通过自动合成程序化场景生成器来扩充MAPF训练场景的多样性，弥补预定义场景族对某些协调问题覆盖不足的缺陷，从而提升学习型求解器在不熟悉地图上的泛化能力。

    

    多智能体寻路（MAPF）是一个基础的协调问题，要求多个智能体在避免碰撞的前提下导航至各自的目标。基于学习的求解器通过从专家轨迹中学习去中心化策略，将大量计算从在线规划转移到离线训练，大规模模仿学习已经产生了能力日益强大的MAPF模型。然而，预定义的场景族可能使某些协调问题在训练数据中得不到充分体现。当这些问题在不熟悉的地图上出现时，学习到的策略可能难以引导所有智能体到达目标。为了让智能体在训练中接触到更广泛的协调问题，我们提出了Evo-MAPF，一个由大语言模型（LLM）引导的演化框架，用于合成可执行代码以构建程序化的MAPF场景生成器。策略与专家之间的性能差距指导微调资源的分配，验证集上总代价的降低则……（摘要在此处被截断）

    arXiv:2612.20811v1 Announce Type: cross  Abstract: Multi-Agent Pathfinding (MAPF) is a fundamental coordination problem in which multiple agents must navigate to individual goals without collisions. Learning-based solvers shift much of the computation from online planning to offline training by learning decentralized policies from expert trajectories, and large-scale imitation learning has produced increasingly capable MAPF models. However, predefined scenario families can leave some coordination problems underrepresented in the training data. When those problems arise on unfamiliar maps, the learned policy may struggle to guide all agents to their goals. To expose agents to a wider range of coordination problems during training, we introduce Evo-MAPF, an LLM-guided evolutionary framework that synthesizes executable code for procedural MAPF scenario generators. The performance gap between the policy and the expert guides fine-tuning allocation, and validation sum-of-costs reduction sco
    
[^258]: 泛化图结构学习

    Generalized Graph Structure Learning

    [https://arxiv.org/abs/2612.20523](https://arxiv.org/abs/2612.20523)

    提出了一种新的自监督多图结构学习方法，通过随机掩码特征矩阵并利用多图结构学习进行恢复，有效提升了图表示学习对未见数据的泛化能力。

    

    自监督图结构学习因其能够揭示图结构中节点间潜在关系的能力而受到广泛关注。然而，大多数方法忽略了图表示学习的泛化能力，导致生成的表示能够很好地拟合训练目标，但对未见过的数据表现不佳。此外，现有的图融合策略通常忽略了节点的多样性，将不同的图结构对所有节点视为同等重要。在本文中，我们提出了一种新的自监督多图结构学习方法来解决上述问题。为此，我们通过两个顺序模块来提高表示学习的泛化能力。首先，我们随机掩码原始特征矩阵中的元素以生成多个特征矩阵；然后，我们进行多图结构学习来恢复被掩码的元素，旨在学习其中的随机性。

    arXiv:2612.20523v1 Announce Type: new  Abstract: Self-supervised graph structure learning has gained significant attention due to its ability to uncover latent relationships among the nodes in the graph structures. However, most of them ignore the generalization ability for graph representation learning, and thus producing representations to fit the training objective well but to unseen data bad. Besides, existing graph fusion strategies usually ignore the node diversity by treating different graph structures as equally important for all nodes. In this paper, we propose a new self-supervised multi-graph structure learning method to address the above issues. To do this, we improve the generalization ability of representation learning through two sequential modules. First, we randomly mask elements in the original feature matrix to generate multiple feature matrices. We then conduct multiple graph structure learning to recover the masked elements, aiming at learning the randomness among 
    
[^259]: RhetoriFact：解耦基于证据的LLM裁判中的真值判别与等价识别

    RhetoriFact: Dissociating Truth Discrimination from Equivalence Recognition in Evidence-Grounded LLM Judges

    [https://arxiv.org/abs/2612.20370](https://arxiv.org/abs/2612.20370)

    该论文提出RhetoriFact基准（2,445个2×2因子设计的声明四元组，逾28万次成对比较），首次将证据支撑下LLM裁判的“真值判别”与“等价识别”解耦：证据几乎完全消除修辞化虚假声明的干扰（胜出率降至≤0.4%），但模型在将证据等同的声明对判为平局时仍大面积失败（失败率22.2%–94.7%）。

    

    LLM裁判被广泛用于事实核查与偏好排序，然而在提供了明确证据之后，修辞风格是否仍会左右其判断，目前尚不清楚。为此，我们将成对评估分解为两种行为模式：真值判别（区分有证据支撑与被证据反驳的声明）和等价识别（在证据支撑程度相同的声明之间判定平局）。我们构建了RhetoriFact——由2,445个经过验证的WiCE声明四元组组成、采用2×2因子设计（真/假 × 中性/修辞框架）的数据集——并在超过280,000次双向比较、无证据对照组以及多句合成任务上评估了八个前沿LLM。我们发现了一个显著的不对称现象：真实证据能在因果层面保障真值判别，使经过修辞化包装的虚假声明的胜出率从8.7%–28.6%（无证据情形）骤降至≤0.4%；然而，等价识别在22.2%–94.7%的证据相同的声明对上失败（11.4%–77.8……

    arXiv:2612.20370v1 Announce Type: new  Abstract: LLM judges are widely used for fact-checking and preference ranking, yet it remains unclear whether rhetorical style still sways them once explicit evidence is provided. We address this by separating pairwise evaluation into two behavioral regimes: truth discrimination (separating supported from contradicted claims) and equivalence recognition (declaring a tie between equally supported claims). Using RhetoriFact---2,445 validated WiCE claim quadruples in a $2\times2$ factorial design (Truth/Falsehood $\times$ Neutral/Rhetorical framing)---we evaluate eight frontier LLMs across 280,000+ bidirectional comparisons, ungrounded controls, and multi-sentence syntheses. We uncover a sharp asymmetry: oracle evidence causally secures truth discrimination, collapsing rhetorical falsehood wins from $8.7\%\text{--}28.6\%$ (ungrounded) to $\le 0.4\%$, yet equivalence recognition fails on $22.2\%\text{--}94.7\%$ of identical pairs ($11.4\%\text{--}77.8
    
[^260]: 基于观测的软序保持模仿学习

    Soft Order-Preserving Imitation Learning from Observations

    [https://arxiv.org/abs/2612.19790](https://arxiv.org/abs/2612.19790)

    该论文提出ROPI方法，基于正则化最优传输框架实现软序保持的从观测模仿学习，在保留专家相对时间顺序信息的同时避免刚性对齐，在20个连续控制任务上持续优于现有方法。

    

    在本文中，我们研究了如何在从观测中进行模仿学习（IfO）时恰当地保留专家的时间信息。现有方法要么忽视时间结构，要么基于绝对时间步同步或单调进展施加脆弱的约束，这在执行速度变化或存在重复运动阶段时可能会排除有效的对应关系。我们提出了ROPI，一种建立在正则化最优传输框架上的软序保持IfO方法。ROPI在原始基于Wasserstein的公式中引入了逆差矩以鼓励相对顺序一致的匹配，并采用结构化KL正则化器以保留合理的异步替代方案。二者以互补的方式促进相对顺序的保持，而不强制执行刚性对齐。在20个连续控制任务上的实验表明，ROPI在最终性能上持续优于现有方法。

    arXiv:2612.19790v1 Announce Type: new  Abstract: In this paper, we study how to appropriately preserve expert temporal information in Imitation Learning from Observa?tion (IfO). Existing methods either overlook temporal struc?ture or impose brittle constraints based on absolute timestep synchronization or monotonic progress, potentially excluding valid correspondences under variations in execution speed or recurring motion phases. We propose ROPI, a soft order?preserving IfO method built on a regularized optimal transport framework. ROPI augments the original Wasserstein-based formulation with an inverse-difference moment to encourage relative-order-consistent matches and a structured KL regular?izer to preserve plausible asynchronous alternatives. Together, they promote relative-order preservation in complementary ways without enforcing rigid alignment. Experiments on 20 continuous-control tasks demonstrate that ROPI consistently outperforms existing methods in final performance while
    
[^261]: PoFormer：用于长度泛化的循环指针寻址机制

    PoFormer: Recurrent Pointer Addressing for Length Generalization

    [https://arxiv.org/abs/2612.19518](https://arxiv.org/abs/2612.19518)

    PoFormer通过将循环状态分解为控制器状态和指针状态，并利用指针注意力头维护和更新活动地址，使Transformer能够精确遍历长序列并实现长度泛化。

    

    长度泛化要求在短序列上训练的模型能够在更长的输入上复用相同的计算。循环Transformer提供了循环计算能力，但不会显式保留之前注意过的位置，这使得当重复符号导致内容匹配产生歧义，或当下一个地址依赖于当前状态或检索到的内容时，精确遍历变得困难。我们提出了PoFormer，一种循环Transformer，其循环状态被分解为两个部分：承载中间计算的控制器状态和跟踪当前活动内存位置的指针状态。选定的注意力头作为指针头，在输入上维护和更新活动地址，从而实现局部地址移动和全局的内容条件跳转，同时保留基于内容的检索能力。我们用P-RASP（RASP语言的循环指针扩展）对这一机制进行了形式化，并构造性地证明PoFormer可以模拟P-RASP程序。

    arXiv:2612.19518v1 Announce Type: cross  Abstract: Length generalization requires a model trained on short sequences to reuse the same computation on longer inputs. Looped Transformers provide recurrent computation but do not explicitly retain previously attended locations, making precise traversal difficult when repeated symbols render content matching ambiguous or when the next address depends on the current state or retrieved content. We introduce PoFormer, a recurrent Transformer whose recurrent state is factorized into a controller state that carries intermediate computation and a pointer state that tracks the active memory location. Selected attention heads act as pointer heads that maintain and update active addresses over the input, enabling local address shifts and global content-conditioned jumps while preserving content-based retrieval. We formalize this mechanism with P-RASP, a recurrent pointer extension of RASP, and constructively show that PoFormer can simulate P-RASP pr
    
[^262]: 基于空中交通管制转录文本条件化流匹配的生成式飞机轨迹预测

    Generative Aircraft Trajectory Prediction with Flow Matching Conditioned on Air Traffic Control Transcription

    [https://arxiv.org/abs/2612.19422](https://arxiv.org/abs/2612.19422)

    该论文提出了一种结合语义信念模型与流匹配条件轨迹预测器的概率生成方法，能够从ADS-B历史数据和不完美的ATC语音转录文本中预测飞机未来60秒的轨迹，有效处理了语音识别错误带来的不确定性和飞机响应的可变性。

    

    空中交通管制（ATC）指令可以在机动动作出现在监视数据之前揭示飞机的预期行为，但自动语音识别（ASR）错误可能会同时掩盖指令内容及其接收对象。我们开发了一个概率生成模型，利用30秒的广播式自动相关监视（ADS-B）历史数据和不完善的ATC转录文本来预测飞机未来60秒的轨迹。一个语义信念模型估计结构化指令表示上的分布，该表示描述了预期的接收对象以及横向、垂直和速度指令。一个通过流匹配训练的条件轨迹预测器为采样得到的指令表示生成未来轨迹。这两个模型共同考虑了转录文本解释中的不确定性以及飞机响应的可变性。训练过程使用录制的ADS-B轨迹，并配以合成的ATC转录文本和模拟的转录错误。我们评估……

    arXiv:2612.19422v1 Announce Type: new  Abstract: Air traffic control (ATC) advisories can reveal intended maneuvers before they appear in surveillance data, but automatic speech recognition (ASR) errors can obscure both the instruction and its recipient. We develop a probabilistic generative model that predicts an aircraft's next 60 seconds of trajectory from 30 seconds of Automatic Dependent Surveillance-Broadcast (ADS-B) history and an imperfect ATC transcript. A semantic belief model estimates a distribution over structured instruction representations describing the intended recipient and lateral, vertical, and speed advisories. A conditional trajectory predictor trained with flow matching generates future trajectories for sampled representations. Together, these models account for uncertainty in transcript interpretation and variability in aircraft response. Training uses recorded ADS-B trajectories paired with synthetic ATC transcripts and simulated transcription errors. We evalua
    
[^263]: PurCA：一种基于物理的心脏数字孪生生成模型

    PurCA: a physics-based generative model for cardiac digital twins

    [https://arxiv.org/abs/2612.19380](https://arxiv.org/abs/2612.19380)

    该研究提出基于物理的生成模型PurCA，将机理模型嵌入变分自编码器，利用数百万心室模拟和数十万心电图训练，可仅凭常规临床检查（如心电图、超声等）生成患者特异性的心脏数字孪生，摆脱了对高级成像和昂贵个性化校准的依赖。

    

    心脏数字孪生有望彻底变革心血管疾病诊疗，但其广泛应用受到对高级成像技术的需求以及计算密集型患者个性化校准的限制。本文提出PurCA，这是一种基于物理的生成模型，可实现准确、可扩展且真正多模态的心脏数字孪生。基于超过三百万个经过精心筛选的高保真心室模拟，PurCA将机理模型嵌入变分自编码器中，并从五十余万份临床心电图中学习心脏解剖结构与电生理活动的联合分布。PurCA能够以所支持的临床测量手段的任意组合为条件（从常规心电图、超声心动图和胸部X光片到磁共振和计算机断层扫描成像），生成患者特异性的数字孪生分布。在七名接受心脏再同步化治疗的患者中，无需影像检查即可推断出的左心室激动情况与实际结果相符。

    arXiv:2612.19380v1 Announce Type: new  Abstract: Cardiac digital twins promise to transform cardiovascular care, but their widespread adoption is limited by the need for advanced imaging and computationally intensive patient-specific calibration. Here we present PurCA, a physics-based generative model for accurate, scalable and genuinely multimodal cardiac digital twins. Using more than three million curated, high-fidelity ventricular simulations, PurCA embeds a mechanistic model within a variational autoencoder, learning a joint distribution of cardiac anatomy and electrophysiology from more than half a million clinical ECGs. PurCA generates patient-specific distributions of digital twins conditioned on any combination of supported clinical measurements, from routine ECGs, echocardiography and chest X-rays to magnetic resonance and computed tomography imaging. In seven patients undergoing cardiac resynchronisation therapy, left ventricular activation inferred without imaging agreed wi
    
[^264]: 贝叶斯卷积神经网络的平均场变分训练

    Mean-Field Variational Training of Bayesian Convolutional Neural Networks

    [https://arxiv.org/abs/2612.19337](https://arxiv.org/abs/2612.19337)

    本文将基于平均场分析、只保留期望损失梯度主导阶贡献的Minimal-VI训练方案扩展到卷积神经网络，在单目深度估计任务中大幅降低了贝叶斯卷积神经网络变分训练的计算开销。

    

    变分推断被广泛用于近似贝叶斯神经网络中难以求解的后验分布。然而，对变分目标函数梯度进行蒙特卡洛估计会使训练在计算上非常昂贵。受贝叶斯神经网络平均场分析最新进展的启发，我们将文献中提出的Minimal-VI训练方案适配到卷积架构中。其核心思想是在大宽度极限下保留期望损失梯度的主导阶贡献，从而降低变分训练的计算成本。特别地，我们研究了一个用于单目深度估计的浅层贝叶斯卷积神经网络，并将标准的蒙特卡洛变分训练与Minimal-VI进行比较。在NYU Depth v2数据集上的数值实验表明，Minimal-VI在以适度的增加为代价的前提下，大幅缩短了训练时间。

    arXiv:2612.19337v1 Announce Type: cross  Abstract: Variational inference is widely used to approximate intractable posterior distributions in Bayesian neural networks. However, the Monte Carlo estimation of gradients of the variational objective can make training computationally expensive. Motivated by recent developments in the mean-field analysis of Bayesian neural networks, we adapt the Minimal-VI training scheme introduced in \cite{Descours2023LawOL} to convolutional architectures. The underlying idea is to retain the leading-order contributions of the expected-loss gradient in the large-width regime, thereby reducing the computational cost of variational training. In particular, we consider a shallow Bayesian convolutional neural network for monocular depth estimation and compare standard Monte Carlo variational training with Minimal-VI. Numerical experiments on the NYU Depth v2 dataset show that Minimal-VI substantially reduces training time at the expense of a moderate increase 
    
[^265]: 不带思维链时Transformer无法实现的可计算函数

    Computable Functions not Realized by Transformers without CoT

    [https://arxiv.org/abs/2612.19070](https://arxiv.org/abs/2612.19070)

    本文证明在Schanuel猜想之下，不带思维链的Transformer无法表示所有全可计算函数，并提出一个在许多情况下无需任何猜想的通用架构不完备性判据。

    

    Vaswani等人提出的Transformer架构在应用中取得了极大的成功。在理论层面，Pérez、Barceló和Marinković已经证明，如果允许思维链，Transformer是图灵完备的。当不允许思维链时，人们普遍预期并非每一个全可计算函数都能被Transformer模拟，但据我们所知，这一结论尚未在一般情形下得到证明。我们证明，在超验数理论中一个被广泛接受的猜想（Schanuel猜想）之下，具有实数权重、任意位置编码和softmax注意力的Transformer，无法表示从有限字母表上的词到{0,1}的每一个全可计算函数。事实上，我们证明了一个适用于多种架构的一般性不完备判据，在许多情况下该判据完全不依赖任何猜想。

    arXiv:2612.19070v1 Announce Type: cross  Abstract: The transformer architecture of Vaswani et al. has been extremely successful in applications. On theoretical grounds, P\'erez--Barcel\'o--Marinkovi\'c have shown that transformers are Turing complete if we allow chain of thought (CoT). When CoT is not allowed, the general expectation is that not every total computable function can be simulated by transformers, but as far as we know this has not been proved in general. We prove that under a widely accepted conjecture from transcendental number theory (Schanuel's conjecture) transformers with real weights, arbitrary positional encoding, and softmax attention, cannot represent every total computable function from words on a finite alphabet to $\{0,1\}$. In fact, we prove a general incompleteness criterion applicable to several architectures that, in many cases, requires no conjecture at all.
    
[^266]: HARVEST：利用已验证经验的类比救援实现语言智能体自训练

    HARVEST: Harnessing Analogical Rescue from Verified Experience for Self-Training Language Agents

    [https://arxiv.org/abs/2612.17878](https://arxiv.org/abs/2612.17878)

    HARVEST是一个自训练框架，当语言智能体在某些问题上失败时，通过类比其在其他问题上的已验证轨迹中的相似情况逐步引导智能体，从而为失败问题生成可验证的轨迹用于自训练。

    

    自训练通过在语言智能体自身的轨迹上进行微调来提升其能力。智能体无法解决的问题无法为自训练提供已验证的轨迹。现有方法通过从智能体失败轨迹中提取的额外引导来获得这些问题的已验证轨迹。然而，从失败轨迹中提取引导面临两个挑战：轨迹在哪里失败，以及如何纠正它。我们提出了HARVEST，这是一个自训练框架，通过类比智能体在其他问题上的已验证轨迹中的相似情况，来引导智能体解决每个失败的问题。在每次迭代中，智能体首先在没有引导的情况下尝试未解决的训练问题。对于仍然失败的问题，HARVEST执行类比救援：在每一步，它根据问题与之前（内容截断）的相似性，从其他问题的已验证轨迹中检索动作来引导智能体。

    arXiv:2612.17878v1 Announce Type: cross  Abstract: Self-training improves a language agent by fine-tuning it on its own trajectories. Questions that the agent fails to solve provide no verified trajectories for self-training. Existing methods obtain verified trajectories for these questions through additional guidance derived from the agent's failed trajectories. However, deriving guidance from failed trajectories faces two challenges: where a trajectory fails and how to correct it. We introduce HARVEST, a self-training framework that guides the agent on each failed question by analogy to similar situations in its verified trajectories on other questions. In each iteration, the agent first attempts the unsolved training questions without guidance. For the questions that it still fails, HARVEST performs analogical rescue: at every step, it guides the agent with actions retrieved from its verified trajectories on other questions, according to the similarity of the question, the previous 
    
[^267]: 诊断与缓解酵母基因缺失表型预测中响应空间恢复不均的问题

    Diagnosing and Mitigating Uneven Response-Space Recovery in Yeast Gene-Deletion Phenotype Prediction

    [https://arxiv.org/abs/2612.17759](https://arxiv.org/abs/2612.17759)

    该研究揭示了酵母基因缺失表型预测中样本平均式的优化与评估会掩盖少样本响应区间的系统性预测失败，并提出响应空间误差自适应重加权（RSER）方法来诊断和缓解这种响应空间恢复不均的问题。

    

    预测酵母中基因缺失在特定条件下的表型效应是功能基因组学的核心任务，可用于表征基因功能并对未测量的扰动进行优先排序。然而，这些预测任务通常被表述为回归问题，并使用样本平均的目标函数和指标进行优化与评估。这种平均化会更多地关注响应值密集分布的区域，同时掩盖在稀疏观测但可能富含信息的响应区间中出现的系统性预测失败。我们在十个酵母表型数据集、多种基于序列的基因表示以及多种预测架构上研究了这一问题，发现良好的总体性能始终与少样本响应区间中显著较差的恢复能力并存。我们提出了响应空间误差自适应重加权（Response-Space Error-Adaptive Reweighting, RSER），它根据响应空间的误差情况分配基线优化精力……（摘要原文在此处截断）

    arXiv:2612.17759v1 Announce Type: cross  Abstract: Predicting the condition-specific phenotypic effects of gene deletions in yeast is a central task in functional genomics for characterizing gene function and prioritizing unmeasured perturbations. However, these prediction tasks are commonly formulated as regression problems and optimized and evaluated using sample-averaged objectives and metrics. Such averaging can place greater emphasis on densely populated response regions while obscuring systematic prediction failures in sparsely observed but potentially informative portions of the response range. We study this problem across ten yeast phenotype datasets, multiple sequence-derived gene representations, and several predictive architectures, and find that favorable aggregate performance consistently coexists with substantially poorer recovery in few-shot response regions. We introduce Response-Space Error-Adaptive Reweighting (RSER), which allocates baseline optimization effort accor
    
[^268]: DSALT：具有自适应窗口与内容选择地标点的稀疏注意力

    DSALT: Sparse Attention with Adaptive Windows and Content-Selected Landmarks

    [https://arxiv.org/abs/2612.17467](https://arxiv.org/abs/2612.17467)

    提出DSALT动态稀疏注意力方法，让每个词元通过自行预测大小的局部窗口和基于范数评分选出的地标词元来计算注意力，将每词元成本从O(Ld)降至O((w+k)d)，同时保持每层注意力矩阵的Dobrushin系数ρ≥0.955，有效缓解稠密注意力导致的表示向平均值收缩问题。

    

    Softmax注意力从不赋予精确的零值，因此每个词元都会与之前所有词元混合，每一层都会将表示拉向一个共同的平均值。我们用每个注意力矩阵的Dobrushin系数ρ来衡量这种拉动效应（ρ<1表示该层发生收缩）：在我们训练的所有模型中，稠密注意力均发生收缩，且在最深层收缩最严重（48层的平均ρ=0.766±0.004）。为了在不丢失远距离上下文的情况下减少这种重叠，我们提出了DSALT（带地标词元的动态稀疏注意力）：每个词元关注一个由其自行预测大小的局部窗口，以及通过基于范数的评分选择出的少量远距离地标词元，每个词元的计算成本为O((w+k)d)而非O(Ld)。远距离词元仅在地标点上重叠，DSALT在所有模型的每一层都能保持ρ≥0.955。仅有高ρ并不能说明问题：滑动窗口的ρ=1，因为它从不关注远处。因此我们将远距离上下文替换为不相关的（摘要在此处截断）

    arXiv:2612.17467v1 Announce Type: new  Abstract: Softmax attention never assigns an exact zero, so every token mixes with every earlier one and each layer pulls representations toward a common average. We measure this pull with the Dobrushin coefficient $\rho$ of each attention matrix ($\rho<1$ means the layer contracts): dense attention contracts in every model we trained, most in the deepest (mean $\rho=0.766\pm0.004$ over 48 layers). To reduce this overlap without losing the distant context, we propose DSALT (Dynamic Sparse Attention with Landmark Tokens): each token attends to a local window whose size it predicts, plus a few distant landmark tokens chosen by a norm-based score, at a cost per token of $O((w+k)d)$ instead of $O(Ld)$. Distant tokens overlap only on the landmarks, and DSALT keeps $\rho\ge0.955$ in every layer of every model. A high $\rho$ alone proves little: a sliding window has $\rho=1$ because it never looks far. We thus replace the distant context with unrelated t
    
[^269]: HIAC：面向格点到站点天气预报的历史新息感知校正方法

    HIAC: Historical Innovation-Aware Correction for Grid-to-Station Weather Forecasting

    [https://arxiv.org/abs/2612.16952](https://arxiv.org/abs/2612.16952)

    该论文提出显式背景校正框架HIAC，通过低秩傅里叶神经算子、方向性邻域差分与历史新息驱动的残差校正，解决格点到站点天气预报中的动态空间关系失配与站点-格点尺度失配两大难题。

    

    准确的站点级天气预报能够支撑可再生能源功率预测和与天气相关的灾害预警。天气基础模型可以提供区域格点化预报，但在站点适配中面临两类失配问题：固定的站点邻域无法充分捕捉依赖天气状况的非局域关系，造成动态空间关系失配；同时有限的格点分辨率限制了局地细节的表达，造成站点-格点尺度失配。我们提出HIAC，一个将区域编码与历史新息驱动的残差校正相结合的显式背景校正框架。其中，低秩傅里叶神经算子用于捕捉非局域关系，方向性邻域差分与无约束卷积用于编码局地变化。天气上下文信息以及这些特征的相对强弱和差异引导它们自适应地融合为站点背景估计。历史观测揭示了局地变化……（摘要在此处被截断）

    arXiv:2612.16952v1 Announce Type: new  Abstract: Accurate station-level weather forecasting supports renewable energy power forecasting and weather-related disaster warnings. Weather foundation models provide regional gridded forecasts, but station adaptation faces two mismatches: fixed station neighborhoods inadequately capture weather-dependent nonlocal relationships, creating dynamic spatial-relation mismatch, while finite grid resolution limits local detail, creating station-grid scale mismatch. We propose HIAC, an explicit background-correction framework integrating regional encoding with historical innovation-driven residual correction. A low-rank Fourier neural operator captures nonlocal relationships, while directional neighborhood differencing and unconstrained convolutions encode local variations. Weather context and the relative strengths and differences of these features guide their adaptive fusion into station background estimates. Historical observations reveal local vari
    
[^270]: SPOT：基于特征存在性引导的医疗数据梯度反演攻击

    SPOT: Feature Presence Guided Gradient Inversion Attacks on Healthcare Data

    [https://arxiv.org/abs/2612.16802](https://arxiv.org/abs/2612.16802)

    提出了SPOT攻击方法，利用特征存在性来引导梯度反演过程，有效解决了现有方法在攻击高维、稀疏、离散的医疗临床记录数据以及大批量梯度混合场景下的局限性。

    

    梯度反演攻击（GIAs）对联邦学习（FL）构成了严重的隐私威胁，因为它们使攻击者能够从共享的梯度中重构出私有训练数据。然而，现有的大多数梯度反演攻击主要针对图像数据，忽视了一个关键的隐私敏感应用领域，即医疗数据的临床记录。与图像不同，临床记录通常被表示为高维、稀疏且离散的多热向量。这种数据独特的离散性质使得现有的基于图像的优化方法无法直接应用。针对这种数据类型的现有攻击仍存在两大主要局限：一些方法在大批量情况下会失效，因为多个样本的梯度变得高度混合；另一些方法则依赖辅助数据来引导重构过程，使其有效性高度依赖于辅助数据与邻近数据之间的分布相似性。

    arXiv:2612.16802v1 Announce Type: new  Abstract: Gradient inversion attacks (GIAs) pose a serious privacy threat to federated learning (FL), as they enable an adversary to reconstruct private training data from shared gradients. However, most existing GIAs primarily focus on image data and overlook a critical privacy-sensitive application domain, i.e., clinical records of healthcare data. Unlike images, clinical records are often represented as high-dimensional, sparse, and discrete multi-hot vectors. The unique discrete nature of this data makes existing image-based optimization methods unsuitable for direct application. Existing attacks targeting this data type still suffer from two major limitations. Some methods fail under large batch sizes because the gradients of multiple samples become highly mixed. Others rely on auxiliary data to guide the reconstruction process, making their effectiveness highly dependent on the distributional similarity between the auxiliary data and the vic
    
[^271]: 通过耦合直接反馈动力学学习反向传播

    Learning to Backpropagate via Coupled Direct Feedback Dynamics

    [https://arxiv.org/abs/2612.16729](https://arxiv.org/abs/2612.16729)

    该论文提出直接反馈传播（DFP），通过在反馈连接上引入局部损失，使反馈连接的学习动力学收敛到与反向传播权重转置链一致的时变平衡点，从而让反馈连接能自适应前向权重的变化，克服固定DFA的性能局限。

    

    直接反馈对齐（DFA）被提出作为反向传播（BP）的一种局部学习替代方案，它通过固定的随机反馈连接将误差直接投影到每一层，从而克服了BP顺序反向传递所带来的反向锁定问题。然而，与BP相比，DFA的性能较为有限，其主要原因在于其反馈连接保持固定，无法适应不断演变的前向连接，降低了深层网络中信用分配的准确性。在这项工作中，我们提出了直接反馈传播（DFP），通过在反馈连接上引入局部损失来解决这一局限，这些局部损失诱导出的学习动力学的时变平衡点恰好与转置前向权重的链相一致。我们从理论和实验上证明，在快速反馈动力学与较慢前向动力学之间存在时间尺度分离的条件下，反馈连接能够在整个训练过程中跟踪这一平衡点。

    arXiv:2612.16729v1 Announce Type: new  Abstract: Direct feedback alignment (DFA) has been proposed as a local-learning alternative to backpropagation (BP), projecting errors directly to each layer via fixed, random feedback connections, overcoming the backward locking imposed by BP's sequential backward pass. However, DFA exhibits limited performance compared to BP, primarily because its feedback connections remain fixed and cannot adapt to the evolving forward connections, reducing credit-assignment accuracy in deeper networks. In this work, we present direct feedback propagation (DFP), which addresses this limitation by introducing local losses on the feedback connections that induce learning dynamics whose time-varying equilibrium coincides with the chain of transposed forward weights. We theoretically and empirically demonstrate that, under a separation of timescales between fast feedback and slower forward dynamics, the feedback connections track this equilibrium throughout traini
    
[^272]: 渗透式引导：通过上下文隐式引导大语言模型行为

    Steering by Osmosis: Implicit LLM Behavior Steering through Context

    [https://arxiv.org/abs/2612.14954](https://arxiv.org/abs/2612.14954)

    该论文提出通过沿特质人格向量方向精心挑选通用数据中的上下文示例来隐式引导LLM行为，仅需5-10个语义上看似无关的示例即可显著改变模型行为特质，且不会被检测为引导指令。

    

    近期研究表明，训练数据可以在其显式内容之外影响大语言模型（LLM）的行为。我们研究来自通用数据中看似无关的上下文示例是否也能将LLM引导至目标行为特质。为验证这一点，我们通过贪婪地添加能使模型激活沿某一特质“人格向量”方向偏移的请求-响应示例来构建上下文，并考虑与已选示例之间的相互作用。在四个模型和四种特质（幻觉、邪恶、谄媚、幽默）上的实验表明，这些通常仅包含5-10个示例的上下文即可诱导强烈的行为转变。在16个实验设置中的15个里，我们的上下文优于随机选择、语义检索和逐例评分等基线方法，平均超过最强基线25.5分（0-100分制）。然而，这些上下文与目标特质的语义相似度很低，且不会被LLM评判者标记为行为引导指令。分析表明，其有效性来自于……

    arXiv:2612.14954v1 Announce Type: new  Abstract: Recent work shows that training data can affect the behavior of a large language model (LLM) beyond their explicit content. We study whether seemingly unrelated in-context examples from general-purpose data can similarly steer an LLM toward a target behavioral trait. To test this, we build contexts by greedily adding request-response examples that shift model activations along a trait's persona vector, accounting for interactions with those already chosen. Across four models and four traits (hallucination, evil, sycophancy, and humor), these contexts, typically 5-10 examples each, induce strong behavioral shifts. Our contexts outperform random, semantic-retrieval, and per-example scoring baselines in 15 of 16 settings, exceeding the strongest baseline by 25.5 points on average (0-100). Yet they show low semantic similarity to the trait and are not flagged as behavior steering instructions by an LLM judge. Analysis suggests that their eff
    
[^273]: 熵正则化平均场优化的有限粒子偏差修正

    Finite-particle bias correction for entropy-regularised mean-field optimisation

    [https://arxiv.org/abs/2612.13331](https://arxiv.org/abs/2612.13331)

    本文显式刻画了熵正则化平均场优化中有限粒子近似的首阶系统性偏差，并据此构造出两种可实现的偏差修正方法，可证明地消除首阶偏差，从而更精确地逼近平均场极小值点。

    

    熵正则化的平均场优化问题广泛出现在计算统计学和机器学习中，包括面向预测的不确定性量化以及平均场神经网络的训练。遗憾的是，求解这类问题具有挑战性：极小值点通常只能通过不动点方程隐式刻画，而无法通过可逐点计算的非归一化密度来表示。为克服这一挑战，一种方法是构造极小值点的适当有限粒子近似。虽然这种方法在计算上很方便，但对于任何有限数量的粒子，它都会引入系统性偏差。在本文中，我们显式刻画了该偏差的首项，并利用所得的展开式构造了两种可实现的偏差修正方法。这两种方法均可证明消除首阶偏差，从而得到对平均场极小值点更精确的近似。

    arXiv:2612.13331v1 Announce Type: cross  Abstract: Entropy-regularised mean-field optimisation problems arise across computational statistics and machine learning, including in predictively oriented uncertainty quantification and the training of mean-field neural networks. Unfortunately, solving such problems is challenging: the minimiser is generally only characterised implicitly via a fixed-point equation, rather than through an unnormalised density that can be evaluated pointwise. To overcome this challenge, one approach is to construct a suitable finite-particle approximation to the minimiser. Whilst computationally convenient, this approach introduces a systematic bias for any finite number of particles. In this paper, we explicitly characterise the leading term in this bias, and use the resulting expansion to construct two implementable bias corrections. Both provably eliminate the leading-order bias, thus yielding more accurate approximations to the mean-field minimiser.
    
[^274]: SRGuard：针对LLM智能体中间接提示注入的分步推理防护

    SRGuard: Step-by-Step Reasoning Guard Against Indirect Prompt Injection in LLM Agents

    [https://arxiv.org/abs/2612.12436](https://arxiv.org/abs/2612.12436)

    SRGuard通过服务器预置安全规则约束推理空间并利用固定溯源问题引导分步推理，借助LoRA微调的Qwen3-8B审计器对工具调用进行四级判定，在保持高任务完成度的同时将LLM智能体面临的间接提示注入攻击成功率降至3.5%以下。

    

    间接提示注入（IPI）在工具响应中嵌入恶意指令，诱使大型语言模型（LLM）智能体发起未经授权的工具调用。现有防御方法要么留下较高的攻击成功率（ASR），要么以任务完成度显著下降为代价来阻止大多数攻击。我们提出了SRGuard，它通过引导式分步推理对每次工具调用得出判定结论。服务器预先填写的安全规则约束了推理空间，固定的溯源问题引导审计器追踪调用参数和触发词的来源，然后输出四级判定结论。由采用低秩适配（LoRA）微调的Qwen3-8B审计器与防御服务器共同构成SRGuard。在七个AgentDojo和AgentDyn测试集上，与11种基线防御方法相比，SRGuard在AgentDojo上的攻击成功率仅为0.8%至2.3%，在AgentDyn上为1.1%至3.5%，同时其任务完成度（Utility）超过了CaMeL、DRIFT和Progen。

    arXiv:2612.12436v1 Announce Type: cross  Abstract: Indirect prompt injection (IPI) embeds malicious instructions in tool responses and induces large language model (LLM) agents to issue unauthorized tool calls. Existing defenses either leave a high attack success rate (ASR) or block most attacks at the cost of a marked drop in task completion. We propose SRGuard, which derives the verdict on each tool call through guided step-by-step reasoning. Security rules prefilled by the server constrain the reasoning space, and fixed provenance questions guide the auditor in tracing the sources of the call arguments and trigger words before it outputs a four-level verdict. The auditor, Qwen3-8B fine-tuned with low-rank adaptation (LoRA), and a defense server together constitute SRGuard. On the seven AgentDojo and AgentDyn suites, against 11 baseline defenses, SRGuard reaches an ASR of 0.8% to 2.3% on AgentDojo and 1.1% to 3.5% on AgentDyn, where its Utility exceeds that of CaMeL, DRIFT and Progen
    
[^275]: 深度学习中优化的本质

    The Nature of Optimization in Deep Learning

    [https://arxiv.org/abs/2612.12284](https://arxiv.org/abs/2612.12284)

    该论文从“步长在即时下降与跨特征方向探索保护之间如何分配”的视角解释了训练后期梯度大而损失不再下降的现象，并通过最大化带符号下界 $Z_{\mathrm{YH}}$ 导出新优化器 YHO，在特定条件下精确退化为 Muon。

    

    在训练后期，梯度可能仍然很大，而损失却几乎不再下降。优化器是否已经耗尽了可用的下降空间，并陷入围绕某个局部极小值的振荡？为了回答这个问题，我们考察多次更新之后还剩下怎样的运动。运动可以在一个方向上相互抵消，而在另一个方向上不断累积。一个陡峭的峡谷使这一点变得具体：跨越峡谷两侧的大步可能彼此抵消，而沿倾斜谷底的小步却持续累加。当峡谷壁限制了步长时，进一步的进展取决于步长如何分配。梯度对齐可以最大化即时下降；有效的探索则在优化器尚不知道哪些特征方向将持续存在之前，保护跨特征方向的下降能力。我们以同一个共享参照来度量这种保护作用。最大化带符号下界 $(Z_{\mathrm{YH}})$ 给出 YHO，并在各向同性输入、零信号尺度的条件下恢复出精确的 Muon 优化器。这种分配方式预测了一种先付出代价、后获得收益的模式。

    arXiv:2612.12284v1 Announce Type: cross  Abstract: Late in training, gradients can remain large while the loss barely falls. Has the optimizer exhausted the available descent and settled into an oscillation around a local minimum? To answer this, we ask what motion remains after several updates. Movement can cancel in one direction and accumulate in another. A steep valley makes this concrete. Large steps across its walls can undo one another while small steps down its sloping floor keep adding up. When the walls limit step length, further progress depends on how that step is allocated. Gradient alignment maximizes immediate descent. Effective exploration protects descent across feature directions before the optimizer knows which will persist. We measure this protection against one shared reference. Maximizing the signed floor $(Z_{\mathrm{YH}})$ gives YHO and recovers exact Muon for isotropic inputs at zero signal scale. This allocation predicts an early cost and a later gain when dom
    
[^276]: 注意底线：时序视频基准测试中有多少内容根本不需要观看视频？

    Mind the Floor: How Much of a Temporal Video Benchmark Needs No Video?

    [https://arxiv.org/abs/2612.11940](https://arxiv.org/abs/2612.11940)

    该论文揭示时序视频基准测试存在严重的“无视频下限”问题：一个从不观看任何视频帧的简单预测器即可达到最佳已发表成绩的79%，说明这些基准在很大程度上只依赖标注数据的时长与边界分布统计特征，而非模型真正的视频时序理解能力。

    

    时序视频基准测试本应奖励那些真正观看视频的模型。我们证明，在很大程度上，它们奖励的其实是标注数据的两个统计特征：标注时刻持续多久，以及事件边界分布得多么均匀。一个从不读取任何帧的预测器（直接返回整个视频、一个固定窗口或规则网格分布的边界）在九个主要定位基准的中位数上获得最佳已发表成绩的79%（在15个有已发表对比结果的基准上为47%），在九个基准中的六个上达到或超过大多数已发表的视频大语言模型，并在平均F1指标上与一个强监督边界检测器打平。在我们自己的实验中，八个开源视频大语言模型中有三个在ActivityNet Captions上的得分低于“预测整个视频”这一基线，且在一项探索性对照实验中，两个前沿模型仅比该基线高3到4分——尽管打乱帧序会使它们损失12到19分。这些标签还决定了哪些模型能够排名第一。

    arXiv:2612.11940v1 Announce Type: cross  Abstract: Temporal video benchmarks are meant to reward models that watch the video. We show that, to a large degree, they reward two statistics of the annotations instead: how long the annotated moments last, and how evenly event boundaries are spaced. A predictor that never reads a frame (returning the whole video, a fixed window, or a regular grid of boundaries) earns 79% of the best published score on the median of nine main grounding benchmarks (47% across all 15 with a published comparison), is at or above most published video LLMs on six of nine, and ties a strong supervised boundary detector on Avg F1. In our own runs, three of eight open video LLMs score below predicting the whole video on ActivityNet Captions, and in an exploratory control two frontier models are only 3 to 4 points above it, although shuffling their frames costs them 12 to 19. The labels also decide which models rank first. Scored against the original labels and the Ti
    
[^277]: JudgeFolio：像投资组合一样加权LLM评判者，并利用跨标注预算的训练先验

    JudgeFolio: Weighting LLM Judges Like a Portfolio with Training Priors Across Labeling Budgets

    [https://arxiv.org/abs/2612.10937](https://arxiv.org/abs/2612.10937)

    提出JudgeFolio，首个将LLM评判者加权建模为投资组合问题、通过最大化夏普比率并结合来自历史任务的训练先验来选择和加权评判者的方法，且先验随标注预算增加而自动减弱。

    

    代替人工标注者为数据项打标签的LLM评判者通常被等权对待，或根据其在少量人工标注项上的准确率进行加权。我们将评判者加权问题建模为一个投资组合问题：每个评判者是一个资产，其在某个数据项上的收益为其正确性（1或0）减去随机猜测水平。我们提出JudgeFolio，据我们所知，这是首个通过最大化该投资组合的夏普比率来选择和加权LLM评判者的方法，当多个评判者共同犯错时，该比率的分母会增大。由于仅凭少量标注项难以准确估计评判者收益的均值和协方差，JudgeFolio从历史任务中为每个评判者引入训练先验。技能先验仅迁移评判者历史准确率中无法被其与评判者多数投票的一致性所解释的部分；相关性先验则为评判者收益的平均相关性。随着标注项数量的增加，这两个先验所起的作用会逐渐减小。JudgeFolio-1是一个简化版本，其权重具有闭式解。

    arXiv:2612.10937v1 Announce Type: new  Abstract: LLM judges that label items in place of human annotators are usually weighted equally, or by their accuracy on a few hand-labeled items. We cast judge weighting as a portfolio problem. Each judge is an asset whose return on an item is its correctness (1 or 0) minus the chance level. We propose JudgeFolio, to our knowledge the first method that selects and weights LLM judges by maximizing the Sharpe ratio of this portfolio, whose denominator grows when judges err together. The mean and covariance of judge returns are poorly estimated from a few labeled items, so JudgeFolio takes a training prior for each from historical tasks. The skill prior transfers only the part of a judge's historical accuracy not explained by agreement with the judges' majority vote; the correlation prior is the average correlation of judge returns. Both carry less weight as more items are labeled. JudgeFolio-1 is a simplified version with closed-form weights from f
    
[^278]: 人格驻留在窗口中：激活会遗忘，文本会记忆

    Persona Lives in the Window: Activation Forgets, Text Remembers

    [https://arxiv.org/abs/2612.09642](https://arxiv.org/abs/2612.09642)

    本文通过干预实验证明，对话人格的漂移仅存在于上下文窗口的文本中而非模型隐藏状态中（激活扰动会被遗忘，写入文本可携带、覆盖或复位人格），并提出一个单参数追踪定律来预测人格复位动力学，其参数能以4倍之差区分不同模型架构。

    

    arXiv:2612.09642v1 公告类型： cross 摘要：当对话人格发生漂移时，这种漂移究竟存在于何处：是存在于模型向前传递的隐藏状态中，还是存在于上下文窗口本身的文本中？我们通过干预实验来回答这个问题，答案是窗口。对激活施加的强制干预不会留下任何特定于向量的痕迹，并且在一个回合内就会被遗忘。写入窗口的升级式文本会带动人格随之变化；中性文本会将其覆盖；一旦停止写入，已漂移的人格就会立即复位——窗口承载的是被写入的内容，而不是被要求的内容。在复位轨迹上，其动力学是可预测的：一个单参数追踪律 x_{t+1} = alpha*x* + (1-alpha)*x_t（设定点通过测量获得，采用留一轨迹法验证）能以4倍的差距区分不同架构（alpha = 0.98±0.05 与 0.22±0.04）。在升级轨迹上重新拟合时，该定律对于Qwen退化为仅依赖历史（alpha = 0.03），而Llama的速率保持不变（0.22）：追踪行为依赖于实验协议，而架构差异……

    arXiv:2612.09642v1 Announce Type: cross  Abstract: When a conversational persona slides, where does the slide live: in a hidden state the model carries forward, or in the text of the window itself? We answer by intervention, and the answer is the window. Force applied to the activations leaves no vector-specific trace and is forgotten within a turn. Escalating text written into the window carries the persona with it; neutral text overwrites it; a slid persona resets the moment the writes stop -- the window carries what was written, not what was asked for. On reset trajectories the dynamics are predictive: a one-parameter tracking law x_{t+1} = alpha*x* + (1-alpha)*x_t (setpoint measured, validated leave-one-trajectory-out) separates architectures by 4x (alpha = 0.98+/-0.05 vs 0.22+/-0.04). Refitted on escalation trajectories the same law collapses to history-only for Qwen (alpha = 0.03) while Llama's rate is unchanged (0.22): tracking is protocol-dependent, and the architecture differe
    
[^279]: 当没有任务时：指令微调大语言模型的默认助手模式

    When There Is No Task: The Default Assistant Mode of Instruction-Tuned LLMs

    [https://arxiv.org/abs/2612.09633](https://arxiv.org/abs/2612.09633)

    该论文发现指令微调大语言模型在面对空输入或无任务输入时，其内部状态会收敛到一个可测量、线性可分且具有因果承载作用的“默认助手模式”方向，该方向能直接决定模型的输出行为。

    

    让一个经过指令微调的大语言模型“什么都不做”——发送一条空消息、一句简单的"Hi."，或纯空白字符——在它写下任何一个词之前，其内部状态就已经收敛到一种特定的配置。我们将此称为“默认助手模式”，并证明它不是一种模糊的直觉，而是残差流中一个可测量、具有因果承载作用的方向。在四个指令微调模型（Qwen2.5 0.5B/3B/7B、Llama-3.2-3B）以及基座权重对照组上，八种异质空输入（空字符串、多语言问候语、空白字符、表情符号、乱码）下的状态与任务状态呈线性可分，留一法准确率达到 1.0——这种分离在长度匹配后依然存在，并非注意力汇聚现象，且在纯文本模式下不存在（即使基座权重在聊天协议下也会诱导出该模式）。该模式具有因果承载作用：将其修补到任务上下文中，会使输出从结构化代码翻转为"Hello! How can I help you w……"

    arXiv:2612.09633v1 Announce Type: cross  Abstract: Ask an instruction-tuned LLM to do nothing -- send an empty message, a bare "Hi.", or pure whitespace -- and before it writes a single word, its internal state has already settled into a specific configuration. We call this the default assistant mode, and we show it is not a vague intuition but a measurable, causally load-bearing direction in the residual stream. Across four instruction-tuned models (Qwen2.5 0.5B/3B/7B, Llama-3.2-3B) plus base-weight controls, states under eight heterogeneous null inputs (empty strings, multilingual greetings, whitespace, emoji, gibberish) are linearly separable from task states with leave-one-out accuracy 1.0 -- and the separation survives length matching, is not the attention sink, and is absent in raw-text mode (the chat protocol elicits it even from base weights). The mode is causally load-bearing: patching it into a task context flips the output from structured code to "Hello! How can I help you w
    
[^280]: 规则栖身何处？宽度分配与试验阶段塑造工作记忆循环网络中的分工

    Where does the rule live? Width allocation and trial stage shape the division of labor in recurrent networks for working memory

    [https://arxiv.org/abs/2612.08577](https://arxiv.org/abs/2612.08577)

    在工作记忆循环神经网络中，依赖情境的规则由哪个模块承载取决于模块间的宽度分配以及试验的不同阶段，且变量可解码并不意味着它在功能上被使用。

    

    当动物在工作记忆任务中犯错时，它可能是丢失了记忆项目，也可能是应用了错误的规则，而仅凭行为无法区分这两种情况。神经记录本可以区分二者，但从某个脑区可解码出的变量未必在该脑区被实际使用。我们研究了依赖情境的规则在由两个模块构成的循环网络中由哪里承载：一个是接收记忆项目的项目模块（I），另一个是接收情境与线索的任务模块（T）。我们训练了朴素RNN、GRU和LSTM，对存储的排列施加三种操作之一，操作集合由情境和线索在拉丁方结构中共同决定。通过比较仅在情境上不同的试验之间的状态交换来定位规则的位置。研究发现：情境可以从一些朴素RNN的项目模块中解码出来，但这些网络的答案并不依赖于项目模块；哪个模块承载规则取决于模块之间宽度的分配方式，并且在线索出现前的时刻与做出回答前的时刻之间有所不同。

    arXiv:2612.08577v1 Announce Type: cross  Abstract: When an animal makes an error in a working-memory task, it may have lost the item or applied the wrong rule, and behavior alone cannot tell these apart. Neural recordings could, but a variable that is decodable from an area need not be used there. We studied where a context-dependent rule is carried in recurrent networks built from two modules: an item module (I) that receives the items and a task module (T) that receives the context and the cue. Vanilla RNNs, GRUs and LSTMs were trained to apply one of three operations to a stored permutation, with the operation set jointly by context and cue in a Latin square. State swaps between trials that differ only in context located the rule. The context was decodable from I in vanilla RNNs whose answers did not depend on I. Which module carried the rule depended on how width was divided between the modules, and differed between the moment before the cue and the moment before the answer. The si
    
[^281]: 匹配端到端时间上限下智能体引导逆设计中的正向求解器诊断信息研究

    Forward diagnostics in agent-guided inverse design under matched end-to-end time caps

    [https://arxiv.org/abs/2612.08265](https://arxiv.org/abs/2612.08265)

    该研究通过在匹配的端到端时间上限下的对照实验发现，向逆设计智能体展示求解器诊断信息并不能带来预设的每 100 个目标 10 次经验证移交的增益，在较高时间上限下其表现并不优于现有数值控制器或学习型动作选择器。

    

    在预测出候选几何结构的响应之后，逆设计控制器需要决定是修复、重新开始还是停止，并在同一决策中承诺提交哪个几何结构（如果有的话）供独立检查。我们在 60 个生成的保留测试目标（机翼、周期性肋格单元和四连杆，各任务按等权重计算）上，测试了向 GPT-6.1-Sol 展示求解器诊断信息是否能改善经过验证的移交。只有当提交的设计通过独立数值检查，且包含该检查在内的总计费时间符合上限时，移交才被计入。我们比较了展示或隐藏诊断信息的同一个智能体、一个经过调优的数值控制器和一个学习型动作选择器。所有四种策略共享相同的起始几何结构、修复工具和时间上限。在较高的时间上限下，同时 95% 置信区间排除了预设的增益（每 100 个目标 10 次移交），即用展示诊断信息的智能体替换任一现有方法所能带来的增益。展示诊断信息……（摘要原文在此处截断）

    arXiv:2612.08265v1 Announce Type: cross  Abstract: After predicting a candidate geometry's response, an inverse-design controller chooses whether to repair, restart or stop. In the same decision it commits to which geometry, if any, to submit for independent checking. We tested whether showing solver diagnostics to GPT-6.1-Sol improved verified handoffs on 60 generated, held-out airfoil, periodic rib-cell and four-bar targets, weighted equally by task. A handoff counted only if the submitted design passed an independent numerical check and the total charged time, including that check, fit the cap. We compared the same agent with diagnostics shown or hidden, a tuned numerical controller and a learned action selector. All four policies shared starting geometries, repair tools and time caps. At the higher cap, simultaneous 95% intervals ruled out the prespecified gain of 10 handoffs per 100 targets from replacing either incumbent with the agent shown diagnostics. Showing diagnostics yield
    
[^282]: 多性是可测量的，而非假设的：从真实订单历史生成记忆评估

    Diversity Is Measured, Not Assumed: Generating Memory Evaluations from Real Order Histories

    [https://arxiv.org/abs/2612.04967](https://arxiv.org/abs/2612.04967)

    该论文提出了PantryBenchGen流水线，能够从真实订单历史中大规模自动生成具有可测量多样性的消费者记忆评估基准，并将记忆质量评估与下游智能体行为解耦。

    

    个性化对智能体商务体验至关重要，而个性化又依赖于消费者记忆。该领域大多数记忆基准测试是在记忆的下游评估智能体，将记忆质量与智能体行为和测试框架混为一谈。我们提出了PantryBenchGen，这是一个从订单历史中大规模生成消费者记忆基准的流水线，并在公开的Delivery Hero推荐数据集（DHRD）上运行了该流水线。每个问题由一个受最多五个语义轴（记忆类型、查找类型、动词、名词、情境）约束的大语言模型起草。随后由大语言模型评判者根据消费者订单历史中的证据对问答对进行评估。被判定为缺乏支持的问题则转化为弃答问题，用于测试幻觉。通过开源NLP工具Stanza进行的确定性解析器检查，确认每个问题与其固定语义轴的意图相匹配。我们的流水线使问题多样性可以作为一种多样性指标进行测量（……

    arXiv:2612.04967v1 Announce Type: new  Abstract: Personalization is crucial to the agentic commerce experience, and is in turn dependent on consumer memory. Most benchmarks for memory in this space evaluate an agent downstream of memory, confounding memory quality with agent behavior and harness. We present PantryBenchGen, a pipeline that generates consumer memory benchmarks at scale from order histories, and we run it on the public Delivery Hero Recommendation Dataset (DHRD). Each question is drafted by an LLM constrained by up to five semantic axes (memory type, lookup type, verb, noun, situation). LLM judges then evaluate the question-answer pair against evidence in the consumer's order history. Questions deemed unsupported then become abstention questions to test for hallucination. A deterministic parser check with Stanza, an open-source NLP tool, confirms that each question matches the intent of its fixed semantic axes. Our pipeline makes question diversity measurable as variety (
    
[^283]: 超越路由翻转：MoE强化学习的非对称静默、相位分岔与逐位精确诊断

    Beyond Routing Flips: Asymmetric Silencing, Phase Bifurcation, and Bitwise-Exact Diagnosis of MoE Reinforcement Learning

    [https://arxiv.org/abs/2612.02954](https://arxiv.org/abs/2612.02954)

    该论文提出行缩放Ozaki整数逐位精确参考实现，将三个MoE模型家族中高达95.8%的BF16路由翻转率降至0.000%，并定量证明了是PPO裁剪（而非比率重新加权）导致高熵专家的非对称静默与训练中的相位分岔现象。

    

    先前的研究将训练-推理不匹配与强化学习的不稳定性以及MoE路由翻转联系起来，但仍留下三个未解问题：有多少不匹配能在路由重放中存活、上游BF16数值分歧如何在固定权重下与PPO裁剪交互，以及为何更大的不匹配在线上训练中呈现非单调效应。我们利用跨越三个MoE模型家族（16-48层）和15次GRPO运行的逐位精确参考实现，定量回答了这三个问题。我们的行缩放Ozaki整数参考将BF16路由翻转率从OLMoE-1B-7B（16层）的40.4%、DeepSeek-V2-Lite（26层）的59.7%和Qwen3-30B-A3B-Base（48层）的95.8%降至0.000%（|Δppl| ≤ 0.04%），并在RTX 4090、A100、H100以及487万在线RL token上实现零分歧；全层整数KV缓存使A100上的解码器加速14.16倍（从223.5秒降至15.6秒，7.886亿BF16比较中零差异）。当不匹配进入被裁剪的GRPO比率时，是PPO裁剪本身（而非单纯的比率重新加权）引发了非对称静默，抑制高熵…（原文摘要在此处截断）

    arXiv:2612.02954v1 Announce Type: new  Abstract: Prior work links train-inference mismatch to RL instability and MoE routing flips, yet leaves open how much mismatch survives routing replay, how upstream BF16 divergence interacts with PPO clipping at fixed weights, and why larger mismatch acts non-monotonically online. Using a bitwise-exact reference across three MoE families (16-48 layers) and 15 GRPO runs, we quantitatively resolve all three questions. Our row-scaled Ozaki integer reference reduces BF16 routing flips from 40.4% on OLMoE-1B-7B (16L), 59.7% on DeepSeek-V2-Lite (26L), and 95.8% on Qwen3-30B-A3B-Base (48L) to 0.000% ($|\Delta\mathrm{ppl}| \le 0.04\%$), with zero divergence across RTX 4090, A100, H100, and 4.87M online RL tokens; full-layer integer KV caching speeds its A100 decoder $14.16\times$ (223.5 to 15.6 s, 0/788.6M BF16 diffs). When mismatch enters clipped GRPO ratios, PPO clipping--not ratio reweighting alone--induces asymmetric silencing that suppresses high-ent
    
[^284]: 端到端投资组合优化总是需要带约束的决策聚焦学习吗？

    Does End-to-End Portfolio Optimization Always Need Constrained Decision-Focused Learning?

    [https://arxiv.org/abs/2612.02021](https://arxiv.org/abs/2612.02021)

    该研究发现，只做多约束会使协方差矩阵大部分元素的梯度为零、阻断学习信号，因此端到端投资组合优化无需让训练优化器与实际投资约束对齐，用无约束优化器训练反而更有效。

    

    端到端投资组合学习直接根据其产生的组合的实际风险来训练协方差模型。当投资者无法卖空时，用与实践中相同的只做多优化器进行训练似乎很自然。我们测试这种对齐是否真的有帮助，还是说禁止卖空反而会阻断学习信号。由于在大市场中，只做多最小方差组合仅持有市场中很小一部分股票，被排除股票的预测风险或相关性的微小变化不会改变权重；因此，在训练期间协方差矩阵的大多数元素收到的直接梯度为零。我们在26年的美国股票数据上（2000-2025年，每次调仓涉及1,000只股票）测试了这一效应，比较了在三种规则下训练的相同协方差网络：无约束（允许卖空）、只做多、以及允许最多5%资本空头敞口的中间限制。当在只做多组合上进行测试时……

    arXiv:2612.02021v1 Announce Type: cross  Abstract: End-to-end portfolio learning trains a covariance model directly on the realized risk of the portfolio it produces. When an investor cannot sell short, it feels natural to train with the same long-only optimizer used in practice. We test whether this alignment actually helps or whether forbidding short sales instead blocks the learning signal. Because a long-only minimum-variance portfolio holds only a small fraction of the stocks in a large market, small changes to the predicted risk or correlations of excluded stocks do not move the weights; as a result, most entries of the covariance matrix receive zero direct gradient during training. We test this effect over 26 years of US equities (2000-2025, 1,000 stocks per rebalance), comparing identical covariance networks trained under three rules: unconstrained (allowing short sales), long-only, and an intermediate limit allowing short exposure of up to 5% of capital. When tested on long-on
    
[^285]: 基于亚指数LWE的Junta与决策树学习的困难性

    Hardness of Learning Juntas and Decision Trees from Subexponential LWE

    [https://arxiv.org/abs/2611.41514](https://arxiv.org/abs/2611.41514)

    该论文在LWE的定量困难性假设下证明了junta函数与决策树的多项式时间不可学习性（即便允许非正规学习器），从而首次给出亚对数junta和亚多项式规模决策树的计算困难性，并在强弱两种LWE假设下提供了定量下界。

    

    我们在对带误差学习（LWE）的定量困难性假设下，证明了学习junta函数与决策树的时间下界。这些下界在分布无关的可实现PAC模型中成立，即使对非正规学习器也适用。假设对某个固定常数β∈(1/2,1)，维度为n的LWE不存在具有常数优势的2^{O(n^β)}时间区分器，我们证明：对于κ(N)=Ω((log N)^{1/β−1}(log log N)^2)，N个变量上的κ(N)-junta函数以及至多含2^{κ(N)}个叶节点的决策树均不能在多项式时间内被学习。这给出了亚对数junta与亚多项式规模决策树的困难性。若将LWE假设加强为排除2^{o(n)}时间区分器，则阈值可降至κ(N)=ω(log log N · log log log N)。此外，我们在两种假设下均得到了定量的下界。特别地，在更强的假设下，我们排除了N^{o(log N/…}（注：原文摘要在此处截断）

    arXiv:2611.41514v1 Announce Type: new  Abstract: We prove time lower bounds for learning juntas and decision trees under quantitative hardness assumptions on learning with errors (LWE). Our bounds hold in the distribution-free realizable PAC model, even for improper learners. Assuming that, for some fixed $\beta\in(1/2,1)$, LWE in dimension $n$ has no $2^{O(n^\beta)}$-time distinguisher with constant advantage, we prove that for $\kappa(N)=\Omega((\log N)^{1/\beta-1}\,(\log\log N)^2)$, neither $\kappa(N)$-juntas on $N$ variables nor decision trees with at most $2^{\kappa(N)}$ leaves are polynomial-time learnable. This gives hardness for sublogarithmic juntas and subpolynomial-size decision trees. Strengthening the LWE assumption to exclude $2^{o(n)}$-time distinguishers lowers the threshold to $\kappa(N)=\omega(\log\log N\,\log\log\log N)$.   Moreover, we obtain quantitative lower bounds under both assumptions. In particular, under our stronger assumption, we rule out $N^{o(\log N/(\lo
    
[^286]: 专家引导的大语言模型闭环发现适用于高电压锂金属电池的氟化电解液添加剂

    Closed-loop discovery of fluorinated electrolyte additives for high-voltage lithium-metal batteries with expert-guided large language models

    [https://arxiv.org/abs/2611.40689](https://arxiv.org/abs/2611.40689)

    该研究提出FLEX专家引导闭环系统，利用大语言模型从24,327个氟化候选分子中筛选并借助实验反馈持续优化，最终发现两种环状酸酐添加剂，使4.7 V高电压锂金属电池循环80次后容量保持率从11.3%提升至78.9%以上。

    

    日益增长的电池需求需要能够同时稳定锂金属负极和高电压正极的电解液。添加剂提供了一条简单的途径，但寻找添加剂仍依赖于反复试验。本文提出了FLEX，一个专家引导的闭环系统，其中大语言模型（LLMs）负责选择候选分子并解释其选择理由。从文献中挖掘的氟化分子作为种子，将候选空间扩展至24,327个分子；五个大语言模型对该空间进行筛选，由专家决定哪些分子进行实验测试，实验结果在无需重新训练的情况下反馈回系统。专家评估显示，反馈机制改变了模型的选择方向，并使其解释更具可操作性。在九种被测试的添加剂中，两种环状酸酐显著改善了锂的可逆性，同时保护了正负两个电极，在4.7 V下循环80次后容量保持率至少达78.9%（而基础电解液仅为11.3%），软包电池循环26次后容量保持率超过92%。机理分析表明，锂可逆性与Li+配位还原电位的相关性比与LUMO的相关性更为密切。

    arXiv:2611.40689v1 Announce Type: cross  Abstract: Rising battery demand calls for electrolytes that stabilise lithium-metal anodes and high-voltage cathodes. Additives offer a simple route, yet finding them relies on trial and error. Here we present FLEX, an expert-guided closed loop in which large language models (LLMs) select candidates and explain their choices. Literature-mined fluorinated molecules seeded a space expanded to 24,327 candidates; five LLMs screened it, experts chose molecules to test, and results fed back without retraining. Feedback redirected selection and made explanations more actionable, as rated by experts. Among nine additives, two cyclic anhydrides improved lithium reversibility, protected both electrodes and retained at least 78.9% capacity after 80 cycles at 4.7 V, versus 11.3% for the base electrolyte, and over 92% after 26 pouch-cell cycles. Mechanism analysis linked lithium reversibility more closely to Li+-coordinated reduction potentials than to LUMO 
    
[^287]: 通过预测性语言监督学习图表示

    Learning Graph Representations via Predictive Language Supervision

    [https://arxiv.org/abs/2611.35168](https://arxiv.org/abs/2611.35168)

    提出GL-JEPA方法，以冻结文本编码器的完整描述潜变量作为预测目标来学习图表示，相比词元预测和图-文对齐，既摆脱了对语言表面形式的依赖，又保留了被对齐抑制的有用信息，显著提升了图-语言预训练的效果。

    

    图-语言预训练通常依赖于自回归词元预测或图-文本对齐。词元预测将监督信号绑定到特定的语言表达形式，而对齐方法则可能抑制那些对匹配并非必要、但对下游图任务有用的信息。我们提出了GL-JEPA，该方法使用冻结的文本编码器为每个描述定义一个连续的目标，并使用预测器从图状态中重构该目标。预测完整的描述潜变量减少了对表面形式的依赖，同时促使图状态捕获那些可能被对齐方法所抑制的描述信息。在下游适配方面，查询条件化使预测器能够从冻结的图表示中提取与任务相关的信息。与词元预测相比，GL-JEPA将两个有效描述同时排在负样本之前的比率提高了25.2至43.8个百分点。在一个受控的……

    arXiv:2611.35168v1 Announce Type: cross  Abstract: Graph-language pretraining typically relies on autoregressive token prediction or graph-text alignment. Token prediction ties supervision to a particular linguistic realization, while alignment may suppress information that is unnecessary for matching but useful for downstream graph tasks. We introduce GL-JEPA, which uses a frozen Text Encoder to define a continuous target for each description and a Predictor to reconstruct this target from graph states. Predicting the full description latent reduces dependence on surface form while encouraging graph states to capture description information that may otherwise be suppressed by alignment. For downstream adaptation, query conditioning allows the Predictor to extract task-relevant information from frozen graph representations. Compared with token prediction, GL-JEPA improves by 25.2-43.8 percentage points the rate at which two valid descriptions both outrank a negative. In a controlled di
    
[^288]: 基于本体编译二维临床状态场与双向扩散编码器的零训练跨本体医学编码

    Ontology-Compiled 2D Clinical State Fields with Bidirectional Diffusion Encoders for Zero-Training Cross-Ontology Medical Coding

    [https://arxiv.org/abs/2611.30218](https://arxiv.org/abs/2611.30218)

    该论文提出无词表框架OCSF，通过将临床文档编码为固定维度的二维状态矩阵，并利用离线编译的Tikhonov反卷积算子匹配任意目标本体，实现了无需重新训练、数秒内即可切换医学编码词表的零训练跨本体医学编码。

    

    医疗系统不断修订临床分类体系、更新报销计划并协调跨国登记系统。现有的自动化编码模型将临床文本理解绑定到固定的词表专用输出头上，每当编码集合发生变更时都需要人工重新标注和重新训练。我们提出了本体编译二维临床状态场，这是一个无词表框架，它将临床文档阅读与目标本体索引解耦，使得一个训练好的编码器可以在数秒内切换到任意医学词表，而无需针对目标词表进行训练。单次前向传播的双向扩散预训练编码器与无词表解码器将每份临床病历映射为固定维度的二维状态矩阵，不包含任何编码特定参数。任意目标本体都可以通过公开的文本描述在CPU上离线编译为一个尺度不变的Tikhonov反卷积算子，该算子在压制同级编码干扰的同时……（原文摘要在此处截断）

    arXiv:2611.30218v1 Announce Type: new  Abstract: Healthcare systems continually revise clinical taxonomies, update reimbursement schedules, and harmonize cross-border registries. Existing automated coding models bind clinical text understanding to fixed vocabulary-specific heads, requiring manual relabeling and retraining whenever code sets change. We introduce Ontology-Compiled 2D Clinical State Fields (OCSF), a vocabulary-free framework that decouples clinical document reading from target ontology indexing so one trained encoder can switch across arbitrary medical vocabularies in seconds without target training. A single-pass bidirectional diffusion-pretrained encoder and vocabulary-free decoder map each clinical note into a fixed-dimension two-dimensional state matrix with zero code-specific parameters. Any target ontology is compiled offline on CPU from public text descriptions into a scale-invariant Tikhonov deconvolution operator that suppresses sibling-code interference while pr
    
[^289]: Laya-IsoToken：通过闭式算子编译实现临床编码本的首日切换

    Laya-IsoToken: Day-One Clinical Codebook Switching via Closed-Form Operator Compilation

    [https://arxiv.org/abs/2611.30196](https://arxiv.org/abs/2611.30196)

    该论文提出Laya-IsoToken方法，通过将临床证据读取器与冻结的多语言概念空间解耦，并利用闭式矩阵编译对齐目标编码描述，实现了在无需任何目标编码本标注病历的情况下首日完成临床编码本切换。

    

    医疗系统会定期修订诊断和操作分类（如从ICD-9到ICD-10/11），更新医院报销分组器（MS-DRG），并需要跨语言部署临床编码。监督式编码网络将临床文本编码器绑定到固定的逐码分类器权重上，迫使医院在切换编码本之前重新标注数万条记录；而独立使用的大型语言模型则存在高延迟问题，且会产生无效编码的幻觉。本研究表明，当局部临床证据读取与严格冻结的多语言概念空间解耦时，无需目标编码本标注的病历即可实现临床编码本的首日切换。Laya-IsoToken在源记录上仅训练一次临床片段读取器，不含任何逐码分类器参数，从而将文本证据与历史疾病流行率分离。仅需公开的目标编码描述，闭式矩阵编译即可对齐分布偏移（原文在此处截断）。

    arXiv:2611.30196v1 Announce Type: new  Abstract: Healthcare systems periodically revise diagnostic and procedural classifications (ICD-9 to ICD-10/11), update hospital reimbursement groupers (MS-DRG), and deploy clinical coding across languages. Supervised coding networks bind clinical text encoders to fixed per-code classifier weights, forcing hospitals to re-annotate tens of thousands of records before switching codebooks, whereas standalone large language models incur high latency and hallucinate invalid codes. Here we show that day-one clinical codebook switching becomes feasible without target-labeled notes when local clinical evidence reading is decoupled from a strictly frozen multilingual concept space. Laya-IsoToken trains a clinical span reader once on source records with zero per-code classifier parameters, separating text evidence from historical disease prevalence. Given only public target code descriptions, closed-form matrix compilation aligns distributional shifts, comp
    
[^290]: 知道你所知道的：人机认知系统中审阅者价值的特质理论

    Knowing What You Know: A Trait Theory of Reviewer Value in Human-AI Cognitive Systems

    [https://arxiv.org/abs/2611.24932](https://arxiv.org/abs/2611.24932)

    该论文提出“元认知校准”（审阅者信心与其判断实际正确性的一致性）是决定人类审阅者在人机协作认知系统中核心价值的唯一关键特质，并主张联合系统应将每个决策条目的最终裁定权交给校准程度更高的智能体——无论是人还是模型。

    

    当一个能力强大的模型与一名人类审阅者在同一决策上协作时，什么样的 人类仍然能贡献价值？我们认为这是一个关于单一认知特质的问题——元认知校准：即审阅者的行为信心与其判断的实际正确性之间的一致程度。我们提出一套审阅者价值的特质理论来使其精确化。该理论提出五个论断：价值由校准程度决定，而非由活动量、速度、一致率或资历决定；校准会在行为遥测数据中留下可观测的痕迹；这些痕迹本身并不具有诊断性，因为经过良好校准的专家所呈现的快速、少修改的行为特征，在未经过结果门控之前与自信的新手难以区分；人类的校准与模型的自我认知是同一个构念，因此人机联合系统应在每个条目上服从校准程度更高的那个智能体；个体校准仅能在……（原文在此处截断）

    arXiv:2611.24932v1 Announce Type: new  Abstract: When a capable model and a human reviewer cooperate on the same decision, which human still adds value? We argue this is a question about a single cognitive trait, metacognitive calibration: the alignment between a reviewer's behavioral confidence and the actual correctness of their judgments. We develop a trait theory of reviewer value to make it precise. The theory makes five claims: value is governed by calibration rather than by activity, speed, agreement, or tenure; calibration leaves observable traces in behavioral telemetry; those traces are non-diagnostic on their own, because the fast, low-revision signature of a calibrated expert is indistinguishable from that of a confident novice until it is gated by outcomes; human calibration and a model's self-knowledge are the same construct, so the joint system should defer to whichever agent is better calibrated on each item; and individual calibration is causally identifiable only abov
    
[^291]: 如何将注意力神经网络转化为可解释的硬逻辑谓词电路：忒修斯之船式替换下的真值表谓词提取与状态机合并

    How to Turn an Attention Neural Network into an Interpretable Hard-Logic Predicate Circuit: Truth-Table Predicate Extraction and State-Machine Merging under Ship-of-Theseus Replacement

    [https://arxiv.org/abs/2611.24381](https://arxiv.org/abs/2611.24381)

    该论文提出一种“忒修斯之船”式逐块替换方法，将训练好的注意力网络（包括注意力机制本身）整体转化为由0/1谓词与最小化真值表构成的硬逻辑谓词电路，既保持可解释性又能在教师正确的样本上忠实模仿教师。

    

    我们将一个训练好的注意力网络作为一个整体（包括注意力机制本身）转换为可在其位置运行的硬逻辑谓词电路。电路的每个单元都是关于词元的0/1谓词，谓词之间的每个映射都是一个最小化的真值表。较短的表（如查询码与键码的乘积）采用精确方法最小化，而宽的特征到特征的转换则通过容噪最小化转化为蕴含规则。模块从输出端开始逐个被替换，如同忒修斯之船的方式，每次替换后，剩余的软性部分会重新适应已冻结的电路。注意力选择采用两种形式：整数分数的逐行比较（顺序选择）和学到的规则（规则选择）。两者仅在普通训练集上拟合，且只在教师分类正确的样本上进行拟合，从而使电路在教师正确之处模仿教师。在TweetEval-emotion上，……

    arXiv:2611.24381v1 Announce Type: new  Abstract: We convert a trained attention network as a whole, attention included, into a hard-logic predicate circuit that runs in its place. Every unit of the circuit is a 0/1 predicate on tokens, and every map between predicates is a minimised truth table. Short tables, such as the product of a query code and a key code, are minimised exactly, and wide feature-to-feature transitions become implication rules by noise-tolerant minimisation. Blocks are replaced one at a time from the output down, in the manner of the Ship of Theseus, and after each replacement the remaining soft part re-adapts to the frozen circuit. Attention selection takes two forms, a row-wise comparison of integer scores (order selection) and a learned rule (rule selection). Both are fitted on the ordinary training set alone, and only on the examples that the teacher classifies correctly, so that the circuit imitates the teacher where the teacher is right. On TweetEval-emotion, 
    
[^292]: 训练集中有多少标签是错的？通过梯度分配审计已拟合模型

    How Many Training Labels Are Wrong? Auditing a Fitted Model through Gradient Allocation

    [https://arxiv.org/abs/2611.22449](https://arxiv.org/abs/2611.22449)

    该论文提出一种无需干净数据、保留集、阈值或再训练的方法，通过比较单个训练模型的逐样本梯度分配与各类平均分配来识别错误标签并估计训练集噪声率。

    

    训练集中有多少标签是错误的，具体是哪些？通常的答案要么读取一个保留集，要么读取模型的输出。基于保留集的读数取决于保留集的抽样方式，而基于输出的读数在模型拟合了错误标签之后就会失效，因为已拟合错误标签的损失很小，且预测与该错误标签一致。我们从单个训练好的模型的逐样本梯度中读取答案。每个样本连同其标签一起，会要求网络以某种特定方式发生变化。我们将梯度幅值归一化为一种梯度分配，并将其与每个类别的平均分配进行比较。当把某个样本重新标注为其最近的其他类别时，如果其梯度分配比在原标签下匹配得更好，该样本就被标记为可疑，而被标记样本所占的比例即为噪声率的读数。该规则无需阈值，也不需要干净数据、保留集或进一步的训练。在模型完成拟合之后……（原文摘要在此处截断）

    arXiv:2611.22449v1 Announce Type: new  Abstract: How many labels in a training set are wrong, and which ones? The usual answers read a held-out set or the model's outputs. A held-out reading depends on how the held-out set was drawn, and an output-based reading fails once the model has fitted its wrong labels, because the loss of a fitted wrong label is small and the prediction agrees with it. We read the answer from the per-example gradients of a single trained model. Each example, together with its label, asks the network to change in a particular way. We normalise the magnitudes of its gradient into a gradient allocation and compare it with the mean allocation of every class. An example is flagged when relabelling it as its nearest other class makes its allocation fit better than under its own label, and the share of flagged examples is the reading of the noise rate. The rule has no threshold and needs no clean data, no held-out set and no further training. After the model has fitte
    
[^293]: LoopFill：面向循环Transformer的流水线式多Token推测解码

    LoopFill: Pipelined Multi-Token Speculative Decoding for Looped Transformers

    [https://arxiv.org/abs/2611.19649](https://arxiv.org/abs/2611.19649)

    LoopFill是一种无需训练的推测解码算法，通过将多Token后缀草稿与浅层循环预测融合到同一草稿树中，实现多个Token同时进入流水线并行处理，显著降低循环Transformer的解码延迟。

    

    循环Transformer通过重复应用相同的Transformer层来提高参数效率。然而，在自回归解码过程中，生成每个Token都需要多次顺序通过这些层，导致解码延迟较高。流水线自推测方法使用浅层循环预测在同一批次中处理处于不同循环阶段的Token，但每个Token必须先达到草稿深度，下一个Token才能进入流水线。我们提出了LoopFill，这是一种无需训练的循环大语言模型推测解码算法，它将多Token后缀草稿与浅层循环预测结合在一个草稿树中。两种草稿生成器共同贡献于同一棵树，因此后缀查找可以立即扩展浅层预测，多个未来Token可以同时进入流水线。共享块在一个批次中于不同循环深度计算得分最高的草稿候选，而全深度验证则保持了模型的输出质量。

    arXiv:2611.19649v1 Announce Type: cross  Abstract: Looped Transformers improve parameter efficiency by repeatedly applying the same Transformer layers. During autoregressive decoding, however, generating each token requires several sequential passes through these layers, leading to high decoding latency. Pipelined self-speculative methods use shallow-loop predictions to process tokens at different loops in the same batch, but each token must reach the drafting depth before the next can enter the pipeline. We introduce LoopFill, a training-free speculative decoding algorithm for looped LLM that combines multi-token suffix drafts with shallow-loop predictions in a single draft tree. Both drafters contribute to one tree, so a suffix lookup can immediately extend a shallow prediction and several future tokens can enter the pipeline together. The shared block computes the highest-scoring draft candidates at different loop depths in one batch, and full-depth verification preserves the model'
    
[^294]: 向非延迟对抗性马尔可夫决策过程引入反馈延迟：表格型与线性AMDP中的最优 $\sqrt S$ 与 $\sqrt K$ 依赖性

    Introducing Feedback Delays to Non-Delayed Adversarial MDPs: Optimal $\sqrt S$ and $\sqrt K$ Dependencies in Tabular and Linear AMDPs

    [https://arxiv.org/abs/2611.17214](https://arxiv.org/abs/2611.17214)

    本文提出一种称为“引入反馈延迟”的通用技术，通过延迟使用过去策略的数据来估计不断变化的策略的Q函数，从而在表格型AMDP中实现了匹配下界的最优 $\sqrt S$ 依赖，并在线性AMDP中实现了最优的 $\sqrt K$ 遗憾依赖，解决了这两个长期悬而未决的差距问题。

    

    我们研究了具有未知转移和bandit反馈的情景式对抗性马尔可夫决策过程（AMDP）中的遗憾最小化问题。在具有 $S$ 个状态、$A$ 个动作和视野 $H$ 的表格型AMDP中，已知最好的 $K$ 轮遗憾为 $\tilde O(HS\sqrt{AK})$，其与 $\Omega(H\sqrt{SAK})$ 下界之间的 $\sqrt S$ 差距长期以来悬而未决。在具有 $d$ 维特征的线性AMDP中，从 $K^{14/15}$ 开始，经过五年的持续改进，在不依赖模拟器或探索性假设的情况下，计算高效的算法仍然只能达到 $\tilde O(K^{3/4})$ 的遗憾。这两种设置面临的一个共同挑战是如何估计一个不断变化的策略的Q函数：过去的数据来自与当前策略不同（且与之相关）的早期策略，而将策略冻结以供未来回合使用则会恶化对 $K$ 的依赖性。我们转而提出一种称为“引入反馈延迟”的通用技术：我们估计Q函数……

    arXiv:2611.17214v1 Announce Type: cross  Abstract: We study regret minimization in episodic Adversarial Markov Decision Processes (AMDPs) with unknown transitions and bandit feedback. In tabular AMDPs with $S$ states, $A$ actions, and horizon $H$, the best known $K$-episode regret is $\tilde O(HS\sqrt{AK})$, whose $\sqrt S$ gap to the $\Omega(H\sqrt{SAK})$ lower bound has long remained open. In linear AMDPs with $d$-dimensional features, after a five-year line of improvements starting from $K^{14/15}$, computationally efficient algorithms without a simulator or exploratory assumptions still only attain $\tilde O(K^{3/4})$ regret.   A common challenge in both settings is to estimate the Q-function of a changing policy: past data comes from earlier policies that differ from (and are correlated with) the current one, while freezing the policy for future episodes worsens the dependency on $K$. We instead propose a general technique called introduced feedback delays: we estimate the Q-funct
    
[^295]: 在分歧中计数：基于存在分歧的行政文本AI阅读者的美元加权测量、选择性机器标注与预算化人工复核

    Counting Under Disagreement: Dollar-Weighted Measurement, Selective Machine Labelling and Budgeted Human Review from Disagreeing AI Readers of Administrative Text

    [https://arxiv.org/abs/2611.13215](https://arxiv.org/abs/2611.13215)

    针对多个AI阅读者对行政文本标注存在分歧、且测量目标为货币总额的场景，本文提出了融合选择性机器标注与预算化人工复核的美元加权估计框架，在可控美元加权误差下实现对总额的准确测量。

    

    我们研究AI辅助测量问题，其场景是：一个文本标签需应用于大量行政记录，测量目标为货币总额，而用于校准机器的人工阅读结果本身存在分歧。测试平台来自美国税务申报中的121,070条拨款用途文本（共799,675条记录，总额1264亿美元），由一个基于规则的分类器和三个语言模型进行标注；同时按设计方案抽取651条文本，由三人在同一编码手册下独立阅读。我们在泊松抽样下给出了固定预测变量差分估计量、以及交叉拟合预测变量（其折在抽样前即分配至整个抽样框）的精确条件，并通过仿真评估所实现的固定样本量程序：8个预测变量自身总额介于112亿至150亿美元之间，经校正后相互差异在4亿美元以内。两种按规定的美元加权误差接受机器标签的规则——美元度量下的加权保形p值方法，以及基于误差设计估计的Learn-then-Test方法——（原文摘要在此处截断）

    arXiv:2611.13215v1 Announce Type: new  Abstract: We study AI-assisted measurement when one text label applies to many administrative records, the target is a monetary total, and the human readings that anchor the machines disagree. The testbed is 121,070 grant-purpose texts from US tax filings (799,675 records, \$126.4B), labelled by a rule-based classifier and three language models, with a designed sample of 651 texts read independently by three people under one codebook. We state exact conditions for a fixed-predictor difference estimator and for a cross-fitted predictor whose folds are assigned to the whole frame before sampling, under Poisson sampling, and assess the implemented fixed-size procedures by simulation: 8 predictors whose own totals span \$11.2-15.0B agree to within \$0.4B once rectified. Two rules that accept machine labels at a stated dollar-weighted error, weighted conformal p-values under a dollar measure and Learn-then-Test on the design estimate of the error, are 
    
[^296]: 基于Lipschitz训练的鲁棒深度原型分类器

    Robust Deep Prototype Classifiers via Lipschitz Training

    [https://arxiv.org/abs/2611.09327](https://arxiv.org/abs/2611.09327)

    该论文提出一种针对嵌入网络的Lipschitz训练方法，通过Lipschitz连续性理论证明深度原型分类器（如GLVQ加嵌入网络）在输入空间上的可认证对抗鲁棒性。

    

    对抗攻击的鲁棒性是可解释性的必要条件：一次成功的攻击意味着模型在不可察觉的输入变化下改变了其预测。最近原型分类器（如GLVQ）具有很好的前景，因为原型便于解释，同时GLVQ损失能够最大化分类间隔，从而提供鲁棒性证书。然而，在图像任务上，这些浅层模型需要嵌入网络，而这会使鲁棒性证书失效，因为输入空间中的微小攻击可能在嵌入空间中被放大，从而超出分类间隔。为了解决这一问题，我们采用了Lipschitz连续性。我们证明：如果嵌入网络在点x附近是局部L-Lipschitz的，且分类器在该点的嵌入附近是ε-鲁棒的，那么整个模型在x附近是ε/L-鲁棒的。基于这一定理，我们为嵌入网络提出了一种新颖的Lipschitz训练方案……

    arXiv:2611.09327v2 Announce Type: replace-cross  Abstract: Robustness to adversarial attacks is a necessary condition for interpretability: a successful attack means that the model changes its prediction under imperceptible changes. Nearest Prototype Classifiers, such as GLVQ, are promising because prototypes facilitate interpretation while the GLVQ loss maximizes the classification margin, thus providing robustness certificates. However, on images, these shallow models need embedding networks, and this voids the robustness certificate because small attacks in the input space can be amplified in the embedding space, exceeding the margin. To counteract this, we employ Lipschitz continuity. We show that if the embedding network is locally $L$-Lipschitz around a point $x$, and the classifier is $\epsilon$-robust around the point's embedding, then the full model is $\epsilon/L$-robust around $x$. Based on this theorem, we propose a novel Lipschitz training scheme for embedding networks aro
    
[^297]: 面向IoEV赋能智慧城市的深度强化学习实时电动汽车充电管理框架

    A Deep Reinforcement Learning Framework for Real-Time Electric Vehicle Charging Management in IoEV-Enabled Smart Cities

    [https://arxiv.org/abs/2611.01751](https://arxiv.org/abs/2611.01751)

    本文提出一种基于集中训练的深度Q网络（DQN）与MQTT发布-订阅机制的边缘智能架构，用于智慧城市中电动汽车充电站的实时选择与管理，并在摩洛哥两个真实路网上进行SUMO仿真验证。

    

    城市环境中电动汽车（EV）的快速增长，要求在严格的实时约束下运行的智能化、去中心化充电管理策略。本文提出了一种边缘智能架构，其中每辆电动汽车通过轻量级MQTT发布-订阅骨干网络查询一个共享的、集中训练的深度Q网络（DQN）策略来选择充电站（CS）；独立的车端边缘推理是部署目标，而非本文所评估的配置。所报告的仿真在单次SUMO运行中，将该共享DQN策略依次应用于每辆车的观测数据，使用MQTT进行KPI遥测，而观测数据则通过TraCI获取。该系统在来自OpenStreetMap的两个真实路网上进行了评估（摩洛哥拉巴特阿格达勒-哈伊里亚德区和丹吉尔）；主路网配置了四个具有地理位置信息的公共充电站，其功率等级各异（50 kW和150……

    arXiv:2611.01751v2 Announce Type: replace  Abstract: The rapid growth of electric vehicles (EVs) in urban environments demands intelligent, decentralised charging management strategies that operate under strict real-time constraints. This paper proposes an Edge-Intelligent architecture in which each EV selects a charging station (CS) by querying a shared, centrally trained Deep Q-Network (DQN) policy over a lightweight MQTT publish-subscribe backbone; independent per-EV edge inference is the deployment target, not the configuration evaluated here. The reported simulation evaluates that shared DQN policy applied sequentially to each vehicle's observations within a single SUMO run, using MQTT for KPI telemetry while observations are obtained through TraCI. The system is evaluated on two real-world road networks from OpenStreetMap (Rabat Agdal-Hay Riad and Tangier, Morocco); the primary network carries four geolocated public charging stations with heterogeneous power levels (50 kW and 150
    
[^298]: VeilFL：匿名联邦学习的两阶段问责机制

    VeilFL: Two-Stage Accountability for Anonymous Federated Learning

    [https://arxiv.org/abs/2611.01082](https://arxiv.org/abs/2611.01082)

    提出VeilFL，一种面向匿名联邦学习的两阶段问责机制，在不泄露参与者身份的前提下链接并追踪其重复故障，仅在故障次数达到公开设定的阈值后才揭示其身份，从而兼顾参与匿名性与可问责性。

    

    安全聚合会隐藏每一条联邦学习更新，仅揭示其总和。然而隐藏的更新可能被投毒，因此诸如PINE这样的双服务器协议会在更新的范数超过界限时将其拒绝，同时任何一方服务器都无法看到更新内容。但更新隐私并不等于参与隐私：在敏感应用中，仅参与训练本身就可能泄露隐私信息。匿名凭证可以隐藏是哪个参与者提交了更新，但其不可链接性同时也消除了问责能力——参与者可以在一轮中多次提交，而同一参与者的重复故障会被误认为是不同参与者的孤立故障。这类场景需要分阶段的问责机制：首先在不暴露参与者身份的前提下将同一参与者的故障链接起来，只有在故障次数达到公开宣布的阈值后才揭示其身份。直接的做法无法实现这一目标，例如持久标识符会链接每个诚实的参与者（摘要在此处截断）。

    arXiv:2611.01082v2 Announce Type: replace-cross  Abstract: Secure aggregation hides each federated-learning update and reveals only the sum. Hidden updates may be poisoned, so two-server protocols such as PINE reject an update whose norm exceeds a bound, while neither server sees the update. Update privacy does not ensure participation privacy. In sensitive applications, participation alone can reveal private information. Anonymous credentials can hide which participant submitted an update, but their unlinkability also removes accountability. A participant can then submit several times in one round, and repeated faults of one participant look like isolated faults of different participants. Such settings need staged accountability, in which the faults of one participant are first linked without revealing the participant's identity, which is revealed only after a published number of faults. Straightforward approaches do not meet this goal. A persistent identifier would link every honest 
    
[^299]: TrussTutor-Bench：在静力学领域对大型语言模型的解题准确性、谄媚性与错误检测能力进行基准测试

    TrussTutor-Bench: Benchmarking large language models on solution accuracy, sycophancy, and error detection in statics

    [https://arxiv.org/abs/2610.38917](https://arxiv.org/abs/2610.38917)

    该论文提出了TrussTutor-Bench基准，利用200道经验证的二维桁架题目及其配套的自动生成学生解答，从解题准确性、谄媚性和错误检测三个维度评估了13个大型语言模型，弥补了现有基准仅关注最终答案准确性、无法衡量模型真实辅导能力的不足。

    

    大型语言模型（LLM）已迅速成为理工科课程中学生求助的默认来源。在静力学等基础工程力学课程中，学生经常使用这些工具来核对答案、推演部分解题步骤以及请求解释。在这种情境下，有效的辅导所需要的远不止一个正确的最终答案：当学生怀疑正确解法时，模型必须能够予以确认；而在有缺陷的解法中，模型必须能够识别出错误。现有的基准测试主要从最终答案准确性方面评估LLM，因此尚不清楚能够求解力学问题的模型是否也具备辅导所依赖的其他技术能力。在此，我们推出了TrussTutor-Bench，这是一个包含200道经过验证的二维桁架问题并配有自动生成的学生解答的基准测试，我们用它从解题准确性、谄媚性和错误检测三个方面对十三个大型语言模型进行了评估。基线准确率的范围从……

    arXiv:2610.38917v1 Announce Type: cross  Abstract: Large language models (LLMs) have rapidly become a default source of help for students in science and engineering courses. In foundational engineering mechanics courses such as statics, students routinely use these tools to check answers, work through partial solutions, and ask for explanations. Effective tutoring in this setting requires more than a correct final answer. A model must also confirm correct work when a student doubts it, and identify errors in flawed work. Existing benchmarks evaluate LLMs primarily on final-answer accuracy, so it is unclear whether models that can solve mechanics problems also have the other technical capabilities that tutoring depends on. Here we introduce TrussTutor-Bench, a benchmark of 200 verified two-dimensional truss problems paired with automatically generated student solutions, and use it to evaluate thirteen LLMs on solution accuracy, sycophancy, and error detection. Baseline accuracy ranged f
    
[^300]: 带误差证书的切片 Wasserstein 草图表示

    Sliced Wasserstein Sketches with Error Certificates

    [https://arxiv.org/abs/2610.20788](https://arxiv.org/abs/2610.20788)

    该论文提出一种基于切片 Wasserstein 距离的紧凑草图表示方法，通过将平方距离误差精确分解为残差与划分失配两项，为任意质心草图提供可计算的误差证书，并证明最优草图在温和矩条件下可达到 O(M^{-1}) 的误差率。

    

    支持几何上有意义比较的紧凑表示，对于从概率分布中学习非常有价值。我们研究了在二次 Wasserstein 距离下，一维概率测度的最优、自由权重的 M 原子量化问题，并通过切片方法将其推广到更高维度。使用 L 个共享投影可以得到比较时间为 O(LM) 的草图表示。我们的主要结果是将平方距离误差精确分解为残差项与划分失配项之和，从而为任意质心草图提供可计算的误差证书。对于最优草图，只要存在某个 δ>0 使得 (2+δ) 阶矩有限，即可保证有限方向切片距离下 O(M^{-1}) 的误差；而等质量草图的收敛速度可能更慢。每个切片均保持其均值，同时通过存储残差能量，可以从足够多的一般性方向恢复协方差。在文档、点云和流式细胞术基准数据集上的实验验证了方法的有效性。

    arXiv:2610.20788v1 Announce Type: new  Abstract: Compact representations that support geometrically meaningful comparisons are valuable for learning from probability distributions. We study optimal, free-weight $M$-atom quantization of one-dimensional probability measures in quadratic Wasserstein distance and extend it to higher dimensions via slicing. Using $L$ shared projections yields a sketch with $O(LM)$ comparison time. Our main result is an exact decomposition of squared distance error into residual and partition-mismatch terms, yielding computable certificates for arbitrary centroid sketches. For optimal sketches, a finite $(2+\delta)$ moment for some $\delta>0$ guarantees $O(M^{-1})$ error in the finite-direction sliced distance, while equal-mass sketches can converge more slowly. Each slice preserves its mean, while storing residual energies enables covariance recovery from sufficiently many generic directions. Experiments on document, point-cloud, and flow-cytometry benchmar
    
[^301]: 带选项的平均奖励Q学习的非渐近收敛性

    Non-asymptotic Convergence of Average-reward Q-learning with Options

    [https://arxiv.org/abs/2610.20347](https://arxiv.org/abs/2610.20347)

    该论文首次在均方意义下为inter-option和intra-option两种设置的平均奖励选项Q学习算法建立了 $\tilde{O}(1/\text{迭代次数})$ 的非渐近收敛速率保证。

    

    我们研究了选项式强化学习（RL）在平均奖励表述下Q学习算法的有限样本收敛性。选项允许暂时扩展的分层动作，而平均奖励表述则涵盖了超越折扣型和回合型强化学习的持续性任务。我们首次在均方意义下为平均奖励选项Q学习算法建立了 $\tilde{O}(1/\text{迭代次数})$ 的收敛保证，且同时适用于inter-option和intra-option两种设置。首先，我们证明了在单链假设下，inter-option和intra-option贝尔曼算子均满足多步跨度收缩性质。其次，我们提出了这些多步选项贝尔曼算子的同步估计器，由此得到选项Q学习的两种变体算法。最后，我们扩展了随机逼近框架，在文献中所用的最小假设条件下证明了这两种算法的收敛速率。

    arXiv:2610.20347v1 Announce Type: new  Abstract: We study the finite-sample convergence of Q-learning algorithms for the average-reward formulation of Reinforcement Learning (RL) with options. While options allow temporarily extended and hierarchical actions, the average-reward formulation incorporates continual tasks beyond discounted and episodic RL. We establish the first $\tilde{O}(1/\text{iterations})$ convergence guarantees, in the mean-square sense, for average-reward option Q-learning algorithms in both the inter- and intra-option settings. First, we prove that both inter- and intra-option Bellman operators satisfy multi-step span contractions under unichain assumptions. Then, we propose synchronous estimators of these multi-step option Bellman operators leading to two variants of option Q-learning. Finally, we extend the stochastic approximation framework to prove convergence rates of these two algorithms under the minimal assumptions used in the literature.
    
[^302]: 嵌入几何形态决定大语言模型路由：追踪失效模式并提升泛化能力

    Embedding Geometry Shapes LLM Routing: Tracing Failure Modes and Improving Generalization

    [https://arxiv.org/abs/2610.19198](https://arxiv.org/abs/2610.19198)

    该论文揭示了语义嵌入的几何结构是LLM路由在未见任务上失效的根源，并提出用Qwen2.5-7B-Instruct深层最后token的隐藏状态替代语义嵌入作为表示，从而显著提升路由方法对未见任务的泛化能力。

    

    随着可用的大语言模型（LLM）数量不断增长，如何为给定提示选择合适的模型已成为一个关键问题。路由领域的许多研究依赖于将提示语义嵌入到向量空间中，然后对嵌入表示应用轻量级分类器。这些方法在分布内表现稳健，但难以泛化到未见过的任务。通过研究语义嵌入的几何结构，我们追踪到一个明确的失效模式：决定未见提示邻居的特征是LLM选择的不可靠代理。因此，我们用以下映射替换语义嵌入：对提示运行Qwen2.5-7B-Instruct的部分前向传播，并使用其在深层的最后一个token的隐藏状态作为表示。当对这种新表示应用kNN和其他简单分类器时，我们在泛化方面获得了明确的结果：在平均各种成本惩罚下，它们的性能……

    arXiv:2610.19198v1 Announce Type: cross  Abstract: With the growing number of LLMs available, selecting which one to use for a prompt has become a key question. A large part of the routing literature relies on semantically embedding prompts into a vector space and then applying a lightweight classifier to the embedded representations. These methods perform robustly in-distribution but they struggle to generalize to unseen tasks. By studying the geometry of semantic embeddings, we trace a clear failure mode: features that determine the neighbors of unseen prompts are an unreliable proxy for LLM selection. We therefore replace the semantic embedding with the following map: we run a partial forward pass of Qwen2.5-7B-Instruct on the prompt and use the hidden state of its last token at a deep layer as the representation. When applying kNN and other simple classifiers to this new representation, we obtain a clear result in generalization: on average across cost penalties, their performance 
    
[^303]: 在线稀疏线性回归遗憾度的新下界与上界

    New Lower Bound and Upper Bounds on the Regret for Online Sparse Linear Regression

    [https://arxiv.org/abs/2610.11551](https://arxiv.org/abs/2610.11551)

    本文首次给出了在线稀疏线性回归极小极大遗憾的下界，并在无需正则性假设的条件下设计了具有更优遗憾上界的算法，刻画了该问题的信息论复杂度。

    

    我们研究在线稀疏线性回归（OSLR）问题，其中任何算法在预测时每个实例仅被允许访问 $d$ 个属性中的 $b$ 个，并在预测后可额外访问 $b_0\geq 0$ 个属性，该问题已被证明是NP难的。以往的工作聚焦于在正则性假设下设计计算高效的算法，但并未刻画其信息论复杂度。在本工作中，我们给出了OSLR极小极大遗憾的首个下界，并在没有正则性假设的条件下设计了具有更优上界的算法。我们刻画了极小极大遗憾如何随问题相关参数变化而伸缩，从而捕捉了OSLR的信息论复杂度。

    arXiv:2610.11551v1 Announce Type: new  Abstract: We study online sparse linear regression (OSLR) where any algorithm is restricted to accessing only $b$ out of $d$ attributes per instance for prediction and $b_0\geq 0$ additional attributes after prediction, which was proved to be NP-hard. Previous work focused on designing computationally efficient algorithms under regularity assumptions, but did not characterize its information theoretic complexity. In this work, we give the first lower bound on the minimax regret of OSLR and design algorithms with better upper bounds without regularity assumptions. We characterize how minimax regret scales with problem-dependent parameters, capturing the information theoretic complexity of OSLR.
    
[^304]: 大语言模型会从上下文中的奖励中学习吗？：重新思考奖励在上下文强化学习中的作用

    Do LLMs Learn from Rewards in Context? : Rethinking the role of reward in In-Context Reinforcement Learning

    [https://arxiv.org/abs/2610.11152](https://arxiv.org/abs/2610.11152)

    该研究通过受控实验发现，在大语言模型的直接上下文强化学习中，奖励信号虽然被读取却几乎不产生学习效果，而轨迹本身（即使语义被打乱或损坏）才是驱动上下文改进的关键，从而挑战了上下文学习真正实现强化学习的假设。

    

    大语言模型智能体越来越多地通过在上下文中积累经验而非更新参数来在推理阶段提升性能，这一过程通常被称为上下文强化学习（ICRL）。然而，上下文学习（ICL）是否真的能够发挥强化学习的作用，尚未经过检验。我们在其最简单的形式——直接ICRL中研究这一问题，即模型直接以原始的轨迹-奖励对为条件，并探究奖励是否真正充当学习信号。通过对六个模型在四个基准上的受控实验，我们发现奖励虽然会被模型读取，但其影响很小：翻转、随机化或移除奖励几乎不会改变性能改进曲线，即使在通过元提示明确指示模型进行探索、利用或对奖励进行推理的情况下也是如此。轨迹驱动了性能改进，但并非通过其语义内容：打乱或损坏的轨迹与真实轨迹的效果相当。

    arXiv:2610.11152v1 Announce Type: cross  Abstract: LLM agents increasingly improve at inference time by accumulating experience in context rather than by updating parameters. This process is often described as in-context reinforcement learning (ICRL). Whether in-context learning (ICL) can actually play the role of RL, however, has not been tested. We study this question in its simplest form, direct ICRL, where the model conditions directly on raw trajectory-reward pairs, and ask whether the reward acts as a learning signal. Through controlled experiments on four benchmarks across six models, we find that the reward is read, but its effect is small: flipping, randomizing, or removing the reward leaves the improvement curve almost unchanged, and this holds even under meta-prompts that explicitly instruct the model to explore, exploit, or reason over rewards. Trajectories drive improvement, but not through their semantic content: shuffled or corrupted trajectories work as well as real one
    
[^305]: 从预训练扩散表示中构建可辨识的世界模型

    Identifiable World Models from Pretrained Diffusion Representations

    [https://arxiv.org/abs/2610.07028](https://arxiv.org/abs/2610.07028)

    提出ConDA方法，通过在冻结的预训练扩散模型潜在表示之上仅学习一个轻量级对齐映射，在无需重新训练生成骨干网络的情况下，利用非线性ICA保证实现可辨识的世界模型，能够辨识潜在动态状态并保留其结构因果模型。

    

    基于扩散的世界模型能够在高维动态系统中生成和预测轨迹，但预测准确性并不意味着其潜在坐标能够恢复底层的状态变量或因果交互关系。我们探究了是否可以在不重新训练生成骨干网络的前提下，为冻结的预训练扩散模型赋予可辨识的坐标。我们证明了辅助变量非线性ICA（独立成分分析）的理论保证可以迁移到对比扩散对齐方法（Contrastive Diffusion Alignment，ConDA）中，该方法仅在冻结的扩散潜在表示之上学习一个轻量级的对齐映射。在标准的TCL/GCL假设下，对齐后的表示能够在置换和逐分量可逆变换的意义上辨识潜在动态状态，保留潜在动态结构因果模型，并将滞后图恢复问题简化为转移雅可比矩阵的稀疏性问题。我们在基于TCL、GCL和CEBRA的ConDA变体上进行了评估，并与TDRL、CaRiNG、IDOL、temporal SuaV等方法进行对比。

    arXiv:2610.07028v1 Announce Type: new  Abstract: Diffusion-based world models can generate and predict trajectories in high-dimensional dynamical systems, but predictive accuracy does not imply that their latent coordinates recover the underlying state variables or causal interactions. We ask whether a frozen pretrained diffusion model can be equipped with identifiable coordinates without retraining its generative backbone. We show that auxiliary-variable nonlinear ICA guarantees can be transferred to Contrastive Diffusion Alignment (ConDA), which learns only a lightweight alignment map on top of frozen diffusion latents. Under standard TCL/GCL assumptions, the aligned representation identifies latent dynamical states up to permutation and componentwise invertible transformations, preserves the latent dynamic structural causal model, and reduces lagged graph recovery to transition-Jacobian sparsity. We evaluate TCL-, GCL-, and CEBRA-based ConDA against TDRL, CaRiNG, IDOL, temporal SuaV
    
[^306]: JEPA-TTT：面向动态变化下规划的潜在世界模型持续测试时训练

    JEPA-TTT: Persistent Test-Time Training of Latent World Models for Planning under Dynamics Shifts

    [https://arxiv.org/abs/2610.00722](https://arxiv.org/abs/2610.00722)

    JEPA-TTT通过在测试时对预训练JEPA世界模型的潜在动力学预测器进行持续自监督训练（同时冻结视觉编码器和奖励头），使智能体在动态变化下依然能可靠规划，且无需目标图像或在线环境奖励。

    

    世界模型使智能体能够通过预测环境的未来状态来进行规划，但当测试时的动力学与训练时所见不同时，其预测可能变得不可靠。我们提出了JEPA-TTT，它在整个测试期间对预训练的动作条件化联合嵌入预测架构（JEPA）世界模型的潜在动力学预测器进行自适应调整。自监督更新在各回合之间持续累积，而视觉编码器和奖励头保持固定，从而保留了预训练的表示和任务目标。规划既不需要目标图像，也不需要在线环境奖励。JEPA-TTT采用密集回放机制，在每个时间偏移处构建预测窗口，将其保留在不断增长的缓冲区中，并从该缓冲区采样小批量数据用于预测器更新。在四个连续控制环境的八种动态变化测试中，JEPA-TTT在每一种变化下都提升了规划性能。经过500个测试回合后，它降低了自回归（预测误差）……（原文摘要到此截断）

    arXiv:2610.00722v1 Announce Type: new  Abstract: World models enable agents to plan by predicting future states of the environment, but their predictions can become unreliable when test-time dynamics differ from those seen during training. We present JEPA-TTT, which adapts the latent dynamics predictor of a pretrained action-conditioned Joint-Embedding Predictive Architecture world model throughout test time. Self-supervised updates accumulate across episodes, while the visual encoder and reward head remain fixed, preserving the pretrained representation and task objective. Planning requires neither a goal image nor online environment reward. JEPA-TTT uses dense replay, which forms prediction windows at every temporal offset, retains them in a growing buffer, and samples minibatches from that buffer for predictor updates. Across eight dynamics shifts in four continuous-control environments, JEPA-TTT improves planning on every shift. After 500 test-time episodes, it reduces autoregressi
    
[^307]: 学习隐写术容易，学习隐写式推理很难

    Learning Steganography Is Easy, Learning Steganographic Reasoning Is Hard

    [https://arxiv.org/abs/2609.39838](https://arxiv.org/abs/2609.39838)

    该论文通过对比强化学习、上下文学习和监督微调三种引导方法发现，模型较容易学会隐写传信和编码推理这两种相邻能力，而学会完全隐藏推理过程的隐写式推理则困难得多（通常仅在监督微调下才能习得），这对依赖思维链监控的AI安全方案具有重要意义。

    

    arXiv:2609.39838v1 公告类型：新论文 摘要：思维链监控作为AI监督与控制的一种方法，正受到隐写式推理可能性的威胁——即大语言模型将其推理过程隐藏在看似无害的文本之中。两种相邻的能力——隐写传信（传递一条隐藏的消息）和编码推理（以难以辨识但并未隐藏的格式进行推理）——已被证明会在真实训练流程中出现的训练压力下自发涌现，例如针对监控器的强化学习。这表明隐写式推理也可能作为训练的意外副作用而出现。本文比较了模型在三种引导方法（强化学习、上下文学习和监督微调SFT）下学习隐写式推理与这两种相邻能力的难易程度。对于大多数任务，模型只有在监督微调下才能学会隐写式推理，而它们学习隐写传信和编码推理则相对容易。

    arXiv:2609.39838v1 Announce Type: new  Abstract: Chain-of-thought monitoring as an approach for AI oversight and control is threatened by the possibility of steganographic reasoning, where LLMs conceal their reasoning inside innocuous-looking text. Two neighbouring capabilities, steganographic messaging (passing a concealed message) and encoded reasoning (reasoning in an illegible but unconcealed format), have already been shown to emerge under training pressures that occur in real pipelines, such as reinforcement learning against monitors. This suggests that steganographic reasoning too might arise as an unintended side effect of training. Here, we compare how easily models learn steganographic reasoning and these two neighbouring capabilities across three elicitation methods: reinforcement learning, in-context learning, and supervised fine-tuning (SFT).   For most tasks, models learn steganographic reasoning only under SFT, while they learn steganographic messaging and encoded reason
    
[^308]: 相同的损失，不同的梯度

    Same Loss, Different Gradients

    [https://arxiv.org/abs/2609.38786](https://arxiv.org/abs/2609.38786)

    本文揭示了在依赖特殊函数递推与数值截断的可微学习（如高维von Mises-Fisher学习）中，相同的损失值可能对应不同的梯度，从而破坏了前向目标与反向梯度的一致性。

    

    可微学习通常假设前向传播中计算的标量目标与反向传播中提供给优化器的梯度描述的是同一个数学对象。我们证明，当概率目标依赖于有限特殊函数递推、自定义反向规则和数值截断时，这种对应关系可能会失效。在高维von Mises-Fisher（vMF）学习中，实际的数值实现可能在同一学习状态下产生相同的前向得分和损失，却提供不同的梯度并遵循不同的优化轨迹。我们在有限起始的Bessel递推中刻画了这种失配的结构，并表明类间径向失配可以通过概率组合形成一个局部非保守的更新场。因此，分别评估特殊函数值及其导数的准确性，不足以刻画实际实现的学习目标。

    arXiv:2609.38786v1 Announce Type: new  Abstract: Differentiable learning typically assumes that the scalar objective evaluated in the forward pass and the gradient supplied to the optimizer in the backward pass describe the same mathematical object. We show that this correspondence can fail when probabilistic objectives rely on finite special-function recurrences, custom backward rules, and numerical clipping. In high-dimensional von Mises-Fisher learning, real numerical implementations can produce identical forward scores and losses at the same learning state while supplying different gradients and following different optimization trajectories. We characterize the structure of this mismatch in finite-start Bessel recurrence and show that classwise radial mismatch can compose through probabilities into a locally nonconservative update field. Evaluating the accuracy of special-function values and derivatives separately is therefore insufficient to characterize the realized learning obje
    
[^309]: 局部性的代价：为什么前向-前向算法表现不如反向传播？

    The Price of Locality: Why Forward-Forward Underperforms Backpropagation?

    [https://arxiv.org/abs/2609.33240](https://arxiv.org/abs/2609.33240)

    本文从优化与表示两个角度诊断了前向-前向算法（FFA）性能落后于反向传播的结构性根源：同时更新各层引起的表示分布漂移导致误差下界，且层表示相似性核随深度指数级坍缩至秩一，从而限制了FFA的有效学习能力。

    

    前向-前向算法（FFA）用逐层的局部对比目标取代反向传播（BP），从而消除了反向传递过程以及保留中间激活值的需要，但其性能与反向传播相比始终存在持续差距。本文诊断出两种结构性失效模式：优化下界与表示坍缩。在优化方面，我们证明FFA损失在每一层都满足Polyak–Łojasiewicz不等式；然而，各层同时更新会引起层间表示分布漂移，使得每一层都在对抗一个不断移动的输入分布进行优化，从而产生误差下界。在表示方面，层表示的成对相似性核随着深度增加而指数级地向秩一收缩，导致每层误差信号的多样性发生坍缩。这种坍缩限制了FFA的有效学习能力，即衡量梯度信息多样性的指标。

    arXiv:2609.33240v2 Announce Type: replace  Abstract: The Forward-Forward Algorithm (FFA) replaces backpropagation (BP) with layer-wise local contrastive objectives, eliminating the backward pass and the need to retain intermediate activations, yet suffers a persistent performance gap with BP. This paper diagnoses two structural failure modes: optimization floor and representation collapse. On the optimization side, we prove that the FFA loss satisfies the Polyak--{\L}ojasiewicz inequality at each layer; however, simultaneous layer updates induce inter-layer representation-distribution drift, so each layer optimizes against a moving input distribution and incurs an error floor. On the representational side, the pairwise similarity kernel of layer representations contracts exponentially toward rank one as depth increases, collapsing the diversity of per-layer error signals. This collapse bounds FFA's \emph{effective learning capacity}, which measures the diversity of gradient information
    
[^310]: 扩散模型的精确采样

    Accurate Sampling from Diffusion Models

    [https://arxiv.org/abs/2609.29902](https://arxiv.org/abs/2609.29902)

    提出 DM-SMC 方法，将扩散模型与序贯蒙特卡洛相结合，即使在扩散模型近似且数值求解步长有限的情况下也能实现精确采样，并在二维 $Z_2$ 对称标量场理论的二级相变附近验证了其有效性。

    

    本文研究了一种名为 DM-SMC（扩散模型 - 序贯蒙特卡洛）的新方法，该方法利用在系综样本上训练的扩散模型，对由作用量定义的系综进行采样。尽管扩散模型本身是近似的，且随机过程的数值求解采用了有限步长，SMC 的框架仍能实现精确采样。文中还研究了改进的更新策略。结果展示了一个处于二级相变附近的二维 $Z_2$ 对称标量场理论的采样效果。

    arXiv:2609.29902v2 Announce Type: replace-cross  Abstract: A new proposal called DM-SMC (Diffusion Model - Sequential Monte Carlo) is investigated, which samples ensembles defined in terms of an action, using diffusion models trained on samples from the ensemble. The SMC setup allows for accurate sampling in spite of an approximate diffusion model and the finite stepsize used in the numerical solution of the stochastic process. Improved update strategies are also investigated. Results are presented for a $Z_2$ symmetric scalar field theory in 2 dimensions near its 2nd order phase transition.
    
[^311]: 高斯流匹配调度：对采样与训练的影响

    Gaussian Flow-Matching Schedules: Implications for Sampling and Training

    [https://arxiv.org/abs/2609.25839](https://arxiv.org/abs/2609.25839)

    该论文证明高斯流匹配调度可分解为方差路径与因式分解两个独立设计选择，前者完全决定概率流、后者控制不可约回归方差，并据此推导了精确N步采样的必要漂移界以及最小化或恒定化回归方差的闭式因式分解。

    

    流匹配调度同时影响采样动力学和回归目标的方差。对于中心化的可交换高斯分布，我们证明方向相关的调度可以分解为两个独立的设计选择：方差路径，它完全决定了中间分布和概率流；以及因式分解，它在保持该概率流不变的同时控制不可约的回归方差。在采样方面，我们分析了有限步欧拉法的精度，并推导出精确N步采样所需的必要漂移界，将测地线路径与对数路径联系起来。在训练方面，对于任意固定路径，我们推导出闭式因式分解，可以最小化时间平均回归方差，或使其沿路径保持恒定。

    arXiv:2609.25839v1 Announce Type: new  Abstract: Flow-matching schedules affect both sampling dynamics and the variance of the regression target. For centered commuting Gaussians, we show that a direction-dependent schedule decomposes into two independent design choices: a variance path, which fully determines the intermediate laws and probability flow, and a factorization, which leaves this flow unchanged while controlling irreducible regression variance. On the sampling side, we analyze finite-step Euler accuracy and derive a necessary drift bound for exact N -step sampling, connecting the geodesic and the logarithmic path. On the training side, for any fixed path, we derive closed-form factorizations that either minimize time-averaged regression variance or make it constant along the path.
    
[^312]: 基于Kolmogorov-Arnold网络的多变量分位数回归

    Multivariate quantile regression via Kolmogorov-Arnold Networks

    [https://arxiv.org/abs/2609.23906](https://arxiv.org/abs/2609.23906)

    本文提出了一种基于Kolmogorov-Arnold网络（KAN）集成的新算法，用于预测随机系统中向量值目标的条件联合分布，并引入了一种新的差异度量方法。

    

    本文提出了一种新颖的算法，用于预测随机系统中向量值目标的条件联合分布，其中随机性是系统内在的，而非源于观测误差或加性噪声。多变量分位数回归同样涉及条件联合分布的建模，但代表着一个难度较低的任务：它预测向量值目标落入预定义区域的概率，识别对应于预定义概率水平的区域，或同时执行这两项任务。所提出的识别技术采用Kolmogorov-Arnold网络（KAN）集成作为灵活的函数逼近器。尽管所建议的技术在理论上并不局限于KAN，但KAN特别适合所提出的构造，因此在本研究中被广泛使用。除了训练过程之外，本工作还引入了一种新的差异度量方法，用于……（摘要原文在此处被截断）

    arXiv:2609.23906v1 Announce Type: new  Abstract: This paper introduces a novel algorithm for predicting conditional joint distributions of vector-valued targets in stochastic systems whose randomness is intrinsic rather than arising from observation errors or additive noise. Multivariate quantile regression also involves modeling conditional joint distributions but represents a less challenging task. It predicts the probability that vector-valued targets fall within predefined regions, identifies regions corresponding to predefined probability levels, or performs both tasks simultaneously. The proposed identification technique employs ensembles of Kolmogorov--Arnold networks (KANs) as flexible function approximators. Although the suggested technique is not theoretically restricted to KANs, KANs are particularly well suited to the proposed construction and are therefore used throughout this study. In addition to the training procedure, this work introduces a new discrepancy measure for 
    
[^313]: Scout：边缘设备上的开放世界物种识别

    Scout: Open-World Species Recognition on the Edge

    [https://arxiv.org/abs/2609.22897](https://arxiv.org/abs/2609.22897)

    Scout是一个面向边缘设备的自主开放世界物种识别系统，通过间歇性调用云端VLM持续教会轻量边缘模型识别新物种，在计算、能量和带宽严格受限的野生动物监测场景下实现持久的地点自适应识别能力。

    

    大型视觉语言模型（VLM）能够实现超越固定类别集合的识别，但其计算需求使其无法在许多边缘设备上运行。云端卸载使这一能力变得可用，但发送每张图像都会消耗稀缺的带宽和通信能量。我们探讨如何在严格的计算、能量和带宽预算内，将VLM的开放世界识别能力带到边缘端。野生动物监测为探索这一问题提供了天然场景，因为红外触发相机（camera traps）会遇到部署时未知的物种。我们提出了Scout，一个自主的开放世界识别系统，它间歇性地调用云端VLM来向紧凑的边缘模型教授新类别。仅需给定部署位置和空场景帧，Scout就能自主地将VLM识别出的每个物种转化为资源高效的边缘模型中持久的、针对特定地点的识别能力，而无需预定义……（摘要在此处截断）

    arXiv:2609.22897v1 Announce Type: cross  Abstract: Large vision-language models (VLMs) enable recognition beyond a fixed class set, but their computational demands prevent them from running on many edge devices. Cloud offload makes this capability accessible, but sending every image consumes scarce bandwidth and communication energy. We ask how to bring the open-world recognition capability of VLMs to the edge while operating within tight compute, energy, and bandwidth budgets. Wildlife monitoring provides a natural setting for exploring this question because camera traps encounter species not known at deployment. We present Scout, an autonomous open-world recognition system that invokes a cloud VLM intermittently to teach new classes to a compact edge model. Given only the deployment location and empty site frames, Scout autonomously turns each species identified by the VLM into persistent, site-conditioned recognition capability in a resource-efficient edge model, without a predefine
    
[^314]: 缓解重复博弈中的报复性算法合谋

    Mitigating Retaliatory Algorithmic Collusion in Repeated Games

    [https://arxiv.org/abs/2609.20548](https://arxiv.org/abs/2609.20548)

    该论文提出了CURB奖励塑形框架，通过将Q-learning合谋行为与简单惩罚码理论形式化关联，利用合作与背叛历史下策略间的全变分距离检测并惩罚算法合谋，为一般性重复博弈提供了通用的合谋缓解方法。

    

    在重复交互中被训练以最大化自身奖励的强化学习智能体可以收敛到类似显式合谋的超竞争结果，而无需通信或共享设计。现有的缓解方法大多局限于特定的经济场景，如双边平台和拍卖，因此如何为一般性的重复博弈设计干预措施仍是一个开放问题。我们通过形式化先前工作中关于Q-learning合谋的经验观察与经典的简单惩罚码理论之间的联系来解决这一空白。我们证明，任何非平凡的简单惩罚码都会在智能体的策略中诱导出可量化的条件依赖性，这种依赖性可以通过智能体在合作历史与背叛历史下动作分布之间的全变分距离检测出来。基于这一联系，我们提出了CURB（通过奖励塑形和信念注入实现合谋解缠），这是一个奖励塑形框架，通过惩罚这种全变分……

    arXiv:2609.20548v1 Announce Type: cross  Abstract: Reinforcement learning agents trained to maximize their own reward in repeated interactions can converge to supra-competitive outcomes resembling explicit collusion, without communication or shared design. Existing mitigation approaches are largely tied to specific economic settings, like two-sided platforms and auctions, leaving open how to design interventions for general repeated games. We address this gap by formalizing the connection between empirical observations from prior work on Q-learning collusion and classical theory of Simple Penal Codes (SPCs). We show any non-trivial SPC induces a quantifiable conditional dependence in agents' policies, detectable via the total variation distance between an agent's action distributions across cooperation and defection histories. Building on this connection, we propose CURB (Collusion Unwinding via Reward shaping and Belief injection), a reward-shaping framework that penalizes this Total 
    
[^315]: QEncodeBench：大语言模型能否将经典问题编码为经验证的量子预言机？

    QEncodeBench: Can Large Language Models Encode Classical Problems into Verified Quantum Oracles?

    [https://arxiv.org/abs/2609.20319](https://arxiv.org/abs/2609.20319)

    该论文提出QEncodeBench基准，首次通过对抗性自验证的完整解集等价性检查，系统测量大语言模型将经典约束问题编码为经验证量子相位预言机的能力，发现无推理模式的代码模型几乎完全失败，而启用原生推理可使准确率提升一个数量级。

    

    Grover搜索、振幅放大和量子计数都依赖于同一个可复用的子程序——相位预言机，而算法文献通常将其构造视为既定前提：假定经典谓词已经被编码为正确的、资源受限的电路。我们将这一假设转化为可测量的能力。QEncodeBench让大语言模型（LLM）承担将经典约束问题编码为相位预言机的任务，并使用一个对抗性自验证的验证器对生成的电路进行评分，该验证器能够判定完整解集在全局相位意义下的等价性，同时要求辅助比特恢复原状并强制执行资源预算。我们证明，基于采样的基态测试会系统性高估这种能力。以这种方式测量，各模型之间呈现显著分化：不带推理模式的代码模型几乎无法解决任何问题，而在相同模型权重上启用原生推理模式可使准确率提升一个数量级。失败案例绝大多数……（摘要原文在此处截断）

    arXiv:2609.20319v1 Announce Type: cross  Abstract: Grover search, amplitude amplification, and quantum counting all rely on the same reusable subroutine, a phase oracle, whose construction the algorithms literature takes as given: the classical predicate is assumed to be already encoded as a correct, resource-bounded circuit. We turn this assumption into a measured capability. QEncodeBench tasks large language models (LLMs) with encoding classical constraint problems as phase oracles and scores the generated circuits with an adversarially self-validated verifier that decides full solution-set equivalence up to a global phase, with ancillas restored and resource budgets enforced. Sampled basis-state tests, we show, systematically overestimate this ability. Measured this way, models separate sharply: code models without a reasoning mode solve essentially nothing, and enabling native reasoning on identical weights improves accuracy by an order of magnitude. The failures are overwhelmingly
    
[^316]: 超越Token局部模仿：面向在线策略蒸馏的奖励兼容时序信用分配

    Beyond Token-Local Imitation: Reward-Compatible Temporal Credit Assignment for On-Policy Distillation

    [https://arxiv.org/abs/2609.16937](https://arxiv.org/abs/2609.16937)

    提出γOPD方法，通过折扣时序信用分配和奖励兼容的有界混合机制，在大语言模型在线策略蒸馏中统一了token级与序列级目标，在获得长时程监督的同时保证与时间跨度无关的优化稳定性。

    

    在线策略蒸馏已成为大语言模型后训练的一种有效方法，然而现有目标函数在目标保真度与优化稳定性之间存在权衡。Token级OPD提供稳定但局部的监督，而序列级OPD能够捕捉未来信用，但代价是依赖于时间跨度的方差。我们为这些方法建立了一个统一的时序信用视角，表明实际中的token级OPD可以解释为序列级反向KL梯度的一种时序近似。基于这一联系，我们提出了γOPD，该方法利用折扣时序信用分配来平衡长时程监督与优化稳定性，同时具有与时间跨度无关的方差界。我们进一步为γOPD开发了一种奖励兼容的有界混合（RBM）机制，通过平衡可验证的结果反馈与折扣后的OPD优势，从而超越……（原文摘要在此处截断）

    arXiv:2609.16937v1 Announce Type: cross  Abstract: On-policy distillation (OPD) has emerged as an effective approach for large language model post-training, yet existing objectives face a trade-off between objective fidelity and optimization stability. Token-level OPD provides stable but local supervision, whereas sequence-level OPD captures future credit at the cost of horizon-dependent variance. We establish a unified temporal-credit view of these formulations, showing that practical token-level OPD can be interpreted as a temporal approximation to the sequence-level reverse-KL gradient. Building on this connection, we propose $\gamma$OPD, which uses discounted temporal credit assignment to balance long-horizon supervision and optimization stability, while admitting a horizon-independent variance bound. We further develop a reward-compatible bounded mixing (RBM) mechanism for $\gamma\mathrm{OPD}$ that balances verifiable outcome feedback with the discounted OPD advantage to move beyo
    
[^317]: 连接控制、推断、输运与热力学：从理论到学习中的应用

    Bridging Control, Inference, Transport, and Thermodynamics: From Theory to Applications in Learning

    [https://arxiv.org/abs/2609.15897](https://arxiv.org/abs/2609.15897)

    这篇综述以“在动力学或统计约束下优化类自由能泛函”为共同主线，将控制理论、最优输运、概率推断、非平衡热力学与机器学习五个领域融会贯通，并展示了其在强化学习、变分推断和生成建模中的应用。

    

    过去十年间，从高维数据中学习复杂结构的强大方法得到了长足发展。这些进展凸显了物理学、应用数学和机器学习各子学科之间深层次的联系。在这篇综述中，我们将这些常以不同语言表述的思想汇集在一起，突出一条贯穿五个不同领域的概念主线：控制理论、最优输运、概率推断、非平衡热力学和机器学习。它们的共同主题是在动力学或统计约束下优化类自由能的泛函。我们沿着这条主线进行了一次引导式的梳理，并介绍了其在强化学习、变分推断和生成建模中的若干应用。本综述不要求读者预先熟悉这些主题，而是从源于物理学的原理出发展开。

    arXiv:2609.15897v1 Announce Type: cross  Abstract: The last decade has seen the development of powerful methods for learning complex structure from high-dimensional data. These advances have brought to the foreground fundamental connections between subdisciplines of physics, applied mathematics, and machine learning. In this review, we bring together some of these ideas, often expressed in different languages, to highlight a conceptual thread that links five distinct fields: control theory, optimal transport, probabilistic inference, non-equilibrium thermodynamics, and machine learning. A common theme is the optimization of free-energy-like functionals under dynamical or statistical constraints. We offer a guided tour through this thread and present selected applications in reinforcement learning, variational inference, and generative modeling. The review does not assume prior familiarity with these topics, and begins with principles originating from physics.
    
[^318]: 无需环境采样的强化学习奖励函数指定方法

    Specifying Reward Functions for RL Without Environment Sampling

    [https://arxiv.org/abs/2609.15544](https://arxiv.org/abs/2609.15544)

    提出了EARS方法，利用LLM从任务描述构建奖励特征，并通过在想象轨迹上的偏好学习特征权重，实现无需环境交互的强化学习奖励函数设计。

    

    让人类利益相关者能够指定带来期望结果的奖励函数，是部署强化学习智能体的一个关键挑战。基于偏好的方法（如在线RLHF）可以减轻手动奖励设计的负担，但它们需要反复训练策略、从真实世界采样轨迹并获取反馈，这在环境交互计算代价高昂或不安全的场景中并不实用。我们提出了无经验自主奖励规范方法，这是一种无需环境交互即可从偏好中学习奖励函数的方法。我们的方法使用结构化的LLM中介流程，从任务描述和环境观测空间中构建一小组富有表现力的奖励特征，然后在该特征空间中策略性地采样想象轨迹，并从对想象轨迹对的偏好中学习特征权重。

    arXiv:2609.15544v1 Announce Type: cross  Abstract: Enabling human stakeholders to specify reward functions that lead to their desired outcomes is a key challenge in deploying reinforcement learning agents. Preference-based methods such as online RLHF can reduce the burden of manual reward design, but they require repeatedly training policies, sampling trajectories from the real world, and eliciting feedback, making them impractical in settings where environment interaction is computationally expensive or unsafe. We introduce Experience-Free Autonomous Reward Specification (EARS), a method for learning reward functions from preferences without environment interaction. Our approach uses a structured LLM-mediated process to construct a small set of expressive reward features from a task description and the environment observation space, then strategically samples imagined trajectories in this feature space and learns feature weights from preferences over the imagined trajectory pairs. We 
    
[^319]: X-CoSD：通信高效的跨词表协同投机解码

    X-CoSD: Communication-Efficient Cross-Vocabulary Collaborative Speculative Decoding

    [https://arxiv.org/abs/2609.09166](https://arxiv.org/abs/2609.09166)

    提出了X-CoSD框架，通过混合重采样将残差重采样拆分为设备端公共词表区域和服务器端大语言模型专属区域，实现了跨异构词表的无损且通信高效的协同投机解码。

    

    本文研究了协同投机解码，这是一种分布式大语言模型推理框架，其中设备端的小语言模型起草候选词元，服务器端的大语言模型对其进行验证。现有的协同投机解码方法假设小语言模型和大语言模型共享词表，并且由于残差重采样需要在用户设备和边缘服务器之间交换词元分布，会产生巨大的通信负载。为了解决这些限制，我们提出了跨词表协同投机解码，这是一个面向异构小语言模型-大语言模型词表的无损且通信高效的协同投机解码框架。X-CoSD建立在混合重采样（HR）之上，该方法将残差重采样拆分为设备端的公共词表区域和服务器端的大语言模型专属区域，从而只需传输公共词表区域的分布。我们进一步提出了X-CoSD-E，这是一种基于服务器重采样的增强变体。

    arXiv:2609.09166v1 Announce Type: new  Abstract: This paper investigates collaborative speculative decoding (CoSD), a distributed large language model (LLM) inference framework in which an on-device small language model (SLM) drafts candidate tokens and a server LLM verifies them. Existing CoSD methods assume a shared vocabulary between the SLM and the LLM and incur substantial communication load because residual resampling requires token distribution exchange between the user device and the edge server. To address these limitations, we propose cross-vocabulary CoSD (X-CoSD), a lossless and communication-efficient CoSD framework for heterogeneous SLM-LLM vocabularies. X-CoSD is built on hybrid resampling (HR), which splits residual resampling across the common-vocabulary region on the device and the LLM-only region on the server, so that distribution transmission is required only for the common-vocabulary region. We further propose X-CoSD-E, an enhanced variant based on server resampli
    
[^320]: WeatherNext 3：利用原始观测数据提升全球天气模型的分辨率与性能

    WeatherNext 3: Increasing resolution and performance of global weather models with raw observations

    [https://arxiv.org/abs/2609.03582](https://arxiv.org/abs/2609.03582)

    WeatherNext 3通过直接引入原始观测数据（尤其是低延迟地球静止卫星数据），实现了每小时更新的高分辨率天气预报（0.1度、小时级），在概率性中期预报技能上确立了新的最先进水平。

    

    最先进的AI天气模型已展现出出色的中期预报技能和计算效率，但存在两个关键缺陷：其预报的空间和时间分辨率低于最好的物理模型，并且它们完全使用分析数据进行初始化和训练。因此，它们无法直接利用观测数据，且分析数据中的任何偏差都会被预报所继承。WeatherNext 3解决了这些缺陷，并在概率性中期预报技能方面确立了新的最先进水平。首先，WeatherNext 3通过引入低延迟的地球静止卫星数据，每小时生成新的预报（而非像传统全球模型那样每6小时一次）。其次，WeatherNext 3的时间和空间分辨率与基于物理的全球模型相当，具有小时级时间步长和0.1度分辨率的单层变量，包括太阳辐射和云……

    arXiv:2609.03582v1 Announce Type: new  Abstract: State-of-the-art AI weather models have shown impressive medium-range forecast skill and computational efficiency, but suffer two key shortcomings: their forecasts have lower spatial and temporal resolution than the best physics-based models and they are exclusively initialized with and trained on analysis data. As a result, they cannot directly make use of observations, and any biases in the analysis are inherited by the forecast. WeatherNext 3 addresses these shortcomings and establishes a new state-of-the-art for probabilistic medium-range forecasting skill. First, WeatherNext 3 generates new forecasts every hour (rather than every 6 hours like traditional global models) by ingesting low-latency geostationary satellite data. Second, WeatherNext 3's temporal and spatial resolution are on par with physics-based global models, with hourly time steps and 0.1 degree resolution for single-level variables, including solar radiation and cloud
    
[^321]: FlashKAN：基于截断幂形式的B样条KAN

    FlashKAN: B-Spline KANs via Truncated Power Form

    [https://arxiv.org/abs/2609.01956](https://arxiv.org/abs/2609.01956)

    FlashKAN用逼近论中的截断幂形式取代Cox-de Boor递归，通过torch.compile融合为单一GPU内核并结合有界坐标稳定化，显著加速了KAN中B样条激活函数的计算，并提供了开源软件包。

    

    Kolmogorov-Arnold网络（KAN）将可学习的B样条激活函数放置在网络边上，而非在节点上使用固定激活函数。标准的Cox-de Boor递归在计算k次样条的这些激活函数时需要k次顺序传递，消耗了超过90%的前向传播时间。FlashKAN用截断幂形式取代了这种递归，这是逼近论中的一个经典结果，它将每个均匀三次B样条表示为在移位节点位置上的五个(x)_+^3项。本文做出了三项贡献：(1) 一个torch.compile融合的实现，将这些操作合并为单个GPU内核，消除了所有递归、跨度查找和散布-聚集操作；(2) 一种有界坐标稳定化方法，将归一化输入钳制到[0, k+1]，防止了历史上促使Cox-de Boor递归被采用的灾难性抵消问题；(3) 一个可用于生产环境的开源软件包（pip install flashkan）。

    arXiv:2609.01956v1 Announce Type: new  Abstract: Kolmogorov-Arnold Networks (KANs) place learnable B-spline activations on network edges rather than fixed activations on nodes. The standard Cox-de Boor recursion evaluates these activations through k sequential passes for degree-k splines, consuming over 90% of forward-pass time. FlashKAN replaces this recursion with the truncated power form, a classical result from approximation theory that expresses each uniform cubic B-spline as five (x)_+^3 terms at shifted knot positions. This paper makes three contributions: (1) a torch.compile-fused implementation that collapses these operations into a single GPU kernel, eliminating all recursion, span lookup, and scatter-gather operations; (2) a bounded-coordinate stabilization that clamps the normalized input to [0, k+1], preventing the catastrophic cancellation that historically motivated the Cox-de Boor recursion; and (3) a production-ready, open-source package (pip install flashkan) that ser
    
[^322]: Sim2Signal：面向交通信号控制的仿真到现实基准测试

    Sim2Signal: Sim-to-Real Benchmarks for Traffic Signal Control

    [https://arxiv.org/abs/2609.01676](https://arxiv.org/abs/2609.01676)

    提出Sim2Signal基准，将交通信号控制中的仿真到现实差距分解为观测、动作、转移和奖励四类差距并逐一单独诱导，从而为系统评估缓解方法提供了标准化测试平台。

    

    强化学习在仿真环境中能够实现强大的交通信号控制性能，然而在仿真器中训练的策略一旦部署到现实世界往往会失效，这种失败被称为“仿真到现实差距”。当强化学习应用于交通信号控制时，这种差距来源于多个方面：感知、动作执行、交通动态以及控制目标。它们的相对影响以及现有仿真到现实缓解方法的可靠性仍缺乏充分理解，且该领域一直缺乏一个能够系统衡量这种差距并评估缓解方法的标准基准。我们提出了Sim2Signal，该基准将仿真到现实差距分解为观测差距、动作差距、转移差距和奖励差距，分别对应底层马尔可夫决策过程四个组成部分的不匹配，并在共享协议下单独诱导每种差距。我们在2个基础控制器上评估了18种缓解方法，涵盖33种差距设置和10个校准场景……

    arXiv:2609.01676v1 Announce Type: new  Abstract: Reinforcement learning achieves strong traffic signal control performance in simulation, yet policies trained in simulators often fail once deployed in the real world, a failure known as the Sim-to-Real gap. When RL is applied to traffic signal control, this gap arises from several sources: sensing, action execution, traffic dynamics, and the control objective. Their relative impact and the reliability of existing Sim-to-Real mitigation methods remain insufficiently understood, and the field lacks a standard benchmark for systematically measuring the gap and evaluating mitigation methods. We present Sim2Signal, a benchmark that decomposes the Sim-to-Real gap into observation, action, transition, and reward gaps, corresponding to mismatches in the four components of the underlying MDP, and induces each gap in isolation under a shared protocol. We evaluate 18 mitigation methods on 2 base controllers, across 33 gap settings and 10 calibrate
    
[^323]: 非为破坏，而为见证：用于隐私保护大语言模型验证的对抗性探针

    Not to Break, but to Attest: Adversarial Probes for Privacy-Preserving LLM Verification

    [https://arxiv.org/abs/2608.27954](https://arxiv.org/abs/2608.27954)

    提出一种基于zk-SNARK的隐私保护审计框架，利用对抗性探针放大模型部署后修改所导致的logit漂移，从而在无需访问专有模型权重的情况下验证大语言模型是否被篡改。

    

    大语言模型在部署后的改动可能在保持常规输出大体不变的情况下改变模型行为，这在模型权重为专有资产时给AI治理带来了挑战。我们提出了一个基于zk-SNARK的隐私保护审计框架，该框架搜索以对抗样本思路设计的探针，以放大已批准模型与修改后部署之间的logit漂移。我们的框架在不同的访问模型下探索互补的探针族：基于词元的探针在黑盒设置下运行，仅需要输入接口、分词器和词表；基于嵌入的探针需要对嵌入接口的灰盒访问；压力探针依赖额外的接口能力，但不需要对模型权重或架构的完全白盒访问。这一范围使探针选择能够在敏感性、访问需求和部署成本之间取得平衡。我们在多个大语言模型上评估了探针构建方法。

    arXiv:2608.27954v1 Announce Type: cross  Abstract: Post-deployment changes to large language models can alter behavior while leaving routine outputs largely unchanged, creating a challenge for AI governance when model weights are proprietary. We present a privacy-preserving zk-SNARK-based audit framework that searches for probes designed in the spirit of adversarial examples to amplify logit drift between an approved model and a modified deployment. Our framework explores complementary probe families under different access models. Token-based probes operate in a black-box setting and require only the input interface, tokenizer, and vocabulary. Embedding-based probes require gray-box access to the embedding interface. Stress probes rely on additional interface capabilities but do not require full white-box access to model weights or architecture. This range allows probe selection to balance sensitivity, access requirements, and deployment cost. We evaluate probe constructions across LLM
    
[^324]: 当Muon遇上任务干扰：持续学习与模型合并的谱视角

    When Muon Meets Task Interference: A Spectral Perspective on Continual Learning and Model Merging

    [https://arxiv.org/abs/2608.27518](https://arxiv.org/abs/2608.27518)

    该论文揭示持续学习中的灾难性遗忘与模型合并中的权重解缠误差本质上是同一现象——任务干扰，并将其统一归结为逐层Frobenius内积，进而从理论上证明优化器可通过控制参数更新的谱范数来缓解任务干扰。

    

    持续学习（CL）和模型合并（MM）都旨在获得一个在多个任务上均表现良好的单一模型，二者分别面临灾难性遗忘和权重解缠误差的挑战。在现有文献中，这些困难往往被分开处理，并通过各种不同的方案加以缓解，而基础优化器所诱导的几何结构则被视为一个实现细节。在这项工作中，我们证明这两个困难实际上是同一现象的两个实例：对一个任务有益的参数更新会改变模型在另一个任务上的输出。我们将这一共同现象形式化为“任务干扰”，并将其归结为一个统一的逐层Frobenius内积 ⟨ΔW_ℓ, J_ℓ(x)⟩_F。这一量进而被用于揭示优化器所扮演的角色。我们从理论上推导出一个上界，将谱范数 ‖ΔW_ℓ‖_2 分离出来，作为优化器可控的关键因素。

    arXiv:2608.27518v1 Announce Type: new  Abstract: Continual learning (CL) and model merging (MM) both aim to obtain a single model that performs well across multiple tasks, challenged respectively by catastrophic forgetting and weight-disentanglement error. In the literature, these difficulties are merely treated separately and mitigated through a variety of solutions, while the geometry induced by the base optimizer is treated as an implementation detail. In this work, we show that the two difficulties are in fact two instances of the same phenomenon: a parameter update useful for one task shifts the model's outputs on another. We formalize this shared phenomenon as \textit{task interference} and reduce it to a common layer-wise Frobenius inner product $\langle \Delta W_\ell, J_\ell(x)\rangle_F$. This quantity, in turn, is utilized to expose the role of the optimizer. We theoretically derive an upper bound that isolates the spectral norm $\|\Delta W_\ell\|_2$ as an optimizer-controllab
    
[^325]: 加速住宅太阳能电力系统采用：基于动态结构模型的政策分析

    Accelerating the Adoption of Residential Solar Power Systems: Policy Analysis using a Dynamic Structural Model

    [https://arxiv.org/abs/2608.23796](https://arxiv.org/abs/2608.23796)

    本文提出一个动态结构模型，分析家庭光伏采用决策及其驱动因素，为政策制定者提供数据驱动的激励政策优化建议。

    

    arXiv:2608.23796v1 公告类型：交叉 摘要：问题定义：太阳能发电是旨在满足日益增长的电力需求和减少碳排放的能源组合的战略组成部分。政府和市政当局通过前期回扣和税收抵免鼓励家庭光伏（PV）采用。有限的预算要求基于原则的、数据驱动的政策，这些政策需考虑采用的驱动因素和激励措施对采用率的影响。方法/结果：我们开发了一个住宅光伏扩散的动态结构模型，基于前瞻性家庭的采用决策，这些家庭权衡现在安装与稍后安装之间的经济取舍。采用取决于投资回报和邻近采用者的影响。该模型按房屋价值和城市化水平细分家庭，纳入未观察到的异质性，并捕捉时空安装动态。我们使用贝叶斯方法和详细的家庭级数据估计模型。

    arXiv:2608.23796v1 Announce Type: cross  Abstract: Problem definition: Solar electricity generation is a strategic component of energy portfolios designed to meet growing demand and reduce carbon emissions. Governments and municipalities encourage household photovoltaic (PV) adoption through upfront rebates and tax credits. Limited budgets require principled, data-driven policies that account for the drivers of adoption and the effects of incentives on adoption rates.   Methodology/results: We develop a dynamic structural model of residential PV diffusion based on adoption decisions by forward-looking households that weigh the economic trade-offs between installing now and later. Adoption depends on return on investment and influence from neighboring adopters. The model segments households by home value and urbanization level, incorporates unobserved heterogeneity, and captures spatiotemporal installation dynamics. We estimate the model using Bayesian methods and detailed household-lev
    
[^326]: 设计即缓存？针对边缘内存带宽墙训练混合专家路由器局部性：一项预注册的负结果与系统测量研究

    Cacheable by Design? Training Mixture-of-Experts Routers for Locality Against the Edge Memory-Bandwidth Wall: A Pre-Registered Negative Result with a Systems Measurement Study

    [https://arxiv.org/abs/2608.18261](https://arxiv.org/abs/2608.18261)

    本研究通过系统测量和预注册实验证明，MoE模型的路由局部性虽存在但难以通过训练提升，且边缘内存带宽墙是实际部署中的主要瓶颈，提出了可复现的负结果和测量工具。

    

    arXiv:2608.18261v1 公告类型：新 摘要：在单个8 GB GPU上服务一个235B参数的混合专家（MoE）模型，瓶颈不在于计算，而在于内存带宽：解码必须从任何存储层流式传输每个令牌的活跃专家，而在消费级硬件上，大多数专家位于比RAM慢得多的SSD上。我们在Qwen3-235B（Q4_K_M，134 GB）上量化了这一带宽墙：实测解码速度为0.44令牌/秒（热启动），与每令牌字节数/带宽模型匹配，而一种应能摊销一次磁盘扫描的批处理方案，在批大小32时因分页抖动而崩溃。我们构建了llama-moe-trace，一个零侵入的路由遥测工具，并在Qwen3-30B上测量路由：相邻令牌专家重用是随机概率的2.0倍，95%的流量使用52.5%的专家，而一个仅占13.4%专家的LRU缓存服务了66%的请求。然后我们探究可缓存性是否可训练：我们预注册了带有辅助局部性和领域路由器损失的137M MoE语言模型训练，在联合标准下进行。

    arXiv:2608.18261v1 Announce Type: new  Abstract: Serving a 235B-parameter Mixture-of-Experts (MoE) model on a single 8 GB GPU is bottlenecked not by compute but by memory bandwidth: decode must stream each token's active experts from whichever tier holds them, and on consumer hardware most experts sit on an SSD far slower than RAM. We quantify this bandwidth wall on Qwen3-235B (Q4_K_M, 134 GB): measured decode is 0.44 tok/s warm, matching a bytes-per-token / bandwidth model, while a batching scheme that should amortize one disk sweep instead collapses at batch 32 from paging thrash. We build llama-moe-trace, a zero-surgery router-telemetry tool, and measure routing on Qwen3-30B: adjacent-token expert reuse is 2.0x chance, 95% of traffic uses 52.5% of experts, and an LRU cache of 13.4% of experts serves 66% of requests. We then ask whether cacheability is trainable: we pre-register training of 137M MoE language models with auxiliary locality and domain router losses, under joint criteri
    
[^327]: 熵约束的自适应随机量化

    Entropy-Constrained Adaptive Stochastic Quantization

    [https://arxiv.org/abs/2608.18147](https://arxiv.org/abs/2608.18147)

    本文提出了一种熵约束的自适应随机量化方法，通过联合优化量化值以在熵预算下最小化均方误差，并提供了高效的最优动态规划解决方案。

    

    自适应随机量化（ASQ）是一种近期引入的量化方法，它在给定输入下优化均方误差（MSE）的同时保持无偏性。该方法旨在缓解现代数据和机器学习工作负载中的通信和内存瓶颈，包括模型压缩、梯度压缩、KV缓存压缩以及最近邻搜索。此外，实际系统可以通过无损熵编码器进一步压缩量化数据。然而，现有的无偏方法（包括ASQ）在选择量化值时未考虑后续的编码阶段，从而损失了精度。我们提出了熵约束的自适应随机量化（ECASQ）问题，该问题在熵预算和无偏性约束下，联合选择自适应量化值以最小化MSE。我们给出了一种最优动态规划算法，其时间复杂度为$O(sd^2)$，空间复杂度为$O(d^2)$，适用于长度为d的向量，且最多支持s个量化级别。

    arXiv:2608.18147v1 Announce Type: cross  Abstract: Adaptive stochastic quantization (ASQ) is a recently introduced quantization approach that optimizes the Mean Squared Error (MSE) for a given input while preserving unbiasedness. It is designed to alleviate the communication and memory bottlenecks of modern data and machine learning workloads, including model, gradient, and KV-cache compression and nearest-neighbor search. Further, practical systems can then compress quantized data with a lossless entropy encoder. However, existing unbiased methods, including ASQ, choose their quantization values without considering this later encoding stage, leaving accuracy on the table.   We formulate the Entropy Constrained Adaptive Stochastic Quantization (ECASQ) problem, which jointly selects adaptive quantization values to minimize MSE under an entropy budget and an unbiasedness constraint. We give an optimal dynamic program with $O(sd^2)$ time and $O(d^2)$ space for a length-d vector and at mos
    
[^328]: 库拉穆拉托神经算子：通过耦合振子动力学学习求解偏微分方程

    The Kuramoto Neural Operator: Learning to Solve PDEs via Coupled Oscillator Dynamics

    [https://arxiv.org/abs/2608.10234](https://arxiv.org/abs/2608.10234)

    提出库拉穆拉托神经算子（KNO），通过相互作用的潜在振子场的演化来表示解算子，突破了传统固定基表示的局限，在多样化偏微分方程基准上取得了优于现有方法的性能。

    

    算子学习是计算科学中快速发展的一个领域。它特别适合于需要在变化的物理配置下反复求解偏微分方程（PDE）的问题。大多数现有架构在固定基中表示解算子。虽然这一假设与全局结构很好地契合，但对于由物理空间中局部相互作用所支配的现象而言，它并不那么适用。我们探索了一种替代视角，其动机来自这样一个观察：耦合振子系统的连续极限可以描述一大类偏微分方程。基于这一思想，我们引入了库拉穆拉托神经算子（KNO），它通过相互作用的振子潜在场的演化来表示解。在多样化的偏微分方程基准测试集合上，KNO取得了强大的预测性能，相比竞争方法有所改进。我们的实验评估……

    arXiv:2608.10234v2 Announce Type: replace-cross  Abstract: Operator learning is a rapidly advancing area of computational science. It is particularly well suited to problems where a partial differential equation (PDE) must be solved repeatedly under varying physical configurations. Most existing architectures represent the solution operator in a fixed basis. While this assumption is well aligned with global structures, it is less suitable for phenomena governed by local interactions in physical space. We explore an alternative perspective motivated by the observation that the continuum limit of coupled oscillator systems can describe a broad class of PDEs. Building on this idea, we introduce the Kuramoto Neural Operator (KNO), which represents the solution through the evolution of a latent field of interacting oscillators. Across a diverse collection of PDE benchmarks, KNO achieves strong predictive performance, with improvements over competing approaches. Our experimental evaluation a
    
[^329]: ArborEnum：基于连续特征的决策树Rashomon集合枚举

    ArborEnum: Decision Tree Rashomon Sets over Continuous Features

    [https://arxiv.org/abs/2608.04310](https://arxiv.org/abs/2608.04310)

    该论文提出了首个利用连续特征有序结构来精确枚举决策树Rashomon集合的算法，并进一步提供了用于近似枚举的松弛方法和可逐步细化结果的随时算法。

    

    Rashomon效应描述了许多模型在同一学习任务上能够取得几乎同等性能的现象，这对模型的鲁棒性、特征重要性和可定制性具有重要意义。这些应用场景促使人们计算Rashomon集合：即所有正则化损失接近最优的模型的集合。决策树是为数不多的可以完全枚举Rashomon集合的模型类别之一，但此类计算一直依赖于对原始数据的二值化处理，要么限制每棵树允许进行的分裂方式，要么大幅增加原本已经十分困难的组合问题的复杂性。我们提出了首个能够在利用连续特征有序结构的同时精确枚举决策树Rashomon集合的算法。我们还进一步开发了用于近似枚举的松弛方法以及一种随时算法，该算法可以逐步细化模型集合……

    arXiv:2608.04310v3 Announce Type: replace  Abstract: The Rashomon effect describes the phenomenon that many models can achieve nearly equivalent performance on the same learning task, with significant ramifications for robustness, feature importance, and customizability. These use cases motivate the computation of Rashomon sets: the set of all models whose regularized loss is near-optimal. Decision trees are one of the few model classes for which Rashomon sets can be fully enumerated, but this computation has always been conditional on a binarization of the original data, either restricting which splits each tree is allowed to make or substantially increasing the complexity of an already difficult combinatorial problem. We introduce the first algorithm that exactly enumerates decision-tree Rashomon sets while exploiting the ordered structure of continuous features. We further develop a relaxation for approximate enumeration and an anytime algorithm that progressively refines the set of
    
[^330]: 近似推测解码

    Approximate Speculative Decoding

    [https://arxiv.org/abs/2608.03447](https://arxiv.org/abs/2608.03447)

    本文提出了一种无需训练的近似推测解码方法，通过预算化的最长前缀选择和受限的不匹配接受，有效重用目标贪心后缀，从而提升解码效率。

    

    arXiv:2608.03447v2 公告类型：替换交叉。摘要：推测解码通过目标模型并行验证草稿块来加速自回归生成。在标准贪心验证下，解码在第一个与目标argmax不同的草稿标记处停止，丢弃剩余的目标评分后缀。尽管接受这种不匹配会改变解码轨迹，但当其标记在实现的前缀下仍保持目标贪心时，可以使连续后缀可重用。在本文中，我们引入了**近似推测解码（ASD）**，这是一种无需训练的验证器，将二元首次不匹配截断替换为预算化的最长前缀选择。ASD接受选定的不匹配，受局部目标逻辑回归门控、每块异常上限和持久请求级逻辑回归预算的约束，然后重用连续的目标贪心后缀，无需额外的近似决策或目标模型前向传递。ASD既不需要新的dr

    arXiv:2608.03447v2 Announce Type: replace-cross  Abstract: Speculative decoding accelerates autoregressive generation by verifying a draft block with a target model in parallel. Under standard greedy verification, decoding stops at the first draft token that differs from the target argmax, discarding the remaining target-scored suffix. Although accepting such a mismatch changes the decoding trajectory, it can make a contiguous suffix reusable when its tokens remain target-greedy under the realized prefix. In this paper, we introduce \textbf{Approximate Speculative Decoding (ASD)}, a training-free verifier that replaces binary first-mismatch truncation with budgeted longest-prefix selection. ASD accepts selected mismatches subject to a local target-logit regret gate, a per-block exception cap, and a persistent request-level regret budget, then reuses the contiguous target-greedy suffix without additional approximate decisions or target-model forward passes. ASD requires neither a new dr
    
[^331]: 扩散模型中的伪随机流作为可学习输入影响生成质量

    Pseudorandom Streams within Diffusion Models Act as Learnable Inputs That Affect Generation Quality

    [https://arxiv.org/abs/2608.02575](https://arxiv.org/abs/2608.02575)

    本文发现扩散模型中的伪随机流若包含可学习结构，会被模型利用以降低损失，从而显著影响生成质量，且这种效应主要源于扩散噪声角色的可预测性。

    

    数字学习系统消耗的是具体的伪随机值，而非抽象的随机变量。这些值在训练期间进入实际损失及其梯度。如果伪随机流包含模型可访问的结构，那么这种结构就可能成为学习系统所学内容的一部分。我们证明，这种效应足以改变扩散模型的生成质量。对于扩散噪声预测，存在两条相关途径可减少损失：模型可以学习干净数据的规律性并利用它们推断添加的噪声，也可以利用噪声源本身的规律性从噪声输入中恢复实际噪声。随机角色消融实验表明，在我们实验中主要的源相关效应与扩散噪声角色相关。一种去除可重用真实图像结构的扩散探针仍显示出明显的源依赖性。

    arXiv:2608.02575v2 Announce Type: replace  Abstract: Digital learning systems consume concrete pseudorandom values rather than abstract random variables. These values enter the realized loss and its gradient during training. If a pseudorandom stream contains structure that is accessible to the model, this structure can therefore become part of what the learning system learns. We show that this effect can be strong enough to change generation quality in diffusion models. For diffusion noise prediction, there are two related routes by which the loss can be reduced. The model can learn regularities of the clean data and use them to infer the added noise. It can also exploit regularities of the noise source itself to recover the realized noise from the noisy input. Random-role ablation shows that the dominant source-dependent effect in our experiments is associated with the diffusion-noise roles. A diffusion probe that removes reusable real-image structure still shows clear source-dependen
    
[^332]: CENTILE：一种面向分位数驱动资源管理的生成式遥测基础模型

    CENTILE: A Generative Telemetry Foundation Model for Quantile-Driven Resource Management

    [https://arxiv.org/abs/2608.01725](https://arxiv.org/abs/2608.01725)

    该论文提出CENTILE，一个面向网络和系统遥测的生成式基础模型，通过将异构遥测数据表示为具有不规则时间戳的事件流并进行预训练，实现了通用概率预测与决策感知的资源管理，克服了传统任务特定预测模型可扩展性和泛化性不足的问题。

    

    现代网络基础设施，从互联网服务提供商（ISP）骨干网、移动网络到高性能计算（HPC）系统，都会产生海量的异构遥测数据，为预测性资源管理提供了机遇。然而，现有方法通常依赖于针对单个实体和预测时间范围定制的任务特定预测模型，这限制了它们的可扩展性和泛化能力。此外，预测精度的提升并不一定会转化为更好的运营决策。在本文中，我们提出了CENTILE，一个面向网络和系统遥测的生成式基础模型，能够实现通用的概率预测和决策感知的资源管理。通过将异构遥测数据表示为具有实体特定、不规则时间戳的事件流，CENTILE为每个遥测数据源预训练一个生成式模型，随后产生预测性的……

    arXiv:2608.01725v2 Announce Type: replace-cross  Abstract: Modern networked infrastructures, from Internet service provider (ISP) backbones and mobile networks to high-performance computing (HPC) systems, generate massive volumes of heterogeneous telemetry, providing opportunities for predictive resource management. However, existing approaches typically rely on task-specific forecasting models tailored to individual entities and prediction horizons, limiting their scalability and generalizability. Moreover, improvements in forecasting accuracy do not necessarily translate into better operational decisions. In this paper, we present CENTILE, a generative foundation model for network and systems telemetry that enables general-purpose probabilistic forecasting and decision-aware resource management. By representing heterogeneous telemetry as event streams with entity-specific, irregular timestamps, CENTILE pretrains one generative model per telemetry source, which then produces predictiv
    
[^333]: 标签决定时间尺度：时序聚合学习的特质-状态极限

    The Label Defines the Timescale: Trait-State Limits of Temporal-Aggregate Learning

    [https://arxiv.org/abs/2608.01587](https://arxiv.org/abs/2608.01587)

    该论文提出了高斯特质-状态框架，精确推导了从短观测窗口预测长时程标签的最小预测误差，揭示出稳定特质使个体间差异始终可预测，而个体内部的时间变异至多只能以与标签时间跨度成反比的比例被解释。

    

    机器学习基准任务常常从短时间的观测窗口预测概括了长时期的标签。这种时间上的错配即使在最优预测器下也会限制预测精度。我们提出了一个高斯特质-状态框架，将稳定的个体间差异与个体内部的时间变异分离开来。对于线性高斯观测，我们推导了每种协议下精确的最小均方预测误差，从而区分了观测协议本身固有的误差与可归因于学习算法的误差。对于具有非负、可积相关性的平稳状态，即使标签时间跨度不断增长，稳定特质仍使短时观测能够预测个体之间的差异。然而，由固定内部窗口平均所能解释的个体内部标签变异比例，会渐近地按与时间跨度成反比的方式递减。该系数定义了一个会变化的有效时间跨度。

    arXiv:2608.01587v2 Announce Type: replace-cross  Abstract: Machine-learning benchmarks often predict labels summarizing long periods from short observation windows. This temporal mismatch can limit accuracy even with an optimal predictor. We develop a Gaussian trait-state framework separating stable individual differences from within-individual temporal variation. For linear Gaussian observations, we derive the exact minimum mean squared prediction error under each protocol, distinguishing errors inherent in the observation protocol from those attributable to the learning algorithm. For stationary states with nonnegative, integrable correlations, stable traits allow short observations to predict differences between individuals even as the label horizon grows. However, the fraction of within-individual label variation explained by a fixed interior window average decreases asymptotically in inverse proportion to the horizon. The coefficient defines an effective temporal span that varies 
    
[^334]: 为什么形式化监控器会失效：攻击分布熵作为基于LTL的LLM智能体安全性的覆盖率上界

    Why Formal Monitors Fail: Attack Distribution Entropy as a Coverage Bound for LTL-Based LLM Agent Safety

    [https://arxiv.org/abs/2608.01388](https://arxiv.org/abs/2608.01388)

    论文证明了固定不变量FSA监控器对LLM智能体攻击的召回率上界由攻击分布的熵决定——低熵集中攻击可被有效覆盖，高熵分散攻击则任何可行规模的固定监控器均无法奏效——从而解释了同一监控器在不同模型架构上覆盖率差异巨大的现象，并在八个前沿LLM上验证了该理论。

    

    基于线性时序逻辑（LTL）和有限状态自动机（FSA）的运行时安全监控器正被越来越多地部署，用于拦截LLM智能体中不安全的工具调用序列。然而，同一个监控器在某些模型架构上能实现68-75%的攻击覆盖率，而在其他架构上却接近于零，且这一现象无法用模型能力评分、训练数据或提示词设计来解释。我们提供了缺失的理论。我们证明，任何基于固定不变量的FSA监控器的召回率都以攻击分布的集中度为上界：即被k个最频繁的触发-完成模式所覆盖的攻击比例。当攻击集中分布（低香农熵）时，一个较小的固定不变量集即可实现高召回率；而当攻击分散在许多结构上不同的模式中（高熵）时，无论不变量是如何推导得到的，任何规模可处理的固定不变量集都无法实现高覆盖率。我们在八个前沿LLM架构上验证了这一熵-覆盖率边界。

    arXiv:2608.01388v2 Announce Type: replace-cross  Abstract: Runtime safety monitors based on Linear Temporal Logic (LTL) and finite automata (FSA) are increasingly deployed to intercept unsafe tool-call sequences in LLM agents. Yet the same monitor achieves 68-75% attack coverage on some model architectures and near-zero on others, with no explanation from capability scores, training data, or prompt design. We provide the missing theory. We prove that the recall of any fixed-invariant FSA monitor is bounded above by the concentration of the attack distribution: the fraction of attacks covered by the k most frequent trigger-completion patterns. When attacks concentrate (low Shannon entropy), a small fixed invariant set achieves high recall; when they disperse across many structurally distinct patterns (high entropy), no fixed invariant set of tractable size can, regardless of how the invariants were derived. We validate this entropy-coverage bound across eight frontier LLM architectures.
    
[^335]: SAFE-Merge：保持通用知识的无数据持续模型合并

    SAFE-Merge: Data-Free Continual Model Merging with General Knowledge Preservation

    [https://arxiv.org/abs/2608.01184](https://arxiv.org/abs/2608.01184)

    SAFE-Merge是一个无数据持续模型合并框架，通过风险感知稀疏掩蔽安全地筛选参数更新以保护预训练通用知识，并利用掩蔽低秩恢复来补偿因掩蔽而丢失的任务信息。

    

    无数据持续模型合并需要在无法访问任务数据的情况下，融合一系列专门化模型，同时保留预训练的通用知识和之前已获取的任务能力。现有方法主要通过抑制下游任务之间的干扰来合并任务更新。虽然这种方法保护了之前获取的任务，却忽视了预训练知识本身的安全性，而预训练知识的侵蚀会降低模型对留出分布的泛化能力，并削弱未来任务获取的基础。我们提出了SAFE-Merge，一个简单的无数据持续合并框架，它首先判断哪些参数更新可以安全保留，然后恢复因掩蔽而丢失的任务信息。具体而言，为确保安全性，风险感知稀疏掩蔽选择那些携带任务特定信息同时对通用知识风险较低的参数更新；掩蔽低秩恢复则随后补偿丢失的任务信息……

    arXiv:2608.01184v2 Announce Type: replace  Abstract: Data-free continual model merging must incorporate a stream of specialized models while retaining both pretrained general knowledge and previously acquired tasks, without access to task data. Existing methods mainly merge task updates by suppressing interference among downstream tasks. While this protects previously acquired tasks, it overlooks the safety of the pretrained knowledge itself, whose erosion degrades generalization to held-out distributions and weakens the foundation for future task acquisition. We propose SAFE-Merge, a simple data-free continual-merging framework that first decides which parameter updates are safe to retain, and then recovers the task information lost through masking. Specifically, to ensure safety, risk-aware sparse masking selects parameter updates that carry task-specific information while posing low risk to general knowledge. Masked low-rank recovery then compensates for the lost task information us
    
[^336]: 增码是机器，删码是人类：测量与缓解大语言模型代码编辑中的删除回避行为

    To Add Is Machine, To Delete Is Human: Measuring and Mitigating Deletion Avoidance in LLM Code Editing

    [https://arxiv.org/abs/2607.28887](https://arxiv.org/abs/2607.28887)

    该论文揭示了大语言模型在代码编辑中普遍存在“删除回避”现象——即使能定位到应删除的代码，模型也常以守卫或回退等“Guard-and-Go”方式保留本应删除的代码，使补丁虽能通过测试却损害代码可维护性，并提出了相应的测量与缓解方法。

    

    大型语言模型越来越多地承担编写和修复生产代码的工作，然而越来越多的证据表明，它们通过测试的补丁可能会使代码库更难维护。我们研究了一个可能的成因：删除回避，即模型在执行预期编辑时系统性地倾向于保留本应删除的代码。在官方 SWE-bench Verified 排行榜上的五个领先模型中，即使在五个模型全部能解决的任务上，相对于开发者补丁的删除召回率最高也仅为 71.7%；模型在超过 92% 的参考删除（即开发者删除的行）中能定位到正确的文件，但在不到 52% 的情况下会精确删除对应的行。我们在估计约 29.0% 的通过补丁中识别出一种反复出现的模式——"Guard-and-Go"（先守卫后放行）：模型通过守卫或回退逻辑保留了开发者已删除的代码。补丁可以在不删除这些代码的情况下通过原始测试：当我们为 34 个 Verified 任务加装了在目标代码仍然存在时就会失败的测试后，解决率……

    arXiv:2607.28887v2 Announce Type: replace-cross  Abstract: Large language models increasingly write and repair production code, yet evidence is mounting that their test-passing patches may leave codebases harder to maintain. We examine one possible contributor: deletion avoidance, the systematic tendency to retain code that an intended edit requires removing. Across the five leading models on the official SWE-bench Verified leaderboard, deletion recall against the developer patch reaches at most 71.7% even on tasks all five solve, and models reach the right file for over 92% of reference deletions (lines removed by the developer) but cut the exact line in under 52% of cases. We identify a recurring pattern, Guard-and-Go, in an estimated 29.0% of passing patches: models retain developer-removed code behind guards or fallbacks. Patches can pass the original tests without removing this code: when we retrofit 34 Verified tasks with tests that fail if the targeted code remains, resolution a
    
[^337]: Proxy OPD：面向大语言模型的基于可迁移相对代理更新的在线策略蒸馏

    Proxy OPD: On-Policy Distillation with Transferable Relative Proxy Update for Large Language Models

    [https://arxiv.org/abs/2607.11505](https://arxiv.org/abs/2607.11505)

    提出Proxy OPD方法，以目标模型冻结的基础策略为参照来迁移奖励诱导的相对策略更新，避免不同基础策略间的差异干扰更新方向，从而实现专家模型的奖励改进在多个目标大模型间的高效低成本复用。

    

    基于奖励的强化学习（RL）能够提升大语言模型的表现，但在多个目标上重复应用时会产生高昂成本。在线策略蒸馏（OPD）通过在目标模型生成的轨迹上匹配专家模型的分布来复用专家模型，然而基础策略的差异可能使奖励诱导的更新与预先存在的策略差异相混淆，从而扭曲迁移的更新方向。我们提出 Proxy OPD（P-OPD），这是一种后训练方法，以目标模型冻结的基础策略作为参照来迁移奖励诱导的相对策略更新。一个代理模型在奖励引导下进行探索，产生其初始策略与优化策略之间的 token 级对数概率变化。这些信号用于指导在目标模型生成轨迹上的学习，并通过校准机制控制信号的吸收，从而实现奖励诱导改进在多个目标间的复用。在 Qwen3 系列模型上的实验覆盖了数学推理、代码生成等任务。

    arXiv:2607.11505v3 Announce Type: replace-cross  Abstract: Reward-based reinforcement learning (RL) improves large language models but incurs substantial costs when repeated across targets. On-policy distillation (OPD) reuses experts by matching their distributions on target-generated trajectories, yet differing base policies can confound reward-induced updates with pre-existing policy differences, potentially distorting transferred update directions. We propose Proxy OPD (P-OPD), a post-training method that transfers reward-induced relative policy updates using the target's frozen base policy as a reference. A proxy undergoes reward-guided exploration, yielding token-level log-probability changes between its initial and optimized policies. These signals guide learning on target-generated trajectories, with calibration controlling signal absorption, enabling reuse of reward-induced improvements across targets. Experiments on Qwen3-family targets in mathematical reasoning, code generati
    
[^338]: 潜在处理效应的谱结构

    The Spectral Structure of Latent Treatment Effects

    [https://arxiv.org/abs/2607.10926](https://arxiv.org/abs/2607.10926)

    本文证明SPO矩序列可由单个可观测算子生成，两个处理组矩阵商之差相似于潜在处理效应的对角矩阵，从而通过谱分解直接读出异质性处理效应（特征值）与目标-代理特征（左特征向量），实现了未观测混杂下的处理效应识别。

    

    在存在未观测混杂因素的情况下识别异质性处理效应是观察性因果推断中的核心问题。在具有离散潜在混杂因素的代理模型中，合成潜在结果（SPO）方法 [Mazaheri-Squires-Uhler '25] 通过递归构造一个标量矩序列来恢复处理效应的混合。在本工作中，我们证明整个序列由单个可观测算子生成。在相同的总体分解条件下，我们将代理矩投影到一个共享的信号子空间，并为每个处理组构造矩阵商。两个矩阵商之差相似于潜在处理效应的对角矩阵：其特征值即为处理效应，并且当这些效应互不相同时，其左特征向量在经过提升和归一化后可以恢复目标-代理特征。混合比例则可由代理均值得到。每个标量SPO矩都是一个双线性……（原文在此处截断）

    arXiv:2607.10926v2 Announce Type: replace  Abstract: Identifying heterogeneous treatment effects under unobserved confounding is a central problem in observational causal inference. In proxy models with a discrete latent confounder, the method of Synthetic Potential Outcomes (SPO) [Mazaheri-Squires-Uhler '25] recovers the mixture of treatment effects by recursively constructing a sequence of scalar moments. In this work we show that the entire sequence is generated by a single observable operator. Under the same population factorizations, we project the proxy moments onto a shared signal subspace and form a matrix quotient for each treatment arm. The difference of the two quotients is similar to the diagonal matrix of latent treatment effects. Its eigenvalues are the effects and, when these are distinct, its left eigenvectors recover the target-proxy features after lifting and normalization. The mixture proportions then follow from the proxy mean. Every scalar SPO moment is a bilinear 
    
[^339]: 通过孪生感知联邦强化学习保护自动驾驶车辆系统安全

    Securing Autonomous Vehicle Systems via Twin-Aware Federated Reinforcement Learning

    [https://arxiv.org/abs/2607.08137](https://arxiv.org/abs/2607.08137)

    该论文提出了一种名为SecAggpp的防御框架，通过结合数字孪生技术、安全聚合、投毒防范和历史强化机制，保护安全攸关的自动驾驶联邦强化学习系统免受投毒攻击。

    

    联邦强化学习（FRL）对于在多个智能体之间实现协作学习至关重要，无需共享原始数据，从而在动态车辆环境中增强决策过程的隐私性和可扩展性。然而，投毒攻击对基于FRL的系统的安全性和可靠性构成重大威胁，特别是在安全攸关的自动驾驶领域，这一脆弱性在很大程度上尚未被探索。这些攻击可以通过巧妙地注入恶意系统参数来破坏全局控制模型，从而导致潜在危险。为了应对这些挑战，我们提出了SecAggpp（具有投毒防范和历史强化的安全聚合），这是一个旨在增强为安全攸关驾驶场景设计的FRL系统鲁棒性的防御框架。SecAggpp战略性地集成了数字孪生用于演练-

    arXiv:2607.08137v2 Announce Type: replace-cross  Abstract: Federated reinforcement learning (FRL) is crucial for enabling collaborative learning across multiple agents without sharing raw data, thereby enhancing privacy and scalability in the decision-making process within dynamic vehicular environments. However, poisoning attacks pose a significant threat to the security and reliability of FRL-based systems, particularly in safety-critical autonomous driving, where this vulnerability remains largely unexplored. These attacks can compromise the global control model by subtly injecting malicious system parameters, leading to potential hazards. To counter these challenges, we present \alg (\underline{Sec}ure \underline{A}ggregation with \underline{p}oisoning-\underline{p}revention and historical reinforcement) as a defensive framework aimed at enhancing the robustness of FRL systems designed for safety-critical driving scenarios. \alg strategically integrates digital twins for rehearsal-
    
[^340]: 随机解码下路由预言机究竟衡量了什么？耦合、评分器选择与单次提交上限

    What Does a Routing Oracle Measure Under Stochastic Decoding? Coupling, Scorer Choice, and Single-Commit Ceilings

    [https://arxiv.org/abs/2607.03436](https://arxiv.org/abs/2607.03436)

    本文揭示了LLM路由基准中的事后预言机在随机解码下混淆了“选对模型”与“多次尝试”两种收益，指出单次提交的上限是该查询最强模型的成功率，并量化了多次尝试带来的平均约0.4至5.1个百分点的额外收益。

    

    大型语言模型（LLM）路由的基准测试通常将路由器（将每个查询发送给某一个模型）与事后预言机进行比较，后者只要模型池中任何一个模型正确回答了查询，就将该查询计为已解决。当模型随机采样其答案时，这种比较混淆了两件事：选择正确的模型（这正是路由器试图做的），以及对同一查询进行多次尝试（而单模型路由器永远无法获得这种机会）。本文将这两者分离开来。单模型路由器在一个查询上所能期望的最佳结果是该查询对应最强模型的成功率。多次尝试带来的额外收益还取决于模型共同失败的频率；仅凭各模型的个体成功率并不一定能决定这一点，且该额外收益可能为零。基于11个开源模型在GSM8K、MATH-500和GPQA-Diamond上的存档答案，并在假设模型独立作答的条件下，这一额外收益平均分别约为0.4、3.5和5.1个百分点……

    arXiv:2607.03436v4 Announce Type: replace  Abstract: Benchmarks for large language model (LLM) routing often compare a router, which sends each query to one model, with a hindsight oracle that counts a query as solved if any model in the pool answered it correctly. When models sample their answers at random, this comparison mixes two things: choosing the right model, which is what a router tries to do, and taking several attempts at the same query, which a one-model router never gets. This paper separates the two. The best a one-model router can expect on a query is the success rate of the strongest model for that query. The extra credit from several attempts also depends on how often the models fail together; their individual success rates alone need not determine it, and it can be zero. On archived answers from 11 open models on GSM8K, MATH-500, and GPQA-Diamond, and assuming the models answer independently, this extra credit averages about 0.4, 3.5, and 5.1 percentage points, respec
    
[^341]: 用于混合可解释性的多阶段延迟树：若首次未能成功，那就再“树”一次

    Multistage Defer Trees for Hybrid Interpretability: If at First You Can't Succeed, Tree Again

    [https://arxiv.org/abs/2606.30995](https://arxiv.org/abs/2606.30995)

    提出多阶段延迟树，通过一列稀疏决策树对大多数样本进行可解释预测，仅将少数困难样本延迟给后续树或黑盒模型，从而在匹配复杂树集成准确率的同时实现混合可解释性。

    

    近期研究表明，经过良好优化的单个决策树在某些场景下（主要是在噪声较大的领域）可以匹敌复杂的黑盒模型。然而，对于其余场景，复杂的树集成组合通常以牺牲可解释性为代价来获得更高的准确率，使从业者在准确率与可解释性之间的权衡上面临艰难的建模决策。理想情况下，我们希望用一棵或少量树尽可能多地对数据进行分类，在保持最先进准确率的同时，为大多数样本实现可解释性。我们提出了多阶段延迟树：由稀疏决策树组成的序列，其中每棵树对大多数样本进行预测，同时将一小部分样本延迟交给序列中的下一棵树，或最终交给黑盒模型。我们证明可以训练这一模型类别，使其匹配复杂树集成的性能，同时将大多数样本仅通过……（摘要原文不完整）

    arXiv:2606.30995v2 Announce Type: replace  Abstract: Recent work has shown that well-optimized individual decision trees can match complex black box models in some settings, primarily in noisy domains. For the remaining settings, however, complex ensembled compositions of trees often achieve higher accuracy at the cost of interpretability, leaving practitioners with difficult modeling decisions along an accuracy-interpretability tradeoff. Ideally, we would like to classify as much of the data as possible with one or a small number of trees, achieving interpretability for most samples while maintaining state-of-the-art accuracy. We introduce Multistage Defer Trees: a sequence of sparse decision trees that each make predictions for most samples, while deferring a small proportion to the next tree in the sequence or, ultimately, to a black box. We demonstrate that we can train this model class to match the performance of complex tree-based ensembles while routing most samples through only
    
[^342]: RadarTwin：面向移动室内感知的场景特定毫米波雷达仿真与学习

    RadarTwin: Scene-Specific mmWave Radar Simulation and Learning for Mobile Indoor Perception

    [https://arxiv.org/abs/2606.28396](https://arxiv.org/abs/2606.28396)

    RadarTwin提出了一种可扩展的毫米波雷达仿真框架，可将现成的3D场景扫描和物体模型转化为真实的雷达特征，利用几何不完美的3D模型也能捕获跨视角判别性散射模式的洞察，无需预先录制目标物体的雷达数据即可实现室内物体识别。

    

    毫米波雷达在光线不足、眩光等具有挑战性的视觉条件下，为室内物体识别提供了一种有前景的相机替代方案，然而带标签的雷达数据仍然稀缺。现有的雷达合成框架主要针对人类活动、驾驶场景或孤立物体。由于复杂的信号反射依赖于物体几何形状、材料成分、周围结构和感知视角，识别真实室内环境中的静态物体仍然具有挑战性。在本文中，我们提出了RadarTwin，这是一个可扩展的雷达合成框架，能够将现成的3D场景扫描和物体模型转换为用于室内物体识别的真实雷达特征。我们的关键洞察是，即使是几何上不完美的3D模型也能捕获跨视角的判别性散射模式，从而在无需目标物体的先前雷达记录或训练数据的情况下实现识别。

    arXiv:2606.28396v2 Announce Type: replace-cross  Abstract: Millimeter-wave (mmWave) radar offers a promising alternative to cameras for indoor object recognition under challenging visual conditions, such as poor lighting and glare, yet labeled radar data remains scarce. Existing radar synthesis frameworks primarily target human activities, driving scenes, or isolated objects. Recognizing static objects in real indoor environments remains challenging due to complex signal reflections that depend on object geometry, material composition, surrounding structures, and sensing viewpoints. In this paper, we present RadarTwin, a scalable radar synthesis framework that transforms readily available 3D scene scans and object models into realistic radar signatures for indoor object recognition. Our key insight is that even geometrically imperfect 3D models can capture discriminative scattering patterns across viewpoints, enabling recognition without prior radar recordings of target objects or trai
    
[^343]: 模拟量子异步事件图神经网络

    Analog Quantum Asynchronous Event-Based Graph Neural Network

    [https://arxiv.org/abs/2606.11000](https://arxiv.org/abs/2606.11000)

    提出QA-AEGNN框架，首次在中性原子量子计算机上实现异步事件图神经网络，通过将流式事件数据映射为囚禁原子阵列，并编程里德堡哈密顿量来模拟消息传递计算。

    

    异步、基于事件的图神经网络（AEGNN）近来已成为处理事件相机产生的稀疏且高时间分辨率数据的高效范式。本文提出量子模拟AEGNN（QA-AEGNN），这是一种在中性原子量子计算机上实现AEGNN的新型框架。中性原子量子处理器提供基于可控里德堡原子相互作用的可编程模拟量子计算平台。我们将流式事件数据映射到囚禁中性原子阵列上，其中每个原子代表一个图节点（即一个事件）。量子处理器的原生里德堡哈密顿量被编程以镜像AEGNN的消息传递计算，原子量子比特状态充当节点特征嵌入，原子间相互作用反映事件的时空邻域关系。量子演化的时长与运行其上的经典分类器进行联合优化。

    arXiv:2606.11000v2 Announce Type: replace-cross  Abstract: Asynchronous, event-based graph neural networks (AEGNNs) have recently emerged as an efficient paradigm for processing the sparse and high-temporal-resolution data from event cameras. In this paper, we propose quantum analog AEGNN (QA-AEGNN), a novel framework to implement an AEGNN on a neutral-atom quantum computer. Neutral-atom quantum processors offer a programmable analog quantum computing platform based on controllable Rydberg-atom interactions. We map the streaming event data to an array of trapped neutral atoms, where each atom represents a graph node (event). The native Rydberg Hamiltonian of the quantum processor is programmed to mirror the message-passing computations of the AEGNN, with atomic qubit states serving as node feature embeddings and inter-atom interactions reflecting the spatio-temporal neighborhood of events. The duration of the quantum evolution is optimized jointly with a classical classifier operating 
    
[^344]: 高斯场的逐点复杂度：上包络、算法下界与分离

    Pointwise Complexity for Gaussian Fields: Upper Envelopes, Algorithmic Lower Bounds, and Separation

    [https://arxiv.org/abs/2606.07931](https://arxiv.org/abs/2606.07931)

    本文证明了方差感知的逐点优测度定理，为整个高斯场给出同时的高概率上包络，并结合交互式Fano/数据处理原理导出贝叶斯算法下界，实现了上、下复杂度界的分离。

    

    我们为中心化高斯过程证明了一个方差感知的逐点优测度定理。经典的通用链方法刻画的是标量量 $\mathbb E\sup_{x\in T}X_x$；而本文的定理为整个场给出了同时成立的高概率包络。对于环境先验 $\mu$，在 $x$ 处的包络由逐点 Fernique-Talagrand 泛函 \[\Phi_\mu(x):=\int_0^{4\sigma(x)}\sqrt{\log\frac{1}{\mu(B_d(x,\varepsilon))}}\,d\varepsilon\] 以及相应的高斯尾项所控制。该定理提供了对经典通用链的可复用的场级精化，同时也是深度神经网络逐点经验过程界在高斯过程情形下的对应物。我们还记录了来自交互式 Fano/数据处理原理的贝叶斯算法下包络：对于已知先验 $\pi$、观测信道以及具体估计量 $\widehat t(Y)$，该下界通过……表示（原文摘要在此处截断）。

    arXiv:2606.07931v3 Announce Type: replace-cross  Abstract: We prove a variance-aware pointwise majorizing-measure theorem for centered Gaussian processes. Classical generic chaining characterizes the scalar quantity $\mathbb E\sup_{x\in T}X_x$; the theorem here gives a simultaneous high-probability envelope for the entire field. For an ambient prior $\mu$, the envelope at $x$ is governed by a pointwise Fernique-Talagrand functional \[\Phi_\mu(x):=\int_0^{4\sigma(x)}\sqrt{\log\frac{1}{\mu(B_d(x,\varepsilon))}}\,d\varepsilon,\] together with the corresponding Gaussian tail term. The theorem provides a reusable field-level refinement of classical generic chaining and a Gaussian-process counterpart of pointwise empirical-process bounds for deep neural networks.   We also record a Bayesian algorithmic lower envelope from the interactive Fano/data-processing principle. For a known prior $\pi$, an observation channel, and a concrete estimator $\widehat t(Y)$, the lower bound is expressed thro
    
[^345]: TrioPose：用于姿态引导文本到图像生成的原生三流扩散Transformer

    TrioPose: Native Triple-Stream Diffusion Transformers for Pose-Guided Text-to-Image Generation

    [https://arxiv.org/abs/2606.07053](https://arxiv.org/abs/2606.07053)

    本文提出TrioPose框架，通过三流姿态感知DiT将姿态作为独立模态处理，并利用可学习关系偏置掩码解决多人场景遮挡问题，显著提升了姿态引导文生图的质量与几何一致性。

    

    姿态引导的文本到图像生成在复杂多人场景中常常出现肢体变形和特征串扰问题。现有基于UNet的适配器难以处理长程空间依赖关系，而新兴的多模态扩散Transformer（MM-DiT）具备更优越的全局建模能力。然而，MM-DiT中朴素的信号拼接方式会严重破坏预训练的潜空间分布。为解决这一问题，我们提出了TrioPose，一个基于SD3.5M架构构建的原生姿态驱动框架。具体而言，我们引入了三流姿态感知DiT（TSPA-DiT），将姿态视为一个独立的模态。该模块采用逐层激活和零初始化双残差注入机制，在保持预训练潜空间稳定性的同时，平滑地施加几何约束。为解决严重的多实例遮挡问题，我们设计了一种可学习关系偏置掩码，将拓扑连通性分类为细粒度的物理结构。

    arXiv:2606.07053v2 Announce Type: replace-cross  Abstract: Pose-guided text-to-image generation often suffers from limb distortions and feature crosstalk in complex multi-person scenarios. While existing UNet-based adapters struggle with long-range spatial dependencies, emerging Multimodal Diffusion Transformers (MM-DiTs) offer superior global modeling. However, naive signal concatenation in MM-DiTs severely disrupts pre-trained latent distributions. To address this, we propose TrioPose, a native pose-driven framework built upon the SD3.5M architecture. Specifically, we introduce a Triple-Stream Pose-Aware DiT (TSPA-DiT) that treats pose as an independent modality. It employs layer-wise activation and zero-initialized dual-residual injection to smoothly enforce geometric constraints while preserving pre-trained latent stability. To resolve severe multi-instance occlusions, we design a Learnable Relational Bias Mask that categorizes topological connectivity into fine-grained physical st
    
[^346]: 好的插值器有多丰富？

    How abundant are good interpolators?

    [https://arxiv.org/abs/2606.06469](https://arxiv.org/abs/2606.06469)

    该论文在高维比例机制下，针对插值线性分类器集合建立了大偏差原理，表明几乎所有插值分类器在指数尺度上具有几乎相同的泛化性能，揭示了插值分类器泛化能力的集中现象。

    

    设 S 为单位范数线性分类器 θ ∈ ℝ^d 的集合，这些分类器能以预先固定的（可能为负的）边际 κ 正确分类带标签数据集 (X_i, y_i)_{i=1}^n 中的每个点，其中 X_i ∈ ℝ^d，y_i ∈ {-1, +1}。在两种自然的 (X, y) 数据生成分布下——即高斯混合模型和具有高斯特征的逻辑斯蒂模型——以及在 n/d → α 的比例机制（且 α 足够小）下，我们建立了一个大偏差原理，用于刻画从 S 中均匀随机选取的点 θ 达到某一给定泛化误差这一事件，且该结果在数据的选择上以高概率成立。与之相关的大偏差速率函数是确定性的，它描述了在 d 的指数尺度上，具有任意给定性能的插值分类器所占的比例。作为推论，我们建立了如下集中现象：所有……

    arXiv:2606.06469v2 Announce Type: replace-cross  Abstract: Let $S$ be the set of unit-norm linear classifiers $\theta \in \mathbb{R}^d$ which correctly classify every point of a labeled dataset $(X_i,y_i)_{i=1}^n$, $X_i \in \mathbb{R}^d$, $y_i \in \{-1,+1\}$, with a possibly negative margin $\kappa$ fixed in advance. Under two natural data-generating distributions of the $(X,y)$ pairs -- a Gaussian mixture model and a logistic model with Gaussian features -- and in the proportional regime $n/d \to \alpha$ with small enough $\alpha$, we establish a large deviation principle on the event that a point $\theta$ chosen uniformly at random from $S$ achieves a given generalization error, with high probability over the choice of the data. The associated large deviation rate function is deterministic and describes the proportion, at the exponential scale in $d$, of interpolating classifiers having any given performance. As a consequence, we establish the following concentration phenomenon: all 
    
[^347]: FederatedSkill：面向智能体技能演化的联邦学习

    FederatedSkill: Federated Learning for Agentic Skill Evolution

    [https://arxiv.org/abs/2606.03143](https://arxiv.org/abs/2606.03143)

    提出FederatedSkill框架，以语义技能差异（结构化补丁）作为联邦通信的基本单元，在保护隐私的同时实现个性化、协作式的智能体技能演化。

    

    现代LLM智能体日益依赖技能库来处理复杂任务，使技能演化成为自我改进的主要驱动力。然而，孤立的单用户任务流缺乏构建全面技能所需的多样性。虽然跨用户协作可以克服这一数据瓶颈，但当前的轨迹共享方法会损害用户隐私，并强加一个统一的全局技能库，无法适应客户端的异构性。我们提出了FederatedSkill，一个面向协作式智能体演化的隐私保护框架。超越原始轨迹共享，FederatedSkill利用语义技能差异——即本地技能库之上的结构化补丁——作为通信的基本单元。在服务器端，一个演化智能体聚合这些补丁，动态建模特定客户端的能力边界，从而促进严格个性化的技能演化，而非次优的全局平均水平。

    arXiv:2606.03143v2 Announce Type: replace-cross  Abstract: Modern LLM agents increasingly rely on skill libraries to handle complex tasks, making skill evolution a primary driver of self-improvement. However, isolated single-user task streams lack the diversity required to build comprehensive skills. While cross-user collaboration can overcome this data bottleneck, current trajectory-sharing approaches compromise user privacy and impose a uniform global library that fails to accommodate client heterogeneity. We introduce FederatedSkill, a privacy-preserving framework for collaborative agent evolution. Moving beyond raw trajectory sharing, FederatedSkill utilizes semantic skill diffs, structured patches over local libraries, as the fundamental unit of communication. On the server side, an evolution agent aggregates these patches to dynamically model client-specific capability boundaries, facilitating strictly personalized skill evolution rather than a suboptimal global average. Evaluate
    
[^348]: UFO：一种面向广义算子学习的免域统一算子框架

    UFO: A Domain-Unification-Free Operator Framework for Generalized Operator Learning

    [https://arxiv.org/abs/2605.12700](https://arxiv.org/abs/2605.12700)

    该论文提出跨域算子学习（CDOL）原则与免域统一算子框架UFO，使不同域表征间的关系本身成为学习对象，其最小双域实例UFO-Phase通过动态相位调制耦合谱表征与空间表征，在PDE基准上有效解析不连续性引起的高频结构。

    

    不同域中表征之间所学到的关系本身能否实现一个神经算子？我们提出了跨域算子学习（CDOL）这一原则，使这种关系本身成为学习的对象。关系算子由两个要素定义：显式的跨域操作，以及支配其作用方式的动态关系参数。各表征保留在其各自的域中，并共同决定这些参数。我们将由此产生的神经算子族称为免域统一算子。UFO-Phase 是 CDOL 的一个最小化双域实例：逐通道乘法将输入函数的谱表征与查询的空间表征耦合起来，而这些相同的表征又共同决定一个动态相位来调制乘积。在受控的 PDE 基准测试中，UFO-Phase 能够解析由不连续性引起的高频结构，并保持可识别的……

    arXiv:2605.12700v2 Announce Type: replace  Abstract: Can the learned relation among representations in distinct domains itself realize a neural operator? We introduce cross-domain operator learning (CDOL), a principle that makes this relation itself an object of learning. Two elements define the relational operator: an explicit cross-domain operation and dynamic relational parameters that govern how it acts. The representations remain in their respective domains and jointly determine these parameters. We call the resulting family of neural operators domain-unification-free operators (UFOs).   UFO-Phase is a minimal two-domain instantiation of CDOL. Channel-wise multiplication couples a spectral representation of the input function with a spatial representation of the query. These same representations jointly determine a dynamic phase that modulates the products.   On controlled PDE benchmarks, UFO-Phase resolves high-frequency structures induced by discontinuities, retains recognizable
    
[^349]: 研究后训练如何在模型各层之间划分工作

    Investigating How Post-Training Divides Work Across Model Layers

    [https://arxiv.org/abs/2605.07284](https://arxiv.org/abs/2605.07284)

    本文提出一种四格交叉诊断方法，量化后训练引入的后期层变化在多大程度上依赖于与基础模型早期层共同学到的上游计算，发现大的后期层效应不必然意味着强上游依赖——数学与代码等继续训练的交互近乎为零，而指令微调后代模型表现出更强的上游依赖。

    

    后训练中学到的后期层变化可能直接作用于基础模型较早的状态，也可能依赖于与之共同学到的较早计算。我们通过一个四格诊断方法区分这两种情况，该方法将基础或后代模型的上游状态与基础或后代模型的后期层堆叠进行交叉组合。较大的后期层效应并不必然意味着强上游依赖。在数学提示上，OpenMath2 的后期层堆叠在基础模型上游状态下将目标边距改变 +3.43 logits，在其自身上游状态下改变 +3.28 logits，产生近乎为零的交互作用。同一 Llama-3.1-8B 基础模型的若干指令跟随后代模型表现出更强的依赖性，而受控的代码和生物医学继续训练实验在共同支持域上接近于零；七个公开发布的后代模型数值介于 -0.54 到 +2.20 logits 之间。由于这些检查点在许多方面存在差异，我们随后分离出单一训练属性。两个 LoRA 微调学习相同的目标响应，无论请求是通过熟悉的自然语言表达还是……（摘要原文在此处截断）

    arXiv:2605.07284v3 Announce Type: replace  Abstract: A late-layer change learned during post-training may work on the base model's earlier state, or it may depend on earlier computation learned with it. We distinguish these cases with a four-cell diagnostic that crosses base or descendant upstream states with base or descendant late stacks. A large late-stack effect need not imply strong upstream dependence. On math prompts, OpenMath2's late stack changes the target margin by +3.43 logits after base upstream state and +3.28 after its own, giving a near-zero interaction. Several instruction-following descendants of the same Llama-3.1-8B base show greater dependence, while controlled code and biomedical continuation-training runs sit near zero on the common support; seven released descendants span -0.54 to +2.20 logits. Because those checkpoints differ in many ways, we then isolate one training property. Two LoRA fine-tunes learn identical target responses requested either by familiar na
    
[^350]: 网络上的动态治疗分配

    Dynamic Treatment on Networks

    [https://arxiv.org/abs/2605.06564](https://arxiv.org/abs/2605.06564)

    提出Q-Ising三阶段方法，将贝叶斯动态伊辛模型与离线强化学习相结合，在网络干扰下实现同时考虑干预对象与干预时机、并可量化不确定性和溢出效应的动态治疗分配策略。

    

    在网络中，有效的动态治疗分配需要同时决定治疗谁以及何时治疗，以便通过溢出效应放大政策影响。对连接紧密节点的早期干预可以触发级联效应，从而改变下一个时期值得干预的节点。现有网络干扰下的治疗策略大多是静态的，而动态治疗框架通常完全忽略网络结构。我们整合了这两个视角，提出了Q-Ising，一个三阶段的流水线：(i) 通过贝叶斯动态伊辛模型从单一观测面板数据估计网络采用动态，(ii) 用连续的后验潜在状态增强治疗采用历史，(iii) 通过离线强化学习学习动态策略。贝叶斯机制能够对动态决策进行不确定性量化，产生具有可解释溢出估计的后验集成策略。

    arXiv:2605.06564v2 Announce Type: replace-cross  Abstract: In networks, effective dynamic treatment allocation requires deciding both whom to treat and also when, so as to amplify policy impact through spillovers. An early intervention at a well-connected node can trigger cascades that change which nodes are worth targeting in the next period. Existing treatment strategies under network interference are largely static while dynamic treatment frameworks typically ignore network structure altogether. We integrate these perspectives and propose Q-Ising, a three-stage pipeline that (i) estimates network adoption dynamics via a Bayesian dynamic Ising model from a single observed panel, (ii) augments treatment adoption histories with continuous posterior latent states, and (iii) learns a dynamic policy via offline reinforcement learning. The Bayesian mechanism enables uncertainty quantification over dynamic decisions, yielding posterior ensemble policies with interpretable spillover estimate
    
[^351]: 基于希尔伯特丛与胞腔层的一致几何深度学习

    Consistent Geometric Deep Learning via Hilbert Bundles and Cellular Sheaves

    [https://arxiv.org/abs/2605.06395](https://arxiv.org/abs/2605.06395)

    该论文提出了 HilbNets——一种以希尔伯特丛的联络拉普拉斯算子作为卷积算子的新型卷积学习框架，可处理流形上可能无穷维的信号，并通过采样诱导的希尔伯特胞腔层使卷积运算得以实际实现。

    

    现代深度学习架构越来越多地需要处理本质上为无穷维的复杂信号，例如时间序列、概率分布或算子，这些信号定义在不规则的域上。然而，针对这些情形一直缺乏统一的学习理论。为开始填补这一空白，我们针对定义在流形上的、可能为无穷维的信号，提出了一种新颖的卷积学习框架。具体而言，我们将与希尔伯特丛相关联的联络拉普拉斯算子用作卷积算子，并由此推导出滤波器和神经网络，称为 HilbNets。我们通过一个两阶段的采样过程使 HilbNets 以及更一般的卷积运算得以实现。首先，我们证明对流形进行采样会诱导出一个希尔伯特胞腔层——这是一种具有希尔伯特特征空间和逐边耦合规则的广义图结构，并且我们证明了其层拉普拉斯算子收敛……（摘要在此处被截断）

    arXiv:2605.06395v3 Announce Type: replace-cross  Abstract: Modern deep learning architectures increasingly contend with sophisticated signals that are natively infinite-dimensional, such as time series, probability distributions, or operators, and are defined over irregular domains. Yet, a unified learning theory for these settings has been lacking. To start addressing this gap, we introduce a novel convolutional learning framework for possibly infinite-dimensional signals supported on a manifold. Namely, we use the connection Laplacian associated with a Hilbert bundle as a convolutional operator, and we derive filters and neural networks, dubbed as \textit{HilbNets}. We make HilbNets and, more generally, the convolution operation, implementable via a two-stage sampling procedure. First, we show that sampling the manifold induces a Hilbert Cellular Sheaf, a generalized graph structure with Hilbert feature spaces and edge-wise coupling rules, and we prove that its sheaf Laplacian conver
    
[^352]: 可解释性的元博弈与元归因

    The Metagame of Interpretability and Meta-Attributions

    [https://arxiv.org/abs/2605.06295](https://arxiv.org/abs/2605.06295)

    提出“元博弈”框架，将特征的归因值视为特征间的合作博弈并计算其Shapley值，从而得到方向性元归因，使任意基于梯度或注意力的归因方法都能泛化到二阶交互效应，并证明了元归因之和恰好等于其所解释的一阶归因。

    

    如何将任意的归因方法从第一性原理出发进行泛化，以捕获特征间的交互效应？我们用“元博弈”这一概念框架来回答这个问题，该框架用于量化模型解释中的二阶交互效应。我们将特征 i 的归因值 φ_i 视为其他特征之间的合作博弈，并计算其 Shapley 值，该值衡量特征 j 对特征 i 归因的影响程度，从而得到方向性元归因 φ_{j→i}。通过分解归因本身而非直接分解模型，元归因能够将任何基于梯度或注意力的方法扩展到交互效应，将基于移除的扰动方法与模型内部机制统一起来。在理论方面，我们证明了元归因之和等于其所解释的一阶归因，这是一种层级分解，而 Shapley 交互和积分 Hessian 方法实际上是隐式地执行了这种分解。在实证方面，我们展示了元（注：原文摘要在此处截断）

    arXiv:2605.06295v2 Announce Type: replace  Abstract: How can an arbitrary attribution method be generalized from first principles to capture interactions? We answer this with the metagame, a conceptual framework for quantifying second-order interaction effects of model explanations. We cast the attribution value $\phi_i$ of feature $i$ as a cooperative game among the other features and compute its Shapley value, which measures how much feature $j$ influences the attribution of $i$, yielding the directional meta-attribution $\varphi_{j \to i}$. By decomposing attribution itself rather than the model directly, meta-attributions extend any gradient- or attention-based method to interactions, uniting removal-based perturbations with model internals. Theoretically, we prove that meta-attributions sum to the first-order attribution they explain, a hierarchical decomposition that Shapley interactions and integrated Hessians turn out to perform implicitly. Empirically, we demonstrate that meta
    
[^353]: CoMaR：基于保物理对比间隔的特定辐射源识别对标签噪声与定向投毒的防御方法

    CoMaR: Defending Specific Emitter Identification Against Label Noise and Targeted Poisoning via Physics-Preserving Contrastive Margin

    [https://arxiv.org/abs/2605.04721](https://arxiv.org/abs/2605.04721)

    该论文提出CoMaR框架，利用保物理的对比间隔机制，在缺乏干净验证数据且未知标签损坏率的情况下，使特定辐射源识别能够同时抵御非定向标签噪声和定向标签翻转投毒攻击。

    

    特定辐射源识别（SEI）通过从原始基带波形中提取硬件固有的射频指纹来提供物理层认证。大多数现有方法隐含地假设训练集和验证集的标注是准确的。然而，在实际的非合作监测和开放注册场景中，训练与验证标签容易同时受到非定向损坏和定向标签翻转投毒的影响，而防御者既缺乏干净的验证数据，也不知晓标签损坏率的先验信息。在这些约束条件下，现有的鲁棒学习方法与SEI防御手段仍然脆弱：有监督的样本选择会放大确认偏差并牺牲受害类别的可用性；面向视觉领域的对比学习流程无法直接迁移到复数基带波形；而未经校正的邻域投票机制在定向类先验偏移下会崩溃。为了克服这些局限，我们提出了CoMaR，一种……（摘要原文在此处截断）

    arXiv:2605.04721v2 Announce Type: cross  Abstract: Specific Emitter Identification (SEI) provides physical-layer authentication by extracting hardware-intrinsic radio frequency fingerprints from raw baseband waveforms. Most existing approaches implicitly assume accurately annotated training and validation sets. In practical non-cooperative monitoring and open enrollment scenarios, however, training and validation labels are vulnerable to both untargeted corruption and targeted label-flipping poisoning, while the defender lacks clean validation data and prior knowledge of the corruption rate. Existing robust learning and SEI defenses remain vulnerable under these constraints: supervised sample selection amplifies confirmation bias and sacrifices victim availability, vision-oriented contrastive pipelines do not directly transfer to complex baseband waveforms, and uncorrected neighborhood voting collapses under targeted class-prior skew. To overcome these limitations, we propose CoMaR, a 
    
[^354]: 主动假设检验中假设消除的有限样本分析

    Finite-Sample Analysis of Elimination in Active Hypothesis Testing

    [https://arxiv.org/abs/2605.01039](https://arxiv.org/abs/2605.01039)

    本文提出一种消除增强的Track-and-Stop算法，通过逐步剪除劣势假设并重新分配感知资源，推导出期望停止时间的非渐近上界，证明假设消除在非主导项量级上带来有限样本增益，并用激进参数调节消除速度与置信度保证之间的权衡。

    

    固定置信度、有限样本的主动假设检验问题出现在许多安全关键应用中。本文置于序贯假设检验的背景下，研究假设消除对停止时间的影响。我们引入了一种消除增强的Track-and-Stop（追踪与停止）算法，其中针对当前最优假设的活跃对手集合被逐步剪除，感知努力被重新分配给存留的备选假设。我们的分析推导出了期望停止时间的非渐近上界。消除带来的有限样本增益体现在非主导项的量级上，这源于在缩减后的假设集上获得了更紧的追踪与集中常数。此外，我们引入了一个激进参数来调节更快消除与较弱置信度保证之间的权衡。在合成高斯实例上的实验研究证实了理论预测。

    arXiv:2605.01039v2 Announce Type: replace  Abstract: A fixed-confidence, finite-sample problem of active hypothesis testing arises in many safety-critical applications. Situated in the context of sequential hypothesis testing, this paper studies the effect of hypothesis elimination on the stopping time. We introduce an elimination-augmented Track-and-Stop algorithm, in which champion-specific active-opponent sets are progressively pruned, and sensing effort is reallocated toward the surviving alternatives. Our analysis derives a non-asymptotic upper bound on the expected stopping time. The gain in finite-sample from elimination appears on the scale of the non-leading term, resulting from tighter tracking and concentration constants on the reduced hypothesis set. Furthermore, we introduce an aggressiveness parameter to modulate the trade-off between faster elimination and weaker confidence guarantee. An experimental study on synthetic Gaussian instances confirms the theoretical predicti
    
[^355]: 通过选择性预测对大语言模型置信度信号有效性筛查的同步效标验证

    Concurrent Criterion Validation of a Validity Screen for LLM Confidence Signals via Selective Prediction

    [https://arxiv.org/abs/2604.17716](https://arxiv.org/abs/2604.17716)

    本研究验证了一种将大语言模型置信度信号分为有效、不确定、无效三级的筛查方法，证明该分级能显著预测选择性预测性能（有效与无效模型间AUROC差异Cohen's d = 2.81，并解释47%的方差），表明该筛查对选择性预测具有重要实用价值。

    

    有效性筛查（Cacioli, 2026d, 2026e）将大语言模型（LLM）的置信度信号分类为有效、不确定或无效。我们检验这些分类是否能预测选择性预测的性能。来自七个系列的二十个前沿大语言模型在六条认知轨道上的524个项目上进行了评估。有效模型的平均Type 2 AUROC = .624（SD = .048）。无效模型的平均AUROC = .357（SD = .231）。Cohen's d = 2.81，p = .002。三个层级呈单调排序：无效（.357）< 不确定（.554）< 有效（.624）。折半交叉验证得到中位数d = 1.77，在1,000次拆分中P(d > 0) = 1.0。三层级分类解释了AUROC方差的47%。DeepSeek-R1的准确率从全覆盖时的85.3%降至10%覆盖率时的11.3%。该筛查能够预测效标。对于选择性预测而言，该筛查至关重要。

    arXiv:2604.17716v2 Announce Type: replace-cross  Abstract: The validity screen (Cacioli, 2026d, 2026e) classifies LLM confidence signals as Valid, Indeterminate, or Invalid. We test whether these classifications predict selective prediction performance. Twenty frontier LLMs from seven families were evaluated on 524 items across six cognitive tracks. Valid models show mean Type 2 AUROC = .624 (SD = .048). Invalid models show mean AUROC = .357 (SD = .231). Cohen's d = 2.81, p = .002. The tiers order monotonically: Invalid (.357) < Indeterminate (.554) < Valid (.624). Split-half cross-validation yields median d = 1.77, P(d > 0) = 1.0 across 1,000 splits. The three-tier classification accounts for 47% of the variance in AUROC. DeepSeek-R1 drops from 85.3% accuracy at full coverage to 11.3% at 10% coverage. The screen predicts the criterion. For selective prediction, the screen matters.
    
[^356]: 用于偏微分方程参数空间外推的后期融合神经算子

    Late Fusion Neural Operators for Extrapolation Across Parameter Space in Partial Differential Equations

    [https://arxiv.org/abs/2604.16721](https://arxiv.org/abs/2604.16721)

    本文提出后期融合神经算子架构，通过将状态动力学学习与参数效应解耦，并结合神经算子与稀疏回归的结构化方式，显著提升了偏微分方程预测模型在训练分布外未见参数区间的外推性能，且该模块化框架可便捷扩展至FNO、CNO和DeepONet等多种神经算子。

    

    摘要：开发能够准确预测由偏微分方程（PDE）支配的系统在未见参数范围内行为的神经算子，对于科学和工程应用中的稳健泛化至关重要。参数被纳入神经算子的方式在其泛化能力中起着关键作用，尤其是当状态与参数的表示相互纠缠时。在这项工作中，我们提出了后期融合神经算子（Late Fusion Neural Operator），这是一种将状态动力学学习与参数效应解耦的架构，提高了训练分布内外的预测性能。我们的方法将用于学习潜在状态表示的神经算子与稀疏回归相结合，以结构化的方式纳入参数信息。我们证明了这种模块化框架可以轻松应用于扩展不同的神经算子，包括FNO、CNO和DeepONet。

    arXiv:2604.16721v2 Announce Type: replace-cross  Abstract: Developing neural operators that accurately predict the behaviour of systems governed by partial differential equations (PDEs) across unseen parameter regimes is crucial for robust generalization in scientific and engineering applications. The way parameters are incorporated into neural operators plays a key role in their ability to generalize, particularly when state and parameter representations are entangled. In this work, we introduce the Late Fusion Neural Operator, an architecture that disentangles learning state dynamics from parameter effects, improving predictive performance both within and beyond the training distribution. Our approach combines neural operators for learning latent state representations with sparse regression to incorporate parameter information in a structured manner. We demonstrate that this modular framework can be easily applied to extend different neural operators, including FNO, CNO, and DeepONet
    
[^357]: AdaExplore：面向高效内核生成的失败驱动适应与保持多样性搜索

    AdaExplore: Failure-Driven Adaptation and Diversity-Preserving Search for Efficient Kernel Generation

    [https://arxiv.org/abs/2604.16625](https://arxiv.org/abs/2604.16625)

    提出 AdaExplore 智能体框架，通过失败驱动的适应与保持多样性的搜索两个互补阶段，利用积累的执行反馈实现 Triton 内核代码生成的自我改进，无需额外微调或外部知识即可同时提升代码正确性与优化性能。

    

    近期的大语言模型（LLM）智能体在使用执行反馈进行测试时适应方面展现出潜力。然而，稳健的自我改进仍远未解决：大多数方法仍然独立地处理每个问题实例，而不积累可复用的知识。这一局限在诸如 Triton 这样的领域特定语言中尤为明显，因为这类语言在 LLM 预训练数据中代表性不足。其严格的约束和非线性的优化空间进一步使朴素的生成与局部精炼变得不可靠。我们提出 AdaExplore，这是一个智能体框架，通过两个互补的阶段——失败驱动的适应和保持多样性的搜索——利用积累的执行反馈实现面向性能关键内核代码生成的自我改进，在无需额外微调或外部知识的情况下，同时提升正确性与优化性能。在适应阶段，智能体……

    arXiv:2604.16625v2 Announce Type: replace-cross  Abstract: Recent large language model (LLM) agents have shown promise in using execution feedback for test-time adaptation. However, robust self-improvement remains far from solved: most approaches still treat each problem instance independently, without accumulating reusable knowledge. This limitation is particularly pronounced in domain-specific languages such as Triton, which are underrepresented in LLM pretraining data. Their strict constraints and non-linear optimization landscape further make naive generation and local refinement unreliable. We propose AdaExplore, an agent framework that enables self-improvement via accumulated execution feedback for performance-critical kernel code generation through two complementary stages: failure-driven adaptation and diversity-preserving search, jointly improving correctness and optimization performance without additional fine-tuning or external knowledge. In the adaptation stage, the agent s
    
[^358]: 如何对学习算法进行草图化（Sketch）

    How to sketch a learning algorithm

    [https://arxiv.org/abs/2604.07328](https://arxiv.org/abs/2604.07328)

    本文提出一种基于“稳定性”假设的高效数据删除方案，能够在深度学习中以仅比常规训练和推理慢 $\tilde{O}(\log(1/\delta)/\varepsilon^2)$ 倍的开销，快速预测删除任意训练数据子集后的模型行为。

    

    arXiv:2604.07328v4 公告类型：替换 摘要：训练数据的选择如何影响AI模型？这一宽泛的问题对可解释性、隐私保护和基础科学都至关重要。其技术核心是数据删除问题：在完成合理规模的预计算之后，快速预测如果从学习算法中排除给定的训练数据子集，模型在特定情形下会有怎样的表现。我们提出了一种数据删除方案，能够在深度学习场景下以可任意缩小的误差 ε 和失败概率 δ 预测模型输出。我们的预计算和预测算法分别只比常规训练和推理慢 $\tilde{O}(\log(1/\delta)/\varepsilon^2)$ 倍，存储开销相当于存储 $\tilde{O}(\log(1/\delta)/\varepsilon^2)$ 个模型。我们的证明基于一个我们称为“稳定性”的假设。与先前工作所采用的假设相比，稳定性显得……

    arXiv:2604.07328v4 Announce Type: replace  Abstract: How does the choice of training data influence an AI model? This broad question is of central importance to interpretability, privacy, and basic science. At its technical core is the data deletion problem: after a reasonable amount of precomputation, quickly predict how the model would behave in a given situation if a given subset of training data had been excluded from the learning algorithm.   We present a data deletion scheme capable of predicting model outputs with vanishing error $\varepsilon$ and failure probability $\delta$ in the deep learning setting. Our precomputation and prediction algorithms are only $\tilde{O}(\log(1/\delta)/\varepsilon^2)$ factors slower than regular training and inference, respectively. The storage requirements are those of $\tilde{O}(\log(1/\delta)/\varepsilon^2)$ models.   Our proof is based on an assumption that we call stability. In contrast to the assumptions made by prior work, stability appears
    
[^359]: 对抗性测量下在线分布式线性估计的紧致收敛速率

    Tight Convergence Rates for Online Distributed Linear Estimation with Adversarial Measurements

    [https://arxiv.org/abs/2604.06282](https://arxiv.org/abs/2604.06282)

    本文在类零空间性质条件下，为存在对抗性测量与异步激活的在线分布式线性估计建立了紧致的非渐近收敛速率，并给出了精确恢复失败时仍可恢复 $\mathbb{E}[X]$ 投影分量的宽松条件。

    

    我们研究了在分布式参数服务器-工作者架构中对随机向量 $X$ 的均值估计问题。工作者 $i$ 观测到 $a_i^\top X$ 的样本，其中 $a_i^\top$ 是已知感知矩阵 $A$ 的第 $i$ 行。核心挑战在于对抗性测量与异步性：固定的一部分工作者可能发送被篡改的测量值，且工作者以异步方式被激活——任意时刻仅有一个工作者处于活跃状态。在我们之前的工作中，我们提出了一种双时间尺度的 $\ell_1$ 最小化算法，并在 $A$ 满足类似零空间性质（null-space-property-like）的条件下建立了渐近恢复结果。在本工作中，我们在相同的类零空间性质条件下建立了紧致的非渐近收敛速率。我们还识别了 $A$ 上更宽松的条件：在这些条件下精确恢复可能失败，但对 $\mathbb{E}[X]$ 的某个投影分量的恢复仍然可行。总体而言，我们的结果为鲁棒性与可辨识性提供了统一的有限时间刻画（摘要至此截断）。

    arXiv:2604.06282v2 Announce Type: replace-cross  Abstract: We study mean estimation of a random vector $X$ in a distributed parameter-server-worker setup. Worker $i$ observes samples of $a_i^\top X$, where $a_i^\top$ is the $i$th row of a known sensing matrix $A$. The key challenges are adversarial measurements and asynchrony: a fixed subset of workers may transmit corrupted measurements, and workers are activated asynchronously--only one is active at any time. In our previous work, we proposed a two-timescale $\ell_1$-minimization algorithm and established asymptotic recovery under a null-space-property-like condition on $A$. In this work, we establish tight non-asymptotic convergence rates under the same null-space-property-like condition. We also identify relaxed conditions on $A$ under which exact recovery may fail but recovery of a projected component of $\mathbb{E}[X]$ remains possible. Overall, our results provide a unified finite-time characterization of robustness, identifiabi
    
[^360]: VLAAD：从驾驶失败中学习碰撞感知表示以实现闭环自动驾驶

    VLAAD: Learning Collision-Aware Representations from Driving Failures for Closed-Loop Autonomous Driving

    [https://arxiv.org/abs/2603.25946](https://arxiv.org/abs/2603.25946)

    提出VLAAD碰撞感知模块及CARLA-Collide大规模多模态数据集，通过从驾驶失败数据中学习碰撞感知表示，为端到端自动驾驶智能体提供额外输入以提升闭环驾驶性能。

    

    高违规率仍然是端到端（E2E）自动驾驶的主要瓶颈，CARLA排行榜上开环性能强劲与闭环驾驶性能有限之间持续存在的差距证明了这一点。尽管与碰撞相关的违规行为占闭环失败的大多数，但利用这些失败数据来为驾驶策略学习信号仍然是一个未被充分探索的方向。我们提出了VLAAD（视频-语言增强异常检测器），这是一个在记录的驾驶失败数据上训练的碰撞感知模块，可为预训练的E2E驾驶智能体提供额外输入。VLAAD使用冻结的PE-Core特征和一个仅含0.5M参数的可训练头部，并通过多示例学习（MIL）和辅助字幕监督来定位视频中的碰撞相关事件。我们还推出了CARLA-Collide，这是一个大规模多模态数据集，包含从闭环TransFuser++（TF++）运行过程中收集的碰撞和正常驾驶片段。

    arXiv:2603.25946v2 Announce Type: replace-cross  Abstract: High infraction rates remain a major bottleneck for end-to-end (E2E) autonomous driving, as evidenced by the persistent gap between strong open-loop performance and limited closed-loop driving performance on the CARLA Leaderboard. Although collision-related infractions account for the majority of closed-loop failures, using these failures to learn a signal for a driving policy remains underexplored. We propose VLAAD (Video-Language-Augmented Anomaly Detector), a collision-aware module trained on recorded driving failures to provide an additional input to pretrained E2E driving agents. VLAAD uses frozen PE-Core features and a 0.5M-parameter trainable head, with multiple-instance learning (MIL) and auxiliary caption supervision to localize collision-related events in video. We also introduce CARLA-Collide, a large-scale multimodal dataset of collision and normal-driving clips collected from closed-loop TransFuser++ (TF++) rollout
    
[^361]: 基于自编码器门控双节点Transformer与强化学习控制的自适应市场状态感知股票价格预测

    Adaptive Regime-Aware Stock Price Prediction Using Autoencoder-Gated Dual Node Transformers with Reinforcement Learning Control

    [https://arxiv.org/abs/2603.19136](https://arxiv.org/abs/2603.19136)

    本文提出一种由Soft Actor-Critic强化学习控制的自适应股票预测框架，利用自编码器重构误差检测异常市场状态，并通过分别针对稳定与事件驱动市场条件优化的双节点Transformer进行路由预测，从而提升不同市场环境下的预测鲁棒性。

    

    股票市场表现出依赖市场状态的行为特征，针对稳定市场条件优化的预测模型在波动时期往往会失效。现有方法通常对所有市场状态进行统一处理，或者需要人工进行市场状态标注，这不仅成本高昂，而且随着市场动态的演变会迅速变得过时。本文提出了一种自适应预测框架，能够自适应地识别市场偏离正常状态的情况，并将数据路由到专门的预测路径中。该架构由三个组件构成：(1) 在正常市场条件下训练的自编码器，通过重构误差识别异常市场状态；(2) 分别专门针对稳定市场和事件驱动市场条件的双节点Transformer网络；(3) 一个Soft Actor-Critic强化学习控制器，根据预测性能反馈自适应地调整市场状态检测阈值和路径混合权重。

    arXiv:2603.19136v3 Announce Type: replace-cross  Abstract: Stock markets exhibit regime-dependent behavior where prediction models optimized for stable conditions often fail during volatile periods. Existing approaches typically treat all market states uniformly or require manual regime labeling, which is expensive and quickly becomes stale as market dynamics evolve. This paper introduces an adaptive prediction framework that adaptively identifies deviations from normal market conditions and routes data through specialized prediction pathways. The architecture consists of three components: (1) an autoencoder trained on normal market conditions that identifies anomalous regimes through reconstruction error, (2) dual node transformer networks specialized for stable and event-driven market conditions respectively, and (3) a Soft Actor-Critic reinforcement learning controller that adaptively tunes the regime detection threshold and pathway blending weights based on prediction performance f
    
[^362]: 解码大型推理模型中的批判机制

    Decoding the Critique Mechanism in Large Reasoning Models

    [https://arxiv.org/abs/2603.16331](https://arxiv.org/abs/2603.16331)

    本研究通过在推理步骤中植入算术错误，发现大型推理模型具备一种“隐性批判能力”——即使错误在思维链中未被显式纠正，内部机制仍能检测错误并触发自我修正，最终得出正确答案。

    

    大型推理模型表现出回溯和自我验证机制，使其能够修正中间推理步骤并得出正确解，从而在复杂的逻辑基准测试中取得优异表现。我们假设，只有当模型具备足够强大的“批判”能力来检测自身错误时，这些行为才能真正发挥作用。本工作通过在推理模型的中间推理步骤中插入算术错误，系统地研究了当前大型推理模型如何从错误中恢复。值得注意的是，我们发现了一个奇特而重要的现象：尽管错误在整个思维链中持续传播且没有任何言语化的纠正，模型在思考过程结束后仍能得出正确的最终答案。这种恢复能力暗示存在一种内部机制帮助模型检测错误并触发自我纠正，我们将其称为“隐性批判能力”。

    arXiv:2603.16331v3 Announce Type: replace  Abstract: Large Reasoning Models (LRMs) exhibit backtracking and self-verification mechanisms that enable them to revise intermediate steps and reach correct solutions, yielding strong performance on complex logical benchmarks. We hypothesize that such behaviors are beneficial only when the model has sufficiently strong ``critique'' ability to detect its own mistakes. This work systematically investigates how current LRMs recover from errors by inserting arithmetic mistakes in their intermediate reasoning steps. Notably, we discover a peculiar yet important phenomenon: despite the error propagating throughout the entire chain-of-thought (CoT) without any verbalized correction, the model still reaches the correct final answer after the thinking process finishes. This recovery implies the existence of an internal mechanism helping the model to detect errors and trigger self-correction, which we refer to as the \textit{hidden critique ability}. B
    
[^363]: Sinkhorn-漂移生成模型

    Sinkhorn-Drifting Generative Models

    [https://arxiv.org/abs/2603.12366](https://arxiv.org/abs/2603.12366)

    该论文建立了“漂移”生成动力学与Sinkhorn散度梯度流之间的理论联系，证明漂移可视为Sinkhorn散度梯度流的替代形式，从而解决了先前漂移公式中的可识别性缺口。

    

    我们建立了最近提出的“漂移”生成动力学与由Sinkhorn散度诱导的梯度流之间的理论联系。在粒子离散化条件下，漂移场可分解为一个指向目标分布的吸引项和一个偏离当前模型的排斥性自我修正项，两者均通过单侧归一化的Gibbs核定义。我们证明Sinkhorn散度产生类似的“交叉项减自身项”结构，但其中每一项均由通过双侧Sinkhorn缩放（即同时强制满足两个边缘分布）所得到的熵正则化最优传输耦合来定义。这提供了一个精确的视角，说明漂移可视为Sinkhorn散度梯度流的替代形式，在单侧归一化与完全双侧Sinkhorn缩放之间进行插值。至关重要的是，这一联系解决了先前漂移公式中存在的可识别性缺口：通过利用Sinkhorn散度的正定性……

    arXiv:2603.12366v3 Announce Type: replace  Abstract: We establish a theoretical link between the recently proposed "drifting" generative dynamics and gradient flows induced by the Sinkhorn divergence. Under a particle discretization, the drift field decomposes into an attractive term toward the target distribution and a repulsive self-correction term away from the current model, both defined through one-sided normalized Gibbs kernels. We show that Sinkhorn divergence yields an analogous cross-minus-self structure, but with each term defined by entropic optimal-transport couplings obtained through two-sided Sinkhorn scaling (i.e., enforcing both marginals). This provides a precise sense in which drifting acts as a surrogate for a Sinkhorn-divergence gradient flow, interpolating between one-sided normalization and full two-sided Sinkhorn scaling. Crucially, this connection resolves an identifiability gap in prior drifting formulations: leveraging the definiteness of the Sinkhorn divergen
    
[^364]: 超越性能维度：联邦学习中的客户端贡献评估

    Beyond performance-wise Client Contribution Evaluation in Federated Learning

    [https://arxiv.org/abs/2602.22470](https://arxiv.org/abs/2602.22470)

    本论文突破了仅用准确率、损失等性能指标评估联邦学习客户端贡献的局限，首次从鲁棒性、公平性和隐私等可信度维度评估客户端贡献，并采用轻量级留一法与最先进的GTG Shapley值近似进行量化。

    

    联邦学习提供了一种隐私友好的协作学习框架，然而与任何合资事业一样，其成功取决于参与者的贡献。现有的客户端评估方法主要聚焦于标准性能指标，如准确率或损失，而这些指标仅代表机器学习模型整体效用的一个维度。相比之下，本工作研究了评估客户端对模型可信度贡献这一关键却长期被忽视的问题。具体而言，我们考虑了两个鲁棒性指标（可靠性和弹性，分别衡量对噪声数据和对抗样本的容忍度）以及公平性指标（通过人口统计平等和均等化几率来衡量）。此外，我们还考虑了隐私性（通过成员推理攻击来衡量）。为了量化这些多维度的贡献，我们采用了轻量级的留一法以及最先进的 GTG Shapley 值近似方法。通过广泛的……

    arXiv:2602.22470v2 Announce Type: replace  Abstract: Federated learning offers a privacy-friendly collaborative learning framework, yet its success, like any joint venture, hinges on the contributions of its participants. Existing client evaluation methods predominantly focus on standard performance metrics, such as accuracy or loss, which represent only one dimension of a machine learning model's overall utility. In contrast, this work investigates the critical, yet overlooked, issue of evaluating client contributions towards a model's trustworthiness. Specifically, we consider two robustness (reliability and resilience capture the tolerance to noisy data and adversarial examples, respectively) and fairness (measured via demographic parity and equalized odds) metrics. Moreover, we consider privacy (via membership inference attack). To quantify these multifaceted contributions, we employ the lightweight Leave-One-Out and the state-of-the-art GTG Shapley value approximation. Through ext
    
[^365]: 即时主动适应：面向地理空间发现的相关性引导序列决策与潜在概念方法

    Adapting Actively on the Fly: Relevance-Guided Sequential with Latent Concepts for Geospatial Discovery

    [https://arxiv.org/abs/2602.17605](https://arxiv.org/abs/2602.17605)

    该论文提出了一个融合主动学习、在线适应与概念引导推理的统一地理空间发现框架，能够在标签稀疏有偏、预算有限的动态环境中策略性地发现高价值观测目标（如PFAS污染高风险区域）。

    

    在环境监测中，数据采集往往成本高昂、样本稀疏，并受紧迫的公共卫生需求所驱动。对于致癌的PFAS（全氟和多氟烷基物质）污染而言尤其如此——与领域专家和环保组织的讨论表明，在紧张的采样预算下，需要有策略地识别高风险且观测不足的区域。更广泛地说，类似的挑战也出现在灾害响应和公共卫生等场景中：动态环境使得从有限的地面真值中高效发现隐藏目标变得至关重要。然而，稀疏且有偏的地理空间标签限制了现有基于学习的方法（如强化学习）的适用性。为解决这一问题，我们提出了一个统一的地理空间发现框架，该框架融合了主动学习、在线适应与概念引导推理，以支持在不断变化的动态环境下、有限预算内进行战略性的数据采集。

    arXiv:2602.17605v3 Announce Type: replace-cross  Abstract: In environmental monitoring, data collection is often costly, sparse, and shaped by urgent public-health needs. This is particularly true for cancer-causing PFAS (Per-and polyfluoroalkyl substances) contamination, where discussions with domain experts and environmental organizations highlight the need to strategically identify high-risk, under-observed regions under tight sampling budgets. More broadly, similar challenges arise in disaster response and public health settings, where dynamic environments make it essential to efficiently uncover hidden targets from limited ground truth. Yet sparse and biased geospatial labels limit the applicability of existing learning-based methods, such as reinforcement learning. To address this, we propose a unified geospatial discovery framework that integrates active learning, online adaptation, and concept-guided reasoning to support strategic data collection under limited budgets in changi
    
[^366]: 多类量子分类中可观测集合的实证研究

    Empirical Study of Observable Sets in Multiclass Quantum Classification

    [https://arxiv.org/abs/2602.08485](https://arxiv.org/abs/2602.08485)

    本论文通过实证研究比较了多类量子机器学习中基于可观测量期望值和基于参考态保真度两种分类准则的有效性，并系统考察了以泡利串集合和计算基投影集合作为可观测量的选择。

    

    变分量子算法作为量子计算机在学习任务中的早期应用而备受关注。在监督学习的背景下，大多数使用参数化量子电路解决分类问题的工作都将其范围限定在二分类设置中，或者通过二分类器的集成（如一对多等策略）来执行多分类。然而，少数提出原生多分类模型的工作并未论证用于执行分类的可观测量选择的合理性。本工作研究了多类量子机器学习中的两种主要分类准则：最大化表示某一类别的可观测量的期望值，或最大化编码量子态与表示某一类别的参考态之间的保真度。为了比较这两种方法，研究者选择了泡利串集合和投影到计算基上的投影集合作为可观测量。

    arXiv:2602.08485v2 Announce Type: replace-cross  Abstract: Variational quantum algorithms have gained attention as early applications of quantum computers for learning tasks. In the context of supervised learning, most of the works that tackle classification problems with parameterized quantum circuits constrain their scope to the setting of binary classification or perform multiclass classification via ensembles of binary classifiers (strategies such as one versus rest). Those few works that propose native multiclass models, however, do not justify the choice of observables that perform the classification. This work studies two main classification criteria in multiclass quantum machine learning: maximizing the expected value of an observable representing a class or maximizing the fidelity of the encoded quantum state with a reference state representing a class. To compare both approaches, sets of Pauli strings and sets of projectors into the computational basis are chosen as observabl
    
[^367]: SemPipes：面向表格机器学习流水线的可优化语义数据算子

    SemPipes: Optimizable Semantic Data Operators for Tabular Machine Learning Pipelines

    [https://arxiv.org/abs/2602.05134](https://arxiv.org/abs/2602.05134)

    SemPipes提出了一种新颖的编程模型，将可优化的LLM驱动语义数据算子以声明式方式集成到表格机器学习流水线中，使开发者既保留对流水线的控制权又能通过自然语言委托数据操作，同时解决了逐元组LLM调用成本过高和推理依赖外部服务的问题。

    

    开发表格机器学习（ML）流水线十分困难，因为现实世界的流水线需要跨多个库组合异构数据源、特征工程和预测建模。近期基于大语言模型（LLM）的方法有望实现机器学习工程的自动化，但通常仅提供有限的开发者控制能力、成本高昂，且生成的流水线脆弱或性能低下。我们提出了SemPipes，它提供了一种新颖的编程模型，将声明式的、由LLM驱动的语义数据算子集成到表格机器学习流水线中。开发者保留对流水线的控制权，同时将选定的以数据为中心的操作委托给通过自然语言指令配置的语义算子。在机器学习流水线中执行此类语义算子带来了超越传统语义查询处理的挑战：逐元组调用LLM的成本高得令人望而却步，且推理不应依赖于外部LLM服务。

    arXiv:2602.05134v2 Announce Type: replace  Abstract: Developing tabular machine learning (ML) pipelines is difficult because real-world pipelines combine heterogeneous data sources, feature engineering, and predictive modeling across many libraries. Recent large language model (LLM)-based approaches promise to automate ML engineering, but often provide limited developer control, incur high costs, and produce brittle or low-performing pipelines. We present SemPipes, which offers a novel programming model that integrates declarative, LLM-powered semantic data operators into tabular ML pipelines. Developers retain control over the pipeline while delegating selected data-centric operations to semantic operators configured with natural language instructions. Executing such semantic operators in ML pipelines poses challenges beyond traditional semantic query processing: per-tuple LLM invocation is prohibitively expensive, and inference should not depend on external LLM services. SemPipes add
    
[^368]: 数据异构环境下联邦LoRA为何失效

    Why Federated LoRA Fails under Data Heterogeneity

    [https://arxiv.org/abs/2602.01746](https://arxiv.org/abs/2602.01746)

    本文揭示了数据异构导致联邦LoRA性能退化的机理——其耦合双因子动态会放大客户端特定方向造成聚合更新失真，并据此提出FedLore，通过在AJIVE估计的共识低秩子空间内直接优化模型更新来规避双因子优化问题。

    

    尽管联邦低秩适应（LoRA）能够降低通信成本，但在数据异构条件下，其性能往往比全量微调下降得更为剧烈。我们的实验表明，严重的异构性使LoRA对较大的学习率和过长的本地训练尤为敏感，这限制了其在通信高效场景中的有效性。特别是，聚合更新方向上的失真是导致这种性能退化的关键因素之一。我们的理论分析揭示了LoRA耦合的双因子动态如何不成比例地放大客户端特定的方向，从而得出可检验的预测，并解释了“入侵维度”是如何产生的。为解决这一问题，我们提出了FedLore，该方法通过在共享的低秩子空间内直接优化模型更新来避免双因子优化。为了优先考虑客户端之间共享的方向，服务器使用AJIVE从历史客户端更新中估计出一个共识子空间。

    arXiv:2602.01746v2 Announce Type: replace-cross  Abstract: While federated low-rank adaptation (LoRA) reduces communication costs, it often degrades more sharply than full fine-tuning under data heterogeneity. Our experiments show that severe heterogeneity makes LoRA particularly sensitive to large learning rates and prolonged local training, limiting its effectiveness in communication-efficient settings. In particular, distortions in the direction of aggregated updates emerge as a key contributor to this degradation. Our theoretical analysis reveals how LoRA's coupled two-factor dynamics can disproportionately amplify client-specific directions, yielding testable predictions and showing how intruder dimensions can arise. To address this, we propose FedLore, which avoids two-factor optimization by directly optimizing model updates within shared low-rank subspaces. To prioritize directions shared across clients, the server uses AJIVE to estimate a consensus subspace from historical clie
    
[^369]: 用于约束优化的展开式神经网络

    Unrolled Neural Networks for Constrained Optimization

    [https://arxiv.org/abs/2601.17274](https://arxiv.org/abs/2601.17274)

    提出了一种约束对偶展开（CDU）框架，通过两个耦合的神经网络直接参数化原始与对偶迭代并借助逐层下降和上升约束诱导优化动力学，为约束优化提供了加速、可学习的对偶上升算法替代方案。

    

    我们开发了用于求解约束优化问题的展开式神经网络，为对偶上升（DA）算法提供了加速的、可学习的对应方法。我们的框架被称为约束对偶展开（CDU），由两个耦合的神经网络组成，共同逼近拉格朗日函数的鞍点。原始网络模拟一个迭代优化器，针对从未知分布中采样的给定对偶乘子，寻找拉格朗日函数的驻点。对偶网络在其各层之间生成通向最优乘子的轨迹，同时在每一层查询原始网络。与标准展开方法（即参数化预定迭代求解器的解析更新）不同，CDU 直接参数化原始迭代和对偶迭代，并通过训练期间施加的逐层下降和上升约束来诱导所需的优化动力学。我们将两个网络的训练表述为一个嵌套……（摘要原文在此处截断）

    arXiv:2601.17274v3 Announce Type: replace  Abstract: We develop unrolled neural networks to solve constrained optimization problems, offering accelerated, learnable counterparts to dual ascent (DA) algorithms. Our framework, termed constrained dual unrolling (CDU), comprises two coupled neural networks that jointly approximate the saddle point of the Lagrangian. The primal network emulates an iterative optimizer that finds a stationary point of the Lagrangian for a given dual multiplier, sampled from an unknown distribution. The dual network generates trajectories towards the optimal multipliers across its layers while querying the primal network at each layer. Unlike standard unrolling, which parameterizes the analytical updates of a prescribed iterative solver, CDU parameterizes the primal and dual iterates directly and induces the desired optimization dynamics through layerwise descent and ascent constraints imposed during training. We formulate training the two networks as a nested
    
[^370]: StableTrack：稳定低频检测下的多目标跟踪

    StableTrack: Stabilizing Multi-Object Tracking on Low-Frequency Detections

    [https://arxiv.org/abs/2511.20418](https://arxiv.org/abs/2511.20418)

    提出StableTrack方法，通过两阶段匹配策略、基于边界框的新距离度量以及将视觉跟踪集成到卡尔曼滤波器中，实现了在低频检测条件下稳定且高质量的多目标跟踪。

    

    多目标跟踪（MOT）是计算机视觉中最具挑战性的任务之一，其关键在于正确检测目标并在帧间对这些检测进行关联。当前的方法主要专注于在视频流的每一帧中跟踪目标，这使得在计算资源受限的条件下运行模型几乎不可能。为了解决这一问题，我们提出了StableTrack，一种能够在低频检测条件下稳定跟踪质量的新方法。我们的方法引入了一种新的两阶段匹配策略，以改善低频检测之间的跨帧关联。我们提出了一种新颖的基于边界框的距离度量来取代传统的马氏距离，使我们能够利用Re-ID模型有效地匹配目标。此外，我们将视觉跟踪集成到卡尔曼滤波器和整体跟踪流程中。我们的方法在（性能上）优于当前最先进的跟踪器（摘要原文在此处截断）。

    arXiv:2511.20418v2 Announce Type: replace-cross  Abstract: Multi-object tracking (MOT) is one of the most challenging tasks in computer vision, where it is important to correctly detect objects and associate these detections across frames. Current approaches mainly focus on tracking objects in each frame of a video stream, making it almost impossible to run the model under conditions of limited computing resources. To address this issue, we propose StableTrack, a novel approach that stabilizes the quality of tracking on low-frequency detections. Our method introduces a new two-stage matching strategy to improve the cross-frame association between low-frequency detections. We propose a novel Bbox-Based Distance instead of the conventional Mahalanobis distance, which allows us to effectively match objects using the Re-ID model. Furthermore, we integrate visual tracking into the Kalman Filter and the overall tracking pipeline. Our method outperforms current state-of-the-art trackers in th
    
[^371]: 基于注意力模型中的似然引导正则化

    Likelihood-guided Regularization in Attention Based Models

    [https://arxiv.org/abs/2511.13221](https://arxiv.org/abs/2511.13221)

    本文提出了一种用于视觉Transformer的似然引导变分伊辛正则化框架，利用贝叶斯稀疏化技术对权重施加结构化稀疏性并动态剪枝冗余参数，实现了任务自适应的正则化，同时提升模型的泛化能力、效率和可解释性。

    

    Transformer架构在涉及结构化和高维数据的分类任务中表现出强大的性能。然而，其成功往往依赖于大规模训练数据和精细的正则化来防止过拟合。在本文中，我们为视觉Transformer（ViTs）引入了一种新颖的似然引导的基于变分伊辛（Ising）的正则化框架，该框架能够同时增强模型的泛化能力并动态剪枝冗余参数。所提出的基于变分伊辛的正则化方法利用贝叶斯稀疏化技术对模型权重施加结构化稀疏性，从而在训练过程中实现自适应架构搜索。与传统的dropout方法强制固定稀疏模式不同，基于变分伊辛的正则化方法能够学习任务自适应的正则化，同时提升了效率和可解释性。我们在……

    arXiv:2511.13221v2 Announce Type: replace-cross  Abstract: The transformer architecture has demonstrated strong performance in classification tasks involving structured and high-dimensional data. However, its success often hinges on large- scale training data and careful regularization to prevent overfitting. In this paper, we intro- duce a novel likelihood-guided variational Ising-based regularization framework for Vision Transformers (ViTs), which simultaneously enhances model generalization and dynamically prunes redundant parameters. The proposed variational Ising-based regularization approach leverages Bayesian sparsification techniques to impose structured sparsity on model weights, allowing for adaptive architecture search during training. Unlike traditional dropout-based methods, which enforce fixed sparsity patterns, the variational Ising-based regularization method learns task-adaptive regularization, improving both efficiency and interpretability. We evaluate our approach on
    
[^372]: KoALA：基于KL-L0标签一致性的自适应对抗输入认证检测

    KoALA: Certified Detection of Adaptive Adversarial Inputs via KL-L0 Label Agreement

    [https://arxiv.org/abs/2510.12752](https://arxiv.org/abs/2510.12752)

    KoALA提出了一种轻量级的对抗样本检测方法，通过比较KL散度与L0相似度两个互补指标的类别预测是否一致来识别自适应对抗输入，并给出了在特征空间扰动和原型分离条件下的正确性形式化证明，且无需对抗训练或架构修改。

    

    深度神经网络极易受到自适应对抗攻击的影响，这给安全关键型应用带来了重大风险。我们提出了KoALA（基于KL-L0标签一致性的自适应对抗输入检测），这是一种新颖的轻量级检测器，当来自两个互补指标——KL散度和基于L0的相似度——的类别预测不一致时，该输入将被标记为对抗样本。该方法无需对抗训练，也无需修改模型架构；唯一需要的训练是使用干净图像对预训练的图像编码器进行简单的微调，以确保嵌入与两个指标都能良好对齐。我们提供了正确性的形式化证明，表明在明确的特征空间扰动和原型分离条件下，只要自适应攻击改变了任一指标的预测，这两个指标就保证会出现不一致，其中学习到的类别分离性是影响该保证的关键条件。

    arXiv:2510.12752v3 Announce Type: replace  Abstract: Deep neural networks are highly susceptible to adaptive adversarial attacks, which pose significant risks to security- and safety-critical applications. We present KoALA (KL-L0 based detection of adaptive Adversarial inputs via Label Agreement), a novel, lightweight detector that flags an input as adversarial when class predictions from two complementary metrics -- KL divergence and an L0-based similarity -- disagree. It avoids adversarial training and architectural changes; the only training required is a simple fine-tuning step on a pre-trained image encoder using clean images to ensure the embeddings align well with both metrics. We provide a formal proof of correctness showing that, under explicit feature-space perturbation and prototype separation conditions, the two metrics are guaranteed to disagree whenever an adaptive attack alters the prediction of either metric, with learned class separation as the key condition affecting 
    
[^373]: 一个用于贝叶斯混合效应回归的快速神经模型

    A fast neural model for Bayesian mixed-effects regression

    [https://arxiv.org/abs/2510.07473](https://arxiv.org/abs/2510.07473)

    该论文提出了metabeta——一个用于贝叶斯混合效应回归的神经网络模型，通过神经后验估计将计算转移至预训练阶段，以远低于MCMC的时间成本实现了稳定且可比的参数估计性能。

    

    arXiv:2510.07473v3 公告类型：替换 摘要：已被arXiv:2609.24422取代（面向广义线性混合效应模型的先验摊销上下文贝叶斯推断）。在实证科学中，每组包含多次观测的层次数据无处不在，通常使用混合效应回归进行分析。在这类模型中，贝叶斯推断能够提供不确定性的估计，但在解析上难以处理，需要使用马尔可夫链蒙特卡罗（MCMC）方法进行代价高昂的近似。神经后验估计将大部分计算从推断阶段转移到预训练阶段，通过在具有已知真实目标值的模拟数据集上进行摊销。我们提出了metabeta，一个用于贝叶斯混合效应回归的神经网络模型。通过模拟数据和真实数据的实验，我们展示了它以通常所需时间的一小部分，达到了与基于MCMC的参数估计稳定且相当的性能，为贝叶斯混合效应建模开辟了新的应用场景。

    arXiv:2510.07473v3 Announce Type: replace  Abstract: Superseded by arXiv:2609.24422 (Prior-Amortized In-Context Bayesian Inference for Generalized Linear Mixed-Effects Models). Hierarchical data with multiple observations per group is ubiquitous in empirical sciences and is often analyzed using mixed-effects regression. In such models, Bayesian inference gives an estimate of uncertainty but is analytically intractable and requires costly approximation using Markov Chain Monte Carlo (MCMC) methods. Neural posterior estimation shifts the bulk of computation from inference time to pre-training time, amortizing over simulated datasets with known ground truth targets. We propose metabeta, a neural network model for Bayesian mixed-effects regression. Using simulated and real data, we show that it reaches stable and comparable performance to MCMC-based parameter estimation at a fraction of the usually required time, enabling new use cases for Bayesian mixed-effects modeling.
    
[^374]: DeMuon：一种用于图上矩阵优化的去中心化Muon算法

    DeMuon: A Decentralized Muon for Matrix Optimization over Graphs

    [https://arxiv.org/abs/2510.01377](https://arxiv.org/abs/2510.01377)

    提出DeMuon算法，将Muon的谱范数更新与动量法和梯度追踪相结合，实现图上完全去中心化的随机矩阵优化，并在保留随机梯度噪声谱结构、避免额外矩阵维度因子的前提下，建立了平稳性误差 $\mathcal{O}(K^{-1/4})$ 的收敛速率及与拓扑无关的迭代复杂度保证。

    

    矩阵优化问题在信号处理和机器学习中频繁出现，利用矩阵值梯度信息的谱结构相比传统的欧几里得更新方式可以带来优势。在本文中，我们研究了通信图上的完全去中心化随机矩阵优化问题。我们提出了DeMuon算法，它将其中中心化前身Muon基于谱范数的更新机制与动量法和梯度追踪相结合。在以谱范数和核范数形式表述的光滑性假设下，我们为平稳性误差和一致性误差建立了非渐近收敛保证。通过保留随机梯度噪声的谱结构，我们的分析避免了额外的最坏情况矩阵维度因子，并建立了 $\mathcal{O}(K^{-1/4})$ 的平稳性收敛速率，其主导迭代复杂度与网络拓扑结构无关。

    arXiv:2510.01377v3 Announce Type: replace-cross  Abstract: Matrix optimization problems arise frequently in signal processing and machine learning, where exploiting the spectral structure of matrix-valued gradient information can offer advantages over conventional Euclidean updates. In this paper, we investigate fully decentralized stochastic matrix optimization over communication graphs. We propose \emph{DeMuon}, which integrates the spectral-norm-based updates of its centralized predecessor, \emph{Muon}, with momentum and gradient tracking. Under smoothness assumptions formulated in terms of the spectral and nuclear norms, we establish non-asymptotic convergence guarantees for stationarity and consensus errors. By preserving the spectral structure of stochastic gradient noise, our analysis avoids additional worst-case matrix-dimension factors and establishes an $\mathcal{O}(K^{-1/4})$ stationarity convergence rate, with a topology-independent leading iteration complexity exhibiting l
    
[^375]: Dato：一种面向数据流加速器的基于任务的编程模型

    Dato: A Task-Based Programming Model for Dataflow Accelerators

    [https://arxiv.org/abs/2509.06794](https://arxiv.org/abs/2509.06794)

    Dato是一种Python嵌入式、基于任务的编程模型，通过将数据通信和分片提升为一等类型构造，在保留细粒度控制能力的同时降低了开发开销，从而高效支持可重构数据流加速器的编程。

    

    近期的深度学习工作负载对计算的需求日益超出当前内存系统所能承受的范围，许多计算核心因数据搬运而非计算本身而陷入停滞。虽然现代数据流加速器集成了片上流式传输以缓解片外带宽的限制，但现有的编程模型难以有效利用这些能力。低层接口提供了细粒度的控制，但带来了巨大的开发开销；而高层基于分块的语言则抽象掉了通信细节，限制了优化空间，并迫使编译器从前端程序中重建预期的数据流。我们提出了Dato，一种面向可重构数据流加速器的Python嵌入式、基于任务的编程模型，它将数据通信和分片提升为一等类型构造。开发者将程序表示为通过显式流类型连接的任务图，并带有分片……

    arXiv:2509.06794v2 Announce Type: replace-cross  Abstract: Recent deep learning workloads increasingly push computational demand beyond what current memory systems can sustain, with many kernels stalling on data movement rather than computation. While modern dataflow accelerators incorporate on-chip streaming to mitigate off-chip bandwidth limitations, existing programming models struggle to harness these capabilities effectively. Low-level interfaces provide fine-grained control but impose significant development overhead, whereas high-level tile-based languages abstract away communication details, restricting optimization and forcing compilers to reconstruct the intended dataflow from the frontend program.   We present Dato, a Python-embedded, task-based programming model for reconfigurable dataflow accelerators that elevates data communication and sharding to first-class type constructs. Developers express programs as a graph of tasks connected via explicit stream types, with sharde
    
[^376]: RLGS：基于强化学习的高斯泼溅自适应超参数调优

    RLGS: Reinforcement Learning-Based Adaptive Hyperparameter Tuning for Gaussian Splatting

    [https://arxiv.org/abs/2508.04078](https://arxiv.org/abs/2508.04078)

    RLGS是一个即插即用的强化学习框架，通过轻量级策略模块自适应调优3D高斯泼溅的关键超参数，无需修改架构即可在多种3DGS变体和数据集上持续提升渲染质量。

    

    三维高斯泼溅（3DGS）中的超参数调优是一项劳动密集且依赖专家经验的过程，常常导致不一致的重建结果和次优效果。我们提出RLGS，一个即插即用的强化学习框架，通过轻量级策略模块对3DGS进行自适应超参数调优，动态调整学习率和致密化阈值等关键超参数。该框架与模型无关，可无缝集成到现有的3DGS流水线中，无需任何架构修改。我们展示了其在多个最先进的3DGS变体（包括Taming-3DGS和3DGS-MCMC）上的泛化能力，并在多种数据集上验证了其鲁棒性。RLGS能够持续提升渲染质量。例如，在固定高斯预算下，它在Tanks and Temple（TNT）数据集上将Taming-3DGS的PSNR提升了0.7dB，并且即使在基线性能已经很高的情况下仍能带来增益。

    arXiv:2508.04078v2 Announce Type: replace-cross  Abstract: Hyperparameter tuning in 3D Gaussian Splatting (3DGS) is a labor-intensive and expert-driven process, often resulting in inconsistent reconstructions and suboptimal results. We propose RLGS, a plug-and-play reinforcement learning framework for adaptive hyperparameter tuning in 3DGS through lightweight policy modules, dynamically adjusting critical hyperparameters such as learning rates and densification thresholds. The framework is model-agnostic and seamlessly integrates into existing 3DGS pipelines without architectural modifications. We demonstrate its generalization ability across multiple state-of-the-art 3DGS variants, including Taming-3DGS and 3DGS-MCMC, and validate its robustness across diverse datasets. RLGS consistently enhances rendering quality. For example, it improves Taming-3DGS by 0.7dB PSNR on the Tanks and Temple (TNT) dataset, under a fixed Gaussian budget, and continues to yield gains even when baseline per
    
[^377]: T-GRAB：一个用于时序图学习的合成诊断基准

    T-GRAB: A Synthetic Diagnostic Benchmark for Learning on Temporal Graphs

    [https://arxiv.org/abs/2507.10183](https://arxiv.org/abs/2507.10183)

    该论文提出了T-GRAB合成诊断基准，通过可控可解释的任务系统评估时序图神经网络捕捉周期性、延迟因果效应和长程依赖的能力，发现现有11种方法在泛化时间模式上存在根本性缺陷。

    

    动态图学习方法近年来已成为对随时间演化的关系数据进行建模的强大工具。然而，尽管已有大量基准测试工作，目前尚不清楚现有的时序图神经网络（TGNNs）能否有效捕捉周期性、因果关系和长程依赖等核心时间模式。在本工作中，我们提出了时序图推理基准（T-GRAB），这是一套全面的合成任务，旨在系统地探究TGNNs跨时间推理的能力。T-GRAB提供了可控、可解释的任务，用于隔离关键的时间技能：计数/记忆周期性重复、推断延迟的因果效应，以及在空间和时间维度上捕捉长程依赖。我们在这些任务上评估了11种时序图学习方法，揭示了它们在泛化时间模式方面的根本性缺陷。

    arXiv:2507.10183v3 Announce Type: replace  Abstract: Dynamic graph learning methods have recently emerged as powerful tools for modelling relational data evolving through time. However, despite extensive benchmarking efforts, it remains unclear whether current Temporal Graph Neural Networks (TGNNs) effectively capture core temporal patterns such as periodicity, cause-and-effect, and long-range dependencies. In this work, we introduce the Temporal Graph Reasoning Benchmark (T-GRAB), a comprehensive set of synthetic tasks designed to systematically probe the capabilities of TGNNs to reason across time. T-GRAB provides controlled, interpretable tasks that isolate key temporal skills: counting/memorizing periodic repetitions, inferring delayed causal effects, and capturing long-range dependencies over both spatial and temporal dimensions. We evaluate 11 temporal graph learning methods on these tasks, revealing fundamental shortcomings in their ability to generalize temporal patterns. Our f
    
[^378]: 用于学习随机偏微分方程分布的神经测度方法

    Neural Measures for learning distributions of Random PDEs

    [https://arxiv.org/abs/2507.01687](https://arxiv.org/abs/2507.01687)

    该论文将生成式建模技术与物理信息神经网络（PINNs）相结合，提出了一种能够在保持预测精度的同时系统性控制和表示不确定性的方法，并在随机微分方程和随机偏微分方程上验证了其有效性。

    

    科学机器学习技术与不确定性量化的结合代表了计算科学中一个快速发展的前沿领域。本工作通过引入概率框架来有效建模复杂系统中的不确定性，从而推进了物理信息神经网络（PINNs）的发展。我们的方法通过将生成式建模技术与PINNs相结合，增强了正向问题中不确定性的表示能力。这种结合实现了系统性的不确定性控制，同时保持了模型的预测精度。我们通过对随机微分方程和随机偏微分方程的应用展示了该方法的有效性。

    arXiv:2507.01687v3 Announce Type: replace-cross  Abstract: The integration of Scientific Machine Learning (SciML) techniques with uncertainty quantification (UQ) represents a rapidly evolving frontier in computational science. This work advances Physics-Informed Neural Networks (PINNs) by incorporating probabilistic frameworks to effectively model uncertainty in complex systems. Our approach enhances the representation of uncertainty in forward problems by combining generative modeling techniques with PINNs. This integration enables systematic uncertainty control while maintaining the predictive accuracy of the model. We demonstrate the utility of this method through applications to random differential equations and random partial differential equations (PDEs).
    
[^379]: HeavyWater与SimplexWater：面向低熵下一词元预测的无失真LLM水印

    HeavyWater and SimplexWater: Distortion-Free LLM Watermarks for Low-Entropy Next-Token Predictions

    [https://arxiv.org/abs/2506.06409](https://arxiv.org/abs/2506.06409)

    本文提出了一种水印设计的优化框架，并据此开发了HeavyWater和SimplexWater两种无失真LLM水印，能够在低熵生成任务（如代码编写）中有效嵌入水印且不扭曲生成文本。

    

    大语言模型（LLM）水印能够验证文本来源、遏制机器生成文本的滥用，并增进人们对AI系统的信任。当前的水印技术通过改变LLM输出的下一词元预测来工作，更新后的（即带水印的）预测依赖于随机侧信息，例如通过对先前生成的词元进行哈希而产生。LLM水印在低熵生成任务中尤其具有挑战性——例如代码生成——因为这类任务中的下一词元预测几乎是确定性的。本文提出了一个水印设计的优化框架，其目标是理解如何最有效地利用随机侧信息，以最大化水印被检测到的可能性，同时最小化对生成文本的失真。基于我们的分析，我们设计了两种新水印：HeavyWater和SimplexWater。这两种水印均可在检测性能与文本失真之间进行灵活的优雅权衡。

    arXiv:2506.06409v3 Announce Type: replace-cross  Abstract: Large language model (LLM) watermarks enable authentication of text provenance, curb misuse of machine-generated text, and promote trust in AI systems. Current watermarks operate by changing the next-token predictions output by an LLM. The updated (i.e., watermarked) predictions depend on random side information produced, for example, by hashing previously generated tokens. LLM watermarking is particularly challenging in low-entropy generation tasks -- such as coding -- where next-token predictions are near-deterministic. In this paper, we propose an optimization framework for watermark design. Our goal is to understand how to most effectively use random side information in order to maximize the likelihood of watermark detection and minimize the distortion of generated text. Our analysis informs the design of two new watermarks: HeavyWater and SimplexWater. Both watermarks are tunable, gracefully trading-off between detection a
    
[^380]: LocalKMeans：具有分布式本地迭代的Lloyd算法的收敛性

    LocalKMeans: Convergence of Lloyd's Algorithm with Distributed Local Iterations

    [https://arxiv.org/abs/2505.18420](https://arxiv.org/abs/2505.18420)

    提出了LocalKMeans算法，在多台机器上并行运行带本地迭代的Lloyd算法（仅每L次本地步骤同步一次）以处理分布式高斯混合聚类，并证明本地步骤的代价是需要更高的信噪比。

    

    本文分析了经典的K均值交替最小化算法，也称为Lloyd算法（Lloyd, 1956），用于在包含本地步骤的数据分布式设置下处理高斯混合模型。假设未标记的数据分布在多台机器上，我们提出了一种算法LocalKMeans，该算法在各机器上通过在本地数据上运行迭代来并行执行Lloyd算法，并且仅在每L次这样的本地步骤之后进行同步。我们刻画了这些本地迭代相对于非分布式设置的成本，并表明本地步骤所付出的代价是需要更高的信噪比。虽然过去已有针对基于梯度的学习方法的本地迭代的理论研究，但由于存在潜在变量（例如聚类归属），无监督学习方法的分析比迭代式梯度算法的分析更为复杂。

    arXiv:2505.18420v2 Announce Type: replace-cross  Abstract: In this paper, we analyze the classical $K$-means alternating-minimization algorithm, also known as Lloyd's algorithm (Lloyd, 1956), for a mixture of Gaussians in a data-distributed setting that incorporates local steps. Assuming unlabeled data distributed across multiple machines, we propose an algorithm, LocalKMeans, that performs Lloyd's algorithm in parallel in the machines by running its iterations on local data, synchronizing only every $L$ of such local steps. We characterize the cost of these local iterations against the non-distributed setting, and show that the price paid for the local steps is a higher required signal-to-noise ratio. While local iterations were theoretically studied in the past for gradient-based learning methods, the analysis of unsupervised learning methods is more involved, owing to the presence of latent variables, e.g. cluster identities, than that of an iterative gradient-based algorithm. To ob
    
[^381]: 可穿戴生理时间序列生成中GAN与扩散模型的挑战与局限性

    Challenges and Limitations of GANs and Diffusion Models in Wearable Physiological Time Series Generation

    [https://arxiv.org/abs/2505.14206](https://arxiv.org/abs/2505.14206)

    本研究提出了一个与模态无关的评估框架，系统揭示了GAN与DDPM在可穿戴生理信号（ECG与EDA联合）合成中，在多模态性、长程时间依赖性和类别条件生成方面面临的挑战与局限性。

    

    可穿戴生理时间序列（TS）数据在基于人工智能的人体感知领域应用日益广泛，用于持续的健康与福祉监测。然而，隐私、伦理及实际条件的限制制约了数据的可得性。合成时间序列生成为数据稀缺问题提供了一种有前景的解决方案，但现有模型通常在狭窄的设置下进行评估，无法反映真实世界的复杂性。本研究批判性地分析了最先进的生成式时间序列模型，重点关注多模态性、长程时间依赖性以及基于类别的条件生成。我们研究了生成对抗网络（GANs）和去噪扩散概率模型（DDPMs），并引入了一个与模态无关的评估框架，涵盖分布保真度、时间一致性、多样性和下游效用。实验使用三个可穿戴情感计算数据集，对两种异构信号——心电（ECG）和皮肤电活动（EDA）进行联合合成。（原文摘要在此处被截断，后续内容不完整）

    arXiv:2505.14206v3 Announce Type: replace-cross  Abstract: Wearable physiological time-series (TS) data are increasingly used in AI-powered human sensing for continuous health and well-being monitoring. However, privacy, ethical, and practical constraints limit data availability. Synthetic TS generation offers a promising solution to data scarcity, yet existing models are often evaluated under narrow settings that fail to capture real-world complexity. This study critically analyzes state-of-the-art generative TS models, focusing on multimodality, long-range temporal dependencies, and class-based conditioning. We investigate Generative Adversarial Networks (GANs) and Denoising Diffusion Probabilistic Models (DDPMs), introducing a modality-agnostic evaluation framework covering distributional fidelity, temporal coherence, diversity, and downstream utility. Experiments use three wearable affective computing datasets for joint synthesis of two heterogeneous signals: ECG and EDA. DDPMs ach
    
[^382]: 迈向识别量子线性系统算法在空间、时间和能量方面可能存在的容错优势

    Towards identifying possible fault-tolerant advantage of quantum linear system algorithms in terms of space, time and energy

    [https://arxiv.org/abs/2502.11239](https://arxiv.org/abs/2502.11239)

    该论文提出了一个连接算法资源估算、容错编译、硬件假设与能耗建模的综合评估框架，并以HHL算法为例估算出：容错超导量子设备要在运行时间上超越经典共轭梯度法需问题规模达N≈2^33.8，在能耗上超越则需N≈2^49.1。

    

    量子计算是一种超越摩尔定律的著名非冯·诺依曼计算范式，可为某些问题提供超多项式加速。然而，其在机器学习等任务中的效率优势仍在研究之中，且量子噪声使得资源估算以及与经典计算的比较变得复杂。我们开发了一个框架，将算法层面的资源估算、容错编译、硬件假设和能耗建模与经典性能比较联系起来。作为案例研究，我们对运行 Harrow-Hassidim-Lloyd（HHL）算法——一种与线性代数和机器学习相关的量子线性系统求解器——的容错超导设备的空间、时间和能量资源进行了详细估算。在排除内存和数据传输的情况下，相对于经典共轭梯度法，可能的量子优势或许会在运行时间上于问题规模 $N\approx2^{33.8}$ 时显现，在能量消耗上于 $N\approx2^{49.1}$ 时显现（摘要在此处截断）。

    arXiv:2502.11239v3 Announce Type: replace-cross  Abstract: Quantum computing, a prominent non-Von Neumann paradigm beyond Moore's law, can offer superpolynomial speedups for certain problems. Yet its advantages in efficiency for tasks like machine learning remain under investigation, and quantum noise complicates resource estimations and classical comparisons. We develop a framework that connects algorithmic resource estimation, fault-tolerant compilation, hardware assumptions, and energy modeling to classical performance comparisons. As a case study, we provide a detailed estimation of space, time, and energy resources for fault-tolerant superconducting devices running the Harrow-Hassidim-Lloyd (HHL) algorithm, a quantum linear system solver relevant to linear algebra and machine learning. Excluding memory and data transfer, possible quantum advantages over the classical conjugate gradient method could emerge at $N\approx2^{33.8}$ for runtime and $N\approx2^{49.1}$ for energy or even 
    
[^383]: 一种带动量加速的偏差校正去中心化随机梯度算法

    A Bias-Correction Decentralized Stochastic Gradient Algorithm with Momentum Acceleration

    [https://arxiv.org/abs/2501.19082](https://arxiv.org/abs/2501.19082)

    本文提出了一种带动量加速的去中心化随机梯度算法EDM，通过校正数据异构性引起的偏差并结合动量技术，消除了数据异构性的影响并显著提升了收敛性能。

    

    去中心化随机优化算法能够并行处理大规模数据集。与集中式随机梯度下降（CSGD）不同，去中心化算法的收敛行为会受到网络稀疏性的影响，网络稀疏性会放大随机噪声和数据异构性的影响，导致实现线性加速所需的瞬态时间更长。本文提出了一种动量加速的去中心化随机梯度算法，称为带动量的精确扩散算法（EDM），该算法减轻了数据异构性引起的偏差，并结合动量技术来提升收敛性能。我们在一般非凸目标函数以及满足Polyak-Lojasiewicz（PL）条件的目标函数下分析了该算法的收敛特性。我们的理论结果表明，所提出的方法能够消除数据异构性的影响，并减少额外的随机方差。

    arXiv:2501.19082v3 Announce Type: replace  Abstract: Decentralized stochastic optimization algorithms can process large-scale data sets in parallel. Unlike centralized stochastic gradient descent (CSGD), the convergence behavior of decentralized algorithms is influenced by the network sparsity, which amplifies the impact of stochastic noise and data heterogeneity, leading to a longer transient time required to achieve linear speedup. In this paper, we propose a momentum-accelerated decentralized stochastic gradient algorithm, termed Exact-Diffusion with Momentum (EDM), which mitigates the bias induced by data heterogeneity and incorporates momentum techniques to enhance convergence performance. We analyze the convergence properties of the algorithm under both general nonconvex objectives and those satisfying the Polyak-Lojasiewicz (PL) condition. Our theoretical results show that the proposed method can eliminate the effects of data heterogeneity and reduce the additional stochastic va
    
[^384]: 用于分析学习与培训环境的多模态方法：一项系统性文献综述

    Multimodal Methods for Analyzing Learning and Training Environments: A Systematic Literature Review

    [https://arxiv.org/abs/2408.14491](https://arxiv.org/abs/2408.14491)

    该论文通过对122项研究的系统性文献综述，提出了一个涵盖从数据感知到反馈全流程的多模态学习分析（MMLA）自下而上框架与分类体系，为研究人员设计和开展多模态研究提供了指导。

    

    多模态机器学习（包括大型语言模型）的最新进展，扩展了我们在学习与培训情境中收集和分析多模态数据（如语音、视频和眼动注视）的能力。以往的综述仅关注流程中的个别环节（如概念模型、数据融合），而缺乏对应用型多模态环境中实证方法的全面综述。为此，本综述对122项研究进行了回顾，并做出了四项贡献。首先，我们推导出一个自下而上的多模态学习分析（MMLA）框架与分类体系，涵盖从数据感知到反馈的完整流程，可为研究人员设计多模态研究提供指导。该框架包含四个组成部分，每个部分均有对应的分类体系：学习或培训环境；多模态数据，被划分为五个模态组（自然语言、视觉、生理信号、以人为中心的证据和环境日志）；

    arXiv:2408.14491v3 Announce Type: replace  Abstract: Recent advances in multimodal machine learning, including large language models (LLMs), have expanded our ability to collect and analyze multimodal data such as speech, video, and eye gaze in learning and training contexts. Prior reviews have addressed individual pipeline components (e.g., conceptual models, data fusion), but a comprehensive review of empirical methods in applied multimodal environments is lacking. In response, this review of 122 studies makes four contributions. First, we derive a bottom-up framework and taxonomy for multimodal learning analytics (MMLA) that span the full pipeline from sensing to feedback and serve as a guideline for researchers designing multimodal studies. The framework has four components, each with a taxonomy: the learning or training environment; multimodal data, organized into five modality groups (Natural Language, Vision, Physiological Signals, Human-Centered Evidence, and Environment Logs);
    
[^385]: 用于符号回归的算子特征神经网络

    Operator Feature Neural Network for Symbolic Regression

    [https://arxiv.org/abs/2408.07719](https://arxiv.org/abs/2408.07719)

    本文提出算子特征神经网络（OF-Net），通过关注算子数学计算过程的固有特征而非将算子视为自然语言字符，实现了算子运算的特征提取与算子结构预测，在公开数据集上取得了更优的恢复率和较高的 $R^2$ 分数。

    

    符号回归是一项旨在识别数据中的模式并通过数学表达式来表示这些模式的任务，通常包括骨架预测和常数优化两个环节。许多方法已经取得了一定的成功，然而它们仅仅将算子的符号视为自然语言的字符，并使用数值损失来指导优化，这两者在逻辑上都存在一定的不合理性。本文提出了一种新方法——算子特征神经网络（OF-Net），以避免上述问题。OF-Net 关注算子数学计算过程的特征，实现了对算子运算的特征提取以及对算子结构的预测。我们在公开数据集上对 OF-Net 进行了评估，结果表明 OF-Net 实现了更优的恢复率和较高的 $R^2$ 分数。我们通过特征分析和评估验证了 OF-Net 的有效性，并进行了补充实验。

    arXiv:2408.07719v2 Announce Type: replace-cross  Abstract: Symbolic regression is a task aimed at identifying patterns in data and representing them through mathematical expressions, generally involving skeleton prediction and constant optimization. Many methods have achieved some success, however they treat symbols of operators merely as characters of natural language, and use numerical loss to guide optimization, which both are partly illogical. This paper introduces a new method, the operator feature neural network (OF-Net), that avoid above problems. OF-Net focuses on the characteristics of the mathematical calculation process of operators and realizes feature extraction for operator operations as well as the prediction for operator structure. We evaluate OF-Net on public datasets, and the results demonstrate that OF-Net achieves superior recovery rates and high $R^2$ scores. We take feature analysis and evaluation to confirm OF-Net's effect. We also conducted supplementary experim
    
[^386]: 通过逐点互信息实现合理的数据集估值

    Proper Dataset Valuation by Pointwise Mutual Information

    [https://arxiv.org/abs/2405.18253](https://arxiv.org/abs/2405.18253)

    本文提出了一个基于信息论的数据筛选方法评估框架，通过逐点互信息和Blackwell信息序将数据集质量定义为对真实模型参数的信息量，以避免古德哈特定律导致的度量失效问题。

    

    arXiv:2405.18253v4 公告类型：替换 摘要：数据在现代人工智能的发展中扮演着核心角色，高质量数据已成为提升模型性能的关键驱动力。这促使近年来涌现出一系列有原则且有效的数据筛选方法。然而，现有方法在很大程度上依赖于启发式规则，它们是否真正有效仍不清楚。例如，通过评估训练后的模型在特定基准上的表现来评价数据的标准方法，可能会激励系统给那些仅仅与测试集相似的数据赋予高分。这一问题正体现了古德哈特定律（Goodhart's law）：当一项度量成为目标时，它就不再是一个好的度量。为解决这一问题，我们提出了一个用于评估数据筛选方法的信息论框架。我们将数据集的质量定义为它对真实模型参数的信息量，并使用Blackwell信息序对其进行形式化。在该序关系下，Blackwell定理

    arXiv:2405.18253v4 Announce Type: replace  Abstract: Data plays a central role in advancements in modern artificial intelligence, with high-quality data emerging as a key driver of model performance. This has prompted the development of principled and effective data curation methods in recent years. However, existing methods largely rely on heuristics, and whether they are truly effective remains unclear. For instance, standard evaluation methods that assess a trained model's performance on specific benchmarks may incentivize assigning high scores to data that merely resembles the test set. This issue exemplifies Goodhart's law: when a measure becomes a target, it ceases to be a good measure. To address this issue, we propose an information-theoretic framework for evaluating data curation methods. We define dataset quality in terms of its informativeness about the true model parameters, formalized using the Blackwell ordering of informativeness. Under this ordering, Blackwell's theorem
    
[^387]: STONet：一种基于神经算子的时空天气预报网络

    STONet: A Neural-Operator-Based Spatio-Temporal Forecasting Network for Weather Prediction

    [https://arxiv.org/abs/2204.08414](https://arxiv.org/abs/2204.08414)

    提出了 STONet，一种基于神经算子的时空天气预报框架，通过图核编码器从不规则观测中学习空间连续表示，并结合算子解码器实现对天气场在连续空间和灵活时间范围上的预测。

    

    天气预报要求模型能够捕捉物理变量在连续空间域上的演化过程，而观测数据可能在空间上不规则分布，且随时间部分缺失。现有的基于图的时空网络能够有效建模不规则采样节点之间的依赖关系，但它们通常在空间上是转导式的：主要拟合预定义位置上的信号，对未见过的空间点的泛化能力有限。此外，时间上不完整的观测进一步要求模型支持对不完整时间序列的灵活预测。为了应对这些挑战，我们提出了 STONet，一个基于神经算子的天气场时空预测框架。STONet 将图核编码器（从不规则观测中学习空间连续的表示）与基于算子的解码器（跨不同时间范围预测未来状态）相结合。

    arXiv:2204.08414v3 Announce Type: replace  Abstract: Weather forecasting requires models to capture the evolution of physical variables over continuous spatial domains, where observations may be irregularly distributed and partially missing over time. Existing graph-based spatio-temporal networks are effective in modeling dependencies among irregularly sampled nodes, but they are often spatially transductive: they mainly fit signals on predefined locations and have limited ability to generalize to unseen spatial points. Moreover, temporally incomplete observations further require models to support flexible forecasting over incomplete time sequences. To address these challenges, we propose STONet, a neural-operator-based spatio-temporal forecasting framework for weather fields. STONet combines a graph-kernel encoder, which learns spatially continuous representations from irregular observations, with an operator-based decoder, which predicts future states across temporal horizons. This d
    
[^388]: PACE: 使用GPT-4进行云事件根本原因分析中的提示和增加以进行校准的置信度估计

    PACE: Prompting and Augmentation for Calibrated Confidence Estimation with GPT-4 in Cloud Incident Root Cause Analysis. (arXiv:2309.05833v1 [cs.CL])

    [http://arxiv.org/abs/2309.05833](http://arxiv.org/abs/2309.05833)

    本文提出了一种通过提示检索增强的大语言模型（LLM）来增强云事件根本原因分析工具中置信度估计的方法。

    

    近年来，IT行业向基于云的平台的转变强调了云事件根本原因分析的重要性，以确保服务的可靠性和维护客户信任。核心问题是有效确定根本原因，由于当代云基础设施的复杂性，这一任务变得具有挑战性。尽管出现了许多用于根本原因识别的基于AI的工具，但它们的适用性仍受到其输出质量不一致的限制。本文介绍了一种通过提示检索增强的大语言模型（LLM）来增强根本原因分析工具中置信度估计的方法。此方法分为两个阶段。首先，模型根据历史事件数据评估自身的置信度，考虑其对证据的评估强度。然后，模型审核由预测器生成的根本原因。然后，优化步骤将这些评估结合起来确定最终的置信度估计。

    In recent years, the transition to cloud-based platforms in the IT sector has emphasized the significance of cloud incident root cause analysis to ensure service reliability and maintain customer trust. Central to this process is the efficient determination of root causes, a task made challenging due to the complex nature of contemporary cloud infrastructures. Despite the proliferation of AI-driven tools for root cause identification, their applicability remains limited by the inconsistent quality of their outputs. This paper introduces a method for enhancing confidence estimation in root cause analysis tools by prompting retrieval-augmented large language models (LLMs). This approach operates in two phases. Initially, the model evaluates its confidence based on historical incident data, considering its assessment of the evidence strength. Subsequently, the model reviews the root cause generated by the predictor. An optimization step then combines these evaluations to determine the fin
    
[^389]: 估计和激励具有隐藏奖励的不完全知识代理

    Estimating and Incentivizing Imperfect-Knowledge Agents with Hidden Rewards. (arXiv:2308.06717v1 [cs.LG])

    [http://arxiv.org/abs/2308.06717](http://arxiv.org/abs/2308.06717)

    本文研究了一个自私学习代理和学习委托人之间的重复对自选游戏，探索如何估计和激励具有隐藏奖励的不完全知识代理。

    

    在实践中，激励提供者（即委托人）通常无法观察受到激励的代理的奖励实现情况，这与许多先前研究过的委托人-代理模型形成了对比。这种信息不对称性使委托人仅通过观察代理的决策就要始终估计代理的未知奖励变得更加困难，当代理需要学习自己的奖励时，这个挑战变得更加困难。这种复杂情况在各种现实场景中被观察到，从可再生能源储存合同到个性化医疗保健激励。因此，它不仅提供了有趣的理论问题，而且具有广泛的实际相关性。本文探讨了一个自私学习代理和学习委托人之间的重复对自选游戏。代理解决多臂老虎机（MAB）问题，以最大化他们预期的奖励和激励。除代理的学习外，委托人还训练了一个并行算法，并面临一个折中情况

    In practice, incentive providers (i.e., principals) often cannot observe the reward realizations of incentivized agents, which is in contrast to many principal-agent models that have been previously studied. This information asymmetry challenges the principal to consistently estimate the agent's unknown rewards by solely watching the agent's decisions, which becomes even more challenging when the agent has to learn its own rewards. This complex setting is observed in various real-life scenarios ranging from renewable energy storage contracts to personalized healthcare incentives. Hence, it offers not only interesting theoretical questions but also wide practical relevance. This paper explores a repeated adverse selection game between a self-interested learning agent and a learning principal. The agent tackles a multi-armed bandit (MAB) problem to maximize their expected reward plus incentive. On top of the agent's learning, the principal trains a parallel algorithm and faces a trade-of
    

