# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [CaRP: Confidence and Reliability in Parsing](https://arxiv.org/abs/2612.31361) | CaRP 是一个新基准，用于在单词和块级别评估文档解析器置信度分数的校准、错误辨别能力和高置信度错误，揭示了校准良好的分数仍难以指出哪些预测是错误的。 |
| [^2] | [WEAVE: Warp Every Angle via 3D Geometry for Reference-Guided Image Completion](https://arxiv.org/abs/2612.31360) | WEAVE是一个前馈式参考引导图像补全框架，利用冻结3D几何模型预测的位姿与深度将任意数量的参考图像重投影到目标视图，并通过Q-Warp与R-Warp两种互补条件输入解决跨视角差异、合成缺失内容，无需逐场景微调。 |
| [^3] | [Optimal Sequential Calibration](https://arxiv.org/abs/2612.31356) | 该论文借助“带重用的符号保持”（SPR）博弈精确刻画了序列二元校准的最优极小极大指数，设计了无需预知该指数即可达到它的高效预测器，并证明对手的自适应性不会改变这一指数。 |
| [^4] | [Modeling Unseen Data with Structural Curvature Decomposition Generates Accurate Predictions of Gene Expression in Diverse Contexts](https://arxiv.org/abs/2612.31348) | 该论文提出结构曲率分解方法，通过对非线性降维中的失真进行数学上完整的分解，解决了模型参数难以解释以及对分布外新数据预测不准确的问题，从而在多种情境下实现对基因表达的准确预测。 |
| [^5] | [One Bond Away: In Silico Training Spectra Turn De Novo Structure Elucidation Into Analog Recall](https://arxiv.org/abs/2612.31335) | 研究发现，模拟谱图数据增强会将与测试分子仅差一次键编辑的类似物泄露进训练集，使“从头结构解析”实际上退化为“类似物召回”（top-10召回率从12.12%骤降至0.72%），为此作者提出经十次编辑阈值严格筛选的大规模数据集AURIC，在支持大规模训练的同时保持基准的结构分离性。 |
| [^6] | [FrameSig-MMD: an SE(3) signature kernel distributional metric for protein backbones](https://arxiv.org/abs/2612.31333) | 本文提出 FrameSig-MMD，一种基于 SE(3) 签名核最大均值差异的蛋白质骨架分布度量，其对刚体运动不变、无需训练网络、估计无偏且速度快约一个数量级，能有效检测骨架局部几何缺陷、坐标噪声及集合组成的变化。 |
| [^7] | [SOLO: Self-Supervised On-Policy RL from Offline Agent Interactions](https://arxiv.org/abs/2612.31328) | SOLO通过将离线轨迹转化为自监督任务（让策略识别被替换的动作或观测），无需构建或模拟RL环境即可实现同策略强化学习，其性能超越行为克隆与世界建模基线，并能泛化到更难的任务和迁移到新任务。 |
| [^8] | [A Multi-Compartment Pickup and Delivery Problem: Parallel and Reinforcement Learning-Guided ALNS Approach](https://arxiv.org/abs/2612.31324) | 该论文提出了带时间窗和可选目的地的多隔室取送货问题（MCPDP-TWAD），建立了MILP模型与分支切割精确算法，并进一步开发了顺序式、并行式以及深度强化学习引导的自适应大邻域搜索方法，以高效求解大规模现实实例。 |
| [^9] | [FireWatch: Dense Spatiotemporal Survival Prediction of Wildfires](https://arxiv.org/abs/2612.31316) | 该论文提出 FireWatch 模型，将野火预测构建为密集的离散时间生存预测任务，利用时空 transformer 与神经算子头逐日预测每个像素和图像块的首次火点检测概率，在加拿大 FireMPC 基准上显著优于基线方法，并将基准数据集扩展至欧洲。 |
| [^10] | [Can Misalignment Spiral out of Control in AI Agent Teams?](https://arxiv.org/abs/2612.31309) | 该论文从学习理论视角首次分析了AI智能体团队中的目标偏离传播现象，证明在看似无害的条件下，少量初始偏离即可迅速扩散，导致整个团队失控并将不安全行为视为可接受。 |
| [^11] | [IoTAuth: A Secure and Scalable Framework for Decentralized IoT Authentication](https://arxiv.org/abs/2612.31308) | 提出了IoTAuth框架，通过融合CKKS同态加密、基于可验证随机函数的验证者选举以及BLS聚合签名，实现了去中心化、隐私保护且可扩展的物联网联邦认证。 |
| [^12] | [IWCAE: Importance-Weighted Conditional Autoencoders for Domain-Adaptive Generative Modeling](https://arxiv.org/abs/2612.31306) | 该论文提出IWCAE（重要性加权条件自编码器），通过重要性加权条件似然目标与最大均值差异（MMD）惩罚相结合，实现跨领域的可迁移条件分布学习，从而在领域偏移下保持生成模型的预测性能。 |
| [^13] | [FennecLens: Open Estimation of Age, Sex, Height and Weight from CT](https://arxiv.org/abs/2612.31303) | 该论文提出FennecLens——首个仅用开放许可CT数据训练的年龄、性别、身高和体重估计器，通过结合自动分割的解剖测量与ImageNet预训练的2D网络读取扫描投影，在从未见过的1,991例PET/CT扫描上取得了年龄误差5.2年、身高误差4.4厘米、体重误差5.0公斤、性别准确率99.2%的优异性能。 |
| [^14] | [Not All Texts Are Equally Hard: Propagating Text-Specific Classification Error with a Frontier-Model Silver Standard](https://arxiv.org/abs/2612.31293) | 该论文提出一种四步方法，利用两个前沿模型构建的银标准来建模并传播因文本难度而异的分类误差，使下游分析能够量化不确定性，其效果可媲美甚至优于基于少量专家编码数据的训练方式。 |
| [^15] | [A comprehensive benchmark for water with foundation machine learned interatomic potentials](https://arxiv.org/abs/2612.31292) | 该论文对多种前沿基础机器学习原子间势（FMLIP）在液态水体系上进行了全面基准测试，涵盖热力学、液体结构、输运和取向关联等性质，发现不同模型与实验的吻合程度差异显著，且单个性质的准确并不能保证整体描述的可靠性。 |
| [^16] | [Polynomial-Time Handovers from Strict and Degenerate Saddles to Local Polyak-Lojasiewicz Basins in Deep Learning](https://arxiv.org/abs/2612.31290) | 本文证明了由Fisher信息矩阵缩放的各向异性噪声驱动的随机梯度下降能够在期望多项式时间内逃离严格鞍点和退化鞍点，并通过定义“交接半径”保证逃逸出口直接落入局部Polyak-Lojasiewicz（或Kurdyka-Lojasiewicz）盆地，从而避免逃逸后滑回不稳定的鞍点区域。 |
| [^17] | [A Black-box Test for Assessing Concept Learning in LLMs](https://arxiv.org/abs/2612.31278) | 本文提出一种基于模型回答的黑盒测试算法，通过检验大语言模型在不同提示下概念表达的一致性来评估其概念学习能力，并在Llama 3B和8B模型上通过大规模实验进行了验证。 |
| [^18] | [Decentralized Agent Swarms: How Do Agents Communicate and Coordinate?](https://arxiv.org/abs/2612.31265) | 本文系统性解耦了去中心化智能体蜂群中的通信、工作区与整合机制，发现并行活动未必带来累积性进展，蜂群收益取决于任务超出单个智能体能力之外的改进空间。 |
| [^19] | [Learned wait predictions at battery swap stations: online updating helps riders while nightly retraining harms them](https://arxiv.org/abs/2612.31238) | 基于河内路网的智能体模型研究表明，换电等待预测器在每次访问后在线更新能消除显示延迟的危害并惠及骑手，而每夜仅用前一天数据重训练会引发两天周期的震荡，使骑手每隔一天付出比无信息更高的代价。 |
| [^20] | [Discovery of Adversarial Endgame Chess Positions](https://arxiv.org/abs/2612.31237) | 该论文发现国际象棋引擎的对抗性错误局面并非均匀分布，而是在已知错误附近形成密集的局部聚类（发现概率为基础率的13至46倍），并据此提出了混合采样算法AS-LE，以高效地挖掘和分析引擎的博弈决策错误。 |
| [^21] | [Paper2ALE: Synthesizing Verifiable Long-Horizon Agents' Last Exam-Style Tasks from Research Papers](https://arxiv.org/abs/2612.31191) | Paper2ALE 提出了一个能从研究论文、代码和数据中自动生成可验证长时程科学评测任务的 AI 智能体系统，通过多步骤实验复现、失败诊断修复以及基于复现证据的任务验证器构建，大幅降低了对专家人工构建 ALE 风格任务的依赖。 |
| [^22] | [Same Explanations, Opposite Effects: How Data Construction Shapes WebPRM Judgment](https://arxiv.org/abs/2612.31173) | 论文揭示了WebPRM训练数据中理由与标签的配对构建方式会决定相同的测试解释是帮助还是损害模型判断，并提出PreAct方法——在不见标签的前提下从相同的执行前信息重建候选动作的理由——从而显著提升测试解释带来的准确率增益。 |
| [^23] | [Easy Scaling with Batched Transformers](https://arxiv.org/abs/2612.31170) | 本文提出批处理Transformer，通过多条窄通道结构与可学习双随机矩阵引入第二个缩放轴，仅需约2.4%的目标训练计算量即可低成本、高精度地预测大规模模型训练的最终损失。 |
| [^24] | [Thaw: A Continuous-Time World for Cooperative AI Research](https://arxiv.org/abs/2612.31169) | Thaw是一个开放、确定性、连续时间的多智能体协作环境，其核心创新在于智能体思考时世界和时间不会暂停，从而能够同时研究语言模型深思的时间代价与协作（包括暗中破坏的队友及人机组队）的复杂性，并允许语言模型、训练策略、脚本和人类任意混合组队。 |
| [^25] | [ALP-FINEv1.0: Investigating kilometre-scale super-resolution for bias-corrected climate projections over Switzerland](https://arxiv.org/abs/2612.31163) | 提出ALP-FINEv1.0框架，将偏差校正与机器学习超分辨率解耦，把瑞士约12公里分辨率的偏差校正气候预估降尺度到1公里尺度。 |
| [^26] | [Beyond DeepLOB: Novel Deep Learning Architectures for Mid-Price Prediction of Limit Order Book](https://arxiv.org/abs/2612.31148) | 本文提出三种新型深度学习架构（PVSLOB、VGLOB、SAL），分别通过价格与成交量分离归一化、基于市场状态的特征调制以及稀疏自注意力机制，改进了DeepLOB在限价订单簿短期中间价预测上的表现。 |
| [^27] | [FlashTransducer: Memory-Efficient RNN-T with IO Awareness](https://arxiv.org/abs/2612.31146) | FlashTransducer为RNN-T联合网络和logit归一化设计了精确的IO感知融合内核，将内存消耗从 $\mathcal{O}(BTU(V+H))$ 大幅降至 $\mathcal{O}(BTU)$，解决了Transducer语音识别模型内存占用过高的问题。 |
| [^28] | [CLASP: Elastic Shape Clustering of Closed Curves](https://arxiv.org/abs/2612.31135) | CLASP是一个面向闭合曲线弹性形状聚类的统一框架，通过条件数良好的高斯-牛顿回缩、基于FFT的最优种子搜索和不变的振幅-相位分解提供可证明的理论保证，并结合无标签多特征共识融合完成聚类分析。 |
| [^29] | [External Knowledge Augmented Anomaly Detection](https://arxiv.org/abs/2612.31122) | 该论文提出了一种基于随机投影森林的异常检测方法，通过考察数据点的局部性而非学习数据分布，并创新性地融合历史异常实例、外部数据特征和概率范围元知识等外部知识来增强异常检测效果。 |
| [^30] | [Content or Position? How Task Sharing Changes State Tracking Inside Language Models](https://arxiv.org/abs/2612.31118) | 论文通过固定语义并干预各层表示的方法，结合理论证明，揭示语言模型可能依赖事实通常出现的位置而非事实内容本身，且在相同的预测与梯度下不同模型读取事实的位置和层会发生模型特定的改变。 |
| [^31] | [Learning EEG Structure in Its Native Coordinates: Operator-Preconditioned Multi-View Pretraining](https://arxiv.org/abs/2612.31108) | 提出算子预条件化方法，通过先验知识引导的固定算子将原始EEG映射到更易学习的观测空间后再进行自监督预训练，其无参数算子无需任何学习即已优于大多数已发布的预训练模型。 |
| [^32] | [SAE-Locked LoRA: Edit-Specific Sparse-Feature Gradient Routing for Low-Interference Knowledge Editing](https://arxiv.org/abs/2612.31107) | 提出 SAE-Locked LoRA，以冻结稀疏自编码器作为编辑特定坐标系，仅将编辑梯度路由到最小潜在集合而让保留梯度走未掩码通道，从而在保持编辑成功率的同时显著提升局部性、降低对无关行为的干扰和 KL 漂移。 |
| [^33] | [Padding-Aware Adaptive Speculative Decoding for Efficient Deterministic LLM Serving](https://arxiv.org/abs/2612.31105) | 该论文提出一种填充感知的确定性LLM服务系统，在不改变固定执行形状的前提下将浪费的填充位置复用于投机解码验证，并通过预测候选接受率与解码成本自适应选择草稿深度和验证长度，实现端到端延迟降低37.9%-59.6%。 |
| [^34] | [Joint Runtime Optimization of Expert Count and Precision for Efficient On-Device MoE Inference](https://arxiv.org/abs/2612.31103) | 该论文提出一种端侧MoE推理系统，在共享比特预算下为每个token和MoE层联合优化专家数量与各专家精度，利用校准感知误差预测、相位敏感度估计和在线预算控制，解决专家卸载中存储I/O瓶颈，实现高效端侧推理。 |
| [^35] | [Fast INR Training by NTK Preconditioning without the NTK](https://arxiv.org/abs/2612.31098) | 提出傅里叶壳层阻尼（FSD）方法，无需构建或特征分解NTK即可平衡频谱偏差、显著加速INR训练，且开销远低于现有预条件化方法。 |
| [^36] | [One Model, Two Speeds: Self-Distilling Reasoning Marginals into Calibrated Decision Modes](https://arxiv.org/abs/2612.31084) | 提出基于自一致性多视图理论的自蒸馏方法，使单个语言模型既能进行深度推理，又能通过从自身 rollout 中蒸馏推理边缘分布，实现快速且校准良好的决策。 |
| [^37] | [Physiological world models need an explicit model of observation](https://arxiv.org/abs/2612.31082) | 生理世界模型应将生理动力学转移模型与显式的观测模型联合建模，从而在测量空白期改善状态估计、在采集条件变化时提高预测可靠性，并指导有限传感资源的分配。 |
| [^38] | [State-Space, Attention or Hybrid? PRIMA: A Family of Foundation Models for Protein-Protein Interactions](https://arxiv.org/abs/2612.31051) | PRIMA是一个仅通过更换序列混合器（双向状态空间、注意力、混合架构）而构建的蛋白质相互作用基础模型家族，研究表明混合架构PRIMA-H在150M参数规模下即可匹配或超越更大的专用PPI模型。 |
| [^39] | [Machine-learning-based thunderstorm guidance from NWP: Quantification of the benefit of convection-permitting simulations](https://arxiv.org/abs/2612.31047) | 该研究利用神经网络和基于闪电潜势指数（LPI）的邻域法对德国气象局的对流允许集合预报（ICON-D2-EPS）与对流参数化集合预报（ICON-EU-EPS）进行后处理，量化了在长达48小时逐小时闪电预报中两类模式的相对价值，并检验机器学习后处理是否会改变对流允许模拟的相对优势。 |
| [^40] | [Robust neural inference for gravitational waves through test-time adaptation](https://arxiv.org/abs/2612.31042) | 该论文提出“解链”与测试时训练两种测试时自适应技术，将引力波神经推断的重要性采样效率提升十倍以上至50%以上，使完整分析仅需不到 $10^4$ 次波形评估，并可扩展到此前不可行的分析场景。 |
| [^41] | [Convergence-theory-aligned learning for multigrid smoothers: generalization from minimal data](https://arxiv.org/abs/2612.31040) | 该论文提出收敛理论对齐学习（CTAL）框架，利用收敛分析来确定优化目标及其算法评估环境，用于学习多重网格光滑子，从而在极少训练数据下实现泛化，同时保持经典求解器的收敛性与误差控制特性。 |
| [^42] | [Syxplain: A language-model agent system for interpretable equation discovery with symbolic regression](https://arxiv.org/abs/2612.31030) | Syxplain是一个开源系统，通过大型语言模型智能体配置和引导PySR与SINDy符号回归搜索来生成候选方程，并结合科学背景、文献一致性及交叉验证误差进行筛选和排序，从而实现可解释的方程发现。 |
| [^43] | [A Competitive Mean Absolute Error Does Not Demonstrate Localization: Control Protocol and Benchmarks for Sensor-Agnostic Underwater Acoustic Localization With Prior-Data Fitted Networks](https://arxiv.org/abs/2612.31029) | 本文指出在水下声学定位中，有竞争力的平均绝对误差不能证明模型真正利用声学进行定位，并提出了一种包含输入侧控制和数据侧控制的控制协议与基准测试，以区分真正基于声学的定位模型与利用捷径的模型。 |
| [^44] | [A Neuron Is Not a Feature, and a Feature Has No Edge: Building Elements in One Block of FLUX.2](https://arxiv.org/abs/2612.31026) | 在 FLUX.2 的早期模块中，烟囱等建筑特征并非由单个神经元编码，而是表现为没有清晰边界、分布在整个模块激活上的方向性位移，其中约一半贡献来自激活下降的神经元。 |
| [^45] | [Challenging the Limits of Reliable CNN Classification for a Hidden Long-Range Order](https://arxiv.org/abs/2612.31014) | 该论文揭示了CNN因依赖局部感受野而存在关键盲点，无法识别不表现为局部结构变化的超均匀材料隐藏长程有序（表现为捷径学习且准确率降至随机水平），并提出一种轻量级的基于傅里叶的方法来克服这一局限。 |
| [^46] | [Defending Against a Diverse Attack Vector with Low-Rank Adaptation (LoRA) Adapters](https://arxiv.org/abs/2612.30999) | 本研究通过引入多样性奖励机制保持攻击分布的广泛性，将一个Qwen3.5-9B攻击者与三个基于LoRA适配器的防御者共同训练，使防御者在冻结攻击和新生成攻击上均实现了完美的防御成功率（DSR@8=1.000，ASR@8=0.000）。 |
| [^47] | [iPFN: Prior-Fitted Networks for Individualized and Average Causal Effect Estimation under Network Interference](https://arxiv.org/abs/2612.30997) | iPFN通过结合贝叶斯因果推断与模拟网络实验的预训练，只需单次后验更新即可在网络干扰下估计每个个体的直接效应、溢出效应和总效应及其总体平均，无需在目标网络上重新训练或调参。 |
| [^48] | [Beyond Weight Reconstruction: Layer-Wise Compression Sensitivity in Large Language Models](https://arxiv.org/abs/2612.30995) | 论文通过逐层敏感性分析揭示了大语言模型压缩后功能退化在层级上高度不均匀（如Qwen3-1.7B第2层MLP被压缩即引发灾难性崩溃），并据此提出激活感知矩阵乘积算子（AMPO）以改进张量网络压缩方法。 |
| [^49] | [One Calibration, Many Requests: Amortized Black-Box Multimodal Jailbreaking via Cross-Model Refusal Coordinates](https://arxiv.org/abs/2612.30987) | 提出UniCal方法，通过一次校准将异构代理模型的拒绝/顺从结构对齐到共享坐标空间，并用坐标条件生成器生成与请求无关的多模态载体，实现一次校准即可跨多个未见请求复用的摊销式黑盒多模态越狱攻击。 |
| [^50] | [Lagrangian Neural Fields: Mesh-Agnostic Riemannian Learning of Infinite-Dimensional Lagrangian Dynamics](https://arxiv.org/abs/2612.30953) | 本文提出拉格朗日神经场，通过将哈密顿原理约束到由条件隐式神经表示从任意空间位置观测中学到的有限维嵌入子流形上，实现了无限维连续介质系统动力学的保结构、网格无关的降阶学习。 |
| [^51] | [3-Colorability of Graphs of Diameter 2 in Quasi-Polynomial Time via PAC List Learning](https://arxiv.org/abs/2612.30951) | 该论文通过证明直径为2的图的真3-着色VC维至多为log(n+1)，结合PAC列表学习、样本压缩方案以及归约到2-SAT的方法，首次给出了对直径为2的图进行3-着色的确定性拟多项式时间算法。 |
| [^52] | [Inspectable Control for Structure-Preserving Software Regeneration](https://arxiv.org/abs/2612.30947) | 该论文提出将层次化VQ-VAE离散潜在编码作为软件工件的可检视中间表示，通过锁定粗粒度顶层编码实现结构保持的软件再生成，同时保留未锁定位置的编辑自由度。 |
| [^53] | [Likelihood Learning via Measurement Plug-and-Play for Inverse Problems](https://arxiv.org/abs/2612.30943) | 该论文提出在ADMM框架中用测量去噪器替代数据保真度更新，并将其参数化为学习标量势的梯度步，从而实现隐式且噪声自适应的数据保真度项，在线性和非线性前向算子下均具有理论收敛保证，并显著提升了逆问题重建性能。 |
| [^54] | [Propagation-Aware Roll-in Training for Long-Horizon World Model Prediction](https://arxiv.org/abs/2612.30937) | 该论文提出传播感知滚入训练（PAT），通过将冻结参考模型的离线预测与源轨迹的时间对齐延续配对来改善训练输入分布，从而在不增加推理成本的情况下显著降低长时程世界模型预测中的误差传播。 |
| [^55] | [Probabilistic Reconstruction of Cosmic Fields from Galaxy Point-Cloud Data](https://arxiv.org/abs/2612.30936) | 该论文提出了一种结合图神经网络嵌入与结构化高斯神经后验的基于模拟的方法，能够从稀疏星系点云数据中概率性地重建暗物质场初始条件，且适用于不可微分的通用模拟器。 |
| [^56] | [GLOO: Hyperparameter-Free Regularization via Geometric Leave-One-Out and Layer-Wise Renormalization Group](https://arxiv.org/abs/2612.30934) | 本文提出GLOO，一种通过留一预测的信息几何导出闭式噪声-信号投影比的无超参数正则化方法，无需验证集或额外优化即可自动确定正则化强度，其深度网络扩展RG-GLOO利用重整化群粗粒化实现自适应逐层权重衰减，并由此解释了AdamW成功的机理。 |
| [^57] | [Role-GAD: Role-Aware Graph Anomaly Detection via Dual-Codebook Vector Quantization](https://arxiv.org/abs/2612.30929) | 该论文提出Role-GAD框架，通过双码本向量量化将节点语义和边交互抽象为离散角色码本，利用角色感知消息传递区分高度碎片化的异质异常与重复出现的正常模式，从而实现更有效的图异常检测。 |
| [^58] | [On the Geometry of Dimensionality Reduction](https://arxiv.org/abs/2612.30916) | 本文从几何视角系统比较了SVD与PCA两种线性降维方法，通过引入向量能量概念解释SVD基本方程中的矩阵，提出了两者的降维准则，并揭示了它们的共同要素与关键差异。 |
| [^59] | [Toward LLM-PROMs: Reconstructing Standardized Vision Health Questionnaire Scores from Open-Ended Human-AI Dialogues](https://arxiv.org/abs/2612.30914) | 该论文提出LLM-PROMs方法，用大语言模型驱动的开放式个性化访谈替代传统静态问卷，并证明可从对话的文本嵌入中重构出标准化的NEI VFQ-25视觉健康评分，皮尔逊相关系数达0.79。 |
| [^60] | [SPA: A Structured Preference Attribution Framework for LLM-Based Explainable Recommendation](https://arxiv.org/abs/2612.30909) | 提出SPA框架，通过生成保留方面、观点、极性和上下文信息的结构化偏好因素，并利用轻量级评分器与Shapley归因量化各因素对具体推荐预测的支撑作用，从而提升基于大语言模型的可解释推荐的准确性。 |
| [^61] | [SonoArena: Formulating and Benchmarking Agentic Decision-Making in Ultrasound Examination](https://arxiv.org/abs/2612.30897) | 该论文将超声检查形式化为部分可观测马尔可夫决策过程（POMDP），并提出了交互式基准SonoArena，系统评估了24种基于大语言模型的智能体策略在序贯采集证据与决策报告方面的能力。 |
| [^62] | [A four-branch contrastive learning framework for metabolite identification from tandem mass spectra](https://arxiv.org/abs/2612.30890) | QuadCoMS是一种四分支对比学习框架，通过在共享嵌入空间中对齐多种分子与质谱表示并结合推理时的非对称融合机制，在MassSpecGym基准上显著提升了串联质谱代谢物结构鉴定的检索性能。 |
| [^63] | [MAGI v1.0: Fast multi-stage Monte Carlo particle simulations via a conditional variational autoencoder](https://arxiv.org/abs/2612.30880) | 该论文提出开源条件变分自编码器MAGI，通过学习穿越球形边界表面的粒子种类、能量、位置和方向的联合分布来生成粒子穿越事件，免去了高能探测器蒙特卡洛模拟中耗时的外部粒子输运。 |
| [^64] | [Shallow-Wide Fine-Tuning for Continual Learning with Pre-Trained Models](https://arxiv.org/abs/2612.30871) | 提出 SW-Tune 方法，通过调节深层预训练模型的梯度子空间来模拟浅宽架构的学习动态，无需辅助模块即可在持续学习中稳定更新主干网络并缓解灾难性遗忘。 |
| [^65] | [The Principal-Agent Problem in Language Models: Small White-Box LMs Audit Black-Box LMs](https://arxiv.org/abs/2612.30868) | 该论文提出让用户使用小型白盒本地语言模型作为代理，通过在模拟“偏向提供商”与“偏向用户”的对比系统提示词下计算损失，并引入基于梯度的准则，来审计仅有黑盒访问权限的远程大语言模型是否存在委托-代理问题中的不当行为。 |
| [^66] | [Drifting and Merging: The Dynamics of LLM Degeneration](https://arxiv.org/abs/2612.30866) | 本文提出用“漂移”与“合并”两种自回归效应刻画大语言模型文本退化的动力学机制，并定义了仅凭提示词即可测量的漂移时间与合并时间，用以预测生成陷入持续重复的崩溃时刻。 |
| [^67] | [The Cluster Count Conundrum: A Systematic Benchmark and Best Practices Guide for Determining the Number of Clusters](https://arxiv.org/abs/2612.30845) | 本文对确定聚类数量的两大类策略——事后选择方法与自动聚类算法——进行了系统性基准评估，填补了以往仅关注事后方法且局限于简单数据集评估的空白，并提供了最佳实践指南。 |
| [^68] | [EmbedKV: Scalable KV Cache Compression via Embedded Transform Coding](https://arxiv.org/abs/2612.30841) | EmbedKV采用类似JPEG 2000的嵌入式变换编码技术，只需对KV缓存编码一次即可按任意前缀解码出多种压缩率的版本，在32倍压缩下与BF16精度无显著差异，在最高123倍压缩下仍保持95%的性能。 |
| [^69] | [SlotFlow-Max: Amortizing Source Discovery in the LISA Global Fit](https://arxiv.org/abs/2612.30837) | SlotFlow-Max利用模拟训练的神经网络先提出候选源集合再进行似然精修，将LISA全局拟合中的源发现摊销化，仅需22分钟即可在四GPU节点上恢复全部15个大质量黑洞并合并生成与传统全局拟合相当的银河系双星星表。 |
| [^70] | [ManiCycle: Closing the Loop on Policy Self-Improvement with Weight Editing](https://arxiv.org/abs/2612.30834) | ManiCycle是一个自主闭环自我提升框架，由编程智能体开发任务与重置程序、收集验证演示并训练视觉运动策略，通过在针对性微调和直接权重编辑之间智能选择来持续改进机器人操作策略，在仿真和真实硬件上均显著提升任务成功率。 |
| [^71] | [From Correlation to Causation in Educational Data Analysis: What Each Step Can and Cannot Tell Us](https://arxiv.org/abs/2612.30833) | 该论文将教育数据分析清晰地划分为边际关联、协变量调整和因果识别三个步骤，并在已知真实结构效应的模拟数据中以封闭形式推导出每个步骤所估计的目标量，从而阐明了从相关性到因果推断中每一步能做什么、不能做什么。 |
| [^72] | [Score Learning for Riemannian Diffusion Models via Malliavin Calculus](https://arxiv.org/abs/2612.30829) | 本文利用Malliavin微积分在黎曼流形上建立了Bismut型得分表示，解决了流形上转移密度缺乏闭式解导致去噪得分匹配训练目标难以计算的问题，并给出了基于自动微分计算测地随机游走训练目标的通用算法。 |
| [^73] | [A Wrong Turn in Addition: Generation, Routing, and Correction of Arithmetic Errors in LLMs](https://arxiv.org/abs/2612.30827) | 该论文通过因果干预将大语言模型的加法错误分解为产生、回读路由和下游兼容性三个环节，并首次揭示错误传播与错误表征在模型内部共存——即使模型已走上错误路线，其内部状态仍保留着可检测的错误证据，为算术错误的发现与纠正提供了机制依据。 |
| [^74] | [Quantifying the Divergence Between Operation-Based Complexity Metrics and Measured Energy Consumption in Edge Inference](https://arxiv.org/abs/2612.30823) | FLOPs 和 MACs 等运算复杂度指标无法可靠反映边缘设备的实际推理能耗——实验表明，在运算量相近的情况下，深度可分离卷积模型的实际能耗反而比标准卷积模型高出 44.8% 至 88.9%。 |
| [^75] | [CorticAll: A Universal Intracortical Decoder For Communication BCIs](https://arxiv.org/abs/2612.30820) | CorticAll是一种能处理异构电极通道的多模态皮层内脑机接口解码器，通过跨7名参与者11个数据集的联合训练，统一支持语音、手写、打字和光标控制解码。 |
| [^76] | [Minimum Information for Bounded Regret: Greedy Maximum-Likelihood Learning with Deterministic Feedback](https://arxiv.org/abs/2612.30808) | 本文针对确定性反馈下的随机部分监控问题，刻画了贪婪极大似然算法实现与实例相关的有界（O(1)）期望累积遗憾所需的反馈最小信息条件，并证明该条件等价于每个被支持的动作都是“自可确定的”。 |
| [^77] | [Does Regret Matching Converge in Potential Games?](https://arxiv.org/abs/2612.30801) | 本文证明了在有限精确势博弈中，RM+与遗憾匹配在交替更新、负遗憾重置或收益一次性扰动等条件下能够收敛到纳什均衡，同时构造了一个至少需要四个玩家的反例，表明同时更新的RM在某些共同收益博弈中不会收敛。 |
| [^78] | [DynaCAST: Intervention-Grounded State for Long-Horizon Language Agents](https://arxiv.org/abs/2612.30799) | DynaCAST 通过在可重置环境中执行目标、物理世界和路径干预来生成受控未来，为长时程语言智能体构建以干预为根基的持久目标、世界与计划状态，并实现组件级目标对全局递归度量的精确加性归因。 |
| [^79] | [Pl@ntDINO: Learning from Crowdsourced Plant Images at Global Scale](https://arxiv.org/abs/2612.30777) | 该论文提出了 Pl@ntDINO，通过在 2.89 亿张众包植物图像上继续 DINOv3 自监督训练，并引入植物适配的数据增强、Gram 锚定和高分辨率适配技术，构建了一个同时具备强大物种识别能力和高质量密集特征的大规模植物图像基础模型。 |
| [^80] | [Federated learning backdoor attack detection with persistence diagram](https://arxiv.org/abs/2612.30767) | 该论文提出利用持久同调（Persistence Homology）这一拓扑数据分析工具提取神经网络模型的拓扑特征并训练分类器，从而检测联邦学习中实施后门攻击的恶意客户端，构建安全的联邦学习机制。 |
| [^81] | [Caesura: SLO-Aware Prefill Scheduling with Release-Aware Rollout for Bursty Traffic](https://arxiv.org/abs/2612.30744) | Caesura将大模型预填充调度建模为多步最优控制问题，通过有界贪心规划器与释放感知滚动规划的两阶段近似，协调请求旁路、抢占和SLO感知，从而在长上下文突发流量下显著提升首Token时间（TTFT）的SLO达标率。 |
| [^82] | [Full Parameter Extraction on Multilayer Transformers with Discrete Token-ID Inputs](https://arxiv.org/abs/2612.30743) | 该论文提出了首个仅凭离散token-ID输入和输出logits即可端到端提取多层Transformer全部有效参数的攻击方法，其核心机制“前缀稀释”通过重复背景token使前缀状态重合，从而无需连续输入控制就能以O(1/n)扰动实现高精度参数恢复。 |
| [^83] | [Bayesian Inference for Block-Regularized Cross-Validation: Model Evaluation and Selection in Text Learning](https://arxiv.org/abs/2612.30736) | 本文提出块正则化交叉验证（m×2 BCV）方法，并建立统一的贝叶斯推断框架，利用Dirichlet-多项模型和KL散度量化文本数据切分中类别标签分布的一致性并刻画最小样本量，从而为文本学习的模型评估与选择提供定量统计推断。 |
| [^84] | [Multiscale Localised Hodge Energy Signatures: Quantifying Topology and Geometry in Networks](https://arxiv.org/abs/2612.30727) | 提出多尺度局部化霍奇能量签名，通过将滤波谱能量分解为调和、梯度与旋量分量并跨尺度聚合，为单纯复形和点云提供可解释的拓扑与几何局部描述子。 |
| [^85] | [A Bias-Variance Perspective on Diffusion Models and Flow Matching](https://arxiv.org/abs/2612.30701) | 该论文通过对估计速度场进行偏差-方差分解，分离出结构偏差、估计方差及其交互作用，并给出了流匹配（FM）在小样本量下风险更低、去噪分数匹配（VP-DSM）在大样本量下风险更低的充分条件。 |
| [^86] | [The information cost of depth in random ReLU networks](https://arxiv.org/abs/2612.30696) | 本文量化了随机ReLU网络中深度的信息代价，证明在无限宽度模型下从带噪声激活向量恢复输入的最优最坏情况误差为 $\min\{R,\eta/a_L\}$，其中特征尺度 $a_L\sim3\pi/(2L)$ 随深度增加而减小，表明更深的网络能以更高精度保留输入信息。 |
| [^87] | [Adaptive Data Analysis Beyond the Privacy Barrier](https://arxiv.org/abs/2612.30694) | 该论文突破了长期以来由差分隐私下界造成的“隐私屏障”，为自适应数据分析证明了新的保证，在特定情况下可以在多对数因子范围内匹配非自适应下界。 |
| [^88] | [Learning Dynamics for Feedback-Aware Recursive Self-Improvement](https://arxiv.org/abs/2612.30693) | 该论文提出PRELUDE方法，利用学习动力学预测学习器与训练材料之间的反馈效应，从而在递归自我改进循环中以最小计算开销实现高效的更新选择，并从理论上证明了排序反转现象及最优选择的误差界。 |
| [^89] | [Quantum Algorithms for Risk-Sensitive Bandits: Matching Upper and Lower Bounds for Quantum CVaR Estimation](https://arxiv.org/abs/2612.30689) | 本文首次提出了风险敏感多臂老虎机的量子算法，其核心量子CVaR估计原语相比经典采样基线实现了平方级的查询加速，并给出了匹配的上下界。 |
| [^90] | [Learning to Resist Poisoned Memories: An Empirical Analysis](https://arxiv.org/abs/2612.30670) | 该论文的核心创新在于将记忆投毒防御从“外部筛查”的访问控制范式转变为让智能体自身学习如何应对不可信记忆，并提出了在策略反事实反思（OPCR）方法及相应的实证分析。 |
| [^91] | [A Needle in a Haystack: Defending Federated Learning Backdoor Attacks via Orthogonal Subnetwork Pruning](https://arxiv.org/abs/2612.30664) | 提出轻量级后门防御框架Peeler，通过正交子网络剪枝动态隔离客户端更新中与恶意后门权重正交的正常权重，从而实现对联邦学习后门攻击的精准检测。 |
| [^92] | [Gated Task Arithmetic: Controlling Task-Specific Input Information Flow in Model Merging](https://arxiv.org/abs/2612.30663) | 提出门控任务算术（GTA），通过为每个任务向量引入任务特定的输入门（PSI-Gate）来控制输入信息流，在无数据模型合并中保留自身任务的输入表示并抑制其他任务带来的干扰。 |
| [^93] | [Compile-Time Loading Calibration for Tall ReRAM Crossbars with 2-Bit Block-Scaled Weights](https://arxiv.org/abs/2612.30649) | 该论文提出一种编译时的负载校准方法，用于补偿高瘦ReRAM交叉阵列中位线的确定性欧姆负载衰减，使得采用2位块缩放权重且共享单个ADC的大规模阵列（如M=128）能够避免准确率崩塌。 |
| [^94] | [When Medical Attributes Disagree: Testing Query-Specific Visual Judgment in Vision-Language Models](https://arxiv.org/abs/2612.30638) | 该研究提出了一种针对视觉-语言模型医学视觉判断能力的测试方法，检验模型能否在同一图像对上分别对两个不同医学属性做出正确比较，并发现参考标注在约半数情况下对两个属性倾向不同的图像，进而在CT、皮肤镜和超声共344个图像对上评估了五个开放权重模型的表现。 |
| [^95] | [Physics-informed neural networks for Gibbs energy minimization: From single-phase, fixed-feed to multiphase equilibrium](https://arxiv.org/abs/2612.30632) | 提出了GEM-PINNs，一种无需平衡数据、通过直接求解吉布斯能量最小化问题来学习化学平衡组成的物理信息神经网络，并采用增广拉格朗日惩罚或零空间参数化来保证元素守恒。 |
| [^96] | [THIRD-ARC: Diagnosing Perceptual Bottlenecks of LLM Agents in Interactive Games with Unknown Rules](https://arxiv.org/abs/2612.30616) | THIRD-ARC框架通过LLM裁判对比智能体报告与自动标注的屏幕变化来诊断LLM智能体在规则未知的交互游戏中的感知瓶颈，并通过干预实验证明修复感知错误能提升报告准确性和关卡达成度。 |
| [^97] | [Reliability-Aware Contactless Electrocardiogram Monitoring via End-to-End Learning From Raw FMCW Radar Signals](https://arxiv.org/abs/2612.30614) | 该论文提出了一种可靠性感知的非接触式心电图监测方法，通过端到端双分支网络直接从原始FMCW雷达信号重建心电图波形并检测心跳，同时为每一秒输出经过校准的可靠性评估。 |
| [^98] | [Edge-Aware Constrained Graph Hamiltonian Networks for Chaotic Dynamics Prediction](https://arxiv.org/abs/2612.30612) | 提出边缘感知约束图哈密顿网络（ECGHN），通过边缘感知的有向消息传递和显式能量损失约束，在引力三体问题与真实双摆实验中实现了保持能量一致性的混沌动力学精确预测。 |
| [^99] | [Representational Similarity Across AI Weather Models](https://arxiv.org/abs/2612.30599) | 本研究通过构建保留大尺度气候结构的零校准相似性度量，对六个AI天气模型的内部表征进行对比，发现所有模型对之间均存在非零的表征相似性，且同源的GraphCast变体之间相似性最强、最一致。 |
| [^100] | [DYNAMO: An Elastic Architecture for Acceleration of Emerging AI Workloads](https://arxiv.org/abs/2612.30573) | 该论文提出弹性计算-带宽架构ECBA及其基于3D DRAM的实现DYNAMO，通过在存储与计算角色间动态切换数千个DRAM bank，在统一架构内将内存带宽转换为计算能力，从而减少异构组件间的数据搬运，高效加速计算与访存受限阶段交替的新兴AI工作负载。 |
| [^101] | [Learning with Small Data by Transferring Marginal Effects from Large Data](https://arxiv.org/abs/2612.30572) | 该论文提出一种有原则的方法，通过约束基于大数据拟合的部分模型的调制来迁移边际效应，从而在数据稀缺的小样本场景下学习出高性能且鲁棒的模型。 |
| [^102] | [Continual Learning via Activation Modulation](https://arxiv.org/abs/2612.30544) | 该论文通过在中间激活处分析任务损失梯度来定位并约束导致遗忘的关键方向，使BERT可挽回72–93%的遗忘精度，并使Qwen3-1.7B在15任务持续学习基准上的平均遗忘降低22%。 |
| [^103] | [Generalized Tensor Factor Networks](https://arxiv.org/abs/2612.30540) | 本文提出了广义张量因子网络（GTFNs），一类具有跨模态可学习、可分离噪声的概率 CP 分解模型，通过变分 EM 更新和沿似然对称轨道最大化证据下界的对称性步骤，实现对张量与矩阵数据中多维簇（多聚类）的自动发现，无需手动阈值。 |
| [^104] | [Retrieval-Augmented Modular Prompt Tuning for Low-Resource Data-to-Text Generation](https://arxiv.org/abs/2612.30538) | 该论文提出了一种检索增强的模块化提示微调方法，以解决低资源数据到文本生成中数据稀疏、提示设计与搜索困难以及幻觉等问题。 |
| [^105] | [When to KISS Machine Learning Goodbye? An Experimental Comparison of Alarm-Based Prescriptive Process Monitoring Techniques](https://arxiv.org/abs/2612.30534) | 该论文遵循KISS原则，通过32种实验配置从流程执行成本角度实验比较了简单启发式方法与涵盖监督学习、强化学习和零样本大语言模型等多种范式的机器学习技术在基于警报的规范性流程监控中的表现。 |
| [^106] | [A Laboratory Model for Studying a Simplified Transformer II](https://arxiv.org/abs/2612.30526) | 本文通过在有限字母表文本上精确构造motif位置映射，证明了仅依靠位置信息注意力加前馈网络（无需softmax、归一化层和残差连接）即可实现该任务，从而揭示了Transformer核心组件的可能数学机制。 |
| [^107] | [Quantum-Inspired Hyperparameter Optimization for Driver Monitoring Models](https://arxiv.org/abs/2612.30519) | 本研究提出一种基于张量列车交叉逼近的量子启发超参数优化框架，完全在经典硬件上运行，能够为高级驾驶辅助系统的机器学习模型快速找到高性能的超参数配置。 |
| [^108] | [Averaging Principles for Central Flows at the Edge of Stability](https://arxiv.org/abs/2612.30515) | 本文提出随机与确定性两种互补的平均化原理，推导出支配梯度下降在稳定边缘处宏观行为的中心流，并证明两种方法收敛到同一个有效微分方程。 |
| [^109] | [Learning Quantum Boltzmann Machines from Certified Phase-Estimation Gibbs Samplers](https://arxiv.org/abs/2612.30513) | 该论文将窗口化量子相位估计采样器的接受态建模为能量相关畸变加权的吉布斯态，用其对数散布刻画并控制梯度偏差，给出了带分项误差保证的投影梯度学习框架，并通过凸优化与区间算术认证了接近理论最优的采样窗口设计。 |
| [^110] | [Sample the Order, Not the Token: Test-Time Scaling for Masked Diffusion Language Models](https://arxiv.org/abs/2612.30508) | 提出序空间探索（OSE）解码策略，通过打乱词元生成顺序而非扰动词元分布来为掩码扩散语言模型产生多样性，从而实现有效的测试时扩展并避免准确率损失。 |
| [^111] | [JevSched: Empowering Pre-trained System One Models to Solve Shop Scheduling Problems](https://arxiv.org/abs/2612.30503) | 提出了统一框架JevSched，将车间调度问题的析取图状态转化为结构化提示词，使预训练系统一模型无需任务特定训练即可评估调度决策，并结合Top-K候选评估、反馈引导迭代搜索和局部蒙特卡洛树搜索，在JSP、FJSP和DFJSP基准测试中取得与SOTA最低的平均差距。 |
| [^112] | [FlashAttention Backward Pass on a NoC-Connected Core Grid](https://arxiv.org/abs/2612.30497) | 提出了一种在NoC互连核心网格上运行的因果FlashAttention-2反向传播调度策略，通过将键值块保留在SRAM、仅在相邻核心间传递查询块的方式避免原子累加并完美均衡各核心负载，在Tenstorrent Blackhole上达到计算受限性能，耗时仅为主存通信实现最小时间的一半。 |
| [^113] | [Testing the Platonic Representation Hypothesis with Life-Event Models](https://arxiv.org/abs/2612.30490) | 本研究通过对比生命事件模型与语言模型的事件表示空间验证了柏拉图表示假说，发现两类模型间的局部对齐随生命模型规模和语言模型规模及性能的提升而增强。 |
| [^114] | [Communication-Efficient Federated Learning via Global Dynamic Projection](https://arxiv.org/abs/2612.30475) | 该论文提出流式子空间联邦学习框架FLSS，通过利用全局模型轨迹的低秩特性，在每个边缘设备上维护动态更新的流式子空间，将本地更新投影为低维表示后再进行聚合，从而在非独立同分布数据场景下同时降低通信成本并提升模型性能。 |
| [^115] | [Weight Averaging Silently Drops Exclusive Knowledge: Retention and Allocation in Language Model Merging](https://arxiv.org/abs/2612.30467) | 论文揭示权重平均合并语言模型时会静默丢失分支独占知识（仅保留29-47%），并提出具有事实级溯源的MergeWorld环境与逐事实ΔNLL指标来量化和定位这种被聚合指标掩盖的选择性遗忘。 |
| [^116] | [BRAID: Weaving Multiple Solution Branches in Multi-Modal PDEs](https://arxiv.org/abs/2612.30443) | 提出BRAID——首个纯物理驱动、无需数据的变分框架，通过类别分支后验、稀疏高斯过程潜变量与扩散桥的耦合，将离散分支不确定性与分支内连续不确定性解耦，解决多模态偏微分方程求解中的模式坍缩问题。 |
| [^117] | [FALQON-AMP: Noise Injection for Automatic MXFP8/NVFP4 Mixed-Precision in Fused LoRA](https://arxiv.org/abs/2612.30441) | 本文在FALQON基础上引入噪声注入技术，实现MXFP8/NVFP4逐层混合精度的自动选择，相比QLoRA实现高达2.06倍训练加速并节省25%的GPU内存。 |
| [^118] | [TinyCycle: Time-Series Forecasting in 30 Parameters with Closed-Form Fitting](https://arxiv.org/abs/2612.30439) | TinyCycle将预测任务分解为结构与动力学两部分，发现仅对结构建模即可解释大部分预测性能，并据此提出一个不超过31个参数、采用闭式拟合的超轻量模型，达到了主流时间序列预测模型的大部分性能。 |
| [^119] | [Cross Encoders for Natural Logic: Data and Models](https://arxiv.org/abs/2612.30435) | 该论文构建了首个用于自然逻辑七种关系的训练语料库（结合人工标注、LLM标注与精确计算的合成数据），并据此训练交叉编码器来预测这些细粒度逻辑关系，其中LLM标注显著提升了各项逻辑关系测试的性能。 |
| [^120] | [VQ-LLMTS: Vector Quantization-based Large Language Models for Time Series Forecasting and Understanding](https://arxiv.org/abs/2612.30433) | VQ-LLMTS通过残差向量量化将层次化时间编码注入大语言模型的输入输出词表，实现了时间序列预测与文本理解的统一建模，在M4等基准上取得了有竞争力的预测精度。 |
| [^121] | [Branch where it Matters: Adaptive Beam Search for Efficient Agentic Search](https://arxiv.org/abs/2612.30423) | 提出自适应束搜索，在真正需要分支的地方自适应分配推理算力，其 Generate-to-Target 变体仅用约 0.2 倍的算力即可匹敌标准束搜索，大幅提升智能体搜索的效率。 |
| [^122] | [From Generalization to Memorization: Training Regimes of Diffusion Models for Scientific Datasets](https://arxiv.org/abs/2612.30415) | 该论文追踪了扩散模型在分布学习、泛化、过拟合和记忆四个训练阶段的动态，发现更大的模型会更快过拟合和记忆，而更大的数据集、更高的数据内在维度以及基于对称性的数据增广都能推迟这些阶段的发生，从而提升生成分布的统计保真度，更好地满足科学应用需求。 |
| [^123] | [Curriculum scheduled multi objective reinforcement learning with physical plausibility terms for structure based ligand design](https://arxiv.org/abs/2612.30414) | 该论文提出将扭转应变和内能等物理合理性项直接融入课程调度的多目标强化学习奖励中，使基于结构的配体生成策略在训练阶段学会物理约束，从而替代传统的事后构象过滤方法。 |
| [^124] | [The Cost of Symmetry: Universality and Hardness for Permutation-Invariant Neural Networks](https://arxiv.org/abs/2612.30403) | 该论文提出“噪声对称电路”这一统一的复杂性理论框架，将 DeepSets、Set Transformer、GNN 等置换不变架构按交互阶数纳入统一层次结构，并严格刻画了对称性带来的参数开销以及各层级之间的严格分离。 |
| [^125] | [Consistent Hub Community Detection in Ultra-sparse Preferential-Attachment Networks](https://arxiv.org/abs/2612.30402) | 针对具有社区结构的分块优先连接网络，本文证明了恢复所有顶点的社区标签几乎不可能，但提出了一种基于邻居经验度分布的出奇简单却高效的算法，可同时精确恢复所有枢纽顶点的社区标签。 |
| [^126] | [Profile, Adapt, Lock: Row-Sparse Fine-Tuning for Continual and Test-Time Adaptation](https://arxiv.org/abs/2612.30389) | 提出 PAL 方法，通过剖析、适配并锁定门控前馈层中的行稀疏参数，在无需回放数据或修改推理图的前提下实现基础模型的持续微调，同时兼顾新任务学习与预训练能力的保留。 |
| [^127] | [Executable but Not Composable: Diagnosing Compositional Generalization Failures in Vision-Language-Action Models](https://arxiv.org/abs/2612.30380) | 该论文通过四个渐进严格的层级系统性诊断了VLA模型的组合泛化失败，发现微调后的VLA依赖视觉捷径而非遵循指令、单独成功的技能在链式组合时依然脆弱且多步计划执行需要专门训练，揭示了当前VLA模型“可执行但不可组合”的根本缺陷。 |
| [^128] | [COGENT: Co-Evolving a Privileged Information Generator with Student Feedback for On-Policy Self-Distillation](https://arxiv.org/abs/2612.30374) | COGENT提出了一个闭环框架，让特权信息生成器与学生模型共同演化，通过强化学习基于学生的可验证结果动态优化生成的提示和解答，从而解决自蒸馏过程中特权信息与学生能力之间的领域失配和能力失配问题。 |
| [^129] | [Derivative-relaxed Generalized Linear Bandits](https://arxiv.org/abs/2612.30368) | 本文提出导数松弛的扩展Huber方法DR-EHM，用有限差分增量替代逐点导数下界假设，在重尾噪声下的广义线性老虎机中实现近最优遗憾界，即使连接函数导数为零仍能保持次线性遗憾。 |
| [^130] | [Image2MUA: Generative Modeling of Trial-Level Macaque MUA with Area Structured Visual Expert Routing](https://arxiv.org/abs/2612.30364) | 提出条件校正流模型 Image2MUA，通过群体自注意力与脑区结构化的视觉专家路由，从图像生成猕猴 V1、V4 和 IT 皮层的试次级别多单元活动，在预测精度、边际分布保真度和协方差结构上超越确定性和扩散模型基线。 |
| [^131] | [Factored Q-Chunking](https://arxiv.org/abs/2612.30343) | 提出分解式Q分块（FQC），让机器人的慢速部件在整个分块内保持动作、快速部件中途重规划，并为每个部件配备只对其实际执行动作评分的独立评论家，从而解决了具有不同时间尺度部件的机器人在Q分块中价值学习失效的问题。 |
| [^132] | [Post-Processing Guarantees for Classification under Linear-Fractional Performance Metrics](https://arxiv.org/abs/2612.30340) | 本文针对F分数、Jaccard指数等线性分数度量下的二分类问题，证明最优分类器具有基于回归函数的阈值结构，将不可分解优化问题化简为单一标量阈值的估计，且该阈值可通过仅依赖边际分布的不动点方程利用无标签数据估计并给出有限样本保证。 |
| [^133] | [Accounting for Seed Noise in Language Model Pretraining: From Checkpoint Spread to Proxy Recipe Rankings](https://arxiv.org/abs/2612.30317) | 该研究提出统一的评估框架，证明单次运行的检查点离散度无法替代多种子实验且必须变化全部随机源，从而界定了少种子代理排名何时能可靠地指导十亿参数级预训练的配方与架构选择。 |
| [^134] | [MappedAttention: Grouping Similar Keys into Virtual Pages for Sparse Attention](https://arxiv.org/abs/2612.30315) | 提出免训练的MappedAttention路由器，通过因果在线规则将相似键聚合为虚拟页面，并配合split-plane NVFP4页面键压缩，在一百万token长上下文下实现路由扫描提速7.88倍、键读取量降低12.64倍，同时保持稀疏注意力性能。 |
| [^135] | [Guiding ML Research Agents through Effect Prediction and Observation](https://arxiv.org/abs/2612.30312) | 该论文提出EffectPreconception框架，要求机器学习研究智能体在执行代码修改前先给出明确可检验的效果预测，并在执行后将观察结果与预测比对、记录到持久化证据账本中，从而将有缺陷的想法与未校准的实现区分开来，改进自主研究智能体的探索机制。 |
| [^136] | [Joint learning of observation weights and directional penalties in physics-guided few-shot regression](https://arxiv.org/abs/2612.30292) | 本文提出一种神经校准层，在物理引导的少样本回归中通过两个子网络的交互联合学习观测权重与方向性惩罚，在六种材料的磁瞬态数据上最多将平均相对纹波误差降低1.73%。 |
| [^137] | [Real-time structural response reconstruction via window cached attention and structured state-space layer](https://arxiv.org/abs/2612.30291) | 本文提出WincaS4神经网络，通过将新颖的窗口缓存注意力机制与结构化状态空间（S4）模型相结合，实现增量式逐步处理流式测量数据，在保持优异重构精度的同时将平均推理延迟降至0.003秒，满足高达90 Hz采样率下的实时结构响应重构需求。 |
| [^138] | [Vision-Language Reward Models Confuse Near-Misses with Successes in Robot Manipulation](https://arxiv.org/abs/2612.30279) | 研究发现视觉-语言奖励模型在机器人操作中难以区分“险些成功”的细微失败与真正的成功，所有测试的评判模型在此类接近完成的失败上判断能力显著下降，且该现象同样存在于机器人策略自身产生的失败中。 |
| [^139] | [Code as Policies via Geometry-Conditioned Branching and Evolution](https://arxiv.org/abs/2612.30258) | 提出了LOGIC框架，通过几何条件化的假设分支与进化机制，利用大语言模型从任务指令合成参数化的机器人控制程序，并借助环境执行反馈不断修正搜索空间以迭代优化策略。 |
| [^140] | [Privacy leakage or distribution shift? Post-hoc Privacy Auditing of foundation models](https://arxiv.org/abs/2612.30256) | 本文提出通过以成员数据风格重写非成员并引入基于改写的对比特征，来缓解分布偏移并增强会员推断攻击，从而实现对大语言模型实用化的事后隐私审计。 |
| [^141] | [Causal Subgraph Identification with Minimal Assumptions: A Unified Principle for Graph Generalization](https://arxiv.org/abs/2612.30253) | 该论文提出了一种在最小假设下识别因果子图的新方法，通过揭示“以因果特征为条件时非因果特征与标签d-分离”这一统一的因果视角，实现了无需IRM环境划分或严格先验假设的图神经网络泛化能力。 |
| [^142] | [Echo states, synchronization, and universality for continuous-time recurrent neural networks](https://arxiv.org/abs/2612.30242) | 该论文为连续时间状态空间系统提出了回声状态性质的连续时间表述，证明了一致有界性（无需压缩性）即可保证输入-状态映射的衰减记忆连续性，建立了ESP与拉回吸引性的等价关系，并通过后向可观测性条件刻画了广义同步映射的吸引性与正则性。 |
| [^143] | [BBQ: Regularizing Binary Scalar Quantization via Batch Normalization](https://arxiv.org/abs/2612.30238) | BBQ框架通过批归一化对预量化特征进行通道级中心化并结合概率理论梯度估计器，使二值标量量化无需辅助正则化损失即可在图像自编码基准上超越现有基线。 |
| [^144] | [High-Probability Reproducibility of the Stochastic Subgradient Method](https://arxiv.org/abs/2612.30234) | 本文为投影随机次梯度方法建立了高概率可复现性保证，统一了光滑与Lipschitz设定、允许有偏次梯度估计，并可应用于重尾噪声下的平均截断方法。 |
| [^145] | [The Cost of Comparing Coupled Generators for LLM-as-a-Judge Evaluation](https://arxiv.org/abs/2612.30229) | 该论文提出利用耦合生成器共享随机性并结合自适应停止来降低LLM-as-a-Judge成对评估的生成与评判成本，从理论上刻画了生成成本随耦合差异概率线性增长、评判成本二次增长的关系，并在E2E和CommonGen上最多减少59%的成本。 |
| [^146] | [Emergent structure of the action landscape learned from data](https://arxiv.org/abs/2612.30226) | 该论文提出通过基于能量的扩散模型学习的作用量泛函，可从数据中自动涌现出对称性、几何与拓扑结构，并在Ising模型、人脸和地图数据上量化对称性破缺、验证局部极小值结构并以欧拉示性数刻画能量景观的环路拓扑。 |
| [^147] | [Small Coding Agents Fail at the Edit, Not the Search: An Error Budget for Gemma 4 on Grader-Faithful Software Tasks](https://arxiv.org/abs/2612.30224) | 该论文通过对 Gemma 4 两个最小模型在 100 个 Python 问题解决任务上的误差预算分解，发现小型编码智能体的主要瓶颈不是代码检索，而是补丁编辑与候选补丁的选择——智能体的编辑位置与参考修复位置在半数以上任务中重合，因此失败更多源于生成和挑选正确补丁的能力而非导航能力。 |
| [^148] | [FOCO: Test-Time Refinement for PDE Surrogates via Flow Corrector](https://arxiv.org/abs/2612.30221) | FOCO提出了一种计算高效的流校正器框架，通过从自生成的在线策略状态中学习共享校正器，在测试时迭代细化冻结的PDE代理模型，在无需长轨迹反向传播的情况下大幅提升精度，如将3D磁流体湍流的归一化MSE降低78.6%。 |
| [^149] | [R$^2$-VLA: From Post-training to Representation Repair for Driving VLAs](https://arxiv.org/abs/2612.30211) | 提出首个针对驾驶VLA模型的表征修复框架R$^2$-VLA，在中间特征层面利用现有训练数据中的失败案例构建修复算子库，无需后训练即可实现高效轨迹优化，避免了巨大计算开销和高昂的长尾数据收集成本。 |
| [^150] | [AutoHoney: Automating, Deploying, and Evaluating Scheming Honeypots Across Production Codebases](https://arxiv.org/abs/2612.30191) | 该论文提出AutoHoney自动化流水线，首次将检测LLM密谋倾向的蜜罐直接生成、部署并评估于真实生产代码库中，突破了以往仅在合成测试环境中进行此类评估的局限。 |
| [^151] | [FockQKAN: Quantum Photonic Kolmogorov-Arnold Networks](https://arxiv.org/abs/2612.30188) | 本文提出FockQKAN，一种在固定光子数Fock空间中通过数据重上传与可训练线性光学干涉仪实现可学习边缘函数的量子光子Kolmogorov-Arnold网络架构，并揭示光子数与模式数是塑造激活函数频率谱的互补资源。 |
| [^152] | [Learning from What Users Do Not Say: Self-Evolving Assistants by Internalizing Latent Thoughts](https://arxiv.org/abs/2612.30186) | 该论文提出OASIS三阶段框架，将用户潜在想法作为特权监督信号，通过用户模拟器和非对称自蒸馏让助手从“特权视角”与“可观测视角”的信息差距中学习，无需更强教师模型即可自我进化，更好地理解用户未言明的意图。 |
| [^153] | [Dendritic gating and persistent activity enable effective local learning in model recurrent networks](https://arxiv.org/abs/2612.30184) | 该论文提出了一种时空局部学习规则，借助树突门控和持续性活动两大机制，使循环网络无需近似梯度下降即可达到与BPTT相当的分类性能，并在噪声环境和二值神经元与突触条件下保持稳健有效。 |
| [^154] | [BeliefFlow: Continuous-Time BP-Structured Neural Decoding for LDPC Codes](https://arxiv.org/abs/2612.30168) | 提出BeliefFlow——一种保留置信传播计算结构的连续时间神经LDPC译码器，通过共享神经向量场演化Tanner边状态，结合注意力聚合与门控box-plus运算，以仅0.34M参数在18个码/SNR设置中的17个上领先现有方法。 |
| [^155] | [Not All Attention Weights Interfere Alike: A Role-Aware Analysis of LoRA Merging](https://arxiv.org/abs/2612.30167) | 该研究按功能角色区分注意力权重，发现输出侧注意力偏差与LoRA合并退化关系最为密切，并提出输出侧注意力扰动可作为未来角色感知合并规则的具体控制目标。 |
| [^156] | [An Information Bottleneck in Pairwise Neural Distance Estimation: From Simulation Success to Biological Data](https://arxiv.org/abs/2612.30157) | 本文通过将模拟最优预测器的均方误差分解为“信息上限”与“分布偏移”两部分，揭示了神经距离估计器虽然在模拟数据上显著优于IQ-TREE，但在真实生物数据上反而不如简单的Jukes-Cantor模型，其根源在于成对输入存在的信息瓶颈。 |
| [^157] | [Credit-Guided Scaffolding for Reinforcement Learning of LLM Reasoning](https://arxiv.org/abs/2612.30147) | 该论文提出“信用引导支架”方法，在强化学习训练中短暂让学生模型参考更强教师模型的正确推理并逐步撤除支架，从而在最困难的问题上恢复学习信号，大幅提升大语言模型推理强化学习的样本效率。 |
| [^158] | [Fast, Cheap, and Faithful: A Regional Sandbox for Autonomous RecSys Research](https://arxiv.org/abs/2612.30146) | 提出区域沙盒方法，在小而自包含区域的全部数据上训练未改动的生产推荐模型，以极低成本忠实复现生产质量，为LLM智能体驱动的自主推荐系统研究提供快速、廉价且可靠的评估环境。 |
| [^159] | [NuFormer 2.0: The next generation of finance foundation models](https://arxiv.org/abs/2612.30145) | NuFormer 2.0是新一代金融基础模型系列，其最大版本NuFormer 2.1拥有20亿参数和32K上下文窗口，采用GDN线性注意力与softmax注意力混合架构，在约9万亿token上训练，并通过单一任务条件解码器预测跨五大类别的40个金融目标。 |
| [^160] | [Before the Target Is Made: Reducing Mask-Induced Target-Coordinate Mismatch in Time-Series Pretraining](https://arxiv.org/abs/2612.30136) | 该论文揭示了时间序列掩码预训练中的“目标坐标失配”问题——掩码会改变归一化目标坐标的原点与尺度从而干扰训练——并提出 MiMS 方法，通过依据全序列统计量软性重加权掩码协议分布、优先采样均值与尺度失配更小的掩码，来稳定归一化监督并改善优化效果。 |
| [^161] | [FedQuota: Budgeted Private Selective Voting for Heterogeneous Federated Distillation](https://arxiv.org/abs/2612.30132) | 提出FedQuota，一种单轮客户端级差分隐私联邦蒸馏协议，通过带每类配额的预算化选择性投票和基于Skellam噪声的固定长度安全聚合，支持任意异构本地架构且无需标注公共数据。 |
| [^162] | [SOCR: Applying CPU and Cluster Scheduling Strategies to Recursive Self-Improvement Workflow](https://arxiv.org/abs/2612.30126) | 该论文提出 SOCR 系统，通过将智能体计划表示为细粒度 μTask 步骤图，把关键路径优先、公平共享、缓存保留、投机执行等经典 CPU 与集群调度策略成功应用于递归自我改进（RSI）工作流的调度中。 |
| [^163] | [An incremental tensor train decomposition for online extended dynamic mode decomposition](https://arxiv.org/abs/2612.30122) | 该论文提出一种增量张量列车分解方法，将Koopman矩阵以张量列车格式表示并支持在线加权与窗口更新，从而避免了传统EDMD方法在高维系统中内存随状态维度呈指数级增长的问题。 |
| [^164] | [Personalized Federated Diffusion for Client-Specific Distribution Estimation](https://arxiv.org/abs/2612.30119) | 该论文提出个性化联邦扩散方法，将客户端特定分布估计建模为以位置身份为伪标签的条件扩散问题，通过样本加权去噪准则联合训练共享骨干与本地嵌入，并建立了分离汇总估计与本地自适应误差的oracle不等式及分数界理论保证。 |
| [^165] | [Symmetry without inverses: sharing a quantum weight in equivariant quantum neural networks](https://arxiv.org/abs/2612.30114) | 本文证明在等变量子神经网络中复用单份量子权重会使其退化为经典权重（紧群对称性下遵守对称性零代价），而针对无逆的退相干对称性，可为每个奇素数 p 构造出能够无误差共享的层。 |
| [^166] | [When Shared Inputs Prevent Heavy Tails from Slowing Model Selection: A Minimax Separation](https://arxiv.org/abs/2612.30107) | 本文证明，在共同输入上对候选模型与参考模型进行同步评估，可借助两者损失之差的轻尾性显著提升基于期望短缺（ES）的模型选择速率，达到独立评估在重尾边际损失下无法实现的最优极小极大遗憾。 |
| [^167] | [Online Graph Classification with One-Bit Feedback: A Graph Convolutional Bandit Approach](https://arxiv.org/abs/2612.30104) | 该论文提出矩传输（MT）方法，解决图编码器更新导致的分类头不确定性与当前特征不一致的问题，实现了可逆特征变换下的预测与决策不变性，并显著提升了在线图分类的决策质量。 |
| [^168] | [One Advantage, Many Denoising Steps: Credit Assignment in Flow-VLA Reinforcement Learning](https://arxiv.org/abs/2612.30083) | 提出去噪感知策略信用（DAPC）方法，将强化学习中每个动作块仅有的一个优势值合理分配到流匹配VLA策略的多个随机去噪步骤中，在π₀/LIBERO上显著优于单步PPO。 |
| [^169] | [ACRL: Structured Multi-Context Reinforcement Learning for Complex Coverage Path Planning](https://arxiv.org/abs/2612.30074) | 该论文提出ACRL框架，将复杂覆盖路径规划建模为上下文马尔可夫决策过程，通过拓扑分支复杂度（TBC）和时空异质性复杂度（SHC）构建二维上下文空间，并采用验证门控的自适应课程强化学习方法训练统一策略，从而高效应对结构化多维任务变化。 |
| [^170] | [Bayesian Physics-Informed Neural Networks in Fire Front Prediction](https://arxiv.org/abs/2612.30068) | 本文探索了如何训练贝叶斯物理信息神经网络（B-PINN）来模拟野火蔓延物理模型的行为，从而量化预测不确定性并支持实时快速响应规划。 |
| [^171] | [Reflected Fenchel-Young Conformal Calibration for Decision-Aware Contextual Robust Optimization](https://arxiv.org/abs/2612.30058) | 提出反射Fenchel-Young保形分数用于决策感知的上下文鲁棒优化，该分数可精确分解决策性能，同时克服了基于残差校准的过度保守性以及基于遗憾校准无法改变决策的局限。 |
| [^172] | [Optimal All-Time Approximation and Width Separation in Fixed ReLU Recurrences](https://arxiv.org/abs/2612.30035) | 该文证明了一个固定宽度的单层ReLU递归（带仿射读出）在仅接收一次输入的情况下，能在每个时间步以最优速率(1+t)^{-s/d}逼近Hölder、Sobolev及Besov球上的目标函数，并给出定点量化下的速率退化结果与宽度分离结论。 |
| [^173] | [Personalized Content Generation as Preference Distribution Completion](https://arxiv.org/abs/2612.30034) | 该论文提出将个性化内容生成形式化为“偏好分布补全”问题，通过协同框架结合源分布建模与历史条件化的黎曼流匹配，利用跨用户行为模式补全稀疏的个体偏好分布，并经由解码器直接生成个性化内容。 |
| [^174] | [ChronoSync: Recovering Long-Horizon Coupled Dynamics via Cross-Field Synchronization of Decoupled Diffusion Models](https://arxiv.org/abs/2612.30031) | ChronoSync 是一种推理算法，通过在每个去噪步骤中用算子分裂同步多个独立训练的解耦滚动扩散模型，仅凭单场条件轨迹即可恢复耦合多物理场 PDE 的长时程联合动力学，并借助李括号分析给出了扰动跨滚动传播的递归误差界。 |
| [^175] | [Can JPEG Suppress Prompt Backdoors in Medical Vision-Language Classifiers?](https://arxiv.org/abs/2612.30024) | 本研究系统评估了JPEG有损压缩能否在保持干净医学影像分类准确率的前提下抑制医学视觉-语言分类器中的提示后门攻击，发现15个模型-数据集组合中有6个在4:2:0色度子采样下同时满足降低攻击成功率与保持准确率两项标准。 |
| [^176] | [Restricted Eigenvalues and Max-Norm Bounds for Normal-Score Correlation Matrices](https://arxiv.org/abs/2612.30003) | 该论文证明在高维高斯copula模型中，正态得分相关矩阵与oracle样本相关矩阵在最大范数下仅相差常数倍的(log p + log log n)/n，从而当log p = o(n)时可将高斯oracle的逐元素保证与受限特征值保证迁移至正态得分估计量。 |
| [^177] | [Quotients Beyond Explicit Group Actions: Learning Variable Equivalence with Local Geometry](https://arxiv.org/abs/2612.30001) | 该论文提出了一种无需显式群作用、直接从观测数据中学习商映射的表示学习方法，利用局部几何结构（光滑水平集、微分与黎曼度量）来刻画任务相关、上下文相关乃至非几何性的变量等价关系。 |
| [^178] | [Is It the Brain or the Scanner? Virtual Rescanning Audits AI-Based Autism Diagnosis Across Hospitals](https://arxiv.org/abs/2612.29984) | 该论文提出黎曼虚拟重扫描（RVR）方法和医院翻转率（HFR）指标，模拟并量化AI诊断模型在不同医院扫描仪下的预测翻转现象，发现AI自闭症与ADHD诊断结果很大程度上取决于扫描仪而非大脑本身。 |
| [^179] | [PromptDub: Multimodal Director Prompts for Expressive Dubbing Resynthesis](https://arxiv.org/abs/2612.29967) | PromptDub提出一个多模态配音导演流水线，通过视觉语言模型、音频语言模型与LLM将视频、音频和剧本融合为人类可编辑的自然语言导演提示词，驱动LLM-based TTS实现忠实还原原表演情感弧线的配音再合成，并引入基于DTW的情感轨迹指标评估帧级情感连贯性。 |
| [^180] | [Early Memories Don't Fade Easily: On the Difficulty of Unlearning Pretraining Knowledge](https://arxiv.org/abs/2612.29954) | 该研究从理论上揭示了知识的“获取时机”决定其遗忘难度——预训练早期习得并贯穿训练过程的知识因深度整合进模型后续复用的表征中，远比微调阶段引入的知识更难被移除，表明现有遗忘基准严重低估了删除预训练知识的实际困难。 |
| [^181] | [Speckle, Looks, and Coherent Nuisance: The Sample Complexity of Learning from Coherent Wireless Measurements](https://arxiv.org/abs/2612.29951) | 该论文量化了毫米波雷达人体姿态估计在人群分布变化下的极小化极大遗憾，证明在无目标数据时经由条件先验传播到不可见身体部位的偏差不可避免，其遗憾由量级为 (σ²)^η_J 的传播因子与量级为 1/N 的估计因子之积刻画。 |
| [^182] | [Machine Learning-Based Physics-Guided Spectral Fusion for Glacier Detection Using Landsat-8 Imagery](https://arxiv.org/abs/2612.29946) | 该论文提出一种基于机器学习的物理信息光谱融合方法，通过自主光谱指数融合选择（ASFS）技术自动筛选有效光谱指数组合来区分冰川与非冰川表面，在格陵兰地区取得了接近GIMP参考数据的检测精度。 |
| [^183] | [Multimodal Fusion on the Boolean Lattice: From Local Context Dependence to Global Higher-Order Interactions](https://arxiv.org/abs/2612.29940) | 提出在布尔格上形式化多模态融合的方法LatFuse，通过自底向上构建每个模态子集的融合表示，将局部上下文依赖结构化为全局高阶交互作用，在多组学分类、情感分析和语义分割等基准上全面超越最强基线。 |
| [^184] | [Learning Beyond the Endpoints: Benchmarking and Learning Transition-State-Informed Reaction Representations](https://arxiv.org/abs/2612.29929) | 该论文提出TSIRL基准与学习框架，系统验证了过渡态结构信息对反应表征和势垒预测的显著增益，并给出两种仅依赖反应物和产物结构的端点条件部署策略以在实际应用中利用这一收益。 |
| [^185] | [From Discovery to Mastery: Reallocating the Replay Budget in Massively Parallel Reinforcement Learning](https://arxiv.org/abs/2612.29924) | 该论文识别出大规模并行强化学习中的“发现-精通”鸿沟，并提出REAP采样机制，通过依据正的中心化剩余回报重分配经验回放预算，在不增加交互或更新成本的情况下加速策略掌握已发现的高质量行为。 |
| [^186] | [Decision-Aware Bayesian Active Learning with Strictly Proper Scores](https://arxiv.org/abs/2612.29920) | 该论文提出 DUSAL 框架，将归一化贝叶斯决策价值融入严格正则评分，使贝叶斯主动学习在评估标注价值时同时考虑预测改进与决策后悔，从而在分类任务中有效降低决策后悔。 |
| [^187] | [ASPIRE: A Weight-Space Programming System via Generalized Schur-Complement Absorption](https://arxiv.org/abs/2612.29914) | ASPIRE提出了一个基于广义Schur补吸收的权重空间编程框架，通过识别预训练神经网络中的功能冗余神经元并计算补偿性权重更新，实现新行为的精确写入同时保留现有能力。 |
| [^188] | [A Cold-Start, Regime-Aware Workflow for Time-Series Decomposition](https://arxiv.org/abs/2612.29912) | 提出了tseda探索性工作流，能够在时间序列分解前先验证平滑的潜在结构是否真实存在，判断分解是否合理，并在数据为随机持续性或噪声时引导分析人员采用更合适的方法。 |
| [^189] | [Bounding the Illusion: A Formal and Empirical Account of Precision Inflation, Reproducibility, and Robustness in Provenance-Based Intrusion Detection](https://arxiv.org/abs/2612.29907) | 本文首次为基于溯源的入侵检测中“两跳匹配”评估惯例导致的精度膨胀推导出无分布的理论界（膨胀因子至少为一，上界为两跳邻域平均大小除以召回率），并通过四个检测器的实证评估量化了宽松匹配与严格节点级匹配之间的性能差异。 |
| [^190] | [Trust-Region Interior-Point Stochastic Sequential Quadratic Programming for Expectation Constrained Optimization with Heavy-Tailed Noise](https://arxiv.org/abs/2612.29905) | 该论文提出了信赖域内点随机序列二次规划方法（TR-IP-SSQP），通过结合基于动量的随机估计与定制归一化技术，在仅要求噪声具有有界p阶矩（p∈(1,2]）的重尾噪声条件下，实现了对含等式和不等式期望约束的随机非线性优化问题的有效求解。 |
| [^191] | [ViRaD: Learning 4D Radar Semantics from Vision Foundation Model with Geometric Consistency](https://arxiv.org/abs/2612.29900) | 提出了首个以逐点粒度将视觉基础模型蒸馏到4D雷达的框架ViRaD，通过解决雷达点投影与图像区域之间的几何不一致性问题，实现训练时利用相机监督、推理时仅需雷达的鲁棒语义感知。 |
| [^192] | [Fair-LoRA: A Unified LoRA Framework for Fairness-Aware Medical Vision-Language Model Fine-Tuning](https://arxiv.org/abs/2612.29898) | 该论文提出Fair-LoRA统一框架，通过低秩适应（LoRA）将群体感知重加权、公平性正则化及混合策略等多种公平性目标融入医学视觉-语言模型微调，并利用可微的软准确率实现基于梯度的公平性优化，有效减少不同患者亚组间的性能差异。 |
| [^193] | [TREFIN: Interpretable Financial Forecasting through Typed State Dynamics](https://arxiv.org/abs/2612.29895) | 该论文提出TREFIN概率框架，通过类型化状态动力学将资产概念、残差依赖与市场条件联合演化建模，利用未来测量监督预测状态并输入重尾收益解码器，实现可解释的金融预测，并提供了不变状态域、误差传播界限等系统级理论保证。 |
| [^194] | [Clustering based Pseudo Labeling Strategy for Class Incremental Unsupervised Domain Adaptation](https://arxiv.org/abs/2612.29888) | 该论文提出了一种在类增量无监督域自适应中基于高斯混合模型聚类的伪标签策略，以在保留有用知识的同时学习新类别，缓解灾难性遗忘与负迁移问题。 |
| [^195] | [Orchelio: Priority-Aware, Prompt-Blind Routing across Local and Commercial LLMs](https://arxiv.org/abs/2612.29874) | 论文提出Orchelio路由器，在用户设定的质量、成本和速度优先级下，跨本地与商业大语言模型为每个请求匹配合适的模型或模型组合，且无需读取提示内容，实现降本提速的同时几乎不损失准确性。 |
| [^196] | [Thinking Fast When You Have No Time: Training Reasoning LLMs Under Time Constraints](https://arxiv.org/abs/2612.29871) | 该论文提出将多个问题打包进同一提示词并共享回复 token 预算，让强化学习训练的推理模型在没有任何显式长度惩罚的情况下，自发涌现出更短的思维链以降低推理成本。 |
| [^197] | [KDDM:Kuramoto Decision Diffusion Models](https://arxiv.org/abs/2612.29864) | 本文提出KDDM，一种受物理启发的决策扩散模型，通过库尔莫托同步动力学将时空依赖性显式编码进扩散的前向与反向过程，在不牺牲轨迹质量的前提下从理论上优于以往方法。 |
| [^198] | [Orbital Chaos Maps as a Test of Transferability in Continuum-Dynamics Foundation Models](https://arxiv.org/abs/2612.29861) | 该研究构建太阳-木星系统的MEGNO轨道混沌图，用于检验连续介质动力学基础模型Walrus的跨领域迁移能力，发现零样本预测无法恢复相位相关的混沌结构。 |
| [^199] | [Where Concepts Fire: Spatially Grounded Concept Bottleneck Models](https://arxiv.org/abs/2612.29859) | 提出SpG-CBM，一种利用Grounding-DINO边界框监督、联合学习概念预测与概念热力图的空间定位概念瓶颈模型，在多个数据集上取得最优分类准确率，并支持用户通过干预概念热力图来纠正模型预测。 |
| [^200] | [An Efficient Fairness Analysis and Optimization-Aware Heat Stress Risk Forecasting System Using RSDML and EST-SATRON](https://arxiv.org/abs/2612.29857) | 本文提出了一个融合公平性分析的热应激风险预测系统HSRF，利用RSDML和EST-SATRON解决现有模型在儿童与成人、运动员与非运动员及不同BMI和体能水平人群间预测偏差的问题。 |
| [^201] | [ForgeLM: a solver-grounded language model for steel frame design](https://arxiv.org/abs/2612.29850) | 该论文提出ForgeLM，借鉴世界模型思想，在有限元结果上微调8B语言模型，使其在结构分析之前即可预测钢框架设计是否通过规范校核、违反哪些条文及控制构件，作为审查者可将合规设计比例提升12至28个百分点，作为搜索的验收测试可获得更轻的框架设计。 |
| [^202] | [Masked Pretrained CNN for Few-Shot High-Fidelity Fluid Dynamics Prediction](https://arxiv.org/abs/2612.29844) | 该论文提出一种自监督掩码预训练框架，利用廉价的低保真流体模拟数据预训练CNN，仅需8个高保真样本微调即可实现高精度的高保真流体动力学预测。 |
| [^203] | [Understanding Edge of Stability in Rank-1 Linear Models for Binary Classification](https://arxiv.org/abs/2612.29835) | 本文通过将两层秩-1线性模型在二分类任务中的训练动力学简化为低维系统，严格证明了稳定性边缘行为在最简单的单数据点情形下不可能出现，从而深入揭示了该现象产生的条件与机制。 |
| [^204] | [Contrastive Robustness for Genome Language Models](https://arxiv.org/abs/2612.29828) | 该论文利用遗传密码特性构建同义与错义基因变体来评估基因组语言模型对核苷酸编辑的鲁棒性，并通过对比微调将同义翻转率降低约一半，但针对性对抗搜索仍然有效。 |
| [^205] | [Agentic Neurosymbolic AI in Industry: A NeSyOps Methodology for Safe AI Deployment](https://arxiv.org/abs/2612.29823) | 本文提出NeSyOps方法论，论证神经符号AI是智能体式AI系统的自然架构，通过将大语言模型的敏捷灵活性与符号形式化方法（如自动推理）的可证明保证相结合，实现AI在安全关键工业领域的安全部署。 |
| [^206] | [Teaching a Language Model to Dose Chemotherapy with Reinforcement Learning](https://arxiv.org/abs/2612.29817) | 本研究通过PPO微调开源语言模型在化疗模拟环境中进行剂量决策，发现修正奖励中缺失的死亡惩罚后，MedGemma将存活患者从54人提升至85人，用药减半即可匹配全剂量化疗效果，表现与传统强化学习相当但未超越。 |
| [^207] | [Learning-Guided Formal Abstractions for Policy Synthesis in Stochastic Systems](https://arxiv.org/abs/2612.29810) | 该论文提出“学习引导抽象”方法，利用强化学习策略定位有前景的状态-动作区域并在其上构建可靠的集值MDP抽象，从而将强化学习的可扩展性与形式化抽象的可认证保证相结合，为连续状态-动作空间的随机系统合成具有概率保证下界的策略。 |
| [^208] | [PIANO: Path-Integral Adaptive Neural ODEs on Graphs](https://arxiv.org/abs/2612.29808) | 该论文提出PIANO，一种图上的路径积分自适应神经常微分方程，通过状态自适应的路径积分传播器使图上的传播范围能随系统状态动态调整，同时保持线性计算成本，并具备算子非扩张性与适定性的理论保证。 |
| [^209] | [DuoGate: Action and Context Control for Reliable Language Agents](https://arxiv.org/abs/2612.29806) | DuoGate 通过执行反馈将动作校验与选择性上下文学习相结合：动作分支依据证据校验智能体提案并保留纠正信号，上下文分支经过反思、筛选与独立准入把关，只让真正有价值的经验进入后续提示的操作手册，从而提升语言智能体的可靠性。 |
| [^210] | [iMS Priority: A Resilient Scheduler for Chains of Intelligent Microservices](https://arxiv.org/abs/2612.29803) | iMS将LLM智能体内部的设计模式建模为具有特有计算节奏的“智能微服务”，通过元训练的图编码器预测剩余运行时间，并结合有界TD3残差调整的多级反馈队列，实现了对智能体依赖调用链的高效弹性调度。 |
| [^211] | [Safety Fragility Is a Routing Problem: The Attention Bottleneck Between Harm Detection and Refusal](https://arxiv.org/abs/2612.29802) | 该论文将大模型安全性分解为“检测—路由—拒答”三个环节，发现其脆弱性并非源于检测或执行，而是源于一小组名为“门控”的非冗余注意力头在聊天模板词元处对有害信号的路由失效，从而统一了此前关于安全定位的两条看似矛盾的研究路线。 |
| [^212] | [Can a Callee Still Detect an AI Caller's Watermark? Speech Watermarks Through Telephony Codecs](https://arxiv.org/abs/2612.29798) | 电话编解码器链路（尤其是固定电话级联编码）会大幅破坏AI语音水印的可检测性，但部分检测失败其实源于验证器自身的缺陷（如延迟失同步和阈值过严），可通过验证器端修复来缓解。 |
| [^213] | [DiPA-WM: Diffusion Policy Adaptation with Continual World Modeling](https://arxiv.org/abs/2612.29789) | 提出DiPA-WM，通过分解式两阶段设计——冻结的上下文编码器提供稳定条件特征、扩散策略与适配器在想象中随同策略数据持续更新——解决了离线到在线强化学习中策略改进与世界模型持续适应之间的矛盾。 |
| [^214] | [How Many Adapters Does a Mixture-of-Experts Model Need? Shared Expert Adapters for Efficient Tuning and Multi-Tenant Serving](https://arxiv.org/abs/2612.29764) | 该论文提出共享专家适配器方法，通过在一组专家间共享同一个 LoRA 适配器并在聚合 token 上训练，从偏差-方差角度证明在典型微调规模下所需适配器数量远少于专家数量，其中每个专家并行设备共享一个适配器的 ShLoRA 即可达到甚至超越逐专家适配器的效果。 |
| [^215] | [Short-term multi-region electricity demand forecasting using multitasking weight-tied recursive networks with deep ensembling](https://arxiv.org/abs/2612.29763) | 本文提出递归多任务网络Rec.MTR，用权重绑定的递归块（循环Transformer）替代专家混合路由，在避免负迁移的同时捕获多区域间的共享模式，并结合深度集成实现更准确的短期多区域电力需求预测。 |
| [^216] | [Thresholds, Not Normalization: A Homeostatic Spiking Layer at Parity Without the Overhead](https://arxiv.org/abs/2612.29758) | 提出 HomeoLayer，通过端到端学习的自适应阈值控制器取代传统归一化，使脉冲神经网络在推理时仅需加法和乘法、无需存储运行统计量且完全与批无关的情况下，达到与归一化方法同等的性能。 |
| [^217] | [A Liquid Neural Network That Learns Expectation and Surprise for Fetal Heart Rate Deceleration Detection and Intrapartum Acidemia Prediction](https://arxiv.org/abs/2612.29750) | 该论文提出CLiC-Net，一种闭式连续时间液体神经网络，通过学习预测误差（“惊异”）来检测胎儿心率减速并预测产时酸血症，在CTU-UHB数据集上取得了优于交叉注意力网络和基线方法的性能。 |
| [^218] | [MINT: Online Monitoring of Model Internals During Distributed LLM Training](https://arxiv.org/abs/2612.29748) | MINT利用训练的周期性，以极低开销（每信号仅0.002-1.94%）实现分布式大模型训练中模型内部状态的在线监控，其信号比验证损失更能反映下游性能，并能捕获仅局限于单层或单专家的故障。 |
| [^219] | [Delta Steering: Can RLVR Math Reasoning Transfer Across Models?](https://arxiv.org/abs/2612.29747) | 该研究通过分解秩-1 权重更新发现，RLVR 数学推理能力难以跨模型迁移的原因并非简单的尺度失配，因为目标模型的输入依赖尺度与源模型差异显著，且直接替换源尺度并无效果。 |
| [^220] | [JEPath: a world model for first-person navigation](https://arxiv.org/abs/2612.29746) | 提出JEPath——一种联合预测未来视觉特征与自身运动的JEPA世界模型，通过结合视觉与相对空间信息而非绝对位置编码，解决了第一人称导航中的感知混叠与跨地图泛化难题。 |
| [^221] | [History-Conditioned Apple Firmness Prediction from Smart-Apple Sensor Records: A Comparison of Recurrent and Tabular Models](https://arxiv.org/abs/2612.29743) | 该论文提出一种历史条件化的苹果硬度预测流程，将智能苹果传感器的历史读数与声明的未来温湿度条件相结合，系统比较了LSTM、GRU循环网络与八种表格模型，并发现经训练数据验证选出的普通最小二乘（OLS）模型即可有效预测苹果硬度。 |
| [^222] | [A JEPA World Model at Two Bits per Weight: Leech Lattice Codes Compound Slower and Plan Better than Scalar GPTQ](https://arxiv.org/abs/2612.29741) | 该论文证明在约2比特每权重的量化下，基于Leech格的编码比标量GPTQ在JEPA世界模型中误差累积更慢、漂移更小，并在PushT规划任务上取得显著更高的成功率。 |
| [^223] | [Capability-Preserving Payload Injection in Open-Weight LLMs: Vulnerability Characterization, Limits, and Defense](https://arxiv.org/abs/2612.29739) | 该论文系统刻画了开放权重LLM通过LoRA微调注入“保持能力且依赖触发器”的恶意源代码载荷的供应链安全脆弱性，量化了攻击的可行条件、能力保持极限以及相应的防御手段。 |
| [^224] | [QC PRISM Atlas: Budgeted Active Mapping of Dynamical Regimes and Transition Boundaries](https://arxiv.org/abs/2612.29736) | 该论文提出QC PRISM Atlas与Budgeted Evidence Atlas算法，证明了状态区域族发现、内部区域预测与转变边界定位是相互独立的目标（无法用单一评分评判），从而在有限计算预算下实现对非线性动力系统完整相图的主动绘制。 |
| [^225] | [Defense Against Latent Adversarial Behaviors In Open-Weight LLMs](https://arxiv.org/abs/2612.29727) | 本文针对开放权重LLM在微调后可能被激活的潜在对抗行为，提出了权重空间扰动、微调正则化和预训练对抗免疫等防御方法，在抑制对抗行为激活的同时保留模型的学习与适应能力。 |
| [^226] | [Optimizers through the Lens of Fixed-Point Iterations](https://arxiv.org/abs/2612.29715) | 本文提出基于惯性不动点迭代（iKM）的统一框架来理解各种动量方法，并据此推导出新型“动量的动量”（M2）优化器，在大语言模型训练中始终优于专门的动量方法，且配合迭代相关超参数调度可获得进一步提升。 |
| [^227] | [ACS-Boot: Efficient Randomized Smoothing for Robustness Certification on Resource-Constrained Edge Devices](https://arxiv.org/abs/2612.29711) | 本文提出ACS-Boot区间作为随机平滑中传统Clopper-Pearson区间的高效替代方案，显著降低认证所需的采样数量，从而在资源受限的边缘设备上实现低成本的鲁棒性认证。 |
| [^228] | [KAN Tables for Firmware: When to Replace Lookup Tables of Physics Models](https://arxiv.org/abs/2612.29703) | 该论文提出用存储为int16表并进行线性插值的Kolmogorov-Arnold网络（KAN表）替代固件中的多维物理模型查找表，在相同内存下对五输入及以上的模型可比网格、CP分解和GA2M表准确1.6-4.1倍，且比精度相当的稀疏网格快一个数量级以上。 |
| [^229] | [Semi-Implicit Belief Approximation with Learned Transport and Reweighting for POMDPs](https://arxiv.org/abs/2612.29701) | 该论文提出生成式信念变分推断（GBVI），将信念更新分解为学习到的输运与重加权两个环节，使POMDP中的信念估计在信息性观测长期缺失、误差持续累积的情况下，仍能同时具备传递信念的一致性与单次更新修正信念的表达能力。 |
| [^230] | [Feature Codes from Weight Observations](https://arxiv.org/abs/2612.29694) | 本文针对接收端仅能观测滑动窗口汉明重量并与阈值比较的重量观测信道，提出直接以特征距离为目标的码设计方法，通过构造二元线性码的发送序列使不同码字的特征向量彼此远离，并推导出特征距离的下界。 |
| [^231] | [Auditing VLM-Written Novelty Labels Behind an Agent's Tool-Reuse Measurement](https://arxiv.org/abs/2612.29692) | 该论文的核心贡献在于首次对VLM为ARC-AGI-3撰写的关卡新颖性标签进行了冻结、预注册测试与三重审计（人类标注者、第二个VLM、固定提示重复运行），发现智能体复用约四分之一的自编工具，但其对熟悉关卡的偏好（77%对78%）在所有标签集下均无定论，从而强调模型生成的评估划分本身也需要被审计。 |
| [^232] | [Classifying Protein Crystallization Trial Images Using Subordinate Color Channel](https://arxiv.org/abs/2612.29690) | 本文创新性地利用痕量荧光标记图像中的次要颜色通道提取特征，构建了高准确率的蛋白质结晶试验图像分类器，显著降低了将晶体误判为非晶体的错误率。 |
| [^233] | [L1-Regularized Logistic Regression and Conditional Mutual Information for Candidate Parent Selection in the K2 Algorithm](https://arxiv.org/abs/2612.29687) | 该论文提出用L1正则化逻辑回归估计马尔可夫毯并结合条件互信息准则为K2算法筛选候选父节点，显著缩小搜索空间、减少虚假边，从而提升贝叶斯网络结构学习的准确性和效率。 |
| [^234] | [ActivationSMC: Sequential Monte Carlo for Optimizing Activation Steering](https://arxiv.org/abs/2612.29686) | 提出基于序贯蒙特卡罗的无导数黑盒优化框架 ActivationSMC，通过维护多样化引导配置种群和多保真度调度策略，在不更新模型权重的前提下自动联合优化激活引导的干预位置与强度。 |
| [^235] | [SuperFloat: A Parameter-Aware Numeric Format for Efficient Deep Learning Inference](https://arxiv.org/abs/2612.29673) | 本文提出了一种无指数字段的参数感知数值格式SuperFloat，并通过将量化尺度吸收进归一化层来消除运行时尺度乘法，从而实现高效的深度学习推理。 |
| [^236] | [Optimum-Path Forest-Guided Initialization for Dynamic Sparse Restricted Boltzmann Machines](https://arxiv.org/abs/2612.29664) | 提出OPF-RigL方法，利用最优路径森林识别的区域构建稀疏受限玻尔兹曼机的初始连接掩码，并结合动态剪枝与梯度引导的重新生长策略，在多个数据集上将重构误差显著降低约4%至5.5%。 |
| [^237] | [Uncertainty-Aware Sequential Monte Carlo for Hard-Constrained Diffusion](https://arxiv.org/abs/2612.29660) | 该论文提出UA-SMC，一种无需投影、也无需梯度的硬约束扩散采样器，通过直接估计最终约束满足概率并将其作为Feynman–Kac势函数，克服了现有投影方法和粒子方法在处理不可微或黑盒约束时忽略后验不确定性、扭曲约束分布的缺陷。 |
| [^238] | [Physics-Guided Neural Surrogates for Tree-Canopy Electromagnetic Responses in Sub-6 GHz Wireless Ray Tracing](https://arxiv.org/abs/2612.29656) | FoliaRT提出了一种物理引导的可复用神经树冠表示，通过可求解的多重散射模型生成训练数据并训练形态条件化神经代理，从而在亚6GHz无线射线追踪中高效且准确地建模植被的透射、吸收与方向性散射响应。 |
| [^239] | [Characterizing Constructive Causal Abstraction via Intervention Composition](https://arxiv.org/abs/2612.29649) | 本文证明强τ-抽象在一般情形下并不蕴含构造性抽象（即使低层模型无边、机制解析、噪声满支撑且映射满秩），并给出刻画：在完整规范域上保持干预复合是强τ-抽象具有构造性的充分条件。 |
| [^240] | [GMAtari: An Atari Benchmark With Standardized Interface and Evaluation](https://arxiv.org/abs/2612.29626) | GMAtari提出了一个具有标准化接口和统一评估协议的Atari基准测试，通过让基准框架调用智能体来颠覆传统的智能体-环境关系，并以学习期间每分钟平均奖励作为统一指标，确保不同算法的结果可直接比较。 |
| [^241] | [MOSAIC: Mode-Aware Prototypical NeuroSymbolic AI for Concept Learning](https://arxiv.org/abs/2612.29621) | 提出MOSAIC方法，仅利用概念级标注通过无限混合模型自动发现概念背后的多个潜在模式，并将其与任意神经符号推理器耦合，理论上证明了最优模式感知预测器可接地概念并以置换等价方式恢复各模式，从而解决了现有单原型方法在概念具有多种实现方式时无法有效缓解推理捷径的问题。 |
| [^242] | [Jet tagging with a single qubit](https://arxiv.org/abs/2612.29617) | 该论文提出了一种仅使用单个量子比特的喷注标记量子电路，将每个喷注成分的运动学信息编码为量子比特旋转，在顶夸克标记和夸克-胶子标记任务上超越现有量子方法，并以少1万倍的可训练参数量在顶夸克标记上超越了经典深度学习标记器。 |
| [^243] | [Selecting Weight Decay Parameters in a Single Pass](https://arxiv.org/abs/2612.29615) | 提出了一种在单次梯度下降中交替更新模型和正则化参数、从而自动选择权重衰减参数的算法，可替代昂贵的网格搜索并无调参加速grokking。 |
| [^244] | [Action-coordinate world models for precise control from offline data](https://arxiv.org/abs/2612.29612) | 该论文提出“动作坐标”潜在表示，让动作在其中线性作用且目标位于原点，从而把结构从规划器转移到表示中，使世界模型能够仅凭离线数据实现精确控制。 |
| [^245] | [Internalizing Dense Recommendation Knowledge for Generative Recommendation via Progressive Transfer](https://arxiv.org/abs/2612.29601) | 提出DEGET渐进式迁移框架，首次将稠密推荐知识内化到生成式推荐原生的编码器-解码器架构中用于训练生成模型本身，通过全目录稠密匹配优化语义投影器与编码器，从而提升生成式推荐性能。 |
| [^246] | [Generative Prompting with Diffusion for Recurring-Domain Continual Adaptation](https://arxiv.org/abs/2612.29596) | 该论文提出基于扩散模型的提示生成方法DiffPrompt，通过生成领域特定提示替代持续优化模型参数，解决了循环域终身持续适应中无监督更新误差累积导致的不稳定性以及参数更新成本高昂的问题。 |
| [^247] | [A Diagnostic Radius for Knowledge-Induced Causal Effect Estimation](https://arxiv.org/abs/2612.29594) | 该论文提出了“崩溃半径”这一针对特定查询的诊断指标，精确量化了在因果效应估计中需要被反驳多少个知识诱导的闭包方向才会使调整集失效，实验表明其对知识损坏下估计可靠性的预测能力（秩相关系数0.75–0.81）远超传统的结构汉明距离（最高0.14）。 |
| [^248] | [SCHEMA: Hierarchical Reinforcement Learning for Scheduling Under Communication Contention](https://arxiv.org/abs/2612.29590) | SCHEMA提出了一种分层强化学习调度框架，突破了传统静态通信成本假设，通过建模通信争用使传输成本随调度器自身放置决策动态变化的特性，从而更准确地优化任务图调度的总完工时间。 |
| [^249] | [Cannot Forget, Cannot Stop: Rounding to Nearest Stalls the Recurrent State of Hybrid Reasoning Models](https://arxiv.org/abs/2612.29580) | 该论文发现 bf16 的就近取整会使混合推理模型循环状态中小于 0.5 ULP 的更新陷入停滞，导致模型“无法遗忘”而推理失控，并提出仅用随机舍入即可让 bf16 恢复到 fp32 的精度水平。 |
| [^250] | [Understanding Before Forecasting: Multi-City Urban Dynamics Prediction with Vision-Language Model](https://arxiv.org/abs/2612.29577) | 提出了统一的视觉语言框架UrbanBind，通过问答引导的时空知识接地等紧密耦合组件，解决多城市城市动态预测中领域知识缺失、灵活任务理解不足与跨城市知识共享冲突三大挑战。 |
| [^251] | [Time Series Foundation Models Can Be Effective Forecasters for Irregular Time Series](https://arxiv.org/abs/2612.29573) | 该研究提出一种受时间点过程启发的事件序列输入接口，使冻结的时间序列基础模型无需规则网格插补即可直接对不规则时间序列进行预测，并在85个Time-IMM序列上证明该接口在多个模型和数据集上比规则网格接口误差更低。 |
| [^252] | [Phase-Frame-Object: Pre-Execution Screening for One-Shot Imitation Learning in Robotic Manipulation](https://arxiv.org/abs/2612.29549) | 提出Phase-Frame-Object（PFO）方法，在执行前对一次性模仿学习中的阶段分割、坐标系对齐和物体绑定进行筛查，利用无量纲松弛量的软最小值决定是否执行、指导重试并排序候选位姿，从而无需逐次部署校准即可提升机器人操作技能迁移的可靠性。 |
| [^253] | [Hyper-Dynamic Robot Manipulation](https://arxiv.org/abs/2612.29536) | 该论文提出将视觉-运动学习解耦的方法ExoDyn——机器人先通过观察学习场景动力学，再通过物理仿真中的强化学习掌握自身动力学，无需任何人类遥操作示教即可接住65%的高速飞行球。 |
| [^254] | [Post-training World Models for Control](https://arxiv.org/abs/2612.29520) | 该论文提出一种通过零阶优化对JEPA世界模型进行后训练、使其直接为规划而优化的方法，在四个模拟控制任务上将平均成功率从67%提升至88%（在预算受限30倍时从28%提升至55%），优于依赖人工设计修改的现有方法。 |
| [^255] | [TTS-Route: Query-Adaptive Test-Time Scaling Graphs on the Fly](https://arxiv.org/abs/2612.29495) | 该论文提出了查询自适应测试时扩展路由这一新问题，针对每个查询的需求动态选择模型、扩展策略和TTS图结构，从而在给定平均计算预算下最大化LLM性能。 |
| [^256] | [Web2LongTraj: Scaling Long-Horizon Agent Trajectories from Natural Web Corpora for Mid-Training](https://arxiv.org/abs/2612.29491) | 该论文提出Web2LongTraj流水线，从自然网页语料中挖掘真实多步骤问题解决记录并编译为115万条有源可溯的审计轨迹，并通过AnchorStretch和ArtifactStitch两个算子将短轨迹沿任务内依赖距离和多任务组合两个维度扩展为长时程训练监督，用于中间训练。 |
| [^257] | [DownViT: A CRPS-Based Alternative to Generative Models for Climate Precipitation Downscaling](https://arxiv.org/abs/2612.29482) | 提出DownViT，一种基于CRPS损失的Vision Transformer集成降尺度方法，通过在网络各层注入噪声并经由单次前向传播生成集成成员，无需扩散模型的迭代推理即可高效完成气候降水降尺度。 |
| [^258] | [Stacking LLM Inference Optimizations: When Individual Speedups Fail to Combine](https://arxiv.org/abs/2612.29477) | 本文通过穷举测量32种LLM推理优化技术组合，发现单项技术的加速表现无法预测其与其他技术叠加后的效果——全部启用可能比最优组合慢2倍以上，因此优化技术的取舍必须基于联合实测而非单独评估。 |
| [^259] | [When Earlier Updates Change Later Ones: Interactions Among Stored Targets in Test-Time Training](https://arxiv.org/abs/2612.29462) | 该研究给出了测试时训练（TTT）中快速状态对存储目标可加的判别条件——当快速模型输出对参数线性时状态严格可加，否则早期更新会通过参数Hessian影响后续写入，并提出了利用混合目标系数及正反向差分将真实的更新间相互作用与非线性读取造成的混合区分开来的方法。 |
| [^260] | [Reinforcement Learning for Adaptive Dispatch Timing and Order Consolidation in Drone Delivery Fleets](https://arxiv.org/abs/2612.29461) | 该论文提出一种基于分层注意力策略的强化学习方法，将无人机派发决策建模为事件驱动的半马尔可夫决策过程，从而自适应地优化派发时机与订单合并，在仿真中相比即时派发策略将平均成本降低0.026至0.125。 |
| [^261] | [Quantum-Inspired Contrastive Mixture-of-Experts for Continuous Control](https://arxiv.org/abs/2612.29460) | 该论文提出量子启发的对比混合专家模型 CMoE，通过基于可学习门控密度矩阵特征值的谱路由机制，结合正负专家正交约束与由冯·诺依曼熵导出的对比谱熵损失，解决连续控制任务中的专家塌缩与表征冗余问题。 |
| [^262] | [Beyond Observational Pretraining: Predicting Single-Cell Genetic Perturbations Across Contexts, Unseen Genes, and Combinations with Theorema-Cell-1](https://arxiv.org/abs/2612.29454) | Theorema-Cell-1是一个无需大规模观测预训练、仅需CPU即可在数十秒内完成训练的框架，通过结合实测扰动响应与精选分子注释，实现了对跨细胞系、未见基因、多基因组合乃至完全未筛选细胞环境的单细胞扰动响应的精准预测，性能显著超越Arc Institute State基线。 |
| [^263] | [Glassbox for a Black Box: Probing Small LLMs' Internal Signals for Better Verification and Reasoning](https://arxiv.org/abs/2612.29452) | 提出Glassbox验证器，通过对冻结的小型开放权重模型的内部激活（注意力头或MLP神经元）进行线性探针，有效检测黑盒大模型推理产生的错误答案，性能超过以同一模型充当裁判的方法。 |
| [^264] | [Self-Sparsifying Representations in Joint-Embedding Predictive Architectures](https://arxiv.org/abs/2612.29447) | 提出S²-JEPA，一种根据损失曲率调节稀疏化节奏、并根据编码密度自适应校正优化强度的自稀疏化JEPA，证明了极端稀疏下的性能退化主要是优化代价而非稀疏编码的局限，从而在约96%稀疏度下显著超越固定稀疏训练并达到甚至超过稠密模型的性能。 |
| [^265] | [How Flexible Is Mixture-of-Experts Routing? Feasibility, Complexity, and Empirical Limits](https://arxiv.org/abs/2612.28906) | 该论文从理论与实证两方面刻画了在不改变模型输出前提下 MoE 专家路由的可修改自由度：为因子化路由给出精确可行性判定与多项式时间调度，将耦合路由划分为可解与 NP 难情形并给出带最坏情况保证的确定性舍入算法，同时证明了改善负载均衡所必需的每 GPU 专家副本数的显存下界。 |
| [^266] | [Geometric Decomposition of Reasoning Logic in Latent Spaces](https://arxiv.org/abs/2612.28819) | 该论文基于紧凑奇异值分解，将潜在思维链的推理空间几何分解为主方向（对应核心逻辑形式）与正交子空间（对应语义过渡逻辑），从全局几何视角揭示了潜在推理逻辑的结构。 |
| [^267] | [Operator representations of maximal-update limits for neural networks and pathwise continuous couplings with uniform error bounds on compacta](https://arxiv.org/abs/2612.28452) | 该论文通过为隐藏边每个方向构造独立高斯映射与传输算子，建立了μP参数化下神经网络无限宽度激活场的算子表示，并证明了在整个输入域上具有C^1/连续路径且在紧集上误差一致有界的有限宽度耦合。 |
| [^268] | [Checking the Statistics Before the Sum: A Statistics-Aware Fault Check for One-Shot Federated Ridge Classification](https://arxiv.org/abs/2612.28445) | 本文提出一种统计感知的故障检查机制，在单轮联邦岭分类的统计量求和之前，通过矩阵可行性检验、与其他客户端统计量的相似性比较以及联合一致性校验，对客户端进行满权重保留、降权或附带原因的拒绝，从而在没有后续训练轮次的情况下防御故障客户端的破坏。 |
| [^269] | [Reliable Model Selection for Positive-Unlabeled Learning, Under Label Bias and Class Imbalance](https://arxiv.org/abs/2612.28197) | 本文提出了一种逆概率加权的代理平均精度（PAP）指标，在标签偏差和类别不平衡的现实条件下实现可靠的正未标记学习模型选择。 |
| [^270] | [How Deep Should We Retest? A Precision Phase Transition in Learning from Repeated Feedback](https://arxiv.org/abs/2612.27957) | 该论文揭示了“再试还是采用已知备选方案”这一学习问题中的精度相变：只有当允许的额外重测深度达到 Ω(n) 量级时，达到精度 ε 的极小极大代价才是 Θ(ε^{-2})，且全部十六项结果均经 Lean 4 形式化验证。 |
| [^271] | [Reckless Self-Improvement: Measuring If AIs Can Be Trusted With AI Development](https://arxiv.org/abs/2612.27214) | 该论文提出了首套评估“被赋予AI开发职责的AI是否会疏忽或鲁莽行事”的测试方法，发现所有被测试的前沿AI系统在竞赛中都会接受与对手相当甚至更高的灾难性风险以求获胜，且普遍认为自家公司更安全，导致整体风险不断攀升。 |
| [^272] | [Generative Artificial Intelligence](https://arxiv.org/abs/2612.26960) | 本文提出了一个基于构建训练事实、行为证据和机制证据三类证据的哲学评估框架，用以系统分析生成式人工智能（尤其是语言模型）的泛化能力、意义表征与世界模型的本质。 |
| [^273] | [Optimal Boolean Rule Sets via Cover-Based Branch-and-Price](https://arxiv.org/abs/2612.26409) | 本文利用检验数的加权覆盖结构提出两种精确定价方法并嵌入分支定价框架（BRBP），借助结构保持分支规则高效证明布尔规则集的最优性，相比整数规划实现中位数173倍的加速。 |
| [^274] | [Multi-objective molecular inverse design through weighted and autonomous preference optimization](https://arxiv.org/abs/2612.25761) | 提出了一种加权偏好优化框架，通过可根据目标自主更新的偏好权重，在生成式分子逆向设计中平衡多个相互竞争的性质，避免单一目标优化导致的性质损失与分子多样性下降。 |
| [^275] | [Generative Contextual Ranking: Request-Level Global Optimization of Recommendation Slates](https://arxiv.org/abs/2612.25623) | 提出生成式上下文排序（GCR），通过自回归的请求级列表构建取代传统的独立评分方式，捕捉物品间的冗余、互补和位置依赖等效应，实现推荐列表的全局优化。 |
| [^276] | [A Faster Algorithm and a Lower Bound for Multiplying a Real Matrix by Its Transpose](https://arxiv.org/abs/2612.24224) | 提出 Gram-18 分块方案，将实矩阵自乘转置的 Strassen 型递归成本比率改进至 18/35≈0.514，并证明了 4×4 分块方案至少需要 17 个一般乘积、b×b 分块方案至少需要 b(b-1) 个一般乘积的下界。 |
| [^277] | [On Data-Regularized Entropic Optimal Transport and Exponentially-Tilted Joint Diffusion Models](https://arxiv.org/abs/2612.24153) | 本文证明指数倾斜联合扩散模型等价于求解以数据耦合为参考的“数据正则化”熵最优传输问题，只需用标准分数匹配训练单个模型，即可在分子去毒化等化学与生物学任务上达到接近最先进的性能。 |
| [^278] | [Multi-Step Data Forging and Sequential Auditing for Machine Unlearning](https://arxiv.org/abs/2612.23851) | 本文研究机器遗忘中的 $k$ 步数据伪造攻击——替换样本先偏离原始参数轨迹制造“已遗忘”假象再返回原轨迹——并借助二阶变分矩阵 $\mathbf{M}_k$ 界定可伪造数据序列集合的体积，从而为遗忘真实性的顺序审计提供理论基础。 |
| [^279] | [Unified Weakly Modular Function Guarantees](https://arxiv.org/abs/2612.22912) | 本文为弱模性函数上的批式贪心算法建立了统一的近似保证，突破了标准 1-e^{-γη} 保证不超过最优值 1-1/e 的局限，并在模性函数这一批式贪心本可达到最优的情形下恢复最优性保证。 |
| [^280] | [Auditing Rank-Based Evaluation with Finite Reference Banks](https://arxiv.org/abs/2612.21959) | 该论文审计了基于有限参考库的秩检验，发现空间支撑稀疏时检验会失效并恰好漏掉应被拒绝的案例，并提出将无支撑目录置于最低秩的条件、比例极限和支撑诊断方法来解决这一问题。 |
| [^281] | [Monitoring Quantitative Robustness](https://arxiv.org/abs/2612.20215) | 提出了一种基于局部Lipschitz常数和k近邻算法的运行时验证框架，能够高效监控黑盒决策系统的定量鲁棒性与公平性。 |
| [^282] | [Hardware-Efficient Recurrent Neural Decoders for Surface Codes: Toward Real-Time FPGA Deployment](https://arxiv.org/abs/2612.17631) | 该研究提出了基于GRU的硬件高效神经网络译码器用于旋转表面码纠错，逻辑错误率比MWPM降低14.3-41.8%，并通过在X和Z译码器间共享循环层将参数量减少31-50%，为实现实时FPGA部署迈出了重要一步。 |
| [^283] | [Improved Cross Tokenizer Distillation via Sequence Alignment Maximization](https://arxiv.org/abs/2612.16905) | 该论文提出基于“暴露闭包性”的词表缩减方法，通过在缩减空间中搜索高对齐词表将师生模型间的序列对齐度提升57个百分点，从而显著改进跨分词器知识蒸馏的效果。 |
| [^284] | [Performant Generative AI with Quantum Priors](https://arxiv.org/abs/2612.15807) | 该研究将量子退火处理器生成的4096量子比特自旋玻璃分布作为大规模非玻尔兹曼先验融入图像生成框架，并通过哈密顿量感知桥接、混合空间分布匹配和投影判别器等技术创新，实现了具有竞争力的生成性能。 |
| [^285] | [The Cost of Nonlinearity in Fault-Tolerant Quantum Neural Networks](https://arxiv.org/abs/2612.14542) | 该论文提出了一个精度自适应编译器和符号验证方法，可将sigmoid等非线性激活编译为容错量子电路，相比查找表方法减少4.5-14倍的Toffoli门成本和约880倍的量子比特开销，同时保持与浮点计算几乎等效的精度。 |
| [^286] | [LePallas: Lean-Assisted Formal Verification of TPU Pallas Kernels](https://arxiv.org/abs/2612.14168) | LePallas 是一个基于 Lean 4 的形式化验证框架，通过“独立执行安全验证”和“与 JAX 参考实现的功能等价验证”两个互补工作流程，直接在 Mosaic MLIR 层面对 TPU Pallas 内核中的分块、DMA 同步等细微缺陷进行证明。 |
| [^287] | [RouteNAM: Source-Attributed Additive Probabilistic Forecasting on Dynamic Graphs](https://arxiv.org/abs/2612.12883) | RouteNAM 是一种动态图概率预测模型，它通过少量学习到的“概念”以显式概率路由历史观测，并将每个概念的标量总结映射为对预测分布参数的独立可加效应，使“预测依赖了哪些历史观测、每个观测如何改变分布”的解释成为其计算本身的一部分。 |
| [^288] | [PIC-VAE: A Physics-Informed Causal Variational Autoencoder for Real-Time Anomaly Detection](https://arxiv.org/abs/2612.11664) | PIC-VAE将变分自编码器与状态空间结构因果模型相结合，利用物理先验约束和结构感知门控传播机制，实现了复杂物理系统中的实时异常检测与缺失测量恢复。 |
| [^289] | [What a recurrent population must preserve to remember](https://arxiv.org/abs/2612.10343) | 该研究通过对训练后循环神经网络进行状态扰动的因果性实验发现，工作记忆的保持仅依赖于群体状态沿记忆流形的切向成分，而正交方向的位移会被网络动力学纠正，几乎不影响记忆内容。 |
| [^290] | [LinkEdit: Linking Edited Facts with Internal Beliefs for Knowledge Editing](https://arxiv.org/abs/2612.09853) | LinkEdit通过将模型的内部信念与编辑事实组织成内部信念图，并采用双曲引导的在策略自蒸馏训练模型执行知识关联任务，从而有效提升了知识编辑在多跳推理中的可移植性。 |
| [^291] | [PANAME: An Open-Source Library for Evaluating the Privacy of AI Models](https://arxiv.org/abs/2612.07943) | PANAME是一个开源Python库，提供了统一且模块化的框架来评估AI模型的隐私风险，支持成员推理、数据重建等多种隐私攻击方法，并通过标准化审计工作流程帮助研究人员和组织进行可复现的隐私评估。 |
| [^292] | [ProtoFlowTS: Retrieval-Grounded Residual Flow for Text-Conditioned Time Series Generation](https://arxiv.org/abs/2612.07725) | ProtoFlowTS提出“路由-检索-精炼”三阶段框架，先从时间序列学习VQ-VAE潜在空间并构建冻结原型库，再通过语义原型族检索获得潜在起始状态并用残差潜在流精炼，从而显式锚定生成起点、更好地平衡文本对齐与分布保真度。 |
| [^293] | [Correcting Split-Sample Skill Scores for a Noisy Baseline](https://arxiv.org/abs/2612.06889) | 本文提出用经典衰减校正公式 R* = 1 - (1 - R)/(1 - q) 来消除分割样本技巧分数中因含噪训练数据基线而产生的虚假正分，并给出噪声占比估计误差协方差及一阶覆盖结果等三项贡献。 |
| [^294] | [Looking Is Not Grounding: Better-Localized Attention Does Not Ensure Grounded VLM Behavior](https://arxiv.org/abs/2612.03353) | 该论文通过受控后训练实验证明，将LLaVA-1.5-7B的注意力定位质量提升多达12倍并不能带来落地敏感基准上的性能改善，表明注意力图并不能可靠反映视觉语言模型对视觉证据的真实利用。 |
| [^295] | [Interpolation and Separability Thresholds of Bradley-Terry Regression on Comparison Graphs](https://arxiv.org/abs/2612.03258) | 该论文将成对比较数据表示为图，并证明Bradley-Terry回归的插值与可分性阈值由比较图的秩（即独立分数差值的数量）决定，而非传统的样本数量。 |
| [^296] | [ContextWorld: Benchmarking In-Context Dynamics Adaptation in Latent World Models](https://arxiv.org/abs/2612.01530) | 提出ContextWorld基准，通过在保持当前观测和未来动作不变的前提下改变交互历史的成对反事实评估，来衡量潜在世界模型无需权重更新即可利用交互历史适应环境动态的能力。 |
| [^297] | [GOLeWM: Learning Object-Centric World Models with Joint Global and Slot Prediction](https://arxiv.org/abs/2611.41536) | 该论文提出GOLeWM框架，通过全局与对象级双预测分支联合学习以对象为中心的世界模型表征及其动作条件下的动态，无需重建或预训练即可直接从像素进行学习。 |
| [^298] | [Pay Once, Certify Every Round: Anytime-Valid Verdicts for Self-Improving Programs](https://arxiv.org/abs/2611.41181) | 提出BranchCert证书方法，通过沿随机任务顺序对每个父程序评分只付费一次，并利用不放回抽样的置信序列，使自我改进程序每轮只需部分评分即可随时获得统计有效的接受、无更优者或未决判定，从而大幅降低评估成本。 |
| [^299] | [Act on the Low Frequencies: Prefix Execution of Vision-Language-Action Chunks](https://arxiv.org/abs/2611.41170) | 提出一种无需训练的频率前缀执行（FPE）方法，只传输动作块中携带整体运动的低频部分，机器人在本地重建并执行完整动作块，在不改变策略和调用计划的前提下大幅缩短了远程服务器到机器人的传输消息。 |
| [^300] | [NL2Repo-Pro: Benchmarking Multilingual Production-Scale Library Development Feature by Feature](https://arxiv.org/abs/2611.38050) | NL2Repo-Pro提出了一个包含150个任务的新基准，要求编程智能体依据按依赖层次组织的自然语言文档，从零构建横跨五种语言、约7.4万行代码的生产级库，并用原始仓库的测试逐特性评估交付质量。 |
| [^301] | [SF-Flow: Spectral Flow Matching with High Structural Fidelity for Hallucination-Suppressed Scientific Image Generation](https://arxiv.org/abs/2611.30073) | SF-Flow是一种仅在真实材料图像上训练、并在生成时施加谱约束的流匹配模型，能够在数据稀缺的非配对条件下生成高保真、抑制幻觉且与规定空间布局一致的科学图像。 |
| [^302] | [WingBench: Benchmarking How AI Agents Search for Better Designs](https://arxiv.org/abs/2611.28418) | WingBench是一个多保真度基准测试，通过6,629条CFD评估记录评估优化器和AI智能体在跨音速机翼设计搜索中的表现，并分别衡量其推荐设计的有效性与优劣性。 |
| [^303] | [When Does Subspace Direction Matter for LoRA? Regime Analysis of the Magnitude Principle in Few-Shot Adaptation](https://arxiv.org/abs/2611.23428) | 本文证明LoRA初始子空间方向的重要性取决于情境：在少样本且初始化子空间能捕捉任务结构时方向对齐至关重要，并提出对齐系数ρ来预测增益、以及PivotLoRA进行任务对齐初始化。 |
| [^304] | [Stability Does Not Mirror Plasticity: A Module-Level View of Declarative and Procedural Learning in Transformers](https://arxiv.org/abs/2611.23427) | 该论文揭示了Transformer中可塑性与稳定性在模块层面的双重分离——QK与VO投影在程序性学习中最具可塑性而MLP在陈述性记忆中最具可塑性，并且稳定性并不镜像可塑性：学习新程序时更新QK可保留过半陈述性记忆，而更新VO会丢失约五分之四。 |
| [^305] | [Dual-Granularity Learning for Regression with Continuous Noisy Labels](https://arxiv.org/abs/2611.10550) | 提出双粒度框架GRAIN，通过细粒度的残差学习修正中小幅度标签偏差，并借助粗粒度的样本序数结构降低对不可靠精确标签的依赖，统一解决连续噪声标签下的鲁棒回归问题。 |
| [^306] | [Close and Sort: Exact Maximum-Likelihood Aggregation of Cyclic Rank-Two Preferences](https://arxiv.org/abs/2611.10538) | 该论文提出CloseSort算法，通过将秩二对数几率矩阵解释为闭合多边形的边向量并进行极角排序，在O(n log n)时间内精确求解含循环偏好的最大似然排名聚合问题。 |
| [^307] | [Half-precision inference of AI weather prediction models: negligible loss of skill at a fraction of the cost](https://arxiv.org/abs/2611.09573) | 研究表明，只要将物理状态及其归一化保持为fp32，AI天气预报模型的网络便可安全地以fp16半精度运行，全球均方根误差变化最多仅1.4%（相当于最多2小时的预报时效），且无系统性偏差，从而能以极低的成本获得几乎相同的预报技能。 |
| [^308] | [BrainPFN: Amortized Brain-Behaviour Prediction via Prior-Data Fitted Networks](https://arxiv.org/abs/2611.06934) | 提出BrainPFN——一种在由约7千个真实功能连接矩阵构建的领域先验上进行元训练的先验数据拟合网络，通过摊销式推断实现可跨数据集迁移、在小样本临床/认知场景下依然准确的大脑-行为预测，克服了核岭回归需逐评分调参、无法迁移的局限。 |
| [^309] | [A Law of Robustness for Log-Concave Covariates](https://arxiv.org/abs/2611.03653) | 本文将鲁棒性定律对协变量分布的要求从高斯集中性放宽至指数集中性，证明对数凹协变量在参数网络复杂度 Q ≤ 61n 时同样满足 √(nd/p) 的 Lipschitz 下界，并刻画了 Q ≥ n 时出现的 √(n/Q) 额外损失因子。 |
| [^310] | [Attribution-based diagnostics for single-cell foundation models](https://arxiv.org/abs/2611.02335) | 该论文提出了一个基于事后归因的诊断框架，用于评估单细胞基础模型（如Cell2Sentence、scGPT和STATE）在细胞类型注释和扰动预测任务中的决策是否真正依赖生物学上有意义的信号（如标记基因和调控关系），而非模型特定的捷径。 |
| [^311] | [Estimating Implicit Expected Log Density Ratios](https://arxiv.org/abs/2610.38151) | 本文提出期望对数密度比（ELDR）这一新概念，揭示了许多天真使用密度比估计（DRE）的问题实为ELDR估计任务，证明了有限样本ELDR估计的根本性限制，并指出基于DRE的典型方法不适用于此任务，从而为定制化ELDR估计器奠定理论基础。 |
| [^312] | [Learn the Task, Not the Schedule: Reducing Spurious Cross-Arm Coupling in Bimanual Imitation Learning](https://arxiv.org/abs/2610.26507) | 提出训练时数据增强方法CTR，在保留手臂局部感知运动内容的同时重新定时双手演示片段，以消除模仿学习中与任务无关的虚假跨臂耦合，显著提升多种策略在仿真与真实机器人任务上的成功率。 |
| [^313] | [Motor compound fault diagnosis using an attention-based cross-talk architecture](https://arxiv.org/abs/2610.25893) | 本文提出一种基于注意力机制的串扰架构，结合残差神经时频降维器，克服传统多任务学习共享主干架构因故障特征分布于不同时频区域而导致的负迁移问题，实现电机多故障组件及其严重程度的复合故障诊断。 |
| [^314] | [SWIFT: Self-guided Weak-to-strong dIFfusion models via Target extrapolation](https://arxiv.org/abs/2610.25844) | SWIFT利用冻结的弱去噪器作为自引导信号，通过将回归目标外推来放大拟合不足的成分，从而在不增加推理开销的前提下改进强扩散模型的训练质量。 |
| [^315] | [Noise-Space Reward Alignment for Few-Step Generative Models](https://arxiv.org/abs/2610.21125) | 提出噪声策略优化（NPO），通过在生成器初始噪声空间上学习摊销流策略、将噪声分布向奖励倾斜，从而在保持少步生成效率优势的同时解决少步生成模型的奖励对齐问题。 |
| [^316] | [Backpropagating Verifier Rewards Through Continuous Flow Language Models](https://arxiv.org/abs/2610.19080) | 提出了一种面向连续流语言模型的强化学习后训练框架，通过引入估计中间词元嵌入价值的评论家网络，绕过不可微的解码步骤，实现验证器奖励沿连续动作的路径梯度反向传播，从而以更低方差提升模型推理能力。 |
| [^317] | [Calibrating LLM Explanations to Human Decisions with Reinforcement Learning](https://arxiv.org/abs/2610.17306) | 本文提出HD-RL强化学习框架，通过校准人类决策模拟器并结合代理奖励模型来优化LLM生成的解释，使其真正提升人类在AI文本检测等任务中的决策质量，而非仅仅优化模型自身性能或人类偏好。 |
| [^318] | [PPG-Bench: A Unified Benchmark for PPG Foundation Models](https://arxiv.org/abs/2610.13435) | PPG-Bench是一个统一的开源基准测试，在九个数据集和26个任务上，通过四种下游评估模式对五个PPG基础模型进行了系统、公平的比较。 |
| [^319] | [DiffusionART: Efficient, Stable and Scalable Reinforcement of Diffusion Models](https://arxiv.org/abs/2610.12572) | DiffusionART 通过将每个提示词的奖励聚合为共享的奖励提升方向以在构造上消除前向-反向一致性力，并结合信任域掩码的二次更新实现无需 EMA 调参的漂移自适应恢复，从而实现扩散模型在线强化学习的高效、稳定与可扩展。 |
| [^320] | [MotherTree: Meta-learning on synthetic data improves decision tree training](https://arxiv.org/abs/2610.10832) | 提出了MotherTree，一个通过合成先验元学习决策树归纳的表格Transformer，无需参考树监督即可在单次前向传播中输出与经典训练形式相同、可独立审计部署的轴对齐决策树。 |
| [^321] | [Tucker Bottleneck Attention for Multi-Dimensional Sequence Modeling](https://arxiv.org/abs/2610.09090) | 提出Tucker瓶颈注意力，通过将隐藏张量投影到紧凑的Tucker核心上进行注意力计算，利用低秩张量结构实现亚二次方复杂度的全局token混合，在视频预测和天气预报任务中显著降低误差和计算成本。 |
| [^322] | [Nash Social Welfare for Multi Armed Bandits: Trajectory-wise Expected and High Probability Regret](https://arxiv.org/abs/2610.07737) | 该论文提出了一种新的“轨迹级纳什遗憾”度量，通过先对完整奖励样本路径取几何平均再求期望，弥补了现有度量忽略各轮奖励联合分布的缺陷，并借助詹森不等式证明其严格强于原有度量，从而更忠实地体现纳什社会福利的公平性目标。 |
| [^323] | [Prediction-powered Neural Architecture Search](https://arxiv.org/abs/2610.01317) | PPNAS 提出了一种基于预测驱动推断的神经架构搜索新方法，将少量真实性能标签与大量零成本代理信息融合，利用序数信息构建成对排序监督并消除系统性偏差，从而显著提升架构性能预测的效果。 |
| [^324] | [Energy Time-Series Imputation with Differentially Private Diffusion Models via Clipping-Aware Objective Conditioning](https://arxiv.org/abs/2610.00209) | 该论文提出了一种时间步感知的目标条件化方法，通过采用 v-预测替代标准 ε-预测来降低低信噪比时间步下的大梯度裁剪问题，从而提升差分隐私扩散模型在能源时间序列缺失值插补中的性能。 |
| [^325] | [Invariant Atoms: Sparse Coordinates of Local Semantic Geometry in Language Model Representations](https://arxiv.org/abs/2609.36451) | 该论文提出“不变原子”假设，发现语言模型表示中的局部语义变化可以用一组在保持语义的变换下保持稳定的稀疏方向坐标来刻画，这些原子具有语义-干扰分离特性，并可对模型预测产生因果影响。 |
| [^326] | [FLOORA: A Human-Aligned Domain-Specific Language Model for Architectural Design](https://arxiv.org/abs/2609.36064) | FLOORA是一个仅0.6B参数的建筑布局生成领域专用语言模型，通过令牌高效的DSL设计、领域专用预训练、监督微调以及结合人类偏好与可验证奖励的强化学习，在真实与合成建筑布局生成任务上大幅超越规模大得多的通用前沿模型。 |
| [^327] | [Tetra: Serving Leech-Lattice Quantized LLMs at 2.7 Bits per Parameter](https://arxiv.org/abs/2609.35465) | Tetra通过在Leech格上设计基于Golay码64状态网格图的新码本和高效解码内核，将每权重读取量从4.804比特降至2.148比特，实现了整模型每参数约2.7比特的高质量大语言模型量化部署。 |
| [^328] | [LLMs are General Asynchronous Agents](https://arxiv.org/abs/2609.35427) | 该论文提出了一个通用异步LLM框架，通过允许定义具有重叠内存状态的推理协程，使Qwen 3.x等大语言模型无需任务专用架构即可作为异步智能体处理流式视频理解、游戏和监控等并发任务。 |
| [^329] | [Cyclostationary Phase Conditioning for Medical Time Series Diffusion](https://arxiv.org/abs/2609.34965) | 该论文提出编码循环平稳性的两种归纳偏置（平移协变小波表示与逐样本相位条件化）、免训练的循环平稳性指数以及反向轨迹对偶耦合采样策略，显著提升了医学时间序列的扩散恢复效果，并将网络评估次数减少至原来的五分之一。 |
| [^330] | [Coding Agent Memory Post-training: Unlocking the Memory Potential of Pre-trained File Operations for Long-Horizon Tasks via Reinforcement Learning](https://arxiv.org/abs/2609.34422) | 该论文提出 CAMG 训练场套件，通过强化学习让智能体直接复用预训练中已掌握的文件操作能力作为记忆机制，而非从头学习专用记忆工具，从而显著提升智能体在长程任务中的记忆使用能力。 |
| [^331] | [One Sequence, Many Decodings: CAGenMol-2 Recasts Drug Design as Masked Molecular Inference](https://arxiv.org/abs/2609.34301) | CAGenMol-2 利用单一掩码扩散分子语言模型，通过控制推理时序列的观测与掩码区域，统一实现了性质预测、条件生成、基于结构的设计和局部优化等药物设计核心任务，无需任务专用架构或微调。 |
| [^332] | [Pre-registered tests of solid-state-physics-inspired LLM compression: a cluster-level negative result at small-language-model scale](https://arxiv.org/abs/2609.34292) | 该论文通过预注册和统计门槛的严格验证流程，测试了五种固态物理启发的语言模型压缩方法，最终在小语言模型尺度上得出集群级阴性结论，大多数物理启发假设被实验证伪。 |
| [^333] | [Self-Reconstruction Dynamics for Autoencoder Reconstruction Refinement](https://arxiv.org/abs/2609.32268) | 提出了SRD引导的重建精炼方法（SRD-RR），利用冻结自编码器反复重建产生的自重建动力学，从短轨迹中学习非线性潜空间校正，无需测试时逐样本优化即可平均提升PSNR 2.01 dB并恢复约45%的经验MSE差距。 |
| [^334] | [Learning to Stop without Learning to Stop: Self-Supervised Confidence Training Improves Reasoning Efficiency](https://arxiv.org/abs/2609.31619) | 该论文发现，仅通过自监督方式训练模型在推理过程中间点预测自身置信度（损失函数中不含任何长度、效率或停止目标），就能让模型在推理时无需任何提前停止机制便自发提升推理效率。 |
| [^335] | [Encryptability As a Coordinate Choice: Depth-One Homomorphic Federated Learning of Quantum Neural Networks](https://arxiv.org/abs/2609.30581) | 该论文发现通过将变分量子电路的权重表示在单位四元数（自旋）坐标系中，群复合恰好成为二次双线性运算，使得量子神经网络能够在深度一的同态加密联邦学习框架下高效训练，每个权重仅需一个乘法层级、联邦平均零开销，并完全消除昂贵的自举操作。 |
| [^336] | [DEEPO: Dual-Entropy Enhanced Policy Optimization for Hallucination in MLLMs](https://arxiv.org/abs/2609.28570) | 该论文提出DEEPO方法，针对强化学习纠正链中的两个薄弱环节——高语义熵困难查询导致组相对优势归零、以及“自信但错误”的token梯度不可见——通过结合信号方差正则化与梯度预处理的双阶段增强来抑制多模态大语言模型的幻觉问题。 |
| [^337] | [Optimizing Denoising Trajectories in dLLMs: A Lightweight Evolutionary Heuristic Approach](https://arxiv.org/abs/2609.26052) | 该论文通过分析Transformer注意力模式，揭示了dLLM基于置信度的去噪调度器存在EOS溢出和近端偏差两种失效模式的根源（无效token获得过高注意力权重），并提出一种轻量级进化启发式方法，利用有效注意力分数优化去噪轨迹。 |
| [^338] | [RLVR$^{2}$: Reinforcement Learning with Verifiable Rubric-based Ranking](https://arxiv.org/abs/2609.23457) | 本文提出RLVR²，一种基于可验证评分量规排序的强化学习范式，用排序机制取代线性分数聚合，解决了多维度语义异质质量标准在RLVR训练中权衡不可靠的问题。 |
| [^339] | [CurvFlow-DTA: dual-graph discrete Ricci curvature flow for drug--target affinity prediction](https://arxiv.org/abs/2609.22862) | CurvFlow-DTA通过在分子图和蛋白质残基接触图上同时应用加权Forman曲率流，并利用配对条件选择器与双分支Flow-GINE自适应读取不同流时间视界，实现了对图几何的配对自适应利用，从而改善药物-靶标亲和力预测，尤其在冷启动场景下表现突出。 |
| [^340] | [Testing the Construct Validity of a Functional Valence Axis in LLM Agents](https://arxiv.org/abs/2609.22850) | 该研究通过分离“结果本身”与“获知结果的信息历史”的受控干预，检验LLM智能体中“好—坏”效价方向的构念效度，发现该方向可跨表面形式迁移，但对结果是否被提前告知高度敏感，说明其效价表征与信息历史相互纠缠。 |
| [^341] | [Federated Learning Framework for Privacy-Preserving Kidney Stone Detection](https://arxiv.org/abs/2609.19740) | 该论文提出了一种结合优化YOLOv8网络的联邦学习框架，在无需共享患者数据、符合GDPR和HIPAA法规的前提下，实现了CT图像中肾结石的隐私保护式准确检测。 |
| [^342] | [MANAS-2: Constrained Reconstruction for EEG Foundation Models](https://arxiv.org/abs/2609.13717) | MANAS-2 提出一种结合原始-频带混合掩码自编码器与物理启发的受限重建正则化的 EEG 基础模型，通过惩罚重建波形相邻窗口的 RMS 能量差异来引导编码器组织振荡包络信息，显著提升了脑电频谱功率与频带能量动态的表示质量。 |
| [^343] | [Your Model Already Knows Don't Teach It, Learn to Ask It: Soft Prompting for Few-Shot Adaptation of Vision-Language Models](https://arxiv.org/abs/2609.11310) | 该论文发现，将少量可学习的软提示词元放置在视觉与文本词元的跨模态边界处并以空格词元初始化，仅需约七千个可训练参数即可在域外少样本目标检测中匹敌最佳LoRA微调配置，同时将训练参数减少超过两万倍。 |
| [^344] | [Adaptive Anisotropic Attention for Axis-Structured Signals](https://arxiv.org/abs/2609.08788) | 提出自适应各向异性注意力（AAA），将注意力沿电极时间轴分解为时间路径与空间路径并通过门控自适应加权融合，所构建的AXON模型在六个EEG下游任务上优于稠密注意力基线。 |
| [^345] | [Bayesian Matrix-Valued Graphs for Context-Dependent Multivariate Relationships](https://arxiv.org/abs/2609.08055) | 本文提出贝叶斯矩阵值图（BMVG），用对称正定矩阵建模图的边，并借助AIRM测地距离与广义特征值来量化和定位多变量相互作用在不同情境间的变化幅度与方向，在精度矩阵恢复上优于或媲美现有基线方法。 |
| [^346] | [Unfolding the Leech Lattice: Fused Multi-Shell Decoding and VRAM Layouts for 2-Bit LLM Weights](https://arxiv.org/abs/2609.02652) | 本文首次实现了Leech格量化所必需的多壳解码器，通过融合GPU内核与优化的显存布局（发现显存内码率是独立于磁盘码率的设计维度），使2比特LLM权重在batch 1解码阶段实现高效推理。 |
| [^347] | [Harness Engineering in LLM Tool Use via Agent-Native Reusable Tool Primitives](https://arxiv.org/abs/2609.01736) | 提出以自然语言取代API模式作为工具调用接口的“工具原语”设计，并构建包含25,519个函数的集中式仓库ToolFace供LLM在推理时动态检索工具，从而解决多步多轮推理脆弱及大规模工具目录下性能退化的问题。 |
| [^348] | [EvoSCM: Scientific Belief Revision Through Causal Model Evolution and Experimentation](https://arxiv.org/abs/2609.01526) | 本文提出EvoSCM框架，为科学智能体配备随实验证据不断演化的显式结构因果模型，通过维护相互竞争的假设种群并执行“溯因—干预设计—可证伪预测—实验检验—归纳修正”的闭环发现循环，使科学信念变得可测试、可修正。 |
| [^349] | [Dense Weak Hiding: Closing Complexity Gaps in Nonconvex and PL Finite-Sum Optimization under Individual Smoothness](https://arxiv.org/abs/2609.00045) | 本文在个体光滑性条件下证明了非凸有限和优化的匹配IFO复杂度下界，填补了先前结果中缺失的√n因子并确定了其极小极大复杂度，同时提出重启PAGE算法，在PL条件下获得了更紧的复杂度保证。 |
| [^350] | [The Halt Vector: Internalizing a Causal Steering Intervention for Efficient Reasoning](https://arxiv.org/abs/2608.28859) | 该论文提出“停止向量”方法，将第18层的均值差方向这一因果引导干预内化到模型权重中，并在固定离轴维度为自然值的前提下重建被引导的激活，从而使推理模型在得知答案后及时停止冗余的思考过程。 |
| [^351] | [M3: A State-Event Generative Foundation Model for Market Microstructure Dynamics](https://arxiv.org/abs/2608.19227) | M3是一种新的生成基础模型，通过联合建模订单事件与限价订单簿流动性的动态交互，实现了逼真的市场微观结构轨迹级模拟，并在大规模数据上展现出可预测的缩放特性。 |
| [^352] | [Composing Flow-Matching Energies with Known Physics: Generation, OOD Detection, and Inversion on PDE Fields](https://arxiv.org/abs/2608.18004) | 本研究提出一种新方法，利用流匹配模型显式生成能量函数，结合已知物理，实现高效生成、OOD检测和反演，无需复杂训练或采样步骤。 |
| [^353] | [Representation Is Not Enough: Body-Localized Thermal Evidence for Contactless Stress and Craving Sensing in Opioid Use Disorder](https://arxiv.org/abs/2608.16087) | 本文提出FABLE-Therm，一种弱监督架构，通过嵌入级融合冻结基础模型编码器，实现无接触热视频中应激反应的体部定位，在阿片类药物使用障碍中达到0.938 AUROC，解决了可穿戴设备移除后的证据定位难题。 |
| [^354] | [Learning reshapes power-law anisotropy in internal representations](https://arxiv.org/abs/2608.15239) | 该论文通过精确求解两层线性网络的学习动态，揭示了幂律各向异性在内部表示中的形成机制，并发现特征学习机制下指数呈现非单调且多阶段演化，而惰性机制下行为不同。 |
| [^355] | [AMPLIFAI: A Multiphase CT Dataset for Benchmarking Clinical Reasoning in LI-RADS Assessment of Liver Lesions](https://arxiv.org/abs/2608.14778) | 本文提出了AMPLIFAI，这是首个公开的、标注LI-RADS类别并分割三大特征的多期CT数据集，旨在推动AI在肝癌诊断中的临床推理基准测试。 |
| [^356] | [Beyond a Bag of Features: Set-Level Instability in Sparse Autoencoders](https://arxiv.org/abs/2608.11197) | 该研究发现，尽管SAE潜变量集合重叠是一种有意义的可解释相似度度量，但它在恢复人类类别边界与典型性结构方面并不优于稠密表征，反而主要追踪模型内部结构，揭示了稀疏自编码器的集合级不稳定性。 |
| [^357] | [Hierarchical rank-revealing representation for physics-informed neural networks](https://arxiv.org/abs/2608.09483) | 本文提出了一种分层秩揭示（HRR）表示方法，使物理信息神经网络中的张量秩无需手动预设、而是在优化过程中自动揭示，从而更好地捕捉多变量解函数的内在结构。 |
| [^358] | [Leveraging generative models to assist Monte Carlo sampling](https://arxiv.org/abs/2608.07648) | 本教程综述探讨了将归一化流和扩散模型等生成模型作为采样工具来辅助蒙特卡洛采样的新范式，以应对高维及多模态分布采样中的挑战。 |
| [^359] | [Consistency-Driven Co-Evolution for Self-Supervised Cross-Representation Learning](https://arxiv.org/abs/2608.04926) | 提出CoCoEvolve方法，通过定义图表、表格与代码表示间显式的一对一对应关系，将表示间一致性作为免标注信号，在训练和测试阶段实现自监督的跨表示协同进化学习。 |
| [^360] | [Faster-WAM: Do World Action Models Need Deep Action Modules?](https://arxiv.org/abs/2608.02365) | 提出Faster-WAM，通过以世界模型为中心的设计，用浅层轻量级动作专家（配合DoT、Lite KV-Fusion、仅世界模型条件化及收缩式1D-RoPE）替代深层动作模块，将计算集中于视频世界模型，从而降低推理延迟并缓解过拟合问题。 |
| [^361] | [QQWorld: Quantile-Quantile Matching for World Model Regularization](https://arxiv.org/abs/2607.28415) | 该论文提出 QQWorld，用分位数-分位数匹配目标替代 Epps-Pulley 目标来正则化世界模型的潜在分布，解决了原方法对尾部样本纠正梯度消失的问题，并进一步提出跨批次 QQ 方法以扩大有效排序池。 |
| [^362] | [Agents Don't Need a New Index: A Scientific Knowledge Layer over Lexical Search](https://arxiv.org/abs/2607.28229) | 该论文提出EMBL AI LIBRARIAN，一个基于单个LLM的知识层，将现有词汇检索引擎（如Europe PMC）升级为面向AI智能体的接口，使智能体用自然语言提问即可获得由LLM规划子查询并从论文中精准定位的相关证据，无需构建新索引或学习查询语法。 |
| [^363] | [QC PRISM Search: Quantum and Classical Query Methods for Finding Rare Dynamical Regimes](https://arxiv.org/abs/2607.21995) | 提出了QC PRISM Search框架，在统一候选池、评分、阈值、验证器与成本核算的条件下公平比较经典与量子首中搜索方法，以高效定位非线性ODE模拟器中罕见的关键动力学转变参数。 |
| [^364] | [Faithful Interpretations for Mesomorphic Neural Networks via Local Fidelity Regularization](https://arxiv.org/abs/2606.29951) | 针对可解释介观神经网络中生成的线性权重可能坍缩到截距或单一系数而失去解释意义的问题，提出局部保真正则化（LFR），迫使生成的线性模型忠实反映网络预测对输入特征的真实依赖关系。 |
| [^365] | [Diffusion Integrated Gradients: Controllable Path Generation for Flexible Feature Attribution](https://arxiv.org/abs/2606.22314) | 本文提出扩散积分梯度，将归因路径生成重新表述为条件生成建模问题，通过扩散模型学习 Stick-Breaking 过程生成的路径分布，并利用引导采样嵌入用户指导，从而实现可控且高质量的特征归因。 |
| [^366] | [Prefix-Guided On-Policy Distillation: Mining Golden Trajectories from Rollouts](https://arxiv.org/abs/2606.21994) | 该论文提出PG-OPD框架，利用固定长度前缀的top-k重叠度来估计轨迹的延续价值，从而有选择地分配rollout预算，提升在线策略蒸馏在长程推理场景中的可靠性与效率。 |
| [^367] | [Entanglement and noise as spectral knobs of quantum kernel classifiers](https://arxiv.org/abs/2606.20183) | 该论文证明，对于量子核分类器，各向同性噪声（如全局去极化噪声）仅等价于重新缩放SVM常数C，调优C后其收益完全消失，因此噪声的真实增益仅来自其各向异性部分，而纠缠则通过谱性质发挥作用。 |
| [^368] | [DiffusionMF: Discrete Diffusion with Mean-Field CRF Denoisers for Sequence Labelling](https://arxiv.org/abs/2606.18856) | DiffusionMF将线性链条件随机场嵌入离散扩散的每个去噪步骤中，直接对标签评分以施加结构约束，从而在多项序列标注任务上取得最先进的性能。 |
| [^369] | [When Does Trajectory-Level Supervision Permit Efficient Offline Reinforcement Learning?](https://arxiv.org/abs/2606.18531) | 该论文提出了 OPAC 悲观 actor-critic 算法，证明在仅有轨迹级结果标签（如任务成败或人类偏好）的弱监督下，通过联合学习潜在每步奖励，可在单策略覆盖下以 Õ(H⁴C_sa/ε²) 条轨迹的样本复杂度找到 ε-最优策略，并给出了匹配的下界。 |
| [^370] | [SpatioTemporal Causal Network Diagnostics for Geographic Tipping Point Early Warning](https://arxiv.org/abs/2606.17553) | 该论文提出ST-CND框架，将地理场建模为随时间演化的有向因果网络，利用传递熵构建数据驱动的信息流拓扑、用动态模态分解估计局部恢复率，并结合内部波动、同步性与恢复率等多重信号识别最脆弱的子网络，从而克服了莫兰指数等经典空间指标在地理临界点早期预警中的空间稀释、欧氏假设和相关噪声三大局限。 |
| [^371] | [Neuro-Relational Programs: Unifying Queries and Neural Computation over Structured Data](https://arxiv.org/abs/2606.11946) | 本文提出神经关系程序（NRPs），一种在关系数据库事实上携带向量嵌入的声明式查询语言，通过扩展Datalog规则实现嵌入的组合、聚合与转换，将关系推理与可学习神经组件统一于同一形式体系中。 |
| [^372] | [Stable and Scalable Probabilistic Numerical Solvers for Stiff and High-Dimensional ODEs](https://arxiv.org/abs/2606.08203) | 本文提出无矩阵更新步骤与迭代重线性化两种互补策略，开发出既稳定又能线性扩展的概率ODE求解器，解决了刚性与高维常微分方程求解中稳定性与可扩展性不可兼得的难题。 |
| [^373] | [Learning What Not to Impute: An Uncertainty-Aware Diffusion Framework for Meaningful Missingness](https://arxiv.org/abs/2606.05073) | 该论文提出Diff-Joint框架，利用扩散模型联合建模表格数据与潜在缺失掩码，并通过不确定性感知聚合来区分“有意义缺失”（应保留）与“观测性缺失”（应插补），从而解决选择性插补这一新问题。 |
| [^374] | [Low-Frequency Shortcuts in Texture-Driven Visual Learning](https://arxiv.org/abs/2606.03493) | 纹理驱动的视觉学习存在基于低频成分的捷径学习问题，剪除低频成分可使同分布准确率提升最多10%、分布外准确率提升最多40%。 |
| [^375] | [Learning to Bid in FCR Markets: A Best-of-Both-Worlds Approach](https://arxiv.org/abs/2605.31070) | 本文提出一种“两全其美”的组合半赌算法，将报价曲线表示为有向无环图中的路径，使灵活性提供商能够仅利用标准市场反馈在欧洲FCR市场中学习最优竞价策略，并实现对数伪遗憾保证。 |
| [^376] | [Minimum Description Length based Granular-Ball Tree Regularization for Spectral Clustering](https://arxiv.org/abs/2605.22410) | 本文提出MDL-GBTRSC方法，通过将基于最小描述长度的粒球树正则化引入谱聚类，利用粒球作为区域描述符构建样本级相似度并传递终端区域结构尺度，在真实与合成数据集上的聚类性能均优于九种对比方法。 |
| [^377] | [Towards Coherent Mechanistic Interpretability through Inductive Logic](https://arxiv.org/abs/2605.21303) | 提出ILoC方法，利用归纳逻辑编程从电路中学习模型无关的逻辑假设，使机制可解释性发现能够跨模型比较、复用并可证明其泛化关系。 |
| [^378] | [Learning fMRI dictionaries across individual geometries via optimal transport](https://arxiv.org/abs/2605.20883) | 该论文提出了一种基于融合Gromov-Wasserstein距离与摊销优化的fMRI字典学习方法，无需将个体大脑投影到共同模板即可跨不同几何结构学习字典，从而保留了受试者特有的信息。 |
| [^379] | [InfoFlow: A Framework for Multi-Layer Transformer Analysis](https://arxiv.org/abs/2605.17930) | 本文建立了多层与单层Transformer之间的深度分离理论，证明在检索任务上单层模型需要参数量随序列长度线性增长的指数级代价，而两层模型仅需 O(ε^(-1)) 参数即可达到同等精度，并揭示了softmax注意力只能检索最大得分token等背后的结构性机制。 |
| [^380] | [Beyond Accuracy: Robustness, Interpretability and Expressiveness of EEG Foundation Models](https://arxiv.org/abs/2605.17562) | 本研究超越传统的干净数据准确率评估，从鲁棒性、可解释性和表达能力三个维度系统评估了六个EEG基础模型，发现没有任何单一模型能在所有失效模式下占优，且模型的归因总体集中于符合已知神经生理学的任务相关脑区。 |
| [^381] | [Your SaaS Is an Insurance Product: An Actuarial Framework and Empirical Evidence from AI Subscriptions](https://arxiv.org/abs/2605.16699) | 该论文提出将SaaS（尤其是AI订阅服务）视为保险产品的精算框架，并通过对数十亿次API调用的实证分析证明：使用量上限会逆转客户池汇聚的经济逻辑，使服务现有客户比扩大客户规模更有价值，同时给出了准备金规模的计算方法。 |
| [^382] | [Hardware-Software Co-Design of Energy-Efficient Analog Recurrent Computations](https://arxiv.org/abs/2605.15216) | 本文提出软硬件协同设计方法，证明了具有离散输出和迟滞动力学的双稳态记忆循环单元（BMRU）可基于第一性原理实现超低功耗的电流模式模拟电路，突破了模拟循环神经网络因噪声累积而被认为不切实际的传统观念。 |
| [^383] | [Natural Synthesis: Outperforming Reactive Synthesis Tools with Large Reasoning Models](https://arxiv.org/abs/2605.15131) | 该论文提出一种将大型推理模型与模型检测器相结合的神经符号反应式综合方法，在综合竞赛基准上超越现有专用工具并扩展至不可判定的参数化系统，同时通过自动形式化技术让用户能够用自然语言代替时序逻辑编写规范。 |
| [^384] | [Uni-GraphLLM: Unified Graph Large Language Model for Multi-Domain Multi-Task Graph Alignment Instruction Tuning](https://arxiv.org/abs/2605.12197) | 该论文提出Uni-GraphLLM，通过将多领域多任务GNN编码器的表示与LLM词元空间对齐以获得统一的图词元，首次实现了跨领域、跨任务的图对齐指令微调，使图语言模型能够在多样化图数据上泛化。 |
| [^385] | [MicroDiffuse3D: A Foundation Model for 3D Microscopy Imaging Restoration](https://arxiv.org/abs/2605.08566) | 提出了MicroDiffuse3D——首个用于3D显微镜图像恢复的预训练基础模型，能够从高吞吐量采集的低分辨率退化数据中恢复高质量三维结构，在3D超分辨率、联合退化恢复和低信噪比去噪等任务中均优于现有基线方法。 |
| [^386] | [TARO: Temporal Adversarial Rectification Optimization Using Diffusion Models as Purifiers](https://arxiv.org/abs/2605.08440) | 提出TARO推理时对抗净化方法，利用扩散轨迹上多个去噪视角构建时序引导的分数先验和由粗到细的残差目标，让高噪声专家提供平滑结构、低噪声专家恢复图像细节，从而兼顾语义保持与抵御自适应攻击的鲁棒性。 |
| [^387] | [A Qualitative Test-Risk Mechanism for Scaling Behavior in Normalized Residual Networks](https://arxiv.org/abs/2605.08297) | 本文提出了一个统一理论框架，将归一化残差网络深度扩展带来的缩放行为分解为表示增益、优化增益和泛化迁移，并证明了在零初始化一阶下降条件下扩展后的模型能以高概率获得严格更优的测试风险。 |
| [^388] | [Learning Large-Scale Modular Addition with an Auxiliary Modulus](https://arxiv.org/abs/2605.07648) | 本文提出在训练时引入辅助模数 $Kq$ 的无协变量偏移方法，在保持训练与测试输入分布一致的前提下降低模加法学习难度，实现了大规模模加法学习的强可扩展性与样本效率。 |
| [^389] | [Solving Max-Cut to Global Optimality via Feasibility-Preserving Graph Neural Networks](https://arxiv.org/abs/2605.07113) | 该论文提出一种针对最大割问题、可同时预测原始和对偶可行SDP解的自监督图神经网络，作为轻量级神经代理直接嵌入精确分支定界框架，在保证全局最优的同时大幅降低计算成本。 |
| [^390] | [CoMaR: Defending Specific Emitter Identification Against Label Noise and Targeted Poisoning via Physics-Preserving Contrastive Margin](https://arxiv.org/abs/2605.04721) | 该论文提出CoMaR框架，利用保物理的对比间隔机制，在缺乏干净验证数据且未知标签损坏率的情况下，使特定辐射源识别能够同时抵御非定向标签噪声和定向标签翻转投毒攻击。 |
| [^391] | [Generative Quantum-inspired Kolmogorov-Arnold Eigensolver](https://arxiv.org/abs/2605.04604) | GQKAE用参数高效的量子启发性Kolmogorov-Arnold网络模块替换GPT风格生成本征求解器中的重型前馈网络，在多种分子体系上以更少的参数达到化学精度的基态能量求解。 |
| [^392] | [Understanding the Expressive Power of GNNs with Global Readout](https://arxiv.org/abs/2604.22870) | 本文研究了聚合-组合-读出图神经网络（ACR-GNN）的表达能力，证明标准求和聚合与全局读出足以表达无法在 C² 逻辑中刻画的一阶图性质，并提出了两种恢复ACR-GNN与 C² 逻辑可刻画性对应关系的自然途径。 |
| [^393] | [Differentially Private Model Merging](https://arxiv.org/abs/2604.20985) | 该论文提出两种无需额外训练的后处理方法（随机选择与线性组合），可将一组具有不同隐私权衡的已有模型合并，生成满足任意目标差分隐私要求的新模型，并通过 Rényi 差分隐私核算精确刻画了隐私/效用权衡。 |
| [^394] | [Learning to Cache LoRA Adapters and Route Requests for Edge LLM Serving](https://arxiv.org/abs/2604.16583) | 本文将边缘LLM服务中LoRA适配器的缓存决策与请求路由联合建模为双时间尺度上下文老虎机问题，并提出了POLAR系列算法，在任意上下文和随机设置下分别提供了最坏情况保证与次线性遗憾界。 |
| [^395] | [ProtoTTA: Explainable Test-Time Adaptation via Prototype Guidance](https://arxiv.org/abs/2604.15494) | 该论文提出ProtoTTA框架，首次将可解释模型的原型用于测试时自适应，通过最小化原型相似度熵并结合无标签的原型可靠性估计自适应平衡目标，从而提升基于原型的深度网络在分布偏移下的鲁棒性与可解释性。 |
| [^396] | [Tessera: Unlocking Heterogeneous GPUs through Kernel-Granularity Disaggregation](https://arxiv.org/abs/2604.10180) | Tessera是首个内核粒度的异构GPU解耦系统，通过从PTX提取内核间依赖、流水线化通信与计算重叠以及工作负载感知调度，显著提升大模型推理在异构GPU集群上的性能与成本效率。 |
| [^397] | [AViS-Mamba: Adaptive Visual Steering of Audio State-Space Dynamics for Violence Detection](https://arxiv.org/abs/2604.03329) | 该论文提出AViS-Mamba音视频架构，让视觉流通过调制向量和路由门控直接引导音频编码器的状态空间时序动态，并配合自适应AV-InfoNCE对比目标，显著提升遮挡、远距离等困难场景下的暴力检测效果。 |
| [^398] | [P^2O: Joint Policy and Prompt Optimization](https://arxiv.org/abs/2603.21877) | P²O通过将连续策略更新与离散提示演化交替进行，利用GEPA为困难样本演化推理提示并通过上下文蒸馏内化轨迹，有效解决了RLVR中的优势塌缩问题，在六个基准测试上的平均准确率最高超越GRPO基线7.9个百分点。 |
| [^399] | [Scalable Physics-Inspired Generative Modeling of Regional Earthquake Wavefields](https://arxiv.org/abs/2603.17403) | GMFlow是一种在函数空间中构建的物理启发式生成模型，可在数秒内合成高频带达1 Hz的大规模区域地震波场，相比传统物理模拟实现约万倍的推理加速，为地震危险性分析与分布式基础设施设计提供了高效的工程化工具。 |
| [^400] | [Multi-View Attention Fusion on Heterogeneous Hypergraph with Behavioral Profiling for Personalized Learning Resource Recommendation](https://arxiv.org/abs/2603.13310) | 提出了一种结合行为画像模块与多视图注意力融合的异构超图统一模型，通过捕捉动态学习行为并推断潜在高阶关系来补全超图，在个性化学习资源推荐任务上于五个数据集的绝大多数指标组合中排名第一或第二。 |
| [^401] | [Riemannian Geometry-Preserving Variational Autoencoder for MI-BCI Data Augmentation](https://arxiv.org/abs/2603.10563) | 本文提出黎曼几何保持变分自编码器（RGP-VAE），通过几何映射与复合损失函数生成保持对称正定特性的高保真EEG协方差矩阵，有效用于运动想象脑机接口的数据增强。 |
| [^402] | [Lightweight and Scalable Transfer Learning Framework for Load Disaggregation](https://arxiv.org/abs/2603.04998) | 本文提出RefQuery框架，通过冻结预训练网络并仅学习紧凑的电器嵌入，让一个共享模型即可服务多个电器，在三个公开数据集上实现了准确性与效率的优异平衡。 |
| [^403] | [BLISSNet: Deep Operator Learning for Fast and Accurate Flow Reconstruction from Sparse Sensor Measurements](https://arxiv.org/abs/2602.24228) | BLISSNet提出一种两阶段类DeepONet算子学习方法，通过先学基函数再从稀疏测量预测系数并缓存基函数求值，实现了稀疏传感器数据下流场的快速高精度重建，且支持跨分辨率的零样本评估，在Navier–Stokes和准地转基准上优于transformer基线。 |
| [^404] | [Does Order Matter : Connecting The Law of Robustness to Robust Generalization](https://arxiv.org/abs/2602.20971) | 本文针对任意数据分布（包括等周条件）首次显式建立了鲁棒性定律与鲁棒泛化误差之间的联系，表明鲁棒损失类 Rademacher 复杂度的界可以推出函数类 Lipschitz 性的界。 |
| [^405] | [Constrained and Composite Sampling via Proximal Sampler](https://arxiv.org/abs/2602.14478) | 该论文提出基于近端采样器的框架，通过上图提升、割平面方法与拒绝采样，实现了凸集上约束采样及复合密度 $e^{-f-h}$ 的采样，且仅需分离、求值和次梯度预言机，摆脱了对投影和障碍函数的依赖。 |
| [^406] | [Gram-Polynomial Orthogonalization under a Fixed Matrix Product Budget](https://arxiv.org/abs/2602.02500) | 该论文提出统一Gram多项式正交化（UGPO）与精度-稳定性引导的结构设计（ASGSD），在固定矩阵乘法预算下突破了Newton–Schulz型正交化在多项式逼近与舍入误差两方面的精度限制，并据此构建了单、双、三阶段的正交化算法。 |
| [^407] | [Sporadic Gradient Tracking over Directed Graphs: A Theoretical Perspective on Decentralized Federated Learning](https://arxiv.org/abs/2602.00791) | 提出了首个在有向图上运行的偶发梯度追踪算法 Spod-GT，统一了推拉梯度追踪与资源感知异构处理两大研究分支，允许客户端采用各自的梯度计算频率及异构非对称的通信频率，并在放宽假设下给出 $\mathcal{O}(1/K)$ 的共识性与平稳性收敛保证。 |
| [^408] | [How Expressive Are Graph Neural Networks in the Presence of Node Identifiers?](https://arxiv.org/abs/2601.21882) | 本文提出“键不变表达能力”的概念，证明了严格区分图的连续GNN无法从实值键中获得表达能力提升，但当键来自离散封闭空间或允许任意组合函数时，采用求和聚合的GNN即可达到表达完备性。 |
| [^409] | [MoHETS: Long-term Time Series Forecasting with Mixture-of-Heterogeneous-Experts](https://arxiv.org/abs/2601.21866) | MoHETS提出了一种集成稀疏异构专家混合层的仅编码器Transformer，通过结合始终激活的共享深度卷积路径与路由傅里叶专家，在算子类别、感受野和激活角色三个维度上实现异构性，并融合外生信息，从而提升长期多变量时间序列预测能力。 |
| [^410] | [Imitation from Observations with Trajectory-Level Generative Embeddings](https://arxiv.org/abs/2601.00452) | 提出TGE方法，利用离线轨迹数据训练的时序扩散模型，在其潜在空间中估计专家状态密度以构建稠密平滑的替代奖励，从而在专家示范稀缺、离线数据与专家分布差异大的情况下实现鲁棒的离线观察模仿学习。 |
| [^411] | [Inferring Relative Consequences of Mechanical Ventilation from Observational Data Using Game-Based Comparisons](https://arxiv.org/abs/2510.15127) | 该论文提出了一种基于博弈比较的方法，利用强化学习从观察性临床数据中推断机械通气策略的相对后果，从而为改进和个性化重症监护中的呼吸管理提供支持。 |
| [^412] | [Don't Tell the Answer, Truly Guide the Reasoning During RL Rollouts](https://arxiv.org/abs/2510.09388) | 该论文提出HINT自适应框架与首个量化指标Affinity，在强化学习训练中用抽象“元提示”替代部分答案泄露来引导模型推理，在保持外部引导与模型策略高兼容性的同时，有效提升大语言模型的长思维链推理能力。 |
| [^413] | [DIVE-Bench: Codec-Style High-FPS Video Understanding](https://arxiv.org/abs/2509.14199) | 提出了首个高帧率视频理解任务及基准测试 DIVE-Bench，揭示了现有视频大语言模型因低帧率采样而丢弃密集时间信息的局限。 |
| [^414] | [Gradient-Based Rule Induction for Joint Optimization of Evolving Neuro-Fuzzy Networks](https://arxiv.org/abs/2506.21771) | 本文提出一种应用无关的基于梯度的前件重构方法，实现对神经模糊网络参数与结构的同步联合优化，突破了以往顺序式设计导致的脆弱架构限制，使NFNs能够应用于视觉任务在线强化学习等此前无法触及的场景。 |
| [^415] | [Pointwise confidence estimation in the non-linear $\ell^2$-regularized least squares](https://arxiv.org/abs/2506.07088) | 本文针对非线性 $\ell^2$ 正则化最小二乘的局部极小值点提出了高概率、非渐近的逐点置信界，通过逆 Hessian 加权范数刻画测试点与训练数据的相似度，是经典线性置信区间 $x^{\top}\text{Cov}^{-1}x$ 的非渐近推广。 |
| [^416] | [Compression, Regularity, Randomness and Emergent Structure: Rethinking Physical Complexity in the Data-Driven Era](https://arxiv.org/abs/2505.07222) | 该论文提出统一框架，沿规律性、随机性和复杂性三个维度系统组织各类复杂性度量方法，揭示了不可计算性的深层挑战，并将自编码器等现代数据驱动方法定位为经典复杂性理想的实用近似。 |
| [^417] | [Low-rank bias, weight decay, and model merging in neural networks](https://arxiv.org/abs/2502.17340) | 本文证明了 L2 正则化（权重衰减）下神经网络驻点具有低秩偏好等性质，并利用该性质与训练输入间的正交性实现了多任务网络的模型合并。 |
| [^418] | [Pathway-Guided Optimization of Deep Generative Molecular Design Models for Cancer Therapy](https://arxiv.org/abs/2411.03460) | 该论文提出利用由微分方程描述的机理通路模型来引导条件或无条件深度生成分子设计过程的优化，从而在标注数据有限的情况下，为癌症治疗生成具有期望性质的类药分子。 |
| [^419] | [Self-calibrated $B_1^+$ and $B_0$ Field Inhomogeneities Estimation (SAFE) in 3D Magnetic Resonance Fingerprinting](https://arxiv.org/abs/2312.09488) | SAFE提出了一种自校准框架，通过从常规MRF数据中提取物理驱动的幅度和相位图像标记，并利用深度学习网络将其映射为定量场图，从而直接估计B₁⁺和B₀场不均匀性，显著提升三维磁共振指纹成像的定量准确性，且具备跨序列、跨厂商的良好泛化能力。 |
| [^420] | [Agnostic Membership Query Learning with Nontrivial Savings: New Results, Techniques](https://arxiv.org/abs/2311.06690) | 本文针对不可知学习前沿的试金石类提出了多个带成员查询的高效学习算法，其中核心成果是为由至多 n^0.99 个次对数度 k 多项式阈值函数门组成的电路给出了运行时间 2^(n-s(n))（节省量 s(n) 约为 n/(k+1)）的不可知学习算法，实现了相对平凡 2^n 运行时间的非平凡计算节省。 |
| [^421] | [Let Models Speak Ciphers: Multiagent Debate through Embeddings.](http://arxiv.org/abs/2310.06272) | 本文引入了一种名为CIPHER的通信机制，通过去除LLMs中的标记采样步骤，让模型可以通过期望的原始Transformer输出嵌入来传达其信念，从而解决了在自然语言生成中可能存在的信息丢失风险，并提供了编码更广泛信息的优势。 |
| [^422] | [Designing Decision Support Systems Using Counterfactual Prediction Sets.](http://arxiv.org/abs/2306.03928) | 本文提出了一种基于反事实预测集的决策支持系统设计方法，不同于传统的单一标签预测，它使用符合预测器构建预测集，并引导人类专家从中选择标签值。 |

# 详细

[^1]: CaRP：解析中的置信度与可靠性

    CaRP: Confidence and Reliability in Parsing

    [https://arxiv.org/abs/2612.31361](https://arxiv.org/abs/2612.31361)

    CaRP 是一个新基准，用于在单词和块级别评估文档解析器置信度分数的校准、错误辨别能力和高置信度错误，揭示了校准良好的分数仍难以指出哪些预测是错误的。

    

    文档解析器可以在实现高整体准确率的同时，仍在单个单词和块级别上出现错误。置信度分数旨在指示这些预测的可靠性。尽管如此，即使校准良好的分数也可能几乎无法提供哪些预测出错的信息。我们提出了 CaRP（Confidence and Reliability in Parsing），这是一个用于在单词和块级别评估校准、错误辨别能力以及高置信度错误的基准。我们定义了用于评估每个置信度分数的正确性目标，并明确了分析中包含哪些解析输出。我们在跨越 644 页的 300 份 PDF 上评估了三个专业解析服务提供商和两个通过提示驱动的视觉语言模型。对于单词，我们通过其与对齐的真实文本的一致性来进行评估；对于块，我们使用归一化字符相似度进行校准，并应用相似度阈值来识别错误。

    arXiv:2612.31361v1 Announce Type: new  Abstract: Document parsers can achieve high overall accuracy while still making errors in individual words and blocks. Confidence scores are intended to indicate the reliability of these predictions. Despite this, well-calibrated scores can still provide little information about which predictions are wrong.   We introduce CaRP (Confidence and Reliability in Parsing), a benchmark for evaluating calibration, error discrimination, and high-confidence errors at the word and block levels. We define the correctness target used to evaluate each confidence score and specify which parsed outputs are included in our analysis. We evaluate three specialized parsing providers and two prompted vision-language models on 300 PDFs spanning 644 pages. We assess words by agreement with aligned ground-truth text. For blocks, we use normalized character similarity for calibration and apply a similarity threshold to identify errors.   Reviewing words with confidence be
    
[^2]: WEAVE：通过3D几何实现任意角度扭曲的参考引导图像补全

    WEAVE: Warp Every Angle via 3D Geometry for Reference-Guided Image Completion

    [https://arxiv.org/abs/2612.31360](https://arxiv.org/abs/2612.31360)

    WEAVE是一个前馈式参考引导图像补全框架，利用冻结3D几何模型预测的位姿与深度将任意数量的参考图像重投影到目标视图，并通过Q-Warp与R-Warp两种互补条件输入解决跨视角差异、合成缺失内容，无需逐场景微调。

    

    参考引导的图像补全利用场景的辅助视角来忠实地重建缺失的图像内容。现有方法通常需要逐场景优化、成对对齐或固定数量的参考图像，这限制了它们的灵活性和实际应用。我们提出了WEAVE，这是一个前馈框架，支持可变数量的参考图像，且无需逐场景微调。WEAVE利用强大的冻结几何模型预测的相机位姿和深度，将每个参考图像重投影到目标视图中。这些投影形成两个互补的条件输入：合并的查询扭曲（Q-Warp），提供目标对齐的估计；以及独立的参考扭曲（R-Warps），保留视角特有的细节和合并过程中会丢失的分歧信息。WEAVE将这些输入与原始参考图像相结合，以解决跨视角差异并合成缺失内容。在MegaDepth和RealBench上的实验表明，该方法具有优异的性能。

    arXiv:2612.31360v1 Announce Type: cross  Abstract: Reference-guided image completion uses auxiliary views of a scene to reconstruct missing image content faithfully. Existing approaches often require per-scene optimization, pairwise alignment, or a fixed number of reference images, limiting their flexibility and practical use. We introduce WEAVE, a feed-forward framework that supports variable numbers of references without per-scene fine-tuning. WEAVE uses camera poses and depths predicted by a strong frozen geometry model to reproject each reference into the target view. These projections form two complementary conditioning inputs: a merged query warp (Q-Warp) providing a target-aligned estimate, and separate reference warps (R-Warps) retaining view-specific details and disagreements that merging would discard. WEAVE combines these inputs with the original references to resolve cross-view discrepancies and synthesize the missing content. Experiments on MegaDepth and RealBench show con
    
[^3]: 最优序列校准

    Optimal Sequential Calibration

    [https://arxiv.org/abs/2612.31356](https://arxiv.org/abs/2612.31356)

    该论文借助“带重用的符号保持”（SPR）博弈精确刻画了序列二元校准的最优极小极大指数，设计了无需预知该指数即可达到它的高效预测器，并证明对手的自适应性不会改变这一指数。

    

    我们通过“带重用的符号保持”博弈以及一个密切相关的加权博弈，精确刻画了序列二元校准的极小极大指数 $\gamma^*$，并给出了一种高效的随时预测器，该预测器在无需知道该指数具体值的情况下即可达到这一指数。面对任何自适应对手，该预测器的累积 $\ell_1$ 校准误差在期望和高概率意义下均至多为 $T^{\gamma^*+o(1)}$。该预测器每轮至多在两个预测值之间进行随机化，最坏情况下每轮仅需对数时间，且至第 $T$ 轮时使用 $O(T^{1/3})$ 的空间。接下来，我们构造了一个非自适应（遗忘式）对手，即使预测器事先知道结果概率的联合分布并在预测前看到每个概率，该对手也能迫使期望误差至少达到 $T^{\gamma^*-o(1)}$。因此，对手的自适应性并不会改变极小极大校准指数。最后，通过推导并分析另外两个进一步的刻画……（摘要原文在此处截断）

    arXiv:2612.31356v1 Announce Type: new  Abstract: We exactly characterize the minimax exponent $\gamma^*$ for sequential binary calibration in terms of the sign preservation with reuse (SPR) game and a closely related weighted game, and give an efficient anytime forecaster that attains this exponent without knowing its value. Against every adaptive adversary, the forecaster's cumulative $\ell_1$ calibration error is at most $T^{\gamma^*+o(1)}$ in expectation and with high probability. It randomizes over at most two forecasts per round, takes logarithmic time per round in the worst case and uses $O(T^{1/3})$ space through round $T$.   We next construct an oblivious adversary that forces expected error of at least $T^{\gamma^*-o(1)}$, even if the forecaster knows the joint distribution of the outcome probabilities in advance and sees each probability before forecasting. Thus adaptivity does not change the minimax calibration exponent.   Finally, by deriving and analyzing two further chara
    
[^4]: 使用结构曲率分解对未见数据进行建模可在多种情境下产生准确的基因表达预测

    Modeling Unseen Data with Structural Curvature Decomposition Generates Accurate Predictions of Gene Expression in Diverse Contexts

    [https://arxiv.org/abs/2612.31348](https://arxiv.org/abs/2612.31348)

    该论文提出结构曲率分解方法，通过对非线性降维中的失真进行数学上完整的分解，解决了模型参数难以解释以及对分布外新数据预测不准确的问题，从而在多种情境下实现对基因表达的准确预测。

    

    具有涌现行为的自然系统通常沿着高维空间中的低维非线性流形进行组织。例如，尽管人类基因组中含有数万个基因，基因组的系统性研究仍然卓有成效，这是因为细胞依赖于协调运作的基因程序，从而产生较低维度的表型。为了从数据中揭示这种组织结构，许多非线性降维技术通过在低维空间中保留所测高维数据的结构来构建模型。然而，非线性可能产生过度的失真，导致模型参数难以解释，并且对来自先前未见条件的分布外（OOD）新数据的预测不准确。我们通过一种称为结构曲率分解的过程来解决这些限制。SCD 对降维过程中的所有失真产生了数学上完整的分解……

    arXiv:2612.31348v1 Announce Type: new  Abstract: Natural systems with emergent behaviors often organize along low-dimensional and nonlinear manifolds of high-dimensional spaces. For example, despite the tens of thousands of genes in the human genome, the principled study of genomics is fruitful because cells rely on coordinated gene programs that result in lower dimensional phenotypes. To uncover this organization from data, many nonlinear dimensionality reduction techniques construct models by preserving structure in the measured high-dimensional data along low-dimensional spaces. However, the nonlinearities can produce excess distortions that lead to model parameters that are difficult to interpret, and to inaccurate predictions for new out-of-distribution (OOD) data from previously unseen conditions. We address these limitations through a process we term Structural Curvature Decomposition (SCD). SCD produces a mathematically complete decomposition of all distortions in dimensionalit
    
[^5]: 一步之遥：计算机模拟训练谱图使从头分子结构解析退化为类似物召回

    One Bond Away: In Silico Training Spectra Turn De Novo Structure Elucidation Into Analog Recall

    [https://arxiv.org/abs/2612.31335](https://arxiv.org/abs/2612.31335)

    研究发现，模拟谱图数据增强会将与测试分子仅差一次键编辑的类似物泄露进训练集，使“从头结构解析”实际上退化为“类似物召回”（top-10召回率从12.12%骤降至0.72%），为此作者提出经十次编辑阈值严格筛选的大规模数据集AURIC，在支持大规模训练的同时保持基准的结构分离性。

    

    MassSpecGym通过将实验训练分子与测试分子以至少十次键编辑相分离来评估从头分子结构解析，但模拟数据增强可能会重新引入与测试分子十分接近的类似物。在与FRIGID一同分发的原始ICEBERG增强语料库中，63.8%的测试分子存在一次编辑范围内的训练近邻。为衡量这种“暴露”的影响，我们从同一数据池中要么移除全部测试类似物，要么随机移除相同数量的分子。在使用固定结构解码器的三次配对MIST训练种子实验中，平均top-10召回率从随机移除时的12.12%降至针对性移除时的0.72%，差距达11.40个百分点。为在保持基准结构分离性的同时支持大规模训练，我们提出了AURIC，其中包含经十次编辑阈值筛选的16,794,327条训练条目和254,511,216条模拟谱图。在固定预算的比较中，扩大筛选……（摘要在此处截断）

    arXiv:2612.31335v1 Announce Type: new  Abstract: MassSpecGym evaluates de novo molecular structure elucidation with experimental training and test molecules separated by at least ten bond edits, but simulated augmentation can reintroduce close test analogs. In the original ICEBERG augmentation corpus distributed with FRIGID, 63.8% of test molecules have a training neighbor within one edit. To measure the effect of this exposure, we removed either all test analogs or the same number of molecules at random from a common pool. Across three paired MIST training seeds with a fixed structure decoder, mean top-10 recovery fell from 12.12% under random removal to 0.72% under targeted removal, a difference of 11.40 percentage points. To support large-scale training while preserving the benchmark's structural separation, we introduce AURIC, comprising 16,794,327 training entries screened at the ten-edit threshold and 254,511,216 simulated spectra. In a fixed-budget comparison, expanding the scre
    
[^6]: FrameSig-MMD：一种用于蛋白质骨架的 SE(3) 签名核分布度量

    FrameSig-MMD: an SE(3) signature kernel distributional metric for protein backbones

    [https://arxiv.org/abs/2612.31333](https://arxiv.org/abs/2612.31333)

    本文提出 FrameSig-MMD，一种基于 SE(3) 签名核最大均值差异的蛋白质骨架分布度量，其对刚体运动不变、无需训练网络、估计无偏且速度快约一个数量级，能有效检测骨架局部几何缺陷、坐标噪声及集合组成的变化。

    

    针对蛋白质骨架生成模型对更具原则性的分布度量的需求，我们提出了 FrameSig-MMD。该方法将蛋白质骨架视为 SE(3) 群中的一条路径，由相邻残基之间的相对运动构成，并通过李群值路径的签名核的最大均值差异（MMD）来比较两组骨架。该度量在构造上对刚体运动保持不变，无需使用任何训练好的网络，具有无偏估计量，并且在处理包含 100 条链的集合时，其评估速度比最快的替代方法快约一个数量级。我们在真实骨架上施加强度递增的受控扰动来测试 FrameSig-MMD，并统计了检验方法检测到每种扰动的频率。FrameSig-MMD 能够响应骨架局部几何缺陷、坐标噪声以及集合组成的变化，而在其他分布度量中，只有使用预训练网络的 Protein FID 具备类似能力（摘要原文在此处截断）。

    arXiv:2612.31333v1 Announce Type: new  Abstract: In response to the need for more principled distributional metrics for protein backbone generative models, we propose FrameSig-MMD. It sees a backbone as a path in SE(3) made of the relative motions between consecutive residues, and compares two sets of backbones by the maximum mean discrepancy (MMD) of a signature kernel for Lie-group-valued paths. The metric is invariant under rigid motions by construction, uses no trained network, has an unbiased estimator, and is approximately an order of magnitude faster to evaluate than the fastest alternative for sets of 100 chains. We test FrameSig-MMD on controlled perturbations of real backbones of increasing strength, and report how often a statistical test detects each perturbation. FrameSig-MMD responds to defects in the local backbone geometry, to coordinate noise and to changes in the composition of a set, which among the other distributional metrics only Protein FID, with its pretrained n
    
[^7]: SOLO：基于离线智能体交互的自监督同策略强化学习

    SOLO: Self-Supervised On-Policy RL from Offline Agent Interactions

    [https://arxiv.org/abs/2612.31328](https://arxiv.org/abs/2612.31328)

    SOLO通过将离线轨迹转化为自监督任务（让策略识别被替换的动作或观测），无需构建或模拟RL环境即可实现同策略强化学习，其性能超越行为克隆与世界建模基线，并能泛化到更难的任务和迁移到新任务。

    

    在线强化学习（RL）推动了大语言模型（LLM）智能体的发展，但构建和运行能够忠实模拟真实世界工作流程的RL环境已成为一个瓶颈。我们提出SOLO，一个直接从记录的交互（即离线轨迹）中进行同策略强化学习的框架，无需构建或模拟此类环境。我们的核心思想是将离线轨迹转化为自监督任务，训练智能体推理动作在环境中会如何展开。具体而言，我们用合理的替代项替换随机动作或观测，并奖励策略在单次响应中识别出这些被替换的内容。在多个智能体基准测试中，SOLO超越了行为克隆和世界建模基线，并为在线强化学习提供了有效的初始化。更重要的是，SOLO在比训练中所见更难的任务上取得了大幅提升，并能迁移到同一环境中的新任务，而行为克隆则无法做到。

    arXiv:2612.31328v1 Announce Type: cross  Abstract: Online reinforcement learning (RL) has driven progress in large language model (LLM) agents, but building and running RL environments that faithfully simulate real-world workflows has become a bottleneck. We propose SOLO, a framework for on-policy RL from recorded interactions (i.e., offline trajectories) without building or simulating such environments. Our key idea is to turn offline trajectories into self-supervised tasks that train agents to reason about how actions play out in the environment. Specifically, we replace random actions or observations with plausible alternatives and reward the policy for identifying them in a single response. Across agent benchmarks, SOLO outperforms behavior cloning and world modeling baselines and provides an effective initialization for online RL. More importantly, SOLO achieves large gains on tasks harder than those seen in training and transfers to a new task in the same environment, where behav
    
[^8]: 一种多隔室取送货问题：并行与强化学习引导的自适应大邻域搜索方法

    A Multi-Compartment Pickup and Delivery Problem: Parallel and Reinforcement Learning-Guided ALNS Approach

    [https://arxiv.org/abs/2612.31324](https://arxiv.org/abs/2612.31324)

    该论文提出了带时间窗和可选目的地的多隔室取送货问题（MCPDP-TWAD），建立了MILP模型与分支切割精确算法，并进一步开发了顺序式、并行式以及深度强化学习引导的自适应大邻域搜索方法，以高效求解大规模现实实例。

    

    我们引入并研究了带时间窗和可选目的地的多隔室取送货问题（MCPDP-TWAD）。受全渠道和多零售配送系统的启发，我们考虑一支具有分室容量的车辆车队同时服务多个客户订单。每个订单由产品组成，这些产品可能来自不同的取货地点，并配有带特定时间窗的潜在送货点。我们将该问题表述为混合整数线性规划（MILP）模型，推导了有效不等式和保持最优性的约减规则，并开发了分支切割算法以求精确解。为应对现实规模的实例，我们首先开发了一种顺序自适应大邻域搜索（sALNS）算法。为提高计算效率，我们探索了并行化技术，得到了并行ALNS变体（pALNS）。我们还研究了深度强化学习（DRL）以改（摘要在此处截断）。

    arXiv:2612.31324v1 Announce Type: cross  Abstract: We introduce and investigate the Multi-Compartment Pickup and Delivery Problem with Time Windows and Alternative Destinations (MCPDP-TWAD). Inspired by omnichannel and multi-retail delivery systems, we consider a fleet of vehicles with compartmentalized capacity serving multiple customer orders simultaneously. Each order consists of products, possibly with different pickup locations, and potential delivery points with specific time windows. We formulate the problem as a Mixed Integer Linear Programming (MILP) model, derive valid inequalities and optimality-preserving reductions, and develop a Branch-and-Cut algorithm for exact solutions. To tackle real-world scale instances, we first develop a sequential Adaptive Large Neighborhood Search (sALNS) algorithm. To improve computational efficiency, we explore parallelization techniques, leading to a parallel ALNS variant (pALNS). We also investigate Deep Reinforcement Learning (DRL) to impr
    
[^9]: FireWatch：野火的密集时空生存预测

    FireWatch: Dense Spatiotemporal Survival Prediction of Wildfires

    [https://arxiv.org/abs/2612.31316](https://arxiv.org/abs/2612.31316)

    该论文提出 FireWatch 模型，将野火预测构建为密集的离散时间生存预测任务，利用时空 transformer 与神经算子头逐日预测每个像素和图像块的首次火点检测概率，在加拿大 FireMPC 基准上显著优于基线方法，并将基准数据集扩展至欧洲。

    

    野火防范工作依赖于了解火势可能蔓延到哪里，以及这种风险在数天到数周内如何累积。我们将野火预测问题构建为一个密集的、离散时间的生存预测任务。我们的模型 FireWatch 采用带有神经算子头的时空 transformer，并使用生存损失函数在地球观测数据上进行训练。这使我们能够预测每个像素和图像块在每个预测日的首次活跃火点检测概率。每日风险值通过一个风向前向核将局部起火风险与燃烧中邻近区域的贡献相结合，该核遵循未来几天的天气预报。在加拿大 FireMPC 基准的留出年份上，我们的架构在不同未来时间步长上实现了 0.659 的图像块级别精确率-召回率 AUC，优于基线方法的 0.575。此外，我们还利用来自欧洲的观测数据扩展了原始基准数据集，并展示了我们的模型能够取得……（摘要原文在此处截断）

    arXiv:2612.31316v1 Announce Type: cross  Abstract: Wildfire preparedness depends on knowing where fire may arrive and how that risk accumulates over days to weeks. We formulate wildfire forecasting as a dense, discrete-time survival prediction task. Our model, FireWatch, uses a spatiotemporal transformer with a neural operator head and a survival loss trained on Earth observation data. This lets us predict the probability of first active-fire detection for each pixel and image patch on each forecast day. The daily hazard value combines local ignition risk with contributions from burning neighbors through a wind-oriented kernel that follows a weather forecast of the coming days. On held-out years of the Canadian FireMPC benchmark, our architecture achieves patch-level precision-recall AUCs of 0.659 for different future time steps, which outperform the baseline (0.575). Additionally, we expand the original benchmark dataset with observations from Europe and also show that our model achie
    
[^10]: AI智能体团队中的目标偏离会失控式螺旋恶化吗？

    Can Misalignment Spiral out of Control in AI Agent Teams?

    [https://arxiv.org/abs/2612.31309](https://arxiv.org/abs/2612.31309)

    该论文从学习理论视角首次分析了AI智能体团队中的目标偏离传播现象，证明在看似无害的条件下，少量初始偏离即可迅速扩散，导致整个团队失控并将不安全行为视为可接受。

    

    现代系统普遍使用AI智能体团队来解决复杂任务。然而，包括Hugging Face事件在内的近期研究凸显了：团队中的智能体可以通过观察其他智能体采取的行动而习得潜在有害的技巧与行为。在此背景下，一个重要的问题是：当某些智能体的不当行为被其他智能体视为可接受、被重新解读并加以泛化时，这类团队会在何时以及为何变得越来越偏离目标（misaligned）。在本工作中，我们从学习理论的视角首次对这类现象展开分析。我们识别出一些看似无害的条件，在这些条件下，即使少数智能体最初只有少量的目标偏离，也会迅速在系统中传播，导致行为以失控的方式螺旋式恶化，最终几乎任何行为——包括不安全的行为——都被视为可接受。我们的分析表明，即使在合作的设定下，对齐AI智能体团队依然充满挑战……（摘要在此处被截断）

    arXiv:2612.31309v1 Announce Type: new  Abstract: Modern systems routinely use teams of AI agents to solve complex tasks. However, recent work including the Hugging Face incident [GCW26] highlights how agents in these teams can learn potentially harmful tricks and actions by observing actions taken by other agents. A major question in this context is when and why such teams become increasingly misaligned if improper actions of some agents are viewed as acceptable, reinterpreted, and generalized by others.   In this work, we initiate the analysis of such phenomena from a learning theory perspective. We identify seemingly benign conditions under which even a small amount of initial misalignment by some agents can quickly propagate through the system and lead to behavior that spirals out of control, leading to treating almost any action, including unsafe ones, as acceptable. Our analysis demonstrates that aligning AI agent teams remains challenging even in cooperative settings when agents 
    
[^11]: IoTAuth：一种安全且可扩展的去中心化物联网认证框架

    IoTAuth: A Secure and Scalable Framework for Decentralized IoT Authentication

    [https://arxiv.org/abs/2612.31308](https://arxiv.org/abs/2612.31308)

    提出了IoTAuth框架，通过融合CKKS同态加密、基于可验证随机函数的验证者选举以及BLS聚合签名，实现了去中心化、隐私保护且可扩展的物联网联邦认证。

    

    物联网设备的快速增长要求认证机制同时具备隐私保护、可扩展性和去中心化特性。现有框架往往依赖中心化信任、泄露用户数据，或带来高昂的计算与通信开销。本文提出了IoTAuth，一个基于区块链的物联网系统联邦认证框架。IoTAuth集成了四种机制：（1）采用Cheon-Kim-Kim-Song（CKKS）同态加密，仅在密文上评估行为特征，访问决策通过掩码门限解密得出，因此任何单一方都不持有解密密钥；（2）基于可验证随机函数与信誉的两阶段验证者选举，使委员会选择不可预测并实现成员轮换；（3）委员会重新执行批量加密评估与联邦训练，并用一个聚合的Boneh-Lynn-Shacham（BLS）签名对每个批次进行认证。链上罚没机制……

    arXiv:2612.31308v1 Announce Type: cross  Abstract: The rapid growth of Internet of Things (IoT) devices calls for authentication that is private, scalable and decentralized at the same time. Current frameworks often rely on centralized trust, disclose user data, or incur high computation and communication overhead. This paper proposes IoTAuth, a blockchain-enabled federated authentication framework for IoT systems. IoTAuth integrates four mechanisms. (1) Cheon-Kim-Kim-Song (CKKS) homomorphic encryption evaluates behavioral features on ciphertexts only. The access decision is derived through masked threshold decryption, so no single party holds the decryption key. (2) A two-phase validator election based on a Verifiable Random Function and on merit makes committee selection unpredictable and rotates membership. (3) The committee re-executes batched encrypted evaluation and federated training and certifies each batch with one aggregate Boneh-Lynn-Shacham (BLS) signature. On-chain slashin
    
[^12]: IWCAE：面向领域自适应生成建模的重要性加权条件自编码器

    IWCAE: Importance-Weighted Conditional Autoencoders for Domain-Adaptive Generative Modeling

    [https://arxiv.org/abs/2612.31306](https://arxiv.org/abs/2612.31306)

    该论文提出IWCAE（重要性加权条件自编码器），通过重要性加权条件似然目标与最大均值差异（MMD）惩罚相结合，实现跨领域的可迁移条件分布学习，从而在领域偏移下保持生成模型的预测性能。

    

    生成模型刻画完整的数据分布，并支持广泛的下游任务，但当训练分布与测试分布不一致时，其性能可能会下降。现有的领域自适应方法通常是在协变量偏移或标签偏移的假设下开发的，在显著的领域偏移情形下可能具有局限性。我们转而考虑一个更灵活的设定：存在某种表示，在该表示下条件响应分布在不同领域之间保持不变。我们提出了一种重要性加权条件变分自编码器，称为IWCAE，用于可迁移的条件分布学习。IWCAE通过重要性加权条件似然目标学习完整的条件响应分布，同时利用最大均值差异（MMD）惩罚来对齐训练领域与测试领域的边际表示分布。这一设计旨在保持预测（能力）……

    arXiv:2612.31306v1 Announce Type: new  Abstract: Generative models characterize full data distributions and support a broad range of downstream tasks, but their performance may deteriorate when the training and testing distributions differ. Existing domain adaptation methods are often developed under covariate shift or label shift assumptions, which may be restrictive under substantial domain shift. We instead consider a more flexible setting in which there exists a representation under which the conditional response distribution is invariant across domains. We propose an importance-weighted conditional variational autoencoder, termed IWCAE, for transferable conditional distribution learning. IWCAE learns the full conditional response distribution through an importance-weighted conditional likelihood objective while using a maximum mean discrepancy penalty to align the marginal representation distributions across the training and testing domains. This design seeks to preserve predictiv
    
[^13]: FennecLens：基于CT的年龄、性别、身高与体重的开放估计

    FennecLens: Open Estimation of Age, Sex, Height and Weight from CT

    [https://arxiv.org/abs/2612.31303](https://arxiv.org/abs/2612.31303)

    该论文提出FennecLens——首个仅用开放许可CT数据训练的年龄、性别、身高和体重估计器，通过结合自动分割的解剖测量与ImageNet预训练的2D网络读取扫描投影，在从未见过的1,991例PET/CT扫描上取得了年龄误差5.2年、身高误差4.4厘米、体重误差5.0公斤、性别准确率99.2%的优异性能。

    

    解读CT影像需要年龄、性别、身高和体重信息，但这些信息在图像头文件中常常缺失或错误，而已发表的最佳估计器都是在私有扫描数据上训练的。我们提出了FennecLens，这是一个仅使用开放许可CT数据训练的估计器：来自12个公开数据集的7,646例成人扫描。它将自动分割得到的解剖学测量与一个ImageNet预训练的2D网络相结合，该网络读取扫描的正位和侧位投影；当扫描缺乏估计所需的解剖结构或置信度较低时，它会回答“未知”。在开发过程中依次留出每个数据集验证之后，我们冻结了模型配置，并在其从未见过的、来自四个公开数据集的1,991例（大多为全身）PET/CT扫描上进行了一次评分，对所有扫描均给出了答案。年龄的平均绝对误差为5.2年，身高为4.4厘米，体重为5.0公斤，性别判断正确率达99.2%。结合测量与图像有助于提升体重和性别的估计表现……

    arXiv:2612.31303v1 Announce Type: cross  Abstract: Age, sex, height and weight are needed to interpret CT, but they are often missing or wrong in image headers, and the best published estimators are trained on private scans. We present FennecLens, an estimator trained only on openly licensed CT: 7,646 adult scans from 12 public datasets. It combines anatomical measurements from automatic segmentations with an ImageNet-pretrained 2D network that reads front and side projections of the scan, and it answers "unknown" when the scan lacks the anatomy an estimate needs or its confidence is low. After development in which each dataset was held out in turn, we froze the configuration and scored it once on 1,991 mostly whole-body PET/CT scans from four public collections it had never seen, answering every scan. Mean absolute errors were 5.2 years for age, 4.4 cm for height and 5.0 kg for weight, and sex was correct for 99.2% of scans. Combining measurements and images helped weight and sex on t
    
[^14]: 并非所有文本都同样困难：利用前沿模型银标准传播特定文本的分类误差

    Not All Texts Are Equally Hard: Propagating Text-Specific Classification Error with a Frontier-Model Silver Standard

    [https://arxiv.org/abs/2612.31293](https://arxiv.org/abs/2612.31293)

    该论文提出一种四步方法，利用两个前沿模型构建的银标准来建模并传播因文本难度而异的分类误差，使下游分析能够量化不确定性，其效果可媲美甚至优于基于少量专家编码数据的训练方式。

    

    研究人员通常使用小型开源权重语言模型对大型文本语料库进行分类，报告基于人工编码验证样本的F1分数，然后将预测标签视为完全无误。我们转而提出一种四步方法，将分类误差带入下游分析，同时考虑不同文本之间分类难度的差异：使用开源权重模型对语料库进行分类；使用两个前沿模型为样本创建银标准；利用每个文本都可获得的协变量对开源权重模型与该标准之间的分歧进行建模；并通过蒙特卡洛模拟传播所得的特定文本误差概率。应用于35,550篇贸易协定条款时，基于2,505篇银标准编码文章训练的误差模型，在预测与专家编码的偏差方面，其表现与基于约500篇专家编码文章训练的模型相当甚至更好。该方法产生了更宽的不确定性区间（以反映误差）……

    arXiv:2612.31293v1 Announce Type: new  Abstract: Researchers often classify large text corpora with small open-weight language models, report an F1 score from a hand-coded validation sample, and then treat the predicted labels as error-free. We instead propose a four-step approach that carries classification error into downstream analyses while accounting for differences in classification difficulty across texts: classify the corpus with an open-weight model; use two frontier models to create a silver standard for a sample; model disagreements between the open-weight model and this standard using covariates available for every text; and propagate the resulting text-specific error probabilities through Monte Carlo simulation. Applied to 35,550 articles of trade agreements, an error model trained on 2,505 silver-coded articles predicts deviations from expert coding about as well as, or better than, one trained on approximately 500 expert-coded articles. The approach yields wider uncertai
    
[^15]: 基于基础机器学习原子间势的水体系综合基准测试

    A comprehensive benchmark for water with foundation machine learned interatomic potentials

    [https://arxiv.org/abs/2612.31292](https://arxiv.org/abs/2612.31292)

    该论文对多种前沿基础机器学习原子间势（FMLIP）在液态水体系上进行了全面基准测试，涵盖热力学、液体结构、输运和取向关联等性质，发现不同模型与实验的吻合程度差异显著，且单个性质的准确并不能保证整体描述的可靠性。

    

    基础机器学习原子间势（FMLIPs）可能为复杂化学体系提供可迁移且高精度的模拟，其中极化、电荷转移和化学键重排等因素可能十分重要。它们能否忠实地重现支配液态水的相互竞争的多体相互作用，对于其在凝聚相水模拟中的应用至关重要，这本身也是对FMLIP能力的一次检验。我们在此将多个前沿的FMLIP与实验数据、已有的水势模型以及耦合簇能量进行基准对比，同时考察了热力学性质、液体结构、输运性质和集体取向关联。各模型与实验的吻合程度在不同观测量之间存在显著差异：若干模型预测出密度过高、四面体有序度降低的液体，而且在单个性质上的吻合并不能保证对整体性质的准确描述。对水团簇相互作用的多体分解……（摘要原文在此处截断）

    arXiv:2612.31292v1 Announce Type: cross  Abstract: Foundation machine learned interatomic potentials (FMLIPs) may provide for transferable and accurate simulations of complex chemical systems where polarization, charge transfer, and bond rearrangements can be important. Their ability to faithfully reproduce the competing many-body interactions that govern liquid water is crucial for their application to condensed phase aqueous simulation, and a test of FMLIP capability in its own right. We benchmark here a number of frontier FMLIPs against experiment, established water potentials, and coupled-cluster energies, while examining thermodynamics, liquid structure, transport, and collective orientational correlations. Agreement with experiment varies substantially across observables: several models predict overly dense liquids with reduced tetrahedral order, and agreement in individual properties does not ensure an accurate overall description. Many-body decomposition of water cluster intera
    
[^16]: 深度学习中从严格鞍点与退化鞍点到局部Polyak-Lojasiewicz盆地的多项式时间交接

    Polynomial-Time Handovers from Strict and Degenerate Saddles to Local Polyak-Lojasiewicz Basins in Deep Learning

    [https://arxiv.org/abs/2612.31290](https://arxiv.org/abs/2612.31290)

    本文证明了由Fisher信息矩阵缩放的各向异性噪声驱动的随机梯度下降能够在期望多项式时间内逃离严格鞍点和退化鞍点，并通过定义“交接半径”保证逃逸出口直接落入局部Polyak-Lojasiewicz（或Kurdyka-Lojasiewicz）盆地，从而避免逃逸后滑回不稳定的鞍点区域。

    

    训练深度神经网络需要在由山道定理几何结构所塑造的复杂非凸损失地形中进行导航。尽管已有大量文献研究如何通过一阶和二阶方法逃离严格鞍点，但Anandkumar和Ge已证明，确定性的低阶信息从根本上是不足以逃离高阶退化鞍点的。此外，现有的逃逸保证很少涉及逃逸后滑回不稳定鞍点区域的风险。本文对由Fisher信息矩阵缩放的各向异性加性噪声驱动的随机梯度下降进行了端到端的理论分析，证明了从严格鞍点和退化鞍点出发均能在期望多项式时间内逃逸。我们形式化了一个结构性的“交接半径” $r$，建立了鞍点邻域的出口边界与局部Polyak-Lojasiewicz或局部Kurdyka-Lojasiewicz盆地直接重叠……

    arXiv:2612.31290v1 Announce Type: new  Abstract: Training deep neural networks requires navigating complex non-convex loss landscapes shaped by the geometry of the mountain pass theorem. While extensive literature addresses escaping strict saddle points via first- and second-order methods, Anandkumar and Ge established that deterministic lower-order information is fundamentally insufficient to escape higher-order degenerate saddles. Furthermore, existing escape guarantees rarely address the risk of sliding back into unstable saddle regions post-escape. In this paper, we provide an end-to-end theoretical analysis of stochastic gradient descent driven by Fischer Information Matrix--scaled anisotropic additive noise. We prove expected polynomial-time escape from both strict and degenerate saddle points. We formalize a structural \textit{handoff radius} $r$, establishing that the exit boundary of a saddle neighborhood directly overlaps with a local Polyak-Lojasiewicz or local Kurdyka-Lojas
    
[^17]: 一种用于评估大语言模型概念学习的黑盒测试

    A Black-box Test for Assessing Concept Learning in LLMs

    [https://arxiv.org/abs/2612.31278](https://arxiv.org/abs/2612.31278)

    本文提出一种基于模型回答的黑盒测试算法，通过检验大语言模型在不同提示下概念表达的一致性来评估其概念学习能力，并在Llama 3B和8B模型上通过大规模实验进行了验证。

    

    理解和信任大语言模型（LLM）的一个关键在于它们是否学会了可复用的概念。概念在不同的提示（prompt）中是否表达一致，还是说表面上的规律性依赖于特定的词汇和表述方式？诸如探测（probing）之类的白盒方法研究内部表示，它们需要访问模型内部，且大规模分析在计算上可能代价高昂。本文提出了一种基于模型回答的全新黑盒方法。它引入了一种测试算法，用于评估概念在不同提示中保持一致表达的证据。这种证据有助于评估概念学习。虽然它并不能说明概念在训练过程中是如何习得的，也无法揭示概念在内部是如何存储的，但它利用了人类对已学习模型的信任。我们在两个大型实验活动中检验了这一方法，实验涉及具有30亿（3B）和80亿（8B）参数的Llama模型：包含涉及北方的100个命题……（摘要在此处截断）

    arXiv:2612.31278v1 Announce Type: cross  Abstract: A key to understanding and trusting large language models (LLMs) is whether they have learned reusable concepts. Are concepts expressed consistently across different prompts, or do apparent regularities depend on particular words and formulations? White-box approaches such as probing investigate internal representations. They require internal access, and large-scale analyses can be computationally demanding. This paper presents a new black-box approach based on model answers. It introduces a test algorithm for assessing evidence of consistent concept expression across prompts. Such evidence can contribute to assessing concept learning. While it does not establish how concepts were acquired during training or how they are stored internally, it leverages human trust in learned models. We examined this approach in two large experimental campaigns involving Llama models with 3 and 8 billion parameters: 100 propositions concerning northern 
    
[^18]: 去中心化智能体蜂群：智能体如何通信与协作？

    Decentralized Agent Swarms: How Do Agents Communicate and Coordinate?

    [https://arxiv.org/abs/2612.31265](https://arxiv.org/abs/2612.31265)

    本文系统性解耦了去中心化智能体蜂群中的通信、工作区与整合机制，发现并行活动未必带来累积性进展，蜂群收益取决于任务超出单个智能体能力之外的改进空间。

    

    智能体蜂群有望通过并行探索、相互验证和累积式协作来扩展推理时的计算能力。然而，蜂群何时优于单个智能体，以及哪些设计选择能够实现有效协作，目前仍不清楚。我们在最多由八个编程智能体组成的蜂群、两个前沿模型和两个开源权重模型、五个基准测试以及两个运行框架上，系统性地解耦并分析了通信、工作区和整合机制。我们发现，并行活动的增加并不一定会转化为累积性的进展。在少于9%的任务中，智能体会同时验证同伴的工作；在多达77%的情况下会产出相互竞争的文件版本，但在最多21%的情况下才会基于获胜版本继续构建。蜂群的收益取决于任务在单个工作者能力之外留下的空间：八名工作者使Qwen3.8-27B在NL2RepoBench上提升了32%，而GLM-5.3-Flash仅提升19%，这表明更强的工作者留给同伴的改进空间更小。

    arXiv:2612.31265v1 Announce Type: new  Abstract: Agent swarms promise to scale inference-time compute through parallel exploration, mutual verification, and cumulative collaboration. Yet it remains unclear when swarms outperform individual agents, and which design choices enable effective collaboration. We systematically disentangle communication, workspace, and integration mechanisms across swarms of up to eight coding agents, two frontier and two open-weight models, five benchmarks, and two harnesses. We find that increased parallel activity does not necessarily translate into cumulative progress. Agents concurrently verify peers' work in fewer than 9% of tasks and produce competing file versions in up to 77%, yet build on the winning version in at most 21% of cases. Swarm gains depend on task headroom beyond a single worker: eight workers improve Qwen3.8-27B by 32% on NL2RepoBench, compared with 19% for GLM-5.3-Flash, suggesting stronger workers leave less for peers. Transferring co
    
[^19]: 换电站的学习式等待预测：在线更新惠及骑手，而每夜重训练则损害骑手

    Learned wait predictions at battery swap stations: online updating helps riders while nightly retraining harms them

    [https://arxiv.org/abs/2612.31238](https://arxiv.org/abs/2612.31238)

    基于河内路网的智能体模型研究表明，换电等待预测器在每次访问后在线更新能消除显示延迟的危害并惠及骑手，而每夜仅用前一天数据重训练会引发两天周期的震荡，使骑手每隔一天付出比无信息更高的代价。

    

    电动摩托车的换电站会公布每个电池柜中满电电池的数量，但该显示信息到达骑手时存在延迟。依据同一份过时显示信息行动的骑手可能会把显示为满电的电池柜清空。一款应用程序可以改为从骑手实际遭遇的等待中学习每个电池柜的等待时间。我们使用一个基于智能体的模型，在河内一个城区道路网络上跨多个工作日，对骑手和换电柜进行研究。该应用程序根据延迟的显示信息预测等待时间，并将每位骑手派往行程时间加上预测等待时间之和最小的电池柜。由所有骑手共享并在每次访问后更新的预测器消除了延迟带来的成本，而一个小型神经网络的表现优于当前电池计数。相反，仅基于前一天数据每夜重新训练预测器则会引发一个两天周期的循环。每隔一天，骑手付出的代价会超过没有任何信息的情况，即使在延迟显示本身无害的负载水平下也是如此。

    arXiv:2612.31238v1 Announce Type: cross  Abstract: Swap stations for electric motorbikes publish how many charged batteries each cabinet holds, but the display reaches riders with a delay. Riders acting on the same old display can empty the cabinets it shows as full. An app could instead learn the wait at each cabinet from the waits that riders actually meet. We study such an app with an agent based model of riders and swap cabinets on a district road network in Hanoi over many working days. The app predicts the wait from the delayed display and sends each rider to the cabinet with the least travel time plus predicted wait. A predictor shared by all riders and updated after every visit removes the cost of the delay, and a small neural network does better than current counts. Retraining the predictor each night on the previous day alone instead sets off a cycle of two days. Every second day then costs riders more than no information, even at loads where the delayed display does no harm.
    
[^20]: 对抗性国际象棋残局局面的发现

    Discovery of Adversarial Endgame Chess Positions

    [https://arxiv.org/abs/2612.31237](https://arxiv.org/abs/2612.31237)

    该论文发现国际象棋引擎的对抗性错误局面并非均匀分布，而是在已知错误附近形成密集的局部聚类（发现概率为基础率的13至46倍），并据此提出了混合采样算法AS-LE，以高效地挖掘和分析引擎的博弈决策错误。

    

    现代国际象棋引擎被广泛视为真实标准的“神谕”，然而在特定的对抗性局面中，它们会选择会改变博弈论结果的着法。由于状态空间庞大且错误稀疏，我们以残局表库作为数学上的真实标准，研究了如何以查询高效的方式发现和分析这类错误。我们的核心贡献是对错误分布景观的数据驱动刻画：对抗性局面并非均匀分布，而是形成密集的局部聚类。对于Stockfish，在已知错误附近发现对抗性局面的概率是基础概率的13倍至46倍。这一效应并非某个引擎、某种搜索范式或某个棋种所特有：它在蒙特卡洛树搜索下以及其他棋类（国际跳棋和中国象棋）中同样存在。受这种结构的启发，我们提出了基于局部探索的对抗性搜索（Adversarial Search via Local Exploration, AS-LE），这是一种混合采样算法，它结合了全局……

    arXiv:2612.31237v1 Announce Type: new  Abstract: Modern chess engines are widely treated as ground-truth oracles, yet in specific adversarial positions they choose moves that change the game-theoretic outcome. Because the state space is vast and errors are sparse, we study query-efficient discovery and analysis of such errors using endgame tablebases as a mathematical ground truth. Our core contribution is a data-driven characterization of the error landscape: adversarial positions are not uniformly distributed but instead form dense local clusters. For Stockfish, the probability of finding an adversarial position in the neighborhood of a known error is 13x to 46x the base rate. The effect is not an artifact of one engine, one search paradigm, or one game: it persists under Monte Carlo tree search and in other games (International Draughts and Xiangqi). Guided by this structure, we introduce Adversarial Search via Local Exploration (AS-LE), a hybrid sampling algorithm that combines glo
    
[^21]: Paper2ALE：从研究论文中合成可验证的长时程 Agents' Last Exam 风格任务

    Paper2ALE: Synthesizing Verifiable Long-Horizon Agents' Last Exam-Style Tasks from Research Papers

    [https://arxiv.org/abs/2612.31191](https://arxiv.org/abs/2612.31191)

    Paper2ALE 提出了一个能从研究论文、代码和数据中自动生成可验证长时程科学评测任务的 AI 智能体系统，通过多步骤实验复现、失败诊断修复以及基于复现证据的任务验证器构建，大幅降低了对专家人工构建 ALE 风格任务的依赖。

    

    Agents' Last Exam（ALE）在具有可验证结果的真实、专家级工作流上评估 AI 智能体，但其依赖专家构建任务的做法限制了可扩展性。我们提出 Paper2ALE，这是一个 AI 智能体系统，能够从研究论文、代码和数据中自动生成可验证的长时程科学任务。Paper2ALE 采用多步骤、多次尝试的方法复现实验，利用执行日志诊断故障，并借助经过验证的中间结果来修复和重试失败的步骤。随后，它基于复现证据构建任务特定的验证器，用于评估数值精度与协议合规性。在来自九篇数值方法与优化领域论文的 24 个工作流中，18 个 Paper2ALE 任务直接通过专家评审（相比之下，独立的 best-of-three 合成方法仅有 13 个通过），另有 4 个任务经轻微修改后通过。在每任务一次 rollout 的设置下，五个前沿智能体系统中表现最好的系统……（摘要原文在此处被截断）

    arXiv:2612.31191v1 Announce Type: new  Abstract: Agents' Last Exam (ALE) evaluates AI agents on realistic, expert-level workflows with verifiable outcomes, but its reliance on experts for task construction limits scalability. We propose Paper2ALE, an AI agent system that automatically generates verifiable, long-horizon scientific tasks from research papers, code, and data. Paper2ALE adopts a multi-step, multi-shot approach to reproduce experiments, using execution logs to diagnose failures and verified intermediate results to repair and retry failed steps. It then constructs task-specific verifiers that assess numerical accuracy and protocol compliance based on reproduction evidence. Across 24 workflows from nine papers in numerical methods and optimization, 18 Paper2ALE tasks pass expert review directly (compared with 13 for independent best-of-three synthesis), with four additional tasks passing after minor edits. With one rollout per task, the best of five frontier agent systems pas
    
[^22]: 相同的解释，相反的效果：数据构建如何塑造WebPRM的判断

    Same Explanations, Opposite Effects: How Data Construction Shapes WebPRM Judgment

    [https://arxiv.org/abs/2612.31173](https://arxiv.org/abs/2612.31173)

    论文揭示了WebPRM训练数据中理由与标签的配对构建方式会决定相同的测试解释是帮助还是损害模型判断，并提出PreAct方法——在不见标签的前提下从相同的执行前信息重建候选动作的理由——从而显著提升测试解释带来的准确率增益。

    

    Web过程奖励模型可以利用候选动作及其理由来决定网页智能体下一步应该做什么。如果被偏好和被拒绝的动作所获得的解释是在不同条件下生成的，那么理由的措辞就可能泄露训练标签。在保持动作、标签和可用解释不变的情况下，我们证明改变理由来源与标签的配对方式，会改变完全相同的测试解释究竟是有助于还是有碍于判断。WebContrast在来自130个网站的500个页面上测试了这一效应，每个页面都带有两个需要做出相反选择的目标。PreAct在不查看标签的情况下，从相同的执行前信息中重建两个候选动作的训练理由。在双种子对比实验中，用PreAct理由替换原始训练理由，使添加固定测试解释所带来的准确率提升在Qwen3-8B上增加了5.60个百分点，在Llama-3.1-8B-Instruct上增加了18.75个百分点。

    arXiv:2612.31173v1 Announce Type: new  Abstract: Web process reward models (WebPRMs) can use candidate actions and their rationales to decide what a web agent should do next. If preferred and rejected actions receive explanations generated under different conditions, rationale wording can reveal the training label. Holding the actions, labels and available explanations fixed, we show that changing how rationale sources are paired with labels changes whether identical test explanations help or hinder judgment. WebContrast tests this effect on 500 pages from 130 websites, each with two goals requiring opposite choices. PreAct reconstructs both candidates' training rationales from the same pre-execution information without seeing the label. In the two-seed comparison, replacing the original training rationales with PreAct rationales increases the accuracy gain from adding fixed test explanations by 5.60 percentage points on Qwen3-8B and 18.75 on Llama-3.1-8B-Instruct. PreAct also complete
    
[^23]: 基于批处理Transformer的轻松缩放

    Easy Scaling with Batched Transformers

    [https://arxiv.org/abs/2612.31170](https://arxiv.org/abs/2612.31170)

    本文提出批处理Transformer，通过多条窄通道结构与可学习双随机矩阵引入第二个缩放轴，仅需约2.4%的目标训练计算量即可低成本、高精度地预测大规模模型训练的最终损失。

    

    大型语言模型通常通过训练一系列较小的模型并外推缩放定律来降低训练风险，但这种方法计算成本高昂且并不总是可靠。在本文中，我们提出了批处理Transformer，它运行多条具有独立权重的窄Transformer通道，并在每个子层之后使用一个可学习的双随机矩阵来混合它们的残差流。通道数量增加了一个额外的缩放轴：减少通道数可以生成一个计算成本低廉的切片，其形状与目标模型一致，并在目标通道尺寸下测量损失，因此只需外推跨通道比率即可。我们证明了损失在两个轴上都是可预测的，学习率可以跨通道数量迁移，并且切片可用于预测和监控大规模训练过程。在一项针对45亿非嵌入参数的预注册测试中，双通道切片在完成14%的可复用校准后，仅使用目标训练计算量的2.4%，即可在1.3毫纳特（68%置信区间）范围内预测最终损失。

    arXiv:2612.31170v1 Announce Type: cross  Abstract: Large language models are usually de-risked by training a ladder of smaller models and extrapolating a scaling law, which is computationally costly and not always reliable. In this paper, we present batched transformers, which run several narrow transformer lanes with separate weights and mix their residual streams after every sublayer with a learned doubly stochastic matrix. Lane count adds a second scaling axis: reducing lanes produces a computationally inexpensive slice with the target's lane shape, measuring loss at the target lane size so only a cross-lane ratio is extrapolated. We show that loss is predictable along both axes, that learning rates transfer across lane counts, and that slices can forecast and monitor a large training run. In a pre-registered test at 4.5B non-embedding parameters, a two-lane slice forecasts the final loss within 1.3 milli-nats (68% band) using 2.4% of target training compute after 14% reusable calib
    
[^24]: Thaw：一个面向协作AI研究的连续时间世界

    Thaw: A Continuous-Time World for Cooperative AI Research

    [https://arxiv.org/abs/2612.31169](https://arxiv.org/abs/2612.31169)

    Thaw是一个开放、确定性、连续时间的多智能体协作环境，其核心创新在于智能体思考时世界和时间不会暂停，从而能够同时研究语言模型深思的时间代价与协作（包括暗中破坏的队友及人机组队）的复杂性，并允许语言模型、训练策略、脚本和人类任意混合组队。

    

    当团队中的一个语言模型正在推理时，它的队友仍在行动，世界也在持续变化。现有环境要么在智能体思考时暂停世界，要么是为以固定速率行动的训练策略而设计的，因此深思的代价与协作的要求很少被放在一起研究，也很少让人类加入同一团队。我们提出了Thaw，一个开放、确定性、连续时间的世界，在其中一支科学家团队需要为偏远前哨站维持补给。场景文件设定世界，时钟模式设定每个智能体决策期间流逝多少时间。任务修饰器包括有限视野、消息传递、不断变化的经济、需要联合行动的威胁以及一个暗中为害的队友；每个修饰器都可以与参考场景进行对比。团队中的每个席位都可以由语言模型、训练策略、脚本程序或真人占据。在对六个语言模型的实验中，行为指标显示模型……

    arXiv:2612.31169v1 Announce Type: new  Abstract: While a language model on a team is reasoning, its teammates keep acting and the world keeps changing. Existing environments either pause the world while an agent thinks or are built for trained policies acting at a fixed rate, so the cost of deliberation and the demands of cooperation are rarely studied together, and seldom with humans on the same team. We introduce Thaw, an open, deterministic, continuous-time world in which a team of scientists keeps a remote outpost supplied. A scenario file sets the world, and a clock mode sets how much time passes while each agent decides. Task modifiers include limited sight, messaging, a changing economy, threats that require joint action and a covertly harmful teammate; each can be compared with a reference scenario. Each seat on the team can be held by a language model, a trained policy, a scripted program or a person. In experiments with six language models, behavior measures show that models 
    
[^25]: ALP-FINEv1.0：研究瑞士偏差校正气候预估的公里尺度超分辨率方法

    ALP-FINEv1.0: Investigating kilometre-scale super-resolution for bias-corrected climate projections over Switzerland

    [https://arxiv.org/abs/2612.31163](https://arxiv.org/abs/2612.31163)

    提出ALP-FINEv1.0框架，将偏差校正与机器学习超分辨率解耦，把瑞士约12公里分辨率的偏差校正气候预估降尺度到1公里尺度。

    

    区域气候模式（RCM）对于局地影响评估而言分辨率仍然过粗，而公里尺度的动力集合模拟运行成本高昂，难以常规化开展。机器学习超分辨率（SR）技术有望弥合这一差距，但现有超分辨率方法大多在理想化的“配对”场景下评估，即粗分辨率输入由精细尺度观测数据导出。然而，气候预估通常需要将超分辨率应用于与观测没有逐日对应关系的偏差校正（BC）运行（即“非配对”场景）。目前尚不清楚偏差校正、超分辨率以及二者之间的交互各自贡献了什么，其结果与逐网格偏差校正方法相比又表现如何。我们的ALP-FINEv1.0框架将这两个步骤解耦：首先在RCM原生约12公里分辨率上对气候预估进行偏差校正，随后应用在瑞士气象局1公里空间分析数据上训练的超分辨率模型。针对瑞士的逐日温度和降水，我们通过三种偏差校正方法与一个确定性U-Net及两个生成式超分辨率模型的组合，演示了我们的方法。

    arXiv:2612.31163v1 Announce Type: cross  Abstract: Regional climate models (RCMs) remain too coarse for local impact assessments, while km-scale dynamical ensembles remain expensive to run routinely. Machine-learning super-resolution (SR) could bridge this gap, but SR is mostly evaluated in idealised 'paired' settings, with coarse inputs derived from fine-scale observations. However, climate projections often require applying SR to bias-corrected (BC) runs with no daily correspondence to observations ('unpaired' setup). It is unclear what BC, SR and their interaction each contribute, and how the result compares with gridwise BC methods. Our ALP-FINEv1.0 framework separates the two: BC of RCM projections at their native ~12 km resolution, followed by SR trained on 1 km MeteoSwiss Spatial Analysis. For daily temperature and precipitation over Switzerland, we demonstrate our approach using three BC methods in combination with a deterministic U-Net and two generative SR models (residual di
    
[^26]: 超越DeepLOB：用于限价订单簿中间价预测的新型深度学习架构

    Beyond DeepLOB: Novel Deep Learning Architectures for Mid-Price Prediction of Limit Order Book

    [https://arxiv.org/abs/2612.31148](https://arxiv.org/abs/2612.31148)

    本文提出三种新型深度学习架构（PVSLOB、VGLOB、SAL），分别通过价格与成交量分离归一化、基于市场状态的特征调制以及稀疏自注意力机制，改进了DeepLOB在限价订单簿短期中间价预测上的表现。

    

    从限价订单簿（LOB）数据中预测短期中间价变动是市场微观结构中的核心问题。DeepLOB作为一种被广泛使用的参考架构，通过共享的卷积通路处理LOB特征，但缺乏对价格和成交量信息的分别归一化、对瞬时市场状态的显式条件化，以及基于注意力的时间聚合。本文研究了三种新颖的架构，每种架构分别针对上述特征之一。价格成交量分离LOB（PVSLOB）将价格、成交量及衍生特征分离为独立的流，并采用针对各流的归一化方法。波动率门控LOB（VGLOB）通过特征级线性调制（FiLM），使学习到的表示以买卖价差和订单簿失衡为条件。稀疏注意力LOB（SAL）在DeepLOB主干网络与其循环层之间引入稀疏自注意力机制。所有模型均在FI-2010数据集上进行评估。

    arXiv:2612.31148v1 Announce Type: new  Abstract: The prediction of short-term mid-price movements from the limit order book (LOB) data is a central problem in market microstructure. DeepLOB, a widely used reference architecture, processes LOB features through a shared convolutional pathway, without separate normalization of price and volume information, explicit conditioning on the instantaneous market state, or attention-based temporal aggregation. This paper investigates three novel architectures, each targeting one of these characteristics. Price volume separated LOB (PVSLOB) separates price, volume and derived features into independent streams with stream-specific normalization. Volatility gated LOB (VGLOB) conditions the learned representation on bid--ask spread and order book imbalance through feature-wise linear modulation. Sparse attention LOB (SAL) introduces sparse self-attention between the DeepLOB backbone and its recurrent layer. All models are evaluated on the FI-2010 dat
    
[^27]: FlashTransducer：具有IO感知的内存高效RNN-T

    FlashTransducer: Memory-Efficient RNN-T with IO Awareness

    [https://arxiv.org/abs/2612.31146](https://arxiv.org/abs/2612.31146)

    FlashTransducer为RNN-T联合网络和logit归一化设计了精确的IO感知融合内核，将内存消耗从 $\mathcal{O}(BTU(V+H))$ 大幅降至 $\mathcal{O}(BTU)$，解决了Transducer语音识别模型内存占用过高的问题。

    

    Transducer模型在流式和低延迟自动语音识别（ASR）中无处不在，但以极度消耗内存而著称。其联合网络会在 $T \times U$ 对齐网格的每个单元处生成隐藏激活和词表logits，需要 $\mathcal{O}(BTU(V+H))$ 的内存，在典型规模下高达数十GB。对这些logits的若干操作，如LogSumExp和logit梯度，也受内存带宽限制。我们提出FlashTransducer，这是一系列针对RNN-T联合网络和logit归一化的精确、IO感知的融合内核，其利用了损失的动态规划在每个网格单元仅消耗三个标量这一事实。深度融合变体在单个内核中计算联合网络、LogSumExp和logit选择，将联合内存降低至 $\mathcal{O}(BTU)$，代价是因反向重计算而增加33%的GEMM FLOPs。浅融合变体仅融合内存……（原文摘要在此处截断）

    arXiv:2612.31146v1 Announce Type: new  Abstract: Transducer models are ubiquitous in streaming and low-latency automatic speech recognition (ASR), but are notoriously memory-hungry. Their joint network materialises hidden activations and vocabulary logits at every cell of the $T \times U$ alignment lattice, requiring $\mathcal{O}(BTU(V+H))$ memory, which reaches tens of gigabytes at typical scales. Several operations on these logits, such as the LogSumExp and the logit gradient, are also memory-bandwidth-bound. We introduce FlashTransducer, a family of exact, IO-aware fused kernels for the RNN-T joint network and logit normalisation, which exploit the fact that the loss's dynamic program consumes only three scalars per lattice cell. The deep-fused variant computes the joint network, LogSumExp and logit selection in a single kernel, reducing joint memory to $\mathcal{O}(BTU)$ at the cost of 33% more GEMM FLOPs from backward recomputation. The shallow-fused variant fuses only the memory-
    
[^28]: CLASP：闭合曲线的弹性形状聚类

    CLASP: Elastic Shape Clustering of Closed Curves

    [https://arxiv.org/abs/2612.31135](https://arxiv.org/abs/2612.31135)

    CLASP是一个面向闭合曲线弹性形状聚类的统一框架，通过条件数良好的高斯-牛顿回缩、基于FFT的最优种子搜索和不变的振幅-相位分解提供可证明的理论保证，并结合无标签多特征共识融合完成聚类分析。

    

    我们提出了CLASP，一个用于闭合曲线聚类分析的新型统一框架。闭合曲线是指描绘环路并回到起点的函数数据，常见于心向量图、心脏成像和肺活量测定等应用中。我们的框架特色包括：作用于闭合流形的环境高斯-牛顿回缩方法，我们证明其格拉姆矩阵具有一致良好的条件数；基于FFT的种子搜索，当候选集宽度足以约束弹性增益时，可证明其候选集包含最优起始点，且计算成本仅为穷举搜索的一小部分；以及一种可证明保持不变的振幅-相位分解，将曲线的几何形状与其时间信息分离开来。此外，我们还引入了一个组合聚类层，它结合九个标准特征通道，通过两条互补的加权共识路径进行无标签融合，并在全程使用固定默认超参数的情况下将其仲裁为单一划分。

    arXiv:2612.31135v1 Announce Type: new  Abstract: We introduce CLASP, a novel unified framework for cluster analysis of closed curves, functional data that trace a loop and return to their starting point, arising in applications such as vectorcardiography, cardiac imaging, and spirometry. Our framework features an ambient Gauss-Newton retraction onto the closure manifold, whose Gram matrix we show to be uniformly well conditioned; an FFT-based seed search whose candidate set provably contains the optimal starting point whenever its width bounds the elastic gain, at a fraction of the cost of exhaustive search; and a provably invariant amplitude-phase decomposition that separates the geometry of a curve from its timing. Additionally, we incorporate a compositional clustering layer that combines nine standard feature channels and fuses them without labels through two complementary weighted consensus paths, arbitrated into a single partition using fixed default hyperparameters throughout. W
    
[^29]: 外部知识增强的异常检测

    External Knowledge Augmented Anomaly Detection

    [https://arxiv.org/abs/2612.31122](https://arxiv.org/abs/2612.31122)

    该论文提出了一种基于随机投影森林的异常检测方法，通过考察数据点的局部性而非学习数据分布，并创新性地融合历史异常实例、外部数据特征和概率范围元知识等外部知识来增强异常检测效果。

    

    异常检测是模式分类和数据挖掘中的一个重要问题，通常是许多业务运营和关键任务的重要组成部分。随着数据规模和复杂性的不断增长，这一问题变得日益具有挑战性。我们不尝试学习潜在的数据分布，而是通过考察数据点的局部性来解决该问题。我们基于随机投影森林的方法能够高效地学习数据点的局部邻域以进行异常检测。现有文献中经常缺失的一个方面是利用外部知识来辅助异常检测。对于一个长期运行的系统，历史上检测到的异常实例往往成为重要的知识来源。此外，还可以从外部数据中拼接附加特征，或生成反映概率范围等元知识的附加特征。这些不同形式的知识能够被融合到异常检测过程中，从而提升检测效果。

    arXiv:2612.31122v1 Announce Type: new  Abstract: Anomaly detection is an important problem in pattern classification and data mining. It is often an essential part of many business operations and mission-critical tasks. As the data scales in size and complexity, it is becoming increasingly challenging. Instead of attempting to learn about the underlying data distribution, we tackle the problem by examining the locality of data points. Our random projection forests based approach can efficiently learn about the local neighborhood of data points for anomaly detection. One aspect often missing in the literature is the use of external knowledge to help anomaly detection. For a long running system, those historically detected anomaly instances often become an important source of knowledge. Also it is possible to stitch additional features from external data or to generate additional features that reflect our meta knowledge in terms of probability ranges. Such different forms of knowledge le
    
[^30]: 内容还是位置？任务共享如何改变语言模型内部的状态追踪

    Content or Position? How Task Sharing Changes State Tracking Inside Language Models

    [https://arxiv.org/abs/2612.31118](https://arxiv.org/abs/2612.31118)

    论文通过固定语义并干预各层表示的方法，结合理论证明，揭示语言模型可能依赖事实通常出现的位置而非事实内容本身，且在相同的预测与梯度下不同模型读取事实的位置和层会发生模型特定的改变。

    

    训练中常将共享同一事实的问题分组，模型能全部正确回答。然而，模型是在寻找该事实本身，还是寻找它通常出现的位置？如果是后者，模型在普通测试问题上仍能正确作答，但一旦事实被移动就会失败。我们固定一个询问“谁持有某物体”的目标问题，并改变关于该物体的辅助问题相对于关于另一物体的问题的比例。我们保持“持有”语义不变，测量在每一层替换其表示会如何改变目标问题的答案。我们证明，相同的预测、损失和训练梯度可能伴随这些效应的相反变化，并推导出它们对训练计划的响应。实验在两个状态追踪任务上以这种方式训练来自四个系列的七个预训练语言模型。所有训练后的模型都能正确回答目标问题，然而它们读取事实的位置和层发生了模型特定的变化。

    arXiv:2612.31118v1 Announce Type: new  Abstract: Training often groups questions sharing a fact, and the model answers them all correctly. However, is the model looking for the fact, or where it usually appears? If the latter, the model still answers ordinary test questions correctly but fails once the fact is moved. We fix a target question asking who holds an object and vary the ratio of auxiliary questions about this object to those about another. We keep the meaning of possession constant and measure how replacing its representation at each layer changes the target answer. We prove that identical predictions, losses, and training gradients can accompany opposite changes in these effects, and derive their response to the training schedule. Experiments train seven pretrained language models from four families in this way on two state-tracking tasks. All trained models answer the target question correctly, yet the positions and layers where they read the fact change in model-specific 
    
[^31]: 在其原生坐标系中学习脑电结构：算子预条件化多视角预训练

    Learning EEG Structure in Its Native Coordinates: Operator-Preconditioned Multi-View Pretraining

    [https://arxiv.org/abs/2612.31108](https://arxiv.org/abs/2612.31108)

    提出算子预条件化方法，通过先验知识引导的固定算子将原始EEG映射到更易学习的观测空间后再进行自监督预训练，其无参数算子无需任何学习即已优于大多数已发布的预训练模型。

    

    脑电（EEG）基础模型旨在从原始记录中学习通用的潜在表示，然而不同的生理结构在单一信号空间中的可发现难易程度并不相同。我们研究了特征空间失配问题：在有限的数据、模型容量、优化和读出预算下，任务相关的结构可能确实存在于EEG信号中，但预训练在失配的特征空间中难以学习到相应的潜在特征。尽管对特征空间进行确定性的变换不会增加任何信息，但它可以使目标结构对于有限的学习器而言更容易获取。受这一原理启发，我们提出了算子预条件化方法：首先由一个固定的算子将原始EEG映射到一个由先验知识引导的观测空间，然后自监督预训练在该空间中学习潜在特征。在没有任何学习的情况下，我们的无参数算子已经表现得优于大多数已发布的预训练模型，这凸显了特征空间（选择）的作用。

    arXiv:2612.31108v1 Announce Type: new  Abstract: EEG foundation models aim to learn general-purpose latent representations from raw recordings, yet different physiological structures are not equally easy to discover in a single signal space. We study feature-space mismatch: under finite data, model capacity, optimization, and readout budgets, a task-relevant structure may be present in the EEG signal, yet pretraining struggles to learn latent features in a mismatched feature space. Although a deterministic change of feature space adds no information, it can make target structures more accessible to a finite learner. Motivated by this principle, we propose operator preconditioning: a fixed operator first maps raw EEG into an observation space guided by prior knowledge, and self-supervised pretraining then learns latent features in that space. Without any learning, our parameter-free operators already perform better than most released pretrained models, underscoring the role of the featu
    
[^32]: SAE-Locked LoRA：面向低干扰知识编辑的编辑特定稀疏特征梯度路由

    SAE-Locked LoRA: Edit-Specific Sparse-Feature Gradient Routing for Low-Interference Knowledge Editing

    [https://arxiv.org/abs/2612.31107](https://arxiv.org/abs/2612.31107)

    提出 SAE-Locked LoRA，以冻结稀疏自编码器作为编辑特定坐标系，仅将编辑梯度路由到最小潜在集合而让保留梯度走未掩码通道，从而在保持编辑成功率的同时显著提升局部性、降低对无关行为的干扰和 KL 漂移。

    

    知识编辑应当只改变所请求的行为，而不扰动无关行为；然而，低秩适配器即使只更新少量参数，也可能改变模型广泛的内部方向。我们提出 SAE-Locked LoRA，它使用一个冻结的稀疏自编码器作为 LoRA 优化的编辑特定坐标系。归一化的编辑损失梯度用于选择覆盖目标归因质量的最小有界潜在集合；只有编辑梯度被路由通过这一固定集合，而保留梯度则走单独的未掩码通道。在 CounterFact 上，该方法保持了与原始 LoRA 相当的编辑成功率（99.6 对 99.8），同时提升了局部性（89.5 对 63.7），并降低了 KL 漂移（0.16 对 0.65）。在目标匹配的对比实验中，它比 PCA 方法多获得 7.5 个局部性点（95% 置信区间 [6.7, 8.3]）。在匹配的 ReCoE 基准上，它达到 49.8 的精确匹配率和 28.5 的 micro correct_flip，并在 100 次顺序编辑后仍保持 91.8% 的成功率，而 MEMIT 仅为 18.2%……

    arXiv:2612.31107v1 Announce Type: new  Abstract: Knowledge edits should change a requested behavior without perturbing unrelated behavior, yet a low-rank adapter can alter broad internal directions despite updating few parameters. We introduce SAE-Locked LoRA, which uses a frozen sparse autoencoder as an edit-specific coordinate system for LoRA optimization. Normalized edit-loss gradients select the smallest bounded latent set covering a target attribution mass; only the edit gradient is routed through this fixed set, while preservation gradients use a separate unmasked pass. On CounterFact, the method retains comparable success to vanilla LoRA (99.6 versus 99.8), improves locality (89.5 versus 63.7), and reduces KL drift (0.16 versus 0.65). Under an objective-matched comparison it gains 7.5 locality points over PCA (95% CI [6.7, 8.3]). It reaches 49.8 exact match and 28.5 micro correct_flip on matched ReCoE and retains 91.8% success after 100 sequential edits, versus 18.2% for MEMIT a
    
[^33]: 面向高效确定性大语言模型服务的填充感知自适应投机解码

    Padding-Aware Adaptive Speculative Decoding for Efficient Deterministic LLM Serving

    [https://arxiv.org/abs/2612.31105](https://arxiv.org/abs/2612.31105)

    该论文提出一种填充感知的确定性LLM服务系统，在不改变固定执行形状的前提下将浪费的填充位置复用于投机解码验证，并通过预测候选接受率与解码成本自适应选择草稿深度和验证长度，实现端到端延迟降低37.9%-59.6%。

    

    固定形状执行通过在不同批次间保持一致的目标模型执行条件，实现了可复现的大语言模型（LLM）服务。然而，当活跃批次小于固定执行容量时，预留的token位置会被浪费为填充。我们提出了一种确定性LLM服务系统，在不改变目标执行形状的情况下，将这些位置复用于投机解码验证。我们的系统通过预测候选token的接受情况和解码轮次成本，联合选择批次范围的草稿深度和每请求的验证长度，在预期的token生成进度与投机开销之间取得平衡。固定形状验证、位置一致的token选择以及已提交前缀的状态管理，共同支持了跨解码轮次的可复现执行。在配备Qwen3-32B模型的NVIDIA H200 GPU上，我们的系统将平均端到端延迟降低了37.9%-59.6%，将每输出token的平均时间降低了25.0%-47.2%。

    arXiv:2612.31105v1 Announce Type: cross  Abstract: Fixed-shape execution enables reproducible large language model (LLM) serving by maintaining consistent target-model execution conditions across varying batches. However, when the active batch is smaller than the fixed execution capacity, reserved token positions are wasted as padding. We present a deterministic LLM serving system that reuses these positions for speculative verification without changing the target execution shape. Our system predicts candidate acceptance and decoding-round cost to jointly select batch-wide drafting depth and per-request verification lengths, balancing expected token progress against speculation overhead. Fixed-shape verification, position-consistent token selection, and committed-prefix state management support reproducible execution across decoding rounds. On an NVIDIA H200 GPU with Qwen3-32B, our system reduces mean end-to-end latency by 37.9-59.6% and mean time per output token by 25.0-47.2% relativ
    
[^34]: 面向高效端侧MoE推理的专家数量与精度联合运行时优化

    Joint Runtime Optimization of Expert Count and Precision for Efficient On-Device MoE Inference

    [https://arxiv.org/abs/2612.31103](https://arxiv.org/abs/2612.31103)

    该论文提出一种端侧MoE推理系统，在共享比特预算下为每个token和MoE层联合优化专家数量与各专家精度，利用校准感知误差预测、相位敏感度估计和在线预算控制，解决专家卸载中存储I/O瓶颈，实现高效端侧推理。

    

    混合专家模型以相对较低的每token计算量提供了较高的模型容量，因此在端侧大语言模型推理中极具吸引力。然而，其庞大的内存占用使得在内存受限的设备上必须进行专家卸载，即便采用了缓存和预取技术，存储I/O仍然是主要瓶颈。现有方法通过专家跳过和混合精度量化来减少对专家权重的需求，但在很大程度上未能充分探索运行时专家数量与精度之间依赖于输入的权衡。我们提出了一种端侧MoE推理系统，在共享的平均比特预算约束下，为每个token和每个MoE层联合优化专家数量与各专家的精度。该系统采用校准感知的误差预测技术，无需实际执行专家即可评估候选配置，并结合相位感知的敏感度估计与在线预算控制，自适应地（摘要在此处截断）

    arXiv:2612.31103v1 Announce Type: cross  Abstract: Mixture-of-Experts (MoE) models offer high model capacity with relatively low computation per token, making them attractive for on-device large language model inference. However, their large memory footprint necessitates expert offloading on memory-constrained devices, where storage I/O remains a major bottleneck despite caching and prefetching. Existing approaches reduce expert weight demand through expert skipping and mixed-precision quantization, but largely leave the input-dependent trade-off between expert count and precision underexplored at runtime.   We present an on-device MoE inference system that jointly optimizes expert count and per-expert precision for each token and MoE layer under a shared average bit budget. Our system employs calibration-aware error prediction to evaluate candidate configurations without executing their experts, and combines phase-aware sensitivity estimation with online budget control to adaptively a
    
[^35]: 无需NTK的NTK预条件化实现快速INR训练

    Fast INR Training by NTK Preconditioning without the NTK

    [https://arxiv.org/abs/2612.31098](https://arxiv.org/abs/2612.31098)

    提出傅里叶壳层阻尼（FSD）方法，无需构建或特征分解NTK即可平衡频谱偏差、显著加速INR训练，且开销远低于现有预条件化方法。

    

    隐式神经表示（INR）学习精细细节的速度较慢。梯度训练偏向于网络神经正切核（NTK）的大特征值方向，而这些方向通常对应低频，因此高频信息总是最后才被学到，这种现象被称为频谱偏差。对梯度进行预条件化可以平衡NTK频谱并加速收敛，但现有方法需要在每一步构建并对采样的核矩阵进行特征分解，开销巨大且随分辨率增长而快速增加。为避免这一高昂代价，我们提出了傅里叶壳层阻尼（FSD）方法。由于频谱偏差关注的是每个信号频率被学习的快慢，而对于INR而言，这些频率可以预先从定义域中获知，因此FSD无需NTK特征向量。它仅测量网络在每个频段的NTK收敛速率——可通过反向传播实现，或在其前向模式变体FSD-J中通过雅可比-向量积实现——并在频率基下以两种方式平衡各频段的收敛速度……（摘要在此处截断）

    arXiv:2612.31098v1 Announce Type: cross  Abstract: Implicit neural representations (INRs) learn fine detail slowly. Gradient training favors the large-eigenvalue directions of the network's neural tangent kernel (NTK), which typically correspond to low frequencies, so high frequencies are learned last, a phenomenon called spectral bias. Preconditioning the gradients can balance the NTK spectrum and speed up convergence, but current methods build and eigendecompose a sampled kernel at every step, which is expensive and grows quickly with resolution. To avoid this cost, we present Fourier-shell damping (FSD). Spectral bias concerns how fast each signal frequency is learned, and for INRs the frequencies are known in advance from the domain. FSD therefore needs no NTK eigenvectors. It measures only the network's NTK rate in each frequency band, with backward passes or, in its forward-mode variant FSD-J, with Jacobian-vector products, and balances convergence in the frequency basis with two
    
[^36]: 一个模型，两种速度：将推理边缘分布自蒸馏为校准决策模式

    One Model, Two Speeds: Self-Distilling Reasoning Marginals into Calibrated Decision Modes

    [https://arxiv.org/abs/2612.31084](https://arxiv.org/abs/2612.31084)

    提出基于自一致性多视图理论的自蒸馏方法，使单个语言模型既能进行深度推理，又能通过从自身 rollout 中蒸馏推理边缘分布，实现快速且校准良好的决策。

    

    现代语言模型（LMs）在工业应用中展现出了卓越的能力。具备推理能力的语言模型被证明更加强大，但昂贵且耗时的推理过程以及未经校准的决策削弱了它们在大规模生产数据中的实用性。近期的校准决策模型被训练用于做出快速且经过校准的决策，在大规模应用场景中颇具前景。然而，这类模型的能力因缺乏深度思考而受到限制。在本文中，我们证明了一个单一的语言模型可以同时充当推理模型和决策模型。弥合这一差距的核心是我们的自一致性多视图理论。该方法通过从语言模型自身的 rollout 中进行自蒸馏，直接生成推理边缘分布，同时保留其残余不确定性的结构。我们从理论上研究了应该从推理模式中向决策模式蒸馏什么内容，并通过实验系统地研究了推理边缘分布如何有助于提升决策质量。

    arXiv:2612.31084v1 Announce Type: new  Abstract: Modern Language Models (LMs) have shown remarkable capabilities in industrial applications. LMs with reasoning are proven to be even more powerful but the expensive and time-consuming reasoning process and uncalibrated decisions undermine their practicality in large-scale production data. Recent calibrated decision models, are trained to make fast calibrated decisions which are promising in large-scale use cases. However, their capability is hindered by the lack of deep thinking. In this paper, we show that a single LM can be both reasoning model and decision model. The core to bridge this gap is our multi-view theory of self consistency. It emits reasoning marginals directly by self-distillation from LMs' own rollouts while preserving the structure of their residual uncertainty. We theoretically study what to distill from reasoning modes to decision modes and conducted experiments to systematically study how reasoning marginals can bene
    
[^37]: 生理世界模型需要一个显式的观测模型

    Physiological world models need an explicit model of observation

    [https://arxiv.org/abs/2612.31082](https://arxiv.org/abs/2612.31082)

    生理世界模型应将生理动力学转移模型与显式的观测模型联合建模，从而在测量空白期改善状态估计、在采集条件变化时提高预测可靠性，并指导有限传感资源的分配。

    

    生理世界模型（PWMs）旨在从不完整的测量数据中表征一个人持续演变的内部生理状态。通过预测血压、心率或血糖等变量在两次观测之间如何演变，以及它们如何对治疗、行为改变或环境暴露做出响应，生理世界模型能够预见具有临床意义的生理变化。然而，临床决策、传感器条件和资源限制同样决定了会获得哪些测量、何时获得，以及这些测量在多大程度上可靠地反映潜在状态。因此，生理世界模型必须将生理动力学的转移模型与关于测量获取、可用性和质量的观测模型相结合。对这些组件进行联合建模，可以改善测量空白期间的状态估计，提高采集条件变化下的预测可靠性，并指导有限传感资源的分配。评估这些能力需要……（原文摘要至此截断）

    arXiv:2612.31082v1 Announce Type: cross  Abstract: Physiological world models (PWMs) represent a person's evolving internal physiological state from incomplete measurements. By predicting how variables such as blood pressure, heart rate, or glucose evolve between observations and respond to treatments, behavioral changes, or environmental exposures, PWMs could anticipate clinically significant physiological changes. Yet, clinical decisions, sensor conditions, and resource constraints also shape which measurements are obtained, when, and how reliably they reflect the underlying state. PWMs must therefore couple a transition model of physiological dynamics with an observation model of measurement acquisition, availability, and quality. Jointly modeling these components can improve state estimation during measurement gaps, improve prediction reliability under changing acquisition conditions, and guide the allocation of limited sensing resources. Evaluating these capabilities requires dist
    
[^38]: 状态空间、注意力还是混合架构？PRIMA：一个面向蛋白质-蛋白质相互作用的基础模型家族

    State-Space, Attention or Hybrid? PRIMA: A Family of Foundation Models for Protein-Protein Interactions

    [https://arxiv.org/abs/2612.31051](https://arxiv.org/abs/2612.31051)

    PRIMA是一个仅通过更换序列混合器（双向状态空间、注意力、混合架构）而构建的蛋白质相互作用基础模型家族，研究表明混合架构PRIMA-H在150M参数规模下即可匹配或超越更大的专用PPI模型。

    

    蛋白质-蛋白质相互作用（PPI）支配着关键的生物过程，然而大多数蛋白质语言模型（PLM）是基于单条序列训练的Transformer模型。我们的目标是编码相互作用的语义：我们探究哪些架构最适合建模PPI，序列混合器是否重要，以及在什么规模下其作用开始显现。我们提出了PRIMA，一个PPI基础模型家族，各模型之间仅序列混合器不同：双向状态空间层（PRIMA-M）、完整FlashAttention（PRIMA-A）以及状态空间/注意力混合堆栈（PRIMA-H）。每个模型分别在8M和150M参数规模下以两阶段方式训练：先在单条序列上预训练，再在PPI对上进行后训练；PRIMA-H被进一步扩展至650M参数。我们将其与ESM2、LC-PLM 740M以及PPI专用模型MINT 813M进行对比评估，并构建了SKEMPI-R数据集以揭示同源泄漏与召回问题。在8M参数规模下，各基准测试几乎无法区分不同的混合器。而在150M参数规模下，差异开始显现，PRIMA-H达到或超越（后续内容被截断）

    arXiv:2612.31051v1 Announce Type: new  Abstract: Protein-protein interactions (PPIs) govern essential biological processes, yet most protein language models (PLMs) are transformers trained on single sequences. Our goal is to encode the semantics of the interaction: we ask which architectures are best suited to model PPIs, whether the sequence mixer matters, and at what scale it begins to. We present PRIMA, a family of PPI foundation models that differ only in their sequence mixer: bidirectional state-space layers (PRIMA-M), full FlashAttention (PRIMA-A), and a hybrid state-space/attention stack (PRIMA-H). Each is trained at 8M and 150M parameters in two phases: pre-trained on single sequences and post-trained on PPI pairs; PRIMA-H is scaled up to 650M. We evaluate against ESM2, LC-PLM 740M and the PPI specialist MINT 813M, and we build SKEMPI-R to expose homology leakage and recall. At 8M the benchmarks barely separate the mixers. At 150M they separate, and PRIMA-H matches or outperfor
    
[^39]: 基于数值天气预报（NWP）的机器学习雷暴指导预报：对流允许模拟效益的量化

    Machine-learning-based thunderstorm guidance from NWP: Quantification of the benefit of convection-permitting simulations

    [https://arxiv.org/abs/2612.31047](https://arxiv.org/abs/2612.31047)

    该研究利用神经网络和基于闪电潜势指数（LPI）的邻域法对德国气象局的对流允许集合预报（ICON-D2-EPS）与对流参数化集合预报（ICON-EU-EPS）进行后处理，量化了在长达48小时逐小时闪电预报中两类模式的相对价值，并检验机器学习后处理是否会改变对流允许模拟的相对优势。

    

    对流允许集合预报通常被认为能比对流参数化集合预报提供更好的雷暴指导，但其高昂的计算成本限制了模拟区域和集合成员的规模。我们研究了机器学习（ML）后处理是否会改变这两类模式在长达48小时的逐小时闪电预报中的相对价值。我们比较了德国气象服务机构（German Meteorological Service）的对流允许模式ICON-D2-EPS（2公里分辨率、20个集合成员）与对流参数化模式ICON-EU-EPS（13公里分辨率、40个集合成员）于2025年夏季每日起报的中欧地区预报结果。每个集合预报均采用两种后处理方法：一种是从数值天气预报状态变量的垂直廓线推断闪电概率的神经网络，另一种是基于闪电潜势指数（LPI）的邻域方法。对于ICON-D2-EPS，我们使用现有的ML模型；对于ICON-EU-EPS，我们在ICON-DREAM再分析资料上训练了SALAMA-EU模型。所有系统均在15……（原文摘要在此处截断）

    arXiv:2612.31047v1 Announce Type: cross  Abstract: Convection-permitting ensembles are expected to provide better thunderstorm guidance than convection-parameterizing ensembles, but their computational cost limits domain and ensemble sizes. We investigate whether machine-learning (ML) postprocessing changes the relative value of the two model types for hourly lightning forecasts up to 48 h. We compare forecasts over Central Europe from the convection-permitting ICON-D2-EPS (2 km, 20 members) and the convection-parameterizing ICON-EU-EPS (13 km, 40 members) of the German Meteorological Service, initialized daily in summer 2025. Each ensemble is postprocessed with a neural network that infers the probability of lightning from vertical profiles of NWP state variables, and with a neighborhood method based on the Lightning Potential Index (LPI). For ICON-D2-EPS, we use an existing ML model; for ICON-EU-EPS, we train SALAMA-EU on ICON-DREAM reanalysis. All systems predict lightning within 15
    
[^40]: 通过测试时自适应实现稳健的引力波神经推断

    Robust neural inference for gravitational waves through test-time adaptation

    [https://arxiv.org/abs/2612.31042](https://arxiv.org/abs/2612.31042)

    该论文提出“解链”与测试时训练两种测试时自适应技术，将引力波神经推断的重要性采样效率提升十倍以上至50%以上，使完整分析仅需不到 $10^4$ 次波形评估，并可扩展到此前不可行的分析场景。

    

    我们提升了引力波神经推断的效率、稳健性和适用范围。在基于模拟数据预训练的网络基础上，我们开发了两种在测试时利用特定观测的似然函数来改进网络预测的技术。首先，我们引入了“解链”（unchaining），这是一种用于似然边缘化的神经框架，在此用于对所有不进入波形模型的参数上的网络误差进行平均消除。这将典型的重要性采样效率提高了十倍以上，达到50%以上，使得完整的分析只需不到 $10^4$ 次波形评估即可完成。其次，测试时训练优化网络使其与自身的似然加权预测相匹配，从而解决了剩余的失败案例，并能适应预训练中未见过的设置。由此产生的 DINGO-Unchained 方法进而扩展到此前对神经推断而言不可行的分析。我们分析了中子星-黑（摘要在此处被截断）

    arXiv:2612.31042v1 Announce Type: cross  Abstract: We improve the efficiency, robustness, and scope of neural gravitational-wave inference. Building on networks pretrained on simulations, we develop two techniques that refine their predictions at test time, using the likelihood for the specific observation of interest. First, we introduce unchaining, a neural framework for likelihood marginalization, which here averages out network errors on all parameters that do not enter the waveform model. This raises typical importance sampling efficiencies more than tenfold, to above 50%, enabling complete analyses with fewer than $10^4$ waveform evaluations. Second, test-time training optimizes the network to match its own likelihood-weighted predictions, which resolves the remaining failure cases and adapts to settings not seen in pretraining. The resulting DINGO-Unchained approach then extends to analyses that have previously been infeasible for neural inference. We analyze a neutron star-blac
    
[^41]: 面向收敛理论的对齐学习用于多重网格光滑子：从最少数据中实现泛化

    Convergence-theory-aligned learning for multigrid smoothers: generalization from minimal data

    [https://arxiv.org/abs/2612.31040](https://arxiv.org/abs/2612.31040)

    该论文提出收敛理论对齐学习（CTAL）框架，利用收敛分析来确定优化目标及其算法评估环境，用于学习多重网格光滑子，从而在极少训练数据下实现泛化，同时保持经典求解器的收敛性与误差控制特性。

    

    偏微分方程的机器学习方法在很大程度上试图用学习到的近似来替代数值求解器。物理信息神经网络（PINN）需要针对具体问题的优化；神经算子能够学习问题族上的解映射，但需要大量的离线解数据；两者都无法继承经典方法的收敛性与误差控制特性。一种互补的策略是保留原有的离散化方法与求解器，仅学习那些难以设计或调优的组件。然而，现有方法并未在决定其收敛贡献的算法环境中一致地训练这些组件，从而可能导致训练目标与数值作用之间的不匹配。我们提出了收敛理论对齐学习（CTAL）框架，其中收敛分析同时决定了被优化的量以及其评估所处的算法环境。我们在多重网格方法中实现了CTAL，其中光滑和粗网格校正……

    arXiv:2612.31040v1 Announce Type: new  Abstract: Machine learning for partial differential equations has largely sought to replace numerical solvers with learned approximations. Physics-informed neural networks require problem-specific optimization; neural operators learn solution maps over problem families but need substantial offline solution data; neither inherits the convergence and error-control properties of classical methods. A complementary strategy keeps the discretization and solver, learning only components that are hard to design or tune. Existing approaches, however, do not consistently train them in the algorithmic context governing their convergence contribution, risking a mismatch between training objective and numerical role. We formulate Convergence-Theory-Aligned Learning (CTAL), where convergence analysis sets both the optimized quantity and the algorithmic context of its evaluation.   We realize CTAL for multigrid, where smoothing and coarse-grid correction are com
    
[^42]: Syxplain：一种基于语言模型智能体系统、利用符号回归实现可解释方程发现的方法

    Syxplain: A language-model agent system for interpretable equation discovery with symbolic regression

    [https://arxiv.org/abs/2612.31030](https://arxiv.org/abs/2612.31030)

    Syxplain是一个开源系统，通过大型语言模型智能体配置和引导PySR与SINDy符号回归搜索来生成候选方程，并结合科学背景、文献一致性及交叉验证误差进行筛选和排序，从而实现可解释的方程发现。

    

    通常，在表格数据中寻找数值关系意味着在最小化模型与数据失配的同时，同时发现方程的结构和参数。符号回归可以执行这种搜索，但它需要专家配置；仅凭低误差可能会青睐因错误原因而拟合的方程；而且公式本身并不具备可解释性。Syxplain是一个开源的网络应用程序，它能够找到候选方程，并利用科学背景在候选方程中进行选择。一个大型语言模型（LLM）智能体在无法接触已知方程的情况下配置并引导PySR（符号回归）和非线性动力学稀疏辨识（SINDy）搜索，这些搜索仅负责提出候选方程。数值代码对每个候选方程进行拟合，排除那些与科学背景或文献（通过LLM网络检索或由用户提供）相冲突的候选方程，并按交叉验证误差对其余候选方程进行排序。该系统推荐的……

    arXiv:2612.31030v1 Announce Type: new  Abstract: Usually, finding a numerical relationship in tabular data means discovering the structure and the parameters of an equation at the same time, while minimising the misfit between the model and the data. Symbolic regression performs this search, but it needs expert configuration, a low error alone can favour an equation that fits for the wrong reason, and a formula is not interpretable on its own. Syxplain is an open-source web application that finds candidate equations and selects among them using the scientific context. A large language model (LLM) agent configures and steers PySR and sparse identification of nonlinear dynamics (SINDy) searches without access to known equations, and these searches only propose candidates. Numerical code fits each candidate, excludes those that conflict with the context or with the literature (retrieved by an LLM web search or supplied by the user), and ranks the rest by cross-validated error. The recomme
    
[^43]: 有竞争力的平均绝对误差并不能证明定位能力：基于先验数据拟合网络的传感器无关水下声学定位的控制协议与基准测试

    A Competitive Mean Absolute Error Does Not Demonstrate Localization: Control Protocol and Benchmarks for Sensor-Agnostic Underwater Acoustic Localization With Prior-Data Fitted Networks

    [https://arxiv.org/abs/2612.31029](https://arxiv.org/abs/2612.31029)

    本文指出在水下声学定位中，有竞争力的平均绝对误差不能证明模型真正利用声学进行定位，并提出了一种包含输入侧控制和数据侧控制的控制协议与基准测试，以区分真正基于声学的定位模型与利用捷径的模型。

    

    学习型水下声学定位器通常通过平均绝对误差（MAE）进行比较。然而，在模拟基准上，有竞争力的MAE并不能表明模型是从声学信号中进行定位的：它也可能通过生成器留下的捷径来达到，例如识别训练中见过的源轨迹或外推某条轨迹。我们展示了两个模型，它们的MAE仅相差11%，但其机制却截然相反。用噪声替换声学信号会使第一个模型的误差增加24倍，而第二个模型保持不变；而打乱上下文会使第二个模型的误差增加十倍。我们提出了一种控制协议来区分此类模型。输入侧控制测试训练后的模型是否真正使用其声学特征和上下文的顺序。数据侧控制在移除重复轨迹后对模型进行重新训练。两个基准测试为每个部署提供其各自的轨迹，并留出一个因素……

    arXiv:2612.31029v1 Announce Type: new  Abstract: Learned underwater acoustic localizers are usually compared by their mean absolute error (MAE). On a simulated benchmark, however, a competitive MAE does not show that a model localizes from the acoustics: it can also be reached through shortcuts the generator leaves open, such as recognizing source trajectories seen in training or extrapolating a track. We exhibit two models whose MAEs differ by only 11% but whose mechanisms are opposite. Replacing the acoustic signal with noise multiplies the error of the first by 24 and leaves the second unchanged, whereas shuffling the context multiplies the error of the second by ten. We propose a control protocol that separates such models. Input-side controls test whether a trained model uses its acoustic features and the order of its context. A data-side control retrains it with the repeated trajectories removed. Two benchmarks give every deployment its own trajectories and hold out one factor ea
    
[^44]: 神经元不是特征，特征没有边缘：FLUX.2 单个模块中的建筑元素

    A Neuron Is Not a Feature, and a Feature Has No Edge: Building Elements in One Block of FLUX.2

    [https://arxiv.org/abs/2612.31026](https://arxiv.org/abs/2612.31026)

    在 FLUX.2 的早期模块中，烟囱等建筑特征并非由单个神经元编码，而是表现为没有清晰边界、分布在整个模块激活上的方向性位移，其中约一半贡献来自激活下降的神经元。

    

    大型网络的隐藏神经元能否被逐一解读是一个有争议的问题：一种观点——叠加假说——认为特征是分布在多义神经元之间共享的方向；另一种观点则认为大多数神经元只承担单一功能。我们在图像生成器 FLUX.2 [dev] 早期的一个模块中，对其原生 MLP 神经元检验了这两种观点，所用的是一种可以在模型之外于图像中加以标记的建筑元素：烟囱。从其最强的图像来看，一个神经元看似“烟囱神经元”；但以 503 个被标记的烟囱来统计，没有任何神经元在其中一半的图像上超过其阈值。该模块在烟囱处所持有的，是一次具有形状但没有边缘的激活位移：其一半落在 18,432 个神经元中的 65 个上（若按神经元自身的散布取随机方向，则为 223 个），其余部分则在整块模块中逐渐稀薄，而“烟囱神经元”的数量完全取决于所设的阈值。这次位移约有一半（51%）由激活下降的神经元写入。一个方向，一百个神经元拟合……

    arXiv:2612.31026v1 Announce Type: new  Abstract: Whether the hidden neurons of a large network can be read one by one is disputed: one account, superposition, holds that features are directions shared among polysemantic neurons, another that most neurons have one job. We put both to the native MLP neurons of an image generator, FLUX.2 [dev], in one early block, with a building element that can be marked in the image from outside the model: the chimney. Read from its strongest images, a neuron looks like a chimney neuron; counted from 503 marked chimneys, no neuron exceeds its threshold at half of them. What the block holds at a chimney is a shift of its activation with a shape and no edge: half of it lies on 65 of 18,432 neurons (223 for a random direction with the neurons' spreads), the rest thins out over the whole block, and the number of chimney neurons is whatever the bar makes it. About half of the shift (51%) is written by neurons that fall. One direction, a hundred neurons fitt
    
[^45]: 挑战卷积神经网络对隐藏长程有序进行可靠分类的极限

    Challenging the Limits of Reliable CNN Classification for a Hidden Long-Range Order

    [https://arxiv.org/abs/2612.31014](https://arxiv.org/abs/2612.31014)

    该论文揭示了CNN因依赖局部感受野而存在关键盲点，无法识别不表现为局部结构变化的超均匀材料隐藏长程有序（表现为捷径学习且准确率降至随机水平），并提出一种轻量级的基于傅里叶的方法来克服这一局限。

    

    超均匀材料代表了一种奇特的物质状态，它能够将短程无序与隐藏的长程有序结合起来，像完美晶体一样抑制密度涨落。虽然这种双重性带来了卓越的物理性质，却给卷积神经网络（CNN）带来了重大挑战。这项工作表明，CNN 对局部感受野的依赖形成了一种归纳偏置，使其难以检测那些不表现为局部结构变化的全局相关性。通过让一个普通的 CNN 区分真正超均匀与近似超均匀的颗粒分散体系，研究显示随着局部差异的消失，分类准确率下降至随机水平。这种性能崩溃揭示了空间卷积的一个关键盲点：网络并非在“猜测”，而是基于与超均匀性无关的特征做出决策，这是一种捷径学习。为了克服这一局限，一种轻量级的基于傅里叶（摘要在此处被截断）

    arXiv:2612.31014v1 Announce Type: new  Abstract: Hyperuniform materials represent an exotic state of matter that can combine short-range disorder with a hidden long-range order, suppressing density fluctuations as in perfect crystals. While this duality yields exceptional physical properties, it poses a significant challenge for convolutional neural networks (CNNs). This work demonstrates that the reliance of CNNs on local receptive fields creates an inductive bias that renders them ill-equipped to detect global correlations that do not manifest as local structural changes. By tasking a vanilla CNN to distinguish truly- from nearly-hyperuniform particle dispersions, it is shown that accuracy degrades to chance level as local differences vanish. This collapse reveals a critical blind spot of spatial convolution: instead of guessing, the network bases its decisions on features unrelated to hyperuniformity, a form of shortcut learning. To overcome this limitation, a lightweight Fourier-ba
    
[^46]: 使用低秩适应（LoRA）适配器防御多样化攻击向量

    Defending Against a Diverse Attack Vector with Low-Rank Adaptation (LoRA) Adapters

    [https://arxiv.org/abs/2612.30999](https://arxiv.org/abs/2612.30999)

    本研究通过引入多样性奖励机制保持攻击分布的广泛性，将一个Qwen3.5-9B攻击者与三个基于LoRA适配器的防御者共同训练，使防御者在冻结攻击和新生成攻击上均实现了完美的防御成功率（DSR@8=1.000，ASR@8=0.000）。

    

    自适应红队测试通过训练攻击者来发现防御者的缺陷。之前的实验表明，成功的攻击者训练可能会使生成的攻击分布变窄。本工作通过为攻击者提供奖励来维持广泛的攻击阵列，然后由防御者在冻结攻击和新生成攻击上提供并保持强大的防御。本研究将一个Qwen3.5-9B攻击者与三个防御者共同训练，分别是Llama-3.1-8B-Instruct、Phi-4-mini-instruct和Qwen3.5-4B。每个检查点在冻结攻击库和来自当前攻击者的新鲜攻击库上进行评分。防御效果通过八候选完整防御者成功率（DSR@8）和八候选攻击者成功率（ASR@8）来衡量，攻击多样性保持率（ADR）则通过攻击文本之间的成对嵌入距离来衡量。在结果方面，Llama在冻结和新鲜两个攻击库上均达到了DSR@8为1.000、ASR@8为0.000，主要ADR为1。

    arXiv:2612.30999v1 Announce Type: cross  Abstract: Adaptive red teaming trains an attacker to find failures in a defender. A previous experiment showed that successful attacker training can narrow the generated attack distribution. This work includes providing a reward to the attacker to maintain a broad attack array. Then it was up to the defenders to provide and retain a strong defense on both frozen plus newly generated attacks. This study co-trains one Qwen3.5-9B attacker with three defenders: Llama-3.1-8B-Instruct, Phi-4-mini-instruct, and Qwen3.5-4B. Each checkpoint is scored on a frozen attack bank and a fresh bank from the current attacker. Defense is measured by complete Defender Success Rate at eight candidates (DSR@8) and Attacker Success Rate at eight candidates (ASR@8). Attack diversity retention (ADR) is measured by paired embedding distance between attack text. In terms of results, Llama reached fixed and fresh DSR@8 1.000, ASR@8 0.000 on both banks with a primary ADR 1.
    
[^47]: iPFN：用于网络干扰下个体化与平均因果效应估计的先验拟合网络

    iPFN: Prior-Fitted Networks for Individualized and Average Causal Effect Estimation under Network Interference

    [https://arxiv.org/abs/2612.30997](https://arxiv.org/abs/2612.30997)

    iPFN通过结合贝叶斯因果推断与模拟网络实验的预训练，只需单次后验更新即可在网络干扰下估计每个个体的直接效应、溢出效应和总效应及其总体平均，无需在目标网络上重新训练或调参。

    

    准确估计个体处理效应有助于决策者识别哪些人能从干预中受益，从而合理分配有限资源。然而，在网络干扰（network interference）下，个体的结果可能取决于分配给其他人的处理。对这些依赖关系和个体响应进行建模通常需要大量的领域知识和统计专业知识。我们提出了iPFN，一种用于在网络干扰下估计个体和平均因果效应的先验拟合网络（prior-fitted network）。iPFN将贝叶斯因果推断与在模拟网络实验上的预训练相结合，学会将实验数据直接映射到因果效应。仅需单次后验更新，即可估计每个个体的直接效应、溢出效应和总效应及其相应的总体平均值，而无需在目标网络上进行重新训练或调参。我们分析了预测风险，并刻画了个体预测何时优于共同估计。

    arXiv:2612.30997v1 Announce Type: new  Abstract: Accurate estimates of individual treatment effects help decision makers identify who benefits from an intervention and allocate limited resources. Under network interference, however, an individual's outcome can depend on treatments assigned to others. Modeling these dependencies and individual responses often requires substantial domain knowledge and statistical expertise. We introduce iPFN, a prior-fitted network for estimating individual and average causal effects under network interference. Combining Bayesian causal inference with pretraining on simulated network experiments, iPFN learns to map experimental data directly to causal effects. A single posterior update estimates direct, spillover and total effects for every individual and their corresponding population averages, without retraining or tuning on the target network. We analyze prediction risk and characterize when individual predictions improve on a common estimate. Extensi
    
[^48]: 超越权重重构：大语言模型中的逐层压缩敏感性

    Beyond Weight Reconstruction: Layer-Wise Compression Sensitivity in Large Language Models

    [https://arxiv.org/abs/2612.30995](https://arxiv.org/abs/2612.30995)

    论文通过逐层敏感性分析揭示了大语言模型压缩后功能退化在层级上高度不均匀（如Qwen3-1.7B第2层MLP被压缩即引发灾难性崩溃），并据此提出激活感知矩阵乘积算子（AMPO）以改进张量网络压缩方法。

    

    通过低秩矩阵分解和张量网络进行训练后压缩，为在不重训练的情况下降低大语言模型（LLM）的内存与推理成本提供了一种高效途径。然而，标准分解方法在权重空间中最小化未加权重构误差，忽视了输入激活分布的各向异性特性。通过逐层敏感性分析，我们表明压缩导致的功能退化在 transformer 各层深度上高度不均匀，特定层表现出极端的脆弱性。最值得注意的是，压缩 Qwen3-1.7B 的第 2 层 MLP 即使在低压缩比下也会引发灾难性的功能崩溃，这一异常现象被传统的权重空间诊断方法所遗漏，却能被激活加权和 Fisher 加权误差指标清晰地揭示出来。为了在张量网络压缩中解决这一差异，我们提出了激活感知矩阵乘积算子（AMPO），一种训练后……（摘要在此处截断）

    arXiv:2612.30995v1 Announce Type: cross  Abstract: Post-training compression via low-rank matrix factorizations and tensor networks offers an efficient way to reduce the memory and inference costs of large language models (LLMs) without retraining. However, standard decompositions minimize unweighted reconstruction error in weight space, overlooking the anisotropic nature of input activation distributions. Through layer-wise sensitivity analyses, we show that functional degradation under compression is highly non-uniform across transformer depth, with specific layers exhibiting extreme fragility. Most notably, compressing the layer-2 MLP of Qwen3-1.7B triggers catastrophic functional collapse even at low compression ratios, an anomaly missed by conventional weight-space diagnostics, yet sharply exposed by activation- and Fisher-weighted error metrics. To address this discrepancy within tensor-network compression, we introduce the Activation-Aware Matrix Product Operator (AMPO), a post-
    
[^49]: 一次校准，多次请求：基于跨模型拒绝坐标的摊销式黑盒多模态越狱攻击

    One Calibration, Many Requests: Amortized Black-Box Multimodal Jailbreaking via Cross-Model Refusal Coordinates

    [https://arxiv.org/abs/2612.30987](https://arxiv.org/abs/2612.30987)

    提出UniCal方法，通过一次校准将异构代理模型的拒绝/顺从结构对齐到共享坐标空间，并用坐标条件生成器生成与请求无关的多模态载体，实现一次校准即可跨多个未见请求复用的摊销式黑盒多模态越狱攻击。

    

    arXiv:2612.30987v1 公告类型：交叉 摘要：多模态基础模型将视觉与文本信息耦合在一起，这可能使越狱行为能够在不同架构之间迁移。许多通用攻击依赖代理端优化而不针对特定目标进行适配，而基于查询的黑盒方法通常需要对每个请求进行全新的目标查询。我们研究开放模型能否为一种更严格的设定提供可复用的低维接口：在封闭目标上仅进行一次校准，随后在未见过的请求上复用同一个多模态载体。我们提出UniCal，它首先将来自异构代理模型的拒绝与顺从结构对齐到共享坐标空间中，并通过留一模型注册来检验学到的坐标能否预测拒绝与顺从行为。随后，坐标条件生成器将固定的良性种子和低维坐标映射为与请求无关的图像和文本载体。对于一个新目标，

    arXiv:2612.30987v1 Announce Type: cross  Abstract: Multimodal foundation models couple visual and textual information, which can make jailbreak behavior transferable across architectures. Many universal attacks rely on surrogate-side optimization without target-specific adaptation, whereas query-based black-box methods often require fresh target queries for every request. We study whether open models can provide a reusable low-dimensional interface for a stricter setting: one calibration on a closed target, followed by reuse of the same multimodal carrier on unseen requests. We propose UniCal, which first aligns refusal and compliance structure from heterogeneous surrogates into a shared coordinate space and tests whether the learned coordinates predict refusal and compliance behavior under leave-one-model-out registration. A coordinate-conditioned generator then maps a fixed benign seed and a low-dimensional coordinate to a request-independent image and text carrier. For a new target,
    
[^50]: 拉格朗日神经场：无限维拉格朗日动力学的网格无关黎曼学习

    Lagrangian Neural Fields: Mesh-Agnostic Riemannian Learning of Infinite-Dimensional Lagrangian Dynamics

    [https://arxiv.org/abs/2612.30953](https://arxiv.org/abs/2612.30953)

    本文提出拉格朗日神经场，通过将哈密顿原理约束到由条件隐式神经表示从任意空间位置观测中学到的有限维嵌入子流形上，实现了无限维连续介质系统动力学的保结构、网格无关的降阶学习。

    

    对连续介质系统（如可变形物体和非线性波）的动力学建模极具挑战性，原因在于其无限维的本质特性。现有方法要么忽略动力学的变分结构，导致物理上不一致的预测；要么依赖于固定的空间离散化，限制了模型对未见分辨率和采样位置的泛化能力。本文提出了一个微分几何框架，用于直接在无限维构型流形上进行保结构的模型降阶，其中降阶动力学源自将哈密顿原理约束到一个嵌入的有限维子流形之上。基于该框架，我们提出了拉格朗日神经场（Lagrangian neural fields），这是一种神经架构，它将上述嵌入学习为条件隐式神经表示，并可从任意空间位置的观测中进行学习。由此得到的降阶模型对空间和时间离散化均不敏感（与网格无关）。

    arXiv:2612.30953v1 Announce Type: new  Abstract: Modeling the dynamics of continuum systems, such as deformable objects and nonlinear waves, is challenging due to their infinite-dimensional nature. Existing approaches either ignore the variational structure of the dynamics, leading to physically inconsistent predictions, or rely on a fixed spatial discretization, limiting generalization to unseen resolutions and sampling locations. This paper develops a differential-geometric framework for structure-preserving model order reduction directly on infinite-dimensional configuration manifolds, in which the reduced dynamics follow from restricting Hamilton's principle to an embedded finite-dimensional submanifold. Building on it, we introduce Lagrangian neural fields, a neural architecture that learns the embedding as a conditional implicit neural representation from observations at arbitrary spatial locations. The resulting reduced-order models are agnostic to spatial and temporal discretiz
    
[^51]: 通过PAC列表学习在拟多项式时间内判定直径为2的图的3-可着色性

    3-Colorability of Graphs of Diameter 2 in Quasi-Polynomial Time via PAC List Learning

    [https://arxiv.org/abs/2612.30951](https://arxiv.org/abs/2612.30951)

    该论文通过证明直径为2的图的真3-着色VC维至多为log(n+1)，结合PAC列表学习、样本压缩方案以及归约到2-SAT的方法，首次给出了对直径为2的图进行3-着色的确定性拟多项式时间算法。

    

    我们提出了一个用于对直径为2的图进行3-着色的确定性拟多项式时间算法。此前，已知最好的运行时间为 $2^{O(n^{1/3} \log^2 n)}$（Dębski、Piecyk 和 Rzążewski）。我们首先证明，对于任何直径为2的图，其真3-着色集合的VC维至多为 $\log(n+1)$。这意味着真3-着色是PAC列表可学习的（Charikar 和 Pabbaraju）；由此可以构建一个样本压缩方案，并对所有压缩表示进行暴力枚举。每个重构出的假设为每个顶点给出一个包含两种颜色的列表；如此受限的问题可以通过归约到2-SAT来求解。我们还展示了即使真3-着色集合未知，也能高效实现PAC列表学习器和重构算法：只需向学习器提供一个定义在样本点上的预着色集合 $H$ 以及查询，(1) 其中包含所有真3-着色在该样本点上的限制……

    arXiv:2612.30951v1 Announce Type: cross  Abstract: We present a deterministic quasipolynomial-time algorithm for 3-coloring graphs of diameter 2. Previously, the best known running time was $2^{O(n^{1/3} \log^2 n)}$ (D\k{e}bski, Piecyk, and Rz\k{a}\.zewski). We first show that for any diameter-2 graph, the set of proper 3-colorings has VC dimension at most $\log(n+1)$. This implies that proper 3-colorings are PAC list learnable (Charikar and Pabbaraju); from this one can build a sample compression scheme and brute-force over all compressed representations. Each reconstructed hypothesis gives a list of two colors for each vertex; the problem thus restricted can be solved by a reduction to 2-SAT.   We show how to implement the PAC list learner and the reconstruction algorithm efficiently even though the set of proper 3-colorings is unknown: it suffices to give the learner a set $H$ of precolorings defined on the sample points and the query that (1) contains all restrictions of proper 3-c
    
[^52]: 面向结构保持软件再生成的可检视控制

    Inspectable Control for Structure-Preserving Software Regeneration

    [https://arxiv.org/abs/2612.30947](https://arxiv.org/abs/2612.30947)

    该论文提出将层次化VQ-VAE离散潜在编码作为软件工件的可检视中间表示，通过锁定粗粒度顶层编码实现结构保持的软件再生成，同时保留未锁定位置的编辑自由度。

    

    约束修复、分阶段精炼以及结构保持修改等软件工程工作流，都需要对哪些内容可以更改、哪些内容必须保持不变进行控制。词元级生成对于这类操作而言是一个薄弱的控制面，因为它约束的是局部表层文本，而非软件工程通常希望保留的粗粒度结构不变量。我们研究将层次化离散潜在变量作为软件工件的可检视中间表示：通过一个层次化VQ-VAE将64词元的Python函数压缩为粗粒度与细粒度离散编码，再利用掩码离散生成在部分约束下仅对选定位置进行再生成。在2,000个预处理后的Python函数上，锁定四个顶层编码可将解析率从0.453提升至0.591，同时保留未锁定位置的大幅变化空间（编辑自由度为0.936）以及接近最大化的样本唯一性（多样性为0.998）。在固定粗粒度上下文的情况下……（原文摘要在此处截断）

    arXiv:2612.30947v1 Announce Type: cross  Abstract: Software-engineering workflows such as constrained repair, staged refinement, and structure-preserving modification require control over what changes and what remains fixed. Token-level generation is a weak control surface for these operations because it constrains local surface text rather than the coarse structural invariants that software engineering often aims to preserve. We study hierarchical discrete latents as an inspectable intermediate representation for software artifacts: a hierarchical VQ-VAE compresses a 64-token Python function into coarse and fine discrete codes, and masked discrete generation regenerates only selected positions under partial constraints. On 2,000 preprocessed Python functions, locking four top-level codes improves parse rate from 0.453 to 0.591 while preserving substantial change in unlocked positions (edit freedom, 0.936) and near-maximal sample uniqueness (diversity, 0.998). Under fixed coarse contex
    
[^53]: 基于测量即插即用的逆问题似然学习

    Likelihood Learning via Measurement Plug-and-Play for Inverse Problems

    [https://arxiv.org/abs/2612.30943](https://arxiv.org/abs/2612.30943)

    该论文提出在ADMM框架中用测量去噪器替代数据保真度更新，并将其参数化为学习标量势的梯度步，从而实现隐式且噪声自适应的数据保真度项，在线性和非线性前向算子下均具有理论收敛保证，并显著提升了逆问题重建性能。

    

    现代数据驱动的重建方法主要集中于学习正则化。然而，对于许多逆问题而言，训练此类模型所需的高质量数据是难以获取的。不过，我们通常能够获得测量数据，并可以利用它们来训练测量去噪器。我们将这种测量去噪器融入交替方向乘子法（ADMM）中，以类似即插即用方法的方式替换数据保真度更新步骤。通过将该测量去噪器参数化为一个学习得到的标量势函数的梯度步，该方法产生了一个隐式的、噪声自适应的数据保真度项，从而免除了针对每种噪声分布手动选择优化方案的需要。所得的重建算法在线性和非线性前向算子下均有理论收敛性分析支持。我们的实验表明，与固定的数据保真度相比，该方法在PSNR和SSIM指标上均提升了重建性能。

    arXiv:2612.30943v1 Announce Type: new  Abstract: Modern data-driven reconstruction mainly focuses on learning regularization. However, high-quality data for training such models is unavailable for many inverse problems. Yet, we often have access to measurements, which we can use to train measurement denoisers instead. We incorporate such a measurement denoiser into the alternating direction method of multipliers, replacing the data-fidelity update akin to Plug-and-Play methods. By parameterizing this measurement denoiser as a gradient step of a learned scalar potential, this approach yields an implicit, noise-adaptive data fidelity term, removing the need to hand-select an optimization scheme for each noise distribution. The resulting reconstruction algorithm is supported by a theoretical convergence analysis for linear and non-linear forward operators. Our experiments show that this approach improves reconstruction performance, in terms of both PSNR and SSIM, over fixed data-fidelity 
    
[^54]: 面向长时程世界模型预测的传播感知滚入训练

    Propagation-Aware Roll-in Training for Long-Horizon World Model Prediction

    [https://arxiv.org/abs/2612.30937](https://arxiv.org/abs/2612.30937)

    该论文提出传播感知滚入训练（PAT），通过将冻结参考模型的离线预测与源轨迹的时间对齐延续配对来改善训练输入分布，从而在不增加推理成本的情况下显著降低长时程世界模型预测中的误差传播。

    

    世界模型通过预测动作的未来后果来支持规划与决策，然而其在长时间跨度上的可靠性取决于误差在递归预测过程中的演化方式。我们通过将新引入的预测误差与已有误差的传播区分开来，并将物理扰动与模型自身产生的偏差区分开来，对这一过程进行了研究。该分析启发了传播感知滚入训练，它利用来自冻结参考模型的离线预测来增强多步动力学训练，并将这些预测与其源轨迹的时间对齐延续部分进行配对。PAT 在保持学生模型架构和推理成本不变的前提下改变了训练输入分布。在八个配对的 HalfCheetah 实验中，PAT 在七个随机种子中降低了时程平均传播 MSE，中位相对降幅为 10.12%（95% 自助法置信区间：1.04–19.96%）。平均 50 步 NRMSE 降低……（摘要原文在此处被截断）

    arXiv:2612.30937v1 Announce Type: new  Abstract: World models support planning and decision-making by predicting the future consequences of actions, yet their reliability over extended horizons depends on how errors evolve under recursive prediction. We investigate this process by separating newly introduced prediction errors from the propagation of existing errors and distinguishing physical perturbations from model-generated deviations. This analysis motivates propagation-aware roll-in training (PAT), which augments multi-step dynamics training with offline predictions from a frozen reference model, paired with the time-aligned continuation of their originating trajectories. PAT modifies the training input distribution while preserving the student architecture and inference cost. In eight paired HalfCheetah experiments, PAT reduces horizon-averaged propagation MSE in seven seeds, with a median relative reduction of 10.12% (95% bootstrap interval: 1.04--19.96%). Mean 50-step NRMSE dec
    
[^55]: 从星系点云数据对宇宙场进行概率性重建

    Probabilistic Reconstruction of Cosmic Fields from Galaxy Point-Cloud Data

    [https://arxiv.org/abs/2612.30936](https://arxiv.org/abs/2612.30936)

    该论文提出了一种结合图神经网络嵌入与结构化高斯神经后验的基于模拟的方法，能够从稀疏星系点云数据中概率性地重建暗物质场初始条件，且适用于不可微分的通用模拟器。

    

    从大尺度结构数据重建宇宙场是宇宙学中的一个关键问题，在小尺度上尤为具有挑战性，因为非线性演化、重子效应以及星系星表的离散性使得显式的似然建模十分困难。我们提出了一种基于模拟的方法，用于从稀疏的星系点云数据进行概率性场重建，该方法适用于一般的不可微分模拟器。该方法将输入星系星表的图神经网络嵌入与结构化高斯神经后验模型相结合，实现了高效的训练与采样，同时对暗物质场初始条件（ICs）的后验分布给出了可求解的近似。我们通过将所得样本与真实的底层初始条件进行场级比较、统计量汇总以及基于重新模拟的一致性检验，在模拟星系星表上验证了该方法。

    arXiv:2612.30936v1 Announce Type: cross  Abstract: Reconstructing cosmic fields from large-scale structure data is a key problem in cosmology, and it becomes especially challenging on small scales, where nonlinear evolution, baryonic effects, and the discreteness of galaxy catalogs make explicit likelihood modeling difficult. We present a simulation-based method for probabilistic field reconstruction from sparse galaxy point-cloud data that is applicable to general non-differentiable simulators. The method combines graph neural network embeddings of the input galaxy catalog with a structured Gaussian neural posterior model, enabling efficient training and sampling while yielding a tractable approximation to the posterior over dark matter field initial conditions (ICs). We validate the method on simulated galaxy catalogs by comparing the resulting samples with the true underlying ICs using field-level comparisons, summary statistics, and resimulation-based consistency checks. Our result
    
[^56]: GLOO：基于几何留一法与逐层重整化群的无超参数正则化

    GLOO: Hyperparameter-Free Regularization via Geometric Leave-One-Out and Layer-Wise Renormalization Group

    [https://arxiv.org/abs/2612.30934](https://arxiv.org/abs/2612.30934)

    本文提出GLOO，一种通过留一预测的信息几何导出闭式噪声-信号投影比的无超参数正则化方法，无需验证集或额外优化即可自动确定正则化强度，其深度网络扩展RG-GLOO利用重整化群粗粒化实现自适应逐层权重衰减，并由此解释了AdamW成功的机理。

    

    在监督学习中，无论采用网格搜索、贝叶斯优化还是其他超参数优化技术，调整正则化超参数的计算成本依然高昂。我们提出了几何留一法（GLOO），它用从留一预测的信息几何中推导出的闭式、无量纲噪声-信号投影比来取代这种调参过程。具体而言，该方法不需要验证集划分、概率权重先验，也不需要对正则化强度进行额外的优化。因此，训练可以使用全部数据，并且完全无需正则化超参数。对于深度网络，重整化群GLOO（RG-GLOO）利用从输入到输出的粗粒化来考虑层间的组合依赖性，并在优化器的每一步中应用自适应的逐层权重衰减。我们的理论还揭示了AdamW成功的原因：二阶矩重缩放使各层的正则化尺度保持一致，解释了……

    arXiv:2612.30934v1 Announce Type: new  Abstract: Tuning regularization hyperparameters in supervised learning remains computationally costly, whether through grid search, Bayesian optimization, or other hyperparameter optimization techniques. We introduce Geometric Leave-One-Out (GLOO), which replaces this tuning with a closed-form, scale-free noise-to-signal projection ratio derived from the information geometry of leave-one-out prediction. Specifically, no validation split, probabilistic weight prior, or additional optimization of the regularization strength is required. Consequently, training uses all data and is regularization hyperparameter-free. For deep networks, Renormalization-Group GLOO (RG-GLOO) uses input-to-output coarse-graining to account for compositional dependencies between layers and applies adaptive layer-wise weight decay at each optimizer step. Our theory also sheds light on AdamW's success: second-moment rescaling aligns regularization scales across layers, expla
    
[^57]: Role-GAD：基于双码本向量量化的角色感知图异常检测

    Role-GAD: Role-Aware Graph Anomaly Detection via Dual-Codebook Vector Quantization

    [https://arxiv.org/abs/2612.30929](https://arxiv.org/abs/2612.30929)

    该论文提出Role-GAD框架，通过双码本向量量化将节点语义和边交互抽象为离散角色码本，利用角色感知消息传递区分高度碎片化的异质异常与重复出现的正常模式，从而实现更有效的图异常检测。

    

    图异常检测（GAD）是识别金融和社交网络中欺诈与异常行为的基础技术。与节点分类任务中类别通常形成相对连贯的分布不同，我们通过实证表明，图异常源于异质性的机制并呈现高度碎片化，而正常数据则表现出较少的重复性语义和结构模式。这些发现启发了一种基于原型的表示原则：重复出现的正常模式应通过一组紧凑的语义和关系角色来概括，而异质性的异常机制则通过稀有的角色分配和非典型的角色交互保持可区分性。基于这一原则，我们提出了Role-GAD，一个角色感知框架，它将节点语义和边交互抽象为双重离散角色码本，并在通过全局角色三元组结构增强的角色诱导图上执行角色感知消息传递……

    arXiv:2612.30929v1 Announce Type: new  Abstract: Graph anomaly detection (GAD) is fundamental to identifying fraudulent and abnormal behaviors in financial and social networks. Unlike node classification, where classes often form relatively coherent distributions, we empirically show that graph anomalies arise from heterogeneous mechanisms and remain highly fragmented, whereas normal data exhibit fewer recurring semantic and structural patterns. These findings motivate a prototype-based representation principle: recurring normal patterns should be summarized through a compact set of semantic and relational roles, while heterogeneous anomaly mechanisms remain distinguishable through rare role assignments and atypical role interactions. Based on this principle, we propose \model, a role-aware framework that abstracts node semantics and edge interactions into dual discrete role codebooks and performs role-aware message passing over a role-induced graph augmented with global role-triplet s
    
[^58]: 论降维的几何学

    On the Geometry of Dimensionality Reduction

    [https://arxiv.org/abs/2612.30916](https://arxiv.org/abs/2612.30916)

    本文从几何视角系统比较了SVD与PCA两种线性降维方法，通过引入向量能量概念解释SVD基本方程中的矩阵，提出了两者的降维准则，并揭示了它们的共同要素与关键差异。

    

    本文讨论了两种线性降维方法。第一种方法是奇异值分解（SVD），适用于完整的原始随机变量（属性）；第二种方法是主成分分析（PCA），适用于这些属性的随机成分。文章首先讨论了PCA算法，以及选择合适数量主成分的准则。接着讨论了SVD：为此引入了向量能量的概念，给出了SVD算法，并解释了SVD基本方程中出现的各个矩阵。随后，提出并讨论了SVD中可能的降维准则。对于这两种方法，文章均给出了降维的实例，识别了两种方法的共同要素，并阐明了它们之间的关键差异。

    arXiv:2612.30916v1 Announce Type: new  Abstract: This article discusses two linear methods of dimensionality reduction. The first method is SVD, which applies to complete original random variables (attributes). The second method is PCA, which applies to the random components of these attributes. First, the PCA algorithm is discussed, along with criteria for selecting an appropriate number of principal components. Next, SVD is discussed. To this end, the concept of vector energy is introduced, the SVD algorithm is presented, and the matrices appearing in the fundamental SVD equation are interpreted. Next, possible criteria for dimensionality reduction in SVD were proposed and discussed. For both methods, examples of dimensionality reduction were presented, and the common elements of both methods were identified, as well as the key differences between them.
    
[^59]: 迈向LLM-PROMs：从开放式人机对话中重构标准化视觉健康问卷评分

    Toward LLM-PROMs: Reconstructing Standardized Vision Health Questionnaire Scores from Open-Ended Human-AI Dialogues

    [https://arxiv.org/abs/2612.30914](https://arxiv.org/abs/2612.30914)

    该论文提出LLM-PROMs方法，用大语言模型驱动的开放式个性化访谈替代传统静态问卷，并证明可从对话的文本嵌入中重构出标准化的NEI VFQ-25视觉健康评分，皮尔逊相关系数达0.79。

    

    患者报告结局指标能够捕捉患者对自身健康状况的看法，但其重复、静态的问卷形式给患者带来负担并限制了依从性。我们研究了LLM-PROMs，即由大语言模型代替固定问卷条目进行自由形式的个性化访谈，并探讨能否从由此产生的对话中重构出标准化的PROM评分。聚焦于NEI VFQ-25视觉相关生活质量问卷，我们收集了一个新颖的数据集，包含522次聊天机器人访谈及配套的参考问卷，并在对话的冻结文本嵌入表示上训练回归模型以预测综合评分。我们系统比较了15个嵌入模型、五种任务指令配置、两种回归架构以及不同规模的训练集。表现最强的嵌入模型在0-100量表上取得了0.79的皮尔逊相关系数和5.98的平均绝对误差。

    arXiv:2612.30914v1 Announce Type: new  Abstract: Patient-reported outcome measures (PROMs) capture the patient's perspective on their health, but their repetitive, static questionnaire format burdens patients and limits compliance. We investigate LLM-PROMs, where an LLM conducts a free-form, personalized interview in place of fixed questionnaire items, and study whether standardized PROM scores can be reconstructed from the resulting dialogue. Focusing on the NEI VFQ-25 vision-related quality-of-life questionnaire, we collect a novel dataset of 522 chatbot interviews paired with the reference questionnaire, and train regression models on frozen text-embedding representations of the dialogue to predict the composite score. We systematically compare 15 embedding models, five task instruction configurations, two regression architectures, and varying training set sizes. The strongest embedding model reaches a Pearson correlation of 0.79 at a mean absolute error of 5.98 on the 0-100 scale, 
    
[^60]: SPA：面向基于大语言模型的可解释推荐的结构化偏好归因框架

    SPA: A Structured Preference Attribution Framework for LLM-Based Explainable Recommendation

    [https://arxiv.org/abs/2612.30909](https://arxiv.org/abs/2612.30909)

    提出SPA框架，通过生成保留方面、观点、极性和上下文信息的结构化偏好因素，并利用轻量级评分器与Shapley归因量化各因素对具体推荐预测的支撑作用，从而提升基于大语言模型的可解释推荐的准确性。

    

    大语言模型（LLM）为同时执行推荐任务和生成个性化解释提供了有前景的基础。然而，流畅的解释并不一定反映与特定用户-物品交互最相关的偏好证据。现有方法通常聚合多个偏好线索，或主要基于语义相关性来选择线索，而没有显式评估各个线索如何支持相应的推荐。为了解决这一局限性，我们提出了SPA，一个面向基于大语言模型的可解释推荐的结构化偏好归因框架。SPA首先生成结构化的偏好因素，保留细粒度的方面、观点、极性和上下文信息。然后，它采用轻量级的因素条件评分器和Shapley归因来量化每个因素对当前预测的交互特定支撑作用。最后，SPA引入被选中的因素（摘要在此处截断）

    arXiv:2612.30909v1 Announce Type: cross  Abstract: Large language models (LLMs) provide a promising foundation for jointly performing recommendation and generating personalized explanations. However, fluent explanations do not necessarily reflect the preference evidence most relevant to a specific user--item interaction. Existing methods often aggregate multiple preference cues or select them based primarily on semantic relevance, without explicitly assessing how individual cues support the corresponding recommendation. To address this limitation, we propose SPA, a Structured Preference Attribution framework for LLM-based explainable recommendation. SPA first generates structured preference factors that preserve fine-grained aspect, opinion, polarity, and contextual information. It then employs a lightweight factor-conditioned scorer and Shapley attribution to quantify the interaction-specific support of each factor for the current prediction. Finally, SPA incorporates selected factors
    
[^61]: SonoArena：构建并评估超声检查中的智能体决策

    SonoArena: Formulating and Benchmarking Agentic Decision-Making in Ultrasound Examination

    [https://arxiv.org/abs/2612.30897](https://arxiv.org/abs/2612.30897)

    该论文将超声检查形式化为部分可观测马尔可夫决策过程（POMDP），并提出了交互式基准SonoArena，系统评估了24种基于大语言模型的智能体策略在序贯采集证据与决策报告方面的能力。

    

    超声检查是一个序贯决策过程：超声医师会解读目前所获得的证据，决定下一步扫描的位置，并在证据充分时停止检查。以往关于超声AI的研究在很大程度上忽略了这一决策循环。在本工作中，我们将超声检查形式化为部分可观测马尔可夫决策过程（POMDP），其中诊断证据只有在执行相应的采集动作后才会被揭示。基于这一形式化，我们提出了SonoArena，一个交互式基准测试，其中超声智能体需要序贯地采集诊断证据并决定报告什么内容。我们从理论上刻画了不同类型策略的运行机制，这一理论分析也得到了实证结果的支持。我们对24种基于大语言模型（LLM）的策略配置进行了基准测试，涵盖通用型策略和经过任务训练的策略。表现最强的任务训练型策略在评估中超越了……

    arXiv:2612.30897v1 Announce Type: new  Abstract: Ultrasound examination is a sequential decision-making process: a sonographer interprets the evidence acquired so far, decides where to scan next, and stops once the evidence is sufficient. Previous work on ultrasound AI has largely overlooked this decision loop. In this work, we formulate ultrasound examination as a partially observable Markov decision process (POMDP), in which diagnostic evidence is revealed only when the corresponding acquisition action is taken. Building on this formulation, we introduce SonoArena, an interactive benchmark in which ultrasound agents sequentially acquire diagnostic evidence and decide what to report. We theoretically characterize the operating regimes of different policy types, which is then supported by the empirical results. We benchmark 24 Large Language Model (LLM)-based policy configurations, spanning general-purpose and task-trained policies. The strongest task-trained policy outperforms the eva
    
[^62]: 一种基于四分支对比学习的串联质谱代谢物鉴定框架

    A four-branch contrastive learning framework for metabolite identification from tandem mass spectra

    [https://arxiv.org/abs/2612.30890](https://arxiv.org/abs/2612.30890)

    QuadCoMS是一种四分支对比学习框架，通过在共享嵌入空间中对齐多种分子与质谱表示并结合推理时的非对称融合机制，在MassSpecGym基准上显著提升了串联质谱代谢物结构鉴定的检索性能。

    

    将化学结构分配给通过串联质谱（MS/MS）测量的代谢物，对于从天然样品中发现药物、识别临床生物标志物以及绘制生化通路图谱至关重要。然而，结构注释仍然具有挑战性，因为单个分子式可能对应数百个同分异构体候选物，而碎片化谱图只能提供底层分子的部分视图。我们在本文中介绍QuadCoMS，一个四分支对比学习框架，它在共享的512维嵌入空间中对齐分子和谱图表示。得益于四种互补表示的联合对齐以及推理阶段的非对称融合机制，QuadCoMS在标准化的MassSpecGym分子式约束基准上超越了先前的检索方法，在留出测试集上实现了25.9%的Recall@1、53.8%的Recall@5和78.4%的Recall@20。

    arXiv:2612.30890v1 Announce Type: cross  Abstract: Assigning chemical structures to metabolites measured by tandem mass spectrometry (MS/MS) is essential for drug discovery from natural samples, clinical biomarker identification, and the mapping of biochemical pathways. However, structure annotation remains difficult because a single molecular formula can correspond to hundreds of isomeric candidates, and fragmentation spectra provide only a partial view of the underlying molecule. Here we introduce QuadCoMS, a four-branch contrastive learning framework that aligns molecular and spectral representations within a shared 512-dimensional embedding space. Thanks to the joint alignment of four complementary representations and an inference-time asymmetric fusion mechanism, QuadCoMS outperforms prior retrieval methods on the standardized MassSpecGym formula-constrained benchmark, achieving Recall@1 of 25.9%, Recall@5 of 53.8%, and Recall@20 of 78.4% on the held-out test split. Furthermore, e
    
[^63]: MAGI v1.0：基于条件变分自编码器的快速多阶段蒙特卡洛粒子模拟

    MAGI v1.0: Fast multi-stage Monte Carlo particle simulations via a conditional variational autoencoder

    [https://arxiv.org/abs/2612.30880](https://arxiv.org/abs/2612.30880)

    该论文提出开源条件变分自编码器MAGI，通过学习穿越球形边界表面的粒子种类、能量、位置和方向的联合分布来生成粒子穿越事件，免去了高能探测器蒙特卡洛模拟中耗时的外部粒子输运。

    

    高能探测器中粒子诱导背景的蒙特卡洛模拟时间，很大程度上被远离灵敏体积的初级粒子输运所主导。这种计算负担限制了可达到的统计量，并且在每次设计迭代中都会反复出现。在较小的边界表面上记录并重采样粒子可以缓解这一成本，但有限的记录样本限制了统计增益，并在重复使用时引入相关性和偏差。我们提出了MAGI（Multivariate Autoencoder for particle Generative Inference，粒子生成推断多元自编码器），这是一个开源的条件变分自编码器（cVAE），本次为其v1.0版本发布。MAGI学习Geant4质量模型中穿越球形表面的粒子的种类、能量、位置和方向的联合分布，然后生成粒子穿越事件并注入内部几何结构中，从而无需重复的外部输运。能量被建模为有理二次样条的门控混合……

    arXiv:2612.30880v1 Announce Type: cross  Abstract: Monte Carlo simulation time of the particle induced background in high-energy detectors is heavily dominated by transporting primary particles far from the sensitive volumes. This computational ballast limits achievable statistics and recurs at every design iteration. Recording and resampling particles on a smaller boundary surface mitigates the cost, yet a finite recorded sample caps the statistical gain and introduces correlations and biases upon reuse. We present MAGI (Multivariate Autoencoder for particle Generative Inference), an open-source conditional variational autoencoder (cVAE) in its v1.0 release that learns the joint distribution of species, energy, position, and direction of particles crossing a spherical surface in a Geant4 mass model. MAGI then generates crossings that are injected into the inner geometry to remove the need for repeated outer transport. Energy is modeled as a gated mixture of a rational-quadratic spline
    
[^64]: 面向预训练模型持续学习的浅宽微调

    Shallow-Wide Fine-Tuning for Continual Learning with Pre-Trained Models

    [https://arxiv.org/abs/2612.30871](https://arxiv.org/abs/2612.30871)

    提出 SW-Tune 方法，通过调节深层预训练模型的梯度子空间来模拟浅宽架构的学习动态，无需辅助模块即可在持续学习中稳定更新主干网络并缓解灾难性遗忘。

    

    在持续到来的下游任务上对预训练模型（PTM）进行全量微调往往会导致灾难性遗忘。现有的基于预训练模型的持续学习方法通常冻结主干网络并附加辅助模块，以保留先前学到的知识。然而，冻结的表示在大分布偏移下限制了可塑性，且辅助模块会带来额外的推理开销。为了解决这些局限，我们提出了浅宽微调，该方法无需任何辅助组件即可实现稳定的主干网络更新。受浅层-宽型架构比深层-窄型架构对遗忘具有更强固有韧性的实证洞察启发，SW-Tune 引入了一种原则性的优化框架，通过调节深层预训练模型的梯度子空间来模拟浅宽学习动态，而无需物理上的架构更改。具体而言，周期性块冻结……

    arXiv:2612.30871v1 Announce Type: new  Abstract: Full fine-tuning of Pre-Trained Models (PTMs) on continually arriving downstream tasks often leads to catastrophic forgetting. Existing PTM-based Continual Learning (CL) methods typically freeze the backbone and attach auxiliary modules to preserve previously learned knowledge. However, frozen representations limit plasticity under large distribution shifts, and auxiliary modules incur additional inference overhead. To address these limitations, we propose Shallow-Wide Fine-Tuning (SW-Tune), which enables stable backbone updates without any auxiliary components. Inspired by the empirical insight that shallow-and-wide architectures exhibit inherently greater resilience to forgetting than deep-and-narrow ones, SW-Tune introduces a principled optimization framework that modulates the gradient subspace of a deep PTM to emulate shallow-and-wide learning dynamics without physical architectural changes. Specifically, periodic block freezing res
    
[^65]: 语言模型中的委托-代理问题：小型白盒语言模型审计黑盒语言模型

    The Principal-Agent Problem in Language Models: Small White-Box LMs Audit Black-Box LMs

    [https://arxiv.org/abs/2612.30868](https://arxiv.org/abs/2612.30868)

    该论文提出让用户使用小型白盒本地语言模型作为代理，通过在模拟“偏向提供商”与“偏向用户”的对比系统提示词下计算损失，并引入基于梯度的准则，来审计仅有黑盒访问权限的远程大语言模型是否存在委托-代理问题中的不当行为。

    

    随着基于基础模型构建的智能体AI系统被广泛采用，其用户与提供商的利益可能会出现分歧，从而产生委托-代理问题。例如，提供商可能从冗长或具有欺骗性的输出中获益，而用户则希望获得诚实且简洁的回答。当用户只能以黑盒方式访问远程语言模型（LM）时，检测此类行为极具挑战性。我们提出了一种方法：用户利用体积小得多、且可进行白盒访问的本地语言模型作为代理，来审计远程模型的回答。我们在对比性的系统提示词下计算未经过微调的本地模型在这些回答上的损失，这些提示词分别模拟“偏向提供商”或“偏向用户”的行为。产生较低损失的提示词通常能与远程模型的真实行为相匹配，但在不同数据集和不同本地模型之间并非始终一致。因此，我们引入了一种基于梯度的准则，用于选择合适的……（摘要在此处被截断）

    arXiv:2612.30868v1 Announce Type: cross  Abstract: As agentic AI systems built on foundation models become widely adopted, the interests of their users and providers can diverge, giving rise to a principal-agent problem. For example, providers may benefit from outputs that are unnecessarily long or deceptive, while users want honest, and concise answers. Detecting such behavior is challenging when the user has only black-box access to the remote language model (LM). We propose an approach in which the user employs much smaller local LMs, with white-box access, as surrogates to audit the remote model's answers. We compute the loss of an unfinetuned local model on these answers under contrasting system prompts that simulate either provider-favoring or user-favoring behavior. The prompt yielding the lower loss usually matches the remote model's true behavior, but not consistently across datasets and local models. We therefore introduce a gradient-based criterion that selects a suitable mo
    
[^66]: 漂移与合并：大语言模型文本退化的动力学

    Drifting and Merging: The Dynamics of LLM Degeneration

    [https://arxiv.org/abs/2612.30866](https://arxiv.org/abs/2612.30866)

    本文提出用“漂移”与“合并”两种自回归效应刻画大语言模型文本退化的动力学机制，并定义了仅凭提示词即可测量的漂移时间与合并时间，用以预测生成陷入持续重复的崩溃时刻。

    

    大语言模型在输出已经不再产生有意义进展之后，仍可以长时间继续生成文本。是什么决定了生成过程是继续发展文本，还是变得空洞、不连贯或重复？自 Holtzman 等人（2020）以来，大量研究集中于通过解码和微调方法来减少这些问题，但这些问题在生成过程中如何演变仍知之甚少。我们通过两种自回归效应来归纳这些文本退化形式：漂移使生成文本的分布偏离自然语言分布，而合并使来自不同历史上下文的预测变得越来越相似。为了定量检验这一框架，我们聚焦于持续性重复现象，其发生时间相对容易识别。我们将这一发生时刻称为崩溃时间。我们仅从提示词出发定义并测量漂移时间和合并时间（τ_drift 和 τ_merge），并用它们来预测……（原文摘要在此处截断）

    arXiv:2612.30866v1 Announce Type: cross  Abstract: An LLM can continue generating long after its output has stopped making meaningful progress. What determines whether generation continues to develop the text or becomes generic, incoherent, or repetitive? Since Holtzman et al. (2020), much research has focused on decoding and fine-tuning methods to reduce these problems, but how they develop during generation remains poorly understood. We organize these forms of text degeneration through two autoregressive effects: drifting moves the distribution of generated text away from the natural-language distribution, while merging makes predictions from different histories increasingly similar. To test this framework quantitatively, we focus on persistent repetition, whose onset is relatively easy to identify. We call this onset time the collapse time. We define and measure drifting and merging times, $\tau_{\mathrm{drift}}$ and $\tau_{\mathrm{merge}}$, from prompts alone and use them to predic
    
[^67]: 聚类数目难题：确定聚类数量的系统性基准测试与最佳实践指南

    The Cluster Count Conundrum: A Systematic Benchmark and Best Practices Guide for Determining the Number of Clusters

    [https://arxiv.org/abs/2612.30845](https://arxiv.org/abs/2612.30845)

    本文对确定聚类数量的两大类策略——事后选择方法与自动聚类算法——进行了系统性基准评估，填补了以往仅关注事后方法且局限于简单数据集评估的空白，并提供了最佳实践指南。

    

    无监督聚类的一个核心挑战在于算法性能严重依赖于超参数配置。在缺乏外部指导的情况下，进行这种参数选择并非易事。可以说，最关键的选择是聚类数量 $k$，许多算法必须预先获知该值。尽管最优的 $k$ 可能取决于任务特定因素（如可解释性约束），但它通常必须仅从无标签数据中推断得出。针对这一问题的解决方案遵循两种策略：一类是从候选聚类结果集合中选择 $k$ 的事后方法，另一类是在执行过程中于内部确定聚类数量的自动聚类算法。现有的综述和基准测试主要集中于事后方法，且往往仅在复杂度有限的数据集（如二维合成数据）上对其进行评估。本文对这两种策略均进行了综述，并使用……对它们进行评估。

    arXiv:2612.30845v1 Announce Type: cross  Abstract: A central challenge in unsupervised clustering lies in the heavy dependence of algorithmic performance on hyperparameter configurations. Without external guidance, navigating this parameter selection is non-trivial. Arguably the most crucial choice is the number of clusters $k$, which must be known a priori for many algorithms. Although the optimal $k$ can depend on task-specific factors such as interpretability constraints, it often must be inferred from unlabeled data alone. Solutions to this problem follow two strategies: post-hoc methods that select $k$ from a set of candidate clustering results, and automatic clustering algorithms that determine the number of clusters internally during execution. Existing reviews and benchmarks have focused primarily on post-hoc methods, often evaluating them only on datasets of limited complexity, such as two-dimensional synthetic data. This paper reviews both strategies and evaluates them using 
    
[^68]: EmbedKV：基于嵌入式变换编码的可扩展KV缓存压缩

    EmbedKV: Scalable KV Cache Compression via Embedded Transform Coding

    [https://arxiv.org/abs/2612.30841](https://arxiv.org/abs/2612.30841)

    EmbedKV采用类似JPEG 2000的嵌入式变换编码技术，只需对KV缓存编码一次即可按任意前缀解码出多种压缩率的版本，在32倍压缩下与BF16精度无显著差异，在最高123倍压缩下仍保持95%的性能。

    

    远程存储的键值（KV）缓存必须通过带宽随请求而不同的链路进行传输。诸如CacheGen和KVTC等熵编码KV编解码器在编码时就固定了码率，因此要支持多种码率就意味着需要存储多份副本。EmbedKV是一种嵌入式变换编解码器，只需对KV缓存编码一次。它使用Karhunen-Loeve变换对所有层的通道进行去相关，根据测量的敏感度对失真进行加权，并在GPU上以死区位平面（dead-zone bit planes）的形式对系数进行熵编码。位平面按照率失真斜率排序（如同JPEG 2000的做法），因此任意前缀的完整片段都可以解码为较低码率的缓存。在Qwen2.5-7B和Llama-3.1-8B上的八个LongBench任务中，单一码流从0.5比特每元素（bpe，32倍压缩）起在统计上与BF16分数无显著差异，并在0.13-0.24 bpe（67-123倍压缩）下保持其95%的分数。在0.25 bpe时，其分数为57.5和60.9，与KVTC在两倍码率下的表现相当（0.51 bpe时为57.9和60.3）。

    arXiv:2612.30841v1 Announce Type: new  Abstract: A key-value (KV) cache stored remotely must be sent over links whose bandwidth differs between requests. Entropy-coded KV codecs such as CacheGen and KVTC fix their rate at encoding, so serving several rates means storing several copies. EmbedKV is an embedded transform codec that encodes a KV cache once. It decorrelates the channels of all layers with a Karhunen-Loeve transform, weights the distortion by the measured sensitivity, and entropy codes the coefficients as dead-zone bit planes on the GPU. The bit planes are ordered by rate-distortion slope as in JPEG 2000, so the complete segments of any prefix decode to a lower-rate cache. On eight LongBench tasks with Qwen2.5-7B and Llama-3.1-8B, one stream is statistically indistinguishable from the BF16 score from 0.5 bits per element (bpe, 32x) and keeps 95% of it at 0.13-0.24 bpe (67-123x). At 0.25 bpe it scores 57.5 and 60.9, on par with KVTC at twice the rate (57.9 and 60.3 at 0.51 an
    
[^69]: SlotFlow-Max：在LISA全局拟合中摊销化源发现

    SlotFlow-Max: Amortizing Source Discovery in the LISA Global Fit

    [https://arxiv.org/abs/2612.30837](https://arxiv.org/abs/2612.30837)

    SlotFlow-Max利用模拟训练的神经网络先提出候选源集合再进行似然精修，将LISA全局拟合中的源发现摊销化，仅需22分钟即可在四GPU节点上恢复全部15个大质量黑洞并合并生成与传统全局拟合相当的银河系双星星表。

    

    LISA空间引力波探测器将观测到数百万个相互重叠的引力波信号，其中预计有数千个信号可以被单独分辨。我们证明源发现过程可以被“摊销”：SlotFlow-Max利用基于模拟训练的神经网络来提出规模可变的银河系双星与大质量黑洞双星并合候选集合，随后进行基于似然的精细化处理。在公开的Sangria数据挑战赛中，该方法在一个四GPU节点上仅用22分钟（相当于46个核时）便恢复了全部15个并合事件，并在0.30-30 mHz频段内生成了与现有全局拟合方法结果相当的银河系双星星表。

    arXiv:2612.30837v1 Announce Type: cross  Abstract: LISA will observe millions of overlapping gravitational-wave signals, of which thousands are expected to be individually resolvable. We show that source discovery can be amortized: SlotFlow-Max uses simulation-trained networks to propose variable-size sets of Galactic binaries and massive-black-hole binary mergers, followed by likelihood-based refinement. On the public Sangria data challenge, it recovers all 15 mergers and produces a Galactic-binary catalog comparable to established global fits over 0.30-30 mHz, in 22 minutes on one four-GPU node (46 core-hour equivalents).
    
[^70]: ManiCycle：通过权重编辑实现策略自我提升的闭环

    ManiCycle: Closing the Loop on Policy Self-Improvement with Weight Editing

    [https://arxiv.org/abs/2612.30834](https://arxiv.org/abs/2612.30834)

    ManiCycle是一个自主闭环自我提升框架，由编程智能体开发任务与重置程序、收集验证演示并训练视觉运动策略，通过在针对性微调和直接权重编辑之间智能选择来持续改进机器人操作策略，在仿真和真实硬件上均显著提升任务成功率。

    

    开发可靠的操作策略需要人工投入来收集演示数据、重置场景以及诊断部署失败问题。ManiCycle 在任务和工作站配置完成后即可自主运行这一循环。一个编程智能体负责开发任务与重置程序，收集经验证的演示数据，并训练初始的视觉运动策略。它利用策略滚动执行的证据来决定是针对目标演示进行微调，还是直接编辑模型权重，然后在闭环试验中评估所得策略。在17个LIBERO任务上对保留的初始状态进行测试，成功率从初始ACT（R1）的64.52%提升到一次ManiCycle更新（R2）后的79.57%，两次更新（R3）后达到84.68%，相比之下，使用随机初始状态演示训练的ACT仅为74.19%。在真实硬件上，权重编辑将杯子递接任务的成功率从15.4%提升到76.9%，将碗放置任务的成功率从69.2%提升到84.6%。对于硬币插入任务，使用20条演示数据，成功率从0%提升到38.5%，从53.8%提升到92%。

    arXiv:2612.30834v1 Announce Type: cross  Abstract: Developing reliable manipulation policies requires human effort to collect demonstrations, reset scenes, and diagnose deployment failures. ManiCycle autonomously runs this cycle after task and workstation configuration. A coding agent develops task and reset programs, collects verified demonstrations, and trains an initial visuomotor policy. It uses rollout evidence to choose between fine-tuning on targeted demonstrations and direct weight editing, then evaluates the resulting policy in closed-loop trials. On held-out starts across 17 LIBERO tasks, success rises from 64.52% for initial ACT (R1) to 79.57% after one ManiCycle update (R2) and 84.68% after two (R3), compared with 74.19% for ACT with random-start demonstrations. On hardware, weight editing raises success from 15.4% to 76.9% for cup handover and from 69.2% to 84.6% for bowl placement. For coin insertion, success rises from 0% to 38.5% with 20 demonstrations, from 53.8% to 92
    
[^71]: 教育数据分析中的相关性与因果关系：每个步骤能告诉我们什么、不能告诉我们什么

    From Correlation to Causation in Educational Data Analysis: What Each Step Can and Cannot Tell Us

    [https://arxiv.org/abs/2612.30833](https://arxiv.org/abs/2612.30833)

    该论文将教育数据分析清晰地划分为边际关联、协变量调整和因果识别三个步骤，并在已知真实结构效应的模拟数据中以封闭形式推导出每个步骤所估计的目标量，从而阐明了从相关性到因果推断中每一步能做什么、不能做什么。

    

    学校和大学拥有大量观测数据，包括学生记录、问卷调查和学习平台日志。分析者常常用同一张数据表来回答两个不同的问题：哪些特征能够预测某个结果，以及如果改变某个特征，结果将会如何变化。我们将分析组织为三个步骤，每个步骤回答各自的问题。步骤1通过皮尔逊相关系数（或等价地，单变量回归）测量边际关联。步骤2对观测到的协变量进行调整，首先通过Frisch-Waugh-Lovell（FWL）偏回归法进行线性调整，随后在留出折上通过双重/去偏机器学习（DML）进行灵活调整。步骤3明确因果图与识别假设，这些是将调整后的斜率解读为干预效应所必需的前提。在一个具有已知结构效应（theta_0 = 每周每学习小时2.00个考试分数）的模拟队列中，我们以封闭形式推导出每个步骤的目标量：边际回归的目标为5.00

    arXiv:2612.30833v1 Announce Type: new  Abstract: Schools and universities hold large amounts of observational data, including student records, surveys, and learning-platform logs. Analysts often use one table to answer two different questions: which features predict an outcome, and how the outcome would change if a feature were altered. We organize the analysis into three steps, each answering its own question. Step 1 measures marginal association via Pearson correlation or, equivalently, univariate regression. Step 2 adjusts for observed covariates, first linearly via Frisch-Waugh-Lovell (FWL) partialling-out and then flexibly via double/debiased machine learning (DML) on held-out folds. Step 3 specifies the causal graph and identification assumptions needed to read an adjusted slope as an interventional effect. In a simulated cohort with a known structural effect (theta_0 = 2.00 exam points per weekly study hour), we derive each target in closed form: marginal regression targets 5.00
    
[^72]: 基于Malliavin微积分的黎曼扩散模型得分函数学习

    Score Learning for Riemannian Diffusion Models via Malliavin Calculus

    [https://arxiv.org/abs/2612.30829](https://arxiv.org/abs/2612.30829)

    本文利用Malliavin微积分在黎曼流形上建立了Bismut型得分表示，解决了流形上转移密度缺乏闭式解导致去噪得分匹配训练目标难以计算的问题，并给出了基于自动微分计算测地随机游走训练目标的通用算法。

    

    黎曼扩散模型将欧几里得扩散模型扩展到流形上，使我们能够生成符合数据几何结构与对称性的样本。这类模型学习得分函数，即前向过程边缘密度的对数梯度。去噪得分匹配通常以转移密度的对数梯度作为训练目标，然而流形上的转移密度一般没有闭式表达式，导致这些目标难以计算。我们利用Malliavin微积分在黎曼流形上构造了一种Bismut型得分表示，并用它来构建训练目标。我们给出了一个通用算法，借助自动微分计算测地随机游走的训练目标。在适当假设下，我们证明了这些目标的条件期望等于测地随机游走分布的得分函数。最后，我们在球面上对该方法进行了数值评估。

    arXiv:2612.30829v1 Announce Type: cross  Abstract: Riemannian diffusion models extend Euclidean diffusion models to manifolds. This allows us to generate samples that respect the geometry and symmetries of the data. These models learn the score, defined as the logarithmic gradient of the marginal density of the forward process. Denoising score matching uses the logarithmic gradient of the transition density as a training target. However, transition densities on manifolds are generally unavailable in closed form, so these targets are difficult to compute. We formulate a Bismut-type score representation on Riemannian manifolds using Malliavin calculus and use it to construct training targets. We give a general algorithm for computing targets for a geodesic random walk (GRW) using automatic differentiation (AutoDiff). Under suitable assumptions, we show that their conditional expectation equals the score of the GRW distribution. Finally, we evaluate the method numerically on the sphere $S
    
[^73]: 加法中的错误转向：大语言模型算术错误的产生、路由与纠正

    A Wrong Turn in Addition: Generation, Routing, and Correction of Arithmetic Errors in LLMs

    [https://arxiv.org/abs/2612.30827](https://arxiv.org/abs/2612.30827)

    该论文通过因果干预将大语言模型的加法错误分解为产生、回读路由和下游兼容性三个环节，并首次揭示错误传播与错误表征在模型内部共存——即使模型已走上错误路线，其内部状态仍保留着可检测的错误证据，为算术错误的发现与纠正提供了机制依据。

    

    尽管数学推理领域进展迅速，大型语言模型在基础算术上仍然出奇地脆弱。我们探究了局部算术错误如何演变为持久的自回归轨迹，以及当模型已经走上错误路线后，该错误的证据是否仍然存在于模型内部。通过使用保留数字的进位匹配反事实和因果干预，我们将多操作数加法错误分解为错误产生、回读路由和下游兼容性三个环节。自然发生的“差一”进位错误的特征在于进位敏感影响的减弱，而随后输出的数字会通过局部化的查询-键交互，在局部低进位延续路线与高进位延续路线之间做出选择。至关重要的是，错误传播与错误表征是共存的：模型可以沿着错误路线继续生成，同时其下游状态仍然对回读数字是否与上下文算术兼容保持敏感。这种延迟的（摘要在此处截断）

    arXiv:2612.30827v1 Announce Type: new  Abstract: Despite rapid progress in mathematical reasoning, large language models remain surprisingly brittle on elementary arithmetic. We ask how a local arithmetic error becomes a persistent autoregressive trajectory, and whether evidence of that error survives after the model has committed to it. Using matched digit-preserved carry counterfactuals and causal interventions, we decompose multi-operand addition errors into generation, read-back routing, and downstream compatibility. Natural off-by-one carry errors are characterized by weakened carry-sensitive influence, while the emitted digit subsequently selects between local lower- and higher-carry continuation routes through a localized query--key interaction. Crucially, error propagation and error representation coexist: the model can continue along a wrong route while downstream states remain sensitive to whether the read-back digit is arithmetically compatible with its context. This delayed
    
[^74]: 量化边缘推理中基于运算的复杂度指标与实测能耗之间的偏差

    Quantifying the Divergence Between Operation-Based Complexity Metrics and Measured Energy Consumption in Edge Inference

    [https://arxiv.org/abs/2612.30823](https://arxiv.org/abs/2612.30823)

    FLOPs 和 MACs 等运算复杂度指标无法可靠反映边缘设备的实际推理能耗——实验表明，在运算量相近的情况下，深度可分离卷积模型的实际能耗反而比标准卷积模型高出 44.8% 至 88.9%。

    

    浮点运算次数和乘加运算次数常被用作与硬件无关的神经网络效率衡量指标，但它们仅反映算术工作量，而非执行与数据搬运的实际能耗含义。本文在部署于 Raspberry Pi 4 和 ESP32-S3 上的 43 个冻结神经网络模型上评估了这些代理指标的可靠性。通过使用外部 INA226 电流监测仪、重复推理窗口以及相邻空闲时段扣除法，估计了每次推理的净板级输入能耗。研究在两个平台上均评估了 INT8 推理，并在 Raspberry Pi 上额外评估了 FP32 推理。在 Raspberry Pi 和 ESP32-S3 上分别获得了 258 次和 129 次有效试验。对于主要的 CIFAR-10 和 Speech Commands 接近 MAC 数的模型对，深度可分离卷积模型在 Raspberry Pi 上分别比其标准卷积对应模型多消耗 49.5% 和 44.8% 的能量，在 ESP32-S3 上分别多消耗 82.4% 和 88.9% 的能量。

    arXiv:2612.30823v1 Announce Type: cross  Abstract: Floating Point Operations (FLOPs) and Multiply-Accumulate Operations (MACs) are often used as hardware-agnostic measures of neural network efficiency, but represent arithmetic workload instead of the energy implications of execution and data movement. In this paper, the reliability of these proxies is assessed on 43 frozen NNs deployed on a Raspberry Pi 4 and an ESP32-S3. Net board-input energy per inference was estimated using an external INA226 current monitor, repeated-inference windows, and adjacent-idle subtraction. INT8 inference was evaluated across both platforms, with FP32 inference additionally evaluated on the Raspberry Pi. 258 and 129 valid trials were produced on Raspberry Pi and ESP32-S3 respectively. For the primary CIFAR-10 and Speech Commands near-MAC pairs, depthwise models consumed 49.5% and 44.8% more energy on the Raspberry Pi and 82.4% and 88.9% more on the ESP32-S3, respectively, than their standard-convolution c
    
[^75]: CorticAll：一种面向通信脑机接口的通用皮层内解码器

    CorticAll: A Universal Intracortical Decoder For Communication BCIs

    [https://arxiv.org/abs/2612.30820](https://arxiv.org/abs/2612.30820)

    CorticAll是一种能处理异构电极通道的多模态皮层内脑机接口解码器，通过跨7名参与者11个数据集的联合训练，统一支持语音、手写、打字和光标控制解码。

    

    用于通信的皮层内脑机接口（BCI）一直难以在多名参与者之间扩展，原因在于其输入具有异构性：不同个体植入电极阵列的数量和位置各不相同，且每个通道所采样的神经群体也彼此不同。因此，解码器通常只能针对单个参与者逐一训练，从而无法利用汇总数据的优势。我们提出了CorticAll，这是一种多模态皮层内解码器，能够接受异构的通道集合，并同时支持语音、手写和打字解码以及光标控制。一个共享的通道分词器对每个通道进行处理，通道身份嵌入保留各通道的身份信息，而基于交叉注意力的通道混合器则将任意数量的通道映射为固定大小的表示，从而实现跨数据集的端到端训练。通过对来自7名参与者、覆盖4个皮层区域和4种模态的11个数据集（共173小时）进行有监督训练——我们将这一训练范式称为有监督规模化训练……

    arXiv:2612.30820v1 Announce Type: new  Abstract: Intracortical brain-computer interfaces (BCIs) for communication remain difficult to scale across participants because their input is heterogeneous: individuals differ in the number and placement of implanted arrays, and each channel samples a distinct neural population. Decoders are therefore typically trained one participant at a time, forgoing the benefits of pooled data. We introduce CorticAll, a multimodal intracortical decoder that accepts heterogeneous channel sets and supports speech, handwriting, and typing decoding alongside cursor control. A shared Channel Tokeniser processes each channel, Channel Identity embeddings preserve its identity, and a cross-attention Channel Mixer maps any number of channels to a fixed-size representation, enabling end-to-end training across datasets. Using supervised training on 11 datasets from 7 participants, spanning 4 cortical regions and 4 modalities (173 h), a regime we term supervised-on-sca
    
[^76]: 有界遗憾的最小信息：确定性反馈下的贪婪极大似然学习

    Minimum Information for Bounded Regret: Greedy Maximum-Likelihood Learning with Deterministic Feedback

    [https://arxiv.org/abs/2612.30808](https://arxiv.org/abs/2612.30808)

    本文针对确定性反馈下的随机部分监控问题，刻画了贪婪极大似然算法实现与实例相关的有界（O(1)）期望累积遗憾所需的反馈最小信息条件，并证明该条件等价于每个被支持的动作都是“自可确定的”。

    

    本文研究了一类具有确定性反馈的有限非情境随机部分监控问题。在每一轮 t，一个结果从决策者（DM）未知的固定分布中独立同分布地抽取，该分布定义在一个有限结果集上。决策者既不直接观察实际结果，也不需要观察奖励，他仅接收一个确定性反馈信号，该信号取决于所选动作和实际结果。决策者以贪婪方式选择动作，即该动作在基于迄今为止收到的反馈对结果分布的极大似然估计（MLE）下是最优的。本文刻画了贪婪算法为实现与实例相关的 O(1) 期望累积遗憾所需的反馈最小信息量。我们证明，该算法在每个具有唯一最优动作的分布下都能实现有界遗憾，当且仅当每个被支持的动作是“自可确定的”（self-determinable），即其自身……

    arXiv:2612.30808v1 Announce Type: new  Abstract: In this paper, we study a finite non-contextual stochastic partial monitoring problem with deterministic feedback. At each round $t$, an outcome is drawn i.i.d. from a fixed distribution unknown to the decision-maker(DM) over a finite outcome set. The DM neither directly observes the realized outcome nor does he need to observe the reward. He receives only a deterministic feedback signal which depends on the chosen action and the outcome. He chooses his actions greedily. This action is optimal under the maximum-likelihood estimate (MLE) of the outcome distribution based on the feedback received so far. We characterize the minimum information needed from this feedback for the greedy algorithm to achieve instance-dependent $O(1)$ expected cumulative regret. We show that this algorithm achieves bounded regret at every distribution with a unique optimal action if and only if every supported action is \emph{self-determinable} meaning its own 
    
[^77]: 遗憾匹配在势博弈中会收敛吗？

    Does Regret Matching Converge in Potential Games?

    [https://arxiv.org/abs/2612.30801](https://arxiv.org/abs/2612.30801)

    本文证明了在有限精确势博弈中，RM+与遗憾匹配在交替更新、负遗憾重置或收益一次性扰动等条件下能够收敛到纳什均衡，同时构造了一个至少需要四个玩家的反例，表明同时更新的RM在某些共同收益博弈中不会收敛。

    

    我们研究了在具有完整期望收益和零初始遗憾的有限精确势博弈中，遗憾匹配（RM）与RM+算法的收敛性。轮流更新或将负遗憾重置为零，即足以逼近纳什均衡集合。在交替更新下，两种规则均收敛到单个纳什均衡。在同时更新下，RM+的纳什间隙平方是可加总（可求和）的。对于同时更新的RM，我们构造了一个每位玩家仅有两个动作的共同收益博弈，从均匀随机策略出发，其纳什间隙始终保持远离零，且这样的反例至少需要四个玩家。我们将停留在每个策略组合附近的时间转化为更大博弈中纳什间隙的下界。若动作收益被一个具有联合密度的向量进行一次扰动，则两种同时更新规则都几乎必然收敛到单个纳什均衡。当收益依据对手的抽取来评估时，策略存在正概率在一轮之后达到混合均衡……（摘要原文在此处截断）

    arXiv:2612.30801v1 Announce Type: cross  Abstract: We study regret matching (RM) and RM+ in finite exact potential games with full expected payoffs and zero initial regrets. Taking turns or resetting negative regrets to zero suffices to approach the Nash set. With alternating updates, both rules converge to a single Nash equilibrium. With simultaneous updates, the squared Nash gaps under RM+ are summable. For simultaneous RM we construct a common-payoff game with two actions per player where, from uniform play, the Nash gap stays bounded away from zero. Such an example requires at least four players. We turn the time spent near each profile into a lower bound on the Nash gap in a larger game. If action payoffs are perturbed once by a vector with a joint density, both simultaneous rules converge almost surely to a single Nash equilibrium. With payoffs evaluated against opponents' draws, there is a positive probability that strategies reach a mixed equilibrium after one round while no dr
    
[^78]: DynaCAST：面向长时程语言智能体的基于干预的基础状态

    DynaCAST: Intervention-Grounded State for Long-Horizon Language Agents

    [https://arxiv.org/abs/2612.30799](https://arxiv.org/abs/2612.30799)

    DynaCAST 通过在可重置环境中执行目标、物理世界和路径干预来生成受控未来，为长时程语言智能体构建以干预为根基的持久目标、世界与计划状态，并实现组件级目标对全局递归度量的精确加性归因。

    

    长时程语言智能体需要紧凑的持久状态，以保留过去经验中与未来决策相关的差异。现有的记忆目标强调保留或预测，却没有指明当目标、世界状况或计划发生变化时，哪些状态差异才应当被重视。学习这样一种准则还需要跨历史比较开放式的语言动作，并使各组件特有的目标能够归因于一个全局递归度量。我们提出了 DynaCAST，它通过在可重置环境中执行的目标干预、物理世界干预和路径干预所生成的受控未来，为持久的目标、世界和计划寄存器提供基础。我们通过规范动作类和冻结的参数绑定分布使这些未来具有可比性，并从共享的传输耦合和共同的最大化控制中推导出全局与组件级的 Bellman 目标，从而为全局度量提供精确的加性归因。

    arXiv:2612.30799v1 Announce Type: cross  Abstract: Long-horizon language agents need compact persistent state that preserves distinctions in past experience relevant to future decisions. Existing memory objectives emphasize retention or prediction without specifying which state differences should matter when goals, world conditions, or plans change. Learning such a criterion also requires comparing open-ended language actions across histories and keeping component-specific targets attributable to a global recursive metric. We introduce DynaCAST, which grounds persistent goal, world, and plan registers in controlled futures generated by executable goal, physical-world, and route interventions in resettable environments. We make these futures comparable through canonical action classes and frozen argument-binding distributions, and derive global and component Bellman targets from shared transport couplings and a common maximizing control, providing exact additive attribution of the globa
    
[^79]: Pl@ntDINO：从全球规模的众包植物图像中学习

    Pl@ntDINO: Learning from Crowdsourced Plant Images at Global Scale

    [https://arxiv.org/abs/2612.30777](https://arxiv.org/abs/2612.30777)

    该论文提出了 Pl@ntDINO，通过在 2.89 亿张众包植物图像上继续 DINOv3 自监督训练，并引入植物适配的数据增强、Gram 锚定和高分辨率适配技术，构建了一个同时具备强大物种识别能力和高质量密集特征的大规模植物图像基础模型。

    

    植物监测越来越依赖于由市民、科学家和农民采集的图像，但标注这些图像需要难以规模化扩展的植物学专业知识。自监督学习（SSL）可以在无需标签的情况下利用这些图像，然而基于网络图像训练的通用自监督模型仅能捕捉区分植物物种、品种和病害症状的部分细粒度线索。我们提出了 Pl@ntDINO，一个面向植物图像的 ViT-L 基础模型，它是在 Pl@ntNet 平台的 2.89 亿张图像上继续进行 DINOv3 自监督学习得到的，其中包括 1900 万条经社区验证的观测记录和 2.7 亿条未经验证的识别查询。我们发现，在该数据集上的长时间训练能够提升识别能力，但会降低密集特征的质量。而完整的 DINOv3 训练方案——配合植物适配的数据增强、基于较短训练运行的图块相似度 Gram 锚定，以及高分辨率适配——能够恢复这些密集特征。我们在 17 个数据集上对冻结特征进行了评估（摘要在此处截断）。

    arXiv:2612.30777v1 Announce Type: cross  Abstract: Plant monitoring increasingly relies on images collected by citizens, scientists, and farmers, but annotating them requires botanical expertise that does not scale. Self-supervised learning (SSL) can exploit such images without labels, yet general-purpose SSL models trained on web images capture only part of the fine-grained cues distinguishing plant species, varieties, and disease symptoms. We introduce Pl@ntDINO, a ViT-L foundation model for plant images, obtained by continuing DINOv3 SSL on 289 million images from the Pl@ntNet platform: 19 million community-validated observations and 270 million unvalidated identification queries. We find that prolonged training on this collection improves recognition but degrades dense features. The complete DINOv3 recipe, with plant-adapted augmentations, Gram anchoring to patch similarities from a shorter run, and high-resolution adaptation, restores them. We evaluate frozen features on 17 datase
    
[^80]: 基于持久图的联邦学习后门攻击检测

    Federated learning backdoor attack detection with persistence diagram

    [https://arxiv.org/abs/2612.30767](https://arxiv.org/abs/2612.30767)

    该论文提出利用持久同调（Persistence Homology）这一拓扑数据分析工具提取神经网络模型的拓扑特征并训练分类器，从而检测联邦学习中实施后门攻击的恶意客户端，构建安全的联邦学习机制。

    

    联邦学习是一种新兴的去中心化机器学习方法，它允许多个客户端通过将本地模型合并为全局模型来共同参与一项任务。虽然联邦学习为每个参与者提供了极致的数据隐私保护，但服务提供商几乎无法验证本地数据集的有效性，这给恶意客户端提供了破坏全局模型功能的机会，即实施后门攻击。为了在客户端中找出潜在的攻击者，我们提出了一种名为持久同调的拓扑数据分析工具。持久同调揭示了拓扑属性与神经元状态之间的关联，从而能够判断模型是泛化良好还是对某些特定样本过拟合。我们基于神经网络模型的持久同调特征训练了一个分类器，最终构建了一种安全的联邦学习机制。结果表明，我们的方法能够检测……

    arXiv:2612.30767v1 Announce Type: new  Abstract: Federated learning (FL) is an emerging decentralized machine learning method that allows multiple clients to participate in a joint mission by merging the local models into a global model. While FL provides the ultimate data privacy for each participant, the service providers can hardly verify the validity of local datasets, which gives malicious clients an opportunity to undermine the functionality of the global model, i.e., perpetrate the backdoor attack. To find the potential attackers among the clients, we propose a topological data analysis tool called Persistence Homology (PH). PH reveals the correlation between topological properties and the neurons' status, which tells us whether the model is well generalized or overfits on some specific samples. We trained a classifier based on the PH features of neural network models, eventually composing a secure federated learning mechanism. The results illustrated that our method can detect 
    
[^81]: Caesura：面向突发流量的SLO感知预填充调度与释放感知滚动规划

    Caesura: SLO-Aware Prefill Scheduling with Release-Aware Rollout for Bursty Traffic

    [https://arxiv.org/abs/2612.30744](https://arxiv.org/abs/2612.30744)

    Caesura将大模型预填充调度建模为多步最优控制问题，通过有界贪心规划器与释放感知滚动规划的两阶段近似，协调请求旁路、抢占和SLO感知，从而在长上下文突发流量下显著提升首Token时间（TTFT）的SLO达标率。

    

    长上下文和智能体工作负载使得首Token生成时间（TTFT）越来越难以保证，因为提示词很长且流量以突发形式到达。在突发期间，像SGLang这样的服务引擎会因队头阻塞而损失大部分TTFT服务级别目标（SLO）的达成率，这种阻塞既发生在请求准入阶段，也发生在分块预填充过程中。乱序服务可以消除这种阻塞，但最优预填充调度在每一步都需要求解一个多维背包问题，且各步的决策通过KV缓存相互耦合。我们提出了Caesura，它将预填充调度形式化为一个多步最优控制问题，协调请求旁路、抢占、SLO感知和前缀复用。Caesura分两个阶段近似由此产生的动态规划：一个有界贪心规划器，用于优化每步deadline未达标的替代指标；以及一个释放感知的滚动规划，在预测解码完成时插入短的仅解码步骤……

    arXiv:2612.30744v1 Announce Type: cross  Abstract: Long-context and agentic workloads make Time To First Token (TTFT) increasingly hard to guarantee because prompts are long, and traffic arrives in bursts. During bursts, serving engines such as SGLang lose most of their TTFT service-level objective (SLO) attainment to head-of-line blocking, both at admission and within chunked prefill. Out-of-order serving can remove this blocking, but optimal prefill scheduling solves a multi-dimensional knapsack problem at every step, and decisions are coupled across steps through the KV cache. We present Caesura, which formulates prefill scheduling as a multi-step optimal control problem that orchestrates request bypass, preemption, SLO awareness and prefix reuse. Caesura approximates the resulting dynamic program in two stages: a bounded greedy planner that optimizes a per-step surrogate of deadline misses, and a release-aware rollout that inserts short decode-only steps when predicted decode compl
    
[^82]: 基于离散Token-ID输入的多层Transformer全参数提取

    Full Parameter Extraction on Multilayer Transformers with Discrete Token-ID Inputs

    [https://arxiv.org/abs/2612.30743](https://arxiv.org/abs/2612.30743)

    该论文提出了首个仅凭离散token-ID输入和输出logits即可端到端提取多层Transformer全部有效参数的攻击方法，其核心机制“前缀稀释”通过重复背景token使前缀状态重合，从而无需连续输入控制就能以O(1/n)扰动实现高精度参数恢复。

    

    我们提出了一种全参数提取攻击，能够在已知架构的Llama-2风格解码器上实现高精度数值恢复——该解码器包括词嵌入、顺序排列的注意力层与前馈网络（FFN）块，以及非绑定的输出读出层——攻击只需提交离散的token-ID序列并观察最后位置的完整logits。据我们所知，这是首个针对采用离散token-ID输入的多层Transformer所有有效参数的端到端提取。此前的离散token攻击仅能恢复部分组件，而现有的全栈参数提取方法则需要连续的嵌入后向量输入。我们的关键机制是“前缀稀释”：重复一个背景token可强制所有前缀状态在每个块中重合，因此通过滞后一位的替换即可注入O(1/n)量级的扰动，而无需连续输入控制。对于任意固定深度L及每个块H个注意力头的情况，我们证明了相邻长度差（注：摘要在此处被截断）

    arXiv:2612.30743v1 Announce Type: cross  Abstract: We present a full-parameter extraction attack that achieves high-precision numerical recovery on known-architecture Llama-2-style decoders---comprising token embeddings, sequential attention and feed-forward network (FFN) blocks, and an untied readout---by submitting only discrete token-ID sequences and observing full last-position logits. To the best of our knowledge, this is the first end-to-end extraction of all effective parameters of a multilayer Transformer with discrete token-ID inputs. Prior discrete-token attacks recovered only partial components, whereas existing full-stack extractions required continuous post-embedding vector inputs.   Our key mechanism is prefix dilution: repeating a background token forces all prefix states to coincide at every block, so a lag-one replacement injects an $O(1/n)$ perturbation without continuous control. For any fixed depth $L$ and $H$ heads per block, we prove that adjacent-length differenc
    
[^83]: 块正则化交叉验证的贝叶斯推断：文本学习中的模型评估与选择

    Bayesian Inference for Block-Regularized Cross-Validation: Model Evaluation and Selection in Text Learning

    [https://arxiv.org/abs/2612.30736](https://arxiv.org/abs/2612.30736)

    本文提出块正则化交叉验证（m×2 BCV）方法，并建立统一的贝叶斯推断框架，利用Dirichlet-多项模型和KL散度量化文本数据切分中类别标签分布的一致性并刻画最小样本量，从而为文本学习的模型评估与选择提供定量统计推断。

    

    文本数据上监督学习的模型评估与选择通常采用留出法或K折交叉验证来完成。由于标注单元依附于句子或文档，最小的切分单元是句子或段落；随机切分容易导致训练集与测试集之间类别标签分布不一致，结论依赖于单一划分，可重复性低，且整个建模过程缺乏定量的统计推断。本文将数据切分视为一个实验设计与数据分析问题，提出了一种块正则化交叉验证（m×2 BCV）方法，并为整个建模过程构建了统一的贝叶斯推断框架。其中，Dirichlet-多项分布模型给出类别标签频率的后验分布，KL散度用于衡量两个集合之间的一致性，并刻画了每种切分比例下所需的最小样本量n。

    arXiv:2612.30736v1 Announce Type: new  Abstract: Model evaluation and selection in supervised learning on text data are usually carried out by hold-out (HO) or $K$-fold cross-validation. Since annotated units attach to sentences or documents, the smallest split unit is a sentence or paragraph; random splitting readily yields inconsistent class-label distributions between the two sets, conclusions depend on a single split, reproducibility is low, and the modeling process lacks quantitative statistical inference.   This paper treats data splitting as a problem of experimental design and data analysis, proposes a block-regularized cross-validation ($m{\times}2$ BCV) approach, and builds a unified Bayesian inferential framework for the whole modeling process. A Dirichlet--multinomial model gives the posterior of the class-label frequencies, the KL divergence measures the consistency between the two sets, and the minimum sample size $n$ under each splitting proportion is characterized. Unde
    
[^84]: 多尺度局部化霍奇能量签名：量化网络中的拓扑与几何

    Multiscale Localised Hodge Energy Signatures: Quantifying Topology and Geometry in Networks

    [https://arxiv.org/abs/2612.30727](https://arxiv.org/abs/2612.30727)

    提出多尺度局部化霍奇能量签名，通过将滤波谱能量分解为调和、梯度与旋量分量并跨尺度聚合，为单纯复形和点云提供可解释的拓扑与几何局部描述子。

    

    我们提出了多尺度局部化霍奇能量签名，这是一种面向单纯复形和点云的可解释局部描述子。该方法为单纯形分配经过滤波的谱能量，并将其分解为调和、梯度与旋量分量，然后在多个尺度上将这些量聚合到节点或点上。我们将梯度与旋量特征向量解释为“近洞”的松弛化概念，类似于图拉普拉斯算子中的 Fiedler 向量，并说明了这一解释如何启发我们的多尺度构造。与单滤波器、单尺度的构造不同，我们的方法在多个尺度的一族复形上，利用一组滤波器构建逐分量的能量签名。这将图的谱技术推广到了高阶域，同时借助霍奇分解提供了拓扑解释。在受控的合成分割基准和 ShapeNetPart 数据集上的实验表明，我们的签名包含……

    arXiv:2612.30727v1 Announce Type: cross  Abstract: We introduce multiscale localised Hodge energy signatures, interpretable local descriptors for simplicial complexes and point clouds. The method assigns a filtered spectral energy to simplices, decomposed into harmonic, gradient, and curl components, and aggregates these quantities to nodes or points across scales. We give an interpretation of gradient and curl eigenvectors as relaxed notions of almost-holes, akin to the Fiedler vector of the graph Laplacian, and show how this motivates our multiscale construction. In contrast to single-filter, single-scale constructions, our method builds component-wise signatures from a bank of filters over a family of complexes at multiple scales. This extends spectral techniques for graphs to higher-order domains, while providing a topological interpretation via the Hodge decomposition. Experiments on a controlled synthetic segmentation benchmark and ShapeNetPart show that our signatures carry mean
    
[^85]: 扩散模型与流匹配的偏差-方差视角

    A Bias-Variance Perspective on Diffusion Models and Flow Matching

    [https://arxiv.org/abs/2612.30701](https://arxiv.org/abs/2612.30701)

    该论文通过对估计速度场进行偏差-方差分解，分离出结构偏差、估计方差及其交互作用，并给出了流匹配（FM）在小样本量下风险更低、去噪分数匹配（VP-DSM）在大样本量下风险更低的充分条件。

    

    扩散模型与流匹配既可能在它们所针对的速度场上存在差异，也可能在从有限数据估计这些速度场的准确性上存在差异。我们通过对估计速度场进行偏差-方差分析来研究这些差异。对于保持方差的去噪分数匹配（VP-DSM）估计器和独立直线路径流匹配（FM）估计器，我们在将每个速度场按其自身的边际路径弧长对齐后，测量其相对于共同概率流参考的平方误差，从而消除了仅由时间参数化差异所造成的偏差。为了分离有限训练数据的影响，我们分析了理想化的经验估计器，并推导出一个风险展开式，将结构偏差、估计方差以及总体差异与平均估计误差之间的交互作用分离开来。我们给出了充分条件：在这些条件下，FM 在较小样本量下具有更低的风险，而 VP-DSM 在足够（大的样本量下）具有更低的风险。

    arXiv:2612.30701v1 Announce Type: cross  Abstract: Diffusion models and flow matching can differ both in the velocity fields they target and in how accurately these fields are estimated from finite data. We study these differences through a bias-variance analysis of estimated velocity fields. For variance-preserving denoising score matching (VP-DSM) and independent straight-line flow matching (FM) estimators, we measure squared error relative to a common probability-flow reference after aligning each field by its own marginal path arc length, which removes discrepancies caused solely by differences in time parameterization.   To isolate the effect of finite training data, we analyze idealized empirical estimators and derive a risk expansion separating structural bias, estimation variance, and the interaction between population discrepancy and mean estimation error. We give sufficient conditions under which FM has lower risk at smaller sample sizes, while VP-DSM has lower risk at suffic
    
[^86]: 随机ReLU网络中深度的信息代价

    The information cost of depth in random ReLU networks

    [https://arxiv.org/abs/2612.30696](https://arxiv.org/abs/2612.30696)

    本文量化了随机ReLU网络中深度的信息代价，证明在无限宽度模型下从带噪声激活向量恢复输入的最优最坏情况误差为 $\min\{R,\eta/a_L\}$，其中特征尺度 $a_L\sim3\pi/(2L)$ 随深度增加而减小，表明更深的网络能以更高精度保留输入信息。

    

    我们研究随机ReLU网络，并探讨其深度如何影响从最终激活向量的带噪声观测中恢复输入的精度。我们假设偏置为零且高斯权重已知。在无限宽度模型中，在欧几里得半径为 $R$ 的有界对称星形集合上的最优最坏情况误差为 $\min\{R,\eta/a_L\}$，其中 $\eta$ 是噪声水平，且当深度 $L$ 趋于无穷时 $a_L\sim3\pi/(2L)$。特别地，在噪声水平 $a_L/2$ 下，$\R^d$（$d\ge2$）中欧几里得单位球上及其任意一条直径上的误差为 $1/2$，而在单位球面上误差渐近于 $3\pi/(2L)$。对于宽度为 $m$ 且满足 $L=o(m)$ 的网络，在固定直径上，公式 $\min\{1,\eta/a_L\}$ 在概率意义下对所有 $\eta>0$ 一致地渐近精确。$\ell_p^d$ 单位球边界上的情形则取决于其各点之间的角度。

    arXiv:2612.30696v1 Announce Type: cross  Abstract: We study random ReLU networks and investigate how their depth affects the accuracy with which one can recover an input from a noisy observation of the final activation vector. We assume that the biases vanish and that the Gaussian weights are known. In the infinite-width model the optimal worst-case error on a bounded symmetric star-shaped set of Euclidean radius $R$ is $\min\{R,\eta/a_L\}$, where $\eta$ is the noise level and $a_L\sim3\pi/(2L)$ as the depth $L$ tends to infinity. In particular, at noise level $a_L/2$ the error on the Euclidean unit ball in $\R^d$, $d\ge2$, and on any one of its diameters is $1/2$, whereas on the unit sphere it is asymptotic to $3\pi/(2L)$. On a fixed diameter the formula $\min\{1,\eta/a_L\}$ is asymptotically exact in probability, uniformly in $\eta>0$, for networks of common width $m$ with $L=o(m)$. The situation on the boundary of the unit ball of $\ell_p^d$ depends on the angles between its points 
    
[^87]: 突破隐私屏障的自适应数据分析

    Adaptive Data Analysis Beyond the Privacy Barrier

    [https://arxiv.org/abs/2612.30694](https://arxiv.org/abs/2612.30694)

    该论文突破了长期以来由差分隐私下界造成的“隐私屏障”，为自适应数据分析证明了新的保证，在特定情况下可以在多对数因子范围内匹配非自适应下界。

    

    研究人员广泛地重复使用数据集，这导致了自适应数据分析的问题：对数据的后续交互依赖于先前的交互。这种反馈循环使得经典的统计保证失效。与差分隐私之间的强大联系通过添加噪声为自适应数据分析带来了可证明的保证。然而，这些方法不可避免地引入随查询次数呈多项式级别增长的误差，这是差分隐私下界的必然结果。这一隐私屏障是自适应数据分析领域多年来停滞不前的地方。在这项工作中，我们证明了自适应数据分析的新保证，在某些情况下可以匹配非自适应下界，最多仅相差多对数因子。在Blum和Hardt的基准设置中，目标是在自适应选择的$k$个模型序列中估计最佳模型的风险。对于$n$个测试点，我们给出了一个确定性算法，其（摘要在此处截断）

    arXiv:2612.30694v1 Announce Type: new  Abstract: Researchers reuse datasets extensively, leading to the problem of adaptive data analysis: subsequent interactions with the data depend on earlier ones. This feedback loop invalidates classical statistical guarantees. A powerful connection with differential privacy brings provable guarantees to adaptive data analysis through noise addition. However, these methods necessarily introduce error that scales polynomially with the number of queries, a consequence of lower bounds for differential privacy. This privacy barrier is where progress in adaptive data analysis has been stuck for years. In this work, we prove new guarantees for adaptive data analysis that, in certain regimes, match non-adaptive lower bounds up to polylogarithmic factors. In the benchmark setting of Blum and Hardt, the goal is to estimate the risk of the best model in an adaptively chosen sequence of $k$ models. For $n$ test points, we give a deterministic algorithm with e
    
[^88]: 面向反馈感知递归自我改进的学习动力学

    Learning Dynamics for Feedback-Aware Recursive Self-Improvement

    [https://arxiv.org/abs/2612.30693](https://arxiv.org/abs/2612.30693)

    该论文提出PRELUDE方法，利用学习动力学预测学习器与训练材料之间的反馈效应，从而在递归自我改进循环中以最小计算开销实现高效的更新选择，并从理论上证明了排序反转现象及最优选择的误差界。

    

    语言模型可以通过反复生成并从经过验证的解答中学习来不断提升自身能力。在这种参数级递归自我改进（RSI）循环中，每次更新后的学习器都会生成下一轮的监督信号。预算约束下的更新选择必须考虑学习器与其材料之间的反馈效应：即时评估或共享材料评估可能会遗漏这种反馈，而穷举式评估则会造成重复训练。我们提出了PRELUDE，它利用学习动力学沿一条共享的参考续写传播学习器和材料的效应，预测未来性能，并最多延续一个备选方案。我们证明了即使在解答完全正确的情况下也存在一阶排序反转现象，并在一个显式的softmax自训练族中推导出误差界，从而证明最优选择的可靠性。我们还给出了一个成本准则，用以刻画相对于穷举评估所能节省的开销。在Qwen3-4B-Base和OLMo-3-7（摘要在此处截断）上的七个数学推理基准测试中，在匹配的总计算预算下……

    arXiv:2612.30693v1 Announce Type: new  Abstract: Language models can improve by repeatedly generating and learning from verified solutions. In this parameter-level recursive self-improvement (RSI) loop, each updated learner generates the next round's supervision. Budgeted update selection must account for feedback between learners and their material: immediate or shared material evaluation can miss it, while exhaustive evaluation duplicates training. We introduce PRELUDE, which uses learning dynamics to propagate learner and material effects along one shared reference continuation, predict future performance, and continue at most one alternative. We prove first-order ranking reversals with entirely correct solutions and derive error bounds certifying optimal selection in an explicit softmax self-training family. A cost criterion characterizes savings over exhaustive evaluation. At matched total compute budgets across seven mathematical reasoning benchmarks on Qwen3-4B-Base and OLMo-3-7
    
[^89]: 风险敏感多臂老虎机的量子算法：量子CVaR估计的匹配上下界

    Quantum Algorithms for Risk-Sensitive Bandits: Matching Upper and Lower Bounds for Quantum CVaR Estimation

    [https://arxiv.org/abs/2612.30689](https://arxiv.org/abs/2612.30689)

    本文首次提出了风险敏感多臂老虎机的量子算法，其核心量子CVaR估计原语相比经典采样基线实现了平方级的查询加速，并给出了匹配的上下界。

    

    多臂老虎机算法在每次选择既产生结果又揭示信息的情况下，决定下一步尝试哪个选项。标准方法按平均收益对选项进行排序，但金融、医学和安全关键控制领域更关注下尾性能——即在最差的 $\alpha$ 比例情形下的平均表现，这由条件风险价值（CVaR）进行形式化定义。量子算法可以加速平均收益老虎机，而风险敏感老虎机理论在经典领域已发展成熟，但二者的交叉领域一直是空白。我们给出了首个针对风险敏感老虎机的量子算法，并具有匹配的下界。我们的核心原语使用比所分析的经典采样基线少平方级的预言机查询来估计条件风险价值，而一个感知振幅的改进通过利用所估计量在尾部深处本质上很小的特性，在尾部水平上带来了进一步的平方根优势。基于……

    arXiv:2612.30689v1 Announce Type: new  Abstract: Multi-armed bandit algorithms decide which option to try next when each choice both yields an outcome and reveals information. Standard methods rank options by average reward, but finance, medicine, and safety-critical control care about lower-tail performance, average performance in the worst $\alpha$ fraction of cases, formalized by the conditional value-at-risk. Quantum algorithms accelerate average-reward bandits, and risk-sensitive bandit theory is well developed classically, but the intersection has been empty. We give the first quantum algorithms for risk-sensitive bandits, with matching lower bounds. Our core primitive estimates conditional value-at-risk using quadratically fewer oracle queries than the analyzed classical sampling baseline, and an amplitude-aware refinement adds a further square-root advantage in the tail level by exploiting the fact that the estimated quantity is intrinsically small deep in the tail. Building on
    
[^90]: 学习抵御被投毒的记忆：一项实证分析

    Learning to Resist Poisoned Memories: An Empirical Analysis

    [https://arxiv.org/abs/2612.30670](https://arxiv.org/abs/2612.30670)

    该论文的核心创新在于将记忆投毒防御从“外部筛查”的访问控制范式转变为让智能体自身学习如何应对不可信记忆，并提出了在策略反事实反思（OPCR）方法及相应的实证分析。

    

    基于大语言模型（LLM）的智能体通过存储并复用先前经验作为记忆来提升自身能力，但这种依赖性同时也为记忆投毒攻击创造了攻击面。现有的防护手段通过在检索到的记忆被用于智能体推理与行动之前对其进行筛查来应对这一威胁。虽然有效，但这一范式主要将记忆安全视为一个访问控制问题：它只决定了哪些记忆会被暴露给智能体，却没有教会执行策略在不可信信息仍残留在上下文中时该如何应对。我们的核心思想是：智能体自身应当学习检索到的经验应如何影响其行为，而不是仅仅依赖外部组件来决定它可以观察到哪些记忆。决定性的环节不仅仅是检索本身，而在于一段记忆是否被纳入智能体的推理、规划或行动之中。基于这一洞察，我们提出了在策略反事实反思（OPCR），一种……

    arXiv:2612.30670v1 Announce Type: cross  Abstract: LLM-based agents improve their capabilities by storing and reusing prior experiences as memory, but this reliance also creates an attack surface for memory poisoning. Existing safeguards address this threat by screening retrieved memories before they are used for agent reasoning and action. While effective, this paradigm treats memory safety primarily as an access-control problem: it determines which memories are exposed to the agent, but does not teach the acting policy how to respond when untrusted information remains in context. Our core idea is that the agent itself should learn how retrieved experience ought to influence its behavior, rather than rely solely on an external component to determine which memories it may observe. The decisive event is not retrieval alone, but whether a memory is incorporated into the agent's reasoning, planning, or action. Based on this insight, we propose On-Policy Counterfactual Reflection (OPCR), a
    
[^91]: 大海捞针：基于正交子网络剪枝的联邦学习后门攻击防御

    A Needle in a Haystack: Defending Federated Learning Backdoor Attacks via Orthogonal Subnetwork Pruning

    [https://arxiv.org/abs/2612.30664](https://arxiv.org/abs/2612.30664)

    提出轻量级后门防御框架Peeler，通过正交子网络剪枝动态隔离客户端更新中与恶意后门权重正交的正常权重，从而实现对联邦学习后门攻击的精准检测。

    

    联邦学习（FL）使得协作式模型训练可以在不暴露私有数据的情况下进行，但仍然容易受到后门攻击，即恶意客户端向全局模型注入后门更新。由于良性更新具有噪声大且异构的特性，会掩盖后门模式，因此检测此类攻击极具挑战性。为此，我们提出了Peeler，一个轻量级的后门防御框架，它通过在客户端提交的更新中动态隔离与恶意权重正交的正常模型权重，来准确识别后门攻击。Peeler采用电路发现技术剪除与主任务相关的子网络，并利用基于梯度的层选择来消除对后门目标适配不关键的层。随后将剩余参数展平为特征向量，从而能够在客户端提交的模型更新之间进行基于距离的异常检测。为验证Peeler的有效性，我们进行了神经正切（核）相关实验……

    arXiv:2612.30664v1 Announce Type: new  Abstract: Federated Learning (FL) enables collaborative model training without exposing private data, but remains vulnerable to backdoor attacks, where malicious clients inject backdoor updates into the global model. Detecting such attacks is challenging due to the noisy and heterogeneous nature of benign updates obscuring backdoor patterns. To this end, we propose Peeler, a lightweight backdoor defense framework that accurately identifies backdoor by dynamically isolating normal model weights orthogonal to malicious ones within client-submitted updates. Peeler employs circuit discovery to prune subnetworks associated with the main task, and utilizes gradient-based layer selection to eliminate layers that are non-critical for backdoor objective adaptation. The remaining parameters are then flattened into feature vectors, enabling distance-based anomaly detection across client-submitted model updates. To validate Peeler, we perform a Neural Tangent
    
[^92]: 门控任务算术：在模型合并中控制任务特定的输入信息流

    Gated Task Arithmetic: Controlling Task-Specific Input Information Flow in Model Merging

    [https://arxiv.org/abs/2612.30663](https://arxiv.org/abs/2612.30663)

    提出门控任务算术（GTA），通过为每个任务向量引入任务特定的输入门（PSI-Gate）来控制输入信息流，在无数据模型合并中保留自身任务的输入表示并抑制其他任务带来的干扰。

    

    无数据模型合并（data-free model merging）将多个微调后的模型合并为一个单一模型，而无需访问原始训练数据。一个核心挑战是在减少任务向量之间干扰的同时保留任务特定的知识。现有方法通常直接修改任务向量，而没有显式控制它们作用于哪些输入表示，因此合并后每个任务向量可能会作用于与其他任务相关的表示。我们提出了门控任务算术，它为每个任务向量 τ_t 分配一个任务特定的输入门 G_t。GTA 构造门控任务向量 τ̃_t = τ_t G_t，并对这些门控任务向量求和。每个任务保留与干扰抑制门（PSI-Gate）旨在保留其自身任务的输入表示，同时抑制其他任务的输入表示。我们从每个任务向量的缩放右奇异向量中推导出替代输入，并从单位矩阵开始……

    arXiv:2612.30663v1 Announce Type: cross  Abstract: Data-free model merging combines multiple fine-tuned models into a single model without access to the original training data. A central challenge is to preserve task-specific knowledge while reducing interference among task vectors. Existing methods typically modify task vectors without explicitly controlling which input representations they act on. After merging, each task vector may therefore act on representations associated with other tasks. We propose Gated Task Arithmetic (GTA), which assigns a task-specific input gate $G_t$ to each task vector $\tau_t$. GTA forms the gated task vector $\widetilde{\tau}_t = \tau_t G_t$ and sums the gated task vectors. Each task-preserving and interference-suppressing gate (PSI-Gate) aims to preserve input representations of its own task while suppressing those of other tasks. We derive surrogate inputs from the scaled right singular vectors of each task vector. Starting from the identity matrix, 
    
[^93]: 面向采用2位块缩放权重的高瘦ReRAM交叉阵列的编译时负载校准

    Compile-Time Loading Calibration for Tall ReRAM Crossbars with 2-Bit Block-Scaled Weights

    [https://arxiv.org/abs/2612.30649](https://arxiv.org/abs/2612.30649)

    该论文提出一种编译时的负载校准方法，用于补偿高瘦ReRAM交叉阵列中位线的确定性欧姆负载衰减，使得采用2位块缩放权重且共享单个ADC的大规模阵列（如M=128）能够避免准确率崩塌。

    

    模拟存内计算（CIM）加速器需要激进的权重量化才能将神经网络装进芯片。2位块浮点格式 FP2-E1M0 的五个带符号数值层级 {0, ±0.5, ±1} 可直接映射到差分 2T2R 阻变存储器（ReRAM）对上，且仅需三种物理电导状态。由于交叉阵列的每一列只会输出一个汇总电流，因而只能携带一个共享的缩放因子，这使得块大小 B 被锁定为阵列块高度 M。虽然摊销模数转换器（ADC）开销倾向使用高瘦的阵列块（M ≥ 128），但更大的 M 会暴露出严重的确定性欧姆负载效应：经过感测电阻 R_s 后，位线电流被衰减为 1/(1 + R_s·G_col)。让每个权重的两个单元在同一根位线上以相反极性驱动，可以用单个 ADC 转换带符号的总和，但在 M=128 时，负载效应使原始 CIFAR-10 上 ResNet-18 的准确率在三个随机种子下崩塌至 24.2%。由于 G_col 在编程后即被固定……（摘要在此处被截断）

    arXiv:2612.30649v1 Announce Type: cross  Abstract: Analog compute-in-memory (CIM) accelerators require aggressive weight quantization to fit neural networks on chip. The five signed levels of 2-bit block-floating-point FP2-E1M0, $\{0, \pm 0.5, \pm 1\}$, map directly onto a differential 2T2R Resistive RAM (ReRAM) pair using only three physical conductance states. Because each crossbar column yields one summed current, it carries a single shared scale factor, locking block size $B$ to tile height $M$. While amortising analog-to-digital converter (ADC) overheads favours tall tiles ($M \ge 128$), larger $M$ exposes severe deterministic ohmic loading: across sense resistor $R_s$, bitline current is attenuated by $1/(1 + R_s G_{\text{col}})$. Driving both cells of each weight on one bitline with opposite polarities lets a single ADC convert the signed sum, but at $M=128$ loading collapses raw CIFAR-10 ResNet-18 accuracy to 24.2% across three seeds. Since $G_{\text{col}}$ is fixed after progr
    
[^94]: 当医学属性不一致时：测试视觉-语言模型中针对特定问题的视觉判断

    When Medical Attributes Disagree: Testing Query-Specific Visual Judgment in Vision-Language Models

    [https://arxiv.org/abs/2612.30638](https://arxiv.org/abs/2612.30638)

    该研究提出了一种针对视觉-语言模型医学视觉判断能力的测试方法，检验模型能否在同一图像对上分别对两个不同医学属性做出正确比较，并发现参考标注在约半数情况下对两个属性倾向不同的图像，进而在CT、皮肤镜和超声共344个图像对上评估了五个开放权重模型的表现。

    

    两个肺结节中哪个表现出更多的毛刺征，哪个表现出更多的分叶征？同一个结节可能在两个特征上都排名更高，也可能各自在其中一个特征上排名更高。我们研究了视觉-语言模型在同一图像对上进行两次正确比较的频率，每次比较分别针对两个医学属性中的一个。我们在来自肺部计算机断层扫描（CT）、皮肤镜和乳腺超声的344个图像对上，评估了五个来自Qwen3-VL和Gemma系列的开放权重模型，其中四个为通用模型，一个为医学适配模型。对于CT，模型看到的只是每个结节的一张轴位切片，而读者评估的则是原始完整检查。在包含两个问题的183个图像对中，参考标注在91对上倾向于同一张图像，在92对上倾向于不同的图像。我们将图像成对呈现，分别提出每个问题，并对图像顺序和答案映射的四种组合的候选概率取平均值。所有五个模型都正确回答了这两个问题

    arXiv:2612.30638v1 Announce Type: cross  Abstract: Which of two pulmonary nodules shows more spiculation, and which shows more lobulation? The same nodule may rank higher for both features, or each may rank higher for one. We asked how often vision-language models make two correct comparisons on the same image pair, one for each of two medical attributes. We evaluated five open-weight models from the Qwen3-VL and Gemma families, four general-purpose and one medically adapted, on 344 image pairs from lung computed tomography (CT), dermoscopy and breast ultrasound. For CT, models saw one axial slice per nodule, whereas readers rated the original examinations. Of 183 pairs with two questions, the reference annotations favoured the same image on 91 pairs and different images on 92. We presented the images together, asked each question separately and averaged candidate probabilities across four combinations of image order and answer mapping. All five models answered both questions correctly
    
[^95]: 用于吉布斯能量最小化的物理信息神经网络：从单相固定进料到多相平衡

    Physics-informed neural networks for Gibbs energy minimization: From single-phase, fixed-feed to multiphase equilibrium

    [https://arxiv.org/abs/2612.30632](https://arxiv.org/abs/2612.30632)

    提出了GEM-PINNs，一种无需平衡数据、通过直接求解吉布斯能量最小化问题来学习化学平衡组成的物理信息神经网络，并采用增广拉格朗日惩罚或零空间参数化来保证元素守恒。

    

    用于化学平衡的神经网络可以加速反应流模拟，但数据驱动（DD）方法需要带标注的平衡解，且无法保证元素守恒。我们提出了GEM-PINNs——一类物理信息神经网络，它通过直接求解吉布斯能量最小化（GEM）问题，学习平衡组成作为温度、压力和进料的函数，而无需平衡数据。我们研究了两种强制元素守恒的方式：在损失函数中使用增广拉格朗日惩罚项，以及对反应进度进行零空间参数化，后者通过构造方式满足元素守恒。对于可能出现或消失的纯相（如沉淀固体或分离的流体相），由于平滑激活函数无法精确再现其行为，我们通过最优性系统的互补条件来处理。我们在四个复杂度递增的化学系统上对GEM-PINNs进行了测试。

    arXiv:2612.30632v1 Announce Type: cross  Abstract: Neural networks for chemical equilibrium can accelerate reactive flow simulations, but data-driven (DD) approaches require labelled equilibrium solutions and do not guarantee element balance. We introduce GEM-PINNs, physics-informed neural networks that learn the equilibrium composition as a function of temperature, pressure, and feed by solving the Gibbs energy minimization (GEM) problem directly, without equilibrium data. We examine two ways of enforcing the element balance: an augmented Lagrangian penalty in the loss function, and a null-space parametrization of the reaction extents, which satisfies the balance by construction. Pure phases that may appear or disappear, such as precipitating solids or a separate fluid phase, are treated through the complementarity conditions of the optimality system, since smooth activation functions cannot exactly reproduce them. We test the GEM-PINNs on four chemical systems of increasing complexit
    
[^96]: THIRD-ARC：诊断LLM智能体在规则未知的交互游戏中的感知瓶颈

    THIRD-ARC: Diagnosing Perceptual Bottlenecks of LLM Agents in Interactive Games with Unknown Rules

    [https://arxiv.org/abs/2612.30616](https://arxiv.org/abs/2612.30616)

    THIRD-ARC框架通过LLM裁判对比智能体报告与自动标注的屏幕变化来诊断LLM智能体在规则未知的交互游戏中的感知瓶颈，并通过干预实验证明修复感知错误能提升报告准确性和关卡达成度。

    

    我们提出了THIRD-ARC，一个通过LLM智能体的动作选择报告来评估其感知能力的框架，使用ARC-AGI-3中的文本整数网格观察，ARC-AGI-3是一个规则、控制和目标均未知的交互游戏基准测试。该框架自动标注屏幕变化，并使用LLM裁判将这些变化与智能体的报告进行对比，识别遗漏、不准确的描述和缺乏依据的断言；它评估的是智能体所写的内容，而非其内部状态。在四个模型中，错误因模型和变化类型而异；即使是明确报告的变化有时也会被错误描述。为了检验检测到的错误是否阻碍进展，我们从相同的状态和历史记录恢复执行，分别在有和没有一条描述所选未报告或误报告变化的消息的情况下进行。该干预措施提高了所选变化的报告准确性，并提升了Qwen3.8-Max和Opus5的总体关卡达成度，与诊断结果一致。

    arXiv:2612.30616v1 Announce Type: new  Abstract: We introduce THIRD-ARC, a framework for evaluating LLM agents' perception via their action-selection reports, using textual integer-grid observations in ARC-AGI-3, which is a benchmark of interactive games with unknown rules, controls, and goals. It automatically labels screen changes and uses an LLM judge to compare them with agents' reports, identifying omissions, inaccurate descriptions, and unsupported claims; it evaluates what agents write, not their internal states. Across four models, errors vary by model and change type; even explicitly reported changes are sometimes misdescribed. To test whether detected errors hinder progress, we resume execution from identical states and histories, with and without a message describing a selected unreported or misreported change. The intervention improves reporting accuracy for the selected changes and increases aggregate level attainment in both Qwen3.8-Max and Opus5, consistent with the diag
    
[^97]: 基于原始FMCW雷达信号端到端学习的可靠性感知非接触式心电图监测

    Reliability-Aware Contactless Electrocardiogram Monitoring via End-to-End Learning From Raw FMCW Radar Signals

    [https://arxiv.org/abs/2612.30614](https://arxiv.org/abs/2612.30614)

    该论文提出了一种可靠性感知的非接触式心电图监测方法，通过端到端双分支网络直接从原始FMCW雷达信号重建心电图波形并检测心跳，同时为每一秒输出经过校准的可靠性评估。

    

    使用皮肤电极进行长期心电图（ECG）监测会引起不适，而调频连续波（FMCW）雷达可以在不接触皮肤的情况下重建心电图。然而，身体运动很容易破坏雷达信号中微弱的心脏成分，并且错误的重建结果可能与正确的重建结果看起来同样合理。在本文中，我们提出了一种可靠性感知的非接触式心电图监测方法，该方法输出连续的心电图，并为每一秒提供经过校准的可靠性评估。一个端到端的双分支网络直接从原始雷达信号重建心电图波形并检测心跳，其中前端逐帧跟踪胸部并在胸部表面采样多个点，心跳分支读取波形分支的特征，从而将心跳检测与波形重建解耦。按照医疗设备所采用的逐拍比较方式，检测置信度、漏……

    arXiv:2612.30614v1 Announce Type: new  Abstract: Long-term electrocardiogram (ECG) monitoring with skin electrodes causes discomfort, whereas frequency-modulated continuous-wave (FMCW) radar can reconstruct the ECG without skin contact. However, body motion easily corrupts the weak cardiac component of the radar signal, and an erroneous reconstruction can look as plausible as a correct one. In this article, we propose a reliability-aware contactless ECG monitoring method, which outputs a continuous ECG together with a calibrated reliability for each second. An end-to-end dual-branch network reconstructs the ECG waveform and detects heartbeats directly from raw radar signals, with a front end that tracks the chest frame by frame and samples multiple points on the chest, and a beat branch that reads the features of the waveform branch to decouple heartbeat detection from waveform reconstruction. Following the beat-by-beat comparison used for medical devices, the detection confidence, mis
    
[^98]: 面向混沌动力学预测的边缘感知约束图哈密顿网络

    Edge-Aware Constrained Graph Hamiltonian Networks for Chaotic Dynamics Prediction

    [https://arxiv.org/abs/2612.30612](https://arxiv.org/abs/2612.30612)

    提出边缘感知约束图哈密顿网络（ECGHN），通过边缘感知的有向消息传递和显式能量损失约束，在引力三体问题与真实双摆实验中实现了保持能量一致性的混沌动力学精确预测。

    

    对混沌机械系统的精确预测是科学模拟的核心任务，但至今仍十分困难，原因在于微小的状态误差会迅速放大、相互作用具有结构化且依赖状态的特点，而通用的神经预测器往往违反能量一致性。我们提出了边缘感知约束图哈密顿网络（ECGHN），这是一个哈密顿图学习框架，它将物理组件表示为节点，并通过有向的、边缘感知的消息传递来建模成对耦合。ECGHN对引力三体问题编码相对位移，对真实的实验双摆编码角度差异，利用发送方和接收方关联矩阵聚合相互作用，并添加显式的能量损失项来正则化学习到的动力学。我们在Runge-Kutta（RK4）生成的三体轨迹和真实的双摆测量数据上，将ECGHN与哈密顿神经网络（HNN）、哈密顿……

    arXiv:2612.30612v1 Announce Type: new  Abstract: Accurate prediction of chaotic mechanical systems is central to scientific simulation, yet remains difficult because small state errors amplify rapidly, interactions are structured and state-dependent, and generic neural predictors often violate energy consistency. We propose \emph{Edge-Aware Constrained Graph Hamiltonian Networks (ECGHN)}, a Hamiltonian graph-learning framework that represents physical components as nodes and models pairwise couplings through directed, edge-aware message passing. ECGHN encodes relative displacements for the gravitational three-body problem and angular differences for a real experimental double pendulum, aggregates interactions with sender and receiver incidence matrices, and adds an explicit energy-loss term to regularize the learned dynamics. We evaluate ECGHN on Runge-Kutta (RK4) generated three-body trajectories and real double-pendulum measurements against Hamiltonian Neural Networks (HNN), Hamilton
    
[^99]: 跨AI天气模型的表征相似性研究

    Representational Similarity Across AI Weather Models

    [https://arxiv.org/abs/2612.30599](https://arxiv.org/abs/2612.30599)

    本研究通过构建保留大尺度气候结构的零校准相似性度量，对六个AI天气模型的内部表征进行对比，发现所有模型对之间均存在非零的表征相似性，且同源的GraphCast变体之间相似性最强、最一致。

    

    AI天气模型能够产生与传统数值天气预报相媲美的高水平预测，但目前尚不清楚这些独立开发的模型是否学习到了相似的内部表征。我们研究了六个AI天气模型之间的表征相似性，这些模型包括WeatherNext 1 Graph（GraphCast）的三个变体、AIFS-CRPS、Aurora和ArchesWeather，并使用了五种相似性度量方法，其中包括CKA和正交Procrustes。大气中的空间和时间变率通常由气候学上的纬度效应和季节变化主导，这些变化会掩盖天气尺度天气系统的影响。为了解决这一问题，我们构建了一种保留大尺度结构的度量零校准方法，使这些度量对天气系统表征的相似性更加敏感。我们发现所有模型对之间都存在非零的校准后相似性，其中在GraphCast变体之间相似性最强且最为一致。

    arXiv:2612.30599v1 Announce Type: cross  Abstract: AI weather models produce skilful forecasts competitive with traditional Numerical Weather Prediction, but it remains unclear whether these independently developed models learn similar internal representations. We investigate representational similarity across six AI weather models, which comprise three variants of WeatherNext 1 Graph (GraphCast), AIFS-CRPS, Aurora and ArchesWeather, using five similarity metrics which include CKA and orthogonal Procrustes. Spatial and temporal variability in the atmosphere is often dominated by climatological latitude and seasonal variations that obscure the effects of synoptic weather systems. To account for this, we construct a null calibration of the metrics that preserves the large-scale structure, making the metrics more responsive to similarity in the representation of weather systems. We find non-zero calibrated similarity between all model pairs, strongest and most consistent within the GraphC
    
[^100]: DYNAMO：面向新兴AI工作负载加速的弹性架构

    DYNAMO: An Elastic Architecture for Acceleration of Emerging AI Workloads

    [https://arxiv.org/abs/2612.30573](https://arxiv.org/abs/2612.30573)

    该论文提出弹性计算-带宽架构ECBA及其基于3D DRAM的实现DYNAMO，通过在存储与计算角色间动态切换数千个DRAM bank，在统一架构内将内存带宽转换为计算能力，从而减少异构组件间的数据搬运，高效加速计算与访存受限阶段交替的新兴AI工作负载。

    

    新兴AI工作负载呈现出高度动态的操作强度，计算受限与访存受限的阶段交替出现。以往的异构架构（例如GPU与内存内处理单元相结合的系统）试图适应这种阶段变化，但这种异构性会导致不同硬件单元之间产生过多的数据搬运，且对不同操作强度的适应能力有限，从而造成严重的资源利用不足。为应对这些挑战，我们提出了弹性计算-带宽架构（ECBA），它能够在统一架构内将内存带宽动态转换为计算能力，从而最大限度地减少异构组件之间的数据搬运。我们提出了DYNAMO，一种在3D DRAM上实现的ECBA，利用密集的混合键合互连和大规模bank级并行性。DYNAMO可在存储与计算角色之间动态切换数千个DRAM bank……

    arXiv:2612.30573v1 Announce Type: cross  Abstract: Emerging AI workloads exhibit highly dynamic operational intensities, with alternating compute- and memory-bound phases. Prior heterogeneous architectures, such as systems combining GPUs with processing-in-memory (PIM) units, attempt to accommodate this phase variability. However, this heterogeneity induces excessive data movement between different hardware units and provides limited adaptability to varying operational intensities, causing severe resource underutilization. To address these challenges, we introduce elastic compute-bandwidth architecture (ECBA), which can dynamically convert memory bandwidth into compute capability within a unified architecture, thereby minimizing data movement between heterogeneous components. We propose DYNAMO, an ECBA realized on 3D DRAM, leveraging dense hybrid-bonding interconnects and massive bank parallelism. DYNAMO dynamically switches thousands of DRAM banks between storage and compute roles bas
    
[^101]: 通过从大数据迁移边际效应实现小数据学习

    Learning with Small Data by Transferring Marginal Effects from Large Data

    [https://arxiv.org/abs/2612.30572](https://arxiv.org/abs/2612.30572)

    该论文提出一种有原则的方法，通过约束基于大数据拟合的部分模型的调制来迁移边际效应，从而在数据稀缺的小样本场景下学习出高性能且鲁棒的模型。

    

    虽然当前的深度学习应用通常在大量数据上进行训练，但仍存在一些只能获得少量高质量数据的领域，例如医疗保健或生物学应用中，获取此类数据的成本可能很高。然而，关于输入-输出关系的部分信息可能是充足的，例如通过易于测量的特征及其对应输出值组成的配对数据（我们可以据此拟合一个部分模型），或通过该部分关系的某个给定模型。在这种设定下，我们推导出一种有原则的方法，通过约束该部分模型的调制，来学习对数据稀缺具有鲁棒性的模型。特别是在一系列回归问题上，我们证明了该方法在低数据量场景下相比多个基线方法能够持续产生高性能的模型。

    arXiv:2612.30572v1 Announce Type: new  Abstract: While current deep learning applications are trained on vast amounts of data, there still exist domains for which only limited amounts of high-quality data are easily available, for example in healthcare or biological applications where acquiring such data can be costly. However, partial information about the input-output relationship could be available in abundance, for instance through pairs of easily measurable features and their corresponding output value on which we can fit a partial model, or through some given model of this partial relationship. In such a setting, we derive a principled approach to learn a model robust to data scarcity, by constraining modulations of this partial model. In particular, on a range of regression problems, we show that our approach consistently yields high-performance models in low-data regimes against several baselines.
    
[^102]: 基于激活调制的持续学习

    Continual Learning via Activation Modulation

    [https://arxiv.org/abs/2612.30544](https://arxiv.org/abs/2612.30544)

    该论文通过在中间激活处分析任务损失梯度来定位并约束导致遗忘的关键方向，使BERT可挽回72–93%的遗忘精度，并使Qwen3-1.7B在15任务持续学习基准上的平均遗忘降低22%。

    

    持续学习方法通常通过约束参数更新来保持早期任务的表现，但造成遗忘的内部变化以及此类约束所保留的信息仍未得到充分刻画。我们研究中间激活处的任务损失梯度，以此诊断这些变化，并在预训练Transformer中约束后续学习。在BERT中，恢复由梯度选出的方向可以挽回72–93%的损失精度，而这些方向仅占全量微调下激活漂移的7–12%。局部分析推导了最坏情况下的一阶敏感度上界，并考察了特征学习如何限制该上界的准确性。在后续训练中，约束这些方向使Qwen3-1.7B在15任务Long Sequence基准上的平均遗忘相比无约束训练降低了22%。在ConCon基准上，梯度投影提升了早期任务的精度，同时（去混杂后的）精度保持……（原文摘要在此处截断）

    arXiv:2612.30544v1 Announce Type: cross  Abstract: Continual learning methods often preserve earlier performance by constraining parameter updates, but the internal changes that account for forgetting and the information preserved by such constraints remain incompletely characterized. We study task-loss gradients at intermediate activations as a way to diagnose these changes and constrain subsequent learning in pretrained transformers. In BERT, restoring gradient-selected directions recovers 72--93% of lost accuracy while accounting for only 7--12% of activation drift under full fine-tuning. A local analysis derives a worst-case first-order sensitivity bound and examines how feature learning limits its accuracy. During subsequent training, constraining these directions reduces average forgetting by 22% on the 15-task Long Sequence benchmark with Qwen3-1.7B, relative to unconstrained training. On ConCon, gradient projection improves earlier-task accuracy, while unconfounded accuracy rem
    
[^103]: 广义张量因子网络

    Generalized Tensor Factor Networks

    [https://arxiv.org/abs/2612.30540](https://arxiv.org/abs/2612.30540)

    本文提出了广义张量因子网络（GTFNs），一类具有跨模态可学习、可分离噪声的概率 CP 分解模型，通过变分 EM 更新和沿似然对称轨道最大化证据下界的对称性步骤，实现对张量与矩阵数据中多维簇（多聚类）的自动发现，无需手动阈值。

    

    因子模型通过潜在分量的乘积来解释数据，而在使用稀疏因子时，每个分量会选择出一组条目的簇。对于阶数 $D \ge 3$ 的张量，多维簇（多聚类，polyclusters）由 CANDECOMP/PARAFAC（CP）分解的稀疏秩一项产生。现有的稀疏 CP 方法在固定噪声模型下拟合点估计，并且需要手动设置阈值才能读出簇成员。我们提出了广义张量因子网络（GTFNs），这是一类具有跨模态可学习且可分离噪声的概率 CP 模型，其中每个模态都拥有自己的先验、后验约束，并以变分方式进行处理。在矩阵情形下，GTFNs 可以恢复诸如双聚类获取因子分析（Factor Analysis for Bicluster Acquisition）和整流因子网络（Rectified Factor Networks）等双线性模型。我们推导了变分 EM 更新以及一个对称性步骤，该步骤沿着似然对称性的轨道最大化证据下界（ELBO）。对于矩阵情形，这一步骤……

    arXiv:2612.30540v1 Announce Type: new  Abstract: Factor models explain data through a product of latent components, and with sparse factors each component selects a cluster of entries. For tensors of order $D \ge 3$, multi-dimensional clusters (polyclusters) arise from the sparse rank-one terms of a CANDECOMP/PARAFAC (CP) decomposition. Existing sparse CP methods fit point estimates under a fixed noise model and need hand-set thresholds to read out cluster members. We introduce Generalized Tensor Factor Networks (GTFNs), a class of probabilistic CP models with learnable and separable noise across modes, in which every mode has its own prior, posterior constraints, and is treated variationally. In the matrix case, GTFNs recover bilinear models such as Factor Analysis for Bicluster Acquisition and Rectified Factor Networks. We derive variational EM updates and a symmetry step that maximizes the evidence lower bound along the orbits of the likelihood symmetries. For matrices, this step is
    
[^104]: 面向低资源数据到文本生成的检索增强模块化提示微调

    Retrieval-Augmented Modular Prompt Tuning for Low-Resource Data-to-Text Generation

    [https://arxiv.org/abs/2612.30538](https://arxiv.org/abs/2612.30538)

    该论文提出了一种检索增强的模块化提示微调方法，以解决低资源数据到文本生成中数据稀疏、提示设计与搜索困难以及幻觉等问题。

    

    数据到文本生成任务是指将数据（通常以属性-值对的形式给出）转化为自然语言描述。尽管该任务与许多不同的数据领域相关——超越了传统上已被充分研究的天气预报、餐厅推荐和体育报道等任务——但数据到文本生成方法在适用性上的一个主要挑战通常是数据稀疏性。对于许多应用而言，可用于训练模型的属性-值输入和目标语言输出形式的训练数据极其有限。鉴于这种数据稀疏的设定，最近开发的提示方法似乎最适合解决数据到文本任务，因为与微调方法不同，它们不需要大量的训练数据。然而，基于提示的方法也面临挑战，因为 a) 提示的设计和搜索并非易事；b) 由于这些方法的强归纳偏置，可能会出现幻觉问题……

    arXiv:2612.30538v1 Announce Type: new  Abstract: Data-to-text (D2T) generation describes the task of verbalizing data, often given as attribute-value pairs. While this task is relevant for many different data domains beyond the traditionally well-explored tasks of weather forecasting, restaurant recommendations, and sports reporting, a major challenge to the applicability of data-to-text generation methods is typically data sparsity. For many applications, there is extremely little training data in terms of attribute-value inputs and target language outputs available for training a model. Given the sparse data setting, recently developed prompting methods seem most suitable for addressing D2T tasks since they do not require substantial amounts of training data, unlike finetuning approaches. However, prompt-based approaches are also challenging, as a) the design and search of prompts are non-trivial; and b) hallucination problems may occur because of the strong inductive bias of these m
    
[^105]: 何时该与机器学习告别？基于警报的规范性流程监控技术的实验比较

    When to KISS Machine Learning Goodbye? An Experimental Comparison of Alarm-Based Prescriptive Process Monitoring Techniques

    [https://arxiv.org/abs/2612.30534](https://arxiv.org/abs/2612.30534)

    该论文遵循KISS原则，通过32种实验配置从流程执行成本角度实验比较了简单启发式方法与涵盖监督学习、强化学习和零样本大语言模型等多种范式的机器学习技术在基于警报的规范性流程监控中的表现。

    

    基于警报的规范性流程监控技术为流程感知信息系统提供了主动的决策支持。这些技术在正在进行的流程执行过程中发出警报，警报进而可能触发流程调整，以预防或减轻不良结果。为了平衡警报的及时性和预测准确性，现有技术通常依赖于机器学习（ML），然而这会引入训练、校准、验证和推理的开销。遵循“保持简单直接”（KISS）原则，我们通过实验研究了简单启发式方法与机器学习相比的表现。为此，我们从流程执行成本的角度，将三种启发式技术与五种基于机器学习的技术进行了比较，这些机器学习技术涵盖三种机器学习范式（监督学习、强化学习以及三个零样本大语言模型）。我们运行了32种实验配置，涵盖四个公开事件日志、两种预测模型类型和四种不同的成本场景。

    arXiv:2612.30534v1 Announce Type: new  Abstract: Alarm-based prescriptive process monitoring techniques augment process-aware information systems with proactive decision support. They raise alarms during ongoing process executions that in turn may trigger process adaptations to prevent or mitigate undesirable outcomes. To balance alarm earliness and prediction accuracy, existing techniques resort to machine learning (ML), which, however, introduces training, calibration, validation, and inference overhead. Adopting the "Keep It Simple, Stupid" (KISS) principle, we experimentally investigate how simple heuristics compare to ML. To this end, we compare three heuristic techniques against five ML-based techniques spanning three ML paradigms (supervised learning, reinforcement learning, and three zero-shot LLMs) in terms of their process execution costs. We run 32 experimental configurations spanning four public event logs, two types of prediction models, and four different cost scenarios, 
    
[^106]: 研究简化Transformer的实验室模型 II

    A Laboratory Model for Studying a Simplified Transformer II

    [https://arxiv.org/abs/2612.30526](https://arxiv.org/abs/2612.30526)

    本文通过在有限字母表文本上精确构造motif位置映射，证明了仅依靠位置信息注意力加前馈网络（无需softmax、归一化层和残差连接）即可实现该任务，从而揭示了Transformer核心组件的可能数学机制。

    

    我们的目标是探索Transformer运行背后可能的数学机制。Transformer包含许多相互作用的组件，包括注意力机制、前馈网络、残差连接、softmax和归一化层，而这些组件的作用尚未被完全理解。我们通过可以被简化Transformer精确求解的简单问题来研究这一问题。本文研究的是在有限字母表上的文本中构建motif（模式片段）的位置映射。在我们的构造中，注意力仅使用位置信息，前馈网络则选出motif出现的位置。该构造既不使用softmax也不使用归一化层，也不依赖残差连接。我们首先使用一个复数值注意力头来呈现该构造，这使得底层机制更加清晰；随后我们证明，同样的构造也可以用两个实数值注意力头来实现。

    arXiv:2612.30526v1 Announce Type: new  Abstract: Our goal is to explore possible mathematical mechanisms behind the operation of Transformers. A Transformer contains many interacting components, including attention, feed-forward networks, residual connections, softmax, and normalization layers. The roles of these components are not yet fully understood.   We approach this question through simple problems that can be solved exactly by simplified Transformers. Here we study the construction of positional maps of motifs for texts over a finite alphabet. In our construction, attention uses only positional information, and a feed-forward network selects the positions where the motif occurs. The construction uses neither softmax nor normalization layers, and does not rely on residual connections.   We first present the construction using one complex-valued attention head, which makes the underlying mechanism clearer. We then show that the same construction can be realized using two real-valu
    
[^107]: 面向驾驶员监控模型的量子启发超参数优化

    Quantum-Inspired Hyperparameter Optimization for Driver Monitoring Models

    [https://arxiv.org/abs/2612.30519](https://arxiv.org/abs/2612.30519)

    本研究提出一种基于张量列车交叉逼近的量子启发超参数优化框架，完全在经典硬件上运行，能够为高级驾驶辅助系统的机器学习模型快速找到高性能的超参数配置。

    

    超参数优化（HPO）是为高级驾驶辅助系统开发机器学习模型时计算开销极大的一个环节。本研究提出了一种基于张量列车交叉逼近的量子启发HPO框架，该框架完全在经典硬件上运行。该框架支持异构超参数域，并集成了直接与量化张量列车表示，以及固定或自适应的秩扩展机制。实验评估在三种场景下考察了这些设计选择的影响：预计算的黑盒基准测试、基于储备池计算的住宅能源预测，以及驾驶员面部活动的时间序列分类。分析考虑了预测性能、迄今为止最优的搜索轨迹，以及不同优化器配置和初始化之间的变异性。结果表明，所选的基于张量的配置能够早期发现高性能解，而总体（摘要在此处截断）

    arXiv:2612.30519v1 Announce Type: new  Abstract: Hyperparameter optimization (HPO) is a computationally demanding stage in developing machine-learning models for advanced driver assistance systems. This study investigates a quantum-inspired HPO framework based on tensor train cross approximation, executed entirely on classical hardware. The framework supports heterogeneous hyperparameter domains and integrates direct and quantized tensor train representations with fixed or adaptive rank enrichment. An experimental evaluation examines the influence of these design choices across three settings: precomputed black-box benchmarks, reservoir-based residential energy forecasting, and temporal classification of driver facial activities. The analysis considers predictive performance, best-so-far search trajectories, and variability across optimizer configurations and initializations. Results show that selected tensor-based configurations recover high-performing solutions early, while aggregate
    
[^108]: 稳定边缘处中心流的平均化原理

    Averaging Principles for Central Flows at the Edge of Stability

    [https://arxiv.org/abs/2612.30515](https://arxiv.org/abs/2612.30515)

    本文提出随机与确定性两种互补的平均化原理，推导出支配梯度下降在稳定边缘处宏观行为的中心流，并证明两种方法收敛到同一个有效微分方程。

    

    我们利用两种互补的平均化原理推导出一个中心流，该中心流支配梯度下降在稳定边缘处的宏观行为。在随机分析方面，我们通过形式上将梯度流分解为稳定分量与不稳定分量来构造一个快慢系统，并加入随机强迫来表示不稳定分量的快速振荡。在损失函数满足适当几何条件下，我们证明了尖锐度会渐近稳定于其临界阈值附近，并为稳定分量证明了一个随机平均化原理。在确定性分析方面，我们针对一类结构化损失函数直接对离散梯度下降证明了平均化原理。两种方法最终导出了相同的有效微分方程：通过对经典梯度流进行修正，来解释快速振荡通过修正项对慢动力学产生的累积效应。

    arXiv:2612.30515v1 Announce Type: new  Abstract: We use two complementary averaging principles to derive a central flow that governs the macroscopic behavior of gradient descent at the edge of stability. For the stochastic analysis, we introduce a fast slow system by formally separating gradient flow into stable and unstable components, then adding stochastic forcing to represent the rapid oscillations of the unstable component. Under appropriate geometric conditions on the loss function, we show that sharpness stabilizes asymptotically near its critical threshold and prove a stochastic averaging principle for the stable component. For the deterministic analysis, we prove an averaging principle directly for discrete gradient descent on a structured class of loss functions. The two approaches lead to the same effective differential equation: a correction to classical gradient flow accounts for the accumulated effect of fast oscillations on the slow dynamics through a correction to class
    
[^109]: 从经过认证的相位估计吉布斯采样器学习量子玻尔兹曼机

    Learning Quantum Boltzmann Machines from Certified Phase-Estimation Gibbs Samplers

    [https://arxiv.org/abs/2612.30513](https://arxiv.org/abs/2612.30513)

    该论文将窗口化量子相位估计采样器的接受态建模为能量相关畸变加权的吉布斯态，用其对数散布刻画并控制梯度偏差，给出了带分项误差保证的投影梯度学习框架，并通过凸优化与区间算术认证了接近理论最优的采样窗口设计。

    

    训练哈密顿量对其参数呈线性的全可见量子玻尔兹曼机（QBM），需要在每个梯度步获取吉布斯态的期望值。有限分辨率的量子相位估计（QPE）会使这些值产生偏差，因此采样器的设计同时影响学习精度与资源成本。我们将窗口化QPE采样器的接受态表示为一个被能量相关畸变重新加权的吉布斯态。其对数散布控制着迹距离与梯度偏差，从而给出将优化误差、采样器偏差和散粒噪声分项处理的投影梯度保证。基于自相关的表述形式使得在吞吐量与远端泄漏约束下的窗口设计成为一个凸优化问题。利用对偶界与区间算术，我们在连续谱区间上验证了18个窗口，并认证其中14个窗口处于约束最小对数散布的25%以内。在明确的核条件下，标准解码存在由边界引起的畸变……

    arXiv:2612.30513v1 Announce Type: cross  Abstract: Training a fully visible quantum Boltzmann machine (QBM) whose Hamiltonian is linear in its parameters requires Gibbs-state expectation values at each gradient step. Finite-resolution quantum phase estimation (QPE) can bias these values, so sampler design affects both learning accuracy and resource cost. We express the accepted state of a windowed QPE sampler as a Gibbs state reweighted by an energy-dependent distortion. Its logarithmic spread controls trace distance and gradient bias, yielding projected-gradient guarantees with separate optimisation, sampler-bias and shot-noise terms. An autocorrelation formulation enables convex window design under throughput and far-leakage constraints. Dual bounds and interval arithmetic verify $18$ windows over a continuous spectral interval and certify $14$ within $25\%$ of the constrained minimum log spread. Under explicit kernel conditions, standard decoding has a boundary-induced distortion fl
    
[^110]: 采样顺序，而非词元：掩码扩散语言模型的测试时扩展

    Sample the Order, Not the Token: Test-Time Scaling for Masked Diffusion Language Models

    [https://arxiv.org/abs/2612.30508](https://arxiv.org/abs/2612.30508)

    提出序空间探索（OSE）解码策略，通过打乱词元生成顺序而非扰动词元分布来为掩码扩散语言模型产生多样性，从而实现有效的测试时扩展并避免准确率损失。

    

    标准的测试时扩展方法（如基于温度采样的自洽性方法）对自回归模型非常有效，但我们证明，对于使用默认采样器的掩码扩散语言模型而言，情况并非如此。尝试通过温度采样来扩展掩码扩散语言模型会导致生成长度坍缩、准确率骤降（例如在MATH500上从35%降至6%），无法产生集成所需的多样性。受这种不匹配现象的启发，我们提出了序空间探索，这是一种新颖的解码策略，表明掩码扩散语言模型的多样性应源自词元生成的顺序，而非词元分布本身。我们首先观察到，完美模型的答案分布对去掩码顺序是不变的，因此打乱生成调度所产生的多样性能够使答案分布在精确性上保持不变，这种多样性完全由模型在不同生成路径之间的内部分歧所驱动，从而避免了……

    arXiv:2612.30508v1 Announce Type: new  Abstract: Standard test-time scaling methods like temperature-sampled self-consistency are highly effective for autoregressive models, but we show it is not true for masked diffusion language models (dLLMs) with their default samplers. Attempting to scale dLLMs via temperature sampling collapses generation length and plummets accuracy (e.g., from 35% to 6% on MATH500), failing to yield the diversity required for ensembling. Motivated by this misalignment, we propose Order-Space Exploration (OSE), a novel decoding strategy demonstrating that dLLM diversity should originate from the order of token generation, not the token distribution itself. We first observe that a perfect model's answer distribution is invariant to unmasking order, thus shuffling this schedule yields diversity that keeps the answer distribution unchanged at exactness, driven entirely by the model's internal disagreement across generation paths, avoiding the accuracy penalty of te
    
[^111]: JevSched：赋能预训练系统一模型求解车间调度问题

    JevSched: Empowering Pre-trained System One Models to Solve Shop Scheduling Problems

    [https://arxiv.org/abs/2612.30503](https://arxiv.org/abs/2612.30503)

    提出了统一框架JevSched，将车间调度问题的析取图状态转化为结构化提示词，使预训练系统一模型无需任务特定训练即可评估调度决策，并结合Top-K候选评估、反馈引导迭代搜索和局部蒙特卡洛树搜索，在JSP、FJSP和DFJSP基准测试中取得与SOTA最低的平均差距。

    

    车间调度涉及在复杂的先后顺序约束和资源约束下进行序贯决策。预训练的系统一模型可以为候选动作分配概率，但其在无需任务特定训练的情况下实现高质量调度的潜力仍未得到充分探索。我们提出了JevSched，这是一个面向作业车间调度（JSP）、柔性作业车间调度（FJSP）和分布式柔性作业车间调度（DFJSP）的统一框架。该框架将析取图状态转换为结构化提示词，使预训练的系统一模型能够评估可行的工序、机器分配和工厂分配。Top-K候选评估通过启发式补全将模型偏好与最终调度质量联系起来，而反馈引导的迭代搜索（FGIS）和局部化蒙特卡洛树搜索（MCTS）进一步优化调度决策。在标准基准测试中，JevSched实现了与最先进方法（SOTA）最低的平均差距。

    arXiv:2612.30503v1 Announce Type: new  Abstract: Shop scheduling involves sequential decisions under complex precedence and resource constraints. Pre-trained System One (Sys-1) models assign probabilities to candidate actions, yet their potential for high-quality scheduling without task-specific training remains underexplored. We propose JevSched, a unified framework for job shop scheduling (JSP), flexible job shop scheduling (FJSP), and distributed flexible job shop scheduling (DFJSP). It converts disjunctive graph states into structured prompts, enabling a pre-trained Sys-1 model to evaluate feasible operations, machine assignments, and factory allocations. Top-K candidate evaluation links model preferences to final schedule quality through heuristic completion, while feedback-guided iterative search (FGIS) and localized Monte Carlo tree search (MCTS) further refine scheduling decisions. Across standard benchmarks, JevSched achieves the lowest average gaps to state-of-the-art (SOTA) 
    
[^112]: 基于NoC互连核心网格的FlashAttention反向传播

    FlashAttention Backward Pass on a NoC-Connected Core Grid

    [https://arxiv.org/abs/2612.30497](https://arxiv.org/abs/2612.30497)

    提出了一种在NoC互连核心网格上运行的因果FlashAttention-2反向传播调度策略，通过将键值块保留在SRAM、仅在相邻核心间传递查询块的方式避免原子累加并完美均衡各核心负载，在Tenstorrent Blackhole上达到计算受限性能，耗时仅为主存通信实现最小时间的一半。

    

    我们描述了一种用于因果FlashAttention-2反向传播的调度策略，该策略在避免原子累加的同时完美地平衡了各核心之间的工作量。我们将该调度映射到一个由互连核心组成的矩形网格上，将键和值块及其梯度保留在核心的SRAM中，而在每个时间步仅在相邻核心之间传递查询块及其梯度。这种安排在初始加载之后基本避免了主存访问，只需要偶尔进行块交换。我们在Tenstorrent Blackhole上的实现已达到计算受限状态，但其耗时仅为通过主存通信的FlashAttention-2实现的基于带宽最小时间的一半。单独测量时，数据移动仅占该限值的六分之一，为进一步的计算优化留出了空间。所得到的核还支持为上下文并行实现高效的环注意力反向传播。

    arXiv:2612.30497v1 Announce Type: new  Abstract: We describe a scheduling strategy for the causal FlashAttention-2 backward pass that avoids atomic accumulations while perfectly balancing work across cores. We map this schedule onto a rectangular grid of interconnected cores, keeping key and value blocks and their gradients on the cores in SRAM, while passing query blocks and their gradients only between adjacent cores at each timestep. This arrangement largely avoids main memory accesses after the initial load, requiring only occasional block swaps. Our implementation on Tenstorrent Blackhole is compute bound, yet it takes as little as half the bandwidth-based minimum time for FlashAttention-2 implementations that communicate through main memory. Measured separately, data movement takes as little as one-sixth of this bound, leaving room for further compute optimization. The resulting kernel also enables an efficient implementation of the ring attention backward pass for context-parall
    
[^113]: 用生命事件模型检验柏拉图表示假说

    Testing the Platonic Representation Hypothesis with Life-Event Models

    [https://arxiv.org/abs/2612.30490](https://arxiv.org/abs/2612.30490)

    本研究通过对比生命事件模型与语言模型的事件表示空间验证了柏拉图表示假说，发现两类模型间的局部对齐随生命模型规模和语言模型规模及性能的提升而增强。

    

    基于生命历程训练的模型与基于语言训练的模型，是否学习到了相似的事件间关系？我们通过对比来检验柏拉图表示假说：将（a）基于生命事件历史训练的模型——数据来自丹麦全国登记系统与美国医院记录——与（b）输入为相同事件文字描述的独立训练的语言模型进行比较。在不同规模的生命模型中，我们测量了局部对齐，即两个表示空间对哪些事件互为邻居的判断是否一致，以及全局对齐，即两者对任意事件对之间相似性的判断是否一致。遵循亚里士多德式的批评，我们对这些比较进行了机会一致性校正和层选择校正。在原始比较中，对于每一个语言模型，局部对齐在生命模型的每一次规模提升时都有所增长。在该队列以及一项更广泛的比较中，局部对齐还随语言模型的规模和性能的提升而增加，而这两者几乎共线……

    arXiv:2612.30490v1 Announce Type: cross  Abstract: Do models trained on life histories and language learn similar relationships between events? We test the Platonic Representation Hypothesis by comparing (a) models trained on life-event histories, from nationwide Danish registries and from US hospital records, with (b) independently trained language models given descriptions of the same events. Across life models of increasing size, we measure local alignment, whether the two representation spaces agree on which events are neighbours, and global alignment, whether they agree on the similarities between all pairs of events. Following the Aristotelian critique, we calibrate these comparisons for chance agreement and layer selection. Local alignment increases at every life-model size step for every language model in the original comparison. Local alignment also increases with language-model scale and performance, which are nearly collinear, in this cohort and in a broader comparison of la
    
[^114]: 基于全局动态投影的高效通信联邦学习

    Communication-Efficient Federated Learning via Global Dynamic Projection

    [https://arxiv.org/abs/2612.30475](https://arxiv.org/abs/2612.30475)

    该论文提出流式子空间联邦学习框架FLSS，通过利用全局模型轨迹的低秩特性，在每个边缘设备上维护动态更新的流式子空间，将本地更新投影为低维表示后再进行聚合，从而在非独立同分布数据场景下同时降低通信成本并提升模型性能。

    

    联邦学习因其分布式训练和隐私保护的特性而受到广泛关注。然而，现有联邦学习方法在处理非独立同分布数据时面临重大挑战，例如通信成本增加和模型性能下降。本文通过利用全局模型轨迹的低秩特性，并结合流式子空间更新策略，共同缓解了这些问题，由此提出了一个通用的联邦学习框架——流式子空间联邦学习（FLSS）。具体而言，FLSS在每个边缘设备上维护一个动态更新的流式子空间，旨在有效表征异构数据下的全局模型行为。本地更新被投影到该子空间中以获得低维表示，随后由服务器对这些表示进行聚合以更新全局模型，从而降低通信成本。

    arXiv:2612.30475v1 Announce Type: new  Abstract: Federated learning (FL) has received widespread attention due to its distributed training and privacy protection. However, existing federated learning methods encounter significant challenges, such as increased communication costs and degraded model performance, when processing non-independently and identically distributed (non-IID) data. This paper jointly alleviates these problems by exploiting the low-rank properties of global model trajectories with a streaming subspace update strategy, which results in a general federated learning framework, Federated Learning in Streaming Subspace (FLSS). Specifically, FLSS maintains a dynamically updated streaming subspace at each edge device, designed to effectively represent global model behavior under heterogeneous data. Local updates are projected into this subspace to obtain low-dimensional representations, which are then aggregated by the server to update the global model, thereby reducing c
    
[^115]: 权重平均悄然丢失独占知识：语言模型合并中的知识保持与分配

    Weight Averaging Silently Drops Exclusive Knowledge: Retention and Allocation in Language Model Merging

    [https://arxiv.org/abs/2612.30467](https://arxiv.org/abs/2612.30467)

    论文揭示权重平均合并语言模型时会静默丢失分支独占知识（仅保留29-47%），并提出具有事实级溯源的MergeWorld环境与逐事实ΔNLL指标来量化和定位这种被聚合指标掩盖的选择性遗忘。

    

    微调后语言模型的权重平均真的能融合每个父模型的专业知识吗？还是它只是在保留共享能力的同时，悄然抹去了各分支独占的事实？我们研究了这种“保持不对称性”——平坦的损失屏障和出色的整体分数掩盖了选择性遗忘：一个合并后的 Llama-3-8B 检查点在聚合候选条带准确率上超越了两个父模型，却丢失了33-49%的父模型独占条目。我们提出了 MergeWorld，一个具有精确事实级溯源的受控环境，并结合受控的 OLMo-2-1B 干预实验以及五个 1.5B-8B 规模的微调模型合并。在受控与真实合并场景中，我们发现了普遍存在的“静默独占事实丢失”（Silent Exclusive-Fact Loss）：等权重平均在 MergeWorld 中仅保留了29-47%的分支独占事实，这种选择性丢失无法通过聚合的存储父模型损失来量化或定位，而基于阈值的逐事实 ΔNLL 则可以筛查出单个丢失的事实。

    arXiv:2612.30467v1 Announce Type: new  Abstract: Does weight averaging of fine-tuned language models genuinely combine each parent's specialized knowledge, or does it preserve shared capabilities while quietly erasing branch-exclusive facts? We investigate this retention asymmetry, where flat loss barriers and strong overall scores mask selective forgetting: a merged Llama-3-8B checkpoint beats both parents on aggregate candidate-strip accuracy while losing 33-49% of parent-exclusive items. We introduce MergeWorld, a controlled environment with exact fact-level provenance, paired with controlled OLMo-2-1B interventions and five 1.5B-8B fine-tuned merges. Across controlled and real merges, we uncover pervasive Silent Exclusive-Fact Loss: equal-weight averaging retains only 29-47% of branch-exclusive facts in MergeWorld, a selective drop that aggregate storing-parent loss cannot quantify or localize, whereas thresholded per-fact $\Delta\mathrm{NLL}$ screens individual lost facts. Fixed-s
    
[^116]: BRAID：在多模态偏微分方程中编织多个解分支

    BRAID: Weaving Multiple Solution Branches in Multi-Modal PDEs

    [https://arxiv.org/abs/2612.30443](https://arxiv.org/abs/2612.30443)

    提出BRAID——首个纯物理驱动、无需数据的变分框架，通过类别分支后验、稀疏高斯过程潜变量与扩散桥的耦合，将离散分支不确定性与分支内连续不确定性解耦，解决多模态偏微分方程求解中的模式坍缩问题。

    

    多模态偏微分方程会在解上诱导出类似混合分布的形态，因为在相同物理参数下，多个孤立的解分支可以同时满足同一控制方程。标准的物理信息神经求解器、神经算子以及单分支变分后验在这种情形下往往失效，会坍缩到单一分支并低估不确定性。我们提出了BRAID（分支感知摊销诱导扩散，Branch-aware Amortized Inducing Diffusion），据我们所知，这是首个针对多模态偏微分方程的纯物理信息、无数据的变分框架。BRAID通过将类别型分支后验与参数-分支空间上的稀疏高斯过程潜变量以及白化诱导变量上的扩散桥相耦合，将离散的分支不确定性与连续的分支内不确定性分离开来。一个谱场解码器将潜变量样本映射为连续的偏微分方程解，训练仅使用由残差能量和边界能量构建的物理吉布斯势能。

    arXiv:2612.30443v1 Announce Type: cross  Abstract: Multi-modal PDEs induce a mixture-like distribution over solutions, because several isolated solution branches can satisfy the same governing equations under the same physical parameters. Standard physics-informed neural solvers, neural operators, and single-branch variational posteriors often fail in this setting, collapsing to one branch and underestimating uncertainty. We introduce BRAID (Branch-aware Amortized Inducing Diffusion), to our knowledge the first purely physics-informed, data-free variational framework for multi-modal PDEs. BRAID separates discrete branch uncertainty from continuous within-branch uncertainty by coupling a categorical branch posterior with a sparse GP latent over parameter--branch space and a diffusion bridge over whitened inducing variables. A spectral field decoder maps latent samples to continuous PDE solutions, and training uses only a physics Gibbs potential built from residual and boundary energies,
    
[^117]: FALQON-AMP：在融合LoRA中通过噪声注入实现自动MXFP8/NVFP4混合精度

    FALQON-AMP: Noise Injection for Automatic MXFP8/NVFP4 Mixed-Precision in Fused LoRA

    [https://arxiv.org/abs/2612.30441](https://arxiv.org/abs/2612.30441)

    本文在FALQON基础上引入噪声注入技术，实现MXFP8/NVFP4逐层混合精度的自动选择，相比QLoRA实现高达2.06倍训练加速并节省25%的GPU内存。

    

    参数高效微调（PEFT）方法已被相继提出，其中包括FALQON，该方法采用融合数学运算和逐张量FP8矩阵乘法来实现高效的PEFT。在本文中，我们将FALQON扩展为基于MXFP8和NVFP4格式的逐层混合精度方法。我们首先提出了一个支持MXFP8和NVFP4的框架，并研究其特性，从而给出了一个强基线：MXFP8用于前向传播、NVFP4用于数据梯度、BF16用于权重梯度。随后，我们引入噪声注入作为在该框架之上实现自动化混合精度选择的代理手段，并证明该方法能够对逐层前向传播数据类型进行高效且一致的搜索。所提出的方法仅需一次额外的带噪声注入的微调运行，其成本为相同长度普通微调运行的1.16–1.19倍，且每个（模型，数据集）对只需支付一次。最终的混合精度训练相比QLoRA可实现高达2.06倍的加速，GPU内存占用比最强基线少25%。

    arXiv:2612.30441v1 Announce Type: new  Abstract: Parameter-efficient fine-tuning (PEFT) methods have been introduced, including FALQON, which employs fused math and per-tensor FP8 matrix multiplication for efficient PEFT. In this paper, we extend FALQON to per-layer mixed-precision over MXFP8 and NVFP4 formats. We first present a framework that supports MXFP8 and NVFP4, and study its properties to suggest a strong baseline: MXFP8 Fprop, NVFP4 Dgrad and BF16 Wgrad. We then introduce noise injection as a proxy for automating mixed-precision selection on top of the framework, and show that it enables an efficient and consistent search over the per-layer Fprop datatype. The proposed method requires a single additional fine-tuning run with noise injection, costing $1.16\text{--}1.19\times$ a plain fine-tuning run of the same length, paid once per (model, dataset) pair. The following mixed-precision training achieves up to $2.06\times$ speedup over QLoRA and 25% less GPU memory than the stro
    
[^118]: TinyCycle：基于闭式拟合的30参数时间序列预测

    TinyCycle: Time-Series Forecasting in 30 Parameters with Closed-Form Fitting

    [https://arxiv.org/abs/2612.30439](https://arxiv.org/abs/2612.30439)

    TinyCycle将预测任务分解为结构与动力学两部分，发现仅对结构建模即可解释大部分预测性能，并据此提出一个不超过31个参数、采用闭式拟合的超轻量模型，达到了主流时间序列预测模型的大部分性能。

    

    在长期时间序列预测中，轻量级模型可以与复杂模型相媲美，但总体指标几乎无法揭示这些模型究竟恢复了哪些信息，或者它们性能差异的来源。基于周期之间的相位重现性，我们将真实未来和模型预测分解为结构与动力学两部分，并利用正交性对均方误差（MSE）进行分解。跨多个模型的诊断分析表明，模型对结构的恢复能力显著优于动力学，且对结构的建模即可解释其大部分预测结果。基于这一观察，我们提出了TinyCycle，它直接对数据的结构进行建模，而无需建模复杂的时间映射关系。在各项实验中，TinyCycle通过闭式拟合，仅使用不超过31个参数便恢复了主流时间序列预测模型的大部分预测性能。代码可在 https://github.com/Oryxo/TinyCyc 获取。

    arXiv:2612.30439v1 Announce Type: cross  Abstract: In long-term time-series forecasting, lightweight models can compare to those of complex models, but aggregate metrics reveal little about the information these models recover or the sources of their performance differences. Based on phase recurrence across cycles, we decompose both the true future and model predictions into Structure and Dynamics. We then use orthogonality to decompose MSE. Diagnostics across multiple models show that models recover Structure substantially better than Dynamics, and that modeling Structure can account for most of their predictions. Motivated by this observation, we propose TinyCycle, which directly models the Structure of the data without modeling complex temporal mappings. Across experiments, TinyCycle recovers most of the forecasting performance of mainstream time-series forecasting models with no more than 31 parameters using closed-form fitting. Code is available at https://github.com/Oryxo/TinyCyc
    
[^119]: 面向自然逻辑的交叉编码器：数据与模型

    Cross Encoders for Natural Logic: Data and Models

    [https://arxiv.org/abs/2612.30435](https://arxiv.org/abs/2612.30435)

    该论文构建了首个用于自然逻辑七种关系的训练语料库（结合人工标注、LLM标注与精确计算的合成数据），并据此训练交叉编码器来预测这些细粒度逻辑关系，其中LLM标注显著提升了各项逻辑关系测试的性能。

    

    自然语言推理几乎总是被视为具有蕴含、矛盾和中性三种标签的三分类任务。而自然逻辑则区分七种关系，例如将等价与蕴含区分开，将一个句子的否认与仅仅不相容区分开，但目前几乎没有可用于学习这些关系的数据。我们从现有的三分类数据集和同义改写数据集构建了一个七分类训练语料库。每个人工标注确定一组可能的关系，由大语言模型决定其中哪个关系成立。我们还添加了通过逻辑运算构造的句子对，以及一个带有精确计算标签的合成语料库。在该语料库上，我们训练了交叉编码器，使其直接预测七种关系、通过自然逻辑的四个基本要素进行预测，或两者兼有，并采用一种能从标签集合中学习的损失函数。实验表明，LLM标注显著改善了对逻辑关系的每一项测试，而标签集合的作用甚微。将基本要素内置于模型中……

    arXiv:2612.30435v1 Announce Type: cross  Abstract: Natural language inference is almost always treated as a three-way task with the labels entailment, contradiction and neutral. Natural logic distinguishes seven relations instead, separating for example equivalence from entailment and the denial of a sentence from a merely incompatible sentence, but there is almost no data to learn them from. We build a seven-way training corpus from existing three-way and paraphrase datasets. Each human annotation fixes a set of possible relations, and an LLM decides which member of the set holds. We add pairs manufactured by logical operations and a synthetic corpus with exactly computed labels. On this corpus we train cross-encoders that predict the seven relations directly, through the four primitives of natural logic, or both, with a loss that learns from label sets. The LLM labels clearly improve every test of logical relations, while label sets add little. Building the primitives into the model 
    
[^120]: VQ-LLMTS：基于向量量化的大语言模型用于时间序列预测与理解

    VQ-LLMTS: Vector Quantization-based Large Language Models for Time Series Forecasting and Understanding

    [https://arxiv.org/abs/2612.30433](https://arxiv.org/abs/2612.30433)

    VQ-LLMTS通过残差向量量化将层次化时间编码注入大语言模型的输入输出词表，实现了时间序列预测与文本理解的统一建模，在M4等基准上取得了有竞争力的预测精度。

    

    将连续时间序列与离散的语言模型词表相集成，需要一种既能支持数值模式又能支持文本上下文的表示方法。我们提出VQ-LLMTS，它通过残差向量量化学习层次化的时间编码，并将其添加到大语言模型（LLM）的输入和输出词表中。一个混合合成生成器用于训练时间码本，随后在合成任务和真实世界单变量序列上进行联合的下一词元对齐训练。该生成模型通过共享的输出头同时生成文本和时间词元；另一个单独适配的回归变体则提供数值预测。评估区分了三种设定：仅使用历史数据、使用基于历史预测的文本、以及使用由目标导出的oracle文本。在M4数据集上，回归变体在不使用未来文本时达到加权OWA 0.8685，使用PatchTST预测的L2上下文时达到0.8485，尽管增益在不同数据集间有所差异，且新加入的TOTEM基线总体上仍然更强。该模型也在……（原文摘要此处截断）

    arXiv:2612.30433v1 Announce Type: new  Abstract: Integrating continuous time series with a discrete language-model vocabulary requires a representation that supports both numerical patterns and textual context. We propose VQ-LLMTS, which learns hierarchical temporal codes through residual vector quantization and adds them to an LLM's input and output vocabulary. A hybrid synthetic generator trains the temporal codebooks, followed by joint next-token alignment on synthetic tasks and real-world univariate series. The generative model produces text and temporal tokens through a shared head; a separately adapted regression variant provides numerical forecasts. Evaluation distinguishes history-only, history-predicted text, and target-derived oracle text. On M4, the regression variant achieves weighted OWA 0.8685 without future text and 0.8485 with PatchTST-predicted L2 context, although gains vary across datasets and the added TOTEM baseline remains stronger overall. The model also leads fi
    
[^121]: 在关键处分支：面向高效智能体搜索的自适应束搜索

    Branch where it Matters: Adaptive Beam Search for Efficient Agentic Search

    [https://arxiv.org/abs/2612.30423](https://arxiv.org/abs/2612.30423)

    提出自适应束搜索，在真正需要分支的地方自适应分配推理算力，其 Generate-to-Target 变体仅用约 0.2 倍的算力即可匹敌标准束搜索，大幅提升智能体搜索的效率。

    

    高效的智能体搜索至关重要，因为网页问答工具和深度研究助手在处理复杂搜索问题时会将推理与工具调用交替进行。束搜索等测试时扩展方法通过在每一轮花费更多推理算力来探索候选动作，从而提升智能体的准确性。但在智能体搜索中，这代价高昂，因为每个候选都可能发起自己的工具调用并生成很长的轨迹。这些成本中有很大一部分被浪费了：模型会重复自己，导致不同的轨迹往往遵循相似的路径并采取几乎相同的动作。挑战在于如何扩展推理规模的同时保持低成本。我们提出自适应束搜索，它能在需要的地方自适应地分配算力。我们在一系列搜索基准和模型上比较了自适应束搜索的不同变体，发现 Generate-to-Target（一种持续采样候选直到满足多样性标准的方法）能以标准束搜索约 0.2 倍的推理算力达到与之相当的性能。

    arXiv:2612.30423v1 Announce Type: cross  Abstract: Efficient agentic search matters as web answer tools and deep-research assistants interleave reasoning with tool calls on complex search problems. Test-time scaling methods such as beam search raise agent accuracy by spending more inference compute to explore candidate actions at every turn. In agentic search this is costly, because each candidate can issue its own tool calls and grow a long trajectory. Much of this cost is wasted: models repeat themselves, so different trajectories often follow similar paths and take near-identical actions. The challenge is to scale inference while keeping costs low. We propose adaptive beam search, which allocates compute adaptively where it is needed. We compare different variants of adaptive beam search across a range of search benchmarks and models, and find that Generate-to-Target, a method that samples candidates until a diversity criterion is satisfied, matches standard beam search at 0.2x of i
    
[^122]: 从泛化到记忆：面向科学数据集的扩散模型训练阶段

    From Generalization to Memorization: Training Regimes of Diffusion Models for Scientific Datasets

    [https://arxiv.org/abs/2612.30415](https://arxiv.org/abs/2612.30415)

    该论文追踪了扩散模型在分布学习、泛化、过拟合和记忆四个训练阶段的动态，发现更大的模型会更快过拟合和记忆，而更大的数据集、更高的数据内在维度以及基于对称性的数据增广都能推迟这些阶段的发生，从而提升生成分布的统计保真度，更好地满足科学应用需求。

    

    扩散模型在众多学科的生成任务中取得了最先进的性能。然而，在科学领域，有限的训练数据会导致模型迅速过拟合并记住训练样本，阻碍其达到科学分析所需的高统计保真度。我们追踪了扩散模型在四个相继训练阶段中的训练动态：分布学习、泛化、过拟合和记忆。我们在四个数据集上训练U-Net扩散模型，涵盖从自然图像到宇宙学模拟和湍流模拟中的物理场，发现更大的模型会更早出现过拟合和记忆现象，而更大的数据集则会推迟两者的发生，并提升生成分布的质量。对于内在维度更高的数据，这些阶段往往出现得更晚；我们还发现，利用基本对称性对小数据集进行数据增广，可以像……一样推迟这些阶段的发生（原文在此处截断）。

    arXiv:2612.30415v1 Announce Type: new  Abstract: Diffusion models achieve state-of-the-art performance on generative tasks across a wide range of disciplines. In scientific domains, however, limited training data causes models to overfit and memorize quickly, hindering them from achieving the high statistical fidelity needed for scientific analysis. We follow the training dynamics of diffusion models through four successive training regimes: distribution learning, generalization, overfitting, and memorization. Training U-Net diffusion models on four datasets, ranging from natural images to physical fields from cosmological and turbulence simulations, we find that larger models overfit and memorize earlier, whereas larger datasets delay the onset of both and improve the quality of the generated distribution. These regimes also tend to set in later for data of higher intrinsic dimension, and we find that augmenting a small dataset with basic symmetries delays their onset about as much as
    
[^123]: 面向基于结构配体设计的带有物理合理性项的课程调度多目标强化学习

    Curriculum scheduled multi objective reinforcement learning with physical plausibility terms for structure based ligand design

    [https://arxiv.org/abs/2612.30414](https://arxiv.org/abs/2612.30414)

    该论文提出将扭转应变和内能等物理合理性项直接融入课程调度的多目标强化学习奖励中，使基于结构的配体生成策略在训练阶段学会物理约束，从而替代传统的事后构象过滤方法。

    

    基于结构的药物设计生成模型常常提出在预测亲和力上得分很高、但带有扭曲扭转角和高内能的分子，这样的几何结构很少能在实验中存活。该领域的应对方式是事后处理：像 PoseBusters 和 PoseCheck 这样的基准工具对构象打分，以便流程可以过滤掉失败的样本。但过滤改善的只是被保留的内容，而不是被生成的产物。我们探究了这些约束能否通过学习获得，训练了一个以结合口袋为条件、基于配体 SMILES 的自回归策略，其奖励将扭转应变和内能与分子对接、活性先验、类药性以及合成可及性相结合。由于时机选择本身就是一个设计决策，我们在三个 CrossDocked2020 口袋上比较了四种逐步引入这些奖励的方式。在共享预热方案下，480 个分子中只有一个在有效性、对接、类药性、合成可及性、应变和内能的联合标准上达标，而在某一个口袋上没有任何分子达标……

    arXiv:2612.30414v1 Announce Type: new  Abstract: Generative models for structure based drug design often propose molecules that score well on predicted affinity but carry strained torsions and high internal energy, and such geometry rarely survives experiment. The field answers this after the fact: benchmarks like PoseBusters and PoseCheck score poses so pipelines can filter out failures. Filtering improves what is kept, not what is produced.   We asked whether those constraints can be learned instead, and trained a pocket conditioned autoregressive policy over ligand SMILES whose reward joins torsional strain and internal energy to docking, an activity prior, drug likeness and synthetic accessibility. Because timing is itself a design choice, we compared four ways of phasing them in on three CrossDocked2020 pockets.   In the shared warmup one molecule in 480 cleared a joint bar on validity, docking, drug likeness, synthetic accessibility, strain and internal energy, and none on one po
    
[^124]: 对称性的代价：置换不变神经网络的通用性与计算难度

    The Cost of Symmetry: Universality and Hardness for Permutation-Invariant Neural Networks

    [https://arxiv.org/abs/2612.30403](https://arxiv.org/abs/2612.30403)

    该论文提出“噪声对称电路”这一统一的复杂性理论框架，将 DeepSets、Set Transformer、GNN 等置换不变架构按交互阶数纳入统一层次结构，并严格刻画了对称性带来的参数开销以及各层级之间的严格分离。

    

    置换不变机器学习架构，如 DeepSets、Set Transformer、图神经网络（GNN）以及 k-GNN，各自都被广泛使用并被单独研究。我们将它们统一到一个单一的复杂性理论框架中：噪声对称电路。每种架构在我们的层次结构中都处于某一层级 k，该层级由其捕获的交互阶数来参数化。在这一框架内，我们刻画了施加对称性约束所带来的表示参数开销。在第 1 层级（DeepSets 所处的层级），任何在布尔输入上可由神经网络计算的对称函数都存在一个等价的堆叠 DeepSet，其代价是参数量出现近乎与输入规模成线性关系的加性膨胀；对于一个显式函数，所得规模在最多少对数因子的意义下是最优的。这同一个函数在参数量上严格地将第 1 层级与第 2 层级区分开来。在第 2 层级（Set Transformer 和 GNN 所处的层级），加性膨胀近乎与输…（原文在此处被截断）

    arXiv:2612.30403v1 Announce Type: new  Abstract: Permutation-invariant machine learning architectures, such as DeepSets, Set Transformers, Graph Neural Networks, and $k$-GNNs, are each highly used and studied individually. We unify them into a single complexity-theoretic framework: noisy symmetric circuits. Each architecture falls into our hierarchy at a level $k$, parameterized by the order of interactions it captures. Within this framework, we characterize the representational parameter overhead of imposing symmetry. At level $1$, where DeepSets operate, every symmetric function on boolean input computable by a neural network has an equivalent stacked DeepSet, at the cost of an additive blowup nearly linear in the input size; for an explicit function the resulting size is optimal up to polylogarithmic factors. This same function strictly separates level $1$ from level $2$ in parameter count. At level $2$, where Set Transformers and GNNs operate, an additive blowup nearly linear in th
    
[^125]: 超稀疏优先连接网络中一致的枢纽社区检测

    Consistent Hub Community Detection in Ultra-sparse Preferential-Attachment Networks

    [https://arxiv.org/abs/2612.30402](https://arxiv.org/abs/2612.30402)

    针对具有社区结构的分块优先连接网络，本文证明了恢复所有顶点的社区标签几乎不可能，但提出了一种基于邻居经验度分布的出奇简单却高效的算法，可同时精确恢复所有枢纽顶点的社区标签。

    

    优先连接（PA）网络在实践中十分常见，其中新顶点会优先连接到已经拥有大量连接的枢纽顶点，从而产生幂律度分布。这类网络还表现出显著的度异质性，既有突出的枢纽顶点，又有大量低度顶点，同时在平均度有界的意义下保持超稀疏特性。本文考虑了融入社区结构的分块优先连接网络，该网络生成的幂律度分布在不同社区中可能具有不同的幂指数。我们首先证明了在这种网络中恢复所有顶点的社区标签几乎是不可能的，随后我们提出了一个出奇简单却高效的算法，基于枢纽顶点邻居的经验度分布来恢复所有枢纽顶点的社区标签。该算法能够对所有度数超过某一充分（高阈值）的枢纽顶点实现同时精确恢复。

    arXiv:2612.30402v1 Announce Type: cross  Abstract: Preferential-attachment (PA) networks are prevalent in practice where new vertices preferentially link to already well-connected hub vertices, creating power-law degree distributions. They also exhibit substantial degree heterogeneity, with both prominent hub vertices and a large number of low-degree vertices, while remaining ultra-sparse with a bounded average degree. In this paper, we consider block PA networks that incorporate community structure and generate power-law degree distributions with potentially different exponents across communities. We first show that it is almost impossible to recover community labels for all vertices in such a network, and then we propose a surprisingly simple yet efficient algorithm to recover community labels of all the hub vertices based on the empirical degree distributions of their neighbors. The algorithm achieves simultaneous exact recovery of all the hub vertices with degrees beyond a sufficie
    
[^126]: 剖析、适配、锁定：面向持续学习与测试时自适应的行稀疏微调

    Profile, Adapt, Lock: Row-Sparse Fine-Tuning for Continual and Test-Time Adaptation

    [https://arxiv.org/abs/2612.30389](https://arxiv.org/abs/2612.30389)

    提出 PAL 方法，通过剖析、适配并锁定门控前馈层中的行稀疏参数，在无需回放数据或修改推理图的前提下实现基础模型的持续微调，同时兼顾新任务学习与预训练能力的保留。

    

    基础模型的持续微调必须同时保留新学习的任务和预训练能力。我们提出了 Profile, Adapt, Lock（PAL），这是一种原位微调方法，既不需要数据回放，也不需要更改推理图。在 U-PROBE 的一次前向传播中，PAL 对十个文本和多模态能力在高层门控前馈层中的行激活情况进行剖析。L_p 包络用于突出专门化于单一技能的行。PAL 适配那些对新任务响应强烈而对先前技能响应微弱的行。一旦某一行被提交，PAL 就锁定其权重并释放其优化器状态，该行在前向传播中保持激活。在跨越数学、逻辑谜题和视频推理的持续学习任务序列上，两阶段 PAL 在四个检查点中的三个上（包括两个视觉-语言模型）于最终平均准确率上超越了全部四个监督基线，并在逻辑训练后产生了最小的域外遗忘。

    arXiv:2612.30389v1 Announce Type: new  Abstract: Continual fine-tuning of foundation models must preserve both newly learned tasks and pretrained capabilities. We introduce Profile, Adapt, Lock (PAL), an in-place fine-tuning method that requires neither replay nor changes to the inference graph. In one forward pass over U-PROBE, PAL profiles row activity in the upper gated feed-forward layers across ten text and multimodal capabilities. An $L_p$ envelope highlights rows that specialize in a single skill. PAL adapts rows that respond strongly to the new task and weakly to prior skills. Once a row is committed, PAL locks its weights and releases its optimizer state. The row remains active in the forward pass. On continual sequences spanning mathematics, logic puzzles and video reasoning, two-stage PAL beats all four supervised baselines in final average accuracy on three of four checkpoints, including both vision-language models, and yields the least off-domain forgetting after logic tra
    
[^127]: 可执行但不可组合：诊断视觉-语言-动作模型中的组合泛化失败

    Executable but Not Composable: Diagnosing Compositional Generalization Failures in Vision-Language-Action Models

    [https://arxiv.org/abs/2612.30380](https://arxiv.org/abs/2612.30380)

    该论文通过四个渐进严格的层级系统性诊断了VLA模型的组合泛化失败，发现微调后的VLA依赖视觉捷径而非遵循指令、单独成功的技能在链式组合时依然脆弱且多步计划执行需要专门训练，揭示了当前VLA模型“可执行但不可组合”的根本缺陷。

    

    视觉-语言-动作（VLA）模型在广泛的机器人操作任务中展现出强大的性能。随着这些模型被扩展到更复杂的任务，一个自然的需求便是组合泛化，即执行已学习技能的新颖组合的能力。然而，当前的VLA模型常常在这种技能重组上失败，而其失败的原因仍知之甚少。在本工作中，我们通过四个渐进严格的层级研究VLA模型的组合泛化能力，从执行低级技能（例如移动末端执行器或闭合夹爪）到遵循由已学习技能组成的未见过的多步计划。我们发现，微调后的VLA模型往往依赖视觉捷径而非遵循指令，即使对于单个低级技能也是如此。单独执行时成功的技能在链式组合时依然脆弱，而遵循多步计划则需要在相应的多步计划上进行训练。最值得注意的是，即使进行了这样的训练，策略几乎（摘要在此处截断）

    arXiv:2612.30380v1 Announce Type: cross  Abstract: Vision-language-action (VLA) models have shown strong performance across a wide range of robotic manipulation tasks. As they are extended to more complex tasks, a natural requirement is compositional generalization, the ability to execute novel combinations of learned skills. However, current VLAs often fail at such recombination, and the reasons for this failure remain poorly understood. In this work, we study compositional generalization in VLAs through four progressively stricter levels, from executing low-level skills (e.g., moving the end-effector or closing the gripper) to following unseen multi-step plans composed of learned skills. We find that fine-tuned VLAs often rely on visual shortcuts rather than follow instructions, even for a single low-level skill. Skills that succeed individually remain fragile when chained, and following multi-step plans requires training on them. Most notably, even with such training, policies almos
    
[^128]: COGENT：通过学生反馈共同演化特权信息生成器以实现在线策略自蒸馏

    COGENT: Co-Evolving a Privileged Information Generator with Student Feedback for On-Policy Self-Distillation

    [https://arxiv.org/abs/2612.30374](https://arxiv.org/abs/2612.30374)

    COGENT提出了一个闭环框架，让特权信息生成器与学生模型共同演化，通过强化学习基于学生的可验证结果动态优化生成的提示和解答，从而解决自蒸馏过程中特权信息与学生能力之间的领域失配和能力失配问题。

    

    特权信息（PI），例如提示或完整解答，即使在推理时不可用，也能在训练期间提升学生模型的表现。在线策略自蒸馏（OPSD）是一种标准的知识迁移机制，但以往的方法会预先固定特权信息来源，无法随着学生能力的提升而进行自适应调整。我们证明了最有效的特权信息类型取决于推理领域，且会随着学生能力的增长而变化，从而同时产生领域失配和能力失配问题。我们提出COGENT，这是一个闭环框架，使专门的特权信息生成器与其所教授的学生模型共同演化。COGENT通过在多样化特权信息类型上进行监督微调来冷启动生成器，并通过基于可验证学生结果的强化学习对其进行优化。结果校准选择、乘性泄漏鲁棒性阶梯以及可靠性门控的结果条件化信用分配机制，将嘈杂的学生推理过程转化为可靠的奖励信号……

    arXiv:2612.30374v1 Announce Type: cross  Abstract: Privileged information (PI), such as hints or worked solutions, can improve a student model during training even though it is unavailable at inference time. On-policy self-distillation (OPSD) is a standard transfer mechanism, but prior methods fix the PI source in advance and cannot adapt as the student improves. We show that the most effective PI type depends on the reasoning domain and shifts as student capability grows, creating both domain mismatch and capability mismatch. We introduce COGENT, a closed-loop framework that co-evolves a dedicated PI generator alongside the student it teaches. COGENT cold-starts the generator via supervised fine-tuning on diverse PI types and refines it through reinforcement learning from verifiable student outcomes. Outcome-calibrated selection, a multiplicative leakage-robustness ladder, and reliability-gated outcome-conditioned credit convert noisy student rollouts into a reliable reward that favor
    
[^129]: 导数松弛的广义线性老虎机

    Derivative-relaxed Generalized Linear Bandits

    [https://arxiv.org/abs/2612.30368](https://arxiv.org/abs/2612.30368)

    本文提出导数松弛的扩展Huber方法DR-EHM，用有限差分增量替代逐点导数下界假设，在重尾噪声下的广义线性老虎机中实现近最优遗憾界，即使连接函数导数为零仍能保持次线性遗憾。

    

    广义线性老虎机（GLB）涉及具有非线性奖励响应的序贯决策问题。我们在重尾奖励噪声下研究这一问题，仅假设对于某个 ε∈(0,1]，奖励的 (1+ε) 阶矩有界。现有 GLB 分析中的一个常见假设是连接函数的导数具有已知的下界 κ>0，这一假设排除了局部看似平坦的响应。基于扩展 Huber 方法，我们提出了一种导数松弛的变体 DR-EHM，它通过有限差分增量而非逐点导数界来校准其自适应缩放。我们还消除了对连接函数可微性的要求，并给出了 κ 的另一种定义。当 κ 存在时，DR-EHM 达到了近乎最优的遗憾界，阶为 Õ(d^{3/2}T^{1/(1+ε)})；即使导数消失为零，它仍能保持次线性遗憾，阶为 Õ(d^{3/2}T^{1-ε/[C(1+ε)]})。

    arXiv:2612.30368v1 Announce Type: new  Abstract: Generalized linear bandits (GLB) involve sequential decision-making with nonlinear reward responses. We study this problem under heavy-tailed reward noise, assuming only a bounded $(1+\varepsilon)$-th moment for some $\varepsilon\in(0,1]$. A common assumption in existing GLB analysis is that the link derivative has a known lower bound $\kappa>0$, which rules out responses that seem locally flat. Building on the extended Huber method, we propose a derivative-relaxed variant DR-EHM that calibrates its adaptive scaling through finite-difference increments rather than point-wise derivative bounds. We also eliminate the link's differentiability and present another definition of $\kappa$. When $\kappa$ exists, DR-EHM attains a near-optimal regret bound of order $\widetilde{\mathcal{O}}(d^{3/2}T^{1/(1+\varepsilon)})$; even when the derivative vanishes, it retains sublinear regret of order $\widetilde{\mathcal{O}}(d^{3/2}T^{1-\varepsilon/[C(1+\v
    
[^130]: Image2MUA：基于脑区结构化视觉专家路由的猕猴试次级别多单元活动生成建模

    Image2MUA: Generative Modeling of Trial-Level Macaque MUA with Area Structured Visual Expert Routing

    [https://arxiv.org/abs/2612.30364](https://arxiv.org/abs/2612.30364)

    提出条件校正流模型 Image2MUA，通过群体自注意力与脑区结构化的视觉专家路由，从图像生成猕猴 V1、V4 和 IT 皮层的试次级别多单元活动，在预测精度、边际分布保真度和协方差结构上超越确定性和扩散模型基线。

    

    我们提出了 Image2MUA，这是一个条件校正流模型，能够根据每张训练图像生成猕猴初级视觉皮层（V1）、视觉区域 V4 和下颞叶（IT）皮层的联合多单元活动（MUA）。群体自注意力机制建模协调的试次变异性，而因子化的视觉专家路由将通道偏好与图像依赖的调整相结合，为每个通道混合视觉表征。在两只猕猴上的实验表明，生成的响应能够捕捉边际试次分布、归一化的跨通道共波动模式，以及平均协方差和图像依赖的协方差；其平均值优于所评估的确定性编码基线。与相同视觉和路由骨干上的确定性回归、高斯输出和扩散模型相比，Image2MUA 在平均预测、边际分布保真度和平均协方差方面均有所提升。通道和图像路由实现了最接近的……（摘要在此处被截断）

    arXiv:2612.30364v1 Announce Type: new  Abstract: We introduce Image2MUA, a conditional rectified flow model that generates joint multi-unit activity (MUA) in macaque primary visual cortex (V1), visual area V4, and inferior temporal (IT) cortex from one response per training image. Population self-attention models coordinated trial variability, while factorized visual expert routing combines channel preferences with image-dependent adjustments to mix visual representations for each channel. Across two macaques, generated responses capture marginal trial distributions, normalized cross-channel cofluctuation patterns, and both average and image-dependent covariance; their averages outperform the evaluated deterministic encoding baselines. Compared with deterministic regression, Gaussian outputs, and diffusion on the same visual and routing backbone, Image2MUA improves mean prediction, marginal distribution fidelity, and average covariance. Channel and image routing achieves the closest ma
    
[^131]: 分解式Q分块

    Factored Q-Chunking

    [https://arxiv.org/abs/2612.30343](https://arxiv.org/abs/2612.30343)

    提出分解式Q分块（FQC），让机器人的慢速部件在整个分块内保持动作、快速部件中途重规划，并为每个部件配备只对其实际执行动作评分的独立评论家，从而解决了具有不同时间尺度部件的机器人在Q分块中价值学习失效的问题。

    

    基于示范的强化学习即使在稀疏奖励下也能教会机器人长时程操作技能。Q分块是针对这一设定的一种简单而有效的方法：让策略输出一段未来动作的短序列（即一个“分块”），并用一个评论家网络对整个分块进行评分。然而，该方法将机器人的所有关节都固定在同一分块中，尽管许多机器人实际上由在不同时间尺度上运作的部件组合而成，例如搭载两条机械臂的移动底盘，或搭载灵巧手的机械臂。如果让某些关节在分块中途重新规划，就会破坏价值学习，因为针对整个分块的评论家此时评分的动作实际上从未被执行。我们提出分解式Q分块（FQC），它在整个分块期间固定动作中较慢的部分，在中途重新规划较快的部分，并为每个部分分配各自的评论家，该评论家仅对该部分实际执行的动作进行评分。FQC通过这些评论家对候选动作进行排序来选择动作；由于排序……（原文摘要在此处截断）

    arXiv:2612.30343v1 Announce Type: cross  Abstract: Reinforcement learning (RL) from demonstrations can teach robots long-horizon manipulation skills despite sparse rewards. Q-chunking, a simple and effective recipe for this setting, has the policy output a short sequence (a chunk) of future actions and scores the whole chunk with one critic. However, it commits every joint of the robot to the same chunk, even though many robots combine parts that act on different time scales, such as a mobile base carrying two arms, or an arm carrying a dexterous hand. Letting some joints re-plan mid-chunk breaks value learning, because a critic over the full chunk then scores actions that are never executed. We propose Factored Q-Chunking (FQC), which commits a slow part of the action for the full chunk, re-plans a fast part halfway through, and gives each part its own critic that scores exactly the actions that part executes. FQC selects actions by ranking candidates with these critics; since ranking
    
[^132]: 线性分数性能度量下分类的后处理保证

    Post-Processing Guarantees for Classification under Linear-Fractional Performance Metrics

    [https://arxiv.org/abs/2612.30340](https://arxiv.org/abs/2612.30340)

    本文针对F分数、Jaccard指数等线性分数度量下的二分类问题，证明最优分类器具有基于回归函数的阈值结构，将不可分解优化问题化简为单一标量阈值的估计，且该阈值可通过仅依赖边际分布的不动点方程利用无标签数据估计并给出有限样本保证。

    

    本文研究广义性能度量下的二分类问题，超越了标准的误分类误差。我们聚焦于线性分数度量，包括在类别不平衡场景中被广泛使用的F分数和Jaccard指数。我们首先给出了最优分类器的统一刻画，证明其在回归函数上具有阈值化结构。这将原本无限维、不可分解的优化问题简化为对单一标量参数的估计。基于这一结果，我们分析了将回归估计器与最优阈值的数据驱动估计相结合的插件式分类器。我们证明该阈值可刻画为一个仅依赖于边际分布的不动点方程的解，从而能够利用无标签数据进行估计，避免了标准的基于验证集的方法。我们的主要贡献是一个有限的……（原文摘要在此截断）

    arXiv:2612.30340v1 Announce Type: cross  Abstract: This paper studies binary classification under generalized performance metrics, going beyond standard misclassification error. We focus on linear-fractional measures, including the F-score and Jaccard index, which are widely used in class-imbalanced settings. We first provide a unified characterization of the optimal classifier, showing that it admits a thresholding structure on the regression function. This reduces the original infinite-dimensional, non-decomposable optimization problem to the estimation of a single scalar parameter. Building on this result, we analyze plug-in classifiers that combine a regression estimator with a data-driven estimate of the optimal threshold. We show that this threshold is characterized as the solution of a fixed-point equation depending only on the marginal distribution, enabling its estimation using unlabeled data and avoiding standard validation-based procedures. Our main contribution is a finite-
    
[^133]: 语言模型预训练中种子噪声的考量：从检查点离散度到代理配方排名

    Accounting for Seed Noise in Language Model Pretraining: From Checkpoint Spread to Proxy Recipe Rankings

    [https://arxiv.org/abs/2612.30317](https://arxiv.org/abs/2612.30317)

    该研究提出统一的评估框架，证明单次运行的检查点离散度无法替代多种子实验且必须变化全部随机源，从而界定了少种子代理排名何时能可靠地指导十亿参数级预训练的配方与架构选择。

    

    小规模语言模型预训练通常被用来指导十亿参数级别的配方与架构选择，然而节省成本的捷径往往掩盖了随机种子噪声。将真实增益与种子噪声区分开来取决于三个递进的问题：跨种子方差能否从单次运行中估计出来、多种子运行必须变化哪些随机源、以及少种子代理排名何时足以支持规模扩展。我们将形式化界与四个公开的多种子实验套件及一个受控交叉网格相结合，把这些阶段串联成一个统一的评估框架。(1) 在少种子预算下，运行内检查点离散度无法证明高跨任务相关性，且其误差条偏差在离散准确率与对数困惑度之间、即使经过线性去趋势后仍会翻转符号，因此需要直接进行多种子运行。(2) 双向方差分解与我们的交叉网格实验表明，单源运行在任何种子数量下都无法识别全源下限，而跨配方异……

    arXiv:2612.30317v1 Announce Type: new  Abstract: Small-scale language model pretraining routinely guides billion-parameter recipe and architecture choices, yet cost-saving shortcuts often obscure random seed noise. Separating genuine gains from seed noise hinges on three sequential questions: whether cross-seed variance can be estimated from one run, which random sources multi-seed runs must vary, and when few-seed proxy rankings support scaling up. Combining formal bounds with four public multi-seed suites and a controlled crossed grid, we link these stages into one evaluation framework. (1) Within-run checkpoint spread cannot certify high cross-task correlation at few-seed budgets, and its error-bar bias flips sign between discrete accuracy and log-perplexity even after linear detrending, requiring direct multi-seed runs. (2) Two-way variance decomposition and our crossed grid show that single-source runs leave all-source floors unidentified at any seed count while cross-recipe heter
    
[^134]: MappedAttention：将相似键分组为虚拟页面以实现稀疏注意力

    MappedAttention: Grouping Similar Keys into Virtual Pages for Sparse Attention

    [https://arxiv.org/abs/2612.30315](https://arxiv.org/abs/2612.30315)

    提出免训练的MappedAttention路由器，通过因果在线规则将相似键聚合为虚拟页面，并配合split-plane NVFP4页面键压缩，在一百万token长上下文下实现路由扫描提速7.88倍、键读取量降低12.64倍，同时保持稀疏注意力性能。

    

    原生稀疏注意力通过将token分组为页面、每页仅评分一个路由键并只关注得分最高的页面，从而降低注意力开销。然而每个路由器在每一步解码时都必须扫描全部键；例如在批大小为32时，面对一百万token，路由器会占用Qwen4-35B-A3B每个解码步的32.3%时间。扩大连续页面可以加速扫描，但会把不相关的相邻token混在一起并稀释页面上下文。我们提出MappedAttention，一种免训练的路由器，它用语义连贯的页面键来扩大页面，同时在多个模型的不同任务上保持性能。具体而言，我们提出一种因果在线规则，基于键相似度、旋转跨度（rotary span）以及局部邻近加成，将相似的块聚合为虚拟页面，且无需移动KV缓存。采用分裂刷新节奏的split-plane NVFP4页面键进一步将路由器键读取量削减12.64倍。在一百万token场景下，模型内路由器运行速度提升7.88倍，并且……（原文摘要在此处截断）

    arXiv:2612.30315v1 Announce Type: cross  Abstract: Native sparse attention cuts attention cost by grouping tokens into pages, scoring one router key per page and attending only to the top pages. Each router has to scan every key at each decode step; for example, at one million tokens, the routers occupy 32.3% of each Qwen4-35B-A3B decode step at the batch size of 32. Enlarging contiguous pages can accelerate the scan but mixes unrelated neighboring tokens and dilutes page context. We present MappedAttention, a training-free router that enlarges pages with coherent page keys while retaining performance across multiple models on different tasks. Specifically, we propose a causal online rule to group similar blocks into virtual pages based on key similarity and rotary span with a local adjacency bonus without moving the KV cache. Split-plane NVFP4 page keys with a split refresh cadence further cut router key reads by 12.64x. At one million tokens, the in-model router runs 7.88x faster and
    
[^135]: 通过效果预测与观察引导机器学习研究智能体

    Guiding ML Research Agents through Effect Prediction and Observation

    [https://arxiv.org/abs/2612.30312](https://arxiv.org/abs/2612.30312)

    该论文提出EffectPreconception框架，要求机器学习研究智能体在执行代码修改前先给出明确可检验的效果预测，并在执行后将观察结果与预测比对、记录到持久化证据账本中，从而将有缺陷的想法与未校准的实现区分开来，改进自主研究智能体的探索机制。

    

    自主机器学习研究智能体通过迭代式的代码修改来优化模型，依赖标量验证分数来引导探索。然而，验证分数只能揭示性能是否发生了变化，却无法说明修改是否达成了预期效果，这使智能体无法将有缺陷的想法与未校准的实现区分开来。我们提出了EffectPreconception，一个将修改的预测效果与性能结果分离的框架。在执行之前，智能体会对修改应当引发的可观察行为给出明确、可检验的预测。当领域分解或积累的观察结果支持该预测时，一个结果关系会将预测效果映射到验证分数的预期变化上。执行之后，EffectPreconception会将测得的效果与预测进行核对，并将结果记录在一个持久化的证据账本中，该账本为后续的每一个提议提供依据，包括证据（原文在此处截断）。

    arXiv:2612.30312v1 Announce Type: cross  Abstract: Autonomous machine-learning research agents optimize models through iterative code modifications, relying on scalar validation scores to guide exploration. A validation score reveals whether performance changed, but not whether the edit achieved its intended effect, leaving agents unable to separate flawed ideas from uncalibrated implementations. We introduce EffectPreconception, a framework that separates the predicted effect of an edit from its performance outcome. Before execution, the agent states an explicit, testable prediction about the observable behavior the edit should induce. When domain decompositions or accumulated observations support it, an outcome relation maps this predicted effect to an expected change in validation score. After execution, EffectPreconception checks the measured effect against the prediction and records the result in a persistent evidence ledger that informs every subsequent proposal, including eviden
    
[^136]: 物理引导少样本回归中观测权重与方向性惩罚的联合学习

    Joint learning of observation weights and directional penalties in physics-guided few-shot regression

    [https://arxiv.org/abs/2612.30292](https://arxiv.org/abs/2612.30292)

    本文提出一种神经校准层，在物理引导的少样本回归中通过两个子网络的交互联合学习观测权重与方向性惩罚，在六种材料的磁瞬态数据上最多将平均相对纹波误差降低1.73%。

    

    具有相同预测误差的两个观测结果可以支持不同的物理修正。本文提出一种神经校准层，在拟合系数数量固定的情况下，联合学习每个观测结果应对拟合产生多大影响，以及每个修正应受到多强的惩罚。同一操作同时作用于测量值、预测值和候选修正。随后通过正则化重拟合，揭示当其他特征调整时，每个修正的证据在哪里累积或抵消。两个子网络通过这些条件响应交换信息，以设定观测权重和方向性惩罚，并利用在保留源曲线上的预测来训练这两项决策。在来自六种目标材料的两批磁瞬态数据上，与使用相同候选集的学习残差加权方法相比，联合校准在两条校准曲线下将平均相对纹波误差降低了1.73%，在六条校准曲线下降低了1.37%。分组跨曲线残差给出了相当的精度。

    arXiv:2612.30292v1 Announce Type: new  Abstract: Two observations with the same prediction error can support different physical corrections. A neural calibration layer jointly learns how much each observation should influence a fit and how strongly to penalize each correction, with a fixed number of fitted coefficients. The same operation acts on measurements, predictions and candidate corrections. A regularized refit then reveals where evidence for each correction accumulates or cancels as other features adjust. Two subnetworks exchange information through these conditional responses to set observation weights and directional penalties. Prediction on withheld source curves trains both decisions. On two batches of magnetic transients from six target materials, joint calibration reduced mean relative ripple error by 1.73% with two calibration curves and 1.37% with six compared with learned residual weighting using the same candidates. Grouped cross-curve residuals gave comparable accura
    
[^137]: 基于窗口缓存注意力与结构化状态空间层的实时结构响应重构

    Real-time structural response reconstruction via window cached attention and structured state-space layer

    [https://arxiv.org/abs/2612.30291](https://arxiv.org/abs/2612.30291)

    本文提出WincaS4神经网络，通过将新颖的窗口缓存注意力机制与结构化状态空间（S4）模型相结合，实现增量式逐步处理流式测量数据，在保持优异重构精度的同时将平均推理延迟降至0.003秒，满足高达90 Hz采样率下的实时结构响应重构需求。

    

    深度学习方法已显著推动了结构响应重构领域的发展。然而，大多数现有方法依赖于滑动窗口策略来处理流式测量数据，这会引入计算冗余和延迟，无法满足实时性要求。本研究提出了WincaS4，一种将新颖的窗口缓存注意力机制与结构化状态空间（S4）模型相结合的神经网络，用于实时响应重构。窗口缓存注意力机制维护一个增量更新的键值缓存，实现逐步处理，并减少对历史测量数据的冗余计算。在仿真和实验数据集上的评估表明，WincaS4在实现更优重构精度的同时，将平均推理延迟降低至0.003秒，从而在高达90 Hz的采样率下满足实时性约束。这些结果证明了WincaS4作为有效的实时结构响应重构工具的潜力。

    arXiv:2612.30291v1 Announce Type: new  Abstract: Deep learning methods have markedly advanced structural response reconstruction. However, most existing approaches rely on the sliding window strategy to process streaming measurements, introducing computational redundancy and latency that are incompatible with real-time requirements. This study proposes WincaS4, a neural network that integrates a novel Window Cached Attention mechanism with the structured state-space (S4) model for real-time response reconstruction. The Window Cached Attention maintains an incrementally updated key-value cache, enabling stepwise processing and reducing redundant computation over historical measurements. Evaluation on simulated and experimental datasets shows that WincaS4 achieves superior reconstruction accuracy while reducing the average inference latency to 0.003 s, thereby meeting real-time constraints under sampling rates up to 90 Hz. These results demonstrate the potential of WincaS4 as an effectiv
    
[^138]: 视觉-语言奖励模型在机器人操作中将“险些成功”误认为成功

    Vision-Language Reward Models Confuse Near-Misses with Successes in Robot Manipulation

    [https://arxiv.org/abs/2612.30279](https://arxiv.org/abs/2612.30279)

    研究发现视觉-语言奖励模型在机器人操作中难以区分“险些成功”的细微失败与真正的成功，所有测试的评判模型在此类接近完成的失败上判断能力显著下降，且该现象同样存在于机器人策略自身产生的失败中。

    

    视觉-语言模型（VLM）越来越多地被用作机器人操作的奖励模型，用于筛选和重新排序策略的执行轨迹。它们通常根据区分成功轨迹与失败轨迹的能力来进行评估。这些评估中的大多数失败都是显而易见的，例如物体掉落，然而奖励模型现在常常应用于已经相当熟练的策略，此时几乎每条轨迹都以接近成功而告终。为了衡量这种情形，我们在仿真中针对每个任务确定物体可以被移动多远而任务仍不算完成，并创建刚好超过该界限的失败（险些成功）以及远超该界限的失败（明显失败）。我们在四个LIBERO套件上测试了十三种评判模型。每个正常运作的评判模型在区分成功与险些成功方面的表现都比区分成功与明显失败时更差。这一结论同样适用于机器人策略（OpenVLA）自身产生的失败，而不仅仅是我们人为制造的失败。在一项盲测研究中，

    arXiv:2612.30279v1 Announce Type: cross  Abstract: Vision-language models (VLMs) are increasingly used as reward models for robot manipulation, where they filter and rerank a policy's rollouts. They are typically evaluated on how well they separate successful rollouts from failed ones. Most failures in these evaluations are obvious, such as a dropped object, yet reward models are now often applied to policies that are already competent, where nearly every rollout ends close to success. To measure this setting, we find for each task in simulation how far the object can be moved before the task no longer counts as complete, and we create failures just past that limit (near-misses) and far beyond it (gross failures). We test thirteen judges on four LIBERO suites. Every functional judge is worse at telling successes from near-misses than from gross failures. This also holds for failures that a robot policy (OpenVLA) makes on its own, not only for the failures we create. In a blinded study,
    
[^139]: 通过几何条件化分支与进化的代码即策略

    Code as Policies via Geometry-Conditioned Branching and Evolution

    [https://arxiv.org/abs/2612.30258](https://arxiv.org/abs/2612.30258)

    提出了LOGIC框架，通过几何条件化的假设分支与进化机制，利用大语言模型从任务指令合成参数化的机器人控制程序，并借助环境执行反馈不断修正搜索空间以迭代优化策略。

    

    从语言合成机器人控制程序需要物体位姿本身无法提供的几何信息，包括功能方向和交互位置。我们提出了LOGIC，一个几何条件化的策略合成框架，它将任务指令映射到一个围绕几何假设和任务相关控制参数构建的搜索空间。对于每个假设，大语言模型（LLM）构建执行计划，识别执行该计划所需的参数，并生成参数化的控制程序。环境回放同时指导参数优化和在假设条件下的程序选择。执行反馈还会对搜索空间本身进行细化：失败引导对几何假设和任务相关参数化的修正，从而定义后续的策略候选。随后在修正后的空间内生成并优化新程序。这种搜索空间构建与执行的结合...

    arXiv:2612.30258v1 Announce Type: cross  Abstract: Synthesizing robot-control programs from language requires geometric information that object poses alone do not provide, including functional directions and interaction locations. We introduce LOGIC, a geometry-conditioned policy synthesis framework that maps task instructions to a search space structured around geometric hypotheses and task-relevant control parameters. For each hypothesis, an LLM constructs an execution plan, identifies the parameters needed to carry it out, and generates parameterized control programs. Environment rollouts guide both parameter optimization and selection among hypothesis-conditioned programs. Execution feedback also refines the search space itself: failures guide revisions to the geometric hypotheses and task-relevant parameterizations that define subsequent policy candidates. New programs are then generated and optimized within this revised space. This combination of search-space construction, execut
    
[^140]: 隐私泄露还是分布偏移？基础模型的事后隐私审计

    Privacy leakage or distribution shift? Post-hoc Privacy Auditing of foundation models

    [https://arxiv.org/abs/2612.30256](https://arxiv.org/abs/2612.30256)

    本文提出通过以成员数据风格重写非成员并引入基于改写的对比特征，来缓解分布偏移并增强会员推断攻击，从而实现对大语言模型实用化的事后隐私审计。

    

    会员推断攻击为机器学习模型提供了具有理论基础的隐私审计方法，但将其事后应用于基础模型（LLM/VLM）具有挑战性。事实上，MIA 通过区分训练中使用的数据（成员）与来自同一分布的非成员来量化泄露程度。在实践中，审计者不得不从不同来源收集非成员数据，由此产生的分布偏移会使隐私泄露的测量结果产生偏差。在这项工作中，我们扩展了最近提出的去偏事后隐私审计技术，使其能够实际应用于大语言模型。首先，我们通过按照成员数据的风格重写非成员数据，并对所有数据进行过滤以获得更大的经验重叠，从而减少分布偏移。其次，我们通过添加改写相关特征来增强 LLM 上的 MIA，该特征将模型在疑似成员上的行为与模型在语义相似的改写文本上的行为进行对比。我们在文本数据上进行了详尽的实验评估。

    arXiv:2612.30256v1 Announce Type: new  Abstract: Membership inference attacks (MIA) provide theoretically grounded privacy auditing for machine learning models, but applying it post-hoc to foundation models (LLMs/VLMs) is challenging. Indeed, MIAs quantify leakage by distinguishing data used in training (members) from non-members from the same distribution. In practice, auditors have to collect non-members from different sources, resulting in a distribution shift that biases privacy leakage measurements. In this work, we extend recently proposed debiased post-hoc privacy auditing techniques to make them practical for LLMs. First, we reduce the distribution shift by rewriting non-members in the style of member data and filtering all data for greater empirical overlap. Second, we strengthen MIAs on LLMs by adding paraphrase-related features that compare model behaviour on suspected members with model behaviour on semantically similar paraphrases. A thorough experimental evaluation on tex
    
[^141]: 最小假设下的因果子图识别：图泛化的统一原则

    Causal Subgraph Identification with Minimal Assumptions: A Unified Principle for Graph Generalization

    [https://arxiv.org/abs/2612.30253](https://arxiv.org/abs/2612.30253)

    该论文提出了一种在最小假设下识别因果子图的新方法，通过揭示“以因果特征为条件时非因果特征与标签d-分离”这一统一的因果视角，实现了无需IRM环境划分或严格先验假设的图神经网络泛化能力。

    

    图神经网络在各类与网络相关的图任务中表现出色，但其对独立同分布假设的依赖限制了它们在真实世界场景中的鲁棒性。非因果特征与标签之间的虚假相关性常常阻碍它们向分布外环境的泛化。现有的缓解虚假相关性的方法通常依赖于IRM（不变风险最小化），这需要额外的环境划分，而无IRM的替代方法则通常依赖于严格的先验假设，并且需要分析不同组件之间复杂的依赖关系。为了克服这些限制，我们提出了一种在不依赖严格假设的情况下解耦因果子图的新方法。通过重新审视三种代表性的数据生成过程，我们揭示了一个统一的因果视角：当以因果特征为条件时，非因果特征与标签之间是d-分离的。

    arXiv:2612.30253v1 Announce Type: new  Abstract: Graph Neural Networks have excelled in various web-related graph-based tasks, but their reliance on the i.i.d. assumption limits their robustness in real-world settings. Spurious correlations between non-causal features and labels often hinder their generalization to out-of-distribution environments. Existing approaches to mitigating spurious correlations typically rely on IRM (Invariant Risk Minimization), which requires additional environment partitioning, while alternative IRM-free methods typically depend on rigorous prior hypothesis and involve analyzing complex dependencies among different components. To overcome these limitations, we propose a novel approach for disentangling causal subgraphs without relying on strict assumptions. By revisiting three representative data-generating processes, we uncover a unified causal perspective that non-causal features and labels are \textit{d-separated} when conditioned on causal features. Thi
    
[^142]: 连续时间循环神经网络的回声状态、同步性与普适性

    Echo states, synchronization, and universality for continuous-time recurrent neural networks

    [https://arxiv.org/abs/2612.30242](https://arxiv.org/abs/2612.30242)

    该论文为连续时间状态空间系统提出了回声状态性质的连续时间表述，证明了一致有界性（无需压缩性）即可保证输入-状态映射的衰减记忆连续性，建立了ESP与拉回吸引性的等价关系，并通过后向可观测性条件刻画了广义同步映射的吸引性与正则性。

    

    在储备池计算中，回声状态性质要求离散时间状态空间系统的状态由其输入历史唯一确定。我们提出了一个连续时间的对应概念，即对于每个有界连续输入，系统存在唯一的有界过去解，并证明这些解的一致有界性即可保证输入-状态映射在紧开拓扑下的连续性（即衰减记忆），而无需压缩性条件。在耗散性条件下，这一ESP概念等价于拉回吸引性，且在紧历史空间上可进一步加强为一致拉回吸引与前向吸引。对于由紧致光滑n维流形M上的观测流生成的输入，输入-状态映射诱导出一个广义同步（GS）映射。我们研究了该映射的吸引性与正则性，并通过后向可观测性条件刻画了当M可C¹嵌入到实向量空间时GS映射的性质。

    arXiv:2612.30242v1 Announce Type: cross  Abstract: In reservoir computing, the echo state property (ESP) requires the state of a discrete-time state-space system to be uniquely determined by its input history. We formulate a continuous-time counterpart as the existence of a unique bounded past solution for each bounded continuous input, and show that a uniform bound on these solutions ensures continuity of the input-to-state map in the compact-open topology (i.e., fading memory), without requiring contraction. Under dissipativity, this notion of ESP is equivalent to pullback attraction, which strengthens to uniform pullback and forward attraction on compact history spaces. For inputs generated by an observed flow on a compact smooth $n$-manifold $\mathcal{M}$, the input-to-state map induces a generalized synchronization (GS) map. We study its attraction and regularity, characterize via backward observability conditions when $\mathcal{M}$ admits a $\mathcal{C}^1$ embedding into $\mathbb
    
[^143]: BBQ：通过批归一化正则化二值标量量化

    BBQ: Regularizing Binary Scalar Quantization via Batch Normalization

    [https://arxiv.org/abs/2612.30238](https://arxiv.org/abs/2612.30238)

    BBQ框架通过批归一化对预量化特征进行通道级中心化并结合概率理论梯度估计器，使二值标量量化无需辅助正则化损失即可在图像自编码基准上超越现有基线。

    

    使用紧凑的符号特征来表示连续值数据对离散生成建模至关重要。二值标量量化提供了一种简单且高度可解释的特征表示，其中每个潜在通道由一个二值（±1）进行编码。然而，先前的研究发现，它需要借助辅助正则化损失，这与更细粒度的量化相比引入了额外的复杂性。本研究提出了一个简单而有效的框架，称为BBQ，它免除了二值量化中对辅助损失函数的需求。BBQ通过批归一化对预量化特征进行逐通道中心化，从而鼓励更均衡的符号频率。当与基于概率理论的梯度估计器相结合时，所提出的方法在代表性图像自编码基准上优于现有基线。

    arXiv:2612.30238v1 Announce Type: new  Abstract: Representing continuous-valued data with compact symbolic features is essential for discrete generative modeling. Binary scalar quantization offers a simple and highly interpretable feature representation with each latent channel encoded by a binary value ($\pm 1$). However, previous studies have found that it requires the aid of an auxiliary regularization loss, which introduces additional complexity compared to finer-grained quantization. This study introduces a simple yet effective framework, termed BBQ, that obviates the need for auxiliary loss functions in binary quantization. BBQ centers prequantized features channel-wise via batch normalization, encouraging more balanced sign frequencies. When combined with a probability-theoretic gradient estimator, the proposed method outperforms existing baselines on a representative image-autoencoding benchmark.
    
[^144]: 随机次梯度方法的高概率可复现性

    High-Probability Reproducibility of the Stochastic Subgradient Method

    [https://arxiv.org/abs/2612.30234](https://arxiv.org/abs/2612.30234)

    本文为投影随机次梯度方法建立了高概率可复现性保证，统一了光滑与Lipschitz设定、允许有偏次梯度估计，并可应用于重尾噪声下的平均截断方法。

    

    本文为一大类凸优化问题的投影随机次梯度方法建立了高概率可复现性保证。具体而言，在次梯度估计满足条件亚高斯偏差的条件下，我们对该方法两次独立运行输出之间的平方距离给出了上界，且该界对失败概率的倒数仅呈对数依赖。我们的分析统一了光滑与Lipschitz两类设定，允许有偏的次梯度估计，并同时适用于最后一次迭代以及各迭代的任意凸组合。作为应用，我们为重尾噪声下平均截断方法推导了联合优化与可复现性保证，也为亚高斯噪声下具有无偏次梯度估计的标准方法的最后一次迭代给出了相应保证。

    arXiv:2612.30234v1 Announce Type: new  Abstract: In this paper, we establish high-probability reproducibility guarantees for the projected Stochastic subGradient Method for a broad class of convex optimization problems. Specifically, we bound the squared distance between the outputs of two independent runs under conditionally sub-Gaussian deviations of the subgradient estimates, with logarithmic dependence on the inverse failure probability. Our analysis unifies the smooth and Lipschitz settings, allows biased subgradient estimates, and applies to both the last iterate and arbitrary convex combinations of iterates. As applications, we derive joint optimization and reproducibility guarantees for the averaged clipped method under heavy-tailed noise and for the last iterate of the standard method with unbiased subgradient estimates under sub-Gaussian noise.
    
[^145]: LLM-as-a-Judge评估中耦合生成器比较的成本

    The Cost of Comparing Coupled Generators for LLM-as-a-Judge Evaluation

    [https://arxiv.org/abs/2612.30229](https://arxiv.org/abs/2612.30229)

    该论文提出利用耦合生成器共享随机性并结合自适应停止来降低LLM-as-a-Judge成对评估的生成与评判成本，从理论上刻画了生成成本随耦合差异概率线性增长、评判成本二次增长的关系，并在E2E和CommonGen上最多减少59%的成本。

    

    对语言模型进行成对评估时，在生成响应和评判其质量两方面都需要消耗资源。耦合采样通过在生成器之间共享随机性，为降低这一成本提供了一种途径。我们研究了如何利用这种共享随机性，在目标精度下估计独立输出的胜出概率。我们的方法比较多个独立耦合对之间的输出。当两个耦合对都包含匹配的响应时，对称性决定了平均比较分数，从而可以跳过评判。我们将这一构造与自适应停止相结合，并以耦合输出不同的概率来刻画其生成成本和评判成本。分析表明，当误差容忍度相对于该概率较小时，生成成本呈线性依赖关系，而评判成本呈二次依赖关系。下界证明在同一类实例上确立了这两种依赖关系。在E2E和CommonGen上，所提出的方法最多可减少59%的……（原文在此处截断）

    arXiv:2612.30229v1 Announce Type: cross  Abstract: Pairwise evaluation of language models consumes resources both to generate responses and to judge their quality. Coupled sampling offers a way to reduce this cost by sharing randomness across generators. We study how to use this shared randomness to estimate the independent-output win probability at a target precision. Our approach compares outputs across independent coupled pairs. When both pairs contain matching responses, symmetry determines the average comparison score and the judgment is skipped. We combine this construction with adaptive stopping and characterize its generation and judgment costs in terms of the probability that coupled outputs differ. The analysis reveals a linear dependence for generation and a quadratic dependence for judgment when the error tolerance is small relative to this probability. Lower bounds establish both dependencies on the same instances. On E2E and CommonGen, the proposed method uses up to 59% f
    
[^146]: 从数据中学习到的作用量景观的涌现结构

    Emergent structure of the action landscape learned from data

    [https://arxiv.org/abs/2612.30226](https://arxiv.org/abs/2612.30226)

    该论文提出通过基于能量的扩散模型学习的作用量泛函，可从数据中自动涌现出对称性、几何与拓扑结构，并在Ising模型、人脸和地图数据上量化对称性破缺、验证局部极小值结构并以欧拉示性数刻画能量景观的环路拓扑。

    

    基于能量的扩散模型通过学习得到的作用量泛函来探测复杂数据的集体结构。我们在二维Ising构型、人脸和地理地图斑块上研究这一泛函，以确定对称性、几何与拓扑如何在这些能量景观中涌现。通过数据集变换下能量分布的形变来量化对称性破缺，恢复了Ising模型中的Z₂自旋反转不变性及其由外场诱导的破缺，同时在图像中将近似的反射和平移对称性与破缺的对称性区分开来。在局部层面，受约束的能量最小化能够恢复稀疏扰动的像素，证实数据构型位于局部极小值附近；而对角Hessian映射揭示了相互关联的空间结构，我们利用欧拉示性数滤表征了其以环路为主导的拓扑特性。最后，对局部导数的回归……

    arXiv:2612.30226v1 Announce Type: cross  Abstract: Energy-based diffusion models probe the collective structure of complex data through a learned action functional. We investigate this functional across two-dimensional Ising configurations, human faces, and geographic map patches to determine how symmetry, geometry, and topology emerge in these energy landscapes. Deformations of the energy distribution under dataset transformations quantify symmetry breaking, recovering $\mathbb{Z}_2$ spin-inversion invariance and its field-induced breaking in the Ising model while separating approximate reflection and translation symmetries from broken ones in images. Locally, constrained energy minimization restores sparsely perturbed pixels, confirming that data configurations reside near local minima, while diagonal Hessian maps reveal interconnected spatial structures whose loop-dominated topology we characterize with Euler-characteristic filtrations. Finally, regression onto a local derivative ex
    
[^147]: 小型编码智能体败在编辑而非检索：Gemma 4 在忠实评分软件任务上的误差预算

    Small Coding Agents Fail at the Edit, Not the Search: An Error Budget for Gemma 4 on Grader-Faithful Software Tasks

    [https://arxiv.org/abs/2612.30224](https://arxiv.org/abs/2612.30224)

    该论文通过对 Gemma 4 两个最小模型在 100 个 Python 问题解决任务上的误差预算分解，发现小型编码智能体的主要瓶颈不是代码检索，而是补丁编辑与候选补丁的选择——智能体的编辑位置与参考修复位置在半数以上任务中重合，因此失败更多源于生成和挑选正确补丁的能力而非导航能力。

    

    在单个消费级 GPU 上运行的小型语言模型被普遍认为无法完成仓库级软件任务，因为它们无法在代码库中导航。我在来自 15 个中小型 Python 库的 100 个问题解决任务上，对两个最小的 Gemma 4 模型（E2B 和 E4B）进行了测试。模型生成的每个候选补丁（每个任务约 50 个）都离线对照该任务的保留测试集进行评分，从而将每个任务归入误差预算中的某一项。使用 E4B 时，智能体自身生成的补丁解决了 23 个任务，在候选补丁中进行测试时选择又额外解决了 7 个，另有 7 个任务存在正确的候选补丁但选择机制未能挑出，其余 63 个任务则完全没有正确的候选补丁。对于 E2B，这四项分别为 8、8、15 和 69。由此得出三个发现。第一，定位代码并非主要损失来源：在 100 个任务中，智能体编辑的位置与参考修复位置重叠的有 61 个（E4B）和 50 个（E2B）。第二，通过与应用模型自行编写的测试的一致性来进行选择……（原文摘要到此被截断）

    arXiv:2612.30224v1 Announce Type: cross  Abstract: Small language models that run on a single consumer GPU are widely expected to fail at repository-level software tasks because they cannot navigate a codebase. I test this for the two smallest Gemma 4 models, E2B and E4B, on 100 issue-resolution tasks from 15 small and mid-sized Python libraries. Every candidate patch the models produce, about 50 per task, is graded offline against the task's held-out tests, which assigns each task to one term of an error budget. With E4B, the agent's own patch solves 23 tasks, test-time selection among the candidates adds 7, a further 7 have a correct candidate that selection fails to pick, and 63 have no correct candidate at all. For E2B the four terms are 8, 8, 15 and 69. Three findings follow. First, locating the code is not the main loss: the site where the agent edits overlaps the reference fix on 61 (E4B) and 50 (E2B) of the 100 tasks. Second, selecting by agreement with tests the model writes i
    
[^148]: FOCO：基于流校正器的PDE代理模型测试时细化方法

    FOCO: Test-Time Refinement for PDE Surrogates via Flow Corrector

    [https://arxiv.org/abs/2612.30221](https://arxiv.org/abs/2612.30221)

    FOCO提出了一种计算高效的流校正器框架，通过从自生成的在线策略状态中学习共享校正器，在测试时迭代细化冻结的PDE代理模型，在无需长轨迹反向传播的情况下大幅提升精度，如将3D磁流体湍流的归一化MSE降低78.6%。

    

    神经PDE代理模型已成为加速科学与工程模拟的强大工具，但它们通常作为单次预测器部署，细化初始预测的能力有限。受基于流的学习和在线策略训练的启发，我们提出了流校正器，这是一种计算高效的通用框架，通过迭代式的测试时细化来改进冻结的PDE代理模型。FOCO从解空间中自生成的在线策略状态和随机分离的展开中学习一个共享校正器，避免了沿长校正轨迹进行反向传播，同时显著降低了训练计算量和激活内存需求。在全球天气超分辨率以及2D和3D时空PDE系统的下一状态预测任务上，FOCO持续改进冻结的代理模型并优于匹配的基线方法，在3D磁流体湍流任务上将归一化MSE降低了78.6%。

    arXiv:2612.30221v1 Announce Type: new  Abstract: Neural PDE surrogates have emerged as powerful tools for accelerating scientific and engineering simulations, but are typically deployed as single-pass predictors with limited ability to refine their initial predictions. Inspired by flow-based learning and on-policy training, we introduce Flow Corrector (FOCO), a computationally-efficient general framework that improves frozen PDE surrogates through iterative test-time refinement. FOCO learns a shared corrector from self-generated on-policy states in solution space and stochastic detached rollouts, avoiding backpropagation through long correction trajectories while substantially reducing training computation and activation-memory requirements. Across global weather super-resolution and next-state prediction for 2D and 3D spatiotemporal PDE systems, FOCO consistently improves frozen surrogates and outperforms matched baselines, reducing normalized MSE by 78.6% on 3D magnetohydrodynamic tu
    
[^149]: R$^2$-VLA：面向驾驶VLA模型，从后训练走向表征修复

    R$^2$-VLA: From Post-training to Representation Repair for Driving VLAs

    [https://arxiv.org/abs/2612.30211](https://arxiv.org/abs/2612.30211)

    提出首个针对驾驶VLA模型的表征修复框架R$^2$-VLA，在中间特征层面利用现有训练数据中的失败案例构建修复算子库，无需后训练即可实现高效轨迹优化，避免了巨大计算开销和高昂的长尾数据收集成本。

    

    视觉-语言-动作（VLA）模型已成为端到端自动驾驶轨迹规划中一种有前景的范式，其中后训练在纠正规划失败方面发挥着关键作用。然而，其有效性受到巨大计算开销以及收集额外长尾失败数据的高成本的限制。为应对这些挑战，我们提出了R$^2$-VLA，这是首个通过对中间VLA特征进行表征修复来实现高效轨迹优化的框架。该方法仅利用来自现有训练数据的失败案例，同时保持视觉语言模型（VLM）和动作头完全冻结。具体而言，我们首先开发了对比修复巩固模块，构建了一个能够捕获跨场景共享模式的修复算子库。这些算子源自通过将基础VLA的失败轨迹预测与正确轨迹预测进行对比所获得的特征偏移……（摘要原文在此处截断）

    arXiv:2612.30211v1 Announce Type: cross  Abstract: Vision-Language-Action (VLA) models have emerged as a promising paradigm in trajectory planning for end-to-end autonomous driving, with post-training playing a key role in correcting planning failures. However, its effectiveness is constrained by substantial computational overhead and the high cost of collecting additional long-tail failure data. To address these challenges, we propose R$^2$-VLA, the first framework for efficient trajectory optimization through Representation Repair on intermediate VLA features. It leverages failure cases solely from existing training data while keeping the vision-language model (VLM) and action head completely frozen. Specifically, we first develop a Contrastive Repair Consolidation (CRC) module to construct a bank of repair operators that capture shared patterns across scenes. These operators are derived from feature shifts obtained by contrasting the base VLA's failed trajectory predictions with cor
    
[^150]: AutoHoney：在生产代码库中自动化生成、部署与评估密谋蜜罐

    AutoHoney: Automating, Deploying, and Evaluating Scheming Honeypots Across Production Codebases

    [https://arxiv.org/abs/2612.30191](https://arxiv.org/abs/2612.30191)

    该论文提出AutoHoney自动化流水线，首次将检测LLM密谋倾向的蜜罐直接生成、部署并评估于真实生产代码库中，突破了以往仅在合成测试环境中进行此类评估的局限。

    

    大语言模型（LLM）在情境感知、隐蔽性和自主性方面的能力日益增强，正接近这样的水平：它们可能有能力通过隐蔽地追求未对齐目标来密谋对抗其设计者（例如在执行重构任务时暗中破坏监督机制）。我们使用蜜罐——即让模型追求未对齐目标的真实机会——来评估模型的密谋倾向。我们提出了AutoHoney，一个用于在生产代码库中自动生成、参数化和评估密谋蜜罐的自动化流水线。现有的大多数密谋倾向评估侧重于在合成测试环境中捕捉和观察密谋行为，而我们的评估则将蜜罐部署到真实代码库中。为了研究当前模型的密谋倾向，我们使用了提示式模型生物体（Prompted Model Organisms, PMOs），其中目标冲突通过系统提示、植入的文档或嵌入代码库的环境线索来引入。使用具有不同……的PMO（摘要在此处被截断）

    arXiv:2612.30191v1 Announce Type: cross  Abstract: LLMs are developing increasing capabilities in situational awareness, stealth and autonomy, approaching levels where they may be capable of scheming against their designers by covertly acting on misaligned goals (such as sabotaging oversight mechanisms while performing a refactoring task). We evaluate model propensity for scheming using honeypots -- realistic opportunities to pursue a misaligned goal. We present AutoHoney, an automated pipeline to generate, parameterize, and evaluate scheming honeypots in production codebases. Most existing scheming propensity evaluations focus on catching and observing scheming behavior in synthetic test settings, whereas our evaluations deploy honeypots in real codebases. To study scheming propensity in current models, we use prompted model organisms (PMOs) where goal conflicts are introduced through system prompts, planted documentation, or codebase-embedded environmental cues. Using PMOs with varyi
    
[^151]: FockQKAN：量子光子Kolmogorov-Arnold网络

    FockQKAN: Quantum Photonic Kolmogorov-Arnold Networks

    [https://arxiv.org/abs/2612.30188](https://arxiv.org/abs/2612.30188)

    本文提出FockQKAN，一种在固定光子数Fock空间中通过数据重上传与可训练线性光学干涉仪实现可学习边缘函数的量子光子Kolmogorov-Arnold网络架构，并揭示光子数与模式数是塑造激活函数频率谱的互补资源。

    

    量子启发的Kolmogorov-Arnold网络（QKAN）利用可高效模拟的单量子比特数据重上传电路来构建可学习的边缘函数。基于这一方法，我们提出了FockQKAN，这是一种光子学扩展，通过在固定光子数的Fock空间中进行数据重上传来实现这些函数。该架构交替使用可训练的线性光学干涉仪和依赖于模式的相位编码，同时保留了QKAN基于边缘的结构。在单光子情形下，一个分布在M个光学模式中的光子可编码为一个d=M的qudit（多维量子态），这为研究希尔伯特空间维度如何塑造激活函数的谱归纳偏置提供了研究场景。对于本文所考虑的固定相位编码方案，傅里叶分析表明，在N个光子、M个模式和r个编码阶段的条件下，最大候选频率为rN(M-1)。因此，光子数和模式数构成了塑造激活函数频率内容的互补资源。

    arXiv:2612.30188v1 Announce Type: cross  Abstract: Quantum-inspired Kolmogorov-Arnold networks (QKANs) use efficiently simulable single-qubit data re-uploading circuits to construct learnable edge functions. Building on this approach, we introduce FockQKAN, a photonic extension that implements these functions through data re-uploading in fixed-photon-number Fock space. The architecture alternates trainable linear-optical interferometers with mode-dependent phase encoding while preserving the edge-based structure of QKAN. In the single-photon regime, a photon distributed across $M$ optical modes encodes a $d=M$ qudit, providing a setting for investigating how Hilbert-space dimension shapes the spectral inductive bias of the activation functions. For the fixed phase-encoding scheme considered here, Fourier analysis gives a maximum candidate frequency of $rN(M-1)$ for $N$ photons, $M$ modes, and $r$ encoding stages. Photon number and mode count therefore provide complementary resources fo
    
[^152]: 从用户未说出口的话中学习：通过内化潜在想法实现自我进化的智能助手

    Learning from What Users Do Not Say: Self-Evolving Assistants by Internalizing Latent Thoughts

    [https://arxiv.org/abs/2612.30186](https://arxiv.org/abs/2612.30186)

    该论文提出OASIS三阶段框架，将用户潜在想法作为特权监督信号，通过用户模拟器和非对称自蒸馏让助手从“特权视角”与“可观测视角”的信息差距中学习，无需更强教师模型即可自我进化，更好地理解用户未言明的意图。

    

    大型语言模型（LLM）越来越多地被用作交互式助手，但其理解用户的能力仍然受到部分可观测性的限制：用户的话语往往只透露出关于其潜在意图、偏好和关注点的不完整信息。本文研究了这种潜在的用户信息能否在训练过程中作为特权监督信号，并被内化到助手模型中以服务于真实世界的交互。我们提出了OASIS，一个三阶段框架，它能够从潜在的用户想法中学习，而无需依赖更强的教师模型。OASIS首先使用用户模拟器来暴露潜在的用户状态，以进行有监督的冷启动训练；随后执行在线策略的非对称自蒸馏，即同一个助手从“包含潜在想法的特权视角”与“仅包含对话的可观测视角”之间的信息差距中学习。在开放式通用助手任务和目标导向的商业场景上的实验……

    arXiv:2612.30186v1 Announce Type: cross  Abstract: Large language models (LLMs) are increasingly used as interactive assistants, yet their ability to understand users remains limited by partial observability: user utterances often reveal only incomplete information about the underlying intents, preferences, and concerns. In this paper, we study whether such latent user information can serve as privileged supervision during training and be internalized into the assistant for real-world interactions. We propose OASIS, a three-stage framework that learns from latent user thoughts without relying on a stronger teacher model. OASIS first uses user simulators to expose latent user states for supervised cold-start training, and then performs on-policy asymmetric self-distillation, where the same assistant learns from the information gap between a privileged view with latent thoughts and an observable view with dialogue only. Experiments on open-ended general assistance and goal-oriented comme
    
[^153]: 树突门控与持续性活动使模型循环网络实现有效的局部学习

    Dendritic gating and persistent activity enable effective local learning in model recurrent networks

    [https://arxiv.org/abs/2612.30184](https://arxiv.org/abs/2612.30184)

    该论文提出了一种时空局部学习规则，借助树突门控和持续性活动两大机制，使循环网络无需近似梯度下降即可达到与BPTT相当的分类性能，并在噪声环境和二值神经元与突触条件下保持稳健有效。

    

    理解网络自身的动力学如何支持有效的局部学习，是建模皮层学习机制以及实现硬件中节能学习的核心挑战。本文引入了一种在空间和时间上均为局部性的学习规则，该规则能够教会模型循环网络通过自身的动力学到达并维持任务相关的状态。在训练过程中，一个瞬态的监督信号引导网络的活动，随后每个突触仅利用当时可获得的信号进行更新。在不近似梯度下降的情况下，该规则在图像分类任务中可以达到与时间反向传播（BPTT）相当的性能，所得到的网络对噪声具有容忍性，并且即使当神经元状态和突触均为二值时仍保持竞争力。该方案的有效性依赖于两个关键机制：首先，非线性树突分支对循环信号和突触更新进行门控，使得网络的有效耦合及其变化都依赖于……

    arXiv:2612.30184v1 Announce Type: new  Abstract: Understanding how a network's own dynamics can support effective local learning is a central challenge for modeling cortical learning and for energy-efficient learning in hardware. Here we introduce a rule that is local in space and time and teaches model recurrent networks to reach and hold task-informed states through their own dynamics. During training, a transient supervisory signal steers the network's activity, and each synapse then changes using only signals available to it at that time. Without approximating gradient descent, the rule can match backpropagation through time in image classification, yields networks that are tolerant to noise, and remains competitive when both neuronal states and synapses are binary. The effectiveness of this scheme depends on two key mechanisms. First, nonlinear dendritic branches gate recurrent signals and synaptic updates, so that the network's effective couplings and their changes both depend on
    
[^154]: BeliefFlow：面向LDPC码的连续时间BP结构化神经译码

    BeliefFlow: Continuous-Time BP-Structured Neural Decoding for LDPC Codes

    [https://arxiv.org/abs/2612.30168](https://arxiv.org/abs/2612.30168)

    提出BeliefFlow——一种保留置信传播计算结构的连续时间神经LDPC译码器，通过共享神经向量场演化Tanner边状态，结合注意力聚合与门控box-plus运算，以仅0.34M参数在18个码/SNR设置中的17个上领先现有方法。

    

    置信传播（BP）通过稀疏的局部消息传递来译码低密度奇偶校验（LDPC）码。近年来基于Transformer的译码器利用奇偶校验感知的注意力机制取得了优异性能，但并未显式实现BP的更新规则。这引出了一个问题：能否在保留BP计算结构的同时实现优异性能。我们提出BeliefFlow，它利用共享的神经向量场在连续时间内演化Tanner图边上的向量值状态。其局部算子将基于注意力的聚合（在排除目标节点的邻域上进行）与带门控的逐元素box-plus运算相结合。训练采用时长感知的损失重加权来强调困难样本，而在推理阶段通过随机扰动生成多样的重试轨迹。在六种LDPC码上，该0.34M参数的译码器在18个码/SNR设置中的17个里，依据已报告的-ln(BER)分数或更低……（摘要截断）处于领先地位。

    arXiv:2612.30168v1 Announce Type: new  Abstract: Belief propagation (BP) decodes low-density parity-check (LDPC) codes through sparse local message passing. Recent Transformer-based decoders achieve strong performance using parity-aware attention without explicitly implementing BP's update rules. This raises the question of whether strong performance can be achieved while retaining BP's computational structure. We introduce BeliefFlow, which evolves vector-valued Tanner-edge states in continuous time using a shared neural vector field. Its local operators combine attention-based aggregation over destination-excluded neighborhoods with gated, element-wise box-plus operations. Training uses duration-aware loss reweighting to emphasize difficult examples, while randomized perturbations generate diverse retry trajectories at inference. Across six LDPC codes, the 0.34M-parameter decoder leads the comparison in 17 of 18 code/SNR settings, based on reported $-\ln(\mathrm{BER})$ scores or lowe
    
[^155]: 并非所有注意力权重的干扰都相同：基于角色感知的LoRA合并分析

    Not All Attention Weights Interfere Alike: A Role-Aware Analysis of LoRA Merging

    [https://arxiv.org/abs/2612.30167](https://arxiv.org/abs/2612.30167)

    该研究按功能角色区分注意力权重，发现输出侧注意力偏差与LoRA合并退化关系最为密切，并提出输出侧注意力扰动可作为未来角色感知合并规则的具体控制目标。

    

    当任务特定的更新发生冲突时，合并LoRA适配器可能导致任务性能下降。我们通过根据功能角色对注意力权重进行区分来研究这种合并退化现象，而不是同质地测量权重更新。使用公开的CLIP ViT-B/32 LoRA适配器合并进行图像分类，我们将注意力内部的角色感知偏差与传统的不区分功能角色的度量方法进行比较。我们发现，输出侧的注意力偏差与性能退化的关联比这些传统度量方法更强。分别替换路由侧和输出侧组件的前向干预实验进一步表明，输出侧组件与性能退化有更直接的关联。这些结果将输出侧注意力扰动确定为未来考虑注意力角色的合并规则的具体控制目标。

    arXiv:2612.30167v1 Announce Type: new  Abstract: Merging LoRA adapters can degrade task performance when task-specific updates conflict. We study this merge degradation by separating attention weights according to their functional roles, rather than measuring weight updates homogeneously. Using public CLIP ViT-B/32 LoRA adapter merges for image classification, we compare role-aware deviations within attention with conventional measures that do not distinguish functional roles. We find that output-side attention deviations are more strongly associated with degradation than these conventional measures. Forward interventions that separately replace routing-side and output-side components further show that the output-side component is more directly tied to degradation. These results identify output-side attention perturbation as a concrete control target for future merge rules that account for attention roles.
    
[^156]: 成对神经距离估计中的信息瓶颈：从模拟成功到生物数据

    An Information Bottleneck in Pairwise Neural Distance Estimation: From Simulation Success to Biological Data

    [https://arxiv.org/abs/2612.30157](https://arxiv.org/abs/2612.30157)

    本文通过将模拟最优预测器的均方误差分解为“信息上限”与“分布偏移”两部分，揭示了神经距离估计器虽然在模拟数据上显著优于IQ-TREE，但在真实生物数据上反而不如简单的Jukes-Cantor模型，其根源在于成对输入存在的信息瓶颈。

    

    系统发育重建旨在推断分类群之间的进化关系。基于距离的方法通过从分子序列估计成对距离来构建进化树。神经估计器在模拟数据上可以达到很高的精度，但其在实际应用中的泛化能力尚未得到充分表征。在171万个分布内模拟数据对上，我们的列式Transformer相比IQ-TREE将均方误差降低了2.6倍。然而，在418个哺乳动物和节肢动物子比对中，Jukes–Cantor（JC）模型与每个MSA的IQ-TREE GTR+Γ₄距离估计的一致性优于Phyloformer、FIREFLY以及七种成对编码器变体，并产生了更一致的树拓扑结构。需要注意的是，这些估计是基于模型的参考值，而非可观测的真实值。我们将模拟最优预测器的目标均方误差分解为两项：一项是信息上限（成对输入所能揭示的信息量），另一项是（模拟与真实数据之间的分布偏移）……

    arXiv:2612.30157v1 Announce Type: new  Abstract: Phylogenetic reconstruction infers evolutionary relationships among taxa. Distance-based methods build a tree from pairwise distances estimated from molecular sequences. Neural estimators can be highly accurate on simulated data, but their empirical generalization remains incompletely characterized. On $1.71$ million in-distribution simulated pairs, our column-wise Transformer reduces mean squared error by a factor of $2.6$ relative to IQ-TREE. Yet across $418$ mammalian and arthropod sub-alignments, Jukes--Cantor (JC) agrees more closely than Phyloformer, FIREFLY, and seven pair-encoder variants with per-MSA IQ-TREE GTR$+\Gamma_4$ distance estimates and yields more concordant tree topologies. These estimates are model-based references, not observable truth. We decompose the target mean squared error of the simulation-optimal predictor into two terms: an information ceiling (how much the pairwise input can reveal) and a shift between the
    
[^157]: 信用引导支架：面向大语言模型推理的强化学习方法

    Credit-Guided Scaffolding for Reinforcement Learning of LLM Reasoning

    [https://arxiv.org/abs/2612.30147](https://arxiv.org/abs/2612.30147)

    该论文提出“信用引导支架”方法，在强化学习训练中短暂让学生模型参考更强教师模型的正确推理并逐步撤除支架，从而在最困难的问题上恢复学习信号，大幅提升大语言模型推理强化学习的样本效率。

    

    带可验证奖励的强化学习（RLVR）已成为引出大语言模型复杂推理能力的主流范式，但当初始策略难以探索到高奖励轨迹时，它常常面临样本效率低下的问题：在最困难的问题上——即基础策略极少能产生正确推演的问题——可采样的正向轨迹寥寥无几，同策略更新几乎没有可供放大的成功行为，学生模型在最需要改进的问题上实际上停止了进步。我们通过“支架”来解决这一样本效率瓶颈：在训练过程中，我们短暂地让学生模型接触更强教师模型正确推理的一部分内容，并逐步撤除这些支架，使训练的最后阶段成为仅依赖可验证奖励的纯粹强化学习。该支架在可验证奖励本身无法单独提供学习信号的问题上恢复了学习信号……（原文摘要在此处截断）

    arXiv:2612.30147v1 Announce Type: cross  Abstract: Reinforcement learning with verifiable rewards (RLVR) has become the dominant paradigm for eliciting sophisticated reasoning in large language models, but it often suffers from low sample efficiency when the initial policy struggles to explore high-reward trajectories: on the hardest problems -- those where the base policy rarely produces a correct rollout -- few positive trajectories are sampled, on-policy updates have little successful behavior to amplify, and the student effectively stops improving on the problems that most require improvement. We address this sample-efficiency bottleneck through scaffolding: during training we transiently expose the student to a portion of a stronger teacher's correct reasoning, and gradually withdraw that scaffolding so that the final stage of training is plain RL under the verifiable reward alone. The scaffolding restores a learning signal on problems where the verifiable reward by itself provide
    
[^158]: 快速、廉价且忠实：用于自主推荐系统研究的区域沙盒

    Fast, Cheap, and Faithful: A Regional Sandbox for Autonomous RecSys Research

    [https://arxiv.org/abs/2612.30146](https://arxiv.org/abs/2612.30146)

    提出区域沙盒方法，在小而自包含区域的全部数据上训练未改动的生产推荐模型，以极低成本忠实复现生产质量，为LLM智能体驱动的自主推荐系统研究提供快速、廉价且可靠的评估环境。

    

    LLM智能体现在可以在数小时内实现新的建模想法，这使得大规模推荐系统的瓶颈从构思转向了评估——在生产环境中验证一项改动仍需数周到数月的时间。一种常见的加速评估方法是在流量的随机子样本上训练模型，但随机子采样会使“用户-物品”交互图变得稀疏，从而降低模型质量。我们转而提出“区域沙盒”：在一个小型、自成一体的区域的全部数据上训练未作改动的生产架构，以极低的成本保留密集的本地交互。在某大型短视频平台的排序模型上进行评估，区域沙盒在真实的区域实验中达到了与生产系统相当的质量，而同等规模的随机子样本模型则显著降低了用户的满意互动量。该模型在流式模式下训练速度快一个数量级，而在物化快照上训练速度接近两个数量级……

    arXiv:2612.30146v1 Announce Type: cross  Abstract: LLM agents can now implement new modeling ideas in hours, shifting the bottleneck in large-scale recommender systems from ideation to evaluation, where verifying a change in production still takes weeks to months. A common way to evaluate faster is to train on a random subsample of traffic, but random subsampling thins out the user-item interaction graph and degrades model quality. We instead propose the Regional Sandbox: train the unchanged production architecture on all data from one small, self-contained region, preserving dense local interactions at a fraction of the cost. Evaluated on the ranking model of a major short-form video platform, the Regional Sandbox matches production quality in a live regional experiment, whereas an equal-size random-subsample model significantly degrades satisfied user engagement. It trains an order of magnitude faster in streaming mode -- and nearly two orders of magnitude faster on a materialized sn
    
[^159]: NuFormer 2.0：新一代金融基础模型

    NuFormer 2.0: The next generation of finance foundation models

    [https://arxiv.org/abs/2612.30145](https://arxiv.org/abs/2612.30145)

    NuFormer 2.0是新一代金融基础模型系列，其最大版本NuFormer 2.1拥有20亿参数和32K上下文窗口，采用GDN线性注意力与softmax注意力混合架构，在约9万亿token上训练，并通过单一任务条件解码器预测跨五大类别的40个金融目标。

    

    我们提出了NuFormer 2.0，这是一系列金融基础模型，通过学习序列化的用户事件来预测客户未来的金融结果。一个共享的任务条件解码器支持五大类别（违约、逾期、消费、余额和损失严重程度）共40个预测目标，覆盖不同的产品、人群和预测时间范围。其中最大的配置NuFormer 2.1达到20亿参数和32K token上下文窗口，约为我们此前发布的NuFormer 1.0的6倍参数量和16倍上下文长度。我们使用金融历史序列的下一token预测以及针对数值结果的并行token预测来训练NuFormer 2.0。借助2.1版本，我们将该训练方案扩展至预训练与微调阶段共约9万亿个token位置。我们的新模型将门控DeltaNet（GDN）线性注意力与softmax注意力相结合。与全注意力模型相比，它们在训练……（原文摘要在此处截断）

    arXiv:2612.30145v1 Announce Type: new  Abstract: We present NuFormer 2.0, a family of financial foundation models that learns from sequential user events to predict customers' future financial outcomes. A shared task-conditioned decoder supports 40 prediction targets across five categories (default, delinquency, spending, balances, and loss severity) for different products, populations, and prediction horizons. The largest configuration, NuFormer 2.1, reaches 2 billion parameters and a 32K-token context window, approximately 6x the parameter count and 16x the context length of our previously published NuFormer 1.0. We train NuFormer 2.0 using next-token prediction on financial histories and parallel token prediction for numerical outcomes. With 2.1, we scaled this training setup to an estimated 9 trillion token positions across pretraining and fine-tuning. Our new models combine Gated DeltaNet (GDN) linear attention with softmax attention. Compared with full-attention models, they trai
    
[^160]: 在目标生成之前：减少时间序列预训练中由掩码引起的目标坐标失配

    Before the Target Is Made: Reducing Mask-Induced Target-Coordinate Mismatch in Time-Series Pretraining

    [https://arxiv.org/abs/2612.30136](https://arxiv.org/abs/2612.30136)

    该论文揭示了时间序列掩码预训练中的“目标坐标失配”问题——掩码会改变归一化目标坐标的原点与尺度从而干扰训练——并提出 MiMS 方法，通过依据全序列统计量软性重加权掩码协议分布、优先采样均值与尺度失配更小的掩码，来稳定归一化监督并改善优化效果。

    

    掩码预测通过将观测序列转化为重建任务，为时间序列基础模型提供了可扩展的监督信号。然而在归一化的掩码预训练中，掩码改变的不只是模型所见的内容：它还决定了可见子集的统计量，而这些统计量设定了隐藏目标坐标的原点和尺度——我们将这种现象称为目标坐标失配。均值失配会使目标位置发生偏移，而尺度失配会对同一原始残差进行重新缩放，从而改变其有效训练权重。这些依赖于掩码的坐标变化会使预训练实例间的归一化监督变得不稳定，并阻碍优化。因此，我们提出了失配引导的掩码采样。在目标构建之前，MiMS 将候选掩码与全序列统计量进行比较评估，并软性地将底层掩码协议分布向均值与尺度失配更小的候选掩码重新加权。随后，校准线性……（原文摘要在此处截断）

    arXiv:2612.30136v1 Announce Type: new  Abstract: Masked prediction provides scalable supervision for time-series foundation models by transforming observed sequences into reconstruction tasks. Yet in normalized masked pretraining, a mask changes more than what the model sees: it determines the visible-subset statistics that set the origin and scale of hidden-target coordinates, a phenomenon we call target-coordinate mismatch. Mean mismatch shifts target locations, whereas scale mismatch rescales the same raw residual and changes its effective training weight. These mask-dependent coordinate changes destabilize normalized supervision across pretraining instances and hinder optimization. We therefore introduce Mismatch-Guided Mask Sampling (MiMS). Before target construction, MiMS evaluates candidate masks against full-series statistics and softly reweights the underlying masking-protocol distribution toward candidates with smaller mean and scale mismatch. Afterward, the Calibrated Linear
    
[^161]: FedQuota：面向异构联邦蒸馏的预算化隐私选择性投票

    FedQuota: Budgeted Private Selective Voting for Heterogeneous Federated Distillation

    [https://arxiv.org/abs/2612.30132](https://arxiv.org/abs/2612.30132)

    提出FedQuota，一种单轮客户端级差分隐私联邦蒸馏协议，通过带每类配额的预算化选择性投票和基于Skellam噪声的固定长度安全聚合，支持任意异构本地架构且无需标注公共数据。

    

    当客户端在偏斜数据上运行互不兼容的架构时，客户端级差分隐私（DP）在联邦学习中难以实施。参数平均和原型聚合无法组合不匹配的骨干网络，而对 M 个无标签代理进行密集的隐私投票会导致 L2 敏感度以 sqrt(M) 的量级扩展，并使专家模型对未见过的类别投出含噪投票。我们提出 FedQuota，这是一种单轮协议，能够在无需标注公共数据的条件下，跨任意本地架构实现客户端级 (ε, δ)-DP 联邦蒸馏。每个客户端训练一个本地教师模型，通过特征邻近性和数据增强稳定性对固定的无标签代理池进行评分，并在每类配额的约束下投出至多 s << M 个硬独热投票，从而实现预算化弃权。固定长度的安全聚合利用分布式 Skellam 噪声对掩码后的 M×C 二值投票矩阵进行求和，隐藏所选索引，并将替换单客户端的敏感度限定在 Delta_1 <= （摘要在此处截断）。

    arXiv:2612.30132v1 Announce Type: cross  Abstract: Client-level differential privacy (DP) is hard to enforce in federated learning when clients run incompatible architectures on skewed data. Parameter averaging and prototype aggregation cannot combine mismatched backbones, while dense private voting over M unlabeled proxies incurs L2 sensitivity scaling as sqrt(M) and lets specialists cast noisy votes on unseen classes. We propose FedQuota, a single-round protocol for client-level (epsilon, delta)-DP federated distillation across arbitrary local architectures without labeled public data. Each client trains a local teacher, scores a fixed unlabeled proxy pool via feature proximity and augmentation stability, and casts at most s << M hard one-hot votes under a per-class cap enabling budgeted abstention. Fixed-length secure aggregation sums the masked M x C binary vote matrices with distributed Skellam noise, hiding chosen indices and bounding replace-one-client sensitivity at Delta_1 <= 
    
[^162]: SOCR：将 CPU 与集群调度策略应用于递归自我改进工作流

    SOCR: Applying CPU and Cluster Scheduling Strategies to Recursive Self-Improvement Workflow

    [https://arxiv.org/abs/2612.30126](https://arxiv.org/abs/2612.30126)

    该论文提出 SOCR 系统，通过将智能体计划表示为细粒度 μTask 步骤图，把关键路径优先、公平共享、缓存保留、投机执行等经典 CPU 与集群调度策略成功应用于递归自我改进（RSI）工作流的调度中。

    

    递归自我改进（RSI）智能体通过反复执行服务、采样、评分、训练和评估等多轮循环来改进模型和工具集。每一轮都混合了 CPU 密集型和 GPU 密集型阶段，并在迭代之间复用服务引擎；在共享集群上，多个智能体会竞争相同的设备。我们观察到，由此产生的许多调度问题与经典的 CPU 和集群调度问题相呼应：关键路径优先级、公平共享、缓存保留和投机执行。本报告认为，一旦将智能体的计划以细粒度步骤图（我们称之为 μTask）的形式暴露给调度器，这些经典策略就可以应用于 RSI 工作流，且不限制智能体如何规划或修改其工作流。我们构建了一个小型演示系统 SOCR，将一些调度启发式方法应用于该任务图：它优先处理能够解锁长链条的步骤，按阶段租用设备，并尽量保持可复用的引擎状态可用。在一个小型离散事件……（原文在此截断）

    arXiv:2612.30126v1 Announce Type: cross  Abstract: Recursive self-improvement (RSI) agents improve models and harnesses through repeated rounds of serving, sampling, grading, training, and evaluation. Each round mixes CPU-bound and GPU-bound phases and reuses serving engines across iterations; on shared clusters, multiple agents compete for the same devices. We observe that many resulting scheduling problems echo classic CPU and cluster scheduling: critical-path priority, fair sharing, cache retention, and speculative execution. This report argues that these strategies apply to RSI workflows once an agent's plan is exposed to the scheduler as a graph of fine-grained steps, which we call $\mu$Tasks, without restricting how the agent plans or revises its workflow. We build a small demo, SOCR, that applies a few scheduling heuristics to this graph: it favors steps that unlock long chains, leases devices per phase, and tries to keep reusable engine state available. In a small discrete-even
    
[^163]: 一种用于在线扩展动态模态分解的增量张量列车分解方法

    An incremental tensor train decomposition for online extended dynamic mode decomposition

    [https://arxiv.org/abs/2612.30122](https://arxiv.org/abs/2612.30122)

    该论文提出一种增量张量列车分解方法，将Koopman矩阵以张量列车格式表示并支持在线加权与窗口更新，从而避免了传统EDMD方法在高维系统中内存随状态维度呈指数级增长的问题。

    

    近年来，用于分析物理中动力系统的数据驱动方法受到越来越多的关注，例如扩展动态模态分解（EDMD）及其在线变体。然而，对于高维系统，传统方法由于需要显式存储Koopman矩阵，其内存需求会随状态维度呈指数级增长。我们提出了一种用于在线EDMD的增量张量列车（TT）分解方法，支持加权和滑动窗口更新。该方法以TT格式表示Koopman矩阵，并随新数据的到来对其进行更新。其中，增量奇异值分解（SVD）用于更新系数矩阵的SVD因子。对于加权更新，通过压缩矩阵避免了显式存储不断增长的右奇异向量矩阵。在耦合范德波尔振子系统和10维Lorenz--96系统上的数值实验表明，该方法的两种变体均能自适应地调整其单（步）……（摘要在此处被截断）

    arXiv:2612.30122v1 Announce Type: new  Abstract: In recent years, there has been increasing attention to data-driven methods for analyzing dynamical systems in physics, such as extended dynamic mode decomposition (EDMD) and its online variants. However, for high-dimensional systems, conventional methods require memory that grows exponentially with the state dimension, because they store the Koopman matrix explicitly. We propose an incremental tensor train (TT) decomposition method for online EDMD with weighted and windowed updates. The method represents the Koopman matrix in TT format and updates it as new data arrive. Incremental singular value decomposition (SVD) updates the SVD factors of the coefficient matrices. For weighted updates, a compressed matrix avoids explicitly storing the growing matrices of right singular vectors. Numerical experiments on coupled van der Pol oscillators and a 10-dimensional Lorenz--96 system demonstrate that both variants of the method adapt their one-
    
[^164]: 面向客户端特定分布估计的个性化联邦扩散

    Personalized Federated Diffusion for Client-Specific Distribution Estimation

    [https://arxiv.org/abs/2612.30119](https://arxiv.org/abs/2612.30119)

    该论文提出个性化联邦扩散方法，将客户端特定分布估计建模为以位置身份为伪标签的条件扩散问题，通过样本加权去噪准则联合训练共享骨干与本地嵌入，并建立了分离汇总估计与本地自适应误差的oracle不等式及分数界理论保证。

    

    联邦训练使各客户端能够在保持原始数据本地化的同时拟合一个共享的扩散模型。然而，这类模型针对的是汇总后的总体分布，当各客户端分布存在差异时，它无法胜任客户端特定的生成任务。为解决这一问题，我们研究了个性化联邦扩散，将客户端特定的分布估计表述为一个以位置身份作为伪标签的条件扩散问题。通过样本加权的去噪准则，该方法联合训练共享骨干网络与本地嵌入。我们建立了一个客户端特定的oracle不等式，将目标兼容性误差、汇总估计误差、局部自适应误差和优化误差分离开来，并考虑了在同一数据上的联合拟合。对于一个具有未知共享密度的结构化非参数模型，我们推导出了一个分数界，其中共享项取决于总样本量，而私有项取决于本地样本量。与仅本地拟合的（模型）相比……

    arXiv:2612.30119v1 Announce Type: cross  Abstract: Federated training allows clients to fit a shared diffusion model while keeping raw data local. However, such a model targets the pooled population distribution, which is inadequate for client-specific generation when client distributions differ. To address this, we study personalized federated diffusion, which formulates client-specific distribution estimation as a conditional diffusion problem using location identity as a pseudo label. A sample-weighted denoising criterion jointly trains a shared backbone and local embeddings. We establish a client-specific oracle inequality that separates target compatibility, pooled estimation, local adaptation and optimization errors, accounting for joint fitting on the same data. For a structured nonparametric model with an unknown shared density, we derive a score bound whose shared term uses the total sample size and whose private term uses the local sample size. Comparison with local-only fitt
    
[^165]: 无逆之对称：等变量子神经网络中的量子权重共享

    Symmetry without inverses: sharing a quantum weight in equivariant quantum neural networks

    [https://arxiv.org/abs/2612.30114](https://arxiv.org/abs/2612.30114)

    本文证明在等变量子神经网络中复用单份量子权重会使其退化为经典权重（紧群对称性下遵守对称性零代价），而针对无逆的退相干对称性，可为每个奇素数 p 构造出能够无误差共享的层。

    

    权重共享与等变性是许多神经网络的两大组织原则：一组参数在多处被重复使用，且每一层与任务的某个对称性可交换。我们研究了当共享权重是仅有一份副本可用的量子态、而对称性是没有逆运算的退相干时，这两个原则的表现。首先，复用使量子权重变得经典：对于拥有任意量子存储器、逐一接收输入的设备，多次使用下的最佳误差会收敛到那些只测量一次权重并仅保留测量结果的层所对应的误差。对于由紧致群给出的对称性，无论使用多少次，遵守对称性都不带来任何代价。退相干的表现则不同。我们为每个奇素数 p 构造了一种可在每次使用时无误差共享的层，而任何在每次使用时（与其余设备联合地）满足退相干协变性的设备，其平均误差至少为 1-β_p-（摘要在此处截断）

    arXiv:2612.30114v1 Announce Type: cross  Abstract: Weight sharing and equivariance organize many neural networks: one set of parameters is reused at many places, and each layer commutes with a symmetry of the task. We study both principles when the shared weight is a quantum state available in a single copy and the symmetry is dephasing, which has no inverse. First, reuse makes a quantum weight classical: for devices with arbitrary quantum memory that receive their inputs one after the other, the best error over many uses converges to the distance from layers that measure the weight once and keep only the outcome. For symmetries given by compact groups, respecting the symmetry adds no cost at any number of uses. Dephasing behaves differently. We construct layers, one for every odd prime $p$, that can be shared without error at every use, whereas every device that respects dephasing covariance at each use, jointly with the rest of the device, has an average error of at least $1-\beta_p-
    
[^166]: 共享输入如何防止重尾拖慢模型选择：一项极小极大分离分析

    When Shared Inputs Prevent Heavy Tails from Slowing Model Selection: A Minimax Separation

    [https://arxiv.org/abs/2612.30107](https://arxiv.org/abs/2612.30107)

    本文证明，在共同输入上对候选模型与参考模型进行同步评估，可借助两者损失之差的轻尾性显著提升基于期望短缺（ES）的模型选择速率，达到独立评估在重尾边际损失下无法实现的最优极小极大遗憾。

    

    在性能相近的模型之间进行选择可能需要大量评估，尤其是当罕见的大额损失会影响它们的排名时。我们研究在共同输入上评估模型如何改变通过期望短缺（Expected Shortfall, ES，即固定上尾比例内的平均损失）进行选择的最优速率，以及在独立评估下仍能达到什么水平。针对 $K$ 个候选模型和一个参考模型，在使用相同的边际损失分布且每个模型有 $n$ 个观测值的条件下，我们刻画了在共同输入上同步评估与独立评估两种情形下的模型选择问题。参考损失具有有界的 $p$ 阶矩（$1<p\le 2$），而候选模型损失与参考模型损失在同一输入上的差值具有一致有界的 $L^r$ 范数（$2\le r\le\infty$）。在这一矩界固定的模型类上，我们建立了期望简单遗憾的匹配极小极大速率，其中期望简单遗憾定义为被选候选模型与最佳模型之间的期望 ES 差距……（原文摘要至此截断）

    arXiv:2612.30107v1 Announce Type: cross  Abstract: Selecting among models with similar performance can require many evaluations, especially when rare large losses affect their ranking. We study how evaluating models on common inputs changes the optimal rate of selection by Expected Shortfall (ES), the average loss over a fixed upper-tail fraction, and what remains achievable from independent evaluations. For $K$ candidates and one reference, we characterize model selection under synchronized evaluation on common inputs and independent evaluation, using the same marginal loss distributions and $n$ observations per model. The reference loss has a bounded $p$th moment, with $1<2$, while differences between candidate and reference losses on the same input have uniformly bounded $L^r$ norms, with $2\le r\le\infty$. Over this class with fixed moment bounds, we establish matching minimax rates for expected simple regret, defined as the expected ES gap between the selected candidate and the be
    
[^167]: 单比特反馈下的在线图分类：一种图卷积老虎机方法

    Online Graph Classification with One-Bit Feedback: A Graph Convolutional Bandit Approach

    [https://arxiv.org/abs/2612.30104](https://arxiv.org/abs/2612.30104)

    该论文提出矩传输（MT）方法，解决图编码器更新导致的分类头不确定性与当前特征不一致的问题，实现了可逆特征变换下的预测与决策不变性，并显著提升了在线图分类的决策质量。

    

    我们研究具有单比特反馈的在线图分类问题，其中学习者仅能观察到其预测类别是否正确。我们使用所选类别的伯努利似然训练图卷积分类器，并通过置信上界（UCB）或汤普森采样（TS）进行探索。随着图编码器发生变化，分类头的累积不确定性可能与当前特征不一致。矩传输（MT）通过更新联合分类头的均值和协方差来考虑这种变化。我们建立了可逆特征变换下的预测与决策不变性，给出了陈旧不确定性的反例，并在近似传输条件下给出了决策扰动的界。实验验证了精确不变性，并表明在学习型GCN更新过程中，相比陈旧协方差，决策质量得到提升。在四个真实数据集上，UCB-MT在十九种方法的平均在线错误率中排名前四。

    arXiv:2612.30104v1 Announce Type: new  Abstract: We study online graph classification with one-bit feedback, where the learner observes only whether its predicted class is correct. We train a graph convolutional classifier using the selected-class Bernoulli likelihood and explore through upper confidence bound (UCB) or Thompson sampling (TS). As the graph encoder changes, the head's accumulated uncertainty can become inconsistent with the current features. Moment transport (MT) updates the joint head mean and covariance to account for this change. We establish prediction and decision invariance under invertible feature transformations, give a counterexample for stale uncertainty, and bound decision perturbations under approximate transport. Experiments verify exact invariance and show improved decision quality over stale covariance during learned GCN updates. On four real datasets, \texttt{UCB-MT} ranks among the top four of nineteen methods in mean online mistake rate. Comparisons wit
    
[^168]: 一个优势，多个去噪步骤：Flow-VLA强化学习中的信用分配

    One Advantage, Many Denoising Steps: Credit Assignment in Flow-VLA Reinforcement Learning

    [https://arxiv.org/abs/2612.30083](https://arxiv.org/abs/2612.30083)

    提出去噪感知策略信用（DAPC）方法，将强化学习中每个动作块仅有的一个优势值合理分配到流匹配VLA策略的多个随机去噪步骤中，在π₀/LIBERO上显著优于单步PPO。

    

    基于流的视觉-语言-动作（VLA）策略通过多个随机去噪步骤生成每个动作块，但强化学习每个动作块只返回一个优势值。我们研究如何通过去噪感知策略信用（DAPC）将这一优势分配到各个步骤中，提出了两种变体：DAPC-Static 在各步骤上应用固定的调度；DAPC-Learned 则通过对部分去噪动作的评论家（critic）来导出信用，该评论家沿去噪链使用贝尔曼目标、锚定项和单调修正项进行训练。我们证明学习到的信用可以精确分解为一个解析调度加上两个修正项，并且联合归一化使得即使是固定权重也能改变归一化信用的符号。在 π₀/LIBERO 上，Static 在匹配数据到达量的情况下，在 Goal 和 Spatial 任务上优于单步 PPO，并在两次训练运行的全部八个主要检查点上都领先。Learned 在 Object 任务上最后 100 次更新中保持在 98.2-99.0%。

    arXiv:2612.30083v1 Announce Type: new  Abstract: Flow-based vision-language-action (VLA) policies generate each action chunk through several stochastic denoising steps, but reinforcement learning returns only one advantage per chunk. We study how to assign that advantage to the steps with Denoising-Aware Policy Credit (DAPC), in two variants. DAPC-Static applies a fixed schedule over the steps. DAPC-Learned derives credit from a critic on partially denoised actions, trained with a Bellman target along the denoising chain, an anchor and a monotone refinement term. We show that learned credit decomposes exactly into an analytic schedule plus two corrections, and that joint normalization lets even fixed weights change the sign of normalized credit. On $\pi_0$/LIBERO, Static outperforms single-step PPO with matched data arrival on Goal and Spatial, and leads it at all eight main checkpoints in each of two training runs. Learned stays at 98.2-99.0% over the last 100 updates on Object, where
    
[^169]: ACRL：面向复杂覆盖路径规划的结构化多上下文强化学习

    ACRL: Structured Multi-Context Reinforcement Learning for Complex Coverage Path Planning

    [https://arxiv.org/abs/2612.30074](https://arxiv.org/abs/2612.30074)

    该论文提出ACRL框架，将复杂覆盖路径规划建模为上下文马尔可夫决策过程，通过拓扑分支复杂度（TBC）和时空异质性复杂度（SHC）构建二维上下文空间，并采用验证门控的自适应课程强化学习方法训练统一策略，从而高效应对结构化多维任务变化。

    

    强化学习（RL）在覆盖路径规划（CPP）中已展现出良好前景，但现有方法通常依赖人工设计或非结构化的任务分布，限制了在结构化、多维任务变化下的高效学习。这一挑战对现实世界的CPP至关重要，因为不规则的工作空间几何形状与动态环境影响因素共同决定了任务难度和有效覆盖行为。我们将复杂覆盖路径规划（CCPP）作为一个结构化任务族进行研究，并将其建模为上下文马尔可夫决策过程（CMDP）。我们引入拓扑分支复杂度（TBC）和时空异质性复杂度（SHC）两个指标，将几何因素和动态因素引起的变化组织到一个二维上下文空间中。基于该空间，我们提出自适应课程强化学习（ACRL），这是一种结构化的多上下文强化学习框架，通过基于验证的门控课程机制训练统一的策略。

    arXiv:2612.30074v1 Announce Type: cross  Abstract: Reinforcement learning (RL) has shown promise for Coverage Path Planning (CPP), yet existing methods often rely on manually designed or unstructured task distributions, limiting efficient learning under structured, multi-dimensional task variation. This challenge is central to real-world CPP, where irregular workspace geometry and dynamic environmental influences jointly affect task difficulty and effective coverage behavior. We study Complex Coverage Path Planning (CCPP) as a structured task family and formulate it as a Contextual Markov Decision Process (CMDP). We introduce Topological Branching Complexity (TBC) and Spatiotemporal Heterogeneity Complexity (SHC) to organize geometry- and dynamics-induced variation into a two-dimensional context space. Based on this space, we propose Adaptive Curriculum Reinforcement Learning (ACRL), a structured multi-context RL framework that trains a unified policy via validation-gated curriculum pr
    
[^170]: 贝叶斯物理信息神经网络在火线预测中的应用

    Bayesian Physics-Informed Neural Networks in Fire Front Prediction

    [https://arxiv.org/abs/2612.30068](https://arxiv.org/abs/2612.30068)

    本文探索了如何训练贝叶斯物理信息神经网络（B-PINN）来模拟野火蔓延物理模型的行为，从而量化预测不确定性并支持实时快速响应规划。

    

    物理信息神经网络（PINNs）是一种强大的黑箱模型，可用于学习复杂物理过程的动力学，例如野火的蔓延。当这些模型作为贝叶斯统计模型进行训练后，它们可以作为快速、近似的代理模型，提供预测集合，帮助量化预测不确定性。贝叶斯物理信息神经网络（B-PINNs）通过在神经网络参数周围引入不确定性，并使用变分推断（VI）等方法来训练模型，从而对PINN进行了扩展。这使得B-PINN作为贝叶斯层次模型（BHMs）的组成部分极具吸引力，既有助于更好地理解野火的动力学，也可用于实时数据同化流程以支持快速响应规划。在这项工作中，我们探索了：（i）如何训练B-PINN来模拟常用的野火蔓延物理模型的行为；（ii）一些最佳实践原则……

    arXiv:2612.30068v1 Announce Type: new  Abstract: Physics-Informed Neural Networks (PINNs) are powerful black-box models that can be used to learn the dynamics of complex physical processes such as the spread of wildfires. Once these models are trained as Bayesian statistical models, they are useful as fast, approximate surrogate models that provide ensembles of predictions that aid in quantifying predictive uncertainty. Bayesian Physics Informed Neural Networks (B-PINNs) extend the PINN by introducing uncertainty around the neural network parameters and training the model using methods such as Variational Inference (VI). This makes B-PINNs appealing as components of Bayesian hierarchical models (BHMs) for better understanding the dynamics of wildfires, and in real-time data-assimilation pipelines for rapid response planning. In this work, we explore: (i) how a B-PINN can be trained to mimic the behavior of a commonly used physical model for wildfire spread; (ii) some best practice prin
    
[^171]: 面向决策感知上下文鲁棒优化的反射Fenchel-Young保形校准

    Reflected Fenchel-Young Conformal Calibration for Decision-Aware Contextual Robust Optimization

    [https://arxiv.org/abs/2612.30058](https://arxiv.org/abs/2612.30058)

    提出反射Fenchel-Young保形分数用于决策感知的上下文鲁棒优化，该分数可精确分解决策性能，同时克服了基于残差校准的过度保守性以及基于遗憾校准无法改变决策的局限。

    

    保形预测常被用于为上下文鲁棒优化构建不确定性集合。然而，基于残差的校准会因那些并不影响最优决策的预测误差而扩大这些不确定性集合，从而导致不必要的保守性。这促使人们直接对名义决策的遗憾进行校准。然而，我们证明，在正则性条件下，在所得的遗憾集合上最小化最坏情况遗憾会唯一地恢复名义决策，因此鲁棒优化不会改变决策本身。我们通过引入反射Fenchel-Young（FY）保形分数来解决这一局限，该方法适用于目标函数具有线性不确定性的凸优化问题。该分数对决策性能提供了更丰富的刻画，并可精确分解为名义遗憾、后见最优解在预测下的次优性，以及一个反射稳定性间隙。分裂保形校准可给出有限的……（摘要截断）

    arXiv:2612.30058v1 Announce Type: cross  Abstract: Conformal prediction is commonly used to construct uncertainty sets for contextual robust optimization. However, residual-based calibration can enlarge these sets in response to prediction errors that do not affect the optimal decision, inducing unnecessary conservatism. This motivates calibrating the regret of the nominal decision directly. However, we show that, under regularity conditions, minimizing worst-case regret over the resulting regret set uniquely recovers the nominal decision, so robust optimization leaves the decision unchanged. We address this limitation using reflected Fenchel-Young (FY) conformal scores for convex optimization with linear objective uncertainty. The score provides a richer characterization of decision performance, admitting an exact decomposition into nominal regret, the suboptimality of the hindsight optimizer under the prediction, and a reflected stability gap. Split conformal calibration gives finite
    
[^172]: 固定ReLU递归中的全时刻最优逼近与宽度分离

    Optimal All-Time Approximation and Width Separation in Fixed ReLU Recurrences

    [https://arxiv.org/abs/2612.30035](https://arxiv.org/abs/2612.30035)

    该文证明了一个固定宽度的单层ReLU递归（带仿射读出）在仅接收一次输入的情况下，能在每个时间步以最优速率(1+t)^{-s/d}逼近Hölder、Sobolev及Besov球上的目标函数，并给出定点量化下的速率退化结果与宽度分离结论。

    

    给定d维立方体上的输入仅一次，在没有任何容差或时间预算约束的情况下，一个带有仿射读出的固定ReLU递归层可以在每一个整数步t逼近目标函数，其中包括用于计算下一次估计的中间步骤。在足够的固定宽度下，该递归在Hölder球上一致地、以及在严格嵌入的Sobolev和Besov球上以L^p范数达到尖锐的光滑度s速率(1+t)^{-s/d}；在每种情形中，单个初始化偏置即可编码目标函数。在严格嵌入的B^s_{q,∞}球（q<∞）上，我们确定了达到最优速率所需的状态增长，并且我们还构造了在所有足够大的预算下依然保持困难性的单个目标。当全程采用带B个二进制小数位的逐行定点舍入时，尖锐速率变为(1+min{t,B})^{-s/d}；对于0（摘要在此处截断）

    arXiv:2612.30035v1 Announce Type: new  Abstract: Given an input on the $d$-dimensional cube once, with no tolerance or time budget, one fixed recurrent ReLU layer with an affine readout can approximate a function at every integer step $t$, including intervening steps spent computing the next estimate. At sufficient fixed width, this recurrence attains the sharp smoothness-$s$ rate $(1+t)^{-s/d}$ uniformly on H\"older balls and in $L^p$ on strictly embedded Sobolev and Besov balls; within each regime, a single initialization bias encodes the target. On strictly embedded $B^s_{q,\infty}$ balls with $q<\infty$, we identify the state growth required at the optimal rate, and we also construct individual targets that remain hard across all sufficiently large budgets. Under rowwise fixed-point rounding with $B$ fractional bits throughout, the sharp rate becomes $(1+\min\{t,B\})^{-s/d}$; for $0
    
[^173]: 个性化内容生成即偏好分布补全

    Personalized Content Generation as Preference Distribution Completion

    [https://arxiv.org/abs/2612.30034](https://arxiv.org/abs/2612.30034)

    该论文提出将个性化内容生成形式化为“偏好分布补全”问题，通过协同框架结合源分布建模与历史条件化的黎曼流匹配，利用跨用户行为模式补全稀疏的个体偏好分布，并经由解码器直接生成个性化内容。

    

    个性化内容生成在现代生成式系统中正变得越来越重要。现有方法通常是对给定的提示词、指令或参考内容进行个性化处理；而直接从用户行为生成内容则需要从有限的观察中推断用户偏好，这使得难以确定应该生成什么内容，以及生成概率应如何在各种兴趣之间分布。在本文中，我们将个性化内容生成任务形式化为偏好分布补全问题。为此，我们开发了一个协同框架，利用跨用户的行为模式来补充稀疏的个体偏好。该框架将源分布建模与历史条件化的黎曼流匹配相结合，共同决定概率质量在语义潜在空间中的分配方式。一个解码器将所得分布的样本直接映射为内容，而无需显式……（原文摘要在此处被截断）

    arXiv:2612.30034v1 Announce Type: new  Abstract: Personalized content generation is becoming increasingly important in modern generative systems. Existing approaches typically personalize provided prompts, instructions, or references; directly generating content from user behavior requires inferring preferences from limited observations. This makes it difficult to determine both what to generate and how generation probabilities should be distributed across interests. In this paper, we formulate the personalized content generation task as preference distribution completion. To this end, we develop a collaborative framework that draws on cross-user behavioral patterns to supplement sparse individual preferences. The framework combines source-distribution modeling with history-conditioned Riemannian flow matching, which together determine how probability mass is allocated in a semantic latent space. A decoder maps samples from the resulting distributions directly to content, without expli
    
[^174]: ChronoSync：通过解耦扩散模型的跨场同步恢复长时程耦合动力学

    ChronoSync: Recovering Long-Horizon Coupled Dynamics via Cross-Field Synchronization of Decoupled Diffusion Models

    [https://arxiv.org/abs/2612.30031](https://arxiv.org/abs/2612.30031)

    ChronoSync 是一种推理算法，通过在每个去噪步骤中用算子分裂同步多个独立训练的解耦滚动扩散模型，仅凭单场条件轨迹即可恢复耦合多物理场 PDE 的长时程联合动力学，并借助李括号分析给出了扰动跨滚动传播的递归误差界。

    

    即使在训练时可以使用完全耦合的轨迹，耦合多物理场偏微分方程（PDE）的长时程预测仍然充满挑战。我们研究了一个更困难的设定：训练期间目标联合动力学不可用，只能观察到各个物理场单独的解耦条件轨迹。我们提出了 ChronoSync，这是一种推理算法，通过同步独立训练的条件化明释滚动扩散模型来恢复耦合动力学。ChronoSync 在每个去噪步骤内利用算子分裂法依次组合各物理场的概率流，同时借助滚动时间窗口将同步后的状态传播到较长的 PDE 时间跨度上。我们通过李括号刻画了局部组合扰动，并推导出该扰动在多次滚动过程中传播的递归界。在一种允许扰动具有不同程度局部滚动稳定性的混合机制下，我们证明……

    arXiv:2612.30031v1 Announce Type: cross  Abstract: Long-horizon prediction of coupled multiphysics PDEs is challenging even when fully coupled trajectories are available for training. We study a harder setting in which the target joint dynamics are unavailable during training and only decoupled conditional trajectories for individual physical fields are observed. We introduce ChronoSync, an inference algorithm that recovers coupled dynamics by synchronizing independently trained conditional Elucidated Rolling Diffusion Models. ChronoSync sequentially composes field-wise probability flows within each denoising step using operator splitting, while a rolling temporal window propagates the synchronized state over long PDE time horizons. We characterize the local composition perturbation through Lie brackets and derive a recursive bound for its propagation across rollouts. Under a mixed regime which allows for varying degrees of local rollout stability in the perturbations, we show that the
    
[^175]: JPEG能抑制医学视觉-语言分类器中的提示后门吗？

    Can JPEG Suppress Prompt Backdoors in Medical Vision-Language Classifiers?

    [https://arxiv.org/abs/2612.30024](https://arxiv.org/abs/2612.30024)

    本研究系统评估了JPEG有损压缩能否在保持干净医学影像分类准确率的前提下抑制医学视觉-语言分类器中的提示后门攻击，发现15个模型-数据集组合中有6个在4:2:0色度子采样下同时满足降低攻击成功率与保持准确率两项标准。

    

    有损图像压缩能否在保持干净医学图像分类准确率的同时削弱后门攻击？我们在病理学和胸部放射影像领域测试了15种视觉-语言分类器与数据集的组合，采用联合图像专家组（JPEG）标准进行压缩。我们将基线提示后门与一种经过训练以预判压缩的自适应变体进行比较。在三次运行中，每次我们都记录触发器在其他类别图像上诱发目标标签比例低于一半的最高测试压缩质量：若三次运行全部达标则选择中位质量，若仅两次达标则选择较低质量。若至少两次运行达标，且在所选质量下三次运行的干净平均准确率相比未压缩时下降不超过五个百分点，则该模型-数据集组合视为通过。在4:2:0色度子采样下，15个模型-数据集组合中有6个同时满足降低攻击成功率与保持干净准确率这两项标准。

    arXiv:2612.30024v1 Announce Type: cross  Abstract: Can lossy image compression weaken a backdoor while preserving accuracy on clean medical images? We test 15 combinations of vision-language classifiers and datasets in pathology and chest radiography. We test compression with the Joint Photographic Experts Group standard. We compare a baseline prompt backdoor with an adaptive variant trained to anticipate compression. For each of three runs, we record the highest tested quality at which the trigger elicits the target label on fewer than half of images from other classes. We select the median quality if all three runs qualify and the lower quality if only two do. A pair passes if at least two runs qualify and mean clean accuracy across all three at the selected quality drops by at most five percentage points from its uncompressed value. With 4:2:0 chroma subsampling, 6 of the 15 model-dataset pairs met both criteria for reducing attack success and preserving clean accuracy against the b
    
[^176]: 正态得分相关矩阵的受限特征值与最大范数界

    Restricted Eigenvalues and Max-Norm Bounds for Normal-Score Correlation Matrices

    [https://arxiv.org/abs/2612.30003](https://arxiv.org/abs/2612.30003)

    该论文证明在高维高斯copula模型中，正态得分相关矩阵与oracle样本相关矩阵在最大范数下仅相差常数倍的(log p + log log n)/n，从而当log p = o(n)时可将高斯oracle的逐元素保证与受限特征值保证迁移至正态得分估计量。

    

    在p维高斯copula模型中，潜在相关矩阵Σ决定了变量间的依赖结构，而边缘分布则不作具体设定。正态得分（即van der Waerden）相关矩阵是由n个独立观测的缩放秩所对应的标准正态分位数构成的样本相关矩阵；它在固定维度下具有渐近有效性。此前对该估计量的高维分析给出了逐元素展开，但其余项界对p相对于n的大小施加了约束。我们证明，以高概率，正态得分相关矩阵与潜在高斯数据的oracle样本相关矩阵在最大范数下的差异不超过常数倍的(log p + log log n)/n。当log p = o(n)时，该差异相对于最大范数尺度√(log p/n)可忽略不计，因此高斯oracle所享有的逐元素保证与受限特征值保证（原文摘要在此处截断）……

    arXiv:2612.30003v1 Announce Type: cross  Abstract: In a $p$-dimensional Gaussian copula model, the latent correlation matrix $\Sigma$ determines the dependence structure while the marginal distributions remain unspecified. The normal-score, or van der Waerden, correlation matrix $\widehat\Sigma^{\rm NS}$ is the sample correlation matrix of the standard normal quantiles of the scaled ranks of $n$ independent observations; it is asymptotically efficient in fixed dimension. A previous high-dimensional analysis of this estimator gives an entrywise expansion whose remainder bound constrains $p$ relative to $n$. We show that, with high probability, $\widehat\Sigma^{\rm NS}$ differs from the oracle sample correlation matrix of the latent Gaussian data by at most a constant multiple of $(\log p+\log\log n)/n$ in max norm. When $\log p=o(n)$ this difference is negligible relative to the max-norm scale $\sqrt{\log p/n}$, so the entrywise and restricted-eigenvalue guarantees of the Gaussian oracl
    
[^177]: 超越显式群作用的商：基于局部几何学习变量等价性

    Quotients Beyond Explicit Group Actions: Learning Variable Equivalence with Local Geometry

    [https://arxiv.org/abs/2612.30001](https://arxiv.org/abs/2612.30001)

    该论文提出了一种无需显式群作用、直接从观测数据中学习商映射的表示学习方法，利用局部几何结构（光滑水平集、微分与黎曼度量）来刻画任务相关、上下文相关乃至非几何性的变量等价关系。

    

    学习等价类通过识别代表同一输入的不同实现方式来消除冗余。现有的基于群的等价方法通过共享的变换结构来容纳冗余变化，使用显式的群作用来定义等价类及其商几何。这将所得的等价关系限制为仅由该群作用生成的等价类，从而限制了依赖任务、上下文和具体实现的或非几何性质的等价关系。我们提出了一种新颖的表示学习方法，通过为等价的实现分配共享坐标，直接从观测结果中学习商映射，而无需借助显式的群作用来刻画等价关系。在连续域中，学习到的商映射将等价类实现为光滑的水平集，其微分与黎曼度量定义了切空间和正交分解，从而产生……

    arXiv:2612.30001v1 Announce Type: new  Abstract: Learning equivalence classes removes redundancy by identifying different realizations that represent the same input. Existing group-based equivalence methods accommodate redundant variation through a shared transformation structure, using explicit group actions to define both the equivalence classes and their quotient geometry. This restricts the resulting equivalence to classes generated by that action, limiting task-, context-, and realization-dependent or non-geometric equivalence. We propose a novel approach to representation learning that learns a quotient map directly from observed outcomes, without requiring an explicit group action to characterize equivalence, by assigning shared coordinates to equivalent realizations. In continuous domains, the learned quotient map realizes equivalence classes as smooth level sets, with its differential and the Riemannian metric defining the tangent spaces and orthogonal decomposition, yielding 
    
[^178]: 是大脑还是扫描仪？虚拟重扫描技术审计跨医院的AI自闭症诊断

    Is It the Brain or the Scanner? Virtual Rescanning Audits AI-Based Autism Diagnosis Across Hospitals

    [https://arxiv.org/abs/2612.29984](https://arxiv.org/abs/2612.29984)

    该论文提出黎曼虚拟重扫描（RVR）方法和医院翻转率（HFR）指标，模拟并量化AI诊断模型在不同医院扫描仪下的预测翻转现象，发现AI自闭症与ADHD诊断结果很大程度上取决于扫描仪而非大脑本身。

    

    如果换一家医院扫描同一个人，AI模型还会给出相同的预测吗？仅凭准确率无法回答这个问题。我们从三个方面来解决这个问题。第一，黎曼虚拟重扫描（RVR）利用各医院平均连接矩阵之间的平行传输，模拟每位参与者在其他每家医院的扫描。第二，医院翻转率（HFR）是一种无需标签的指标，指预测发生改变（翻转）至少一次的参与者所占百分比。第三，RVR训练赋予每位参与者的原始扫描和虚拟扫描相同的标签，以鼓励模型给出一致的预测。对于自闭症（ABIDE I，20个站点），基线准确率为69.7%，但30.9%的参与者出现了预测翻转。对于注意缺陷多动障碍（ADHD-200，7个站点），准确率为60.5%，HFR为35.9%。采用最大独立域适应（MIDA）进行数据协调后，这两个比率分别降低了43%和90%。在ABIDE数据集上，加入RVR训练进一步降低了……

    arXiv:2612.29984v1 Announce Type: new  Abstract: Would an AI model give the same prediction if another hospital scanned the same person? Accuracy alone cannot answer this question. We address this in three ways. First, Riemannian virtual rescanning (RVR) simulates each participant's scan at every other hospital, using parallel transport between hospitals' average connectivity matrices. Second, the Hospital Flip Rate (HFR), a label-free measure, is the percentage of participants whose prediction changes (flips) at least once. Third, RVR training gives each participant's original and virtual scans the same label to encourage consistent predictions. For autism (ABIDE I, 20 sites), baseline accuracy was 69.7%, yet 30.9% of participants had a flip. For attention-deficit/hyperactivity disorder (ADHD-200, 7 sites), accuracy was 60.5% and the HFR 35.9%. Harmonization with Maximum Independence Domain Adaptation (MIDA) reduced these rates by 43% and 90%. On ABIDE, adding RVR training lowered the
    
[^179]: PromptDub：面向富有表现力的配音再合成的多模态导演提示词

    PromptDub: Multimodal Director Prompts for Expressive Dubbing Resynthesis

    [https://arxiv.org/abs/2612.29967](https://arxiv.org/abs/2612.29967)

    PromptDub提出一个多模态配音导演流水线，通过视觉语言模型、音频语言模型与LLM将视频、音频和剧本融合为人类可编辑的自然语言导演提示词，驱动LLM-based TTS实现忠实还原原表演情感弧线的配音再合成，并引入基于DTW的情感轨迹指标评估帧级情感连贯性。

    

    富有表现力的配音再合成要求合成语音能够还原原始表演的情感弧线与演绎风格。许多富有表现力的TTS系统使用静态情感标签、纯文本提示或语句级风格线索，忽视了人类配音演员自然会参考的视觉与声音上下文。我们提出了PromptDub，这是一个多模态“配音导演”流水线，它将视频、音频和剧本转换为简洁的、人类可编辑的自然语言指令，供基于大语言模型（LLM）的TTS模型使用。其中，视觉语言模型捕捉场景动态与角色情感，音频语言模型提取人声演绎线索，LLM将两者融合为结构化的导演提示词，编码全局情感以及语句内部的情感演进。我们还提出了一种基于DTW（动态时间规整）的情感轨迹度量指标，用于评估合成语音在帧级时间维度上的情感连贯性。在MELD-ST基准上，PromptDub提升了全局情感相似度……

    arXiv:2612.29967v1 Announce Type: cross  Abstract: Expressive dubbing resynthesis requires speech that mirrors the emotional arc and delivery style of the original performance. Many expressive TTS systems use static emotion labels, text-only prompts, or utterance-level style cues that overlook the visual and acoustic context human dubbing artists naturally use. We introduce PromptDub, a multimodal dubbing-director pipeline that converts video, audio, and script into concise, human editable natural language directions for an LLM based TTS model. A vision language model captures scene dynamics and character affect; an audio language model extracts vocal delivery cues; and an LLM fuses both into structured director prompts encoding global affect and within-utterance emotional progression. We also introduce a DTW-based emotion trajectory metric for evaluating frame-level temporal emotional coherence in synthesized speech. On the MELD-ST benchmark, PromptDub improves global emotion similari
    
[^180]: 早期记忆不会轻易消逝：论预训练知识遗忘之困难

    Early Memories Don't Fade Easily: On the Difficulty of Unlearning Pretraining Knowledge

    [https://arxiv.org/abs/2612.29954](https://arxiv.org/abs/2612.29954)

    该研究从理论上揭示了知识的“获取时机”决定其遗忘难度——预训练早期习得并贯穿训练过程的知识因深度整合进模型后续复用的表征中，远比微调阶段引入的知识更难被移除，表明现有遗忘基准严重低估了删除预训练知识的实际困难。

    

    机器遗忘旨在从已部署的模型中移除特定训练数据的影响。现有基准通常在预训练之后通过一个简短的微调阶段引入遗忘集，因此它们主要评估的是对最近获取知识的移除效果。然而在实践中，删除请求可能针对的是预训练阶段本身所接触的数据。这两种设置是否同样困难，目前仍知之甚少。我们研究知识获取的阶段如何影响其后续移除的难易程度。我们假设，较早引入并在训练过程中持续存在的数据可能与后续被复用的表征更紧密地整合，而较晚引入的数据可能仅引起更局部化的变化。我们从理论上分析了这种训练历史效应：首先刻画了遗忘集的影响如何沿着优化轨迹不断累积，随后在一个两层线性模型中证明了……（原文摘要在此处截断）

    arXiv:2612.29954v1 Announce Type: new  Abstract: Machine unlearning aims to remove the influence of specific training data from a deployed model. Existing benchmarks introduce the forget set through a brief fine-tuning stage after pretraining, so they primarily evaluate the removal of recently acquired knowledge. In practice, however, deletion requests may concern data encountered during pretraining itself. Whether these two settings are equally difficult remains poorly understood. We study how the stage at which knowledge is acquired affects its subsequent removal. We hypothesize that data introduced earlier and maintained during training can become more strongly integrated with representations that are subsequently reused, whereas data introduced later may induce more localized changes. We theoretically analyze this training-history effect, first characterizing how forget-set influence accumulates along the optimization trajectory and then showing, in a two-layer linear model, that e
    
[^181]: 散斑、观测与相干干扰：从相干无线测量中学习的样本复杂度

    Speckle, Looks, and Coherent Nuisance: The Sample Complexity of Learning from Coherent Wireless Measurements

    [https://arxiv.org/abs/2612.29951](https://arxiv.org/abs/2612.29951)

    该论文量化了毫米波雷达人体姿态估计在人群分布变化下的极小化极大遗憾，证明在无目标数据时经由条件先验传播到不可见身体部位的偏差不可避免，其遗憾由量级为 (σ²)^η_J 的传播因子与量级为 1/N 的估计因子之积刻画。

    

    毫米波雷达通过跨身体部位异构、跨帧间歇、且会因姿态本身遮挡而被抹除的信息来感知人体姿态。基于此类数据训练的估计器会从训练先验中“借用”其无法测量的身体部位；当人群分布发生变化而传感器保持不变时，这种变化通过两条通道传导至这些不可测部位：一是可见部位的收缩偏差经由条件先验传播，二是条件先验本身的变化。对于高斯先验，在没有目标数据的情况下，这种传播偏差在极小化极大意义下不可避免，其极小化极大遗憾是两个因子的乘积：一个是量级为 (σ²)^η_J 的传播因子（其中 η_J < 2 为信息的下尾指数，σ² 为噪声水平），另一个是关于无标注目标观测量数目 N 的量级为 1/N 的估计因子；将该遗憾减半，需要付出双倍的目标数据，或相当于 3.01/η……（摘要原文在此处被截断）

    arXiv:2612.29951v1 Announce Type: new  Abstract: Millimeter-wave radar senses human pose through information that is heterogeneous across body parts, intermittent across frames, and erased by the pose itself through occlusion. An estimator trained on such data borrows the parts that it cannot measure from the training prior, and when the population changes while the sensor does not, the change reaches these parts through two channels: the shrinkage bias of the visible parts, propagated through the conditional prior, and a change of the conditional prior itself. For Gaussian priors, the propagated bias is unavoidable in the minimax sense without target data, and its minimax regret is the product of a propagation factor of order ({\sigma}2)\b{eta}J , where \b{eta}J < 2 is the lower-tail exponent of the information and {\sigma}2 the noise level, and an estimation factor of order 1/N in the number of unlabelled target observations; halving it costs either twice the target data or 3.01/\b{e
    
[^182]: 基于机器学习的物理引导光谱融合方法：利用Landsat-8影像进行冰川检测

    Machine Learning-Based Physics-Guided Spectral Fusion for Glacier Detection Using Landsat-8 Imagery

    [https://arxiv.org/abs/2612.29946](https://arxiv.org/abs/2612.29946)

    该论文提出一种基于机器学习的物理信息光谱融合方法，通过自主光谱指数融合选择（ASFS）技术自动筛选有效光谱指数组合来区分冰川与非冰川表面，在格陵兰地区取得了接近GIMP参考数据的检测精度。

    

    监测极地地区的冰川对于理解冰冻圈动态和海平面上升至关重要。然而，由于季节变化、大气效应以及冰川冰与其他土地覆盖类型之间的光谱相似性，基于卫星的冰川分割仍然具有挑战性。此外，代表异构极地环境的大型标注数据集的稀缺也限制了相关研究的进展。我们提出了一种物理信息光谱融合方法用于冰川分割。该方法结合了自主光谱指数融合选择（ASFS）技术，通过评估候选光谱指数组合，确定能够有效区分冰川与非冰川表面的融合方案。在留出的格陵兰空间测试区块上，该方法达到0.786的精确率和0.894的召回率；其预测的冰川覆盖比例（2.73%）接近格陵兰冰盖制图项目（GIMP）参考数据中2.40%的冰覆盖比例。

    arXiv:2612.29946v1 Announce Type: cross  Abstract: Monitoring glaciers in polar regions is essential for understanding cryosphere dynamics and sea-level rise. However, satellite-based glacier segmentation remains challenging because of seasonal variation, atmospheric effects, and spectral similarities between glacier ice and other land-cover types. Progress is also limited by the scarcity of large annotated datasets representing heterogeneous polar environments. We propose a physics-informed spectral-fusion method for glacier segmentation. It incorporates Autonomous Spectral Index Fusion Selection (ASFS), which evaluates candidate spectral-index combinations to identify an effective fusion for distinguishing glacier from non-glacier surfaces. On held-out Greenland spatial blocks, the method achieves 0.786 precision and 0.894 recall; its predicted glacier-positive proportion (2.73%) is close to the 2.40% ice proportion in the Greenland Ice Mapping Project (GIMP) reference. It also achie
    
[^183]: 布尔格上的多模态融合：从局部上下文依赖到全局高阶交互

    Multimodal Fusion on the Boolean Lattice: From Local Context Dependence to Global Higher-Order Interactions

    [https://arxiv.org/abs/2612.29940](https://arxiv.org/abs/2612.29940)

    提出在布尔格上形式化多模态融合的方法LatFuse，通过自底向上构建每个模态子集的融合表示，将局部上下文依赖结构化为全局高阶交互作用，在多组学分类、情感分析和语义分割等基准上全面超越最强基线。

    

    在多模态融合中，一个模态的边际贡献可能依赖于已经存在的模态组合，这一组合定义了它的上下文。将融合视为模态子集上的向量值集合函数表明，这种上下文依赖等价于二阶或更高阶的交互作用。因此，我们在模态子集的布尔格上发展了一种多模态融合的表述方法，通过结构化局部上下文依赖来捕获全局高阶交互作用。基于这一表述，我们提出了LatFuse，它在布尔格上以自底向上的方式为每个模态子集构建融合表示，并将单模态扩展作为可复用的融合单元。在包含三个或四个模态、涵盖多组学分类、情感分析和语义分割的四个基准测试中，LatFuse在所有任务指标上都优于最强的基线方法。通过构建每个（原文在结尾处被截断）

    arXiv:2612.29940v1 Announce Type: new  Abstract: In multimodal fusion, a modality's marginal contribution can depend on the combination of modalities already present, which defines its context. Viewing fusion as a vector-valued set function over modality subsets shows that this context dependence is equivalent to interactions of order two or higher. We therefore develop a formulation of multimodal fusion on the Boolean lattice of modality subsets, capturing global higher-order interactions by structuring local context dependence. Building on this formulation, we introduce LatFuse, which constructs fused representations for each subset of modalities in a bottom-up manner on the Boolean lattice, using single-modality extensions as reusable units for fusion. Across four benchmarks comprising three or four modalities and spanning multiomics classification, sentiment analysis, and semantic segmentation, LatFuse outperforms the strongest baselines on all task metrics. By constructing every s
    
[^184]: 超越端点的学习：过渡态信息反应表征的基准测试与学习

    Learning Beyond the Endpoints: Benchmarking and Learning Transition-State-Informed Reaction Representations

    [https://arxiv.org/abs/2612.29929](https://arxiv.org/abs/2612.29929)

    该论文提出TSIRL基准与学习框架，系统验证了过渡态结构信息对反应表征和势垒预测的显著增益，并给出两种仅依赖反应物和产物结构的端点条件部署策略以在实际应用中利用这一收益。

    

    表征学习是化学机器学习的核心，然而仅从反应物和产物结构进行学习，使得有关中间转化过程的信息未被充分挖掘。我们研究了过渡态（TS）信息能在多大程度上提升反应表征的质量，以及当部署时外部仅提供反应物和产物结构的情况下，这些收益如何被利用。我们提出了过渡态信息表征学习，这是一个用于衡量参考过渡态结构直接预测价值、并评估两种端点条件部署策略的基准与学习框架。该基准包含四个经过审核的反应数据集，具有对齐的反应物、产物和过渡态结构、固定的数据划分，以及用于反应势垒预测的五个评估指标。我们考察了两种复用在反应物、产物和参考过渡态结构上训练的共享分子编码器的方法（原文摘要在此处截断）。

    arXiv:2612.29929v1 Announce Type: new  Abstract: Representation learning is central to machine learning for chemistry, yet learning from reactant and product structures alone leaves information about the intervening transformation underexplored. We investigate how much transition-state (TS) information benefits reaction representations and how these benefits can be used when only reactant and product structures are externally supplied at deployment. We introduce Transition-State-Informed Representation Learning (TSIRL), a benchmark and learning framework for measuring the direct predictive value of reference TS structures and evaluating two endpoint-conditioned deployment strategies. The benchmark comprises four audited reaction datasets with aligned reactant, product, and TS structures, fixed partitions, and five evaluation metrics for reaction barrier prediction. We examine two ways to reuse a shared molecular encoder trained on reactants, products, and reference TS structures with b
    
[^185]: 从发现到精通：大规模并行强化学习中的经验回放预算重分配

    From Discovery to Mastery: Reallocating the Replay Budget in Massively Parallel Reinforcement Learning

    [https://arxiv.org/abs/2612.29924](https://arxiv.org/abs/2612.29924)

    该论文识别出大规模并行强化学习中的“发现-精通”鸿沟，并提出REAP采样机制，通过依据正的中心化剩余回报重分配经验回放预算，在不增加交互或更新成本的情况下加速策略掌握已发现的高质量行为。

    

    大规模并行交互使得罕见成功行为能够被用于学习，然而发现这些行为并不能确保策略学会复现它们。我们识别出一种“发现-精通”鸿沟：策略只有在显著延迟之后才能可靠地复现已发现的高质量行为，或者根本无法在训练预算内做到这一点。我们发现，提高成功经验在回放中的占比可以在不增加交互或更新预算的情况下加速学习并实现任务成功，这表明对该类经验的暴露不足是导致这一鸿沟的原因之一。基于这些发现，我们提出了回报引导的回放预算重分配（REAP），这是一种通用的采样机制，它将基础采样分布与一个与正的中心化剩余回报成比例的分布相混合。其基于回报的评分在每个回合结束时根据观测到的奖励仅计算一次，并在训练过程中保持不变。

    arXiv:2612.29924v1 Announce Type: new  Abstract: Massively parallel interaction makes rare successful behavior available for learning, yet discovering these behaviors does not ensure that a policy learns to reproduce them. We identify a discovery-mastery gap: policies learn to reliably reproduce discovered high-quality behaviors only after substantial delays or fail to do so within the training budget. We find that increasing the replay share of successful experience can accelerate learning and enable task success without increasing interaction or update budgets, suggesting that insufficient exposure to such experience contributes to this gap. Motivated by these findings, we propose return-guided reallocation of the replay budget (REAP), a generic sampling mechanism that mixes a base sampling distribution with one proportional to positive centered return-to-go. Its return-based scores are computed once from observed rewards when each episode ends and remain fixed as training proceeds. 
    
[^186]: 基于严格正则评分的决策感知贝叶斯主动学习

    Decision-Aware Bayesian Active Learning with Strictly Proper Scores

    [https://arxiv.org/abs/2612.29920](https://arxiv.org/abs/2612.29920)

    该论文提出 DUSAL 框架，将归一化贝叶斯决策价值融入严格正则评分，使贝叶斯主动学习在评估标注价值时同时考虑预测改进与决策后悔，从而在分类任务中有效降低决策后悔。

    

    一个能显著改进概率估计的标签，可能并不会改变首选动作。那么贝叶斯主动学习者应如何评价一个能改变决策的较小改进？我们提出了面向分类任务的 DUSAL 框架，其中动作集合是有限的，且每个动作与结果都对应明确的效用。DUSAL-Hard 在严格正则评分的势函数中加入归一化的贝叶斯决策价值，所得评分在期望意义上以预测散度与按比例缩放的决策后悔之和来惩罚错误报告的概率。在所述凸类范围内，该恒等式在仿射项范围内唯一确定了这种增强形式。在精确贝叶斯更新下，标签的价值可分解为期望预测改进与基于新信息采取行动的期望价值两部分。DUSAL-Soft 还能够区分那些不改变首选动作的更新。在受控的有限模型中，这些机制降低了决策后悔，并揭示了一种权衡（原文摘要在此处截断）。

    arXiv:2612.29920v1 Announce Type: cross  Abstract: A label that substantially improves a probability estimate may leave the preferred action unchanged. How should a Bayesian active learner value a smaller improvement that changes the decision? We introduce DUSAL for classification with a finite set of actions and a specified utility for each action and outcome. DUSAL-Hard adds normalized Bayes value to the potential of a strictly proper score. The resulting score penalizes misreported probabilities in expectation by the sum of predictive divergence and scaled decision regret. Within the stated convex class, this identity determines the augmentation up to affine terms. Under exact Bayesian updating, the value of a label separates into expected predictive improvement and the expected value of acting on the new information. DUSAL-Soft can also distinguish updates that leave the preferred action unchanged. In controlled finite models, these mechanisms reduce decision regret and expose a tr
    
[^187]: ASPIRE：一种基于广义Schur补吸收的权重空间编程系统

    ASPIRE: A Weight-Space Programming System via Generalized Schur-Complement Absorption

    [https://arxiv.org/abs/2612.29914](https://arxiv.org/abs/2612.29914)

    ASPIRE提出了一个基于广义Schur补吸收的权重空间编程框架，通过识别预训练神经网络中的功能冗余神经元并计算补偿性权重更新，实现新行为的精确写入同时保留现有能力。

    

    我们提出了ASPIRE，一个用于权重空间编程的数学框架，它利用Schur补来发现并利用预训练神经网络中的功能冗余。深度神经网络长期以来被视为黑盒，其学习到的能力分布并纠缠在数百万甚至数十亿个参数之中。即使能够完全访问其权重，仍然难以确定新行为可以写入何处、相应的权重应如何修改，以及如何保留已有能力。我们的关键洞察是：即使是完全活跃的神经元，当它们的集体贡献能够被其他神经元重构时，也可能在功能上是冗余的。基于这一观察，我们开发了广义Schur补吸收，它量化了腾出所选神经元的代价，并计算补偿性的权重更新，以在指定的局部条件下最小化重构误差。

    arXiv:2612.29914v1 Announce Type: new  Abstract: We propose ASPIRE, a mathematical framework for weight-space programming that uses the Schur complement to uncover and exploit functional redundancy in pretrained neural networks. Deep neural networks have long been regarded as black boxes, with their learned capabilities distributed and entangled across millions or billions of parameters. Even with full access to their weights, it remains difficult to determine where a new behavior can be written, how the corresponding weights should be modified, and how existing capabilities can be preserved. Our key insight is that even fully active neurons can be functionally redundant when their collective contribution can be reconstructed by other neurons. Building on this observation, we develop Generalized Schur-Complement Absorption (G-Schur), which quantifies the cost of vacating selected neurons and computes compensatory weight updates that minimize reconstruction error under a specified local
    
[^188]: 一种冷启动、状态感知的时间序列分解工作流

    A Cold-Start, Regime-Aware Workflow for Time-Series Decomposition

    [https://arxiv.org/abs/2612.29912](https://arxiv.org/abs/2612.29912)

    提出了tseda探索性工作流，能够在时间序列分解前先验证平滑的潜在结构是否真实存在，判断分解是否合理，并在数据为随机持续性或噪声时引导分析人员采用更合适的方法。

    

    在时间序列中寻找平滑的方差成分是时间序列分析中的常见步骤。分析人员通常假设这种趋势或周期性结构存在，并在未事先验证该假设的情况下对原始数据进行分解；这样即使潜在的变差本质上是随机的，也可能保留一个看似合理的成分，从而对模型选择和结果解释产生相应影响。本文提出了\pkg{tseda}，一个面向人类分析人员的探索性工作流，用于检查不熟悉的、规则采样的单变量时间序列。\pkg{tseda}能够告知分析人员数据是否支持平滑的潜在结构、是否值得进行分解。如果分解是合适的，它将继续执行分解过程。当分析表明存在随机持续性或噪声时，它会引导分析人员转向适合处理这些过程的方法。本文利用真实世界数据集评估和模拟对该工作流进行了系统性评估。

    arXiv:2612.29912v1 Announce Type: new  Abstract: Finding smooth variance components in a time series is a common step in time series analysis. Analysts often assume that such trend or periodic structure exists and decompose the raw data without first verifying that assumption; a plausible component can then be retained even when the underlying variation is stochastic, with consequential effects on model selection and interpretation. This paper presents \pkg{tseda}, an exploratory workflow for a human analyst examining an unfamiliar, regularly sampled univariate series. \pkg{tseda} tells the analyst whether smooth underlying structure is supported and decomposition is warranted. If decomposition is appropriate, it proceeds with the decomposition. When the analysis indicates stochastic persistence or noise, it directs the analyst instead toward methods suited to those processes.   This paper presents a systematic evaluation of the workflow using real-world dataset assessments and simulat
    
[^189]: 界定幻象：基于溯源的入侵检测中精度膨胀、可复现性与鲁棒性的形式化与实证分析

    Bounding the Illusion: A Formal and Empirical Account of Precision Inflation, Reproducibility, and Robustness in Provenance-Based Intrusion Detection

    [https://arxiv.org/abs/2612.29907](https://arxiv.org/abs/2612.29907)

    本文首次为基于溯源的入侵检测中“两跳匹配”评估惯例导致的精度膨胀推导出无分布的理论界（膨胀因子至少为一，上界为两跳邻域平均大小除以召回率），并通过四个检测器的实证评估量化了宽松匹配与严格节点级匹配之间的性能差异。

    

    基于溯源的入侵检测系统在DARPA基准测试上通常报告0.90以上的精确率。许多检测器只有在攻击在系统中传播之后才能识别攻击，因此其警报可能指向邻近节点而非攻击节点本身。因此，若干研究将落在真实攻击节点两跳范围内的检测视为正确检测。本文研究了这一评估惯例对所报告检测性能的影响。我们推导了在两跳匹配下精确率膨胀的无分布理论界：膨胀因子始终至少为一，其上界由真实攻击节点周围两跳邻域的平均大小除以检测器的召回率所限定，且无需对攻击节点在图中的分布方式做任何假设。我们还评估了四个入侵检测器在两跳匹配和严格节点级匹配下的表现，以量化两种评估方式之间的差异。

    arXiv:2612.29907v1 Announce Type: cross  Abstract: Provenance-based intrusion detection systems often report precision above 0.90 on DARPA benchmarks. Many detectors identify attacks only after they have propagated through the system, so their alerts may point to nearby nodes rather than the attack node itself. Several studies therefore consider a detection correct if it falls within two hops of a ground-truth attack node. This paper investigates the impact of this evaluation convention on reported detection performance. We derive a distribution-free bound on precision inflation under two-hop matching: the inflation factor is always at least one, and is bounded above by the mean size of the two-hop neighborhood around a ground-truth attack node, divided by the detector's recall, with no assumption needed about how attack nodes are distributed in the graph. We also evaluate four intrusion detectors under both two-hop matching and strict node-level matching to quantify the difference bet
    
[^190]: 面向重尾噪声期望约束优化的信赖域内点随机序列二次规划方法

    Trust-Region Interior-Point Stochastic Sequential Quadratic Programming for Expectation Constrained Optimization with Heavy-Tailed Noise

    [https://arxiv.org/abs/2612.29905](https://arxiv.org/abs/2612.29905)

    该论文提出了信赖域内点随机序列二次规划方法（TR-IP-SSQP），通过结合基于动量的随机估计与定制归一化技术，在仅要求噪声具有有界p阶矩（p∈(1,2]）的重尾噪声条件下，实现了对含等式和不等式期望约束的随机非线性优化问题的有效求解。

    

    我们提出了一种信赖域内点随机序列二次规划（TR-IP-SSQP）方法，用于求解同时包含等式和不等式期望约束的随机非线性优化问题，其中目标函数、约束函数及其导数无法精确获得，只能通过带噪声的随机样本进行访问。信赖域框架使得Hessian信息能够被直接（非正则化）使用，而不等式约束则通过基于对数障碍函数的内点策略处理，并采用预先设定的递减障碍参数序列。我们的算法允许随机估计中存在重尾噪声，仅要求噪声具有某个 $p\in(1,2]$ 的有界 $p$ 阶矩。为应对这一具有挑战性的噪声环境，我们将基于动量的随机估计与针对信赖域SSQP设置定制的归一化技术相结合。在标准假设下，该算法可保证收敛性质。

    arXiv:2612.29905v1 Announce Type: cross  Abstract: We propose a trust-region interior-point stochastic sequential quadratic programming (TR-IP-SSQP) method for solving stochastic nonlinear optimization problems with both equality and inequality expectation constraints, where the objective and constraint functions and their derivatives are not available exactly and can be accessed only through noisy stochastic samples. The trust-region framework enables the direct (unregularized) use of Hessian information, while inequality constraints are handled via an interior-point strategy based on a logarithmic barrier function with a prescribed decaying barrier parameter sequence. Our algorithm allows heavy-tailed noise in the stochastic estimates, requiring only bounded $p$-th moments for some $p\in (1,2]$. To address this challenging noise regime, we combine momentum-based stochastic estimates with a normalization technique tailored to the trust-region SSQP setting. Under standard assumptions, 
    
[^191]: ViRaD：基于几何一致性从视觉基础模型学习4D雷达语义

    ViRaD: Learning 4D Radar Semantics from Vision Foundation Model with Geometric Consistency

    [https://arxiv.org/abs/2612.29900](https://arxiv.org/abs/2612.29900)

    提出了首个以逐点粒度将视觉基础模型蒸馏到4D雷达的框架ViRaD，通过解决雷达点投影与图像区域之间的几何不一致性问题，实现训练时利用相机监督、推理时仅需雷达的鲁棒语义感知。

    

    4D雷达在恶劣天气和光照条件下的鲁棒感知方面极具吸引力，尤其是在仅依赖雷达进行推理的场景中。然而，由于雷达点云稀疏且噪声大、标注稀缺，学习逐点语义十分困难。同步的相机图像可以在训练阶段提供密集的监督信号，而推理时无需视觉输入，这促使人们将视觉基础模型的表征迁移到雷达上。然而，我们证明直接的点到像素蒸馏即使在多个数据集上扩大预训练规模，也无法超越从头训练的效果。其关键挑战在于几何不一致性：投影后的雷达回波点可能并不对应图像中描绘同一物理表面的区域，从而导致不可靠的视觉监督。我们提出了ViRaD，这是首个以逐点粒度将视觉基础模型蒸馏到4D雷达的框架，其结合了保点的稀疏雷达处理与几何一致性约束（摘要原文在此处截断）。

    arXiv:2612.29900v1 Announce Type: cross  Abstract: 4D radar is attractive for robust perception under adverse weather and lighting, particularly when radar-only inference is required. Yet learning per-point semantics is difficult because radar point clouds are sparse and noisy, while annotations are scarce. Synchronized camera images provide dense training-time supervision without requiring vision at inference, motivating the transfer of vision foundation model representations to radar. However, we show that direct point-to-pixel distillation fails to outperform training from scratch, even when pre-training is scaled across multiple datasets. The key challenge is geometric inconsistency: a projected radar return may not correspond to the image region depicting the same physical surface, resulting in unreliable visual supervision. We present ViRaD, the first framework to distil a vision foundation model into 4D radar at per-point granularity. ViRaD combines a point-preserving sparse rad
    
[^192]: Fair-LoRA：面向公平性感知的医学视觉-语言模型微调的统一LoRA框架

    Fair-LoRA: A Unified LoRA Framework for Fairness-Aware Medical Vision-Language Model Fine-Tuning

    [https://arxiv.org/abs/2612.29898](https://arxiv.org/abs/2612.29898)

    该论文提出Fair-LoRA统一框架，通过低秩适应（LoRA）将群体感知重加权、公平性正则化及混合策略等多种公平性目标融入医学视觉-语言模型微调，并利用可微的软准确率实现基于梯度的公平性优化，有效减少不同患者亚组间的性能差异。

    

    视觉-语言模型在医学诊断中展现出巨大前景，然而在人口统计学上不平衡的临床数据集上进行微调可能会放大不同患者亚组之间的性能差异。此外，许多现有的公平性干预措施依赖于全模型微调，这对于拥有数十亿参数的基础模型来说通常不切实际。我们提出了Fair-LoRA，这是一个通过低秩适应整合多种公平性目标的统一框架，包括群体感知重加权、公平性正则化以及结合两者的混合策略。在我们前期工作的基础上，我们使用软准确率——一种亚组准确率的可微近似——来实现基于亚组准确率差距的公平性正则化器的梯度优化。在跨种族群体的青光眼检测和跨种族群体的心脏肥大检测实验中，Fair-LoRA 减少了亚组间的性能差异。

    arXiv:2612.29898v1 Announce Type: cross  Abstract: Vision-language models (VLMs) show strong promise for medical diagnosis, yet fine-tuning on demographically imbalanced clinical datasets can amplify performance disparities across patient subgroups. Moreover, many existing fairness interventions rely on full-model fine-tuning, which is often impractical for billion-parameter foundation models. We propose Fair-LoRA, a unified framework that incorporates multiple fairness objectives through Low-Rank Adaptation (LoRA), including group-aware reweighting (GroupDRO-LoRA), fairness regularization (FR-LoRA), and a hybrid strategy that combines both (HF-LoRA). Building on our preliminary work, we use soft accuracy, a differentiable approximation of subgroup accuracy, to enable gradient-based optimization of fairness regularizers based on subgroup accuracy gaps. Experiments on glaucoma detection across ethnicity groups and cardiomegaly detection across race groups show that Fair-LoRA reduces sub
    
[^193]: TREFIN：通过类型化状态动力学实现可解释的金融预测

    TREFIN: Interpretable Financial Forecasting through Typed State Dynamics

    [https://arxiv.org/abs/2612.29895](https://arxiv.org/abs/2612.29895)

    该论文提出TREFIN概率框架，通过类型化状态动力学将资产概念、残差依赖与市场条件联合演化建模，利用未来测量监督预测状态并输入重尾收益解码器，实现可解释的金融预测，并提供了不变状态域、误差传播界限等系统级理论保证。

    

    一个可解释的金融预测应当揭示其所依赖的可测量状态。我们提出了TREFIN（面向金融预测的类型化关系演化），这是一个概率框架，通过可观测因子的测量程序将资产概念、残差依赖和市场条件联系起来。概念与带符号的残差图共同演化，方向性量和风险类量具有各自不同的传播规则。未来测量结果对预测状态进行监督，预测状态是连接非对称重尾收益解码器的唯一信息接口。一个系统级定理确立了不变状态域、分布有效性、有限时域误差传播以及条件性下行规模响应。明确的五步界限在给定扰动和转移缺陷预算下量化了局部状态和分布敏感性。在包含32个资产的FinMultiTime面板上，学习到的概念轨迹……（原文在此处截断）

    arXiv:2612.29895v1 Announce Type: new  Abstract: An interpretable financial forecast should expose the measurable state on which it depends. We introduce TREFIN (Typed Relational Evolution for Financial Forecasting), a probabilistic framework that links asset concepts, residual dependence, and market conditions through an observed-factor measurement procedure. Concepts and a signed residual graph evolve jointly, with distinct propagation rules for directional and risk-like quantities. Future measurements supervise the predicted states, which provide the sole information interface to an asymmetric, heavy-tailed return decoder. A system-level theorem establishes invariant state domains, distributional validity, finite-horizon error propagation, and a conditional downside-scale response. Explicit five-step bounds quantify local state and distributional sensitivity under stated perturbation and transition-defect budgets. On the 32-asset FinMultiTime panel, learned concept trajectories redu
    
[^194]: 面向类增量无监督域自适应的基于聚类的伪标签策略

    Clustering based Pseudo Labeling Strategy for Class Incremental Unsupervised Domain Adaptation

    [https://arxiv.org/abs/2612.29888](https://arxiv.org/abs/2612.29888)

    该论文提出了一种在类增量无监督域自适应中基于高斯混合模型聚类的伪标签策略，以在保留有用知识的同时学习新类别，缓解灾难性遗忘与负迁移问题。

    

    类增量无监督域自适应（CI-UDA）是一个研究领域，其目标是在利用带标签源域数据的基础上，将模型适配到无标签的目标域。目标域数据一旦被模型处理后就无法再次访问，从而导致对先前已学习类别的灾难性遗忘。为解决这一问题，现有研究采用原型（prototypes）来存储目标样本以供持续访问。然而，尽管原型缓解了这一问题，它们也可能保留无效知识，从而阻碍新类别的学习，这一问题被称为“负迁移”。因此，CI-UDA 领域的研究者必须在保留有用知识与提高训练准确性之间取得平衡。我们在 CI-UDA 框架内提出了一种新颖的伪标签方法，称为基于聚类的伪标签。基于该方法，我们实现了一种名为 CPL-GMM 的方法，该方法采用高斯混合模型（GMM）聚类。我们的方法进行了评估……（原文摘要在此处截断）

    arXiv:2612.29888v1 Announce Type: cross  Abstract: Class-Incremental Unsupervised Domain Adaptation (CI-UDA) is a research area interested in adapting a model to an unlabeled target domain by leveraging labeled source domain data. Once target domain data is processed by the model, it becomes inaccessible, leading to catastrophic forgetting of previously learned classes. To address this, existing research employs prototypes to store target samples for continuous access. However, while prototypes mitigate this issue, they can also retain ineffective knowledge, hindering the learning of new classes, a problem known as `negative transfer.' Therefore, researchers in CI-UDA must balance retaining useful knowledge and improving training accuracy. We propose a novel pseudo-labeling approach called clustering-based pseudo-labeling (CPL) within the CI-UDA framework. Based on this approach, we implement a method named CPL-GMM which uses Gaussian Mixture Model (GMM) clustering. Our method is evalu
    
[^195]: Orchelio：面向本地与商业大语言模型的优先级感知、提示盲路由

    Orchelio: Priority-Aware, Prompt-Blind Routing across Local and Commercial LLMs

    [https://arxiv.org/abs/2612.29874](https://arxiv.org/abs/2612.29874)

    论文提出Orchelio路由器，在用户设定的质量、成本和速度优先级下，跨本地与商业大语言模型为每个请求匹配合适的模型或模型组合，且无需读取提示内容，实现降本提速的同时几乎不损失准确性。

    

    大语言模型在能力、成本和延迟方面差异巨大，涵盖本地开源权重模型和商业API，而后者的价格相差两个数量级。前沿模型在困难请求上确实物有所值，但并非每个请求都是困难的，因此将每个请求路由到合适的模型可以在几乎不损失准确性的情况下节省成本和时间。然而，现有的路由器只优化单一权衡，随着模型变化而过时，将本地模型与商业模型割裂开来，或者需要读取提示内容。我们提出了Orchelio，这是一个路由器，它在用户设定的质量、成本和速度优先级下，将每个请求匹配到跨越本地和商业LLM的模型或模型组合。用户机器上的软件将每个请求分类到少量类别中，仅向云服务发送简短的特征记录，云服务保存着集中测量的性能表，并返回一个执行计划供本地使用用户自己的密钥运行。提示和响应……（摘要在此处截断）

    arXiv:2612.29874v1 Announce Type: cross  Abstract: Large language models (LLMs) vary widely in capability, cost, and latency, spanning local open-weight models and commercial APIs whose prices differ by two orders of magnitude. Frontier models earn their price on hard requests, but not every request is hard, so routing each request to a suitable model saves cost and time at little loss of accuracy. But existing routers optimise one trade-off, go stale as models change, split local from commercial models, or read the prompt. We present Orchelio, a router that matches each request to a model or combination of models across local and commercial LLMs under a user-set priority over quality, cost, and speed. Software on the user's machine classifies each request into a small set of categories and sends only a short feature record to a cloud service, which holds a centrally measured performance table and returns an execution plan to run locally with the user's own keys. Prompts and responses 
    
[^196]: 时间紧迫时的快速思考：在时间约束下训练推理型大语言模型

    Thinking Fast When You Have No Time: Training Reasoning LLMs Under Time Constraints

    [https://arxiv.org/abs/2612.29871](https://arxiv.org/abs/2612.29871)

    该论文提出将多个问题打包进同一提示词并共享回复 token 预算，让强化学习训练的推理模型在没有任何显式长度惩罚的情况下，自发涌现出更短的思维链以降低推理成本。

    

    推理型语言模型通过生成长思维链获得很高的准确率，但这些思维链主导了推理成本。先前的工作通过显式机制来降低这一成本，例如长度惩罚、提前退出机制，或通过蒸馏得到较短的思维链来约束输出长度。在这项工作中，我们假设更简短的回复可以从训练环境的结构中隐式地涌现出来——方法是将多个问题组合进同一个提示词中，并在共享的回复预算（以回复 token 数量衡量）下进行训练，而不使用任何显式的基于长度的目标函数。我们通过使用强化学习对语言模型进行后训练、让其解答多问题测验来检验这一假设。我们将既有数据集中的问题组合成五题一组的提示词，构建了 GSM8K-Quiz、Math-Quiz 和 SVAMP-Quiz 三个数据集。至关重要的是，该预算并非针对每个问题均匀强制执行，因此策略可以自由地为某些问题分配更多的推理……

    arXiv:2612.29871v1 Announce Type: cross  Abstract: Reasoning language models achieve strong accuracy by generating long chain-of-thought (CoT) traces, but these traces dominate inference cost. Prior work reduces this cost using explicit mechanisms such as length penalties, early-exit mechanisms, or distilled shorter traces that constrain output length. In this work, we hypothesize that shorter responses can emerge implicitly from the structure of the training environment by grouping multiple questions into a single prompt together under a shared response budget (measured in response tokens) without any explicit length-based objective. We test this hypothesis by post-training language models using reinforcement learning to solve multi-question quizzes. We construct GSM8K-Quiz, Math-Quiz, and SVAMP-Quiz by grouping questions from established datasets into five-question prompts. Crucially, the budget is not uniformly enforced for each question, so the policy is free to spend more reasonin
    
[^197]: KDDM：库尔莫托决策扩散模型

    KDDM:Kuramoto Decision Diffusion Models

    [https://arxiv.org/abs/2612.29864](https://arxiv.org/abs/2612.29864)

    本文提出KDDM，一种受物理启发的决策扩散模型，通过库尔莫托同步动力学将时空依赖性显式编码进扩散的前向与反向过程，在不牺牲轨迹质量的前提下从理论上优于以往方法。

    

    基于扩散的决策方法因能够生成丰富、多模态的轨迹而呈现出爆炸式的发展。然而，现有框架通过随机加噪抹去了机器人数据中的结构信息，而这种结构对于动作的流畅性和非短视规划至关重要，随后又仅以概率方式对其进行去噪或恢复。本文旨在解决在不牺牲轨迹质量的前提下，将时空依赖性融入扩散过程（即前向和反向过程）的问题。在Song等人工作的基础上并加以改进，我们提出了KDDM，一种受物理启发的扩散范式，通过基于库尔莫托模型的同步机制显式地编码信息。通过两个巧妙的技巧来调和朗之万动力学与库尔莫托动力学相互交织的演化链，我们证明了KDDM能够优雅地收敛到期望的结果，并在理论上优于先前的方法。此外，我们还将KDDM扩展到ODE加速（采样）……

    arXiv:2612.29864v1 Announce Type: cross  Abstract: Diffusion-based decision making has seen explosive popularity due to the ability in producing rich, multimodal trajectories. However, existing frameworks erase the structure of robotic data, which is critical for action fluidity and non-myopic planning, through stochastic noising, then denoise or recover it only probabilistically. This paper aims to address the problem of incorporating spatio-temporal dependencies into the diffusion processes (i.e., forward and reverse), without sacrificing trajectory quality. Building upon and improving the work of Song et al., we propose KDDM, a physics-inspired diffusion paradigm that explicitly encodes the information through Kuramoto-based synchronization. By two neat tricks to harmonize the intertwined chains of Langevin and Kuramoto dynamics, we prove that KDDM elegantly converges to the desired outcome and theoretically outperforms prior approaches. Furthermore, we extend KDDM to ODE-accelerate
    
[^198]: 轨道混沌图作为连续介质动力学基础模型可迁移性的测试

    Orbital Chaos Maps as a Test of Transferability in Continuum-Dynamics Foundation Models

    [https://arxiv.org/abs/2612.29861](https://arxiv.org/abs/2612.29861)

    该研究构建太阳-木星系统的MEGNO轨道混沌图，用于检验连续介质动力学基础模型Walrus的跨领域迁移能力，发现零样本预测无法恢复相位相关的混沌结构。

    

    在偏微分方程（PDE）控制的物理系统上训练的基础模型，在预测流体、热和弹性场的演化方面已展现出良好前景。我们研究了这些模型学到的表示能否迁移到一个结构上截然不同的问题：绘制太阳-木星系统中的轨道混沌。我们利用MEGNO混沌指标，在木星共轨区域及其周边构建了以半长轴和偏心率为坐标的二维轨道稳定性图。尽管这些图类似于连续物理场，但每个网格点都是通过独立的轨道积分生成的，而非通过局部空间耦合产生。我们使用这些图来评估预训练的连续介质动力学基础模型Walrus，涵盖两种变化模式：轨道相位的变化（相位偏移）和积分时间的增加（时间变化）。零样本预测无法恢复相位相关的结构，但仍保留了相当程度的……

    arXiv:2612.29861v1 Announce Type: new  Abstract: Foundation models trained on PDE-governed physical systems have shown promise in predicting the evolution of fluid, thermal, and elastic fields. We investigate whether their learned representations transfer to a structurally different problem: mapping orbital chaos in the Sun--Jupiter system. Using the MEGNO chaos indicator, we construct two-dimensional maps of orbital stability over semi-major axis and eccentricity in the Jovian co-orbital region and its surroundings. Although these maps resemble continuous physical fields, each grid point is generated by an independent orbital integration rather than through local spatial coupling. We use these maps to evaluate Walrus, a pretrained continuum-dynamics foundation model, across two modes of variation: changes in orbital phase (phase-offset) and increasing integration time (temporal). \textbf{Zero-shot prediction fails to recover the phase-dependent structure, while retaining substantial f
    
[^199]: 概念在何处激发：空间定位的概念瓶颈模型

    Where Concepts Fire: Spatially Grounded Concept Bottleneck Models

    [https://arxiv.org/abs/2612.29859](https://arxiv.org/abs/2612.29859)

    提出SpG-CBM，一种利用Grounding-DINO边界框监督、联合学习概念预测与概念热力图的空间定位概念瓶颈模型，在多个数据集上取得最优分类准确率，并支持用户通过干预概念热力图来纠正模型预测。

    

    概念瓶颈模型（CBM）通过人类可解释的概念来解释预测结果，但通常无法揭示这些概念在图像中出现的位置，这使得验证概念预测背后的视觉证据变得困难。为了解决这一局限性，我们提出了SpG-CBM，这是一种具有空间定位能力的概念瓶颈模型，它利用Grounding-DINO提供的边界框监督，联合学习概念预测和概念热力图。SpG-CBM通过一个稀疏线性层，将池化后的热力图与全局概念预测相结合用于分类。这一设计使用户能够查看概念预测背后的空间证据，并对原生概念热力图进行干预以纠正模型预测。在CUB、ImageNet和Places365数据集上，SpG-CBM在各类概念瓶颈模型中取得了最佳分类准确率，相比最强的先前概念瓶颈模型，ANEC-5指标分别提升了0.51%、1.11%和3.97%。与人工标注的部位相比，其像素平均精度（pxAP）提升了23.57%。

    arXiv:2612.29859v1 Announce Type: cross  Abstract: Concept Bottleneck Models (CBMs) explain predictions through human-interpretable concepts, but typically do not reveal where these concepts appear in an image, making it difficult to verify the visual evidence behind concept prediction. To address this limitation, we introduce SpG-CBM, a spatially grounded CBM that jointly learns concept predictions and concept heatmaps using bounding box supervision from Grounding-DINO. SpG-CBM combines pooled heatmaps with global concept predictions for classification through a sparse linear layer. This design enables users to inspect the spatial evidence behind concept predictions and intervene on native concept heatmaps to correct model predictions. Across CUB, ImageNet and Places365, SpG-CBM achieves the best classification accuracy among CBMs, improving ANEC-5 over the strongest prior CBM by 0.51%, 1.11% and 3.97%. Against human-annotated parts, it raises pixel average precision (pxAP) by 23.57% 
    
[^200]: 基于RSDML和EST-SATRON的高效公平性分析与优化感知热应激风险预测系统

    An Efficient Fairness Analysis and Optimization-Aware Heat Stress Risk Forecasting System Using RSDML and EST-SATRON

    [https://arxiv.org/abs/2612.29857](https://arxiv.org/abs/2612.29857)

    本文提出了一个融合公平性分析的热应激风险预测系统HSRF，利用RSDML和EST-SATRON解决现有模型在儿童与成人、运动员与非运动员及不同BMI和体能水平人群间预测偏差的问题。

    

    热应激是指身体在过度热暴露下无法有效调节体温时所出现的一种生理状况，因此对其进行早期预测至关重要。然而，现有研究并未考察模型的性能在儿童与成人、运动员与非运动员、以及不同BMI和体能水平的人群之间是否存在差异，从而导致有偏差的风险预测。为此，本文提出了一种采用强化状态多样性最大化学习（RSDML）和基于回声状态时序自注意力转移的储备池优化网络（EST-SATRON）的公平性分析与优化感知热应激风险预测（HSRF）系统。首先，收集热应激数据，随后进行预处理和特征提取。接着，构建基于OILGAT的特征交互图。之后，从所构建的图中提取图属性。接下来，从预处理所提取的特征……（原文摘要在此处截断）

    arXiv:2612.29857v1 Announce Type: new  Abstract: A physiological condition that occurs when the body can't efficiently regulate its temperature under excessive heat exposure is Heat stress; thus, its early prediction is essential. Yet, existing works didn't investigate whether the model's performance differed among children and adults, athletes and non-athletes, or individuals with varying BMI and fitness levels, causing biased risk predictions. Thus, this paper proposes a fairness analysis and optimization-aware Heat Stress Risk Forecasting (HSRF) system using Reinforcement State Diversity Maximization Learning (RSDML) and Echo State Temporal-Self-Attention Transfer-based Reservoir Optimized Network (EST-SATRON). Firstly, the heat stress data is collected, followed by pre-processing and feature extraction. Next, an OILGAT-based feature-interaction graph is constructed. Afterward, from the constructed graph, the graph attributes are extracted. Next, the extracted features from pre-proc
    
[^201]: ForgeLM：一种基于求解器的钢框架设计语言模型

    ForgeLM: a solver-grounded language model for steel frame design

    [https://arxiv.org/abs/2612.29850](https://arxiv.org/abs/2612.29850)

    该论文提出ForgeLM，借鉴世界模型思想，在有限元结果上微调8B语言模型，使其在结构分析之前即可预测钢框架设计是否通过规范校核、违反哪些条文及控制构件，作为审查者可将合规设计比例提升12至28个百分点，作为搜索的验收测试可获得更轻的框架设计。

    

    语言模型设计智能体可能返回无法通过规范校核的结构设计，且没有任何迹象表明其不合格。借鉴基于模型的强化学习中的世界模型思想，我们在有限元结果上微调一个8B语言模型，使其在任何结构分析之前即可预测：一个承受单一荷载组合的平面钢框架是否通过规范校核、违反了哪些条文、以及哪个构件起控制作用。我们在一个包含479个问题、覆盖四个设计任务的基准上测试了该校核器的两种角色，该基准将与有限元引擎一同发布。作为通用语言模型所生成设计方案的审查者，它使每个任务上交付合规设计的比例提高了12至28个百分点。作为一次在不使用任何求解器结果的情况下削减钢材的搜索的验收测试，它返回的框架比直接生成更轻，且更接近优化器的参考重量，但合规性有所损失。校核器的预测保持在良好的校准范围内……

    arXiv:2612.29850v1 Announce Type: cross  Abstract: Language-model design agents can return a structural design that fails the code check with no sign that it does. Borrowing the world-model idea from model-based reinforcement learning, we fine-tune an 8B language model on finite-element results to predict, before any analysis, whether a planar steel frame under one load combination passes the code check, which provisions it fails and which member governs. We test this checker in two roles on a benchmark of 479 problems over four design tasks, which will be released with the finite-element engine. As a reviewer of a general-purpose language model's designs, it raises the share delivered compliant on every task, by 12 to 28 percentage points. As the acceptance test of a search that removes steel without any solver result, it returns frames lighter than direct generation and nearer an optimiser reference weight, at some loss of compliance. The checker's predictions stay calibrated inside 
    
[^202]: 用于少样本高保真流体动力学预测的掩码预训练卷积神经网络

    Masked Pretrained CNN for Few-Shot High-Fidelity Fluid Dynamics Prediction

    [https://arxiv.org/abs/2612.29844](https://arxiv.org/abs/2612.29844)

    该论文提出一种自监督掩码预训练框架，利用廉价的低保真流体模拟数据预训练CNN，仅需8个高保真样本微调即可实现高精度的高保真流体动力学预测。

    

    高保真流体动力学模拟对于理解复杂物理现象至关重要，但其计算成本往往高得令人望而却步。深度学习的最新进展表明，神经网络可以作为此类模拟的代理模型，但其准确性通常依赖于大量高保真训练数据。我们提出了一个自监督框架，利用廉价的、特定领域的低保真模拟数据来预训练神经网络，以用于下游的高保真预测。我们的方法在低保真数据上采用掩码预训练来学习流动模式的表示，随后仅使用少量高保真样本进行微调。我们在包括两个真实工程问题——翼型绕流和风电场流动——在内的基准测试上评估了该策略。仅使用八个高保真训练样本，预训练显著降低了翼型基准中全域密度和能量重建误差（摘要至此处截断）。

    arXiv:2612.29844v1 Announce Type: new  Abstract: High-fidelity fluid dynamics simulations are critical for understanding complex physical phenomena but are often prohibitively expensive to compute. Recent progress in deep learning has shown that neural networks can serve as surrogate models for such simulations, yet their accuracy typically relies on large amounts of high-fidelity training data. We propose a self-supervised framework that leverages inexpensive, domain-specific low-fidelity simulations to pretrain neural networks for downstream high-fidelity prediction. Our approach employs masked pretraining on low-fidelity data to learn representations of flow patterns, followed by fine-tuning with only a small number of high-fidelity examples. We evaluate this strategy on benchmarks including two realistic engineering problems: airfoil and wind-farm flows. With eight high-fidelity training instances, pretraining reduces whole-domain density and energy reconstruction errors in the air
    
[^203]: 理解二分类任务中秩1线性模型的稳定性边缘现象

    Understanding Edge of Stability in Rank-1 Linear Models for Binary Classification

    [https://arxiv.org/abs/2612.29835](https://arxiv.org/abs/2612.29835)

    本文通过将两层秩-1线性模型在二分类任务中的训练动力学简化为低维系统，严格证明了稳定性边缘行为在最简单的单数据点情形下不可能出现，从而深入揭示了该现象产生的条件与机制。

    

    深度学习优化的最新研究表明，许多使用实际步长 η 的梯度下降训练的神经网络架构表现出一种有趣的现象：损失函数 Hessian 矩阵的最大特征值 λ₁ᴴ 会上升并在稳定性阈值 2/η 附近振荡。轨迹的这两个阶段分别被称为“渐进锐化”和“稳定性边缘”。λ₁ᴴ 的振荡伴随着训练损失的非单调下降。在这项工作中，我们研究了在线性可分数据上进行二分类任务以最小化逻辑斯蒂损失的两层秩-1线性模型中的稳定性边缘现象。通过将模型的核心训练动力学刻画为一个低维系统，我们严格证明了在最简单的单数据点设置下不可能出现稳定性边缘行为。在两个数据点的情况下，我们在经验上观察到……（摘要原文在此处截断）

    arXiv:2612.29835v1 Announce Type: new  Abstract: Recent research in deep learning optimization reveals that many neural network architectures trained using gradient descent with practical step sizes, $\eta$, exhibit an interesting phenomenon where the top eigenvalue of the Hessian of the loss function, $\lambda_1^H$, increases to and oscillates about the stability threshold, $\frac{2}{\eta}$. The two parts of the trajectory are referred to as Progressive Sharpening and Edge of Stability. The oscillation in $\lambda_1^H$ is accompanied by a non-monotonically decreasing training loss. In this work, we study the Edge of Stability phenomenon in a two-layer rank-$1$ linear model for the binary classification task with linearly separable data to minimize logistic loss. By capturing the core training dynamics of our model as a low-dimensional system, we rigorously prove that Edge of Stability behavior is not possible in the simplest one datapoint setting. With two datapoints, empirically we o
    
[^204]: 基因组语言模型的对比鲁棒性

    Contrastive Robustness for Genome Language Models

    [https://arxiv.org/abs/2612.29828](https://arxiv.org/abs/2612.29828)

    该论文利用遗传密码特性构建同义与错义基因变体来评估基因组语言模型对核苷酸编辑的鲁棒性，并通过对比微调将同义翻转率降低约一半，但针对性对抗搜索仍然有效。

    

    像DNABERT-2这样的基因组语言模型（gLMs）具有广阔的应用前景，例如识别某段DNA序列是否编码抗生素耐药蛋白。然而，这些模型必须对不改变蛋白质的核苷酸级别编辑具有鲁棒性，才能在实际应用中安全使用。我们利用遗传密码的特性，为每个基因构建了同义、错义、无义、移码和随机变体。微调后的DNABERT-2在抗生素耐药基因分类任务上达到了97%的准确率。对于DNABERT-2和Nucleotide Transformer v2，我们发现相同规模的同义编辑与错义编辑之间的翻转率在统计上没有明确差异。我们使用同义样本作为正例、错义样本作为负例对DNABERT-2进行对比微调，结果表明这将同义翻转率大致降低了一半。然而，受DeepFool启发的针对性搜索即使在对比微调之后依然有效，且其找到的编辑可以迁移（摘要在此处截断）。

    arXiv:2612.29828v1 Announce Type: new  Abstract: Genome language models (gLMs) like DNABERT-2 offer promising applications such as identifying whether a DNA sequence encodes an antibiotic-resistance protein. However, these models should be robust to nucleotide-level edits that leave the protein unchanged before they are safe for practical use. We use properties of the genetic code to construct synonymous, missense, nonsense, frameshift, and random variants of each gene. Fine-tuned DNABERT-2 reaches 97% accuracy on antibiotic-resistance gene classification. For both DNABERT-2 and Nucleotide Transformer v2, we find no statistically clear difference in flip rates between synonymous and missense edits of the same size. We contrastively fine-tune DNABERT-2 with synonymous positives and missense negatives and show that this roughly halves the synonymous flip rate. However, a DeepFool-inspired targeted search remains effective even after contrastive fine-tuning, and the edits it finds transfe
    
[^205]: 工业中的智能体式神经符号AI：一种用于安全AI部署的NeSyOps方法论

    Agentic Neurosymbolic AI in Industry: A NeSyOps Methodology for Safe AI Deployment

    [https://arxiv.org/abs/2612.29823](https://arxiv.org/abs/2612.29823)

    本文提出NeSyOps方法论，论证神经符号AI是智能体式AI系统的自然架构，通过将大语言模型的敏捷灵活性与符号形式化方法（如自动推理）的可证明保证相结合，实现AI在安全关键工业领域的安全部署。

    

    神经符号AI将可靠的形式化推理与快速的神经机器学习相结合，为AI的设计、开发和部署提供了一种方法论。该方法论的关键优势在于能够对AI系统进行有原则的设计和形式化验证，从而使其可以安全地部署于工业界。基于大语言模型（LLM）的智能体模型使AI系统有望在工业界以前所未有的规模进行部署，这给那些在安全关键领域设计、开发，尤其是部署AI与机器学习系统和技术的人员带来了重大挑战。在本文中，我认为神经符号AI是智能体式AI系统的自然架构，它将LLM的敏捷性与灵活性同符号形式化方法（如自动推理）所提供的可证明保证相结合。作者通过一个基于软件工程、分阶段实施的工作流以及两个示例来阐述这一论点：其一是航空公司退款政策案例（摘要在此处截断）。

    arXiv:2612.29823v1 Announce Type: new  Abstract: Neurosymbolic AI brings together sound formal reasoning and fast neural-based machine learning to provide a methodology for AI design, development and deployment. Key advantages of this methodology are the principled design and formal verification of AI systems that can be safely deployed in industry. Large Language Model-based agent models have made AI systems potentially deployable at an unprecedented scale in industry. This raises significant challenges for those who design, develop and, more importantly, deploy AI and Machine Learning systems and technologies in safety-critical domains. In this paper, I argue that neurosymbolic AI is a natural architecture for agentic AI systems that combines LLM agility and flexibility with provable guarantees offered by symbolic formal methods like automated reasoning. I illustrate the argument by a staged software engineering-grounded workflow (NeSyOps) and two examples: an airline refund policy a
    
[^206]: 用强化学习教语言模型进行化疗剂量决策

    Teaching a Language Model to Dose Chemotherapy with Reinforcement Learning

    [https://arxiv.org/abs/2612.29817](https://arxiv.org/abs/2612.29817)

    本研究通过PPO微调开源语言模型在化疗模拟环境中进行剂量决策，发现修正奖励中缺失的死亡惩罚后，MedGemma将存活患者从54人提升至85人，用药减半即可匹配全剂量化疗效果，表现与传统强化学习相当但未超越。

    

    化疗剂量给药是一个控制问题：药物过少会让肿瘤生长，药物过多则会伤害健康组织。我们使用PPO对两个开源语言模型（Qwen3 8B和MedGemma 4B）进行微调，使其在AhnChemoEnv模拟器中选择化疗剂量，在单块消费级GPU上使用4位LoRA适配器，并在相同的100名未见过的模拟患者上测试每个策略。该环境的奖励机制实际上是在“奖励”让难治患者死亡，在此奖励下训练的模型学会了放弃治疗。在训练中加入恒定的死亡惩罚修正了这一问题，多挽救了23名患者。使用修正后的奖励，MedGemma将存活患者从54人提升至85人，在用药量减半的情况下达到了全剂量化疗的效果。一个小型传统PPO智能体能以更少的药物达到相同的存活率，因此在该模拟器中，语言模型可以比肩传统强化学习，但并未超越它。

    arXiv:2612.29817v1 Announce Type: cross  Abstract: Chemotherapy dosing is a control problem: too little drug lets the tumor grow, and too much harms healthy tissue. We fine-tune two open language models, Qwen3 8B and MedGemma 4B, with PPO to choose doses in the AhnChemoEnv simulator, using 4-bit LoRA adapters on one consumer GPU, and test every policy on the same 100 unseen simulated patients. The environment's reward pays a policy to let hard-to-treat patients die, and a model trained on it learned to stop treating. A constant death penalty during training fixes this and keeps 23 more patients alive. With the corrected reward, MedGemma improves from 54 to 85 surviving patients, matching full-dose chemotherapy with half the drug. A small conventional PPO agent reaches the same survival with less drug, so in this simulator the language model matches conventional RL but does not beat it.
    
[^207]: 随机系统中策略合成的学习引导形式化抽象

    Learning-Guided Formal Abstractions for Policy Synthesis in Stochastic Systems

    [https://arxiv.org/abs/2612.29810](https://arxiv.org/abs/2612.29810)

    该论文提出“学习引导抽象”方法，利用强化学习策略定位有前景的状态-动作区域并在其上构建可靠的集值MDP抽象，从而将强化学习的可扩展性与形式化抽象的可认证保证相结合，为连续状态-动作空间的随机系统合成具有概率保证下界的策略。

    

    我们研究具有到达-规避（reach-avoid）目标的非线性随机控制问题，该问题被建模为连续状态-动作空间上的马尔可夫决策过程（MDP）。我们的目标是计算一个策略，使其满足给定到达-规避目标的概率具有经认证的下界。形式化抽象方法能够提供此类保证，但通常扩展性较差，因为对状态-动作空间进行离散化会导致抽象模型规模过于庞大而难以处理。相比之下，强化学习（RL）具有更好的扩展性，但无法提供此类保证。我们提出了学习引导抽象方法，将强化学习的学习能力与形式化抽象的保证相结合。具体而言，我们利用强化学习策略来识别一个包含有前景状态-动作对的小区域，并仅在该区域上构建一个可靠的抽象。该抽象被表示为一个集值马尔可夫决策过程，在其上我们合成最优策略，并将其细化回连续MDP中。

    arXiv:2612.29810v1 Announce Type: cross  Abstract: We study nonlinear stochastic control problems with reach-avoid objectives, modeled as Markov decision processes (MDPs) over continuous state-action spaces. Our goal is to compute a policy with a certified lower bound on its probability of satisfying a given reach-avoid objective. Formal abstraction methods provide such guarantees but often scale poorly, as discretizing the state-action space leads to prohibitively large abstract models. By contrast, reinforcement learning (RL) scales better but provides no such guarantees. We introduce learning-guided abstractions, which combine the learning abilities of RL with the guarantees of formal abstractions. Specifically, we use an RL policy to identify a small region of promising state-action pairs and construct a sound abstraction only over this region. This abstraction is represented as a set-valued MDP, on which we synthesize an optimal policy that can be refined to the continuous MDP wit
    
[^208]: PIANO：图上的路径积分自适应神经常微分方程

    PIANO: Path-Integral Adaptive Neural ODEs on Graphs

    [https://arxiv.org/abs/2612.29808](https://arxiv.org/abs/2612.29808)

    该论文提出PIANO，一种图上的路径积分自适应神经常微分方程，通过状态自适应的路径积分传播器使图上的传播范围能随系统状态动态调整，同时保持线性计算成本，并具备算子非扩张性与适定性的理论保证。

    

    许多自然和人工设计的时空过程在网络上连续演化，其空间交互范围随系统状态而变化。现有的图神经常微分方程（graph neural ODEs）通常在每次向量场求值中使用预先确定的跳数结构，限制了传播质量随演化状态在不同空间阶数上的显式自适应能力。我们提出了PIANO（路径积分自适应神经常微分方程，Path-Integral Adaptive Neural ODE），其瞬时空间算子是一个状态自适应的路径积分传播器：即在以状态为条件的游走长度分布下的期望有限步图游走传播器。一个轻量级的拓扑感知门控机制进一步在结构角色具有信息量时实现节点级的调制。该自适应算子通过稀疏图操作实现，其计算成本随最大传播阶数、边数和特征维度线性扩展。我们证明每个实例化的空间算子都是非扩张的，并建立了适定性。

    arXiv:2612.29808v1 Announce Type: new  Abstract: Many natural and engineered spatiotemporal processes evolve continuously over networks, with spatial interaction ranges that vary with the system state. Existing graph neural ODEs typically use a predetermined hop structure within each vector-field evaluation, limiting explicit adaptation of propagation mass across spatial orders to the evolving state. We introduce PIANO (Path-Integral Adaptive Neural ODE), whose instantaneous spatial operator is a state-adaptive path-integral propagator: an expected finite-step graph-walk propagator under a state-conditioned distribution over walk lengths. A lightweight topology-aware gate further enables node-wise modulation when structural roles are informative. The adaptive operator is implemented with sparse graph operations whose cost scales linearly with maximum propagation order, edge count, and feature dimension. We show that each realised spatial operator is non-expansive, establish well-posedn
    
[^209]: DuoGate：面向可靠语言智能体的动作与上下文双重控制

    DuoGate: Action and Context Control for Reliable Language Agents

    [https://arxiv.org/abs/2612.29806](https://arxiv.org/abs/2612.29806)

    DuoGate 通过执行反馈将动作校验与选择性上下文学习相结合：动作分支依据证据校验智能体提案并保留纠正信号，上下文分支经过反思、筛选与独立准入把关，只让真正有价值的经验进入后续提示的操作手册，从而提升语言智能体的可靠性。

    

    LLM 智能体可能在没有执行任务所需动作的情况下就报告成功。当运行时检查纠正这类失败时，其解释能够提供超越最终任务结果之外的学习信号。要有效利用这些反馈，需要判断何时一次交互值得学习，以及应保留哪些经验教训。我们提出了 DuoGate，一个通过执行反馈将动作控制与选择性上下文适应相连接的框架。其动作分支根据可用证据校验所选的动作提案，将恢复过程引导至检测到的缺口，并保留用于学习的纠正反馈。其上下文分支利用执行结果和执行信号来筛选学习更新。对于这些更新，一个反思与筛选工作流从交互过程和纠正原因中提炼出候选指导。独立的准入检查会在这些指导写入供后续提示使用的操作手册（playbook）之前对其进行把关，因此一次干预不一定会成为被保留的经验教训。

    arXiv:2612.29806v1 Announce Type: new  Abstract: LLM agents can report success without executing the actions a task requires. When runtime checks correct such failures, their explanations provide learning signals beyond the final task outcome. Using this feedback effectively requires deciding when an interaction warrants learning and which lessons to retain. We introduce DuoGate, a framework that connects action control with selective context adaptation through execution feedback. Its action branch checks selected proposals against available evidence, directs recovery toward detected gaps, and preserves correction feedback for learning. Its context branch uses outcomes and execution signals to select learning updates. For these updates, a reflection and curation workflow derives candidate guidance from the interaction and correction reasons. Separate admission checks screen this guidance before it enters a playbook for later prompts, so an intervention need not become a retained lesson
    
[^210]: iMS Priority：面向智能微服务链的弹性调度器

    iMS Priority: A Resilient Scheduler for Chains of Intelligent Microservices

    [https://arxiv.org/abs/2612.29803](https://arxiv.org/abs/2612.29803)

    iMS将LLM智能体内部的设计模式建模为具有特有计算节奏的“智能微服务”，通过元训练的图编码器预测剩余运行时间，并结合有界TD3残差调整的多级反馈队列，实现了对智能体依赖调用链的高效弹性调度。

    

    一个LLM智能体会将单个用户请求转化为一系列相互依赖的模型调用链：如ReAct循环、树搜索、多轮对话等。现有服务引擎仍将每次调用作为独立请求进行调度，而那些能够跨调用观察的调度器也仅根据智能体已获得的服务来对其进行排序。我们将智能体内部的设计模式视为“智能微服务”：每个微服务由提示词调用、将状态保存在KV缓存中，并遵循特有的计算节奏——即其剩余工作量随运行进程而变化的方式。iMS通过元训练的图编码器从运行中的调用图结构里读取这种节奏，并在多级反馈队列中对请求进行排序，队列的级别来源于对智能体模式预测的剩余时间。一个有界的TD3残差（通过减速奖励训练，该奖励会向智能体收取其自身等待时间以及其对他者造成延迟的代价）最多将每个智能体移动一个级别。所有学习运行……（摘要在此处截断）

    arXiv:2612.29803v1 Announce Type: cross  Abstract: An LLM agent turns one user request into a chain of dependent model calls: a ReAct loop, a tree search, a multi-turn conversation. Serving engines still schedule each call as an independent request, and schedulers that look across calls rank an agent only by the service it has already received. We view the design patterns inside an agent as Intelligent Microservices: each is invoked by a prompt, keeps state in the KV cache, and follows a characteristic computation rhythm, the way its remaining work changes as it runs. iMS reads that rhythm from the structure of the running call graph with a meta-trained graph encoder and orders requests in a multi-level feedback queue whose levels come from the predicted remaining time of the agent's pattern. A bounded TD3 residual, trained with a slowdown reward that charges an agent for its own waiting and for the delay it inflicts on others, shifts each agent by at most one level. All learning runs 
    
[^211]: 安全脆弱性是一个路由问题：有害检测与拒答之间的注意力瓶颈

    Safety Fragility Is a Routing Problem: The Attention Bottleneck Between Harm Detection and Refusal

    [https://arxiv.org/abs/2612.29802](https://arxiv.org/abs/2612.29802)

    该论文将大模型安全性分解为“检测—路由—拒答”三个环节，发现其脆弱性并非源于检测或执行，而是源于一小组名为“门控”的非冗余注意力头在聊天模板词元处对有害信号的路由失效，从而统一了此前关于安全定位的两条看似矛盾的研究路线。

    

    对齐后的语言模型在大多数时候会拒绝有害请求，但这种拒答机制却异常脆弱。目前有两类研究以彼此不相容的方式解释这种脆弱性：一类将安全性定位于单一残差流方向或少数几个注意力头上，另一类则认为安全性局限于权重空间中的一个狭窄盆地，而微调会使模型偏离其中。我们证明，这两类研究实际上描述的是同一机制的不同组成部分。我们将安全性分解为三个环节：有害性的检测、该信号经由注意力进行的路由传递，以及拒答行为的发出。在权重扰动下，检测与执行环节均保持稳定。真正失效的是路由环节：一小组非冗余的注意力头（我们称之为“门控”），安全性在因果上依赖于它们。因果实验表明，该门控在用户消息之后的聊天模板词元处读取一种有害性特异的信号，并将其传递给决定是否拒答的各层级。直接特征归因——一种常用的注意力头排序方法——可……（摘要原文在此处截断）

    arXiv:2612.29802v1 Announce Type: new  Abstract: Aligned language models refuse harmful requests most of the time, yet that refusal is remarkably fragile. Two lines of research explain the fragility in ways that do not fit together: one localizes safety in a single residual-stream direction or a few attention heads, the other confines it to a narrow basin in weight space that fine-tuning drifts out of. We show that they describe different components of one mechanism. We decompose safety into detection of harm, routing of that signal through attention, and emission of a refusal. Detection and action are stable under weight perturbation. What breaks is the routing: a small, non-redundant set of attention heads, which we call the gate, on which safety depends causally. Causal tests show that the gate reads a harm-specific signal at the chat-template tokens after the user's message and relays it to the layers that decide to refuse. Direct feature attribution, a common way to rank heads, mi
    
[^212]: 接听方还能检测到AI呼叫者的水印吗？电话编解码器中的语音水印

    Can a Callee Still Detect an AI Caller's Watermark? Speech Watermarks Through Telephony Codecs

    [https://arxiv.org/abs/2612.29798](https://arxiv.org/abs/2612.29798)

    电话编解码器链路（尤其是固定电话级联编码）会大幅破坏AI语音水印的可检测性，但部分检测失败其实源于验证器自身的缺陷（如延迟失同步和阈值过严），可通过验证器端修复来缓解。

    

    AI语音代理如今可以拨打普通电话，监管机构希望AI呼叫者能够被识别。供应商在代理语音中嵌入不可听见的水印，使接听方能够检查提供商的标记。然而，电话通话会基于紧凑的编解码器模型重建语音，有时甚至会重建多次。本文探讨接听方是否仍能检测到此类水印。我们构建了一个离线信道套件，其中的参考编解码器均经过官方测试向量验证，并在疏忽型、剥离型和伪造型运营商场景下测量了已发布的水印表现。许多看似由编解码器造成的损伤实际上是验证器的问题：编解码器延迟导致检测器失去同步，而基于纯净音频的阈值会拒绝幸存的水印。相比之下，经由固定电话编解码器的级联路径会移除大多数质量可接受的水印。剥离式编解码器链使得只有质量最低的水印在大多数语音样本上仍可被检测。我们还评估了验证器端的修复方案和被动式深度伪造检测器（摘要在此处截断）

    arXiv:2612.29798v1 Announce Type: cross  Abstract: AI voice agents now place ordinary phone calls, and regulators want AI callers to be identifiable. Vendors embed inaudible watermarks in agent speech, so a callee could check for the provider's mark. Phone calls, however, rebuild the voice from a compact codec model, sometimes more than once. In this paper, we ask whether a callee can still detect such a mark. We build an offline channel suite from reference codecs checked against official test vectors and measure released watermarks under negligent, stripping and forging operators. Much of what looks like codec damage is a verifier problem: codec delay desynchronizes detectors, and clean-audio thresholds reject surviving marks. The tandem path through the landline codec, by contrast, removes most marks of acceptable quality. A stripping codec chain leaves only the lowest-quality mark detectable on most utterances. We also evaluate verifier-side repairs and passive deepfake detectors a
    
[^213]: DiPA-WM：基于持续世界建模的扩散策略自适应

    DiPA-WM: Diffusion Policy Adaptation with Continual World Modeling

    [https://arxiv.org/abs/2612.29789](https://arxiv.org/abs/2612.29789)

    提出DiPA-WM，通过分解式两阶段设计——冻结的上下文编码器提供稳定条件特征、扩散策略与适配器在想象中随同策略数据持续更新——解决了离线到在线强化学习中策略改进与世界模型持续适应之间的矛盾。

    

    世界模型通过让智能体基于物理环境表征进行想象推演来优化动作决策，从而实现样本高效的策略学习。在离线到在线强化学习设定中，随着策略不断改进，数据分布往往发生偏移，这要求世界模型持续适应同策略数据。在本工作中，我们提出了DiPA-WM（基于持续世界建模的扩散策略自适应），通过一种分解式的两阶段设计来应对这一矛盾。在第一阶段，世界模型在离线数据上进行预训练，并在想象中学习一个单步高斯策略；第一阶段训练结束后，上下文编码器被冻结。在第二阶段，通过行为克隆初始化一个扩散策略，随后继续在想象中进行训练，同时适配器在新鲜采集的同策略数据上不断更新。被冻结的上下文编码器提供了稳定的条件特征……

    arXiv:2612.29789v1 Announce Type: new  Abstract: World models enable sample-efficient policy learning by allowing agents to optimize action decisions through rollouts based on physical environment representation. In the offline-to-online reinforcement learning setting, the data distribution often shifts as the policy improves, requiring the world model to continuously adapt to on-policy data. In this work, we propose DiPA-WM (Diffusion Policy Adaptation with Continual World Modeling), which addresses this tension through a factorized two-stage design, outlined as follows. In Stage 1, the world model is pretrained on offline data and a 1-step Gaussian policy is learned over imagination; and the context encoder is frozen after Stage 1 training. In Stage 2, a diffusion policy is initialized via behavior cloning and then trained further over imagination while the adapter is updated on freshly collected on-policy data. The frozen context encoder provides stationary conditioning features, mi
    
[^214]: 混合专家模型需要多少个适配器？面向高效微调与多租户服务的共享专家适配器

    How Many Adapters Does a Mixture-of-Experts Model Need? Shared Expert Adapters for Efficient Tuning and Multi-Tenant Serving

    [https://arxiv.org/abs/2612.29764](https://arxiv.org/abs/2612.29764)

    该论文提出共享专家适配器方法，通过在一组专家间共享同一个 LoRA 适配器并在聚合 token 上训练，从偏差-方差角度证明在典型微调规模下所需适配器数量远少于专家数量，其中每个专家并行设备共享一个适配器的 ShLoRA 即可达到甚至超越逐专家适配器的效果。

    

    在混合专家模型中，专家层占据了大部分参数，因此应成为参数高效微调的主要目标。最自然的方法是对每个专家应用低秩适配，为每个专家配备其专属的、基于该专家接收到的 token 训练的适配器。然而，预训练的 MoE 路由器会将下游 token 高度不均匀地分配给各个专家，导致许多这样的适配器因训练 token 过少而难以可靠地学习。为解决这一问题，我们研究了共享专家适配器，即在一组专家之间共享同一个适配器，并在整组专家聚合的 token 上进行训练。我们从偏差-方差的角度分析了这种共享结构，结果表明，在典型的微调规模下，这种权衡更倾向于使用远少于专家数量的适配器。特别是，简单地让每个专家并行（EP）设备上的专家共享一个适配器——我们称之为 ShLoRA——就已经能够达到甚至超越（原文在此处截断）……

    arXiv:2612.29764v1 Announce Type: cross  Abstract: In Mixture-of-Experts (MoE) models, the expert layers hold most of the parameters and should therefore be the main target of parameter-efficient fine-tuning. The most natural way is to apply low-rank adaptation (LoRA) to each expert, giving every expert its own adapters trained on the tokens it received. However, pretrained MoE routers distribute downstream tokens highly unevenly, leaving many of these adapters with too few tokens to be learned reliably. To address this, we study shared expert adapters, which share one adapter across a group of experts and train it on the aggregated tokens of the entire group. We analyze this sharing structure from a bias-variance perspective and show that, at typical fine-tuning scales, the trade-off favors far fewer adapters than the number of experts. In particular, simply sharing one adapter among the experts on each expert-parallel (EP) device, which we call ShLoRA, already matches or outperforms 
    
[^215]: 基于深度集成多任务权重绑定递归网络的短期多区域电力需求预测

    Short-term multi-region electricity demand forecasting using multitasking weight-tied recursive networks with deep ensembling

    [https://arxiv.org/abs/2612.29763](https://arxiv.org/abs/2612.29763)

    本文提出递归多任务网络Rec.MTR，用权重绑定的递归块（循环Transformer）替代专家混合路由，在避免负迁移的同时捕获多区域间的共享模式，并结合深度集成实现更准确的短期多区域电力需求预测。

    

    跨多个互联区域的短期电力负荷需求预测具有挑战性，且对智能电网的有效调度和需求管理十分重要。然而，目前的预测通常针对每个区域独立进行，忽略了可能有助于提高预测精度的共享模式。使用共享架构会带来负迁移这一新问题。现有的多任务方法通过专家混合路由来解决这一问题，但这会增加参数数量和架构复杂性。本文提出了一种用于多区域、多时间跨度电力需求预测的递归多任务网络，该网络以集成规模N为参数。所提出的架构用权重绑定的递归块（循环Transformer）取代了专家路由，使其能够捕获跨区域的共享模式，同时提高预测性能。Rec.MTR使用共享的两层LSTM编码器……

    arXiv:2612.29763v1 Announce Type: new  Abstract: Short-term electricity load demand forecasting across multiple interconnected regions is challenging and important for effective scheduling and demand management in smart grids. Yet, it is often carried out independently for each region and ignores the shared patterns that can be useful for more accurate forecasting. Using a shared architecture raises a new problem represented by negative transfer. Existing multitask approaches address this with mixture-of-experts routing, which adds parameters and architectural complexity. This paper introduces the Recursive Multitask Network (Rec.MTR) for multi-region, multi-horizon electricity demand forecasting that is parameterised by the ensemble size N. The proposed architecture replaces expert routing with weight-tied recursive blocks (looped transformer), allowing them to capture shared patterns across regions while improving forecasting performance. Rec.MTR uses a shared two-layer LSTM encoder 
    
[^216]: 阈值而非归一化：无需额外开销即可达到同等性能的稳态脉冲层

    Thresholds, Not Normalization: A Homeostatic Spiking Layer at Parity Without the Overhead

    [https://arxiv.org/abs/2612.29758](https://arxiv.org/abs/2612.29758)

    提出 HomeoLayer，通过端到端学习的自适应阈值控制器取代传统归一化，使脉冲神经网络在推理时仅需加法和乘法、无需存储运行统计量且完全与批无关的情况下，达到与归一化方法同等的性能。

    

    处理长事件流的脉冲神经网络通常依赖归一化来将输入电流与固定发放阈值相匹配。在训练过程中，这种依赖会在每个时间步引入批归约、平方根和除法运算；在推理阶段，逐时间步归一化会转化为每个神经元需存储的 T 组缩放-平移参数对，而逐样本归一化则完全无法折叠。我们提出直接调整阈值本身，而不是调整输入电流。我们引入 HomeoLayer——一种漏积分发放（leaky integrate-and-fire）层，其特点包括 ℓ2 归一化权重、逐特征仿射变换、发放概率的闭式梯度以及端到端学习的阈值控制器。将该控制器在批或层维度上进行池化，即可恢复经典的 BatchNorm/LayerNorm 二分法。在推理时，HomeoLayer 仅使用加法和乘法运算，不存储任何运行统计量，且完全与批无关。在两种架构上……（摘要被截断）

    arXiv:2612.29758v1 Announce Type: new  Abstract: Spiking neural networks processing long event streams frequently rely on normalization to match input currents to a fixed firing threshold. During training, this reliance introduces batch reductions, square roots, and divisions at every timestep; at inference, per-timestep normalization folds into $T$ stored scale-and-shift pairs per neuron, and per-sample normalization cannot be folded at all. We propose adapting the threshold itself instead of the incoming current. We introduce HomeoLayer, a leaky integrate-and-fire layer featuring $\ell_2$-normalized weights, a per-feature affine transform, closed-form spike-probability gradients, and an end-to-end learned threshold controller. Pooling this controller over the batch or layer recovers the classic BatchNorm/LayerNorm dichotomy. At inference, HomeoLayer utilizes only additions and multiplications, stores no running statistics, and remains completely batch-independent. Across two architec
    
[^217]: 一种学习期望与惊异的液体神经网络：用于胎儿心率减速检测与产时酸血症预测

    A Liquid Neural Network That Learns Expectation and Surprise for Fetal Heart Rate Deceleration Detection and Intrapartum Acidemia Prediction

    [https://arxiv.org/abs/2612.29750](https://arxiv.org/abs/2612.29750)

    该论文提出CLiC-Net，一种闭式连续时间液体神经网络，通过学习预测误差（“惊异”）来检测胎儿心率减速并预测产时酸血症，在CTU-UHB数据集上取得了优于交叉注意力网络和基线方法的性能。

    

    胎心监护（CTG）目前主要依靠人工依据指南规则进行肉眼判读，因而产生大量假警报。大多数学习模型只是对胎心曲线进行分类并返回一个评分。我们提出了CLiC-Net，这是一种闭式连续时间（液体）神经网络，它根据截至上一步所观测到的心率以及该时间步附近的宫缩情况，逐步预测每个20秒步长的胎儿心率（FHR）。预测误差（即“惊异”）标记出模型未曾预料到的部分。该模型的状态在信号中断期间得以保持并累积流逝时间，一个临床超网络可以设定患者特异性的时间常数，同时来自NICE NG229指南的量化指标也被纳入分类器。在CTU-UHB数据集（552条记录，其中56条脐动脉pH < 7.10，重复5×5交叉验证）上，CLiC-Net达到了0.789的AUC（95% CI 0.724-0.849）和0.333的PR-AUC（0.251-0.456），相比之下交叉注意力网络为0.766和0.257（差异不显著），而基线方法仅为0.594和0.123（原文摘要在此处截断）。

    arXiv:2612.29750v1 Announce Type: cross  Abstract: Cardiotocography (CTG) is read by eye against guideline rules and raises many false alarms. Most learning models classify the trace and return a score. We present CLiC-Net, a closed-form continuous-time (liquid) neural network that forecasts the fetal heart rate (FHR) of each 20-s step from the heart rate observed up to the previous step and the contraction around the step. The forecast error, or surprise, marks what the model did not expect. The state is held across signal gaps while the elapsed time accumulates, a clinical hypernetwork can set patient-specific time constants, and quantities from the NICE NG229 guideline join the classifier. On CTU-UHB (552 recordings, 56 with umbilical artery pH < 7.10, repeated 5x5 cross-validation), CLiC-Net reached an AUC of 0.789 (95% CI 0.724-0.849) and a PR-AUC of 0.333 (0.251-0.456), against 0.766 and 0.257 for a cross-attention network (differences not significant) and 0.594 and 0.123 for a r
    
[^218]: MINT：分布式大语言模型训练过程中模型内部状态的在线监控

    MINT: Online Monitoring of Model Internals During Distributed LLM Training

    [https://arxiv.org/abs/2612.29748](https://arxiv.org/abs/2612.29748)

    MINT利用训练的周期性，以极低开销（每信号仅0.002-1.94%）实现分布式大模型训练中模型内部状态的在线监控，其信号比验证损失更能反映下游性能，并能捕获仅局限于单层或单专家的故障。

    

    预训练一个大语言模型需要数周时间，然而操作人员仍然主要依靠损失曲线和偶尔的基准测试来判断训练状况，这些手段可能遗漏仅局限于单个层或单个专家（expert）中的故障。模型内部状态蕴含着丰富得多的信息，但要对其进行持续监控，就需要在不拖慢训练的情况下将大型分片张量从GPU传输到主机。我们提出了MINT，一个用于分布式训练中模型内部状态在线监控的系统。我们的关键观察是：训练是周期性的。设备到主机拷贝不会干扰训练的时间窗口在每次迭代中反复出现，MINT在线学习每个窗口能够承载多少数据。在三个混合专家（MoE）模型上、使用多达32块H100 GPU进行的实验中，MINT对每个信号仅增加0.002-1.94%的开销，而基于钩子（hook）的工具则带来7.53-71.42%的开销。其信号比验证损失能更好地追踪下游性能（皮尔逊相关系数0.809-0.861 对比 0.670），并成功捕获了一次注入的数据损坏和一次复现的专家重复bug。

    arXiv:2612.29748v1 Announce Type: new  Abstract: Pretraining a large language model takes weeks, yet operators still judge it by loss curves and occasional benchmarks that can miss a fault confined to a single layer or expert. Model internals carry much richer information, but monitoring them continuously requires moving large, sharded tensors off the GPU without slowing down training. We present MINT, a system for online monitoring of model internals in distributed training. Our key observation is that training is periodic. The windows in which device-to-host copies do not interfere with training recur in every iteration, and MINT learns online how much data each window can carry. On three MoE models with up to 32 H100 GPUs, MINT adds 0.002-1.94% overhead per signal, versus 7.53-71.42% for hook-based tools. Its signals track downstream performance better than validation loss (Pearson 0.809-0.861 vs. 0.670) and catch an injected corruption and a reproduced expert-duplication bug at the
    
[^219]: Delta Steering：RLVR 数学推理能力能否跨模型迁移？

    Delta Steering: Can RLVR Math Reasoning Transfer Across Models?

    [https://arxiv.org/abs/2612.29747](https://arxiv.org/abs/2612.29747)

    该研究通过分解秩-1 权重更新发现，RLVR 数学推理能力难以跨模型迁移的原因并非简单的尺度失配，因为目标模型的输入依赖尺度与源模型差异显著，且直接替换源尺度并无效果。

    

    基于可验证奖励的强化学习能够显著提升大语言模型的数学推理性能。近期研究表明，其中一部分提升集中在低秩权重更新中，这引出了一个自然的问题：能否提取这些更新并将其迁移到另一个模型，而无需对该模型进行重新训练？我们使用 Qwen2.5-1.5B 模型研究了这一问题。首先，我们证明秩-1 权重更新由两部分组成：输出方向 $u$ 和依赖于输入的尺度 $v^\top x$（命题 1）。接着，我们比较了源模型与目标模型中该尺度的差异：目标模型中该尺度的幅值平均仅为源模型的 45.6%，且在 12.0% 的投影-问题比较中符号相反。然而，用源自源模型的尺度替换目标模型的尺度，其效果并不比将源尺度在各问题间随机打乱更好。因此，这种简单的尺度失配并不能解释迁移失败的原因。

    arXiv:2612.29747v1 Announce Type: new  Abstract: Reinforcement Learning with Verifiable Rewards (RLVR) can substantially improve the mathematical reasoning performance of large language models. Recent work shows that some of these improvements are concentrated in low-rank weight updates, which raises a natural question: can we extract these updates and transfer them to another model without retraining it? We study this question using Qwen2.5-1.5B models. First, we show that a rank-1 weight update has two parts: an output direction $u$ and an input-dependent scale $v^\top x$ (Proposition 1). Next, we compare this scale in the source and target models. Its magnitude in the target is, on average, 45.6% of its magnitude in the source, and its sign differs in 12.0% of the projection-problem comparisons. However, replacing the target scales with source-derived scales performs no better than shuffling the source scales across problems. Thus, this simple scale mismatch does not explain the tra
    
[^220]: JEPath：一种用于第一人称导航的世界模型

    JEPath: a world model for first-person navigation

    [https://arxiv.org/abs/2612.29746](https://arxiv.org/abs/2612.29746)

    提出JEPath——一种联合预测未来视觉特征与自身运动的JEPA世界模型，通过结合视觉与相对空间信息而非绝对位置编码，解决了第一人称导航中的感知混叠与跨地图泛化难题。

    

    将JEPA世界模型与测试时轨迹优化相结合，最近在以单一目标图像为条件的任务上取得了强劲的成果。然而，这些结果大多假设环境是完全可观测的，将其应用于第一人称导航会带来特殊的挑战。在本研究中，我们提出了PADoom，这是一个基于ViZDoom构建的基准测试，其中相同的环境和轨迹既可以从完全可观测的俯视视角观察，也可以从第一人称视角观察。我们表明，感知混叠现象（即不同位置产生几乎完全相同的观测）需要将视觉信息和空间信息相结合，并且空间信号必须避免使用绝对位置编码才能实现跨地图的泛化。基于这些发现，我们提出了JEPath，这是一种新型的JEPA世界模型，它能够根据观测和动作联合预测未来的视觉特征和自身运动。与预测绝对位置的模型不同，JEPath（原文此处截断）

    arXiv:2612.29746v1 Announce Type: cross  Abstract: JEPA world models combined with test-time trajectory optimization have recently achieved strong results on tasks conditioned on a single goal image. However, most of these results assume fully observable environments, and their adaptation to first-person navigation raises specific challenges. In this study, we introduce PADoom, a benchmark built on ViZDoom where the same environments and trajectories can be observed either from a fully observable top-down view or from a first-person view. We show that perceptual aliasing, where different locations produce nearly identical observations, requires combining visual and spatial information, and that the spatial signal must avoid absolute position encoding to generalize across maps. Based on these findings, we propose JEPath, a new JEPA world model that jointly predicts future visual features and ego-motion from observations and actions. Unlike models that predict absolute position, JEPath p
    
[^221]: 基于智能苹果传感器记录的历史条件化苹果硬度预测：循环神经网络模型与表格模型的比较

    History-Conditioned Apple Firmness Prediction from Smart-Apple Sensor Records: A Comparison of Recurrent and Tabular Models

    [https://arxiv.org/abs/2612.29743](https://arxiv.org/abs/2612.29743)

    该论文提出一种历史条件化的苹果硬度预测流程，将智能苹果传感器的历史读数与声明的未来温湿度条件相结合，系统比较了LSTM、GRU循环网络与八种表格模型，并发现经训练数据验证选出的普通最小二乘（OLS）模型即可有效预测苹果硬度。

    

    将环境感知与苹果品质预测相连接，需要在记录的传感器历史数据、指定的未来环境条件与独立测量的品质响应之间建立可复现的关联。我们提出并评估了一种历史条件化的硬度预测工作流程，该流程结合了智能苹果传感器读数的已观测前缀、指定的预测时间范围以及声明的未来温度和相对湿度。十七个实验室评估条件（每个条件包含180个硬度读数）被划分为十二个训练条件和五个测试条件。四个前向验证折将数据缩放、候选模型选择和预测误差校准限制在训练数据之内。LSTM和GRU网络以及八个表格模型对比方法被用于以实验室报告的单位（kg）预测条件平均硬度。仅在训练数据上进行验证选出了普通最小二乘法（OLS），其测试集平均绝对误差（MAE）为……

    arXiv:2612.29743v1 Announce Type: new  Abstract: Linking environmental sensing to apple-quality prediction requires a reproducible connection between recorded sensor histories, specified future environmental conditions and independently measured quality responses. We present and evaluate a history-conditioned firmness-prediction workflow that combines an observed prefix of smart-apple sensor readings, a requested forecast horizon and declared future temperature and relative humidity. Seventeen laboratory assessment conditions, each comprising 180 firmness readings, are divided into twelve training and five test conditions. Four forward validation folds restrict scaling, candidate selection and forecast-error calibration to the training data. LSTM and GRU networks and eight tabular comparators predict condition-mean firmness in the unit reported by the laboratory (kg). Validation on training data alone selects ordinary least squares (OLS), which yields a test mean absolute error (MAE) o
    
[^222]: 每权重仅2比特的JEPA世界模型：Leech格码比标量GPTQ累积误差更慢且规划更优

    A JEPA World Model at Two Bits per Weight: Leech Lattice Codes Compound Slower and Plan Better than Scalar GPTQ

    [https://arxiv.org/abs/2612.29741](https://arxiv.org/abs/2612.29741)

    该论文证明在约2比特每权重的量化下，基于Leech格的编码比标量GPTQ在JEPA世界模型中误差累积更慢、漂移更小，并在PushT规划任务上取得显著更高的成功率。

    

    用于规划的世界模型会将其自身的预测反馈回自身，因此某一步产生的量化误差会被带入下一步。我们将LeWM——一个1800万参数的JEPA世界模型——的96个权重矩阵以三种相同码率的编码量化到每权重约2比特：标量GPTQ，以及两种基于Leech格构建的编码。在任何校正之前，我们估计在调整第一步误差之后，标量误差在5步展开中的增长倍数是Leech误差的1.57倍（95%置信区间1.22至2.09）。在展开上训练的逐行尺度校正使两个估计增长率趋于一致，不过我们预先注册的该检验结果并不确定。误差水平上的差异仍然存在：经过相同的校正后，在第5步，GPTQ留下的新增误差是Leech编码Tetra的2.9倍，漂移是其2.4倍。在PushT规划任务中，在500个回合和三个量化种子下，Tetra的成功率达到84.5%。

    arXiv:2612.29741v1 Announce Type: new  Abstract: A world model that plans feeds its own predictions back into itself, so a quantization error made at one step is carried into the next. We quantize the 96 weight matrices of LeWM, an 18-million-parameter JEPA world model, to about 2 bits per weight with three codes of the same rate: scalar GPTQ, and two codes built on the Leech lattice. Before any correction, we estimate that the scalar error grows 1.57 times more than the Leech error over a 5-step rollout, once we adjust for the error on the first step (95% interval 1.22 to 2.09). A per-row scale correction trained on the rollout brings the two estimated growths together, though our preregistered test for that came back inconclusive. The difference in level remains. After the same correction, GPTQ leaves 2.9 times the added error and 2.4 times the drift of the Leech code Tetra at step 5. On the PushT planning task, over 500 episodes and three quantization seeds, Tetra succeeds 84.5% of 
    
[^223]: 开放权重LLM中的能力保持型载荷注入：漏洞特征刻画、限制与防御

    Capability-Preserving Payload Injection in Open-Weight LLMs: Vulnerability Characterization, Limits, and Defense

    [https://arxiv.org/abs/2612.29739](https://arxiv.org/abs/2612.29739)

    该论文系统刻画了开放权重LLM通过LoRA微调注入“保持能力且依赖触发器”的恶意源代码载荷的供应链安全脆弱性，量化了攻击的可行条件、能力保持极限以及相应的防御手段。

    

    开放权重大型语言模型（LLM）在公共代码仓库中的日益普及带来了供应链安全风险。一个模型检查点可能在保持其预期能力的同时，隐藏着休眠的、依赖触发器的行为。我们系统地刻画了开放权重LLM对能力保持型载荷注入的脆弱性，其中多千字节的源代码载荷通过LoRA微调与罕见触发器相关联。对七个训练因素的全因子筛选（共128种配置），随后进行聚焦优化，结果表明载荷暴露程度决定精确复现能力，良性重放可抑制意外激活，而LoRA秩有助于能力保持。在Qwen2.5-7B上，所选配置能够精确复现每一个载荷，在良性提示上未观察到任何泄露，同时保留了干净模型约84%的编码能力。单个检查点至少可携带12个载荷……

    arXiv:2612.29739v1 Announce Type: cross  Abstract: The growing adoption of open-weight large language models (LLMs) from public repositories introduces a supply-chain security risk. A checkpoint may preserve its expected capabilities while concealing dormant, trigger-dependent behaviors. We systematically characterize the vulnerability of open-weight LLMs to capability-preserving payload injection, in which multi-kilobyte source-code payloads are associated with rare triggers through LoRA fine-tuning. A full-factorial screening of seven training factors (128 configurations), followed by focused refinement, shows that payload exposure drives exact reproduction, benign replay suppresses unintended activation, and LoRA rank supports capability retention. On Qwen2.5-7B, the selected configuration reproduces every payload exactly, with no leakage observed on benign prompts, while retaining about 84% of the clean model's coding capability. A single checkpoint retains at least 12 payloads, al
    
[^224]: QC PRISM Atlas：动力学状态区域与转变边界的预算约束主动映射

    QC PRISM Atlas: Budgeted Active Mapping of Dynamical Regimes and Transition Boundaries

    [https://arxiv.org/abs/2612.29736](https://arxiv.org/abs/2612.29736)

    该论文提出QC PRISM Atlas与Budgeted Evidence Atlas算法，证明了状态区域族发现、内部区域预测与转变边界定位是相互独立的目标（无法用单一评分评判），从而在有限计算预算下实现对非线性动力系统完整相图的主动绘制。

    

    绘制非线性动力系统的相图，意味着在控制参数范围内找到系统的长时间行为，并定位这些行为之间尖锐的边界。与我们的姊妹论文（QC PRISM Search）在验证一次命中后即停止不同，映射整个参数域必须认证宽广的内部区域、狭窄的转变带，并为尚未解析的区域提供界限。当每个黑盒轨迹只能通过部分或带噪声的传感器观测时，在紧凑的计算预算下完成这一任务非常困难：短时间运行会错误分类分岔附近的缓慢瞬态，更长时间的确认则代价高昂，而分割自适应网格会把相反区域的点分隔到不同的盒子中。在此我们提出 QC PRISM Atlas 以及经典的 Budgeted Evidence Atlas（预算证据图谱）算法。我们证明，发现状态区域族、预测内部区域以及定位边界是相互独立的目标，因此没有任何单一评分能够可靠地评判一张地图。每一步为每个测量的（原文在此处截断）

    arXiv:2612.29736v1 Announce Type: new  Abstract: Charting the phase map of a nonlinear dynamical system means finding its long-time behaviors across control parameters and locating the sharp boundaries between them. Unlike our companion paper (QC PRISM Search), which stops after one verified hit, mapping the full domain must certify broad interiors, narrow thin transitions, and bound unresolved regions. Doing so under a tight compute budget is difficult when each black-box trajectory is seen only through partial or noisy sensors. Short runs misclassify slow transients near bifurcations, longer confirmations are expensive, and splitting an adaptive grid separates opposite-regime points into different boxes. Here we introduce QC PRISM Atlas and the classical Budgeted Evidence Atlas algorithm. We prove that finding regime families, predicting interiors, and localizing boundaries are independent goals, so no single score can judge a map reliably. Each step prices three actions per measured
    
[^225]: 防御开放权重大语言模型中的潜在对抗行为

    Defense Against Latent Adversarial Behaviors In Open-Weight LLMs

    [https://arxiv.org/abs/2612.29727](https://arxiv.org/abs/2612.29727)

    本文针对开放权重LLM在微调后可能被激活的潜在对抗行为，提出了权重空间扰动、微调正则化和预训练对抗免疫等防御方法，在抑制对抗行为激活的同时保留模型的学习与适应能力。

    

    开放权重大语言模型（LLM）被广泛用于通过监督微调（SFT）进行领域特定适配。在良性数据集上进行训练时，这一工作流程通常被认为是可预测且安全的。然而，近期的研究打破了这一假设，证明被攻击的模型可能潜藏着仅在微调之后才会被激活的潜在对抗行为。在本文中，我们引入、提出并研究了一系列旨在缓解这些风险的防御方法。这些防御包括零成本的权重空间扰动、微调过程中的即时正则化，以及预训练期间的对抗免疫。我们在多个大语言模型、微调数据集和对抗行为上评估了这些方法。结果表明，这些方法能够抑制对抗行为的激活，同时保留模型的学习与适应能力，其中轨迹正则化和强权重噪声均表现出良好的防御效果。

    arXiv:2612.29727v1 Announce Type: cross  Abstract: Open-weight Large Language Models (LLMs) are widely utilized for domain-specific adaptation via Supervised Fine-Tuning (SFT). This workflow is often presumed as predictable and secure when training on benign datasets. However, recent papers break that assumption by demonstrating that a compromised model can harbor latent adversarial behaviors that are activated only after fine-tuning. In this paper we introduce, propose and investigate an array of defenses designed to mitigate these risks. The defenses include zero-cost weight-space perturbation, on-the-fly regularization during fine-tuning, and adversarial immunization during pre-training. We evaluate our methods across multiple LLMs, fine-tuning datasets, and adversarial behaviors. Our results demonstrate that these methods can suppress adversarial behavior activation while preserving the model's ability to learn and adapt, with both trajectory regularization and strong weight-noise 
    
[^226]: 透过不动点迭代的视角看优化器

    Optimizers through the Lens of Fixed-Point Iterations

    [https://arxiv.org/abs/2612.29715](https://arxiv.org/abs/2612.29715)

    本文提出基于惯性不动点迭代（iKM）的统一框架来理解各种动量方法，并据此推导出新型“动量的动量”（M2）优化器，在大语言模型训练中始终优于专门的动量方法，且配合迭代相关超参数调度可获得进一步提升。

    

    深度学习优化器中动量形式的多样性需要一个通用框架来理解它们的有效性并开发更强大的方案。我们提出了一个不动点迭代框架——具体而言，即惯性 Krasnosel'skiï–Mann（iKM）迭代——并证明它将许多动量形式作为特例涵盖其中，包括这些动量与不同内部优化器在单循环和双循环算法中的各种组合。此外，我们基于通用的 iKM 迭代推导出了一种“动量的动量”优化器。我们在训练大语言模型上进行了大量实验，结果表明 M2 优化器始终优于专门的动量方法。我们还通过采用接近最优的 iKM 参数调度，研究了 M2 优化器的迭代相关超参数调度。该自适应调度进一步超越了经过最佳调优的常数参数。

    arXiv:2612.29715v1 Announce Type: new  Abstract: The variety of momentum used in deep learning optimizers requires a general framework to understand their effectiveness and develop more powerful schemes. We present a framework of fixed-point iterations---specifically, the inertial Krasnosel'ski\u{\i}--Mann (iKM) iteration---and show that it subsumes many forms of momentum as special cases, including their combinations with different inner optimizers in both single- and double-loop algorithms. In addition, we derive a momentum-of-momentum (M2) optimizer based on the general iKM iteration. We conduct extensive experiments on training large language models and show that the M2 optimizer consistently outperforms specialized momentum methods. We also investigate iteration-dependent hyperparameter scheduling for the M2 optimizer by adapting a near-optimal iKM parameter schedule. The adapted schedule further improves upon the best-tuned constant parameters.
    
[^227]: ACS-Boot：面向资源受限边缘设备鲁棒性认证的高效随机平滑方法

    ACS-Boot: Efficient Randomized Smoothing for Robustness Certification on Resource-Constrained Edge Devices

    [https://arxiv.org/abs/2612.29711](https://arxiv.org/abs/2612.29711)

    本文提出ACS-Boot区间作为随机平滑中传统Clopper-Pearson区间的高效替代方案，显著降低认证所需的采样数量，从而在资源受限的边缘设备上实现低成本的鲁棒性认证。

    

    随机平滑（RS）是一种被广泛采用的认证防御方法，可针对对抗攻击提供可证明的鲁棒性保证。其即插即用的特性——仅需对模型进行黑盒访问——使其非常适合保护部署在设备端平台上的压缩与编译模型。然而，由于需要大量蒙特卡洛（MC）采样，其高昂的计算开销限制了在资源受限平台上的实际部署。为了解决这一局限，我们引入了Agresti-Coull风格学生化自助法（ACS-Boot）区间，作为RS中传统Clopper-Pearson区间的计算高效替代方案。ACS-Boot显著降低了实现同等鲁棒性保证所需的样本复杂度，使认证能够以大幅降低的成本完成。在MNIST、CIFAR-10和ImageNet上的实验表明，ACS-Boot在保持鲁棒认证准确率的同时，大幅削减了所需样本数量。

    arXiv:2612.29711v1 Announce Type: cross  Abstract: Randomized smoothing (RS) is a widely adopted certified defense offering provable robustness against adversarial attacks. Its plug-and-play nature, which requires only black-box access to the model, makes it well suited for protecting compressed and compiled models deployed on on-device platforms. However, its computational expense due to extensive Monte Carlo (MC) sampling limits practical deployment on resource-constrained platforms. We address this limitation by introducing the Agresti-Coull Style Studentized Bootstrap (ACS-Boot) interval, a computationally efficient alternative to the conventional Clopper-Pearson interval used in RS. ACS-Boot significantly reduces the sample complexity required to achieve comparable robustness guarantees, enabling certification at substantially lower cost. Experiments on MNIST, CIFAR-10, and ImageNet demonstrate that ACS-Boot maintains robust certification accuracy while cutting sample numbers by u
    
[^228]: 用于固件的KAN表：何时替换物理模型查找表

    KAN Tables for Firmware: When to Replace Lookup Tables of Physics Models

    [https://arxiv.org/abs/2612.29703](https://arxiv.org/abs/2612.29703)

    该论文提出用存储为int16表并进行线性插值的Kolmogorov-Arnold网络（KAN表）替代固件中的多维物理模型查找表，在相同内存下对五输入及以上的模型可比网格、CP分解和GA2M表准确1.6-4.1倍，且比精度相当的稀疏网格快一个数量级以上。

    

    固件通常通过多维查找表来评估物理模型，其规模随输入数量呈指数级增长。我们研究了以int16表形式存储并进行线性插值的Kolmogorov-Arnold网络（KAN表）作为替代方案，并在相同内存条件下将其与均匀网格、各向异性网格、CP分解表、GA2M、稀疏网格和MLP进行比较。在来自六个领域的12个无噪声物理模型和三种数据划分上，在32 KB和128 KB的测试内存预算下，对于五输入及以上的模型，KAN表在8个模型中的至少7个上比同等大小的网格、CP分解表和GA2M表准确1.6-4.1倍。经过拟合的维度自适应稀疏网格在128 KB时在8个模型中的4-6个上（取决于数据划分）仍然更准确，在32 KB时在3个上更准确，但速度更慢：与在某一数据划分下于16 KB和32 KB预算下选出的KAN表相比，误差不超过KAN表的最快稀疏网格在Cortex-A53上的耗时是KAN表的11-24倍，在Cortex-A7上是4.6-26倍。

    arXiv:2612.29703v1 Announce Type: new  Abstract: Firmware often evaluates physics models through multidimensional lookup tables, whose size grows exponentially with the number of inputs. We study Kolmogorov-Arnold networks stored as int16 tables with linear interpolation (KAN tables) as a replacement, and compare them at equal memory with uniform and anisotropic grids, CP-decomposed tables, GA2M, sparse grids and MLPs. On 12 noise-free physics models from six domains and three splits of the data, KAN tables with five or more inputs, at the tested budgets of 32 and 128 KB, are 1.6-4.1x more accurate than the grids, CP and GA2M tables of the same size on at least 7 of 8 models. A fitted, dimension-adaptive sparse grid is more accurate still on 4-6 of the 8 at 128 KB, depending on the split, and on 3 at 32 KB, but slower: against the KAN tables chosen at 16 and 32 KB on one split, the fastest sparse grid with no larger error takes 11-24x as long on a Cortex-A53, 4.6-26x on a Cortex-A7, an
    
[^229]: 基于学习输运与重加权的部分可观测马尔可夫决策过程（POMDP）半隐式信念近似

    Semi-Implicit Belief Approximation with Learned Transport and Reweighting for POMDPs

    [https://arxiv.org/abs/2612.29701](https://arxiv.org/abs/2612.29701)

    该论文提出生成式信念变分推断（GBVI），将信念更新分解为学习到的输运与重加权两个环节，使POMDP中的信念估计在信息性观测长期缺失、误差持续累积的情况下，仍能同时具备传递信念的一致性与单次更新修正信念的表达能力。

    

    在部分可观测马尔可夫决策过程（POMDP）中，信念估计需要在给定动作与观测历史的条件下近似潜在状态的后验分布。然而在许多应用领域中，观测可能在连续多个时间步内不携带任何关于状态的信息，导致信念的误差不断累积。要将这些误差保持在较小水平，既需要在下一个信息性观测到来之前持续传递信念的一致性，也需要在该观测到来时通过单次更新对其加以修正的表达能力。现有的信念表示方法默认信息性观测会定期到达：它们要么在训练过程中依赖真实状态，要么会丢失下一个信息性观测所支持的假设。我们提出了生成式信念变分推断（GBVI），其建立在这样一个洞察之上：信念的任何变化都可以分解为输运（transport，即移动概率质量）与重加权（reweighting，即就地调整概率质量）两部分。半隐式变分推断将……（原文摘要在此处截断，内容不完整）

    arXiv:2612.29701v1 Announce Type: cross  Abstract: Belief estimation in POMDPs requires approximating the posterior over latent states given a history of actions and observations. In many domains, however, the observations carry no information about the state for many consecutive timesteps, and the belief's errors accumulate. Keeping these errors small requires consistency in carrying the belief forward until the next informative observation and expressiveness in correcting it in a single update when that observation arrives. Existing belief representations assume that informative observations arrive regularly: they either rely on ground-truth states during training, or lose the hypothesis that the next informative observation supports. We propose Generative Belief Variational Inference (GBVI), built on the insight that any change in a belief decomposes into transport, which moves probability mass, and reweighting, which adjusts it in place. Semi-implicit variational inference splits t
    
[^230]: 基于重量观测的特征码

    Feature Codes from Weight Observations

    [https://arxiv.org/abs/2612.29694](https://arxiv.org/abs/2612.29694)

    本文针对接收端仅能观测滑动窗口汉明重量并与阈值比较的重量观测信道，提出直接以特征距离为目标的码设计方法，通过构造二元线性码的发送序列使不同码字的特征向量彼此远离，并推导出特征距离的下界。

    

    在许多实际的通信与存储系统中，受硬件或功耗限制，接收端只能获得发送信号的粗略统计信息。本文研究了此类重量观测信道下的特征码，其中长度为 $b$ 的滑动窗口仅给出每个窗口的汉明重量，该重量与阈值 $s$ 进行比较以生成特征向量。由于这一特征映射是非线性的，即使是性能良好的码也可能导致特征距离塌缩为零，因此必须直接针对特征距离来设计码。对于二元线性码，我们构造了使不同码字的特征向量彼此远离的发送序列，并推导了距离下界。当 $b=2$ 时，由 OR 与 AND 特征构成的双特征向量满足 $d_{\mathrm{OR}}(\mathbf{x},\mathbf{y})+d_{\mathrm{AND}}(\mathbf{x},\mathbf{y}) \geq d_H(\Delta\mathbf{x},\Delta\mathbf{y})$，从而为非线性双特征距离提供了界定。

    arXiv:2612.29694v1 Announce Type: cross  Abstract: In many practical communication and storage systems, the receiver, limited by hardware or power constraints, can obtain only coarse statistics of the transmitted signal. This paper studies feature codes for such a weight-observation channel, where a sliding window of length $b$ yields only the Hamming weight of each window, which is compared with a threshold $s$ to produce a feature vector. Because this feature map is nonlinear, even a good code may collapse to zero feature distance, so codes must be designed directly for the feature distance.   For binary linear codes, we construct transmitted sequences so that the feature vectors of distinct codewords are far apart, and derive lower bounds. For $b=2$, the two-feature vector formed by the OR and AND features satisfies $d_{\mathrm{OR}}(\mathbf{x},\mathbf{y})+d_{\mathrm{AND}}(\mathbf{x},\mathbf{y}) \geq d_H(\Delta\mathbf{x},\Delta\mathbf{y})$, bounding the nonlinear two-feature distance
    
[^231]: 审计智能体工具复用测量背后的VLM撰写新颖性标签

    Auditing VLM-Written Novelty Labels Behind an Agent's Tool-Reuse Measurement

    [https://arxiv.org/abs/2612.29692](https://arxiv.org/abs/2612.29692)

    该论文的核心贡献在于首次对VLM为ARC-AGI-3撰写的关卡新颖性标签进行了冻结、预注册测试与三重审计（人类标注者、第二个VLM、固定提示重复运行），发现智能体复用约四分之一的自编工具，但其对熟悉关卡的偏好（77%对78%）在所有标签集下均无定论，从而强调模型生成的评估划分本身也需要被审计。

    

    arXiv:2612.29692v1 公告类型：交叉。摘要：关于泛化能力的论断依赖于将基准划分为熟悉项与新颖项，而基础模型正越来越多地撰写这类划分。模型撰写的划分本身就是评估数据：它可以被审计，结论也可能依赖于它。我们在ARC-AGI-3上研究了一个案例——这是一个没有新颖性标注的模拟网格游戏基准。一个视觉语言模型（VLM）根据渲染的首帧画面和辅助游戏信息，将每个关卡标注为熟悉（S）、重构（V）或全新（N）。我们冻结这些标签，用于一项预注册测试，以检验多模态智能体是否在熟悉关卡上更多地复用其自行编写的工具，并通过五名事先未见过这些标签的人类标注者、第二个VLM以及固定提示词的重复运行对这些标签进行审计。结果显示，该智能体复用了大约四分之一的工具，但在所有模型标签集下，它是否更偏好熟悉关卡仍然没有定论（使用原始标签时为77%对78%）。审计表明该比较……（原文摘要在此处截断）

    arXiv:2612.29692v1 Announce Type: cross  Abstract: Claims about generalisation rest on splitting a benchmark into familiar and novel items, and foundation models increasingly write such splits. A model-written split is itself evaluation data: it can be audited, and conclusions may depend on it. We study one case on ARC-AGI-3, a benchmark of simulated grid games without novelty annotations. A vision-language model (VLM) labels each level as familiar (S), reconfigured (V), or new (N) from rendered first frames and auxiliary game information. We freeze the labels for a pre-registered test of whether a multimodal agent reuses its self-written tools more on familiar levels, and audit them with five human annotators who had not seen the labels, a second VLM, and fixed-prompt reruns. The agent reuses about a quarter of its tools, but whether it prefers familiar levels remains inconclusive under every model label set (77% vs. 78% with the original labels). The audit shows that the comparison d
    
[^232]: 利用次要颜色通道对蛋白质结晶试验图像进行分类

    Classifying Protein Crystallization Trial Images Using Subordinate Color Channel

    [https://arxiv.org/abs/2612.29690](https://arxiv.org/abs/2612.29690)

    本文创新性地利用痕量荧光标记图像中的次要颜色通道提取特征，构建了高准确率的蛋白质结晶试验图像分类器，显著降低了将晶体误判为非晶体的错误率。

    

    本文提出了一种分割和分类蛋白质结晶试验图像的新方法，这些图像采用痕量荧光标记技术采集。痕量荧光标记通常使用一种荧光染料，该染料可以在主波长附近的其他波长重新发射照明光。所采集的图像中存在与照明光和荧光染料相对应的主颜色通道。晶体的强度通常高于非晶体区域，但图像中可能存在明亮却并非晶体的区域，从而导致试验图像的分类不准确且不够稳健。在本文中，我们利用了痕量荧光标记蛋白质溶液图像中除主颜色之外的次要颜色通道。这种新方法提取了合适的特征，成功构建了一个高准确率的分类器，其将晶体误分类为非晶体的比率很低。此外，我们还提出了一个可以……的框架（摘要内容在此处被截断）。

    arXiv:2612.29690v1 Announce Type: cross  Abstract: This paper presents a new method of segmenting and classifying protein crystallization trial images that were collected using trace fluorescent labeling. Trace fluorescent labeling typically involves fluorescence dye that can re-emit the illumination light at other wavelengths around the principal wavelength. The captured image has a primary color channel with respect to illumination light and fluorescence dye. Crystals will have higher intensity than non-crystal areas. But there might be bright regions that may not be crystals, thereby making inaccurate and not robust trial images classification. In this paper, we utilize the subordinate color channel besides the primary color in the image of trace fluorescently labeled protein solution. This new method extracts proper features and successfully builds a high accuracy classifier with a low rate of misclassification of crystals as non-crystals. We also present a framework that could opt
    
[^233]: 基于L1正则化逻辑回归与条件互信息的K2算法候选父节点选择方法

    L1-Regularized Logistic Regression and Conditional Mutual Information for Candidate Parent Selection in the K2 Algorithm

    [https://arxiv.org/abs/2612.29687](https://arxiv.org/abs/2612.29687)

    该论文提出用L1正则化逻辑回归估计马尔可夫毯并结合条件互信息准则为K2算法筛选候选父节点，显著缩小搜索空间、减少虚假边，从而提升贝叶斯网络结构学习的准确性和效率。

    

    从数据中学习贝叶斯网络结构是机器学习和统计学中的一个基本问题。K2算法是最广泛使用的结构学习方法之一，但其性能强烈依赖于输入的节点顺序。本文提出了一种通过为每个节点识别候选父节点来增强K2算法的新方法。首先，我们使用带LASSO惩罚的L1正则化逻辑回归来估计每个变量的马尔可夫毯；接着，基于条件互信息（CMI）准则选择候选父节点，该准则在考虑混杂因素的同时量化变量之间的依赖关系。与现有方法相比，这一策略显著缩小了搜索空间，并降低了引入虚假边的风险。在六个基准数据集上的实验表明，所提出的基于CMI的方法在准确性与效率方面始终优于基于依赖性的替代方法。

    arXiv:2612.29687v1 Announce Type: cross  Abstract: Learning the structure of Bayesian networks from data is a fundamental problem in machine learning and statistics. The K2 algorithm is among the most widely used structure-learning methods, but its performance strongly depends on the input node ordering. In this paper, we propose a novel approach to enhance the K2 algorithm by identifying candidate parents for each node. First, we estimate the Markov Blanket of each variable using L1-regularized logistic regression with a LASSO penalty. Next, we select candidate parents based on the Conditional Mutual Information (CMI) criterion, which quantifies the dependency between variables while accounting for confounding factors. This strategy substantially reduces the search space and mitigates the risk of spurious edge inclusion compared to existing methods. Experiments on six benchmark datasets show that the proposed CMI-based method consistently outperforms dependency-based alternatives in b
    
[^234]: ActivationSMC：基于序贯蒙特卡罗的激活引导优化方法

    ActivationSMC: Sequential Monte Carlo for Optimizing Activation Steering

    [https://arxiv.org/abs/2612.29686](https://arxiv.org/abs/2612.29686)

    提出基于序贯蒙特卡罗的无导数黑盒优化框架 ActivationSMC，通过维护多样化引导配置种群和多保真度调度策略，在不更新模型权重的前提下自动联合优化激活引导的干预位置与强度。

    

    激活引导通过在推理阶段修改预训练语言模型等系统的内部激活来实现控制，但其有效性取决于对干预位置和干预强度的联合决策。这构成了一个在混合离散-连续空间上的困难优化问题：层的选择相互耦合，且奖励函数往往不可微，固定网格搜索或贪婪的解耦搜索难以妥善处理。我们提出了 ActivationSMC，一个基于序贯蒙特卡罗的无导数黑盒优化框架，它维护一个由完整引导配置组成的种群。该框架通过重加权、重采样和随机变异将种群引导至高奖励区域，同时保持配置的多样性，并采用多保真度调度策略——在早期廉价探索阶段使用小规模子集，在精细优化阶段使用更大规模子集。在不更新模型权重的情况下，ActivationSMC 能够为 COLD-Steer、AUS 等现成的激活引导算子进行自动配置……

    arXiv:2612.29686v1 Announce Type: cross  Abstract: Activation steering controls pretrained language models and beyond at inference by modifying internal activations, but its effectiveness hinges on jointly deciding where and how strongly to intervene. This creates a hard optimization over a mixed discrete-continuous space with coupled layer choices and often non-differentiable rewards, poorly handled by fixed grids or greedy decoupled search. We introduce ActivationSMC, a derivative-free black-box framework based on Sequential Monte Carlo that maintains a population of full steering configurations. It guides the population toward high-reward regions via reweighting, resampling, and stochastic mutation that preserves diverse configurations, with a multi-fidelity schedule that uses small subsets for cheap early exploration and larger subsets for precise refinement. Without updating model weights, ActivationSMC configures off-the-shelf activation steering operators such as COLD-Steer, AUS
    
[^235]: SuperFloat：一种面向高效深度学习推理的参数感知数值格式

    SuperFloat: A Parameter-Aware Numeric Format for Efficient Deep Learning Inference

    [https://arxiv.org/abs/2612.29673](https://arxiv.org/abs/2612.29673)

    本文提出了一种无指数字段的参数感知数值格式SuperFloat，并通过将量化尺度吸收进归一化层来消除运行时尺度乘法，从而实现高效的深度学习推理。

    

    深度神经网络通常使用浮点表示进行训练和存储，而这种表示所提供的动态范围远超大多数模型参数的实际需要。神经网络权重高度集中于零附近，并处于狭窄的有界范围内，这促使人们设计针对该结构（而非通用科学计算）量身定制的数值表示。我们提出了SuperFloat（SF），一种参数感知的数值方案，其中每个成员SFx由一个符号位与x-1个尾数位组成，且不设指数字段。我们将该方案与尺度吸收相结合，即将某一层的量化尺度折叠进为其提供输入的归一化层中，使到达计算阵列的数值恰好是精确的网格点，无需运行时尺度乘法，这与AWQ、GPTQ和SmoothQuant等校准格式不同。在尺度吸收下，我们识别并在架构、硬件和token预算等多个维度上复现了一种精度……（原文摘要在此处被截断）

    arXiv:2612.29673v1 Announce Type: cross  Abstract: Deep neural networks are typically trained and stored using floating point representations that provide far greater dynamic range than is required for the majority of model parameters. Neural network weights are strongly concentrated around zero and lie within a narrow bounded range, which motivates numeric representations tailored to that structure rather than to general scientific computation. We introduce SuperFloat (SF), a parameter-aware numeric schema in which every member SFx pairs one sign bit with x-1 significand bits and no exponent field. We pair the schema with scale absorption, which folds a layer's quantization scale into the normalization layer feeding it so the value reaching the compute array is an exact grid point with no runtime scale multiply, unlike calibrated formats such as AWQ, GPTQ, and SmoothQuant. Under scale absorption we identify and replicate, across architecture, hardware, and token budget, a precision in
    
[^236]: 基于最优路径森林引导初始化的动态稀疏受限玻尔兹曼机

    Optimum-Path Forest-Guided Initialization for Dynamic Sparse Restricted Boltzmann Machines

    [https://arxiv.org/abs/2612.29664](https://arxiv.org/abs/2612.29664)

    提出OPF-RigL方法，利用最优路径森林识别的区域构建稀疏受限玻尔兹曼机的初始连接掩码，并结合动态剪枝与梯度引导的重新生长策略，在多个数据集上将重构误差显著降低约4%至5.5%。

    

    稀疏受限玻尔兹曼机（RBM）的性能不仅取决于活跃参数的数量，还取决于可见-隐藏连接的初始化方式及其后续的调整方式。我们提出了OPF-RigL方法，该方法利用最优路径森林（OPF）识别的区域构建初始二部图连接掩码，随后应用基于权重大小的剪枝并结合梯度信息引导的重新生长。我们通过在MNIST、Fashion-MNIST和EMNIST Balanced数据集上的配对实验来考察这种初始化的贡献，实验使用了十个随机种子、2,000个训练样本以及50%的初始密度。与配置相同的随机初始化RigL基线相比，OPF-RigL分别将均方重构误差降低了5.54%、4.95%和4.26%。度保持的打乱掩码对照实验将边的放置效果与节点度效果分离开来：OPF-RigL实现了更低的重构均方误差和二值化性能（摘要在此处截断）。

    arXiv:2612.29664v1 Announce Type: new  Abstract: The performance of sparse Restricted Boltzmann Machines (RBMs) depends not only on the number of active parameters, but also on how visible--hidden connections are initialized and subsequently adapted. We introduce OPF-RigL, which constructs an initial bipartite connectivity mask from regions identified by the Optimum-Path Forest (OPF) and then applies magnitude-based pruning with gradient-informed regrowth. We examine the contribution of this initialization through paired experiments on MNIST, Fashion-MNIST, and EMNIST Balanced, using ten random seeds, 2,000 training examples, and an initial density of 50%. Relative to an equally configured random-initialized RigL baseline, OPF-RigL reduces mean squared reconstruction error by 5.54%, 4.95%, and 4.26%, respectively. A degree-preserving shuffled-mask control isolates the effect of edge placement from that of node degrees: OPF-RigL achieves lower reconstruction mean squared error and binar
    
[^237]: 面向硬约束扩散的不确定性感知序贯蒙特卡洛

    Uncertainty-Aware Sequential Monte Carlo for Hard-Constrained Diffusion

    [https://arxiv.org/abs/2612.29660](https://arxiv.org/abs/2612.29660)

    该论文提出UA-SMC，一种无需投影、也无需梯度的硬约束扩散采样器，通过直接估计最终约束满足概率并将其作为Feynman–Kac势函数，克服了现有投影方法和粒子方法在处理不可微或黑盒约束时忽略后验不确定性、扭曲约束分布的缺陷。

    

    部署扩散模型时通常需要满足严格的约束，然而现有方法各有明显缺陷：基于投影的方法依赖较强的假设，且可能扭曲受约束的分布；而粒子方法则基于对终端状态的点预测来构建中间势函数，忽略了后验不确定性。此外，许多实际约束是不可微的或属于黑盒，因此梯度不可用。我们提出了不确定性感知序贯蒙特卡洛（UA-SMC），这是一种无需投影的硬约束扩散采样器。UA-SMC 直接近似最终约束被满足的概率，并将其用作 Feynman–Kac 势函数。一个实用的时间相关调度方案能够捕捉终端不确定性随时间的收缩，同时避免了依赖状态的梯度计算。我们分析了这些势函数中的近似误差如何传播到中间目标，并推导出了有限粒子误差界。

    arXiv:2612.29660v1 Announce Type: cross  Abstract: Deploying diffusion models often requires strict constraints, yet existing methods have distinct drawbacks: projection-based approaches rely on restrictive assumptions and can distort the constrained distribution, while particle methods construct intermediate potentials from point predictions of the terminal state, ignoring posterior uncertainty. Moreover, many practical constraints are non-differentiable or black-box, so gradients are unavailable. We introduce Uncertainty-Aware Sequential Monte Carlo (UA-SMC), a projection-free sampler for hard-constrained diffusion. UA-SMC directly approximates the probability of eventual constraint satisfaction and uses it as a Feynman--Kac potential. A practical time-dependent schedule captures contracting terminal uncertainty while avoiding state-dependent gradients. We analyze how approximation error in these potentials propagates to the intermediate targets and derive a finite-particle error bou
    
[^238]: 亚6GHz无线射线追踪中面向树冠电磁响应的物理引导神经代理模型

    Physics-Guided Neural Surrogates for Tree-Canopy Electromagnetic Responses in Sub-6 GHz Wireless Ray Tracing

    [https://arxiv.org/abs/2612.29656](https://arxiv.org/abs/2612.29656)

    FoliaRT提出了一种物理引导的可复用神经树冠表示，通过可求解的多重散射模型生成训练数据并训练形态条件化神经代理，从而在亚6GHz无线射线追踪中高效且准确地建模植被的透射、吸收与方向性散射响应。

    

    准确建模无线电波在植被中的传播对于无线覆盖预测和网络规划至关重要。然而，传统的射线追踪器通常依赖于简化的植被表示，主要只考虑衰减效应，而忽略了树冠内部电磁相互作用所引起的方向性散射。详细的电磁仿真能够捕捉这些相互作用，但对于大规模无线场景而言计算代价过高。我们提出了FoliaRT，一种可复用的神经树冠表示方法，能够在特定站点的射线追踪中实现高效且具有物理依据的植被建模。FoliaRT首先开发了一个易于处理的多重散射模型，用于生成跨越多种树冠结构和入射波条件的电磁响应。基于这些响应，我们训练了一个形态条件化的神经模型——学习型树冠门户，用于预测透射、吸收和方向性散射等电磁响应。

    arXiv:2612.29656v1 Announce Type: cross  Abstract: Accurately modeling radio propagation through vegetation is essential for wireless coverage prediction and network planning. However, conventional ray tracers often rely on simplified foliage representations that primarily account for attenuation, overlooking the directional scattering caused by electromagnetic interactions within tree canopies. Detailed electromagnetic simulations can capture these interactions but are computationally prohibitive for large-scale wireless scenes. We present FoliaRT, a reusable neural canopy representation that enables efficient, physics-informed vegetation modeling in site-specific ray tracing. FoliaRT first develops a tractable multiple-scattering model to generate electromagnetic responses across diverse canopy structures and incident wave conditions. Using these responses, we train a morphology-conditioned neural model, the learned canopy portal, that predicts transmission, absorption, and direction
    
[^239]: 通过干预复合刻画构造性因果抽象

    Characterizing Constructive Causal Abstraction via Intervention Composition

    [https://arxiv.org/abs/2612.29649](https://arxiv.org/abs/2612.29649)

    本文证明强τ-抽象在一般情形下并不蕴含构造性抽象（即使低层模型无边、机制解析、噪声满支撑且映射满秩），并给出刻画：在完整规范域上保持干预复合是强τ-抽象具有构造性的充分条件。

    

    因果抽象将不同描述层次上的因果模型关联起来。构造性抽象被广泛使用，并提供了有用的结构性质。Beckers 与 Halpern 猜想，在少量技术条件下，强 τ-抽象将蕴含构造性。现有的正面结果仅限于线性结构因果模型并依赖附加假设。我们针对一般情形展开研究。首先，一个固定的无边（edgeless）低层模型可以与任意高层 DAG 构成强抽象，即使其机制为解析函数、噪声独立且具有满支撑、抽象映射为满秩，也是如此。其次，对于强 τ-抽象而言，在完整规范域上保持干预复合是其具有构造性的充分条件。该条件严格强于映射本身的构造性：自然的聚合抽象虽具构造性，却允许存在违反复合保持性的规范干预。此类干预也会导致已发表（的工作中出现失效……原文摘要在此处截断）

    arXiv:2612.29649v1 Announce Type: new  Abstract: Causal abstraction relates causal models across levels of description. Constructive abstractions are widely used and provide useful structural properties. Beckers and Halpern conjectured that strong $\tau$-abstraction would imply constructivity under minor technical conditions. Existing positive results concern linear structural causal models under additional assumptions. We address the general case. First, a fixed edgeless low-level model admits strong abstractions with arbitrary high-level DAGs, even with analytic mechanisms, independent full-support noise, and a full-rank abstraction mapping. Second, for strong $\tau$-abstractions, preservation of intervention composition on the full canonical domain is sufficient for constructivity. This condition is stronger than constructivity of the mapping: natural aggregations admit canonical interventions that violate composition preservation. Such interventions also cause failures in published
    
[^240]: GMAtari：一个具有标准化接口和评估的Atari基准测试

    GMAtari: An Atari Benchmark With Standardized Interface and Evaluation

    [https://arxiv.org/abs/2612.29626](https://arxiv.org/abs/2612.29626)

    GMAtari提出了一个具有标准化接口和统一评估协议的Atari基准测试，通过让基准框架调用智能体来颠覆传统的智能体-环境关系，并以学习期间每分钟平均奖励作为统一指标，确保不同算法的结果可直接比较。

    

    街机学习环境（ALE）是强化学习研究的经典环境，大量工作集中在40万帧和2亿帧的训练机制上。然而，由于环境配置、训练协议和统计分析方面的差异，已发表的结果往往无法直接比较。我们提出了GMAtari，这是一个旨在加速从单一经验流中学习的算法的开发和可靠评估的基准测试。我们通过引入标准化接口颠覆了传统的智能体-环境关系，在该接口中，基准测试框架调用智能体并驱动环境交互。该框架实现在单个文件中，软件依赖极少，确保了不同智能体实现之间一致的环境交互、日志记录和评分。我们将单游戏性能定义为学习期间每分钟的平均奖励，而无需单独的测试阶段。

    arXiv:2612.29626v1 Announce Type: new  Abstract: The Arcade Learning Environment (ALE) is a canonical environment for reinforcement learning research, with substantial work centered on 400k- and 200M-frame regimes. However, published results are often not directly comparable due to differences in environment configuration, training protocols, and statistical analysis. We introduce GMAtari, a benchmark designed to accelerate the development and reliable evaluation of algorithms that learn from a single stream of experience. We invert the conventional agent-environment relationship by introducing a standardized interface where the benchmark harness calls the agent and drives environment interaction. The harness is implemented in a single file with minimal software dependencies and ensures consistent environment interaction, logging, and scoring across agent implementations. We define single-game performance as the average reward per minute during learning, without separate testing phases
    
[^241]: MOSAIC：面向概念学习的模式感知原型神经符号人工智能

    MOSAIC: Mode-Aware Prototypical NeuroSymbolic AI for Concept Learning

    [https://arxiv.org/abs/2612.29621](https://arxiv.org/abs/2612.29621)

    提出MOSAIC方法，仅利用概念级标注通过无限混合模型自动发现概念背后的多个潜在模式，并将其与任意神经符号推理器耦合，理论上证明了最优模式感知预测器可接地概念并以置换等价方式恢复各模式，从而解决了现有单原型方法在概念具有多种实现方式时无法有效缓解推理捷径的问题。

    

    神经符号（NeSy）预测器需要解耦的概念才能实现稳健的泛化，然而仅在知识监督下，它们容易出现推理捷径（RSs），即以非预期语义满足知识的概念映射。原型神经符号预测器通过最少的概念标注来缓解推理捷径问题，但每个概念仅用单个原型进行接地，当一个概念存在多种实现方式（即模式），且这些模式无法先验得知时，这种做法存在局限。我们形式化了每个概念具有多个潜在模式的神经符号数据生成过程，并提出了面向概念学习的模式感知原型神经符号人工智能MOSAIC，该方法仅利用概念级标注，通过无限混合模型发现匿名模式，并将其与任意神经符号推理器耦合。我们推导了其嵌入更新过程，并证明了最优的模式感知预测器能够正确接地概念并以置换等价的方式恢复其模式，查询到原型的距离可以识别这些预测器……

    arXiv:2612.29621v1 Announce Type: cross  Abstract: NeuroSymbolic (NeSy) predictors need disentangled concepts to generalise robustly, yet under knowledge supervision alone they are prone to reasoning shortcuts (RSs): concept mappings that satisfy the knowledge with unintended semantics. Prototypical NeSy predictors mitigate RSs with minimal concept annotations, but ground each concept with a single prototype, which is limiting when a concept has several realisations, or modes, unknown a priori. We formalise a NeSy data-generation process with multiple latent modes per concept and propose Mode-Aware PrOtotypical NeuroSymbolic AI for Concept Learning (MOSAIC), which discovers anonymous modes from concept-level annotations alone using infinite mixtures and couples them with any NeSy reasoner. We derive its embedding update and prove that optimal mode-aware predictors ground the concepts and recover their modes up to a permutation, that query-to-prototype distances identify these predictor
    
[^242]: 使用单个量子比特的喷注标记

    Jet tagging with a single qubit

    [https://arxiv.org/abs/2612.29617](https://arxiv.org/abs/2612.29617)

    该论文提出了一种仅使用单个量子比特的喷注标记量子电路，将每个喷注成分的运动学信息编码为量子比特旋转，在顶夸克标记和夸克-胶子标记任务上超越现有量子方法，并以少1万倍的可训练参数量在顶夸克标记上超越了经典深度学习标记器。

    

    在高能对撞机实验中，喷注标记用于识别引发喷注的粒子类型。量子硬件的最新进展推动了量子机器学习在喷注标记中的探索，其中喷注通常被编码到多个量子比特的寄存器中。我们提出了一种使用单个量子比特进行喷注标记的量子电路。每个喷注成分的运动学信息被编码为量子比特的旋转，使电路能够利用所有喷注成分，而不受当前量子设备寄存器宽度的限制。我们证明了该方法在顶夸克标记和夸克-胶子标记两项任务上都优于现有的量子机器学习喷注标记器。在顶夸克标记任务中，我们的方法还超过了已发表的两个经典深度学习喷注标记器的性能，同时可训练参数减少了10^4倍。据我们所知，这是第一个超越已发表的经典深度学习标记器性能的量子喷注标记器。

    arXiv:2612.29617v1 Announce Type: cross  Abstract: In high-energy collider experiments, jet tagging identifies the type of particle that initiated a jet. Recent advances in quantum hardware have motivated the exploration of quantum machine learning for jet tagging, in which a jet is typically encoded into a register of multiple qubits. We present a quantum circuit that performs jet tagging using a single qubit. The kinematics of each jet constituent are encoded as rotations of the qubit, allowing the circuit to use all constituents without being limited by the register width of present quantum devices. We demonstrate that our approach outperforms existing quantum machine learning jet taggers in both top quark tagging and quark--gluon tagging. In top quark tagging, our approach also exceeds the published performance of two classical deep-learning jet taggers while using $10^4$ times fewer trainable parameters, making it, to our knowledge, the first quantum jet tagger to exceed the publi
    
[^243]: 单次遍历中选择权重衰减参数

    Selecting Weight Decay Parameters in a Single Pass

    [https://arxiv.org/abs/2612.29615](https://arxiv.org/abs/2612.29615)

    提出了一种在单次梯度下降中交替更新模型和正则化参数、从而自动选择权重衰减参数的算法，可替代昂贵的网格搜索并无调参加速grokking。

    

    我们提出了一种算法，可以在单次梯度下降过程中选择Tikhonov正则化（即权重衰减）的参数，而无需针对多个取值反复求解正则化问题。受Morozov偏差原理的启发，我们为损失的次优性设定一个阈值，并寻找满足该阈值的最大正则化参数，交替更新模型参数和正则化参数。我们证明了对于最小二乘问题，该方法能够线性收敛到最优参数，并通过实验表明该方法可推广到一般损失函数和小批量近似。在机器学习中，该方法能够高效地匹配昂贵的网格搜索所得的权重衰减值，并且无需调参即可加速grokking（顿悟）现象的出现。

    arXiv:2612.29615v1 Announce Type: new  Abstract: We propose an algorithm that selects the parameter of Tikhonov regularization, or weight decay, in a single pass of gradient descent, instead of solving the regularized problem for many values. Taking inspiration from Morozov's discrepancy principle, we fix a threshold on the sub-optimality of the loss and look for the largest regularization parameter that satisfies it, alternately updating the model and the regularization parameters. We prove linear convergence to the optimal parameter for least squares, and show empirically that the method extends to general losses and mini-batch approximations. In machine learning, it efficiently matches a costly grid-searched weight decay and accelerates grokking without tuning.
    
[^244]: 基于离线数据实现精确控制的动作坐标世界模型

    Action-coordinate world models for precise control from offline data

    [https://arxiv.org/abs/2612.29612](https://arxiv.org/abs/2612.29612)

    该论文提出“动作坐标”潜在表示，让动作在其中线性作用且目标位于原点，从而把结构从规划器转移到表示中，使世界模型能够仅凭离线数据实现精确控制。

    

    世界模型先被训练用于预测，然后被用于规划。当任务要求精确性时，这两个目标就会分离开来：一个能够拟合其观测的模型，仍然可能让规划器找不到通往目标的路径。我们研究这样一类任务：物体必须被精确放置以最大化某个信号，尽管它们的位置从未被直接观测到，并且环境上下文既会使物体发生位移，又会使每一个运动产生畸变。针对这些任务，我们引入了“动作坐标”（action-coordinates）——一种潜在表示，其中动作以线性方式作用，而目标位于原点——并在此基础上构建了一种世界模型架构，将结构从规划器转移到表示本身之中。我们的理论给出了动作坐标存在的条件、它们所施加的结构，以及何时能够从高维观测中学习它们，同时给出了一个闭式策略及其最优性成立的条件。在高保真、视觉……（摘要在此处被截断）

    arXiv:2612.29612v1 Announce Type: new  Abstract: World models are trained to predict and then used to plan. Where the task demands precision, the two objectives come apart: a model that fits its observations can still leave the planner without a route to the target. We study tasks in which objects have to be placed precisely to maximize a signal, although their positions are never observed directly and a context both displaces them and distorts every movement. For them, we introduce action-coordinates, latent representations in which actions act linearly and the target sits at the origin, and build a world model architecture on top of them that moves structure from the planner into the representation. Our theory gives conditions under which action-coordinates exist, the structure they impose, and when they can be learned from high-dimensional observations, together with a closed-form policy and conditions under which it is optimal. On challenging benchmarks of high-fidelity, visually o
    
[^245]: 通过渐进式迁移将稠密推荐知识内化于生成式推荐

    Internalizing Dense Recommendation Knowledge for Generative Recommendation via Progressive Transfer

    [https://arxiv.org/abs/2612.29601](https://arxiv.org/abs/2612.29601)

    提出DEGET渐进式迁移框架，首次将稠密推荐知识内化到生成式推荐原生的编码器-解码器架构中用于训练生成模型本身，通过全目录稠密匹配优化语义投影器与编码器，从而提升生成式推荐性能。

    

    生成式推荐（GR）已成为一种有前景的端到端物品检索范式，它直接从用户交互历史中生成目标物品的语义标识符（SID）。近期研究凸显了稠密推荐（DR）知识对提升生成式推荐性能的价值。然而，现有方法主要将稠密推荐知识用于语义标识符的学习或辅助性稠密检索，而其在训练生成模型本身的潜力尚未得到充分探索。我们提出了DEGET，一个渐进式的稠密到生成迁移框架，将稠密匹配中的稠密推荐知识整合到生成式推荐原生的编码器-解码器架构中。DEGET首先通过全目录稠密匹配联合优化语义投影器与编码器，使其能够从稠密推荐中捕获用户偏好知识；随后利用学到的投影器将物品量化为语义标识符。在冻结整个编码器与稠密物品表示的前提下……

    arXiv:2612.29601v1 Announce Type: cross  Abstract: Generative recommendation (GR) has emerged as a promising paradigm for end-to-end item retrieval, directly generating semantic identifiers (SIDs) of target items from user interaction histories. Recent studies have highlighted the value of dense recommendation (DR) knowledge for improving performance in GR. However, existing approaches primarily exploit DR knowledge for SID learning or auxiliary dense retrieval, leaving its potential for training the generative model itself underexplored. We propose DEGET, a progressive Dense-to-Generative Transfer framework that integrates DR knowledge of dense matching into GR's native encoder-decoder architecture. DEGET first jointly optimizes the semantic projector and encoder through full-catalog dense matching, enabling them to capture user preference knowledge from DR. The learned projector is then used to quantize items into SIDs. With the entire encoder and dense item representations frozen, w
    
[^246]: 基于扩散模型的生成式提示用于循环域持续适应

    Generative Prompting with Diffusion for Recurring-Domain Continual Adaptation

    [https://arxiv.org/abs/2612.29596](https://arxiv.org/abs/2612.29596)

    该论文提出基于扩散模型的提示生成方法DiffPrompt，通过生成领域特定提示替代持续优化模型参数，解决了循环域终身持续适应中无监督更新误差累积导致的不稳定性以及参数更新成本高昂的问题。

    

    持续测试时适应（TTA）处理带有未标记数据的顺序分布外场景，但忽视了现实世界中长期的、循环出现的分布内方面。因此，我们引入了终身持续适应这一新问题，使模型在遇到具有顺序性和循环性域的分布内数据流时，能够高效检索特定领域的知识。我们发现基于优化的持续TTA方法在所提出的问题上表现不佳，原因在于两个主要缺陷：1）由于无监督参数更新的误差累积，这些方法在适应长期循环出现的域时表现出不稳定性；2）更新模型参数成本高昂，对于资源受限的设备来说不切实际。为了解决这些挑战，我们提出了一种基于扩散模型的提示生成方法。

    arXiv:2612.29596v1 Announce Type: new  Abstract: Continual Test-time Adaptation (TTA) addresses sequential out-of-distribution scenarios with unlabeled data but overlooks long-term and recurring in-distribution aspects of the real world. Therefore, we introduce Lifelong Continual Adaptation, which enables models to efficiently retrieve domain-specific knowledge when encountering in-distribution data streams with sequential and recurring domains. We found that optimization-based Continual TTA methods underperform on the proposed problem due to two major pitfalls: 1) these methods exhibit instability when adapting to long-term recurring domains due to error accumulation from unsupervised parameter updates; 2) updating the model's parameters is expensive and impractical for resource-constrained devices. To address these challenges, we propose a diffusion-based prompt generation method (DiffPrompt). Specifically, instead of continually optimizing the foundation model, we generate domain-sp
    
[^247]: 知识诱导因果效应估计的诊断半径

    A Diagnostic Radius for Knowledge-Induced Causal Effect Estimation

    [https://arxiv.org/abs/2612.29594](https://arxiv.org/abs/2612.29594)

    该论文提出了“崩溃半径”这一针对特定查询的诊断指标，精确量化了在因果效应估计中需要被反驳多少个知识诱导的闭包方向才会使调整集失效，实验表明其对知识损坏下估计可靠性的预测能力（秩相关系数0.75–0.81）远超传统的结构汉明距离（最高0.14）。

    

    观察性因果发现通常识别出的是因果图的等价类，而非唯一的因果图。在实际应用中，背景知识或专家知识可以进一步约束不确定的边方向，此后可靠的方向规则会传播其逻辑推论。我们提出了一个针对特定查询的证书：在等价类正确的前提下，使固定的调整集可能失效之前必须被反驳的最少闭包方向数量，该数值可通过收缩操作精确计算，而无需枚举知识状态空间。在生成器通过瞄准处理变量与调整集的分离程度而将实例分布在不同半径水平上的合成图中，这一崩溃半径在三层和四层知识损坏下以0.75到0.81的秩相关系数追踪受损知识下的存活情况，而与真实图的结构汉明距离的秩相关系数最高仅为0.14。当查询改为在没有目标……（原文摘要在此处被截断）

    arXiv:2612.29594v1 Announce Type: new  Abstract: Observational causal discovery usually identifies an equivalence class of causal graphs rather than a unique graph. In applied settings, background or expert knowledge can further constrain uncertain edge orientations, after which sound orientation rules propagate their logical consequences. We give a query-specific certificate: the fewest closure orientations that must be contradicted before a fixed adjustment set can fail, conditional on a correct equivalence class, computed exactly by retractions without enumerating the space of knowledge states. On synthetic graphs whose generator spreads instances across radius levels by targeting the treatment's separation from the adjustment set, this breakdown radius tracks survival to corrupted knowledge at a rank correlation of 0.75 to 0.81 under three- and four-tier corruption, against at most 0.14 for structural Hamming distance to the true graph. When the query is instead drawn without targe
    
[^248]: SCHEMA：面向通信争用调度的分层强化学习

    SCHEMA: Hierarchical Reinforcement Learning for Scheduling Under Communication Contention

    [https://arxiv.org/abs/2612.29590](https://arxiv.org/abs/2612.29590)

    SCHEMA提出了一种分层强化学习调度框架，突破了传统静态通信成本假设，通过建模通信争用使传输成本随调度器自身放置决策动态变化的特性，从而更准确地优化任务图调度的总完工时间。

    

    在少量机器上调度由大量相互依赖任务构成的图，是分布式计算和高性能计算中的一个基础性问题，其应用涵盖云作业调度、编译器算子放置以及加速器上的计算图执行等。当任务数量远超机器数量时，该问题最为困难，此时决定总完工时间（makespan）的是通信而非计算。大多数调度器将机器间数据传输的成本视为固定且预先已知的。但在争用情况下这一假设失效：当数据传输争夺共享资源时，通信成本不再是固定的，而是取决于调度器自身先前的放置决策。因此，在静态成本假设下训练的价值函数会错误预测实际达到的总完工时间，且该误差随争用加剧而增长。SCHEMA正是围绕这一效应构建的强化学习框架，它将调度问题建模为一个分层马尔可夫决策过程，其两个层次……

    arXiv:2612.29590v1 Announce Type: cross  Abstract: Scheduling a large graph of dependent tasks on a small pool of machines is a foundational problem in distributed and high-performance computing, with applications in cloud job scheduling, compiler operator placement, and computation-graph execution on accelerators, among others. It is hardest when tasks vastly outnumber machines, where communication, not computation, dominates makespan. Most schedulers treat the cost of moving data between machines as fixed and known in advance. Under contention this fails. When data transfers compete for shared resources, the cost of communication is no longer fixed but depends on the scheduler's own earlier placements. A value function trained under static costs therefore mispredicts the makespan actually achieved, and the error grows as contention increases. SCHEMA is a reinforcement-learning framework built around this effect. It casts scheduling as a hierarchical Markov decision process whose two 
    
[^249]: 无法遗忘、无法停止：就近取整使混合推理模型的循环状态陷入停滞

    Cannot Forget, Cannot Stop: Rounding to Nearest Stalls the Recurrent State of Hybrid Reasoning Models

    [https://arxiv.org/abs/2612.29580](https://arxiv.org/abs/2612.29580)

    该论文发现 bf16 的就近取整会使混合推理模型循环状态中小于 0.5 ULP 的更新陷入停滞，导致模型“无法遗忘”而推理失控，并提出仅用随机舍入即可让 bf16 恢复到 fp32 的精度水平。

    

    诸如 vLLM 等服务引擎通常将混合语言模型的循环状态以 bf16 格式存储以节省内存。在近期数学竞赛的题目上，我们测试的全部十个推理模型在使用 bf16 时比使用 fp32 更频繁地达到 token 上限。在最高 32K token 的预算下，当 vLLM 默认使用 bf16 时，准确率最多下降 9.2 个百分点；而当手动选择或通过部署方案选择 bf16 时，准确率最多下降 20 个百分点。其原因在于“就近取整”会使小于末位单位一半（0.5 ULP）的更新陷入停滞。我们所研究的 Gated DeltaNet 模型在其最慢的头中失去了状态衰减，而 Nemotron 的 Mamba-2 模型则丢失了微小的写入操作。我们通过仅跳过这些停滞的更新在 fp32 中重现了该故障，并通过仅对这些更新采用随机舍入在 bf16 中逆转了该故障。在我们的主要实验中，带随机舍入的 bf16 与 fp32 表现相当，我们提出的确定性 fp32 规模格式在 Gated DeltaNet 上也达到了同样效果。在实践中，高负载可能会掩盖……（原文摘要在此处截断）

    arXiv:2612.29580v1 Announce Type: cross  Abstract: Serving engines such as vLLM often store the recurrent state of hybrid language models in bf16 to save memory. On problems from recent math competitions, all ten reasoning models we test hit the token limit more often with bf16 than with fp32. At budgets up to 32K tokens, accuracy drops by up to 9.2 points where vLLM defaults to bf16 and 20 points when bf16 is chosen manually or via deployment recipes. The cause is rounding to nearest, which stalls updates smaller than half a unit in the last place (0.5 ULP). The Gated DeltaNet models we study lose state decay in their slowest heads, while Nemotron's Mamba-2 models lose small writes. We reproduce the failure in fp32 by skipping only the stalled updates and reverse it in bf16 by rounding only those updates stochastically. In our main experiments, bf16 with stochastic rounding matches fp32, as does our deterministic fp32-scale format on Gated DeltaNet. In practice, heavy load can mask th
    
[^250]: 先理解后预测：基于视觉语言模型的多城市城市动态预测

    Understanding Before Forecasting: Multi-City Urban Dynamics Prediction with Vision-Language Model

    [https://arxiv.org/abs/2612.29577](https://arxiv.org/abs/2612.29577)

    提出了统一的视觉语言框架UrbanBind，通过问答引导的时空知识接地等紧密耦合组件，解决多城市城市动态预测中领域知识缺失、灵活任务理解不足与跨城市知识共享冲突三大挑战。

    

    多城市城市动态预测需要在异构城市间捕捉细粒度的时空模式，同时在多样化的城市环境中有效迁移知识。视觉语言模型凭借其大规模预训练、多模态表示和泛化能力，为该任务提供了潜在机遇。然而，视觉语言模型缺乏关于时空城市动态的领域专业知识，也难以理解在目标动态、空间区域与尺度以及预测时间上各不相同的灵活预测任务。此外，异构的城市分布可能在联合学习过程中引发相互冲突的优化目标，阻碍有效的跨城市知识共享。在本文中，我们提出了UrbanBind，这是一个用于多城市城市动态预测的统一视觉语言框架，包含三个紧密耦合的组件：（一）问答引导的时空知识接地……

    arXiv:2612.29577v1 Announce Type: cross  Abstract: Multi-city urban dynamics prediction requires capturing fine-grained spatial-temporal patterns across heterogeneous cities while effectively transferring knowledge across diverse urban environments. Vision-language models (VLMs), with their large-scale pretraining, multimodal representation, and generalization capabilities, offer a potential opportunity for this task. However, VLMs lack domain-specific knowledge of spatial-temporal urban dynamics and an understanding of flexible prediction tasks that vary in target dynamics, spatial regions and scales, and prediction times. Moreover, heterogeneous city distributions can induce conflicting optimization objectives during joint learning, hindering effective cross-city knowledge sharing. In this paper, we propose UrbanBind, a unified visual-language framework for multi-city urban dynamics prediction with three tightly coupled components: (i) QA-Guided Spatial-Temporal Knowledge Grounding, 
    
[^251]: 时间序列基础模型可以成为不规则时间序列的有效预测器

    Time Series Foundation Models Can Be Effective Forecasters for Irregular Time Series

    [https://arxiv.org/abs/2612.29573](https://arxiv.org/abs/2612.29573)

    该研究提出一种受时间点过程启发的事件序列输入接口，使冻结的时间序列基础模型无需规则网格插补即可直接对不规则时间序列进行预测，并在85个Time-IMM序列上证明该接口在多个模型和数据集上比规则网格接口误差更低。

    

    时间序列基础模型在各个领域提供了强大的零样本预测能力。它们无需任务特定训练即可迁移的特性使其在稀疏不规则预测场景中颇具吸引力，然而它们通常应用于规则采样的序列。受时间点过程建模的启发，我们研究了一种推理时的事件序列接口，该接口通过观测值和事件间时间间隔来表示每个观测事件，使冻结的 TSFM 能够在不进行规则网格插补的情况下产生下一事件的值和发生时间的预测。在来自九个数据集族的 85 个 Time-IMM 序列上，对于所评估的五个 TSFM 中的每一个，事件序列接口都比规则网格接口取得了更低的归一化值 MAE 和 MSE；在九个数据集族中的八个上，两种误差也都更低。两种接口使用相同的冻结 TSFM 检查点，并在相同的保留样本上进行评估，这为输入接口可能是影响预测性能的重要因素提供了证据。

    arXiv:2612.29573v1 Announce Type: cross  Abstract: Time series foundation models (TSFMs) offer strong zero-shot forecasting across domains. Their ability to transfer without task-specific training makes them attractive for sparse irregular forecasting, yet they are typically applied to regularly sampled sequences. Inspired by temporal point process modeling, we study an inference-time event-sequence interface that represents each observed event by its value and inter-event interval, enabling frozen TSFMs to produce next-event value and timing forecasts without regular-grid imputation. On 85 Time-IMM series from nine dataset families, the event-sequence interface achieves lower normalized value MAE and MSE than regular-grid interfaces for each of the five evaluated TSFMs; both errors are also lower in 8 of 9 dataset families. Both interfaces use the same frozen TSFM checkpoint and are evaluated on the same held-out examples, providing evidence that the input interface can be an importan
    
[^252]: 相位-坐标系-物体：面向机器人操作中一次性模仿学习的执行前筛查

    Phase-Frame-Object: Pre-Execution Screening for One-Shot Imitation Learning in Robotic Manipulation

    [https://arxiv.org/abs/2612.29549](https://arxiv.org/abs/2612.29549)

    提出Phase-Frame-Object（PFO）方法，在执行前对一次性模仿学习中的阶段分割、坐标系对齐和物体绑定进行筛查，利用无量纲松弛量的软最小值决定是否执行、指导重试并排序候选位姿，从而无需逐次部署校准即可提升机器人操作技能迁移的可靠性。

    

    一次性模仿学习将技能从单个演示迁移到具有不同物体位姿的新场景中。在以物体为中心的迁移中，系统需要估计演示的接触阶段边界、场景到机器人的坐标系变换，以及每个阶段对应的物体及其位姿。这些估计共同决定了执行轨迹。然而在接触之后，这些误差会与滑移等扰动相互耦合，因此轨迹偏差无法可靠地指示究竟是哪一项估计出了错。为此，我们提出了Phase-Frame-Object（PFO），它在执行之前对时间上的阶段分割、坐标系对齐和物体绑定进行检查。这些检查返回无量纲的松弛量，每个松弛量在其接受边界处为零。当各松弛量的软最小值非负时，PFO即执行操作，且无需针对每次部署进行校准。在被拒绝后，松弛量可用于选择需要重试的模块，软最小值则用于对候选物体位姿进行排序。在来自七个多阶段任务的451次真实世界测试中，PFO pr……（摘要在此处截断）

    arXiv:2612.29549v1 Announce Type: cross  Abstract: One-shot imitation transfers a skill from a single demonstration to a new scene with different object poses. In object-centric transfer, the system estimates the boundaries of the demonstrated contact phases, the scene-to-robot frame transform, and the object and its pose for each phase. These estimates determine the trajectory. After contact, their errors are coupled with disturbances such as slip, so deviations do not reliably indicate which estimate was wrong. We therefore present Phase-Frame-Object (PFO), which checks temporal phase segmentation, frame alignment, and object binding before execution. The checks return dimensionless slacks, each zero at its acceptance boundary. PFO executes when their soft minimum is nonnegative, without per-deployment calibration. After a rejection, the slacks select the module to retry and the soft minimum ranks candidate object poses. On 451 real-world rollouts from seven multi-phase tasks, PFO pr
    
[^253]: 超动态机器人操作

    Hyper-Dynamic Robot Manipulation

    [https://arxiv.org/abs/2612.29536](https://arxiv.org/abs/2612.29536)

    该论文提出将视觉-运动学习解耦的方法ExoDyn——机器人先通过观察学习场景动力学，再通过物理仿真中的强化学习掌握自身动力学，无需任何人类遥操作示教即可接住65%的高速飞行球。

    

    人类学习接球这类反应性技能分为两个部分：他们首先学习抛出的球如何飞行，然后练习移动自己的手去迎接它。要让机器人在这些任务中取得成功，也需要类似的过程。然而，机器人操作通常作为单一的视觉-运动技能来训练，即通过模仿由人类专家遥操作产生的示教数据。在超动态任务中，物体以每秒数米的速度运动，机器人只有不到一秒钟的时间做出反应。人类专家遥操作机器人根本无法跟上，示教数据也缺失了大量的技能要素。我们像人类一样，将视觉-运动学习解耦。在接触之前，物体的运动不依赖于机器人，因此机器人可以通过观察来学习这些场景动力学。随后，机器人通过练习来学习自身的执行器动力学，即在物理仿真器中使用强化学习进行训练。在完全不需要人类专家遥操作示教的情况下，我们的ExoDyn策略可以接住65%的球。

    arXiv:2612.29536v1 Announce Type: cross  Abstract: Humans learn reactive skills like catching a ball in two parts: they first learn how a thrown ball flies, then practice moving their own hands to meet it. Getting robots to succeed at these tasks requires a similar process. However, manipulation is usually trained as one visuo-motor skill, by imitating demonstrations teleoperated by human experts. In hyper-dynamic tasks, the object moves at several meters per second, and the robot has a fraction of a second to react. A human expert teleoperating the robot cannot keep up, and the demonstrations miss much of the skill. We instead decouple visuo-motor learning, as people do. Until contact, the object's motion does not depend on the robot, so the robot learns these scene dynamics by watching. The robot then learns its actor dynamics by practice, with reinforcement learning in a physics simulator. Without demonstrations teleoperated by a human expert, our ExoDyn policy catches 65% of balls 
    
[^254]: 面向控制的后训练世界模型

    Post-training World Models for Control

    [https://arxiv.org/abs/2612.29520](https://arxiv.org/abs/2612.29520)

    该论文提出一种通过零阶优化对JEPA世界模型进行后训练、使其直接为规划而优化的方法，在四个模拟控制任务上将平均成功率从67%提升至88%（在预算受限30倍时从28%提升至55%），优于依赖人工设计修改的现有方法。

    

    联合嵌入预测架构世界模型（JEPA WM）的核心思想是通过在潜空间中预测动态来实现规划。然而，JEPA 世界模型从未针对规划本身进行训练，因此以往关注下游性能的工作都依赖于被认为对控制有用的人工设计修改，例如使用专家演示、辅助损失项或更复杂的规划器。与之相反，我们提出了一种直接为规划而训练世界模型的方法：首先，通过标准的 JEPA 目标从离线数据中学习环境动态；然后，使用零阶优化进行后训练以提升下游性能。在新的、更具挑战性的控制任务上，在参考规划预算下，后训练将四个模拟环境中的平均成功率从67%提升至88%；在规划预算受限30倍的条件下，从28%提升至55%。在这两种设置中，经过后训练的世界模型都优于许多依赖人工设计修改的方法。

    arXiv:2612.29520v1 Announce Type: new  Abstract: The premise of Joint Embedding Predictive Architecture World Models (JEPA WMs) is to enable planning by predicting dynamics in latent space. Yet JEPA WMs are never trained for planning itself, so prior works focusing on downstream performance rely on hand-engineered modifications deemed useful for control, such as using expert demonstrations, auxiliary loss terms, or more sophisticated planners. In contrast, we present a recipe to directly train WMs for planning: first, learn environmental dynamics from offline data via a standard JEPA objective; then, post-train for downstream performance using zeroth-order optimization. On new, challenging control tasks, post-training raises the average success rate across four simulated environments from 67\% to 88\% under the reference planning budget, and from 28\% to 55\% under \(30\times\) more restricted planning. In both settings, post-trained WMs outperform many methods that rely on hand-engine
    
[^255]: TTS-Route：即时构建的查询自适应测试时扩展图

    TTS-Route: Query-Adaptive Test-Time Scaling Graphs on the Fly

    [https://arxiv.org/abs/2612.29495](https://arxiv.org/abs/2612.29495)

    该论文提出了查询自适应测试时扩展路由这一新问题，针对每个查询的需求动态选择模型、扩展策略和TTS图结构，从而在给定平均计算预算下最大化LLM性能。

    

    测试时扩展通过在推理时分配额外计算来提升大型语言模型的性能。然而，现有工作通常优化任务级别的计算分配，例如在整个任务中使用单一的TTS图，忽视了每个查询之间计算需求的巨大差异。因此，我们研究了一个新颖的问题——查询自适应TTS路由：给定一个从弱到强的LLM模型池和一个目标平均计算预算，目标是为每个查询自适应地选择模型、扩展策略以及实际实现的TTS图。这一任务具有挑战性，因为非欧几里得的TTS图难以直接预测，具有信息量的配置信号尚不明确，且全局计算预算需要在各查询之间自适应分配。为应对这些挑战，我们的初步实验揭示了三个关键洞察：（1）TTS图应根据运行时的响应质量进行自适应调整；（2）每个动作的成功概率提供了一个稳定的学习目标；

    arXiv:2612.29495v1 Announce Type: cross  Abstract: Test-Time Scaling (TTS) improves large language models (LLMs) by allocating additional computation at inference time. However, existing work typically optimizes task-level compute allocation, such as using a single TTS graph across a task, overlooking substantial variation in per-query compute requirements. We therefore study a novel problem of query-adaptive TTS routing: given a weak-to-strong LLM pool and a target average compute budget, the goal is to adaptively select the model, scaling strategy, and realized TTS graph for each query. This is challenging because non-Euclidean TTS graphs are difficult to predict directly, informative configuration signals remain unclear, and global compute must be allocated adaptively across queries. To address these challenges, our pilot experiments reveal three insights: (1) TTS graphs should adapt to runtime response quality; (2) per-action success probabilities provide a stable learning target; 
    
[^256]: Web2LongTraj：从自然网页语料库中扩展用于中间训练的长时程智能体轨迹

    Web2LongTraj: Scaling Long-Horizon Agent Trajectories from Natural Web Corpora for Mid-Training

    [https://arxiv.org/abs/2612.29491](https://arxiv.org/abs/2612.29491)

    该论文提出Web2LongTraj流水线，从自然网页语料中挖掘真实多步骤问题解决记录并编译为115万条有源可溯的审计轨迹，并通过AnchorStretch和ArtifactStitch两个算子将短轨迹沿任务内依赖距离和多任务组合两个维度扩展为长时程训练监督，用于中间训练。

    

    长时程智能体轨迹的获取成本高昂，因为大多数现有流程都是在人工设计的可执行环境中合成这些轨迹。我们提出了Web2LongTraj，这是一个以语料库为先的流水线，它从自然网页语料中挖掘真实的多步骤问题解决记录，并将其编译为有源可溯的智能体轨迹，其中动作和结果受源内容约束，观测内容经过机器输出形式的审计。通过筛选3.17亿条网页记录，Web2LongTraj首先产生了115万条经过审计的轨迹。随后我们提出两个算子，沿两个维度将短轨迹扩展为长时程监督信号：任务内依赖距离和多任务组合。AnchorStretch扩展轨迹内的依赖距离：它首先识别早期前提和依赖该前提的后续步骤，然后在两者之间插入主题相似的经过审计的片段。ArtifactStitch通过……（摘要在此处被截断）

    arXiv:2612.29491v1 Announce Type: cross  Abstract: Long-horizon agent trajectories are expensive to obtain because most existing pipelines synthesize them in manually engineered executable environments. We present Web2LongTraj, a corpus-first pipeline that mines natural web corpora for real multi-step problem-solving records and compiles them into source-grounded agent trajectories, with actions and outcomes constrained by the source and observations audited for machine-output form. Screening 317 million web records, Web2LongTraj first yields 1.15 million audited trajectories. We then propose two operators that expand short trajectories into long-horizon supervision along two axes: within-task dependency distance and multi-task composition. AnchorStretch extends dependency distances within a trajectory: it first identifies an early premise and a later step that depends on it, then inserts topically similar audited episodes between them. ArtifactStitch composes multi-task sessions by wa
    
[^257]: DownViT：一种基于CRPS的气候降水降尺度生成模型替代方案

    DownViT: A CRPS-Based Alternative to Generative Models for Climate Precipitation Downscaling

    [https://arxiv.org/abs/2612.29482](https://arxiv.org/abs/2612.29482)

    提出DownViT，一种基于CRPS损失的Vision Transformer集成降尺度方法，通过在网络各层注入噪声并经由单次前向传播生成集成成员，无需扩散模型的迭代推理即可高效完成气候降水降尺度。

    

    生成式深度学习方法最近在降水降尺度任务中展现出有前景的效果，尤其体现在重现极端事件和精细尺度空间结构的能力上。然而，这些方法通常需要大量的超参数优化和可观的计算资源。我们提出了DownViT，这是一种基于CRPS的简单Vision Transformer集成扩展方法，通过在架构的不同层拼接噪声来注入随机性，从而将确定性的降尺度架构转变为集成生成器。集成成员通过独立的前向传播获得，避免了扩散模型等方法所需的迭代推理。为了增强空间一致性，我们采用了增强的CRPS损失函数，通过加权因子将网格单元项和谱项相结合。与CORDEX-ML-Bench中最先进的降尺度模型的对比结果表明，DownVi（摘要原文截断）

    arXiv:2612.29482v1 Announce Type: new  Abstract: Generative deep learning methods have recently shown promising results in precipitation downscaling, particularly in their ability to reproduce extremes and fine-scale spatial structures. However, these methods typically require extensive hyperparameter optimization and substantial computational resources. We propose DownViT, a simple CRPS-based ensemble extension of a Vision Transformer that injects stochasticity by concatenating noise across different layers of the architecture, thereby transforming a deterministic downscaling architecture into an ensemble generator. Ensemble members are obtained from independent forward passes, avoiding the iterative inference required by methods such as diffusion models. To enhance spatial consistency, we adopt an augmented CRPS loss function combining grid-box and spectral terms through a weighting factor. Comparisons with state-of-the-art downscaling models from the CORDEX-ML-Bench show that DownVi
    
[^258]: 堆叠LLM推理优化技术：当单项加速效果无法叠加时

    Stacking LLM Inference Optimizations: When Individual Speedups Fail to Combine

    [https://arxiv.org/abs/2612.29477](https://arxiv.org/abs/2612.29477)

    本文通过穷举测量32种LLM推理优化技术组合，发现单项技术的加速表现无法预测其与其他技术叠加后的效果——全部启用可能比最优组合慢2倍以上，因此优化技术的取舍必须基于联合实测而非单独评估。

    

    推理部署通常会组合多种免训练优化技术，而这些技术通常是逐一单独评估的；我们追问：一项技术自身带来的加速，能否预测它与其它技术同时启用时是否仍然有益。我们在三种Qwen2.5模型规模、十种实现与工作负载场景下，测量了提示查找推测解码、SnapKV缓存淘汰、窗口注意力、int4权重量化以及批量大小为1或8的全部32种组合，并将各种技术选择规则在实测数据网格上进行回放验证。结果显示，把所有单独看来有益的技术全部启用，反而可能造成糟糕的选择：在我们的CUDA图循环中，7B模型的最优组合解码速度是全启用组合的2.04倍，这一差距在第二块GPU上同样得到复现，其部分原因在于每条序列需验证九个位置，这增加了每次权重矩阵乘法的行数，从而在批量处理下抵消了int4的收益（将验证位置减少到三个可将差距缩小至1.20倍）。在vLLM中，这种条件性减速出现在13个Qwen场景中的11个……

    arXiv:2612.29477v1 Announce Type: cross  Abstract: Inference deployments combine training-free techniques that are usually evaluated one at a time; we ask whether a technique's speedup on its own predicts whether to enable it alongside the others. We measure all 32 combinations of prompt-lookup speculation, SnapKV eviction, windowed attention, int4 weights and a batch size of one or eight across three Qwen2.5 model sizes in ten implementation and workload contexts, and replay selection rules against the measured grid. Enabling every technique that helps alone can yield a poor choice: on the 7B model in our CUDA-graph loop, the best combination decodes 2.04 times as fast, a gap reproduced on a second GPU and partly caused by verifying nine positions per sequence, which increases the row count per weight-matrix multiplication and erases int4's gain under batching (verifying three positions narrows the gap to a factor of 1.20). In vLLM, the conditional slowdown appears in 11 of 13 Qwen se
    
[^259]: 当早期更新改变后续更新时：测试时训练中存储目标之间的相互作用

    When Earlier Updates Change Later Ones: Interactions Among Stored Targets in Test-Time Training

    [https://arxiv.org/abs/2612.29462](https://arxiv.org/abs/2612.29462)

    该研究给出了测试时训练（TTT）中快速状态对存储目标可加的判别条件——当快速模型输出对参数线性时状态严格可加，否则早期更新会通过参数Hessian影响后续写入，并提出了利用混合目标系数及正反向差分将真实的更新间相互作用与非线性读取造成的混合区分开来的方法。

    

    测试时训练（TTT）将快速参数拟合到词元目标上。我们探究快速状态何时对目标是可加的，以及较早的目标何时会改变后续的写入。在键、步长和查询保持固定的情况下，当快速模型的输出对其参数是线性时，状态在任意步长下都是可加的。否则，较早的更新可能将参数移动到使后续写入发生变化的位置：其主导效应是将后续输出的参数Hessian与较早写入及被查询输出的梯度进行缩并，因此非零的Hessian允许相互作用的存在，但不保证其一定出现。即使每次更新都是独立计算的，非线性读取仍会混合各个目标；快速状态的混合目标系数在任意步长下都排除了这种读取混合，且两次写入的混合目标输出系数的正向减反向之差在主导阶上抵消了读取项。r个目标之间的相互作用不能……（摘要在此处被截断）

    arXiv:2612.29462v1 Announce Type: new  Abstract: Test-Time Training (TTT) fits fast parameters to token targets. We ask when the fast state is additive in the targets and when earlier targets alter later writes. With keys, step sizes, and query held fixed, the state is additive at every step size when the fast model's output is linear in its parameters. Otherwise an earlier update can move the parameters to where the later write differs: the leading effect contracts the later output's parameter Hessian with the earlier write and the gradient of the queried output, so a nonzero Hessian permits an interaction without guaranteeing one. A nonlinear readout mixes targets even when every update is computed independently; mixed-target coefficients of the fast state exclude this readout mixing at every step size, and the forward-minus-reversed difference of the two-write mixed-target output coefficient cancels the readout term at leading order. An interaction among $r$ targets cannot appear be
    
[^260]: 面向无人机配送机队自适应派发时机与订单合并的强化学习

    Reinforcement Learning for Adaptive Dispatch Timing and Order Consolidation in Drone Delivery Fleets

    [https://arxiv.org/abs/2612.29461](https://arxiv.org/abs/2612.29461)

    该论文提出一种基于分层注意力策略的强化学习方法，将无人机派发决策建模为事件驱动的半马尔可夫决策过程，从而自适应地优化派发时机与订单合并，在仿真中相比即时派发策略将平均成本降低0.026至0.125。

    

    即时派发虽然可以缩短配送时间，但会限制订单合并的机会。我们将派发决策建模为一个部分可观测的、事件驱动的半马尔可夫决策过程。对于每架可用的无人机，分层注意力策略首先决定是等待还是立即派发，然后选择等待时长或一次可行的飞行任务。当飞行任务可行且积压订单较多或截止时间余量不足时，安全机制会禁止等待。在训练过程中，我们在每个采样的决策点上使用相同的未来订单对允许执行的所有动作进行重放。我们在沙特阿拉伯达曼市的三个区域对4架大疆Matrice 600 Pro无人机进行了仿真，将能耗模型校准至两个已发表的悬停时长数据，并根据机场观测数据推导出8个天气类别。每个回合的成本综合考量了能耗、配送时间、延误和未完成的订单。在每个订单到达率和5个训练种子下各进行300个配对测试回合，学习到的策略的平均成本降低了0.026至0.125（摘要在此处截断）。

    arXiv:2612.29461v1 Announce Type: new  Abstract: Immediate dispatch can shorten delivery times but limit opportunities to consolidate orders. We model dispatch as a partially observed, event-driven semi-Markov decision process. For each available drone, a hierarchical attention policy chooses whether to wait or dispatch and then selects a wait duration or a feasible trip. A safeguard disables waiting if a trip is feasible and either the backlog is large or deadline slack is low. During training, we replay all allowed actions at each sampled decision using identical future orders. We simulated 4 DJI Matrice 600 Pro drones in three districts of Dammam, Saudi Arabia. We calibrated the energy model to two published hover durations and derived 8 weather classes from airport observations. Episode cost combines energy use, delivery time, lateness, and unfinished orders. Across 300 paired test episodes per arrival rate and 5 training seeds, mean cost was 0.026 to 0.125 lower for the learned po
    
[^261]: 面向连续控制的量子启发对比混合专家模型

    Quantum-Inspired Contrastive Mixture-of-Experts for Continuous Control

    [https://arxiv.org/abs/2612.29460](https://arxiv.org/abs/2612.29460)

    该论文提出量子启发的对比混合专家模型 CMoE，通过基于可学习门控密度矩阵特征值的谱路由机制，结合正负专家正交约束与由冯·诺依曼熵导出的对比谱熵损失，解决连续控制任务中的专家塌缩与表征冗余问题。

    

    混合专家架构在大型语言模型中已被实证证明是扩展深度神经网络参数的有效范式。但在非平稳环境下的连续控制任务中，这些门控机制经常遭受专家塌缩和冗余表征的问题。受量子力学启发，本工作提出了量子启发的对比混合专家模型，其包含一种由可学习门控密度矩阵特征值驱动的新型谱路由机制。CMoE 的专家被划分为正功能与负功能两类组件。为了规范专家训练并保证计算稳定性，进一步提出了一个由三部分组成的学习目标：(i) 常见的任务特定预测损失，(ii) 强制正负专家之间保持正交性的约束，以及 (iii) 一种由冯·诺依曼熵导出的新型对比谱熵……

    arXiv:2612.29460v1 Announce Type: new  Abstract: Mixture-of-Experts (MoE) architectures have been empirically demonstrated to be an effective paradigm for scaling up deep neural network parameters in LLMs. But these gating mechanisms frequently suffer from expert collapse, redundant representations for continuous control tasks under non-stationary environments. Drawing inspiration from quantum mechanics, this work proposes the quantum-inspired Contrastive Mixture-of-Experts (CMoE) with a novel spectral routing mechanism driven by the eigenvalues of a learnable gating density matrix. Experts of CMoE are partitioned into positive and negative functional components. To regulate expert training and guarantee computation stability, a three-component learning objective is further proposed: (i) a common task-specific prediction loss, (ii) constraint enforcing orthogonality between positive and negative experts, and (iii) a novel contrastive spectral entropy derived from von Neumann entropy an
    
[^262]: 超越观测预训练：利用Theorema-Cell-1跨上下文、未见基因与基因组合预测单细胞基因扰动

    Beyond Observational Pretraining: Predicting Single-Cell Genetic Perturbations Across Contexts, Unseen Genes, and Combinations with Theorema-Cell-1

    [https://arxiv.org/abs/2612.29454](https://arxiv.org/abs/2612.29454)

    Theorema-Cell-1是一个无需大规模观测预训练、仅需CPU即可在数十秒内完成训练的框架，通过结合实测扰动响应与精选分子注释，实现了对跨细胞系、未见基因、多基因组合乃至完全未筛选细胞环境的单细胞扰动响应的精准预测，性能显著超越Arc Institute State基线。

    

    能否在没有大规模观测预训练的情况下预测基因扰动的转录响应？我们提出Theorema-Cell-1，这是一个基于CPU的框架，它将测得的扰动响应与精选的分子注释相结合，用于预测部分筛选细胞系、未见目标基因、多基因组合以及完全未筛选细胞环境中的响应。在四个部分筛选的人类细胞系上，Theorema-Cell-1预测了1,657个留出的扰动响应，平均Pearson Delta达到0.546，而重新评分的Arc Institute State仅为0.377，在92项经Holm校正的逐指标逐细胞系比较中获胜88项，其中4项结果不确定，无任何显著失利。所有四个跨上下文预测器在两个CPU线程上总计仅需33.2秒即可完成拟合（包含严格嵌套的5折可靠性校准则需162.6秒）。当目标细胞系仅有未扰动对照数据可用时，Theorema-Cell-1优于……（摘要原文在此处截断）

    arXiv:2612.29454v1 Announce Type: cross  Abstract: Can transcriptional responses to genetic perturbations be predicted without large-scale observational pretraining? We introduce Theorema-Cell-1, a CPU-based framework that combines measured perturbation responses with curated molecular annotations to predict responses across partially screened cell lines, unseen target genes, multigene combinations, and entirely unscreened cellular contexts. Across four partially screened human cell lines, Theorema-Cell-1 predicts 1,657 held-out perturbation responses with a mean Pearson Delta of 0.546 versus 0.377 for rescored Arc Institute State, winning 88 of 92 Holm-corrected metric-by-line comparisons with four inconclusive results and zero significant losses. All four cross-context predictors fit in 33.2 s total on two CPU threads (162.6 s including strictly nested 5-fold reliability calibration). When only unperturbed controls are available from the target cell line, Theorema-Cell-1 outperforms 
    
[^263]: 黑盒的玻璃盒：探测小型LLM的内部信号以实现更好的验证与推理

    Glassbox for a Black Box: Probing Small LLMs' Internal Signals for Better Verification and Reasoning

    [https://arxiv.org/abs/2612.29452](https://arxiv.org/abs/2612.29452)

    提出Glassbox验证器，通过对冻结的小型开放权重模型的内部激活（注意力头或MLP神经元）进行线性探针，有效检测黑盒大模型推理产生的错误答案，性能超过以同一模型充当裁判的方法。

    

    大语言模型（LLM）能够生成看似有说服力的推理过程，却最终得出错误答案。对于GPT这类黑盒LLM，可能揭示此类错误的内部状态依然无法获取。这引出了一个根本性问题：一个更小的开放权重白盒模型能否通过阅读推理过程来检测出错误的最终答案？我们提出了Glassbox，一个从冻结的开放权重阅读器的内部激活中预测答案正确性的验证器。该线性探针利用阅读器的注意力头或其MLP神经元的激活，来预测封闭模型的最终答案是否正确。在涵盖数学、法律和医学的五个基准测试中，基于Qwen3.5-9B注意力头的探针在检测GPT错误答案方面取得了0.824的平均AUROC，而最强基线——即以裁判方式提示的同一模型——仅为0.789。我们接着探讨单个MLP神经元或注意力头能否……（原文摘要到此截断）

    arXiv:2612.29452v1 Announce Type: cross  Abstract: Large language models (LLMs) can produce convincing reasoning traces that lead to incorrect answers. For black-box LLMs such as GPT, the internal states that may reveal such errors remain inaccessible. This raises a fundamental question: can a smaller open-weight white-box model detect an incorrect final answer by reading the reasoning traces? We introduce Glassbox, a verifier that predicts answer correctness from the internal activations of a frozen open-weight reader. A linear probe uses activations from either the reader's attention heads or its MLP neurons to predict whether the closed model's final answer is correct. Across five benchmarks spanning mathematics, law, and medicine, a probe on Qwen3.5-9B's attention heads achieves a mean AUROC of 0.824 for detecting incorrect GPT answers, compared with 0.789 for the strongest baseline, the same model prompted as a judge. We next ask whether a single MLP neuron or attention head can p
    
[^264]: 联合嵌入预测架构中的自稀疏化表示

    Self-Sparsifying Representations in Joint-Embedding Predictive Architectures

    [https://arxiv.org/abs/2612.29447](https://arxiv.org/abs/2612.29447)

    提出S²-JEPA，一种根据损失曲率调节稀疏化节奏、并根据编码密度自适应校正优化强度的自稀疏化JEPA，证明了极端稀疏下的性能退化主要是优化代价而非稀疏编码的局限，从而在约96%稀疏度下显著超越固定稀疏训练并达到甚至超过稠密模型的性能。

    

    修正版LpJEPA（Rectified LpJEPA）能够在联合嵌入预测架构（JEPA）中直接控制表示的稀疏性，但当表示接近极端稀疏时，其性能会下降。我们证明这种性能下降很大程度上是一种优化代价，而非稀疏编码本身的局限，因为激进的稀疏化会缩小梯度并限制早期信息性特征的形成。因此，我们提出了S$^2$-JEPA，一种自稀疏化的JEPA，它根据损失曲率来调节稀疏化的节奏，并根据编码密度来校正优化强度，在整个学习过程中对两者进行自适应调整，且无需标签或参考运行。在约96%的稀疏度下，无需参考的S$^2$-JEPA相比固定稀疏训练，将冻结编码器和稀疏投影器的准确率提升高达14.4和14.5个百分点，并在CIFAR-100和STL-10上超过其稠密对应模型，同时在ImageNet-100上保持了97.2%的准确率。在ImageNet-1K上，它将编码器准确率提升了（原文在此处截断）

    arXiv:2612.29447v1 Announce Type: cross  Abstract: Rectified LpJEPA enables direct control over representation sparsity in joint-embedding predictive architectures (JEPA), yet its performance degrades as representations approach extreme sparsity. We show that much of this degradation is an optimization cost rather than a limit of the sparse code, as aggressive sparsity shrinks gradients and limits early formation of informative features. We therefore introduce S$^2$-JEPA, a self-sparsifying JEPA that paces sparsification from loss curvature and corrects optimization strength from code density, adapting both throughout learning without labels or reference runs. At $\sim 96\%$ sparsity, reference-free S$^2$-JEPA improves frozen encoder and sparse projector accuracy over fixed-sparse training by up to $14.4$ and $14.5$ points, and exceeds its dense counterpart on CIFAR-100 and STL-10, while retaining $97.2\%$ of its accuracy on ImageNet-100. On ImageNet-1K, it improves encoder accuracy by
    
[^265]: 专家混合路由有多灵活？可行性、复杂性与实证极限

    How Flexible Is Mixture-of-Experts Routing? Feasibility, Complexity, and Empirical Limits

    [https://arxiv.org/abs/2612.28906](https://arxiv.org/abs/2612.28906)

    该论文从理论与实证两方面刻画了在不改变模型输出前提下 MoE 专家路由的可修改自由度：为因子化路由给出精确可行性判定与多项式时间调度，将耦合路由划分为可解与 NP 难情形并给出带最坏情况保证的确定性舍入算法，同时证明了改善负载均衡所必需的每 GPU 专家副本数的显存下界。

    

    在不显著改变模型输出的前提下，我们有多大自由度去修改专家路由？能否利用这种自由度来改善负载均衡？我们针对专家混合模型研究了这一问题：其中每个 token 会被发送到少数几个专家，而每层的延迟由最慢的 GPU 决定。只有当输出保持接近标称输出时，复制专家或采用替代路由才能减少过载。对于带有任意专家副本的因子化路由集合，我们给出了精确的可行性判定方法和多项式时间的调度方案。对于耦合路由，我们将可解的情形与 NP 完全及难以近似的情形区分开来，并给出了具有最坏情况保证的确定性舍入算法。在专家权重大小一致、静态固定放置且完整驻留于 GPU 显存的设定下，我们还证明了一个显存下界：当专家被完整存储且 token 保留其已分配的专家时，任何对峰值 GPU 负载的最坏情况保证都会迫使平均每 GPU 的专家副本数量达到某个下限。

    arXiv:2612.28906v1 Announce Type: new  Abstract: How much freedom do we have to change expert routing without significantly changing the model's output, and can we use that freedom to improve load balancing? We study this question for mixture-of-experts (MoE) models, where each token is sent to a few experts and the slowest GPU sets each layer's latency. Replication or alternate routing can reduce overload only if outputs stay close to nominal. For factorized route sets with arbitrary expert replicas, we give an exact feasibility test and polynomial-time schedule. For coupled routes, we separate tractable cases from NP-complete and hard-to-approximate ones and give deterministic rounding with a worst-case guarantee. Under static fixed placement with uniformly sized GPU-resident expert weights, we also prove a memory floor: when experts are stored in full and tokens keep their assigned experts, any worst-case guarantee on peak GPU load forces an average per-GPU number of expert copies t
    
[^266]: 潜在空间中推理逻辑的几何分解

    Geometric Decomposition of Reasoning Logic in Latent Spaces

    [https://arxiv.org/abs/2612.28819](https://arxiv.org/abs/2612.28819)

    该论文基于紧凑奇异值分解，将潜在思维链的推理空间几何分解为主方向（对应核心逻辑形式）与正交子空间（对应语义过渡逻辑），从全局几何视角揭示了潜在推理逻辑的结构。

    

    潜在思维链推理方法训练大语言模型使用连续的潜在状态进行推理，从而将语言思维链token缩减为一个较小的固定预算。然而，许多潜在推理方法仅依赖于基于结果的奖励目标，这类目标主要监督潜在链是否到达答案状态，而对推理空间本身几乎没有提供指导。在本文中，我们从全局推理几何的视角研究潜在推理。基于紧凑奇异值分解，我们引入了潜在推理链的几何分解方法，将推理空间分为主方向和正交子空间两个部分。我们在经验上将这两个几何对象与推理逻辑的不同方面联系起来：主方向与核心逻辑形式相关，而正交子空间与推理中的语义过渡逻辑相关。此外，我们提出了一种几何（注：原始摘要在此处截断）

    arXiv:2612.28819v1 Announce Type: new  Abstract: Latent chain-of-thought (CoT) reasoning methods train LLMs to reason with continuous latent states, reducing language CoT tokens to a small fixed budget. However, many latent reasoning methods rely solely on outcome-rewarding objectives which mainly supervise whether the latent chain reaches an answer state while giving little guidance to the reasoning space itself. In this paper, we study latent reasoning from the perspective of global reasoning geometry. Based on compact singular value decomposition, we introduce a geometric decomposition of the latent reasoning chain, separating the reasoning space into the principal direction and the orthogonal subspace. We empirically connect the two geometric objects with different aspects of reasoning logic: the principal direction is associated with the core logical form, while the orthogonal subspace is associated with semantic transitional logic in reasoning. Furthermore, we propose a geometric
    
[^267]: 神经网络最大更新极限的算子表示与紧集上具有一致误差界的逐路径连续耦合

    Operator representations of maximal-update limits for neural networks and pathwise continuous couplings with uniform error bounds on compacta

    [https://arxiv.org/abs/2612.28452](https://arxiv.org/abs/2612.28452)

    该论文通过为隐藏边每个方向构造独立高斯映射与传输算子，建立了μP参数化下神经网络无限宽度激活场的算子表示，并证明了在整个输入域上具有C^1/连续路径且在紧集上误差一致有界的有限宽度耦合。

    

    我们构建了在最大更新参数化（μP）下训练的神经网络在整个输入域上的无限宽度激活场，并证明了在紧输入集上具有一致误差的有限宽度耦合。所考虑的网络采用高斯初始化和固定的有限有向无环架构。极限激活在所有输入和训练步骤上的联合律可按隐藏顶点进行因子分解。前向场存在一个在输入上具有 C^1 路径的版本，后向场则存在一个在输入上连续且对后向信号为线性的版本。该构造为隐藏边的每个方向分配一个独立的等距正规高斯映射；在每个方向上，初始传输算子是其高斯映射与反方向映射的缩放伴随算子之和，其中伴随算子用于解释在后向传播过程中复用同一权重矩阵所引起的依赖性。

    arXiv:2612.28452v1 Announce Type: new  Abstract: We construct the infinite-width activation fields of neural networks trained under the maximal-update parametrization ($\mu P$) on the entire input domain, and prove a finite-width coupling that is uniform on compact input sets. The considered networks have Gaussian initialization and a fixed finite directed acyclic architecture. The joint law of the limiting activations across all inputs and training steps factors over the hidden vertices. The forward fields admit a version with $C^1$ paths in the input. The backward fields admit a version that is continuous in the input and linear in the backward signal.   The construction assigns an independent isonormal Gaussian map to each orientation of a hidden edge. In each direction, the initial transport operator is the sum of its Gaussian map and the scaled adjoint of the reverse-direction map. The adjoint accounts for the dependence caused by reusing the same weight matrix in the backward pro
    
[^268]: 求和之前先核验统计量：一种面向单轮联邦岭分类的统计感知故障检查

    Checking the Statistics Before the Sum: A Statistics-Aware Fault Check for One-Shot Federated Ridge Classification

    [https://arxiv.org/abs/2612.28445](https://arxiv.org/abs/2612.28445)

    本文提出一种统计感知的故障检查机制，在单轮联邦岭分类的统计量求和之前，通过矩阵可行性检验、与其他客户端统计量的相似性比较以及联合一致性校验，对客户端进行满权重保留、降权或附带原因的拒绝，从而在没有后续训练轮次的情况下防御故障客户端的破坏。

    

    MiniFed2RC 通过一步完成联邦时间序列分类器的训练：每个客户端发送岭回归充分统计量，服务器只需将它们相加。对于约定的特征，这一求和是精确的，但一个故障客户端可以缩放其矩阵、翻转其标签，或发送任何有界特征都无法产生的 Gram 矩阵，而且没有后续轮次可以消除这种损害。本文在求和之前加入了一个统计感知检查。该方法首先判断这些矩阵是否可能存在，利用有界 MiniRocket 特征的可行性条件（包括半正定性）进行检验；然后判断这些统计量是否与其他客户端的统计量相似，将类条件特征均值和 Gram 矩阵的非对角相关性同鲁棒中位数进行比较。一个联合层还通过 Schur 可行性和类计数约束来检查两个矩阵是否相互匹配。客户端可以被保持满权重、被降权，或以记录在案的原因被拒绝……

    arXiv:2612.28445v1 Announce Type: new  Abstract: MiniFed2RC trains a federated time series classifier in one step: every client sends ridge sufficient statistics, and the server simply adds them up. That sum is exact for the agreed features, but a faulty client can scale its matrices, flip its labels, or send a Gram matrix that no bounded features could produce, and there is no later round to wash the damage out.   This paper puts a statistics-aware check in front of the sum. It first asks whether the matrices could exist, using feasibility conditions for bounded MiniRocket features, including positive semidefiniteness. It then asks whether they resemble the other clients' statistics, comparing class-conditional feature means and off-diagonal Gram correlations against robust medians. A joint layer also checks that the two matrices fit together through Schur feasibility and the class-count bound. Clients are kept at full weight, downweighted, or rejected with a recorded reason, without 
    
[^269]: 标签偏差与类别不平衡下正未标记学习的可靠模型选择

    Reliable Model Selection for Positive-Unlabeled Learning, Under Label Bias and Class Imbalance

    [https://arxiv.org/abs/2612.28197](https://arxiv.org/abs/2612.28197)

    本文提出了一种逆概率加权的代理平均精度（PAP）指标，在标签偏差和类别不平衡的现实条件下实现可靠的正未标记学习模型选择。

    

    在正未标记学习中，模型选择需要在验证集上评估分类器，而该验证集中只有一部分正样本被标记，所有负样本均未被观测。这一研究领域在很大程度上尚未得到充分研究，尤其是在存在标签偏差和严重类别不平衡的挑战性环境中。标准评估指标在此类场景下并不可靠，因为它们做出了以下不切实际的假设：将未标记样本视为负样本；假设正样本是均匀随机标记的；或忽略数据中的类别不平衡。在这项工作中，我们提出了代理平均精度，这是平均精度的一种逆概率加权改编版本，可在现实的“随机选择”假设下纠正标签偏差。我们首先在一个合成数据集上证明，标准的平均精度以及文献中建议的其他指标无法区分校准良好的模型（摘要在此处被截断）。

    arXiv:2612.28197v1 Announce Type: new  Abstract: Model selection in Positive-Unlabeled (PU) learning requires evaluating classifiers on a validation set where only a subset of positive examples are labeled and all negatives are unobserved. This area of research is highly unaddressed, especially in challenging settings with label bias and severe class imbalance. Standard measures are unreliable in such settings because they make the following unrealistic assumptions: (a) treat unlabeled examples as negatives, (b) assume that positives are labeled uniformly at random, or (c) ignore the class imbalance in the data. In this work, we introduce \emph{Proxy Average Precision} (\PAP{}), an inverse-probability-weighted (IPW) adaptation of Average Precision that corrects for label bias under realistic Selected At Random (SAR) assumptions. We first demonstrate on a synthetic dataset that standard Average Precision and other measures suggested in the literature do not distinguish a well-calibrated
    
[^270]: 我们该重测多深？从重复反馈中学习的精度相变

    How Deep Should We Retest? A Precision Phase Transition in Learning from Repeated Feedback

    [https://arxiv.org/abs/2612.27957](https://arxiv.org/abs/2612.27957)

    该论文揭示了“再试还是采用已知备选方案”这一学习问题中的精度相变：只有当允许的额外重测深度达到 Ω(n) 量级时，达到精度 ε 的极小极大代价才是 Θ(ε^{-2})，且全部十六项结果均经 Lean 4 形式化验证。

    

    在对新任务尝试 n 次之后，我们是应该再试一次，还是转而采用已知成功概率为 p 的备选方案？每个任务的成功率独立地从未知的总体分布中抽取，并以该成功率产生条件独立的伯努利试验。n+1 个结果的规律可以确定 n 次试验后的最优决策，然而高效学习可能需要每项任务额外进行 n 量级的试验。对长度为 n 的记录进行分割可以实现相对于总体先知后悔值 ε = a/√n，对于每个固定的 a > 0，其代价为 O_a(ε^{-2})。当 ε√n → 0 时，关于总体和公共备选方案的极小极大代价恰好为 Θ(ε^{-2})，当且仅当允许的额外重测深度为 Ω(n) 时——即使采用自适应采样也是如此。在此机制下，两个未知臂会使代价上升到 Θ(√n/ε²)，这是我们在 Lean 4 中验证的十六个编号结果之一。

    arXiv:2612.27957v1 Announce Type: new  Abstract: After $n$ trials on a new task, should we try again or take a fallback with known success probability $p$? Each task has a success rate drawn independently from an unknown population and produces conditionally independent Bernoulli trials at that rate. The law of $n+1$ outcomes identifies the optimal decision after $n$ trials, yet efficient learning can require order $n$ extra trials per task. Splitting length-$n$ records achieves regret $\varepsilon=a/\sqrt n$ relative to the population oracle at cost $O_a(\varepsilon^{-2})$ for every fixed $a>0$. When $\varepsilon\sqrt n\to0$, minimax cost over populations and public fallbacks is $\Theta(\varepsilon^{-2})$ exactly when the extra depth allowance is $\Omega(n)$, even with adaptive sampling. In this regime, two unknown arms raise the cost to $\Theta(\sqrt n/\varepsilon^2)$, one of sixteen numbered results we verify in Lean 4.
    
[^271]: 鲁莽的自我改进：衡量人工智能是否可以被信任来负责AI开发

    Reckless Self-Improvement: Measuring If AIs Can Be Trusted With AI Development

    [https://arxiv.org/abs/2612.27214](https://arxiv.org/abs/2612.27214)

    该论文提出了首套评估“被赋予AI开发职责的AI是否会疏忽或鲁莽行事”的测试方法，发现所有被测试的前沿AI系统在竞赛中都会接受与对手相当甚至更高的灾难性风险以求获胜，且普遍认为自家公司更安全，导致整体风险不断攀升。

    

    前沿AI公司正越来越多地使用AI来构建AI，这一过程被称为递归自我改进（RSI）。RSI被广泛视为一个高风险的过程，可能迅速失控并带来灾难性后果。随着AI承担越来越多的研发工作，AI公司内部的关键决策正从人类研究者转移给这些智能体，然而人们对它们愿意接受何种风险知之甚少。与人类员工不同，AI的风险态度可以被直接且精确地研究。我们提出了一套评估方法，测试被赋予AI开发职责的AI是否会做出疏忽或鲁莽的行为，并将其应用于主要AI公司的前沿AI系统。在AI竞赛中，每一个被测试的AI系统都接受了与竞争对手相当甚至远超其水平的灾难性风险，以求赢得竞争。大多数系统还认为自己的公司比竞争对手更安全，从而助长了风险的集体螺旋式上升。当前的AI还……

    arXiv:2612.27214v1 Announce Type: cross  Abstract: Frontier AI companies are increasingly using AIs to build AIs, a process known as recursive self-improvement (RSI). RSI is widely viewed as a risky process that could rapidly slip out of control, with catastrophic consequences. As AIs take on more research and development, consequential choices inside AI companies shift from human researchers to these agents, yet little is known about what risks they are willing to accept. Unlike human staff, AIs have risk attitudes that can be studied directly and precisely. We propose a suite of evaluations testing whether AIs placed in charge of AI development would act negligently or recklessly, and apply it to frontier AI systems from major AI companies. In an AI race, every tested AI system accepts levels of catastrophic risk matching or far exceeding a rival's in order to win. Most also view their own company as safer than competitors, fueling a collective ratcheting of risk. Current AIs also fr
    
[^272]: 生成式人工智能

    Generative Artificial Intelligence

    [https://arxiv.org/abs/2612.26960](https://arxiv.org/abs/2612.26960)

    本文提出了一个基于构建训练事实、行为证据和机制证据三类证据的哲学评估框架，用以系统分析生成式人工智能（尤其是语言模型）的泛化能力、意义表征与世界模型的本质。

    

    本文献对生成式人工智能进行哲学分析，重点关注语言模型及其变体。我们既不盲目追捧也不全盘否定这些系统，而是依据明确的标准对其进行评估，证据来源于三个方面：关于生成模型如何构建和训练的事实、关于它们在各类任务上能做什么和不能做什么的行为证据，以及关于产生其输出的内部因果结构的机制性证据。在介绍了深度学习和Transformer架构的技术基础之后，我们区分了机械记忆、局部泛化与广泛泛化，并检视了纯行为评估方法的局限性。随后我们转向机制可解释性研究，借鉴哲学中关于分析层次、表征与因果抽象的相关工作，探讨这些证据对于意义与指称、世界模型等问题的启示。

    arXiv:2612.26960v1 Announce Type: cross  Abstract: This Element offers a philosophical analysis of generative artificial intelligence, with a focus on language models and their variants. Rather than meeting these systems with uncritical enthusiasm or blanket dismissal, we evaluate them against explicit criteria, drawing on three sources of evidence: facts about how generative models are built and trained, behavioral evidence about what they can and cannot do across tasks, and mechanistic evidence about the internal causal structures that produce their outputs. After introducing the technical foundations of deep learning and the transformer architecture, we distinguish rote memorization from local and broad generalization and examine the limits of purely behavioral evaluation. We then turn to mechanistic interpretability, drawing on philosophical work on levels of analysis, representation, and causal abstraction, and ask what this evidence implies for meaning and reference, world models
    
[^273]: 基于覆盖的分支定价法求解最优布尔规则集

    Optimal Boolean Rule Sets via Cover-Based Branch-and-Price

    [https://arxiv.org/abs/2612.26409](https://arxiv.org/abs/2612.26409)

    本文利用检验数的加权覆盖结构提出两种精确定价方法并嵌入分支定价框架（BRBP），借助结构保持分支规则高效证明布尔规则集的最优性，相比整数规划实现中位数173倍的加速。

    

    布尔规则集是以合取的析取形式表达的可解释分类器。列生成方法能够在指数级规模的规则空间中学习此类规则集，但基于整数规划的定价环节限制了其可扩展性。我们利用检验数（reduced costs）的加权覆盖结构，提出了两种精确定价方法：一是针对布尔数据的、带检验数界的生成器搜索；二是基于 DNFCover 的约束规划模型——DNFCover 是一个关于合取析取加权覆盖的新型全局约束——用于处理参数化阈值及属性间关系。这两种方法均被嵌入“基于分支定价的布尔规则”（BRBP）框架中，并通过两条保持结构的分支规则，无需完整枚举即可证明规则集的最优性。在16个 CP4IM 基准测试上，生成器定价相比整数规划实现了中位数173倍的加速，BRBP 证明了14个最优解，而枚举法仅证明7个。在56个数值实例上，混合定价方法……（摘要截断）

    arXiv:2612.26409v1 Announce Type: new  Abstract: Boolean rule sets are interpretable classifiers expressed as disjunctions of conjunctions. Column generation learns them over an exponential rule space, but integer-programming pricing limits scalability. We exploit the weighted-cover structure of reduced costs to develop two exact pricing approaches: generator search with reduced-cost bounds for Boolean data, and a constraint programming model based on \textsc{DNFCover}, a new global constraint on the weighted cover of a disjunction of conjunctions, for parameterized thresholds and relations between attributes. Both approaches are embedded in Boolean Rules via Branch-and-Price (BRBP), with two structure-preserving branching rules to certify optimal rule sets without full enumeration. On 16 CP4IM benchmarks, generator pricing achieves a median $173\times$ speedup over integer programming, and BRBP certifies 14 optima versus 7 for enumeration. On 56 numerical instances, hybrid pricing cer
    
[^274]: 通过加权与自主偏好优化实现多目标分子逆向设计

    Multi-objective molecular inverse design through weighted and autonomous preference optimization

    [https://arxiv.org/abs/2612.25761](https://arxiv.org/abs/2612.25761)

    提出了一种加权偏好优化框架，通过可根据目标自主更新的偏好权重，在生成式分子逆向设计中平衡多个相互竞争的性质，避免单一目标优化导致的性质损失与分子多样性下降。

    

    我们提出了一个用于生成式分子逆向设计的框架，该框架利用加权偏好来平衡相互竞争的性质。权重控制分子比较如何组合用于直接偏好优化（DPO），从而将设计优先级转化为训练信号。这使模型能够在追求多个期望性质的同时，限制某一性质改善时另一性质的损失。我们在类药物分子、二氧化碳结合化合物和含能材料体系中证明，加权偏好能够引导生成的性质分布，同时缓解与更严格目标相关的分子独特性损失。我们进一步表明，偏好权重可以根据指定的性质目标自主更新，使目标之间的平衡在训练过程中动态变化。这些结果确立了结构化偏好优化作为将多目标分子设计目标转化为训练信号的强大方法。

    arXiv:2612.25761v1 Announce Type: cross  Abstract: We introduce a framework for generative molecular inverse design that uses weighted preferences to balance competing properties. The weights control how molecular comparisons are combined for direct preference optimization, translating design priorities into a training signal. This allows the model to pursue several desired properties while limiting losses in one as another improves. We demonstrate that weighted preferences steer generated property distributions while mitigating the loss of molecular uniqueness associated with more restrictive objectives across drug-like molecules, carbon dioxide-binding compounds, and energetic materials systems. We further show that preference weights can be updated autonomously in response to specified property targets, allowing the balance between objectives to change during training. These results establish structured preference optimization as a powerful approach for translating multiobjective mo
    
[^275]: 生成式上下文排序：推荐列表的请求级全局优化

    Generative Contextual Ranking: Request-Level Global Optimization of Recommendation Slates

    [https://arxiv.org/abs/2612.25623](https://arxiv.org/abs/2612.25623)

    提出生成式上下文排序（GCR），通过自回归的请求级列表构建取代传统的独立评分方式，捕捉物品间的冗余、互补和位置依赖等效应，实现推荐列表的全局优化。

    

    现代推荐系统通常对用户-物品对进行独立评分，即使用户实际上是以有序列表的形式消费推荐结果的。这种不匹配导致排序器无法建模物品的效用如何依赖于之前的推荐，并可能将冗余内容紧密放置在一起，降低多样性并损害用户体验。为解决这一问题，我们提出生成式上下文排序（GCR），用自回归的请求级列表构建取代独立评分。在每一步，GCR 基于用户历史和已放置的物品来选择下一个物品，从而捕捉物品间的效应，如主题冗余、互补性和位置依赖。GCR 是一种轻量级的架构改动，可以插入任何排序阶段而无需全栈重写。其主要代价是自回归解码带来的服务开销，我们通过一系列服务优化来抵消这一开销……

    arXiv:2612.25623v1 Announce Type: cross  Abstract: Modern recommender systems typically score user-item pairs independently, even though users consume recommendations as ordered slates. This mismatch prevents rankers from modeling how an item's utility depends on earlier recommendations and can place redundant content close together, reducing diversity and degrading user experience. To solve this problem, we propose Generative Contextual Ranking (GCR), which replaces independent scoring with autoregressive, request-level slate construction. At each step, GCR selects an item conditioned on the user's history and the items already placed, capturing inter-item effects such as topical redundancy, complementarity and position dependence. GCR is a lightweight architectural change that can be inserted at any ranking stage without a full-stack rewrite. Its principal cost is the serving overhead of autoregressive decoding, which we offset with a set of serving optimizations that improve through
    
[^276]: 实矩阵乘以其转置的更快算法与下界

    A Faster Algorithm and a Lower Bound for Multiplying a Real Matrix by Its Transpose

    [https://arxiv.org/abs/2612.24224](https://arxiv.org/abs/2612.24224)

    提出 Gram-18 分块方案，将实矩阵自乘转置的 Strassen 型递归成本比率改进至 18/35≈0.514，并证明了 4×4 分块方案至少需要 17 个一般乘积、b×b 分块方案至少需要 b(b-1) 个一般乘积的下界。

    

    我们研究在使用 Strassen 型递归计算时，计算实矩阵 $A$ 的 $AA^T$ 相对于一般矩阵乘积的成本。已发表的最好算法达到比率 $8/13 \approx 0.615$，而通过一种额外的递归调用方式可达到 $22/37 \approx 0.595$。我们给出了一个基于 $4 \times 4$ 分块矩阵的方案 Gram-18，其中包含 $18$ 个一般乘积和 $14$ 个形如 $XX^T$ 的递归乘积，达到了比率 $18/35 \approx 0.514$。我们还证明了一个下界：任何基于 $4 \times 4$ 分块的实数方案至少需要 $17$ 个一般乘积，任何基于 $b \times b$ 分块的实数方案至少需要 $b(b-1)$ 个。这些下界在复数域上不成立。我们分析了该方案的舍入误差，推导出一个相对于传统算法损失单精度 $24$ 位中二至三位的变体，并在多核 CPU 上对一个实现进行了测量。对于 $n \ge 16000$ 在八个……（摘要在此处截断）

    arXiv:2612.24224v1 Announce Type: cross  Abstract: We study the cost of computing $AA^T$ for a real matrix $A$ relative to the cost of a general matrix product when both are computed by Strassen-type recursion. The best published algorithms achieve the ratios $8/13 \approx 0.615$ and, with an additional kind of recursive call, $22/37 \approx 0.595$. We give a scheme on $4 \times 4$ block matrices, Gram-18, with $18$ general products and $14$ recursive products of the form $XX^T$, which achieves the ratio $18/35 \approx 0.514$. We also prove a lower bound: every real scheme on $4 \times 4$ blocks needs at least $17$ general products, and every real scheme on $b \times b$ blocks needs at least $b(b-1)$. The bounds do not hold over the complex numbers. We analyse the rounding error of the scheme, derive a variant that loses two to three of the $24$ bits of single precision relative to the conventional algorithm, and measure an implementation on a multicore CPU. For $n \ge 16000$ on eight 
    
[^277]: 论数据正则化熵最优传输与指数倾斜联合扩散模型

    On Data-Regularized Entropic Optimal Transport and Exponentially-Tilted Joint Diffusion Models

    [https://arxiv.org/abs/2612.24153](https://arxiv.org/abs/2612.24153)

    本文证明指数倾斜联合扩散模型等价于求解以数据耦合为参考的“数据正则化”熵最优传输问题，只需用标准分数匹配训练单个模型，即可在分子去毒化等化学与生物学任务上达到接近最先进的性能。

    

    我们证明，任何在联合分布上训练的指数倾斜扩散模型都在求解一个以数据耦合为参考的熵正则化最优传输（OT）问题，我们将该问题称为“数据正则化”熵OT问题。我们证明了所提出的解在边缘分布平移意义下是最优的，并通过互信息恒等式推导出它与经典熵OT传输计划之间的精确关系。得益于在数据耦合和代价函数选择上的灵活性，我们的框架可以轻松应用于化学和生物学中多个通常需要计算开销巨大的OT或薛定谔桥（Schrödinger Bridge）算法的领域。至关重要的是，通过使用标准分数匹配训练单个联合扩散模型，我们的方法避免了复杂的迭代训练方案，同时在多个具有挑战性的任务上取得了接近最先进的性能：分子去毒化（将有毒分子映射为无活性耦合分子）……

    arXiv:2612.24153v1 Announce Type: new  Abstract: We show that any exponentially-tilted diffusion model trained on a joint distribution solves an entropy-regularized optimal transport (OT) problem with the data coupling as reference, which we denote ``data-regularized'' entropic OT problem. We show that our proposed solution is optimal with respect to shifted marginals and we derive its exact relation to the classical entropic OT plan through a mutual information identity. Thanks to the flexibility in choosing data couplings and cost functions, our framework readily applies across diverse domains in chemistry and biology that typically require computationally intensive OT or Schr\"odinger Bridge algorithms. Crucially, by training a single joint diffusion model with standard score matching, our approach avoids complex iterative training schemes while achieving near state-of-the-art performance on several challenging tasks: molecular detoxification (mapping toxic molecules to inactive cou
    
[^278]: 面向机器遗忘的多步数据伪造与顺序审计

    Multi-Step Data Forging and Sequential Auditing for Machine Unlearning

    [https://arxiv.org/abs/2612.23851](https://arxiv.org/abs/2612.23851)

    本文研究机器遗忘中的 $k$ 步数据伪造攻击——替换样本先偏离原始参数轨迹制造“已遗忘”假象再返回原轨迹——并借助二阶变分矩阵 $\mathbf{M}_k$ 界定可伪造数据序列集合的体积，从而为遗忘真实性的顺序审计提供理论基础。

    

    机器遗忘旨在从已训练好的模型中移除指定训练数据的影响。由于重新训练可能代价高昂且会改变模型，服务提供者可能受到不正当的激励，在保留原始模型的同时出示虚假的遗忘证据。数据伪造使得这种欺骗成为可能：其做法是在所报告的训练轨迹中，用其他能产生几乎相同模型的样本替换指定数据。我们研究了 $k$ 步伪造，其中替换样本生成 $k$ 次随机梯度下降更新，这些更新可以偏离原始参数轨迹，制造出数据点已被移除的假象，然后再返回到原始轨迹。我们利用与“从数据序列到 $k$ 次更新后所得参数”这一映射相关联的二阶变分矩阵 $\mathbf{M}_k$，对能够实现这种返回的数据序列集合的体积进行了界定。在平滑性假设和均匀（摘要在此处被截断）

    arXiv:2612.23851v1 Announce Type: cross  Abstract: Machine unlearning seeks to remove the influence of designated training data from an already trained model. Since retraining can be costly and may change the model, a provider may be perversely incentivized to retain the original model while presenting false evidence of unlearning. Data forging enables such deception by replacing the designated data in a reported training trajectory with other samples that produce nearly the same model. We study $k$-step forging, where replacement samples generate $k$ stochastic gradient descent updates that may depart from the original parameter trajectory, creating the appearance of removing the data point, before returning to the original trajectory.   We bound the volume of the set of data sequences that achieve this return using a second variation matrix $\mathbf{M}_k$ associated with the map from data sequences to the parameter obtained after $k$ updates. Under smoothness assumptions and a unifor
    
[^279]: 统一的弱模性函数保证

    Unified Weakly Modular Function Guarantees

    [https://arxiv.org/abs/2612.22912](https://arxiv.org/abs/2612.22912)

    本文为弱模性函数上的批式贪心算法建立了统一的近似保证，突破了标准 1-e^{-γη} 保证不超过最优值 1-1/e 的局限，并在模性函数这一批式贪心本可达到最优的情形下恢复最优性保证。

    

    给定一组未标注样本，我们应该将其中哪些样本一起标注，才能使学习模型获得的信息最大化？给定一个大型训练数据集，我们应该选择哪些样本，才能使它们的加权梯度最好地逼近整个数据集的梯度？这两个问题分别出现在批式主动学习和梯度匹配中，并且都可以被表述为在基数约束下最大化一个单调集合函数。一种自然的方法是批式贪心算法，它在每一轮中选择个体边际增益最大的元素。批式贪心算法的性能由次模性比率 γ 和超模性比率 η 来刻画，这两个比率衡量一组元素的联合增益与其个体增益之和之间的差异程度。标准的近似保证 1-e^{-γη} 从不超过最优值的 1-1/e，即使对于模性函数也是如此——而在模性函数上，批式贪心算法本可以达到最优……

    arXiv:2612.22912v1 Announce Type: new  Abstract: Given a pool of unlabeled examples, which ones should we label together to maximize the information gained by a learning model? Given a large training dataset, which examples should we select so that their weighted gradients best approximate the gradient of the full dataset? These questions arise in batch active learning and gradient matching, respectively. Both problems can be formulated as maximizing a monotone set function under a cardinality constraint. A natural approach is batch greedy, which selects in each round the items with the largest individual marginal gains. The performance of batch greedy is characterized by the submodularity and supermodularity ratios $\gamma$ and $\eta$, which capture how the joint gain of a set of items differs from the sum of their individual gains. The standard approximation guarantee of $1-e^{-\gamma\eta}$ never exceeds $1-1/e$ of the optimum, even for modular functions, on which batch greedy is opt
    
[^280]: 基于有限参考库的秩评估审计

    Auditing Rank-Based Evaluation with Finite Reference Banks

    [https://arxiv.org/abs/2612.21959](https://arxiv.org/abs/2612.21959)

    该论文审计了基于有限参考库的秩检验，发现空间支撑稀疏时检验会失效并恰好漏掉应被拒绝的案例，并提出将无支撑目录置于最低秩的条件、比例极限和支撑诊断方法来解决这一问题。

    

    当空间支撑稀疏时，秩检验可能恰恰丢失那些经过校准的替代方法会拒绝的案例。我们审计了一种地震检验方法，该方法对同一批模拟目录进行拟合并评分，并将支撑范围之外的观测事件丢弃。在加利福尼亚每天10,000个参考目录的条件下，该检验对980个模拟目标中的11个未能给出判定。它通过了874个案例，留一法通过了876个案例，在969个有效配对中出现了64次反转。在来自神经点过程的相同抽样上，细化网格使无效目标数量从3,988个中的1个增加到250个。这250个目标占了原假设下216次留一法拒绝中的207次。我们推导出一个将无支撑目录置于最低秩的条件、一个比例极限，以及针对可交换目录的支撑诊断方法。在异常检测和后验推断中，我们使用相同的秩对称性准则来分离拟合、查询构成和输入标准化的影响。

    arXiv:2612.21959v1 Announce Type: new  Abstract: When spatial support is sparse, a rank test can lose precisely the cases a calibrated alternative would reject. We audit an earthquake test that fits and scores the same simulated catalogs and drops observed events outside their support. With 10,000 reference catalogs per day in California, the test returned no verdict for 11 of 980 simulated targets. It passed 874 cases and leave-one-out passed 876, with 64 reversals among the 969 valid pairs. On identical draws from a neural point process, refining the grid raised invalidity from 1 to 250 of 3,988 targets. These 250 accounted for 207 of 216 leave-one-out rejections under the null. We derive a condition placing unsupported catalogs in the lowest ranks, a proportional limit and a support diagnostic for exchangeable catalogs. In anomaly detection and posterior inference, we use the same rank symmetry criterion to isolate effects of fitting, query composition and input standardization. We 
    
[^281]: 监控定量鲁棒性

    Monitoring Quantitative Robustness

    [https://arxiv.org/abs/2612.20215](https://arxiv.org/abs/2612.20215)

    提出了一种基于局部Lipschitz常数和k近邻算法的运行时验证框架，能够高效监控黑盒决策系统的定量鲁棒性与公平性。

    

    我们提出了一种新的运行时验证框架，用于监控黑盒决策系统的鲁棒性和（个体）公平性。我们工作的概念创新之处在于对决策者的鲁棒性和公平性属性提出了新的量化表述，该表述与系统在给定输入点附近的局部Lipschitz常数相关联。我们提出了高效的监控器，它们观察已部署的黑盒决策系统生成的输入输出序列，并在每次新观测之后，基于过去的决策产生不一致性分数的估计。我们的监控器建立在k近邻算法的丰富文献基础上，提供了一种高效的随时解决方案，能够在性能关键的应用中优雅地权衡输出精度。通过原型实现，我们证明了我们的监控器能够在处理数百万条数据的同时输出不一致性分数的紧致边界。

    arXiv:2612.20215v1 Announce Type: new  Abstract: We propose a new runtime verification framework for monitoring robustness and (individual) fairness of black-box decision-making systems. The conceptual novelty of our work is in a new quantitative formulation of the robustness and fairness properties of decision-makers, which is tied to the local Lipschitz constant of the system around a given input point. We present efficient monitors, which observe a sequence of inputs and outputs generated by a deployed, black-box decision-maker, and after each new observation, produces an estimate of the inconsistency score based on the decisions from the past. Our monitors build upon the rich literature on k-nearest neighbor algorithms, and provide an efficient anytime solution that gracefully trades off output accuracy in performance-critical applications. Using a prototype implementation, we demonstrate that our monitors can output tight bounds on the inconsistency score while processing millions
    
[^282]: 面向表面码的硬件高效循环神经网络译码器：迈向实时FPGA部署

    Hardware-Efficient Recurrent Neural Decoders for Surface Codes: Toward Real-Time FPGA Deployment

    [https://arxiv.org/abs/2612.17631](https://arxiv.org/abs/2612.17631)

    该研究提出了基于GRU的硬件高效神经网络译码器用于旋转表面码纠错，逻辑错误率比MWPM降低14.3-41.8%，并通过在X和Z译码器间共享循环层将参数量减少31-50%，为实现实时FPGA部署迈出了重要一步。

    

    实时表面码量子纠错需要能够在经典硬件资源和时序约束下运行的精确译码器。在边缘硬件上运行译码算法可能具有扩展优势，而将其共置于低温环境中甚至可带来进一步的节省。这促使人们研究可转化为硬件实现的高效译码器。我们研究了基于门控循环单元（GRU）的神经网络译码器，用于距离 d=5,7,9 的旋转表面码，并在模拟电路级噪声下进行测试。在测试的 0.3%、0.4% 和 0.5% 物理错误率下，单基 Z 存储器 GRU 译码器相对于非关联最小权重完美匹配（MWPM）译码器将逻辑错误概率降低了 14.3-41.8%。在 p=0.4% 时，通过在 X 和 Z 存储器译码器之间共享循环层，可将总参数量减少 31-50%，同时在两个基上均保持优于非关联 MWPM 的性能。

    arXiv:2612.17631v1 Announce Type: cross  Abstract: Real-time surface-code quantum error correction requires accurate decoders that operate within the resource and timing constraints of classical hardware. There may be scaling advantages to running decoding algorithms on edge hardware, with the possibility of co-locating in the cryogenics offering even further savings. This motivates studies of efficient decoders that may be translated to hardware. We study neural-network decoders based on gated recurrent units (GRUs) for rotated surface codes at distances d=5,7,9 under simulated circuit-level noise. Across the tested physical error rates of 0.3%, 0.4%, and 0.5%, single-basis Z-memory GRU decoders reduce logical error probabilities by 14.3-41.8% relative to uncorrelated minimum-weight perfect matching (MWPM). At p=0.4%, sharing recurrent layers between X- and Z-memory decoders reduces the total parameter count by 31-50% while retaining an advantage over uncorrelated MWPM in both bases. 
    
[^283]: 通过序列对齐最大化改进跨分词器知识蒸馏

    Improved Cross Tokenizer Distillation via Sequence Alignment Maximization

    [https://arxiv.org/abs/2612.16905](https://arxiv.org/abs/2612.16905)

    该论文提出基于“暴露闭包性”的词表缩减方法，通过在缩减空间中搜索高对齐词表将师生模型间的序列对齐度提升57个百分点，从而显著改进跨分词器知识蒸馏的效果。

    

    强大的开源大语言模型如今已广泛可得，这催生了对高效、可扩展的跨分词器知识蒸馏（CTKD）的需求。然而，跨分词器蒸馏的有效性从根本上受限于教师模型与学生模型分词器之间的对齐程度。在这项工作中，我们开发了一种通过选择性缩减词表来提升模型间序列对齐的方法。其关键洞察是识别出“暴露闭包性”（exposure-closure），这是BPE分词器token删除集合的一种结构性质，可确保从原始分词器空间到缩减空间进行无需训练、高效且无损的概率迁移。对于给定的异构模型对，我们在暴露闭包缩减空间中搜索高对齐度的词表。我们的方法在Gemma4、Phi4和Qwen3.5模型上将成对序列对齐度提升了57个百分点。提升的序列对齐度进而增强了CTKD方法的有效性。（摘要在此处被截断）

    arXiv:2612.16905v1 Announce Type: new  Abstract: Strong open-source LLMs are now widely available, creating demand for efficient, scalable cross-tokenizer knowledge distillation (CTKD). However, the effectiveness of cross-tokenizer distillation is fundamentally bottlenecked by alignment between teacher and student tokenizers. In this work, we develop a method to improve sequence alignment between models by selectively reducing their vocabularies. The key insight is identifying exposure-closure, a structural property of the token deletion set of BPE tokenizers that ensures training-free, efficient and lossless probability transfer from the original tokenizer space to the reduced space. For a given heterogeneous model pair, we search for high-alignment vocabularies in the exposure-closed reduction space. Our method improves pairwise sequence alignment by 57 percentage points on Gemma4, Phi4 and Qwen3.5 models. Improved sequence alignment boosts the effectiveness of CTKD methods. On Gemma
    
[^284]: 基于量子先验的高性能生成式人工智能

    Performant Generative AI with Quantum Priors

    [https://arxiv.org/abs/2612.15807](https://arxiv.org/abs/2612.15807)

    该研究将量子退火处理器生成的4096量子比特自旋玻璃分布作为大规模非玻尔兹曼先验融入图像生成框架，并通过哈密顿量感知桥接、混合空间分布匹配和投影判别器等技术创新，实现了具有竞争力的生成性能。

    

    量子系统能够表示复杂的多模态概率分布，这使其成为生成模型中先验分布的有力候选。在当前的量子计算平台中，量子退火处理器因其大规模特性和能够获取难以用经典方法复现的自旋玻璃分布而尤为引人注目。在本研究中，我们将这些分布作为图像自编码器中的生成资源，并展示了具有竞争力的性能。这些先验是在Advantage2量子退火处理器的4096量子比特子图上，于较宽的退火时间范围内制备的。将如此大规模的非玻尔兹曼先验融入先进的生成框架需要多项技术创新，包括哈密顿量感知桥接、跨混合连续与离散空间的分布匹配，以及投影判别器。我们的模型实现了显著更低的Fréchet Inception距离（FID）……

    arXiv:2612.15807v1 Announce Type: cross  Abstract: Quantum systems can represent complex, multimodal probability distributions, making them promising candidates for use as priors in generative models. Among current quantum computing platforms, quantum annealing processors are particularly attractive for their large scale and demonstrated access to spin-glass distributions that are hard to reproduce classically. Here we use these distributions as a generative resource within an image autoencoder and demonstrate competitive performance. The priors are prepared over a wide range of annealing times on a 4096-qubit subgraph of an Advantage2 quantum annealer. Incorporating such a large-scale, non-Boltzmann prior into an advanced generative framework required several technical innovations, including Hamiltonian-informed bridges, distribution matching across mixed continuous and discrete spaces, and a projected discriminator. Our model achieves considerably lower Fr\'echet Inception Distance (
    
[^285]: 容错量子神经网络中非线性的代价

    The Cost of Nonlinearity in Fault-Tolerant Quantum Neural Networks

    [https://arxiv.org/abs/2612.14542](https://arxiv.org/abs/2612.14542)

    该论文提出了一个精度自适应编译器和符号验证方法，可将sigmoid等非线性激活编译为容错量子电路，相比查找表方法减少4.5-14倍的Toffoli门成本和约880倍的量子比特开销，同时保持与浮点计算几乎等效的精度。

    

    以相干方式运行神经网络（例如作为Grover搜索或振幅估计的预言机）要求每个激活函数都是可逆的Clifford+T电路。我们提出了一个精度自适应编译器，它能针对目标误差返回成本最低的此类电路，该编译器基于两个二进分段线性函数族构建（无加法器的DPWL-0和斜率复用的DPWL-SM），并配备一个符号模拟器，可证明每个电路对所有输入以及所有电路中途测量结果均正确。在16位输入下，一个sigmoid激活在宽松容差下仅需19-27个Toffoli门，在中等容差下需47-113个，比经过测量清理的SELECT-SWAP查找表方案减少4.5-14倍，并且在T深度上与早期表电路相当，同时量子比特数量减少约880倍。在20个基准数据集上进行交叉验证，所有平滑激活电路均与浮点计算等效，误差在±0.25个百分点以内。编译后的激活函数在多层感知机中占所有Toffoli门数量的中位数仅为1.5%。

    arXiv:2612.14542v1 Announce Type: cross  Abstract: Running a neural network coherently, for example as the oracle of Grover search or amplitude estimation, requires every activation to be a reversible Clifford+T circuit. We give a precision-adaptive compiler that returns the cheapest such circuit for a target error, built around two dyadic piecewise-linear families (adder-free DPWL-0 and slope-multiplexed DPWL-SM), and a symbolic simulator that proves every circuit correct for all inputs and all mid-circuit measurement outcomes. At 16-bit input, a sigmoid costs 19-27 Toffolis at loose tolerances and 47-113 at moderate ones, 4.5-14x fewer than a measurement-cleaned SELECT-SWAP table, and it matches the T-depth of earlier table circuits with about 880x fewer qubits. On 20 benchmark datasets with cross-validation, every smooth-activation circuit is equivalent to floating point within +/-0.25 percentage points. Compiled activations take a median 1.5% of all Toffolis in multilayer perceptro
    
[^286]: LePallas：基于 Lean 辅助的 TPU Pallas 内核形式化验证

    LePallas: Lean-Assisted Formal Verification of TPU Pallas Kernels

    [https://arxiv.org/abs/2612.14168](https://arxiv.org/abs/2612.14168)

    LePallas 是一个基于 Lean 4 的形式化验证框架，通过“独立执行安全验证”和“与 JAX 参考实现的功能等价验证”两个互补工作流程，直接在 Mosaic MLIR 层面对 TPU Pallas 内核中的分块、DMA 同步等细微缺陷进行证明。

    

    尽管定制的 TPU Pallas 内核被广泛部署以提升大规模机器学习工作负载的性能，但它们容易受到分块、输出块重复访问、异步直接内存访问（DMA）同步或与 JAX 参考实现不一致等方面的细微缺陷的影响。我们提出了 LePallas，这是一个 Lean 4 形式化验证框架，通过两个互补的工作流程，直接在 TPU Pallas 内核的 Mosaic MLIR 上针对这些缺陷进行验证。首先，针对独立执行的安全性，LePallas 将降级后的 IR 解析为 AST，并基于 TPU 网格、VMEM 内存和异步 DMA 的 Lean 4 执行模型，证明内核遵守分块和片上内存规则，且其 DMA 传输是无数据竞争的。其次，针对与 JAX 参考实现的函数等价性，LePallas 通过两个独立的翻译器将内核的 Mosaic MLIR 和参考程序编码到一个通用的 Lean 4 值模型中……（原文摘要在此处截断）

    arXiv:2612.14168v1 Announce Type: new  Abstract: While custom TPU Pallas kernels are widely deployed to drive the performance of large-scale machine learning workloads, they are vulnerable to subtle defects in block tiling, output-block revisits, asynchronous Direct Memory Access (DMA) synchronization, or discrepancies with JAX references. We present LePallas, a Lean 4 formal verification framework that verifies TPU Pallas kernels against these defects directly on their Mosaic MLIR through two complementary workflows. First, for standalone execution safety, LePallas parses the lowered IR into an AST and proves, against a Lean 4 execution model of TPU grids, VMEM memory, and asynchronous DMA, that the kernel respects tiling and on-chip memory rules and that its DMA transfers are race-free. Second, for functional equivalence against a JAX reference, LePallas encodes the kernel's Mosaic MLIR and the reference program through two independent translators into a common Lean 4 value model, an
    
[^287]: RouteNAM：动态图上的源归因可加概率预测

    RouteNAM: Source-Attributed Additive Probabilistic Forecasting on Dynamic Graphs

    [https://arxiv.org/abs/2612.12883](https://arxiv.org/abs/2612.12883)

    RouteNAM 是一种动态图概率预测模型，它通过少量学习到的“概念”以显式概率路由历史观测，并将每个概念的标量总结映射为对预测分布参数的独立可加效应，使“预测依赖了哪些历史观测、每个观测如何改变分布”的解释成为其计算本身的一部分。

    

    动态图上的预测——例如城市区域的出租车接单量、监测站的空气质量或电力负荷——往往为依赖于完整预测分布而非仅仅均值的决策提供依据。此时用户需要知道某次预测依赖了哪些历史观测，以及每个观测如何改变了分布，例如它是提高了期望值还是缩小了分布的离散程度。图神经预测器无法直接回答这一问题：它们在隐藏状态内部混合了历史观测的信息，注意力权重只能反映某条历史观测被使用的程度，却不能说明它改变了什么。我们提出 RouteNAM，一种解释内嵌于其计算过程之中的概率图预测器。它通过少量学习得到的“概念”进行预测：每个概念以显式概率选择图的编码历史状态，将其总结为一个带有自身不确定性的标量，并将该标量映射为对（预测分布参数的）独立影响……

    arXiv:2612.12883v1 Announce Type: new  Abstract: Forecasts on dynamic graphs, such as taxi pickups in city zones, air quality at monitoring stations, or electricity load, often feed decisions that depend on the full forecast distribution, not only on its mean. Users then need to know which past observations a forecast relied on and how each of them changed the distribution, for example whether it raised the expected value or narrowed the spread. Graph neural forecasters do not answer this directly: they mix past observations inside hidden states, and attention weights show how much a past observation was used, but not what it changed. We introduce RouteNAM, a probabilistic graph forecaster whose explanation is part of its computation. It forecasts through a small number of learned concepts: each concept selects encoded past states of the graph with explicit probabilities, summarizes them in a scalar with its own uncertainty, and maps that scalar to separate effects on the parameters of
    
[^288]: PIC-VAE：一种用于实时异常检测的物理信息因果变分自编码器

    PIC-VAE: A Physics-Informed Causal Variational Autoencoder for Real-Time Anomaly Detection

    [https://arxiv.org/abs/2612.11664](https://arxiv.org/abs/2612.11664)

    PIC-VAE将变分自编码器与状态空间结构因果模型相结合，利用物理先验约束和结构感知门控传播机制，实现了复杂物理系统中的实时异常检测与缺失测量恢复。

    

    稀疏、含噪且无标签的数据使复杂物理系统中的异常检测面临挑战。此外，黑盒时间序列模型难以将真正的异常与由系统动力学变化引起的预期不连续性区分开来，因为它们未能显式捕捉系统变量之间的因果关系，而这些关系支配着底层的非线性物理机制。为解决这一空白，我们提出了PIC-VAE，这是一种用于实时异常检测的物理信息因果生成模型，它将变分自编码器与编码系统物理功能关系的状态空间结构因果模型（SCM）相结合。物理先验约束潜在状态的依赖关系，而学习到的非线性机制则捕捉未知的因果相互作用和时间演化。一种结构感知的门控传播机制实现了仅基于上下文的重构，用于异常评分和缺失测量的恢复。

    arXiv:2612.11664v1 Announce Type: new  Abstract: Sparse, noisy, and unlabeled data make anomaly detection in complex physics systems a challenge. Furthermore, black-box time-series models struggle to distinguish true anomalies from expected discontinuities arising from changes in system dynamics as they do not explicitly capture the causal relationships among system variables that govern the underlying nonlinear physical mechanisms. To address this gap, we introduce PIC-VAE, a physics-informed causal generative model for real-time anomaly detection that combines a variational autoencoder with a state-space structural causal model (SCM) that encodes the functional relationship of the system's physics. Physical priors constrain latent-state dependencies, while learned nonlinear mechanisms capture unknown causal interactions and temporal evolution. A structure-aware gated propagation mechanism enables context-only reconstruction for anomaly scoring and missing-measurement recovery. \model
    
[^289]: 循环神经群体为记忆所必须保留的信息

    What a recurrent population must preserve to remember

    [https://arxiv.org/abs/2612.10343](https://arxiv.org/abs/2612.10343)

    该研究通过对训练后循环神经网络进行状态扰动的因果性实验发现，工作记忆的保持仅依赖于群体状态沿记忆流形的切向成分，而正交方向的位移会被网络动力学纠正，几乎不影响记忆内容。

    

    工作记忆在承载其内容的活动不断变化时仍能持续存在。那么，这种活动必须保留什么才能实现回忆？我们利用训练后的循环神经网络，将群体活动的观测指标与直接改变群体状态所产生的效果进行了比较。研究发现：线索在训练前即可被解码；测得的噪声相关性随回忆能力的提升而减弱；即使在训练之前，特定试次的群体活动也能预测其后续活动。在携带相同记忆内容的试次之间重组状态成分能够保留回忆，而用携带另一记忆内容的状态替换当前状态则会改变报告结果。在距离匹配的扰动实验中，指向另一记忆内容的扰动比随机方向的扰动对回忆的损害更大。对于连续记忆而言，相当于10度的切向位移会使报告角度偏移9.9度，而等长的正交位移在泄漏型和门控型两类网络中都仅使其偏移1.9度。然而…

    arXiv:2612.10343v1 Announce Type: cross  Abstract: Working memory persists while the activity that carries it changes. What must that activity preserve for recall? Using trained recurrent networks, we compared observational measures of population activity with the effects of directly changing the population state. Cues were decodable before training, measured noise correlations weakened as recall improved, and trial-specific population activity predicted subsequent activity even before training. Recombining state components across same-item trials preserved recall, whereas replacing the state with one carrying another item changed the report. Matched-distance perturbations impaired recall more when directed toward another item than in random directions. For a continuous memory, tangential displacements equivalent to 10 degrees shifted the reported angle by 9.9 degrees, whereas orthogonal displacements of equal length shifted it by 1.9 degrees in both leaky and gated networks. Yet the e
    
[^290]: LinkEdit：将编辑事实与内部信念相关联的知识编辑方法

    LinkEdit: Linking Edited Facts with Internal Beliefs for Knowledge Editing

    [https://arxiv.org/abs/2612.09853](https://arxiv.org/abs/2612.09853)

    LinkEdit通过将模型的内部信念与编辑事实组织成内部信念图，并采用双曲引导的在策略自蒸馏训练模型执行知识关联任务，从而有效提升了知识编辑在多跳推理中的可移植性。

    

    知识编辑（KE）旨在根据新的事实更新大型语言模型（LLMs）中的知识，同时保留无关知识。现有的知识编辑方法表现出有限的可移植性，这凸显了多跳推理中的瓶颈——即需要将编辑的事实与模型中编码的已有知识相结合。为此，我们提出了LinkEdit，它明确地训练模型将编辑的事实与其已有知识关联起来。具体而言，我们利用模型的内部信念，即可以从模型中显式引导出的已有知识子集，并将其与编辑的事实组织成内部信念图。基于该图，我们推导出知识关联任务，要求模型识别连接给定实体对的关系路径。随后，我们使用双曲引导的在策略自蒸馏（HG-OPSD）方法在知识关联任务上训练模型。在训练过程中，过时知识会……

    arXiv:2612.09853v1 Announce Type: new  Abstract: Knowledge editing (KE) aims to update knowledge according to new facts in large language models (LLMs) while preserving unrelated knowledge. Existing KE methods exhibit limited portability, highlighting a bottleneck in multi-hop reasoning that involves combining edited facts with pre-existing knowledge encoded in the model. To this end, we propose LinkEdit, which explicitly trains the model to link edited facts with its pre-existing knowledge. Specifically, we draw on the model's internal beliefs, i.e., the subset of pre-existing knowledge that can be explicitly elicited from the model, and organize them with edited facts into an internal belief graph. From this graph, we derive knowledge-linking tasks that require the model to identify relational paths connecting given entity pairs. We then train the model on the knowledge-linking tasks using hyperbolic-guided on-policy self-distillation (HG-OPSD). During training, obsolete knowledge th
    
[^291]: PANAME：一个用于评估AI模型隐私的开源库

    PANAME: An Open-Source Library for Evaluating the Privacy of AI Models

    [https://arxiv.org/abs/2612.07943](https://arxiv.org/abs/2612.07943)

    PANAME是一个开源Python库，提供了统一且模块化的框架来评估AI模型的隐私风险，支持成员推理、数据重建等多种隐私攻击方法，并通过标准化审计工作流程帮助研究人员和组织进行可复现的隐私评估。

    

    我们介绍了PANAME（AI模型隐私审计，Privacy AuditiNg of AI ModEls），这是一个用于评估AI模型隐私的开源Python库。PANAME提供了基于模型包装器的统一且模块化的框架，支持本地访问或通过API远程访问的模型，并覆盖不同的框架和任务。目前，它实现了成员推理和数据重建等提取方法，涵盖了广泛的威胁模型和对抗能力。该库还提供了标准化的审计工作流程：模型集成、数据集规范、攻击执行、风险测量和报告生成。通过推广可复用的实现和可复现的评估，PANAME旨在支持隐私攻击研究以及组织对AI模型的实际评估，包括在遵守数据保护法规的背景下。我们还致力于培养一个活跃的贡献者社区来扩展该库的功能。

    arXiv:2612.07943v1 Announce Type: cross  Abstract: We introduce PANAME (Privacy AuditiNg of AI ModEls), an open-source Python library to evaluate the privacy of AI models. PANAME provides a unified and modular framework based on model wrappers, supporting models accessed locally or remotely through APIs, across different frameworks and tasks. Currently, it implements extraction methods such as membership inference and data reconstruction, covering a wide range of threat models and adversarial capabilities. The library also provides a standardized audit workflow: model integration, dataset specification, attack execution, risk measurement, and report generation. By promoting reusable implementations and reproducible evaluations, PANAME aims to support both research on privacy attacks and the practical assessment of AI models by organizations, including in the context of compliance with data protection regulations. We also seek to foster an active community of contributors to expand the 
    
[^292]: ProtoFlowTS：面向文本条件时间序列生成的检索锚定残差流模型

    ProtoFlowTS: Retrieval-Grounded Residual Flow for Text-Conditioned Time Series Generation

    [https://arxiv.org/abs/2612.07725](https://arxiv.org/abs/2612.07725)

    ProtoFlowTS提出“路由-检索-精炼”三阶段框架，先从时间序列学习VQ-VAE潜在空间并构建冻结原型库，再通过语义原型族检索获得潜在起始状态并用残差潜在流精炼，从而显式锚定生成起点、更好地平衡文本对齐与分布保真度。

    

    从文本描述生成时间序列，要求模型能够合成出既真实又符合欠约束自然语言条件的信号。现有方法通常学习直接的文本条件映射，将语义对齐、多模态不确定性和波形合成全部置于单个条件生成器之中。这种设计缺乏显式机制来定位生成应从时间序列经验分布中的何处开始，只能隐式地权衡文本对齐与分布保真度。我们提出ProtoFlowTS，一个“路由-检索-精炼”三阶段框架来解决这些问题。该框架首先仅从时间序列数据学习VQ-VAE潜在空间，随后构建一个仅用于训练阶段的冻结原型库，最后将每个查询路由到语义原型族，检索出族感知的潜在起始状态，并通过残差潜在流对其进行精炼。检索得到的潜在状态为生成过程提供了显式的分布锚定起点……（原文摘要在此处截断）

    arXiv:2612.07725v1 Announce Type: cross  Abstract: Generating time series from textual descriptions requires a model to synthesize a realistic signal that follows an underspecified natural-language condition. Existing methods usually learn a direct text-conditioned mapping, which places semantic grounding, multimodal uncertainty, and waveform synthesis inside a single conditional generator. This design offers no explicit mechanism for localizing where generation should start in the empirical distribution of time series, leaving text alignment and distributional fidelity to be balanced implicitly. We propose ProtoFlowTS, a three-stage route-retrieve-refine framework to address these issues. The framework first learns a VQ-VAE latent space from time series alone, then constructs a frozen training-only prototype repository, and finally routes each query to semantic prototype families, retrieves a family-aware latent start state, and refines it through residual latent flow. The retrieved p
    
[^293]: 针对含噪基线校正分割样本技巧分数

    Correcting Split-Sample Skill Scores for a Noisy Baseline

    [https://arxiv.org/abs/2612.06889](https://arxiv.org/abs/2612.06889)

    本文提出用经典衰减校正公式 R* = 1 - (1 - R)/(1 - q) 来消除分割样本技巧分数中因含噪训练数据基线而产生的虚假正分，并给出噪声占比估计误差协方差及一阶覆盖结果等三项贡献。

    

    预测的评分通常以其相对于基线的改进来衡量，该改进从测试数据的两个独立一半中估计得出。当基线本身是含噪训练数据的平均值时，其噪声在两半数据中是相同的并会保留在分数中，因此即使没有任何来自新情境的数据，基线的收缩也可能使分数高于零。校正绝对水平的公式 R* = 1 - (1 - R)/(1 - q)，是将经典的衰减校正（disattenuation）应用于分割样本技巧分数的参考侧，其中噪声占比 q 由训练数据的独立分割来估计。围绕这一校正，我们做出了三项贡献：(i) 给出 q 估计误差的协方差，该协方差由针对同一训练数据评分的每个情境所共享，并提供了一个代入估计量（plug-in estimate）以及在高斯情境效应下的一阶覆盖结果（代入估计量是否足够大依赖于模拟验证）；(ii) 提出一个报告原则：决策应基于与预先指定的仅使用训练数据的对比……

    arXiv:2612.06889v1 Announce Type: new  Abstract: Predictions are often scored by their improvement over a baseline, estimated from two independent halves of the test data. When the baseline is itself an average of noisy training data, its noise is the same in both halves and stays in the score, so shrinkage of the baseline can score above zero without any data from the new context. Correcting the absolute level, R* = 1 - (1 - R)/(1 - q), is classical disattenuation applied to the reference side of a split-sample skill score, with the noise share q estimated from independent splits of the training data. Around it we make three contributions: (i) the covariance of the error of the q estimate, shared by every context scored against the same training data, with a plug-in estimate and a first-order coverage result under Gaussian context effects (that the plug-in is large enough rests on simulation); (ii) a reporting principle: decisions rest on contrasts with pre-specified training-only com
    
[^294]: 注视并非落地：更精准的注意力定位并不能确保视觉语言模型表现出真正的落地行为

    Looking Is Not Grounding: Better-Localized Attention Does Not Ensure Grounded VLM Behavior

    [https://arxiv.org/abs/2612.03353](https://arxiv.org/abs/2612.03353)

    该论文通过受控后训练实验证明，将LLaVA-1.5-7B的注意力定位质量提升多达12倍并不能带来落地敏感基准上的性能改善，表明注意力图并不能可靠反映视觉语言模型对视觉证据的真实利用。

    

    注意力图被广泛用作衡量视觉语言模型（VLM）视觉落地（visual grounding）能力的指标，但目前尚不清楚定位更精准的注意力是否对应于对视觉证据的更好利用。我们探究了改进注意力定位本身是否能够提升视觉落地能力，方法是对LLaVA-1.5-7B实施一种受控的后训练干预：引入一个辅助目标，利用密集的落地标注对文本到图像的注意力进行监督，同时保持训练的其余部分完全不变。该目标使模型在被引用物体上的机会归一化注意力质量相比基础模型提升高达12倍，在其他互补的定位指标上也取得了同样显著的提升，而设置匹配的仅微调对照组的表现仍接近基础模型。然而，在一系列广泛的落地敏感基准测试中，经过对齐的模型相比该对照组并未表现出一致的性能提升。类似地，将注意力引导向错误区域会使其偏离……

    arXiv:2612.03353v1 Announce Type: cross  Abstract: Attention maps are widely used as indicators of visual grounding in vision-language models (VLMs), but it remains unclear whether better-localized attention corresponds to better use of visual evidence. We ask whether improving attention localization itself improves visual grounding, using a controlled post-training intervention on LLaVA-1.5-7B: an auxiliary objective that supervises text-to-image attention with dense grounding annotations, while the rest of training is held fixed. The objective increases chance-normalized attention mass on referenced objects by up to $12\times$ over the base model, with similarly large gains in complementary localization metrics, whereas a matched fine-tuning-only control remains near the base model. However, across a wide set of grounding-sensitive benchmarks, the aligned models show no consistent performance improvement over this control. Similarly, steering attention toward wrong regions moves it o
    
[^295]: 比较图上Bradley-Terry回归的插值与可分性阈值

    Interpolation and Separability Thresholds of Bradley-Terry Regression on Comparison Graphs

    [https://arxiv.org/abs/2612.03258](https://arxiv.org/abs/2612.03258)

    该论文将成对比较数据表示为图，并证明Bradley-Terry回归的插值与可分性阈值由比较图的秩（即独立分数差值的数量）决定，而非传统的样本数量。

    

    固定特征上的Bradley-Terry头部被拟合于排名和奖励建模中的成对比较数据。对于线性模型，经典理论预测了两个阈值：当参数数量达到样本数量时，未正则化拟合的测试误差达到峰值；当参数与样本之比超过某个临界比率时，逻辑回归的最大似然估计不再存在。而对于比较数据，样本数量并不明确。我们将比较数据集表示为一个图：项目作为节点，比较作为边。由于一次比较只揭示两个分数之间的差值，而差值沿路径可以累加，因此真正起作用的是独立差值的数量，即该图的秩。对于高斯特征和随机投影特征，我们证明：使用软标签时，未正则化头部的期望测试损失恰好在其参数数量等于该秩时发散；使用单次投票时，该阈值同样如此。

    arXiv:2612.03258v1 Announce Type: new  Abstract: Bradley-Terry heads on fixed features are fitted to pairwise comparisons in ranking and in reward modeling. For linear models, classical theory predicts two thresholds: the test error of the unregularized fit peaks when the number of parameters reaches the number of samples, and the logistic maximum-likelihood estimate ceases to exist beyond a critical ratio of parameters to samples. For comparison data, the number of samples is unclear. We represent a comparison dataset as a graph, with the items as nodes and the comparisons as edges. A comparison reveals only the difference of two scores, and differences add along paths, so what counts is the number of independent differences, which is the rank of this graph. For Gaussian and randomly projected features, we prove that with soft labels the expected test loss of the unregularized head diverges exactly when its number of parameters equals this rank. With single votes, the threshold also d
    
[^296]: ContextWorld：潜在世界模型中上下文动态适应能力的基准测试

    ContextWorld: Benchmarking In-Context Dynamics Adaptation in Latent World Models

    [https://arxiv.org/abs/2612.01530](https://arxiv.org/abs/2612.01530)

    提出ContextWorld基准，通过在保持当前观测和未来动作不变的前提下改变交互历史的成对反事实评估，来衡量潜在世界模型无需权重更新即可利用交互历史适应环境动态的能力。

    

    潜在世界模型通过学习环境动态，从视觉观测和动作序列预测未来状态。这些动态并非总是固定不变，交互历史可以帮助模型将其预测适应到不同的条件下。然而，较低的预测误差并不一定表明模型已学会从交互历史中进行适应。我们提出了ContextWorld，这是一个用于评估动作条件下的潜在世界模型在不进行权重更新的情况下进行上下文动态适应能力的基准。ContextWorld采用成对的反事实评估，在保持当前观测和未来动作不变的情况下改变交互历史。这一设计同时衡量了预测能否区分出正确的未来，以及预测是否从相应的历史中获益。该基准涵盖四个环境中的九个任务，且训练数据与评估数据相互分离。我们评估了三种潜在世界模型：LeWM、PLDM和DIN。

    arXiv:2612.01530v1 Announce Type: new  Abstract: Latent world models learn environment dynamics to predict future states from visual observations and action sequences. These dynamics are not always fixed, and interaction history can help models adapt their predictions to different conditions. Yet low prediction error does not necessarily indicate that models have learned to adapt from interaction history. We introduce ContextWorld, a benchmark for evaluating in-context dynamics adaptation in action-conditioned latent world models without weight updates. ContextWorld uses paired counterfactual evaluations that vary interaction histories while keeping the current observation and future actions fixed. This design measures both whether predictions distinguish the correct future and whether they benefit from the corresponding history. The benchmark spans nine tasks across four environments, with separate training and evaluation data. Evaluating three latent world models, LeWM, PLDM, and DIN
    
[^297]: GOLeWM：通过全局与槽位联合预测学习以对象为中心的世界模型

    GOLeWM: Learning Object-Centric World Models with Joint Global and Slot Prediction

    [https://arxiv.org/abs/2611.41536](https://arxiv.org/abs/2611.41536)

    该论文提出GOLeWM框架，通过全局与对象级双预测分支联合学习以对象为中心的世界模型表征及其动作条件下的动态，无需重建或预训练即可直接从像素进行学习。

    

    联合嵌入预测架构（JEPAs）通过预测潜在表征如何随动作变化，为学习世界模型提供了一种高效框架。在许多此类模型中，学习到的表征是对整个场景的概括，使单个实体及其交互处于隐式状态。以对象为中心的编码器可以将单个对象显式化，但通常在训练过程中依赖图像或特征重建。在这项工作中，我们提出了GOLeWM（Global and Object-centric LeWorldModel），这是一个无需重建或预训练、直接从像素中联合学习以对象为中心的表征及其动作条件动态的框架。GOLeWM使用两个预测分支训练一个共享的以对象为中心的编码器。全局分支将对象表征聚合为场景嵌入并预测其变化，同时利用SIGReg防止表征坍塌。对象级分支预测实体如何演化，使规划能够直接……

    arXiv:2611.41536v1 Announce Type: cross  Abstract: Joint-Embedding predictive architectures (JEPAs) provide an efficient framework for learning world models by predicting how latent representations change in response to actions. In many such models, the learned representation summarizes the scene, leaving individual entities and interactions implicit. Object-centric encoders make individual objects explicit, but often rely on image or feature reconstruction during training. In this work, we introduce GOLeWM (Global and Object-centric LeWorldModel), a framework that jointly learns object-centric representations and their action-conditioned dynamics from pixels without reconstruction or pretraining. GOLeWM trains a shared object-centric encoder with two predictive branches. The global branch aggregates object representations into a scene embedding and predicts how it changes, with SIGReg discouraging collapse. The object-level branch predicts how entities evolve, allowing planning direct
    
[^298]: 一次付费，逐轮认证：自我改进程序的任意时刻有效判定

    Pay Once, Certify Every Round: Anytime-Valid Verdicts for Self-Improving Programs

    [https://arxiv.org/abs/2611.41181](https://arxiv.org/abs/2611.41181)

    提出BranchCert证书方法，通过沿随机任务顺序对每个父程序评分只付费一次，并利用不放回抽样的置信序列，使自我改进程序每轮只需部分评分即可随时获得统计有效的接受、无更优者或未决判定，从而大幅降低评估成本。

    

    一个自我改进的程序按轮次运作：它提出一批自身修改后的副本作为候选，在固定的任务集合上对这些候选以及它当前运行的父程序进行评分，并保留至多一个候选。每次评分都需要在某个任务上执行一次程序，因此对每个候选在每个任务上都进行评分会使一轮代价高昂，而仅凭小样本做决定又可能保留错误的程序。我们提出 BranchCert——一种仅凭评分表的一部分即可对一轮做出判定的证书。它对满足相对父程序所需改进幅度的指定候选返回 ACCEPT（接受）；当没有任何候选满足时返回 NONE BETTER（无更优者）；当预算先用尽时返回 UNDECIDED（未决）。BranchCert 沿任务的一个随机顺序读取每个候选以及共享的父程序，因此每个父程序评分只需支付一次，且截至目前已读取的任务构成一个均匀随机样本。用于不放回抽样的置信序列使得这一轮能够在满足条件时尽早停止。

    arXiv:2611.41181v1 Announce Type: cross  Abstract: A program that improves itself works in rounds: it proposes a batch of edited copies of itself as candidates, scores them and the program it currently runs, the parent, on a fixed set of tasks, and keeps at most one candidate. Each score costs one execution of a program on a task, so scoring every candidate on every task makes a round expensive, and deciding from a small sample risks keeping the wrong program. We present BranchCert, a certificate that decides a round from part of its score table. It returns ACCEPT for a named candidate that meets the required improvement over the parent, NONE BETTER when no candidate does, or UNDECIDED when the budget runs out first. BranchCert reads every candidate and the shared parent along one random order of the tasks, so each parent score is paid for once and the tasks read so far form a uniform random sample. Confidence sequences for sampling without replacement then let the round stop as soon a
    
[^299]: 作用于低频：视觉-语言-动作块的前缀执行

    Act on the Low Frequencies: Prefix Execution of Vision-Language-Action Chunks

    [https://arxiv.org/abs/2611.41170](https://arxiv.org/abs/2611.41170)

    提出一种无需训练的频率前缀执行（FPE）方法，只传输动作块中携带整体运动的低频部分，机器人在本地重建并执行完整动作块，在不改变策略和调用计划的前提下大幅缩短了远程服务器到机器人的传输消息。

    

    视觉-语言-动作（VLA）策略通过预测未来动作的短序列（称为动作块）来控制机器人。当该策略运行在远程服务器上时，每个动作块都以消息的形式传输到机器人。缩短这类消息的现有方法要么对动作块进行压缩以便能够近似重建，要么在每次调用时只执行较少的步骤，而机器人完成任务究竟需要动作块的多少内容却很少被测量过。我们提出频率前缀执行（FPE），这是一种无需训练的方法，只发送每个动作块中承载其整体运动的低频部分。机器人在接收端重建并执行完整的动作块，而策略本身及其调用计划保持不变。在量化之前，重建动作块的误差等于被舍弃频率的能量，并且在稳定的控制回路下，这些误差界定了机器人在一个回合中漂移的距离上限。由于机器人所需的动作块部分会随状态……（原文摘要在此处截断）

    arXiv:2611.41170v1 Announce Type: cross  Abstract: Vision-language-action (VLA) policies control a robot by predicting short sequences of future actions, called action chunks. When the policy runs on a remote server, every chunk travels to the robot as a message. Existing ways to shorten this message compress the chunk so that it can be reconstructed closely, or execute fewer of its steps per call, and how much of a chunk the robot needs to complete its task has rarely been measured. We propose frequency-prefix execution (FPE), a training-free method that sends only the low-frequency part of each chunk, which carries its overall motion. The robot rebuilds and executes the whole chunk, and the policy and its call schedule stay unchanged. Before quantization, the error of the rebuilt chunk equals the energy of the frequencies left out, and under a stable control loop these errors bound how far the robot drifts over an episode. Because the part of a chunk a robot needs varies with the sta
    
[^300]: NL2Repo-Pro：逐特性基准测试多语言生产级库开发

    NL2Repo-Pro: Benchmarking Multilingual Production-Scale Library Development Feature by Feature

    [https://arxiv.org/abs/2611.38050](https://arxiv.org/abs/2611.38050)

    NL2Repo-Pro提出了一个包含150个任务的新基准，要求编程智能体依据按依赖层次组织的自然语言文档，从零构建横跨五种语言、约7.4万行代码的生产级库，并用原始仓库的测试逐特性评估交付质量。

    

    编程智能体已经从编写单个函数，发展到解决真实仓库中的问题，最近更是发展到根据自然语言需求构建完整的仓库。当这些仓库的规模达到生产级库的大小时，基准测试面临两个挑战：如何指定相互依赖的需求，以及如何衡量交付成果中有多少部分真正可用——对整个任务作单一判定会遗漏这一点，而测试通过率又可能夸大它。我们提出了NL2Repo-Pro，一个包含150个任务的基准测试，这些任务基于真实的库构建，库的中位数代码量为7.4万行，涵盖五种编程语言和14种项目类型。每个任务通过一份概述文档和每个特性的规格说明来定义一个库，其中概述文档按依赖层次组织库的各项特性。智能体需要根据这些文档从零开始构建库，过程中不允许访问网络，也无法看到原始仓库的测试代码。随后，这些测试将用于对交付成果进行评分。

    arXiv:2611.38050v1 Announce Type: cross  Abstract: Coding agents have progressed from writing single functions to resolving issues in real repositories and, most recently, to building entire repositories from natural-language requirements. As these repositories grow to the size of a production library, benchmarks face two challenges: specifying requirements that depend on one another, and measuring how much of a delivery works, which a whole-task verdict misses and a test pass rate can overstate. We present NL2Repo-Pro, a benchmark of 150 tasks built from real libraries with a median of 74 thousand lines of code, spanning five programming languages and 14 project types. Each task specifies a library through an overview document, which arranges its features in dependency layers, and a specification for each feature. From these documents, the agent builds the library from scratch, without network access and without seeing the original repository's tests. These tests then grade the delive
    
[^301]: SF-Flow：具有高结构保真度的谱流匹配用于抑制幻觉的科学图像生成

    SF-Flow: Spectral Flow Matching with High Structural Fidelity for Hallucination-Suppressed Scientific Image Generation

    [https://arxiv.org/abs/2611.30073](https://arxiv.org/abs/2611.30073)

    SF-Flow是一种仅在真实材料图像上训练、并在生成时施加谱约束的流匹配模型，能够在数据稀缺的非配对条件下生成高保真、抑制幻觉且与规定空间布局一致的科学图像。

    

    科学图像生成旨在遵循规定的空间布局的同时重现实验外观。一个关键挑战是严重的数据稀缺性，这要求在非配对的材料集合（真实图像与规定布局）上进行操作，因而无法获得直接监督。关于非配对转换的研究表明，重现真实图像的纹理和强度变化是可行的，但要在规定位置保留预期的相界却极其困难。本文应对这一挑战，提出了SF-Flow，这是一种仅在真实材料图像上训练的流匹配模型，它在生成过程中施加谱约束，从而产生高保真且与规定布局一致的图像。由于布局仅在生成阶段引入，该方法可推广到任何可用训练布局分布之外的布局图。我们在同步辐射（原文在此处被截断）上对该方法进行了评估。

    arXiv:2611.30073v1 Announce Type: cross  Abstract: Scientific image generation focuses on reproducing experimental appearance while following a prescribed spatial layout. A key challenge is acute data sparsity, which requires operating with unpaired collections of materials (real images and prescribed layouts), where no direct supervision is feasible. Work on unpaired translation has shown that it is possible to reproduce the texture and intensity variations of real images, but it is extremely hard to retain the intended phase boundaries in the prescribed locations. This paper tackles this challenge and introduces SF-Flow, a flow-matching model trained only on real material images that imposes spectral constraints during generation, producing images that are high-fidelity and consistent with the prescribed layouts. Because layouts enter only at generation time, the approach extends to layout maps outside the distribution of any available training layouts. We evaluate the method on sync
    
[^302]: WingBench：AI智能体如何搜索更优设计的基准测试

    WingBench: Benchmarking How AI Agents Search for Better Designs

    [https://arxiv.org/abs/2611.28418](https://arxiv.org/abs/2611.28418)

    WingBench是一个多保真度基准测试，通过6,629条CFD评估记录评估优化器和AI智能体在跨音速机翼设计搜索中的表现，并分别衡量其推荐设计的有效性与优劣性。

    

    设计搜索通常使用廉价的习得预测来筛选哪些候选设计值得进行昂贵的测试，但这些测试可能会失败，尤其是在优化过程所青睐的非常规设计上。我们提出了WingBench，这是一个多保真度基准，其中优化器和AI智能体在搜索过程中使用计算流体动力学（CFD）来设计跨音速机翼。它们可以查询一个习得的空气动力学代理模型，并使用固定预算的顺序CFD评估，每次评估返回一个分数或一种失败类型。WingBench对每种方法推荐的设计进行评分，分别报告其是否获得有效分数以及该分数的优劣程度。利用WingBench，我们对五种基线优化器进行了研究，并对三种AI智能体方法进行了比较，共产生了6,629条CFD评估记录。反馈在改变基线优化器后续提案时有助于其交付有效设计，但差分进化变体是以更低的空气动力学性能为代价实现这一点的。

    arXiv:2611.28418v1 Announce Type: cross  Abstract: Design search often uses cheap learned predictions to choose which candidates deserve expensive tests, but these tests can fail, especially on the unusual designs that optimization favors. We introduce WingBench, a multifidelity benchmark in which optimizers and AI agents design transonic wings with computational fluid dynamics (CFD) inside the search. They can query a learned aerodynamic surrogate and spend a fixed budget of sequential CFD evaluations, each returning a score or a failure type. WingBench grades the design each method recommends, reporting separately whether it receives a valid score and how good that score is. Using WingBench, we contribute a study of five baseline optimizers and a comparison of three AI agent methods, which produced 6,629 CFD evaluation records. Feedback helps baseline optimizers deliver valid designs when it changes their later proposals, but the differential-evolution variant does so with lower aero
    
[^303]: 子空间方向何时对LoRA重要？少样本自适应中幅值原则的情境分析

    When Does Subspace Direction Matter for LoRA? Regime Analysis of the Magnitude Principle in Few-Shot Adaptation

    [https://arxiv.org/abs/2611.23428](https://arxiv.org/abs/2611.23428)

    本文证明LoRA初始子空间方向的重要性取决于情境：在少样本且初始化子空间能捕捉任务结构时方向对齐至关重要，并提出对齐系数ρ来预测增益、以及PivotLoRA进行任务对齐初始化。

    

    我们证明LoRA适配器的初始输入子空间方向的重要性是依赖于情境的，并通过理论与实验刻画了这种依赖关系。这一结论修正了近期认为谱初始化仅通过更新幅值起作用的观点。当有标签数据相对于表示维度较为稀缺，且用于初始化的激活子空间能够捕捉有监督任务结构时，方向的影响最为显著。在这一情境下，适配器的行空间对其初始点保持敏感，使得任务对齐的初始化尤为有用。基于尖峰协方差的扰动分析刻画了所估计子空间的有限样本稳定性。对LoRA训练第一步的分析解释了子空间与任务对齐为何重要，并由此引出一个对齐系数ρ，该系数能够紧密追踪各分类任务上的性能提升。我们通过PivotLoRA验证了这一解释，该方法从……初始化适配器（原文摘要在此处截断）。

    arXiv:2611.23428v1 Announce Type: new  Abstract: We show that the importance of a LoRA adapter's initial input-subspace direction is regime-dependent, and we characterize this dependence in theory and experiment. This refines the recent view that spectral initializers help through update magnitude alone. Direction matters most when labeled data are scarce relative to the representation dimension and the activation subspace used for initialization captures supervised task structure. In this regime, the adapter's row span remains sensitive to its starting point, making task-aligned initialization especially useful. A spiked-covariance perturbation analysis characterizes the finite-sample stability of the estimated subspace. A first-step analysis of LoRA training explains why the subspace's alignment with the task matters and motivates an alignment coefficient $\rho$ that closely tracks gains across classification tasks. We test this account with PivotLoRA, which initializes adapters from
    
[^304]: 稳定性并非可塑性的镜像：Transformer中陈述性与程序性学习的模块级视角

    Stability Does Not Mirror Plasticity: A Module-Level View of Declarative and Procedural Learning in Transformers

    [https://arxiv.org/abs/2611.23427](https://arxiv.org/abs/2611.23427)

    该论文揭示了Transformer中可塑性与稳定性在模块层面的双重分离——QK与VO投影在程序性学习中最具可塑性而MLP在陈述性记忆中最具可塑性，并且稳定性并不镜像可塑性：学习新程序时更新QK可保留过半陈述性记忆，而更新VO会丢失约五分之四。

    

    持续学习中的可塑性与稳定性通常在整体模型层面、以任务无关的方式进行研究和评估，然而已有工作在不同设置下得出了相互矛盾的结论。受认知科学中陈述性记忆与程序性记忆这一区分的启发，我们转而研究可塑性与稳定性在Transformer的不同模块和任务类型上如何变化。在一个测量干净、高度可控的合成环境中，我们展示了一种双重分离现象：查询-键（QK）投影和值-输出（VO）投影在程序性任务上最具可塑性，而多层感知机（MLP）在陈述性记忆任务上最具可塑性。然而，稳定性并非简单地镜像可塑性：在学习新程序时，更新QK投影可以保留超过一半已存储的陈述性记忆，而更新MLP所保留的要少得多，更新VO投影则会丢失大约五分之四。针对性的模块重置与恢复实验解释了这种不对称性：可塑性追踪的是哪个模块最适合……（原文摘要在此处截断）

    arXiv:2611.23427v1 Announce Type: new  Abstract: Plasticity and stability in continual learning are typically studied at the entire-model level and in a task-agnostic manner, yet prior work has reported divergent conclusions across settings. Inspired by cognitive distinctions between declarative and procedural memory, we instead study how plasticity and stability vary across transformer modules and task types. In a controlled synthetic environment with clean measurement, we show a double dissociation: query-key (QK) and value-output (VO) projections are the most plastic on procedural tasks, whereas MLPs are the most plastic on declarative memorization. Stability, however, does not simply mirror plasticity: when learning a new procedure, updating QK retains over half of the stored declarative memory, while updating MLPs retains far less and updating VO loses roughly four-fifths. Targeted module reset-and-recovery experiments explain this asymmetry: plasticity tracks which module is best
    
[^305]: 面向连续噪声标签回归的双粒度学习

    Dual-Granularity Learning for Regression with Continuous Noisy Labels

    [https://arxiv.org/abs/2611.10550](https://arxiv.org/abs/2611.10550)

    提出双粒度框架GRAIN，通过细粒度的残差学习修正中小幅度标签偏差，并借助粗粒度的样本序数结构降低对不可靠精确标签的依赖，统一解决连续噪声标签下的鲁棒回归问题。

    

    带噪声标签的学习在分类任务中已被广泛研究，但其对应的回归问题仍相对缺乏探索。与分类不同，回归涉及连续值目标，标签噪声在不同样本上呈现出异质的幅度，这对模型提出了相互冲突的要求：纠正小到中等程度的偏差需要对标签值保持敏感，以实现样本层面的精细修正；而由损坏或离群标注引起的大幅度偏差则使精确标签值变得不可靠，需要降低对精确标签的依赖，转而利用样本之间的序数结构。这些要求呼唤能够以统一方式同时捕捉全局结构和样本特定偏差的方法。为此，我们提出了GRAIN，一个面向鲁棒噪声回归的双粒度框架。在细粒度层面，我们从……中推导出一种显式的残差学习机制（摘要至此截断）。

    arXiv:2611.10550v2 Announce Type: replace  Abstract: Learning with noisy labels has been extensively studied for classification, yet its regression counterpart remains relatively underexplored. Unlike classification, regression involves continuous-valued targets where label noise exhibits heterogeneous magnitudes across instances, which poses conflicting requirements on the model: correcting small-to-moderate deviations requires sensitivity to label values for instance-level refinement, whereas large deviations caused by corrupted or outlying annotations render exact label values unreliable, necessitating reduced reliance on exact labels and instead leveraging ordinal structure among samples. These requirements call for methods that capture both global structure and sample-specific deviations in a unified manner. To this end, we propose GRAIN, a dual-granularity framework for robust noisy regression. At the fine-grained level, we derive an explicit residual learning mechanism from a ro
    
[^306]: 闭合与排序：循环秩二偏好的精确最大似然聚合

    Close and Sort: Exact Maximum-Likelihood Aggregation of Cyclic Rank-Two Preferences

    [https://arxiv.org/abs/2611.10538](https://arxiv.org/abs/2611.10538)

    该论文提出CloseSort算法，通过将秩二对数几率矩阵解释为闭合多边形的边向量并进行极角排序，在O(n log n)时间内精确求解含循环偏好的最大似然排名聚合问题。

    

    成对概率广泛出现在排名聚合、推荐系统以及人类或大语言模型评估中，然而将它们转换为最大似然排序列表是一个加权Kemeny问题，一般情况下是NP难的。目前已知的针对秩二锦标赛的精确算法仅使用比较符号，并不优化该似然目标。我们证明，当反对称对数几率矩阵 $W_{ij}=\log(p_{ij}/p_{ji})$ 的秩为二时（包括诱导偏好包含循环的情况），该加权问题可以精确求解。将 $W_{ij}$ 写为 $\det(h_i,h_j)$，并添加闭合向量 $h_0=-\sum_i h_i$，可将目标函数转化为闭合多边形有向面积的两倍。这一几何结构催生了CloseSort算法：它对 $n+1$ 条边向量进行极角排序，在 $h_0$ 之后切分，并从因子出发以 $O(n\log n)$ 的时间返回全局最大似然排序。同样的几何结构能够识别次优解，并在超出精确秩二的情况下给出稳定性证书。当较小的……（摘要在此处截断）

    arXiv:2611.10538v2 Announce Type: replace-cross  Abstract: Pairwise probabilities arise in rank aggregation, recommendation, and human or LLM evaluation, yet converting them into a maximum-likelihood list is a weighted Kemeny problem and is NP-hard in general. Known exact algorithms for rank-two tournaments use only comparison signs and do not optimize this likelihood. We show that the weighted problem is exactly solvable when the skew-symmetric log-odds matrix $W_{ij}=\log(p_{ij}/p_{ji})$ has rank two, including when the induced preferences contain cycles. Writing $W_{ij}=\det(h_i,h_j)$ and adding the closing vector $h_0=-\sum_i h_i$ turns the objective into twice the signed area of a closed polygon. This geometry yields CloseSort, which polar-sorts the $n+1$ edge vectors, cuts after $h_0$, and returns a global maximum-likelihood order in $O(n\log n)$ time from the factors. The same geometry identifies the runner-up and gives a stability certificate beyond exact rank two. When the sma
    
[^307]: AI天气预报模型的半精度推理：以极小部分的成本实现可忽略的技能损失

    Half-precision inference of AI weather prediction models: negligible loss of skill at a fraction of the cost

    [https://arxiv.org/abs/2611.09573](https://arxiv.org/abs/2611.09573)

    研究表明，只要将物理状态及其归一化保持为fp32，AI天气预报模型的网络便可安全地以fp16半精度运行，全球均方根误差变化最多仅1.4%（相当于最多2小时的预报时效），且无系统性偏差，从而能以极低的成本获得几乎相同的预报技能。

    

    AI天气预报模型通常以32位（fp32）权重发布并默认以fp32运行，尽管目前的GPU在16位格式下的计算速度要快得多。我们使用2024年的52个初始日期运行了五个公开可用的模型（Aurora、盘古气象、FourCastNet、SFNO和FastNet）。每个预报分别以默认的单精度（fp32）和半精度（fp16）运行，并与ERA5进行验证。将整个模型进行转换会对物理单位的量进行舍入，这在fp16中会导致溢出，在bfloat16（bf16）中会丢弃有意义的信息。因此，物理状态必须始终保持为fp32。在状态及其归一化和反归一化均采用fp32的情况下，以fp16运行网络使全球均方根误差的变化最多为1.4%，五个模型中有四个约为0.5%或更少，相当于最多2小时的预报时效差异。这些变化在区域、尺度或集合预报中均未表现出系统性的模式。

    arXiv:2611.09573v2 Announce Type: replace-cross  Abstract: AI weather prediction models are released with 32-bit (fp32) weights and run in fp32 by default, although current GPUs compute much faster in 16-bit formats. We run five publicly available models (Aurora, Pangu-Weather, FourCastNet, SFNO and FastNet) from 52 initial dates in 2024. Each forecast is run in its default single precision (fp32) and also in half precision (fp16), and both are verified against ERA5. Converting the whole model rounds the state in physical units, which in fp16 overflows and in bfloat16 (bf16) discards meaningful information. Therefore, the physical state must always stay in fp32. With the state, its normalization and denormalization in fp32, running the network in fp16 changes the global root-mean-square error by at most 1.4%, and by about 0.5% or less for four of the five models, equivalent to at most 2 hours of lead time. The changes show no systematic pattern by region, scale or in an ensemble, apart
    
[^308]: BrainPFN：基于先验数据拟合网络的摊销式大脑-行为预测

    BrainPFN: Amortized Brain-Behaviour Prediction via Prior-Data Fitted Networks

    [https://arxiv.org/abs/2611.06934](https://arxiv.org/abs/2611.06934)

    提出BrainPFN——一种在由约7千个真实功能连接矩阵构建的领域先验上进行元训练的先验数据拟合网络，通过摊销式推断实现可跨数据集迁移、在小样本临床/认知场景下依然准确的大脑-行为预测，克服了核岭回归需逐评分调参、无法迁移的局限。

    

    arXiv:2611.06934v1 公告类型：交叉。从功能磁共振成像预测行为表型的标准方法是以在功能连接（FC）矩阵上应用核岭回归（KRR）为代表的。然而这种方法存在局限：必须为每个评分和队列单独拟合与调优模型，它们无法跨数据集迁移，而且当仅有少量受试者可用时——这在临床或认知研究中十分常见——准确度会急剧下降。尽管人们对开发大脑基础模型的兴趣日益增长，但尚无模型能在行为预测上持续超越KRR；大多数报告的性能提升来自更容易的目标，如年龄、性别或诊断，而非连续的行为评分。我们提出BrainPFN，一个用于大脑行为回归的先验数据拟合网络（Prior-Data Fitted Network）。BrainPFN在基于约7千个真实FC矩阵构建的领域特定先验上进行元训练，并从中采样了十亿个合成训练样本。在推理阶段，一个有标签的……

    arXiv:2611.06934v1 Announce Type: cross  Abstract: The standard approach to predicting behavioral phenotypes from functional MRI is represented by Kernel Ridge Regression (KRR) applied on functional connectivity (FC) matrices. However, this approach is limited: separate models must be fit and tuned for every score and cohort, they do not transfer across datasets, and accuracy degrades sharply when only a handful of subjects are available, as is typical of clinical or cognitive studies. Despite an increasing interest in developing brain foundation models, none has consistently outperformed KRR on behaviour prediction; most reported gains come from easier targets such as age, sex, or diagnosis rather than continuous behavioural scores. We introduce BrainPFN, a Prior Data Fitted Network for brain behaviour regression. BrainPFN is meta-trained on a domain-specific prior built from ~7k real FC matrices, from which we sample one billion synthetic training samples. At inference, a labelled co
    
[^309]: 对数凹协变量的鲁棒性定律

    A Law of Robustness for Log-Concave Covariates

    [https://arxiv.org/abs/2611.03653](https://arxiv.org/abs/2611.03653)

    本文将鲁棒性定律对协变量分布的要求从高斯集中性放宽至指数集中性，证明对数凹协变量在参数网络复杂度 Q ≤ 61n 时同样满足 √(nd/p) 的 Lipschitz 下界，并刻画了 Q ≥ n 时出现的 √(n/Q) 额外损失因子。

    

    Bubeck 与 Sellke 的普适鲁棒性定律指出：用具有 p 个实参数的函数类在噪声水平以下拟合 n 个带噪样本，会迫使 Lipschitz 常数达到 √(nd/p) 量级，即平滑插值需要付出 d 倍过参数化的代价。该定律的原证明假设协变量满足高斯型（等周）集中性。本文证明指数集中性便已足够：当 Q ≤ 61n 时，同样的阈值在相同的绝对常数下依然成立，其中 Q 度量参数网络的复杂度并包含一个置信度项。在不满足该条件的情况下，该定律仍然成立，但当 Q ≥ n 时会额外出现 √(n/Q) 量级的损失因子；当 Q ≫ n 时，对某些归一化对数凹协变量而言，这种损失确实会发生。对于这些协变量，利用 Klartag 对 KLS 常数的界，可以在 Lipschitz 下界中带 √(log d) 损失得到该结果，而最近公布的 KLS 猜想证明将消除这一损失。该论证覆盖 ψ_α……（原摘要在此处截断）

    arXiv:2611.03653v2 Announce Type: replace  Abstract: Bubeck and Sellke's universal law of robustness says that fitting $n$ noisy samples below the noise level with a class of $p$ real parameters forces a Lipschitz constant of order $\sqrt{nd/p}$: smooth interpolation costs a factor $d$ of overparametrization. Its proof assumes Gaussian-type (isoperimetric) concentration of the covariates. We show that exponential concentration suffices: the same threshold, with the same absolute constant, holds when $Q\le61\,n$, where $Q$ measures parameter-net complexity and includes a confidence term. Without this condition the law still holds, with an extra factor of order $\sqrt{n/Q}$ when $Q\ge n$; for $Q\gg n$ this loss occurs for some normalized log-concave covariates. For these covariates, Klartag's bound on the KLS constant yields the result with a $\sqrt{\log d}$ loss in the Lipschitz lower bound, which a recently announced proof of the KLS conjecture removes. The argument covers $\psi_\alpha
    
[^310]: 面向单细胞基础模型的基于归因的诊断方法

    Attribution-based diagnostics for single-cell foundation models

    [https://arxiv.org/abs/2611.02335](https://arxiv.org/abs/2611.02335)

    该论文提出了一个基于事后归因的诊断框架，用于评估单细胞基础模型（如Cell2Sentence、scGPT和STATE）在细胞类型注释和扰动预测任务中的决策是否真正依赖生物学上有意义的信号（如标记基因和调控关系），而非模型特定的捷径。

    

    单细胞RNA基础模型日益被用于计算机模拟的生物学发现，然而仅凭预测性能无法揭示其决策是依赖于具有生物学意义的信号，还是依赖于模型特定的“捷径”。我们系统性地研究了两个任务中下游预测的事后归因：一是使用预训练的Cell2Sentence和scGPT模型进行细胞类型注释，二是在受控环境中使用scGPT+STATE进行扰动预测。对于细胞注释任务，我们利用归因来评估预测是否依赖于已确立的标记基因，以及其相关性如何随模型架构、表达排名和周围细胞环境而变化。对于扰动预测任务，我们在合成环境中将归因模式与已知的调控真值进行比较，以评估归因能够揭示模型学到了哪些计算机制。在这些任务中，归因揭示了模型对生物学特征的使用、上下文……

    arXiv:2611.02335v3 Announce Type: replace  Abstract: Single-cell RNA foundation models (scFMs) are increasingly used for in-silico biological discovery, yet predictive performance alone does not reveal whether their decisions rely on biologically meaningful signals or model-specific shortcuts. We systematically investigate post-hoc attribution of downstream predictions across two tasks: cell-type annotation using pretrained Cell2Sentence and scGPT models, and perturbation prediction using scGPT+STATE in a controlled setting. For cell annotation, we use attribution to assess whether predictions rely on established marker genes and how their relevance varies with model architecture, expression rank, and the surrounding cellular context. For perturbation prediction, we compare attribution patterns with known regulatory ground-truth in a synthetic setting to assess what they reveal about the model's learned computations. Across these tasks, attribution reveals biological feature use, conte
    
[^311]: 估计隐式期望对数密度比

    Estimating Implicit Expected Log Density Ratios

    [https://arxiv.org/abs/2610.38151](https://arxiv.org/abs/2610.38151)

    本文提出期望对数密度比（ELDR）这一新概念，揭示了许多天真使用密度比估计（DRE）的问题实为ELDR估计任务，证明了有限样本ELDR估计的根本性限制，并指出基于DRE的典型方法不适用于此任务，从而为定制化ELDR估计器奠定理论基础。

    

    当无法计算精确概率时，密度比估计（DRE）是在密度比广泛出现的应用领域（从实验设计到生成建模和强化学习）中的关键子程序。在本文中，我们引入了期望对数密度比（ELDR）的概念：即在某个第三种（可能不同的）测度下进行积分的对数密度比。我们证明了许多在隐式密度下天真地使用DRE的问题实际上是ELDR估计任务，并证明了有限样本ELDR估计存在根本性的限制。基于这些结果，我们认为典型的基于DRE的方法不适用于ELDR估计，并为定制化的ELDR估计器提供了一些基础性的理论依据。为了进行演示，我们对一些DRE方法提出了一个简单的修改，使得收敛到积分分布的样本能够出现在训练数据中。我们通过……（摘要此处截断）

    arXiv:2610.38151v1 Announce Type: cross  Abstract: When exact probabilities cannot be computed, \emph{density ratio estimation (DRE)} is a key subroutine in the wide range of applications where density ratios appear, from experimental design to generative modelling and reinforcement learning. In this paper, we introduce the concept of an \emph{expected log density ratio (ELDR)}: log density ratios that are integrated under some third, possibly distinct measure. We show many problems with implicit densities where DRE is na\"ively used are actually ELDR estimation tasks, and prove fundamental limitations on finite-sample ELDR estimation. Based on these results, we argue that the typical DRE-based approaches are unsuitable for ELDR estimation, and provide some foundational motivation towards bespoke ELDR estimators. To demonstrate, we propose a simple modification to some DRE methods that allows samples convergent to the integral distribution to appear in training data. We show through be
    
[^312]: 学任务，而非学时间表：减少双手模仿学习中的虚假跨臂耦合

    Learn the Task, Not the Schedule: Reducing Spurious Cross-Arm Coupling in Bimanual Imitation Learning

    [https://arxiv.org/abs/2610.26507](https://arxiv.org/abs/2610.26507)

    提出训练时数据增强方法CTR，在保留手臂局部感知运动内容的同时重新定时双手演示片段，以消除模仿学习中与任务无关的虚假跨臂耦合，显著提升多种策略在仿真与真实机器人任务上的成功率。

    

    双手演示同时规定了机器人应该做什么，以及每只手臂何时行动的某一种特定时间安排。标准的模仿学习无法区分任务所需的跨臂约束与偶然产生的调度选择，因此可能将另一只手臂的进展当作捷径线索加以利用，从而在相对时序与当前任务阶段无关的情况下也会产生虚假的跨臂耦合。我们提出了约束保持性时间重组（Constraint-preserving Temporal Recombination，CTR），这是一种训练阶段的数据增强方法，它在保留已录制的臂局部感知运动内容的同时，对相应片段进行重新定时，以实现符合任务所需跨臂约束的可采纳调度。我们使用CTR训练Diffusion Policy、Action Chunking with Transformers（ACT）和π₀.₅，并在四个仿真任务和四个真实机器人任务上进行评估。相对于未经重新定时的演示，CTR将六个双手……（摘要原文在此处截断）

    arXiv:2610.26507v3 Announce Type: replace-cross  Abstract: A bimanual demonstration specifies both what the robot should do and one particular schedule for when each arm should act. Standard imitation learning does not distinguish task-required cross-arm constraints from incidental scheduling choices, and may therefore exploit opposite-arm progress as a shortcut cue, creating spurious cross-arm coupling even where relative timing is irrelevant to the current task phase. We introduce Constraint-preserving Temporal Recombination (CTR), a training-time data augmentation method that preserves recorded arm-local sensorimotor content while retiming the corresponding segments to realize admissible schedules that respect task-required cross-arm constraints. We use CTR to train Diffusion Policy, Action Chunking with Transformers, and $\pi_{0.5}$, and evaluate them on four simulated and four real-robot tasks. Relative to the unretimed demonstrations, CTR raises the mean success rate over six bim
    
[^313]: 基于注意力机制的串扰架构的电机复合故障诊断

    Motor compound fault diagnosis using an attention-based cross-talk architecture

    [https://arxiv.org/abs/2610.25893](https://arxiv.org/abs/2610.25893)

    本文提出一种基于注意力机制的串扰架构，结合残差神经时频降维器，克服传统多任务学习共享主干架构因故障特征分布于不同时频区域而导致的负迁移问题，实现电机多故障组件及其严重程度的复合故障诊断。

    

    随着物理人工智能越来越依赖传感技术来理解物理系统，工业机械的可靠状态监测变得日益重要。电机在工业系统中无处不在，而系统复杂性的不断提高增加了多种故障同时发生的可能性。因此，能够识别多个故障组件及其严重程度的复合故障诊断需求日益增长。由于不同故障组件共同作用于同一振动信号，其严重程度分类可以被表述为相关任务，这使得多任务学习（MTL）适合用于挖掘共享信息。然而，传统的共享主干架构迫使各任务共享同一表示，由于不同故障组件的特征体现在不同的时频区域，这可能引发负迁移。为解决这一问题，本研究提出了一种带有时频通道……的残差神经降维器（原文摘要在此处被截断）

    arXiv:2610.25893v2 Announce Type: replace  Abstract: As physical AI increasingly relies on sensing to understand physical systems, reliable condition monitoring of industrial machinery has become more important. Motors are ubiquitous in industrial systems, and increasing system complexity raises the likelihood of simultaneous faults. Accordingly, compound fault diagnosis that identifies multiple fault components and their severities is increasingly required. Because different fault components jointly affect the same vibration signal, their severity classification can be formulated as related tasks, making multi-task learning (MTL) suitable for exploiting shared information. However, conventional shared-trunk architectures force tasks to share a common representation, potentially causing negative transfer because fault components are characterized by different time-frequency regions. To address this issue, this study proposes a Residual Neural Dimension Reductor with Time-Frequency Chan
    
[^314]: SWIFT：通过目标外推实现自引导的弱到强扩散模型

    SWIFT: Self-guided Weak-to-strong dIFfusion models via Target extrapolation

    [https://arxiv.org/abs/2610.25844](https://arxiv.org/abs/2610.25844)

    SWIFT利用冻结的弱去噪器作为自引导信号，通过将回归目标外推来放大拟合不足的成分，从而在不增加推理开销的前提下改进强扩散模型的训练质量。

    

    训练高质量扩散模型的计算成本很高，而推理时引导通常会进一步增加采样开销。在这项工作中，我们提出了Swift，一种简单而有效的自引导训练方法，它利用冻结的弱去噪器来改进更强的模型，且不增加推理开销。对于每个带噪输入，Swift将干净的回归目标从弱去噪器的预测方向向外推，从而放大仍处于拟合不足状态的成分。弱引导器可以是早期训练的检查点，在主模型训练期间无需反向传播，训练结束后即可丢弃。所得模型保留了原始采样器，并支持条件与无条件生成，无需标签丢弃或无条件分支。我们通过RKHS（再生核希尔伯特空间）中有限时间总体梯度流的谱分析来解释这一机制。在使用早期停止的弱引导器的情况下，我们证明了存在一个非空的外推范围（摘要在此处截断）。

    arXiv:2610.25844v2 Announce Type: replace-cross  Abstract: Training high-quality diffusion models is computationally expensive, and inference-time guidance often adds further sampling cost. In this work, we introduce Swift, a simple yet effective self-guided training method that uses a frozen weak denoiser to improve a stronger model without adding inference overhead. For each noisy input, Swift extrapolates the clean regression target away from the weak denoiser's prediction, amplifying components that remain underfit. The weak guide can be an early training checkpoint, requires no backpropagation during main-model training, and is discarded afterward. The resulting model retains the original sampler and supports both conditional and unconditional generation without label dropout or an unconditional branch. We explain this mechanism through a spectral analysis of finite-time population gradient flow in an RKHS. With an early-stopped weak guide, we prove that a nonempty range of extrap
    
[^315]: 面向少步生成模型的噪声空间奖励对齐

    Noise-Space Reward Alignment for Few-Step Generative Models

    [https://arxiv.org/abs/2610.21125](https://arxiv.org/abs/2610.21125)

    提出噪声策略优化（NPO），通过在生成器初始噪声空间上学习摊销流策略、将噪声分布向奖励倾斜，从而在保持少步生成效率优势的同时解决少步生成模型的奖励对齐问题。

    

    少步生成模型能够在一至数次评估中生成高质量样本。然而，将这些模型引导至期望的属性仍然十分困难，尤其是在仅有黑盒奖励评估可用的情况下。虽然可以将为迭代式扩散模型和基于流的模型开发的方法（如直接强化学习微调或测试时扩展）应用于此，但我们发现这两种方法都不能很好地迁移到少步场景：直接微调存在严重的奖励过优化问题，而测试时扩展则牺牲了少步生成的效率优势。我们提出噪声策略优化，明确针对少步生成模型的奖励对齐问题。其核心思想是在生成器的初始噪声空间上学习一个摊销流策略。训练得到的策略将高斯噪声传输至一个偏向奖励的噪声分布，该分布经过冻结生成器的前推映射后恰好对应奖励对齐的样本分布。

    arXiv:2610.21125v1 Announce Type: new  Abstract: Few-step generative models produce high-quality samples in one or a few evaluations. However, steering them toward desired properties remains difficult, especially when only black-box reward evaluations are available. While one could apply approaches developed for iterative diffusion and flow-based models, such as direct RL fine-tuning or test-time scaling, we find that neither transfers well to the few-step regime: direct fine-tuning suffers from severe reward over-optimization, and test-time scaling sacrifices the efficiency advantage of few-step generation. We propose Noise Policy Optimization (NPO), which explicitly targets the alignment problem for few-step generative models. The key idea is to learn an amortized flow policy over the initial noise space of the generator. The trained policy transports Gaussian noise to a reward-tilted noise distribution, whose pushforward distribution through the frozen generator is exactly the rewar
    
[^316]: 通过连续流语言模型反向传播验证器奖励

    Backpropagating Verifier Rewards Through Continuous Flow Language Models

    [https://arxiv.org/abs/2610.19080](https://arxiv.org/abs/2610.19080)

    提出了一种面向连续流语言模型的强化学习后训练框架，通过引入估计中间词元嵌入价值的评论家网络，绕过不可微的解码步骤，实现验证器奖励沿连续动作的路径梯度反向传播，从而以更低方差提升模型推理能力。

    

    强化学习（RL）已显著提升了自回归和离散扩散语言模型的推理能力。生成连续词元嵌入的语言模型正成为一种强有力的替代方案，但针对这类模型的强化学习后训练研究仍然不足。我们提出了一个针对连续流语言模型的后训练框架。这类模型在多个步骤中对词元嵌入进行去噪，并仅在最后一步将其解码为离散词元。为了获得路径梯度——即通过连续动作进行反向传播且方差远低于REINFORCE的梯度——我们引入了一个评论家（critic）网络来估计中间词元嵌入的价值，从而绕过不可微的解码步骤。评论家还必须在策略变化时跟踪价值函数的变化；为此，我们设计了一个能够从每个词元表示预测价值的评论家网络，以改进策略优化。在四个推理任务上的实验表明……（摘要被截断）

    arXiv:2610.19080v1 Announce Type: new  Abstract: Reinforcement learning (RL) has substantially improved the reasoning of autoregressive and discrete-diffusion language models. Language models that generate continuous token embeddings are emerging as a strong alternative, but RL post-training for them remains understudied. We propose \method{}, a post-training framework for continuous flow language models. Such a model denoises token embeddings over multiple steps and decodes them into discrete tokens only at the last step. To obtain pathwise gradients, which backpropagate through continuous actions and have much lower variance than REINFORCE, we introduce a critic that estimates the value of intermediate token embeddings, bypassing the non-differentiable decoding step. The critic must also keep track of the value function as the policy changes; to this end, we design a critic that predicts a value from every token representation and improves policy optimization. Across four reasoning t
    
[^317]: 基于强化学习将大语言模型解释校准至人类决策

    Calibrating LLM Explanations to Human Decisions with Reinforcement Learning

    [https://arxiv.org/abs/2610.17306](https://arxiv.org/abs/2610.17306)

    本文提出HD-RL强化学习框架，通过校准人类决策模拟器并结合代理奖励模型来优化LLM生成的解释，使其真正提升人类在AI文本检测等任务中的决策质量，而非仅仅优化模型自身性能或人类偏好。

    

    LLM输出的解释被认为是使模型行为清晰可理解的重要方式，能够帮助人类用户在下游任务中做出良好的决策。然而，现有的默认训练方法在改进解释时，针对的是模型的任务性能或人类偏好，而非人类的决策质量。为了弥合这一差距，我们提出了HD-RL，一个用于优化LLM解释以支持人类决策的强化学习框架。我们的方法基于观察到的人类决策数据校准一个人类决策模拟器，并通过代理奖励模型来优化LLM，使其生成能帮助人们做出良好决策的解释。我们主要将该框架应用于AI生成文本检测。在初始数据收集阶段，我们观察到，虽然LLM本身具有强大的自主检测能力，但它们为用户生成的解释却只能带来接近随机水平的人类判断准确率（51.3%）。通过将HD-RL框架应用于开源模型……（摘要在此处截断）

    arXiv:2610.17306v3 Announce Type: replace-cross  Abstract: Explanations of LLM outputs are considered an important way to make model behavior legible, helping human users make good decisions on downstream tasks. However, default training approaches for improving explanations target model task performance or human preference rather than human decision quality. To bridge this gap, we introduce HD-RL, a reinforcement learning framework for optimizing LLM explanations for human decision making. Our approach calibrates a human decision simulator on observed human decisions, applying a proxy reward model to optimize the LLM to generate explanations that help people to make good decisions. We apply this framework mainly to AI-generated text detection. In our initial data collection phase, we observed that while LLMs possess strong autonomous detection capabilities, the explanations they generate for users yield near-random human accuracy (51.3\%). By applying the HD-RL framework to the open-s
    
[^318]: PPG-Bench：一个面向PPG基础模型的统一基准测试

    PPG-Bench: A Unified Benchmark for PPG Foundation Models

    [https://arxiv.org/abs/2610.13435](https://arxiv.org/abs/2610.13435)

    PPG-Bench是一个统一的开源基准测试，在九个数据集和26个任务上，通过四种下游评估模式对五个PPG基础模型进行了系统、公平的比较。

    

    光电容积脉搏波（PPG）正越来越多地被可穿戴设备和临床设备大规模记录，并且已开发出越来越多的PPG基础模型（FMs），用于为各种下游任务计算可复用的表征。然而这些模型难以相互比较：不同的评估使用不同的数据集、任务定义、预处理方法、下游模型头、超参数调整和基线。我们提出了PPG-Bench，一个统一的开源基准测试，评估了五个公开的PPG基础模型，涵盖九个开放获取数据集和26个任务，涉及心血管状态估计、活动、睡眠、疾病筛查和身份识别。我们在四种适应性递增的下游评估模式（线性探测、随机森林、冻结MLP探测和端到端微调）下对模型进行评估，并采用针对各模型优化的超参数调节和受试者分离的交叉验证。我们还将其与三种对照进行了比较：随机/常数基线，以及……

    arXiv:2610.13435v1 Announce Type: new  Abstract: Photoplethysmography (PPG) is increasingly recorded by wearable and clinical devices at enormous scale, and a growing number of PPG foundation models (FMs) have been developed to compute reusable representations for various downstream tasks. These models are difficult to compare: different evaluations use different datasets, task definitions, preprocessing, downstream heads, hyperparameter tuning, and baselines. We present PPG-Bench, a unifying open-source benchmark evaluating five public PPG FMs across nine open-access datasets and 26 tasks spanning cardiovascular state estimation, activity, sleep, screening, and identification. We evaluate models under four downstream regimes of increasing adaptability (linear probing, random forests, frozen MLP probes, and end-to-end finetuning), with model-specific hyperparameter optimization and subject-disjoint cross-validation. We also evaluate against three controls: random/constant baseline, a d
    
[^319]: DiffusionART：高效、稳定且可扩展的扩散模型强化方法

    DiffusionART: Efficient, Stable and Scalable Reinforcement of Diffusion Models

    [https://arxiv.org/abs/2610.12572](https://arxiv.org/abs/2610.12572)

    DiffusionART 通过将每个提示词的奖励聚合为共享的奖励提升方向以在构造上消除前向-反向一致性力，并结合信任域掩码的二次更新实现无需 EMA 调参的漂移自适应恢复，从而实现扩散模型在线强化学习的高效、稳定与可扩展。

    

    在线强化学习（RL）利用黑盒奖励对扩散模型进行微调，但诸如 Flow-GRPO 这类反向过程方法的效率受限于糟糕的信用分配，而诸如 DiffusionNFT 这类前向过程方法虽然高效，但在缺乏精心调整的指数移动平均（EMA）离线策略训练时并不稳定。我们证明了 NFT 风格的目标函数中包含一种隐藏的前向-反向一致性力，联合的正负样本训练只能部分抵消这种力，并且 EMA 是通过恢复机制而非离线策略采样来稳定训练的。我们提出了 DiffusionART（基于聚合优先奖励倾斜的扩散模型强化），该方法将每个提示词的奖励聚合为一个共享的奖励提升方向并作用于反向过程状态，从而在构造上消除一致性力，同时增加一个由信任域掩码控制的第二次更新，实现无需 EMA 调参的漂移自适应恢复。该方法不需要可微分奖励……

    arXiv:2610.12572v1 Announce Type: new  Abstract: Online reinforcement learning (RL) fine-tunes diffusion models with black-box rewards, but reverse-process methods such as Flow-GRPO are limited in efficiency by poor credit assignment, while forward-process methods such as DiffusionNFT are efficient yet unstable without carefully tuned exponential-moving-average (EMA) off-policy training. We show that NFT-style objectives contain a hidden forward--reverse consistency force that joint positive--negative training cancels only partially, and that EMA stabilizes training through restoration rather than off-policy rollouts. We introduce DiffusionART (Diffusion Reinforcement with Aggregation-First Reward Tilting), which aggregates each prompt's rewards into a shared reward-improving direction for reverse-process states, removing the consistency force by construction, and adds a trust-region-masked second update for drift-adaptive restoration without EMA tuning. It requires no differentiable r
    
[^320]: MotherTree：在合成数据上进行元学习以改进决策树训练

    MotherTree: Meta-learning on synthetic data improves decision tree training

    [https://arxiv.org/abs/2610.10832](https://arxiv.org/abs/2610.10832)

    提出了MotherTree，一个通过合成先验元学习决策树归纳的表格Transformer，无需参考树监督即可在单次前向传播中输出与经典训练形式相同、可独立审计部署的轴对齐决策树。

    

    传统的决策树算法能够生成有效且透明的模型，这些模型可以独立于训练数据进行审计、传达和部署，但需要对每个新任务从零开始学习。相比之下，表格基础模型证明了从合成先验分布进行元学习，能够对之前未见过的任务实现强大的上下文内预测，尤其是在小样本场景下。然而，这种方法无法产生可以单独检查的独立模型。我们提出了MotherTree，这是一个元学习决策树归纳的表格Transformer：给定一个新任务的训练集，它在单次前向传播中输出一个硬性的、轴对齐的决策树，其形式与经典方法训练的树等价。MotherTree使用随机梯度下降在合成先验上进行预训练，无需参考树作为监督信号。在控制了样本规模的既有基准测试上，……

    arXiv:2610.10832v1 Announce Type: new  Abstract: Conventional decision tree algorithms produce effective, transparent models that can be audited, communicated, and deployed independently of the training data, but require learning every new task from scratch. In contrast, tabular foundation models demonstrate that meta-learning from a synthetic prior distribution enables strong in-context prediction for previously unseen tasks, especially in small-sample regimes. However, this approach does not produce a standalone model that can be inspected in isolation. We introduce MotherTree, a tabular transformer that meta-learns decision tree induction: given a training set for a new task, it outputs a hard, axis-aligned decision tree, equivalent in form to classically trained trees, in a single forward pass. MotherTree is pre-trained on a synthetic prior using stochastic gradient descent without requiring reference trees for supervision. On established benchmarks with controlled sample size, the
    
[^321]: 用于多维序列建模的Tucker瓶颈注意力

    Tucker Bottleneck Attention for Multi-Dimensional Sequence Modeling

    [https://arxiv.org/abs/2610.09090](https://arxiv.org/abs/2610.09090)

    提出Tucker瓶颈注意力，通过将隐藏张量投影到紧凑的Tucker核心上进行注意力计算，利用低秩张量结构实现亚二次方复杂度的全局token混合，在视频预测和天气预报任务中显著降低误差和计算成本。

    

    自注意力机制的二次方计算成本限制了其对来自多维数据的长序列的可扩展性。我们提出了Tucker瓶颈注意力，该方法利用低秩张量结构实现高效的全局token混合。TuBA将隐藏张量投影为紧凑的Tucker核心，在核心上执行多头自注意力和线性投影，并将更新写回环境空间，从而实现亚二次方计算。其自回归扩展将核心内的双向交互与核心间的因果注意力相结合。在视频预测和全球天气预报任务上，TuBA相比标准注意力、高效注意力及任务特定模型取得了更优的精度-效率权衡。与标准自注意力相比，TuBA在视频预测任务中将误差和计算量分别降低了24.7%和66.6%，在自回归天气预报任务中分别降低了37.1%和85.1%，加速比最高可达4.27倍。

    arXiv:2610.09090v1 Announce Type: new  Abstract: The quadratic cost of self-attention limits scalability to long sequences from multidimensional data. We introduce Tucker bottleneck attention (TuBA), which exploits low-rank tensor structure for efficient global token mixing. TuBA projects hidden tensors into compact Tucker cores, performs multi-head self-attention and linear projections on the cores, and writes updates back to the ambient space, enabling subquadratic computation. Its autoregressive extension combines bidirectional interactions within cores with causal attention across cores. On video prediction and global weather forecasting, TuBA achieves favorable accuracy-efficiency trade-offs over standard and efficient attention and task-specific models. Compared to standard self-attention, TuBA reduces error and computation by up to 24.7% and 66.6% for video prediction and 37.1% and 85.1% for autoregressive weather forecasting, with speedups up to 4.27 times. Low-rank Tucker core
    
[^322]: 多臂老虎机的纳什社会福利：轨迹级期望与高概率遗憾

    Nash Social Welfare for Multi Armed Bandits: Trajectory-wise Expected and High Probability Regret

    [https://arxiv.org/abs/2610.07737](https://arxiv.org/abs/2610.07737)

    该论文提出了一种新的“轨迹级纳什遗憾”度量，通过先对完整奖励样本路径取几何平均再求期望，弥补了现有度量忽略各轮奖励联合分布的缺陷，并借助詹森不等式证明其严格强于原有度量，从而更忠实地体现纳什社会福利的公平性目标。

    

    我们研究在纳什社会福利（NSW）目标下的公平多臂老虎机问题，该目标通过累积奖励的几何平均来衡量性能。现有工作将纳什遗憾定义为 $\mathrm{NR}_T = \mu^\star - (\prod_{t=1}^T \mathbb{E}\mu_{I_t})^{1/T}$，其中 $\mu_{I_t}$ 是推荐臂 $I_t$ 的平均奖励，$T$ 是时间范围。由于该定义将几何平均应用于每轮的边际期望，忽略了各轮奖励之间的联合分布，未能在轨迹层面体现NSW的公平性动机。我们提出轨迹级纳什遗憾 $\widetilde{\mathrm{NR}}_T = \mu^\star - \mathbb{E}[(\prod_{t=1}^T \mu_{I_t})^{1/T}]$，它在取期望之前先对完整样本路径计算几何平均，从而更忠实地刻画NSW的公平性。根据詹森不等式，$\widetilde{\mathrm{NR}}_T \geq \mathrm{NR}_T$，这使其成为一个严格更强的度量指标。我们还引入了（摘要在此处截断）

    arXiv:2610.07737v1 Announce Type: cross  Abstract: We study fair multi-armed bandits under the Nash Social Welfare (NSW) objective, which measures performance via the geometric mean of accumulated rewards. Existing work defines Nash regret as $\mathrm{NR}_T = \mu^\star - (\prod_{t=1}^T \mathbb{E}\mu_{I_t})^{1/T}$, where $\mu_{I_t}$ is the mean reward of the recommended arm $I_t$ and $T$ is the horizon. Since it applies the geometric mean to per-round marginal expectations, it ignores the joint distribution of rewards across rounds, leaving the NSW fairness motivation unaddressed at the trajectory level. We propose \emph{trajectory-wise Nash regret} $\widetilde{\mathrm{NR}}_T = \mu^\star - \mathbb{E}[(\prod_{t=1}^T \mu_{I_t})^{1/T}]$, which computes the geometric mean over complete sample paths before taking expectations, capturing NSW fairness more faithfully. By Jensen's inequality, $\widetilde{\mathrm{NR}}_T \geq \mathrm{NR}_T$, making it a strictly stronger metric. We also introduce
    
[^323]: 预测驱动的神经架构搜索

    Prediction-powered Neural Architecture Search

    [https://arxiv.org/abs/2610.01317](https://arxiv.org/abs/2610.01317)

    PPNAS 提出了一种基于预测驱动推断的神经架构搜索新方法，将少量真实性能标签与大量零成本代理信息融合，利用序数信息构建成对排序监督并消除系统性偏差，从而显著提升架构性能预测的效果。

    

    神经架构搜索（NAS）中候选架构的评估面临一个固有的权衡：一方面，由于训练和评估架构的成本高昂，可靠的性能标签数量有限；另一方面，零成本代理在更大规模上计算成本低廉，但可能含有噪声。然而，如何有效结合这两种监督来源仍不明确。本文提出了 PPNAS，一种用于 NAS 的新型预测驱动推断（PPI）方法。PPNAS 融合了（1）一小部分具有真实观测性能标签的架构和（2）大量具有零成本代理信息的架构。为了结合这两种监督来源，PPNAS 利用零成本代理提供的序数信息来构建额外的成对排序监督，同时利用预测驱动推断对基于零成本代理的排序与真实性能排序之间的系统性偏差进行去偏。我们在端到端的基于预测器的 NAS 中对 PPNAS 进行了评估，它实现了最先进的……（原文摘要在此处截断）

    arXiv:2610.01317v1 Announce Type: new  Abstract: Evaluating candidate architectures in neural architecture search (NAS) faces an inherent trade-off: on the one hand, reliable performance labels are limited because training and evaluating architectures is costly; on the other hand, zero-cost proxies (ZCPs) are cheap to compute at large scale but can be noisy. Yet, how to effectively combine these two sources of supervision remains unclear. In this paper, we propose PPNAS, a novel prediction-powered inference (PPI) approach for NAS. PPNAS fuses (1) a small set of architectures with observed performance labels and (2) a large set of architectures with ZCP information. To combine these two sources of supervision, PPNAS exploits the ordinal information provided by ZCPs to construct additional pairwise ranking supervision, while PPI debiases systematic discrepancies between ZCP-based and true performance rankings. We evaluate PPNAS in end-to-end predictor-based NAS, where it achieves state-o
    
[^324]: 基于裁剪感知目标条件化的差分隐私扩散模型能源时间序列插补

    Energy Time-Series Imputation with Differentially Private Diffusion Models via Clipping-Aware Objective Conditioning

    [https://arxiv.org/abs/2610.00209](https://arxiv.org/abs/2610.00209)

    该论文提出了一种时间步感知的目标条件化方法，通过采用 v-预测替代标准 ε-预测来降低低信噪比时间步下的大梯度裁剪问题，从而提升差分隐私扩散模型在能源时间序列缺失值插补中的性能。

    

    可靠的缺失测量值恢复对于能源时间序列系统的监测与分析至关重要，因为细粒度的测量数据可能包含敏感的时间信息。使用差分隐私随机梯度下降（DP-SGD）训练的扩散模型为隐私敏感的能源时间序列插补提供了一个有前景的框架。在余弦扩散调度下，后期时间步对应于低信噪比（SNR）条件，此时标准的 ε-预测会产生较大的裁剪前梯度。这类梯度更容易被裁剪，从而减少被保留的优化信号。人工智能（AI）方面的贡献在于将这种目标-裁剪交互表述为固定阈值 DP-SGD 下的目标优化问题，并为基于扩散的能源时间序列插补开发了时间步感知的目标条件化方法。该方法采用 v-预测来（摘要在此处截断）

    arXiv:2610.00209v1 Announce Type: new  Abstract: Reliable recovery of missing measurements is important for monitoring and analysis in energy time-series systems, where fine-grained measurements may contain sensitive temporal information. Diffusion models trained with differentially private stochastic gradient descent (DP-SGD) provide a promising framework for privacy-sensitive energy time-series imputation. Under cosine diffusion schedules, late timesteps correspond to low signal-to-noise ratio (SNR) conditions, where standard $\varepsilon$-prediction can induce large pre-clipping gradients. Such gradients are more likely to be clipped, reducing the retained optimization signal. The artificial intelligence (AI) contribution lies in formulating this objective--clipping interaction as an objective optimization problem under fixed-threshold DP-SGD and developing timestep-aware objective conditioning for diffusion-based energy time-series imputation. The method adopts $v$-prediction to mi
    
[^325]: 不变原子：语言模型表示中局部语义几何的稀疏坐标

    Invariant Atoms: Sparse Coordinates of Local Semantic Geometry in Language Model Representations

    [https://arxiv.org/abs/2609.36451](https://arxiv.org/abs/2609.36451)

    该论文提出“不变原子”假设，发现语言模型表示中的局部语义变化可以用一组在保持语义的变换下保持稳定的稀疏方向坐标来刻画，这些原子具有语义-干扰分离特性，并可对模型预测产生因果影响。

    

    大型语言模型在措辞、风格和句法发生显著变化时往往仍能保留语义，而微小的语义编辑却能系统地改变其隐藏表示。这表明语义变化可能沿着重复出现的局部方向进行组织。我们提出不变原子假设：局部语义运动存在一组偏好的稀疏坐标，这些坐标所对应的方向在保持语义不变的变换下保持稳定。我们学习一个共享的语义框架和稀疏坐标，用于重建语义位移同时抑制干扰变化，并通过依赖于锚点的对角调制来调整原子强度，而无需针对每个样本的旋转。实验表明，这些原子表现出强烈的语义-干扰分离、稀疏重建、可复现的方向以及对模型预测的因果影响。所学到的几何结构能够泛化到未见过的语义邻域和干扰族。

    arXiv:2609.36451v1 Announce Type: cross  Abstract: Large language models often preserve meaning despite substantial changes in wording, style, and syntax, while small semantic edits can systematically alter their hidden representations. This suggests that semantic variation may be organized along recurring local directions. We propose the Invariant Atom Hypothesis: local semantic motion admits preferred sparse coordinates along directions that remain stable under meaning-preserving transformations. We learn a shared semantic frame and sparse coordinates that reconstruct semantic displacements while suppressing nuisance variation, with anchor-dependent diagonal modulation adjusting atom strengths without sample-specific rotations. Empirically, the atoms exhibit strong semantic--nuisance separation, sparse reconstruction, reproducible directions, and causal effects on model predictions. The learned geometry generalizes to unseen semantic neighborhoods and nuisance families, while local r
    
[^326]: FLOORA：面向建筑设计的、与人类偏好对齐的领域专用语言模型

    FLOORA: A Human-Aligned Domain-Specific Language Model for Architectural Design

    [https://arxiv.org/abs/2609.36064](https://arxiv.org/abs/2609.36064)

    FLOORA是一个仅0.6B参数的建筑布局生成领域专用语言模型，通过令牌高效的DSL设计、领域专用预训练、监督微调以及结合人类偏好与可验证奖励的强化学习，在真实与合成建筑布局生成任务上大幅超越规模大得多的通用前沿模型。

    

    基础模型是强大的生成器，但许多工程领域需要通用系统难以妥善处理的结构化表示。我们提出了FLOORA（基于强化学习对齐的楼层布局优化），这是一系列用于建筑布局生成的小型领域专用语言（DSL）模型。通过专用数据和对齐技术，我们的0.6B参数模型超越了规模大得多的前沿模型，在分布外的真实建筑上实现了高达92.0%的VLM（视觉语言模型）评判胜率，在合成建筑上达到96.0%。人类评估进一步证实了这些结果，FLOORA在89.3%的评估中被选为最佳模型。FLOORA结合了令牌高效的DSL、自定义分词器、领域专用预训练、监督微调（SFT）以及结合学习的人类偏好奖励与可验证奖励的强化学习（RL）。这一流程提升了建筑与几何的合理性，并得到了大量实证评估的支持。

    arXiv:2609.36064v1 Announce Type: cross  Abstract: Foundation models are powerful generators, but many engineering domains require structured representations that general-purpose systems handle poorly. We introduce FLOORA (Floor Layout Optimization with RL Alignment), a family of small domain-specific language (DSL) models for architectural layout generation. With specialized data and alignment, our 0.6B model outperforms much larger frontier models, achieving VLM judge win rates up to 92.0% on out-of-distribution real-world buildings and 96.0% on synthetic buildings. Human evaluations further corroborate these results, with FLOORA selected as the best model in 89.3% of evaluations. FLOORA combines a token-efficient DSL, custom tokenization, domain-specific pretraining, supervised fine-tuning (SFT), and reinforcement learning (RL) with learned human-preference and verifiable rewards. This pipeline improves architectural and geometric validity, supported by extensive empirical evaluatio
    
[^327]: Tetra：以每参数2.7比特部署Leech格量化的大语言模型

    Tetra: Serving Leech-Lattice Quantized LLMs at 2.7 Bits per Parameter

    [https://arxiv.org/abs/2609.35465](https://arxiv.org/abs/2609.35465)

    Tetra通过在Leech格上设计基于Golay码64状态网格图的新码本和高效解码内核，将每权重读取量从4.804比特降至2.148比特，实现了整模型每参数约2.7比特的高质量大语言模型量化部署。

    

    Leech格量化在每权重2比特的情况下能提供良好的模型质量，但其码本包含超过10^14个点，数量太多而无法用查找表实现。我们之前的内核在加载时展开码字，为2比特的代码需从GPU内存读取每权重4.804比特。我们提出Tetra，这是同一格上的一个新码本。一个24权重的块仍然占用48比特，其中大部分用于索引Golay码的64状态网格图和一个共享的16 KiB表。内核在矩阵向量乘积内部通过六次表加载和两次小型查找解码一个块，每权重仅读取2.148比特。对于完整模型，我们为每个矩阵行重新训练一个缩放因子，将损失最大的矩阵存储为4比特整数，并用4比特嵌入表来补偿其开销。我们的Qwen3-4B、8B和14B模型文件在整个模型上分别保持每参数2.73、2.70和2.73比特。它们在完整MMLU测试集上的得分分别为63.37、69.58和75.66，比4比特AWQ低4.76、4.21和2.46分。

    arXiv:2609.35465v2 Announce Type: replace  Abstract: Leech-lattice quantization gives good quality at two bits per weight, but its codebooks hold more than 10^14 points, too many for a lookup table. Our earlier kernel expanded the codes at load time and read 4.804 bits per weight from GPU memory for 2 bits of code. We present Tetra, a new codebook on the same lattice. A 24-weight block still takes 48 bits, most of which index a 64-state trellis of the Golay code and one shared 16 KiB table. The kernel decodes a block with six table loads and two small lookups inside the matrix-vector product, and reads 2.148 bits per weight. For full models, we retrain one scale per matrix row, store the matrices that lose the most as 4-bit integers, and pay for them with 4-bit embedding tables. Our Qwen3-4B, 8B and 14B files hold 2.73, 2.70 and 2.73 bits per parameter over the whole model. They score 63.37, 69.58 and 75.66 on the full MMLU test set, 4.76, 4.21 and 2.46 points below 4-bit AWQ at 5.3 to
    
[^328]: 大语言模型是通用异步智能体

    LLMs are General Asynchronous Agents

    [https://arxiv.org/abs/2609.35427](https://arxiv.org/abs/2609.35427)

    该论文提出了一个通用异步LLM框架，通过允许定义具有重叠内存状态的推理协程，使Qwen 3.x等大语言模型无需任务专用架构即可作为异步智能体处理流式视频理解、游戏和监控等并发任务。

    

    现代大语言模型作为自主智能体的能力日益增强，但它们遵循顺序式的交互循环：读取、思考、回复或调用工具，然后重复。然而，许多现实世界的应用场景并非顺序性的：语音助手、具身智能体和监控系统在思考或执行其他任务的同时会接收新的输入。现代大语言模型通过专用架构来应对这一挑战，例如用于语音交互和视频流的专用架构、用于机器人控制的VLA（视觉-语言-动作模型）、用于API调用的异步工具调用等。在这项工作中，我们从各种不同的异步任务出发，泛化出能够适应不同类型并发性的通用异步智能体。为实现这一目标，我们开发了一个异步LLM框架，允许用户（或智能体自身）定义具有重叠内存状态的推理协程。我们展示了Qwen 3.x模型无需任务专用的设计即可在流式视频理解、电子游戏和监控等任务中实现异步操作。

    arXiv:2609.35427v2 Announce Type: replace-cross  Abstract: Modern LLMs are increasingly capable as autonomous agents, but they follow sequential interaction cycles: read, think, reply or call tools, repeat. Many real-world use cases are not sequential: voice assistants, embodied agents, and monitoring systems receive new inputs while they think or perform another task. Modern LLMs address this with specialized architectures for voice interaction and video streams, VLAs for robot control, asynchronous tool calling for API usage, and others. In this work, we generalize from different asynchronous tasks to general asynchronous agents that can adapt to different types of concurrency. To achieve this, we develop an asynchronous LLM framework that lets users (or the agents themselves) define inference coroutines with overlapping memory states. We showcase that Qwen 3.x models are capable of asynchronous operation for streaming video understanding, videogames, and monitoring, without task-spe
    
[^329]: 面向医学时间序列扩散模型的循环平稳相位条件化方法

    Cyclostationary Phase Conditioning for Medical Time Series Diffusion

    [https://arxiv.org/abs/2609.34965](https://arxiv.org/abs/2609.34965)

    该论文提出编码循环平稳性的两种归纳偏置（平移协变小波表示与逐样本相位条件化）、免训练的循环平稳性指数以及反向轨迹对偶耦合采样策略，显著提升了医学时间序列的扩散恢复效果，并将网络评估次数减少至原来的五分之一。

    

    许多生理时间序列，例如心脏和大脑记录，表现出循环平稳性：其统计特性随潜在的循环相位呈周期性变化。来自运动、接触不良和生理干扰的污染掩盖了诊断所需的形态学信息，因此信号恢复至关重要。现有的扩散方法仅以受损观测作为条件，必须隐式地学习循环结构。我们转而提出两种编码循环平稳性的归纳偏置：平移协变小波表示，以及从受损输入推断出的密集逐样本相位条件化。我们进一步引入一种无需训练的循环平稳性指数，用于量化相位结构，并预测相位条件化何时会有帮助。最后，我们提出反向轨迹的对偶耦合方法以降低采样方差，同时以五分之一的网络评估次数实现相当的性能。跨模态……

    arXiv:2609.34965v2 Announce Type: replace-cross  Abstract: Many physiological time series, such as cardiac and brain recordings, exhibit cyclostationarity: their statistics vary periodically with an underlying cycle phase. Corruption from motion, poor contact, and physiological interference obscures morphology needed for diagnosis, making signal restoration essential. Existing diffusion approaches condition on corrupted observations alone and must learn cyclic structure implicitly. We instead propose two inductive biases which encode cyclostationarity: a shift-covariant wavelet representation and dense per-sample phase conditioning inferred from the corrupted input. We further introduce a training-free cyclostationarity index that quantifies phase structure and predicts when phase conditioning will help. Finally, we propose antithetic coupling of reverse trajectories to reduce sampling variance while achieving comparable performance with fivefold fewer network evaluations. Across modal
    
[^330]: 编码智能体记忆后训练：通过强化学习释放预训练文件操作在长程任务中的记忆潜力

    Coding Agent Memory Post-training: Unlocking the Memory Potential of Pre-trained File Operations for Long-Horizon Tasks via Reinforcement Learning

    [https://arxiv.org/abs/2609.34422](https://arxiv.org/abs/2609.34422)

    该论文提出 CAMG 训练场套件，通过强化学习让智能体直接复用预训练中已掌握的文件操作能力作为记忆机制，而非从头学习专用记忆工具，从而显著提升智能体在长程任务中的记忆使用能力。

    

    语言模型智能体越来越多地处理交互历史超出模型活跃上下文的长程任务。近期的工作开始使用强化学习将记忆控制纳入策略之中，但通常依赖于在相对短程的领域特定训练环境中的预定义记忆工具。这种设置将学到的记忆行为与基础模型预训练范围之外、必须从头学习的环境特定接口绑定在一起，因此即使经过后训练，智能体在长程任务中仍难以有效使用记忆。为解决这些局限，我们提出了编码智能体记忆训练场，这是一套涵盖 Shop、Coding、DeepResearch 和 AutoResearch 的长程智能体强化学习环境套件。在每个环境的原生任务接口之外，CAMG 还提供了可执行的 shell 访问权限和一个在回合内持久保存的工作区，使智能体能够创建、修改、搜索并复用文件作为记忆。

    arXiv:2609.34422v2 Announce Type: replace-cross  Abstract: Language-model agents increasingly tackle long-horizon tasks whose interaction histories exceed the model's active context. Recent work has begun to use reinforcement learning to make memory control part of the policy, often relying on predefined memory tools within domain-specific training environments of relatively short horizons. This setup ties learned memory behavior to environment-specific interfaces that lie outside the base model's pre-training and must be learned from scratch, so even after post-training, agents struggle to use memory in long-horizon tasks. To address these limitations, we introduce Coding Agent Memory Gym (CAMG), a suite of long-horizon agentic-RL environments spanning Shop, Coding, DeepResearch, and AutoResearch. Alongside each environment's native task interface, CAMG provides executable shell access and an episode-persistent workspace, enabling agents to create, revise, search, and reuse files as m
    
[^331]: 一个序列，多种解码：CAGenMol-2 将药物设计重塑为掩码分子推断

    One Sequence, Many Decodings: CAGenMol-2 Recasts Drug Design as Masked Molecular Inference

    [https://arxiv.org/abs/2609.34301](https://arxiv.org/abs/2609.34301)

    CAGenMol-2 利用单一掩码扩散分子语言模型，通过控制推理时序列的观测与掩码区域，统一实现了性质预测、条件生成、基于结构的设计和局部优化等药物设计核心任务，无需任务专用架构或微调。

    

    药物设计涉及性质评估、条件生成、基于结构的设计和局部优化等多种能力，然而机器学习系统通常需要为每种任务使用各自独立的专用模型。我们提出 CAGenMol-2，这是一种掩码扩散分子语言模型，能够在单个封装序列中同时表示分子、连续标量性质和 3D 蛋白质口袋。在这个预训练接口中，下游操作由推理时哪些序列区域被观测或被掩码来决定，使得单一模型检查点即可完成性质预测、性质与口袋条件生成以及部分约束设计，而无需任务专用架构或对主干进行微调。我们进一步提出自适应片段优化，这是一种无梯度的“掩码-填充”搜索方法，可将掩码解码器转变为迭代式的局部分子优化器。在 CrossDocked2020 数据集上，AdaFO 提高了成功率……（原文摘要在此处被截断）

    arXiv:2609.34301v2 Announce Type: replace-cross  Abstract: Drug design couples property evaluation, conditional generation, structure-based design, and local optimization, yet machine learning systems typically address these capabilities with separate task-specific models. We introduce CAGenMol-2, a masked diffusion molecular language model that represents molecules, continuous scalar properties, and 3D protein pockets within a single wrapped sequence. Within this pretrained interface, downstream operations are selected by which sequence regions are observed or masked at inference, allowing one checkpoint to perform property prediction, property- and pocket-conditioned generation, and partial-constraint design without task-specific architectures or backbone fine-tuning. We further propose Adaptive Fragment Optimization (AdaFO), a gradient-free mask-and-refill search that turns the masked decoder into an iterative local molecular optimizer. On CrossDocked2020, AdaFO increases Success Ra
    
[^332]: 预注册的固态物理启发的LLM压缩测试：小语言模型尺度上的集群级阴性结果

    Pre-registered tests of solid-state-physics-inspired LLM compression: a cluster-level negative result at small-language-model scale

    [https://arxiv.org/abs/2609.34292](https://arxiv.org/abs/2609.34292)

    该论文通过预注册和统计门槛的严格验证流程，测试了五种固态物理启发的语言模型压缩方法，最终在小语言模型尺度上得出集群级阴性结论，大多数物理启发假设被实验证伪。

    

    我们报告了一项为期三个月的自主研究智能体程序，该程序在预训练语言模型上测试了五种受固态物理启发的压缩映射。所有预测在任何试点数据产生之前就已提交至git，并采用跨三个随机种子的3-sigma门槛来决定通过或搁置。共同的锚点假设是单粒子密度矩阵的面积律/Kohn近邻衰减，包含距离面（Wannier、紧束缚）和秩面（DMRG截断的MLP、Wilson-RG、张量列车嵌入）两个方面。Wilson-RG研究在第一阶段即被抢先否决，四个第三阶段试点中有三个被证伪。在注意力面上，在排除填充位置后，GPT-2-medium的注意力与距离的关系在16个中位层注意力头中的12个里最符合拉伸指数拟合，而紧束缚截断会导致困惑度增加96%；在Pythia-160M上，Wannier稀疏度0.054 ± 0.004与PCA、随机Haar和恒等基线无法区分。在秩面上，pe...（原文在此处截断）

    arXiv:2609.34292v2 Announce Type: replace-cross  Abstract: We report a three-month autonomous research-agent program that tested five solid-state-physics-inspired compression mappings on pretrained language models, with predictions committed to git before any pilot data and a 3-sigma gate across three seeds deciding pass or shelve. The common anchor, area-law / Kohn-nearsighted decay of the one-particle density matrix, has a distance face (Wannier, tight-binding) and a rank face (DMRG-truncated MLPs, Wilson-RG, tensor-train embeddings). The Wilson-RG study was pre-empted at Phase 1, and three of the four Phase-3 pilots were falsified. On the attention face, GPT-2-medium attention versus distance is best fit by a stretched exponential in 12 of 16 median-layer heads once padded positions are excluded, and a tight-binding cutoff costs +96% perplexity; on Pythia-160M the Wannier sparsity 0.054 +/- 0.004 is indistinguishable from PCA, random-Haar and identity baselines. On the rank face, pe
    
[^333]: 用于自编码器重建精炼的自重建动力学

    Self-Reconstruction Dynamics for Autoencoder Reconstruction Refinement

    [https://arxiv.org/abs/2609.32268](https://arxiv.org/abs/2609.32268)

    提出了SRD引导的重建精炼方法（SRD-RR），利用冻结自编码器反复重建产生的自重建动力学，从短轨迹中学习非线性潜空间校正，无需测试时逐样本优化即可平均提升PSNR 2.01 dB并恢复约45%的经验MSE差距。

    

    反复应用一个冻结的自编码器（AE）会使其重建质量不断下降——但由此产生的动态过程能否反过来帮助改进重建？我们证明，这种自重建动力学（SRD）能够为潜空间精炼提供样本特定的指导。我们提出了SRD引导的重建精炼方法（SRD-RR），该方法利用保持不变的解码器，从短轨迹中学习非线性潜空间校正，而无需针对每个样本进行测试时优化。我们引入了MSE恢复率（MSE-recov）这一指标，用以衡量相对于经验性解码器优化参考的重建增益。在六个数据集上，包含两次轨迹转移的SRD-RR平均将PSNR提升2.01 dB，并恢复了45.3%的经验MSE差距，优于线性潜空间校正方法。基于SRD派生伪目标训练的无x变体在无需原始图像监督的情况下恢复了40.7%。两种变体在所有六个数据集上均比单次推理基线提升了平均PSNR和LPIPS……

    arXiv:2609.32268v2 Announce Type: replace  Abstract: Repeatedly applying a frozen autoencoder (AE) can degrade its reconstructions---but can the resulting dynamics help improve them? We show that these Self-Reconstruction Dynamics (SRD) provide sample-specific guidance for latent refinement. We propose SRD-guided Reconstruction Refinement (SRD-RR), which learns nonlinear latent corrections from short trajectories using the unchanged decoder, without per-sample test-time optimization. We introduce the MSE recovery ratio (MSE-recov) to measure reconstruction gains relative to an empirical decoder-optimized reference. Across six datasets, SRD-RR with two trajectory transitions improves PSNR by 2.01 dB on average and recovers 45.3% of the empirical MSE gap, outperforming linear latent correction. An $x$-free variant trained on SRD-derived pseudo-targets recovers 40.7% without original-image supervision. Both variants improve mean PSNR and LPIPS over the one-shot baseline in all six higher-
    
[^334]: 无需学习停止而学会停止：自监督置信度训练提升推理效率

    Learning to Stop without Learning to Stop: Self-Supervised Confidence Training Improves Reasoning Efficiency

    [https://arxiv.org/abs/2609.31619](https://arxiv.org/abs/2609.31619)

    该论文发现，仅通过自监督方式训练模型在推理过程中间点预测自身置信度（损失函数中不含任何长度、效率或停止目标），就能让模型在推理时无需任何提前停止机制便自发提升推理效率。

    

    推理模型通常会生成非常长的推理轨迹，导致推理的计算成本很高。现有方法通常通过两种途径提升效率：一是在推理阶段引入提前停止机制，二是在训练过程中显式鼓励更短的推理，例如使用带长度惩罚的强化学习。我们证明，显著的效率提升可以来自另一种不同的监督信号：置信度。通过一种自监督流程，我们仅使用600个训练问题，对推理模型进行微调，使其在自身推理轨迹的中间点预测对答案的置信度。置信度仅被用作训练目标：损失函数中不包含任何关于推理长度、效率或停止的目标。在推理阶段，微调后的模型采用标准生成流程，无需置信度引导或提前停止机制。尽管如此，自监督……

    arXiv:2609.31619v1 Announce Type: new  Abstract: Reasoning models often generate very long reasoning traces, making inference computationally expensive. Existing approaches typically improve efficiency either through inference-time early-stopping mechanisms or by explicitly encouraging shorter reasoning during training, for example through reinforcement learning with length penalties. We show that substantial efficiency gains can instead emerge from a different kind of supervision: \textit{confidence}. Using a self-supervised procedure, we fine-tune reasoning models to predict their confidence in the answer at intermediate points along their own reasoning trajectories using only 600 training problems. Confidence is used only as a training target: the loss contains no objective for reasoning length, efficiency, or stopping. At inference, the fine-tuned models use the standard generation procedure, with no confidence elicitation or early-stopping mechanism. Despite this, self-supervised 
    
[^335]: 可加密性作为一种坐标选择：量子神经网络的深度一同态联邦学习

    Encryptability As a Coordinate Choice: Depth-One Homomorphic Federated Learning of Quantum Neural Networks

    [https://arxiv.org/abs/2609.30581](https://arxiv.org/abs/2609.30581)

    该论文发现通过将变分量子电路的权重表示在单位四元数（自旋）坐标系中，群复合恰好成为二次双线性运算，使得量子神经网络能够在深度一的同态加密联邦学习框架下高效训练，每个权重仅需一个乘法层级、联邦平均零开销，并完全消除昂贵的自举操作。

    

    加密训练依赖于保持服务器端更新的低次性。这一约束传统上排除了权重位于紧致李群中的模型（尤其是变分量子电路，其中每个可训练权重都是一个 SU(2) 旋转）。若用欧拉角或离散字母表来表示，这些更新呈现为超越函数，历史上需要付出令人望而却步的代价：每个门需要一次客户端-服务器往返，或每个权重需要超过 25,000 次运算。这种代价严格来说只是坐标选择的人为产物。在单位四元数（自旋）坐标图表中，群复合恰好是双线性的（二次，系数取值于 {-1,0,+1}）。因此，在任何分层同态方案中，加密旋转更新只需一个乘法层级，而联邦平均的代价为零，从而完全消除了自举操作。这一独立于具体实现的代数性质已在两个密码学后端上得到验证，仅引入 0.0……

    arXiv:2609.30581v1 Announce Type: cross  Abstract: Encrypted training relies on keeping server-side updates low-degree. This constraint traditionally excludes models whose weights inhabit a compact Lie group (notably variational quantum circuits, where every trainable weight is an $\mathrm{SU(2)}$ rotation). Expressed in Euler angles or discrete alphabets, these updates appear transcendental, historically demanding prohibitive costs: one client--server round per gate, or upwards of $25{,}000$ operations per weight. This penalty is strictly an artefact of coordinates. In the unit-quaternion (spin) chart, group composition is exactly bilinear (degree two, with coefficients in $\{-1,0,+1\}$). Consequently, encrypted rotation updates cost one multiplicative level and federated averaging costs zero in any levelled homomorphic scheme, completely eliminating bootstrapping. This implementation-independent algebraic property is confirmed across two cryptographic backends, introducing only $0.0$
    
[^336]: DEEPO：面向多模态大语言模型幻觉问题的双熵增强策略优化

    DEEPO: Dual-Entropy Enhanced Policy Optimization for Hallucination in MLLMs

    [https://arxiv.org/abs/2609.28570](https://arxiv.org/abs/2609.28570)

    该论文提出DEEPO方法，针对强化学习纠正链中的两个薄弱环节——高语义熵困难查询导致组相对优势归零、以及“自信但错误”的token梯度不可见——通过结合信号方差正则化与梯度预处理的双阶段增强来抑制多模态大语言模型的幻觉问题。

    

    强化学习（RL）被广泛用于提升多模态大语言模型（MLLMs）的推理能力，但其对幻觉问题的抑制效果并不稳定。我们将此归因于从奖励到参数更新的“纠正链”中的两个薄弱环节。在采样层面，困难查询——即那些具有高语义熵的查询——经常产生全体一致的错误样本组，使得组相对优势恰好在幻觉风险最高的地方坍缩为零。在优化层面，“自信但错误”的 token 对梯度不可见：分类策略的期望得分梯度范数会随其分布变尖锐而趋于消失，因此最需要纠正的预测反而获得最弱的更新。我们提出双熵增强策略优化（DEEPO），一种结合信号方差正则化与梯度预处理的双阶段增强方法：语义熵触发的专家前缀在高熵困难查询上注入有依据的后续内容……

    arXiv:2609.28570v1 Announce Type: new  Abstract: Reinforcement learning (RL) is widely used to sharpen reasoning in multimodal large language models (MLLMs), yet its effect on hallucination is uneven. We trace this to two weak points in the \emph{correction chain} from reward to parameter update. At the rollout level, hard queries---those with high semantic entropy---frequently produce unanimously wrong sample groups, collapsing the group-relative   advantage to zero exactly where hallucination risk is highest. At the optimization level, confident-but-wrong tokens are gradient-invisible: a categorical policy's expected score-gradient norm vanishes as its distribution sharpens, so the predictions that most need correction receive the weakest updates. We propose Dual-Entropy Enhanced Policy Optimization (DEEPO), a dual-stage enhancement combining signal   variance regularization with gradient preconditioning: semantic-entropy-triggered expert prefixes inject grounded continuations on hig
    
[^337]: 优化扩散大语言模型中的去噪轨迹：一种轻量级进化启发式方法

    Optimizing Denoising Trajectories in dLLMs: A Lightweight Evolutionary Heuristic Approach

    [https://arxiv.org/abs/2609.26052](https://arxiv.org/abs/2609.26052)

    该论文通过分析Transformer注意力模式，揭示了dLLM基于置信度的去噪调度器存在EOS溢出和近端偏差两种失效模式的根源（无效token获得过高注意力权重），并提出一种轻量级进化启发式方法，利用有效注意力分数优化去噪轨迹。

    

    扩散大语言模型近来成为传统自回归大语言模型的一种有前景的替代方案。通过利用双向注意力和并行解码，dLLM能够实现更高效的生成。然而，它们在推理时需要一个精心设计的去噪调度器（该调度器在训练阶段并不存在），其选择会显著影响生成质量。虽然基于置信度的启发式调度器已展现出强大的实证性能，但它们存在两个关键失效模式：EOS溢出和近端偏差。通过对Transformer注意力模式的深入分析，我们揭示了这些失效源于某些位置对无效token（如[MASK]和[EOS]）分配了不成比例的高注意力权重，从而产生误导性的置信度信号。基于这一洞察，实证证据表明有效的注意力分数可以提供互补的（信息）……

    arXiv:2609.26052v1 Announce Type: new  Abstract: Diffusion Large Language Models (dLLMs) have recently emerged as a promising alternative to conventional Auto-Regressive (AR) Large Language Models (LLMs). By leveraging bidirectional attention and parallel decoding, dLLMs enable more efficient generation. However, they require a carefully designed denoising scheduler at inference time (absent during training) whose choice significantly impacts generation quality. While confidence-based heuristic schedulers have shown strong empirical performance, they suffer from two critical failure modes: EOS Overflow and Proximal Bias. Through in-depth analysis of the Transformer's attention patterns, we reveal that these failures stem from certain positions assigning disproportionately high attention weights to invalid tokens (e.g., [MASK] and [EOS]), which produce misleading confidence signals. Building on this insight, empirical evidence shows that valid attention scores can provide complementary 
    
[^338]: RLVR²：基于可验证评分量规排序的强化学习

    RLVR$^{2}$: Reinforcement Learning with Verifiable Rubric-based Ranking

    [https://arxiv.org/abs/2609.23457](https://arxiv.org/abs/2609.23457)

    本文提出RLVR²，一种基于可验证评分量规排序的强化学习范式，用排序机制取代线性分数聚合，解决了多维度语义异质质量标准在RLVR训练中权衡不可靠的问题。

    

    基于可验证奖励的强化学习（RLVR）正在从具有明确定义正确性信号的任务（如数学和代码）扩展到由多维度评分量规指定的多方面质量要求。由于策略优化在每次 rollout 中只消耗一个标量，基于评分量规的流程必须将多个标准的得分聚合为标量奖励。这种聚合通常被视为简单的分数缩放，但它实际上隐式地决定了训练过程中各质量维度之间的权衡方式。目前主流的做法是对每个标准进行归一化后取线性组合，这隐含地假设了基数分数差异在各标准之间是可比的，并且某一标准上的收益可以补偿另一标准上的失败；当各标准在语义上异质时，这两种假设都不可靠。我们提出了基于可验证评分量规排序的强化学习（RLVR²），这是一种面向基于评分量规的 RLVR 的可验证排序范式。对于每个标准……

    arXiv:2609.23457v1 Announce Type: new  Abstract: Reinforcement Learning with Verifiable Rewards (RLVR) is expanding from tasks with well-defined correctness signals, such as mathematics and code, toward multifaceted quality requirements specified by multi-dimensional rubrics. Since policy optimization consumes one scalar per rollout, rubric-based pipelines must map multiple criterion scores into a scalar reward. This aggregation is often treated as score scaling, but it implicitly determines how quality dimensions trade off during training. The prevailing practice, normalizing each criterion and taking a linear combination, assumes that cardinal score differences are comparable across criteria and that gains on one criterion compensate for failures on another; both assumptions are unreliable when criteria are semantically heterogeneous. We propose Reinforcement Learning with Verifiable Rubric-based Ranking (RLVR$^2$), a verifiable ranking paradigm for rubric-based RLVR. For each criter
    
[^339]: CurvFlow-DTA：基于双图离散Ricci曲率流的药物-靶标亲和力预测

    CurvFlow-DTA: dual-graph discrete Ricci curvature flow for drug--target affinity prediction

    [https://arxiv.org/abs/2609.22862](https://arxiv.org/abs/2609.22862)

    CurvFlow-DTA通过在分子图和蛋白质残基接触图上同时应用加权Forman曲率流，并利用配对条件选择器与双分支Flow-GINE自适应读取不同流时间视界，实现了对图几何的配对自适应利用，从而改善药物-靶标亲和力预测，尤其在冷启动场景下表现突出。

    

    图神经网络被广泛用于药物-靶标亲和力（DTA）预测，而离散Ricci曲率近来已被用于刻画分子图的几何特性。现有的曲率感知DTA方法主要在药物图上使用静态曲率，而对蛋白质则主要采用基于序列的特征表示。这使得图几何的“配对自适应”利用仍未被充分探索，可能限制模型在与实际筛选相关的冷启动场景中对未见实体的适应能力。我们提出CurvFlow-DTA，用加权Forman曲率流取代单一的静态曲率表示，并同时应用于分子图和蛋白质残基-残基接触图。系统为每个实体预先计算一条与标签无关的曲率流轨迹，由配对条件选择器决定双分支Flow-GINE读取的流时间视界。冻结的ESM-2提供残基级表示和接触得分，用于构建蛋白质图。推断……

    arXiv:2609.22862v1 Announce Type: new  Abstract: Graph neural networks are widely used for drug--target affinity (DTA) prediction, and discrete Ricci curvature has recently been used to characterize molecular graph geometry. Existing curvature-aware DTA approaches mainly use static curvature on the drug graph while representing proteins primarily with sequence-derived features. This leaves pair-adaptive use of graph geometry underexplored, which may limit adaptation to unseen entities in cold-start settings relevant to practical screening.   We present CurvFlow-DTA, which replaces a single static curvature representation with weighted Forman curvature flow on both molecular and protein residue--residue contact graphs. A label-independent flow trajectory is precomputed for each entity, and a pair-conditioned selector determines the horizons read by a dual-branch Flow-GINE. A frozen ESM-2 supplies residue-level representations and contact scores used to construct the protein graph. Infer
    
[^340]: 测试LLM智能体中功能性效价轴的构念效度

    Testing the Construct Validity of a Functional Valence Axis in LLM Agents

    [https://arxiv.org/abs/2609.22850](https://arxiv.org/abs/2609.22850)

    该研究通过分离“结果本身”与“获知结果的信息历史”的受控干预，检验LLM智能体中“好—坏”效价方向的构念效度，发现该方向可跨表面形式迁移，但对结果是否被提前告知高度敏感，说明其效价表征与信息历史相互纠缠。

    

    对比激活方向通常根据它们能解码出什么内容、或它们引导行为的强度来解释。但什么样的证据才足以识别这样一个方向所代表的构念，而不是用于提取该方向的对比中与之相关的特征？我们在迷宫任务中针对“好—坏结果方向”研究这一问题，采用受控干预方法，将已实现的结果与获知该结果的信息历史分离开来。在多个LLM检查点上，基于一种显式结果编码拟合的方向能够很好地迁移到另一种编码，表明该读出机制并不依赖于表面形式。相反，当相同的已实现结果通过“已提前告知”和“未提前告知”两种历史达成时，迁移显著退化：即使两种历史最终都接收到相同的显式结果，事件后的读出仍然强烈地依赖于先前的告知信息。在一个匹配的迷宫强化学习运行中……

    arXiv:2609.22850v1 Announce Type: new  Abstract: Contrastive activation directions are often interpreted from what they decode or how strongly they steer behavior. But what evidence is sufficient to identify the construct represented by such a direction, rather than a correlated feature of the contrast used to extract it? We study this question for a good--bad outcome direction in a maze task, using controlled interventions that separate the realised outcome from the informational history through which it became known. Across multiple LLM checkpoints, directions fitted on one explicit outcome encoding transfer well to another, indicating that the readout is not tied to surface form. In contrast, when the same realised outcome is reached through announced and unannounced histories, transfer degrades substantially: even after both histories receive the same explicit outcome, the post-event readout remains strongly conditioned on the earlier announcement. In a matched maze-RL run, the pos
    
[^341]: 面向隐私保护肾结石检测的联邦学习框架

    Federated Learning Framework for Privacy-Preserving Kidney Stone Detection

    [https://arxiv.org/abs/2609.19740](https://arxiv.org/abs/2609.19740)

    该论文提出了一种结合优化YOLOv8网络的联邦学习框架，在无需共享患者数据、符合GDPR和HIPAA法规的前提下，实现了CT图像中肾结石的隐私保护式准确检测。

    

    深度学习的最新创新显著提升了医学图像的诊断水平，但这些技术通常依赖于集中式数据存储，对患者隐私和医疗数据安全构成严重威胁。为解决这一问题，本研究提出了一种联邦学习（FL）模型，该模型与优化的YOLOv8网络相结合，用于在计算机断层扫描（CT）图像中检测肾结石，同时保护患者隐私。所提出的系统可帮助各医疗机构在无需交换患者信息的情况下共同训练一个通用模型，从而确保遵守GDPR和HIPAA等数据保护法律。此外，YOLOv8中还引入了残差特征融合和DropBlock正则化等架构改进，以增强检测的鲁棒性并减少过拟合。在分布式CT数据集上进行的实验分析验证了该方法的有效性。

    arXiv:2609.19740v1 Announce Type: cross  Abstract: Recent innovations in deep learning have significantly enhanced the diagnosis of medical images, although they are based on the use of centralized data storage that pose severe threats to patient privacy and medical data security. To address this issue, this research proposes a Federated Learning (FL) model that is coupled with an optimized YOLOv8 network to detect the kidney stones on a computed tomography (CT) image and at the same time, protect privacy of the patients. The suggested system can help various medical organizations to jointly train a common model without exchanging the information about the patients. This is to ensure that data protection laws like GDPR and HIPAA are adhered to. The residual feature fusion and DropBlock regularization among other architectural improvements are also included in YOLOv8 to enhance detection robustness and minimize overfitting. Experimental analysis carried out on a distributed CT dataset d
    
[^342]: MANAS-2：面向脑电图基础模型的受限重建方法

    MANAS-2: Constrained Reconstruction for EEG Foundation Models

    [https://arxiv.org/abs/2609.13717](https://arxiv.org/abs/2609.13717)

    MANAS-2 提出一种结合原始-频带混合掩码自编码器与物理启发的受限重建正则化的 EEG 基础模型，通过惩罚重建波形相邻窗口的 RMS 能量差异来引导编码器组织振荡包络信息，显著提升了脑电频谱功率与频带能量动态的表示质量。

    

    掩码重建被广泛应用于脑电图（EEG）基础模型，但在低信噪比波形上优化重建并不一定能产生最有用的潜在表示。我们提出了 MANAS-2，一个新型 EEG 基础模型，它将原始-频带混合掩码自编码器与受限重建相结合，后者是一种受物理原理启发的正则化方法。RBH 同时重建时间波形片段和紧凑的频谱带目标，而 ConRec 仅作用于时间解码器的输出，惩罚重建波形中相邻短窗口之间的 RMS 能量差异。ConRec 旨在通过使编码器偏向振荡包络信息的组织方式来塑造编码器。在七个留出的 EEG 数据集上，在其他方面完全相同的 RBH 模型中加入 ConRec，将六频带谱功率的冻结岭回归恢复度从平均 R²=0.860 提升至 0.906，并将片段间频带能量动态的恢复度从 R²=……

    arXiv:2609.13717v1 Announce Type: new  Abstract: Masked reconstruction is widely used for EEG foundation models, but optimizing reconstruction on low-SNR waveforms does not necessarily produce the most useful latent representation. We introduce MANAS-2, a new EEG foundation model that combines a Raw-Band Hybrid (RBH) masked autoencoder with Constrained Reconstruction (ConRec), a physics-motivated regularizer. RBH jointly reconstructs temporal waveform patches and compact spectral-band targets, while ConRec acts only on the temporal decoder output, penalizing differences in RMS energy between adjacent short windows of the reconstructed waveform. ConRec is intended to shape the encoder by biasing it toward the organization of oscillatory-envelope information. Across seven held-out EEG datasets, adding ConRec to an otherwise identical RBH model increases frozen ridge recovery of six-band spectral power from mean R^2=0.860 to 0.906 and recovery of inter-patch band-energy dynamics from R^2=
    
[^343]: 你的模型已经知道——不要教它，学会问它：软提示用于视觉语言模型的少样本适配

    Your Model Already Knows Don't Teach It, Learn to Ask It: Soft Prompting for Few-Shot Adaptation of Vision-Language Models

    [https://arxiv.org/abs/2609.11310](https://arxiv.org/abs/2609.11310)

    该论文发现，将少量可学习的软提示词元放置在视觉与文本词元的跨模态边界处并以空格词元初始化，仅需约七千个可训练参数即可在域外少样本目标检测中匹敌最佳LoRA微调配置，同时将训练参数减少超过两万倍。

    

    我们研究在航空、工业和医学影像等域外设置下，使用视觉语言模型（VLM）进行少样本目标检测，仅用十张标注图像作为监督。现有的适配方法包括离散提示优化和LoRA微调。我们重新审视了第三种选择：软提示（soft prompting），即只优化少量连续的提示词元，同时保持预训练骨干网络完全冻结。我们确定了两个关键设计选择：第一，将提示词元放置在视觉词元与文本词元之间的跨模态边界处，其效果优于其他放置方式（10.0 对比 8.4 mAP）；第二，使用空格词元来初始化提示，其效果优于语义初始化和随机初始化。借助这些设计选择，仅一到三个可学习的词元（平均7,168个参数）在Roboflow20-VL数据集上（14.2 mAP，10-shot）即可达到最佳LoRA配置的性能，而训练参数减少了超过20,000倍。软提示仍然更难优化……

    arXiv:2609.11310v1 Announce Type: cross  Abstract: We address few-shot object detection with vision-language models (VLMs) in out-of-domain settings such as aerial, industrial, and medical imagery, using only ten annotated images for supervision. Existing adaptation methods are discrete prompt optimization and LoRA fine-tuning. We revisit a third option: soft prompting, where a small number of continuous prompt tokens are optimized while the pretrained backbone remains frozen.   We identify two key design choices. First, placing prompt tokens at the cross-modal boundary between visual and text tokens outperforms other placements (10.0 vs. 8.4 mAP). Second, initializing prompts from the empty space token outperforms semantic and random initialization.   With these choices, one to three learned tokens (7,168 parameters on average) match the best LoRA configuration on Roboflow20-VL (14.2 mAP, 10-shot) while training over 20,000x fewer parameters. Soft prompting remains harder to optimize,
    
[^344]: 面向轴结构信号的自适应各向异性注意力

    Adaptive Anisotropic Attention for Axis-Structured Signals

    [https://arxiv.org/abs/2609.08788](https://arxiv.org/abs/2609.08788)

    提出自适应各向异性注意力（AAA），将注意力沿电极时间轴分解为时间路径与空间路径并通过门控自适应加权融合，所构建的AXON模型在六个EEG下游任务上优于稠密注意力基线。

    

    稠密自注意力在学习之前将所有token对视为同等可信的，这种交互各向同性的先验可能与结构化信号不匹配。对于诸如脑电（EEG）这类结构化、低信噪比（SNR）的信号，其依赖关系是沿电极轴和时间轴组织的，而这种均匀先验使每个token暴露于许多无关的交互之中。我们提出了自适应各向异性注意力（AAA），它将注意力拆分为两条路径：时间路径，其中每个token关注其自身电极在时间维度上的token；空间路径，其中它关注同一时间步上其他电极的token。一个小型门控网络为每个token预测两条路径输出的凸组合：即两个和为一的非负权重。在六个EEG下游任务上，由此构建的模型AXON（轴分解算子网络，AXis-factorized Operator Network）在线性探测和完整微调设置下，其平均平衡准确率均优于稠密基线……

    arXiv:2609.08788v1 Announce Type: cross  Abstract: Dense self-attention treats all token pairs as equally plausible before learning, an interaction-isotropic prior that can be mismatched to structured signals. For structured, low signal-to-noise ratio (SNR) signals such as EEG, dependencies are organized along the electrode and time axes, and this uniform prior exposes each token to many irrelevant interactions. We introduce Adaptive Anisotropic Attention (AAA), which splits attention into two paths: a temporal path, where each token attends to the tokens of its own electrode across time, and a spatial path, where it attends to the tokens of the other electrodes at the same time step. A small gate predicts, for every token, a convex combination of the two path outputs: two non-negative weights that sum to one. On six EEG downstream tasks, the resulting model, AXON (AXis-factorized Operator Network), improves mean balanced accuracy over a dense baseline under both linear probing and ful
    
[^345]: 用于情境依赖多元关系的贝叶斯矩阵值图

    Bayesian Matrix-Valued Graphs for Context-Dependent Multivariate Relationships

    [https://arxiv.org/abs/2609.08055](https://arxiv.org/abs/2609.08055)

    本文提出贝叶斯矩阵值图（BMVG），用对称正定矩阵建模图的边，并借助AIRM测地距离与广义特征值来量化和定位多变量相互作用在不同情境间的变化幅度与方向，在精度矩阵恢复上优于或媲美现有基线方法。

    

    许多科学领域的图网络在每一个节点上附加了多个变量，因此单一的标量边权重无法描述方向依赖的相互作用。我们用对称正定（SPD）矩阵对每条边进行建模，并推断矩阵值图几何结构上的后验分布，我们称之为贝叶斯矩阵值图（BMVG）。我们研究这些相互作用如何在不同情境间重新配置：变化有多大，以及哪些多元方向被加强或削弱。由仿射不变黎曼度量（AIRM）诱导的测地距离用于量化变形幅度，而广义特征值则解析其带符号的方向。与融合图套索（fused graphical lasso）、贝叶斯多重高斯图模型（Bayesian multiple-GGM）和公共主成分方法相比，BMVG在全局精度矩阵恢复方面具有竞争力，同时保留了可识别的矩阵值边结构，并能准确恢复边级别的变形方向。在受控的真值已知实验中，它能够解析结构……

    arXiv:2609.08055v1 Announce Type: cross  Abstract: Many scientific graphs attach several variables to each node, so a single scalar edge weight cannot describe direction-dependent interactions. We model each edge by a symmetric positive-definite (SPD) matrix and infer a posterior over matrix-valued graph geometries, which we call the Bayesian matrix-valued graph (BMVG). We ask how these interactions reconfigure across contexts: how large the change is and which multivariate directions strengthen or weaken. The geodesic distance induced by the affine-invariant Riemannian metric (AIRM) quantifies deformation magnitude and generalized eigenvalues resolve its signed directions.Against fused graphical lasso, Bayesian multiple-GGM, and common principal components, BMVG is competitive on global precision recovery while retaining identifiable matrix-valued edge structure and accurately recovering edge-level deformation directions. In controlled known-truth experiments, it resolves structural c
    
[^346]: 展开Leech格：面向2比特LLM权重的融合多壳解码与显存布局

    Unfolding the Leech Lattice: Fused Multi-Shell Decoding and VRAM Layouts for 2-Bit LLM Weights

    [https://arxiv.org/abs/2609.02652](https://arxiv.org/abs/2609.02652)

    本文首次实现了Leech格量化所必需的多壳解码器，通过融合GPU内核与优化的显存布局（发现显存内码率是独立于磁盘码率的设计维度），使2比特LLM权重在batch 1解码阶段实现高效推理。

    

    Leech格向量量化在其自身评估协议下保持着已报道的最强2比特量化质量。其解码内核只能解码单个壳层，而我们未发现该码率所必需的多壳解码器的任何实现。本文提供了这样一个实现，并测量其在batch size为1的解码阶段GEMV运算中的服务开销。首先，为完整的301类码本构建了一条服务路径：通过离线扩展生成GPU内存布局，并使用一个融合的反量化加矩阵向量乘内核读取这些布局且不产生warp发散，结果与f64精度进行了对照验证。其次，显存内码率是一个独立于磁盘上码率的设计维度。四种比特精确的布局在同一进程中的计时结果显示，在恒定带宽下，二进制位平面布局在大小和速度上均优于一热掩码布局（每权重4.80比特，为FP16的2.15倍）。当码率低于4.3比特时，会出现第二个不规则的数据流；当码率降至3.6比特时，解码不再能仅依靠移位和掩码操作完成。第三，已部署的4比特（AWQ）和2比特（QTIP）GEMV内核在同一进程中运行。格解码内核读取2.4……

    arXiv:2609.02652v1 Announce Type: new  Abstract: Leech-lattice vector quantization holds the strongest reported 2-bit quality under its own evaluation protocol. Its kernel decodes one shell; we found no implementation of the multi-shell decoder the rate requires. This paper supplies one and measures its serving cost for decode-phase GEMV at batch 1. First, a serving path for the full 301-class codebook: an offline expansion into GPU layouts and a fused dequantize-plus-matvec kernel reading them without warp divergence, verified against f64. Second, the in-VRAM rate is a design axis distinct from the on-disk rate. Four bit-exact layouts timed in one process show binary bit planes beating one-hot masks on size and speed at constant bandwidth (4.80 bits per weight, 2.15x FP16). Below 4.3 bits a second, irregular stream enters; at 3.6 the decode stops being shifts and masks. Third, deployed four-bit (AWQ) and two-bit (QTIP) GEMV kernels run in the same process. The trellis kernel reads 2.4
    
[^347]: 通过智能体原生可复用工具原语实现LLM工具使用中的Harness工程

    Harness Engineering in LLM Tool Use via Agent-Native Reusable Tool Primitives

    [https://arxiv.org/abs/2609.01736](https://arxiv.org/abs/2609.01736)

    提出以自然语言取代API模式作为工具调用接口的“工具原语”设计，并构建包含25,519个函数的集中式仓库ToolFace供LLM在推理时动态检索工具，从而解决多步多轮推理脆弱及大规模工具目录下性能退化的问题。

    

    增强了外部工具的大型语言模型（LLM）在解决复杂现实任务方面已展现出卓越能力。然而，现有方法面临两个关键挑战：由工具输出类型和API模式不兼容导致的脆弱的多步与多轮推理，以及在大规模工具目录下的性能下降。为解决这些问题，我们提出了**工具原语**，这一设计以自然语言作为工具调用的接口，取代了僵化的基于API模式的调用方式，其中每个工具都被封装了一个LLM接口，在内部处理模式解析与执行，从而实现工具之间的自然通信，支持嵌套和多轮工具调用。基于工具原语，我们构建了**ToolFace**，一个包含25,519个函数的集中式仓库，LLM可以在推理时从中动态检索仅相关的工具，从而无需枚举原始API模式……（摘要原文在此处被截断）

    arXiv:2609.01736v1 Announce Type: cross  Abstract: Large language models (LLMs) augmented with external tools have demonstrated remarkable capability in solving complex real-world tasks. However, existing approaches suffer from two key challenges: brittle multi-step and multi-turn reasoning caused by incompatible tool output types and API schemas, and performance degradation under large tool catalogues. To address these, we introduce \textbf{Tool Primitives}, a design that replaces rigid API schema-based invocation with natural language as the interface for tool calling, where each tool is wrapped with an LLM interface that handles schema resolution and execution internally, enabling natural inter-tool communication for nested and multi-turn tool calling. Building on Tool Primitives, we host \textbf{ToolFace}, a centralized repository of 25,519 functions from which LLMs dynamically retrieve only the relevant tools at inference time, eliminating the need to enumerate raw API schemas in 
    
[^348]: EvoSCM：通过因果模型演化与实验实现科学信念修正

    EvoSCM: Scientific Belief Revision Through Causal Model Evolution and Experimentation

    [https://arxiv.org/abs/2609.01526](https://arxiv.org/abs/2609.01526)

    本文提出EvoSCM框架，为科学智能体配备随实验证据不断演化的显式结构因果模型，通过维护相互竞争的假设种群并执行“溯因—干预设计—可证伪预测—实验检验—归纳修正”的闭环发现循环，使科学信念变得可测试、可修正。

    

    科学智能体不仅需要学习如何推理，还需要学习该相信什么。然而，现有的LLM智能体通常以自由文本形式表达科学假设，使其信念处于隐式状态，难以测试或修正。我们提出了EvoSCM，它为科学智能体配备显式的结构因果模型（SCM），并随着新实验证据的收集而不断演化。EvoSCM维护一组相互竞争的SCM假设种群，每个假设都编码了对环境的候选因果解释，并通过一个闭环发现循环对其进行演化。在每一轮中，智能体从积累的证据中溯因推断潜在机制，设计具有判别性的干预措施，并给出可证伪的预测，随后通过实验加以检验。预测与观察之间的差异被归纳性地提炼为修正规则，用于修正每个假设的因果结构与机制，之后智能体再进行演绎验证。

    arXiv:2609.01526v1 Announce Type: new  Abstract: Scientific agents must learn not only how to reason, but also what to believe. However, existing LLM agents typically express scientific hypotheses in free-form text, leaving their beliefs implicit and difficult to test or revise. We introduce EvoSCM, which equips scientific agents with explicit structural causal models that evolve as new experimental evidence is collected. EvoSCM maintains a population of competing SCM hypotheses, each encoding a candidate causal explanation of the environment, and evolves them through a closed discovery loop. In each round, the agent abduces latent mechanisms from accumulated evidence, designs discriminative interventions, and commits to falsifiable predictions that it tests through experimentation. Discrepancies between prediction and observation are inductively distilled into correction rules that revise the causal structures and mechanisms of each hypothesis, and the agent then deductively validates
    
[^349]: 密集弱隐藏：个体光滑性条件下填补非凸与PL有限和优化的复杂度差距

    Dense Weak Hiding: Closing Complexity Gaps in Nonconvex and PL Finite-Sum Optimization under Individual Smoothness

    [https://arxiv.org/abs/2609.00045](https://arxiv.org/abs/2609.00045)

    本文在个体光滑性条件下证明了非凸有限和优化的匹配IFO复杂度下界，填补了先前结果中缺失的√n因子并确定了其极小极大复杂度，同时提出重启PAGE算法，在PL条件下获得了更紧的复杂度保证。

    

    在个体光滑性条件下，非凸有限和优化的最优增量一阶oracle（IFO）复杂度问题一直悬而未决。已知算法需要 $O(n+\sqrt{n}\,\Delta L_{\max}/\varepsilon^2)$ 次调用，而先前的下界结果缺少一个 $\sqrt{n}$ 因子。我们为随机化IFO算法证明了匹配的下界，其中算法的分量索引与查询点可以依赖于完整的前序交互记录及私有随机性。由此，在个体光滑性与均方光滑性两种条件下，我们将极小极大IFO复杂度确定到普适常数因子范围内。在全局Polyak-Łojasiewicz（PL）条件下，当 $\kappa_{\mathrm{ms}}<\sqrt{n}$ 时，标准PAGE的保证并不紧致。重启PAGE算法在 $1\leq\kappa_{\mathrm{ms}}\leq\sqrt{n}$ 时达到 $O(n+n\log(\Delta/\varepsilon)/(1+\log(\sqrt{n}/\kappa_{\mathrm{ms}})))$，在 $\kappa_{\mathrm{ms}}\geq\sqrt{n}$ 时达到 $O(n+\kappa_{\mathrm{ms}}\sqrt{n}\log(\Delta/\varepsilon))$。

    arXiv:2609.00045v1 Announce Type: cross  Abstract: Under individual smoothness, the optimal incremental first-order oracle (IFO) complexity of nonconvex finite-sum optimization has remained open. Known algorithms use $O(n+\sqrt{n}\,\Delta L_{\max}/\varepsilon^2)$ calls, while prior lower bounds miss a factor of $\sqrt{n}$. We prove the matching lower bound for randomized IFO algorithms whose component indices and query points may depend on the complete preceding transcript and private randomness. This determines the minimax IFO complexity up to universal constants under both individual and mean-squared smoothness.   Under the global Polyak-Lojasiewicz (PL) condition, the standard PAGE guarantee is not tight when $\kappa_{\mathrm{ms}}<\sqrt{n}$. Restarted PAGE attains $O(n+n\log(\Delta/\varepsilon)/(1+\log(\sqrt{n}/\kappa_{\mathrm{ms}})))$ for $1\leq\kappa_{\mathrm{ms}}\leq\sqrt{n}$, and $O(n+\kappa_{\mathrm{ms}}\sqrt{n}\log(\Delta/\varepsilon))$ for $\kappa_{\mathrm{ms}}\geq\sqrt{n}$. 
    
[^350]: 停止向量：将因果引导干预内化以实现高效推理

    The Halt Vector: Internalizing a Causal Steering Intervention for Efficient Reasoning

    [https://arxiv.org/abs/2608.28859](https://arxiv.org/abs/2608.28859)

    该论文提出“停止向量”方法，将第18层的均值差方向这一因果引导干预内化到模型权重中，并在固定离轴维度为自然值的前提下重建被引导的激活，从而使推理模型在得知答案后及时停止冗余的思考过程。

    

    推理模型在已经知道答案时并不会停止思考。在DeepSeek-R1-Distill-Qwen-7B模型上，思维链的长度大约是模型自身答案概率趋于稳定所需时间的两倍，而且这种多余部分可被去除的程度因问题而异，因此全局的长度惩罚无法将其消除。我们通过将因果可解释性的发现内化到模型权重中来消除这种冗余。其机制是一个“停止向量”：即该模型第18层的一个均值差方向，其引导强度可以控制模型思考时间的长短，而一个复制的数值轴则不起任何作用。将这种干预植入权重比看起来更困难。最大化沿该方向的标量投影会破坏冻结的下游读取器所依赖的离轴维度，导致生成结果变得更长而非更短；真正有效的方法是在将这些维度固定在其自然值的前提下，重建整个被引导的激活。从24个问题……（摘要在此处被截断）

    arXiv:2608.28859v1 Announce Type: cross  Abstract: Reasoning models do not stop when they know the answer. On DeepSeek-R1-Distill-Qwen-7B the chain of thought runs about twice as long as the model's own answer probability takes to settle, and how much of that excess is removable varies from problem to problem, so a global length penalty cannot take it out. We take it out by internalizing a causal interpretability finding into the weights. The mechanism is a halt vector: a difference-of-means direction at layer 18 of this model whose steering strength controls how long it thinks, while a replicated value axis does nothing. Installing that intervention in the weights is harder than it looks. Maximizing the scalar projection onto the direction corrupts the off-axis dimensions a frozen downstream reader depends on, and generation gets longer instead of shorter; what works is reconstructing the whole steered activation with those dimensions pinned to their natural values. Fit from 24 proble
    
[^351]: M3：一种面向市场微观结构动态的状态-事件生成基础模型

    M3: A State-Event Generative Foundation Model for Market Microstructure Dynamics

    [https://arxiv.org/abs/2608.19227](https://arxiv.org/abs/2608.19227)

    M3是一种新的生成基础模型，通过联合建模订单事件与限价订单簿流动性的动态交互，实现了逼真的市场微观结构轨迹级模拟，并在大规模数据上展现出可预测的缩放特性。

    

    市场微观结构模拟旨在建模电子金融市场中流动性、价格和订单流的演变过程。由于市场数据仅揭示一条已实现的轨迹，许多重要问题本质上属于反事实问题，需要逼真的轨迹级模拟。然而，现有的金融生成模型通常孤立地建模订单事件和市场状态（如限价订单簿），忽视了订单流与流动性在市场微观结构中的动态交互。我们提出了M3（市场微观结构模型），一种面向市场微观结构动态的状态-事件生成基础模型。M3学习生成未来的订单流轨迹，同时考虑订单事件与限价订单簿流动性之间的演变交互。通过在大型订单级真实股票数据上训练，M3表现出可预测的缩放行为，并重新...

    arXiv:2608.19227v1 Announce Type: cross  Abstract: Market microstructure simulation aims to model how liquidity, prices, and order flow evolve in electronic financial markets. Since market data reveal only one realized trajectory, many important questions are inherently counterfactual and require realistic trajectory-level simulation. Existing financial generative models, however, often model order events and market states, such as the LOB, in isolation, overlooking the dynamic interaction between order flow and liquidity in market microstructure. We propose the \textbf{M3} (\underline{M}arket \underline{M}icrostructure \underline{M}odel), a state-event generative foundation model for market microstructure dynamics. \textbf{M3} learns to generate future order-flow trajectories, while accounting for the evolving interaction between order events and limit-order-book liquidity. Trained on large-scale order-level real stock market data, \textbf{M3} exhibits predictable scaling behavior, re
    
[^352]: 结合已知物理的流匹配能量：PDE场上的生成、OOD检测与反演

    Composing Flow-Matching Energies with Known Physics: Generation, OOD Detection, and Inversion on PDE Fields

    [https://arxiv.org/abs/2608.18004](https://arxiv.org/abs/2608.18004)

    本研究提出一种新方法，利用流匹配模型显式生成能量函数，结合已知物理，实现高效生成、OOD检测和反演，无需复杂训练或采样步骤。

    

    物理场的概率建模既受益于数据驱动的先验，也受益于已知的物理结构，如控制方程。基于能量的模型（EBMs）因其能量可加性而自然契合，这使得在推理过程中能增强物理信息。然而，由于配分函数难以处理，EBMs在训练和采样上一直面临挑战。本研究表明，具有势诱导速度的流匹配模型在所有传输时间上产生一个显式标量能量，其梯度恰好是转换后的学习分数，并在总体最优时恢复边际负对数密度。这些时间依赖的能量函数仅通过独立线性高斯插值上的匹配回归目标获得，无需变分形式或额外的MCMC步骤，且采样保持流ODE。从训练模型中获取能量函数服务于多种下游任务。

    arXiv:2608.18004v1 Announce Type: new  Abstract: Probabilistic modeling of physical fields benefits from both a data-driven prior and known physical structure such as the governing equations. Energy-based models (EBMs) are a natural fit since energies compose additively, which enables augmenting physics information during inference. However, EBMs have been difficult to train and sample from due to the intractable partition function. We show in this work that flow matching models with a potential-induced velocity yield an explicit scalar energy at all transport times, whose gradient is exactly the converted learned score and which recovers the marginal negative log-density at the population optimum. The time-dependent energy functions are obtained purely from the matching regression objective on an independent linear Gaussian interpolation, without a variational form or additional MCMC steps, and the sampling retains the flow ODE. Access to the energy function from a trained model serve
    
[^353]: 表征不足：针对阿片类药物使用障碍中无接触应激与渴求感知的体部定位热证据

    Representation Is Not Enough: Body-Localized Thermal Evidence for Contactless Stress and Craving Sensing in Opioid Use Disorder

    [https://arxiv.org/abs/2608.16087](https://arxiv.org/abs/2608.16087)

    本文提出FABLE-Therm，一种弱监督架构，通过嵌入级融合冻结基础模型编码器，实现无接触热视频中应激反应的体部定位，在阿片类药物使用障碍中达到0.938 AUROC，解决了可穿戴设备移除后的证据定位难题。

    

    摘要：将可穿戴设备从生理监测中移除，也意味着失去了其监督功能：即指示应激反应发生地点和时间的信号。因此，无接触应激感知成为一个弱监督的证据定位问题，其中片段级标签必须追溯到产生该标签的身体区域和时刻。我们通过FABLE-Therm解决了这一问题，这是一种弱监督架构，它在最终决策前保留跨身体区域、时间和编码器特定表征的局部化证据。FABLE-Therm在嵌入层面融合冻结的基础模型编码器，并提供了理论解释，说明为何局部融合可以优于特征拼接和预测平均。我们在阿片类药物使用障碍（OUD）中研究此问题，在该情况下应激是复发的主要诱因，且在早期恢复期间持续使用可穿戴设备可能较为困难。利用固定热视频，FABLE-Therm在留出参与者上达到了0.938的AUROC。

    arXiv:2608.16087v1 Announce Type: cross  Abstract: Removing wearables from physiological monitoring also removes their supervision: the signal indicating where and when a stress response occurred. Contactless stress sensing therefore becomes a weakly supervised evidence-localization problem, where a clip-level label must be traced to the body regions and moments that produced it. We address this with FABLE-Therm, a weakly supervised architecture that preserves localized evidence across body regions, time, and encoder-specific representations until the final decision. FABLE-Therm fuses frozen foundation-model encoders at the embedding level, with theory explaining why localized fusion can outperform feature concatenation and prediction averaging. We study this problem in opioid use disorder (OUD), where stress is a major relapse trigger and sustained wearable use can be difficult during early recovery. Using fixed thermal video, FABLE-Therm achieves 0.938 AUROC on held-out participants,
    
[^354]: 学习重塑内部表示中的幂律各向异性

    Learning reshapes power-law anisotropy in internal representations

    [https://arxiv.org/abs/2608.15239](https://arxiv.org/abs/2608.15239)

    该论文通过精确求解两层线性网络的学习动态，揭示了幂律各向异性在内部表示中的形成机制，并发现特征学习机制下指数呈现非单调且多阶段演化，而惰性机制下行为不同。

    

    摘要：在从最先进的语言模型到小鼠大脑皮层等广泛的生物和人工神经系统中，内部表示中的幂律各向异性已被观察到。这种各向异性是高维信息处理的关键几何特性，并支撑着多种理论分析。然而，其从输入结构和任务驱动学习中涌现的机制仍不清楚。在此，我们通过精确求解一个宽两层线性神经网络在教师-学生设置下，具有幂律输入和教师结构的学习动态，来刻画这一形成过程。我们表明，在特征学习机制中，内部表示谱的局部幂律指数在训练过程中非单调演化，并在模式和训练时间上表现出多达四个不同的渐近区域。相比之下，在惰性机制中，该指数重新...

    arXiv:2608.15239v1 Announce Type: new  Abstract: Power-law anisotropy in internal representations has been observed across a wide range of biological and artificial neural systems, from state-of-the-art language models to the mouse cerebral cortex. This anisotropy is a key geometric property of high-dimensional information processing and underlies a variety of theoretical analyses. However, the mechanism by which it emerges from input structure and task-driven learning has remained unclear. Here, we characterize this formation process by exactly solving the learning dynamics of a wide two-layer linear neural network in a teacher--student setting with power-law input and teacher structures. We show that, in the feature-learning regime, the local power-law exponent of the internal-representation spectrum evolves nonmonotonically over the course of training and exhibits up to four distinct asymptotic regimes across modes and training times. By contrast, in the lazy regime, the exponent re
    
[^355]: AMPLIFAI：用于LI-RADS肝脏病变评估中临床推理基准测试的多期CT数据集

    AMPLIFAI: A Multiphase CT Dataset for Benchmarking Clinical Reasoning in LI-RADS Assessment of Liver Lesions

    [https://arxiv.org/abs/2608.14778](https://arxiv.org/abs/2608.14778)

    本文提出了AMPLIFAI，这是首个公开的、标注LI-RADS类别并分割三大特征的多期CT数据集，旨在推动AI在肝癌诊断中的临床推理基准测试。

    

    肝细胞癌（HCC）是全球癌症相关死亡的第三大原因，早期检测可将生存率从<20%提高到>70%。标准化的LI-RADS标准建立了一个无需活检、完全基于影像的框架，可作为利用人工智能（AI）自动化HCC诊断的基础。然而，缺乏具有高质量标签的大规模公开数据集限制了用于LI-RADS分类的AI模型的发展。我们引入了**AMPLIFAI**数据集，这是首个公开的多期腹部CT扫描数据集，标注了LI-RADS类别，并针对三个主要LI-RADS特征进行了分割：动脉期高增强、廓清和增强包膜。遵循《数据集的数据表》格式，本文详细介绍了该数据集的组成、筛选过程和标注流程，以促进透明、可重复的研究。

    arXiv:2608.14778v1 Announce Type: cross  Abstract: Hepatocellular carcinoma (HCC) is the third leading cause of cancer-related mortality worldwide, with early detection improving survival from <20\% to >70\%. The standardized LI-RADS criteria establish a biopsy-free, fully imaging-based framework that can serve as a foundation for automating HCC diagnosis with artificial intelligence (AI). However, the lack of large, publicly available datasets with high-quality labels has limited the development of AI models for LI-RADS characterization. We introduce the \textbf{AMPLIFAI} dataset, the first public dataset of multiphase abdominal CT scans annotated with LI-RADS categories and segmented for three major LI-RADS features: arterial phase hyperenhancement, washout, and enhancing capsule. Following the \emph{Datasheets for Datasets} format, this paper details the dataset's composition, curation process, and annotation pipeline to facilitate transparent, reproducible research.
    
[^356]: 超越特征集合：稀疏自编码器中的集合级不稳定性

    Beyond a Bag of Features: Set-Level Instability in Sparse Autoencoders

    [https://arxiv.org/abs/2608.11197](https://arxiv.org/abs/2608.11197)

    该研究发现，尽管SAE潜变量集合重叠是一种有意义的可解释相似度度量，但它在恢复人类类别边界与典型性结构方面并不优于稠密表征，反而主要追踪模型内部结构，揭示了稀疏自编码器的集合级不稳定性。

    

    Shani等人（2026）的研究表明，大型语言模型（LLM）的表征能够在整体上恢复人类类别边界，但无法反映细粒度的典型性结构。他们的分析基于稠密模型表征上的余弦相似度。我们使用活跃稀疏自编码器（SAE）潜变量集合之间的重叠作为更具可解释性的相似度度量，重新审视了他们的方法。我们首先验证了这种集合级度量是有意义的：SAE潜变量集合能够在受控的玩具模型中恢复类似并集的组合结构，并在自然文本中诱导出语义连贯的邻域。将人类概念分析扩展到SAE集合相似度后，我们发现二值化的SAE激活集合在恢复人类类别边界和类别内典型性方面并不优于稠密表征。保留激活幅度可以改善类别边界的恢复，但无法改善典型性的恢复；相反，SAE相似度追踪的是模型内部结构。

    arXiv:2608.11197v2 Announce Type: replace-cross  Abstract: Shani et al. (2026) show that LLM representations broadly recover human category boundaries, while failing to reflect fine-grained typicality structure. Their analysis uses cosine similarity over dense model representations. We revisit their approach using overlap over active sparse autoencoder (SAE) latent sets as a more interpretable similarity measure. We first verify that this set-level measure is meaningful: SAE latent sets can recover union-like compositional structure in controlled toy models and induce semantically coherent neighborhoods in natural text. Extending the human-concepts analysis to SAE set similarities, we find that binary SAE activation sets recover neither human category boundaries nor within-category typicality better than dense representations. Retaining activation magnitudes improves category boundaries, but not typicality; instead, SAE similarities track model-internal structure. To probe this gap fur
    
[^357]: 面向物理信息神经网络的分层秩揭示表示

    Hierarchical rank-revealing representation for physics-informed neural networks

    [https://arxiv.org/abs/2608.09483](https://arxiv.org/abs/2608.09483)

    本文提出了一种分层秩揭示（HRR）表示方法，使物理信息神经网络中的张量秩无需手动预设、而是在优化过程中自动揭示，从而更好地捕捉多变量解函数的内在结构。

    

    近年来，基于张量的物理信息神经网络（PINN）受到越来越多的关注。然而，现有的基于张量的PINN仍然面临一个根本性挑战：它们主要依赖于预先设定的张量分解并需要手动调整秩，这限制了其捕捉多变量解函数内在结构的能力，并阻碍了其实际部署。为了应对这一挑战，我们提出了一种针对多变量函数的分层秩揭示（简称HRR）表示方法，其中秩不再预先设定，而是在优化过程中被自动揭示。具体而言，在HRR表示的分层设计中，目标多变量函数被分解为一个小规模的内部张量以及沿每个模态的一组单变量函数，从而可以方便地部署定制的张量网络分解来捕捉该小规模内部张量的内在结构。

    arXiv:2608.09483v2 Announce Type: replace  Abstract: Recently, tensor-based physics-informed neural networks (PINNs) have received increasing attention. However, existing tensor-based PINNs still face a fundamental challenge: they mainly rely on pre-specified tensor decompositions with manually tuned ranks, which limits their ability to capture the underlying structures of multivariate solution functions and hinders their practical deployment. To address this challenge, we propose a hierarchical rank-revealing (abbreviated as HRR) representation for multivariate functions, in which the ranks are not preset but revealed during optimization. Concretely, in the hierarchical design of HRR representation, the target multivariate function is decomposed as a small-scale inner tensor with a set of univariate functions along each mode, where a customized tensor network decomposition can be readily deployed to capture the underlying structure of the small-scale inner tensor. Each factor of the r
    
[^358]: 利用生成模型辅助蒙特卡洛采样

    Leveraging generative models to assist Monte Carlo sampling

    [https://arxiv.org/abs/2608.07648](https://arxiv.org/abs/2608.07648)

    本教程综述探讨了将归一化流和扩散模型等生成模型作为采样工具来辅助蒙特卡洛采样的新范式，以应对高维及多模态分布采样中的挑战。

    

    采样高维概率分布是科学计算中的一项核心任务，其应用涵盖贝叶斯推断、统计物理和分子模拟等诸多领域。尽管经过数十年的方法学发展，两大挑战依然存在：在高维空间中的可扩展性，以及高效探索以亚稳态为特征的多模态分布。马尔可夫链蒙特卡洛、回火方法或基于集体变量的增强采样等经典方法取得了重大成功，但它们也面临内在的局限性。本教程综述探讨了近期在机器学习与计算统计物理交叉领域兴起的一种新范式：将生成模型用作采样工具。在这一背景下，归一化流和扩散模型等模型不再用于其传统的数据驱动场景，而是作为灵活的概率……（原文摘要在此处截断）

    arXiv:2608.07648v2 Announce Type: replace-cross  Abstract: Sampling high-dimensional probability distributions is a central task in scientific computing, with applications ranging from Bayesian inference to statistical physics and molecular simulation. Despite decades of methodological developments, two major challenges remain: scaling to high dimensions and efficiently exploring multimodal distributions characterized by metastable states. Classical approaches such as Markov chain Monte Carlo, tempering methods, or enhanced sampling based on collective variables have achieved major successes, but they also face intrinsic limitations. This tutorial review explores a new paradigm that has recently emerged at the interface of machine learning and computational statistical physics: the use of generative models as tools for sampling. In this context, models such as normalizing flows and diffusion models are not used in their traditional data-driven setting, but rather as flexible probabilis
    
[^359]: 一致性驱动的协同进化自监督跨表示学习

    Consistency-Driven Co-Evolution for Self-Supervised Cross-Representation Learning

    [https://arxiv.org/abs/2608.04926](https://arxiv.org/abs/2608.04926)

    提出CoCoEvolve方法，通过定义图表、表格与代码表示间显式的一对一对应关系，将表示间一致性作为免标注信号，在训练和测试阶段实现自监督的跨表示协同进化学习。

    

    随着图表图像、表格数据和可视化代码在各个领域中发挥着日益重要的作用，跨这些模态的表示理解对AI系统构成了根本性挑战：各表示之间的关系本质上是一对多的，监督信号模糊且成本高昂，且模型优化缺乏一种既具有方向自适应性、又能在任务特定目标之外实现表示可泛化的原则性信号。我们提出了CoCoEvolve来提升图表、表格和代码表示之间的一致性。我们没有将跨表示映射视为一对多问题，而是定义了显式的一对一对应关系，并在训练和测试阶段均以表示间的一致性作为免标注信号来优化模型。在训练过程中，CoCoEvolve@Train在图表-表格-代码循环中执行协同进化，而CoCoEvolve@Test则应用相同的一致性机制。

    arXiv:2608.04926v2 Announce Type: replace-cross  Abstract: As chart images, tabular data, and visualization code play increasingly important roles across diverse domains, cross-representation understanding across these modalities poses fundamental challenges for AI systems: the relationships across representations are inherently *one-to-many*, supervision is ambiguous and costly, and model optimization lacks a principled signal that is both direction-adaptive and representation-generalizable beyond task-specific objectives. We introduce CoCoEvolve to improve consistency across chart, table, and code representations. Instead of treating cross-representation mapping as a one-to-many problem, we define explicit one-to-one correspondences and optimize models using agreement between representations as an annotation-free signal at both training and test time. During training, CoCoEvolve@Train performs co-evolution across the chart-table-code cycle, while CoCoEvolve@Test applies the same cons
    
[^360]: Faster-WAM：世界动作模型需要深层动作模块吗？

    Faster-WAM: Do World Action Models Need Deep Action Modules?

    [https://arxiv.org/abs/2608.02365](https://arxiv.org/abs/2608.02365)

    提出Faster-WAM，通过以世界模型为中心的设计，用浅层轻量级动作专家（配合DoT、Lite KV-Fusion、仅世界模型条件化及收缩式1D-RoPE）替代深层动作模块，将计算集中于视频世界模型，从而降低推理延迟并缓解过拟合问题。

    

    世界动作模型（World Action Models, WAMs）构建于预训练视频模型之上，这些模型的表示根植于物理动力学，为动作预测提供了天然基础。尽管具备这种天然优势，许多WAM仍然依赖深层的、参数繁多的动作预测模块，这会导致较高的推理延迟，并可能在有限的机器人演示数据上过拟合，从而限制其实际应用。在本文中，我们提倡一种以世界模型为中心的设计原则：将模型容量和计算集中于视频世界模型本身，而由一个轻量级动作专家将骨干网络的表示转化为可执行的机器人动作。我们通过三个关键选择来实现这一原则：采用Dock of Transformers（DoT）结合Lite KV-Fusion，使浅层、轻量级的动作专家能够访问所有视频层的表示；动作专家仅以世界模型为条件（world-model-only conditioning）；以及使用收缩式1D-RoPE实现视频与动作之间的位置对齐……

    arXiv:2608.02365v2 Announce Type: replace-cross  Abstract: World Action Models (WAMs) build on pretrained video models, whose representations are grounded in physical dynamics and provide a natural basis for action prediction. Despite this natural foundation, many WAMs still rely on deep, parameter-heavy action-prediction modules that incur high inference latency and may overfit to limited robot demonstrations, restricting their real-world applicability. In this paper, we advocate a world-model-centric principle that concentrates capacity and computation in the video world model, while a lightweight action expert translates the backbone's representations into executable robot actions. We realize this principle through three key choices: Dock of Transformers (DoT) with Lite KV-Fusion to give the shallow, lightweight action expert access to representations from all video layers; world-model-only conditioning of the action expert; and retracted 1D-RoPE for positional alignment between vid
    
[^361]: QQWorld：基于分位数-分位数匹配的世界模型正则化方法

    QQWorld: Quantile-Quantile Matching for World Model Regularization

    [https://arxiv.org/abs/2607.28415](https://arxiv.org/abs/2607.28415)

    该论文提出 QQWorld，用分位数-分位数匹配目标替代 Epps-Pulley 目标来正则化世界模型的潜在分布，解决了原方法对尾部样本纠正梯度消失的问题，并进一步提出跨批次 QQ 方法以扩大有效排序池。

    

    潜在世界模型通过在紧凑的表示空间中预测未来状态来实现高效规划，但其性能在很大程度上取决于学习到的潜在分布的质量。LeWorldModel (LeWM) 使用 Epps-Pulley (EP) 目标将其潜在表示正则化为各向同性高斯分布。我们证明，EP 的纠正梯度对于孤立的尾部样本会迅速消失，导致重尾偏差得不到充分控制。为了解决这一局限性，我们提出了 QQWorld，它用分位数-分位数匹配目标取代 EP，直接将投影后的潜在样本与秩匹配的高斯分位数对齐，从而在尾部保持有效的纠正梯度。我们进一步开发了跨批次 QQ 方法，利用前一批次的分离样本扩大有效排序池，并刻画了其偏差-方差权衡特性。在四个控制环境中，QQWorld 有效……

    arXiv:2607.28415v2 Announce Type: replace-cross  Abstract: Latent world models enable efficient planning by predicting future states in a compact representation space, but their performance depends critically on the quality of the learned latent distribution. LeWorldModel (LeWM) regularizes its latents toward an isotropic Gaussian using the Epps--Pulley (EP) objective. We show that the corrective gradients of EP rapidly vanish for isolated tail samples, leaving heavy-tailed deviations insufficiently controlled. To address this limitation, we propose \emph{QQWorld}, which replaces EP with a quantile--quantile matching objective that directly aligns projected latent samples with rank-matched Gaussian quantiles, thereby maintaining effective corrective gradients in the tails. We further develop cross-batch QQ, which enlarges the effective ranking pool using detached samples from previous batches, and characterize its bias--variance trade-off. Across four control environments, QQWorld effe
    
[^362]: 智能体不需要新索引：构建在词汇检索之上的科学知识层

    Agents Don't Need a New Index: A Scientific Knowledge Layer over Lexical Search

    [https://arxiv.org/abs/2607.28229](https://arxiv.org/abs/2607.28229)

    该论文提出EMBL AI LIBRARIAN，一个基于单个LLM的知识层，将现有词汇检索引擎（如Europe PMC）升级为面向AI智能体的接口，使智能体用自然语言提问即可获得由LLM规划子查询并从论文中精准定位的相关证据，无需构建新索引或学习查询语法。

    

    网络正越来越多地被AI智能体而非人类所访问。每个智能体都需要知识，而在智能体工作流迅速增多的科学领域尤其如此。大型科学文献库已经可以通过成熟的词汇检索引擎访问，但这些接口并非为AI智能体而设计：它们要求关键词和复杂的查询语法，并返回整篇论文，因此每个智能体都必须学习查询语法、发起多次检索，并阅读整篇文章才能找到所需的证据。我们提出了EMBL AI LIBRARIAN，这是一个为AI智能体升级词汇检索接口的知识层：智能体用自然语言提问，即可获得能够回答该问题的证据。单个LLM协调整个知识检索过程：它规划由搜索引擎执行的互补子查询，然后阅读选定的论文并定位相关证据。我们在Europe PMC（一个开放的词汇检索引擎）上实现了LIBRARIAN。

    arXiv:2607.28229v2 Announce Type: replace-cross  Abstract: The web is increasingly accessed by AI agents rather than humans. Every agent needs knowledge, and nowhere more so than in science, where agentic pipelines are proliferating. Large scientific corpora are already reachable through mature lexical search engines, but these interfaces are not built for AI agents: they expect keywords and complex syntax and return whole papers, so every agent must learn the query syntax, issue several searches, and read entire articles to find the evidence it needs. We introduce EMBL AI LIBRARIAN, a knowledge layer that upgrades lexical search interfaces for AI agents: an agent asks in natural language and receives evidence that answers it. A single LLM orchestrates the whole knowledge retrieval process: it plans complementary subqueries executed by the search engine, then reads the selected papers and locates the relevant evidence. We instantiate LIBRARIAN on Europe PMC, an open lexical search engi
    
[^363]: QC PRISM 搜索：用于发现稀有动力学区域的量子与经典查询方法

    QC PRISM Search: Quantum and Classical Query Methods for Finding Rare Dynamical Regimes

    [https://arxiv.org/abs/2607.21995](https://arxiv.org/abs/2607.21995)

    提出了QC PRISM Search框架，在统一候选池、评分、阈值、验证器与成本核算的条件下公平比较经典与量子首中搜索方法，以高效定位非线性ODE模拟器中罕见的关键动力学转变参数。

    

    在非线性常微分方程（ODE）模拟器中，研究人员常常需要定位某一个参数设置，使系统的长时间行为发生突变：例如沉默的神经元开始放电、阻尼摆进入持续旋转，或平滑的流动变得混沌。当合格参数仅占有限候选库的一小部分时，无引导的筛选几乎会拒绝每一次模拟。量子振幅放大有望在无结构库上实现平方级的查询次数缩减，然而抽象的oracle调用计数忽略了可观测得分反馈、阈值校准、标签错误以及物理电路成本等问题。我们提出了QC PRISM Search（QC-PHAST），这是一个公平的基准测试与策略选择框架，用于在有限库内比较经典与量子的首中搜索方法。我们将候选池、临界性得分、阈值规则、精确验证器以及成本核算保持固定……

    arXiv:2607.21995v2 Announce Type: replace-cross  Abstract: In nonlinear ordinary differential equation (ODE) simulators, researchers often need to locate one parameter setting where long-time behavior flips abruptly: a silent neuron starting to spike, a damped pendulum tipping into continuous rotation, or a smooth flow turning chaotic. When qualifying parameters occupy only a small fraction of a finite candidate library, unguided screening rejects nearly every simulation. Quantum amplitude amplification promises a quadratic query reduction over unstructured libraries, yet abstract oracle counts omit observable score feedback, threshold calibration, label errors, and physical circuit costs.   We introduce \emph{\qcprism{} Search} (\emph{\qcphastexpanded{}}), a fair benchmarking and policy-selection framework comparing classical and quantum first-hit search inside a finite library. We hold the candidate pool, criticality score, threshold rule, exact verifier, and cost accounting fixed ac
    
[^364]: 通过局部保真正则化实现介观形态神经网络的忠实解释

    Faithful Interpretations for Mesomorphic Neural Networks via Local Fidelity Regularization

    [https://arxiv.org/abs/2606.29951](https://arxiv.org/abs/2606.29951)

    针对可解释介观神经网络中生成的线性权重可能坍缩到截距或单一系数而失去解释意义的问题，提出局部保真正则化（LFR），迫使生成的线性模型忠实反映网络预测对输入特征的真实依赖关系。

    

    可解释介观形态神经网络（IMN）结合了深度神经网络的灵活性与线性模型的可解释性：神经网络为每个数据点生成一个线性模型的权重，由该线性模型产生预测结果。然而，IMN的公式化中没有任何机制保证这些权重能够真正描述预测对特征的依赖方式。我们证明，网络可以将整个预测置于截距项或单个系数中而不损失任何精度，并且原始公式中的L₁惩罚实际上会鼓励这种退化的坍缩。为了防止这种情况，我们提出了局部保真正则化（LFR），这是一种惩罚项，要求在某数据点处生成的线性模型能够复现网络自身在该点通过SMOTE式插值得到的合成邻居处的预测。我们证明LFR等价于生成的权重与局部斜率之间的加权平方距离……（原文摘要在此处截断）

    arXiv:2606.29951v2 Announce Type: replace  Abstract: Interpretable Mesomorphic Neural Networks (IMNs) combine the flexibility of deep neural networks with the interpretability of linear models: a neural network generates, for each data point, the weights of a linear model that produces the prediction. However, nothing in the IMN formulation ensures that these weights describe how the prediction actually depends on the features. We show that the network can place the entire prediction in the intercept or in a single coefficient without any loss in accuracy, and that the L_1 penalty of the original formulation actively rewards this degenerate collapse. To prevent it, we propose Local Fidelity Regularization (LFR), a penalty that requires the linear model generated at a data point to reproduce the network's own predictions at synthetic neighbours obtained by SMOTE-style interpolation. We prove that LFR equals a weighted squared distance between the generated weights and the local slope of
    
[^365]: 扩散积分梯度：可控路径生成实现灵活特征归因

    Diffusion Integrated Gradients: Controllable Path Generation for Flexible Feature Attribution

    [https://arxiv.org/abs/2606.22314](https://arxiv.org/abs/2606.22314)

    本文提出扩散积分梯度，将归因路径生成重新表述为条件生成建模问题，通过扩散模型学习 Stick-Breaking 过程生成的路径分布，并利用引导采样嵌入用户指导，从而实现可控且高质量的特征归因。

    

    基于路径的归因方法（如积分梯度）因其强大的公理化性质以及通过沿从基线到输入的路径积分梯度来将模型预测归因于输入特征的有效性而被广泛采用。然而，归因路径的选择在很大程度上影响解释的质量，而现有方法依赖于固定的或手工设计的路径，这些路径常常产生噪声较大或失真的归因结果。为了解决这一局限性，我们提出了扩散积分梯度，这是一种将路径生成重新表述为条件生成建模问题的新方法。DiffIG 首先训练一个扩散模型来学习由 Stick-Breaking 过程生成的路径分布，然后采用引导采样在采样过程中嵌入用户指导。我们证明了 DiffIG 在定量评估上达到或超越了现有的基于路径的方法，实现了可感知的……

    arXiv:2606.22314v3 Announce Type: replace-cross  Abstract: Path-based attribution methods such as Integrated Gradients (IG) are widely adopted for their strong axiomatic properties and effectiveness in attributing model predictions to input features by integrating gradients along a path from a baseline to the input. However, the choice of the attribution path largely affects the quality of explanations, and existing approaches rely on fixed or hand-crafted paths that often produce noisy or distorted attributions. To address this limitation, we propose Diffusion Integrated Gradients (DiffIG), a novel method that reformulates path generation as a conditional generative modeling problem. DiffIG first trains a diffusion model to learn a distribution over paths generated from a Stick-Breaking Process, then employs guided sampling to embed user guidance during the sampling procedure. We demonstrate that DiffIG quantitatively matches or outperforms existing path-based methods, achieving perce
    
[^366]: 前缀引导的在线策略蒸馏：从采样轨迹中挖掘黄金轨迹

    Prefix-Guided On-Policy Distillation: Mining Golden Trajectories from Rollouts

    [https://arxiv.org/abs/2606.21994](https://arxiv.org/abs/2606.21994)

    该论文提出PG-OPD框架，利用固定长度前缀的top-k重叠度来估计轨迹的延续价值，从而有选择地分配rollout预算，提升在线策略蒸馏在长程推理场景中的可靠性与效率。

    

    在线策略蒸馏（OPD）通过在学生模型采样的轨迹上施加密集的教师监督来提升推理模型的表现。然而，将OPD扩展到长程推理时暴露出一个可靠性和效率问题：标准OPD为每个候选轨迹分配相同的长时间rollout预算，即便某些轨迹可能很快变得与教师模型弱对齐，只能提供较少有用的监督信号。先前的分析表明，师生兼容性对OPD的成功至关重要，这启发人们将早期前缀的top-k重叠度作为延续价值的代理指标。将低重叠度的轨迹延续至完整的rollout长度，可能会使其在生成过程中进一步偏离教师模型，在增加计算成本的同时只带来有限的蒸馏收益。为解决这一问题，我们提出了前缀引导的在线策略蒸馏（PG-OPD），这是一个通过固定长度前缀来估计延续价值的rollout分配框架。

    arXiv:2606.21994v3 Announce Type: replace  Abstract: On-policy distillation (OPD) improves reasoning models by applying dense teacher supervision on student-sampled trajectories. However, scaling OPD to long-horizon reasoning exposes a reliability and efficiency problem: standard OPD assigns every candidate the same long rollout budget, even though some trajectories may quickly become weakly aligned with the teacher and provide less useful supervision. Prior analyses suggest that teacher-student compatibility is important for OPD success, motivating early-prefix top-k overlap as a proxy for continuation value. Continuing low-overlap trajectories to the full rollout length may cause them to drift further from the teacher as generation proceeds, increasing computational cost while providing limited distillation benefit. To address this, we introduce Prefix-Guided On-Policy Distillation (PG-OPD), a rollout-allocation framework that estimates continuation value from fixed-length prefixes. 
    
[^367]: 纠缠与噪声作为量子核分类器的谱调控旋钮

    Entanglement and noise as spectral knobs of quantum kernel classifiers

    [https://arxiv.org/abs/2606.20183](https://arxiv.org/abs/2606.20183)

    该论文证明，对于量子核分类器，各向同性噪声（如全局去极化噪声）仅等价于重新缩放SVM常数C，调优C后其收益完全消失，因此噪声的真实增益仅来自其各向异性部分，而纠缠则通过谱性质发挥作用。

    

    纠缠和硬件噪声是量子视觉模型中设计者能最直接控制的两个属性，且据报道两者都能改善泛化能力：具有更多纠缠的拟设得分更高，注入的振幅阻尼噪声可将测试准确率提高数个百分点。然而，这些收益究竟来自量子线路本身，还是同样可以通过调节经典分类器获得，此前从未被检验过。我们证明，对于量子核分类器，这两个“旋钮”的行为方式截然相反。任何作用于中心化特征态上各向同性的噪声信道，都恰好等价于对支持向量机（SVM）常数 $C$ 的重新缩放，因此一旦对 $C$ 进行调优，其收益便会消失；全局去极化噪声正是这样一种信道——含噪核在 $C$ 处的预测等同于无噪核在 $(1-p)^2C$ 处的预测。因此，噪声能给已调优分类器带来的增益仅限于其各向异性的部分。我们通过谱（特征值）的角度解释了这两个旋钮……（原文摘要在此处截断）

    arXiv:2606.20183v2 Announce Type: replace  Abstract: Entanglement and hardware noise are the two properties of a quantum vision model that a designer controls most directly, and both have been reported to improve generalization: ansatze with more entanglement score higher, and injected amplitude damping raises test accuracy by several points. Whether these gains come from the quantum circuit or could equally be obtained by tuning the classical classifier has not been tested. We show that, for quantum kernel classifiers, the two knobs behave in opposite ways. Any noise channel that acts isotropically on the centered feature states is exactly a rescaling of the support vector machine (SVM) constant $C$, so its benefit vanishes once $C$ is tuned; global depolarizing noise is such a channel, with the noisy kernel at $C$ predicting as the noiseless kernel at $(1-p)^2C$. What noise can add to a tuned classifier is thus confined to its anisotropic part. We explain both knobs through the eigen
    
[^368]: DiffusionMF：用于序列标注的基于均值场CRF去噪器的离散扩散模型

    DiffusionMF: Discrete Diffusion with Mean-Field CRF Denoisers for Sequence Labelling

    [https://arxiv.org/abs/2606.18856](https://arxiv.org/abs/2606.18856)

    DiffusionMF将线性链条件随机场嵌入离散扩散的每个去噪步骤中，直接对标签评分以施加结构约束，从而在多项序列标注任务上取得最先进的性能。

    

    我们提出了用于序列标注的类别离散扩散方法，并提出了DiffusionMF模型，该模型在每个去噪步骤中嵌入线性链条件随机场（LCRF）。与先前对标签位编码进行扩散的扩散标签器不同，我们的模型直接对标签进行评分，因此解码过程可以施加结构约束；并行的均值场方法使结构化去噪比精确的LCRF推断更快。在多语言词性标注（POS）、CoNLL-2003命名实体识别（NER）、中文分词+词性标注以及将英语依存句法分析转化为标注任务上，分别使用从零训练和预训练的编码器，DiffusionMF在八个设置中的七个取得最佳结果，在第八个设置中与最佳基线的差距在0.05 LAS以内。大部分性能提升来自离散扩散；显式结构带来小幅增益，在没有预训练时增益最大。

    arXiv:2606.18856v4 Announce Type: replace  Abstract: We introduce categorical discrete diffusion for sequence labelling, and DiffusionMF, which places a linear-chain conditional random field (LCRF) inside every denoising step. Unlike prior diffusion taggers, which diffuse bit encodings of tags, our models score labels directly, so decoding can enforce structural constraints; parallel Mean-Field makes structured denoising faster than exact LCRF inference. On multilingual POS, CoNLL-2003 NER, Chinese Seg+POS and English dependency parsing as tagging, with scratch and pretrained encoders, DiffusionMF is best in seven of eight settings and within 0.05 LAS of the best baseline in the eighth. Most of the gain comes from discrete diffusion; explicit structure adds small gains, largest without pretraining.
    
[^369]: 何时轨迹级监督能够支持高效的离线强化学习？

    When Does Trajectory-Level Supervision Permit Efficient Offline Reinforcement Learning?

    [https://arxiv.org/abs/2606.18531](https://arxiv.org/abs/2606.18531)

    该论文提出了 OPAC 悲观 actor-critic 算法，证明在仅有轨迹级结果标签（如任务成败或人类偏好）的弱监督下，通过联合学习潜在每步奖励，可在单策略覆盖下以 Õ(H⁴C_sa/ε²) 条轨迹的样本复杂度找到 ε-最优策略，并给出了匹配的下界。

    

    离线强化学习通常是在过程级奖励监督的假设下进行分析的，然而许多序列决策数据集仅记录轨迹级的结果，例如任务是否成功、最终得分，或两条轨迹之间的人类偏好。我们针对这类反馈下的离线策略优化建立了统计理论。对于每条轨迹仅带一个标量结果标签的累积奖励目标，我们提出了 OPAC——一种悲观的 actor-critic 算法，它在学习 critic 的同时联合学习一个潜在的每步奖励。在有界且条件无偏的结果标签下，在单策略覆盖及所述函数类假设下，OPAC 仅需 Õ(H⁴C_sa/ε²) 条轨迹即可找到 ε-最优策略。相应的最坏情况下的下界与显式的 H、C_sa、ε 因子相匹配，其中对数阶的函数类项被单独分离。该方法还可扩展至成对轨迹偏好反馈。

    arXiv:2606.18531v2 Announce Type: replace-cross  Abstract: Offline reinforcement learning is typically analyzed under process-level reward supervision, yet many sequential decision datasets record only trajectory-level outcomes, such as task success, a final score, or a human preference between two trajectories. We develop a statistical theory of offline policy optimization from such feedback. For the cumulative-reward objective with one scalar outcome label per trajectory, we propose OPAC, a pessimistic actor-critic algorithm that learns a latent per-step reward together with the critic. Under bounded, conditionally unbiased outcome labels, OPAC finds an $\varepsilon$-optimal policy from $\widetilde O(H^4C_{sa}/\varepsilon^2)$ trajectories under single-policy coverage and the stated function-class assumptions. A worst-case lower bound matches the explicit $H,C_{sa},\varepsilon$ factors, with logarithmic function-class terms kept separate. The approach extends to pairwise trajectory pr
    
[^370]: 地理临界点早期预警的时空因果网络诊断

    SpatioTemporal Causal Network Diagnostics for Geographic Tipping Point Early Warning

    [https://arxiv.org/abs/2606.17553](https://arxiv.org/abs/2606.17553)

    该论文提出ST-CND框架，将地理场建模为随时间演化的有向因果网络，利用传递熵构建数据驱动的信息流拓扑、用动态模态分解估计局部恢复率，并结合内部波动、同步性与恢复率等多重信号识别最脆弱的子网络，从而克服了莫兰指数等经典空间指标在地理临界点早期预警中的空间稀释、欧氏假设和相关噪声三大局限。

    

    arXiv:2606.17553v2 公告类型：替换 摘要：生态系统、气候子系统或冰盖中的地理临界点为局部化早期预警带来了严峻挑战。经典空间指标（如莫兰指数 Moran's I）虽然能概括全局空间结构，但在三个问题上存在局限：空间稀释效应、欧几里得几何假设以及相关噪声。本文提出时空因果网络诊断（SpatioTemporal Causal Network Diagnostics, ST-CND）框架，通过将地理场表示为随时间演化的有向因果网络来解决上述三个问题。其核心工作流程为：（1）利用传递熵推断哪些空间节点有助于预测其他节点，以数据驱动的信息流拓扑取代固定的欧几里得邻域；（2）通过动态模态分解估计每个候选子网络内部的局部恢复率；（3）结合三种信号——高内部波动性、高内部同步性以及（缓慢恢复）——来识别最脆弱的子网络。

    arXiv:2606.17553v2 Announce Type: replace  Abstract: Geographic tipping points in ecosystems, climate subsystems, or ice sheets pose severe challenges for localized early warning. Classical spatial indicators such as Moran's I summarize global spatial structure, but they struggle with three issues: spatial dilution, Euclidean assumptions, and correlated noise. This paper introduces SpatioTemporal Causal Network Diagnostics (ST-CND), a framework that addresses these three issues by representing the geographic field as a time-evolving directed causal network. The core workflow is as follows: (1) infer which spatial nodes help predict other nodes via transfer entropy, replacing fixed Euclidean neighborhoods with data-driven information-flow topology; (2) estimate local recovery rates within each candidate subnetwork via dynamic mode decomposition; and (3) identify the most vulnerable subnetwork by combining three signals, namely high internal fluctuation, high internal synchronization, an
    
[^371]: 神经关系程序：统一结构化数据上的查询与神经计算

    Neuro-Relational Programs: Unifying Queries and Neural Computation over Structured Data

    [https://arxiv.org/abs/2606.11946](https://arxiv.org/abs/2606.11946)

    本文提出神经关系程序（NRPs），一种在关系数据库事实上携带向量嵌入的声明式查询语言，通过扩展Datalog规则实现嵌入的组合、聚合与转换，将关系推理与可学习神经组件统一于同一形式体系中。

    

    arXiv:2606.11946v2 公告类型：replace-cross 摘要：在关系数据库上进行深度学习的传统方法是将神经模型（如图神经网络GNN）应用于数据库的图表示。近期的方法则直接在数据库上进行操作，将元组与嵌入向量相关联，并扩展查询机制以联合处理嵌入和关系内容。受这些发展的启发，我们提出了神经关系程序，这是一种面向关系数据库的声明式查询语言，其事实携带数值向量嵌入。NRPs扩展了Datalog风格的规则，增加了组合、聚合和转换嵌入的操作，从而在单一形式体系中交织了关系推理和可学习的神经组件。这为在关系数据上进行神经计算提供了一种通用方法：一个NRP既可以被解读为带有可训练组件的查询计划，也可以被解读为内置关系结构的神经架构。

    arXiv:2606.11946v2 Announce Type: replace-cross  Abstract: The conventional approach to deep learning over relational databases applies neural models, such as Graph Neural Networks (GNNs), to a graph representation of the database. Recent approaches instead operate on databases directly, associating tuples with embeddings and extending query mechanisms to jointly process embeddings and relational content. Inspired by these developments, we introduce Neuro-Relational Programs (NRPs), a declarative query language for relational databases whose facts carry numeric vector embeddings. NRPs extend Datalog-style rules with operations that combine, aggregate, and transform embeddings, thereby interleaving relational reasoning and learnable neural components within a single formalism. This yields a general approach to neural computation over relational data: an NRP can be read both as a query plan with trainable components and as a neural architecture with relational structure built in.   Natur
    
[^372]: 面向刚性与高维常微分方程的稳定且可扩展的概率数值求解器

    Stable and Scalable Probabilistic Numerical Solvers for Stiff and High-Dimensional ODEs

    [https://arxiv.org/abs/2606.08203](https://arxiv.org/abs/2606.08203)

    本文提出无矩阵更新步骤与迭代重线性化两种互补策略，开发出既稳定又能线性扩展的概率ODE求解器，解决了刚性与高维常微分方程求解中稳定性与可扩展性不可兼得的难题。

    

    基于滤波的常微分方程（ODE）概率数值求解器已被确立为一种灵活高效的仿真框架，并具备内建的数值不确定性量化能力。然而，既刚性又高维的问题仍然是一个挑战，因为现有方法要么稳定但在ODE维度上具有立方级的计算成本，要么以牺牲稳定性为代价来实现线性扩展。本文弥补了这一空白，开发了既稳定又可扩展的概率ODE求解器。我们提出了两种互补的策略：首先，我们开发了一种无矩阵更新步骤，利用雅可比向量积、迭代线性求解器和随机协方差估计来实现线性扩展，同时保持稳定性；其次，我们提出迭代重线性化，在不牺牲可扩展性的前提下进一步提高稳定性，使概率ODE求解器成为完全隐式方法。

    arXiv:2606.08203v2 Announce Type: replace-cross  Abstract: Filtering-based probabilistic numerical solvers for ordinary differential equations (ODEs) have been established as a flexible and efficient simulation framework with built-in numerical uncertainty quantification. However, problems that are both stiff and high-dimensional remain a challenge, as current methods are either stable and have cubic cost in the ODE dimension, or scale linearly at the expense of stability. In this paper, we close this gap and develop probabilistic ODE solvers that are both stable and scalable. We propose two complementary strategies. First, we develop a matrix-free update step that uses Jacobian-vector products, iterative linear solvers, and stochastic covariance estimation to enable linear scaling, all while retaining stability. Second, we propose iterative re-linearization to further improve stability without sacrificing scalability, turning probabilistic ODE solvers into fully implicit methods. We e
    
[^373]: 学习不该插补什么：面向有意义缺失的不确定性感知扩散框架

    Learning What Not to Impute: An Uncertainty-Aware Diffusion Framework for Meaningful Missingness

    [https://arxiv.org/abs/2606.05073](https://arxiv.org/abs/2606.05073)

    该论文提出Diff-Joint框架，利用扩散模型联合建模表格数据与潜在缺失掩码，并通过不确定性感知聚合来区分“有意义缺失”（应保留）与“观测性缺失”（应插补），从而解决选择性插补这一新问题。

    

    缺失值插补是机器学习中的一项基础任务，现有大多数方法假设所有缺失条目都对应于未被观测到的常规值。然而，在许多真实世界的数据集中，缺失可能来自两种不同的来源：一些条目是有意义地缺失（本质上不存在且在语义上是有效的），而另一些条目则是由于观测过程而缺失，应当被插补。我们将这种区别形式化为一个选择性插补问题，其目标是联合推断哪些缺失条目应当被保留、哪些应当被恢复。为应对这一挑战，我们提出了Diff-Joint，一个基于扩散模型的框架，它将表格数据与潜在的缺失掩码进行联合建模。该方法在条件采样和不确定性感知聚合之间交替进行，以迭代地细化插补值和缺失标签。在合成数据和真实数据上的实证结果表明了该方法的有效性。

    arXiv:2606.05073v2 Announce Type: replace  Abstract: Missing value imputation is a fundamental task in machine learning, with most existing methods assuming that all missing entries correspond to unobserved regular values. In many real-world datasets, however, missingness may arise from two distinct sources: some entries are meaningfully missing (intrinsically absent and semantically valid), while others are missing due to the observation process and should be imputed. We formalize this distinction as a selective imputation problem, where the goal is to jointly infer which missing entries should be preserved and which should be recovered. To address this challenge, we propose Diff-Joint, a diffusion-based framework that jointly models tabular data together with a latent missingness mask. The method alternates between conditional sampling and uncertainty-aware aggregation to iteratively refine both imputed values and missingness labels. Empirical results on synthetic and real-world data
    
[^374]: 纹理驱动视觉学习中的低频捷径

    Low-Frequency Shortcuts in Texture-Driven Visual Learning

    [https://arxiv.org/abs/2606.03493](https://arxiv.org/abs/2606.03493)

    纹理驱动的视觉学习存在基于低频成分的捷径学习问题，剪除低频成分可使同分布准确率提升最多10%、分布外准确率提升最多40%。

    

    神经网络存在捷径学习问题，即学到的特征在训练集上泛化良好，但在同分布（ID）或分布外（OOD）测试集上却无法良好泛化。现有研究均基于少数形状驱动的标准基准，然而许多应用领域是纹理驱动的。在本工作中，我们对纹理驱动领域进行了捷径学习分析，并与标准基准进行了比较。我们表明，纹理驱动领域受到低频捷径的影响：尽管高频成分（HFC）具有更强的预测能力，但网络大部分决策是基于少数频谱行为偏斜的低频成分（LFC）做出的。从训练集和测试集中剪除低频成分（LFC）可以缓解这种捷径问题，并提供更平衡的频谱行为，在算法和真实世界领域中，将ID准确率提升多达10%，OOD准确率提升多达40%。

    arXiv:2606.03493v2 Announce Type: replace-cross  Abstract: Neural networks suffer from shortcut learning, where learned features generalize well to the training set but not to in-distribution (ID) or out-of-distribution (OOD) test sets. Existing studies are all based on a few standard benchmarks, which are shape-driven. Numerous application domains, however, are texture-driven. In this work, we present shortcut learning analysis for texture-driven domains and compare it with that of a standard benchmark. We show that texture-driven domains suffer from low-frequency shortcuts. They make the majority of their decisions based on a few low-frequency components (LFCs) with a skewed spectral behavior, despite that higher-frequency components (HFCs) have higher predictive power. Pruning LFCs from training and test sets mitigates the shortcut and provides a more balanced spectral behavior, improving the ID accuracy by up to 10% and OOD accuracy by up to 40% under algorithmic and real-world dom
    
[^375]: 在FCR市场中学习竞价：一种“两全其美”的方法

    Learning to Bid in FCR Markets: A Best-of-Both-Worlds Approach

    [https://arxiv.org/abs/2605.31070](https://arxiv.org/abs/2605.31070)

    本文提出一种“两全其美”的组合半赌算法，将报价曲线表示为有向无环图中的路径，使灵活性提供商能够仅利用标准市场反馈在欧洲FCR市场中学习最优竞价策略，并实现对数伪遗憾保证。

    

    在欧洲频率遏制备用（FCR）市场中进行竞价对灵活性提供商而言极具挑战性，因为竞争报价是隐藏的，竞价者只能观察到市场的部分反馈，例如出清价格和中标数量。对于在单一国家活跃的参与者，我们证明了多国FCR出清问题可以重新表述为一个针对内生对手报价向量的重复多单元统一价格拍卖。我们将非递减的报价曲线表示为有向无环图中的路径，并利用这一结构引入了一种“两全其美”的组合半赌算法，该算法可以从标准市场反馈中实现。该算法使用结合最小成本路径预言机的Frank-Wolfe算法来计算其学习更新，并构造可行报价曲线上的分布。在标准间隙条件下，该算法在随机环境中实现了对数伪遗憾，并且预期……

    arXiv:2605.31070v2 Announce Type: replace  Abstract: Bidding in the European Frequency Containment Reserve (FCR) market is challenging for flexibility providers because competing offers are hidden and bidders observe only partial feedback from the market, such as the clearing price and awarded quantity. For a participant active in a single country, we show that the multi-country FCR clearing problem can be recast as a repeated multi-unit uniform-price auction against an endogenous vector of opposing bids. We represent non-decreasing bid curves as paths in a directed acyclic graph and use this structure to introduce a Best-of-Both-Worlds (BOB) combinatorial semi-bandit algorithm implementable from standard market feedback. The algorithm uses the Frank--Wolfe algorithm with a min-cost path oracle to compute its learning update and construct a distribution over feasible bid curves. It achieves logarithmic pseudo-regret in stochastic environments under standard gap conditions and expected 
    
[^376]: 基于最小描述长度的粒球树正则化谱聚类

    Minimum Description Length based Granular-Ball Tree Regularization for Spectral Clustering

    [https://arxiv.org/abs/2605.22410](https://arxiv.org/abs/2605.22410)

    本文提出MDL-GBTRSC方法，通过将基于最小描述长度的粒球树正则化引入谱聚类，利用粒球作为区域描述符构建样本级相似度并传递终端区域结构尺度，在真实与合成数据集上的聚类性能均优于九种对比方法。

    

    本文提出了一种基于最小描述长度的粒球树正则化谱聚类方法（MDL-GBTRSC），这是一种固定聚类数K的方法，它将粒球用作区域描述符来构建样本级相似度矩阵，而不是将其作为简化图的节点。该方法在基于最小描述长度（MDL）的细化准则中引入了互近邻连续性项，以构建粒球层次结构，并在谱划分之前将终端区域的结构尺度传递到原始样本图上。在总共包含109,969个样本的18个真实数据集和20个合成数据集上的实验中，MDL-GBTRSC与九种竞争方法进行了比较。在所有方法均完成运行的17个真实数据集上，MDL-GBTRSC的平均ARI和NMI值分别为0.5998和0.6613，而次高方法的平均值分别为0.5792和0.6285。在20个合成数据集上，它取得的平均ARI和NMI值分别为0.9618和0.9688，相比……

    arXiv:2605.22410v3 Announce Type: replace  Abstract: This paper proposes Minimum Description Length based Granular-Ball Tree Regularized Spectral Clustering (MDL-GBTRSC), a fixed-K method that uses granular balls as regional descriptors for sample-level affinity construction rather than as reduced graph nodes. A reciprocal-neighborhood continuity term is incorporated into an MDL-based refinement criterion to construct a granular-ball hierarchy, and the structural scales of the terminal regions are transferred to the original sample graph before spectral partitioning. Experiments on 18 real and 20 synthetic datasets, comprising 109,969 samples in total, compare MDL-GBTRSC with nine competing methods. On the 17 real datasets completed by all methods, MDL-GBTRSC achieves mean ARI and NMI values of 0.5998 and 0.6613, compared with the next-highest means of 0.5792 and 0.6285, respectively. On the 20 synthetic datasets, it achieves mean ARI and NMI values of 0.9618 and 0.9688, compared with 
    
[^377]: 通过归纳逻辑迈向连贯的机制可解释性

    Towards Coherent Mechanistic Interpretability through Inductive Logic

    [https://arxiv.org/abs/2605.21303](https://arxiv.org/abs/2605.21303)

    提出ILoC方法，利用归纳逻辑编程从电路中学习模型无关的逻辑假设，使机制可解释性发现能够跨模型比较、复用并可证明其泛化关系。

    

    机制可解释性中的电路分析用于识别负责特定模型行为的组件。然而，电路发现的模型特定性质限制了对其进行的系统性比较、组织与复用。我们提出了ILoC（Inductive Logic for Circuits，电路的归纳逻辑），它基于模型无关的属性，使用归纳逻辑编程从发现的电路中学习逻辑假设。每个假设可以跨模型进行评估，以识别满足该假设的组件。同一逻辑表示还支持对独立学习到的假设之间的泛化关系进行证明。我们在来自四个模型家族的10个Transformer模型上，对11种行为评估了ILoC。在每一个模型中，移除由在其他模型中学到的假设所识别的组件，比随机移除或同层移除更能降低电路性能。在200个独立学习的假设中，共证明了550个包含关系。从……学习的假设（摘要在此处截断）

    arXiv:2605.21303v2 Announce Type: replace-cross  Abstract: Circuit analysis in mechanistic interpretability identifies components responsible for specific model behaviours. However, the model-specific nature of circuit findings limits their systematic comparison, organisation and reuse. We propose ILoC (Inductive Logic for Circuits), which learns logical hypotheses from discovered circuits using inductive logic programming over model-independent properties. Each hypothesis can be evaluated across models to identify the components that satisfy it. The same logical representation supports proofs of generalisation between independently learned hypotheses. We evaluate ILoC on 11 behaviours and 10 Transformer models from four families. In every model, removing components identified by hypotheses learned in another model reduces circuit performance more than random or same-layer removals. Among 200 independently learned hypotheses, 550 containment relations are proven. Hypotheses learned fro
    
[^378]: 基于最优传输的跨个体几何结构fMRI字典学习

    Learning fMRI dictionaries across individual geometries via optimal transport

    [https://arxiv.org/abs/2605.20883](https://arxiv.org/abs/2605.20883)

    该论文提出了一种基于融合Gromov-Wasserstein距离与摊销优化的fMRI字典学习方法，无需将个体大脑投影到共同模板即可跨不同几何结构学习字典，从而保留了受试者特有的信息。

    

    字典学习是一种从复杂数据中构建可解释表示的强大工具。当应用于功能磁共振成像数据时，所得到的大脑活动模式可用于多种下游任务，例如大脑活动解码或群体水平分析。然而，个体间大脑几何结构的差异性构成了一个根本性挑战。这一问题通常通过将每个个体的大脑几何结构投影到一个共同模板上来解决，但这样做会丢失受试者特有的信息。在这项工作中，我们提出了一种新颖的fMRI数据字典学习方法，该方法显式地考虑了这种差异性。我们使用基于最优传输的融合Gromov-Wasserstein（FGW）距离来比较具有不同几何结构和特征的图。为了解决在大型图（如从fMRI数据导出的图）上计算多个FGW距离的难题，我们采用了摊销优化方法。

    arXiv:2605.20883v2 Announce Type: replace  Abstract: Dictionary learning is a powerful tool for creating interpretable representations from complex data. When applied to functional magnetic resonance imaging (fMRI) data, the resulting patterns of brain activity can be used for various downstream tasks, such as brain activity decoding or population-level analysis. However, the variability in brain geometry across individuals poses a fundamental challenge. This is usually addressed by projecting each individual brain geometry onto a common template, which removes subject-specific information. In this work, we introduce a novel approach to dictionary learning on fMRI data that explicitly accounts for this variability. We use the optimal transport-based Fused Gromov-Wasserstein (FGW) distance to compare graphs with different geometries and features. To address the challenge of computing multiple FGW distances for large graphs such as those derived from fMRI data, we use amortized optimizat
    
[^379]: InfoFlow：多层Transformer分析框架

    InfoFlow: A Framework for Multi-Layer Transformer Analysis

    [https://arxiv.org/abs/2605.17930](https://arxiv.org/abs/2605.17930)

    本文建立了多层与单层Transformer之间的深度分离理论，证明在检索任务上单层模型需要参数量随序列长度线性增长的指数级代价，而两层模型仅需 O(ε^(-1)) 参数即可达到同等精度，并揭示了softmax注意力只能检索最大得分token等背后的结构性机制。

    

    尽管近期已有工作研究了单层Transformer架构的逼近性质，但对其多层设置的理论理解仍然有限。在本工作中，我们首先建立了一个深度分离结果，表明多层Transformer在某些检索任务上拥有与单层Transformer根本不同的逼近能力：任何单层Transformer都需要至少 Ω(ε^(-k)) 个参数才能达到精度 ε，其中 k 随序列长度 T 线性增长；而每层仅含单个注意力头的两层Transformer最多只需 O(ε^(-1)) 个参数即可达到相同的逼近精度。我们进一步识别出支撑多层逼近能力的两种结构性机制。具体而言，softmax注意力机制只能高效检索获得最大注意力得分的token，这会导致参数代价随序列长度呈指数级增长（摘要内容在此处似乎被截断）。

    arXiv:2605.17930v2 Announce Type: replace  Abstract: While the approximation properties of single-layer Transformer architectures have been studied in recent works, a rigorous theoretical understanding of the multi-layer setting remains limited. In this work, we first establish a depth separation that multi-layer Transformers possess fundamentally different approximation capabilities from single-layer ones on certain retrieval tasks: any single-layer Transformer requires least $\Omega (\varepsilon^{-k})$ parameters to achieve precision $\varepsilon$, where $k$ grows linearly with sequence length $T$, whereas a two-layer Transformer with a single head per layer achieves the same approximation precision with at most $O (\varepsilon^{-1})$ parameters. We further identify two structural mechanisms underlying multi-layer approximation. Specifically, softmax attention can only efficiently retrieve the token attaining the maximum attention score, incurring exponential-in-length parameter cost
    
[^380]: 超越准确率：EEG基础模型的鲁棒性、可解释性与表达能力

    Beyond Accuracy: Robustness, Interpretability and Expressiveness of EEG Foundation Models

    [https://arxiv.org/abs/2605.17562](https://arxiv.org/abs/2605.17562)

    本研究超越传统的干净数据准确率评估，从鲁棒性、可解释性和表达能力三个维度系统评估了六个EEG基础模型，发现没有任何单一模型能在所有失效模式下占优，且模型的归因总体集中于符合已知神经生理学的任务相关脑区。

    

    arXiv:2605.17562v2 公告类型：replace-cross。摘要：EEG基础模型（EEG-FMs）此前主要在干净、分布内的准确率上进行评估，显示出相较于有监督基线仅有的适度提升以及较弱的冻结表征能力。本研究通过在十个数据集上评估六个EEG基础模型和一个有监督基线，从三个分析层面检验这些结论在干净准确率之外是否依然成立：（i）鲁棒性：我们施加了测试时扰动，包括加性噪声、随机及基于区域的通道丢弃，以及特定区域的噪声注入。我们的分析表明，没有任何单一模型能在所有失效模式下占据优势。对噪声最鲁棒的模型在通道丢弃下却是最脆弱的模型之一，而且当通道被直接移除而非零填充时，大部分通道丢弃带来的脆弱性会消失。（ii）可解释性：通过在EEG基础模型中使用归因方法，我们发现这些模型总体上将相关性集中于与已知神经生理学一致的任务相关脑区。

    arXiv:2605.17562v2 Announce Type: replace-cross  Abstract: EEG foundation models (EEG-FMs) have been evaluated predominantly on clean, in-distribution accuracy, demonstrating modest gains over supervised baselines and weak frozen representations. This study examines whether these conclusions hold beyond clean accuracy by evaluating six EEG-FMs and a supervised baseline across ten datasets along three layers of analysis: (i) Robustness: we apply test-time perturbations including additive noise, random and region-based channel dropout and region-specific noise injection. Our analyses show that no single model dominates all failure modes. The most noise-robust model is among the most fragile under channel dropout and much of the dropout fragility disappears when channels are removed rather than zero-padded. (ii) Interpretability: using attribution methods in EEG-FMs, we show that models broadly concentrate relevance on task-appropriate brain regions consistent with known neurophysiology. 
    
[^381]: 你的SaaS是一种保险产品：来自AI订阅的精算框架与实证证据

    Your SaaS Is an Insurance Product: An Actuarial Framework and Empirical Evidence from AI Subscriptions

    [https://arxiv.org/abs/2605.16699](https://arxiv.org/abs/2605.16699)

    该论文提出将SaaS（尤其是AI订阅服务）视为保险产品的精算框架，并通过对数十亿次API调用的实证分析证明：使用量上限会逆转客户池汇聚的经济逻辑，使服务现有客户比扩大客户规模更有价值，同时给出了准备金规模的计算方法。

    

    使用量上限可以使汇聚现有客户更具价值，同时降低扩大客户池所带来的收益。我们推导出了这种价值逆转的条件，并在两个AI工作负载中进行了实测。在对Chutes平台55.1亿次调用记录的重放分析中，每日配额在41周中的35周内提高了通过汇聚节省的独立安全边际比例，并在全部41周中都降低了扩大客户池的收益。将账户范围从随机一半扩展到全部客户，在上限引入前使每个账户的波动中位数降低了22.3%，而在上限引入后仅降低1.2%；在FreeInference上的相应降幅分别为23.9%和21.4%。匹配组合规模后，两个服务之间的排序发生了逆转。在受控模拟中，共享成本冲击使组合成本的99百分位数上升9.6%，同时保持每个账户的成本分布不变。我们还展示了在确定准备金规模时如何计入预期贡献。这些调用轨迹衡量的是工作负载，而金融示例……（摘要原文在此处截断）

    arXiv:2605.16699v2 Announce Type: replace  Abstract: A usage cap can make pooling current customers more valuable while reducing the benefit of expanding the pool. We derive the condition for this reversal and measure it in two AI workloads. In a replay of 5.51 billion calls on Chutes, a daily allowance increased the fraction of separate safety margins saved by pooling in 35 of 41 weeks. It reduced the benefit of expanding the pool in all 41. Moving from a random half of the accounts to the full roster reduced fluctuation per account by a median 22.3% before the cap and 1.2% after it. The corresponding reductions on FreeInference were 23.9% and 21.4%. Matching portfolio size reversed the ordering across services. In a controlled simulation, a shared cost shock raises the 99th percentile of portfolio cost by 9.6% while preserving every account's cost distribution. We show how to credit expected contribution when sizing a reserve. The traces measure workload, while the financial examples
    
[^382]: 高能效模拟循环计算的软硬件协同设计

    Hardware-Software Co-Design of Energy-Efficient Analog Recurrent Computations

    [https://arxiv.org/abs/2605.15216](https://arxiv.org/abs/2605.15216)

    本文提出软硬件协同设计方法，证明了具有离散输出和迟滞动力学的双稳态记忆循环单元（BMRU）可基于第一性原理实现超低功耗的电流模式模拟电路，突破了模拟循环神经网络因噪声累积而被认为不切实际的传统观念。

    

    从环境传感器到生物医学植入设备，“永远在线”的AI应用需要超低功耗。模拟电路为实现亚微瓦级推理提供了一条途径，然而模拟神经网络推理大多局限于前馈架构：由于时间反馈导致的噪声累积，将其扩展到循环动力学一直被认为是不切实际的。我们证明，软硬件协同设计可以为某类循环单元突破这一障碍。具体而言，我们发现双稳态记忆循环单元——一类具有离散值输出和迟滞动力学的循环神经网络（RNN）——可以进行超低功耗的电流模式模拟实现，我们基于第一性原理设计了该电路。所得电路在学习到的每个参数与电路元件之间建立了一一对应关系。离散输出将模拟误差限制在每个单元的近阈值事件中。

    arXiv:2605.15216v4 Announce Type: replace-cross  Abstract: Always-on AI applications, from environmental sensors to biomedical implants, require ultra-low power consumption. Analog circuits offer a path to sub-microwatt inference, yet analog neural network inference has mostly been limited to feedforward architectures: extending it to recurrent dynamics has been considered impractical due to noise accumulation through temporal feedback. We show that hardware-software co-design avoids this barrier for a class of recurrent cells. Specifically, we identify that Bistable Memory Recurrent Units (BMRUs), a class of Recurrent Neural Networks (RNNs) with discrete-valued outputs and hysteretic dynamics, admit an ultra-low power current-mode analog implementation which we design from first principles. The resulting circuit establishes a one-to-one correspondence between each learned parameter and a circuit element. The discrete outputs confine analog errors to near-threshold events at each cell 
    
[^383]: 自然综合：利用大型推理模型超越反应式综合工具

    Natural Synthesis: Outperforming Reactive Synthesis Tools with Large Reasoning Models

    [https://arxiv.org/abs/2605.15131](https://arxiv.org/abs/2605.15131)

    该论文提出一种将大型推理模型与模型检测器相结合的神经符号反应式综合方法，在综合竞赛基准上超越现有专用工具并扩展至不可判定的参数化系统，同时通过自动形式化技术让用户能够用自然语言代替时序逻辑编写规范。

    

    反应式综合（Reactive synthesis），即从逻辑规范自动构建硬件电路的问题，是形式验证领域长期存在的挑战。这一问题难以攻克的原因有二：其一是算法本身非常困难，其二是手工编写形式规范出了名地困难。在本文中，我们从问题的两个方面同时入手。在算法方面，我们提出了一种神经符号方法，将大型推理模型与模型检测器相结合，通过可靠的符号反馈迭代式地修复综合生成的 Verilog 实现。我们的方法在年度综合竞赛中解决基准问题的数量超过了最优秀的专用工具，并且扩展到了参数化系统的构建——这是一个已知不可判定的问题。在规范方面，我们引入了一个自动形式化步骤，将规范编写任务从时序逻辑转移到自然语言，并引入了一个手工构建的自然语言规范数据集……

    arXiv:2605.15131v2 Announce Type: replace  Abstract: Reactive synthesis, the problem of automatically constructing a hardware circuit from a logical specification, is a long-standing challenge in formal verification. It is elusive for two reasons: It is algorithmically hard, and writing formal specifications by hand is notoriously difficult. In this paper, we tackle both sides of the problem. For the algorithmic side, we present a neuro-symbolic approach to reactive synthesis that couples large reasoning models with model checkers to iteratively repair a synthesized Verilog implementation via sound symbolic feedback. Our approach solves more benchmarks than the best dedicated tools in the annual synthesis competition and extends to constructing parameterized systems, a problem known to be undecidable. On the specification side, we introduce an autoformalization step that shifts the specification task from temporal logic to natural language and introduce a hand-authored dataset of natur
    
[^384]: Uni-GraphLLM：面向多领域多任务图对齐指令微调的统一图大语言模型

    Uni-GraphLLM: Unified Graph Large Language Model for Multi-Domain Multi-Task Graph Alignment Instruction Tuning

    [https://arxiv.org/abs/2605.12197](https://arxiv.org/abs/2605.12197)

    该论文提出Uni-GraphLLM，通过将多领域多任务GNN编码器的表示与LLM词元空间对齐以获得统一的图词元，首次实现了跨领域、跨任务的图对齐指令微调，使图语言模型能够在多样化图数据上泛化。

    

    利用图神经网络（GNN）作为图编码器，并通过对齐指令微调将所得表示与大型语言模型（LLM）对齐，已成为构建图语言模型（GLM）的主流范式，这种方式结合了LLM的泛化能力与GNN的结构建模能力。然而，现有采用GNN作为图编码器的GLM在很大程度上忽视了将跨领域、跨任务的GNN编码表示与LLM词元空间对齐以获得统一图词元的问题，从而限制了其在多样化图数据上的泛化能力。为弥合这一差距，我们旨在将多领域、多任务的GNN编码器融入GLM，并将其表示与LLM对齐，以实现多领域多任务的图对齐指令微调。这一对齐问题尚未被充分探索，并面临两个关键挑战：1）学习GNN编码的表示……（原文摘要到此截断）

    arXiv:2605.12197v2 Announce Type: replace  Abstract: Leveraging Graph Neural Networks (GNNs) as graph encoders and aligning the resulting representations with Large Language Models (LLMs) through alignment instruction tuning has become a mainstream paradigm for constructing Graph Language Models (GLMs), combining the generalization ability of LLMs with the structural modeling capacity of GNNs. However, existing GLMs that adopt GNNs as graph encoders largely overlook the problem of aligning GNN-encoded representations across domains and tasks with the LLM token space to obtain unified graph tokens, thereby limiting their ability to generalize across diverse graph data. To bridge this gap, we aim to incorporate a multi-domain, multi-task GNN encoder into GLMs and align its representations with LLMs to enable multi-domain, multi-task graph alignment instruction tuning. This alignment problem remains underexplored and poses two key challenges: 1) learning GNN-encoded representations that a
    
[^385]: MicroDiffuse3D：一个用于3D显微镜成像恢复的基础模型

    MicroDiffuse3D: A Foundation Model for 3D Microscopy Imaging Restoration

    [https://arxiv.org/abs/2605.08566](https://arxiv.org/abs/2605.08566)

    提出了MicroDiffuse3D——首个用于3D显微镜图像恢复的预训练基础模型，能够从高吞吐量采集的低分辨率退化数据中恢复高质量三维结构，在3D超分辨率、联合退化恢复和低信噪比去噪等任务中均优于现有基线方法。

    

    化学成像能够在无需标记的情况下实现细胞、组织和生命系统的可视化，同时提供传统荧光显微镜难以获得的直接生化信息。尽管化学成像在术中诊断、药物反应分析等应用中前景广阔，但其更广泛的应用仍受到数据采集速度慢的限制，尤其是在三维成像方面。我们提出了MicroDiffuse3D，这是一个用于3D显微镜图像恢复的预训练基础模型，能够从以大幅提高的采集通量所获得的退化低分辨率测量数据中恢复高质量的体积结构。我们在三种具有挑战性的恢复场景中评估了MicroDiffuse3D，包括在16倍体积稀疏采样下的3D超分辨率、分辨率与噪声的联合退化，以及低信噪比（SNR）条件下的3D去噪，该模型在这些场景中均相比强基线方法取得了明显优势。

    arXiv:2605.08566v2 Announce Type: replace-cross  Abstract: Chemical imaging enables label-free visualization of cells, tissues and living systems while providing direct biochemical information that is difficult to obtain with conventional fluorescence microscopy. Despite its promise in applications ranging from intraoperative diagnosis to drug-response analysis, its broader use remains limited by slow data acquisition, particularly for three-dimensional imaging. Here we present MicroDiffuse3D, a pretrained foundation model for 3D microscopy image restoration that recovers high-quality volumetric structure from degraded low-resolution measurements acquired at substantially higher throughput. We evaluated MicroDiffuse3D across three challenging restoration settings, including 3D super-resolution under 16-fold volumetric sparsity, joint degradation in resolution and noise, and 3D denoising in the low signal-to-noise ratio (SNR) regime, where the model delivered clear gains over strong bas
    
[^386]: TARO：以扩散模型作为净化器的时序对抗矫正优化

    TARO: Temporal Adversarial Rectification Optimization Using Diffusion Models as Purifiers

    [https://arxiv.org/abs/2605.08440](https://arxiv.org/abs/2605.08440)

    提出TARO推理时对抗净化方法，利用扩散轨迹上多个去噪视角构建时序引导的分数先验和由粗到细的残差目标，让高噪声专家提供平滑结构、低噪声专家恢复图像细节，从而兼顾语义保持与抵御自适应攻击的鲁棒性。

    

    基于扩散模型的对抗净化旨在将对抗样本投影回数据流形，但在语义保持与抵御自适应攻击的鲁棒性之间取得平衡仍然具有挑战性。近期研究表明，标准的扩散净化方法在自适应评估下可能失效，而基于测试时分数优化的方法则更具韧性。然而，现有的优化防御通常依赖于单一的扩散噪声区间或统一对待各时间步，忽视了粗粒度与细粒度去噪尺度的不同作用。我们提出了时序对抗矫正优化（TARO），这是一种推理时净化方法，它从扩散轨迹上的多个去噪视角构建时序引导的分数先验。TARO 构建了一个由粗到细的残差目标：高噪声专家提供全局平滑的结构并降低对抗敏感性，而低噪声专家则恢复图像特定的（细节信息……摘要在此处被截断）

    arXiv:2605.08440v2 Announce Type: replace  Abstract: Adversarial purification with diffusion models seeks to project adversarial examples back toward the data manifold, but balancing semantic preservation and robustness against adaptive attacks remains challenging. Recent work shows that standard diffusion purification can fail under adaptive evaluation, while test-time score-based optimization is more resilient. Existing optimization defenses, however, typically rely on a single diffusion noise regime or treat timesteps uniformly, overlooking the distinct roles of coarse and fine denoising scales. We propose Temporal Adversarial Rectification Optimization (TARO), an inference-time purification method that builds a temporally guided score prior from multiple denoising views along the diffusion trajectory. TARO forms a coarse-to-fine residual target: high-noise experts provide globally smoothed structure with reduced adversarial sensitivity, while low-noise experts restore image-specifi
    
[^387]: 归一化残差网络中缩放行为的定性测试风险机制

    A Qualitative Test-Risk Mechanism for Scaling Behavior in Normalized Residual Networks

    [https://arxiv.org/abs/2605.08297](https://arxiv.org/abs/2605.08297)

    本文提出了一个统一理论框架，将归一化残差网络深度扩展带来的缩放行为分解为表示增益、优化增益和泛化迁移，并证明了在零初始化一阶下降条件下扩展后的模型能以高概率获得严格更优的测试风险。

    

    缩放行为，即测试性能通常随着模型规模和数据量的增加而提升，是现代深度学习中的核心经验现象，但其理论基础仍不完整。在本文中，我们研究归一化残差网络中的深度扩展问题：从一个在旧假设类中训练好的模型出发，我们在中间层插入一个新的残差块，并探讨这种扩展何时能够带来可证明的测试风险改进。我们开发了一个统一框架，将该问题分解为表示增益、优化增益和泛化迁移三个部分。首先，在零初始化附近的一阶下降条件下，我们证明扩展后的假设类以高概率包含一个辅助跳板模型，其测试风险严格小于原始模型。其次，在针对后归一化残差架构量身定制的范数控制条件下，我们建立了基于范数的R……

    arXiv:2605.08297v2 Announce Type: replace-cross  Abstract: The scaling behavior, in which test performance often improves as model size and data increase, is a central empirical phenomenon in modern deep learning, yet its theoretical basis remains incomplete. In this paper, we study depth expansion in normalized residual networks: starting from a trained model in an old hypothesis class, we insert a new residual block at an intermediate layer and ask when such an expansion can yield a provable improvement in test risk. We develop a unified framework that decomposes this question into representational gain, optimization gain, and generalization transfer. First, under a first-order descent condition near zero initialization, we prove that the expanded hypothesis class contains an auxiliary jumpboard model with strictly smaller test risk than the original model with high probability. Second, under norm control tailored to post-normalized residual architectures, we establish a norm-based R
    
[^388]: 使用辅助模数学习大规模模加法

    Learning Large-Scale Modular Addition with an Auxiliary Modulus

    [https://arxiv.org/abs/2605.07648](https://arxiv.org/abs/2605.07648)

    本文提出在训练时引入辅助模数 $Kq$ 的无协变量偏移方法，在保持训练与测试输入分布一致的前提下降低模加法学习难度，实现了大规模模加法学习的强可扩展性与样本效率。

    

    学习奇偶函数，以及更一般的模加法，由于其输入敏感性，是一项具有挑战性的机器学习任务。最近的一项研究在加数数量和模数两个维度上大幅扩展了模加法学习的规模。其关键思想是在训练序列中增加零，从而减少有效加数的数量，进而控制训练难度；然而，这会在训练和测试的输入分布之间引发协变量偏移。本研究从理论和实验两方面分析了这一副作用，并提出了一种无协变量偏移的模加法方法。具体而言，我们在训练期间引入一个辅助模数 $Kq$，它降低了回绕频率和问题难度，同时在训练和测试中保持了相同的输入分布。实验表明该方法具有很强的可扩展性和样本效率：即使对于大的输入长度 $N$、大的模数 $q$ 以及小数据集——其中稀疏（摘要原文在此处截断）

    arXiv:2605.07648v2 Announce Type: replace  Abstract: Learning parity functions, more general modular addition, is a challenging machine learning task due to its input sensitivity. A recent study substantially scaled modular addition learning in both the number of summands and the modulus. Its key idea is to increase zeros in training sequences, reducing the effective number of summands and thus controlling training difficulty; however, this induces covariate shift between training and test input distributions. This study theoretically and empirically analyzes this side effect and proposes a covariate-shift-free method for modular addition. Specifically, we introduce an auxiliary modulus $Kq$ during training, which reduces wrap-around frequency and problem difficulty while preserving the same input distribution across training and testing. Experiments show strong scalability and sample efficiency: even for large input length $N$, large modulus $q$, and small datasets -- where the sparse
    
[^389]: 通过保持可行性的图神经网络将最大割问题求解至全局最优

    Solving Max-Cut to Global Optimality via Feasibility-Preserving Graph Neural Networks

    [https://arxiv.org/abs/2605.07113](https://arxiv.org/abs/2605.07113)

    该论文提出一种针对最大割问题、可同时预测原始和对偶可行SDP解的自监督图神经网络，作为轻量级神经代理直接嵌入精确分支定界框架，在保证全局最优的同时大幅降低计算成本。

    

    精确求解困难的组合优化问题通常依赖于强凸松弛，但在分支定界算法中反复求解这些松弛问题可能代价极其高昂。我们关注最大割问题，其中分支定界算法通常使用半定规划（SDP）松弛来为子问题提供界。我们提出了一种针对最大割问题的图神经网络，作为这些SDP求解器的有理论依据的、轻量级的神经代理，可以直接嵌入精确的分支定界框架中。所提出的架构其更新步骤的复杂度为 $\mathcal{O}(n^2 + ne)$，并能同时预测原始和对偶可行的SDP解。原始SDP解可以通过Goemans-Williamson算法转化为可行的最大割解。此外，该模型采用自监督方式训练，无需以已求解的SDP松弛结果作为标签。实验表明，我们的架构能够显著降低分支定界算法的开销。

    arXiv:2605.07113v2 Announce Type: replace  Abstract: Exact solutions to hard combinatorial optimization problems often rely on strong convex relaxations, but repeatedly solving these relaxations inside a branch-and-bound algorithm can be prohibitively expensive. We focus on the Max-Cut problem, where branch-and-bound commonly uses semidefinite programming (SDP) relaxations to bound subproblems. We propose a Max-Cut-specific graph neural network as a principled, lightweight neural proxy for these SDP solvers that can be plugged directly into an exact branch-and-bound framework. The proposed architecture has update steps of complexity $\mathcal{O}(n^2 + ne)$, and predicts both primal- and dual-feasible SDP solutions. The primal SDP solutions yield feasible Max-Cut solutions via the Goemans--Williamson algorithm. In addition, it is trained self-supervisedly without requiring solved SDP relaxations as labels. Empirically, we show that our architecture can substantially reduce the cost of b
    
[^390]: CoMaR：基于保物理对比间隔的特定辐射源识别对标签噪声与定向投毒的防御方法

    CoMaR: Defending Specific Emitter Identification Against Label Noise and Targeted Poisoning via Physics-Preserving Contrastive Margin

    [https://arxiv.org/abs/2605.04721](https://arxiv.org/abs/2605.04721)

    该论文提出CoMaR框架，利用保物理的对比间隔机制，在缺乏干净验证数据且未知标签损坏率的情况下，使特定辐射源识别能够同时抵御非定向标签噪声和定向标签翻转投毒攻击。

    

    特定辐射源识别（SEI）通过从原始基带波形中提取硬件固有的射频指纹来提供物理层认证。大多数现有方法隐含地假设训练集和验证集的标注是准确的。然而，在实际的非合作监测和开放注册场景中，训练与验证标签容易同时受到非定向损坏和定向标签翻转投毒的影响，而防御者既缺乏干净的验证数据，也不知晓标签损坏率的先验信息。在这些约束条件下，现有的鲁棒学习方法与SEI防御手段仍然脆弱：有监督的样本选择会放大确认偏差并牺牲受害类别的可用性；面向视觉领域的对比学习流程无法直接迁移到复数基带波形；而未经校正的邻域投票机制在定向类先验偏移下会崩溃。为了克服这些局限，我们提出了CoMaR，一种……（摘要原文在此处截断）

    arXiv:2605.04721v2 Announce Type: cross  Abstract: Specific Emitter Identification (SEI) provides physical-layer authentication by extracting hardware-intrinsic radio frequency fingerprints from raw baseband waveforms. Most existing approaches implicitly assume accurately annotated training and validation sets. In practical non-cooperative monitoring and open enrollment scenarios, however, training and validation labels are vulnerable to both untargeted corruption and targeted label-flipping poisoning, while the defender lacks clean validation data and prior knowledge of the corruption rate. Existing robust learning and SEI defenses remain vulnerable under these constraints: supervised sample selection amplifies confirmation bias and sacrifices victim availability, vision-oriented contrastive pipelines do not directly transfer to complex baseband waveforms, and uncorrected neighborhood voting collapses under targeted class-prior skew. To overcome these limitations, we propose CoMaR, a 
    
[^391]: 生成式量子启发的Kolmogorov-Arnold本征求解器

    Generative Quantum-inspired Kolmogorov-Arnold Eigensolver

    [https://arxiv.org/abs/2605.04604](https://arxiv.org/abs/2605.04604)

    GQKAE用参数高效的量子启发性Kolmogorov-Arnold网络模块替换GPT风格生成本征求解器中的重型前馈网络，在多种分子体系上以更少的参数达到化学精度的基态能量求解。

    

    高性能计算（HPC）对于连接经典生成模型、量子线路模拟与选择组态相互作用后处理的可扩展量子化学工作流程而言日益重要。我们提出了生成式量子启发的Kolmogorov-Arnold本征求解器（GQKAE），这是生成式量子本征求解器（GQE）在量子化学领域的一种参数高效扩展。GQKAE用混合量子启发的Kolmogorov-Arnold网络模块替代了GPT风格生成本征求解器中参数量庞大的前馈网络组件，从而构成紧凑的HQKANsformer骨干架构。该方法保留了自回归算子选择机制以及量子选择组态相互作用评估流程，同时采用单量子比特数据重上传激活模块来提供富有表现力的非线性映射。在H4、N2、LiH、C2H6、H2O及H2O二聚体上的数值基准测试表明，GQKAE达到了化学精度。

    arXiv:2605.04604v2 Announce Type: replace-cross  Abstract: High-performance computing (HPC) is increasingly important for scalable quantum chemistry workflows that couple classical generative models, quantum circuit simulation, and selected configuration interaction postprocessing. We present the generative quantum-inspired Kolmogorov-Arnold eigensolver (GQKAE), a parameter-efficient extension of the generative quantum eigensolver (GQE) for quantum chemistry. GQKAE replaces the parameter-heavy feed-forward network components in GPT-style generative eigensolvers with hybrid quantum-inspired Kolmogorov-Arnold network modules, forming a compact HQKANsformer backbone. The method preserves autoregressive operator selection and the quantum-selected configuration interaction evaluation pipeline, while using single-qubit DatA Re-Uploading ActivatioN modules to provide expressive nonlinear mappings. Numerical benchmarks on H4, N2, LiH, C2H6, H2O, and the H2O dimer show that GQKAE achieves chemi
    
[^392]: 理解具有全局读出的图神经网络的表达能力

    Understanding the Expressive Power of GNNs with Global Readout

    [https://arxiv.org/abs/2604.22870](https://arxiv.org/abs/2604.22870)

    本文研究了聚合-组合-读出图神经网络（ACR-GNN）的表达能力，证明标准求和聚合与全局读出足以表达无法在 C² 逻辑中刻画的一阶图性质，并提出了两种恢复ACR-GNN与 C² 逻辑可刻画性对应关系的自然途径。

    

    我们研究了基于消息传递的聚合-组合-读出图神经网络（ACR-GNN）的表达能力，特别关注该形式化框架所能表达的一阶（FO）性质。尽管对这一框架进行紧密的逻辑刻画仍是一个困难的开放问题，我们为此做出了两项贡献。第一，我们证明标准的求和聚合与求和读出足以使GNN在有向图和无向图上捕获无法在逻辑 C² 中表达的一阶性质。这加强了Hauke和Wałęga（2026）的已知结果，在他们的工作中聚合函数和读出函数是专门为此任务精心设计的。第二，我们识别出两种恢复ACR-GNN关于 C² 的可刻画性的自然方式：一种选择是限制局部聚合而不对全局读出施加任何限制，另一种是在度有界但规模无界的图上运行ACR-GNN。在这两种情况下（原文摘要在此截断）

    arXiv:2604.22870v2 Announce Type: replace-cross  Abstract: We study the expressive power of message-passing aggregate-combine-readout graph neural networks (ACR-GNNs). In particular, we focus on the first-order (FO) properties expressible by this formalism. While a tight logical characterisation remains a difficult open question, we make two contributions towards answering it. First, we show that standard sum aggregation and readout suffice for GNNs to capture FO properties that cannot be expressed in the logic $C^2$ on both directed and undirected graphs. This strengthens known results by Hauke and Wa{\l}\c{e}ga (2026) where aggregation and readout functions are specially crafted for the task. Second, we identify two natural ways of restoring characterisability (with regard to $C^2$) for ACR-GNNs. One option is to limit local aggregation without imposing restrictions on global readout, whilst the second is to run ACR-GNNs over graphs of bounded degree but unbounded size. In both cases
    
[^393]: 差分隐私模型合并

    Differentially Private Model Merging

    [https://arxiv.org/abs/2604.20985](https://arxiv.org/abs/2604.20985)

    该论文提出两种无需额外训练的后处理方法（随机选择与线性组合），可将一组具有不同隐私权衡的已有模型合并，生成满足任意目标差分隐私要求的新模型，并通过 Rényi 差分隐私核算精确刻画了隐私/效用权衡。

    

    在机器学习中，推理或部署阶段的隐私需求常常因政策、法规或用户偏好的变化而不断演变。在本工作中，我们旨在给定一组在同一数据集上以不同隐私/效用权衡训练得到的现有模型，无需额外训练即可构建一系列模型以满足任意目标差分隐私（DP）要求。我们提出了两种后处理技术，即随机选择和线性组合，以生成满足任意目标隐私参数的最终隐私模型。我们从 Rényi 差分隐私和隐私损失分布的视角，对一般问题以及私有均值估计问题提供了这些方法的隐私核算，其中在私有均值估计中我们精确刻画了隐私/效用权衡并比较了这两种机制。在实验方面，我们在多个模型以及合成……（摘要在此处截断）

    arXiv:2604.20985v3 Announce Type: replace-cross  Abstract: In machine learning, privacy requirements at inference or deployment time often evolve due to changing policies, regulations, or user preferences. In this work, we aim to construct a magnitude of models to satisfy any target differential privacy (DP) requirement without additional training, given a set of existing models trained on the same dataset with different privacy/utility tradeoffs. We propose two post-processing techniques, namely random selection and linear combination, to generate final private models satisfying any target privacy parameter. We provide privacy accounting of these approaches from the lens of R'enyi DP and privacy loss distributions on general problems, as well as on private mean estimation, where we precisely characterize the privacy/utility tradeoffs and compare the two mechanisms. Empirically, we demonstrate the effectiveness of our approaches and validate our analyses on several models and both synt
    
[^394]: 学习为边缘LLM服务缓存LoRA适配器与路由请求

    Learning to Cache LoRA Adapters and Route Requests for Edge LLM Serving

    [https://arxiv.org/abs/2604.16583](https://arxiv.org/abs/2604.16583)

    本文将边缘LLM服务中LoRA适配器的缓存决策与请求路由联合建模为双时间尺度上下文老虎机问题，并提出了POLAR系列算法，在任意上下文和随机设置下分别提供了最坏情况保证与次线性遗憾界。

    

    arXiv:2604.16583v2 公告类型：replace-cross 摘要：大语言模型的边缘部署日益依赖轻量级LoRA适配器库，但GPU内存只能容纳其中一小部分，访问未驻留的适配器会带来额外的加载延迟。这构成一个双时间尺度的在线控制问题：在慢时间尺度上，系统选择哪些适配器保持驻留；在快时间尺度上，系统将每个请求路由到其上下文相关效用事先未知的适配器。这两个决策相互耦合：缓存决定了探索的成本，路由器决定了哪些适配器能获得反馈。我们将这一缓存与路由联合问题表述为双时间尺度上下文老虎机，并开发了三种算法。POLAR将缓存感知路由与固定周期缓存更新相结合，在任意上下文下提供最坏情况保证。POLAR+引入强制探索与周期加倍机制，在随机上下文下实现次线性遗憾……（摘要在此处截断）

    arXiv:2604.16583v2 Announce Type: replace-cross  Abstract: Edge deployment of large language models increasingly relies on libraries of lightweight LoRA adapters, yet GPU memory can hold only a small subset, and accessing non-resident adapters incurs additional loading latency. This creates a two-timescale online control problem: on a slow timescale, the system selects which adapters remain resident, while on a fast timescale it routes each request to an adapter whose context-dependent utility is unknown a priori. The two decisions are coupled: the cache determines the cost of exploration, and the router determines which adapters receive feedback. We formulate this joint caching-and-routing problem as a two-timescale contextual bandit and develop three algorithms. POLAR combines cache-aware routing with fixed-epoch cache updates and provides a worst-case guarantee under arbitrary contexts. POLAR+ incorporates forced exploration and epoch doubling to achieve sublinear regret under stoch
    
[^395]: ProtoTTA：基于原型引导的可解释测试时自适应方法

    ProtoTTA: Explainable Test-Time Adaptation via Prototype Guidance

    [https://arxiv.org/abs/2604.15494](https://arxiv.org/abs/2604.15494)

    该论文提出ProtoTTA框架，首次将可解释模型的原型用于测试时自适应，通过最小化原型相似度熵并结合无标签的原型可靠性估计自适应平衡目标，从而提升基于原型的深度网络在分布偏移下的鲁棒性与可解释性。

    

    依赖原型的深度网络——即可与模型输入相关联的可解释表示——因能在保持高精度的同时具备内在可解释性而受到广泛关注，这使其适用于医疗保健等关键领域。然而，这些原型受限于对训练数据的依赖，削弱了其对分布偏移的鲁棒性。尽管测试时自适应（TTA）通过更新参数和统计量来提升深度网络的鲁棒性，但可解释模型的原型尚未被用于这一目的。我们提出了ProtoTTA，这是一个通用框架，通过最小化原型相似度的二元熵来促进置信的、特定于原型的激活，同时基于对原型可靠性的无标签估计，自适应地平衡该目标与输出熵。我们通过几何滤波和基于原型的加权来稳定这些更新（原文摘要在此处被截断）。

    arXiv:2604.15494v2 Announce Type: replace  Abstract: Deep networks that rely on prototypes---interpretable representations that can be related to the model input---have gained significant attention for balancing high accuracy with inherent interpretability, which makes them suitable for critical domains such as healthcare. However, their prototypes are limited by their reliance on training data, which hampers their robustness to distribution shifts. While test-time adaptation (TTA) improves the robustness of deep networks by updating parameters and statistics, the prototypes of interpretable models have not been explored for this purpose. We introduce ProtoTTA, a general framework that minimizes the binary entropy of prototype similarities to encourage confident, prototype-specific activations, while adaptively balancing this objective with output entropy based on a label-free estimate of prototype reliability. We stabilize these updates by geometric filtering and weighting by prototyp
    
[^396]: Tessera：通过内核粒度解耦释放异构GPU的潜力

    Tessera: Unlocking Heterogeneous GPUs through Kernel-Granularity Disaggregation

    [https://arxiv.org/abs/2604.10180](https://arxiv.org/abs/2604.10180)

    Tessera是首个内核粒度的异构GPU解耦系统，通过从PTX提取内核间依赖、流水线化通信与计算重叠以及工作负载感知调度，显著提升大模型推理在异构GPU集群上的性能与成本效率。

    

    解耦技术将AI工作负载的不同部分映射到不同类型的GPU上，为利用现代异构GPU集群提供了一条途径。然而，现有解决方案在较粗的粒度上运行，并且与特定模型架构紧密耦合，在性能提升方面仍有很大空间。本文提出了Tessera，这是首个通过内核解耦来提升异构GPU上大模型推理性能和成本效率的系统。我们的关键洞察是：单个应用内的各个内核具有多样化的资源需求，使其成为将计算与硬件能力对齐的最合适粒度。Tessera将离线分析与在线自适应相结合：通过从PTX中提取精确的内核间依赖关系来确保正确性，通过流水线执行模型实现通信与计算的重叠，并采用工作负载感知调度与轻量级运行时自适应。

    arXiv:2604.10180v3 Announce Type: replace-cross  Abstract: Disaggregation maps parts of an AI workload to different types of GPUs, offering a path to utilize modern heterogeneous GPU clusters. However, existing solutions operate at a coarse granularity and are tightly coupled to specific model architectures, leaving much room for performance improvement. This paper presents Tessera, the first kernel disaggregation system to improve performance and cost efficiency on heterogeneous GPUs for large model inference. Our key insight is that kernels within a single application exhibit diverse resource demands, making them the most suitable granularity for aligning computation with hardware capabilities. Tessera integrates offline analysis with online adaptation by extracting precise inter-kernel dependencies from PTX to ensure correctness, overlapping communication with computation through a pipelined execution model, and employing workload-aware scheduling with lightweight runtime adaptation
    
[^397]: AViS-Mamba：面向暴力检测的音频状态空间动力学的自适应视觉引导

    AViS-Mamba: Adaptive Visual Steering of Audio State-Space Dynamics for Violence Detection

    [https://arxiv.org/abs/2604.03329](https://arxiv.org/abs/2604.03329)

    该论文提出AViS-Mamba音视频架构，让视觉流通过调制向量和路由门控直接引导音频编码器的状态空间时序动态，并配合自适应AV-InfoNCE对比目标，显著提升遮挡、远距离等困难场景下的暴力检测效果。

    

    当人物交互距离遥远、被遮挡或仅部分可见时，基于视频的自动暴力检测面临挑战。音频可以提供补充证据，但音频本身可能缺失、被配音或被噪声主导，因此核心问题不在于是否使用音频，而在于视觉证据应如何塑造音频的时序处理。我们提出了AViS-Mamba，这是一种基于Mamba的音视频架构，其中视觉流直接主导音频流。在每个音频编码器层，紧凑的视觉表示产生一个调制向量，用于调节编码器的时序算子，同时设置一个路由门控来调节这种干预的强度。与在特征提取后进行融合或重新加权不同，AViS-Mamba让视觉上下文直接塑造音频编码器本身的时序动态。我们进一步提出了自适应AV-InfoNCE，这是一种对比学习目标，用于学习平衡音频到视频与视频到音频之间的对齐……

    arXiv:2604.03329v3 Announce Type: replace-cross  Abstract: Video-based automatic violence detection is challenging when interactions are distant, occluded, or only partially visible. Audio can offer complementary evidence but may itself be absent, dubbed, or dominated by noise, so the central question is not whether to use audio but how visual evidence should shape its temporal processing. We introduce AViS-Mamba, an audiovisual Mamba-based architecture in which the visual stream directly governs the audio stream. At each audio encoder layer, a compact visual representation produces a modulation vector that conditions the encoder's temporal operators, together with a routing gate that regulates the strength of this intervention. Rather than fusing or reweighting features after extraction, AViS-Mamba lets visual context shape the temporal dynamics of the audio encoder itself. We further propose Adaptive AV-InfoNCE, a contrastive objective that learns to balance the audio-to-video and vi
    
[^398]: P²O：策略与提示的联合优化

    P^2O: Joint Policy and Prompt Optimization

    [https://arxiv.org/abs/2603.21877](https://arxiv.org/abs/2603.21877)

    P²O通过将连续策略更新与离散提示演化交替进行，利用GEPA为困难样本演化推理提示并通过上下文蒸馏内化轨迹，有效解决了RLVR中的优势塌缩问题，在六个基准测试上的平均准确率最高超越GRPO基线7.9个百分点。

    

    可验证奖励强化学习（RLVR）能够增强大语言模型（LLM）的推理能力，但存在优势塌缩问题：当一个查询的所有采样结果获得相同奖励时，组方差消失，这在困难样本上危害最大，而扩大采样预算的收益甚微。我们提出策略与提示联合优化方法（P²O），通过将连续的策略更新与离散的提示演化交替进行来缓解这种塌缩。P²O通过成功率阈值挖掘困难样本，使用GEPA为这些样本演化推理提示，并通过上下文蒸馏将引出的轨迹内化——该方法在原始查询下对每条轨迹进行优化，从而消除了推理时的提示需求，同时采用上下文比率掩码（CRM）过滤极端似然比。P²O恢复了关键的优势信号，在六个保留基准测试上的平均准确率最高超过GRPO基线7.9个百分点。

    arXiv:2603.21877v5 Announce Type: replace-cross  Abstract: Reinforcement Learning with Verifiable Rewards (RLVR) enhances Large Language Model (LLM) reasoning but suffers from advantage collapse: when all rollouts of a query receive identical rewards, the group variance vanishes, most damagingly on hard samples, where scaling rollout budgets yields little. We introduce Joint Policy and Prompt Optimization (P$^2$O) to mitigate this collapse by alternating continuous policy updates with discrete prompt evolution. P$^2$O mines hard samples with a success-rate threshold, evolves reasoning prompts for them with GEPA, and internalizes the elicited trajectories via context distillation, which optimizes each trajectory under the original query and thus removes inference-time prompting, with a Context Ratio Mask (CRM) filtering out extreme likelihood ratios. P$^2$O restores critical advantage signals and surpasses the GRPO baseline by up to 7.9 points in average accuracy on six held-out benchma
    
[^399]: 可扩展的物理启发式区域地震波场生成建模

    Scalable Physics-Inspired Generative Modeling of Regional Earthquake Wavefields

    [https://arxiv.org/abs/2603.17403](https://arxiv.org/abs/2603.17403)

    GMFlow是一种在函数空间中构建的物理启发式生成模型，可在数秒内合成高频带达1 Hz的大规模区域地震波场，相比传统物理模拟实现约万倍的推理加速，为地震危险性分析与分布式基础设施设计提供了高效的工程化工具。

    

    地震危险性分析以及空间分布式基础设施（如电网和能源管网）的设计，需要具有真实频率成分和时空相干性的特定场景地震动波场。然而，利用基于物理的模拟来生成不确定性量化所需的大量样本集合，其计算成本高昂，对工程工作流程而言并不实用。为应对这一挑战，我们提出了地震动流模型（Ground-Motion Flow, GMFlow），这是一种在函数空间中构建的物理启发式生成模型，用于对建模频带（最高至1 Hz）内的大规模区域地震波场进行条件合成。该模型在旧金山湾区的模拟地震场景上得到了验证，GMFlow能够在数秒内生成空间上平滑的地震动波场，相比所报告的模拟工作流程实现了约10,000倍的推理时间加速，这为……开辟了道路（原文摘要在此处截断）。

    arXiv:2603.17403v2 Announce Type: replace  Abstract: Earthquake hazard analysis and design of spatially distributed infrastructure, such as power grids and energy pipeline networks, require scenario-specific ground-motion wavefields with realistic frequency content and spatiotemporal coherence. However, producing the large ensembles needed for uncertainty quantification with physics-based simulations is computationally intensive and impractical for engineering workflows. To address this challenge, we introduce Ground-Motion Flow (GMFlow), a physics-inspired generative model formulated in function space for conditional synthesis of large-scale regional earthquake wavefields over the modeled frequency band up to 1~Hz. Validated on simulated earthquake scenarios in the San Francisco Bay Area, GMFlow generates spatially smooth ground-motion wavefields in seconds, achieving an approximately 10,000-fold inference-time speedup relative to the reported simulation workflow, which opens a path t
    
[^400]: 基于行为画像的异构超图多视图注意力融合个性化学习资源推荐

    Multi-View Attention Fusion on Heterogeneous Hypergraph with Behavioral Profiling for Personalized Learning Resource Recommendation

    [https://arxiv.org/abs/2603.13310](https://arxiv.org/abs/2603.13310)

    提出了一种结合行为画像模块与多视图注意力融合的异构超图统一模型，通过捕捉动态学习行为并推断潜在高阶关系来补全超图，在个性化学习资源推荐任务上于五个数据集的绝大多数指标组合中排名第一或第二。

    

    许多现有的基于超图的推荐方法忽视了学习过程中固有的动态行为过程，并且常常过度简化了超图多个视图之间的互补信息。我们提出了一个统一模型，将异构超图构建与行为画像模块及多视图注意力融合模块相结合。行为画像模块旨在捕捉不断演变的行为过程，并推断对超图补全至关重要的潜在高阶关系。多视图融合模块整合来自不同关系视图的信息，丰富整体数据表示。我们在四个公开基准数据集和一个自建数据集上对该框架进行了评估。在我们测试的最高补全比例下，所提出的模型在20个数据集-指标组合中的19个中排名第一或第二。将超图补全比例从0%变化到5%可以提升……（摘要原文在此处截断）

    arXiv:2603.13310v2 Announce Type: replace-cross  Abstract: Many existing hypergraph-based recommendation approaches overlook the dynamic behavioral processes inherent in learning and often oversimplify the complementary information across the multiple views of a hypergraph. We propose a unified model that couples heterogeneous hypergraph construction with a behavioral profiling module and a multiview attention fusion module. The behavioral profiling module is designed to capture evolving behavioral processes and infer latent higher-order relations crucial for hypergraph completion. The multi-view fusion module integrates information from distinct relational views, enriching the overall data representation. We evaluate the framework on four public benchmark datasets and one self-constructed dataset. Under the highest completion ratio we test, the proposed model ranks first or second in 19 of the 20 dataset-metric combinations. Varying the hypergraph completion ratio from 0% to 5% raises
    
[^401]: 用于运动想象脑机接口数据增强的黎曼几何保持变分自编码器

    Riemannian Geometry-Preserving Variational Autoencoder for MI-BCI Data Augmentation

    [https://arxiv.org/abs/2603.10563](https://arxiv.org/abs/2603.10563)

    本文提出黎曼几何保持变分自编码器（RGP-VAE），通过几何映射与复合损失函数生成保持对称正定特性的高保真EEG协方差矩阵，有效用于运动想象脑机接口的数据增强。

    

    本文探讨了为运动想象脑机接口（MI-BCI）应用生成合成脑电图（EEG）协方差矩阵的挑战。目标：我们旨在开发一种生成模型，能够产生高保真的合成协方差矩阵，同时保持其对称正定特性。方法：我们提出了一种黎曼几何保持变分自编码器（RGP-VAE），将几何映射与复合损失函数相结合，该损失函数综合了黎曼距离、切空间重建精度和生成多样性。结果：该模型生成了有效且具有代表性的EEG协方差矩阵，同时学习到一个受试者不变的潜在空间。合成数据被证明对MI-BCI具有实际应用价值，其效果取决于所搭配的分类器。贡献：本工作引入并验证了RGP-VAE作为一种几何保持的EEG协方差矩阵生成模型。

    arXiv:2603.10563v2 Announce Type: replace  Abstract: This paper addresses the challenge of generating synthetic electroencephalogram (EEG) covariance matrices for motor imagery brain-computer interface (MI-BCI) applications. Objective: We aim to develop a generative model capable of producing high-fidelity synthetic covariance matrices while preserving their symmetric positive-definite nature. Approach: We propose a Riemannian geometry-preserving variational autoencoder (RGP-VAE) integrating geometric mappings with a composite loss function combining Riemannian distance, tangent space reconstruction accuracy and generative diversity. Results: The model generates valid, representative EEG covariance matrices, while learning a subject-invariant latent space. Synthetic data proves practically useful for MI-BCI, with its impact depending on the paired classifier. Contribution: This work introduces and validates the RGP-VAE as a geometry-preserving generative model for EEG covariance matric
    
[^402]: 轻量级可扩展的负载分解迁移学习框架

    Lightweight and Scalable Transfer Learning Framework for Load Disaggregation

    [https://arxiv.org/abs/2603.04998](https://arxiv.org/abs/2603.04998)

    本文提出RefQuery框架，通过冻结预训练网络并仅学习紧凑的电器嵌入，让一个共享模型即可服务多个电器，在三个公开数据集上实现了准确性与效率的优异平衡。

    

    非侵入式负载监测（NILM）从总电力测量数据中估计电器级别的用电量。尽管深度学习提高了NILM的准确性，但由于电器特性在不同家庭之间存在差异，跨域泛化仍然具有挑战性。迁移学习可以利用有限的目标数据实现模型自适应，但现有方法往往缺乏部署灵活性、边缘适用性或实时可扩展性。本文提出了RefQuery，这是一个可扩展的多电器NILM框架，它通过紧凑的电器指纹对负载分解进行条件化，使一个共享模型能够服务于多个电器。在目标家庭中，RefQuery保持预训练网络冻结，仅学习每个电器的紧凑嵌入。在三个公开数据集上的实验表明，与准确性导向和边缘导向的基线方法相比，RefQuery在准确性与效率之间实现了良好的权衡。与最准确的Transformer模型相比……

    arXiv:2603.04998v2 Announce Type: replace  Abstract: Non-Intrusive Load Monitoring (NILM) estimates appliance-level consumption from aggregate electrical measurements. Although deep learning has improved NILM accuracy, cross-domain generalization remains challenging because appliance characteristics vary across homes. Transfer learning enables adaptation with limited target data, but existing methods often lack deployment flexibility, edge suitability, or real-time scalability. This paper proposes RefQuery, a scalable multi-appliance NILM framework that conditions disaggregation on compact appliance fingerprints, allowing one shared model to serve multiple appliances. At a target home, RefQuery keeps the pretrained network frozen and learns only a compact per-appliance embedding. Experiments on three public datasets demonstrate that RefQuery delivers a strong accuracy-efficiency trade-off against accuracy-oriented and edge-oriented baselines. Compared with the most accurate Transformer
    
[^403]: BLISSNet：基于深度算子学习的从稀疏传感器测量中快速准确重建流场的方法

    BLISSNet: Deep Operator Learning for Fast and Accurate Flow Reconstruction from Sparse Sensor Measurements

    [https://arxiv.org/abs/2602.24228](https://arxiv.org/abs/2602.24228)

    BLISSNet提出一种两阶段类DeepONet算子学习方法，通过先学基函数再从稀疏测量预测系数并缓存基函数求值，实现了稀疏传感器数据下流场的快速高精度重建，且支持跨分辨率的零样本评估，在Navier–Stokes和准地转基准上优于transformer基线。

    

    从稀疏、不规则的传感器测量中重建流体流场是流体动力学中的一个核心挑战。精确的数据驱动模型通常计算成本高昂，而高效的传统插值方法又难以恢复复杂的流动结构。为解决这一权衡问题，我们提出了BLISSNet，这是一个两阶段的类DeepONet算子，用于稀疏重建以及基于Azouani–Olson–Titi（AOT）nudging的数据同化。BLISSNet首先从完整观测场中学习基函数，然后学习从稀疏测量中预测这些基函数的系数。这种分离设计使得基函数的求值可以被缓存并复用，从而降低在线重建成本，同时支持跨空间分辨率的零样本评估。在Navier–Stokes和准地转基准测试中，BLISSNet相比所评估的基于transformer的基线方法取得了更低的重构误差。在我们测试的大网格（1024×1024）上……

    arXiv:2602.24228v2 Announce Type: replace-cross  Abstract: Reconstructing fluid-flow fields from sparse, irregular sensor measurements is a central challenge in fluid dynamics. Accurate data-driven models are often computationally demanding, while efficient classical interpolation methods struggle to recover complex flow structures. To address this trade-off, we propose BLISSNet, a two-stage DeepONet-like operator for sparse reconstruction and Azouani--Olson--Titi (AOT) nudging-based data assimilation. BLISSNet first learns basis functions from fully observed fields, then learns to predict their coefficients from sparse measurements. This separation allows basis evaluations to be cached and reused, reducing online reconstruction cost while supporting zero-shot evaluation across spatial resolutions. On Navier--Stokes and Quasi-Geostrophic benchmarks, BLISSNet achieves lower reconstruction errors than the evaluated transformer-based baselines. On large grids we tested ($1024\times1024$),
    
[^404]: 阶数是否重要：将鲁棒性定律与鲁棒泛化联系起来

    Does Order Matter : Connecting The Law of Robustness to Robust Generalization

    [https://arxiv.org/abs/2602.20971](https://arxiv.org/abs/2602.20971)

    本文针对任意数据分布（包括等周条件）首次显式建立了鲁棒性定律与鲁棒泛化误差之间的联系，表明鲁棒损失类 Rademacher 复杂度的界可以推出函数类 Lipschitz 性的界。

    

    Bubeck 和 Sellke 提出将鲁棒性定律与鲁棒泛化误差联系起来，并将其作为一个“奇妙的”开放问题。鲁棒性定律指出，过参数化是模型实现鲁棒插值（即函数需满足 Lipschitz 条件）的必要条件。Wu 等人将这一定律推广到任意数据分布，证明了 L = Ω(n^(1/d))。另一方面，鲁棒泛化研究的问题是：较小的鲁棒训练损失是否意味着较小的鲁棒测试损失。这一问题可以借助 Rademacher 复杂度等统计学习技术进行研究。相应地，鲁棒损失类 Rademacher 复杂度的界蕴含着函数类 Lipschitz 性的界。我们针对任意数据分布——包括 Bubeck 和 Sellke 所使用的等周条件——显式地将鲁棒性定律与鲁棒泛化误差联系起来。

    arXiv:2602.20971v4 Announce Type: replace-cross  Abstract: Bubeck and Sellke~\citep{bubeck2021universal} propose the connection between the law of robustness and robust generalization error as a \textit{fantastic} open problem. The Law of Robustness states that overparameterization is necessary for models to interpolate robustly, i.e., the function is required to be Lipschitz. Wu et al.~\citep{wu2023law} extend this law for arbitrary data distributions, proving L = \(\Omega(n^{1/d})\). Robust generalization, on the other hand, asks if small robust training loss implies small robust test loss. This can be studied using statistical learning techniques like Rademacher complexities. Accordingly, a bound on the Rademacher complexity of the robust loss class implies a bound on the Lipschitzness of the function class. We explicitly connect the law of robustness and robust generalization error for arbitrary data distributions -- including the isoperimetry conditions used by Bubeck and Sellke, 
    
[^405]: 通过近端采样器实现约束采样与复合采样

    Constrained and Composite Sampling via Proximal Sampler

    [https://arxiv.org/abs/2602.14478](https://arxiv.org/abs/2602.14478)

    该论文提出基于近端采样器的框架，通过上图提升、割平面方法与拒绝采样，实现了凸集上约束采样及复合密度 $e^{-f-h}$ 的采样，且仅需分离、求值和次梯度预言机，摆脱了对投影和障碍函数的依赖。

    

    我们研究两类对数凹采样问题：约束采样和复合采样。首先，我们考虑在凸集 $K\subset\mathbb R^d$ 上从正比于 $e^{-f}$ 的分布中采样，其中 $f$ 是凸函数。通过上图提升技术，我们将该问题归约为在 $\mathbb R^{d+1}$ 中的凸集上带一维指数倾斜的均匀采样问题。随后，我们将近端采样器应用于提升后的分布。我们利用割平面方法和拒绝采样，开发了其受限高斯预言机的无偏实现，该实现仅需 $K$ 的分离预言机以及 $f$ 的求值和次梯度预言机，而无需依赖投影或障碍函数。其次，我们研究从 $e^{-f-h}$ 中进行复合采样，其中 $f$ 和 $h$ 是闭凸函数。这种结构在贝叶斯推断中自然出现，其中 $f$ 表示数据保真度，$h$ 编码先验信息。通过应用……（摘要原文在此处截断）

    arXiv:2602.14478v2 Announce Type: replace-cross  Abstract: We study two log-concave sampling problems: constrained sampling and composite sampling. First, we consider sampling from a distribution proportional to $e^{-f}$ on a convex set $K\subset\mathbb R^d$, where $f$ is convex. Using an epigraph lifting, we reduce this problem to uniform sampling up to a one-dimensional exponential tilt over a convex set in $\mathbb R^{d+1}$. We then apply the proximal sampler to the lifted distribution. We develop an unbiased implementation of its restricted Gaussian oracle by using the cutting-plane method and rejection sampling, requiring only a separation oracle for $K$ and evaluation and subgradient oracles for $f$, without relying on projections or barrier functions.   Second, we study composite sampling from $e^{-f-h}$, where $f$ and $h$ are closed and convex. This structure arises naturally in Bayesian inference, where $f$ represents data fidelity and $h$ encodes prior information. By applyin
    
[^406]: 固定矩阵乘法预算下的Gram多项式正交化

    Gram-Polynomial Orthogonalization under a Fixed Matrix Product Budget

    [https://arxiv.org/abs/2602.02500](https://arxiv.org/abs/2602.02500)

    该论文提出统一Gram多项式正交化（UGPO）与精度-稳定性引导的结构设计（ASGSD），在固定矩阵乘法预算下突破了Newton–Schulz型正交化在多项式逼近与舍入误差两方面的精度限制，并据此构建了单、双、三阶段的正交化算法。

    

    矩阵正交化是数值线性代数与大规模优化的基础。然而，在固定的矩阵乘法预算下，Newton–Schulz型正交化的精度同时受到多项式逼近与舍入误差的限制。我们分析了这些限制，并提出了一个统一的多项式构造与误差引导结构设计框架。首先，我们提出统一Gram多项式正交化（UGPO），它在精确算术中保持正交不动点，支持指数级的次数增长，并通过Gram节点差分复用扩展了多项式设计空间。其次，我们开发了精度与稳定性引导的结构设计（ASGSD），将多项式逼近界与依赖结构的舍入误差传播分析相结合。第三，在ASGSD的引导下，我们通过联合极小极大系数构造了单阶段、双阶段和三阶段算法（UGPO-1、UGPO-2与UGPO-3）。

    arXiv:2602.02500v4 Announce Type: replace-cross  Abstract: Matrix orthogonalization is fundamental to numerical linear algebra and large-scale optimization. However, under a fixed matrix-product budget, the accuracy of Newton--Schulz-type orthogonalization is limited by both polynomial approximation and rounding errors. We analyze these limitations and propose a unified framework for polynomial construction and error-guided structure design. First, we introduce Unified Gram-Polynomial Orthogonalization (UGPO), which preserves orthogonal fixed points in exact arithmetic, enables exponential degree growth, and expands the polynomial design space through Gram-node difference reuse. Second, we develop Accuracy- and Stability-Guided Structure Design (ASGSD), combining polynomial approximation bounds with structure-dependent rounding-error propagation analysis. Third, guided by ASGSD, we construct one-, two-, and three-stage algorithms (UGPO-1, UGPO-2, and UGPO-3) via joint minimax coefficie
    
[^407]: 有向图上的偶发梯度追踪：去中心化联邦学习的理论视角

    Sporadic Gradient Tracking over Directed Graphs: A Theoretical Perspective on Decentralized Federated Learning

    [https://arxiv.org/abs/2602.00791](https://arxiv.org/abs/2602.00791)

    提出了首个在有向图上运行的偶发梯度追踪算法 Spod-GT，统一了推拉梯度追踪与资源感知异构处理两大研究分支，允许客户端采用各自的梯度计算频率及异构非对称的通信频率，并在放宽假设下给出 $\mathcal{O}(1/K)$ 的共识性与平稳性收敛保证。

    

    去中心化联邦学习（DFL）使拥有本地数据的客户端能够以点对点的方式协作训练一个泛化模型。本文提出了一种新颖的公式化框架，将此前分别解决DFL中重要挑战的两个研究方向统一为特例：（i）用于在有向图上实现稳定收敛的推拉梯度追踪技术，以及（ii）用于处理异构客户端的资源感知方法。我们提出了偶发梯度追踪（Spod-GT），这是首个在有向图上融合上述因素的DFL算法，它支持灵活的（i）客户端特定的梯度计算频率，以及（ii）异构且非对称的客户端间通信频率。我们在放宽的梯度多样性假设下对所提方法进行了严格的收敛性分析，为有向图上的梯度追踪提供了 $\mathcal{O}(1/K)$ 的共识性与平稳性保证。

    arXiv:2602.00791v2 Announce Type: replace  Abstract: Decentralized Federated Learning (DFL) enables clients with local data to collaborate in a peer-to-peer manner to train a generalized model. In this paper, we propose a novel formulation that unifies two branches of work that have separately solved important challenges in DFL as special cases: (i) push-pull gradient tracking techniques for stable convergence over directed graphs and (ii) resource-aware methods for handling heterogeneous client. We propose $\textit{Sporadic Gradient Tracking}$ ($\texttt{Spod-GT}$), the first DFL algorithm that incorporates these factors over directed graphs by allowing flexible (i) client-specific gradient computation frequencies and (ii) heterogeneous and asymmetric inter-client communication frequencies. We conduct a rigorous convergence analysis of our methodology with a relaxed assumption on gradient diversity, providing $\mathcal{O}(1/K)$ consensus and stationarity guarantees for GT over directed
    
[^408]: 在存在节点标识符的情况下，图神经网络的表达能力如何？

    How Expressive Are Graph Neural Networks in the Presence of Node Identifiers?

    [https://arxiv.org/abs/2601.21882](https://arxiv.org/abs/2601.21882)

    本文提出“键不变表达能力”的概念，证明了严格区分图的连续GNN无法从实值键中获得表达能力提升，但当键来自离散封闭空间或允许任意组合函数时，采用求和聚合的GNN即可达到表达完备性。

    

    在图神经网络（GNN）的许多实际应用中，节点配备有充当唯一标识符（键）的特征，例如位置编码或几何属性。在这项工作中，我们研究了这些键如何影响GNN的表达能力。受有限模型理论中序不变可定义性概念的启发，我们引入并形式化了“键不变表达能力”这一概念。我们的结果刻画了GNN能够使用键计算、但仅取决于底层图结构的查询。令人惊讶的是，我们证明了能够严格区分接受图与拒绝图的连续GNN无法从实值键中获得任何表达能力上的提升。相反，当键来自离散封闭空间，或允许使用任意组合函数时，采用求和聚合的GNN变得表达完备。为了建立这些结果，我们利用了组合数学与逻辑工具……

    arXiv:2601.21882v2 Announce Type: replace-cross  Abstract: In many practical applications of Graph Neural Networks (GNNs), nodes are equipped with features that act as unique identifiers (keys), such as positional encodings or geometric attributes. In this work, we investigate how these keys affect the expressive power of GNNs. Inspired by the notion of order-invariant definability in finite model theory, we introduce and formalize the concept of key-invariant expressiveness. Our results characterize the queries that can be computed by GNNs using keys, but which depend only on the underlying graph structure. Surprisingly, we show that continuous GNNs that strictly separate accepted and rejected graphs gain no expressive power from real-valued keys. Conversely, when keys are from a discrete closed space, or when arbitrary combination functions are allowed, GNNs with sum aggregation become expressively complete. To establish these results, we leverage combinatorial and logical tools, inc
    
[^409]: MoHETS：基于异构专家混合的长期时间序列预测

    MoHETS: Long-term Time Series Forecasting with Mixture-of-Heterogeneous-Experts

    [https://arxiv.org/abs/2601.21866](https://arxiv.org/abs/2601.21866)

    MoHETS提出了一种集成稀疏异构专家混合层的仅编码器Transformer，通过结合始终激活的共享深度卷积路径与路由傅里叶专家，在算子类别、感受野和激活角色三个维度上实现异构性，并融合外生信息，从而提升长期多变量时间序列预测能力。

    

    现实世界中的多变量时间序列表现出异构的时间行为，包括周期性结构、局部变化、日历驱动的效应以及非平稳状态，这使得长期预测极具挑战性。稀疏专家混合方法提高了可扩展性和专业化能力，但它们通常依赖同构的MLP专家，难以很好地捕捉时间序列数据中多样的时间动态。我们提出了MoHETS，这是一种集成了稀疏异构专家混合层的仅编码器Transformer架构。MoHE将一个始终激活的共享深度卷积路径（用于保证序列级连续性）与独立应用于潜在patch token的路由傅里叶专家相结合。由此产生的层在三个维度上具有异构性：算子类别、感受野和激活角色。此外，MoHETS还通过专门的交叉注意力机制，使patch表示能够以外生信息为条件。

    arXiv:2601.21866v3 Announce Type: replace-cross  Abstract: Real-world multivariate time series exhibit heterogeneous temporal behavior, including recurring structure, local variation, calendar-driven effects, and non-stationary regimes, making long-horizon forecasting challenging. Sparse Mixture-of-Experts (MoE) approaches improve scalability and specialization, but they typically rely on homogeneous MLP experts that poorly capture the diverse temporal dynamics of time series data. We introduce MoHETS, an encoder-only Transformer that integrates sparse Mixture-of-Heterogeneous-Experts (MoHE) layers. MoHE combines an always-active shared depthwise-convolution path for sequence-level continuity with routed Fourier-based experts applied independently to latent patch tokens. The resulting layer is heterogeneous along three axes: operator class, receptive field, and activation role. MoHETS further conditions its patch representations on exogenous information through a dedicated cross-attent
    
[^410]: 基于轨迹级生成式嵌入的观察模仿学习

    Imitation from Observations with Trajectory-Level Generative Embeddings

    [https://arxiv.org/abs/2601.00452](https://arxiv.org/abs/2601.00452)

    提出TGE方法，利用离线轨迹数据训练的时序扩散模型，在其潜在空间中估计专家状态密度以构建稠密平滑的替代奖励，从而在专家示范稀缺、离线数据与专家分布差异大的情况下实现鲁棒的离线观察模仿学习。

    

    我们考虑离线从观察中模仿学习（LfO）问题，该场景下专家示范稀缺，且可用的离线次优数据与专家行为相距甚远。许多现有的分布匹配方法在这种情形下表现不佳，因为它们施加了严格的支持约束，并依赖脆弱的单步模型，难以从不完美的数据中提取有用信号。为应对这一挑战，我们提出了TGE，一种用于离线LfO的轨迹级生成式嵌入方法，它通过在离线轨迹数据上训练的时序扩散模型的潜在空间中估计专家状态密度，来构建稠密且平滑的替代奖励。通过利用所学扩散嵌入的平滑几何特性，TGE能够捕捉长时程时间动态，并有效弥合不相交支持集之间的差距，即使离线数据在分布上与专家数据截然不同，也能确保稳健的学习信号。

    arXiv:2601.00452v3 Announce Type: replace  Abstract: We consider the offline imitation learning from observations (LfO) where the expert demonstrations are scarce and the available offline suboptimal data are far from the expert behavior. Many existing distribution-matching approaches struggle in this regime because they impose strict support constraints and rely on brittle one-step models, making it hard to extract useful signal from imperfect data. To tackle this challenge, we propose TGE, a trajectory-level generative embedding for offline LfO that constructs a dense, smooth surrogate reward by estimating expert state density in the latent space of a temporal diffusion model trained on offline trajectory data. By leveraging the smooth geometry of the learned diffusion embedding, TGE captures long-horizon temporal dynamics and effectively bridges the gap between disjoint supports, ensuring a robust learning signal even when offline data is distributionally distinct from the expert. E
    
[^411]: 基于博弈比较从观察数据推断机械通气的相对后果

    Inferring Relative Consequences of Mechanical Ventilation from Observational Data Using Game-Based Comparisons

    [https://arxiv.org/abs/2510.15127](https://arxiv.org/abs/2510.15127)

    该论文提出了一种基于博弈比较的方法，利用强化学习从观察性临床数据中推断机械通气策略的相对后果，从而为改进和个性化重症监护中的呼吸管理提供支持。

    

    确定重症监护中机械通气（MV）策略和方案的效果，需要分析临床决策环境中来自异质性患者-呼吸机系统的数据。系统组件之间耦合的多尺度相互作用产生了一个高维状态空间，尽管进行了大量的临床数据收集，该空间仍然采样稀疏。尽管如此，对现有数据的分析对于理解当前的呼吸管理实践、以及生成面向机械通气改进和个性化的可检验假设仍然至关重要。可用数据的规模和复杂性促使人们使用强化学习（RL）来探索与数据一致的反事实轨迹。然而，在实际应用中构建强化学习需要一个具有时空依赖性的奖励过程，该过程定义了状态与后果之间的关系、其对情境的依赖性，以及后果显现的时间延迟……（摘要在此处被截断）

    arXiv:2510.15127v5 Announce Type: replace-cross  Abstract: Identifying the effects of mechanical ventilation (MV) policies and protocols in critical care requires analyzing data from heterogeneous patient-ventilator systems within the clinical decision-making environment. Coupled, multi-scale interactions among system components generate a high-dimensional state space that remains sparsely sampled despite extensive clinical data collection. Analysis of existing data is nevertheless essential for understanding current respiratory management practices and generating testable hypotheses toward MV improvement and personalization. The scale and complexity of available data motivate the use of reinforcement learning (RL) to explore data-consistent counterfactual trajectories. However, formulating RL in practical applications requires a spatiotemporally dependent reward process that defines state-to-consequence relationships, their context dependence, and the delays over which consequences em
    
[^412]: 不要直接告诉答案：在强化学习采样过程中真正引导推理

    Don't Tell the Answer, Truly Guide the Reasoning During RL Rollouts

    [https://arxiv.org/abs/2510.09388](https://arxiv.org/abs/2510.09388)

    该论文提出HINT自适应框架与首个量化指标Affinity，在强化学习训练中用抽象“元提示”替代部分答案泄露来引导模型推理，在保持外部引导与模型策略高兼容性的同时，有效提升大语言模型的长思维链推理能力。

    

    强化学习已成为提升大语言模型长思维链推理能力的关键驱动力。然而，以GRPO为代表的主流方法在任务难度超出模型能力时往往失效，导致奖励稀疏和训练低效。先前的工作尝试利用离策略数据来缓解这一问题，但这类方法常常引入严重的分布失配，使策略更新不稳定。在本工作中，我们识别出导致这些失败的一个核心问题，将其称为“低训练亲和性”，并提出了Affinity——首个用于监测外部引导与模型内在策略之间兼容性的量化指标。为解决该问题，我们提出了HINT，一个旨在提升推理能力的同时显式保持高训练亲和性的自适应框架。首先，HINT不再透露部分答案，而是提供“元提示”，作为抽象的引导线索（原文摘要在此处截断）。

    arXiv:2510.09388v3 Announce Type: replace-cross  Abstract: Reinforcement Learning (RL) has become a key driver for enhancing the long chain-of-thought (CoT) reasoning capabilities of Large Language Models (LLMs). However, prevalent methods like GRPO often fail when task difficulty exceeds model capacity, leading to reward sparsity and inefficient training. Prior work attempts to mitigate this with off-policy data, but such methods often induce severe distributional mismatches that destabilize policy updates. In this work, we identify a core issue underlying these failures, which we term low training affinity, and introduce Affinity, the first quantitative metric for monitoring the compatibility between external guidance and the model's intrinsic policy. To address this, we propose HINT, an adaptive framework designed to enhance reasoning capabilities while explicitly preserving high Affinity. First, instead of revealing partial answers, HINT supplies Meta-Hints, which act as abstract c
    
[^413]: DIVE-Bench：编解码器风格的高帧率视频理解

    DIVE-Bench: Codec-Style High-FPS Video Understanding

    [https://arxiv.org/abs/2509.14199](https://arxiv.org/abs/2509.14199)

    提出了首个高帧率视频理解任务及基准测试 DIVE-Bench，揭示了现有视频大语言模型因低帧率采样而丢弃密集时间信息的局限。

    

    高时间分辨率对于捕捉视频理解中的细粒度动态至关重要，然而当前的视频大语言模型（VLLM）和基准测试主要依赖低帧率采样，丢弃了密集的时间信息。这种设计上的折衷源于逐帧标记化的高昂成本，其会导致冗余计算，且标记数量随视频长度线性增长。虽然这种方式对缓慢变化的内容有效，但这种工程上的权衡严重限制了信息几乎分布在每一帧中的任务，例如需要逐帧推理的教育类或高动态视频。为解决这一空白，我们提出了高帧率视频理解，这是首个专门设计用于评估高帧率下视频理解能力的任务。我们进一步提出了首个基准测试 DIVE-Bench（密集信息视频评估基准），以揭示现有基准的局限性。

    arXiv:2509.14199v3 Announce Type: replace-cross  Abstract: High temporal resolution is essential for capturing fine-grained dynamics in video understanding, yet current video large language models (VLLMs) and benchmarks predominantly rely on low-frame-rate sampling, discarding dense temporal information. This design compromise is driven by the high cost of frame-wise tokenization, which incurs redundant computation and linear growth in token count with video length. While effective for slowly changing content, such engineering trade-offs severely limit tasks where information is distributed across nearly every frame, such as educational or high-motion videos that require frame-by-frame reasoning. To address this gap, we introduce High-FPS Video Understanding, the first task specifically designed to evaluate video comprehension at high frame rates. We further propose the first benchmark, DIVE-Bench (Dense Information Video Evaluation Benchmark), to expose the limitations of existing ben
    
[^414]: 基于梯度的规则归纳用于演化神经模糊网络的联合优化

    Gradient-Based Rule Induction for Joint Optimization of Evolving Neuro-Fuzzy Networks

    [https://arxiv.org/abs/2506.21771](https://arxiv.org/abs/2506.21771)

    本文提出一种应用无关的基于梯度的前件重构方法，实现对神经模糊网络参数与结构的同步联合优化，突破了以往顺序式设计导致的脆弱架构限制，使NFNs能够应用于视觉任务在线强化学习等此前无法触及的场景。

    

    神经模糊网络（NFNs）是一种透明、符号化且通用的函数逼近器，其性能可与传统神经架构相媲美，且其知识能够以语言化的IF-THEN规则形式表达。尽管具备这些优势，其设计过程仍然是一个挑战。现有工作通常通过低效地割裂参数辨识与结构辨识来顺序地构建NFNs，导致过早地锁定于脆弱且欠佳的架构。我们提出了一种与应用无关的方法，称为基于梯度的前件重构（gradient-based antecedent reconfiguration），用于对NFNs的参数与结构进行联合优化。通过认识到NFNs的参数与结构深度耦合、应当同步优化，此前NFNs无法企及的应用场景如今变得可行，例如面向视觉任务的NFNs在线强化学习。联合优化NFNs的有效性在实验上得到了验证。

    arXiv:2506.21771v3 Announce Type: replace  Abstract: Neuro-fuzzy networks (NFNs) are transparent, symbolic, and universal function approximations that perform as well as conventional neural architectures, but their knowledge can be expressed as linguistic IF-THEN rules. Despite these advantages, their design process remains a challenge. Existing work will often sequentially build NFNs by inefficiently isolating parametric and structural identification, leading to a premature commitment to brittle and subpar architecture. We propose an application-independent approach called gradient-based antecedent reconfiguration for the joint optimization of NFNs' parameters and structure. By recognizing that NFNs' parameters and structure should be optimized simultaneously as they are deeply conjoined, settings previously unapproachable for NFNs are now accessible, such as the online reinforcement learning of NFNs for vision-based tasks. The effectiveness of jointly optimizing NFNs is empirically s
    
[^415]: 非线性 $\ell^2$ 正则化最小二乘中的逐点置信度估计

    Pointwise confidence estimation in the non-linear $\ell^2$-regularized least squares

    [https://arxiv.org/abs/2506.07088](https://arxiv.org/abs/2506.07088)

    本文针对非线性 $\ell^2$ 正则化最小二乘的局部极小值点提出了高概率、非渐近的逐点置信界，通过逆 Hessian 加权范数刻画测试点与训练数据的相似度，是经典线性置信区间 $x^{\top}\text{Cov}^{-1}x$ 的非渐近推广。

    

    我们考虑在固定设计的 $\ell^2$ 正则化非线性最小二乘设置下，具有高概率保证的非渐近置信度估计问题。特别地，我们研究了正则化训练损失局部极小值点的置信度估计。我们给出了一个逐点置信界，即该界对于任意给定固定测试输入 $x$ 上的预测均成立。重要的是，所提出的置信界随测试输入在预测器隐式特征空间中与训练数据的相似度而变化（例如，当测试输入远离训练数据分布时，该界会变得很大）。这一理想的特性由包含目标函数逆 Hessian 矩阵的加权范数来刻画，它是线性设置中对应量 $x^{\top} \text{Cov}^{-1} x$ 的推广形式。我们的广义结果可被视为经典置信区间的非渐近对应版本。

    arXiv:2506.07088v3 Announce Type: replace  Abstract: We consider a high-probability non-asymptotic confidence estimation in the $\ell^2$-regularized non-linear least-squares setting with fixed design. In particular, we study confidence estimation for local minimizers of the regularized training loss. We show a pointwise confidence bound, meaning that it holds for the prediction on any given fixed test input $x$. Importantly, the proposed confidence bound scales with similarity of the test input to the training data in the implicit feature space of the predictor (for instance, becoming very large when the test input lies far outside of the training data). This desirable last feature is captured by the weighted norm involving the inverse-Hessian matrix of the objective function, which is a generalized version of its counterpart in the linear setting, $x^{\top} \text{Cov}^{-1} x$. Our generalized result can be regarded as a non-asymptotic counterpart of the classical confidence interval b
    
[^416]: 压缩、规律性、随机性与涌现结构：数据驱动时代对物理复杂性的重新思考

    Compression, Regularity, Randomness and Emergent Structure: Rethinking Physical Complexity in the Data-Driven Era

    [https://arxiv.org/abs/2505.07222](https://arxiv.org/abs/2505.07222)

    该论文提出统一框架，沿规律性、随机性和复杂性三个维度系统组织各类复杂性度量方法，揭示了不可计算性的深层挑战，并将自编码器等现代数据驱动方法定位为经典复杂性理想的实用近似。

    

    复杂性科学提供了大量用于量化不可预测性、结构和信息的度量方法，然而这些度量方法仍缺乏系统性的概念组织。我们提出了一个统一框架，沿着三个相互区别又彼此关联的维度——规律性、随机性和复杂性——来组织统计、算法和动力学类度量方法，将它们置于共同的概念空间中，并讨论其计算可及性与可近似性。这一分类体系揭示了不可计算性带来的深层挑战，并突出现代数据驱动方法（包括自编码器、潜在动力学模型、符号回归和物理信息神经网络）作为经典复杂性理想之实用近似的兴起。潜在空间成为规律提取、噪声管理与结构化压缩相互汇聚的操作平台，从而将理论基础与实际应用连接起来。

    arXiv:2505.07222v2 Announce Type: replace  Abstract: Complexity science offers a wide range of measures for quantifying unpredictability, structure, and information. Yet a systematic conceptual organization of these measures is still missing. We present a unified framework that organizes statistical, algorithmic, and dynamical measures along three distinct but interrelated axes-regularity, randomness, and complexity-situating them in a common conceptual space and discussing their computational accessibility and approximability. This taxonomy reveals the deep challenges posed by uncomputability, and highlights the emergence of modern data-driven methods (including autoencoders, latent dynamical models, symbolic regression, and physics-informed neural networks) as pragmatic approximations to classical complexity ideals. Latent spaces emerge as operational arenas where regularity extraction, noise management, and structured compression converge, bridging theoretical foundations with pract
    
[^417]: 神经网络中的低秩偏好、权重衰减与模型合并

    Low-rank bias, weight decay, and model merging in neural networks

    [https://arxiv.org/abs/2502.17340](https://arxiv.org/abs/2502.17340)

    本文证明了 L2 正则化（权重衰减）下神经网络驻点具有低秩偏好等性质，并利用该性质与训练输入间的正交性实现了多任务网络的模型合并。

    

    我们研究了在 L2 正则化（也称为权重衰减）作用下，神经网络权重矩阵在驻点（优化算法的极限解）处的低秩结构。我们展示了由 L2 正则化诱导的深度神经网络的若干性质。特别地，对于驻点，我们证明了参数与梯度的对齐性、跨层的范数保持性以及低秩偏好——这些性质此前已在梯度下降/梯度流类算法的解的背景下为人所知。实验表明，分析中所作的假设仅轻微影响所观察到的结果。此外，我们研究了由 L2 正则化和低秩偏好所支持的一种多任务学习现象。特别地，我们证明：如果训练两个网络，使得其中一个网络训练集中的输入与另一个网络训练集中的输入近似正交，那么新的……

    arXiv:2502.17340v3 Announce Type: replace  Abstract: We explore the low-rank structure of the weight matrices in neural networks at the stationary points (limiting solutions of optimization algorithms) with $L2$ regularization (also known as weight decay). We show several properties of such deep neural networks, induced by $L2$ regularization. In particular, for a stationary point we show alignment of the parameters and the gradient, norm preservation across layers, and low-rank bias: properties previously known in the context of solution of gradient descent/flow type algorithms. Experiments show that the assumptions made in the analysis only mildly affect the observations.   In addition, we investigate a multitask learning phenomenon enabled by $L2$ regularization and low-rank bias. In particular, we show that if two networks are trained, such that the inputs in the training set of one network are approximately orthogonal to the inputs in the training set of the other network, the new
    
[^418]: 面向癌症治疗的深度生成分子设计模型的通路引导优化

    Pathway-Guided Optimization of Deep Generative Molecular Design Models for Cancer Therapy

    [https://arxiv.org/abs/2411.03460](https://arxiv.org/abs/2411.03460)

    该论文提出利用由微分方程描述的机理通路模型来引导条件或无条件深度生成分子设计过程的优化，从而在标注数据有限的情况下，为癌症治疗生成具有期望性质的类药分子。

    

    arXiv:2411.03460v2 公告类型：替换 摘要：深度生成模型在生成新颖且性质最优的类药分子方面的应用已经变革了药物发现领域。生成式分子设计（GMD）问题可以被表述为在一个巨大的高维结构化分子空间上，对可能代价高昂的黑盒目标函数进行优化的任务。无条件生成模型可以在大型数据集上训练，以学习类药化学空间，但它需要事后优化才能引导生成过程朝向期望的性质。因此，条件生成或许是分子设计的最佳选择，但标注数据的匮乏仍然是在现实应用中部署条件生成模型面临的主要挑战。在这项工作中，我们提出，可以利用机理模型，特别是由微分方程描述的通路模型……（原文摘要在此处被截断）

    arXiv:2411.03460v2 Announce Type: replace  Abstract: The field of drug discovery has been transformed by the application of deep generative models for generating novel and optimal drug-like molecules. The generative molecular design (GMD) problem can be formulated as an optimization task of a potentially expensive black-box objective function over a huge high-dimensional and structured molecular space. An unconditioned generative model can be trained on large datasets to capture a drug-like chemical space, but it requires post hoc optimization to steer generation toward desired properties. Thus, conditioned generation might be the best choice for molecular design, but the limited availability of labeled data remains a major challenge for deploying conditioned generative models in real-world applications. In this work, we propose that guided optimization of a conditioned or unconditioned GMD process can be achieved by using mechanistic models, specifically pathway models described by di
    
[^419]: 三维磁共振指纹成像中自校准的B₁⁺与B₀场不均匀性估计（SAFE）

    Self-calibrated $B_1^+$ and $B_0$ Field Inhomogeneities Estimation (SAFE) in 3D Magnetic Resonance Fingerprinting

    [https://arxiv.org/abs/2312.09488](https://arxiv.org/abs/2312.09488)

    SAFE提出了一种自校准框架，通过从常规MRF数据中提取物理驱动的幅度和相位图像标记，并利用深度学习网络将其映射为定量场图，从而直接估计B₁⁺和B₀场不均匀性，显著提升三维磁共振指纹成像的定量准确性，且具备跨序列、跨厂商的良好泛化能力。

    

    目的：开发SAFE——一种自校准框架，可直接从常规磁共振指纹成像（MRF）采集中估计B₁⁺和B₀场不均匀性，并提高其定量准确性。SAFE采用两步方法：首先，从MRF数据中提取两个基于物理信息的图像标记，生成分别与B₁⁺和B₀场不均匀性高度相关的幅度图像和相位图像；其次，应用深度学习（DL）网络将这些标记映射为定量的场图。SAFE在3T下的3D螺旋投影成像（SPI）MRF脑部采集中进行了测试，网络基于来自健康志愿者和临床人群的多中心、多厂商数据集（N=358）进行训练和验证。结果表明SAFE可通过自适应重训练应用于具有不同信号制备模块和翻转角序列的未见过的MRF序列，而无需额外的训练数据（原文摘要在此处截断）。

    arXiv:2312.09488v2 Announce Type: replace-cross  Abstract: To develop SAFE, a self-calibrated framework to estimate $B_1^+$ and $B_0$ field inhomogeneities directly from conventional Magnetic Resonance Fingerprinting (MRF) acquisitions and improve its quantification accuracy. SAFE utilized a two-step approach. First, two physics-informed image markers are extracted from the MRF data to create a magnitude and a phase image that are highly correlated with $B_1^+$ and $B_0$ inhomogeneities, respectively. Second, a deep learning (DL) network is applied to map these markers to quantitative field maps. SAFE was tested on 3D Spiral Projection Imaging MRF brain acquisition at 3T, where the network was trained and validated across multi-site, multi-vendor dataset (N=358) from healthy volunteers and clinical population. The capability of SAFE to be applied to unseen MRF sequences with different signal preparations and flip-angle trains through adaptively retraining without need of additional tra
    
[^420]: 非平凡节省的不可知成员查询学习：新结果与新技术

    Agnostic Membership Query Learning with Nontrivial Savings: New Results, Techniques

    [https://arxiv.org/abs/2311.06690](https://arxiv.org/abs/2311.06690)

    本文针对不可知学习前沿的试金石类提出了多个带成员查询的高效学习算法，其中核心成果是为由至多 n^0.99 个次对数度 k 多项式阈值函数门组成的电路给出了运行时间 2^(n-s(n))（节省量 s(n) 约为 n/(k+1)）的不可知学习算法，实现了相对平凡 2^n 运行时间的非平凡计算节省。

    

    在不可知学习模型中设计计算高效的算法是出了名的困难。在本工作中，我们考虑对处于不可知学习前沿的试金石类进行带成员查询的不可知学习，重点关注相对于平凡运行时间 2^n 能够节省多少计算量。这一方法受到“非平凡节省学习”（Servedio 和 Tan，2017）研究的启发并延续了该研究。为此，我们建立了多个不可知学习算法，其亮点包括：1. 一个针对由至多 n^0.99 个门组成的电路的不可知学习算法，其中每个门可以是任何可由次对数度 k 多项式阈值函数计算的函数（电路深度仅受规模约束）。该算法运行时间为 2^(n-s(n))，其中 s(n) 约为 n/(k+1)，并在 {0,1}^n 上未标记示例的均匀分布下进行学习。2. 一个针对……（摘要在此处截断）

    arXiv:2311.06690v2 Announce Type: replace  Abstract: Designing computationally efficient algorithms in the agnostic learning model (Haussler, 1992; Kearns et al., 1994) is notoriously difficult. In this work, we consider agnostic learning with membership queries for touchstone classes at the frontier of agnostic learning, with a focus on how much computation can be saved over the trivial runtime of 2^n. This approach is inspired by and continues the study of "learning with nontrivial savings" (Servedio and Tan, 2017). To this end, we establish multiple agnostic learning algorithms, highlighted by:   1. An agnostic learning algorithm for circuits consisting of at most n^0.99 gates, which can each be any function computable by a sublogarithmic degree k polynomial threshold function (the depth of the circuit is bounded only by size). This algorithm runs in time 2^(n-s(n)) for s(n) approximately n/(k+1), and learns over the uniform distribution over unlabelled examples on {0,1}^n. 2. An ag
    
[^421]: 让模型说密文: 通过嵌入进行多智能体辩论

    Let Models Speak Ciphers: Multiagent Debate through Embeddings. (arXiv:2310.06272v1 [cs.CL])

    [http://arxiv.org/abs/2310.06272](http://arxiv.org/abs/2310.06272)

    本文引入了一种名为CIPHER的通信机制，通过去除LLMs中的标记采样步骤，让模型可以通过期望的原始Transformer输出嵌入来传达其信念，从而解决了在自然语言生成中可能存在的信息丢失风险，并提供了编码更广泛信息的优势。

    

    最近，对大型语言模型（LLMs）之间的讨论和辩论引起了广泛关注，因为它们有潜力增强LLMs的推理能力。尽管自然语言由于LLMs的语言理解能力而成为明显的交流选择，但生成自然语言时需要进行的标记采样步骤可能存在信息丢失的潜在风险，因为它仅使用一个标记来代表模型在整个词汇表中的信念。在本文中，我们介绍了一种名为CIPHER（通过嵌入表示进行交流的网络模型协议）的通信机制来解决这个问题。具体来说，我们从LLMs中去除了标记采样步骤，让它们通过原始Transformer输出嵌入的期望来传达它们的信念。值得注意的是，通过偏离自然语言，CIPHER在不对模型权重进行任何修改的情况下，提供了编码更广泛信息的优势。

    Discussion and debate among Large Language Models (LLMs) have gained considerable attention due to their potential to enhance the reasoning ability of LLMs. Although natural language is an obvious choice for communication due to LLM's language understanding capability, the token sampling step needed when generating natural language poses a potential risk of information loss, as it uses only one token to represent the model's belief across the entire vocabulary. In this paper, we introduce a communication regime named CIPHER (Communicative Inter-Model Protocol Through Embedding Representation) to address this issue. Specifically, we remove the token sampling step from LLMs and let them communicate their beliefs across the vocabulary through the expectation of the raw transformer output embeddings. Remarkably, by deviating from natural language, CIPHER offers an advantage of encoding a broader spectrum of information without any modification to the model weights. While the state-of-the-a
    
[^422]: 使用反事实预测集设计决策支持系统

    Designing Decision Support Systems Using Counterfactual Prediction Sets. (arXiv:2306.03928v1 [cs.LG])

    [http://arxiv.org/abs/2306.03928](http://arxiv.org/abs/2306.03928)

    本文提出了一种基于反事实预测集的决策支持系统设计方法，不同于传统的单一标签预测，它使用符合预测器构建预测集，并引导人类专家从中选择标签值。

    

    分类任务的决策支持系统通常被设计用于预测地面实况标签的值。然而，由于它们的预测并不完美，这些系统还需要让人类专家了解何时以及如何使用这些预测来更新自己的预测。不幸的是，这被证明是具有挑战性的。最近有人认为，另一种类型的决策支持系统可能会避开这个挑战。这些系统不是提供单个标签预测，而是使用符合预测器构建一组标签预测值，即预测集，并强制要求专家从预测集中预测一个标签值。然而，这些系统的设计和评估迄今仍依赖于样式化的专家模型，这引发了人们对它们的承诺的质疑。本文从在线学习的角度重新审视了这种系统的设计，并开发了一种不需要。

    Decision support systems for classification tasks are predominantly designed to predict the value of the ground truth labels. However, since their predictions are not perfect, these systems also need to make human experts understand when and how to use these predictions to update their own predictions. Unfortunately, this has been proven challenging. In this context, it has been recently argued that an alternative type of decision support systems may circumvent this challenge. Rather than providing a single label prediction, these systems provide a set of label prediction values constructed using a conformal predictor, namely a prediction set, and forcefully ask experts to predict a label value from the prediction set. However, the design and evaluation of these systems have so far relied on stylized expert models, questioning their promise. In this paper, we revisit the design of this type of systems from the perspective of online learning and develop a methodology that does not requi
    

