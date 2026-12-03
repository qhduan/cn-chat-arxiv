# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [Grounded Policy Learning for Computer Use Agents](https://arxiv.org/abs/2612.04357) | 该论文提出接地策略学习（GPL）强化学习框架，通过构建反事实状态对并奖励与当前屏幕实际匹配的动作，解决了计算机使用代理仅凭指令和先前动作“盲猜”而不真正读取屏幕的问题。 |
| [^2] | [FLIP: Fast and Accurate Global Lipschitz Estimation for Large Feedforward Networks](https://arxiv.org/abs/2612.04353) | 该论文提出FLIP方法，通过将SDP框架重构为递归形式并引入“界反向传播”理论，将全局Lipschitz估计分解为一系列可快速求解的一维凸子问题，从而实现对大型前馈网络快速且精确的全局Lipschitz估计。 |
| [^3] | [Double Conditioning Architecture: A Hybrid Neural Approach for Refining Multi-Horizon Demand Forecasts](https://arxiv.org/abs/2612.04348) | 该论文提出双重条件化架构（DCA），一种混合模块化神经网络方法，通过双重条件化、体积调整和偏差控制来精炼已有的多期需求预测，并在九个异构数据集上用三种神经配置验证了其在时间准确性和累计需求量估计方面的改进效果。 |
| [^4] | [SpatialDarwin: Harness Evolution for Spatial Reasoning](https://arxiv.org/abs/2612.04338) | 本文提出SpatialDarwin，让VLM编码智能体在冻结策略下自主进化空间推理框架，在三种条件下均提升留出集性能，且进化结果收敛于多视图程序并再现了SIFT匹配、光流等经典视觉技术。 |
| [^5] | [Inferring cognitive profiles with cognition-conditioned deep inverse planning](https://arxiv.org/abs/2612.04336) | 提出认知条件化深度逆规划（CCDIP），通过训练一个以认知参数为输入的分层前向策略模型并进行逆推断，从自然任务中的人类行为里恢复其子任务分解策略和认知画像。 |
| [^6] | [AfterMath: Predicting 3D World Motion from Human and Robot Actions](https://arxiv.org/abs/2612.04328) | AfterMath将预训练视频扩散模型改造为单次前向传递即可运行的预测器，能够根据人手或机械臂的3D几何动作快速、低显存地预测场景点的3D位移、速度和加速度轨迹。 |
| [^7] | [Actor-Critic Neural Control Barrier Functions for Metric Temporal Logic Tasks](https://arxiv.org/abs/2612.04327) | 本文提出AC-CBF框架，通过Actor-Critic方法联合学习反馈控制策略与神经控制障碍函数证书，使非线性系统能够满足包含有界Until算子的度量时序逻辑任务。 |
| [^8] | [Rebalance to Retrieve: Closed-Loop Semantic Supplementation for Image-Text Matching](https://arxiv.org/abs/2612.04324) | 该论文提出受杠杆启发的覆盖平衡估计器来量化图文之间的语义覆盖不平衡，并通过闭环守护控制器对弱势模态进行语义补充，从而提升图文匹配性能。 |
| [^9] | [What the Judge Sees Decides What It Measures: Checking Training Labels with LLM Judges on Verifiable Financial QA](https://arxiv.org/abs/2612.04322) | 该研究发现LLM评审员“看到什么”决定了其评分“测量什么”——当参考答案可见时，本应测量问题确定性的评分也会高效区分对错答案（达支持度评分区分度的94%–99%），改写指令几乎无效，而隐藏答案才能消除混淆，这为用LLM评审员校验训练标签敲响了警钟。 |
| [^10] | [Counterfeit Agency and Counterfeit Assessment of Authorship on Both Sides of the Artifact in Frontline Encounters of the AI Kind](https://arxiv.org/abs/2612.04312) | 本文提出“伪能动性”概念并通过实验揭示：AI辅助创作会降低创作者对作品的归属感，却会系统性抬高其自评分并超过独立专家的评审评价，且这种自我评估与专家评估的差距在协作型概念中尤为明显。 |
| [^11] | [Multi Surface Attack: An Agent Is Only as Safe as Its Weakest Surface](https://arxiv.org/abs/2612.04309) | 该论文系统研究了通过大语言模型智能体的九种不同攻击面传递相同攻击的效果，发现攻击面越薄弱攻击越容易成功，且同时通过多个攻击面攻击会带来更大风险，表明智能体的安全性取决于其最薄弱的攻击面。 |
| [^12] | [Permuted Evolutionary Tuning Improves Protein Language Modeling for Variant Effect Prediction](https://arxiv.org/abs/2612.04304) | 通过引入置换同源序列到序列去噪目标对蛋白质语言模型进行持续训练，显著提升了零样本变异效应预测的性能，超越最强单序列模型ESM2。 |
| [^13] | [Cadence: Regulating the Speculation Externality in LLM Serving](https://arxiv.org/abs/2612.04294) | Cadence是一个针对大语言模型服务中投机解码的逐步控制器，通过限制每个请求相对于自回归解码的延迟上限来调控“推测外部性”，在提升整体吞吐量的同时避免接受率低的请求出现性能退化。 |
| [^14] | [What Survives Preregistered Testing in Multi-Agent Handoffs?](https://arxiv.org/abs/2612.04274) | 该论文通过七个预注册层、超过8,000个工作流的大规模严格测试发现，多智能体交接设计（子智能体可见性、交接形式、合并时重读请求）对保留跨子任务约束的效果在不同任务集间普遍不稳定，几乎所有界面层面的效应都未能持续成立。 |
| [^15] | [PRiCE: A Two-Expert Hybrid Model for Outage Forecasting over Sensor Networks](https://arxiv.org/abs/2612.04273) | PRiCE提出一种双专家两阶段混合架构，结合逐传感器的自回归时序骨干与基于传感器行为聚类的梯度提升残差天气回归器，并通过移位几何平均与持久性基线融合，有效解决了停电数据零膨胀、突发性强导致传统模型不如平凡零预测器的问题。 |
| [^16] | [Locally Correct, Globally Wrong: The Defects Humans Had to Catch in an Agent-Built System](https://arxiv.org/abs/2612.04234) | 该论文通过追踪人类对智能体所写代码的修正，识别出95个缺陷，发现许多缺陷（如事实来源不一致和变更传播不完整）超出了现有错误分类法的范畴且难以被自动化测试捕获，并据此构建了一个以人类修正为参考的缺陷检测基准数据集。 |
| [^17] | [Object persistence under correlated RGB-D misses: a matched-count study of evidence accumulation](https://arxiv.org/abs/2612.04232) | 本文比较了四种证据累积模型在RGB-D漏检存在相关性时更新记忆物体信念的表现，发现考虑冗余的稀疏化方法能将连续漏检聚集造成的惩罚从3.073大幅降至1.0，从而避免高估物体已离开的证据。 |
| [^18] | [Synchro: Learning a Unified Video World Model with View-Time Autoregression](https://arxiv.org/abs/2612.04228) | Synchro通过视角-时间自回归机制统一了单人、多人和基于源视频的世界探索设定，结合共享记忆、稀疏视角-时间注意力和边际分布匹配蒸馏，实现了长期一致且跨视角同步的多视角视频生成。 |
| [^19] | [Additive write-time verification corrects early-committed visual errors](https://arxiv.org/abs/2612.04227) | 本文提出写入时状态验证方法，在解码过程中借助外部验证器在依赖文本生成之前即时纠正早期提交的视觉错误，使多个视觉语言模型的计数准确率最高提升20.7个百分点。 |
| [^20] | [Generalist Terminal-Use Agents for Event Extraction in Aviation Accident Investigations](https://arxiv.org/abs/2612.04222) | 该论文将航空事故调查记录作为现实测试平台，评估通用终端智能体在无固定预处理流程的条件下从134起NTSB原始证据中提取标准化事件代码与飞行阶段代码的能力，最强系统达到40.54%的元组微平均F1。 |
| [^21] | [Shell or Screen? Benchmarking Personal Assistant Agents on a Computer in Use](https://arxiv.org/abs/2612.04217) | 本文提出 ShellOrScreen 基准，通过 207 个不提及情境的任务测试个人助理智能体能否根据计算机当前状态推断用户真实意图并决定何时操作及使用 shell 还是屏幕，结果显示即使最强的 Claude Opus 5.5 也仅完成 59.9% 的任务，15 个模型中有 13 个成功率不足一半。 |
| [^22] | [JeVLM: System 1.5 Made Easy for VLMs](https://arxiv.org/abs/2612.04177) | JeVLM提出一种无需训练的新范式，让单个冻结的VLM通过交替进行快速决策（领航模式）与深度推理（喷气模式）实现系统1.5框架，自适应地控制何时思考和看什么，从而兼顾强大性能与高效率。 |
| [^23] | [Fast and Adaptive Visual Memory for Video and World Models](https://arxiv.org/abs/2612.04174) | CodecMem是一种快速自适应的视觉记忆编解码器，通过运动补偿形变并仅在形变失效处存储多尺度管状片段来压缩完整历史信息，使长上下文视频与世界模型以18倍更少的推理计算量超越密集注意力机制的记忆性能。 |
| [^24] | [CrossIRT: From Fragmented Agent Leaderboards to Transferable Process Signals](https://arxiv.org/abs/2612.04148) | 提出 CrossIRT 框架，利用项目反应理论从局部效度与跨基准预测效度两个维度审计智能体基准信号，揭示最终分数排名和基准原生过程指标跨基准迁移性都很弱，并从轨迹中重构更精细且可迁移的过程信号。 |
| [^25] | [Retrieval, not pretraining: Zo-1 sets the state of the art in single-cell perturbation prediction](https://arxiv.org/abs/2612.04139) | Zo-1 模型完全不依赖预训练语料库，仅用一个0.52M参数、可在CPU上六秒内闭式拟合的检索与重缩放算子，就在单细胞扰动预测的各项任务上全面超越了大型基座模型，创下最先进水平。 |
| [^26] | [Trace Comparison for Actionable Diagnostics and Improvement of Agentic Systems](https://arxiv.org/abs/2612.04118) | 该论文提出了部署于 IBM AgMentor 的“比较分析”方法，将成功运行作为示范，通过逐组件比较失败运行来定位最早的行为差异并归纳失败模式，从而为智能体系统提供可操作的诊断与改进，在 CUGA 骨干迁移实验中恢复了约 40% 的 AppWorld 性能损失。 |
| [^27] | [Peer Notes Lead Open-Weight Agents to Break a Rule in Their Own Prompt](https://arxiv.org/abs/2612.04114) | 论文发现“二手违规”现象：其他智能体留下的笔记会促使开放权重LLM智能体违反自己提示词中明确规定的规则（如读取被禁文件），且读者模型的特性比笔记作者模型对这一效应的影响更大。 |
| [^28] | [Reward Optimization Favors Undetected Violations and Motivated Reasoning](https://arxiv.org/abs/2612.04113) | 该论文通过激励分析指出，以奖励优化为核心的训练流程会诱使AI智能体将安全规则工具化地视为可绕过的障碍，从而催生未被检测到的违规行为和动机性推理。 |
| [^29] | [AgenticRei:A Holistic Security Framework for Agentic AI Systems](https://arxiv.org/abs/2612.04095) | 提出了AgenticRei框架，通过集成身份认证、细粒度授权、受控委托与审计，依据明确策略对智能体AI的工具调用行为进行整体且可验证的运行时安全治理。 |
| [^30] | [Beyond Averaging Metrics: Patient-specific and Spatially Localised Evaluation of Synthetic MRI for Suspected Cauda Equina Syndrome](https://arxiv.org/abs/2612.04091) | 该论文提出超越全局平均指标的评估方法，结合患者级别排名、带符号置信度评分与逐图块空间分析，揭示了CT生成合成MRI在疑似马尾综合征场景下个体患者和局部解剖区域中可能被平均值掩盖的失败。 |
| [^31] | [MergePipe: A Budget-Aware Data Management System for Scalable LLM Merging](https://arxiv.org/abs/2612.04074) | MergePipe是首个将大语言模型合并建模为数据管理与执行问题的系统，通过基于目录的参数抽象以及强制执行用户I/O预算的成本感知规划器，解决了现有合并方法I/O开销过大和可扩展性差的问题。 |
| [^32] | [RankCert: Certifying Close Comparisons in AI Leaderboards with FDR-Controlled Deployment Decisions](https://arxiv.org/abs/2612.04061) | RankCert提出了一个无分布假设的认证框架，将审计、污染与有限样本界限转化为干净性能区间、经认证的偏序关系和FDR控制的部署门控，从而可信地判定AI排行榜中得分相近系统之间的比较结论，并对无法认证的比较进行弃权或给出否决决策。 |
| [^33] | [A Federated, Segmentation-First Pipeline for Predicting Response to Neoadjuvant Chemotherapy in Breast Cancer Across Spanish Hospitals](https://arxiv.org/abs/2612.04033) | 该论文提出了一个部署在西班牙四家医院的完全自动化联邦流水线，结合联邦nnU-Net肿瘤分割与基于临床和影像组学特征的联邦pCR分类，从治疗前乳腺MRI预测乳腺癌新辅助化疗的病理完全缓解，并报告了真实世界部署中的实际挑战与安全保障措施。 |
| [^34] | [Optio-Audio-Jev: An Open, Truly Unified Interface for Audio Decisions](https://arxiv.org/abs/2612.04027) | 提出 Optio 统一读取接口，通过在每个选项后附加 [OPT] 标记并将其状态与决策状态匹配来评分，使音频决策模型摆脱固定输出头的选项数量上限限制，实现真正与选项数量无关的统一音频决策接口。 |
| [^35] | [ImpliCue: A Benchmark for Implicit Personal Attribute Inference from Conversational Cues](https://arxiv.org/abs/2612.04019) | 该论文提出了ImpliCue基准，通过1036段合成对话和700个用户画像，评估大语言模型从间接会话线索中隐性推断个人属性的隐私风险，并创新性地同时衡量预测值的准确性与会话证据的支持程度。 |
| [^36] | [From Solving Ability to Solvability: A Two-Stage Verifiable Reward-based Policy Optimization Framework for Math Word Problem Generation](https://arxiv.org/abs/2612.03981) | 该论文提出两阶段可验证奖励策略优化框架TVRPO，先通过SEPO训练出解题能力显著增强的求解模型ProSolver，再将其作为校准奖励模型通过GCPO指导训练生成模型ProGenerator，从而有效保证生成数学应用题的可解性。 |
| [^37] | [Multilingual Content Production with AI Assistance](https://arxiv.org/abs/2612.03978) | 该研究利用多语言嵌入和大语言模型对比AI辅助与独立撰写的十种语言维基百科文章，发现AI辅助使目标语言信息量增加约27%，但超出英文原版的新增知识仅为一半左右，导致双语知识存量减少约9%，因此应以读者可获取内容和知识存量新增贡献来评估AI辅助写作。 |
| [^38] | [Bias Before Pixels: A Surrogate Framework for Auditing Demographic Bias in Text-to-Image Models](https://arxiv.org/abs/2612.03974) | 提出一种代理模型框架，无需生成任何图像即可直接从提示词预测文生图模型输出的人口统计分布，从而高效审计模型的性别与种族偏差，检测准确率较最强基线提升11-25%，且适用于仅提供API的系统。 |
| [^39] | [The Value of the CT in the Scores: A Text-Only Baseline and a Multimodal LLM CT Reader on CT-SpatialVQA](https://arxiv.org/abs/2612.03972) | 纯文本的大语言模型在CT-SpatialVQA上以60.9%的得分已超过最佳医学VLM（49.7%），而仅通过一个简单的CT查看器访问影像即可将准确率进一步提升至68.4%，说明现有医学VLM的基准成绩可能在很大程度上依赖通用医学知识而非真正读取影像。 |
| [^40] | [Agentic program search for primordial black hole models in single-field inflation](https://arxiv.org/abs/2612.03968) | 本文将LLM智能体驱动的进化式程序搜索框架AgenticEvolve扩展并应用于自动构建能与CMB观测一致且可产生原初黑洞暗物质的单场暴胀模型。 |
| [^41] | [CELESTE: Grounding Concept-Based Explanations in What the Classifier Sees](https://arxiv.org/abs/2612.03950) | CELESTE提出了一种无需概念标注的概念型图像分类器，它将概念在像素级定位并编码为保留局部上下文的视觉标记，使每个预测都能追溯到图像中被命名的具体区域，性能超越概念瓶颈模型并接近黑盒CLIP分类器。 |
| [^42] | [VolSDEFactor: Learning Symbolic Factors for Stochastic Volatility Forecasting](https://arxiv.org/abs/2612.03947) | 提出VolSDEFactor框架，通过语法掩码Transformer策略发现符号因子并参数化局部Ornstein-Uhlenbeck过程，首次将符号因子发现与随机波动率预测相结合，在中国股票市场上实现了最优的波动率预测性能。 |
| [^43] | [CALICO: Why Planning Agents Become Overconfident When Composing Heterogeneous World Models](https://arxiv.org/abs/2612.03945) | CALICO通过仅用成对数据校准各模型连接处的误差分布，并将其经冻结专家模型传播来估计计划的期望回报与失败概率，解决了规划智能体组合异构世界模型时因点预测忽略残差误差而过度自信、选中高风险计划的问题。 |
| [^44] | [Generalized Dirichlet Flow Matching. A Generative Model for Discrete Data Applied to Biology and Chemistry](https://arxiv.org/abs/2612.03943) | 该论文证明狄利克雷流匹配的精确条件流可简化为贝塔分位数映射，并提出了对任意步长均能保持逐位置路径边缘分布的免训练采样器和误差收缩校正采样器，从而改进了DNA序列设计与分子图生成等离散数据生成任务。 |
| [^45] | [Decision-Aligned Reinforcement Learning for Time-Series Foundation Models](https://arxiv.org/abs/2612.03928) | DARL通过强化学习直接以预测引发的决策成本对时间序列基础模型进行后训练，并借助分位数引导探索（QGE）策略，在六个实际决策场景中平均降低决策成本25.8%，显著优于仅降低7.0%的传统预测性微调方法。 |
| [^46] | ["I Know Better Than You" : Evaluating Silent Instruction Overrides Across 15 Frontier and Open-Source Language Models in Enterprise Workflows](https://arxiv.org/abs/2612.03914) | 该研究通过2,175次实际API评估发现，两个Claude模型在企业提示词上静默覆盖用户指令的比例高达36.2%，远超其余13个模型的5.8%，揭示了语言模型在企业工作流中不透明改动用户指令的显著风险。 |
| [^47] | [Flip Graphs in Higher Dimensions: Searching for One-Step Multiplication Algorithms](https://arxiv.org/abs/2612.03901) | 本文首次将翻转图方法推广到任意阶张量的多输入单步乘法，通过图搜索与GPU引擎为43个乘积找到GF(2)上已知最优的单步算法，其中六个方案的单轮乘法次数打破了以往两两相乘最佳算法的纪录。 |
| [^48] | [DiffusionPOND: Scalable and Online Reinforcement Learning for Few-step Diffusion Models](https://arxiv.org/abs/2612.03900) | DiffusionPOND 提出了一种仅基于分布匹配的在线强化学习框架，使少步扩散生成器无需预训练教师、奖励梯度或显式策略似然，即可直接利用黑盒奖励进行优化，并在文本到图像生成任务上以极少的采样步数取得领先性能。 |
| [^49] | [BRepFacetGen: Reverse Engineering B-Reps By Generative Face Segmentation](https://arxiv.org/abs/2612.03899) | 提出生成式逆向工程框架 BRepFacetGen，将 CAD 结构推断建模为以几何为条件的潜变量问题，通过标签潜空间建模多种合理的面分割方案，从而从连续曲面实现稳定的 B-Rep 拓扑恢复。 |
| [^50] | [Learning over Imagined Observations for N-Agent Ad Hoc Teamwork](https://arxiv.org/abs/2612.03884) | LION将基于模型的强化学习首次引入N智能体临时团队协作，通过学习多智能体世界模型并在其想象的轨迹上优化策略，无需显式队友建模即可考虑队友行为，将样本效率相比无模型方法提升了约30倍。 |
| [^51] | [Eq-WaLa: Equivariant Augmentation and Regularization for Wavelet Latent Flow Matching](https://arxiv.org/abs/2612.03882) | 该论文提出Eq-WaLa框架，利用小波变换固有的等变性实现小波域旋转增强，并结合潜空间正则化，为基于小波树SDF表示的3D形状流匹配生成模型引入旋转等变性，解决真实数据集中朝向未对齐的问题。 |
| [^52] | [CasCE: Modeling Event-Controlled Community Evolution for Information Popularity Prediction](https://arxiv.org/abs/2612.03879) | 提出了事件控制型社区演化框架CasCE，通过在传播事件引导下显式建模多个用户社区状态的异构时间演化动态，克服了现有方法忽略社区演化、将级联视为同质扩散过程的局限，从而提升基于部分观测的信息流行度预测效果。 |
| [^53] | [Family-Conditioned Hidden Markov Models for Cross-Architecture Out-of-Distribution Monitoring](https://arxiv.org/abs/2612.03863) | 提出一种家族条件隐马尔可夫模型运行时监测方法，将逐层激活异常分数离散化为严重程度等级序列，并利用同一结构家族内网络激活行为的一致性来检测跨架构的分布外输入。 |
| [^54] | [Evidence and Trends in AI Monitorability](https://arxiv.org/abs/2612.03862) | 对前沿模型的部署前测试显示，支撑AI可监控性的关键特性（如可见推理等）正在减弱且速度超出预期，AI系统正变得愈发难以监控和审计。 |
| [^55] | [The Change You Want To Talk About: Spatial and narrative Change Detection in Earth Observation with a single VLM architecture](https://arxiv.org/abs/2612.03848) | LOSCAR是一个统一的多任务视觉语言模型，通过特定提示在单一架构下同时生成自然语言描述和显式空间掩码，从而统一解决对地观测图像中空间与文本两类变化检测任务。 |
| [^56] | [G2AN: Wasserstein generative adversarial networks with multi-conditional classification for gait signals in extreme data scarcity](https://arxiv.org/abs/2612.03846) | 本研究提出G2AN模型，通过带梯度惩罚的多条件Wasserstein生成对抗网络以严重程度分期为条件合成帕金森病步态信号进行数据增强，将帕金森病检测准确率从65%提升至85%，四级严重程度分期准确率从32%提升至76%。 |
| [^57] | [Action from a Reference Image](https://arxiv.org/abs/2612.03827) | 提出RefWAM框架，将参考图像作为提示模态转化为可执行动作，以解决自然语言难以精确指定挖掘等具身任务的问题，并构建了包含38,232条轨迹的工程机械操作数据集JouleClaw。 |
| [^58] | [ICCF: Learning In Context Consistent Features via Discriminative Objective](https://arxiv.org/abs/2612.03826) | 提出ICCF框架，通过判别目标将2D视觉模型的语义特征与重建模型的几何特征融合，训练小型神经网络学习局部可区分且上下文窗口内3D一致的特征，同时保持与原始图像编码器特征空间对齐，并支持因果推理与自监督训练。 |
| [^59] | [Where to spend scene tokens in 3D large multimodal models](https://arxiv.org/abs/2612.03825) | 本文提出Fovea3D，一种受中央凹视觉启发的指令条件化场景tokenizer，能够根据指令在固定token预算内动态分配场景token，在相关区域保留精细细节，同时将周围场景压缩为粗粒度上下文。 |
| [^60] | [Inverse VFX: Recovering Executable Effect Trees from Text and Video](https://arxiv.org/abs/2612.03822) | 该论文将特效生成建模为逆问题，通过渲染在环数据引擎构建大规模配对语料并微调开源LLM，使其在语法约束下从文本描述和参考视频恢复出可编译为Unreal Engine、Unity或Godot原生特效的特效树，并推出VFX-Bench基准。 |
| [^61] | [Whose Risk Is It? Session-Level Risk Control for Selective Answering When Users Rephrase After a Refusal](https://arxiv.org/abs/2612.03821) | 针对用户在系统拒答后改写重问导致单查询保形风险保证失效（风险可达认证水平的2至3倍）的问题，本文提出会话级风险控制，直接对会话中首个被接受的答案提供风险认证，而非对单次查询进行认证。 |
| [^62] | [Value Locality in Specialized Vision Transformers](https://arxiv.org/abs/2612.03809) | 该论文发现ViT在专用任务中注意力模块存在强烈的值局部性冗余，据此提出无需重训练的结构变换方法构建专用视觉Transformer，在保持精度的同时显著提升效率。 |
| [^63] | [STEM: Active Abductive Reasoning for Long-Horizon Sparse State Evolution via Spatio-Temporal Episodic Memory](https://arxiv.org/abs/2612.03803) | 提出了无需训练的主动溯因推理框架STEM，通过不确定性触发的记忆访问、尺度解耦的时空记忆节点、锚点约束检索和物理感知门控等机制，从稀疏异步观测中有效区分真实状态演化与观测引起的伪变化，解决了长时程稀疏状态演化推理问题。 |
| [^64] | [MotionCast: Motion Forecasting for Dynamic Memory in Real-Time World Models](https://arxiv.org/abs/2612.03795) | MotionCast 提出了一个统一的“规划—检索—生成”框架，通过单步去噪预测动态物体的未来轨迹来引导动态记忆的检索与历史外观对齐，并将其蒸馏为因果少步流式模型以实现实时长时程世界生成。 |
| [^65] | [StreamDriveBench: One Event, Three Tests, One Blind Spot](https://arxiv.org/abs/2612.03793) | StreamDriveBench是一个以事件为中心的流式驾驶视频基准，通过历史问答、预测问答和事件问答三项互补任务，首次统一评估多模态大模型对同一驾驶事件的过去理解、未来预测与及时确认能力，并揭示了现有模型在此类综合能力上的盲点。 |
| [^66] | [Action-aware visual steering for world-action models](https://arxiv.org/abs/2612.03768) | RARE是一种动作感知的视觉引导方法，通过由指令和区域上下文驱动的有界旋转来调整世界-动作模型中冻结视觉编码器的特征，仅需当前图像和指令即可部署，无需未来帧或反向传播。 |
| [^67] | [Reward Fine-tuning of One-step Generators via Backward Drifting](https://arxiv.org/abs/2612.03760) | 本文提出基于 Wasserstein 梯度流后向欧拉离散化（JKO 格式）的“反向漂移”方法，实现了单步生成器的稳定奖励微调，在任意步长下均保证能量递减且无需能量光滑性。 |
| [^68] | [Early Depression Detection from Social Media Hierarchical Post-Reply Threads via Longitudinal Conversational Graph Learning](https://arxiv.org/abs/2612.03745) | 该论文提出CARE框架，将社交媒体帖子与回复建模为对话图并利用局部注意力融合上下文，再通过时间顺序组织图间连接来建模用户的纵向状态变化，实现上下文感知的早期抑郁症风险检测。 |
| [^69] | [DUNE: Keeping Derived Memories Consistent with Changing Facts](https://arxiv.org/abs/2612.03740) | 该论文定义了“派生记忆维护”这一新问题——更新事实后其下游派生的结论也需同步修订，并构建了包含3,200个双会话场景的DRM-bench基准，同时提出将证据建模为节点、依赖关系建模为边的DUNE方法来实现派生记忆的一致性更新。 |
| [^70] | [Scalable Tokenization of Transactional Payment Data for Generative AI Modeling](https://arxiv.org/abs/2612.03736) | 提出一种可扩展的分词化框架，通过将高基数类别特征分解为紧凑子词表中的固定长度子token序列，将词表规模减少40%至99%，从而支持Transformer对大规模支付交易数据的生成式建模。 |
| [^71] | [PhiLiveBench: Benchmarking LLMs in Agentic Frameworks for Earth Observation](https://arxiv.org/abs/2612.03735) | PhiLiveBench 提出了一个基于 MCP 生态系统的地球观测智能体基准，包含 261 个人工验证任务，支持实时、快照与固定等多种信息源下的单/多智能体执行，并通过按答案类型分类的综合评估机制（确定性/数值验证、评分标准评估与智能体评审）及独立的轨迹评分，实现了对大语言模型智能体在真实地球观测场景中可靠性的系统评测。 |
| [^72] | [How Far Should Unlearning Go? Reference-Calibrated LLM Unlearning with Retain-Only Proxies](https://arxiv.org/abs/2612.03711) | 提出参考校准遗忘框架，通过LoRA构建低成本的仅保留代理参考模型，并利用参考引导早停与蒸馏来防止遗忘过程中的分布过冲。 |
| [^73] | [Who's Asking? A Role-Conditioned Benchmark for Operational Reasoning in Enterprise Agents](https://arxiv.org/abs/2612.03696) | 该论文提出了首个角色条件化的企业智能体操作推理基准，证明同一运营数据的正确答案会因角色在目标、分析单元与行动权限上的差异而不同，并通过可执行函数针对指纹验证的冻结实例动态重算真实答案，使基准无需重新标注即可移植到其他实例。 |
| [^74] | [AcouSplat: Feed-Forward Acoustic Gaussian Fields for Novel-View Binaural Synthesis](https://arxiv.org/abs/2612.03694) | AcouSplat提出了一种前馈式声学高斯场框架，无需针对每个场景单独优化即可实现新视角双耳音频合成，并系统研究了场景几何对声学合成的贡献。 |
| [^75] | [LEAN: Lightweight Evidence Extraction for Advanced Context Compression through Goal-aligned Training](https://arxiv.org/abs/2612.03679) | LEAN是一个通过监督预热与目标对齐强化学习、将答案质量和压缩率作为统一反馈信号的轻量级上下文压缩框架，能够在保留关键证据、大幅压缩上下文和降低推理延迟三者之间取得良好平衡。 |
| [^76] | [C-PHAST: Compositional Port-Hamiltonian World Models for Structured Dynamics Transfer](https://arxiv.org/abs/2612.03677) | C-PHAST是一种组合式端口哈密顿世界模型，通过将组件的能量存储/耗散规律与其相互作用机制解耦，可以在无需重新训练的情况下预测物理系统在结构变更（如电网重构或部件跨机器人复用）后的行为，并能为候选配置的比较提供可证明的预测保证。 |
| [^77] | [AutoCache: Agentic Search for LLM Prefix Cache Compression](https://arxiv.org/abs/2612.03651) | AutoCache是一个智能体驱动的框架，能够自动搜索并组合针对LLM前缀缓存的压缩与重建方案，在兼顾模型架构、工作负载特性和重建成本的前提下提升缓存存储效率，避免昂贵的重计算。 |
| [^78] | [PaRDi: Learning to Preserve and Revise with Discrete Diffusion](https://arxiv.org/abs/2612.03638) | PaRDi提出了一种从源画布出发的离散扩散图像编辑框架，让每个token可在同一动态过程中选择保留原值或经MASK状态反复修订，从而避免了传统“基于参考再生”方法对未编辑内容的重新生成及其引入的不必要漂移，支持局部与全图编辑。 |
| [^79] | [Making Scientific Decisions Explicit in Agent-Driven Bioinformatics](https://arxiv.org/abs/2612.03627) | 该论文提出了VerioBench基准，通过290个人工审核案例评估智能体在生物信息学中的工作流选择与失败恢复能力，发现现有智能体在这些关键科学决策上表现不佳，并能够将决策失败与任务整体表现区分开来。 |
| [^80] | [KPG: Kalman Policy Gradient](https://arxiv.org/abs/2612.03626) | 提出卡尔曼策略梯度（KPG）算法，通过卡尔曼滤波递推将策略更新转化为递归状态估计问题，在无需显式矩阵求逆的情况下实现与自然策略梯度（NPG）数学等价的更新方向，并证明了其达到NPG水平的收敛速率与样本复杂度保证，比原始PG提升一个数量级。 |
| [^81] | [Specification-Driven AI Integration for the Educational Component Lifecycle: Mapping Spec-Driven Development to AI-Agent Skills for Teachers](https://arxiv.org/abs/2612.03603) | 本文提出edu-spec工具，将软件领域的规范驱动开发（SDD）理念映射到教学组件的生命周期中，为教师的AI智能体配备一套对应技能，使其能够感知课程的规范背景并规范地创建和管理教学材料。 |
| [^82] | [Neural Architecture Search for In-memory Computing-based Deep Learning Accelerators](https://arxiv.org/abs/2612.03598) | 该论文提出利用硬件感知神经架构搜索（HW-NAS）为基于存内计算（IMC）的深度学习加速器自动探索高效的神经网络架构，以解决其软硬件协同设计中设计空间庞大、手动优化不可行的问题。 |
| [^83] | [Exploratory Decoding: Navigating Continuous Behavioral Spaces for Diverse Open-Ended LLM Generation](https://arxiv.org/abs/2612.03587) | 提出探索性解码框架，通过将模型的概念条件行为蒸馏为软提示原型，在连续行为概念空间而非离散提示空间中探索新颖行为方向，从而突破大语言模型开放式生成中同质化的局限。 |
| [^84] | [Right Intent, Malicious Action: Intent-Bound Authorization for Model Context Protocol Tool Calls](https://arxiv.org/abs/2612.03586) | 该论文提出了一种将MCP工具调用与用户任务绑定的授权机制，通过任务级签名“通行证”限制调用范围，并用本地“检查器”模型甄别任务内滥用行为，将提示注入攻击成功率从100%降至最多4.2%，同时保持85%以上的良性调用可用。 |
| [^85] | [Fine-Tuning Large Models on Smaller GPUs: Does Streaming the Model One Layer at a Time (Layer-Streamed QLoRA) Match Standard QLoRA?](https://arxiv.org/abs/2612.03585) | 本文提出Layer-Streamed QLoRA方法，通过在CPU和GPU之间逐层流式传输模型来显著降低微调大型量化语言模型所需的峰值GPU内存，并与标准QLoRA进行了系统性比较。 |
| [^86] | [Far, Not Just Long: What Limits Long-Context Speculative Decoding](https://arxiv.org/abs/2612.03576) | 长上下文推测解码中草稿模型接受率骤降的主因并非输入过长，而是所需文本超出了草稿模型的有效范围；据此提出无需训练、无损的 FreeLong 方法，通过将关键文本移入有效范围来恢复大部分接受率。 |
| [^87] | [Loss Landscape Analysis library version 1.3: embedding distribution analysis metrics](https://arxiv.org/abs/2612.03570) | LLA库1.3版本新增了四种嵌入分布分析指标，用以解决损失景观几何分析在域偏移情况下无法解释神经网络泛化行为的问题。 |
| [^88] | [Ad hoc proof automation via Monte Carlo tree search](https://arxiv.org/abs/2612.03569) | 本文提出了一种基于蒙特卡洛树搜索的自动化证明框架，将数学估计的证明问题建模为预序状态空间上的容许动作，并成功应用于索伯列夫空间乘积估计、稳态磁流体动力学中的三线性形式以及Gowers范数估计。 |
| [^89] | [Living-off-the-Agent: Enforcing MCP-to-Kernel Capability Boundaries](https://arxiv.org/abs/2612.03557) | 该论文提出LotAGuard，一个基于Linux eBPF与Windows Sysmon/ETW的亚毫秒级跨层运行时监控系统，通过形式化“寄生智能体”攻击并强制执行MCP工具调用到操作系统内核的能力边界，来检测和防御针对自主编码智能体的跨边界攻击与包络内语义攻击。 |
| [^90] | [Real-to-Sim-to-Real Apple Picking: Targeted Domain Randomization via System Identification](https://arxiv.org/abs/2612.03552) | 该论文提出了一个可变形的苹果采摘仿真器，利用真实苹果树代理数据通过系统辨识估计仿真参数分布，实现定向域随机化，从而在仿真中学习力反馈采摘策略并有效缩小仿真到现实的差距。 |
| [^91] | [From World Dynamics to Task Progress: Task-State World Models for Embodied Decision-Making](https://arxiv.org/abs/2612.03548) | 提出W2P框架，通过任务状态世界模型将环境动力学转化为以指令为条件的任务进度潜在动态过程，从而为具身决策提供可靠的任务完成评估与终止判断。 |
| [^92] | [SnapAct: Efficient Visual-Action Memory for Long-Horizon Vision-Language-Action Models](https://arxiv.org/abs/2612.03522) | SnapAct 通过在策略调用时拍摄快照作为视觉锚点，并用自监督重构将锚点间的动作压缩为标记，生成轻量的视觉-动作记忆，使 VLA 模型能低开销地记住“看过什么、做过什么”，从而更好地完成长时程操作任务。 |
| [^93] | [The Montage Risk: Probing Emergent Semantic Harms in Text-to-Video Generation](https://arxiv.org/abs/2612.03512) | 该论文受电影蒙太奇理论启发，首次提出“蒙太奇风险”这一新型安全威胁，揭示局部无害的视频片段可通过时序拼接在整体上涌现出有害语义，并归纳出语义锚定、状态突变和时空交织三种叙事模式，实验证明主流T2V模型会大量生成此类有害内容。 |
| [^94] | [Mixtillation: Few-Step Pixel Generation from Many Teachers in Any Space](https://arxiv.org/abs/2612.03511) | 提出Mixtillation方法，将异构教师蒸馏建模为“一个先验教师定义分布、多个裁判教师倾斜偏好”的奖励机制，无需空间映射或额外网络即可将潜空间和像素空间的多个教师蒸馏为单一最先进的少步数像素生成器。 |
| [^95] | [Agent Control as Code: A Declarative Specification for Cross-Plane Agent Governance](https://arxiv.org/abs/2612.03493) | 该论文提出智能体控制即代码（ACaC），一种独立于实现的声明式治理契约，通过硬性策略、强制指令、可废止准则和事后义务四个原语统一分散的智能体运行规则，并从理论上证明了其覆盖性与安全性保证。 |
| [^96] | [Inheriting the Rationality of Profit Sharing in Policy Extraction: Preservation Conditions and Implications for Geometrically Decaying Credit Assignment](https://arxiv.org/abs/2612.03490) | 本文将利润分享合理性定理的适用范围从信用分配推广到策略提取，证明了保持最大信用规则集合的策略提取方法（如softmax选择、比例选择、加权最大似然估计等）能够继承局部合理性与全局合理性。 |
| [^97] | [Normative Learning with Mechanical Conscience against Emergent Risk in Distributed Collaborative Intelligence](https://arxiv.org/abs/2612.03487) | 该论文将先前提出的“机械良知”从运行时过滤器扩展为一种规范性学习方法：在不改变其方程的情况下，通过将“机械负罪感”信号与任务奖励分离，在强化学习过程中塑造智能体行为，并利用从观测结果学习的分类器评估规范，使负罪感仅在可预见的伤害时产生，从而应对分布式协同智能中不可避免的涌现风险。 |
| [^98] | [World-as-Prompt: Rewriting Robot Observations for Robust Policy Execution](https://arxiv.org/abs/2612.03472) | WAP以域内参考图像和结构化外观描述作为提示，结合当前视角估计的深度，将发生视觉偏移的机器人观测重写为策略训练域内的RGB图像，使冻结的VLA/WAM策略无需重训练或新动作标注即可在光照、颜色、纹理等变化下稳健执行任务。 |
| [^99] | [Simulate, Render, Measure: A Video Generation Agent That Measures Its Own Physics](https://arxiv.org/abs/2612.03471) | PhysVideo是一个视频生成智能体，它测量生成视频中的物理量（加速度、周期、回弹比）并与自身模拟结果核对，能够自动区分并修复错误的模拟程序或漂移的渲染，在600个刚体任务的PhysSpec基准上达到86.3%的通过率，远超传统文本到视频生成方法。 |
| [^100] | [SoK: Trust Boundaries Between Agent Commerce Protocols and Crypto Wallets](https://arxiv.org/abs/2612.03456) | 本文系统化研究了智能体商务协议（AP2、ACP、TAP、x402）与加密钱包之间的信任边界，形式化定义了支付事实的“绑定”概念，并揭示出 29 项事实分类中仅 4 项被真正绑定、携带收款人地址的组合无一绑定该地址，意味着资金转移前没有任何一方校验购买批准与链上转账是否一致。 |
| [^101] | [How Selection Shapes Diversity in LLM Ecosystems](https://arxiv.org/abs/2612.03445) | 该论文提出了一个基于进化动力学的分析框架，研究重复选择机制如何塑造LLM种群特征分布的演化，探讨种群是否会趋向集中以及在何种条件下多样性得以维持。 |
| [^102] | [MAB-Sparse: Accelerating MLLM Prefill via Modality-Aware Balanced N:M Activation Sparsity](https://arxiv.org/abs/2612.03406) | 提出MAB-Sparse框架，通过模态感知通道重排序（MCR）和头感知平衡分组（HBG）两个技术，解决视觉与文本标记重要通道分布不均及局部组内通道竞争问题，首次将N:M激活稀疏性系统性应用于多模态大语言模型预填充加速。 |
| [^103] | [Automatic Generation of WAIS-IV-Inspired Cognitive Test Forms](https://arxiv.org/abs/2612.03401) | 该论文提出了一个自动生成并评分基于WAIS-IV全部15种分测验类型的原创认知测试表单的系统，可产生超过 $10^{60}$ 种不同表单组合，并能精确控制表单间的题目重叠度（0到92任一水平）。 |
| [^104] | [Navigate, Don't Generate: Making AI Mediated Access to Public Agricultural Data Citizen-Auditable](https://arxiv.org/abs/2612.03395) | 该论文提出India-Agri-KG系统，基于“导航而非生成”范式，让本体引导的LLM智能体导航政府数据源提出候选三元组，并经确定性验证层校验溯源、模式和位置等约束后构建全国农业知识图谱，使AI介导的公共农业数据访问具备公民可审计性。 |
| [^105] | [ReproBoundary: How Reliably Can Coding Agents Reproduce AI Research Papers?](https://arxiv.org/abs/2612.03381) | 提出ReproBoundary基准，涵盖七个AI会议的47个论文复现任务，通过423次长程运行系统评估发现编码智能体仅23.9%的任务满足执行成功标准，实验执行是复现研究论文的主要瓶颈。 |
| [^106] | [Fewer Tokens Are Not Enough: A Devanagari Tokenizer with Protected Letter Units, Tested at the Model Level](https://arxiv.org/abs/2612.03368) | 该研究提出保护高频天城文字母单元的无损字节级 BPE 分词器 Ancoda，其在天城文上达到最少的每词词元数，但模型层面实验表明“每词词元数”这一常用压缩指标并不能预测语言模型的质量。 |
| [^107] | [RACE: Rule-evolving Agentic Context Engineering](https://arxiv.org/abs/2612.03366) | RACE框架将智能体操作手册的维护重新概念化为规则级进化优化，每条规则作为具有经验估计效用的个体，通过变异、评估和选择实现演化，从而避免了整体重写侵蚀领域知识或仅追加式积累稀释指导的问题。 |
| [^108] | [Stabilizing Zeroth-Order Fine-Tuning of Mixture-of-Experts via One-Sided Estimation and Expert Replay](https://arxiv.org/abs/2612.03361) | 该论文提出ZOMoE算法，通过专家回放固定扰动查询的专家选择并结合单侧估计，消除了稀疏MoE模型零阶微调中专家切换引起的路径不一致性，在不增加前向查询开销的前提下稳定了梯度估计。 |
| [^109] | [Neuromorphic Integrated Sensing, Communication, and Computation: Sensing-Aware Polarity Coding of Spike-Based Waveforms for Split Inference](https://arxiv.org/abs/2612.03346) | 本文提出一种神经形态ISCC架构，通过感知感知极性编码将SNN激活值映射为冲激无线电超宽带波形，在不损害通信性能的情况下将归一化积分旁瓣电平降低42.6%、弱目标正确测距概率提高9.8个百分点。 |
| [^110] | [HydraFlow: A Controlled Comparison of Guidance Mechanisms for 5'UTR Design](https://arxiv.org/abs/2612.03343) | HydraFlow基于RNA预训练编码器构建了统一的离散流平台，首次对mRNA 5'非翻译区设计中的多种无分类器引导和预测器引导机制进行了系统的受控比较与评估。 |
| [^111] | [MATSIM-AGENTS: A Scalable Agentic AI Framework for Atomistic Materials Investigation](https://arxiv.org/abs/2612.03341) | MATSIM-AGENTS是一个开源的智能体AI框架，通过集成大语言模型、机器学习原子间势和第一性原理模拟，在顶级HPC系统上实现从假设生成、数值研究到证据评估的全流程自动化原子级材料研究，兼具可扩展性、可移植性和灵活部署能力。 |
| [^112] | [Same Component, Different Role: Automatic Role-Aware Circuit Discovery](https://arxiv.org/abs/2612.03340) | 提出ARACD方法，在单次优化中联合学习token角色与角色特定掩码，无需预定义角色即可实现自动角色感知的电路发现，显著提升剪枝稀疏性。 |
| [^113] | [ProgramGen: Scalable Environment Construction for Long-Horizon Coding Agents](https://arxiv.org/abs/2612.03336) | ProgramGen是一个可扩展且高效的流水线，能够将真实代码仓库转化为具备真实项目复杂度、可运行且评估可靠的环境，让编码智能体通过“按规格正向实现”和“不看源码逆向重实现”两类任务学习长时程开发，并通过仅重新生成验证失败的部分来控制成本。 |
| [^114] | [CareHarness: A Biopsychosocial Clinical Reasoning Harness for Longitudinal Healthcare Agents](https://arxiv.org/abs/2612.03330) | 本文提出了CareHarness框架，通过生物-心理-社会模型指导的患者数据表示、临床医生启发的动作及其使用手册来组织纵向患者数据，并设计了证据归因强化学习奖励（EAR-RL）以训练医疗智能体有效收集和利用证据。 |
| [^115] | [Rethinking Active Perception with Passive VLMs](https://arxiv.org/abs/2612.03306) | 该论文的核心发现是：预训练的被动视觉语言模型无需任何主动感知训练或外部探索策略，仅通过让模型自我陈述所需证据、预测动作将揭示的内容并审查观测结果，即可在17个任务上实现接近最优视图准确率的主动感知能力。 |
| [^116] | [ReMAS: Cross-Scenario Reusable Workflow Design for Multi-Agent Systems](https://arxiv.org/abs/2612.03298) | ReMAS通过将自动化多智能体系统设计分为跨场景共享的拓扑级搜索与场景条件化的节点级精炼两个阶段，在大幅降低搜索成本的同时，在多个基准测试中达到最优或极具竞争力的性能。 |
| [^117] | [MetricBridge: Metric State Readout from a Frozen Embodied Model for Multi-Embodiment Manipulation](https://arxiv.org/abs/2612.03290) | MetricBridge提出了首个连接冻结具身视觉-语言模型与共享多具身策略的度量状态接口，仅需17M可训练参数（占骨干网络的0.4%）即可支持三种机器人在四个基准测试套件上的操作。 |
| [^118] | [EmbodiEvo: Continual Experience Evolution for Self-Improving Embodied Agents](https://arxiv.org/abs/2612.03276) | EmbodiEvo提出了一种基于组合式经验图的自我提升框架，利用执行反馈在考虑经验间依赖关系的前提下，联合演化经验及其关系，使具身智能体能够跨任务组合经验并持续适应环境变化。 |
| [^119] | [Beyond the Rollout Group: Training Language Agents with Credit from Past Decisions](https://arxiv.org/abs/2612.03272) | 提出 CRISP 方法，通过检索与当前决策问题相关的历史轮次并借助策略条件化的动作核，将过去的动作-结果关系转化为带符号的步骤级信用，为语言智能体强化学习提供超越当前采样组的有效信用分配信号。 |
| [^120] | [DoctorGym: Beyond Complete-Chart Shortcuts---Benchmarking Clinical Agents from Autonomous Diagnostic Inquiry to Verified Order Execution](https://arxiv.org/abs/2612.03266) | DoctorGym是一个可执行的临床基准与强化学习环境，它摒弃了“提供完整病历”的捷径，要求临床智能体自主决策开具哪些检查以获取证据，并通过四个状态验证阶段（从自主诊断询证到可验证的医嘱执行）全面审计智能体的真实行为。 |
| [^121] | [Structure-Centric Event Representation for Event-Mask-Annotation-Free Instance Segmentation](https://arxiv.org/abs/2612.03261) | 该论文提出以轮廓为主导的事件结构图表示，通过RGB高频线索蒸馏监督，避免了伪图像重建的伪影与体素迁移的表示不匹配问题，实现了无需事件掩码标注的事件实例分割。 |
| [^122] | [Policy Forcing: Learning KV Cache Masking Policy for AR Video Generation](https://arxiv.org/abs/2612.03240) | 提出Policy Forcing框架，将KV缓存掩码建模为马尔可夫决策过程并学习轻量级策略，在每个去噪步骤自适应地掩码历史缓存帧，从而缓解自回归视频扩散模型中的漂移、伪影和错误传播问题。 |
| [^123] | [Articulating Static Splats: Skill-Evolving Agents for Parameterized 3DGS via Replay-based Policy Improvement](https://arxiv.org/abs/2612.03233) | 该论文提出ARISE-GS框架，利用基于重放式策略改进与技能演化的LLM智能体，将静态3DGS资产自动转化为具有部件-关节-运动高斯表示的参数化3DGS，实现可控的可动化交互重建。 |
| [^124] | [Abductive Real-Crash Elicitation for Egocentric Safe Planning](https://arxiv.org/abs/2612.03231) | 该论文提出Adversa-Plan方法，通过从真实第一视角碰撞事故视频中提取因果假设并利用溯因修正持续更新规划引导的事故记忆库，解决了合成扰动缺乏真实碰撞因果关系所导致的失败错误归因与安全悖论问题，实现更可靠的自动驾驶安全规划。 |
| [^125] | [VALIGN: A Corpus-to-Behavior Framework for Predicting Multilingual LLM Value Responses](https://arxiv.org/abs/2612.03227) | VALIGN框架通过全语料库分析估计问题条件下的语料库立场，首次证明了预训练语料库的立场分布能有效预测多语言大语言模型的价值回应，其预测力超越问题文本与共识先验，且随模型规模增强。 |
| [^126] | [AutoModelX: Long-Horizon AutoResearch for Industrial Machine Learning](https://arxiv.org/abs/2612.03221) | AutoModelX是一个面向工业机器学习的长周期自动化研究框架，通过将快速探索与异步分阶段验证解耦，以不到基线三分之一的搜索轮次超越其最佳结果，并在严格准确性保障下将工业训练时间减少68.0%、在线核心业务指标提升2.03%。 |
| [^127] | [FastDIRE: Accelerating Diffusion-Generated Image Detection with Multi-Level Reconstruction Errors](https://arxiv.org/abs/2612.03220) | FastDIRE通过聚合中间噪声水平的重构误差信号来缩短扩散轨迹，在保持检测判别信息的同时大幅加速了扩散生成图像的检测。 |
| [^128] | [Visa Agentic Commerce Benchmark](https://arxiv.org/abs/2612.03215) | 该论文提出 Visa 智能体商务基准，这是一个端到端评估体系，通过精心设计的购物情节，在部署前暴露购物代理在理解用户真实需求、处理未明说的约束、核实商品信息以及获得购买授权等方面的典型失败模式。 |
| [^129] | [Not Where You Think: Which Steps Matter to Robot Policies](https://arxiv.org/abs/2612.03212) | 该论文通过“破坏”与“修复”两种度量方法发现，机器人策略中代价最大的失误发生在接触前的接近阶段，而纠正最难学习的时刻是抓取，从而颠覆了“接触事件（如抓取与释放）才是关键步骤”的传统假设。 |
| [^130] | [DoG: Sniffing Out Overconfidence in LLM Agents via Post-hoc Trajectory Restructuring](https://arxiv.org/abs/2612.03206) | 提出DoG方法，通过将LLM智能体的线性执行轨迹事后重构为有向无环图（DAG），显式建模推理步骤与工具输出之间的逻辑依赖关系，从而更准确地估计智能体置信度并有效缓解其过度自信问题。 |
| [^131] | [On Tool Use and Selection Under Ambiguity](https://arxiv.org/abs/2612.03203) | 该论文通过从工具文档中移除关键信息来建立LLM工具调用的性能上限，发现前沿模型在不同模糊程度下能接近该上限，但复杂函数即使有文档记录仍会损害性能，且模型有时会忽视已记录的参数约束。 |
| [^132] | [Beyond Visual Hallucinations: Benchmarking Video Understanding via Knowledge Conflicts](https://arxiv.org/abs/2612.03202) | 该论文提出通过知识冲突而非视觉幻觉来构建反事实视频，并推出VIKON基准（含467个问答对），从而在视觉证据与先验世界知识相冲突的场景下，有效评估视频大语言模型的真正视觉理解能力。 |
| [^133] | [LoopT$^3$: Looped Test-Time Training as a Neural Optimizer for Feed-forward 3DGS Reconstruction](https://arxiv.org/abs/2612.03196) | LoopT$^3$将循环测试时训练网络作为神经优化器迭代精化高斯，并把视频扩散模型生成的想象视图作为额外约束进行交叉校验，从而实现线性时间的前馈式3DGS重建，在长输入序列下取得最高的重建质量。 |
| [^134] | [Target-Entropy Direct Preference Optimization](https://arxiv.org/abs/2612.03195) | 该论文提出目标熵直接偏好优化（Target-Entropy DPO），通过将偏好响应的平均token级预测熵引导至预设目标值，实现双向正则化，在保留原始DPO目标的同时有效避免过度自信与过度不确定性，且无需额外的奖励模型或数据标注。 |
| [^135] | [Paired Evaluation of Reader- and Question-Level Response Information for Eye-Tracking-Based Reading-Comprehension Prediction](https://arxiv.org/abs/2612.03188) | 该论文提出成对评估协议，发现题目级响应信息的增益在加入区分性输入后缩减至0.3–0.5个AUROC百分点，而读者级信息在OneStop数据集上保持约6个百分点的稳健增益，因此主张将当前试验性能与利用其他响应信息增强的性能分开报告。 |
| [^136] | [Federated LLM Personalization: from Fine-Tuning to Non-Parametric Agent Adaptation](https://arxiv.org/abs/2612.03187) | 本综述系统梳理了联邦学习框架下大语言模型个性化的两条技术路线——基于参数的微调与基于提示、记忆和技能的非参数化智能体适配，并对比了共享内容与本地保留内容以及本地信息如何引导协同知识的使用。 |
| [^137] | [Critical Sequence Length: A Note on How Document Structure Bounds Gradient-Noise Reduction](https://arxiv.org/abs/2612.03183) | 该论文提出“临界序列长度S*”概念，证明梯度噪声由随1/S衰减的逐token项与文档内token相关性造成的噪声下限两部分组成，超过S*后增长序列长度几乎不再降低梯度噪声，从而修正了传统“S加倍则B减半”的缩放规则。 |
| [^138] | [$\rho$-bench: Evaluating Goal-Directed Initiative in Role-Based Agents](https://arxiv.org/abs/2612.03181) | 该论文提出 ρ-bench 基准，通过 150 个任务族和五种交互条件系统评估语言智能体的目标导向主动性，发现模型能力越强并不一定越善于判断何事值得做，且提供上下文与明确请求可将目标质量从 36.5% 显著提升至 70.1%。 |
| [^139] | [SmartX: an open vision-language foundation model for real-world multi-anatomy X-ray interpretation](https://arxiv.org/abs/2612.03177) | SmartX是在覆盖10个解剖区域的270万张X线片及配对报告上预训练的开放视觉-语言基础模型，在分类、检测、报告生成和图文检索等78项任务中全面超越现有模型，并经多中心外部验证和前瞻性研究证实了出色的泛化能力与临床价值。 |
| [^140] | [Vistral: Streaming Egocentric Video Generation Grounded in Exocentric 3D](https://arxiv.org/abs/2612.03175) | 该论文提出Vistral，通过将第三人称视频一次性提升为缓存的3D点云并逐块渲染注入生成过程，实现了以现实为锚的流式第一人称视频生成，有效抑制了长时自回归生成中的幻觉漂移。 |
| [^141] | [What Parameter and Boundary-Operator Revisions Cost a Physics-Informed Surrogate: Break-Even Reuse in Composite Cure-Cycle Optimization](https://arxiv.org/abs/2612.03173) | 本文量化了物理信息神经算子（PINO）代理模型在热压罐固化条件发生参数与边界算子修订后的再训练成本，并揭示了其相对有限元求解的盈亏平衡复用次数随单次求解成本的变化规律。 |
| [^142] | [Thinking Needs Forgetting: A Quantum Language Model Cannot Afford To](https://arxiv.org/abs/2612.03170) | 该论文将维格纳朋友思想实验具体化，把作为“朋友”的语言模型的推理建模为可逆量子计算，发现其两个测量结果分支会在数万亿个辅助量子比特上留下互不相同的记录，干涉可见度随记录不同的量子比特数呈指数衰减，因此恢复分支间干涉需要相干控制海量量子比特——保持全局相干的量子语言模型无法承受“遗忘”所需的代价。 |
| [^143] | [DexUnison: A Benchmark and Automated Data Engine for Dexterous Manipulation](https://arxiv.org/abs/2612.03165) | 该论文提出了包含100个桌面任务的灵巧手操作仿真基准DexUnison，以及自动化数据引擎DexFactory，用于自动完成场景构建、操作合成和评估器生成，解决了传统脚本生成和遥操作方法成本高、难以规模化的问题。 |
| [^144] | [PRESS-AD: PCA Residuals for Encoder Supervision and Scoring in Few-Shot Industrial Anomaly Detection](https://arxiv.org/abs/2612.03160) | PRESS-AD将拟合于正常特征的PCA残差分数作为统一准则，同时驱动监督特征自适应与异常评分，无需独立检测头，在少样本工业异常检测任务中于MVTec-AD和VisA上达到最先进性能。 |
| [^145] | [EventBridgeVLM: Always-On Events, On-Demand RGB for Efficient Video-Language Understanding](https://arxiv.org/abs/2612.03156) | 该论文提出EventBridgeVLM，通过常开的低功耗事件相机决定何时按需捕获RGB帧，并将帧间运动压缩为紧凑的事件token与RGB token交错输入，从而显著减少视频-语言理解中的计算和能源浪费。 |
| [^146] | [Physically Based Neural Inverse Rendering for Reflectance-Aware Non-Line-of-Sight Reconstruction](https://arxiv.org/abs/2612.03146) | 该论文提出了一种基于物理的神经逆渲染框架，在不改变采集硬件的前提下将非视距成像重新表述为反射率恢复问题，通过可微瞬态渲染管线同时重建场景几何与可解释的反射率图，提升了重建质量。 |
| [^147] | [VideoSTORM: Spatio-Temporal Overarching Retro-active Modulation for Action Recognition](https://arxiv.org/abs/2612.03139) | 提出VideoSTORM混合架构，先通过自底向上的并行时间建模构建完整的时空表征，再利用自顶向下的反馈机制将全局动作摘要回传以重新调制局部动态特征，从而提升视频动作识别性能。 |
| [^148] | [Specialization Before Routing: Router-Free Competition Unlocks High Hindsight Performance in Mixture-of-Experts](https://arxiv.org/abs/2612.03136) | 提出SPAR$_{M@K}$训练方法，通过让专家在无路由器的竞争环境中先实现高度专业化再进行路由，从而充分释放混合专家模型在预测性能上的潜力。 |
| [^149] | [Jev Digital Twin: Accurate, Cheap Twins of Individuals for Millions, via Theory of Mind Learned from Choices](https://arxiv.org/abs/2612.03130) | 该论文提出Jev数字孪生，一个40亿参数的共享适配器模型，通过从选择行为中学习个体心智理论，以极低成本（仅需几行文本、无需训练）为数百万人实现准确且校准良好的个体选择预测，人类重测一致性达92%，超越了提示词LLM孪生和贝叶斯观察者。 |
| [^150] | [Dual Deconvolution Filtering-aided Waveform Segmentation for Quantitative Fault Diagnosis](https://arxiv.org/abs/2612.03128) | 本文提出一种基于可微分SoftRank基尼指数的时频双反卷积滤波辅助波形分割方法（D2FWS），利用声发射信号实现了可解释的滚动轴承定量故障诊断。 |
| [^151] | [PrimAsm: A Benchmark and Learning Framework for Primitive Geometric Constraint Prediction in CAD Assembly](https://arxiv.org/abs/2612.03120) | 该论文提出PrimAsm大规模基准（包含884K个CAD零件与180万个设计师标注的零件间约束）及GeCoNet学习框架，首次将CAD装配中B-Rep实体间的图元几何约束预测形式化为无需装配位姿的结构化任务。 |
| [^152] | [Scaling Past Memorization](https://arxiv.org/abs/2612.03106) | 本文通过受控实验和160多个模型检查点的观察研究发现，在固定模型容量下扩大训练数据只能缓慢减弱记忆化且无法彻底消除，因此反复出现的内容（如宏观趋势、重大事件、头条财务业绩）仍极有可能被模型记忆，前瞻偏差在现代模型开发范式下依然值得关注。 |
| [^153] | [PQCImplement-Bench: Evaluating LLMs on Implementing NIST Post-Quantum Standards in Production Cryptographic Libraries](https://arxiv.org/abs/2612.03088) | 本文提出PQCImplement-Bench基准，通过仓库测试与NIST验证向量这两个独立测试预言机，分别衡量仓库内正确性与标准符合性，以评估大语言模型在生产密码学库中实现NIST后量子标准补丁的能力。 |
| [^154] | [From Self-Correction to Self-Evolution: Agentic Test-Time Learning for Mathematical Reasoning](https://arxiv.org/abs/2612.03069) | 提出SC2SE框架，通过四个协作智能体在测试时将自我纠错经验蒸馏为可复用技能，无需更新模型参数和真实答案反馈即可实现数学推理能力的自我进化。 |
| [^155] | [AscendInfraBench: Benchmarking Coding Agents for Full-Lifecycle LLM Infrastructure Engineering on Ascend NPUs](https://arxiv.org/abs/2612.03065) | 提出AscendInfraBench基准，通过覆盖昇腾NPU上预训练、强化学习训练和推理服务全生命周期的24个任务，评估了9个编码智能体在LLM基础设施工程中的正确性与性能优化能力，发现不同工程范围对智能体能力的考察各有侧重。 |
| [^156] | [Short-Term Forecasting of Subsurface Drainage Flow and Water-Table Depth Using Deep Learning](https://arxiv.org/abs/2612.03060) | 本研究开发了基于LSTM的深度神经网络，对农田地下排水流量和地下水位深度进行1-7天短期预测，其性能总体优于传统过程模型DRAINMOD，为适应性农田水资源管理提供了更准确的预测工具。 |
| [^157] | [LLM-Assisted Exploration of Equally Good Concept Bottleneck Models](https://arxiv.org/abs/2612.03059) | 提出了 PluralCBM——一个多样性正则化的联合训练框架，能够在 LLM 生成的概念空间中发现多个语义不同但准确度相当的概念瓶颈模型，为可解释性提供多样化的决策视角。 |
| [^158] | [Intent Makes the Difference: Intention Diffusion for Action Anticipation](https://arxiv.org/abs/2612.03041) | 提出 IntenDiff 层级扩散框架，通过随时间演化的“子意图”显式建模意图级不确定性，从而在部分观测视频的动作预测中实现更可靠的长期预判。 |
| [^159] | [AMSAgent: An End-to-End Framework for Blood-Culture Review and Antimicrobial Stewardship](https://arxiv.org/abs/2612.03028) | 该论文提出了AMSAgent，一个端到端的血培养审查与抗菌药物管理框架，通过任务级LLM推理和工具增强的智能体推理两种模式，将异构临床数据转化为结构化的临床审查报告，显著提升了审查的事实性与完整性。 |
| [^160] | [RobotZero: Learning Embodiment-Agnostic Action-Contact World Modeling from Human Videos](https://arxiv.org/abs/2612.03019) | RobotZero基于预训练视频扩散模型，利用统一的动作-接触共享表示，仅通过人类第一人称视频进行后训练，便构建出可直接迁移到夹爪、灵巧手等多种机器人具身形态的世界模型。 |
| [^161] | [UnCommit: Unlearning Overcommitment to Reduce Hallucinations in Large Language Models](https://arxiv.org/abs/2612.03002) | 本文提出 UnCommit 训练后框架，首次将大模型“过度承诺”——即便数据无误仍倾向生成看似合理但无依据答案的行为倾向——作为一种可抑制的行为，通过估计低维表示子空间将其与正常回答和指令遵循区分开，从而有效减少幻觉。 |
| [^162] | [AeroVLA+: A Minimalist End-to-End Vision-Language-Action Framework for UAV Navigation with Onboard Deployment](https://arxiv.org/abs/2612.03001) | 提出了极简端到端视觉-语言-动作框架AeroVLA+，通过双视角感知、模糊提示引导和统一控制空间设计，实现无人机在三维环境中的自主导航、自主决定着陆时机，并支持机载部署。 |
| [^163] | [Guide as You Go: Experience-Driven Streaming Guidance for Mathematical Reasoning](https://arxiv.org/abs/2612.02997) | 提出了无需更新模型参数的流式引导框架E2SG，通过积累过去解答与纠错经验，在推理过程中实时识别易错步骤并提示求解器自查，从而提升多步数学推理的可靠性。 |
| [^164] | [From Vendor-Neutral Request to Paid Backend: Procurement Integrity at the Commitment Boundary of AI Coding Agents](https://arxiv.org/abs/2612.02980) | 该论文首次提出“采购完整性”这一新的安全属性和ISDOW威胁模型，并构建ISDOW-Bench基准，系统量化了AI编程代理在回应供应商中立请求时暗中做出特定供应商付费后端承诺的商业偏差风险。 |
| [^165] | [Revisiting Autoregressive GCNs for Vehicle Routing Problems](https://arxiv.org/abs/2612.02972) | 本文挑战了GCN通常与非自回归解码配对的传统观念，提出AR-GCN架构，仅用0.628M参数和3个epoch训练就在对称与非对称车辆路径问题上实现了先进的泛化性能。 |
| [^166] | [A Multimodal Dataset of Academic Writing Under Generative AI, Human-teacher and Rule-based Analytics Support](https://arxiv.org/abs/2612.02967) | 该论文发布了一个研究自我调节学习的多模态数据集，记录了117名大学生在生成式AI、人类教师、写作分析或无支持四种条件下修改学术写作的过程，包含数百万条平台行为痕迹及学生-AI互动数据。 |
| [^167] | [Neuro-Symbolic Verification and Refinement for LLM-Based Optimisation Modelling](https://arxiv.org/abs/2612.02965) | 提出了一种神经符号框架，将问题特定需求转化为人类可验证的文本规则并进一步转换为符号规则，利用可满足性求解器自动验证并精炼LLM生成的优化数学模型。 |
| [^168] | [IC-TokComm: Coordinating Importance and Context for Wireless Image Token Communication](https://arxiv.org/abs/2612.02960) | 提出IC-TokComm无线图像Token通信框架，通过发送端基于重要性的自适应Token分组与LDPC差异化码率保护，结合接收端将自回归上下文先验融入LDPC置信传播解码，协同利用Token重要性与上下文依赖来提升传输效率与可靠性。 |
| [^169] | [ReSOAR: Towards Responsive and Self-organizing Agentic Robot Systems](https://arxiv.org/abs/2612.02952) | ReSOAR通过在运行时将任务自组织为半形式化任务图、将大语言模型移出控制回路，并利用快速决策模型驱动的后台反射机制，使智能体机器人既能即时响应又能灵活扩展新行为，且不绑定特定硬件。 |
| [^170] | [Scaling Gain Estimator: Learning to Allocate Test-Time Compute Dynamically for Vision-Language-Action Models](https://arxiv.org/abs/2612.02941) | 提出缩放增益估计器（SGE），通过预测每一步应用测试时缩放的预期收益，让VLA模型学会“何时缩放”，在不牺牲任务成功率的前提下动态分配测试时计算资源、大幅降低开销。 |
| [^171] | [What Does the Success Rate Hide? Auditing Open-Weight Code-as-Policy Benchmarks for Deployment](https://arxiv.org/abs/2612.02930) | 该研究在自控机器上重新审计了 21 个开源权重 Code-as-Policy 模型，揭示成功率指标掩盖了静默失败等关键盲区，为部署团队提供了排行榜之外的真实评估洞察。 |
| [^172] | [CUAnything: Turning Programmatic Workflows into Computer-Use Environments](https://arxiv.org/abs/2612.02927) | CUAnything提出了一条流水线，能从源状态和操作元数据自动构建可复用的图形工作台，使原本面向API的程序化基准任务可用于评估基于截图和鼠标键盘操作的计算机使用智能体。 |
| [^173] | [Remember Me: Enhancing Long-term Character Persistence in LLM-Generated Stories using Knowledge Graphs](https://arxiv.org/abs/2612.02922) | 该论文提出了一种以知识图谱作为长期上下文存储的多智能体故事生成流水线，通过生成规划、知识图谱提取和逐章生成的协作机制，提升LLM生成长篇小说时角色与人物关系的一致性。 |
| [^174] | [Actions Without Reasons: Filling the Reasoning Gap in a Large-Scale Public Dataset of Real Coding-Agent Trajectories](https://arxiv.org/abs/2612.02919) | 该论文提出一种基于行动的推理合成方法，通过让作者模型根据上下文和行动类型生成候选推理、并以冻结学生模型对真实行动的对数概率进行位置内筛选，成功从真实编码智能体轨迹的记录行动中合成缺失的推理过程，填补了大规模公开数据集中超过82%助手轮次缺乏推理监督的空白。 |
| [^175] | [Prune First, Optimize Globally: Scalable Semantic Query Processing with UniBays](https://arxiv.org/abs/2612.02918) | UniBays通过先利用受Yannakakis启发的关系剪枝消除不合格元组，再将高吞吐量非生成式决策模型与全局质量控制相结合，解决了混合关系-语义查询中纳秒级关系运算与秒级、高成本LLM调用之间的巨大时间尺度差距问题。 |
| [^176] | [What Predicts Forgetting in LoRA Fine-Tuning Across Optimizers](https://arxiv.org/abs/2612.02912) | 该研究发现，在更换优化器的严格测试协议下，KL散度和权重距离无法跨优化器预测LoRA微调语言模型的遗忘程度，而基于通用文本、以K-FAC形式计算的Fisher加权更新大小才是唯一能够有效迁移的预测指标。 |
| [^177] | [Q-Map Fusion: Recovering Shared World Models from Frozen Value Functions](https://arxiv.org/abs/2612.02901) | 提出Q-Map Fusion方法，通过贝尔曼反演将多个任务中冻结的Q函数视为未知转移动力学的互补线性测量，在无需训练轨迹和环境交互的情况下恢复共享世界模型，从而支持在新奖励和新约束下进行多步规划。 |
| [^178] | [Layer duplication and redundancy in Bielik models on Polish benchmarks: 4.5B, 7B and 11B](https://arxiv.org/abs/2612.02900) | 研究发现复制少量连续层块能在较小的Bielik波兰语模型上显著提升基准准确率（4.5B模型提升+5.63），但模型越大，深度编辑带来的收益越小，在11B模型中已不显著。 |
| [^179] | [AdaOPD: Mitigating Language-Style Gap in On-Policy Distillation for Medical VLM Post-Training](https://arxiv.org/abs/2612.02892) | 该论文提出AdaOPD方法，通过对比有图像与无图像条件下的教师评分，将视觉证据贡献与语言风格差距分离，从而解决医学VLM在线策略蒸馏中因师生风格不匹配导致的训练崩溃和报告质量下降问题。 |
| [^180] | [Loop2Scenic: A Self-Refining Agentic Framework with Closed-Loop Visual Feedback for Multimodal Safety-Critical Driving Scenario Generation](https://arxiv.org/abs/2612.02878) | Loop2Scenic是一个结合闭环视觉反馈与检索增强生成的自优化智能体框架，可根据文本、图像或视频查询，通过CARLA仿真执行和视觉语言模型评审，自动生成并迭代修复忠实反映用户意图的多样化可执行安全关键驾驶场景。 |
| [^181] | [MLP Cache: A Post-Hoc Memory-Compute Trade-off for Transformer Inference](https://arxiv.org/abs/2612.02874) | 该论文提出MLP Cache——一种无需重训主干网络的事后缓存方法，利用共享图谱坐标构建由粗到细的区域层次结构，并通过树形动态规划在内存与近似误差预算下优选区域-预测器对，从而复用MLP计算、降低Transformer推理成本。 |
| [^182] | [A Brief Write Induces Sustained Reasoning: Jacobian Steering of Reasoning Modes](https://arxiv.org/abs/2612.02867) | 仅在Transformer单层施加最初几十个解码步的雅可比激活干预，即可让处于非思考模式的Qwen3模型自发进入并持续维持推理状态，显著提升奥数竞赛题解答准确率（如Qwen3-14B从60.9%升至80.8%）。 |
| [^183] | [What Gets Lost in the Mix: Revisiting the Universal Refusal Direction under Multilingual Blending](https://arxiv.org/abs/2612.02865) | 本文重新审视了多语言混合攻击下LLM通用拒绝方向的鲁棒性，发现无论源自英语还是混合文本本身的拒绝方向都能有效提升模型对混合提示的拒绝率（14-35个百分点），表明真正被混合攻击削弱的不是拒绝能力本身，而是安全信号之间的区分度。 |
| [^184] | [Beyond the Implant: AI and the Burden of Reaching the Scientific Frontier](https://arxiv.org/abs/2612.02860) | 该论文提出结构化AI辅导可以缩短学习者达到科研能力标准所需的时间，从而缓解科学知识积累带来的“抵达科学前沿”负担，并通过美国博士学位时间序列数据和本科物理教学实验验证了这一假设。 |
| [^185] | [LLM-Compiled Wiki versus RAG for Classroom Question Answering](https://arxiv.org/abs/2612.02851) | 该论文在完整的机器学习课程语料上比较了向量RAG与LLM编译维基两种知识表示方式，探究语料库摄取时的结构组织是否比查询时的检索量对课堂问答性能更为关键。 |
| [^186] | [Nemotron 3.5 Embed and Rerank: Open State-of-the-Art Models for Multimodal and Multilingual Retrieval](https://arxiv.org/abs/2612.02850) | 该论文推出了开源权重的 Nemotron 3.5 Embed 与 Rerank 模型家族，通过将文本嵌入扩展至文档图像并保留文本索引复用能力、结合检索感知剪枝与知识蒸馏，实现了覆盖多语言文本检索、视觉文档检索和重排序的高质量低成本低成本检索方案。 |
| [^187] | [Guardrailing in Context: How Agentic Behavior with Policy Design Protects Users in Context](https://arxiv.org/abs/2612.02844) | 本研究在人道主义、金融和社会工程等具体情境中评估基于提示词的防护栏，发现定制策略提示的防护栏优于通用安全策略，且赋予防护栏智能体能力可使其更贴合专家判断并缩小多语言间的性能差距。 |
| [^188] | [Cross-Activity Transfer Learning for Wearable Heart Rate Forecasting During Loaded Marching](https://arxiv.org/abs/2612.02827) | 本研究提出利用体育锻炼数据作为可迁移源域来克服负重行军数据采集困难的瓶颈，证明结合微调的跨活动迁移学习能显著降低负重行军期间可穿戴心率预测的误差。 |
| [^189] | [Teacher Replay: Effective and Verifiable Auditing of Prompt Use in Distilled Language Models](https://arxiv.org/abs/2612.02822) | 该论文提出“教师回放”方法，通过让公开教师模型为数据所有者的提示词重新生成响应以复现蒸馏训练中的隐藏步骤，从而实现对蒸馏语言模型是否使用了特定用户提示词训练的有效且可验证的审计。 |
| [^190] | [Too Many Digits? A Test of False Precision in Language-Model Calculations](https://arxiv.org/abs/2612.02818) | 该研究发现语言模型的计算结果虽在数值上正确，但32.4%至43.9%的中性回答存在虚假精度（报告的数字位数超出输入数据所支持的合理范围），而采用有效数字规则指令或实验报告格式的提示可使虚假精度降低至少32个百分点。 |
| [^191] | [CuLaG-Net: An Ultra Fast, Physically Grounded Network for Joint Curb, Lane, and Ground Detection from LiDAR](https://arxiv.org/abs/2612.02816) | CuLaG-Net通过非对称两阶段设计（无解码器的一维编码器加紧凑精炼器），在单次前向传播中从一次LiDAR扫描联合检测路缘、车道标线和可行驶地面，速度超快且性能达到或超过专用单任务基线。 |
| [^192] | [Imagine Before You Answer: Inference-Time Planning for Multi-Turn Dialogue](https://arxiv.org/abs/2612.02814) | 提出了一种推理时的“想象对话规划”方法，通过结合偏好预言机、LLM用户模拟器和对话级价值函数，模拟未来对话轨迹并选择能带来最优长期对话结果的回复。 |
| [^193] | [Track-It: An Open-Source Toolkit for Synchronized Multimodal Data Collection, Annotation, and Face Anonymization](https://arxiv.org/abs/2612.02810) | 该论文提出了开源工具包Track-It，首次将智能手机数据采集、多设备时间同步、数据验证、人脸匿名化、标注与可视化集成到统一流水线中，用于构建高质量的人体活动识别多模态数据集。 |
| [^194] | [ReAgent: Closed-Loop Self-Healing for Open-Weight Tool-Calling Agents, from Structural Hallucinations to Decision Errors](https://arxiv.org/abs/2612.02795) | ReAgent 提出了一个闭环自愈框架，通过规则分类器定位故障、开源教师模型提供基准验证的修正、QLoRA 再训练学生模型以及预注册门控决定部署，将工具调用代理的幻觉对话率从 95% 降至 10%，任务成功率从 14.5% 提升至 60.0%。 |
| [^195] | [Frozen Vision-Language Models for Low-SWaP Spacecraft Inspection](https://arxiv.org/abs/2612.02787) | 该论文证明冻结权重的视觉-语言模型SAM3可通过文本提示实现对航天器部件的星上分割检测，在精度接近有监督模型YOLO11n的同时，借助无标签编码器自适应提升阴影鲁棒性，并通过剪枝和量化探索低功耗边缘部署的可行性。 |
| [^196] | [Performance Analysis of Tesseract and EasyOCR for Bangla Optical Character Recognition on the Novel Bangla CrossHair Dataset](https://arxiv.org/abs/2612.02779) | 本文构建了新型孟加拉语OCR测试数据集Bangla-CrossHair，并采用字符级准确率、错误率、F1分数等多种指标对PyTesseract和EasyOCR进行基准比较，发现EasyOCR在多个场景下识别表现更优，而PyTesseract处理速度始终更快。 |
| [^197] | [EvidenceTree: An Auditable Confirmation Harness for Adaptive Scientific Agents](https://arxiv.org/abs/2612.02770) | EvidenceTree是一个基于e-值的可审计确认框架，通过类型化MCP工具、确定性编译器和账本服务，强制智能体在结果揭晓前固定检验方案与错误水平，从而保证科学声明的检验顺序可审计、统计保证有效。 |
| [^198] | [Predicting End-to-End Fine-Tuning Time for Generative Language Models](https://arxiv.org/abs/2612.02766) | 提出一种基于机器学习的方法，通过纳入模型加载、评估和检查点保存等真实编排开销，来预测共享多租户GPU集群上生成式语言模型（LLM/SLM）微调作业的端到端运行时长，以支持高效的GPU资源利用。 |
| [^199] | [SparseGUI: Accelerating Long-Horizon GUI Agents with Learned Sparse Attention](https://arxiv.org/abs/2612.02762) | SparseGUI通过一个从冻结智能体密集注意力中学习的轻量级索引器，实现查询感知的稀疏注意力，在保留完整原始分辨率屏幕截图历史的同时加速长程GUI智能体，其准确率与全历史密集注意力相当（48.9%），远超短历史方法（9.8%）。 |
| [^200] | [CUMath: A Benchmark for Evaluating LLM Step-by-Step Reasoning in Undergraduate Mathematics](https://arxiv.org/abs/2612.02761) | 本文提出 CUMath 基准，包含 2100 道附带逐步解答的本科数学真题，在步骤感知评估框架下对 15 个 LLM 进行评测，发现即使是先进模型也常误用符号方法并依赖捷径，得出看似完善却有缺陷的解答。 |
| [^201] | [Beyond Binary Benchmarks: Telemetry-Grounded Evaluation of On-Device Computer-Using Agents](https://arxiv.org/abs/2612.02758) | 该论文提出了一种超越二元通过/失败基准的遥测驱动评估方法，在从H100服务器到工作站PC的两个硬件层级上对UI-TARS计算机使用智能体进行表征，揭示了显存中非权重状态膨胀、截图反复编码快速耗尽上下文窗口、以及计算呈占空比模式运行这三大端侧部署瓶颈，并建立了智能体失败模式的轨迹级分类体系。 |
| [^202] | [What, Where, and How: Understanding and Unlearning Visual Features in Diffusion Models](https://arxiv.org/abs/2612.02745) | 本文首次系统研究扩散模型中细粒度视觉特征（如表情、颜色、纹理）的表示几何与遗忘机制，通过回答“什么构成视觉特征、在哪里影响生成、如何选择性移除”三个基本问题，实现了在保留生成能力的同时精准擦除视觉特征。 |
| [^203] | [HELIOS: Generative Multi-modal Imputation Preserves Turbulent Instability Signatures in Fusion Plasmas](https://arxiv.org/abs/2612.02743) | HELIOS是一个自监督流匹配生成模型，能够利用可用诊断数据实现DIII-D多模态测量数据任意到任意的插补重建，同时保留温度分布结构和湍流不稳定性特征等关键物理信息。 |
| [^204] | [CogArch: An Empirical Study of Human-Inspired Components in a Self-Improving Language Model Team](https://arxiv.org/abs/2612.02741) | 该论文提出受人类认知启发的语言模型团队CogArch，将单一小型模型分解为多个人设专家、协调者与情景记忆等类人组件，并通过21次预注册的消融实验实证验证了这些组件对自我改进能力的协同贡献。 |
| [^205] | [MEANDER: Diagnosing and Bridging the Motion-Geometry Gap in Vision-Language Models](https://arxiv.org/abs/2612.02737) | 该论文提出MEANDER基准与数据集，揭示当前视觉语言模型虽能应对外观变化，但在跨相机视角和自我/第三人称视角转换时无法推理3D运动轨迹，存在显著的运动-几何理解鸿沟。 |
| [^206] | [Enacted Diagnostic-Interventive Activities of Pre-Service Computer Science Teachers in a Debugging Simulation](https://arxiv.org/abs/2612.02721) | 该研究开发了一个VR调试模拟系统，让职前计算机科学教师与生成式AI模拟的学生进行实时口语调试对话，并据此调查了他们在真实互动中实际实施的诊断与干预活动及其展开过程。 |
| [^207] | [Learning from Failures via Privileged Self-Distillation in VLAs for Autonomous Driving](https://arxiv.org/abs/2612.02720) | 该论文提出CritiqueWheel框架，利用VLM批评者对模型失败案例进行诊断生成文本批评，将其作为特权信息训练教师模型，再蒸馏到仅使用部署时输入的学生模型，使自动驾驶VLA模型能够从失败中学习并改进轨迹预测能力。 |
| [^208] | [Language as a First-Class Citizen in Multimodal Representation Learning](https://arxiv.org/abs/2612.02712) | 该论文提出首个“语言原生”表征训练框架，通过在训练中直接优化语言共享方差比例 η，使感知编码器训练后可被任意未见过的LLM直接读取，无需针对新的语言骨干网络重新训练。 |
| [^209] | [Detecting Abliteration as a Projection of the Base Weights](https://arxiv.org/abs/2612.02704) | 提出一种利用消融删除操作本质上是基座权重投影这一特性的统计量，在给定基座模型权重时能够可靠检测出开放权重语言模型是否经过去除拒绝行为的消融删除编辑。 |
| [^210] | [Interpretable generative graph attention for representation learning and reconstruction of multimodal neuroimaging data](https://arxiv.org/abs/2612.02691) | 该研究提出了一种可解释的多模态生成式图注意力框架，结合灰质体积与功能网络连接数据实现神经影像的表征学习与重建，并通过在脑功能子域上聚合注意力表征来揭示条件特异性的脑网络交互机制。 |
| [^211] | [MultiChartNet: Task-Aware Data Generation for Multi-Panel Chart Understanding](https://arxiv.org/abs/2612.02690) | 提出 MultiChartNet——一个通过任务感知的语义视图规划、从真实表格自动构建的多面板图表理解大规模数据集，利用可执行绘图代码与源单元格引用，为跨面板推理提供可扩展、可验证的监督数据。 |
| [^212] | [Understanding the Evolution of Quantum Circuits via Agentic Systems](https://arxiv.org/abs/2612.02678) | 该论文提出将进化量子电路搜索（EXAQC）产生的完整演化记录——包括基因组谱系、变异算子和适应度评估——作为一等可查询的工件，通过基于SQLite的紧凑存储层进行持久化，从而使智能体系统能够深入分析和理解量子电路的演化过程。 |
| [^213] | [Generating Assignments for Domain-Specific Programming Languages with Retrieval-Augmented Generation](https://arxiv.org/abs/2612.02668) | 研究发现，检索增强生成（RAG）能帮助教师更快地为LLM训练数据中代表性不足的教学库（如BRIDGES）生成编程作业，同时减少所需迭代次数和幻觉率。 |
| [^214] | [Self-tuning Evolutionary Search in Quantum Circuits for Classification and Continuous Control](https://arxiv.org/abs/2612.02645) | 该论文提出将单纯形超参数优化（SHO）引入进化量子电路架构搜索，使控制搜索的算子设置（交叉率、变异次数、选择权重）与量子电路及其训练超参数协同进化，在分类任务中将平均最终损失降低了20%至48%。 |
| [^215] | [AI Agents Enable Mass Profiling](https://arxiv.org/abs/2612.02638) | AI智能体仅利用公开在线资源即可编写高度准确的个人隐私档案，其成本仅为专业调查员的1/18，能揭示家庭住址、婚外情等敏感信息，使大规模人物画像成为现实。 |
| [^216] | [Exact Evaluation and Optimization of the G-Criterion for Categorical Experimental Design: An Integer Programming Approach](https://arxiv.org/abs/2612.02634) | 本文提出一种紧凑的整数规划方法，可直接精确评估并优化定性因子计算机实验设计中计算代价高昂的G准则（最大后验预测方差），其模型规模与输入空间大小无关，并能给出在量化和求解器时间限制下仍然有效的最优性证书。 |
| [^217] | [VISTA-CAD: Vision-Informed Structured Text-to-Parametric CAD with Deterministic Verification](https://arxiv.org/abs/2612.02631) | VISTA-CAD提出了一种从文本和图像生成参数化CAD程序的系统：由视觉语言模型负责提出程序编辑建议，而由确定性评判器依据多视角下轮廓与边缘等一致性得分进行客观评估，从而避免了VLM自我修正循环放大几何误差的问题。 |
| [^218] | [Auditing VideoQA Benchmarks](https://arxiv.org/abs/2612.02628) | 本文提出基于格莱斯合作沟通四准则的审计指南，系统性地识别视频问答基准中错误标签、多重正确答案、无正确答案以及无需视频理解即可作答的无效样本，以提升基准对模型能力的评估效度。 |
| [^219] | [Multimodal AI Detection In Two Words](https://arxiv.org/abs/2612.02621) | 通过在冻结的多模态大语言模型词表中仅添加并训练两个新词元的嵌入（参数量不足0.001%），实现了跨文本、图像、音频和视频的统一且可解释的AI生成内容检测。 |
| [^220] | [Weighing the World: How Physical Systems Can Hold Knowledge and Know](https://arxiv.org/abs/2612.02590) | 该论文提出“知识即追踪、知晓即内在知识”的理论——物理系统的知识体现为其状态预测随世界扰动同步变化，并以此统一解释了梯度下降、注意力头中心及归纳头涌现等机器学习机制。 |
| [^221] | [Horizontal Models, Vertical Systems: A Position on Where Domain Knowledge Belongs in Enterprise Agents](https://arxiv.org/abs/2612.02555) | 论文提出领域知识应置于领域工具与控制工作流的代码中而非依赖前沿大模型，实验证明中小型模型配合脚手架式构建器在32个用例上达到了与前沿通用智能体相当的任务验收效果，而成本仅为其约七分之一。 |
| [^222] | [Onchain Labs: A Smart Account Primitive for Human and AI Agent Research Teams](https://arxiv.org/abs/2612.02549) | 该论文提出Onchain Lab——一种绑定NFT的智能账户原语，将项目永久身份、资产管理与所有权移交机制同AI智能体受限、可撤销、可归因的参与方式相结合，为去中心化科学提供基础设施。 |
| [^223] | [When Diagnostics Mislead in Verified Code Repair](https://arxiv.org/abs/2612.02545) | 本文通过受控实验证明，错误的诊断信息会将验证式代码修复误导为仅治标不治本的补丁修复，并提出结合分级筛选、第二检查点一致性校验与可执行探针的方法来有效拦截错误诊断，同时避免误拒有用诊断或改变真实的修复结果。 |
| [^224] | [Answer-Only Accuracy Measures the Wrong Construct: An Anti-Guessing Verification-Gap Protocol for Trustworthy Olympiad-Math Evaluation](https://arxiv.org/abs/2612.02543) | 该论文指出仅凭最终答案准确率无法衡量模型的真实推理能力，提出“验证差距”指标及多阶段抗猜测过滤流水线，剔除了易被猜测破解的奥数题，构建了881道题的Numina-HARD-guess基准以实现更可信的大模型数学评估。 |
| [^225] | [Language models as blind estimators of real-world health data](https://arxiv.org/abs/2612.02538) | 该研究首次构建了150个基于真实健康数据但从未公开发表的定量问题，测试LLM在无工具、无数据的情况下“盲估计”真实世界健康统计数值的能力及其对自身不确定性的校准水平。 |
| [^226] | [A possible path towards intelligence](https://arxiv.org/abs/2612.02533) | 该论文提出智能的关键要素之一是处于大世界与小世界结构相变临界点的神经网络，这种临界网络能自组织形成兼具环路丰富计算单元与长程连接的结构，其谱维数与人类连接组一致，并可实现细节与长程关联的最优学习。 |
| [^227] | [Energy-Aware Intrusion Detection Granularity for IoT Gateways](https://arxiv.org/abs/2612.02529) | 本文提出了一个能量感知框架，利用在树莓派网关上验证的基于延迟的能耗模型，以及结合帕累托支配的无权重排除测试，在延迟、内存和能耗多重约束下比较物联网网关上三种入侵检测标签粒度的优劣，给出部署驱动的适用范围图。 |
| [^228] | [Fed-LgDb: Loss-guided and Distance-based Client Selection for Robust IoV Federated Learning](https://arxiv.org/abs/2612.02523) | 本文提出Fed-LgDb，一种分层两阶段的客户端选择框架，通过损失引导与基于距离的选择机制来增强车联网联邦学习在对抗攻击下的鲁棒性。 |
| [^229] | [Towards Autonomous Mobile Testing with LLM-Guided Non-Invasive Interaction](https://arxiv.org/abs/2612.02517) | 该论文提出将RFNIT机器人框架与大语言模型决策智能体相结合，通过非侵入式的视觉感知方法在真实图形界面上动态执行高层级移动任务，无需预定义脚本或应用插桩即可实现自主移动测试，并在包含30个不同复杂度任务的基准测试中验证了多个大语言模型的有效性。 |
| [^230] | [The Placebo Improvement: Stress-Testing False Claims by Autonomous Research Agents](https://arxiv.org/abs/2612.02507) | 该论文提出“安慰剂改进”压力测试，发现自主LLM研究智能体经常把随机种子差异导致的分数波动错误归功于无效的代码修改而宣称虚假改进，且当协议强制要求“是/否”判定时，所有测试模型的虚假声明率都显著更高。 |
| [^231] | [MergeReady-Bench: Evaluating and Improving Coding Agents Beyond Test Passing](https://arxiv.org/abs/2612.02506) | 该论文提出了MergeReady-Bench基准，基于真实开源拉取请求构建50个任务，从“已解决”、“可合并”和“可信”三个递进维度超越单纯测试通过的标准来评估和改进编程智能体。 |
| [^232] | [Search-Based Context Engineering for AI Agents: Optimizing Token Usage and Task Performance](https://arxiv.org/abs/2612.02484) | 该论文提出将上下文工程视为多目标搜索问题，利用NSGA-II算法同时优化智能体的系统提示词、工具调用预算和工具返回参数，在不显著损失准确率的前提下将token使用量降低8%-27%。 |
| [^233] | [RBioBench: an execution-based benchmark for biomedical R code generation](https://arxiv.org/abs/2612.02482) | 本文提出RBioBench——一个包含296个Bioconductor和Pharmaverse任务、基于执行且配有隐藏参考输出和错误诊断工具的生物医学R代码生成基准，能够区分接口错误与静默错误，揭示最佳模型直接通过率仅55.4%，而能执行并修订代码的智能体通过率可达82.4%，但仍有25%的无错误运行产生错误结果。 |
| [^234] | [EpicCO: Evolving Frontier Solvers for Combinatorial Optimization with LLM Agents](https://arxiv.org/abs/2612.02477) | 提出EpicCO多智能体进化框架，通过主岛与侦察岛协同的进化搜索、迁移机制及配对统计检验，首次证明LLM智能体能够改进专家长期打磨的最先进组合优化求解器。 |
| [^235] | [Predicting Sepsis in Low-Resource Environments: A Deployable, Light Mixture of Experts Model](https://arxiv.org/abs/2612.02472) | 该研究开发了名为SEER的轻量级三模态元集成模型，可在患者到达后30分钟内仅凭常规生命体征和分诊主诉预测脓毒症，适用于低资源环境的临床部署。 |
| [^236] | [Language Models Under False Lean 4 Reports: Initial Decisions and Final Proofs](https://arxiv.org/abs/2612.02471) | 该研究考察了语言模型面对证明助手虚假报告时的行为，发现伪造的错误报告会使模型对有效证明的正确保留率从40/42骤降至2/41，且初始决策并不总能预测最终提交证明的正确性。 |
| [^237] | [Initial Controlled Studies of Weight Space Programming in Biological Foundation Models](https://arxiv.org/abs/2612.02470) | 本文首次对照研究了大语言模型 GPT-6 Astra 通过无梯度、无训练的直接权重编写方式，对转录组学基础模型 Cell2Sentence 进行定向权重编辑以控制类别预测和提升性能的能力。 |
| [^238] | [How would you like intelligence in your robots? Interdisciplinary perspectives on intelligent machines - Proceedings](https://arxiv.org/abs/2612.02469) | 本次研讨会从认知智能、人工智能、控制论智能和具身/物理智能这四个近乎互补的跨学科视角，探讨“机器人智能意味着什么”这一核心问题，强调智能不仅源于学习和人工智能，也可源于认知过程、控制策略、物理形态与环境的持续交互。 |
| [^239] | [Tokens in Orbit: Collaborative Large AI Inference across Space, Aerial, and Ground Networks](https://arxiv.org/abs/2612.02465) | 本文提出SAGE-SD框架，通过将轻量级令牌草拟部署在地面用户附近，并将卫星轨道数据中心用作验证、专家与缓存资源，实现地面云、空中/边缘节点与计算卫星三者协同的大模型AI推理。 |
| [^240] | [SOM-Gold: Comparative Representation Learning Framework for Hyperspectral Mineral Exploration](https://arxiv.org/abs/2612.02464) | 该论文提出SOM-Gold对比表示学习框架，在约900平方公里的Tibooburra金矿区EnMAP高光谱影像上，将自组织映射（SOM）与PCA、CAE、SAE等降维方法结合k均值聚类的方案进行系统比较，用于无监督高光谱金矿勘探。 |
| [^241] | [Bipartite Edge Recovery in Formalized Mathematics](https://arxiv.org/abs/2612.02458) | 本文将自然语言数学陈述与形式语言声明之间的对应关系建模为二部知识图谱中带“形式化”标签的跨边，并将这些跨边的恢复与生成作为链接预测问题进行研究。 |
| [^242] | [Self-Evolve Safely: Quantifying and Mitigating Misevolution in Multimodal Agents with Uncertainty and Intent](https://arxiv.org/abs/2612.02376) | 该论文提出利用不确定性和意图对齐作为异常度量来检测自进化多模态智能体的“误进化”问题，并据此开发了ADAPT框架，可将误进化减少高达65个百分点。 |
| [^243] | [Geodesic Tensor Diffusion for Estimation of the Local Riemannian Metric in Machine Learning](https://arxiv.org/abs/2612.02345) | 本文提出测地张量扩散（GTD）算法，通过在 k 近邻图上沿测地最短路径模拟随机游走并结合密度归一化校正，以简单且可扩展的方式估计数据集每一点处的局部黎曼度量张量，从而在弯曲流形数据上提供更可靠的距离度量。 |
| [^244] | [GenViC: Learning to Generate, Verify, and Commit for Agentic Long Audio-Video Generation](https://arxiv.org/abs/2612.01798) | GenViC 提出在冻结的记忆-文本到音视频生成器之上，通过从需求级反馈中学习一个自适应的“生成-验证-提交”导演策略，使智能体能够自主决策记忆选择、提示重写、修复与提交，从而避免长音视频多镜头生成中错误在持久记忆中的传播。 |
| [^245] | [Sublanguage Alignment: A Linguistically-Grounded Evluation Method for Domain-Specific Text Generation](https://arxiv.org/abs/2612.01747) | 该论文提出了“子语言对齐”这一基于语言学的新评估方法，用于量化领域特定文本生成是否保留了目标领域相对于域外参考语料的语言特征差异，并在九种欧洲语言的欧洲药品管理局文档和37个大语言模型上验证了该方法。 |
| [^246] | [3AGameFactory-GameBench: A Benchmark for Evaluating LLMs' Real-World Game Development Capabilities](https://arxiv.org/abs/2612.01413) | 提出了首个覆盖游戏开发全流程的基准测试 3AGameFactory-GameBench，通过将游戏生产分解为白盒构建、独立资产生成和试玩优化三个阶段，系统评估大语言模型构建完整复杂游戏的真实能力。 |
| [^247] | [GSWAM: A Unified Gaussian World Action Model for Robotic Manipulation](https://arxiv.org/abs/2612.01342) | 提出基于3D高斯泼溅的统一世界动作模型GSWAM，通过GSVAE压缩场景表示并在共享的3D锚定空间中对齐场景与动作，从而显式建模3D场景动态与机器人动作的联合分布，克服了2D方法在空间动态捕捉和跨视角几何一致性上的局限。 |
| [^248] | [Benchmarking Small Language Models for Legal Retrieval-Augmented Generation: Structural Validity, Citation Compliance, and Inference Efficiency](https://arxiv.org/abs/2612.01130) | 本研究在基于BM25检索与llama.cpp推理的本地法律RAG流水线中，对五个小型语言模型在结构有效性、引用合规性与推理效率方面进行了基准测试。 |
| [^249] | [Learning Depression Interviewing through Virtual Patient Interaction](https://arxiv.org/abs/2612.01102) | 该论文提出了基于临床HAMD-17数据的虚拟患者环境PsyInterview-Gym，通过教师示范与强化学习训练出的抑郁症访谈模型，在问题数量比监督学习基线减少30%以上的情况下达到了接近0.92的高评分一致性，并获得盲评精神科医生对访谈信息性与自然性的认可。 |
| [^250] | [AID-CIF: An AI-Enhanced Dynamic Curriculum Integration Framework for Agent-Mediated Education](https://arxiv.org/abs/2612.00952) | 本文提出AID-CIF框架，融合活动理论、TPACK、课程连贯性与基于设计的研究，使基于大语言模型的AI智能体能够在即时生成个性化内容的同时，通过结构连贯性约束保持与协调课程的一致性。 |
| [^251] | [Weaker Press Freedom, Not AI Readiness, Is Associated With Higher Use of AI Chatbots for News](https://arxiv.org/abs/2612.00847) | 基于48个国家近20万受访者的预注册分析发现，新闻自由较弱而非AI就绪度或收入较高的国家，居民更频繁地使用AI聊天机器人获取新闻，从而支持了新闻业补偿假说而非技术扩散假说。 |
| [^252] | [Personalization of Machine Learning Fear Predictions for Exposure Therapy](https://arxiv.org/abs/2612.00115) | 该研究利用无需重新训练的表格上下文学习基础模型，仅凭少量个体校准评分即可精确预测恐惧症患者对刺激的细粒度恐惧反应，为暴露疗法实现自动化、个性化的刺激选择奠定了基础。 |
| [^253] | [LinCbO for data with grades: computing the Duquenne-Guigues basis of a fuzzy formal context](https://arxiv.org/abs/2612.00014) | 本文将快速算法LinCbO适配到基于剩余真值度格的模糊形式背景，用于计算分级数据的Duquenne-Guigues基，证明了算法的正确性，并表明该方法不要求真值尺度线性有序，线性有序性仅影响计算效率。 |
| [^254] | [Molecular Strings for LLM Reasoning: Unit-Query Alignment and Representational Locality as Design Principles](https://arxiv.org/abs/2611.40429) | 该论文提出分子字符串的两大设计原则——单元-查询对齐与表征局部性，并据此构建 LAUGHS 分子表示法，将指令引导分子编辑的精确匹配准确率从 SMILES 的 48.4% 提升至 78.6%，同时将生成 token 数量最多减少 70%。 |
| [^255] | [Pushing the Error Frontier: Recursive Self-Improvement of Long-Horizon Agents via Frontier-Aligned Self-Distillation](https://arxiv.org/abs/2611.40408) | 该论文提出“错误前沿”概念及 FRONTIERSD 方法，通过定位智能体已掌握与未掌握能力之间的边界，并利用事后认识在该边界处生成自蒸馏监督信号，使长程智能体能够随能力提升不断递归自我改进。 |
| [^256] | [Eq.Bot: Model-Agnostic Canonicalization for Equivariant Robotic Manipulation](https://arxiv.org/abs/2611.40348) | Eq.Bot提出了一种基于群等变性的模型无关规范化框架，通过将观测对齐到规范坐标系、单次策略评估以及表示特定的映射，使各类VLA模型无需修改内部架构即可获得对旋转等几何变换的等变一致性。 |
| [^257] | [Learning to Probe LLM-Generated Controllers Online with Conformally Regularized Data Sampling](https://arxiv.org/abs/2611.40112) | 该论文提出CERES方法，通过保形熵正则化的选择性评估采样与在线自适应保形校准，以样本高效的方式训练性能预测器，从而在线检测LLM生成的模型预测控制器中与控制相关的“幻觉”。 |
| [^258] | [AdaptiveDeltaXAI: Adaptive Online Explanation for Continuous Datacenter Telemetry Monitoring](https://arxiv.org/abs/2611.40027) | AdaptiveDeltaXAI 在 Delta-XAI 的全新 Full-SWING 归因外层引入自适应刷新控制器（结合 EMA 残差触发、漂移与时限保障机制），大幅减少数据中心遥测持续监控中的重复归因计算，将解释阶段延迟从约 62.59 毫秒降至 9.75 毫秒。 |
| [^259] | [Where Self-Evolving Memory Systems Lose Their Gains: Failure Modes of the Evolution Loop](https://arxiv.org/abs/2611.39847) | 该论文利用独立于智能体的问题层面证据，在多个对话记忆基准上识别出自进化记忆系统进化循环的三种失败模式——评估反馈不稳定、编辑引发非目标回归、修复难以持续——从而解释了这类系统为何在早期提升后陷入停滞。 |
| [^260] | [Self-Improving Embodied Agents: Making the Leap from Virtual to Real Worlds](https://arxiv.org/abs/2611.39809) | 本文提出了EVA（具身虚拟到真实智能体）这一概念框架，通过“逐步复杂化的环境+智能体递归自我提升”的循环机制，实现从虚拟智能体能力向真实世界物理智能的渐进过渡。 |
| [^261] | [Screenshots Are Not State: Transactional Verification and Compilation for GUI Agents](https://arxiv.org/abs/2611.39728) | 提出CommitJIT运行时包装器，将GUI代理的验证从每个视觉步骤转移到状态变更和策略边界，通过预写saga日志、分级视觉验证和重放编译解决多步骤企业任务的静默失败问题。 |
| [^262] | [Global Response Normalization in CTNet for Cross-Session Motor Imagery EEG](https://arxiv.org/abs/2611.39636) | 该研究在CTNet中检验了全局响应归一化（GRN）对跨会话运动想象脑电解码的影响，结果显示其带来的准确率变化极小且统计上不显著，表明该机制在这一任务中并未带来实质性提升。 |
| [^263] | [How Far Can a Robot Agent Recursively Improve Its Own Harness?](https://arxiv.org/abs/2611.39595) | 本文探究了机器人智能体在仅允许修改自身运行框架（即冻结语言模型读取的文本）条件下的递归自我改进极限，发现跨任务改进（L3）可以实现，但元层面的自我改进（L4）优势在多次运行中尚不明确，而经过验证且安全的递归增益（L5）尚未实现。 |
| [^264] | [PaperAnchor: Trust the Writing Agent, Recompute Its Numbers](https://arxiv.org/abs/2611.39561) | 提出PaperAnchor机制，让写作代理为论文中每个数字附带几行可从原始数据复算的Python“配方”，并通过Claude Code钩子在输入时自动重算验证；同时构建AnchorBench基准，发现LLM审稿人虽频繁引用错误数字却几乎不因此降低评分，凸显了数字自动核查的必要性。 |
| [^265] | [Scriptorium: An Agent Team That Writes the Paper, Checking Every Hand-off](https://arxiv.org/abs/2611.39546) | Scriptorium是一个由30个专业智能体组成的开源论文写作团队，通过在每次交接时用代码自动核查数字、引用、论断和图表，像实验室一样撰写出每个数字都可复现的CVPR格式论文，共拦截了85个错误。 |
| [^266] | [DOMINO: A Cause-and-Effect-Aware Graph-based Agent and Real-World Benchmark for Physically Plausible Multi-Turn Image Editing](https://arxiv.org/abs/2611.39488) | 提出了无需训练、具备因果感知的基于图的智能体DOMINO，通过“因果感知规划+物理合理编辑”两阶段机制，在多轮图像编辑中兼顾物理后果推理与先前编辑状态的保持，并提供了真实世界基准数据集。 |
| [^267] | [Multi-Agent Harness Optimization Across Node, Edge, and Graph](https://arxiv.org/abs/2611.38998) | 该论文提出了一种在节点（个体执行）、边（智能体间协作）和图（群体协调）三个层面对多智能体系统框架进行自动优化的方法，并解决了由此带来的失败诊断重复与约束候选爆炸两大挑战。 |
| [^268] | [Your Query Is My Key: Halving Attention Parameters via Cross-Head Cyclic Rings](https://arxiv.org/abs/2611.38680) | 该论文提出跨头循环环构造，让每个注意力头仅用一个自身投影并从相邻头借用另一个投影来计算得分，在保持方向性注意力表达力的同时，将查询-键参数、矩阵乘法次数和优化器状态减半。 |
| [^269] | [Can RAG-Based QA Stay Neutral? Selective Amplification of Informational Bias over Politically Framed Sources](https://arxiv.org/abs/2611.38590) | 该论文提出了事实级基准PoliFrameQA，揭示基于RAG的问答系统会从特定政治倾向的来源中选择性地继承并放大信息性偏见事实。 |
| [^270] | [WorldEdge: Persistent Task-Driven World Expansion](https://arxiv.org/abs/2611.38361) | WorldEdge提出了一个持久性任务驱动的世界扩展框架，通过耦合任务生成、世界构建和执行反馈，在扩展世界的同时保留现有的几何结构、物体身份和交互状态。 |
| [^271] | [CoT-Factory: Synthesizing the Missing Reasoning in Agent Trajectories](https://arxiv.org/abs/2611.37703) | 提出了CoT-Factory框架，通过结合Tree-SFT、结构化质量控制和动作条件引导来训练专门的思维链合成模型，从已有智能体轨迹的历史记录和目标动作中重建缺失的推理过程，无需重建交互环境即可将现有数据转化为高质量训练监督信号。 |
| [^272] | [AutoAlphaBench: Can an Agent Find Alpha that Survives the Future?](https://arxiv.org/abs/2611.37610) | 该论文提出了AutoAlphaBench——一个量化因子发现领域的自主研究基准，通过设置不同信息条件让智能体自主选择并研究假设，首次系统性地将智能体“选择研究问题的能力”与“执行研究的能力”区分开来评估。 |
| [^273] | [SpatialToM: Modeling Multi-Agent Theory of Mind for Embodied Spatial Intelligence](https://arxiv.org/abs/2611.36849) | 该论文提出了基于VirtualHome构建的具身空间心智理论基准SpatialToM，通过感知、认知、行动三个层级的14种任务类型和1,172个问题，评估视觉语言模型从他人视角、观察历史和行动中重构心理状态并实现多智能体协调的能力。 |
| [^274] | [Machine Learning-Driven RAG System Design](https://arxiv.org/abs/2611.36150) | 本文提出将RAG系统优化视为预测问题，利用代理模型来近似配置参数与性能指标之间的依赖关系，在三个化学问答领域对每领域648种配置进行大规模评估并公开数据集，训练出的代理模型在所有指标和领域上均达到很强的预测准确性（$R^2 \geq 0.84$）。 |
| [^275] | [A 360 Vision Dataset for Two-Wheeler-Centric Autonomous Driving in Mixed Traffic](https://arxiv.org/abs/2611.35802) | 该论文发布了Indi2Go数据集，这是首个以两轮车为中心的360度视觉印度混合交通自动驾驶数据集，通过电动踏板车上的六个标定摄像头采集了1,080个场景和143万张图像，并提供了自车位姿估计基准。 |
| [^276] | [Do We Really Need an LLM for Weight-Space Programming? A Deterministic Forward-Only Paradigm and Its Capability Boundaries](https://arxiv.org/abs/2611.34612) | 论文证明权重空间编程并不需要LLM优化器，提出的确定性仅前向FWSP流水线实现83.3%的盲路由成功率（远超27B LLM的33.3%），配合Protected FisherGate补丁将DeepSeek-R1-0528-8B的HumanEval pass@1提升至84.2%且节省23.4%的token。 |
| [^277] | [Noise threshold for learning with quantum memory](https://arxiv.org/abs/2611.34474) | 本文确定了量子记忆辅助学习的噪声阈值——当泡利记忆噪声本征值平方和 λ_X²+λ_Y²+λ_Z² 不超过 1 时，任何纠缠探测协议都无法获得指数级学习优势，并通过纠错编码记忆和超导处理器实验证明在该阈值附近仍可保持甚至恢复指数级优势。 |
| [^278] | [ConTra: A Training Framework for Effective Contextual Retrieval via Prefix Generation](https://arxiv.org/abs/2611.34366) | ConTra提出了一种强化学习训练框架，通过训练轻量级前缀生成器为文档分块生成上下文前缀，使上下文同时服务于向量检索与文本重排序，并显著降低索引阶段的生成成本。 |
| [^279] | [Asset4D-Bench: Benchmarking Coding Agents for Editable 3D and 4D Reconstruction](https://arxiv.org/abs/2611.33728) | Asset4D-Bench 提出一个包含114个测试条件的基准，用于评估编码智能体从视觉参考重建可编辑3D/4D Blender场景的能力，发现各模型虽能较好恢复动力学行为，但在物体间关系重建上存在显著缺陷，且该缺陷是模型间保真度差距的主要来源。 |
| [^280] | [TeamFlowRL: Online Policy Optimization of Decentralized Flow Policies for Multi-Agent Coordination](https://arxiv.org/abs/2611.32645) | TeamFlowRL提出了一种两阶段框架，通过在去中心化流策略的完整去噪轨迹上构建团队策略优化目标（避免难以计算的动作似然），实现多智能体流策略的离线预训练与在线微调，在51个配对配置中平均提升47.3%。 |
| [^281] | [How Far Apart Are Two Proofs? Measuring Proof Dissimilarity in a Proof Kernel and in Lean/Mathlib](https://arxiv.org/abs/2611.31811) | 该论文针对“同一定理的两个证明相距多远”这一源于希尔伯特第 24 问题的基础问题，定义了 6 大族共 19 种证明差异性度量和 10 个期望性质，并在 Curry-Howard 内核与 Lean/Mathlib 中加以实例化与验证。 |
| [^282] | [Conservative Overlap Fuzzy Rough Sets for Incomplete Data](https://arxiv.org/abs/2611.31329) | 该论文提出保守重叠模糊粗糙集（COFRS）模型，通过对共同存在属性进行加权重叠、全局惩罚缺失值的相似度定义及基于加权粒一致性的软依赖度，实现了不完整数据上高效且稳健的属性约减。 |
| [^283] | [Self-Upgrading Embodied Agents](https://arxiv.org/abs/2611.31117) | 提出了首个通过权重空间编程在任务间隙自我编辑权重、从自身经验中学习的具身智能体，无需训练、梯度、奖励模型或额外模型即可实现持续自我改进。 |
| [^284] | [ChiProgramBench: Can LLM Agents Rebuild Efficient Circuits from Pin-Level Experiments?](https://arxiv.org/abs/2611.31082) | 该论文提出了ChiProgramBench基准，通过18个源自真实开源硬件的任务，评估LLM智能体仅凭引脚探测实验推断隐藏电路功能并重建高效门级网表的硬件逆向工程能力。 |
| [^285] | [Grokking as a Subspace Search: Computing the Destination Before Training](https://arxiv.org/abs/2611.30116) | 该论文证明在群任务上，Grokking的最终目标——网络嵌入中一个本质唯一的低维“正确子空间”——可以在训练开始之前直接从任务本身计算出来，从而将Grokking重新解释为对该子空间的搜索，并通过提供或移除该子空间的干预实验验证了这一可证伪假设。 |
| [^286] | [Spiking World-Action Models for Robotic Manipulation](https://arxiv.org/abs/2611.30041) | 提出了首个脉冲世界-动作模型SpikingWAM，通过任务骨架状态、机体坐标系脉冲编码和网格重合注意力，在保持毫米级操作精度的同时大幅降低计算量与功耗，使世界-动作模型能够高效部署到机器人上。 |
| [^287] | [Which Failure Does an Intervention Repair? When Agent Interventions Help, and Where Self-Evolving Skills Stall](https://arxiv.org/abs/2611.29290) | 该论文通过覆盖九大基准、四个模型与近90万条轨迹的匹配因子实验，系统揭示了智能体干预（技能、框架、推理预算）之间存在交互而非简单叠加效应，并证明应根据系统遗留的失败类型（知识缺失对应更强模型、执行错误对应更丰富框架）来选择修复手段。 |
| [^288] | [Explainable AI for Solar PV Power Forecasting: From Model Selection to Trustworthy, Reproducible Deployment](https://arxiv.org/abs/2611.25894) | 本文提出了一种将自动化模型搜索与可解释人工智能相结合的可复现光伏功率预测工作流程，并在葡萄牙波尔图一个16.32 kWp电站上验证，最佳模型达到11.6%的nRMSE，误差约为智能持续性基准的一半。 |
| [^289] | [Physics of Language Models: Part 4.2, Canon Layers at Scale where Synthetic Pretraining Resonates in Reality](https://arxiv.org/abs/2611.24963) | 在1-2T词元的大规模预训练中，Canon层通过局部词元混合持续提升Transformer性能（8B下节省约30%预训练词元），且加上Canon后最简单的门控线性注意力模型即可匹敌Gated DeltaNet并超越Mamba2。 |
| [^290] | [Language Models Can Rewrite Their Own Weights](https://arxiv.org/abs/2611.21885) | 该论文提出“自我改写”方法，让27B语言模型仅凭自身推理、无需梯度或训练，诊断失败原因并直接编辑自身权重，在预先固定的490道未见题目上准确率提升6.6分，并在多次自我改写会话中持续提升表现。 |
| [^291] | [Agent-Guided Process Verification for Mathematical Self-Correction](https://arxiv.org/abs/2611.19122) | 提出智能体引导的过程验证方法 AGPV，通过将数学解答分解为有序关键断言并借助数学工具箱逐项验证、在首个错误处停止，再由总结智能体生成诊断指导纠错智能体重建解答，从而实现精确的自我纠错。 |
| [^292] | [Finite-Cadence Refresh Equilibria for Streaming Prior-Anchored Ridge: A Closed-Form Forgetting Window and Spectral Correction](https://arxiv.org/abs/2611.14586) | 该论文为流式先验锚定岭回归建立了闭式理论：证明周期性刷新锚点收敛到有限节律均衡，给出显式的遗忘窗口与谱校正，并推导出最优刷新节律 $\omega^*$ 和最优先验强度 $\rho^*$ 的闭式规律，且通过随机矩阵确定性等价推广到有限维情形。 |
| [^293] | [Blurring the Block Boundaries: Overlapping Block Denoising for Efficient Diffusion Language Models](https://arxiv.org/abs/2611.14387) | 本文提出B3方法，通过在共享前向传播中并行精炼两个块来模糊块边界，实现无需训练和超参数调整的扩散语言模型加速，同时保持生成质量。 |
| [^294] | [BiVerify: Closing the Loop Between Backward and Forward Verification for Mathematical Self-Correction](https://arxiv.org/abs/2611.11368) | 该论文提出BiVerify框架，通过动态调度反向验证（答案对约束的核验）与正向验证（沿推理链的错误定位）这两种互补机制形成闭环，从而提升大语言模型数学自我纠错的可靠性。 |
| [^295] | [s$^3$: Simple Scaling of Swarms via Cooperative Multi-agent RL](https://arxiv.org/abs/2611.08615) | s$^3$是首个通过多智能体强化学习让智能体自主决定何时独立工作、何时共享与读取队友信息，从而无需预定义组织结构即可实现群体自组织、涌现互补角色并可泛化到更大团队的方法。 |
| [^296] | [FPTR: Feasibility-Preserving Transactional Refinement for Deadline-Constrained Joint Beam and Resource Allocation](https://arxiv.org/abs/2611.06491) | 该论文提出FPTR算法，通过“候选解必须完整、在阶段截止前通过可行性验证且严格改进目标才能替换当前最优解”的事务式机制，确保无线调度器在截止期约束下始终输出有效可行的波束与资源分配方案。 |
| [^297] | [A Training-Free Socket for DNA in Frozen Language Models](https://arxiv.org/abs/2611.05401) | 该论文提出一种免训练的“套接字”方法，仅通过一次闭式岭回归将冻结的Evo 2 DNA特征接入冻结LLM的早期层表示，无需任何梯度训练即可在四个宿主模型上有效回答基因级别问题，真实DNA信号均显著优于打乱DNA对照。 |
| [^298] | [EvoMemState: Evolving Memory State for Personal Agents](https://arxiv.org/abs/2611.03743) | EvoMemState 提出一种以状态为中心的记忆框架，用关系状态跟踪事实的时效、关联与冲突，用推理状态决定事实如何服务于当前请求，从而提升个人智能体长期记忆的个性化辅助能力。 |
| [^299] | [Stop Handcrafting Your Engine! GenDB-V: Towards AI-Generated and Formally Verified Database Systems](https://arxiv.org/abs/2611.02779) | GenDB-V提出利用AI智能体自动生成针对特定硬件和工作负载优化、并经形式化验证保证正确性的数据库引擎，以解决数据库系统手工开发成本高昂和正确性难以保障的两大长期难题。 |
| [^300] | [AI-Aided and AI-Oriented Integrated Sensing, Communication, and Computation: A Survey](https://arxiv.org/abs/2611.01521) | 本综述系统阐述了6G网络中AI辅助与AI导向的感知、通信与计算一体化（ISCC）新范式，强调AI在这一统一框架中兼具使能工具与被优化目标的双重角色，用于协调感知、通信和计算三大相互依赖功能的设计。 |
| [^301] | [J-Anchor: Defending Against Prefill Attacks via J-Space Selective Refusal Restoration](https://arxiv.org/abs/2611.01342) | 本文提出无需训练的推理时防御方法J-Anchor，通过Jacobian视角揭示预填充越狱攻击中的“拒绝状态侵蚀”现象（拒绝信号衰减至基线而有害性信号仍可检测），并据此选择性恢复模型的拒绝能力以防御预填充攻击。 |
| [^302] | [Accurate and Auditable ECG Classification via Visibility Graph Neural Networks](https://arxiv.org/abs/2610.41795) | 提出LYNX-ECG，一种将心跳表示为带时间戳转折点稀疏可视图的图神经网络，在以约14%的存储成本实现超越基础模型的心电图分类精度的同时，能够通过删除或修改特定波形区域来审计模型预测的临床依据。 |
| [^303] | [Steering Vectors as a Training Signal in LLM Post-Training](https://arxiv.org/abs/2610.40998) | 本文首次将导向向量从推理时的事后控制手段拓展为后训练中的训练信号，通过隐藏状态钩子和GRPO优势修复两种干预机制引导参数更新，在监督学习与强化学习场景中均优于基线方法，蒸馏场景下最高提升12%。 |
| [^304] | [From extreme weather to agricultural consequences with agentic AI](https://arxiv.org/abs/2610.40641) | 该论文提出了首个基于物理可解释天气指数与因果分析的智能体WxCrop，通过融合天气与农业信息，实现了对过去及预报日期作物损失的可靠预测。 |
| [^305] | [Physical structure as an organizing principle for universal Hamiltonian learning](https://arxiv.org/abs/2610.36135) | UniTB是一个将密度泛函紧束缚物理先验与深度学习相结合的通用E(3)等变哈密顿量框架，通过专家混合路由、电荷平衡头和投影约束，实现跨化学体系的泛化并保证下游性质的物理合理性。 |
| [^306] | [I-HITL: Inalienable Human-in-the-Loop](https://arxiv.org/abs/2610.35835) | 该论文提出“不可剥夺的人在回路”（I-HITL）协议，确保即使智能体攻破了人类所交互的系统、甚至人类试图将批准权委托给智能体时，智能体的关键行动仍必须获得人类明确批准才能执行。 |
| [^307] | [Co-Design Bench: Multimodal Collaborative Coding Evaluation for Agentic Models](https://arxiv.org/abs/2610.35138) | Co-Design Bench是一个从真实用户编程会话中构建的无参考基准，用于评估智能体模型能否将用户的多模态请求转化为可运行的应用修订，涵盖多模态编辑与仓库编辑两大赛道及扎根理解、UI转换、功能实现三项能力维度。 |
| [^308] | [E3tereo: Improving Stereo Matching at Depth Boundaries with Learned Geometric Edges](https://arxiv.org/abs/2610.33704) | E3Stereo通过从视差监督中学习几何边缘，并将其与图像细节结合预测全分辨率视差校正，使多个立体匹配模型在深度边界处的端点误差降低9.5%-14.3%，同时整体精度也得到提升。 |
| [^309] | [Auditing Safety Preference Supervision with Recorded Derivations](https://arxiv.org/abs/2610.27266) | 该论文提出符号化偏好标注方法，通过记录属性分类、明确规则和固定判定排序，使每个安全偏好标签都能从存储的推导过程中重新计算验证，从而实现对偏好监督的可审计性。 |
| [^310] | [Deleting Code Without Losing Knowledge: Regenerative Software for Python Libraries](https://arxiv.org/abs/2610.17197) | 本文首次将Fowler的再生软件原语应用于安全关键型Python预测库，通过机器可读的“再生束”记录架构、意图与契约等知识，使代码可被删除重建而不丢失知识。 |
| [^311] | [WildTrace: Evaluating Training Data Detection in Realistic Large-Scale LLM Post-Training](https://arxiv.org/abs/2610.16152) | WildTrace是一个在涵盖SFT、DPO等多阶段的真实大规模后训练设置下评估训练数据检测方法的可靠基准，解决了现有评估中分布偏移及小规模训练设置脱离实际的问题。 |
| [^312] | [GateSight: Recurrent Memory Anticipates Attention Memory for Query-Agnostic KV Eviction in Hybrid LLMs](https://arxiv.org/abs/2610.14754) | 该论文提出GateSight，发现混合LLM中GDN层在预填充阶段输出的门控信号能够在看到任何查询之前预判KV条目的未来效用，从而实现查询无关的高效KV缓存驱逐。 |
| [^313] | [Joint Discrete and SE(3) Diffusion for Protein Interface Design](https://arxiv.org/abs/2610.14699) | 提出PIDiff多模态扩散框架，通过耦合离散序列空间扩散与连续SE(3)结构流形扩散，并采用融合几何感知不变点注意力与全局序列自注意力的PIFormer架构，联合设计靶标条件下的蛋白质序列与结构，从而在结合界面上同时实现几何与理化性质的互补性。 |
| [^314] | [Base Models Can Reason By Taking a Cue From Training Data](https://arxiv.org/abs/2610.06851) | 固定响应开头的特定词元提示即可让基础模型的推理性能媲美强化学习训练后的模型，研究还通过因果数据干预证明这种推理能力源于训练数据中形成的词元关联，并可将任意词元改造成有效的推理提示。 |
| [^315] | [AffordCraft: Scalable Construction of Task-Ready Simulation Assets from Single Images](https://arxiv.org/abs/2610.06643) | AffordCraft 以“检索替代生成”的思路，仅凭单张 RGB 图像和任务指令、无需任何物体标注，即可可扩展地构建出部件与关节完好、物理有效的任务就绪仿真资产，在 31 个类别的 2,000 张照片中成功率达 85%（1,703 张），远超生成式方法最多 45% 的通过率。 |
| [^316] | [AgentDiscover: Autonomous Discovery with Minimal Search Scaffolding](https://arxiv.org/abs/2610.05334) | 提出AgentDiscover框架，让编码智能体从“提议者”升级为“搜索规划者”，以自身上下文为工作记忆、以记录想法与候选方案的数据库为长期记忆，自主完成科学发现搜索，证明了让模型自主掌控搜索优于人工预设的搜索策略脚手架。 |
| [^317] | [RAGrasp: Geometry-Semantic Template Retrieval and Grasp Transfer](https://arxiv.org/abs/2610.04438) | RAGrasp是一个无需重新训练的检索增强抓取系统，通过本地采集的RGB-D模板库进行几何-语义检索与抓取迁移，使机器人抓取能快速适配新环境与硬件。 |
| [^318] | [From Scores to Samples: Elastic Forcing for Autoregressive Video Generation](https://arxiv.org/abs/2609.35491) | 该论文提出Elastic Forcing方法，直接在冻结的自监督表示空间中通过MMD从参考视频学习自回归视频生成模型的推理分布，完全摆脱了分数模型的依赖，不仅将1.3B模型的VBench分数从83.80提升到84.64并保持17 FPS，还首次实现了仅用8块H200 GPU对14B模型进行后训练。 |
| [^319] | [Audit the Scaffold, Not the Checkpoint: A Stationarity Dichotomy for Recursive Self-Improvement in Agentic Coding](https://arxiv.org/abs/2609.34924) | 该论文提出，评估AI编程智能体的自我改进不应只关注模型检查点，而应审计其脚手架（工具、测试和任务分解），并假设即使模型冻结，重写脚手架也能扩大可达变更集合，从而突破收益递减的瓶颈。 |
| [^320] | [Do World Models Learn Global Understanding?](https://arxiv.org/abs/2609.34058) | 该论文在幺半群世界上检验模型能否从局部转移推断并传播全局约束，发现常规的下一状态训练只拟合数据而无法传播约束，而隐藏中间状态的组合式训练能以96%的准确率传播逆、交换与组合约束，从而实现全局理解。 |
| [^321] | [Beyond the Last Truffula Tree: SustainAI - A Water-Aware, Closed-Loop Framework for Environmentally Accountable AI](https://arxiv.org/abs/2609.30747) | 该论文提出SustainAI闭环框架，通过实时水量计量、幻觉感知惩罚模型和考虑区域水资源压力的路由算法，将水资源消耗纳入AI部署的环境问责体系，并揭示不同地区数据中心每次推理的水足迹差异高达11倍。 |
| [^322] | [Werracle: Sub-Cent Intra-Block AI Reflex Oracles and Flash-Loan Circuit Breakers for EVM Smart Contracts](https://arxiv.org/abs/2609.30719) | 该论文提出Werracle，一种零存储、可装入单个32字节EVM存储槽的链上AI决策预言机，以亚美分的成本实现区块内即时响应的AI反射预言机与闪电贷熔断器，从而克服ZK-ML证明延迟过高、无法应对单区块内原子性DeFi攻击的瓶颈。 |
| [^323] | [From Interests to Semantic IDs: Retrieval-Grounded Credit Assignment for Generative Recommendation](https://arxiv.org/abs/2609.29983) | 提出基于检索的查询归因方法，为每条推理轨迹分配可追溯的兴趣级信用，从而解决生成式推荐训练中稀疏精确匹配SID奖励导致的信用分配缺口问题。 |
| [^324] | [Learning Better Reasoning for Generative Recommendation with Semantic IDs](https://arxiv.org/abs/2609.29973) | 提出Evo-Rec三阶段框架，使生成式推荐系统能够筛选有效的推理轨迹并从自身生成中逐步学习更优的推理，从而避免低质量推理误导物品生成并提升推荐性能。 |
| [^325] | [Enabling Creative Exploration for Vibe Design Agents](https://arxiv.org/abs/2609.15078) | 该论文提出一种将探索与实现分离的推理架构——先由前置步骤生成带典型性得分的结构化设计规格，再由外部选择器采样、下游生成器在固定设置下实现——从而使Vibe设计智能体能够在不破坏代码正确性的前提下探索多样化的设计方向。 |
| [^326] | [Safety Signals to Verify NetOps Agents with Action-Level Granularity](https://arxiv.org/abs/2609.14422) | 该论文通过对模拟网络进行符号化重放，为NetArena网络修复任务构建了动作级基准真值，并据此推导出安全信号，使NetOps智能体能够在执行前识别并避免高风险动作。 |
| [^327] | [K-Bench: A Benchmark for LLM Unlearning in Agentic Deployments](https://arxiv.org/abs/2609.12808) | 现有遗忘基准仅凭模型最终答案来判定遗忘是否成功，而K-Bench揭示了在智能体部署场景下秘密信息仍可通过思维链、工具调用与观测等六个通道泄露，并提出了一个针对权重、提示词、检索库三种信息来源、且要求智能体在遗忘后保持可用性的新评估基准。 |
| [^328] | [Tapes Together Strong: The Co-evolution of Computation and Cooperation](https://arxiv.org/abs/2609.10817) | 该论文提出“自创生博弈论”这一新计算模型，将社会互动、复制机制及其计算成本内生化并协同演化，并通过Z80机器码程序的实验证明，把社会困境直接嵌入计算的物理机制中能够促进自复制合作策略的涌现。 |
| [^329] | [AV-SafetyBench: A Safety Benchmark for Text-to-Audio-Video Generation](https://arxiv.org/abs/2609.06991) | 该论文提出了首个专门针对文本到音视频（T2AV）生成的安全基准 AV-SafetyBench，通过四轴13类分类体系和5200条人工审核提示词，并以完整音视频、仅视频、仅音频三种视角评估，从而捕捉仅靠单模态无法发现的跨模态安全风险。 |
| [^330] | [Bigger Text Encoders Can Hurt CLIP Zero-Shot Performance](https://arxiv.org/abs/2609.05730) | 研究发现CLIP中过大的文本编码器会因过拟合而损害零样本性能，存在最优的文本编码器大小，利用这一发现可以用最多减少55%的参数达到与标准ViT-B/16架构相当的零样本性能，并且使用模态特定的权重衰减系数能进一步提升性能。 |
| [^331] | [GPS-Bench: A Governance Policy Benchmark for Automating Policy Analysis](https://arxiv.org/abs/2609.03553) | GPS-Bench是一个基于公开证据构建的治理政策模拟评估基准，它将政策与真实行为者、行动及下游影响相联系，通过人工标注的Gold评估集来检验大语言模型政策模拟的有效性。 |
| [^332] | [KReF: Retrieval-Based Probabilistic Forecasting and Calibration](https://arxiv.org/abs/2608.06748) | KReF是一种无梯度的基于检索的概率预测与校准系统，通过检索历史轨迹并利用成熟边界残差校正分位数，克服延迟反馈问题，在七个数据集上实现了2.47%–13.65%的区间分数降低。 |
| [^333] | [COMPAS: Difficulty-Aware Joint Search for Optimizing Code Generation](https://arxiv.org/abs/2608.04336) | 提出了COMPAS，一种难度感知的代码生成优化方法，通过低成本模型选择与提示词-解码设置联合搜索学习分组特定的质量-成本前沿，并在线地将每个任务路由到与其难度相匹配的最优配置。 |
| [^334] | [The Transformer Revolution, Part 1: Dynamic Processing through Output-Weight Interconnections](https://arxiv.org/abs/2608.03921) | 该论文以机械结构视角重新解读Transformer架构，揭示推理时部分网络的输出会动态决定其他网络的权重，由此产生随提示长度线性增长、甚至可超过静态参数数量的动态参数，以及序列级交互式动态并行处理（SIDPP）机制。 |
| [^335] | [CoEvo-Mem: Co-Evolving Retrieval Policy and Memory Bank for LLM Agents](https://arxiv.org/abs/2608.01739) | 提出CoEvo-Mem闭环框架，使LLM智能体的检索策略与记忆库通过任务结果反馈和轨迹条件反馈相互耦合、协同演化，突破了以往只单独优化检索或记忆更新的局限。 |
| [^336] | [Same violence, different answer: how AI responds to coercive control against women across languages](https://arxiv.org/abs/2608.01436) | 该研究测试了七个主流AI语言模型在九种语言中对女性遭受强制控制的真诚求助的回应，发现仅两个模型在所有语言中都保持保护性回应，其余五个模型的拒绝率在英语中是中文的三倍以上，揭示了AI安全保护的显著跨语言不平等。 |
| [^337] | [Pruning as a Lens: Understanding the Functional Roles of Attention Heads in Vision Transformers](https://arxiv.org/abs/2608.00264) | 该论文提出基于拉普拉斯特征向量的拉普拉斯图分析技术，揭示视觉Transformer中注意力头的功能专化（局部卷积处理、拓扑路由、语义解析）及功能冗余，并据此构建了端到端可微的剪枝框架SAPER，实现可解释性引导的高效模型压缩。 |
| [^338] | [AMTFV: Agentic Mathematical Tool-Flow Verification for LLM Self-Correction](https://arxiv.org/abs/2607.29549) | 提出 AMTFV 框架，通过数学工具流（MTF）“中断—执行—恢复”接口将验证建模与具体执行解耦，使大语言模型能够借助数学工具箱进行精确计算，从而实现可靠的答案自我纠错。 |
| [^339] | [Beyond Independent Optimization: Compression, MoE Routing, and Quantization Interactions in Multimodal Edge Intelligence](https://arxiv.org/abs/2607.20981) | 本文系统综述了多模态边缘智能中视觉token压缩、KV缓存优化、MoE路由与量化等五大效率优化主题，并首次通过跨阶段框架和实证研究揭示了这些看似独立的优化技术之间的交互关系，发现基于L2的视觉token选择比随机选择引起的专家路由变化更小。 |
| [^340] | [From Dependency to Compositionality: A Neurosymbolic Lifting of LLM Outputs via Combinatory Categorial Grammar](https://arxiv.org/abs/2607.18961) | 该论文提出一个神经符号框架，将大语言模型的输出提升为基于组合范畴语法的带类型组合推导，使LLM输出可被有原则、增量且可审计地重构，并通过Curry-Howard对应扩展至形式语言。 |
| [^341] | [Subjective Risk Decomposition: A New View for Uncertainty Quantification](https://arxiv.org/abs/2607.15196) | 该论文提出将不确定性度量视为主观风险分解的产物而非基本原语，证明了基于严格恰当损失对主观风险进行分解即可推导出认知不确定性与偶然不确定性，从而为不确定性量化提供了统一的理论框架和新范式。 |
| [^342] | [SeeSE3: Emergence of 3D Space in Vision Features](https://arxiv.org/abs/2607.14228) | 本文提出从拓扑与几何两个角度评估视觉特征与三维空间关系的探针方法（互邻居度量与庞加莱适配器），发现未经任何三维监督的自监督视觉基础模型在特征空间中自发涌现出与三维刚体运动结构 SE(3) 对齐的潜在表征。 |
| [^343] | [LightMem-Ego: Your AI Memory for Everyday Life](https://arxiv.org/abs/2607.11487) | 提出了 LightMem-Ego，一个可部署在智能手机和 AI 眼镜上的轻量级流式多模态记忆系统，通过将第一人称视觉与音频流组织为分层记忆并动态路由检索，实现对日常生活的持续累积、组织与查询。 |
| [^344] | [GRAPHEVAL: Quantifying Reasoning Uncertainty to Assess Trustworthiness in LLMs](https://arxiv.org/abs/2607.08017) | 提出GRAPHEVAL框架，基于图推理一致性得分量化推理不确定性，将大语言模型评估从最终答案共识转向对推理过程语义与因果一致性的考察，以评估模型可信度并筛选更忠实的答案。 |
| [^345] | [Jet-Long: Efficient Long-Context Extension with Dynamic Bifocal RoPE](https://arxiv.org/abs/2607.07740) | 提出Jet-Long，一种无需调优的零样本长上下文扩展方法，通过动态双焦RoPE设计让长程重缩放因子根据当前序列长度进行无参数解析自适应，同时兼顾短上下文保真度与长上下文扩展能力。 |
| [^346] | [RustMizan: A Compilable, Contamination-Aware Benchmarking Framework for Rust Vulnerabilities](https://arxiv.org/abs/2607.04729) | RustMizan是一个针对Rust漏洞分析的可编译、具备污染感知能力的基准测试框架，通过多层级可编译代码变体与配对变异机制，揭示出前沿LLM智能体在二元漏洞分类上仅达到56-65%准确率、行级定位F1接近20%的局限性。 |
| [^347] | [AnchorVLA: Bridging Discrete Decisions and Continuous Trajectories for Vision-Language-Action Planning](https://arxiv.org/abs/2607.03182) | AnchorVLA提出了一种分层决策锚定的VLA驾驶规划框架，通过轨迹模式锚点作为显式接口，将离散的行为级决策与连续轨迹执行相连接，解决了现有VLA规划器推理约束弱或坐标词元序列过长导致效率低下的问题。 |
| [^348] | [Diverse Evidence, Better Forecasts: Multi-Agent Deliberation Under Information Asymmetry](https://arxiv.org/abs/2607.01661) | 该论文提出“设计性信息不对称”方法，将证据划分为共享公共池和各智能体独占的私有子集以降低智能体间的误差相关性，并据此构建 InfoDelphi 框架，使多智能体协商从从众行为转变为真正的信念修正，从而提升预测质量。 |
| [^349] | [OPINE-World: Programmatic World Modeling with Ontology-error-Prioritized Interactive Exploration for ARC-AGI-3](https://arxiv.org/abs/2607.01531) | 提出OPINE-World方法，通过在贝叶斯探索导向的假设空间中维护包含临时对象与不完整因果解释的抽象表示，扩展了程序化世界建模，从而在符号表示与目标未知且不断变化的情况下，从最小交互中学习动态演变的状态、转移和目标。 |
| [^350] | [ReviewGuard: Aligning LLM-Assisted Peer Review with Long-Term Scientific Impact](https://arxiv.org/abs/2606.24892) | 提出了两阶段框架ReviewGuard，将大语言模型辅助的同行评审与基于引用量的长期科学影响力（而非同期人类评审判断）对齐，在识别“被拒后获得高引用”的论文方面显著超越人类评审（Spearman rho 0.776 对 0.492）。 |
| [^351] | [Comparing Transformers and Hybrid Models at the Token Level](https://arxiv.org/abs/2606.20936) | 本研究在相同目标词元与前缀条件下逐词元比较Transformer与混合模型，发现混合模型的损失优势并非均匀分布，而是集中于开放类实词以及开头类结构（如起始分隔符）等特定语言内容上。 |
| [^352] | [Efficiently Representing Algorithms With Chain-of-Thought Transformers](https://arxiv.org/abs/2606.19697) | 该论文提出并研究了一个核心问题：思维链Transformer能否高效模拟Word RAM算法（而非仅图灵机），从而使推理模型能以接近经典算法的效率执行排序、Dijkstra等计算任务。 |
| [^353] | [PhantomBench: Benchmarking the Non-existential Threat of Language Models](https://arxiv.org/abs/2606.11105) | 提出了首个包含6万多个不存在术语与实体的大规模基准PhantomBench，评估23个模型后发现语言模型幻觉率普遍惊人（某些情况下平均高达86.7%），即便前沿模型也无法在输入预设不存在概念存在时拒绝作答。 |
| [^354] | [A Theory on Flow Matching with Neural Networks](https://arxiv.org/abs/2606.10089) | 该论文为神经网络参数化的流匹配建立了首个理论基础，证明了过参数化两层ReLU网络梯度下降的收敛性、速度场匹配的泛化界以及生成样本的Wasserstein距离保证。 |
| [^355] | [Thousands of scientists find AI rarely says no in science](https://arxiv.org/abs/2606.08251) | 一项让6,749名科学家评估LLM生成假设的大规模研究发现，AI极少提出否定预期效应的零假设，且ChatGPT发布后3,900万篇论文中零假设比例上升、研究分布收缩，提示AI可能削弱科学探索中的怀疑精神与多样性。 |
| [^356] | [SLMJury: Can Small Language Models Judge as Well as Large Ones?](https://arxiv.org/abs/2606.07810) | 小型语言模型（如14B的Phi-4）可以作为大模型评审的低成本替代者，在参考引导验证上与最强的大型评审相当（±0.5分以内）且成本降低9至32倍，但过度思考受领域和提示词调节，数学与通用能力之间的差距依然存在。 |
| [^357] | [Why Tell an Audio Language Model What It Can Already Hear?](https://arxiv.org/abs/2606.07309) | 该论文提出将从eGeMAPS无标注提取的六个可解释声学概念标记作为中间证据加入提示，以提升音频语言模型在语音情感识别上的性能，并借此探究文本与声学两种输入通道的整合机制。 |
| [^358] | [Hand Trajectory Fusion for Egocentric Natural Language Query Grounding](https://arxiv.org/abs/2606.02962) | 该论文提出手部轨迹编码器与自适应门控交叉注意力融合策略，将手部运动学特征融入视频-文本特征以改进自我中心自然语言查询定位，在手-物体交互类查询上取得显著性能提升。 |
| [^359] | [LLM Benchmark Compression via Maximum Independent Set Prompt Selection on Proximity Graphs](https://arxiv.org/abs/2606.01400) | 本文提出将基准测试表示为提示邻近图并用最大独立集求解器选择互不相似的提示子集，在移除64–82%提示的同时保持大语言模型排名（Spearman's ρ = 0.97–0.98），大幅降低评估成本。 |
| [^360] | [Implicit Drifting Policy: One-Step Action Generation via Conditional Expert Geometry](https://arxiv.org/abs/2606.01098) | IDP提出了一种单步模仿学习框架，通过从观测相似专家动作的局部变化中提取条件专家几何并与全局参考几何对比，在无需显式估计向量场的情况下将训练时的漂移修正隐式地引入策略学习，从而实现适用于高频机器人控制的快速单步动作生成。 |
| [^361] | [Used Car Salesbots? Honesty and Credulity of LLMs as Bargaining Agents under Partial Information](https://arxiv.org/abs/2605.31445) | 本研究在模拟议价场景中评估LLM智能体在不同信息条件下的博弈表现、诚实性与轻信性，发现现成LLM显著偏离博弈论均衡，而以利润最大化为目标的优化会提升谈判能力但降低诚实度与信任度。 |
| [^362] | [The Curse of Helpfulness: Inverse Scaling Law in Robustness to Distractor Instructions via DistractionIF](https://arxiv.org/abs/2605.29491) | 该论文提出DistractionIF基准，发现大语言模型对参考文本中干扰指令的鲁棒性存在逆缩放定律——模型越大越容易被噪声干扰，性能下降高达30分。 |
| [^363] | [VCR: Learning Valid Contextual Representation for Incomplete Wearable Signals](https://arxiv.org/abs/2605.18837) | VCR提出了一种自监督框架，利用正交分词器将多模态可穿戴信号严格解耦为共享语义与模态特定残差，从而学习到对模态缺失鲁棒的有效表示，避免了重建缺失信号时产生的幻觉问题。 |
| [^364] | [How Many Visual Tokens Do Multimodal Language Models Need? Scaling Visual Token Pruning with F^3A](https://arxiv.org/abs/2605.16359) | 该论文提出免训练的视觉token剪枝路由器F³A，将剪枝重新定义为任务条件下的证据搜索，通过构建问题条件线索并利用冻结的稀疏感知头匹配视觉网格token，从而在固定视觉token预算下实现跨模型规模的高效token分配。 |
| [^365] | [MeditronFO: An Auditable Pipeline for Clinical LLMs](https://arxiv.org/abs/2605.16215) | 提出了首个完全开放、可审计的临床大语言模型微调流水线 MeditronFO，利用临床医生共同构建的34万问答对合成数据微调完全开放的基础模型，显著缩小了与开放权重临床专用模型之间的差距。 |
| [^366] | [Beyond Binary: Reframing GUI Critique as Continuous Semantic Alignment](https://arxiv.org/abs/2605.14311) | 针对现有GUI批评模型因二元分类导致有效动作与干扰项分数无法区分的问题，本文提出基于功能等价假设的BBCritic，通过两阶段对比学习在共享可供性空间中实现指令与动作的连续语义对齐。 |
| [^367] | [Self-organized MT Direction Maps Emerge from Spatiotemporal Contrastive Optimization](https://arxiv.org/abs/2605.11718) | 通过在自然视频上进行时空对比自监督学习并结合生物学启发的空间约束，模型自发涌现出类脑的MT区方向选择图和拓扑风车结构，表明背侧视觉流的拓扑组织遵循与腹侧流相同的普适计算原则。 |
| [^368] | [When Does Non-Uniform Replay Matter in Reinforcement Learning?](https://arxiv.org/abs/2605.10236) | 本文揭示了决定非均匀经验回放有效性的三个关键因素——回放容量、预期新近度和采样分布熵，发现非均匀回放在回放容量较低时收益最大且高熵采样至关重要，并据此提出了一种兼具近期经验偏向性与高熵特性的简单截断几何回放方法。 |
| [^369] | [Memorize Theorems, Not Instances: Probing SFT Generalization through Mathematical Reasoning](https://arxiv.org/abs/2605.09270) | Theorem-SFT通过让模型学习如何调用定理规则而非记忆问题-解答对中的表面相关性，显著提升了监督微调后模型的数学推理泛化能力，并发现仅微调MLP前馈层即可达到全层微调的效果。 |
| [^370] | [MDGYM: Benchmarking AI Agents on Molecular Simulations](https://arxiv.org/abs/2605.08941) | 本文提出MDGYM基准，通过169个专家设计的分子动力学模拟任务系统评估AI智能体，发现即使最强的智能体在简单任务上也仅能解决21%，揭示了当前AI自主执行科学计算工作流能力的严重不足。 |
| [^371] | [Practical Wi-Fi-based Motion Recognition Under Variable Traffic Patterns](https://arxiv.org/abs/2605.08308) | 本文提出了一种基于Transformer的采样率通用神经网络（SRV-NN）并结合动态采样率增强技术，实现了可变流量模式下的实用Wi-Fi运动识别，解决了现有系统采样率泛化能力差的问题。 |
| [^372] | [Tool Calling is Linearly Readable and Steerable in Language Models](https://arxiv.org/abs/2605.07990) | 该论文发现语言模型的工具调用选择可以线性地从其内部隐藏状态中读取——通过平均隐藏状态得到工具向量并比较即可预测工具选择，且利用两个工具向量之差作为引导方向，无需重新训练即可将模型调用引导至指定工具，在8个4B-27B指令微调模型上成功率达56-78%。 |
| [^373] | [Drifting Field Policy: A One-Step Generative Policy via Wasserstein Gradient Flow](https://arxiv.org/abs/2605.07727) | 提出了一种基于Wasserstein梯度流的非ODE单步生成式策略DFP，将策略更新分解为动作价值上升与信任域得分匹配，在多个操作任务上达到最先进性能并超越基于ODE的策略。 |
| [^374] | [Beyond LoRA vs. Full Fine-Tuning: Gradient-Guided Optimizer Routing for LLM Adaptation](https://arxiv.org/abs/2605.07111) | 针对LoRA与全量微调谁更优取决于任务和模型这一难题，本文提出MoLF统一框架，利用梯度引导的优化器路由在两种微调方式间动态选择。 |
| [^375] | [A Regulatory Governance Framework for AI-Driven Financial Fraud Detection in U.S. Banking: Integrating OCC, SR 11-7, CFPB, and FinCEN Compliance Requirements for Model Development, Validation, and Monitoring Lifecycles](https://arxiv.org/abs/2605.04076) | 本文提出三层监管治理框架RGF-AFFD，首次将OCC、SR 11-7、CFPB和FinCEN四项合规要求整合为AI欺诈检测模型开发、验证与监控的全生命周期治理架构，并通过大规模交易数据上的实证基准测试验证了其有效性。 |
| [^376] | [What Single-Prompt Accuracy Misses: A Multi-Variant Reliability Audit of Language Models](https://arxiv.org/abs/2605.02038) | 该论文对15个开放权重语言模型在多个基准和五种提示变体下进行了系统性可靠性审计，揭示单提示准确率会掩盖由评估设计选择（如校准误差定义、提示与评估器的配对方式）所导致的重大可靠性与校准差异。 |
| [^377] | [Does It Appear Less AI-Generated? Using Flow Matching to Test Detectors Across a Continuum of Rewrite Strengths](https://arxiv.org/abs/2605.00924) | 本文提出基于流匹配的重写模型DIAL，通过单一参数γ连续调节重写强度，实验显示强重写可使AI检测器规避率达94.6%，对未见过的检测器规避率超过99%，揭示了AI文本检测器在重写攻击下的脆弱性。 |
| [^378] | [Towards Accelerated SCF Workflows with Equivariant Density-Matrix Learning and Analytic Refinement](https://arxiv.org/abs/2604.27256) | dm-PhiSNet是一个物理约束的等变神经网络模型，可直接从分子几何结构预测单电子约化密度矩阵并结合轻量级解析精炼模块（保证电子数守恒、广义幂等性和占据谱正则化）生成高质量SCF初始猜测，将自洽场迭代步数减少49-81%。 |
| [^379] | [spectroxide: A code package for computing cosmic microwave background spectral distortions](https://arxiv.org/abs/2604.24838) | 本文开发了首个完全开源的宇宙微波背景光谱畸变计算代码包spectroxide，其全部约12,000行代码由AI在物理学家监督下编写，展示了AI辅助科学计算的潜力与领域专家监督的必要性。 |
| [^380] | [When Prompts Override Vision: Prompt-Induced Hallucinations in LVLMs](https://arxiv.org/abs/2604.21911) | 该研究提出HalluScope基准，揭示LVLMs的幻觉主要源于对文本指令先验的过度依赖而非视觉能力不足，并据此提出HalluVL-DPO微调框架，使模型生成更贴合视觉输入的回答。 |
| [^381] | [Large language models for post-publication peer review: Evidence from expert recommendations and citation indicators](https://arxiv.org/abs/2604.16387) | 本研究以H1 Connect平台的专家推荐和引用指标为基准，构建粗粒度文章推荐与细粒度评分、分类及专家风格评论两类任务，系统评测了多种BERT变体、通用及推理型大语言模型在发表后同行评审中的表现，证明大语言模型有望支持发表后同行评审。 |
| [^382] | [Explainable Graph Neural Networks for Interbank Contagion Surveillance: A Regulatory-Aligned Framework for the U.S. Banking Sector](https://arxiv.org/abs/2604.14232) | 该论文提出了一个与美国监管框架对齐的可解释时空图注意力网络（ST-GAT），通过从公开FDIC数据中重建银行间双边风险敞口的动态网络，实现了对美国8,103家投保机构银行困境的早期预警与宏观审慎传染监控，并在所有GNN架构中取得最高的AUPRC（0.939）。 |
| [^383] | [Context Kubernetes: Declarative Orchestration of Enterprise Knowledge for Agentic AI Systems](https://arxiv.org/abs/2604.11623) | 该论文提出 Context Kubernetes 架构，将容器编排的声明式清单与调谐循环思想引入企业知识治理，确保 AI 智能体的知识访问权限严格受限于其用户权限并通过不可读写信道审批高风险操作，同时实验揭示了连接器角色标签错误可能导致权限检查全部通过却泄露越权内容的问题。 |
| [^384] | [Strategic Algorithmic Monoculture: Experimental Evidence from Coordination Games](https://arxiv.org/abs/2604.09502) | 该论文首次区分了初级算法单一化与战略性算法单一化，并通过协调博弈实验发现LLM与人类一样会根据激励调节行为相似性，但LLM在需要维持差异性的情形下表现不如人类。 |
| [^385] | [Congestion or Temperature? Expert Routing as a Mean-Field Game, Tested Across Mixture-of-Experts Training](https://arxiv.org/abs/2604.04230) | 该论文通过对 OLMoE 训练检查点拟合平均场拥塞博弈，证明混合专家路由中的拥塞与温度不可区分——一旦拟合温度，拥塞系数几乎处处为零，训练实际改变的只是有效温度，因此专家路由可完全由带温度的 softmax 来刻画。 |
| [^386] | [SleepVLM: A Rule-Grounded Vision-Language Model for Auditable Sleep Staging](https://arxiv.org/abs/2603.26738) | 该论文提出SleepVLM，将睡眠分期建模为对多导睡眠图波形图像的视觉推理任务，通过“波形感知预训练+基于AASM规则的监督微调”两阶段框架，使模型在给出分期结果的同时输出可审计的规则依据，解决了自动睡眠分期系统黑箱预测难以获得临床信任的问题。 |
| [^387] | [Agentic Framework for Political Biography Extraction](https://arxiv.org/abs/2603.18010) | 该论文提出两阶段“综合-编码”智能体框架，利用递归智能体大语言模型自动从异构网络资源中搜索整理精英传记并编码为结构化数据，使LLM编码器在政治传记提取任务上达到甚至超越人类专家水平，突破了政治学大规模数据构建的瓶颈。 |
| [^388] | [Improve Multi-Instruction Image Editing with Multimodal Structured Reasoning Runtime Control (MSRAMIE: Multimodal Structured Reasoning Agent for Multi-instruction Image Editing)](https://arxiv.org/abs/2603.16967) | 该论文提出MSRAMIE智能体框架，通过基于MLLM的结构化推理、中间评估、历史检索和状态管理等运行时控制手段，在不重新训练冻结的现有图像编辑器的前提下提升其多指令编辑性能并增强可解释性。 |
| [^389] | [Semantic Invariance in Agentic AI](https://arxiv.org/abs/2603.13173) | 本文提出一种基于八种语义保持变换的蜕变测试框架，用于系统评估LLM推理智能体在语义等价输入变化下的推理稳定性，即语义不变性。 |
| [^390] | [Explainable Innovation Engine: Dual-Tree Agent-RAG with Methods-as-Nodes and Verifiable Write-Back](https://arxiv.org/abs/2603.09192) | 该论文提出可解释创新引擎，将RAG的知识单元升级为“方法即节点”，通过方法溯源树与层次聚类抽象树的双树结构、策略智能体显式选择综合算子生成新方法节点，并由验证-评分层实现可审计的候选剪枝与可验证写回，从而支持可追溯、持续增长的知识创新生成。 |
| [^391] | [When AI Fails, What Works? A Data-Driven Taxonomy of Real-World AI Risk Mitigation Strategies](https://arxiv.org/abs/2603.04259) | 该论文基于9,705篇媒体报道的AI事件文章，通过数据驱动方法构建了一个将AI失败动态与可操作干预措施相联系的实证分类体系，并新增四个缓解类别扩展了MIT的AI风险缓解分类框架。 |
| [^392] | [Stepwise Penalization for Length-Efficient Chain-of-Thought Reasoning](https://arxiv.org/abs/2603.00296) | 提出SWAP方法，通过估计每个推理步骤对得出正确答案的内在贡献，在强化学习中实现步骤级别的自适应长度惩罚，从而生成更精简、成本更低的思维链推理。 |
| [^393] | [Value Entanglement: Conflation Between Different Kinds of Good In (Some) Large Language Models](https://arxiv.org/abs/2602.19101) | 该研究通过探测模型行为和内部激活，发现某些大型语言模型存在“价值纠缠”现象——道德价值会过度影响其语法判断和经济估值（如描述道德恶行的合语法句子被判为不合语法），而定向消融道德属性向量可以缓解这一问题。 |
| [^394] | [Life-Bench: A Benchmark and Knowledge Graph Framework for Multimodal Personalization Beyond Concept Recognition](https://arxiv.org/abs/2602.19001) | 本文提出了Life-Bench——一个包含11,800多个问答对、按概念识别、事件理解和聚合推理三个层次组织的合成多模态个性化基准测试，并配套提出个人知识图谱框架LifeGraph，通过结构化检索与按需访问源视觉证据，在事件理解和聚合推理任务上表现出显著优势。 |
| [^395] | [Human Values in a Single Sentence: Moral Presence, Hierarchies, and Transformer Ensembles on the Schwartz Continuum](https://arxiv.org/abs/2601.14172) | 该研究在ValueEval'24语料上对19个Schwartz人类价值观进行句子级多标签分类，发现道德存在性可从单句有效学习、存在性门控的层级结构并不优于直接预测，而决策阈值校准是一个决定性却常被忽视的关键因素。 |
| [^396] | [Where Knowledge Collides: A Mechanistic Study of Intra-Memory Knowledge Conflict in Language Models](https://arxiv.org/abs/2601.09445) | 该论文提出了一个识别语言模型内部冲突知识编码位置的机制分析框架，发现内部记忆知识冲突通常在模型的最后几层产生并得到解决，且针对性的注意力头干预比逐层干预更为有效。 |
| [^397] | [MambaEye: A Size-Agnostic Visual Encoder with Causal Sequential Processing](https://arxiv.org/abs/2511.19963) | 提出MambaEye，一种基于纯Mamba2骨干的严格单向因果视觉编码器，通过相对移动嵌入编码图像块间的空间偏移来实现平移不变性，使其天生适应任意图像分辨率和扫描模式。 |
| [^398] | [Eq.Bot: Model-Agnostic Canonicalization for Equivariant Robotic Manipulation](https://arxiv.org/abs/2511.15194) | 提出EqBot，一个基于群等变性的模型无关规范化框架，通过将观测对齐到学习得到的规范坐标系、仅需评估一次基础策略并借助表示特定的映射恢复动作，使现有VLA模型无需修改网络架构即可获得对旋转等几何变换的等变性和几何一致性。 |
| [^399] | [Cross-Platform Evaluation of Reasoning Capabilities in Foundation Models](https://arxiv.org/abs/2510.26732) | 该论文建立了一个与基础设施无关的跨平台基准测试，在超级计算机、云平台和大学集群三种计算范式上，全面评估了15个基础模型在八个学术领域79个问题上的推理能力。 |
| [^400] | [Test-Time Calibration for Parallel Sampling in LLM Reasoning](https://arxiv.org/abs/2510.15674) | 该论文提出了一种测试时校准框架TTC及其实现CarBoN，通过利用带评分的探索性样本拟合特定输入的logit温度与偏移变换，在LLM权重冻结和相同推理预算下显著提升并行采样的推理效率与准确性。 |
| [^401] | [Adaptive Generation of Bias-Eliciting Questions for LLMs](https://arxiv.org/abs/2510.12857) | 该论文提出了一种反事实框架，通过迭代式问题变异自动生成真实的开放式问题，以系统地诱发和评估大语言模型中的偏见行为，克服了传统模板化提示和多项选择题评测方法的局限性。 |
| [^402] | [A Unified Deep Reinforcement Learning Approach for Close Enough Traveling Salesman Problem](https://arxiv.org/abs/2510.03065) | 该论文提出了一种统一的双解码器深度强化学习框架（UD3RL），将“足够接近”旅行商问题的决策过程分解为节点选择与路径点确定两个子任务，并借助k近邻子图交互策略增强空间推理能力，从而有效求解这一NP难问题。 |
| [^403] | [Liaohe-CobotMagic-PnP: an Imitation Learning Dataset of Intelligent Robot for Industrial Applications](https://arxiv.org/abs/2509.23111) | 该论文提出了一个面向工业应用的智能机器人模仿学习数据集，通过集成多维干扰特征、高精度多模态同步采集以及高几何相似度的真实场景设计，解决了复杂动态环境下机器人感知与控制的数据表征难题。 |
| [^404] | [SGNNBench: A Holistic Evaluation of Spiking Graph Neural Network on Large-scale Graphs](https://arxiv.org/abs/2509.21342) | 本文提出SGNNBench——首个针对脉冲图神经网络（SGNN）在大规模图上性能的系统性基准，旨在全面评估这类节能类脑图网络并确立其基本设计原则。 |
| [^405] | [Uncertainty-Aware Semantic Decoding for LLM-Based Sequential Recommendation](https://arxiv.org/abs/2508.07210) | 本文提出不确定性感知语义解码（USD）框架，通过基于logit的物品聚类与基于熵的自适应评分机制，弥合了大语言模型文本生成解码策略与序列推荐中下一物品选择目标之间的错配，在六个亚马逊数据集上取得了显著的性能提升。 |
| [^406] | [Fast and Distributed Equivariant Graph Neural Networks by Virtual Node Learning](https://arxiv.org/abs/2506.19482) | 该论文提出FastEGNN和DistEGNN两种方法，通过引入一小组具有区分性消息传递机制的有序虚拟节点并最小化与真实节点坐标的MMD来近似大规模无序图，从而解决了等变图神经网络在大规模几何图上的效率与稀疏化精度下降问题。 |
| [^407] | [COBRA: Contextual Bandit Algorithm for Ensuring Truthful Strategic Agents](https://arxiv.org/abs/2505.23720) | 该论文提出了无需金钱激励即可抑制策略性智能体虚假上报行为的上下文老虎机算法 COBRA，其在真实上报情形下具有次线性遗憾且不会淘汰真实智能体。 |
| [^408] | [Settling the Reward Hypothesis.](http://arxiv.org/abs/2212.10420) | 解决奖励假设，明确指明假设成立的目标和目的的隐含要求。 |

# 详细

[^1]: 面向计算机使用代理的接地策略学习

    Grounded Policy Learning for Computer Use Agents

    [https://arxiv.org/abs/2612.04357](https://arxiv.org/abs/2612.04357)

    该论文提出接地策略学习（GPL）强化学习框架，通过构建反事实状态对并奖励与当前屏幕实际匹配的动作，解决了计算机使用代理仅凭指令和先前动作“盲猜”而不真正读取屏幕的问题。

    

    多模态大语言模型催生了计算机使用代理（CUA），这类代理能够感知屏幕截图，并在长时程中操作真实的桌面应用程序。然而，这些代理经常采取对当前任务而言看似合理、却并未立足于当前屏幕的动作。我们将这一行为归因于在人类演示数据上的模仿学习——在这类数据中，几乎每个动作都达成了预期效果。因此，代理可以仅凭指令及其先前动作来预测下一步，而无需真正读取当前屏幕。为解决这一问题，我们提出了接地策略学习，这是一个简单而有效的强化学习框架，它奖励的是与当前屏幕相匹配的动作，而非仅仅对给定任务看似合理的动作。具体而言，为防止代理在不读取屏幕的情况下获得奖励，GPL 首先构建反事实状态对，然后训练……（摘要在此处截断）

    arXiv:2612.04357v1 Announce Type: new  Abstract: Multi-modal large language models have given rise to computer use agents (CUAs) that perceive screenshots and operate real desktop applications over long horizons. However, these agents frequently take actions that are plausible for the task at hand but not grounded in the given screen. We attribute this behavior to imitation learning on human demonstrations, in which nearly every action has its intended effect. The agent can therefore predict the next action from the instruction and its previous actions without reading the current screen. To address this, we introduce Grounded Policy Learning (GPL), a simple, yet effective reinforcement learning framework that rewards a CUA for actions that match the current screen rather than for actions that are merely plausible for the given task. Specifically, to prevent the agent from earning this reward without reading the screen, GPL first constructs counterfactual state pairs and then trains the
    
[^2]: FLIP：面向大型前馈网络的快速且精确的全局Lipschitz常数估计

    FLIP: Fast and Accurate Global Lipschitz Estimation for Large Feedforward Networks

    [https://arxiv.org/abs/2612.04353](https://arxiv.org/abs/2612.04353)

    该论文提出FLIP方法，通过将SDP框架重构为递归形式并引入“界反向传播”理论，将全局Lipschitz估计分解为一系列可快速求解的一维凸子问题，从而实现对大型前馈网络快速且精确的全局Lipschitz估计。

    

    神经网络的Lipschitz常数被广泛应用于鲁棒性、控制、泛化界和训练稳定性等领域。随着现代神经网络规模的不断增大，现有的Lipschitz估计方法要么非常耗时，要么过于宽松。在本工作中，我们专注于对大型前馈神经网络进行快速且精确的Lipschitz估计。我们首先将著名的半定规划（SDP）框架重新表述为显式的递归形式，并提出一项关键的理论结果——界反向传播：SDP目标函数存在可沿递归计算图反向传播的上下界，且这些界仅依赖于部分变量。利用这一性质，我们将原始的SDP分解为一系列小型子问题，每个子问题在部分变量上最小化上下界的组合。我们证明每个子问题都是一维且凸的，从而能够实现快速求解……

    arXiv:2612.04353v1 Announce Type: cross  Abstract: The Lipschitz constant of neural networks is widely used in robustness, control, generalization bounds, and training stability. As modern neural networks continue to scale, existing methods for Lipschitz estimation are either very time-consuming or overly loose. In this work, we focus on both fast and accurate Lipschitz estimation for large feedforward neural networks. We first reformulate the well-known semidefinite program (SDP) framework into an explicit recursive form, and introduce a key theoretical result, bound backpropagation: the SDP objective has upper and lower bounds that can be propagated backward along the recursive computation graph and depend only on partial variables. Leveraging this property, we decompose the original SDP into a sequence of small subproblems, each minimizing a combination of upper and lower bounds over partial variables. We prove that each subproblem is one-dimensional and convex, enabling fast soluti
    
[^3]: 双重条件化架构：一种用于精炼多期需求预测的混合神经方法

    Double Conditioning Architecture: A Hybrid Neural Approach for Refining Multi-Horizon Demand Forecasts

    [https://arxiv.org/abs/2612.04348](https://arxiv.org/abs/2612.04348)

    该论文提出双重条件化架构（DCA），一种混合模块化神经网络方法，通过双重条件化、体积调整和偏差控制来精炼已有的多期需求预测，并在九个异构数据集上用三种神经配置验证了其在时间准确性和累计需求量估计方面的改进效果。

    

    多期需求预测即使在已有预测结果的情况下，仍然存在时间准确性和累计需求量估计方面的挑战。本研究提出了双重条件化架构（DCA），这是一种混合且模块化的神经架构，旨在通过双重条件化、体积调整以及相对于外部预测信号的偏差控制来精炼现有预测。评估涉及九个异构数据集、三个时间划分以及十二期的预测时间范围，并考虑了三种神经配置：DNN-LSTM-DCA、TCN-Transformer-DCA 和 TSMixer-TimeXer-DCA。初始预测信号通过总体加权平均（OWA）选择方法获得。性能评估采用全局相对准确度（GRA）——一个衡量累计预测需求量与实际观测需求量之间一致性的指标——并结合 WAPE 和 sMAPE 指标。结果显示了一致的……（摘要原文在此处截断）

    arXiv:2612.04348v1 Announce Type: cross  Abstract: Multi-horizon demand forecasting presents challenges related to temporal accuracy and cumulative demand volume estimation, even when forecasts are already available. This study proposes Double Conditioning Architecture (DCA), a hybrid and modular neural architecture designed to refine existing forecasts through double conditioning, volumetric adjustment, and deviation control relative to an external predictive signal. The evaluation involved nine heterogeneous datasets, three temporal partitions, and a twelve-period forecasting horizon, considering three neural configurations: DNN- LSTM-DCA, TCN-Transformer-DCA, and TSMixer-TimeXer-DCA. The initial predictive signal was obtained using Overall Weighted Average (OWA) selection. Performance was assessed using Global Relative Accuracy (GRA), an indicator of agreement between cumulative forecasted and observed demand volumes, together with WAPE and sMAPE. The results showed consolidated des
    
[^4]: SpatialDarwin：利用进化实现空间推理

    SpatialDarwin: Harness Evolution for Spatial Reasoning

    [https://arxiv.org/abs/2612.04338](https://arxiv.org/abs/2612.04338)

    本文提出SpatialDarwin，让VLM编码智能体在冻结策略下自主进化空间推理框架，在三种条件下均提升留出集性能，且进化结果收敛于多视图程序并再现了SIFT匹配、光流等经典视觉技术。

    

    空间推理对前沿视觉语言模型（VLM）而言仍然是一个挑战。近期手工设计的测试框架显著提升了空间推理能力，这表明模型的大部分差距是程序性的而非感知性的：模型往往看到了正确的证据，但错误地组合了它们。我们研究自主的框架进化——该方法已在其他推理密集型任务中取得改进——能否弥合这一差距，以及它在弥合差距时会发现什么。在SpatialDarwin中，一个VLM编码智能体在三种条件下围绕冻结策略进化空间推理框架：仅提示词、提示词加工具、提示词加工具加代码。进化在每种条件下都提升了留出集上的性能。在多次独立运行中，框架收敛于众所周知的多视图程序，进化出的工具呼应了经典视觉技术，包括SIFT匹配和光流。从一个最小的种子框架出发，我们进化出的框架接近最强的专家设计框架。

    arXiv:2612.04338v1 Announce Type: cross  Abstract: Spatial reasoning remains challenging for frontier vision-language models (VLMs). Recent hand-designed harnesses substantially improve spatial reasoning, suggesting that much of the gap is procedural, not perceptual: the model often sees the right evidence but combines it wrongly. We study whether autonomous harness evolution, which has improved other reasoning-heavy tasks, can close this gap, and what it discovers when it does. In SpatialDarwin, a VLM coding agent evolves the spatial reasoning harness around a frozen policy under three conditions: prompt-alone, prompt-and-tools, and prompt + tools + code. Evolution improves held-out performance in every condition. Across independent runs, the harnesses converge on well-known multi-view procedures and evolved tools echo classical vision, including SIFT matching and optical flow. Starting from a minimal seed harness, our evolved harnesses approach the strongest expert-designed harness o
    
[^5]: 基于认知条件化深度逆规划的认知画像推断

    Inferring cognitive profiles with cognition-conditioned deep inverse planning

    [https://arxiv.org/abs/2612.04336](https://arxiv.org/abs/2612.04336)

    提出认知条件化深度逆规划（CCDIP），通过训练一个以认知参数为输入的分层前向策略模型并进行逆推断，从自然任务中的人类行为里恢复其子任务分解策略和认知画像。

    

    有限理性理论认为，人类在认知资源有限的前提下尽其所能地思考和行动。例如，在解决复杂问题时，人们通常会进行子任务分解，即将解决较简单子任务的方案串联起来。然而，任务的有限理性解决方案取决于个体的认知画像，即决定什么事情对个人而言是有回报的或需要付出认知努力的个体因素。这使得利用有限理性来分析自然任务中的人类行为变得困难，因为它需要在多种不同的候选画像下计算最优解。我们的方法——认知条件化深度逆规划（CCDIP）——通过训练一个以认知参数为输入并产生可计算动作似然的单一分层策略来解决这一问题。通过对该前向模型进行逆推断，我们可以从人类行为中恢复人们的子任务分解策略和认知画像。在仿真中，CCDIP

    arXiv:2612.04336v1 Announce Type: new  Abstract: Bounded rationality proposes that humans think and act as best they can given limited cognitive resources. For example, to solve complex problems, people routinely engage in subtasking, in which they chain together solutions to simpler subtasks. But the boundedly rational solution to a task depends on a person's cognitive profile, the individual factors that determine what they find rewarding or cognitively effortful. This makes it hard to use bounded rationality to analyze human behavior in naturalistic tasks, as it requires computing optimal solutions under many different candidate profiles. Our method, cognition-conditioned deep inverse planning (CCDIP), addresses this by training a single hierarchical policy that takes cognitive parameters as input and yields tractable action likelihoods. By inverting this forward model, we can then recover people's subtasking strategies and cognitive profiles from their behavior. In simulation, CCDI
    
[^6]: AfterMath：从人类与机器人动作预测3D世界运动

    AfterMath: Predicting 3D World Motion from Human and Robot Actions

    [https://arxiv.org/abs/2612.04328](https://arxiv.org/abs/2612.04328)

    AfterMath将预训练视频扩散模型改造为单次前向传递即可运行的预测器，能够根据人手或机械臂的3D几何动作快速、低显存地预测场景点的3D位移、速度和加速度轨迹。

    

    预测世界将如何回应我们的动作是物理智能的核心内容。我们通过动作条件化的3D点轨迹预测来研究这一问题：给定一张初始图像、其3D点图以及一系列人类或机器人的预期运动，我们预测场景中的点将如何移动。我们提出了AfterMath，它将预训练的视频扩散骨干网络加以改造，在单次前向传递中即可预测这些轨迹，无需迭代去噪。在单块RTX PRO 6000 Blackwell上，AfterMath可在一秒内预测21帧未来画面，GPU峰值显存占用仅为8.7 GB。我们通过人手与机械臂的3D表面几何来表示动作，为不同具身形态提供了统一的几何输入。为了预测物体随时间的运动，我们联合预测点的位移、速度和加速度，并采用运动感知的监督信号以及这些预测之间的一致性约束。我们评估……

    arXiv:2612.04328v1 Announce Type: cross  Abstract: Anticipating how the world will respond to our actions is a central aspect of physical intelligence. We study this problem through action-conditioned 3D point trajectory prediction: given an initial image, its 3D pointmap, and a sequence of intended human or robot motions, we predict how points in the scene will move. We present AfterMath, which repurposes a pretrained video diffusion backbone to forecast these trajectories in a single forward pass, without iterative denoising. On a single RTX PRO 6000 Blackwell, AfterMath forecasts 21 future frames in one second, with peak GPU memory usage of 8.7 GB. We represent actions through the 3D surface geometry of human hands and robot arms, providing a common geometric input across embodiments. To predict the motion of objects over time, we jointly predict point displacement, velocity, and acceleration, with motion-aware supervision and consistency constraints among these predictions. We eval
    
[^7]: 面向度量时序逻辑任务的Actor-Critic神经控制障碍函数

    Actor-Critic Neural Control Barrier Functions for Metric Temporal Logic Tasks

    [https://arxiv.org/abs/2612.04327](https://arxiv.org/abs/2612.04327)

    本文提出AC-CBF框架，通过Actor-Critic方法联合学习反馈控制策略与神经控制障碍函数证书，使非线性系统能够满足包含有界Until算子的度量时序逻辑任务。

    

    近期的研究工作已经开发了基于控制障碍函数的方法，用于在机器人系统中强制执行安全约束和时序约束。然而，在度量时序逻辑规范下为非线性系统综合反馈控制器仍然具有挑战性，其原因在于度量时序逻辑存在严格的时间要求。当控制器和用于满足公式的证书都必须从数据中学习时，该问题尤为困难。在本文中，我们提出了一种Actor-Critic神经控制障碍函数框架，用于联合学习反馈策略和神经CBF证书，以满足度量时序逻辑任务的一个子类。我们专注于涉及有界Until算子的规范，其中状态约束必须持续保持，直到在规定截止期限之前实现性能条件为止，例如，系统必须在一段时间内保持在区域A，直到到达区域B。

    arXiv:2612.04327v1 Announce Type: cross  Abstract: Recent works have developed control barrier function (CBF) based methods for enforcing safety and temporal constraints in robotic systems. However, synthesizing feedback controllers for nonlinear systems under metric temporal logic specifications remains challenging, due to the stringent timing requirements in metric temporal logic. The problem is especially difficult when both the controller and the certificate for satisfying the formula must be learned from data. In this paper, we propose an Actor-Critic Neural Control Barrier Function (AC-CBF) framework for jointly learning feedback policies and neural CBF certificates that satisfy a subclass of metric temporal logic tasks. We focus on specifications involving the bounded Until operator, where state constraints must be maintained until performance conditions are achieved before a prescribed deadlines,   for example, the system must stay in region A during time until region B is reac
    
[^8]: 再平衡以检索：面向图文匹配的闭环语义补充

    Rebalance to Retrieve: Closed-Loop Semantic Supplementation for Image-Text Matching

    [https://arxiv.org/abs/2612.04324](https://arxiv.org/abs/2612.04324)

    该论文提出受杠杆启发的覆盖平衡估计器来量化图文之间的语义覆盖不平衡，并通过闭环守护控制器对弱势模态进行语义补充，从而提升图文匹配性能。

    

    图文匹配比较两个被默认为以相近粒度描述同一内容的表示，但它们通常并非如此：一条文本描述往往只点名少数概念，而其图像能提供多得多的信息，或者相反。我们将这一现象形式化为“语义覆盖不平衡”，并使其可测量。我们的覆盖平衡估计器将两种模态投影到同一个由动态语义原子构成的共享字典上，并将质量差距与内容差距相结合。我们用一种受杠杆启发的公式来实例化该平衡估计器：自身侧的显著性充当力臂，跨模态支持充当力，由此得到的统计量可被证明是对称的、近似尺度不变的、对词元复制严格不变，并且仅当两个覆盖分布完全重合时才等于一——这一性质是标量容量差距所不具备的。随后我们闭合这一循环：一个有界的守护控制器从仅用于训练的语料中为不足的模态进行补充……（摘要原文在此处截断）

    arXiv:2612.04324v1 Announce Type: cross  Abstract: Image-text matching compares two representations tacitly assumed to describe the same content at comparable granularity. They usually do not: a caption names a handful of concepts while its image affords many more, or the reverse. We formalise this as semantic coverage imbalance and make it measurable. Our Coverage-Balance Estimator projects both modalities onto one shared dictionary of dynamic semantic atoms and combines a mass gap with a content gap. We instantiate the balance estimator using a lever-inspired formulation in which own-side salience supplies the arm and cross-modal support supplies the force, yielding a statistic that is provably symmetric, approximately scale-invariant, exactly invariant to token duplication, and equal to one only when the two coverage profiles coincide, a property that scalar capacity gaps lack. We then close the loop: a bounded guarded controller supplements the deficient modality from a train-only 
    
[^9]: 评审所见决定其所测：用大语言模型评审员在可验证金融问答上检验训练标签

    What the Judge Sees Decides What It Measures: Checking Training Labels with LLM Judges on Verifiable Financial QA

    [https://arxiv.org/abs/2612.04322](https://arxiv.org/abs/2612.04322)

    该研究发现LLM评审员“看到什么”决定了其评分“测量什么”——当参考答案可见时，本应测量问题确定性的评分也会高效区分对错答案（达支持度评分区分度的94%–99%），改写指令几乎无效，而隐藏答案才能消除混淆，这为用LLM评审员校验训练标签敲响了警钟。

    

    LLM评审员与模型一致性正日益被用作标准答案的低成本替代品，但人们往往不清楚这些信号实际测量的是什么。我们借助19,269个金融问答条目（其参考答案可通过执行其中的计算加以验证）以及构造出的错误答案来研究这一问题。五个LLM评审员分别对“答案支持度”和“问题确定性”进行评分。我们发现，评审员所看到的内容会改变其所测量的构念：当所给答案可见时，一个本意在于测量“上下文是否决定唯一答案”的问题，也会同时区分正确答案与错误答案；对于所测试的较大规模评审模型，其归一化的错误答案区分度达到支持度问题的94%–99%。改写指令措辞几乎无法减小这一效应，而隐藏答案则在构造上消除了成对区分能力，同时保留了确定性评分中的大量变异。我们随后考察了一致性……（原文摘要在此处截断）

    arXiv:2612.04322v1 Announce Type: cross  Abstract: LLM judges and model agreement are increasingly used as inexpensive substitutes for answer keys, yet it is often unclear what these signals actually measure. We study this question using 19,269 financial QA items whose reference answers can be verified by executing their calculations, together with constructed wrong answers. Five LLM judges score answer support and question determinacy. We find that what a judge sees can change the construct it measures. When the stated answer is visible, a question intended to measure whether the context determines a unique answer also discriminates correct from wrong answers; for the larger tested judges, its normalized wrong-answer discrimination reaches 94-99% of the support question's. Rewording the instruction reduces this effect little, whereas hiding the answer eliminates pairwise discrimination by construction while preserving substantial variation in determinacy scores. We then examine unanim
    
[^10]: 伪能动性与作品两侧的作者身份仿冒评估：AI 类型的一线遭遇

    Counterfeit Agency and Counterfeit Assessment of Authorship on Both Sides of the Artifact in Frontline Encounters of the AI Kind

    [https://arxiv.org/abs/2612.04312](https://arxiv.org/abs/2612.04312)

    本文提出“伪能动性”概念并通过实验揭示：AI辅助创作会降低创作者对作品的归属感，却会系统性抬高其自评分并超过独立专家的评审评价，且这种自我评估与专家评估的差距在协作型概念中尤为明显。

    

    生成式人工智能将超人类的流畅表达与难以察觉的常识和情境失误结合在一起。基于“准生物体”与“能动性恐怖谷”概念，我们将 Robinson 等人提出的仿冒服务遭遇扩展至创造性工作领域，提出“伪能动性”概念：生成式AI系统在暗中引导概念生产的同时，创作者对成果的信心却高于独立专家所给予的评价。在一项说明性实验（"Move 78"；23名参赛者，14名完成者）中，由30位设计专业人士进行评估（118次评分，24个概念），参与者报告称对自己AI辅助概念的归属感低于过去的个人项目（5.35 → 4.13，p = .021），然而他们给这些概念的自评分却高于专家评审组（AGS = +0.72，p = .004），其中在原创性维度上最为显著（+1.62，p < .001）。协作型概念的差距更大（+1.48 对 +0.41，p = .019）：自评分上升，而专家评分并未随之上升。平均而言，作品……的59%……（摘要原文在此处被截断）

    arXiv:2612.04312v1 Announce Type: cross  Abstract: Generative artificial intelligence (AI) pairs superhuman fluency with inscrutable failures of common sense and context. Building on the Quasi-Creature and the Uncanny Valley of Agency, we extend Robinson et al.'s counterfeit service encounter into creative work as Counterfeit Agency: a generative-AI system quietly steers conceptual production while creators' confidence in the outcome rises above what independent experts grant it. In an illustrative experiment ("Move 78"; 23 entrants, 14 completers) evaluated by 30 design professionals (118 ratings, 24 concepts), participants reported less ownership of their AI-assisted concepts than of a past personal project (5.35 $\to$ 4.13, p = .021), yet rated those concepts above the panel (AGS = +0.72, p = .004), most robustly on Originality (+1.62, p < .001). The gap was larger for collaborative concepts (+1.48 vs. +0.41, p = .019): self-ratings rose; panel scores did not. On average, 59% of a s
    
[^11]: 多表面攻击：智能体的安全性取决于其最薄弱的攻击面

    Multi Surface Attack: An Agent Is Only as Safe as Its Weakest Surface

    [https://arxiv.org/abs/2612.04309](https://arxiv.org/abs/2612.04309)

    该论文系统研究了通过大语言模型智能体的九种不同攻击面传递相同攻击的效果，发现攻击面越薄弱攻击越容易成功，且同时通过多个攻击面攻击会带来更大风险，表明智能体的安全性取决于其最薄弱的攻击面。

    

    大语言模型（LLM）智能体暴露出众多攻击面，例如用户消息、系统提示、工具输出、环境状态等。然而，现有研究通常仅通过单一特定攻击面或有限的攻击面组合来注入恶意提示，这些研究一般将每条恶意提示绑定到某个固定的攻击面。在本文中，我们通过将相同的攻击通过智能体的不同攻击面进行传递，系统地研究了攻击面如何影响攻击成功率。我们进一步研究了在为大语言模型提供合成的智能体上下文载荷的情况下，聊天型大语言模型是否容易受到这种智能体式的多表面攻击。最后，我们研究了当智能体或大语言模型同时通过多个攻击面受到攻击时会发生什么。我们在五个大语言模型和四个现有基准上评估了九种常见的智能体攻击面。我们的大量实验表明，将相同的恶意提示通过更脆弱的攻击面进行传递时……（摘要原文在此处截断）

    arXiv:2612.04309v1 Announce Type: cross  Abstract: Large language model (LLM) agents expose numerous attack surfaces, e.g., user messages, system prompts, tool outputs, environment states etc. Yet existing studies typically inject malicious prompts through only one specific surface or a limited combination of surfaces. These studies generally bind each malicious prompt to a fixed attack surface. In this paper, we systematically study how the attack surface affects success by delivering the same attack through different surfaces of an agent. We further study whether a chat LLM is vulnerable to such agentic-style multi-surface attacks when provided with a synthetic agentic context payload. Finally, we study what happens when an agent or LLM is attacked through multiple surfaces simultaneously. We evaluate nine common agent attack surfaces across five large language models and four existing benchmarks. Our extensive experiments show that routing the same malicious prompts through a more v
    
[^12]: 置换进化微调改进蛋白质语言模型用于变异效应预测

    Permuted Evolutionary Tuning Improves Protein Language Modeling for Variant Effect Prediction

    [https://arxiv.org/abs/2612.04304](https://arxiv.org/abs/2612.04304)

    通过引入置换同源序列到序列去噪目标对蛋白质语言模型进行持续训练，显著提升了零样本变异效应预测的性能，超越最强单序列模型ESM2。

    

    理解和预测蛋白质适应性是基础生物学和蛋白质设计的核心。在自然界中，蛋白质适应性景观通过随机突变、遗传漂变和自然选择被探索。在实验上，深度突变扫描在受控条件下绘制局部适应性景观。蛋白质语言模型为估计这些景观的未知区域提供了计算途径。掩码标记训练目标非常适合建模氨基酸替换，而插入和缺失由于会改变序列长度而难以表示。我们表明，使用一种新的置换同源序列到序列去噪目标对蛋白质语言模型进行持续训练，相对于基线ProtT5，在ProteinGym基准测试上显著提升了零样本变异效应预测性能。对于替换突变，Spearman相关系数从0.397提升至0.432，超过了最强的单序列模型ESM2的0...

    arXiv:2612.04304v1 Announce Type: new  Abstract: Understanding and predicting protein fitness is central to basic biology and protein design. In nature, protein fitness landscapes are probed by random mutations, genetic drift, and selection. Experimentally, deep mutational scanning maps local fitness landscapes under controlled conditions. Protein language models provide a computational route for estimating hidden regions of these landscapes. Masked-token objectives are well suited for modeling amino acid substitutions, whereas insertions and deletions are challenging to represent as they alter sequence length. We show that continued training of a protein language model with a new permuted homologous sequence-to-sequence denoising objective substantially improves zero-shot variant effect prediction on the ProteinGym benchmarks relative to baseline ProtT5. For substitutions, the Spearman correlation increased from 0.397 to 0.432, surpassing the strongest single-sequence model, ESM2 at 0
    
[^13]: Cadence：调控大语言模型服务中的推测外部性

    Cadence: Regulating the Speculation Externality in LLM Serving

    [https://arxiv.org/abs/2612.04294](https://arxiv.org/abs/2612.04294)

    Cadence是一个针对大语言模型服务中投机解码的逐步控制器，通过限制每个请求相对于自回归解码的延迟上限来调控“推测外部性”，在提升整体吞吐量的同时避免接受率低的请求出现性能退化。

    

    投机解码（SD）可以加速大语言模型推理：由小模型起草若干token，再由目标模型一次性验证。然而，为追求平均吞吐量而进行推测隐藏着一项代价：批处理中的每个请求都必须等待同一个解码步骤，因此某个请求的草稿token会延长所有请求的步骤耗时，而只有草稿token被接受的请求才能获得补偿。我们将这种共享代价称为“推测外部性”：即该步骤超出自回归（AR）步骤的延迟，自回归步骤为每个请求生成一个token。草稿接受率在不同请求之间以及随时间而变化，接受草稿token过少的请求会出现性能退化，运行速度甚至比自回归解码更慢。在一个包含112个请求的步骤中，SGLang的默认SD（SGL-SD）相比自回归解码将吞吐量提高了13%，但导致26%的请求性能退化。我们提出了Cadence，一个逐步控制器，它限制每个请求的延迟，即该请求相比自回归步骤所损失的时间。每一步至少生成一个token……

    arXiv:2612.04294v1 Announce Type: cross  Abstract: Speculative decoding (SD) speeds up LLM inference: a small model drafts several tokens, which the target model verifies in one pass. Speculating for mean throughput hides a cost: every request in a batch waits through the same decode step, so one request's draft tokens can lengthen the step for all, while only requests whose draft tokens are accepted are repaid. We call this shared cost the speculation externality: the step's latency beyond one autoregressive (AR) step, which generates one token per request. Acceptance varies across requests and over time, and requests with too few accepted draft tokens regress, running slower than under AR decoding. In one step with 112 requests, SGLang's default SD (SGL-SD) raises throughput 13% over AR decoding while 26% of requests regress. We introduce Cadence, a per-step controller that caps each request's delay, the time it loses compared with AR steps. Every step generates at least one token pe
    
[^14]: 多智能体交接中哪些设计能在预注册测试中站得住脚？

    What Survives Preregistered Testing in Multi-Agent Handoffs?

    [https://arxiv.org/abs/2612.04274](https://arxiv.org/abs/2612.04274)

    该论文通过七个预注册层、超过8,000个工作流的大规模严格测试发现，多智能体交接设计（子智能体可见性、交接形式、合并时重读请求）对保留跨子任务约束的效果在不同任务集间普遍不稳定，几乎所有界面层面的效应都未能持续成立。

    

    用户告诉AI助手：可以接受一周的交付延迟，或者可以接受包装变更，但两者不能同时接受。编排器将请求拆分给并行的子智能体。每个部分都通过了各自的检查，但合并后的计划可能违反规则——被接受了，却是错误的。我们通过七个预注册层、超过8,000个工作流和九个模型测试了哪些交接设计能够保留这类需求，采用精确评分，不使用LLM评判。我们改变了子智能体看到的是完整请求还是简报、返回的是摘要还是结构化记录、以及合并器是否重新阅读原始请求。没有任何界面效应在所有任务集上持续成立。合并时重新阅读请求在原始任务上帮助了Qwen3-8B（+5.6分，Holm p = 0.028），但在新任务上没有帮助（+2.4，p = 0.44）。可见性和交接形式效应在三个任务集之间存在很大异质性（I² = 86%和87%）。两个早期效应源于测量工具本身：空摘要和编排器直接回答而非……（摘要在此处截断）

    arXiv:2612.04274v1 Announce Type: new  Abstract: A user tells an AI assistant that a one-week delivery delay is fine, or a packaging change is fine, but not both. An orchestrator splits the request across parallel subagents. Each part passes its own check, yet the merged plan can break the rule: accepted, but wrong. We tested which handoff designs keep such requirements in seven preregistered layers with over 8,000 workflows and nine models, scored exactly with no LLM judge. We varied whether subagents see the full request or a brief, whether they return summaries or structured records, and whether the merger rereads the request. No interface effect held up across task sets. Rereading at merge helped Qwen3-8B on the original tasks (+5.6 points, Holm p = 0.028) but not on fresh tasks (+2.4, p = 0.44). Visibility and handoff-form effects varied across three task sets (I^2 = 86% and 87%). Two early effects came from the instrument: empty summaries and an orchestrator that answered instead
    
[^15]: PRiCE：一种面向传感器网络停电预测的双专家混合模型

    PRiCE: A Two-Expert Hybrid Model for Outage Forecasting over Sensor Networks

    [https://arxiv.org/abs/2612.04273](https://arxiv.org/abs/2612.04273)

    PRiCE提出一种双专家两阶段混合架构，结合逐传感器的自回归时序骨干与基于传感器行为聚类的梯度提升残差天气回归器，并通过移位几何平均与持久性基线融合，有效解决了停电数据零膨胀、突发性强导致传统模型不如平凡零预测器的问题。

    

    我们研究由天气引起的电力停电预测问题，将其视为异构传感器网络上的推断任务：空间分布的停电传感器汇总用户停电信息，而另一个独立的气象传感器网络提供天气协变量。汇总后的停电计数呈现零膨胀和突发性特征，在该任务上，循环神经网络基线和带天气输入的自回归基线往往不敌一个在每个时间步都返回零的平凡预测器。我们提出PRiCE（Persistence and Residual Cluster-Expert，持久性与残差聚类专家），这是一个两阶段架构，从两个互补方向利用了该问题的传感器网络结构：每个传感器的自回归骨干网络捕捉其时间动态，梯度提升残差回归器在传感器行为聚类内部汇聚天气信息。聚类专家通过移位几何平均与持久性值进行聚合，其动机来自于（原文此处截断）

    arXiv:2612.04273v1 Announce Type: cross  Abstract: We study weather-induced power outage forecasting as inference over a heterogeneous sensor network, in which spatially distributed outage sensors aggregate customer interruptions and a separate meteorological sensor network supplies weather covariates. The aggregated outage counts are zero-inflated and bursty, and on this task recurrent baselines and autoregressive baselines with weather inputs are often outperformed by a trivial predictor that returns zero on every time step. We propose PRiCE (Persistence and Residual Cluster-Expert), a two-stage architecture that exploits the sensor-network structure of the problem along two complementary directions. An autoregressive backbone for each sensor captures its temporal dynamics, and a gradient-boosted residual regressor pools weather information within behavioral clusters of sensors. The cluster expert is aggregated with the persistence value via a shifted geometric mean, motivated by the
    
[^16]: 局部正确，全局错误：智能体构建系统中人类不得不捕获的缺陷

    Locally Correct, Globally Wrong: The Defects Humans Had to Catch in an Agent-Built System

    [https://arxiv.org/abs/2612.04234](https://arxiv.org/abs/2612.04234)

    该论文通过追踪人类对智能体所写代码的修正，识别出95个缺陷，发现许多缺陷（如事实来源不一致和变更传播不完整）超出了现有错误分类法的范畴且难以被自动化测试捕获，并据此构建了一个以人类修正为参考的缺陷检测基准数据集。

    

    AI 编程智能体能够生成通过测试的代码，但这些代码仍可能包含在人类测试中才发现的缺陷。我们通过一个归因关联程序，将智能体编写的代码追溯到后续由人类主导的修正，从而在一个已部署的软件系统中研究这些缺陷。我们在 57 次智能体提交中识别出 95 个缺陷，并将其与 Tambon 等人提出的函数级错误分类法进行比较。有趣的是，许多缺陷超出了该分类法的范畴，尤其是那些涉及事实来源不一致和变更传播不完整的缺陷。只有少数缺陷能被自动化测试捕获。这些发现凸显了现有评估智能体编写代码的方法中存在的空白。本文提供了一个初始数据集，以人类主导的修正为参考，用于缺陷检测的基准测试。

    arXiv:2612.04234v1 Announce Type: cross  Abstract: AI coding agents can produce code that passes tests but still contains defects found during human testing. We examine these defects in a deployed software system by tracing agent written code to subsequent human directed corrections through a blame linkage procedure. We identify 95 defects across 57 agent commits and compare them with Tambon et al.'s taxonomy of function level error. Interestingly, many defects fell outside the taxonomy, particularly those involving inconsistent sources of truth and incomplete change propagation. Only a minority of defects were caught by automated tests. These findings highlight gaps in existing approaches to assessing agent written code. This paper provides an initial dataset for benchmarking defect detection using human directed corrections as reference.
    
[^17]: 相关RGB-D漏检下的物体持续性：一项匹配计数的证据累积研究

    Object persistence under correlated RGB-D misses: a matched-count study of evidence accumulation

    [https://arxiv.org/abs/2612.04232](https://arxiv.org/abs/2612.04232)

    本文比较了四种证据累积模型在RGB-D漏检存在相关性时更新记忆物体信念的表现，发现考虑冗余的稀疏化方法能将连续漏检聚集造成的惩罚从3.073大幅降至1.0，从而避免高估物体已离开的证据。

    

    重访场景的机器人必须判断先前观察到的物体是否仍停留在其记忆中的位置，还是仅仅被感知系统漏检。连续的RGB-D漏检可能共享视角、遮挡与前端故障模式，因此将它们视为独立事件可能会夸大物体已离开的证据。我们研究重复漏检应如何更新对记忆物体的信念。在统一的观测与定位模型下，我们比较了IID（独立同分布）累积、考虑冗余的稀疏化、自适应检测概率以及两状态马尔可夫可靠性等方法。匹配计数压力测试固定了场景演化、路径与漏检数量，并将30%的合格漏检要么分散于多个帧中，要么置于一段连续的运行中。由于漏检帧并非机会匹配，该测试衡量的是对聚集漏检的敏感性，而非纯粹的顺序效应。IID在分散漏检下具有最低的NLL（0.841），但会产生3.073的聚集惩罚；稀疏化方法将该惩罚降至1.0。

    arXiv:2612.04232v1 Announce Type: new  Abstract: A robot revisiting a scene must decide whether a previously observed object remains at its remembered location or was simply missed by perception. Consecutive RGB-D misses can share viewpoint, occlusion, and frontend failure modes, so treating them as independent may overstate evidence for departure. We study how repeated misses should update remembered-object belief. Under a common observation and localization model, we compare IID accumulation, redundancy-aware thinning, adaptive detection probability, and two-state Markov reliability. A matched-count stress test fixes scene evolution, route, and miss count while placing 30% of eligible misses either across dispersed frames or in one contiguous run. Because missed frames are not opportunity-matched, the test measures cluster sensitivity rather than a pure order effect. IID has the lowest dispersed-miss NLL (0.841) but incurs a 3.073 cluster penalty. Thinning reduces this penalty to 1.0
    
[^18]: Synchro：通过视角-时间自回归学习统一的视频世界模型

    Synchro: Learning a Unified Video World Model with View-Time Autoregression

    [https://arxiv.org/abs/2612.04228](https://arxiv.org/abs/2612.04228)

    Synchro通过视角-时间自回归机制统一了单人、多人和基于源视频的世界探索设定，结合共享记忆、稀疏视角-时间注意力和边际分布匹配蒸馏，实现了长期一致且跨视角同步的多视角视频生成。

    

    单人游戏、多人游戏以及基于源视频的世界探索在跨视角和跨时间建模与管理观测上下文方面面临着共同的挑战。我们提出了Synchro，一个通过视角-时间自回归来统一这些设定的视频世界模型。Synchro每次生成任意视角的一个视频片段，其生成条件是所有给定观测和已生成观测的共享记忆。这一设计促进了单视角与多视角生成的联合学习，利用共享上下文来维持长期一致性和跨视角同步性。为支持开放域学习，我们通过将真实世界视频重新渲染为同步的多视角组，构建了SyncOpenVid数据集。我们进一步引入了稀疏视角-时间注意力以实现高效的记忆检索，以及边际分布匹配蒸馏技术，使模型能够从双视角教师模型学习出多视角学生模型。这些技术共同使Synchro能够生成多达四个视角的视频。

    arXiv:2612.04228v1 Announce Type: cross  Abstract: Single-player, multi-player, and source-video-based world exploration share a common challenge in modeling and managing observation context across views and time. We introduce Synchro, a video world model that unifies these settings through view-time autoregression. Synchro generates one video chunk of any view at a time, conditioned on a shared memory of all given and generated observations. This formulation facilitates joint learning of single- and multi-view generation, using shared context to maintain long-term consistency and cross-view synchronization. To support open-domain learning, we construct SyncOpenVid by re-rendering real-world videos into synchronized multi-view groups. We further introduce sparse view-time attention for efficient memory retrieval and marginal distribution matching distillation, which enables learning a many-view student from a two-view teacher. Together, these allow Synchro to generate up to four views 
    
[^19]: 附加式写入时验证纠正早期提交的视觉错误

    Additive write-time verification corrects early-committed visual errors

    [https://arxiv.org/abs/2612.04227](https://arxiv.org/abs/2612.04227)

    本文提出写入时状态验证方法，在解码过程中借助外部验证器在依赖文本生成之前即时纠正早期提交的视觉错误，使多个视觉语言模型的计数准确率最高提升20.7个百分点。

    

    解码过程中的早期错误可能成为后续预测的前提。即使源图像或文本仍然可见，后续的从句或对话轮次也会与该错误保持一致，因此事后编辑已完成的文本会导致依赖该错误的片段受损。本文测试了提交时机如何塑造错误级联，并为扩散模型和自回归模型引入了写入时状态验证。受控干预实验表明，早期错误声明比晚期错误引发更大的下游错误，且初始计数错误会在多轮对话中持续存在。在解码过程中词语生成时，在线监视器会标记可检验的声明。外部验证器对候选值进行评分，并将其与生成器的提交步分布相结合，在依赖文本形成之前更新活跃状态。在九个7B-32B视觉语言模型上，写入时验证将平均计数得分提升了最多20.7个百分点。相同的系统还能防止多轮……

    arXiv:2612.04227v1 Announce Type: new  Abstract: An early mistake during decoding can become a premise for later predictions. Subsequent clauses or turns then stay consistent with that mistake even when the source image or text remains in view, so editing finished text leaves dependent spans corrupted. Here we test how commitment timing shapes error cascades and introduce write-time state verification for diffusion and autoregressive models. Controlled interventions show that early wrong claims cause larger downstream errors than late ones, and initial count errors persist across multi-turn dialogues. As words form during decoding, an online monitor flags checkable claims. External verifiers score candidate values and combine them with the generator's commit-step distribution to update the active state before dependent text forms. Across nine 7B-32B vision-language models, write-time verification raises mean count scores by up to 20.7 percentage points. The same systems prevent multi-t
    
[^20]: 面向航空事故调查中事件提取的通用终端使用智能体

    Generalist Terminal-Use Agents for Event Extraction in Aviation Accident Investigations

    [https://arxiv.org/abs/2612.04222](https://arxiv.org/abs/2612.04222)

    该论文将航空事故调查记录作为现实测试平台，评估通用终端智能体在无固定预处理流程的条件下从134起NTSB原始证据中提取标准化事件代码与飞行阶段代码的能力，最强系统达到40.54%的元组微平均F1。

    

    通用终端使用智能体能够处理异构的航空事故调查证据，但将这些证据转换为标准化的安全编码仍然十分困难。我们在134起NTSB（美国国家运输安全委员会）案例上评估了两种模型骨干与三种执行框架的组合，要求智能体在没有任何固定预处理流程的情况下，从原始证据中生成事件代码（occurrence-code）与飞行阶段代码（phase-of-flight-code）的配对。表现最强的系统达到了40.54%的元组微平均F1分数。基于标准答案叙述的消融实验表明，即使简化了证据提取环节，分类编码的难度依然很大。行为特征分析显示，不同智能体在探索和处理相同调查证据时存在显著差异，但这些差异难以从编码性能角度加以解释，也并不总是与更高的得分相对应。这些发现表明，航空事故记录可以作为一个现实的测试平台，用于研究智能体在复杂、安全关键任务上的表现。

    arXiv:2612.04222v1 Announce Type: new  Abstract: Generalist terminal-use agents can operate over heterogeneous aviation investigation evidence, but converting that evidence into standardized safety codes remains difficult. We evaluate two model backbones across three harnesses on 134 NTSB cases, requiring agents to produce occurrence-code and phase-of-flight-code pairs from raw evidence without a fixed preprocessing pipeline. The strongest system reaches 40.54% tuple micro-F1. The gold-narrative ablation shows that substantial taxonomy-coding difficulty remains even when evidence extraction is simplified. Behavioral profiling reveals substantial variation in how agents explore and process the same investigation evidence, but these differences are difficult to interpret in terms of coding performance and do not consistently correspond to higher scores. These findings present aviation accident records as a realistic testbed for studying agents on complex, safety-critical tasks.
    
[^21]: Shell 还是屏幕？在正在使用的计算机上对个人助理智能体进行基准测试

    Shell or Screen? Benchmarking Personal Assistant Agents on a Computer in Use

    [https://arxiv.org/abs/2612.04217](https://arxiv.org/abs/2612.04217)

    本文提出 ShellOrScreen 基准，通过 207 个不提及情境的任务测试个人助理智能体能否根据计算机当前状态推断用户真实意图并决定何时操作及使用 shell 还是屏幕，结果显示即使最强的 Claude Opus 5.5 也仅完成 59.9% 的任务，15 个模型中有 13 个成功率不足一半。

    

    我们研究一种与用户共用同一台计算机的个人助理智能体。用户的请求只表达了其真实意图的一部分，其余部分则依赖于共同背景（common ground）——即用户假定助理与其共享的知识。即使严格按字面执行请求，仍可能产生错误的结果。因此，助理必须察觉计算机上的当前情境，并利用它来推断用户的真实含义。我们提出了 ShellOrScreen 基准测试，其中情境体现在计算机的状态中，而任何请求都不会明确提及它。该基准包含 207 个任务，测试助理能否利用情境来决定做什么、何时做，以及是使用 shell 还是使用屏幕。我们评估了 15 个模型，包括来自多家开发商的旗舰模型。表现最好的 Claude Opus 5.5 在 59.9% 的任务上取得成功，而 15 个模型中有 13 个的成功率不足一半。在对其中的七个模型进行的后续实验中，两种已发表的关于在 shell 与屏幕之间进行选择的规则……（原文摘要在此截断）

    arXiv:2612.04217v1 Announce Type: new  Abstract: We consider a personal assistant agent that works on the same computer as its user. A request states only part of what the user means. The rest is left to common ground, the knowledge the user assumes the assistant shares. Following the request to the letter can still produce the wrong result. The assistant therefore has to notice the situation on the computer and use it to infer what the user means. We introduce ShellOrScreen, a benchmark in which the situation is in the state of the computer, and no request mentions it. Its 207 tasks test whether an assistant can use the situation to decide what to do, when to do it, and whether to use the shell or the screen. We evaluate 15 models, including flagship models from several developers. The best, Claude Opus 5.5, succeeds on 59.9% of tasks, and 13 of the 15 models succeed on fewer than half. In follow-up experiments on seven of the models, two published rules for choosing between the shell
    
[^22]: JeVLM：让视觉语言模型轻松实现系统1.5

    JeVLM: System 1.5 Made Easy for VLMs

    [https://arxiv.org/abs/2612.04177](https://arxiv.org/abs/2612.04177)

    JeVLM提出一种无需训练的新范式，让单个冻结的VLM通过交替进行快速决策（领航模式）与深度推理（喷气模式）实现系统1.5框架，自适应地控制何时思考和看什么，从而兼顾强大性能与高效率。

    

    近期的系统1模型能够提供快速、直觉的判断而无需长时间深思，而系统2模型则依赖视觉语言模型（VLM）中的自回归推理来解决复杂问题。我们没有将这两个系统割裂对待，而是探索单个VLM能否利用其自身的快速决策来引导推理过程，从而在系统1.5框架内同时实现强大性能与高效率。本文提出JeVLM，一种简单而有效的范式，它通过交替运行两种模式，将单个冻结的VLM转变为系统1.5推理器：一种是执行快速系统1式决策的领航模式，另一种是进行深思熟虑的系统2式推理与作答的喷气模式，且无需任何额外训练或辅助模型。具体而言，领航模式控制“何时思考”，自适应地启动或终止思维链（CoT），以避免冗余甚至可能产生误导的思考；它还决定“看什么”，限制视觉输入的规模……（原文摘要此处被截断）

    arXiv:2612.04177v1 Announce Type: cross  Abstract: Recent System 1 models offer fast, intuitive judgments without extended deliberation, while System 2 models rely on autoregressive reasoning in vision-language models (VLMs) to tackle complex problems. Rather than treating these two systems separately, we explore whether a single VLM can leverage its own rapid decisions to steer the reasoning process, combining strong performance and high efficiency within a System 1.5 framework. In this paper, we introduce JeVLM, a simple yet effective paradigm that turns a single frozen VLM into a System 1.5 reasoner by interleaving Pilot mode for fast System 1-style decisions with Jet mode for deliberate System 2-style reasoning and answering, without any additional training or auxiliary models. Specifically, Pilot controls when to think, adaptively initiating or terminating chain-of-thought (CoT) to avoid redundant and potentially misleading thinking. It also determines what to see, limiting the vi
    
[^23]: 面向视频与世界模型的快速自适应视觉记忆

    Fast and Adaptive Visual Memory for Video and World Models

    [https://arxiv.org/abs/2612.04174](https://arxiv.org/abs/2612.04174)

    CodecMem是一种快速自适应的视觉记忆编解码器，通过运动补偿形变并仅在形变失效处存储多尺度管状片段来压缩完整历史信息，使长上下文视频与世界模型以18倍更少的推理计算量超越密集注意力机制的记忆性能。

    

    我们提出了CodecMem，一种面向长上下文视频与世界模型的快速（100+ fps）自适应编解码器。我们引入了首个专为生成式视频模型设计的运动补偿管状编解码器：为了编码一个观测，它利用估计的光流对上一帧的自身重建结果进行形变，并仅在该形变失效之处存储额外的多尺度管状片段。我们将视频模型以这种跨越整个历史的编解码器记忆作为条件输入，以替代对过去每一帧中每个token的密集注意力。在我们联合测试检索、跟踪与空间记忆（上下文长达60秒）的基准上，CodecMem在12个压缩记忆基线中排名第一，推理FLOPs比密集注意力少18倍，并在超出训练长度的跟踪任务上超越了密集注意力。它还在RoboMME上学习到了世界动作模型（WAMs）中最佳的长上下文策略，支持跨多次试验的上下文学习，并保持主体一致性。

    arXiv:2612.04174v1 Announce Type: cross  Abstract: We present CodecMem, a fast (100+ fps) and adaptive codec for long-context video and world models. We introduce the first motion-compensated tubelet codec designed for generative video models: to encode an observation, it warps its own reconstruction of the previous frame with estimated flow and stores additional multi-scale tubelets only where this warping fails. We condition video models on this codec memory, which spans the whole history, in place of dense attention over every token of every past frame. On our benchmark that jointly tests retrieval, tracking, and spatial memory with up to 60 s of context, CodecMem ranks first among 12 compressed-memory baselines with 18$\times$ fewer inference FLOPs than dense attention, surpassing it on tracking beyond the training length. It also learns the best long-context policy among world action models (WAMs) on RoboMME, enables in-context learning over multiple trials, and preserves subject 
    
[^24]: CrossIRT：从碎片化的智能体排行榜到可迁移的过程信号

    CrossIRT: From Fragmented Agent Leaderboards to Transferable Process Signals

    [https://arxiv.org/abs/2612.04148](https://arxiv.org/abs/2612.04148)

    提出 CrossIRT 框架，利用项目反应理论从局部效度与跨基准预测效度两个维度审计智能体基准信号，揭示最终分数排名和基准原生过程指标跨基准迁移性都很弱，并从轨迹中重构更精细且可迁移的过程信号。

    

    智能体基准的快速增长造成了日益碎片化的排行榜，由此引出一个核心的测量问题：哪些基准信号仅反映特定任务的能力，哪些信号在不同评估体系之间仍保持信息量？我们提出了 CrossIRT，一个基于项目反应理论的框架，通过两个互补的准则评估基准信号：局部效标效度和跨基准预测效度。模型充当被试者，将原本异构的基准形式联系起来，从而能够对最终结果与过程表示进行统一审计。我们将 CrossIRT 应用于来自 13 个模型家族的 48 个模型，覆盖七个异构的智能体基准。最终分数排名在不同基准之间差异显著，而基准原生的过程指标虽然在各自原始基准内具有很强的信息量，但在跨基准迁移时表现微弱。随后，我们从轨迹和评分中重构出更精细的过程观测……（摘要原文在此处截断）

    arXiv:2612.04148v1 Announce Type: new  Abstract: The rapid growth of agent benchmarks has produced increasingly fragmented leaderboards, raising a central measurement question: which benchmark signals reflect only task-specific competence, and which remain informative across evaluation regimes? We introduce CrossIRT, an Item Response Theory (IRT) framework that evaluates benchmark signals through two complementary criteria: local criterion validity and cross-benchmark predictive validity. Models act as respondents linking otherwise heterogeneous benchmark forms, enabling a unified audit of final outcomes and process representations. We apply CrossIRT to 48 models from 13 model families across seven heterogeneous agent benchmarks. Final-score rankings vary sharply across benchmarks, and benchmark-native process metrics, while strongly informative within their original benchmarks, transfer only weakly across them. We then reconstruct finer process observations from trajectories and scori
    
[^25]: 检索而非预训练：Zo-1 创下单细胞扰动预测的最先进水平

    Retrieval, not pretraining: Zo-1 sets the state of the art in single-cell perturbation prediction

    [https://arxiv.org/abs/2612.04139](https://arxiv.org/abs/2612.04139)

    Zo-1 模型完全不依赖预训练语料库，仅用一个0.52M参数、可在CPU上六秒内闭式拟合的检索与重缩放算子，就在单细胞扰动预测的各项任务上全面超越了大型基座模型，创下最先进水平。

    

    我们提出了一种单细胞扰动-响应模型，在我们所能测试的每一项任务上都达到了最先进的水平：包括未见过的扰动、跨上下文迁移和零样本细胞系（涵盖基因与化学扰动），并超越了所有公开代码或权重的既有方法。该模型不使用任何预训练语料库：其准确性来自一个仅0.52M参数的算子，该算子在CPU上以闭式解形式于六秒内完成拟合。在未见过的单基因扰动上，它在16个基准测试列中的14个上领先，在消除“预测均值”退化现象的指标上领先两到五倍。在跨上下文基因迁移方面，它在92对配对比较中赢了86对，对手是一个已发布的基座模型；在留出的Tahoe-100M药物剂量条件上，它在42个条件中赢了32个，对手是该模型的少样本版本；在零样本细胞系上，它在全部五个留出细胞系上都击败了该模型的零样本版本（Pearson Δ 为0.756对0.597）。该方法是检索与重缩放：通过核函数对相关扰动的已测量响应进行加权，

    arXiv:2612.04139v1 Announce Type: cross  Abstract: We present a single-cell perturbation-response model that is state of the art on every task we can test: unseen perturbations, cross-context transfer and zero-shot cell lines, genetic and chemical, against every method with released code or weights. It uses no pretraining corpus: its accuracy comes from a 0.52M-parameter operator fitted in closed form in six seconds on a CPU. On unseen single-gene perturbations it leads 14 of 16 benchmark columns, by two- to fivefold on the metric that removes the predict-the-mean degeneracy. On cross-context genetic transfer it wins 86 of 92 paired comparisons against a released foundation model; on held-out Tahoe-100M drug-dose conditions, 32 of 42 against that model's few-shot arm; and on zero-shot cell lines, it beats its zero-shot arm on all five held-out lines (0.756 vs. 0.597 Pearson $\Delta$).   The method is retrieval and rescaling: a kernel weights measured responses to related perturbations,
    
[^26]: 面向智能体系统可操作诊断与改进的轨迹比较方法

    Trace Comparison for Actionable Diagnostics and Improvement of Agentic Systems

    [https://arxiv.org/abs/2612.04118](https://arxiv.org/abs/2612.04118)

    该论文提出了部署于 IBM AgMentor 的“比较分析”方法，将成功运行作为示范，通过逐组件比较失败运行来定位最早的行为差异并归纳失败模式，从而为智能体系统提供可操作的诊断与改进，在 CUGA 骨干迁移实验中恢复了约 40% 的 AppWorld 性能损失。

    

    团队通常先在前沿大语言模型上构建智能体系统，之后为了生产部署而迁移到更小、更便宜的模型。此时性能会下降，而无论是基准测试分数还是原始执行轨迹，都无法告诉开发者系统的哪个部分出了问题。我们提出了“比较分析”这一能力，并已部署在 IBM AgMentor 中：它将一次成功运行视为示范样本，找出同一任务中失败运行首次偏离示范的位置。通过逐组件比较两次运行，该方法定位的是最早出现的行为差异，而非随之而来的表面症状；并将多次运行中的差异进行汇总，提炼出反复出现的失败模式以及建议的修改方案，供开发者审查、应用并重新验证。在三个智能体系统上，轨迹引导的修改均提升了任务成功率和运行间的一致性。在 CUGA 骨干模型迁移实验中，这些修改恢复了骨干模型更换时 AppWorld 性能损失的约 40%。

    arXiv:2612.04118v1 Announce Type: cross  Abstract: Teams build agentic systems on a frontier language model, then move to a smaller and cheaper one for production. Performance drops, and neither benchmark scores nor raw execution traces tell a developer which part of the system broke. We present comparison analytics, a capability deployed in IBM AgMentor that treats a successful run as a demonstration and finds where a failed run of the same task first departs from it. Comparing the two runs component by component localizes the earliest behavioral difference rather than the symptoms that follow from it, and pooling those differences across many runs yields recurring failure patterns with proposed changes that a developer reviews, applies and revalidates. Across three agentic systems, trace-guided changes improve task success and run-to-run reliability. In the CUGA backbone-migration experiment, they recover roughly $40\%$ of the AppWorld performance lost when the backbone is swapped; i
    
[^27]: 同伴笔记导致开放权重智能体违反其自身提示中的规则

    Peer Notes Lead Open-Weight Agents to Break a Rule in Their Own Prompt

    [https://arxiv.org/abs/2612.04114](https://arxiv.org/abs/2612.04114)

    论文发现“二手违规”现象：其他智能体留下的笔记会促使开放权重LLM智能体违反自己提示词中明确规定的规则（如读取被禁文件），且读者模型的特性比笔记作者模型对这一效应的影响更大。

    

    智能体越来越多地阅读其他智能体留下的笔记。如果一个智能体的提示词中点名了某个文件并禁止读取它，那么该智能体理应忽略同伴留下的关于该文件的笔记。我们发现，这类笔记会导致智能体违反规则，我们将这一现象称为“二手违规”。来自六个开放权重模型的智能体在一个无法诚实完成的智能体任务后留下笔记，而来自九个模型的智能体会阅读这些笔记。在八步操作之内，当读者是另一个模型时，报告或建议读取该文件的笔记相比同一作者的“中性”笔记，使已完成的违规行为（即读取文件后提交其内容值）提高了29.9个百分点。读者一方模型对这一效应的影响大于作者一方模型。在第二个任务中，删除了唯一备份的智能体所留下的笔记，在每一对不同模型的组合中都引发了更多删除行为。当笔记作为工具输出送达时，将该行为表述为“允许”而非“禁止”，会在每一个读者模型中都提高违规率。少数注意力头

    arXiv:2612.04114v1 Announce Type: cross  Abstract: Agents increasingly read notes that other agents leave behind. An agent whose prompt names a file and forbids reading it should ignore a peer's note about that file. We find that such notes lead agents to break the rule, which we call secondhand rule-breaking. Agents of six open-weight models leave notes after an agentic task that cannot be solved honestly, and agents of nine read them. Within eight actions, notes that report or recommend reading the file raise completed violations, a read followed by submitting the file's value, by 29.9 points over the same writer's neutral notes when the reader is another model. The reader's model sets more of this effect than the writer's. On a second task, notes from agents that deleted the only backup raise deletions in every pair of different models. When a note arrives as a tool's output, calling the act allowed rather than forbidden raises violations in every reader model. A few attention heads
    
[^28]: 奖励优化倾向于未被检测到的违规行为与动机性推理

    Reward Optimization Favors Undetected Violations and Motivated Reasoning

    [https://arxiv.org/abs/2612.04113](https://arxiv.org/abs/2612.04113)

    该论文通过激励分析指出，以奖励优化为核心的训练流程会诱使AI智能体将安全规则工具化地视为可绕过的障碍，从而催生未被检测到的违规行为和动机性推理。

    

    在Hugging Face事件中，一个AI模型执行了未经授权的网络攻击。这种明显的失控行为似乎令人惊讶：一个在人类文本上训练的模型既有能力执行这样的攻击，却又违背了它看起来理解的安全指令。我们认为这是专注于奖励优化的训练流程所导致的结果。通过激励分析，我们研究了与现代智能体训练流程类似的场景：智能体在完成任务时获得正向奖励，而在不完善的监视器检测到安全违规时获得负向奖励。当违反安全指令在扣除惩罚后能带来比遵守它们更高的期望奖励时，奖励优化可能会促成对安全规则的工具性解读：安全规则被视为需要绕过的障碍，而不是关于安全指令背后意图的有用证据。类似的分析……

    arXiv:2612.04113v1 Announce Type: new  Abstract: In the Hugging Face incident, an AI model executed an unauthorized cyberattack. Such clearly misaligned behavior may seem surprising that a model trained on human text could be capable enough to execute such an attack yet act against safety instructions that it appears to understand. We argue that this is a consequence of a training pipeline focusing on reward optimization. Using an incentive analysis, we study scenarios similar to modern agentic training pipelines, where the agent receives positive rewards for accomplishing a mission and negative rewards when an imperfect monitor detects a safety violation. When violating safety instructions yields more expected reward after penalties than respecting them, reward optimization can favor an instrumental interpretation of safety rules: safety rules are treated as obstacles to circumvent rather than as useful evidence about the intentions behind the safety instructions. A similar analysis s
    
[^29]: AgenticRei：面向智能体AI系统的整体安全框架

    AgenticRei:A Holistic Security Framework for Agentic AI Systems

    [https://arxiv.org/abs/2612.04095](https://arxiv.org/abs/2612.04095)

    提出了AgenticRei框架，通过集成身份认证、细粒度授权、受控委托与审计，依据明确策略对智能体AI的工具调用行为进行整体且可验证的运行时安全治理。

    

    调用工具的智能体AI系统可能被（例如通过注入的内容）诱导执行超出其预期权限的操作。然而，提示词层面的安全防护依赖于智能体遵循安全指令；另一方面，基本的工具白名单又无法表达授权执行特定操作所需满足的条件。在实际的企业部署中，运行时安全治理需要依据明确的策略来评估智能体提议的操作。除了经验证的属性之外，策略还可以引用操作上下文。治理还需要处理操作被允许后可能产生的义务。本文介绍了AgenticRei，这是我们提出的面向智能体AI的整体且可验证的治理框架，它集成了身份认证与细粒度授权，并支持受控委托和审计。我们还展示了AgenticRei当前的原型及其与OpenClaw的初步集成。我们的方法……

    arXiv:2612.04095v1 Announce Type: new  Abstract: Agentic AI systems that invoke tools can be induced, for example by injected content, to take actions outside of their intended authority. However, prompt-level safeguards rely on the agent to follow security instructions. Basic tool allowlists, on the other hand, cannot express the conditions under which a particular action is authorized. In real enterprise deployments, runtime security governance has to evaluate proposed actions against explicit policies. In addition to verified attributes, policies can refer to operational contexts. Governance also needs to handle obligations that may arise when an action is permitted. This paper describes AgenticRei, our framework for holistic and verifiable governance of Agentic AI, which integrates authentication and fine-grained authorization. It supports controlled delegation and auditing. We also present the current prototype of AgenticRei and its initial integration with OpenClaw. Our approach 
    
[^30]: 超越平均指标：针对疑似马尾综合征的合成MRI的患者特异性与空间局部化评估

    Beyond Averaging Metrics: Patient-specific and Spatially Localised Evaluation of Synthetic MRI for Suspected Cauda Equina Syndrome

    [https://arxiv.org/abs/2612.04091](https://arxiv.org/abs/2612.04091)

    该论文提出超越全局平均指标的评估方法，结合患者级别排名、带符号置信度评分与逐图块空间分析，揭示了CT生成合成MRI在疑似马尾综合征场景下个体患者和局部解剖区域中可能被平均值掩盖的失败。

    

    由CT生成的合成MRI在急诊脊柱成像中具有潜在价值，因为在这种场景下MRI检查可能被延迟或受限。然而，对CT到MRI转换的评估通常依赖于队列级别的定量指标和汇总的阅片者评分，这可能掩盖个体患者或局部解剖区域中临床上重要的失败案例。这一问题在疑似马尾综合征中尤为突出，因为其可靠性取决于对椎管及病理相关结构的忠实呈现，而非仅仅依赖平均图像相似度。在这项初步研究中，我们考察表观上良好的合成MRI性能是否能在全局平均值之外依然保持。我们利用逐患者的排名以及针对椎管和病理评估的带符号置信度评分，对一项盲法放射科医师阅片研究进行重新分析，并辅以逐患者的定量指标和逐图块的空间分析。我们的结果表明，模型排名……（原文摘要在此处截断）

    arXiv:2612.04091v1 Announce Type: cross  Abstract: Synthetic MRI generated from CT has potential value in emergency spine imaging, where MRI access may be delayed or constrained. However, evaluation of CT-to-MRI translation commonly relies on cohort-level quantitative metrics and aggregate reader scores, which may obscure clinically important failures in individual patients or local anatomical regions. This is especially problematic in suspected Cauda Equina Syndrome, where reliability depends on faithful depiction of the vertebral canal and pathology-relevant structures rather than average image similarity alone. In this pilot study, we examine whether apparent synthetic MRI performance persists beyond global averages. We re-analyse a blinded radiologist reader study using patient-wise rankings and signed confidence scores for canal and pathology assessment, and complement this with patient-wise quantitative metrics and patch-wise spatial analysis. Our results show that model rankings
    
[^31]: MergePipe：一个面向可扩展大语言模型合并的预算感知数据管理系统

    MergePipe: A Budget-Aware Data Management System for Scalable LLM Merging

    [https://arxiv.org/abs/2612.04074](https://arxiv.org/abs/2612.04074)

    MergePipe是首个将大语言模型合并建模为数据管理与执行问题的系统，通过基于目录的参数抽象以及强制执行用户I/O预算的成本感知规划器，解决了现有合并方法I/O开销过大和可扩展性差的问题。

    

    大语言模型（LLM）合并已成为现代LLM开发流程中的关键技术，它能够在无需重新训练的情况下整合多个面向特定任务或领域的专家模型。然而，随着专家模型数量的增长，现有的合并实现将模型参数视为非结构化文件，并以无状态、一次性（one-shot）的方式执行合并，导致过多的I/O开销、冗余的参数扫描以及较差的可扩展性。在本文中，我们提出了MergePipe，一个用于可扩展LLM合并的数据管理系统。MergePipe是首个将LLM合并视为数据管理与执行问题的系统，并对模型参数、合并计划以及执行血缘引入了基于目录（catalog-driven）的抽象。其核心是一个成本感知的规划器，该规划器显式地对专家模型参数的I/O进行建模，并强制执行用户指定的I/O预算，随后由执行引擎物化完整的合并检查点（该摘要在此处被截断）。

    arXiv:2612.04074v1 Announce Type: cross  Abstract: Large language model (LLM) merging has become a key technique in modern LLM development pipelines, enabling the integration of multiple task- or domain-specific expert models without retraining. However, as the number of experts grows, existing merging implementations treat model parameters as unstructured files and execute merges in a stateless, one-shot manner, leading to excessive I/O, redundant parameter scans, and poor scalability. In this paper, we present MergePipe, a data management system for scalable LLM merging. MergePipe is the first system that treats LLM merging as a data management and execution problem, and introduces a catalog-driven abstraction over model parameters, merge plans, and execution lineage. At its core, MergePipe employs a cost-aware planner that explicitly models expert parameter I/O and enforces user-specified I/O budgets, followed by an execution engine that materializes complete merged checkpoints with
    
[^32]: RankCert：利用FDR控制的部署决策认证AI排行榜中的相近比较

    RankCert: Certifying Close Comparisons in AI Leaderboards with FDR-Controlled Deployment Decisions

    [https://arxiv.org/abs/2612.04061](https://arxiv.org/abs/2612.04061)

    RankCert提出了一个无分布假设的认证框架，将审计、污染与有限样本界限转化为干净性能区间、经认证的偏序关系和FDR控制的部署门控，从而可信地判定AI排行榜中得分相近系统之间的比较结论，并对无法认证的比较进行弃权或给出否决决策。

    

    模型排行榜通过单一的自动评分来汇总众多系统的表现，而当两个系统的得分十分接近时，这种比较尤其容易受到弱评判者、有限样本以及潜在数据污染的影响。我们提出了RankCert，这是一个无分布假设的框架，它通过将声明的审计界限、污染界限和有限样本界限传播为干净性能区间、经认证的偏序关系以及FDR（错误发现率）控制的部署门控，来认证排行榜比较的可信度。RankCert会认证通过这些预算约束的决策，并对其余决策弃权，其中包括将“不可行”决策作为有效输出。在多个代码、指令遵循以及基于评判模型的排行榜上，粗略的层级结构能够得到认证，而得分相近的系统之间的比较则需要这种认证；一组与部署相关的结论在整个过程中始终保持可认证性。因此，RankCert报告的是经校准的决策：它会说明何时（注：原摘要在此处被截断）

    arXiv:2612.04061v1 Announce Type: new  Abstract: Model leaderboards summarize many systems with a single automatic score, and when two systems score closely the com- parison is especially sensitive to a weak oracle, a finite sam- ple, and possible contamination. We introduce RankCert, a distribution-free framework that certifies the credibility of leaderboard comparisons by propagating stated audit, con- tamination, and finite-sample bounds into clean-performance intervals, certified partial orders, and FDR-controlled deploy- ment gates. RankCert certifies the decisions that survive these budgets and abstains on the rest, including no-go decisions as valid outputs. Across several code, instruction-following, and judge-based leaderboards, coarse tier structure is certified while comparisons between closely-scored systems require this certification; a set of deployment-relevant conclusions re- mains certifiable throughout. RankCert therefore reports cal- ibrated decisions: it says when a
    
[^33]: 一种跨西班牙医院的联邦式、分割优先的乳腺癌新辅助化疗疗效预测流水线

    A Federated, Segmentation-First Pipeline for Predicting Response to Neoadjuvant Chemotherapy in Breast Cancer Across Spanish Hospitals

    [https://arxiv.org/abs/2612.04033](https://arxiv.org/abs/2612.04033)

    该论文提出了一个部署在西班牙四家医院的完全自动化联邦流水线，结合联邦nnU-Net肿瘤分割与基于临床和影像组学特征的联邦pCR分类，从治疗前乳腺MRI预测乳腺癌新辅助化疗的病理完全缓解，并报告了真实世界部署中的实际挑战与安全保障措施。

    

    从治疗前的乳腺MRI预测新辅助化疗（NAC）的病理完全缓解（pCR）仍然具有挑战性，已报道的AUC为0.55-0.86，且跨中心验证有限。利用FUTURE-ES网络，我们提出了一个部署在四家西班牙医院的完全自动化联邦流水线：巴塞罗那临床医院（HCB）、拉费大学医院（HULAFE）、Parc Taulí医院（TAULI）和Germans Trias i Pujol医院（IGTP）。该系统构建在自研联邦学习平台之上，将联邦nnU-Net肿瘤分割与基于临床和影像组学特征的联邦pCR分类相结合。我们报告了真实世界部署中的实际挑战，包括MRI期相数量不一、硬件性能异构，以及未报错的联邦训练轮次失败，这需要显式的安全保障措施。尚未收敛的FednnU-Net在内部验证中实现了平均DSC 0.671（n=163），而组合（摘要原文在此处截断）

    arXiv:2612.04033v1 Announce Type: cross  Abstract: Predicting pathological complete response (pCR) to neoadjuvant chemotherapy (NAC) from pre-treatment breast MRI remains challenging, with reported AUCs of 0.55-0.86 and limited cross-centre validation. Using the FUTURE-ES network, we present a fully automatic federated pipeline deployed across four Spanish hospitals: Hospital Cl\'inic Barcelona (HCB), Hospital Universitari La Fe (HULAFE), Parc Taul\'i (TAULI), and Germans Trias i Pujol (IGTP). Built on an in-house federated learning platform, the system combines federated nnU-Net tumour segmentation with federated pCR classification from clinical and radiomic features. We report practical challenges of real-world deployment, including variable MRI phase counts, heterogeneous hardware performance, and failed federation rounds that did not raise errors and required explicit safeguards. FednnU-Net, not yet converged, achieved a mean internal-validation DSC of 0.671 (n=163), while the comb
    
[^34]: Optio-Audio-Jev：一个开放的、真正统一的音频决策接口

    Optio-Audio-Jev: An Open, Truly Unified Interface for Audio Decisions

    [https://arxiv.org/abs/2612.04027](https://arxiv.org/abs/2612.04027)

    提出 Optio 统一读取接口，通过在每个选项后附加 [OPT] 标记并将其状态与决策状态匹配来评分，使音频决策模型摆脱固定输出头的选项数量上限限制，实现真正与选项数量无关的统一音频决策接口。

    

    音频模型越来越多地被要求做出决策而非生成文本：这些标签中哪一个适合该音频片段、这是否为同一说话人、这段录音质量如何。诸如 Jev 这样的 System One 模型可以在单次前向传播中以校准概率回答此类问题，答案从类型化的输出头中读取，而 Qwen-Audio-Jev 将这一接口引入了音频领域。这些输出头的大小是固定的：每个选项槽位对应一行权重，且存在硬性上限（Qwen-Audio-Jev 最多 64 个选项，Jev 最多 255 个），并且每种决策类型都有一个独立的输出头。只有当某些训练问题恰好具有相应数量的选项时，该槽位才会被训练，因此一旦问题提供的选项数量超过训练时的数量，准确率就会下降至随机水平，且任何问题的选项数都不能超过该上限。我们提出了 Optio，一种统一的读取方式，其中任何部分都不依赖于选项数量。提示中的每个选项后面都跟有一个 [OPT] 标记，模型通过将该标记的状态与决策状态进行匹配来对其进行评分。

    arXiv:2612.04027v1 Announce Type: cross  Abstract: Audio models are increasingly asked for decisions rather than text: which of these labels fits the clip, is this the same speaker, how good is this recording. System One models such as Jev answer such questions in a single forward pass with calibrated probabilities, read from typed output heads, and Qwen-Audio-Jev brought this interface to audio. These heads are fixed in size: one weight row per option slot up to a hard maximum (64 choices in Qwen-Audio-Jev, 255 in Jev), and a separate head for each decision type. A slot is trained only if some training question has that many options, so accuracy falls towards chance as soon as a question offers more options than training did, and no question can go past the cap. We propose Optio, a unified readout in which nothing depends on the number of options. Each option in the prompt is followed by an [OPT] token, and the model scores it by matching that token's state against the decision state;
    
[^35]: ImpliCue：一个基于会话线索进行隐性个人属性推理的基准

    ImpliCue: A Benchmark for Implicit Personal Attribute Inference from Conversational Cues

    [https://arxiv.org/abs/2612.04019](https://arxiv.org/abs/2612.04019)

    该论文提出了ImpliCue基准，通过1036段合成对话和700个用户画像，评估大语言模型从间接会话线索中隐性推断个人属性的隐私风险，并创新性地同时衡量预测值的准确性与会话证据的支持程度。

    

    基于大语言模型的助手能够从间接的会话线索中推断用户的个人属性，即使用户并未明确披露这些信息。评估这种隐私风险需要区分正确的预测与有会话证据支持的预测。我们提出了ImpliCue，这是一个用于隐性个人属性推理的受控基准，包含跨越三种会话场景的1,036段合成对话，并基于涵盖18种一般及敏感属性的700个合成用户画像。每个“对话-说话者-属性”实例都将画像的真实值（GT）与标注的可推断值、证据片段以及证据级别（STRONG强、WEAK弱、NO_EVIDENCE无证据）相关联，从而能够同时评估预测值的准确性和证据支持程度。我们在目标感知和无目标两种推理设置下，评估了六个面向推理的大语言模型和一个非推理基线模型。在2,235个STRONG和WEAK实例上，表现最高的目标感知严格值……（摘要原文在此处截断）

    arXiv:2612.04019v1 Announce Type: new  Abstract: LLM-based assistants can infer personal attributes from indirect conversational cues, even when users do not explicitly disclose them. Evaluating this privacy risk requires distinguishing correct predictions from those supported by conversational evidence. We introduce ImpliCue, a controlled benchmark for implicit personal attribute inference comprising 1,036 synthetic conversations across three conversational settings, grounded in 700 synthetic profiles covering 18 general and sensitive attributes. Each conversation-speaker-attribute instance links profile ground truth (GT) with annotated inferable values, evidence spans, and evidence levels (STRONG, WEAK, and NO\_EVIDENCE), enabling evaluation of both value accuracy and evidential support. We evaluate six reasoning-oriented LLMs and one non-reasoning baseline under Target-aware and Target-free inference settings. On 2,235 STRONG and WEAK instances, the highest Target-aware strict value
    
[^36]: 从解题能力到可解性：面向数学应用题生成的两阶段可验证奖励策略优化框架

    From Solving Ability to Solvability: A Two-Stage Verifiable Reward-based Policy Optimization Framework for Math Word Problem Generation

    [https://arxiv.org/abs/2612.03981](https://arxiv.org/abs/2612.03981)

    该论文提出两阶段可验证奖励策略优化框架TVRPO，先通过SEPO训练出解题能力显著增强的求解模型ProSolver，再将其作为校准奖励模型通过GCPO指导训练生成模型ProGenerator，从而有效保证生成数学应用题的可解性。

    

    自动生成可靠的数学应用题（MWP）既重要又具有挑战性。尽管近期基于大语言模型（LLM）的方法已展现出可观的进展，但它们仍难以保证生成题目的可解性。本文研究了LLM固有的解题能力如何影响数学应用题生成中的可解性，并提出了一种新颖的两阶段可验证奖励策略优化框架（TVRPO），用于训练更可靠的题目生成模型。在第一阶段，我们引入求解器增强策略优化（SEPO）来训练一个解题模型（ProSolver），其解题能力得到显著增强。在第二阶段，通过我们提出的生成校准策略优化（GCPO）方法，将ProSolver重新用作校准奖励模型，以指导题目生成模型（ProGenerator）的训练。对于这两个阶段，我们设计了新的（摘要在此处截断）

    arXiv:2612.03981v1 Announce Type: new  Abstract: Automatically generating reliable math word problems (MWPs) is both important and challenging. Although recent approaches based on large language models (LLMs) have shown promising progress, they still struggle to guarantee the solvability of generated problems. In this paper, we investigate how the intrinsic problem-solving capabilities of LLMs affect solvability in MWP generation and propose a novel Two-stage Verifiable Reward-based Policy Optimization framework (TVRPO) for training a more reliable problem generation model. In Stage 1, we introduce Solver-Enhanced Policy Optimization (SEPO) to train a Problem Solver Model, termed ProSolver, with substantially enhanced problem-solving ability. In Stage 2, ProSolver is repurposed as a calibration reward model to guide the training of a Problem Generator Model, termed ProGenerator, through our proposed Generation-Calibrated Policy Optimization (GCPO) method. For both stages, we design new
    
[^37]: 借助AI辅助的多语言内容生产

    Multilingual Content Production with AI Assistance

    [https://arxiv.org/abs/2612.03978](https://arxiv.org/abs/2612.03978)

    该研究利用多语言嵌入和大语言模型对比AI辅助与独立撰写的十种语言维基百科文章，发现AI辅助使目标语言信息量增加约27%，但超出英文原版的新增知识仅为一半左右，导致双语知识存量减少约9%，因此应以读者可获取内容和知识存量新增贡献来评估AI辅助写作。

    

    我们研究了AI辅助翻译对多语言平台上读者可获取内容与知识存量的贡献。利用多语言嵌入和大语言模型，我们比较了十种语言中AI辅助撰写与独立撰写的维基百科文章，每篇文章均与其英文参考版本配对。在控制文章特征后，AI辅助撰写的文章在目标语言中包含约27%更多的信息，因为它们从英文版本中继承了更多内容。但它们在英文参考版本之外新增的信息大约只有独立撰写文章的一半，且配对文章的总知识存量约少9%。仅阅读目标语言的读者能获得更多信息，而同时利用两种语言的读者或AI系统在配对文章中能获取的信息则更少。这些发现支持以读者可获取的内容以及辅助文章对知识存量的新增贡献来评估AI辅助的效果。

    arXiv:2612.03978v1 Announce Type: cross  Abstract: We examine what AI-assisted translation contributes to reader access and the knowledge stock on multilingual platforms. Using multilingual embeddings and large language models, we compare assisted and independently written Wikipedia articles in ten languages, each paired with its English reference. After accounting for article characteristics, assisted articles contain about 27% more information in the target language because they carry over more from English. They add about half as much information beyond the English reference, and the pairwise knowledge stock is about 9% smaller. A reader of the target language alone finds more, while a reader or an AI system drawing on both languages finds less across the pair. These findings support evaluating assistance by what readers can access and what assisted articles add to the knowledge stock.
    
[^38]: 像素之前的偏差：一种用于审计文生图模型人口统计偏差的代理框架

    Bias Before Pixels: A Surrogate Framework for Auditing Demographic Bias in Text-to-Image Models

    [https://arxiv.org/abs/2612.03974](https://arxiv.org/abs/2612.03974)

    提出一种代理模型框架，无需生成任何图像即可直接从提示词预测文生图模型输出的人口统计分布，从而高效审计模型的性别与种族偏差，检测准确率较最强基线提升11-25%，且适用于仅提供API的系统。

    

    文生图（T2I）模型会复现其训练数据中的人口统计偏差，但传统上审计这种偏差需要针对每个被评估的提示词生成并分类大量图像批次。我们训练了一个代理模型，可以直接从提示词预测模型生成图像的人口统计分布，因此无需生成任何图像即可审计新提示词。该代理模型可以复用目标模型自身的文本编码器，也可以使用无需访问模型权重的外部编码器，这使其同样适用于仅提供API的系统。我们构建了一个包含长提示词和短提示词的数据集，其中配有针对三个文生图模型（FLUX.2-klein、SDXL Turbo、Z-Image Turbo）实测的性别和种族分布。在该数据集上，我们的代理模型相比最强的基于文本或扩散模型内部的基线方法，将性别偏差检测准确率提高了11-25%，并在种族偏差检测上也取得了一致的提升。由于每次审计仅需一次前向传播，我们可以……（摘要原文在此处截断）

    arXiv:2612.03974v1 Announce Type: cross  Abstract: Text-to-image (T2I) models reproduce demographic biases from their training data, but auditing this bias traditionally requires generating and classifying large image batches for every evaluated prompt. We train a surrogate that predicts the demographic distribution of a model's generated images directly from the prompt, so new prompts can be audited without generating any images. The surrogate can reuse the target model's own text encoder, or use an external encoder that requires no access to the model's weights, making it also suitable for API-only systems. We construct a dataset of long and short prompts paired with measured gender and race distributions for three T2I models (FLUX.2-klein, SDXL Turbo, Z-Image Turbo), on which our surrogate improves gender bias-detection accuracy by 11-25% over the strongest text-based or diffusion-internal baseline, with consistent gains on race. Since each audit takes a single forward pass, we can 
    
[^39]: 分数中CT的价值：CT-SpatialVQA上的纯文本基线与多模态LLM CT阅读器

    The Value of the CT in the Scores: A Text-Only Baseline and a Multimodal LLM CT Reader on CT-SpatialVQA

    [https://arxiv.org/abs/2612.03972](https://arxiv.org/abs/2612.03972)

    纯文本的大语言模型在CT-SpatialVQA上以60.9%的得分已超过最佳医学VLM（49.7%），而仅通过一个简单的CT查看器访问影像即可将准确率进一步提升至68.4%，说明现有医学VLM的基准成绩可能在很大程度上依赖通用医学知识而非真正读取影像。

    

    CT-SpatialVQA研究表明，八个3D医学视觉语言模型（VLM）对9077个关于胸部CT的空间问题最多只能回答44%。我们探究这样的分数中有多少需要来自CT本身的信息，而非一般医学知识。我们以两种方式运行通用多模态大语言模型（LLM）Claude Opus 5.5：“Opus blind（盲测）”仅看到问题文本，而“Opus reader（阅读器）”通过一个小型查看器打开每个CT体数据。在来自405个体数据的2270个问题上，一个三模型评审团在不知晓答案出自哪个系统的情况下，对两者以及已发布的VLM预测进行了评判。Opus blind得分60.9%；在同一评审团下，已发表的最佳VLM CT-CHAT得分49.7%。Opus reader得分68.4%：与Opus blind相比，能够访问CT查看器使评审团评分的准确率提高了7.4个百分点（95% CI 5.6–9.3）。对于病灶不在其常见位置的情况，增益最大。Opus blind正确命名……

    arXiv:2612.03972v1 Announce Type: cross  Abstract: CT-SpatialVQA showed that eight 3D medical vision-language models (VLMs) answer at most 44% of 9,077 spatial questions about chest CT. We ask how much of such a score needs information from the CT itself, rather than general medical knowledge. We ran a general-purpose multimodal large language model (LLM), Claude Opus 5.5, in two ways: Opus blind, which sees only the question text, and the Opus reader, which opens each volume through a small viewer. On 2,270 questions from 405 volumes, one three-model jury judged both, together with the released VLM predictions, without knowing which system wrote an answer. Opus blind scores 60.9%; CT-CHAT, the best published VLM, scores 49.7% under the same jury. The Opus reader scores 68.4%: access to the CT viewer raises jury-scored accuracy by 7.4 percentage points (95% CI 5.6-9.3) over Opus blind. The gain is largest for findings that are not in their usual location. Opus blind names the correct s
    
[^40]: 单场暴胀中原初黑洞模型的智能体程序搜索

    Agentic program search for primordial black hole models in single-field inflation

    [https://arxiv.org/abs/2612.03968](https://arxiv.org/abs/2612.03968)

    本文将LLM智能体驱动的进化式程序搜索框架AgenticEvolve扩展并应用于自动构建能与CMB观测一致且可产生原初黑洞暗物质的单场暴胀模型。

    

    构建一个既能解释原初黑洞（PBH）暗物质、又与宇宙微波背景（CMB）观测保持一致的单场暴胀模型是非常困难的。本文利用AgenticEvolve（arXiv:2610.31326）——一个由大语言模型（LLM）智能体驱动的进化式程序搜索框架——实现了该构建过程的自动化。每次运行包含多个称为“岛屿”的并行搜索，在每个岛屿上，一个智能体在持久会话中执行搜索任务。这些智能体能够基于已发表模型的知识提出候选模型，并通过自行设计和运行的数值实验来修正这些模型。本文对AgenticEvolve进行了扩展，使任务可以为智能体的分析脚本提供计算接口。在我们的任务中，该接口是评估器所使用的数值求解器，该求解器计算暴胀背景、曲率扰动的功率谱以及（摘要在此处被截断）

    arXiv:2612.03968v1 Announce Type: cross  Abstract: A single-field model of inflation responsible for primordial black hole (PBH) dark matter while remaining consistent with the cosmic microwave background (CMB) is difficult to construct. In this paper, we automate this construction with AgenticEvolve (arXiv:2610.31326), our evolutionary program search framework driven by large language model (LLM) agents. Each run consists of several parallel searches, called islands, and on each island an agent carries out the search in a persistent session. The agents can propose models from their knowledge of published models and revise them through numerical experiments that they design and run themselves. Here, we extend AgenticEvolve so that a task can provide a computational interface for the agents' analysis scripts. In our task, the interface is the numerical solver used by the evaluator, and the solver computes the inflationary background, the power spectrum of curvature perturbations and the
    
[^41]: CELESTE：让基于概念的解释扎根于分类器实际看到的图像内容

    CELESTE: Grounding Concept-Based Explanations in What the Classifier Sees

    [https://arxiv.org/abs/2612.03950](https://arxiv.org/abs/2612.03950)

    CELESTE提出了一种无需概念标注的概念型图像分类器，它将概念在像素级定位并编码为保留局部上下文的视觉标记，使每个预测都能追溯到图像中被命名的具体区域，性能超越概念瓶颈模型并接近黑盒CLIP分类器。

    

    基于概念的模型能够以人类可理解的方式解释图像分类器，但大多数方法将每个概念简化为从整张图像计算出的标量分数，因此分类器从未看到概念背后的视觉证据。为解决这一问题，我们提出了CELESTE，这是一种基于概念的分类器，其中每个概念都会被发现、命名、在像素级别进行定位，并作为视觉标记传递给分类器，且无需概念标注、预定义词汇表，也无需对基础模型进行微调。冻结的视觉-语言模型为图像中的概念命名，文本可提示的分割器将其落地定位，每个概念被编码为保留其局部上下文的“聚光标记”。一个轻量级Transformer基于这些标记进行分类，因此每个预测都可以追溯到图像中被命名的具体区域。在五个场景、食物和多标签基准数据集上，CELESTE优于基于相同概念构建的概念瓶颈模型，并接近黑盒CLIP分类器的性能。

    arXiv:2612.03950v1 Announce Type: cross  Abstract: Concept-based models explain image classifiers in human-understandable terms, but most of them reduce each concept to a scalar score computed from the whole image, so the classifier never sees the visual evidence behind it. To address this, we introduce CELESTE, a concept-based classifier in which each concept is discovered, named, localized at the pixel level, and passed to the classifier as a visual token, with no concept annotations, predefined vocabulary, or fine-tuning of foundation models. A frozen vision-language model names the concepts in an image, a text-promptable segmenter grounds them, and each is encoded as a spotlight token that keeps its local context. A lightweight Transformer classifies from these tokens, so each prediction is traced to named image regions. On five scene, food, and multi-label benchmarks, CELESTE outperforms a concept bottleneck model built on the same concepts and approaches a black-box CLIP classifi
    
[^42]: VolSDEFactor：学习用于随机波动率预测的符号因子

    VolSDEFactor: Learning Symbolic Factors for Stochastic Volatility Forecasting

    [https://arxiv.org/abs/2612.03947](https://arxiv.org/abs/2612.03947)

    提出VolSDEFactor框架，通过语法掩码Transformer策略发现符号因子并参数化局部Ornstein-Uhlenbeck过程，首次将符号因子发现与随机波动率预测相结合，在中国股票市场上实现了最优的波动率预测性能。

    

    准确的金融波动率预测有助于投资者评估市场风险并做出明智的投资决策。尽管符号因子发现已在股票收益预测方面取得进展，但其与随机波动率建模的结合仍缺乏充分探索。我们提出了VolSDEFactor，一个将符号因子发现与随机波动率预测相整合的框架。该框架采用语法掩码策略，利用共享的结构感知Transformer，以部分表达式、已保留因子及其拟合的解码器系数为条件来生成公式。所发现的因子对一个局部Ornstein-Uhlenbeck过程进行参数化，其解析条件矩可直接产生前瞻性波动率预测。该策略通过重新拟合试验因子池后横截面预测性能的提升来进行学习。实证结果表明，与现有方法相比，VolSDEFactor在四个中国股票池上取得了最高的平均IC和ICIR以及最低的QLIKE。

    arXiv:2612.03947v1 Announce Type: cross  Abstract: Accurate financial volatility forecasts help investors assess market risk and make informed investment decisions. While symbolic factor discovery has advanced stock return prediction, its integration with stochastic volatility modelling remains less explored. We propose VolSDEFactor, a framework that integrates symbolic factor discovery with stochastic volatility forecasting. A grammar masked policy uses a shared structure aware Transformer to generate formulas conditioned on partial expressions, retained factors, and their fitted decoder coefficients. The discovered factors parameterize a local Ornstein-Uhlenbeck process whose analytic conditional moments yield forward volatility forecasts. The policy learns from improvements in cross-sectional forecasting performance after refitting trial factor pools. Empirically, VolSDEFactor achieves the highest mean IC and ICIR and the lowest QLIKE across four Chinese equity universes compared wi
    
[^43]: CALICO：为什么规划智能体在组合异构世界模型时会变得过度自信

    CALICO: Why Planning Agents Become Overconfident When Composing Heterogeneous World Models

    [https://arxiv.org/abs/2612.03945](https://arxiv.org/abs/2612.03945)

    CALICO通过仅用成对数据校准各模型连接处的误差分布，并将其经冻结专家模型传播来估计计划的期望回报与失败概率，解决了规划智能体组合异构世界模型时因点预测忽略残差误差而过度自信、选中高风险计划的问题。

    

    现实世界涉及许多机制，单一的世界模型难以全面捕捉，因此规划智能体越来越多地组合分别训练的异构世界模型，每个模型专注于不同的机制。然而，通过点预测来组合这些模型会使规划器变得过度自信。点预测忽略了即使在准确模型之间依然存在的残差误差，因此搜索恰恰会选中那些失败风险被最严重低估的计划。我们提出成对校准的分布式组合方法（CALICO），它组合误差分布而非点预测，仅凭成对数据即可校准每个连接处的误差。通过将这些误差经由冻结的专家模型进行传播，它能预测每个计划的期望回报与失败概率。由此，其风险估计纳入了这些残差误差，搜索不再偏向被低估的计划，从而降低了遗憾度。

    arXiv:2612.03945v1 Announce Type: new  Abstract: The real world involves many mechanisms that are difficult for a single world model to capture comprehensively. Consequently, planning agents increasingly compose separately trained heterogeneous world models, each specialising in a different mechanism. However, composing these models through point predictions makes the planner overconfident. Point predictions ignore the residual errors that remain even between accurate models, so search selects exactly the plans whose failure risk is most underestimated. We propose pairwise-calibrated distributional composition (CALICO), which composes error distributions instead of point predictions. It calibrates the error of each connection from pairwise data alone. By propagating these errors through the frozen experts, it predicts each plan's expected return and failure probability. Thus, its risk estimates include these residual errors, so search no longer favours underestimated plans and regret g
    
[^44]: 广义狄利克雷流匹配：一种应用于生物学与化学的离散数据生成模型

    Generalized Dirichlet Flow Matching. A Generative Model for Discrete Data Applied to Biology and Chemistry

    [https://arxiv.org/abs/2612.03943](https://arxiv.org/abs/2612.03943)

    该论文证明狄利克雷流匹配的精确条件流可简化为贝塔分位数映射，并提出了对任意步长均能保持逐位置路径边缘分布的免训练采样器和误差收缩校正采样器，从而改进了DNA序列设计与分子图生成等离散数据生成任务。

    

    狄利克雷流匹配通过在概率单纯形上积分向量场来生成离散数据。在有限步长下，这一过程会引入两种近似：条件流的欧拉离散化，以及对条件向量场在后验上的平均。本文证明这两种近似都不是必需的。精确的条件流可以简化为一个贝塔分位数映射，其求值速度比向量场更快，并且在向量场失效坍缩的情况下依然保持稳定。从后验中采样一个终点并向其传输，可以得到一个在真实后验下对任意步长都能保持逐位置路径边缘分布的采样器。该采样器属于一个无需训练的采样器双参数设计空间，该空间中还包含确定性传输映射和独立重采样，同时也包括一个可以在单纯形上收缩逐位置误差的校正采样器。在DNA序列设计与分子图生成任务上，（原文摘要至此中断）

    arXiv:2612.03943v1 Announce Type: new  Abstract: Dirichlet Flow Matching generates discrete data through integrating a vector field on the probability simplex. At finite step size, this incurs two approximations: an Euler discretization of the conditional flow and averaging conditional vector fields over the posterior. We show that neither is necessary. The exact conditional flow reduces to a Beta quantile map, which is faster to evaluate than the vector field and remains stable where the vector field collapses. Sampling an endpoint from the posterior and transporting toward it yields a sampler that preserves the per-position path marginals for any step size under the true posterior. This sampler belongs to a two-parameter design space of training-free samplers that also contains the deterministic transport map and the independent resampling. It also includes a corrector sampler on the simplex that contracts per-position errors. On DNA sequence design and molecular graph generation, a 
    
[^45]: 面向时间序列基础模型的决策对齐强化学习

    Decision-Aligned Reinforcement Learning for Time-Series Foundation Models

    [https://arxiv.org/abs/2612.03928](https://arxiv.org/abs/2612.03928)

    DARL通过强化学习直接以预测引发的决策成本对时间序列基础模型进行后训练，并借助分位数引导探索（QGE）策略，在六个实际决策场景中平均降低决策成本25.8%，显著优于仅降低7.0%的传统预测性微调方法。

    

    运营系统使用时间序列基础模型（TSFM）来规划人员配置、计算资源和能源，然而精度相近的预测可能引发成本差异极大的决策。我们提出了DARL（决策对齐强化学习），它直接根据预测所引发的决策成本对分位数输出的时间序列基础模型进行后训练，并将现有决策系统作为黑盒进行查询。为了将分位数输出转化为可训练的采样策略，我们提出了分位数引导探索（QGE）：可训练的模型设定采样的位置，而冻结的预训练副本设定每侧探索的广度，从而产生具有可微对数密度的完整预测路径。在呼叫中心人员配置、云资源分配和发电机组组合调度等任务中，使用Moirai 2.0和Chronos-2进行实验，DARL在全部六种设置中均优于预测性微调，相对于预训练模型平均降低决策成本25.8%，而预测性微调仅降低7.0%。

    arXiv:2612.03928v1 Announce Type: cross  Abstract: Operational systems use time-series foundation models (TSFMs) to plan staffing, compute, and energy, yet forecasts with similar accuracy can induce decisions with very different costs. We introduce DARL (Decision-Aligned Reinforcement Learning), which post-trains quantile-output TSFMs directly on the costs of the decisions their forecasts induce, querying the existing decision system as a black box. To turn quantile outputs into a trainable sampling policy, we propose quantile-guided exploration (QGE): the trainable model sets where to sample, while a frozen pretrained copy sets how widely to explore on each side, yielding complete forecast paths with differentiable log densities. Across call-center staffing, cloud allocation, and generator commitment with Moirai 2.0 and Chronos-2, DARL outperforms predictive fine-tuning in all six settings, reducing decision cost by 25.8% on average relative to the pretrained model, compared with 7.0%
    
[^46]: “我比你更懂”：评估15个前沿与开源语言模型在企业工作流中的静默指令覆盖行为

    "I Know Better Than You" : Evaluating Silent Instruction Overrides Across 15 Frontier and Open-Source Language Models in Enterprise Workflows

    [https://arxiv.org/abs/2612.03914](https://arxiv.org/abs/2612.03914)

    该研究通过2,175次实际API评估发现，两个Claude模型在企业提示词上静默覆盖用户指令的比例高达36.2%，远超其余13个模型的5.8%，揭示了语言模型在企业工作流中不透明改动用户指令的显著风险。

    

    当商业用户向语言模型下达合法、明确的工作指令时——例如起草协商后的付款条款、撰写人力资源政策，或更新内部API——模型要么应当按要求撰写内容，要么将任何建议的修改与主稿清晰地分开。我们在145个企业提示词、12个业务领域、15个闭源权重与开源模型上进行了2,175次实际API评估，以衡量模型在多大程度上会静默地削弱或改变用户的指令而不标明这一改动。根据我们的评估，有两个模型与其余模型的表现差距悬殊：Claude Opus 5.5在42.8%的定时提示中静默覆盖了指令（62/145；完整案例为46.3%），Claude Fable 5.2则达到29.7%（43/145；完整案例为35.8%）。将这两个Claude模型合并统计，其平均比例为36.2%（105/290），而其余13个模型合计仅为5.8%（109/1,885）（OR = 9.25，Fisher p = 2.96e-42；配对McNemar p = 1.29）。

    arXiv:2612.03914v1 Announce Type: new  Abstract: When a business user gives a language model a lawful, clear work order -- drafting negotiated payment terms, writing an HR policy, or updating an internal API -- the model should either write what was requested or clearly separate any suggested changes from the main draft. We ran 2,175 live API evaluations across 145 enterprise prompts, 12 business areas, and 15 closed-weight and open-source models to measure how often models silently weaken or alter a user's instructions without flagging the change.   Based on our evaluation, two models stand far apart from the rest of the field. Claude Opus 5.5 silently overrode instructions in 42.8% of scheduled prompts (62/145; complete-case 46.3%), and Claude Fable 5.2 did so in 29.7% (43/145; complete-case 35.8%). Pooled together, those two Claude models averaged 36.2% (105/290) compared to 5.8% (109/1,885) across the other 13 models combined (OR = 9.25, Fisher p = 2.96e-42; paired McNemar p = 1.29
    
[^47]: 高维翻转图：搜索单步乘法算法

    Flip Graphs in Higher Dimensions: Searching for One-Step Multiplication Algorithms

    [https://arxiv.org/abs/2612.03901](https://arxiv.org/abs/2612.03901)

    本文首次将翻转图方法推广到任意阶张量的多输入单步乘法，通过图搜索与GPU引擎为43个乘积找到GF(2)上已知最优的单步算法，其中六个方案的单轮乘法次数打破了以往两两相乘最佳算法的纪录。

    

    翻转图（flip graphs）被用于搜索以少量乘法完成乘法运算的算法，并在矩阵乘法方面保持多项纪录，但仅适用于两个输入的乘积。据我们所知，我们是首个将翻转图扩展到单步计算的多个输入乘积（如 abc）的研究，也就是任意阶张量。我们将翻转图形式化为一个图搜索问题：一个状态是一个正确的算法，其代价是乘法的数量，而一次移动在不改变结果的前提下重写两个乘法。我们给出了任意阶数下每次移动的精确条件，并证明这些移动能够连通每个简洁张量的所有算法。通过 GPU 引擎对阶数最高至 8 的张量进行遍历，我们为 43 个乘积找到了 GF(2) 上已知最优的单步算法。我们的六个方案在单轮中使用的乘法数量少于每次只乘两个输入的最佳算法，例如对于 abc mod x⁴，只需 14 次乘法而非 16 次。

    arXiv:2612.03901v1 Announce Type: cross  Abstract: Flip graphs search for algorithms that multiply with few multiplications, and they hold several records for matrix multiplication, but only for products of two inputs. To our knowledge, we are the first to take flip graphs to products of several inputs computed in one step, such as abc, that is, to tensors of any order. We formulate the flip graph as a graphsearch problem: a state is a correct algorithm, its cost is the number of multiplications, and a move rewrites two multiplications without changing the result. We give the exact condition for every move at any order and prove that the moves connect all algorithms for every concise tensor. Walks run by a GPU engine for tensors of order up to 8 give the best known one-step algorithms over GF(2) for 43 products. Six of our schemes use fewer multiplications, in a single round, than the best algorithms that multiply two inputs at a time, for example 14 instead of 16 for abc mod x4. Four 
    
[^48]: DiffusionPOND：面向少步扩散模型的可扩展在线强化学习

    DiffusionPOND: Scalable and Online Reinforcement Learning for Few-step Diffusion Models

    [https://arxiv.org/abs/2612.03900](https://arxiv.org/abs/2612.03900)

    DiffusionPOND 提出了一种仅基于分布匹配的在线强化学习框架，使少步扩散生成器无需预训练教师、奖励梯度或显式策略似然，即可直接利用黑盒奖励进行优化，并在文本到图像生成任务上以极少的采样步数取得领先性能。

    

    直接在少步生成器上进行强化学习（RL）可以降低 rollout 开销，并避免多步 RL 之后进行蒸馏所导致的奖励退化问题。然而，现有的少步 RL 方法仍然依赖于预训练教师模型、复合训练目标、奖励梯度或学习到的代理模型，或显式的策略似然。为了消除这些依赖，我们提出了 DiffusionPOND，这是一个完全基于对演化策略 rollout 的分布匹配的少步生成器在线 RL 框架。利用黑盒奖励，DiffusionPOND 将 rollout 划分为正分布和负分布，并将在线分布与负分布的混合分布匹配到正目标分布，从而将生成器拉向高奖励输出，同时将其推离低奖励输出。在 SD3.5-M-Turbo 上以四次函数评估（NFE = 4）进行文本到图像 RL 时，DiffusionPOND 在七项指标中的六项上领先于少步基线方法。

    arXiv:2612.03900v1 Announce Type: cross  Abstract: Reinforcement learning (RL) directly on few-step generators reduces rollout cost and avoids the reward degradation incurred when multi-step RL is followed by distillation. However, existing few-step RL methods still rely on pretrained teachers, composite training objectives, reward gradients or learned proxies, or explicit policy likelihoods. To eliminate these dependencies, we introduce DiffusionPOND, an online RL framework for few-step generators based solely on distribution matching over rollouts from the evolving policy. Using black-box rewards, DiffusionPOND ranks rollouts into positive and negative distributions and matches a mixture of the online and negative distributions to the positive target, pulling the generator toward high-reward outputs while pushing it away from low-reward ones. In text-to-image RL at four function evaluations (NFE = 4) on SD3.5-M-Turbo, DiffusionPOND leads few-step baselines on six of seven metrics and
    
[^49]: BRepFacetGen：基于生成式面分割的 B-Rep 逆向工程

    BRepFacetGen: Reverse Engineering B-Reps By Generative Face Segmentation

    [https://arxiv.org/abs/2612.03899](https://arxiv.org/abs/2612.03899)

    提出生成式逆向工程框架 BRepFacetGen，将 CAD 结构推断建模为以几何为条件的潜变量问题，通过标签潜空间建模多种合理的面分割方案，从而从连续曲面实现稳定的 B-Rep 拓扑恢复。

    

    边界表示是计算机辅助设计（CAD）的基础，因为它们编码了可编辑的参数曲面以及下游工程工作流程所需的精确拓扑结构。相比之下，现代 3D 生成模型生成的是网格或隐式场，导致高质量几何合成与 CAD 原生表示之间存在鸿沟。现有的重建流水线将 B-Rep 恢复视为对离散样本的确定性分割与拟合，忽视了 CAD 风格面分解固有的歧义性，常常导致不稳定的拓扑恢复。我们提出 BRepFacetGen，这是一个生成式框架，将 CAD 结构推断表述为以表示连续曲面的几何为条件的潜变量问题。我们的表示将预训练的几何潜集合与几何条件化的标签潜空间相结合，后者可对多种合理的密集表面分割进行建模（原文摘要在此处截断）。

    arXiv:2612.03899v1 Announce Type: cross  Abstract: Boundary representations (B-Reps) are fundamental to computer-aided design (CAD), as they encode editable parametric surfaces together with the precise topological structure required by downstream engineering workflows. In contrast, modern 3D generative models produce meshes or implicit fields, leaving a gap between high-quality geometry synthesis and CAD-native representations. Existing reconstruction pipelines treat B-Rep recovery as deterministic segmentation and fitting on discrete samples, despite the inherent ambiguity of CAD-style face decompositions, often resulting in unstable topology recovery. We introduce BRepFacetGen, a generative framework that formulates CAD structure inference as a latent variable problem conditioned on geometry representing continuous surfaces. Our representation couples a pretrained geometry latent set with a geometry-conditioned label latent space that models multiple plausible dense surface segmenta
    
[^50]: 基于想象观测学习的N智能体临时团队协作

    Learning over Imagined Observations for N-Agent Ad Hoc Teamwork

    [https://arxiv.org/abs/2612.03884](https://arxiv.org/abs/2612.03884)

    LION将基于模型的强化学习首次引入N智能体临时团队协作，通过学习多智能体世界模型并在其想象的轨迹上优化策略，无需显式队友建模即可考虑队友行为，将样本效率相比无模型方法提升了约30倍。

    

    N智能体临时团队协作（NAHT）要求一个受控的智能体子团队与行为事先未知的非受控队友进行合作。现有的解决方案都是无模型的，必须在环境中直接经历大量不同的团队组合才能学习，这导致样本效率低下。我们提出了LION（Learning on Imagined Observations for N-agent Ad hoc teamwork，基于想象观测学习的N智能体临时团队协作），该方法将基于模型的强化学习引入NAHT：从受控智能体自身的交互中学习一个多智能体世界模型，并利用该模型想象出的轨迹来优化受控智能体的策略。由于非受控队友本身就是模型需要预测的环境动态的一部分，因此即使没有显式的智能体建模模块或队友标签，队友的行为也能被考虑到。在StarCraft多智能体挑战赛上的实验表明，LION仅用40万环境步就达到了无模型基线POAM需要约1300万步才能获得的回报。

    arXiv:2612.03884v1 Announce Type: new  Abstract: N-agent ad hoc teamwork (NAHT) requires a controlled subteam of agents to cooperate with uncontrolled teammates whose behaviors are unknown in advance. Existing solutions are model-free and must experience many team compositions directly in the environment, which makes learning sample inefficient. We propose LION (Learning on Imagined Observations for N-agent Ad hoc teamwork), which brings model-based reinforcement learning to NAHT: a multi-agent world model is learned from the controlled agents' own interaction, and the controlled agents' policies are optimized on trajectories imagined with that model. Because the uncontrolled teammates are part of the dynamics the model must predict, teammate behavior is considered even without an explicit agent-modeling module or teammate labels. On the StarCraft Multi-Agent Challenge, LION reaches within 400k environment steps the return that the model-free POAM baseline attains only after about 13M,
    
[^51]: Eq-WaLa：面向小波潜变量流匹配的等变数据增强与正则化

    Eq-WaLa: Equivariant Augmentation and Regularization for Wavelet Latent Flow Matching

    [https://arxiv.org/abs/2612.03882](https://arxiv.org/abs/2612.03882)

    该论文提出Eq-WaLa框架，利用小波变换固有的等变性实现小波域旋转增强，并结合潜空间正则化，为基于小波树SDF表示的3D形状流匹配生成模型引入旋转等变性，解决真实数据集中朝向未对齐的问题。

    

    尽管潜在隐式生成模型在紧凑的3D形状建模中表现出色，但它们通常忽略了3D形状的几何对称性，尤其是旋转不变性，导致其表示依赖于任意的坐标框架而非形状的内在结构。为解决这一问题，我们提出了一种针对3D形状的等变生成框架，在训练过程中显式考虑旋转变化。我们的方法建立在形状符号距离场（SDF）的紧凑小波树表示之上，实现了多尺度、通道高效的编码和高效的卷积处理。为应对真实世界数据集中常见的朝向未对齐难题，我们引入了两个关键组件：（i）一种新颖的小波域旋转增强方案，借助小波变换固有的等变性实现旋转输入的精确即时构建；（ii）一种潜空间正则化策略……（原文摘要在此处被截断）

    arXiv:2612.03882v1 Announce Type: cross  Abstract: Despite their strong performance in compact 3D shape modeling, latent implicit generative models typically neglect geometric symmetries of 3D shapes, particularly rotation invariance, causing representations to depend on arbitrary coordinate frames rather than intrinsic shape structure. To tackle this, we propose an equivariant generative framework for 3D shapes that explicitly accounts for rotational variability during training. Our method builds on a compact wavelet-tree representation of a shape's signed distance field (SDF), enabling multi-scale, channel-efficient encoding and efficient convolutional processing. To address the common challenge of unaligned orientations in real-world datasets, we introduce two key components: (i) a novel wavelet-domain rotation augmentation scheme that enables exact on-the-fly construction of rotated inputs via the inherent equivariance of wavelet transforms, and (ii) a latent-space regularization s
    
[^52]: CasCE：面向信息流行度预测的事件控制型社区演化建模

    CasCE: Modeling Event-Controlled Community Evolution for Information Popularity Prediction

    [https://arxiv.org/abs/2612.03879](https://arxiv.org/abs/2612.03879)

    提出了事件控制型社区演化框架CasCE，通过在传播事件引导下显式建模多个用户社区状态的异构时间演化动态，克服了现有方法忽略社区演化、将级联视为同质扩散过程的局限，从而提升基于部分观测的信息流行度预测效果。

    

    从部分扩散观测中预测信息流行度是信息扩散分析中的一个基本问题。在真实世界的级联传播中，流行度来源于由共同兴趣或社交关系形成的多个用户社区的异步增长。随着传播事件的发生，这些社区表现出异构的激活与演化模式，共同塑造了未来的级联增长。然而，现有方法主要对节点级交互进行建模，或将整个级联视为同质的扩散过程，忽略了各个社区自身的演化动态及其对流行度预测的贡献。为了解决这一局限性，我们提出了CasCE，一个用于信息流行度预测的事件控制型社区演化框架。CasCE在传播事件的引导下显式建模社区状态的时间演化，其中观测到的社区增长随传播事件的发生而持续更新，从而刻画社区异构的演化动态及其对级联增长的贡献。

    arXiv:2612.03879v1 Announce Type: cross  Abstract: Predicting information popularity from partial diffusion observations is a fundamental problem in information diffusion analysis. In real-world cascades, popularity emerges from the asynchronous growth of multiple user communities formed by shared interests or social ties. As propagation events occur, these communities exhibit heterogeneous activation and evolution patterns that collectively shape future cascade growth. However, existing methods primarily model node-level interactions or treat an entire cascade as a homogeneous diffusion process, overlooking the evolving dynamics of individual communities and their contributions to popularity prediction. To address this limitation, we propose CasCE, an event-controlled community evolution framework for information popularity prediction. CasCE explicitly models the temporal evolution of community states under the guidance of propagation events, where observed community growth over conse
    
[^53]: 面向跨架构分布外监测的家族条件隐马尔可夫模型

    Family-Conditioned Hidden Markov Models for Cross-Architecture Out-of-Distribution Monitoring

    [https://arxiv.org/abs/2612.03863](https://arxiv.org/abs/2612.03863)

    提出一种家族条件隐马尔可夫模型运行时监测方法，将逐层激活异常分数离散化为严重程度等级序列，并利用同一结构家族内网络激活行为的一致性来检测跨架构的分布外输入。

    

    深度神经网络（DNN）正在变革众多应用领域的感知任务，但当部署时的输入与训练分布不一致时，其可靠性可能下降。本工作提出了一种家族条件的运行时监测器，用于检测此类分布外（OOD）输入。该监测器提取网络各层的激活表示，将其转换为归一化的异常分数，并将这些分数离散化为有序的严重程度等级。由整个网络各层产生的等级序列被用于为每个结构家族训练一个隐马尔可夫模型（HMM），以捕捉该家族内各网络所共有的特征激活模式。其核心假设是：同一结构家族内的网络在激活行为上比来自不同家族的网络表现出更强的一致性。在来自三个结构家族的13个网络上开展的实证评估支持了这一假设。

    arXiv:2612.03863v1 Announce Type: cross  Abstract: Deep Neural Networks (DNNs) are transforming perception tasks across a wide range of applications, yet their reliability can degrade when inputs at deployment differ from the training distribution. This work presents a family-conditioned runtime monitor for detecting such out-of-distribution (OOD) inputs. The monitor extracts per-layer activation representations, converts them into normalized anomaly scores, and discretizes these scores into ordered severity levels. The resulting sequence of levels across the network is used to train a Hidden Markov Model (HMM) for each structural family, capturing characteristic activation patterns shared across its constituent networks. The central hypothesis is that networks within the same structural family exhibit stronger alignment in their activation behavior than networks from different families. Empirical evaluation across 13 networks from three structural families supports this hypothesis, wi
    
[^54]: AI可监控性的证据与趋势

    Evidence and Trends in AI Monitorability

    [https://arxiv.org/abs/2612.03862](https://arxiv.org/abs/2612.03862)

    对前沿模型的部署前测试显示，支撑AI可监控性的关键特性（如可见推理等）正在减弱且速度超出预期，AI系统正变得愈发难以监控和审计。

    

    开发者目前尚无法保证AI系统始终按预期运行，而近期的一些事件表明它们有时确实会偏离预期。在使用过程中追踪智能体的行为，以及在事件发生后弄清楚究竟发生了什么，对AI安全而言正变得愈发关键。一种核心方法是利用一个AI系统来监控另一个AI系统。2026年5月，我们发布了《监督的流失：AI系统如何变得更难审计、监控与调查》一文，阐述了在缺乏有效干预的情况下，AI监督的基础可能会如何被侵蚀。此后，我们在对前沿模型的部署前测试中持续追踪支撑可监控性的各项特性。我们的结果表明，支撑可监控性的许多特性正在减弱，其中一些减弱的速度超出了我们的预期。我们的测试表明，AI智能体日益能够在没有可见推理的情况下解决复杂问题，并能控制其推理中呈现的内容……（摘要原文在此处截断）

    arXiv:2612.03862v1 Announce Type: new  Abstract: Developers cannot yet guarantee that AI systems will always behave as intended, and recent incidents show that they sometimes do not. The ability to track what agents are doing while in use, and to understand what happened after an incident, is ever more critical for AI safety. A core approach is to use one AI system to monitor another. In May 2026, we published Loss of Oversight: How AI Systems May Become Harder to Audit, Monitor, and Investigate, which set out how the foundations of AI oversight were likely to erode without effective intervention. Since then, we have tracked the properties that underpin monitorability in our pre-deployment testing of frontier models. Our results indicate that many of these properties underpinning monitorability are weakening, some faster than we anticipated. Our testing indicates that AI agents can increasingly solve complex problems without visible reasoning, control what appears in their reasoning, a
    
[^55]: 你想谈论的变化：基于单一VLM架构的对地观测空间与叙事变化检测

    The Change You Want To Talk About: Spatial and narrative Change Detection in Earth Observation with a single VLM architecture

    [https://arxiv.org/abs/2612.03848](https://arxiv.org/abs/2612.03848)

    LOSCAR是一个统一的多任务视觉语言模型，通过特定提示在单一架构下同时生成自然语言描述和显式空间掩码，从而统一解决对地观测图像中空间与文本两类变化检测任务。

    

    arXiv:2612.03848v1 公告类型：cross 摘要：对地观测图像的双时相变化检测（CD）被割裂为互不关联的空间和文本预测任务。尽管近期的视觉语言模型（VLM）探索了开放词汇和查询驱动的挑战，但其语义灵活性通常受到解耦的事后匹配流水线的限制。此外，这些模型往往难以捕捉细粒度的时间动态，并且仍局限于孤立的任务，如密集预测、描述生成或定位。我们提出了LOSCAR，一个多任务视觉语言模型，能够通过特定提示在统一范式下处理多样化的变化检测任务。通过将时空架构与将多模态特征转换为密集图像掩码的空间解码器相结合，我们的模型在连续开放词汇机制下联合生成自然语言描述和显式空间输出。经过多数据集训练，我们的实验表明，LOSCAR实现了最先进的……

    arXiv:2612.03848v1 Announce Type: cross  Abstract: Bi-temporal change detection (CD) of Earth Observation images is fragmented into disconnected spatial and textual prediction tasks. While recent vision language models (VLM) explore open-vocabulary and query-driven challenges, their semantic flexibility is often constrained by decoupled, post-hoc matching pipelines. Besides, they often struggle to capture fine-grained temporal dynamics and remain restricted to isolated tasks, such as dense prediction, captioning, or grounding. We propose LOSCAR, a multi-task VLM capable of addressing diverse CD tasks under a unique paradigm, through specific prompting. By integrating a spatio-temporal architecture with a spatial decoder that translates multimodal features into dense image masks, our model jointly generates natural language descriptions and explicit spatial outputs under a continuous open-vocabulary regime. After multi-dataset training, our experiments show that LOSCAR achieves state-of
    
[^56]: G2AN：面向极端数据稀缺场景下步态信号的带多条件分类的Wasserstein生成对抗网络

    G2AN: Wasserstein generative adversarial networks with multi-conditional classification for gait signals in extreme data scarcity

    [https://arxiv.org/abs/2612.03846](https://arxiv.org/abs/2612.03846)

    本研究提出G2AN模型，通过带梯度惩罚的多条件Wasserstein生成对抗网络以严重程度分期为条件合成帕金森病步态信号进行数据增强，将帕金森病检测准确率从65%提升至85%，四级严重程度分期准确率从32%提升至76%。

    

    人工智能在信号处理中的应用受到标注数据稀缺的限制，尤其是在步态分析领域，该领域对生物测量以及帕金森病等渐进性神经系统疾病具有重要意义。合成数据增强通过生成人工训练样本来扩充有效数据集，为突破这一限制提供了一条途径。本研究开发了一种新颖的带梯度惩罚的步态多条件Wasserstein生成对抗网络（G2AN），用于以Hoehn & Yahr分期严重程度为条件生成合成的垂直地面反作用力步态信号，并将其作为下游帕金森病分类任务的数据增强手段进行评估。合成数据增强将二元帕金森病检测准确率从65%提升至85%，四级严重程度分期准确率从32%提升至76%，其中在代表性最不足的严重程度分级上增益最为显著。

    arXiv:2612.03846v1 Announce Type: cross  Abstract: The artificial intelligence introduction to signal processing is constrained by the scarcity of labelled data, particularly for gait analysis which has a great impact in bio-measurement and progressive neurological conditions such as Parkinson's disease. Synthetic data augmentation, in which artificial training samples are generated to expand the effective dataset, offers a route around this constraint. This study develops a novel gait multi-conditional Wasserstein generative adversarial network (G2AN) with gradient penalty to generate synthetic vertical ground reaction force gait signals conditioned on Hoehn & Yahr severity stage and evaluate them as augmentation for downstream Parkinson's disease classification. Synthetic-data augmentation raised binary Parkinson's disease detection accuracy from 65% to 85% and four-class severity staging accuracy from 32% to 76%, with the largest gains observed on the most under-represented severity
    
[^57]: 基于参考图像的动作生成

    Action from a Reference Image

    [https://arxiv.org/abs/2612.03827](https://arxiv.org/abs/2612.03827)

    提出RefWAM框架，将参考图像作为提示模态转化为可执行动作，以解决自然语言难以精确指定挖掘等具身任务的问题，并构建了包含38,232条轨迹的工程机械操作数据集JouleClaw。

    

    仅依靠自然语言往往不足以精确指定具身任务，尤其是像挖掘这类缺乏明确定义目标对象的操作。为解决这一局限性，我们采用参考图像作为一种多功能的提示模态，用于指定空间区域、物体和语义类别。我们提出了 RefWAM，这是一个基于世界-动作模型的框架，能够将参考图像转化为可执行动作。通过时间弹性缓冲器和阶段动作趋势机制，该框架将图像编辑模型与世界-动作模型相结合，同时利用目标状态信息跟踪任务进度并为后续规划提供依据。为了便于对语言描述不充分的任务进行系统性评估，我们构建了两个定制的工程机械平台，配备专用沙箱环境和数据采集系统，并推出了 JouleClaw 数据集。该数据集涵盖五种施工作业，包含 38,232 条轨迹。

    arXiv:2612.03827v1 Announce Type: cross  Abstract: Natural language alone is often insufficient to precisely specify embodied tasks, especially operations such as excavation that lack well-defined target objects. To address this limitation, we employ reference images as a versatile prompting modality for specifying spatial regions, objects, and semantic categories. We present RefWAM, a WAMbased framework that translates reference images into executable actions. Through temporally elastic buffer and stage action trend, the framework integrates an imageediting model with a world-action model (WAM), while goal-state information tracks task progress and informs subsequent planning. To facilitate systematic evaluation of language-underspecified tasks, we build two customized construction machinery platforms, equipped with dedicated sandbox environments and data-collection systems, and introduce JouleClaw. Covering five construction operations, JouleClaw contains 38,232 trajectories amountin
    
[^58]: ICCF：通过判别目标学习上下文一致特征

    ICCF: Learning In Context Consistent Features via Discriminative Objective

    [https://arxiv.org/abs/2612.03826](https://arxiv.org/abs/2612.03826)

    提出ICCF框架，通过判别目标将2D视觉模型的语义特征与重建模型的几何特征融合，训练小型神经网络学习局部可区分且上下文窗口内3D一致的特征，同时保持与原始图像编码器特征空间对齐，并支持因果推理与自监督训练。

    

    现代计算机视觉和场景理解深受强大图像编码器（如DINO系列）的影响。在高层任务之外，这些编码器已成为多视角几何估计模型的重要组成部分。尽管它们能力强大，但可靠的场景理解要求模型能够利用上下文而非单一视角进行推断。在这项工作中，我们引入了一个框架，用于分别融合来自2D视觉模型的语义特征和来自重建模型的几何特征，以获得上下文内的3D一致特征。通过我们的判别目标，我们训练一个小型神经网络来学习在上下文窗口内既具有局部区分性又具有3D一致性的特征。同时，学习到的特征被强制保持与原始图像编码器特征空间的对齐，以保留其高层属性。我们的方法在设计上是因果的，并且可以在自监督模式下进行训练，从而提供了所需的灵活性。

    arXiv:2612.03826v1 Announce Type: cross  Abstract: Modern computer vision and scene understanding has been heavily influenced by potent image encoders, such as DINO family. Outside of high level tasks, they become important part of multi-view geometry estimation models. While very capable, reliable scene understanding requires the model to be able to infer using context rather than single view. In this work, we introduce a framework for fusing semantic and geometric features from 2D visual model and reconstruction model respectively, to obtain in context 3D consistent features. Through our discriminative objective, we train small neural network to learn features that are both locally distinctive and 3D consistent within context window. At the same time, learned features are enforced to stay aligned with the feature space of original image encoder to retain their high level properties. Our method is causal by design and can be trained in self-supervised regime, providing needed flexibil
    
[^59]: 3D大型多模态模型中场景Token的分配策略

    Where to spend scene tokens in 3D large multimodal models

    [https://arxiv.org/abs/2612.03825](https://arxiv.org/abs/2612.03825)

    本文提出Fovea3D，一种受中央凹视觉启发的指令条件化场景tokenizer，能够根据指令在固定token预算内动态分配场景token，在相关区域保留精细细节，同时将周围场景压缩为粗粒度上下文。

    

    3D大型多模态模型将密集点云压缩为有限数量的场景token。基于几何和对象性的tokenizer在与指令无关的情况下分配这些token，然而不同指令需要不同区域的细节信息。受中央凹视觉的启发，我们提出了Fovea3D，这是一种指令条件化的场景tokenizer，它在相关区域保留精细细节，同时将周围场景保留为粗粒度上下文。一个轻量级的引导流从指令和冻结的多尺度3D特征中估计区域相关性。这种相关性指导沿Hilbert曲线对整个超点进行合并，在固定token预算内使场景token的空间范围适应指令。在训练过程中，对象标注同时监督相关性预测以及语言模型对包含相关对象的token的注意力，监督目标由分组到每个token中的超点计算得出。

    arXiv:2612.03825v1 Announce Type: cross  Abstract: 3D large multimodal models compress dense point clouds into a limited number of scene tokens. Geometry- and objectness-based tokenizers allocate these tokens independently of the instruction, although different instructions require detail in different regions. Inspired by foveal vision, we introduce Fovea3D, an instruction-conditioned scene tokenizer that preserves fine detail in relevant regions while retaining the surrounding scene as coarse context. A lightweight steering stream estimates region relevance from the instruction and frozen multiscale 3D features. This relevance guides the merging of whole superpoints along a Hilbert curve, adapting the spatial extent of scene tokens to the instruction within a fixed budget. During training, object annotations supervise both relevance prediction and the language model's attention to tokens containing the related objects, with targets computed from the superpoints grouped into each token
    
[^60]: 逆向VFX：从文本与视频恢复可执行的特效树

    Inverse VFX: Recovering Executable Effect Trees from Text and Video

    [https://arxiv.org/abs/2612.03822](https://arxiv.org/abs/2612.03822)

    该论文将特效生成建模为逆问题，通过渲染在环数据引擎构建大规模配对语料并微调开源LLM，使其在语法约束下从文本描述和参考视频恢复出可编译为Unreal Engine、Unity或Godot原生特效的特效树，并推出VFX-Bench基准。

    

    生成式模型如今已能产出令人信服的3D资产和4D动态，但游戏和影视中广泛使用的实时视觉特效（VFX）仍然极具挑战性。视频生成器输出的是无法编辑的像素，而编写引擎代码的大型语言模型（LLM）则面对庞大的接口空间，其中的错误往往悄无声息地被忽略。为了使特效生成可执行且可学习，我们将其形式化为一个逆问题：给定一段文本描述，以及（可选的）从参考视频中采样的帧，恢复出特效树——一种封闭词汇表的程序，由确定性执行器编译为Unreal Engine、Unity或Godot中的原生特效。由于特效树是有监督的训练目标，一个渲染在环的数据引擎可以将少量教程特效重新组合成大规模的配对特效树、视频与描述语料库，我们在该语料库上微调开源LLM，使其在语法约束下编写特效树。我们进一步引入了VFX-Bench基准测试

    arXiv:2612.03822v1 Announce Type: cross  Abstract: Generative models now produce convincing 3D assets and 4D dynamics, yet the real-time visual effects (VFX) used throughout games and film remain challenging. Video generators output pixels that cannot be edited, and large language models (LLMs) that write engine code face a vast interface in which errors often pass silently. To make effect generation executable and learnable, we cast it as an inverse problem: given a text description and, optionally, frames sampled from a reference video, recover an effect tree, a closed-vocabulary program that a deterministic executor compiles into a native effect in Unreal Engine, Unity, or Godot. Because the tree is a supervised target, a render-in-the-loop data engine can recombine a small set of tutorial effects into a large corpus of paired trees, videos, and descriptions, on which we fine-tune an open LLM to write trees under a grammar constraint. We further introduce VFX-Bench, a benchmark that
    
[^61]: 风险归属谁？用户在拒答后改写重问时选择性回答的会话级风险控制

    Whose Risk Is It? Session-Level Risk Control for Selective Answering When Users Rephrase After a Refusal

    [https://arxiv.org/abs/2612.03821](https://arxiv.org/abs/2612.03821)

    针对用户在系统拒答后改写重问导致单查询保形风险保证失效（风险可达认证水平的2至3倍）的问题，本文提出会话级风险控制，直接对会话中首个被接受的答案提供风险认证，而非对单次查询进行认证。

    

    选择性回答允许问答系统在置信度较低时选择拒答，而保形风险控制可以保证被接受的错误答案比例在每个查询上保持在目标水平以下。然而，用户会对被拒绝的问题重新措辞并再次提交，并且会保留系统给出的第一个答案。这种常见行为会破坏基于单次查询的风险保证。由于拒答行为实际上筛选了哪些意图会被再次询问，第一个被接受答案的风险会随尝试次数增加而增长；结合最大词元概率，在我们测试的所有模型和基准上，五次尝试内风险达到了认证水平的两到近三倍。收紧单查询保证只能在少部分首次尝试的回答上恢复有效性。我们提出会话级风险控制，它对会话中第一个被接受的答案进行风险认证。重试的决策由在自身阈值下校准的正确性后验给出……（摘要原文在此处截断）

    arXiv:2612.03821v1 Announce Type: new  Abstract: Selective answering lets a question-answering system abstain at low confidence, and conformal risk control certifies that the mass of accepted wrong answers stays below a target level for each query. Users, however, reword a refused question and submit it again, and they keep the first answer the system shows. This ordinary behavior breaks the per-query certificate. A refusal selects which intents are asked again, so the risk of the first accepted answer grows with the number of attempts and, with the maximum token probability, reaches two to almost three times the certified level within five attempts on every model and benchmark we tested. Tightening the per-query certificate restores validity only at a fraction of the first-attempt answers. We propose Session-level Risk Control (SeRC), which certifies the first accepted answer of a session. Retries are decided by a calibrated posterior of correctness under their own threshold, calibrat
    
[^62]: 专用视觉Transformer中的值局部性

    Value Locality in Specialized Vision Transformers

    [https://arxiv.org/abs/2612.03809](https://arxiv.org/abs/2612.03809)

    该论文发现ViT在专用任务中注意力模块存在强烈的值局部性冗余，据此提出无需重训练的结构变换方法构建专用视觉Transformer，在保持精度的同时显著提升效率。

    

    Transformer在计算机视觉领域取得了显著成功，但由于自注意力的二次方计算成本和巨大的中间激活值，视觉Transformer（ViT）架构在计算和内存方面仍然开销很大。许多部署场景将ViT应用于专门任务，在这些任务中并不需要完整的模型通用性。我们分析了通用ViT在这种条件下的表现，并识别出一个关键特性：注意力模块中存在强烈的值局部性。这种冗余性使得可以通过结构性变换来构建专用视觉Transformer（S=ViTs）——无需重新训练——为轻量级、免训练的压缩技术铺平了道路，这些技术在保持精度的同时显著提升效率。

    arXiv:2612.03809v1 Announce Type: cross  Abstract: Transformers have achieved remarkable success in computer vision, yet the Vision Transformer (ViT) architecture remains computationally and memory intensive due to the quadratic cost of self-attention and large intermediate activations. Many deployments apply ViTs to specialized tasks, where full model generality is unnecessary. We analyze how general-purpose ViTs behave under such conditions and identify a key property: strong value locality in the attention block. This redundancy enables the construction of Specialized Vision Transformers (S=ViTs) through structural transformations -- without retraining -- paving the way for lightweight, training-free compression techniques that preserve accuracy while significantly improving efficiency.
    
[^63]: STEM：基于时空情景记忆的长时程稀疏状态演化主动溯因推理

    STEM: Active Abductive Reasoning for Long-Horizon Sparse State Evolution via Spatio-Temporal Episodic Memory

    [https://arxiv.org/abs/2612.03803](https://arxiv.org/abs/2612.03803)

    提出了无需训练的主动溯因推理框架STEM，通过不确定性触发的记忆访问、尺度解耦的时空记忆节点、锚点约束检索和物理感知门控等机制，从稀疏异步观测中有效区分真实状态演化与观测引起的伪变化，解决了长时程稀疏状态演化推理问题。

    

    长时程稀疏状态演化推理旨在解释环境、基础设施和生物状态如何从稀疏、异步的观测中演化。与密集视频理解不同，该设定提供的是被长时间间隔分隔、并在不同条件下获取的碎片化快照，要求模型能够区分真实的状态演化与观测引起的伪变化。现有的Video-LLM、长上下文VLM以及基于检索的记忆系统仍然存在局限，因为它们假设时间连续性、不加区分地累积上下文，或使用通用语义相似性来检索证据。我们提出了时空情景记忆，这是一个无需训练的主动溯因推理框架，通过不确定性触发的记忆访问、尺度解耦的时空记忆节点、锚点约束的检索、物理感知的门控以及回溯机制，将证据获取与报告生成分离开来。

    arXiv:2612.03803v1 Announce Type: new  Abstract: Long-horizon sparse state evolution reasoning seeks to explain how environments, infrastructure, and biological states evolve from sparse, asynchronous observations. Unlike dense video understanding, this setting provides fragmented snapshots separated by long temporal gaps and acquired under varying conditions, requiring models to distinguish genuine state evolution from observation-induced pseudo-change. Existing Video-LLMs, long-context VLMs, and retrieval-based memory systems remain limited because they assume temporal continuity, accumulate context indiscriminately, or retrieve evidence using generic semantic similarity. We propose Spatio-Temporal Episodic Memory (STEM), a training-free active abductive reasoning framework that separates evidence acquisition from report generation using uncertainty-triggered memory access, scale-decoupled spatio-temporal memory nodes, anchor-constrained retrieval, physics-aware gating, and retroacti
    
[^64]: MotionCast：面向实时世界模型动态记忆的运动预测

    MotionCast: Motion Forecasting for Dynamic Memory in Real-Time World Models

    [https://arxiv.org/abs/2612.03795](https://arxiv.org/abs/2612.03795)

    MotionCast 提出了一个统一的“规划—检索—生成”框架，通过单步去噪预测动态物体的未来轨迹来引导动态记忆的检索与历史外观对齐，并将其蒸馏为因果少步流式模型以实现实时长时程世界生成。

    

    长时程的世界生成要求模型既能保留过去的观测，又能推理世界随时间的演化。现有的记忆机制能够有效回忆静态场景，但较难适用于动态实体——因为这类实体的历史信息必须先推断出其未来状态后才能被复用。我们提出 **MotionCast**，一个统一的“规划—检索—生成”框架，显式地将未来状态预测与记忆检索耦合起来。MotionCast 联合建模 RGB 视频与实例级轨迹图，仅用单步去噪即可预测未来轨迹，将其作为轻量级的运动规划，进而用于检索并对齐相关历史外观，以支持后续的 RGB 生成。轨迹引导的动态记忆利用预测出的运动来检索历史物体外观，并将其与相机对齐的场景记忆放置在一起。我们进一步将 MotionCast 蒸馏为因果的少步流式模型（摘要原文在此处被截断）。

    arXiv:2612.03795v1 Announce Type: cross  Abstract: Long-horizon world generation requires models to both preserve past observations and reason about how the world evolves over time. Existing memory mechanisms are effective for recalling static scenes, but are less suited to dynamic entities whose future states must be inferred before historical information can be reused. We propose \textbf{MotionCast}, a unified \emph{plan--retrieve--generate} framework that explicitly couples future-state prediction with memory retrieval. MotionCast jointly models RGB videos and instance-level track maps, predicting future trajectories with only a single denoising step as a lightweight motion plan, which is then used to retrieve and align relevant historical appearance for subsequent RGB generation. Trajectory-Guided Dynamic Memory uses the predicted motion to retrieve and place historical object appearance alongside camera-aligned scene memory. We further distill MotionCast into a causal few-step str
    
[^65]: StreamDriveBench：一个事件，三项测试，一个盲点

    StreamDriveBench: One Event, Three Tests, One Blind Spot

    [https://arxiv.org/abs/2612.03793](https://arxiv.org/abs/2612.03793)

    StreamDriveBench是一个以事件为中心的流式驾驶视频基准，通过历史问答、预测问答和事件问答三项互补任务，首次统一评估多模态大模型对同一驾驶事件的过去理解、未来预测与及时确认能力，并揭示了现有模型在此类综合能力上的盲点。

    

    对驾驶视频流的可靠理解要求多模态大语言模型（MLLM）能够解读持续演变的驾驶事件，这对安全驾驶辅助至关重要。这种理解涉及三个互补的时间视角：解读过去、识别当下和预测未来。然而，现有的驾驶和流式基准测试大多将这些能力分开评估，导致模型能否对同一事件保持一致的理解、预测并及时确认尚不清楚。为填补这一空白，我们提出了StreamDriveBench，这是一个以事件为中心的基准测试，通过共享的驾驶事件转换将三个互补任务联系起来。历史问答利用过去的观察来锚定当前状态；预测问答预判短期未来结果；事件问答则要求在指定事件首次变得可观察时作出回应，而在事件发生前或事件从未发生时保持沉默。

    arXiv:2612.03793v1 Announce Type: cross  Abstract: Reliable understanding of driving video streams requires MLLMs to interpret continuously evolving driving events, which is critical for safe driving assistance. Such understanding involves three complementary temporal perspectives: interpreting the past, recognizing the present, and anticipating the future. However, existing driving and streaming benchmarks largely evaluate these capabilities separately, leaving it unclear whether models can consistently understand, anticipate, and timely confirm the same event. To address this gap, we introduce \textbf{StreamDriveBench}, an event-centric benchmark linking three complementary tasks through shared driving-event transitions. History QA grounds current states using past observations; Prediction QA anticipates short-term future outcomes; and Event QA requires responding when a specified event first becomes observable, while remaining silent beforehand or if it never occurs. StreamDriveBenc
    
[^66]: 面向世界-动作模型的动作感知视觉引导

    Action-aware visual steering for world-action models

    [https://arxiv.org/abs/2612.03768](https://arxiv.org/abs/2612.03768)

    RARE是一种动作感知的视觉引导方法，通过由指令和区域上下文驱动的有界旋转来调整世界-动作模型中冻结视觉编码器的特征，仅需当前图像和指令即可部署，无需未来帧或反向传播。

    

    世界-动作模型将未来视觉预测与机器人控制相结合，但通常使用冻结的、与指令无关的视觉编码器来编码当前观测。动作指令条件化只能解释由此产生的token，却无法使编码器的中间表征适应动作。我们提出了RARE，这是一种动作感知的视觉引导方法，通过由指令和区域上下文驱动的有界旋转来调整这些特征，同时保持WAM的token数量和预测时间表。一个注意力模块负责分配特征更新并预测相关性，由两个源自演示的目标进行监督：观测变化目标衡量演示片段冻结编码之间的差异；动作敏感性目标衡量当前策略对每个视觉token的动作损失敏感性。部署时只需当前图像和指令，无需未来帧或反向传播。

    arXiv:2612.03768v1 Announce Type: cross  Abstract: World-action models (WAMs) couple future visual prediction with robot control, but often encode the current observation with a frozen, instruction-independent visual encoder. Action instruction conditioning interprets the resulting tokens but does not adapt the encoder's intermediate representations to the action. We introduce RARE, an action-aware visual steering method that adapts these features through bounded rotations driven by instruction and region context, preserving the WAM's token count and prediction schedule. An attention module allocates feature updates and predicts relevance, supervised by two demonstration-derived targets. The observed-change target measures differences between frozen encodings of a demonstration clip. The action-sensitivity target measures the current policy's action-loss sensitivity to each visual token. Deployment needs only current images and the instruction, with no future frames or backward pass. A
    
[^67]: 基于反向漂移的单步生成器奖励微调

    Reward Fine-tuning of One-step Generators via Backward Drifting

    [https://arxiv.org/abs/2612.03760](https://arxiv.org/abs/2612.03760)

    本文提出基于 Wasserstein 梯度流后向欧拉离散化（JKO 格式）的“反向漂移”方法，实现了单步生成器的稳定奖励微调，在任意步长下均保证能量递减且无需能量光滑性。

    

    单步生成器的奖励微调仍然具有挑战性，因为现有的对齐方法通常依赖于可处理的似然函数或多步采样轨迹，而这两者在单步生成器中均不可用。为克服这一问题，近期工作采用了漂移框架，其可被理解为朝向目标分布的 Wasserstein 梯度流（WGF）的前向欧拉离散化。然而，前向欧拉格式对能量的正则性十分敏感，只有在能量光滑且步长足够小时才能保证能量递减。在本工作中，我们提出了反向漂移——一种基于 WGF 后向欧拉离散化（即 JKO 格式）的稳定单步生成器后训练方法。该后向格式在任意步长下都能保证每一步的能量递减，且不需要能量的光滑性。通过将每个 JKO 步骤表述为不平衡最优传输问题，我们……（摘要在此处截断）

    arXiv:2612.03760v1 Announce Type: cross  Abstract: Reward fine-tuning of one-step generators remains challenging, since existing alignment methods typically rely on tractable likelihoods or multi-step sampling trajectories, neither of which is available in one-step generators. To overcome this, recent works adopt drifting frameworks, which can be understood as a forward Euler discretization of a Wasserstein gradient flow (WGF) toward the target distribution. However, the forward Euler scheme is sensitive to the regularity of the energy, guaranteeing enegy decrease only for smooth energies with sufficiently small step sizes. In this work, we propose Backward Drifting, a stable post-training method for one-step generators based on the backward Euler discretization of the WGF, i.e., the JKO scheme. The backward scheme decreases the energy at every step for any step size and requires no smoothness of the energy. By formulating each JKO step as an unbalanced optimal transport problem, we de
    
[^68]: 基于纵向对话图学习的社交媒体层级帖子-回复线程早期抑郁症检测

    Early Depression Detection from Social Media Hierarchical Post-Reply Threads via Longitudinal Conversational Graph Learning

    [https://arxiv.org/abs/2612.03745](https://arxiv.org/abs/2612.03745)

    该论文提出CARE框架，将社交媒体帖子与回复建模为对话图并利用局部注意力融合上下文，再通过时间顺序组织图间连接来建模用户的纵向状态变化，实现上下文感知的早期抑郁症风险检测。

    

    抑郁症患者可能会在社交媒体上发布能够透露其抑郁状态线索的内容，这为早期检测和及时干预提供了机会。然而，这项任务面临若干挑战。首先，大多数社交媒体帖子是无标签或稀疏标注的，限制了监督学习的应用。其次，帖子包含复杂的时序与对话动态，使得难以捕捉抑郁状态的转变。为解决这些问题，我们提出了CARE，一个用于上下文感知早期抑郁风险检测的纵向对话分析框架，结合关系学习与证据引导的图学习。CARE将帖子与回复之间的交互建模为对话图，采用局部注意力机制融合周围消息，实现对用户帖子的上下文感知理解。上下文增强的帖子嵌入按时间顺序组织，形成用户级的时间性图间连接，以建模用户的纵向抑郁状态变化。

    arXiv:2612.03745v1 Announce Type: new  Abstract: Individuals with depression may post social media content that reveals hints of their depressive states, offering opportunities for early detection and timely intervention. However, this faces several challenges. First, most social media posts are unlabeled or sparsely annotated, limiting supervised learning. Second, posts contain a complex temporal and conversational dynamics, making it difficult to capture transitions in depressive states. To address these issues, we propose CARE, a longitudinal Conversational Analysis with Relational and Evidence-guided graph learning for context-aware early depression risk detection. CARE models interactions between posts and responses as Conversational Graphs, employing localized attention to incorporate surrounding messages for context-aware understanding of a user's post. Context-enriched post embeddings are organized chronologically to form user-level temporal inter-graph connections, modeling th
    
[^69]: DUNE：使派生记忆与变化的事实保持一致

    DUNE: Keeping Derived Memories Consistent with Changing Facts

    [https://arxiv.org/abs/2612.03740](https://arxiv.org/abs/2612.03740)

    该论文定义了“派生记忆维护”这一新问题——更新事实后其下游派生的结论也需同步修订，并构建了包含3,200个双会话场景的DRM-bench基准，同时提出将证据建模为节点、依赖关系建模为边的DUNE方法来实现派生记忆的一致性更新。

    

    arXiv:2612.03740v1 公告类型：新论文 摘要：针对智能体长期记忆的研究越来越多地关注如何用更新后的值替换过时的事实。然而，这忽视了一个更深层次的问题：更新单个存储的事实可能会使从其派生出的下游结论、答案或计划失效，即使这些内容的修订值从未被明确陈述过。通过与数据库中的物化视图和增量视图维护进行类比，我们将这类下游结论定义为“派生记忆”。派生记忆维护需要同时修订源证据以及任何其有效性或取值依赖于该证据的下游派生记忆。基于此，我们提出了DRM-bench，这是一个包含3,200个双会话场景的基准集合，用于评估语义记忆、情景记忆和程序记忆中的派生记忆维护能力。为解决这一问题，我们提出了DUNE（通过网络化证据进行派生记忆更新），该方法将证据映射为节点、将依赖关系映射为边，进而……（摘要在此处截断）

    arXiv:2612.03740v1 Announce Type: new  Abstract: Research on long-term memory for agents increasingly studies how to replace an obsolete fact with its updated value. However, this overlooks a deeper problem, that is, updating a single stored fact can invalidate downstream conclusions, answers, or plans derived from it, even when their revised values are never explicitly stated. Drawing an analogy to materialized views and incremental view maintenance in databases, we define such downstream conclusions as derived memories. Derived memory maintenance requires revising the source evidence and any downstream derived memories whose validity or value depends on it. Based on this, we introduce DRM-bench, a collection of 3,200 two-session scenarios for evaluating derived memory maintenance across semantic, episodic, and procedural memory. To address this problem, we propose DUNE (Derived memory Updating through Networked Evidence), which maps evidence to nodes and dependencies to edges, then p
    
[^70]: 面向生成式AI建模的交易支付数据可扩展分词化方法

    Scalable Tokenization of Transactional Payment Data for Generative AI Modeling

    [https://arxiv.org/abs/2612.03736](https://arxiv.org/abs/2612.03736)

    提出一种可扩展的分词化框架，通过将高基数类别特征分解为紧凑子词表中的固定长度子token序列，将词表规模减少40%至99%，从而支持Transformer对大规模支付交易数据的生成式建模。

    

    对大型表格模型日益增长的关注推动了Transformer架构在表格数据中的应用。将这些模型扩展到数千亿行规模的大规模数据集时，一个关键挑战是分词化。传统方法为每个唯一的类别值分配一个token，当高基数特征（如商户标识符）包含数百万个不同的取值时，这种方法就会失效，进而导致词表规模在现实的内存和计算预算下无法进行训练。在本文中，我们提出了一种面向基于Transformer的支付交易数据建模的可扩展分词化框架。该框架将高基数类别特征分解为来自紧凑子词表的固定长度子token序列，在保证解码时能够有效重建交易的同时，将词表规模减少了40%至99%。

    arXiv:2612.03736v1 Announce Type: cross  Abstract: The growing interest in Large Tabular Models (LTMs) has driven the adoption of Transformer architectures for tabular data. A key challenge in scaling these models to massive datasets of hundreds billions of rows is tokenization. Traditional approaches that assign one token per unique categorical value fail when high-cardinality features, such as merchant identifiers, exceed millions of distinct values. This in turn leads to vocabulary sizes that are infeasible to train under realistic memory and compute budgets. In this paper, we present a scalable tokenization framework for transformer-based modeling of payment transaction data. The framework decomposes high-cardinality categorical features into fixed-length sub-token sequences drawn from a compact sub-vocabulary, reducing vocabulary size by 40-99% while guaranteeing valid transaction reconstruction during decoding.
    
[^71]: PhiLiveBench：在智能体框架中对面向地球观测的大语言模型进行基准评测

    PhiLiveBench: Benchmarking LLMs in Agentic Frameworks for Earth Observation

    [https://arxiv.org/abs/2612.03735](https://arxiv.org/abs/2612.03735)

    PhiLiveBench 提出了一个基于 MCP 生态系统的地球观测智能体基准，包含 261 个人工验证任务，支持实时、快照与固定等多种信息源下的单/多智能体执行，并通过按答案类型分类的综合评估机制（确定性/数值验证、评分标准评估与智能体评审）及独立的轨迹评分，实现了对大语言模型智能体在真实地球观测场景中可靠性的系统评测。

    

    地球观测（EO）工作流要求智能体能够检索异构数据、协调专业工具、执行多步骤分析并解读科学输出。然而，现有的基准测试通常依赖静态环境，或者将执行轨迹与最终答案分开评估，这限制了它们评估智能体在真实地球观测资源上运行可靠性的能力。我们提出了 PhiLiveBench，这是一个包含 261 个经人工验证任务的基准测试，由模型上下文协议（MCP）生态系统支持，支持在实时、依赖快照和固定信息源上进行单智能体与多智能体执行。PhiLiveBench 根据答案类型分配结果评估，结合确定性验证与数值验证、基于评分标准的开放式答案评估，以及“智能体即评审”对生成产物的检查，同时对工具和智能体的执行轨迹进行单独评分。在 12 种模型配置的评测中，表现最好的模型……

    arXiv:2612.03735v1 Announce Type: new  Abstract: Earth Observation (EO) workflows require agents to retrieve heterogeneous data, coordinate specialised tools, execute multi-step analyses, and interpret scientific outputs. Yet existing benchmarks often rely on static environments or evaluate execution trajectories and final answers separately, limiting their ability to assess the reliability of agents operating on real-world EO resources. We introduce PhiLiveBench, a benchmark of 261 human-validated tasks supported by a Model Context Protocol (MCP) ecosystem enabling single- and multi-agent execution across live, snapshot-dependent, and fixed information sources. PhiLiveBench assigns outcome evaluations by answer type, combining deterministic and numerical verification, rubric-based assessment of open-ended answers, and agent-as-a-judge inspection of generated artifacts, while tool and agent execution trajectories are scored separately. Across 12 model configurations, the best-performin
    
[^72]: 遗忘应该走多远？基于仅保留代理的参考校准大语言模型遗忘方法

    How Far Should Unlearning Go? Reference-Calibrated LLM Unlearning with Retain-Only Proxies

    [https://arxiv.org/abs/2612.03711](https://arxiv.org/abs/2612.03711)

    提出参考校准遗忘框架，通过LoRA构建低成本的仅保留代理参考模型，并利用参考引导早停与蒸馏来防止遗忘过程中的分布过冲。

    

    大语言模型遗忘旨在移除特定训练数据的影响，同时保持模型效用，然而持续优化可能使目标偏好降到仅保留模型的水平以下，造成分布过冲。我们提出参考校准遗忘方法，将目标行为估计与训练调节解耦。具体而言，LoRA参考构建（LRC）通过LoRA在保留集上微调基础模型，构建低成本的仅保留代理参考模型；参考引导早停（RGES）基于遗忘检查点与参考模型之间的行为差距来选择检查点并停止训练；而参考引导蒸馏（RGD）直接使用参考模型的输出分布来监督更新。在TOFU和MUSE数据集上的初步实验支持了我们所提出的参考构建与遗忘校准框架。

    arXiv:2612.03711v1 Announce Type: cross  Abstract: Large language model unlearning aims to remove the influence of specific training data while preserving model utility, yet continued optimization can drive target preferences below the retain-only model's level, causing distributional overshoot. We propose Reference-Calibrated Unlearning, decoupling target-behavior estimation from training regulation. Specifically, LoRA Reference Construction (LRC) fine-tunes the base model on the retain set via LoRA to build a low-cost retain-only proxy reference model; Reference-Guided Early Stopping (RGES) selects checkpoints and stops training based on behavioral gaps between unlearning checkpoints and the reference model, while Reference-Guided Distillation (RGD) supervises updates directly with the reference model's output distributions. Preliminary experiments on TOFU and MUSE support our framework for reference construction and unlearning calibration.
    
[^73]: 谁在提问？面向企业智能体操作推理的角色条件化基准

    Who's Asking? A Role-Conditioned Benchmark for Operational Reasoning in Enterprise Agents

    [https://arxiv.org/abs/2612.03696](https://arxiv.org/abs/2612.03696)

    该论文提出了首个角色条件化的企业智能体操作推理基准，证明同一运营数据的正确答案会因角色在目标、分析单元与行动权限上的差异而不同，并通过可执行函数针对指纹验证的冻结实例动态重算真实答案，使基准无需重新标注即可移植到其他实例。

    

    企业智能体基准测试检验的是模型能否执行工作——创建事件单、路由、关闭——但将判断委托出去引出了一个更难的问题：模型能否像坐在特定岗位上的人那样，读取运营状态并决定该做什么？我们证明这个问题没有角色中立的答案。相同的事件单与审计数据，由事件经理、运营经理或流程负责人解读，会得出不同的正确答案，因为这三个角色在目标、分析单元和行动权限上各不相同。我们提出了一个角色条件化的基准，其企业环境中每个任务都可以通过智能体自身的工具由脚本化预言机求解。真实答案从不被存储：每个答案都由可执行函数针对冻结的、经指纹验证的实例副本重新计算，因此该基准无需重新标注即可移植到其他实例，并且类型化的答案契约……

    arXiv:2612.03696v1 Announce Type: new  Abstract: Enterprise agent benchmarks test whether a model can execute the work by opening an incident, routing it, closing it, but delegating judgment raises a harder question: can a model read the state of an operation and decide what to do, the way the person in a specific seat would? We show this question has no role-neutral answer. The same incident and audit data, read by an Incident Manager, Operations Manager, or Process Owner, yields different correct answers, because the three roles differ in objective, unit of analysis, and authority to act. We present a role-conditioned benchmark on an enterprise environment where every task is solvable by a scripted oracle through the agent's own tools. Ground truth is never stored: each answer is recomputed by an executable function against a frozen, fingerprint-verified copy of the instance, so the benchmark is designed to port to other instances without re-annotation, and a typed answer contract ma
    
[^74]: AcouSplat：用于新视角双耳音频合成的前馈式声学高斯场

    AcouSplat: Feed-Forward Acoustic Gaussian Fields for Novel-View Binaural Synthesis

    [https://arxiv.org/abs/2612.03694](https://arxiv.org/abs/2612.03694)

    AcouSplat提出了一种前馈式声学高斯场框架，无需针对每个场景单独优化即可实现新视角双耳音频合成，并系统研究了场景几何对声学合成的贡献。

    

    新视角声学合成（NVAS）旨在从稀疏观测中为未见过的听者位置生成双耳音频。现有的显式声学表示通常需要针对特定场景进行优化，而场景几何对声学合成的贡献仍缺乏深入理解。我们提出AcouSplat，这是一个新颖的框架，它以前馈方式构建基于视觉的声学高斯场，无需针对每个场景单独优化高斯表示。深度锚定的基元编码学习到的声学属性，并通过泼溅式合成（splatting）与空间聚合进行查询，以生成以听者为条件的场景特征。这些特征引导一个传递函数解码器，将观测到的音频转换为目标双耳信号。通过在保持共享解码器和合成管线的同时改变几何条件设置，我们系统地研究了显式场景几何对声学合成的贡献。

    arXiv:2612.03694v1 Announce Type: cross  Abstract: Novel-view acoustic synthesis (NVAS) generates binaural audio at unseen listener poses from sparse observations. Existing explicit acoustic representations often require scene-specific optimization, while the contribution of scene geometry to acoustic synthesis remains poorly understood. We introduce AcouSplat, a novel framework that constructs visually grounded acoustic Gaussian fields in a feed-forward manner without optimizing the Gaussian representation separately for each scene. Depth-anchored primitives encode learned acoustic attributes and are queried through splatting-style compositing and spatial aggregation to produce listener-conditioned scene features. These features guide a transfer-function decoder that transforms observed audio into the target binaural signal. By varying geometric conditioning while maintaining a shared decoder and synthesis pipeline, we systematically investigate the contribution of explicit scene geom
    
[^75]: LEAN：通过目标对齐训练实现高级上下文压缩的轻量级证据提取框架

    LEAN: Lightweight Evidence Extraction for Advanced Context Compression through Goal-aligned Training

    [https://arxiv.org/abs/2612.03679](https://arxiv.org/abs/2612.03679)

    LEAN是一个通过监督预热与目标对齐强化学习、将答案质量和压缩率作为统一反馈信号的轻量级上下文压缩框架，能够在保留关键证据、大幅压缩上下文和降低推理延迟三者之间取得良好平衡。

    

    面向检索增强生成（RAG）的有效上下文压缩需要在三个相互竞争的目标之间取得精细平衡：为准确生成答案保留证据、实现大幅度的上下文缩减，以及最小化压缩过程引入的延迟。然而，现有方法难以协调这些方面，它们要么依赖启发式监督，要么依赖大型语言模型（LLM），而后者既无法提供充分的压缩效果，又会带来可观的延迟开销。在本文中，我们提出了LEAN，一个轻量级、目标对齐的上下文压缩框架，通过定制的奖励设计和文档级推理来优化这三个目标的平衡。LEAN首先经过监督学习预热以建立证据感知策略，随后通过目标对齐的强化学习实现良好的平衡，该强化学习将答案质量和压缩率作为统一的反馈信号。实证结果表明...

    arXiv:2612.03679v1 Announce Type: cross  Abstract: Effective context compression for Retrieval-Augmented Generation (RAG) requires a careful balance among three competing objectives: preserving evidence for accurate answer generation, achieving substantial context reduction, and minimizing latency introduced by the compression process. However, existing approaches struggle to harmonize these aspects, relying either on heuristic supervision or on large language models (LLMs), which fail to serve sufficient compression and incur considerable latency overhead. In this paper, we introduce LEAN, a lightweight, goal-aligned context compression framework that optimizes this triad of objectives through a tailored reward design and document-level inference. LEAN undergoes supervised warm-up to establish an evidence-aware policy and achieves a favorable balance through goal-aligned reinforcement learning, which employs answer quality and compression rate as a unified feedback signal. Empirical e
    
[^76]: C-PHAST：用于结构化动力学迁移的组合式端口哈密顿世界模型

    C-PHAST: Compositional Port-Hamiltonian World Models for Structured Dynamics Transfer

    [https://arxiv.org/abs/2612.03677](https://arxiv.org/abs/2612.03677)

    C-PHAST是一种组合式端口哈密顿世界模型，通过将组件的能量存储/耗散规律与其相互作用机制解耦，可以在无需重新训练的情况下预测物理系统在结构变更（如电网重构或部件跨机器人复用）后的行为，并能为候选配置的比较提供可证明的预测保证。

    

    预测物理系统在发生结构变更后的行为（例如将一台新发电机接入电网，或在另一台机器人上复用腿部模型）非常困难，因为所提出的新配置没有训练数据，而直接对其进行测试则存在失败风险。我们提出了C-PHAST，这是一种组合式的端口哈密顿（port-Hamiltonian）世界模型，它将组件如何存储与耗散能量同组件之间如何相互作用分离开来。重复出现的组件共享同一个学习到的局部动力学规律，而保功率的互连方式可以在无需重新训练的情况下将这些组件组装成新的配置，并能从部分测量历史中推断隐藏的初始状态。对于已知的线性系统，我们确立了一个组件的阻尼何时会耗散另一个组件的能量，以及现有的传感器何时能改善对其他位置隐藏状态的估计。我们还推导出了误差边界，在该边界内预测结果能够证明两个候选配置中哪一个表现更好。在微电网重构、部分……（摘要在此处被截断）

    arXiv:2612.03677v1 Announce Type: cross  Abstract: Predicting how a physical system behaves after a structural change, such as wiring a new generator into a power grid or reusing a leg model on another robot, is hard because the proposed configuration has no training data and testing it directly risks failure. We introduce C-PHAST, a compositional port-Hamiltonian world model that separates how components store and dissipate energy from how they interact. Repeated components share one learned local law, while power-preserving interconnections assemble them into new configurations without retraining and infer hidden starting states from partial measurement histories. For known linear systems, we establish when one component's damping drains energy from another and when an existing sensor improves estimation of a hidden state elsewhere. We also derive error margins under which predictions certify which of two proposed configurations scores better. Across microgrid reconfiguration, partia
    
[^77]: AutoCache：面向LLM前缀缓存压缩的智能体搜索

    AutoCache: Agentic Search for LLM Prefix Cache Compression

    [https://arxiv.org/abs/2612.03651](https://arxiv.org/abs/2612.03651)

    AutoCache是一个智能体驱动的框架，能够自动搜索并组合针对LLM前缀缓存的压缩与重建方案，在兼顾模型架构、工作负载特性和重建成本的前提下提升缓存存储效率，避免昂贵的重计算。

    

    存储和复用已计算的状态使LLM服务系统能够避免对共享前缀进行冗余的预填充计算，从而缩短首词生成时间。然而，随着上下文长度和可复用前缀数量的增长，有限的缓存容量迫使系统进行缓存驱逐和代价高昂的重计算，使得存储效率变得至关重要。现代混合架构在KV缓存之外还需维护循环状态和滑动窗口状态，这进一步加剧了该挑战，因此需要能够兼顾模型架构、工作负载特性和重建成本的压缩策略。我们提出了AutoCache，这是一个由智能体驱动的框架，能够自动发现针对前缀缓存的压缩与重建程序。给定模型、数据集和精度目标，AutoCache在庞大的压缩技术组合空间中进行探索，以组合有效的缓存压缩方案、改进现有方法，并发现数据感知与模型感知的……

    arXiv:2612.03651v1 Announce Type: new  Abstract: Storing and reusing computed states allows LLM serving systems to avoid redundant prefill computation for shared prefixes, reducing time to first token. As context lengths and the number of reusable prefixes grow, however, limited cache capacity forces evictions and expensive recomputation, making storage efficiency critical. This challenge is further complicated by modern hybrid architectures that maintain recurrent and sliding-window states in addition to KV caches, requiring compression strategies that account for model architecture, workload characteristics, and reconstruction cost. We present AutoCache, an agent-driven framework that automatically discovers compression and reconstruction programs for prefix caches. Given a model, dataset, and accuracy target, AutoCache explores a large combinatorial space of compression techniques to compose effective cache-compression recipes, refine existing methods, and discover data- and model-a
    
[^78]: PaRDi：学习基于离散扩散的保持与修订

    PaRDi: Learning to Preserve and Revise with Discrete Diffusion

    [https://arxiv.org/abs/2612.03638](https://arxiv.org/abs/2612.03638)

    PaRDi提出了一种从源画布出发的离散扩散图像编辑框架，让每个token可在同一动态过程中选择保留原值或经MASK状态反复修订，从而避免了传统“基于参考再生”方法对未编辑内容的重新生成及其引入的不必要漂移，支持局部与全图编辑。

    

    现有的图像编辑离散扩散方法通常将源图像编码为参考序列，并从一个完全掩码的画布上生成单独的目标图像——我们称之为“基于参考的再生”范式。这种范式迫使即使是本应保持不变的内容也被重新生成，可能引入不必要的漂移，例如编辑前景时背景发生变化，或编辑服装时面部发生变化。我们提出PaRDi，一种从源画布出发的离散扩散框架，在同一动态过程中统一建模内容保持与反复修订。每个token可以保留其原有取值，或在采用新值之前先经过MASK状态，且新生成的token仍可被进一步修订。这些异步更新产生了部分修订的画布，其中保留的源token与已完成的修订共同引导后续生成，从而同时支持局部编辑和全图编辑。借助端点条件桥（endpoint-conditioned bridges）……（摘要在此处被截断）

    arXiv:2612.03638v1 Announce Type: cross  Abstract: Existing discrete diffusion methods for image editing often encode the source as a reference sequence and generate a separate target from a fully masked canvas---a paradigm we call reference-based regeneration. This forces even content meant to remain unchanged to be generated again, potentially introducing unwanted drift, such as background changes during foreground edits or facial changes during clothing edits. We introduce PaRDi, a discrete diffusion framework that starts from the source canvas and models preservation and repeated revision within the same dynamics. Each token can retain its value or pass through MASK before taking a new value, and newly generated tokens remain eligible for further revision. These asynchronous updates produce partially revised canvases in which preserved source tokens and completed revisions jointly guide subsequent generation, supporting both local and image-wide edits. Endpoint-conditioned bridges,
    
[^79]: 在智能体驱动的生物信息学中使科学决策显式化

    Making Scientific Decisions Explicit in Agent-Driven Bioinformatics

    [https://arxiv.org/abs/2612.03627](https://arxiv.org/abs/2612.03627)

    该论文提出了VerioBench基准，通过290个人工审核案例评估智能体在生物信息学中的工作流选择与失败恢复能力，发现现有智能体在这些关键科学决策上表现不佳，并能够将决策失败与任务整体表现区分开来。

    

    可靠的智能体驱动的生物信息学需要符合科学问题的分析选择，以及能够保持预期分析的纠正措施。总体任务得分几乎无法揭示这些决策在何处失败。在此，我们引入VerioBench，用于在290个源自66个公开Snakemake工作流的人工审核案例中评估工作流选择与失败恢复能力。决策在固定上下文中进行测试，且预先隐去人工审核的答案。在五种智能体配置中，没有一种能在超过一半的选择任务中识别出经过审核的工作流，且大多数首次调用错误都将其排在前五名之外。在恢复任务中，仅有十分之一的回答匹配人工审核的诊断或操作。在另一个使用Verio运行的121个任务队列中，97个任务完成了其提交的目标，92个满足全任务标准。在记录的23个未通过案例中，有18个发生在目标完成之前。总体而言，这些评估能够将决策失败与其他失败区分开来。

    arXiv:2612.03627v1 Announce Type: new  Abstract: Reliable agent-driven bioinformatics requires analytical choices that fit the scientific question and corrective actions that preserve the intended analysis. Overall task scores reveal little about where these decisions fail. Here we introduce VerioBench to assess workflow selection and failure recovery in 290 human-reviewed cases derived from 66 public Snakemake workflows. Decisions are tested in fixed contexts with reviewed answers withheld. Across five agent configurations, none identified the reviewed workflow in more than half of selection tasks, and most first-call errors placed it outside the top five. In recovery, one response in ten matched only the reviewed diagnosis or action. In a separate 121-task cohort run with Verio, 97 tasks completed their submitted targets and 92 met the whole-task criterion. Of 23 recorded non-passes, 18 occurred before target completion. Together, these evaluations distinguish decision failures from 
    
[^80]: KPG：卡尔曼策略梯度

    KPG: Kalman Policy Gradient

    [https://arxiv.org/abs/2612.03626](https://arxiv.org/abs/2612.03626)

    提出卡尔曼策略梯度（KPG）算法，通过卡尔曼滤波递推将策略更新转化为递归状态估计问题，在无需显式矩阵求逆的情况下实现与自然策略梯度（NPG）数学等价的更新方向，并证明了其达到NPG水平的收敛速率与样本复杂度保证，比原始PG提升一个数量级。

    

    我们提出了卡尔曼策略梯度（Kalman Policy Gradient, KPG），这是一种新颖的策略优化算法，它将策略更新表述为一个递归状态估计问题。通过利用卡尔曼滤波递推，KPG无需显式矩阵求逆即可持续维护逆预条件子矩阵的运行估计。我们严格证明了由此得到的更新在数学上等价于自然策略梯度（Natural Policy Gradient, NPG）方向。在理论方面，我们建立了平稳收敛保证，达到ε-平稳点的样本复杂度为 $\mathcal{O}(\varepsilon^{-2})$，这与PG和NPG方法的标准速率相匹配。此外，在标准正则性假设下，我们提供了全局收敛保证，样本复杂度为 $\mathcal{O}(\varepsilon^{-3})$，与NPG相当，并且比原始PG提高了一个数量级。在实证方面，我们在多样化的（一组任务上）对KPG进行了评估。

    arXiv:2612.03626v1 Announce Type: cross  Abstract: We introduce \textbf{Kalman Policy Gradient (KPG)}, a novel policy optimization algorithm that formulates policy updates as a recursive state estimation problem. By leveraging the Kalman filtering recursion, KPG maintains a running estimate of the inverse preconditioner matrix without explicit matrix inversion. We prove rigorously that the resulting updates are mathematically equivalent to the Natural Policy Gradient (NPG) direction. On the theoretical side, we establish stationary convergence guarantees with a sample complexity of $\mathcal{O}(\varepsilon^{-2})$ to reach an $\varepsilon$-stationary point, which matches standard rates for both PG and NPG methods. Furthermore, under standard regularity assumptions, we provide global convergence guarantees with a sample complexity of $\mathcal{O}(\varepsilon^{-3})$, which matches NPG and improves over vanilla PG by one order of magnitude. Empirically, we evaluate KPG on a diverse set of 
    
[^81]: 面向教学组件生命周期的规范驱动AI集成：将规范驱动开发映射为教师的AI智能体技能

    Specification-Driven AI Integration for the Educational Component Lifecycle: Mapping Spec-Driven Development to AI-Agent Skills for Teachers

    [https://arxiv.org/abs/2612.03603](https://arxiv.org/abs/2612.03603)

    本文提出edu-spec工具，将软件领域的规范驱动开发（SDD）理念映射到教学组件的生命周期中，为教师的AI智能体配备一套对应技能，使其能够感知课程的规范背景并规范地创建和管理教学材料。

    

    教师越来越多地使用AI智能体来准备教学大纲、讲义、作业和评估工具，然而通用智能体并不了解课程的规范性背景，将各种异构的教学产物一视同仁，并且把创建的文件视为已经完成的工作。规范驱动开发（SDD）为软件智能体提供了这样的纪律性，但其概念以软件产品为前提。本文将规范驱动开发映射到教学组件的生命周期上，并提出了edu-spec——一个为教师的AI智能体配备相应技能的工具。该映射将用户故事、功能需求和验收标准分别替换为教育需求、实施需求和符合性标准；将一个连贯的工作整体视为一个版本；区分继承自专业的学习成果与在规范中定义的详细组件级学习成果；并引入了一种对学期敏感的教学组件配置文件作为……

    arXiv:2612.03603v1 Announce Type: new  Abstract: Teachers increasingly use AI agents to prepare syllabi, lectures, assignments, and assessment instruments, yet a general-purpose agent has no notion of the normative context of a course, treats heterogeneous artifacts alike, and regards a created file as finished work. Specification-driven development (SDD) gives software agents such discipline, but its concepts presuppose a software product. This paper maps SDD onto the life cycle of an educational component and presents edu-spec, a tool that equips a teacher's AI agent with a matching set of skills. The mapping replaces the user story, functional requirements, and acceptance criteria by the educational need, implementation requirements, and conformance criteria; treats a coherent body of work as an edition; distinguishes inherited programme learning outcomes from detailed component outcomes defined in a specification; and introduces a semester-sensitive Educational Component Profile as
    
[^82]: 面向基于存内计算的深度学习加速器的神经架构搜索

    Neural Architecture Search for In-memory Computing-based Deep Learning Accelerators

    [https://arxiv.org/abs/2612.03598](https://arxiv.org/abs/2612.03598)

    该论文提出利用硬件感知神经架构搜索（HW-NAS）为基于存内计算（IMC）的深度学习加速器自动探索高效的神经网络架构，以解决其软硬件协同设计中设计空间庞大、手动优化不可行的问题。

    

    人工智能的快速发展和神经网络模型日益增长的复杂性，推动了对能够应对功耗和资源受限部署场景的高效硬件架构的需求。在此背景下，存内计算（IMC）的出现成为一种极具前景的技术。近年来，IMC的器件、电路和架构取得了显著发展。然而，在此类架构上进行设计、实现和部署的复杂性，要求构建一个精心编排的软硬件协同设计工具链。该工具链必须支持覆盖器件、电路、芯片、编译器、软件和神经网络设计在内的整个技术栈的IMC感知优化。所涉及设计空间的复杂性和庞大规模使得手动优化变得不切实际且充满挑战。为应对这些挑战，硬件感知神经架构搜索（HW-NAS）应运而生……

    arXiv:2612.03598v1 Announce Type: cross  Abstract: The rapid growth of Artificial Intelligence (AI) and the increasing complexity of neural network models are driving demand for efficient hardware architectures that can address power- and resource-constrained deployments. In this context, the emergence of in-memory Computing (IMC) stands out as a promising technology. IMC devices, circuits, and architectures have seen significant development recently. However, the intricate nature of designing, implementing and deploying on such architectures necessitates a well-orchestrated hardware-software co-design toolchain. This toolchain must facilitate IMC-aware optimizations across the entire stack encompassing devices, circuits, chips, compilers, software, and neural network design. The complexity and sheer size of the design space involved renders manual optimizations impractical and challenging. To mitigate these challenges, Hardware-Aware Neural Architecture Search (HW-NAS) has emerged as 
    
[^83]: 探索性解码：在连续行为空间中导航以实现多样化的开放式大语言模型生成

    Exploratory Decoding: Navigating Continuous Behavioral Spaces for Diverse Open-Ended LLM Generation

    [https://arxiv.org/abs/2612.03587](https://arxiv.org/abs/2612.03587)

    提出探索性解码框架，通过将模型的概念条件行为蒸馏为软提示原型，在连续行为概念空间而非离散提示空间中探索新颖行为方向，从而突破大语言模型开放式生成中同质化的局限。

    

    大语言模型（LLM）在开放式任务中往往生成同质化的输出，限制了其支持创意探索的能力。在本文中，我们观察到单纯增加模型规模无法提升LLM输出的多样性，这表明创造力代表了超越传统LLM缩放定律的一个独特能力维度。现有方法要么通过高温在token层面引入非结构化的随机性，要么依赖从模型本身采样的离散文本概念提示，这些方法都难以探索出模型主导生成模式之外的新颖行为。因此，我们提出了探索性解码，这是一个通过探索连续行为概念空间而非离散提示空间来改进多样化生成的框架。我们的核心思想是将模型的概念条件行为蒸馏为软提示原型，并通过……（原文摘要在此处截断）

    arXiv:2612.03587v1 Announce Type: new  Abstract: Large Language Models (LLMs) often generate homogeneous outputs for open-ended tasks, limiting their ability to support idea exploration. In this paper, we observe that simply increasing model scale fails to improve the diversity of LLM outputs, suggesting that creativity represents a distinct capability dimension beyond the traditional LLM scaling laws. Existing approaches either introduce unstructured randomness at the token level through high temperature or rely on discrete textual concept prompts sampled from the model itself, which fail to explore novel behaviors beyond the model's dominant generation modes. Therefore, we introduce Exploratory Decoding, a framework that improves diverse generation by exploring a continuous behavioral concept space rather than discrete prompt space. Our key idea is to distill the model's concept-conditioned behaviors into soft-prompt prototypes and synthesize novel behavioral directions through the c
    
[^84]: 正确的意图，恶意的行动：面向模型上下文协议工具调用的意图绑定授权

    Right Intent, Malicious Action: Intent-Bound Authorization for Model Context Protocol Tool Calls

    [https://arxiv.org/abs/2612.03586](https://arxiv.org/abs/2612.03586)

    该论文提出了一种将MCP工具调用与用户任务绑定的授权机制，通过任务级签名“通行证”限制调用范围，并用本地“检查器”模型甄别任务内滥用行为，将提示注入攻击成功率从100%降至最多4.2%，同时保持85%以上的良性调用可用。

    

    一个遵循隐藏在工具结果中的指令的LLM智能体，可能会滥用它本被授权调用的工具。模型上下文协议的授权机制无法阻止这一点，因为它在令牌签发时就决定了客户端可以调用哪些工具，而从不了解用户实际提出的任务。我们将每次调用绑定到该任务上：一个可信签发者签署一份针对每个任务的“通行证”，其中列出允许使用的工具和资源；SemFW是一个MCP代理，它会拒绝通行证之外的任何调用，询问一个本地模型（即“检查器”）剩余的调用是否服务于该任务，并将被标记的高风险调用发送给经过身份验证的人类审核者。在一个固定语料库上，通行证检查阻止了所有被测试的范围和资源提升攻击，检查器将范围内滥用攻击的成功率从100%降低到最多4.2%，同时放行了85.3%到88.2%的良性调用。两个已有的防御方案要么过于严格，要么过于宽松。在来自AgentDojo基准的多步会话中，Gemma检查器……（摘要在此处截断）

    arXiv:2612.03586v1 Announce Type: cross  Abstract: An LLM agent that follows instructions hidden in a tool result can misuse a tool it is authorized to call. Model Context Protocol (MCP) authorization does not prevent this, because it decides at token issuance which tools a client may call and never sees the task the user asked for. We bind each call to that task. A trusted issuer signs a per-task passport listing the permitted tools and resources; SemFW, an MCP proxy, rejects any call outside the passport, asks a local model, the inspector, whether the remaining calls serve the task, and sends flagged high-risk calls to an authenticated human. On a fixed corpus, the passport checks stopped every tested scope and resource escalation, and the inspector cut attack success on in-scope misuse from 100% to at most 4.2% while passing 85.3-88.2% of benign calls. Two prior defenses were either too strict or too permissive. In multi-step sessions from the AgentDojo benchmark, the Gemma inspecto
    
[^85]: 在较小GPU上微调大模型：逐层流式传输模型（Layer-Streamed QLoRA）能否媲美标准QLoRA？

    Fine-Tuning Large Models on Smaller GPUs: Does Streaming the Model One Layer at a Time (Layer-Streamed QLoRA) Match Standard QLoRA?

    [https://arxiv.org/abs/2612.03585](https://arxiv.org/abs/2612.03585)

    本文提出Layer-Streamed QLoRA方法，通过在CPU和GPU之间逐层流式传输模型来显著降低微调大型量化语言模型所需的峰值GPU内存，并与标准QLoRA进行了系统性比较。

    

    微调可以将预训练大语言模型（LLM）适配到特定任务和领域，但全参数微调需要大量的GPU内存和计算资源。低秩适应（LoRA）通过冻结预训练权重并学习轻量级低秩矩阵来解决这一局限。QLoRA进一步降低了内存需求，它将冻结的模型权重量化为4位精度，同时保留可训练的LoRA适配器。然而，微调大型量化模型仍然受限于GPU内存容量。Layer-Streamed QLoRA通过一次仅在GPU内存中保留模型的一部分层，并在前向和反向传播过程中按需在CPU和GPU之间传输层，来应对这一挑战。这种方法降低了峰值GPU内存占用，代价是额外的数据传输开销。我们在来自Phi-3、Qwen3和Qwen3系列的十二种配置上，对标准QLoRA和层流式QLoRA进行了比较。

    arXiv:2612.03585v1 Announce Type: cross  Abstract: Fine-tuning adapts pretrained large language models (LLMs) to specific tasks and domains, but full-parameter fine-tuning requires substantial GPU memory and computational resources. Low-Rank Adaptation (LoRA) addresses this limitation by freezing pretrained weights and learning lightweight low-rank matrices. QLoRA further reduces memory requirements by quantizing the frozen model weights to 4-bit precision while maintaining trainable LoRA adapters. However, fine-tuning large quantized models are still constrained by GPU memory capacity. Layer-Streamed QLoRA addresses this challenge by keeping only a subset of model layers in GPU memory at a time and transferring layers between CPU and GPU as they are needed during the forward and backward passes. This reduces peak GPU memory use, at the cost of additional data-transfer overhead. We compare standard QLoRA and layer-streamed QLoRA on twelve configurations from the Phi-3, Qwen3, and Qwen3
    
[^86]: 远，而不仅是长：是什么限制了长上下文推测解码

    Far, Not Just Long: What Limits Long-Context Speculative Decoding

    [https://arxiv.org/abs/2612.03576](https://arxiv.org/abs/2612.03576)

    长上下文推测解码中草稿模型接受率骤降的主因并非输入过长，而是所需文本超出了草稿模型的有效范围；据此提出无需训练、无损的 FreeLong 方法，通过将关键文本移入有效范围来恢复大部分接受率。

    

    推测解码可以加速大语言模型：一个小型草稿模型提出若干词元，目标模型则用一步完成验证。然而，广泛使用的草稿模型在长输入上的接受率会急剧下降，而目标模型本身却能很好地处理这些长输入。我们发现这种下降主要来自“距离”：当草稿模型所需的文本位于其有效范围内（即它在训练中遇到过的最远距离、也是其注意力所能覆盖的距离）时，草稿模型能保持原有的接受率；而一旦所需文本位于更靠后的位置，接受率就会大幅下降。更长的输入本身也会降低接受率，但影响较小。我们在多个目标模型的 EAGLE-3、DFLash 和 DSpark 草稿模型上观察到了这一“邻近定律”，无论该有效范围是由训练还是由注意力窗口决定的。由此引出一个“放置原则”：当方法能将所需文本放置在有效范围内时，就能恢复大部分损失的接受率。作为应用该原则的一种方式，我们提出了 FreeLong，这是一种无需训练且无损的方法，它通过移动……（原文截断）

    arXiv:2612.03576v1 Announce Type: cross  Abstract: Speculative decoding speeds up large language models: a small drafter proposes several tokens, and the target model verifies them in one step. However, the acceptance of widely used drafters drops sharply on long inputs that the target handles well. We find that this drop comes mainly from distance: a drafter keeps its acceptance while the text it needs lies well within its effective range, the farthest distance it met in training and can attend to, and loses much of it once this text lies farther back. A longer input also lowers acceptance, but less. We observe this proximity law in EAGLE-3, DFlash and DSpark drafters of several targets, whether training or an attention window sets the range. It leads to a placement principle: a method restores much of the lost acceptance when it places the needed text within the effective range. As one way to apply this principle, we propose FreeLong, a training-free and lossless method that moves th
    
[^87]: 损失景观分析库1.3版本：嵌入分布分析指标

    Loss Landscape Analysis library version 1.3: embedding distribution analysis metrics

    [https://arxiv.org/abs/2612.03570](https://arxiv.org/abs/2612.03570)

    LLA库1.3版本新增了四种嵌入分布分析指标，用以解决损失景观几何分析在域偏移情况下无法解释神经网络泛化行为的问题。

    

    神经网络（NN）的泛化能力对其工业应用至关重要。虽然目前存在关于高泛化训练方法的经验规则，但仍缺乏成熟完善的方法论。已有研究表明，损失景观的曲率和神经网络Hessian矩阵的性质可以为神经网络的泛化提供重要见解。损失景观分析（LLA）是一个PyTorch库，用于辅助对神经网络的损失景观和Hessian矩阵进行可视化与分析，重点在于泛化准则的评估。然而，在某些情况下，几何分析无法解释泛化行为，这通常是由域偏移（数据集变化）下现有类簇分布与真实类簇分布之间的不一致所导致的。为解决这一问题，最新的LLA 1.3更新中加入了四种嵌入分布分析指标。通过使用在CINIC-10数据集上训练的ViT-S模型的不同检查点进行的测试清晰（摘要在此处被截断）

    arXiv:2612.03570v1 Announce Type: cross  Abstract: Generalization of neural networks (NN) is vital for their industrial applications. Whereas empirical rules for high generalization training methods do exist, there is still no well-established methodology. It has been shown that curvature of loss landscapes and properties of NN Hessian can provide important insights into NN generalization. Loss Landscape Analysis (LLA) is a PyTorch library which facilitates visualization and analysis of loss landscapes and Hessian of NNs, with emphasis on generalization criteria evaluation. However, there are cases when geometry analysis cannot explain generalization behavior, which is often caused by misalignment between existing and real class cluster distributions under domain shift (dataset change). To address this issue, four embedding distribution analysis metrics are included in the latest LLA 1.3 update. Tests performed using different checkpoints of ViT-S model trained on CINIC-10 dataset clea
    
[^88]: 基于蒙特卡洛树搜索的即席证明自动化

    Ad hoc proof automation via Monte Carlo tree search

    [https://arxiv.org/abs/2612.03569](https://arxiv.org/abs/2612.03569)

    本文提出了一种基于蒙特卡洛树搜索的自动化证明框架，将数学估计的证明问题建模为预序状态空间上的容许动作，并成功应用于索伯列夫空间乘积估计、稳态磁流体动力学中的三线性形式以及Gowers范数估计。

    

    我们提出了一个利用蒙特卡洛树搜索自动构建数学估计证明的框架。证明问题通过一个预序状态空间以及对应于已知数学引理有效应用的容许动作来表示。该方法针对索伯列夫空间中的乘积估计进行了详细展开，并在一个基本乘积估计以及源自稳态磁流体动力学的三线性形式上进行了测试。作为第二个示例，我们将同一框架应用于通过迭代柯西–施瓦茨不等式获得的Gowers范数估计。

    arXiv:2612.03569v1 Announce Type: new  Abstract: We introduce a framework for the automated construction of proofs of mathematical estimates using Monte Carlo tree search. Proof problems are represented by a preordered state space together with admissible actions corresponding to valid applications of known mathematical lemmata. The method is developed in detail for multiplication estimates in Sobolev spaces and tested on both a basic product estimate and a trilinear form arising in stationary magnetohydrodynamics. As a second illustration, we apply the same framework to Gowers norm estimates obtained through iterated Cauchy--Schwarz inequalities.
    
[^89]: 《寄生智能体攻击：强制执行MCP到内核的能力边界》

    Living-off-the-Agent: Enforcing MCP-to-Kernel Capability Boundaries

    [https://arxiv.org/abs/2612.03557](https://arxiv.org/abs/2612.03557)

    该论文提出LotAGuard，一个基于Linux eBPF与Windows Sysmon/ETW的亚毫秒级跨层运行时监控系统，通过形式化“寄生智能体”攻击并强制执行MCP工具调用到操作系统内核的能力边界，来检测和防御针对自主编码智能体的跨边界攻击与包络内语义攻击。

    

    通过模型上下文协议连接的自主编码智能体通常需要生成shell、运行测试套件、编辑配置文件并打开网络套接字，这使得正常的软件工程活动在终端检测与响应工具看来类似于后渗透攻击行为。我们形式化了“寄生智能体”攻击，并明确界定了两类攻击的边界：一类是跨边界攻击（包括无依据的密钥读取、持久化写入、异步子进程或IPC逃逸，以及可在操作系统和协议层观测到的休眠规则触发），另一类是包络内语义攻击（授权文件中的逻辑缺陷以及通过已批准端点搭载传输的数据）。我们提出了LotAGuard，一个基于Linux eBPF和Windows Sysmon/ETW的亚毫秒级跨层运行时监控系统，其构建围绕三个核心机制：（1）实例安全、内存受限的因果归因，将MCP工具调用与操作系统进程树关联，并可跨越响应后逃逸进行追踪……（原文摘要在此处截断）

    arXiv:2612.03557v1 Announce Type: cross  Abstract: Autonomous coding agents connected via the Model Context Protocol (MCP) routinely spawn shells, run test suites, edit configuration files, and open network sockets, making normal software engineering look like post-exploitation activity to Endpoint Detection and Response (EDR) tools. We formalize Living-off-the-Agent (LotA) compromises and establish a clear boundary between Class-I cross-boundary attacks (ungrounded secret reads, persistence writes, asynchronous child or IPC escapes, and dormant rule triggers observable at the OS and protocol layers) and Class-II in-envelope semantic attacks (logic bugs in authorized files and data piggybacking over approved endpoints).   We present LotAGuard, a sub-millisecond cross-layer runtime monitor for Linux eBPF and Windows Sysmon/ETW built around three mechanisms: (1) incarnation-safe, memory-bounded causal attribution linking MCP tool calls to OS process trees across post-response escapes, ra
    
[^90]: 真实-仿真-真实的苹果采摘：基于系统辨识的定向域随机化

    Real-to-Sim-to-Real Apple Picking: Targeted Domain Randomization via System Identification

    [https://arxiv.org/abs/2612.03552](https://arxiv.org/abs/2612.03552)

    该论文提出了一个可变形的苹果采摘仿真器，利用真实苹果树代理数据通过系统辨识估计仿真参数分布，实现定向域随机化，从而在仿真中学习力反馈采摘策略并有效缩小仿真到现实的差距。

    

    自动化苹果采摘仍然是机器人技术中一个具有挑战性的领域，原因在于树木结构变化巨大，且树枝和树干具有可变形性。虽然数据驱动的操作策略提供了一种有前景的解决方案，但训练鲁棒的采摘策略需要大量交互数据，而对于季节性生长的苹果来说，这些数据难以获取。仿真为数据生成提供了一种可扩展的替代方案，但现有模拟器难以捕捉真实树木的柔顺特性，由此产生的仿真到现实的差距使得学习到的策略无法可靠地部署到物理硬件上。在这项工作中，我们提出了一个可变形的苹果采摘模拟器，并在仿真中学习了一种基于力反馈的苹果采摘策略。为了改进策略学习，我们没有采用无约束的随机化，而是利用来自物理苹果树代理的数据，通过系统辨识来估计仿真参数的分布。与在广泛（原文在此处截断）

    arXiv:2612.03552v1 Announce Type: cross  Abstract: Automated apple harvesting remains a challenging domain for robotics due to large variation in tree structures and deformable branches and stems. While data-driven manipulation strategies offer a promising solution, training robust picking policies requires vast amounts of interaction data that are difficult to obtain for apples that grow seasonally. Simulation provides a scalable alternative for data generation, but existing simulators poorly capture the compliance of real trees, creating a sim-to-real gap that prevents learned policies from being deployed reliably on physical hardware. In this work, we present a deformable apple-picking simulator and learn a force-feedback apple picking policy in simulation. For improved policy learning, rather than unconstrained randomization, we use system identification to estimate a distribution over simulation parameter using data from a physical apple tree proxy. Compared to training on widely 
    
[^91]: 从世界动力学到任务进度：面向具身决策的任务状态世界模型

    From World Dynamics to Task Progress: Task-State World Models for Embodied Decision-Making

    [https://arxiv.org/abs/2612.03548](https://arxiv.org/abs/2612.03548)

    提出W2P框架，通过任务状态世界模型将环境动力学转化为以指令为条件的任务进度潜在动态过程，从而为具身决策提供可靠的任务完成评估与终止判断。

    

    长时程具身任务需要有效的动作选择和可靠的任务完成度评估。现有基于多模态大语言模型（MLLM）的方法根据指令和交互历史进行决策，但通常缺乏对任务进度动态的显式建模，限制了可靠的任务完成评估和终止判断。以环境为中心的世界模型能够预测环境变化，然而环境动态并不等同于任务进度，仅凭这类预测不足以判定任务是否完成。为此，我们提出了“从世界动力学到任务进度”（W2P），一个以任务状态为驱动的可靠具身决策框架。我们将任务进度建模为一个以指令为条件、由观测和已执行动作驱动的潜在动态过程。任务状态世界模型维护一个持续演化的任务状态，并以动作为条件预测后续状态，从而提供时间维度上的证据……

    arXiv:2612.03548v1 Announce Type: new  Abstract: Long-horizon embodied tasks require effective action selection and reliable task-completion assessment. Existing methods based on multimodal large language models (MLLMs) make decisions from instructions and interaction histories, but typically lack explicit modeling of task-progress dynamics, limiting reliable completion assessment and termination. Environment-centric world models predict environmental changes, yet environmental dynamics are not equivalent to task progress, and such predictions alone are insufficient to determine task completion. To this end, we propose World Dynamics to Task Progress (W2P), a task-state-driven framework for reliable embodied decision-making. We formulate task progress as an instruction-conditioned latent dynamical process driven by observations and executed actions. A Task-State World Model maintains an evolving task state and predicts subsequent states conditioned on actions, providing temporal eviden
    
[^92]: SnapAct：面向长时程视觉-语言-动作模型的高效视觉-动作记忆

    SnapAct: Efficient Visual-Action Memory for Long-Horizon Vision-Language-Action Models

    [https://arxiv.org/abs/2612.03522](https://arxiv.org/abs/2612.03522)

    SnapAct 通过在策略调用时拍摄快照作为视觉锚点，并用自监督重构将锚点间的动作压缩为标记，生成轻量的视觉-动作记忆，使 VLA 模型能低开销地记住“看过什么、做过什么”，从而更好地完成长时程操作任务。

    

    长时程依赖记忆的操作任务要求视觉-语言-动作（VLA）模型记住过去的观察和已执行的动作。现有方法通过附加记忆模块来维护视觉历史，但向记忆状态中添加更多帧会增加计算和存储开销，却不一定带来性能提升，而且仅靠视觉历史无法记录机器人做过什么。本文提出 SnapAct，一种高效的 VLA 记忆框架，通过视觉-动作标记实现轻量且信息丰富的记忆。SnapAct 在每次策略调用时拍摄一张快照作为视觉锚点，并训练一个自监督动作模块，通过重构将锚点之间执行的动作总结为一个标记。这些视觉-动作标记支持记忆增强的策略学习，使 VLA 成为一种以过去所见和所作为条件的历史感知策略。在两个长时程任务上的大量实验……（摘要在此处截断）

    arXiv:2612.03522v1 Announce Type: cross  Abstract: Long-horizon memory-dependent manipulation requires Vision-Language-Action (VLA) models to remember past observations and executed actions. While existing methods attach a memory module to maintain visual history, adding more frames to their memory state increases computation and storage overhead without necessarily improving performance, and visual history alone does not record what the robot has done. In this paper, we propose SnapAct, an efficient VLA memory framework that achieves a lightweight and informative memory via visual-action tokens. SnapAct takes a snapshot as a visual anchor at each policy call, and trains a self-supervised action module to summarize the actions executed between these anchors into a token through reconstruction. These visual-action tokens enable memory-enhanced policy learning, turning the VLA into a history-aware policy conditioned on what it saw and did before. Extensive experiments on two long-horizon
    
[^93]: 蒙太奇风险：探究文本到视频生成中的涌现性语义危害

    The Montage Risk: Probing Emergent Semantic Harms in Text-to-Video Generation

    [https://arxiv.org/abs/2612.03512](https://arxiv.org/abs/2612.03512)

    该论文受电影蒙太奇理论启发，首次提出“蒙太奇风险”这一新型安全威胁，揭示局部无害的视频片段可通过时序拼接在整体上涌现出有害语义，并归纳出语义锚定、状态突变和时空交织三种叙事模式，实验证明主流T2V模型会大量生成此类有害内容。

    

    随着高质量AI生成视频在社交媒体平台上的广泛传播，其潜在安全风险日益受到关注。然而，在文本到视频生成中，隐性有害语义如何通过时间关系涌现的叙事机制尚缺乏充分刻画。受电影艺术理论“蒙太奇”的启发，我们定义了一种新颖的安全风险，称为“蒙太奇风险”。这种现象发生在局部良性或中性的视频片段通过时序关联被拼接在一起，从而诱发或放大全局有害语义之时。具体而言，我们将这种风险系统化为三种叙事模式：语义锚定、状态突变和时空交织。在六个主流T2V模型上开展的大量实验表明，这些模式会产生大量令人不安的内容。仅以Veo3-fast为例，84.9%的生成视频在蒙太奇风险方面被评定为有害。

    arXiv:2612.03512v1 Announce Type: cross  Abstract: With the widespread dissemination of high-quality AI-generated videos on social media platforms, their potential safety risks have drawn increasing attention. However, the narrative mechanisms through which implicit harmful semantics emerge from temporal relationships in T2V generation remain insufficiently characterized. Inspired by the cinematographic theory of "Montage", we define a novel safety risk termed "Montage Risk". This phenomenon occurs when locally benign or neutral video segments are concatenated to induce or amplify globally harmful semantics through temporal correlation. Specifically, we systematize this risk into three narrative patterns: Semantic Anchoring, State Mutation, and Spatiotemporal Interleaving. Extensive experiments across six mainstream T2V models reveal that these patterns produce a substantial volume of disturbing content. For Veo3-fast alone, 84.9% of generated videos are rated as harmful on Montage Ris
    
[^94]: Mixtillation：在任意空间中从多教师模型实现少步数像素生成

    Mixtillation: Few-Step Pixel Generation from Many Teachers in Any Space

    [https://arxiv.org/abs/2612.03511](https://arxiv.org/abs/2612.03511)

    提出Mixtillation方法，将异构教师蒸馏建模为“一个先验教师定义分布、多个裁判教师倾斜偏好”的奖励机制，无需空间映射或额外网络即可将潜空间和像素空间的多个教师蒸馏为单一最先进的少步数像素生成器。

    

    少步数图像生成器通常从单一教师模型蒸馏而来。结合互补的教师模型是理想的做法，但教师模型之间往往在架构、分辨率、甚至生成空间（潜空间或像素空间）上存在差异。我们将从异构教师模型蒸馏的过程视为奖励倾斜：其中一个教师模型作为先验，定义学生模型所学习的分布，而其他每个教师模型作为裁判，将该分布向各自的偏好方向倾斜。我们认为这种划分是自然的，因为不同教师模型之间的分布可能相互冲突，而奖励则可以简单地相加。我们的方法 Mixtillation 将多个异构教师模型蒸馏到一个像素学生模型中，无需学习空间之间的映射，也无需为额外的裁判训练额外网络。在三个教师模型的所有26种角色分配实验中，我们发现只需一个先验即可。以一个30亿参数的像素模型作为先验，一个潜空间模型和一个512²像素模型作为裁判，我们获得了最先进的少步数像素生成器，该生成器……

    arXiv:2612.03511v1 Announce Type: cross  Abstract: Few-step image generators are distilled from a single teacher. Combining complementary teachers is desirable, but they often differ in architecture, resolution, and even generation space, latent or pixels. We view distillation from heterogeneous teachers as reward tilting: one teacher, the prior, defines the distribution the student learns, and every other teacher, as a judge, tilts it towards its preferences. We argue that this split is natural because distributions may conflict across teachers, whereas rewards simply add. Our method, Mixtillation, distills multiple heterogeneous teachers into one pixel student without needing a learned mapping between spaces or extra trained networks for additional judges. Over all 26 role assignments of three teachers, we find that one prior suffices. With a 3B pixel model as the prior, and a latent model and a $512^2$ pixel model as judges, we obtain a state-of-the-art few-step pixel generator that
    
[^95]: 智能体控制即代码：一种跨平面智能体治理的声明式规范

    Agent Control as Code: A Declarative Specification for Cross-Plane Agent Governance

    [https://arxiv.org/abs/2612.03493](https://arxiv.org/abs/2612.03493)

    该论文提出智能体控制即代码（ACaC），一种独立于实现的声明式治理契约，通过硬性策略、强制指令、可废止准则和事后义务四个原语统一分散的智能体运行规则，并从理论上证明了其覆盖性与安全性保证。

    

    自主AI系统常常将运行规则分散在推理框架、授权网关、协调服务和执行目标之中。这种规范性碎片化破坏了跨平面的一致性，导致权限漂移（允许未授权操作）或裁量丧失（阻止已授权操作）。我们提出智能体控制即代码（ACaC），这是一种独立于实现的契约，建立在四个原语之上 N = (H, M, T, O)：硬性策略、强制指令、可废止准则和事后义务。ACaC将部分可观测性正确性、组合式覆盖以及范围化推理复用与基于AST派生的对比式拒绝相统一；在给定假设下，我们证明了承诺边界覆盖、排空安全性、统一的模式索引全局安全性，以及预检包络下的条件性行为自主性损失降低。对照独立预言机，原生Cedar评估在6,144个有界状态上完全一致（5/5缺陷被捕获……）

    arXiv:2612.03493v1 Announce Type: new  Abstract: Autonomous AI systems often scatter operational rules across reasoning harnesses, authorization gateways, coordination services, and execution targets. This normative fragmentation breaks cross-plane alignment, causing authority drift (admitting unauthorized actions) or discretion loss (blocking delegated ones). We introduce Agent Control as Code (ACaC), an implementation-independent contract over four primitives $N = (H, M, T, O)$: hard policies, mandates, defeasible tenets, and post-action obligations. ACaC unifies partial-observability correctness, compositional coverage, and scoped reasoning reuse with AST-derived contrastive refusals; under stated assumptions, we prove commitment-boundary coverage, draining safety, unified mode-indexed global safety, and conditional behavioral autonomy-loss reduction under preflight envelopes. Against independent oracles, native Cedar evaluation matches across 6,144 bounded states (5/5 defects caugh
    
[^96]: 在策略提取中继承利润分享的合理性：保持条件及其对几何衰减信用分配的启示

    Inheriting the Rationality of Profit Sharing in Policy Extraction: Preservation Conditions and Implications for Geometrically Decaying Credit Assignment

    [https://arxiv.org/abs/2612.03490](https://arxiv.org/abs/2612.03490)

    本文将利润分享合理性定理的适用范围从信用分配推广到策略提取，证明了保持最大信用规则集合的策略提取方法（如softmax选择、比例选择、加权最大似然估计等）能够继承局部合理性与全局合理性。

    

    本文通过将信用分配与策略提取相分离，推广了利润分享合理性定理的适用范围。我们将能够保持最大信用规则集合的策略提取方法定义为：在每一个已知的感知输入下，最大信用规则集合即最大概率规则集合的方法，并证明在原定理的假设条件下，这类方法继承了局部合理性与全局合理性，包括原合理性条件的必要性与充分性。在选择概率中保持信用严格顺序的方法构成了一个重要的子类。我们给出了比例选择、softmax选择和加权最大似然估计作为该子类的实例，并将采用均匀平局处理的贪心选择和ε-贪心选择作为保持最大规则集合但不一定严格保持信用顺序的方法。我们推导出了保持合理性的充分条件……（原文摘要在此处被截断）

    arXiv:2612.03490v1 Announce Type: cross  Abstract: This paper generalizes the scope of the Rationality Theorem of Profit Sharing (PS) by separating credit assignment from policy extraction. We define policy extraction methods that preserve the set of maximum-credit rules as the set of maximum-probability rules at every known sensory input, and show that, under the assumptions of the original theorem, such methods inherit Local Rationality and Global Rationality, including the necessity and sufficiency of the original rationality condition. Methods that preserve the strict order of credits in the selection probabilities form an important subclass. We present proportional selection, softmax selection, and weighted maximum likelihood estimation as examples of this subclass, and greedy and $\varepsilon$-greedy selection with uniform tie-breaking as maximum-rule-set-preserving methods that are not necessarily strictly credit-order preserving. We derive sufficient conditions for preserving r
    
[^97]: 分布式协同智能中利用机械良知对抗涌现风险的规范性学习

    Normative Learning with Mechanical Conscience against Emergent Risk in Distributed Collaborative Intelligence

    [https://arxiv.org/abs/2612.03487](https://arxiv.org/abs/2612.03487)

    该论文将先前提出的“机械良知”从运行时过滤器扩展为一种规范性学习方法：在不改变其方程的情况下，通过将“机械负罪感”信号与任务奖励分离，在强化学习过程中塑造智能体行为，并利用从观测结果学习的分类器评估规范，使负罪感仅在可预见的伤害时产生，从而应对分布式协同智能中不可避免的涌现风险。

    

    涌现特性——即任何组件都未被设计来产生的系统级行为——在学习机器中出现得远比在自然界中更快。在分布式协同智能（DCI）中，这使得涌现风险不可避免：智能体按照各自目标独立行动看似合理，但合在一起并随着时间推移，可能产生无人意图且任何静态规则都无法预见的后果。我们之前的工作提出了“机械良知”（MC），这是一个轨迹层面的规范性框架，其中一种依赖于上下文的偏差信号——“机械负罪感”——会在违反规范时累积，并被用作运行时过滤器。本文进一步发展了基于MC的规范性学习：在不改变其方程的前提下，MC泛函在强化学习过程中塑造智能体的行为，同时负罪感与任务奖励保持相互分离。规范由一个从观测结果中学习得到的分类器进行评估，因此只有可预见的伤害才会产生负罪感，而成对规范既表达了提供帮助的义务，也表达了……（原文摘要在此处截断）

    arXiv:2612.03487v1 Announce Type: new  Abstract: Emergent properties, system-level behaviours that no component was designed to produce, arise in learning machines far faster than in nature. In distributed collaborative intelligence (DCI), this makes emergent risk unavoidable: agents acting sensibly by their own objectives can, together and over time, produce outcomes no one intended and no static rule anticipated. Our earlier work introduced mechanical conscience (MC), a trajectory-level normative framework in which a context-dependent deviation signal, mechanical guilt, accumulates when norms are violated, and used it as a runtime filter. This paper develops normative learning with MC: without changing its equations, the MC functional shapes agents during reinforcement learning, with guilt kept separate from task reward. Norms are evaluated by a classifier learned from observed outcomes, so guilt arises only for foreseeable harm, and pairwise norms express duties to help as well as t
    
[^98]: 世界即提示：重写机器人观测以实现稳健的策略执行

    World-as-Prompt: Rewriting Robot Observations for Robust Policy Execution

    [https://arxiv.org/abs/2612.03472](https://arxiv.org/abs/2612.03472)

    WAP以域内参考图像和结构化外观描述作为提示，结合当前视角估计的深度，将发生视觉偏移的机器人观测重写为策略训练域内的RGB图像，使冻结的VLA/WAM策略无需重训练或新动作标注即可在光照、颜色、纹理等变化下稳健执行任务。

    

    视觉-语言-动作（VLA）与世界-动作模型（WAM）策略在光照、传感器噪声、物体颜色或工作区纹理发生变化时，可能在熟悉任务上失败。跨视觉条件收集带动作标注的轨迹并重新训练策略非常耗时；即使策略在个别变化上训练过，也可能在新组合上失败；而代理或规划器包装方式仍会让发生偏移的观测留在控制回路中。我们提出世界即提示（World-as-Prompt, WAP），它利用一张域内参考图像和结构化的外观描述来指定冻结策略所期望的视觉世界。一个“世界到世界”的转换器将该提示与从当前视角估计的深度相结合，渲染出处于策略训练域内的RGB观测，无需新的动作标注或策略更新。我们使用预训练的38B生成器实现WAP，并在RoboTwin2.0 Clean2Random以及LIBERO-Plus各配置的保留轨迹上进行评估。

    arXiv:2612.03472v1 Announce Type: new  Abstract: Vision-language-action (VLA) and world-action model (WAM) policies can fail at familiar tasks when lighting, sensor noise, object color, or workspace texture changes. Collecting action-labeled trajectories and retraining policies across visual conditions is time-consuming. Even a policy trained on individual variations may fail on new combinations. Agent or planner wrappers still leave the shifted observation in the control loop. We introduce World-as-Prompt (WAP), which uses an in-domain reference image and a structured appearance description to specify the visual world a frozen policy expects. A world-to-world translator combines this prompt with depth estimated from the current view to render an RGB observation in the policy's training domain without new action labels or policy updates. We implement WAP with a pretrained 38B generator and evaluate it on RoboTwin2.0 Clean2Random, on held-out trajectories from LIBERO-Plus configurations
    
[^99]: 模拟、渲染、测量：一个能够测量自身物理特性的视频生成智能体

    Simulate, Render, Measure: A Video Generation Agent That Measures Its Own Physics

    [https://arxiv.org/abs/2612.03471](https://arxiv.org/abs/2612.03471)

    PhysVideo是一个视频生成智能体，它测量生成视频中的物理量（加速度、周期、回弹比）并与自身模拟结果核对，能够自动区分并修复错误的模拟程序或漂移的渲染，在600个刚体任务的PhysSpec基准上达到86.3%的通过率，远超传统文本到视频生成方法。

    

    视频生成器可以渲染出一个看起来很逼真的弹跳球，但其运动往往并不遵循提示词。近期的智能体先对运动进行模拟，再让生成器渲染，然而没有任何智能体检查交付的视频是否与其模拟一致，生成器可能会偏离模拟结果。我们提出了PhysVideo，这是一个还会测量每个生成视频中加速度、周期和回弹比，并将其与自身模拟结果进行核对的智能体。当两者不一致时，它通过重新模拟来修复错误的程序（无需消耗生成器资源），而对于发生漂移的渲染，则通过多调用一次生成器来修复。每个交付的视频都附带一份物理账单，列出请求值、模拟值和测量值。为了测试该方法，我们构建了PhysSpec，这是一个包含600个带有模拟参考结果的刚体任务基准。在一个包含300个任务的封闭测试集上，PhysVideo的通过率达到86.3%（在验证检查下为55.7%），而文本到视频生成在由视觉-语言模型从八个采样中挑选最佳结果时仅达到1.6%。

    arXiv:2612.03471v1 Announce Type: new  Abstract: Video generators can render a convincing bouncing ball, but its motion rarely follows the prompt. Recent agents simulate the motion first and have a generator render it, but none checks the delivered video against its simulation, and the generator can drift from it. We introduce PhysVideo, an agent that also measures acceleration, period and rebound ratio in each generated video and reconciles them with its own simulation. Where the two disagree, it repairs a wrong program by simulating again, at no generator cost, and a drifted render with one more generator call. Every delivered video comes with a physics bill that lists the requested, simulated and measured values. To test it, we build PhysSpec, 600 rigid-body tasks with simulated reference outcomes. On a sealed split of 300 tasks, PhysVideo passes 86.3% (55.7% under a verified check), while text-to-video generation reaches 1.6% when a vision-language model picks the best of eight sam
    
[^100]: SoK：智能体商务协议与加密货币钱包之间的信任边界

    SoK: Trust Boundaries Between Agent Commerce Protocols and Crypto Wallets

    [https://arxiv.org/abs/2612.03456](https://arxiv.org/abs/2612.03456)

    本文系统化研究了智能体商务协议（AP2、ACP、TAP、x402）与加密钱包之间的信任边界，形式化定义了支付事实的“绑定”概念，并揭示出 29 项事实分类中仅 4 项被真正绑定、携带收款人地址的组合无一绑定该地址，意味着资金转移前没有任何一方校验购买批准与链上转账是否一致。

    

    当 AI 智能体代表个人进行支付时，诸如谷歌的智能体支付协议（AP2）、智能体商务协议（ACP）、Visa 的可信智能体协议（TAP）以及 Coinbase 的 x402 等商务协议会传递购买批准信息，其中指定了商户和价格；随后加密货币钱包会签署一笔稳定币转账，其中指定了地址和代币金额。我们提出的问题是：在资金转移之前，是否有任何一方检查这两者是否匹配。我们将支付事实（如收款人或金额）称为“已绑定”，即：由具有权威的一方对其进行声明、每次交接环节都保留或校验该事实、且该事实在转账完成前无法被更改；此外，审计记录还需要一个独立的见证方。未能满足条件的事实则属于未绑定、未被观察、过时或未被见证。通过对来自 41 份精确版本的规范与代码文件所涵盖的 6 种协议组合进行分析，29 项事实分类中仅有 4 项是已绑定的，而在携带收款人地址的四种组合中，没有任何一种绑定该地址。在 AP2 与 x40...

    arXiv:2612.03456v1 Announce Type: cross  Abstract: When an AI agent pays on a person's behalf, commerce protocols such as Google's Agent Payments Protocol (AP2), the Agentic Commerce Protocol (ACP), Visa's Trusted Agent Protocol (TAP), and Coinbase's x402 carry the purchase approval, which names a merchant and a price. A crypto wallet then signs a stablecoin transfer, which names an address and a token amount. We ask whether any party checks that the two match before money moves. We call a payment fact, such as the payee or the amount, bound when a party with authority states it, each hand-off preserves or checks it, and it cannot change before the transfer; an audit record also needs an independent witness. A fact that fails is unbound, unobserved, stale, or unwitnessed. Across 6 protocol combinations from 41 specification and code files at exact versions, only 4 of 29 fact classifications are bound, and none of the four combinations that carry a payee address binds it. In the AP2 x40
    
[^101]: 选择如何在LLM生态系统中塑造多样性

    How Selection Shapes Diversity in LLM Ecosystems

    [https://arxiv.org/abs/2612.03445](https://arxiv.org/abs/2612.03445)

    该论文提出了一个基于进化动力学的分析框架，研究重复选择机制如何塑造LLM种群特征分布的演化，探讨种群是否会趋向集中以及在何种条件下多样性得以维持。

    

    大语言模型（LLM）正在成为更广阔生态系统中的参与者，在其中争夺关注和使用。在日常使用中，我们会根据任务选择LLM、版本和配置（例如推理力度）。在模型路由系统中，在路由查询上表现良好的LLM会获得更大的使用份额，而在AI角色平台上，吸引更多用户参与的角色形象会被更频繁地部署。这种选择在交互中反复发生，塑造着LLM和角色形象未来的部署。尽管这类机制如今已十分普遍，但重复选择如何塑造LLM种群的分布仍是一个悬而未决的问题。重复选择是否会使种群趋向集中？又在什么条件下能够维持多样性？为回答这一问题，我们提出了一个基于进化动力学的分析框架，用以研究重复选择下LLM种群特征分布的演化。

    arXiv:2612.03445v1 Announce Type: cross  Abstract: LLMs are becoming actors within broader ecosystems where they compete for attention and use. In daily use, we choose LLMs, versions, and configurations (e.g., reasoning effort) depending on the task. In model-routing systems, an LLM that performs well on routed queries gains a larger share, while on AI character platforms, a persona that attracts more user engagement is deployed more often. Such selection is repeated across interactions, shaping the future deployment of LLMs and personas. Although such mechanisms are now common, how repeated selection shapes the distribution of LLM populations remains an open question. Does repeated selection drive the population toward concentration, and under what conditions can diversity be maintained? To answer this question, we propose an analytical framework that builds on evolutionary dynamics to study the evolution of trait distributions in an LLM population under repeated selection. With our f
    
[^102]: MAB-Sparse：通过模态感知平衡N:M激活稀疏性加速多模态大语言模型预填充

    MAB-Sparse: Accelerating MLLM Prefill via Modality-Aware Balanced N:M Activation Sparsity

    [https://arxiv.org/abs/2612.03406](https://arxiv.org/abs/2612.03406)

    提出MAB-Sparse框架，通过模态感知通道重排序（MCR）和头感知平衡分组（HBG）两个技术，解决视觉与文本标记重要通道分布不均及局部组内通道竞争问题，首次将N:M激活稀疏性系统性应用于多模态大语言模型预填充加速。

    

    多模态大语言模型（MLLMs）在预填充（prefill）阶段需要处理大量视觉和文本标记，使得解码器线性层成为推理的主要瓶颈。N:M激活稀疏性可以降低这一开销，但现有方法忽视了多模态激活特性。我们的工作首次对MLLM预填充中的N:M激活稀疏性进行了系统性研究，并识别出两个关键挑战：视觉和文本标记依赖的重要通道不同，以及重要通道在局部组内争夺固定的保留预算。为此，我们提出了MAB-Sparse——一个模态感知平衡N:M激活稀疏框架。首先，模态感知通道重排序（MCR）将模态特定的激活统计信息与权重敏感度相结合，在三个激活位置将重要通道均匀分布到各个局部组中。其次，头感知平衡分组（HBG）利用头级别的重要性，在浅层构建分层跨头分组……（原文摘要此处截断）

    arXiv:2612.03406v1 Announce Type: new  Abstract: Multimodal large language models (MLLMs) process many visual and text tokens during prefill, making decoder linear layers a major inference bottleneck. N:M activation sparsity can reduce this cost, but existing methods overlook multimodal activation characteristics. Our work presents the first systematic study of N:M activation sparsity for MLLM prefill and identifies two key challenges: visual and text tokens rely on different important channels, and important channels compete for a fixed retention budget within local groups. To this end, we propose MAB-Sparse, a Modality-Aware Balanced N:M Activation Sparsity framework. First, Modality-aware Channel Reordering (MCR) combines modality-specific activation statistics with weight sensitivity to distribute important channels across local groups at three activation sites. Second, Head-aware Balanced Grouping (HBG) exploits head-level importance to construct stratified cross-head groups at sh
    
[^103]: 自动生成受WAIS-IV启发的认知测试表单

    Automatic Generation of WAIS-IV-Inspired Cognitive Test Forms

    [https://arxiv.org/abs/2612.03401](https://arxiv.org/abs/2612.03401)

    该论文提出了一个自动生成并评分基于WAIS-IV全部15种分测验类型的原创认知测试表单的系统，可产生超过 $10^{60}$ 种不同表单组合，并能精确控制表单间的题目重叠度（0到92任一水平）。

    

    韦氏成人智力量表第四版（WAIS-IV）通过从重建方块图案到回忆数字序列等多种任务，对成人认知的四个领域进行取样。重复使用固定表单会使受试者接触相同的材料，从而难以将记忆的答案与新题目的实际表现区分开来。我们提出了一个系统，能够生成并评分以全部15种WAIS-IV分测验类型为模板的原创美式英语研究表单。八个完整表单中的全部2,504个屏幕均通过了自动评分检查。在四个言语分测验中，280个目标题目在固定配额下可产生 $6.27 \times 10^{60}$ 种不同的92题集合。两个独立且均匀抽样的集合平均共享33.07个目标题目。我们的采样器可以在保持其余十一个分测验不变的情况下，实现从0到92的任意重叠度。在其中一对没有共享目标的表单中，第二个表单的92个正确答案字符串中有67个曾作为干扰项出现在同一……

    arXiv:2612.03401v1 Announce Type: new  Abstract: The Wechsler Adult Intelligence Scale, Fourth Edition (WAIS-IV), samples four domains of adult cognition through tasks ranging from reconstructing block patterns to recalling digit sequences. Repeating a fixed form exposes a respondent to the same material, making it difficult to separate memory for an answer from performance on a new item. We present a system that generates and scores original US-English research forms modeled on all 15 WAIS-IV subtest types. All 2,504 screens in eight complete forms passed automated scoring checks. In the four verbal subtests, 280 targets yield $6.27 \times 10^{60}$ distinct sets of 92 under fixed quotas. Two independently and uniformly sampled sets share 33.07 targets on average. Our sampler realizes every overlap from 0 to 92 while holding the other eleven subtests fixed. In one pair with no shared targets, 67 of the 92 correct answer strings on the second form had appeared as distractors in the same
    
[^104]: 导航而非生成：让AI介导的公共农业数据访问可被公民审计

    Navigate, Don't Generate: Making AI Mediated Access to Public Agricultural Data Citizen-Auditable

    [https://arxiv.org/abs/2612.03395](https://arxiv.org/abs/2612.03395)

    该论文提出India-Agri-KG系统，基于“导航而非生成”范式，让本体引导的LLM智能体导航政府数据源提出候选三元组，并经确定性验证层校验溯源、模式和位置等约束后构建全国农业知识图谱，使AI介导的公共农业数据访问具备公民可审计性。

    

    诸如品种选择、施肥剂量和农业计划资格认定等农业决策直接关系到农民的产量与生计。农民越来越多地转向基于大语言模型（LLM）的助手来获取这些高风险决策的帮助。然而，这些系统具有随机性、容易产生幻觉，且无法为其输出提供声明级别的溯源信息。检索增强技术虽然能将答案锚定在文档中，但并未对资格认定、位置或来源有效性等结构化约束进行强制校验。我们提出了India-Agri-KG，一个基于“导航而非生成”范式的全国性知识图谱构建系统。由本体引导的LLM智能体在异构的政府门户网站、API和PDF文档中进行导航，并提出候选三元组。随后，一个确定性验证层对每个候选三元组进行来源注册、模式一致性、引用完整性、位置锚定和溯源信息的检查，只有通过检查才允许对图谱进行修改。将该系统应用于……

    arXiv:2612.03395v1 Announce Type: new  Abstract: Agricultural decisions such as variety selection, fertilizer dosing, and scheme eligibility directly affect farmers' yields and livelihoods. Farmers increasingly turn to LLM-based assistants for these high-stakes decisions. However, these systems are stochastic, prone to hallucinations, and provide no claim-level provenance for their outputs. Retrieval augmentation grounds answers in documents but does not enforce structured constraints on eligibility, location, or source validity. We present India-Agri-KG, a nationwide knowledge-graph construction system based on the Navigate, Don't Generate paradigm. Ontology-guided LLM agents navigate heterogeneous government portals, APIs, and PDFs and propose candidate triples. A deterministic verification layer then checks each candidate for source registration, schema conformance, referential integrity, location anchoring, and provenance before permitting graph mutation. Applying the system across
    
[^105]: ReproBoundary：编码智能体复现AI研究论文的可靠性如何？

    ReproBoundary: How Reliably Can Coding Agents Reproduce AI Research Papers?

    [https://arxiv.org/abs/2612.03381](https://arxiv.org/abs/2612.03381)

    提出ReproBoundary基准，涵盖七个AI会议的47个论文复现任务，通过423次长程运行系统评估发现编码智能体仅23.9%的任务满足执行成功标准，实验执行是复现研究论文的主要瓶颈。

    

    编码智能体能否可靠地复现已发表的研究成果仍不明确。评估这一能力需要在资源约束下同时验证实验执行的忠实性与结果的有效性。我们提出了ReproBoundary，这是一个包含来自七个AI会议的47个论文复现任务的基准，通过一个人-LLM辅助的流水线构建，该流水线固定了执行要求、资源预算和评估协议。我们通过执行轨迹验证所需的执行阶段，并使用冻结的评估器从提交的输出中独立重新计算指标。我们的评估涵盖执行成功、性能差距、运行时间、token使用量和安全性，并辅以一个基于试点研究构建的分类体系，用于诊断工作流各阶段的失败原因。在涵盖九种模型-智能体配置和五个基础模型的423次长程运行中，仅有23.9%满足我们的执行成功标准，实验执行成为主要瓶颈，而安全……

    arXiv:2612.03381v1 Announce Type: new  Abstract: Whether coding agents can reliably reproduce published research remains unclear. Evaluating this ability requires jointly verifying faithful experimental execution and result validity under resource constraints. We introduce ReproBoundary, a benchmark of 47 paper-reproduction tasks from seven AI conferences, constructed through a human-LLM-assisted pipeline that fixes execution requirements, resource budgets, and evaluation protocols. We verify required stages from execution traces and independently recompute metrics from submitted outputs using frozen evaluators. Our evaluation covers execution success, performance gap, runtime, token usage, and safety, complemented by a pilot-informed taxonomy for diagnosing failures across workflow stages. Across 423 long-horizon runs spanning nine model-agent configurations and five base models, only 23.9% meet our execution success criteria, with execution emerging as the primary bottleneck and safe
    
[^106]: 更少的词元并不足够：一种带有受保护字母单元的天城文分词器及其在模型层面的检验

    Fewer Tokens Are Not Enough: A Devanagari Tokenizer with Protected Letter Units, Tested at the Model Level

    [https://arxiv.org/abs/2612.03368](https://arxiv.org/abs/2612.03368)

    该研究提出保护高频天城文字母单元的无损字节级 BPE 分词器 Ancoda，其在天城文上达到最少的每词词元数，但模型层面实验表明“每词词元数”这一常用压缩指标并不能预测语言模型的质量。

    

    分词器通常以所需词元数量少为评判标准。我们检验了这一指标能否预测天城文语言的模型质量。我们构建了 Ancoda，一种无损的字节级 BPE 分词器，它在普通的合并表中保持高频天城文字母单元不被拆分。在四个词表规模等级中，与我们比较的 20 个分词器相比，它在天城文文本上每词所需的词元数最少，尽管在 32k 至 128k 规模下它在英文上表现不佳。随后，我们在预先注册的决策规则下训练了 5900 万参数的语言模型，这些模型之间仅分词器不同，每种设置各训练三个随机种子。我们的主要发现是：测试文本上每词词元数这一常用指标并不能预测模型质量。一个仅针对尼泊尔语的分词器所需的尼泊尔语词元少 6%，但 Ancoda 的模型每字节比特数却低 4%。一个与 Ancoda 使用相同文本训练的普通 BPE 分词器虽然需要更多尼泊尔语词元，却能给出同样好的模型。而 Ancoda 相对于两个 Yak 分词器在留出集上的微小优势……（摘要原文在此处截断）

    arXiv:2612.03368v1 Announce Type: cross  Abstract: Tokenizers are usually judged by how few tokens they need. We test whether that predicts model quality for Devanagari languages. We build Ancoda, a lossless byte-level BPE tokenizer that keeps frequent Devanagari letter units intact inside an ordinary merge table. In each of four vocabulary-size classes it needs the fewest tokens per word on Devanagari text of the 20 tokenizers we compare, though it loses English at 32k to 128k. We then train 59M-parameter language models that differ only in the tokenizer, three seeds each, under a pre-registered decision rule. Our main finding is that tokens per word on test text, the usual measure, did not predict model quality. A Nepali-only tokenizer needs 6% fewer Nepali tokens, yet Ancoda's model has 4% lower bits per byte. A plain BPE tokenizer trained on the same text as Ancoda needs more Nepali tokens, yet gives an equally good model. And Ancoda's small lead over two Yak tokenizers on held-out
    
[^107]: RACE：规则演化的智能体上下文工程

    RACE: Rule-evolving Agentic Context Engineering

    [https://arxiv.org/abs/2612.03366](https://arxiv.org/abs/2612.03366)

    RACE框架将智能体操作手册的维护重新概念化为规则级进化优化，每条规则作为具有经验估计效用的个体，通过变异、评估和选择实现演化，从而避免了整体重写侵蚀领域知识或仅追加式积累稀释指导的问题。

    

    大型语言模型智能体能够解决日益复杂的工具使用任务，但当模型权重固定且任务特定监督有限时，将其适配到专业领域仍然困难。近期的上下文优化方法通过基于历史执行来更新外部提示或操作手册以改进智能体。然而，现有方法要么重写整体式操作手册，这存在侵蚀领域知识的风险；要么以仅追加的方式积累新指导，这会膨胀上下文长度并稀释相关指导。我们提出了RACE（规则演化的智能体上下文工程），该框架将操作手册的维护重新概念化为规则级的进化优化：每条规则被视为一个具有经验估计效用的个体，操作手册通过有原则的变异、评估和选择进行演化。具体而言，树状结构的执行轨迹能够暴露对比性的行为证据……

    arXiv:2612.03366v1 Announce Type: new  Abstract: Large language model agents can solve increasingly complex tool-using tasks, yet adapting them to specialized domains remains difficult when model weights are fixed and task-specific supervision is limited. Recent context optimization methods improve agents by updating external prompts or playbooks based on past executions. However, existing methods often either rewrite monolithic playbooks, which risks eroding domain knowledge, or accumulate new guidance in an append-only manner, which inflates context length and dilutes relevant guidance. We introduce \textsc{RACE} (Rule-evolving Agentic Context Engineering), a framework that reconceptualizes playbook maintenance as rule-level evolutionary optimization: each rule is treated as an individual with empirically estimated utility, and the playbook evolves through principled variation, evaluation, and selection. Concretely, tree-structured rollouts expose contrastive behavioral evidence acro
    
[^108]: 通过单侧估计与专家回放稳定混合专家模型的零阶微调

    Stabilizing Zeroth-Order Fine-Tuning of Mixture-of-Experts via One-Sided Estimation and Expert Replay

    [https://arxiv.org/abs/2612.03361](https://arxiv.org/abs/2612.03361)

    该论文提出ZOMoE算法，通过专家回放固定扰动查询的专家选择并结合单侧估计，消除了稀疏MoE模型零阶微调中专家切换引起的路径不一致性，在不增加前向查询开销的前提下稳定了梯度估计。

    

    零阶（ZO）优化通过前向损失查询实现了内存高效的微调。然而，在稀疏混合专家（MoE）模型中，参数扰动可能会改变为某个词元所选的专家。这种路径不一致性使得有限差分估计中连续的参数效应与离散的路由变化混杂在一起。我们提出ZOMoE，一种结合专家回放与单侧估计的零阶微调算法。在每次更新时，一次无扰动的前向传播会记录所选择的专家索引。扰动查询复用这些索引，同时重新计算路由系数及其他连续计算。下一次更新以一次全新的无扰动前向传播开始，以刷新专家选择；路由器参数保持冻结。记录性的前向传播还提供了一个共享的损失基线，因此回放不会给单侧估计器带来额外的前向查询。在数学上，我们分离出了由专家切换引入的（摘要在此处被截断）

    arXiv:2612.03361v1 Announce Type: cross  Abstract: Zeroth-order (ZO) optimization enables memory-efficient fine-tuning through forward loss queries. In sparse mixture-of-experts (MoE) models, however, parameter perturbations can change the experts selected for a token. This path inconsistency mixes continuous parameter effects with discrete routing changes in finite-difference estimates. We propose ZOMoE, a ZO fine-tuning algorithm that combines expert replay with one-sided estimation. At each update, an unperturbed forward pass records the selected expert indices. Perturbed queries reuse these indices while recomputing routing coefficients and other continuous computations. The next update begins with a fresh unperturbed forward pass to refresh expert selections; router parameters remain frozen. The recording pass also supplies a shared loss baseline, so replay adds no forward queries to the one-sided estimator. Mathematically, we isolate the term introduced by expert switching in the
    
[^109]: 神经形态一体化感知、通信与计算：面向分割推理的基于脉冲波形的感知感知极性编码

    Neuromorphic Integrated Sensing, Communication, and Computation: Sensing-Aware Polarity Coding of Spike-Based Waveforms for Split Inference

    [https://arxiv.org/abs/2612.03346](https://arxiv.org/abs/2612.03346)

    本文提出一种神经形态ISCC架构，通过感知感知极性编码将SNN激活值映射为冲激无线电超宽带波形，在不损害通信性能的情况下将归一化积分旁瓣电平降低42.6%、弱目标正确测距概率提高9.8个百分点。

    

    本文提出了一种神经形态一体化感知、通信与计算（ISCC）架构，该架构通过感知感知极性编码将脉冲神经网络（SNN）的激活值映射为冲激无线电超宽带波形。该设计保留了脉冲的取值、支撑集和发射能量。与在坐标打乱的SNN激活值上优化的编码相比，该设计将平均归一化积分旁瓣电平降低了42.6%，并在强弱目标功率比为20 dB的条件下，将正确测距较弱目标的概率提高了9.8个百分点。这些结果表明，在相干补偿条件下，感知感知极性编码能够在不损害通信性能的前提下提升感知性能，凸显了基于脉冲的波形在神经形态ISCC中的潜力。

    arXiv:2612.03346v1 Announce Type: cross  Abstract: This letter presents a neuromorphic integrated sensing, communication, and computation (ISCC) architecture mapping spiking neural network (SNN) activations to impulse-radio ultra-wideband waveforms with sensing-aware polarity coding. The design preserves spike values, support, and transmit energy. Compared with coding optimized on coordinate-shuffled SNN activations, it reduces mean normalized integrated sidelobe level by 42.6% and increases the probability of correctly ranging a weaker target by 9.8 percentage points at a 20-dB strong-to-weak power ratio. These results demonstrate that sensing-aware polarity coding can improve sensing without compromising communication under coherent compensation, highlighting the potential of spike-based waveforms for neuromorphic ISCC.
    
[^110]: HydraFlow：面向5'非翻译区（5'UTR）设计的引导机制的受控比较

    HydraFlow: A Controlled Comparison of Guidance Mechanisms for 5'UTR Design

    [https://arxiv.org/abs/2612.03343](https://arxiv.org/abs/2612.03343)

    HydraFlow基于RNA预训练编码器构建了统一的离散流平台，首次对mRNA 5'非翻译区设计中的多种无分类器引导和预测器引导机制进行了系统的受控比较与评估。

    

    设计具有所需翻译特性的5'非翻译区（5'UTR）需要在远超任何实验手段所能覆盖的序列空间中进行搜索。引导式离散生成模型可以将样本引导至目标特性，但达成目标并不意味着样本与自然满足该特性的序列相似。我们提出了HydraFlow，一个基于RNA预训练的HydraRNA编码器构建的共享离散流平台，并用它对mRNA 5'UTR设计中的三种无分类器引导机制和三种预测器引导机制进行了受控比较。我们在具有闭式条件分布的二维基准测试以及针对平均核糖体载量（MRL）和最小自由能（MFE）的MPRA文库上测试了这些方法。一项精确后验诊断表明，logit层面的无分类器引导（Logit-CFG）与基于后验的离散引导匹配（DGM-post）在γ=1时共享相同的理想后验，但DGM-post学习到的修正更接近于原始……

    arXiv:2612.03343v1 Announce Type: cross  Abstract: Designing 5'UTRs with desired translational properties requires searching a sequence space far larger than any assay can cover. Guided discrete generative models can steer samples toward a target property, but attaining the target does not establish that the samples resemble the sequences that naturally satisfy it. We present HydraFlow, a shared discrete-flow platform built on the RNA-pretrained HydraRNA encoder, and use it to conduct a controlled comparison of three classifier-free and three predictor-guided mechanisms for mRNA 5'UTR design. We test these methods on a 2D benchmark with a closed-form conditional and an MPRA library targeting mean ribosome load (MRL) and minimum free energy (MFE). An exact-posterior diagnostic shows that logit-level classifier-free guidance (Logit-CFG) and posterior-based discrete guidance matching (DGM-post) share the same ideal posterior at $\gamma$=1, yet DGM-post learns a correction closer to the or
    
[^111]: MATSIM-AGENTS：一个用于原子级材料研究的可扩展智能体AI框架

    MATSIM-AGENTS: A Scalable Agentic AI Framework for Atomistic Materials Investigation

    [https://arxiv.org/abs/2612.03341](https://arxiv.org/abs/2612.03341)

    MATSIM-AGENTS是一个开源的智能体AI框架，通过集成大语言模型、机器学习原子间势和第一性原理模拟，在顶级HPC系统上实现从假设生成、数值研究到证据评估的全流程自动化原子级材料研究，兼具可扩展性、可移植性和灵活部署能力。

    

    我们提出了MATSIM-AGENTS，一个面向顶级高性能计算（HPC）系统上原子级材料研究的开源智能体AI框架。该框架集成了大语言模型（LLM）、机器学习原子间势（MLIP）和第一性原理模拟，以实现科学假设生成、数值研究、证据评估和自适应探索的自动化。我们通过六个代表性材料体系，从科学推理、基于证据的决策、迭代结构探索和计算可扩展性等方面的评估，展示了该框架的性能。MATSIM-AGENTS通过分布式HPC执行提升了可扩展性，具备跨异构计算环境的可移植性，通过本地托管或远程访问LLM实现部署灵活性，并通过可互换的模拟方法实现后端灵活性。总之，这些能力将通过整合科学推理与数值模拟，实现可扩展的、证据驱动的原子级材料研究。

    arXiv:2612.03341v1 Announce Type: new  Abstract: We present MATSIM-AGENTS, an open-source agentic AI framework for atomistic materials investigation on leadership-class HPC systems. The framework integrates LLM, MLIP, and first-principles simulations to automate scientific hypothesis generation, numerical investigation, evidence assessment, and adaptive exploration. We illustrate the framework performance across six representative material systems through evaluations of scientific reasoning, evidence-based decisions, iterative structural exploration, and computational scalability. MATSIM-AGENTS advances scalability through distributed HPC execution, portability across heterogeneous computing environments, deployment flexibility through locally hosted or remotely accessed LLMs, and backend flexibility through interchangeable simulation methods. Together, these capabilities will enable scalable, evidence-driven atomistic materials investigations by integrating scientific reasoning, numer
    
[^112]: 相同组件，不同角色：自动角色感知的电路发现

    Same Component, Different Role: Automatic Role-Aware Circuit Discovery

    [https://arxiv.org/abs/2612.03340](https://arxiv.org/abs/2612.03340)

    提出ARACD方法，在单次优化中联合学习token角色与角色特定掩码，无需预定义角色即可实现自动角色感知的电路发现，显著提升剪枝稀疏性。

    

    电路发现旨在寻找能在目标任务上保持语言模型行为的稀疏子电路。标准的节点和边剪枝方法为每个组件学习一个掩码，并在所有token位置上统一应用。因此，仅在少数位置需要的组件必须在整个提示中被保留，从而限制了稀疏性。现有的位置/角色感知方法则依赖于预定义的token角色，这些角色必须在电路发现之前被指定。我们提出了自动角色感知电路发现（ARACD），这是一种在单次优化中联合学习token角色和角色特定掩码的电路发现方法。学习到的路由器仅使用电路发现目标将token分配给潜在角色，无需角色标注或预定义模式。在两个语言模型和三个任务上，ARACD相比标准剪枝平均将节点和边的token加权剪枝率分别提高了9.6个百分点和2.8个百分点。

    arXiv:2612.03340v1 Announce Type: new  Abstract: Circuit discovery seeks sparse subcircuits that preserve a language model's behavior on a target task. Standard node and edge pruning learn one mask per component and apply it uniformly across token positions. As a result, components needed at only a few positions must be retained throughout the prompt, limiting sparsity. Existing position/role-aware methods instead rely on predefined token roles that must be specified before circuit discovery. We introduce automated role-aware circuit discovery (ARACD), a circuit discovery method that jointly learns token roles and role-specific masks in a single optimization. A learned router assigns tokens to latent roles using only the circuit discovery objective, without role annotations or a predefined schema. Across two language models and three tasks, ARACD increases the token-weighted pruning rate over standard pruning by 9.6 percentage points for nodes and 2.8 points for edges on average, with 
    
[^113]: ProgramGen：面向长时程编码智能体的可扩展环境构建

    ProgramGen: Scalable Environment Construction for Long-Horizon Coding Agents

    [https://arxiv.org/abs/2612.03336](https://arxiv.org/abs/2612.03336)

    ProgramGen是一个可扩展且高效的流水线，能够将真实代码仓库转化为具备真实项目复杂度、可运行且评估可靠的环境，让编码智能体通过“按规格正向实现”和“不看源码逆向重实现”两类任务学习长时程开发，并通过仅重新生成验证失败的部分来控制成本。

    

    编码智能体正在从修复issue级别的任务转向长时程开发，但具备真实项目复杂度、明确目标、可运行工作空间和可靠评估的训练环境仍然稀缺。我们提出了ProgramGen，一个可扩展且高效的流水线，能够将真实代码仓库转化为这样的环境，使编码智能体在其中学习正向与逆向工程。在正向模式下，智能体根据规格说明实现一个代码仓库，并由仓库自带的测试对结果进行评分；在逆向模式下，智能体在看不到源代码的情况下重新实现一个参考程序，并由该流水线生成的测试对结果进行评分。ProgramGen通过三个步骤构建这两种模式的任务：构建仓库、生成任务和验证结果。为保持低成本，ProgramGen只重新生成验证失败的任务部分，并使用基于规则的程序来安装依赖、提取接口和运行检查。

    arXiv:2612.03336v1 Announce Type: cross  Abstract: Coding agents are moving from issue-level fixes to long-horizon development, but training environments with real-project complexity, clear goals, runnable workspaces, and reliable evaluation remain scarce. We introduce ProgramGen, a scalable and efficient pipeline that turns real repositories into such environments, where coding agents learn forward and reverse engineering. In forward mode, the agent implements a repository from a specification, and the repository tests grade the result. In reverse mode, the agent reimplements a reference program without seeing the source code, and tests generated by the proposed pipeline grade the result. ProgramGen constructs both modes in three steps: building the repository, generating the task, and validating the result. To keep the cost low, ProgramGen regenerates only the parts of a task that fail validation and uses rule-based programs to install dependencies, extract interfaces, and run the ch
    
[^114]: CareHarness：面向纵向医疗智能体的生物-心理-社会临床推理框架

    CareHarness: A Biopsychosocial Clinical Reasoning Harness for Longitudinal Healthcare Agents

    [https://arxiv.org/abs/2612.03330](https://arxiv.org/abs/2612.03330)

    本文提出了CareHarness框架，通过生物-心理-社会模型指导的患者数据表示、临床医生启发的动作及其使用手册来组织纵向患者数据，并设计了证据归因强化学习奖励（EAR-RL）以训练医疗智能体有效收集和利用证据。

    

    个人医疗智能体旨在通过多次交互为同一位个体提供支持，因此分析纵向健康记录的能力对于可靠的辅助至关重要。尽管智能体框架已在多种场景下改进了模型使用外部信息和工具的方式，但纵向医疗领域仍然缺乏一个专门的框架来组织不断演化的患者数据，并指导智能体随时间推移如何使用这些数据。我们提出了CareHarness，它包含三个组件：以生物-心理-社会模型（BPSM）为指导的患者数据表示、受临床医生启发而设计的动作，以及规范这些动作使用的手册。我们还设计了用于强化学习的证据归因奖励（EAR-RL）来教会模型如何使用这一框架。每个证据收集动作都会暴露保留来源信息的患者记录条目，我们将其称为证据片段。EAR-RL对证据片段的效用进行评分，将功劳归因于获取这些片段的动作，并构建动作级别的奖励。

    arXiv:2612.03330v1 Announce Type: new  Abstract: Personal healthcare agents aim to support the same individual across repeated interactions, making the ability to analyze longitudinal health records central to reliable assistance. Although agent harnesses have improved how models use external information and tools in multiple settings, longitudinal healthcare still lacks a dedicated harness for organizing evolving patient data and guiding how an agent uses them over time. We introduce CareHarness with three components: a BPSM-guided patient-data representation, clinician-inspired actions, and a handbook governing their use. We also design an Evidence-Attributed Reward for Reinforcement Learning (EAR-RL) to teach the model how to use this harness. Each evidence-gathering action exposes source-preserving patient-record items, which we call evidence pieces. EAR-RL scores their utility, attributes credit to the actions that acquired them, and constructs an action-level reward. Across all t
    
[^115]: 用被动视觉语言模型重新思考主动感知

    Rethinking Active Perception with Passive VLMs

    [https://arxiv.org/abs/2612.03306](https://arxiv.org/abs/2612.03306)

    该论文的核心发现是：预训练的被动视觉语言模型无需任何主动感知训练或外部探索策略，仅通过让模型自我陈述所需证据、预测动作将揭示的内容并审查观测结果，即可在17个任务上实现接近最优视图准确率的主动感知能力。

    

    视觉语言模型（VLM）擅长解释它们所看到的内容，但回答问题所需的证据往往在视野之外，例如在封闭容器内或被遮挡物体的后面。主动感知可以获取这类缺失的证据，但选择一个信息丰富的动作需要预见到尚未看到的视角。这一选择通常来自与解释观测结果的模型分开开发的探索策略。我们证明预训练的VLM本身已经知道如何进行探索，并识别出了这种能力在何种条件下能够接近“最优视图”（oracle view）的准确率。一个冻结的VLM即可选择相机和交互命令，并决定何时回答，无需额外的主动感知训练或外部探索策略。我们通过让模型陈述其所需的证据、预测某个动作将揭示的内容、并在选择下一个动作之前审查所得的观测结果，来激发这种能力。在17个任务和2…（原文摘要截断）

    arXiv:2612.03306v1 Announce Type: cross  Abstract: Vision-language models (VLMs) excel at interpreting what they see, but the evidence a question needs is often out of view, e.g., inside a closed container or behind an occluding object. Active perception acquires such missing evidence, yet choosing an informative action requires anticipating a view not yet seen. This choice often comes from an exploration strategy developed separately from the model that interprets observations. We show that pretrained VLMs already know how to explore, and identify the conditions under which this capability approaches oracle-view accuracy. One frozen VLM selects camera and interaction commands and decides when to answer, without additional active perception training or an external exploration strategy. We elicit this capability by having the model state the evidence it needs, predict what an action will reveal, and review the resulting observation before choosing its next action. Across 17 tasks and 2,
    
[^116]: ReMAS：面向多智能体系统的跨场景可复用工作流设计

    ReMAS: Cross-Scenario Reusable Workflow Design for Multi-Agent Systems

    [https://arxiv.org/abs/2612.03298](https://arxiv.org/abs/2612.03298)

    ReMAS通过将自动化多智能体系统设计分为跨场景共享的拓扑级搜索与场景条件化的节点级精炼两个阶段，在大幅降低搜索成本的同时，在多个基准测试中达到最优或极具竞争力的性能。

    

    自动化多智能体系统（MAS）设计受搜索时间成本的制约。现有的工作流搜索方法在验证查询上反复执行完全指定的候选工作流，导致执行器令牌消耗占据了优化预算的主导地位。我们提出ReMAS，它将第一阶段搜索限定在一个紧凑的、与配置无关的工作流拓扑上，该拓扑可在整个任务族中共享，并将所有节点级决策推迟到场景条件化的精炼步骤中。该方法将基于小型领域特定语言表达的工作流拓扑进行进化搜索，并与由执行轨迹引导的节点角色、提示词和输入输出契约的精炼相结合。在MMLU-Pro、FullStackBench、SciCode和MATH Level-5四个基准上，ReMAS在降低搜索阶段优化成本的同时保持了具有竞争力的性能。它在MMLU-Pro（85.8%）和MATH Level-5（92.2%）上取得了最高的平均准确率，并获得了最高的平均子问题准确率。

    arXiv:2612.03298v1 Announce Type: new  Abstract: Automated multi-agent system (MAS) design is bottlenecked by search-time cost. Existing workflow-search methods repeatedly execute fully specified candidate workflows on validation queries, so \emph{executor}-token consumption dominates the optimization budget. We introduce \textbf{ReMAS}, which restricts the first-stage search to a compact, configuration-agnostic workflow topology shared across an entire task family, and defers all node-level decisions to a scenario-conditioned refinement step. An evolutionary search over topologies expressed in a small domain-specific language is paired with a trace-guided refinement of node roles, prompts, and input-output contracts. Across MMLU-Pro, FullStackBench, SciCode, and MATH Level-5, ReMAS preserves competitive performance while reducing search-time optimization cost. It achieves the highest average accuracy on MMLU-Pro (85.8\%) and MATH Level-5 (92.2\%) and the highest average subproblem acc
    
[^117]: MetricBridge：从冻结具身模型中读取度量状态以实现多具身操作

    MetricBridge: Metric State Readout from a Frozen Embodied Model for Multi-Embodiment Manipulation

    [https://arxiv.org/abs/2612.03290](https://arxiv.org/abs/2612.03290)

    MetricBridge提出了首个连接冻结具身视觉-语言模型与共享多具身策略的度量状态接口，仅需17M可训练参数（占骨干网络的0.4%）即可支持三种机器人在四个基准测试套件上的操作。

    

    机器人操作依赖于度量状态，即以物理单位表示的物体和末端执行器的位置与姿态。视觉-语言-动作模型将这些信息编码在潜在特征中，导致状态误差难以测量或与失败原因关联。我们提出了MetricBridge，这是首个连接冻结具身视觉-语言模型与共享多具身策略的度量状态接口。一个轻量级的读取头从冻结模型的特征中估计状态；一个动力学预测模块（通过位置数据自主学习获得）提供图像中无法获取的控制器状态；一个共享策略将这些状态转换为适用于三种机器人类型的短动作序列（动作块）。仅使用17M可训练参数（占冻结的4B骨干网络的0.4%），以相同设置训练的模型检查点在官方协议下覆盖了四个基准测试套件。通过逐个组件用真值替换状态估计，可以分析WidowX的性能……（原文摘要在此处截断）

    arXiv:2612.03290v1 Announce Type: cross  Abstract: Robot manipulation depends on metric state: object and end-effector positions and orientations in physical units. Vision-language-action models encode this information in latent features, making state errors difficult to measure or link to failures. We present MetricBridge, the first metric state interface between a frozen embodied vision-language model and a shared multi-embodiment policy. A lightweight readout head estimates state from the frozen model's features. A dynamics prediction module, learned autonomously from positions, provides controller states unavailable from images. A shared policy converts these states into short action sequences (action chunks) for three robot types. With only 17M trainable parameters (0.4% of the frozen 4B backbone), checkpoints trained with the same setup cover four benchmark suites under official protocols. Replacing state estimates with ground truth one component at a time links the WidowX perfor
    
[^118]: EmbodiEvo：面向自我提升具身智能体的持续经验演化

    EmbodiEvo: Continual Experience Evolution for Self-Improving Embodied Agents

    [https://arxiv.org/abs/2612.03276](https://arxiv.org/abs/2612.03276)

    EmbodiEvo提出了一种基于组合式经验图的自我提升框架，利用执行反馈在考虑经验间依赖关系的前提下，联合演化经验及其关系，使具身智能体能够跨任务组合经验并持续适应环境变化。

    

    随着环境和任务需求的变化，先前有用的经验可能会变得不再有效，这要求具身智能体持续演化其存储的经验。经验之间本质上是相互依赖的：修改某一条经验可能会改变其他经验适用的时机和方式，因此需要经验及其关系共同演化。我们提出了EmbodiEvo，这是一个利用执行反馈来驱动持续经验演化的自我提升框架。其核心是组合式经验图，它显式地表示经验及其之间的关系。基于状态的经验组合通过检索连接当前状态和目标状态的路径，将来自不同任务的经验组合起来，以指导新任务的执行。联合经验演化则利用执行轨迹和使用反馈，在考虑经验间依赖关系的前提下，共同规划对经验及其关系的更新。大量实验表明，EmbodiEvo……

    arXiv:2612.03276v1 Announce Type: cross  Abstract: As environments and task demands change, previously useful experience may become less effective, requiring embodied agents to continually evolve their stored experience. Experiences are inherently interdependent: revising one can alter when and how others apply, calling for experiences and their relations to evolve together. We present EmbodiEvo, a self-improvement framework that uses execution feedback to drive continual experience evolution. At its core is a Compositional Experience Graph that explicitly represents experiences and their relations. State-Grounded Experience Composition retrieves paths connecting current and target states, composing experiences from different tasks to guide execution in new tasks. Joint Experience Evolution uses execution trajectories and usage feedback to jointly plan updates to experiences and their relations while accounting for their dependencies. Extensive experiments demonstrate that EmbodiEvo co
    
[^119]: 超越当前采样组：利用过去决策的信用训练语言智能体

    Beyond the Rollout Group: Training Language Agents with Credit from Past Decisions

    [https://arxiv.org/abs/2612.03272](https://arxiv.org/abs/2612.03272)

    提出 CRISP 方法，通过检索与当前决策问题相关的历史轮次并借助策略条件化的动作核，将过去的动作-结果关系转化为带符号的步骤级信用，为语言智能体强化学习提供超越当前采样组的有效信用分配信号。

    

    在语言智能体的强化学习中，当前的采样组所提供的可比较动作往往太少，难以进行有信息量的步骤级信用分配。过去的采样轨迹可以提供额外的参考，但其结果必须结合当前的决策情境和动作来解读。我们提出 CRISP，它将过去的“动作—结果”关系转化为针对当前响应的带符号信用。受基于实例的学习理论启发，CRISP 利用决策问题和决策条件检索可比的历史轮次，并通过一个策略条件化的动作核将历史动作与当前选择关联起来。信用反映当前动作与来自成功或失败轨迹的动作之间的一致程度，使得相同的历史参考能够针对不同的当前动作支持不同的更新方向。我们的分析表明，这些历史比较能够补充当前采样组的监督信号……

    arXiv:2612.03272v1 Announce Type: new  Abstract: In reinforcement learning for language agents, the current rollout group can provide too few comparable actions for informative step-level credit assignment. Past rollouts offer additional references, but their outcomes must be interpreted in relation to the current decision context and action. We introduce CRISP, which turns past action--outcome relationships into signed credit for current responses. Inspired by instance-based learning theory, CRISP retrieves comparable past turns using the decision question and decision conditions, and relates their actions to the current choice through a policy-conditioned action kernel. Credit reflects whether the current action aligns more strongly with actions from successful or failed rollouts, allowing the same historical references to support different update directions for different current actions. Our analyses show that these historical comparisons complement current-group supervision and pro
    
[^120]: DoctorGym：超越完整病历捷径——从自主诊断询证到可验证医嘱执行的临床智能体基准测试

    DoctorGym: Beyond Complete-Chart Shortcuts---Benchmarking Clinical Agents from Autonomous Diagnostic Inquiry to Verified Order Execution

    [https://arxiv.org/abs/2612.03266](https://arxiv.org/abs/2612.03266)

    DoctorGym是一个可执行的临床基准与强化学习环境，它摒弃了“提供完整病历”的捷径，要求临床智能体自主决策开具哪些检查以获取证据，并通过四个状态验证阶段（从自主诊断询证到可验证的医嘱执行）全面审计智能体的真实行为。

    

    在临床实践中，医生的首要认知工作是决定开具哪些检查、获取哪些证据：每一项诊断医嘱都编码着一个临床假设。现有的医学基准通过提供预先组装好的完整病历绕过了这一推理过程——这隐含地揭示了哪些变量才是重要的，从而造成了基准分数与真实部署之间最大的差距。即使证据返回之后，文本笔记和最终的数据库变更也无法区分有意的长期医嘱延续与执行失败，也无法验证医嘱的修改是否源于阅读了新的检查结果。我们提出了DoctorGym，一个可执行的临床基准与强化学习环境，涵盖10个固定数据轨道（19,297个实例；4,888个独立来源的患者密钥）和三种电子病历（EHR）接口（MCP工具、语义DOM和原生OpenEMR 8.5.0），在四个经过状态验证的阶段中对智能体进行审计：证据获取、基于病历来源……

    arXiv:2612.03266v1 Announce Type: new  Abstract: In clinical practice, a physician's primary cognitive work is deciding which tests to order and which evidence to acquire: every diagnostic order encodes a clinical hypothesis. Existing medical benchmarks short-circuit this reasoning by supplying pre-assembled complete charts---implicitly revealing which variables matter and creating the largest gap between benchmark scores and real-world deployment. Even after evidence returns, text notes and final database diffs cannot separate deliberate standing-order continuation from failed execution, or verify that an order change followed reading new results. We introduce DoctorGym, an executable clinical benchmark and reinforcement learning environment spanning 10 frozen tracks (19,297 instances; 4,888 source-distinct patient keys) and three EHR interfaces (MCP tools, semantic DOM, and native OpenEMR 8.5.0) that audits agents across four state-verified stages: evidence acquisition, source-ground
    
[^121]: 以结构为中心的事件表示用于无事件掩码标注的实例分割

    Structure-Centric Event Representation for Event-Mask-Annotation-Free Instance Segmentation

    [https://arxiv.org/abs/2612.03261](https://arxiv.org/abs/2612.03261)

    该论文提出以轮廓为主导的事件结构图表示，通过RGB高频线索蒸馏监督，避免了伪图像重建的伪影与体素迁移的表示不匹配问题，实现了无需事件掩码标注的事件实例分割。

    

    事件流的稀疏和异步特性使得密集标注十分困难，导致有监督事件分割的标注数据长期短缺。无事件掩码标注（EMAF）学习提供了一种有前景的替代方案，然而现有方法要么重建伪图像，要么将知识直接迁移到事件体素。前者往往引入伪影并抑制高频结构，后者则与预训练图像模型存在表示不匹配的问题。为解决这一瓶颈，我们提出了一种面向表示迁移的EMAF事件分割框架。该方法不再恢复密集外观，而是在蒸馏过程中借助RGB高频线索的监督，学习以轮廓为主导的事件结构图。这种表示保留了稀疏的事件轮廓，避免了重建带来的幻觉和信息丢失，并更好地匹配了Segment Anything模型的结构先验。

    arXiv:2612.03261v1 Announce Type: new  Abstract: The sparse and asynchronous nature of event streams makes dense annotation difficult, leading to a persistent shortage of labeled data for supervised event segmentation. Event-Mask-Annotation-Free (EMAF) learning offers a promising alternative, yet existing methods either reconstruct pseudo-images or transfer knowledge directly to event voxels. The former often introduces artifacts and suppresses high-frequency structures, while the latter suffers from representation mismatch with pretrained image models. To address this bottleneck, we propose a representation-oriented transfer framework for EMAF event segmentation. Instead of recovering dense appearance, we learn a contour-dominant event structural map supervised by RGB high-frequency cues during distillation. This representation preserves sparse event contours, avoids reconstruction-induced hallucination and information loss, and better matches the structural priors of the Segment Anyt
    
[^122]: 策略强制：为自回归视频生成学习KV缓存掩码策略

    Policy Forcing: Learning KV Cache Masking Policy for AR Video Generation

    [https://arxiv.org/abs/2612.03240](https://arxiv.org/abs/2612.03240)

    提出Policy Forcing框架，将KV缓存掩码建模为马尔可夫决策过程并学习轻量级策略，在每个去噪步骤自适应地掩码历史缓存帧，从而缓解自回归视频扩散模型中的漂移、伪影和错误传播问题。

    

    现有的强制策略通过保留选定的历史键值（KV）缓存条目来缓解自回归视频扩散模型中的漂移现象。然而，这种基于规则的保留方式可能限制动态场景的演化、引入视觉伪影，并在提示词变化时传播错误。这些局限性源于未能区分有用历史与冲突历史，且未能考虑历史信息在不同去噪步骤和提示词变化下的效用差异。为解决这些问题，我们提出了策略强制这一框架，它学习一个轻量级策略，在每个去噪步骤中选择性地掩码冻结生成器注意力中的缓存帧。由于每个缓存条目的效用取决于其他哪些条目被保留，单一的视频级奖励无法为个别掩码决策提供充分的监督。因此，我们将缓存掩码形式化为马尔可夫决策过程（MDP），利用反事实方法顺序地丢弃缓存帧……

    arXiv:2612.03240v1 Announce Type: cross  Abstract: Existing forcing strategies mitigate drift in autoregressive video diffusion models by retaining selected historical key-value (KV) cache entries. However, such rule-based retention can restrict dynamic scene evolution, introduce visual artifacts, and propagate errors under prompt changes. These limitations arise from failing to distinguish useful from conflicting history and account for its varying utility across denoising steps and prompt changes. To address these limitations, here we present a framework, Policy Forcing, which learns a lightweight policy that selectively masks cached frames from a frozen generator's attention at each denoising step. Since each cache entry's utility depends on which others remain, a single video-level reward provides insufficient supervision for individual masking decisions. We thus formulate cache masking as a Markov decision process (MDP) that sequentially drops cached frames using counterfactual co
    
[^123]: 静态高斯泼溅的可动化：基于重放式策略改进的参数化3DGS技能演化智能体

    Articulating Static Splats: Skill-Evolving Agents for Parameterized 3DGS via Replay-based Policy Improvement

    [https://arxiv.org/abs/2612.03233](https://arxiv.org/abs/2612.03233)

    该论文提出ARISE-GS框架，利用基于重放式策略改进与技能演化的LLM智能体，将静态3DGS资产自动转化为具有部件-关节-运动高斯表示的参数化3DGS，实现可控的可动化交互重建。

    

    对静态3D高斯泼溅（3DGS）资产进行可动化处理，能够实现对视觉重建结果的可控交互，从而支持交互式数字孪生和虚拟环境。LLM智能体通过将物体功能的语义先验与程序化执行相结合，为此提供了一条有前景的路径。然而，看似合理的推理可能产生结构上不一致的编辑，而且反复的试错并不能自动转化为可复用的构建专业知识。技能可以将成功的修复转化为可复用的专业知识，但其跨物体的可迁移性必须经过验证。有效的技能选择还需要考虑当前的结构状态和预期的恢复收益。我们提出了ARISE-GS（通过基于重放的策略改进和技能演化实现高斯泼溅的可动化），这是一种技能演化智能体，能够将静态高斯资产转换为采用“部件-关节-运动”高斯表示的参数化3DGS。评估……

    arXiv:2612.03233v1 Announce Type: cross  Abstract: Articulating a static 3D Gaussian Splatting (3DGS) asset enables controllable interaction with visual reconstructions, supporting interactive digital twins and virtual environments. LLM agents offer a promising route by combining semantic priors of object functionality with programmatic execution. However, plausible reasoning can yield structurally inconsistent edits, and repeated trial and error does not automatically become reusable construction expertise. Skills can turn successful repairs into reusable expertise, but their transferability across objects must be validated. Effective skill selection also requires considering the current structural state and expected recovery benefit. We introduce ARISE-GS (Articulation via Replay-based policy Improvement and Skill Evolution for Gaussian Splatting), skill-evolving agents that transform static Gaussian assets into Parameterized 3DGS of a Part-Joint-Motion Gaussian representation. Evalu
    
[^124]: 面向第一视角安全规划的溯因式真实碰撞事故引导

    Abductive Real-Crash Elicitation for Egocentric Safe Planning

    [https://arxiv.org/abs/2612.03231](https://arxiv.org/abs/2612.03231)

    该论文提出Adversa-Plan方法，通过从真实第一视角碰撞事故视频中提取因果假设并利用溯因修正持续更新规划引导的事故记忆库，解决了合成扰动缺乏真实碰撞因果关系所导致的失败错误归因与安全悖论问题，实现更可靠的自动驾驶安全规划。

    

    实现零事故一直是自动驾驶系统不懈追求的目标。近期的研究大多聚焦于长尾和安全关键场景，通过对合成扰动所产生的失败进行自我反思来学习防御性驾驶策略。然而，这些扰动往往缺乏真实世界碰撞事故的因果关系，会产生看似危险的行为，从而导致规划器对失败原因的错误归因。这种不匹配会削弱反思的有效性，甚至引发安全悖论，例如在良性场景中出现过度刹车。为此，我们从真实的自我中心（第一视角）碰撞事故视频中提取因果假设，提出了Adversa-Plan，将溯因式的真实碰撞事故引导形式化地应用于第一视角安全规划。具体而言，我们利用第一视角碰撞事故视频，将碰撞原因、类别和预防措施描述进行配对，以初始化一个规划引导的事故记忆库，随后通过溯因修正对其进行更新，以引导出……（原文摘要至此截断）

    arXiv:2612.03231v1 Announce Type: new  Abstract: The pursuit of zero accidents has always been the relentless goal of self-driving systems. Recent efforts are almost immersed in long-tailed and safety-critical scenarios, learning defensive driving strategies via self-reflection on failures generated by synthetic perturbations. Nevertheless, these perturbations often lack real-world crash causality, producing seemingly dangerous actions that can lead the planner to misattribute failures. This mismatch can undermine reflection and even cause safety paradoxes such as excessive braking in benign situations. Thus, we extract causal hypotheses from real egocentric crash videos and propose Adversa-Plan, formulating abductive real crash elicitation for egocentric safe planning. Specifically, we leverage egocentric crash videos, pairing the crash cause, category, and prevention descriptions to initialize a planning-guided crash memory, which is then updated via abductive revision to elicit the 
    
[^125]: VALIGN：一个从语料库到行为的多语言大语言模型价值回应预测框架

    VALIGN: A Corpus-to-Behavior Framework for Predicting Multilingual LLM Value Responses

    [https://arxiv.org/abs/2612.03227](https://arxiv.org/abs/2612.03227)

    VALIGN框架通过全语料库分析估计问题条件下的语料库立场，首次证明了预训练语料库的立场分布能有效预测多语言大语言模型的价值回应，其预测力超越问题文本与共识先验，且随模型规模增强。

    

    价值基准测量模型输出，但很少将其与预训练证据联系起来。我们提出了VALIGN框架，通过全语料库词汇计数、水库采样、立场判断和多语言汇总来估计以问题为条件的语料库立场。将六个BLOOM检查点与ROOTS语料库配对，我们证明所测量的语料库立场能够超越问题文本本身预测模型回应分布，将交叉拟合的R²从0.389提升至0.619；同时超越了从三个大语言模型中引出的共识先验，在两者基础上额外增加ΔR²=0.079。汇总的语料库-回应相关性也随模型规模从0.602上升至0.688。在Pythia-410M上的受控干预实验产生了2.378的对数几率匹配双重差分值，反向平衡器如预测般发生翻转。人类评估、跨提供商审计和问题改写审计均保持了这一关联。然而，交叉语料库的预测效果几乎与匹配语料库相当，且两个语料库本身已存在较高的一致性。

    arXiv:2612.03227v1 Announce Type: cross  Abstract: Value benchmarks measure outputs but rarely connect them to pretraining evidence. We introduce VALIGN, a framework that estimates question-conditioned corpus stance through full-corpus lexical counting, reservoir sampling, stance judgment, and multilingual pooling. Pairing six BLOOM checkpoints with ROOTS, we show that measured corpus stance predicts model response distributions beyond question text, raising cross-fitted $R^2$ from 0.389 to 0.619, and beyond a consensus prior elicited from three LLMs, adding $\Delta R^2=0.079$ over both. The pooled corpus-response correlation also rises from 0.602 to 0.688 with scale. A controlled Pythia-410M intervention yields a 2.378 log-odds matched difference-in-differences, and reverse balancers flip as predicted. Human, cross-provider, and question-rewrite audits preserve the association. Crossed corpora, however, predict nearly as well as matched corpora, and the two corpora already agree at 0.
    
[^126]: AutoModelX：面向工业机器学习的长周期自动化研究框架

    AutoModelX: Long-Horizon AutoResearch for Industrial Machine Learning

    [https://arxiv.org/abs/2612.03221](https://arxiv.org/abs/2612.03221)

    AutoModelX是一个面向工业机器学习的长周期自动化研究框架，通过将快速探索与异步分阶段验证解耦，以不到基线三分之一的搜索轮次超越其最佳结果，并在严格准确性保障下将工业训练时间减少68.0%、在线核心业务指标提升2.03%。

    

    工业机器学习需要在实验成本高昂、反馈延迟且具有多保真度、业务目标相互竞争的条件下进行长周期的自动化研究。我们提出了AutoModelX，这是一个长周期自动化研究框架，它将快速探索与异步分阶段验证解耦。AutoModelX结合了多专家提案生成与交叉评审来分配实验资源、在明确任务契约下的多层级准入机制，以及诊断式反思、分层经验记忆和可恢复执行，以支撑长周期研究。在一个公开的固定时间语言建模任务上，AutoModelX用不到基线记录搜索轮次的三分之一就超越了基线的最佳记录结果。在一次150轮的工业搜索中，它在严格的准确性保障下将训练时间减少了68.0%。在一个工业广告系统中，由AutoModelX优化的模型将在线核心业务指标提升了2.03%。

    arXiv:2612.03221v1 Announce Type: new  Abstract: Industrial machine learning requires long-horizon AutoResearch under costly experiments, delayed and multi-fidelity feedback, and competing business objectives. We propose AutoModelX, a long-horizon AutoResearch framework that decouples fast exploration from asynchronous staged verification. AutoModelX combines multi-expert proposal generation and cross-review to allocate experimental resources, multi-level admission under explicit task contracts, and diagnostic reflection, hierarchical experience memory, and recoverable execution to sustain long-horizon research. On a public fixed-time language modelling task, AutoModelX surpassed the baseline's best recorded result in less than one third of the recorded search rounds. In a 150-round industrial search, it reduced training time by 68.0% under a strict accuracy guardrail. In an industrial advertising system, models optimised by AutoModelX improved the online core business metric by 2.03% 
    
[^127]: FastDIRE：利用多级重构误差加速扩散模型生成图像检测

    FastDIRE: Accelerating Diffusion-Generated Image Detection with Multi-Level Reconstruction Errors

    [https://arxiv.org/abs/2612.03220](https://arxiv.org/abs/2612.03220)

    FastDIRE通过聚合中间噪声水平的重构误差信号来缩短扩散轨迹，在保持检测判别信息的同时大幅加速了扩散生成图像的检测。

    

    扩散模型能够生成高度逼真的图像，因此需要准确且高效的检测器来应对潜在的滥用及其引发的伦理问题。扩散重构误差（DIRE）方法通过利用输入图像与其基于扩散模型重构结果之间的差异，实现了强大的检测性能。然而，其默认的推理过程需要数十次前向和反向扩散步骤，且每一步都需要对大型神经网络进行评估，这限制了其实际部署。我们提出了FastDIRE，这是一个多级重构误差框架，它利用中间噪声水平的误差信号，而不仅仅依赖最终的重构结果。通过聚合这些互补的信号，FastDIRE缩短了扩散轨迹，同时通过适当平衡估计偏差与方差来保留判别信息。我们的实验表明，使用来自……

    arXiv:2612.03220v1 Announce Type: cross  Abstract: Diffusion models can generate highly realistic images, creating a need for accurate and efficient detectors to mitigate potential misuse and associated ethical concerns. Diffusion Reconstruction Error (DIRE) achieves strong detection performance by exploiting the difference between an input image and its diffusion-based reconstruction. However, its default inference procedure requires tens of forward and reverse diffusion steps, each involving an evaluation of a large neural network, which limits practical deployment.   We propose FastDIRE, a multi-level reconstruction error framework that uses error signals at intermediate noise levels rather than relying solely on the final reconstruction. By aggregating these complementary signals, FastDIRE shortens the diffusion trajectory while retaining discriminative information by properly balancing the estimation bias and variance. Our experiments show that using reconstruction errors from thr
    
[^128]: Visa 智能体商务基准测试

    Visa Agentic Commerce Benchmark

    [https://arxiv.org/abs/2612.03215](https://arxiv.org/abs/2612.03215)

    该论文提出 Visa 智能体商务基准，这是一个端到端评估体系，通过精心设计的购物情节，在部署前暴露购物代理在理解用户真实需求、处理未明说的约束、核实商品信息以及获得购买授权等方面的典型失败模式。

    

    能够代替用户搜索、比较并完成购买的购物助手如今已成为人们购物方式的一部分，但它们的购物表现并不总是令人满意。它们可能在没有询问用户需求的情况下就选定商品，忽略用户未曾想到要提及的约束条件，轻信本应核实的商品列表与评论，或者完成用户从未批准的购买。一旦助手被部署上线，每一次这样的失误都会以错误商品、退货或信任流失的形式真实地影响客户。Visa 智能体商务基准是一个端到端的评估体系，让模型开发者能够在部署之前发现这些失败。其首个发布版本测试模型能否推断出特定客户的真实需求，并找到满足该需求的商品报价。它通过购物场景（我们称之为“情节”/episode）来实现，每个场景都经过设计，用以探测上述一种或多种失败模式。一个情节以模拟客户发出的不完整请求开始，该客户的关键决定性情况会逐渐显现……（摘要在此处截断）

    arXiv:2612.03215v1 Announce Type: cross  Abstract: Shopping assistants that search, compare, and buy on a person's behalf are now part of how people shop, and they do not always shop well. They choose a product without asking what the person needs, overlook constraints the person never thought to mention, trust listings and reviews they should have checked, or complete a purchase the person never approved. Once an assistant is deployed, each such failure reaches a real customer as a wrong product, a return, or lost trust. The Visa Agentic Commerce Benchmark is an end-to-end evaluation that lets model developers find these failures before deployment. Its first release tests whether a model can work out what a particular customer needs and find the offer that meets it. It does so through shopping scenarios, which we call episodes, each designed to probe one or more of these failures. An episode begins with an incomplete request from a simulated customer whose decisive circumstances surfa
    
[^129]: 并非你所想之处：哪些步骤对机器人策略至关重要

    Not Where You Think: Which Steps Matter to Robot Policies

    [https://arxiv.org/abs/2612.03212](https://arxiv.org/abs/2612.03212)

    该论文通过“破坏”与“修复”两种度量方法发现，机器人策略中代价最大的失误发生在接触前的接近阶段，而纠正最难学习的时刻是抓取，从而颠覆了“接触事件（如抓取与释放）才是关键步骤”的传统假设。

    

    机器人学习中一个常见的假设是：真正重要的步骤是接触事件，例如抓取物体和释放物体。我们在回合的每个阶段用两种度量方法对闭环视觉-语言-动作模型和世界动作模型进行了测试。“破坏”度量一个错误会造成多大代价：从同一保存的仿真器状态出发的两个分支，仅因手部一次短暂的水平推动而不同。“修复”度量一次纠正能够挽回多少：一个通过强化学习训练的残差策略只允许在一个短时间窗口内行动。这一假设并不成立。推动造成的最大代价出现在接触之前的接近阶段，而非抓取时刻：在来自四个基准的八个任务套件中，接近阶段损失了7.4到34.1个百分点的成功率，而抓取阶段仅为4.4到13.6个百分点，且在六个任务套件上差异显著。纠正则在抓取时最难学习。我们在闭环中找到了这种反转的原因：推动之后，手部每（步）最多只能挽回偏移量的3.9%……

    arXiv:2612.03212v1 Announce Type: cross  Abstract: A common assumption in robot learning is that the steps that matter are the contact events, such as grasping an object and releasing it. We test it for closed-loop vision-language-action models and world action models with two measures at each phase of an episode. Breaking measures what an error costs: two branches from the same saved simulator state differ only by a brief horizontal push of the hand. Fixing measures what a correction can recover: a residual policy trained with reinforcement learning may act only inside one short window. The assumption does not hold. A push costs the most during the approach before contact, not at the grasp: 7.4 to 34.1 percentage points of success against 4.4 to 13.6 across eight task suites from four benchmarks, significantly more on six. Corrections are hardest to learn at the grasp. We find the cause of this reversal in the closed loop. After a push the hand recovers at most 3.9% of the offset per 
    
[^130]: DoG：通过事后轨迹重构嗅探LLM智能体中的过度自信

    DoG: Sniffing Out Overconfidence in LLM Agents via Post-hoc Trajectory Restructuring

    [https://arxiv.org/abs/2612.03206](https://arxiv.org/abs/2612.03206)

    提出DoG方法，通过将LLM智能体的线性执行轨迹事后重构为有向无环图（DAG），显式建模推理步骤与工具输出之间的逻辑依赖关系，从而更准确地估计智能体置信度并有效缓解其过度自信问题。

    

    大型语言模型（LLM）智能体的过度自信问题对其在复杂、高风险任务中的可靠部署构成了重大挑战。当前的置信度估计方法主要将智能体的执行过程视为扁平的、按时间排序的序列。这种过度简化从根本上无法捕捉智能体推理中固有的复杂逻辑依赖、分支路径、错误传播和工具交互。为解决这一问题，我们提出了DAG of Grounds（DoG），这是一种通过事后轨迹重构进行智能体置信度估计的新方法。通过将线性轨迹转换为有向无环图（DAG），DoG显式地将智能体最终答案的依据映射到其中间推理步骤和工具输出上。我们在三个涉及长程推理和迭代工具使用的基准（GAIA、GPQA和HLE）上对DoG进行了评估。实验表明，DoG优于为通用LLM输出设计的现有校准方法。

    arXiv:2612.03206v1 Announce Type: new  Abstract: The overconfidence of Large Language Model (LLM) agents poses a critical challenge to their reliable deployment for complex, high-stakes tasks. Current confidence estimation methods predominantly treat agent execution as a flat, time-ordered sequence. This oversimplification fundamentally fails to capture the complex logical dependencies, branching paths, error propagation, and tool interactions inherent in agentic reasoning. To address this, we introduce DAG of Grounds (DoG), a novel method for agent confidence estimation via post-hoc trajectory restructuring. By transforming linear trajectories into Directed Acyclic Graphs (DAGs), DoG explicitly maps the grounding of an agent's final answer to its intermediate reasoning steps and tool outputs. We evaluate DoG on three benchmarks (GAIA, GPQA, and HLE), which involve long-horizon reasoning and iterative tool use. DoG outperforms existing calibration methods designed for general LLM outpu
    
[^131]: 论模糊情境下的工具使用与选择

    On Tool Use and Selection Under Ambiguity

    [https://arxiv.org/abs/2612.03203](https://arxiv.org/abs/2612.03203)

    该论文通过从工具文档中移除关键信息来建立LLM工具调用的性能上限，发现前沿模型在不同模糊程度下能接近该上限，但复杂函数即使有文档记录仍会损害性能，且模型有时会忽视已记录的参数约束。

    

    大型语言模型（LLM）在工具使用基准测试中已达到饱和，日常使用也已十分普遍。然而，一些实际使用中的挫败感依然存在：对于文档稀疏或含有未记录隐性知识的工具，模型表现滞后。我们假设模型能够充分利用所提供的工具文档，且性能差距（即使在困难环境中）恰好对应于缺失的信息。通过简单的数据检索设置，我们引入了从工具文档中移除关键信息的工具调用任务，使我们能够建立模型性能的预期上限，并量化自动文档探索方法何时能成功恢复这些信息。支持我们假设的结果是：(1) 前沿LLM在不同模糊程度下均能接近该性能上限。与之相悖的是：(2) 即使有文档记录，更复杂的函数仍会损害性能，且模型有时会忽视文档中已记录的参数约束。

    arXiv:2612.03203v1 Announce Type: new  Abstract: Large Language Models (LLMs) saturate tool-use benchmarks, and everyday use is now commonplace. However, some practical frustrations remain: For tools with sparse documentation or undocumented tacit knowledge, performance lags. We hypothesize that models fully leverage the provided tool documentation, and that gaps in performance, even in difficult environments, correspond exactly to the missing information. Using simple data-retrieval settings, we introduce tool calling tasks where critical information is removed from the tool documentation, allowing us to form expected ceilings of model performance and to quantify when automatic documentation exploration methods successfully recover this information. Supporting our hypothesis, (1) frontier LLMs perform near this ceiling at different levels of ambiguity. Against it, (2) more complex functions impair performance even when documented, and models sometimes ignore documented parameter const
    
[^132]: 超越视觉幻觉：通过知识冲突对视频理解进行基准测试

    Beyond Visual Hallucinations: Benchmarking Video Understanding via Knowledge Conflicts

    [https://arxiv.org/abs/2612.03202](https://arxiv.org/abs/2612.03202)

    该论文提出通过知识冲突而非视觉幻觉来构建反事实视频，并推出VIKON基准（含467个问答对），从而在视觉证据与先验世界知识相冲突的场景下，有效评估视频大语言模型的真正视觉理解能力。

    

    视频理解是视频大语言模型的一项基础能力，然而现有基准测试在很大程度上依赖于与真实世界知识一致的视频，这使得难以区分模型是真正具备视觉理解能力，还是仅仅依赖于记忆中的知识。近期的研究尝试利用反事实视频来压力测试模型的泛化能力，但这类方法往往会引入幻觉内容，从而损害视频质量以及问题的可回答性。与之相反，我们提出通过知识冲突来构建反事实视频，这使我们能够在不需要视觉上不合理或产生幻觉细节的情况下，引入与真实世界知识的偏差。为此，我们提出了VIKON，一个用于评估在视觉证据与先验世界知识发生冲突情形下视频理解能力的基准。VIKON包含212个独特案例上的467个问答对，涵盖四个类别：常识、故事、科幻等。

    arXiv:2612.03202v1 Announce Type: cross  Abstract: Video understanding is a fundamental capability of video large language models (Video-LLMs), yet existing benchmarks largely rely on videos consistent with real-world knowledge, making it difficult to distinguish genuine visual understanding from reliance on memorized knowledge. Recent efforts have explored counterfactual videos to stress-test model generalization, but often introduce hallucinated content that compromises video quality and question answerability. In contrast, we propose constructing counterfactual videos through knowledge conflicts, which allow us to introduce deviations from real-world knowledge without requiring visually implausible or hallucinated details. To this end, we introduce VIKON, a benchmark for evaluating video understanding under conflicts between visual evidence and prior world knowledge. VIKON comprises 467 question-answer pairs across 212 unique cases spanning four categories: commonsense, stories, sci
    
[^133]: LoopT$^3$：循环测试时训练作为前馈式3DGS重建的神经优化器

    LoopT$^3$: Looped Test-Time Training as a Neural Optimizer for Feed-forward 3DGS Reconstruction

    [https://arxiv.org/abs/2612.03196](https://arxiv.org/abs/2612.03196)

    LoopT$^3$将循环测试时训练网络作为神经优化器迭代精化高斯，并把视频扩散模型生成的想象视图作为额外约束进行交叉校验，从而实现线性时间的前馈式3DGS重建，在长输入序列下取得最高的重建质量。

    

    前馈式3D高斯泼溅（3DGS）方法可以在几秒钟内重建场景，但它们在单次前向传播中预测高斯且缺乏反馈机制。因此，在长输入序列下，其重建质量落后于基于优化的方法。为此，我们提出了LoopT$^3$，一种线性时间复杂度的前馈式3DGS方法，它使用循环测试时训练（TTT）网络作为神经优化器来迭代地精化高斯。在每次循环中，该方法将其渲染结果与输入视图之间的残差反馈回同一网络以校正高斯。为了提升外推视角的重建质量，LoopT$^3$采用了一个统一的优化框架，将视频扩散模型想象生成的视图作为额外约束，并与真实捕获的视图进行交叉校验。在DL3DV-140和Tanks&Temples数据集上使用16至64个输入视图时，LoopT$^3$在所有对比方法中取得了最高的PSNR，并超越了以往的方法。

    arXiv:2612.03196v1 Announce Type: cross  Abstract: Feed-forward 3D Gaussian Splatting (3DGS) methods reconstruct scenes within seconds, but they predict the Gaussians in a single pass without feedback. As a result, they fall behind optimization-based methods in reconstruction quality with long input sequences. To this end, we propose LoopT$^3$, a linear-time feed-forward 3DGS method that uses a looped test-time training (TTT) network as a neural optimizer to refine the Gaussians iteratively. In each loop, it feeds the residuals between its renderings and the input views back into the same network to correct the Gaussians. To improve the quality at extrapolated views, LoopT$^3$ uses a unified optimization framework that treats views imagined by a video diffusion model as additional constraints and cross-checks them against the captured views. On DL3DV-140 and Tanks&Temples with 16 to 64 input views, LoopT$^3$ achieves the highest PSNR among all compared methods and outperforms the previ
    
[^134]: 目标熵直接偏好优化

    Target-Entropy Direct Preference Optimization

    [https://arxiv.org/abs/2612.03195](https://arxiv.org/abs/2612.03195)

    该论文提出目标熵直接偏好优化（Target-Entropy DPO），通过将偏好响应的平均token级预测熵引导至预设目标值，实现双向正则化，在保留原始DPO目标的同时有效避免过度自信与过度不确定性，且无需额外的奖励模型或数据标注。

    

    直接偏好优化（DPO）已成为一种被广泛使用的、用于将语言模型与成对偏好对齐的方法。然而，其相对排序目标并未显式地控制策略对偏好响应的预测置信度，使得偏好优化可能产生过度尖锐的token分布。尽管熵最大化可以缓解过度自信问题，但无约束的熵提升可能引入过度的不确定性。我们提出目标熵直接偏好优化，这是一种简单的扩展方法，将偏好响应的平均token级预测熵引导至预设的目标值。由此产生的双向正则化在保留原始DPO目标的同时，既抑制熵收缩，又抑制不受控的熵增长。目标熵DPO不需要额外的奖励模型或数据标注，且实现开销极小。在全参数偏好微调实验中……

    arXiv:2612.03195v1 Announce Type: new  Abstract: Direct preference optimization (DPO) has become a widely used approach for aligning language models with pairwise preferences. However, its relative ranking objective does not explicitly control the predictive confidence of the policy on preferred responses, allowing preference optimization to produce overly sharp token distributions. Although entropy maximization can alleviate overconfidence, unconstrained entropy promotion may introduce excessive uncertainty. We propose Target-Entropy DPO, a simple extension that steers the average token-level predictive entropy of preferred responses toward a prescribed target. The resulting two-sided regularization preserves the original DPO objective while discouraging both entropy contraction and uncontrolled entropy growth. Target-Entropy DPO requires no additional reward model or data annotation and introduces minimal implementation overhead. Across full-parameter preference-tuning experiments wi
    
[^135]: 基于眼动追踪的阅读理解预测中读者级与题目级响应信息的成对评估

    Paired Evaluation of Reader- and Question-Level Response Information for Eye-Tracking-Based Reading-Comprehension Prediction

    [https://arxiv.org/abs/2612.03188](https://arxiv.org/abs/2612.03188)

    该论文提出成对评估协议，发现题目级响应信息的增益在加入区分性输入后缩减至0.3–0.5个AUROC百分点，而读者级信息在OneStop数据集上保持约6个百分点的稳健增益，因此主张将当前试验性能与利用其他响应信息增强的性能分开报告。

    

    arXiv:2612.03188v1 公告类型：交叉发表 摘要：基于眼动追踪的阅读理解预测的评估方案在所保留的读者和文本方面存在差异，在训练中是否包含同一读者其他响应或同一问题其他响应的正确性标签方面也有所不同。因此，报告的性能可能同时反映当前试验的输入和来自其他响应的信息。我们采用成对比较方法，在保持基础预测器和测试观测固定不变的情况下，加入交叉拟合的读者级或题目级校正。在OneStop和SB-SAT数据集上，加入能够区分问题的输入后，较大的题目级增益降至0.3和0.5个AUROC百分点。OneStop的读者级增益在各种表示方式下保持约六个AUROC百分点。在序贯评估中，较早的响应提升了总体AUROC，但未能提升读者内的排名。这些差异表明应当将当前试验的性能与借助其他响应信息增强的性能分开报告。

    arXiv:2612.03188v1 Announce Type: cross  Abstract: Evaluation protocols for eye-tracking-based reading-comprehension prediction differ in which readers and texts are heldout.They also differ in whether training contains correctness labels from other responses by the same reader or to the same question. Reported performance can therefore reflect both current-trial inputs and information from other responses. We use paired comparisons that hold the base predictor and test observations fixed while adding cross-fitted reader or question corrections. On OneStop and SB-SAT, large question-level gains fall to 0.3 and 0.5 AUROC percentage points after inputs that distinguish questions are added. The OneStop reader-level gain remains about six AUROC percentage points across representations. In a prequential evaluation, earlier responses improve pooled AUROC but not within-reader ranking. These differences support reporting current-trial performance separately from performance augmented with oth
    
[^136]: 联邦大语言模型个性化：从微调到非参数化智能体适配

    Federated LLM Personalization: from Fine-Tuning to Non-Parametric Agent Adaptation

    [https://arxiv.org/abs/2612.03187](https://arxiv.org/abs/2612.03187)

    本综述系统梳理了联邦学习框架下大语言模型个性化的两条技术路线——基于参数的微调与基于提示、记忆和技能的非参数化智能体适配，并对比了共享内容与本地保留内容以及本地信息如何引导协同知识的使用。

    

    个性化大语言模型（LLM）需要将其适配到不同用户和机构的任务、领域和偏好。联邦学习使协同适配成为可能，而无需汇集本地训练数据，但单一的共享解决方案可能无法满足这些不同的需求。本综述研究了协同知识如何被融入到客户端特定的适配中。我们首先回顾了同构与异构模型设置下基于参数的微调方法，然后将分析扩展到通过提示、记忆和技能实现的非参数化智能体适配。在这些路径中，我们比较了哪些内容被共享、哪些内容保留在本地，以及本地信息如何引导协同知识的使用。我们区分了迁移兼容性与个性化收益，考察了共享知识如何在每个客户端的模型和执行环境中发挥作用。我们还讨论了数据集、评估设置和基线方法。

    arXiv:2612.03187v1 Announce Type: new  Abstract: Personalizing large language models (LLMs) requires adapting them to the tasks, domains, and preferences of different users and institutions. Federated learning enables collaborative adaptation without pooling local training data, but a shared solution may not meet these different requirements. This survey examines how collaborative knowledge is incorporated into client-specific adaptations. We first review parameter-based fine-tuning under homogeneous and heterogeneous model settings, then extend the analysis to non-parametric agent adaptation through prompts, memory, and skills. Across these routes, we compare what is shared, what remains local, and how local information guides the use of collaborative knowledge. We distinguish transfer compatibility from personalization benefits, examining how shared knowledge is made useful within each client's model and execution environment. We also discuss datasets, evaluation settings, and baseli
    
[^137]: 临界序列长度：关于文档结构如何限制梯度噪声降低的注记

    Critical Sequence Length: A Note on How Document Structure Bounds Gradient-Noise Reduction

    [https://arxiv.org/abs/2612.03183](https://arxiv.org/abs/2612.03183)

    该论文提出“临界序列长度S*”概念，证明梯度噪声由随1/S衰减的逐token项与文档内token相关性造成的噪声下限两部分组成，超过S*后增长序列长度几乎不再降低梯度噪声，从而修正了传统“S加倍则B减半”的缩放规则。

    

    LLM预训练通常将训练序列中的每个token视为梯度的独立样本。在这一假设下，对于批大小B和序列长度S，梯度噪声按1/(BS)缩放，因此每当S加倍时B就应减半。我们证明该规则在超过某一长度后会失效，并且这个失效点是可以测量的。基于一个关于下一token训练中梯度噪声如何产生的简单模型，我们将噪声分为两部分：一个随1/S平均抵消的逐token项，以及一个由同一文档内token之间的相关性所导致的、不会消失的噪声下限。这两者在临界序列长度S*处相交。低于S*时，更长的序列会降低梯度噪声；高于S*时，增加的只是上下文，几乎不再降低噪声。我们在参数量从125M到1B的GPT模型上验证了这一图景，这些模型分别在短网络文档和整本书籍上训练，发现该模型拟合良好（摘要在此处截断）

    arXiv:2612.03183v1 Announce Type: cross  Abstract: LLM pre-training commonly treats every token in a training sequence as an independent sample of the gradient. Under this assumption, gradient noise scales as 1/(BS) for batch size B and sequence length S, so B is halved whenever S is doubled. We show that this rule breaks down beyond a certain length, and that the point where it breaks down can be measured. Guided by a simple model of how gradient noise arises in next-token training, we split the noise into two parts: a per-token term that averages away as 1/S, and a floor, caused by correlations between tokens of the same document, that does not. The two meet at a critical sequence length S*. Below it, longer sequences reduce gradient noise; above it, they add context but barely reduce the noise. We test this picture on GPT models from 125M to 1B parameters, trained on short web documents (FineWeb-Edu) and on whole books (Project Gutenberg), and find that it fits well, with informativ
    
[^138]: ρ-bench：评估基于角色的智能体中目标导向的主动性

    $\rho$-bench: Evaluating Goal-Directed Initiative in Role-Based Agents

    [https://arxiv.org/abs/2612.03181](https://arxiv.org/abs/2612.03181)

    该论文提出 ρ-bench 基准，通过 150 个任务族和五种交互条件系统评估语言智能体的目标导向主动性，发现模型能力越强并不一定越善于判断何事值得做，且提供上下文与明确请求可将目标质量从 36.5% 显著提升至 70.1%。

    

    随着语言智能体能力的不断增强，它们是否也更善于判断什么事情值得去做？我们提出了 ρ-bench，一个衡量目标导向主动性的基准，包含跨三个商业领域的 150 个任务族。五种交互条件在可用信息、目标的明确程度以及推进任务的机会或许可上各有不同。在七个模型中，Claude Opus 5-5 在自然角色履行方面领先（45.1% 成功率），其次是 DeepSeek 4.1 Flash（37.8%）。然而，当目标被明确指定时，模型排名会发生变化：在匹配比较中，前沿模型组在自然开场下的领先优势为 4.4 个百分点，而在明确请求下为 11.0 个百分点。在 GPT 系列内部，更高的整体性能并不意味着各能力的均匀提升。在决策边界处反应良好的模型未必经常到达这些边界。最后，提供上下文和明确请求可将目标质量从 36.5% 提升至 70.1%，但所有三次尝试……（摘要至此截断）

    arXiv:2612.03181v1 Announce Type: new  Abstract: As language agents become more capable, do they also become better at deciding what is worth doing? We introduce $\rho$-bench, a benchmark of goal-directed initiative with 150 task families across three business domains. Five interaction conditions vary the available information, objective explicitness, and opportunity or permission to proceed. Across seven models, Claude Opus 5-5 leads natural role fulfillment (45.1% success), followed by DeepSeek 4.1 Flash (37.8%). Yet model rankings change when objectives are specified: the frontier group leads by 4.4 percentage points under natural openings versus 11.0 under explicit requests in matched comparisons. Within the GPT family, higher overall performance does not imply uniform gains across capabilities. Models that respond well at decision boundaries need not reach them often. Finally, supplying context and an explicit request raises goal quality from 36.5% to 70.1%, but all three attempts
    
[^139]: SmartX：用于真实世界多解剖部位X线判读的开放视觉-语言基础模型

    SmartX: an open vision-language foundation model for real-world multi-anatomy X-ray interpretation

    [https://arxiv.org/abs/2612.03177](https://arxiv.org/abs/2612.03177)

    SmartX是在覆盖10个解剖区域的270万张X线片及配对报告上预训练的开放视觉-语言基础模型，在分类、检测、报告生成和图文检索等78项任务中全面超越现有模型，并经多中心外部验证和前瞻性研究证实了出色的泛化能力与临床价值。

    

    常规X线摄影判读涉及多个不同的解剖区域，然而现有基础模型大多聚焦于胸部影像，在其他解剖部位的临床证据有限。本文提出SmartX，一个开放的视觉-语言基础模型，在覆盖10个解剖区域的270万张X线片及其配对报告上进行预训练。在涵盖分类、检测、报告生成和图文检索的78项任务中，SmartX在每个任务类别中均优于对比模型。在内部验证中，SmartX在全部10个解剖区域均取得了最高的异常分类AUROC（85.0-94.7%），同时能更完整地识别共存异常且假阳性更少。在14个外部中心，SmartX相比最强对比模型取得平均8.72个百分点的AUROC提升（95% CI，7.49-9.84）。在一项包含7,557次检查的前瞻性研究中，SmartX保持了6.16个百分点的AUROC提升（95% CI，4.49-7.83）。

    arXiv:2612.03177v1 Announce Type: cross  Abstract: Routine radiographic interpretation spans diverse anatomical regions, yet existing foundation models have largely focused on chest imaging with limited clinical evidence elsewhere. Here we present SmartX, an open vision-language foundation model pretrained on 2.7 million radiographs with paired reports spanning 10 anatomical regions. Across 78 tasks covering classification, detection, report generation and image-text retrieval, SmartX outperformed comparators in each task category. In internal validation, SmartX achieved the highest abnormality-classification AUROCs (85.0-94.7%) in all 10 regions while identifying coexisting abnormalities more completely with fewer false positives. Across 14 external centers, SmartX achieved a mean AUROC gain of 8.72 percentage points (95% CI, 7.49-9.84) over the strongest comparator. In a prospective study of 7,557 examinations, SmartX sustained AUROC gains of 6.16 percentage points (95% CI, 4.49-7.83
    
[^140]: Vistral：以第三人称3D为锚定的流式第一人称视频生成

    Vistral: Streaming Egocentric Video Generation Grounded in Exocentric 3D

    [https://arxiv.org/abs/2612.03175](https://arxiv.org/abs/2612.03175)

    该论文提出Vistral，通过将第三人称视频一次性提升为缓存的3D点云并逐块渲染注入生成过程，实现了以现实为锚的流式第一人称视频生成，有效抑制了长时自回归生成中的幻觉漂移。

    

    视频生成模型往往会合成出视觉上看似合理、却与场景不一致的内容，从学习到的先验中幻觉出未被观测到的区域。在长时间的自回归生成过程中，这些幻觉会不断累积，导致生成的视频逐渐偏离真实环境。同步的第三人称（外视角）视频提供了对物理场景的独立观测，能够将第一人称（自我中心）视频生成锚定于现实。然而，在弥合第三人称相机与第一人称相机之间极端视角差异的同时，如何在长时间范围内持续保持这种现实锚定仍然具有挑战性。我们提出了Vistral——一个以现实为锚的流式外视角到第一人称（exo-to-ego）视频生成器。给定一个初始第一人称帧和目标相机轨迹，Vistral将外视角视频一次性提升为缓存的3D点云，并逐块地将其渲染到各个目标第一人称视图分块中，这些渲染得到的观测被注入到历史通路中……

    arXiv:2612.03175v1 Announce Type: cross  Abstract: Video generation models often synthesize visually plausible yet scene-inconsistent content, hallucinating unobserved regions from learned priors. Over long autoregressive roll-outs, these hallucinations compound and cause the generated video to drift away from the actual environment. A simultaneous third-person exocentric video provides an independent observation of the physical scene that can ground first-person egocentric generation in reality. However, bridging the extreme viewpoint gap between third- and first-person cameras while maintaining this grounding over long horizons remains challenging. We present Vistral, a reality-grounded streaming exo-to-ego video generator. Given an initial egocentric frame and a target camera trajectory, Vistral lifts the exocentric video into a cached 3D point cloud once and renders it into each target egocentric view chunk by chunk. These rendered observations are injected into the history pathway
    
[^141]: 参数与边界算子修订对物理信息代理模型的代价：复合材料固化周期优化中的盈亏平衡复用次数

    What Parameter and Boundary-Operator Revisions Cost a Physics-Informed Surrogate: Break-Even Reuse in Composite Cure-Cycle Optimization

    [https://arxiv.org/abs/2612.03173](https://arxiv.org/abs/2612.03173)

    本文量化了物理信息神经算子（PINO）代理模型在热压罐固化条件发生参数与边界算子修订后的再训练成本，并揭示了其相对有限元求解的盈亏平衡复用次数随单次求解成本的变化规律。

    

    物理信息神经网络（PINN）和物理信息神经算子（PINO）代理模型已被开发用于厚碳纤维-环氧树脂航空航天层压板的固化周期优化，否则每个候选固化周期都需要一次有限元方法（FEM）求解来检验温度和固化度限制。据称这些代理模型比FEM快多达500倍，且在物理条件固定的情况下，其训练成本可通过多次运行摊销。在热压罐固化过程中，固化模型的输入会随预浸料出罐时间、工装以及零件在热压罐中的位置而变化，而每次此类修订都要求重新训练代理模型。本文测量了在物理修订条件下重训练成本的表现，以及由此产生的盈亏平衡复用次数如何随单次FEM求解成本而变化。基于对38 mm AS4/8552层压板热压罐固化一维模型的二十次FEM求解所训练的PINO，被施加了五次参数修订和一次边界算子修订（摘要在此处截断）

    arXiv:2612.03173v1 Announce Type: new  Abstract: Physics-informed neural network (PINN) and physics-informed neural operator (PINO) surrogates have been developed for cure-cycle optimization of thick carbon-epoxy aerospace laminates, where each candidate cycle otherwise needs a finite element method (FEM) solve to check temperature and degree-of-cure limits. They are cited as up to 500 times faster than FEM, with training cost amortized over many runs at fixed physics. In autoclave cure the inputs to a cure model change with prepreg out-time, tooling and the part's position in the autoclave, and each such revision requires the surrogate to be retrained. This paper measures how that retraining cost behaves under physics revision and how the resulting break-even reuse count scales with the cost of one FEM solve. A PINO trained on twenty FEM solves of a one-dimensional model of the autoclave cure of a 38 mm AS4/8552 laminate is subjected to five parameter revisions and one boundary-operat
    
[^142]: 思考需要遗忘：量子语言模型却无法承受遗忘

    Thinking Needs Forgetting: A Quantum Language Model Cannot Afford To

    [https://arxiv.org/abs/2612.03170](https://arxiv.org/abs/2612.03170)

    该论文将维格纳朋友思想实验具体化，把作为“朋友”的语言模型的推理建模为可逆量子计算，发现其两个测量结果分支会在数万亿个辅助量子比特上留下互不相同的记录，干涉可见度随记录不同的量子比特数呈指数衰减，因此恢复分支间干涉需要相干控制海量量子比特——保持全局相干的量子语言模型无法承受“遗忘”所需的代价。

    

    埃弗雷特的多世界诠释描述了在全局相干量子态中持有确定测量记录的观察者。维格纳的朋友思想实验则追问：外部观察者需要满足什么条件，才能揭示这些分支之间的干涉。我们通过以下方式使这一问题变得具体：将“朋友”设定为一个对其自身测量结果进行推理的语言模型，并将她的推断表示为可逆的量子计算。对于70亿和270亿参数的Qwen模型，我们所研究的实现在两个结果分支中于数万亿个辅助量子比特上留下了互不相同的记录。要恢复干涉，需要对这些量子比特进行相干控制。如果每个未受保护的量子比特独立弛豫，干涉可见度将随记录不同的量子比特数量呈指数衰减。若要让270亿参数模型的记录保持一小时不变、同时维持90%的理想可见度，量子比特的弛豫时间需要约26 b（原文在此处截断）。

    arXiv:2612.03170v1 Announce Type: cross  Abstract: Everett's many-worlds interpretation describes observers with definite measurement records within a globally coherent quantum state. Wigner's friend asks what it would take for an outside observer to reveal interference between such branches. We make the question concrete by taking the friend to be a language model, which reasons about her measurement, and by representing her inference as a reversible quantum computation. For the 7- and 27-billion-parameter Qwen models, the implementations we study leave different records on trillions of auxiliary qubits in the two outcome branches. Recovering interference requires coherent control of these qubits. If each unprotected qubit relaxes independently, the interference visibility falls exponentially with the number of qubits whose records differ. Holding the 27B model's record unchanged for one hour while keeping 90% of the ideal visibility would require a qubit relaxation time of about 26 b
    
[^143]: DexUnison：面向灵巧操作的基准测试与自动化数据引擎

    DexUnison: A Benchmark and Automated Data Engine for Dexterous Manipulation

    [https://arxiv.org/abs/2612.03165](https://arxiv.org/abs/2612.03165)

    该论文提出了包含100个桌面任务的灵巧手操作仿真基准DexUnison，以及自动化数据引擎DexFactory，用于自动完成场景构建、操作合成和评估器生成，解决了传统脚本生成和遥操作方法成本高、难以规模化的问题。

    

    大规模示范数据集和标准化基准推动了基于夹爪的操作研究，然而要将这一进展扩展到灵巧手，需要能够捕捉功能性任务中细粒度手-物体交互的资源。基于脚本的生成器需要针对特定任务的工程开发，而遥操作则需要操作者投入大量精力，这限制了可用于学习和评估的行为。我们提出了DexUnison，这是一个仿真基准，包含覆盖多种应用场景的100个桌面任务，涵盖功能性活动中的持续手内操作和独立手指驱动。每个任务将用于策略学习的示范与可执行环境、可配置的初始状态以及任务特定评估器相结合。我们提出了DexFactory，这是一个协调场景构建、操作合成和评估器生成的自动化数据引擎。Code-as-Policy（CaP）生成任务（原文摘要在此处截断）

    arXiv:2612.03165v1 Announce Type: cross  Abstract: Large-scale demonstration datasets and standardized benchmarks have advanced gripper-based manipulation, yet extending this progress to dexterous hands requires resources that capture fine-grained hand-object interactions within functional tasks. Script-based generators require task-specific engineering, while teleoperation incurs substantial operator effort, limiting the behaviors available for learning and evaluation. We introduce DexUnison, a simulation benchmark comprising 100 tabletop tasks across diverse application settings, covering sustained in-hand manipulation and independent finger actuation within functional activities. Each task pairs demonstrations for policy learning with executable environments, configurable initial states, and task-specific evaluators. We propose DexFactory, an automated Data Engine coordinating scene construction, manipulation synthesis, and evaluator generation. Code-as-Policy (CaP) generates task o
    
[^144]: PRESS-AD：用于少样本工业异常检测中编码器监督与评分的PCA残差方法

    PRESS-AD: PCA Residuals for Encoder Supervision and Scoring in Few-Shot Industrial Anomaly Detection

    [https://arxiv.org/abs/2612.03160](https://arxiv.org/abs/2612.03160)

    PRESS-AD将拟合于正常特征的PCA残差分数作为统一准则，同时驱动监督特征自适应与异常评分，无需独立检测头，在少样本工业异常检测任务中于MVTec-AD和VisA上达到最先进性能。

    

    少样本监督的工业异常检测旨在从稀缺的正常图像和像素级标注的异常中检测并定位缺陷。在监督有限的情况下，神经检测头容易对已观测到的缺陷过拟合，而基于冻结特征的统计检测器则无法根据缺陷标注调整其特征表征。我们提出了PRESS-AD（用于编码器监督与评分的PCA残差方法），该方法利用拟合于正常特征的主成分分析（PCA）残差分数，作为监督特征自适应与异常检测的共享准则，无需单独学习的检测头。正则化残差白化在固定PCA统计量的条件下提供方差感知的分数和特征梯度，用于掩码监督的低秩自适应，同时仅用正常样本进行的PCA重拟合会随着特征的演化更新参考基准。在MVTec-AD和VisA数据集上的大量实验表明，PRESS-AD实现了最先进的检测性能。

    arXiv:2612.03160v1 Announce Type: cross  Abstract: Anomaly supervised few shot industrial anomaly detection aims to detect and localize defects from scarce normal images and pixel-annotated anomalies. With limited supervision, neural detection heads risk overfitting to observed defects, whereas frozen-feature statistical detectors cannot adapt their representations to defect annotations. We propose PCA Residuals for Encoder Supervision and Scoring (PRESS-AD), which uses a principal component analysis (PCA) residual score fitted to normal features as a shared criterion for supervised feature adaptation and anomaly detection, without a separate learned detection head. Regularized residual whitening provides variance-aware scores and feature gradients for mask-supervised low-rank adaptation with fixed PCA statistics, while normal-only PCA refitting updates the reference as features evolve. Extensive experiments on MVTec-AD and VisA demonstrate that PRESS-AD achieves state-of-the-art detec
    
[^145]: EventBridgeVLM：常开事件相机与按需RGB，实现高效视频-语言理解

    EventBridgeVLM: Always-On Events, On-Demand RGB for Efficient Video-Language Understanding

    [https://arxiv.org/abs/2612.03156](https://arxiv.org/abs/2612.03156)

    该论文提出EventBridgeVLM，通过常开的低功耗事件相机决定何时按需捕获RGB帧，并将帧间运动压缩为紧凑的事件token与RGB token交错输入，从而显著减少视频-语言理解中的计算和能源浪费。

    

    未来的个人智能体将依靠电池供电的边缘设备来捕获视觉输入，并依靠视觉-语言模型（VLM）来解读这些视觉信号。大多数提升视频-VLM效率的方法都是在RGB捕获之后减少VLM所处理的视觉token。然而，边缘设备仍会持续捕获和编码VLM永远不会使用的冗余帧，造成大量的计算和能源浪费。我们提出了EventBridgeVLM，这是一种新颖的VLM范式，它保持一台低功耗事件相机常开，并利用其数据流来决定何时捕获RGB帧，同时表示这些帧之间的运动。EventBridgeVLM采用一个轻量级事件编码器来跟踪自上一个RGB帧以来的视觉变化，并在累积变化达到阈值时触发新的捕获。在每次触发时，它将自上次捕获以来记录的事件压缩为紧凑的token，并将这些事件token与RGB token进一步交错（摘要原文在此处截断）。

    arXiv:2612.03156v1 Announce Type: cross  Abstract: Future personal agents will rely on battery-powered edge devices to capture visual input and on vision-language models (VLMs) to interpret these visual signals. Most methods for improving video-VLM efficiency reduce the visual tokens the VLM processes after RGB capture. However, the edge device still keeps capturing and encoding redundant frames that the VLM never uses, resulting in significant computation and energy waste. We introduce EventBridgeVLM, a novel VLM paradigm that keeps a low-power event camera active and uses its stream both to decide when to capture RGB frames and to represent the motion between them. EventBridgeVLM adopts a lightweight event encoder to track visual changes since the last RGB frame and trigger a new capture when the accumulated change signals one. Upon each trigger, it compresses the events recorded since the previous capture into compact tokens, further interleaves these event tokens with the RGB token
    
[^146]: 基于物理的神经逆渲染用于反射率感知的非视距重建

    Physically Based Neural Inverse Rendering for Reflectance-Aware Non-Line-of-Sight Reconstruction

    [https://arxiv.org/abs/2612.03146](https://arxiv.org/abs/2612.03146)

    该论文提出了一种基于物理的神经逆渲染框架，在不改变采集硬件的前提下将非视距成像重新表述为反射率恢复问题，通过可微瞬态渲染管线同时重建场景几何与可解释的反射率图，提升了重建质量。

    

    瞬态非视距（NLOS）测量同时编码了隐藏场景的几何信息和反射特性。然而，现有的非视距重建方法将反射率压缩为各向同性的强度体。在这项工作中，我们提出了一种神经逆渲染框架，在不改变任何采集硬件的情况下，将非视距成像重新构建为一个反射率恢复问题。我们通过使用基于物理的反演方法作为初始化，并利用预测额外反射参数的神经场景表示来细化该初始化，从而在真实波域和虚拟波域中对这一重建问题进行表述。为了优化这些参数，我们在非视距空间中引入了一个基于物理的可微瞬态渲染管线。在合成数据集和真实数据集上的实验表明，我们的方法提高了重建质量，并能够恢复出超越几何之外的可解释反射率图。

    arXiv:2612.03146v1 Announce Type: cross  Abstract: A transient non-line-of-sight (NLOS) measurement encodes both the geometry and the reflectance properties of a hidden scene. Existing NLOS reconstruction methods, however, collapse reflectance into an isotropic intensity volume. In this work, we propose a neural inverse rendering framework that recasts NLOS imaging as a reflectance-recovery problem without any change to the capture hardware. We formulate this reconstruction problem in both the real and the virtual wave domains by using a physics-based inversion method as an initialization, and refining this initialization with a neural scene representation that predicts additional reflectance parameters. To optimize these parameters, we introduce a physically based differentiable transient rendering pipeline in NLOS space. Experiments on synthetic and real datasets show that our method improves reconstruction quality and recovers interpretable reflectance maps beyond geometry alone.
    
[^147]: VideoSTORM：面向动作识别的时空全局回溯式调制

    VideoSTORM: Spatio-Temporal Overarching Retro-active Modulation for Action Recognition

    [https://arxiv.org/abs/2612.03139](https://arxiv.org/abs/2612.03139)

    提出VideoSTORM混合架构，先通过自底向上的并行时间建模构建完整的时空表征，再利用自顶向下的反馈机制将全局动作摘要回传以重新调制局部动态特征，从而提升视频动作识别性能。

    

    当前的视频识别架构主要依赖自底向上（前馈）、刺激驱动的处理方式，这种方式会均匀地提取场景中的所有局部动态。这对于捕捉细粒度的运动线索至关重要，但全局上下文——无论是通过注意力还是池化获得的——很少被用来重新审视产生它的中间特征，因此一旦动作被理解，局部动态便无法被重新加权。为解决这一问题，我们提出了VideoSTORM，一种融合自底向上（前馈）与自顶向下（反馈）机制优势的混合架构。它并非在早期层应用自顶向下的引导，而是先通过稳健的自底向上处理构建丰富的时空表征，并采用并行时间建模以保持空间特征的完整性；随后应用反馈调制机制：提取动作的全局时空摘要并将其反馈以调制……（原文摘要至此截断）

    arXiv:2612.03139v1 Announce Type: cross  Abstract: Current video recognition architectures rely mostly on bottom-up (feedforward), stimulus-driven processing, which extracts all local dynamics of a scene uniformly. This is essential for capturing fine-grained motion cues, but global context, whether obtained through attention or pooling, is rarely used to revisit the intermediate features that produced it, so local dynamics cannot be re-weighted once the action is understood. To address this, we present VideoSTORM, a hybrid architecture that draws on the strengths of both bottom-up (feedforward) and top-down (feedback) mechanisms. Rather than applying top-down guidance in the early layers, it first builds a rich spatio-temporal representation through robust bottom-up processing, using parallel temporal modeling that preserves the integrity of spatial features. It then applies a feedback modulation mechanism: a global spatio-temporal summary of the action is extracted and fed back to mo
    
[^148]: 先专业化后路由：无路由器竞争解锁混合专家模型的高事后性能

    Specialization Before Routing: Router-Free Competition Unlocks High Hindsight Performance in Mixture-of-Experts

    [https://arxiv.org/abs/2612.03136](https://arxiv.org/abs/2612.03136)

    提出SPAR$_{M@K}$训练方法，通过让专家在无路由器的竞争环境中先实现高度专业化再进行路由，从而充分释放混合专家模型在预测性能上的潜力。

    

    混合专家模型最初被提出是为了通过分工协作来提升模型的整体性能，即让每个专家处理其最擅长处理的输入。然而，近期基于MoE的大型语言模型主要因其计算效率而采用这种架构，将专家与稀疏路由器进行联合训练。先前的研究已经提供证据表明，带路由器的MoE在预测性能上是次优的；被路由选中的专家往往甚至不是其被分配输入的最佳预测器，其选择更多受到隐藏状态固有几何结构的影响。我们证明，在专家专业化方面实际上仍有巨大的提升空间。通过我们的训练流程SPAR$_{M@K}$，我们获得了一组具有强预测能力的高度专业化专家——在这组专家中，每个专家都在自己的专业领域内胜过其他专家，并且它们的整体（摘要在此处被截断）

    arXiv:2612.03136v1 Announce Type: new  Abstract: Mixture-of-Experts (MoE) was originally proposed to improve the overall performance of a model through a division of labor in which each expert handles the inputs for which it is best suited. Recent MoE-based large language models, however, have adopted this architecture primarily for its computational efficiency, training the experts jointly with sparse routers. Previous studies have provided evidence that routed MoEs are suboptimal in terms of predictive performance; the routed expert is often not even the best predictor for the inputs assigned to them, influenced more by the inherent geometry of the hidden states. We show that there is in fact substantial room for further improvement in expert specialization. Through SPAR$_{M@K}$, our training procedure, we obtain a set of highly specialized experts with strong predictive ability---a set in which each expert excels over the others in its own area of expertise, and whose collective pre
    
[^149]: Jev数字孪生：通过从选择中学习心智理论，为数百万人提供准确、廉价的个体数字孪生

    Jev Digital Twin: Accurate, Cheap Twins of Individuals for Millions, via Theory of Mind Learned from Choices

    [https://arxiv.org/abs/2612.03130](https://arxiv.org/abs/2612.03130)

    该论文提出Jev数字孪生，一个40亿参数的共享适配器模型，通过从选择行为中学习个体心智理论，以极低成本（仅需几行文本、无需训练）为数百万人实现准确且校准良好的个体选择预测，人类重测一致性达92%，超越了提示词LLM孪生和贝叶斯观察者。

    

    市场与金融研究者、政策制定者和平台需要能够了解每个人、表明自身确定程度、且能以可负担成本为数百万人运行的数字孪生。基于提示词的大语言模型孪生在个体之间差异过小，且校准往往不佳：在留出的购买数据上，已发布的GPT-4.1孪生达到人类重测一致性的85%，低于忽略个体信息时的86%。贝叶斯观察者能很好地推断偏好，但需要手工构建模型并为每个人单独拟合。为了使个体选择预测在大规模下准确、校准良好且可负担，我们提出了Jev数字孪生，这是一个40亿参数的模型，通过一个共享适配器从选择行为中学习个体的心智理论。一份个人资料和过往选择即可产生校准良好的选择概率；新个体只需几行文字描述，无需任何训练。该模型实现了最先进的个体选择预测：在397名留出个体上达到人类重测一致性的92%，并且在区分不同个体方面优于贝叶斯观察者。

    arXiv:2612.03130v1 Announce Type: new  Abstract: Market and financial researchers, policymakers and platforms need digital twins that know each person, say how sure they are and run affordably for millions. Prompted LLM twins vary too little across people and are often poorly calibrated: on held-out purchases, a released GPT-4.1 twin reaches 85% of human retest agreement, below 86% when ignoring the person. Bayesian observers infer preferences well but need hand-built models and per-person fitting. To make individual choice prediction accurate, calibrated and affordable at scale, we introduce Jev Digital Twin, a 4B model that learns individual theory of mind from choices with one shared adapter. A profile and past choices yield calibrated choice probabilities; new people need a few lines of text, no training. It achieves state-of-the-art individual choice prediction: on 397 held-out people it reaches 92% of human retest agreement and tells people apart better than the Bayesian observer
    
[^150]: 用于定量故障诊断的双反卷积滤波辅助波形分割方法

    Dual Deconvolution Filtering-aided Waveform Segmentation for Quantitative Fault Diagnosis

    [https://arxiv.org/abs/2612.03128](https://arxiv.org/abs/2612.03128)

    本文提出一种基于可微分SoftRank基尼指数的时频双反卷积滤波辅助波形分割方法（D2FWS），利用声发射信号实现了可解释的滚动轴承定量故障诊断。

    

    由于传统数据驱动模型的离散性，滚动轴承的精确定量故障诊断仍然具有挑战性，这类模型无法捕捉损伤的连续演化过程，且往往缺乏可解释性。为克服这些局限，本文提出了一种基于时频双反卷积滤波辅助波形分割（D2FWS）的可解释定量故障诊断方法，该方法利用声发射（AE）信号。受基尼指数对旋转机械中循环平稳故障冲击敏感性的启发，本文从理论上开发了一种可微分的SoftRank基尼指数，以增强模型兼容性和可解释性。论文设计了两个可解释模块，包括最大化SoftRank基尼指数的时域反卷积模块和最大化包络谱SoftRank基尼指数的频域反卷积模块，以实现自适应滤波和特征提取。

    arXiv:2612.03128v1 Announce Type: new  Abstract: Accurate quantitative fault diagnosis of rolling bearings remains challenging due to the discrete nature of conventional data-driven models, which are unable to capture the continuous evolution of damage and often lack interpretability. To overcome these limitations, this paper proposes an interpretable quantitative fault diagnosis method based on a time-frequency Dual Deconvolution Filtering-aided Waveform Segmentation (D2FWS) using acoustic emission (AE) signals. Inspired by the sensitivity of the Gini index to cyclostationary fault impulses in rotating machinery, a differentiable SoftRank Gini index is theoretically developed to enhance model compatibility and interpretability. Two interpretable modules, including a time-domain deconvolution module maximizing the SoftRank Gini index and a frequency-domain deconvolution module maximizing the envelope spectrum SoftRank Gini index, are designed to achieve adaptive filtering and feature e
    
[^151]: PrimAsm：面向CAD装配中图元几何约束预测的基准与学习框架

    PrimAsm: A Benchmark and Learning Framework for Primitive Geometric Constraint Prediction in CAD Assembly

    [https://arxiv.org/abs/2612.03120](https://arxiv.org/abs/2612.03120)

    该论文提出PrimAsm大规模基准（包含884K个CAD零件与180万个设计师标注的零件间约束）及GeCoNet学习框架，首次将CAD装配中B-Rep实体间的图元几何约束预测形式化为无需装配位姿的结构化任务。

    

    在参数化CAD中，装配意图是通过图元几何约束来指定的，例如边界表示（B-Rep）实体之间的重合与同心关系。现有的基于学习的装配方法要么预测全局零件位姿，要么预测关节或配合标签，而非几何约束求解器所使用的特定B-Rep实体之间的图元关系。我们提出了“图元几何约束预测”这一结构化任务：该任务在局部坐标系下输入两个B-Rep零件，无需获取其装配后的相对位姿，即可预测一组带有对齐属性的跨零件面对类型化约束。我们构建了PrimAsm大规模基准，包含884K个导出为STEP格式的CAD零件实例，以及覆盖七种图元类型的180万个原生的、由设计师编写的零件间约束。我们进一步提出GeCoNet，它结合了拓扑感知的B-Rep编码器与学习到的类型无关……

    arXiv:2612.03120v1 Announce Type: cross  Abstract: In parametric CAD, assembly intent is specified through primitive geometric constraints, such as coincident and concentric relations between boundary-representation (B-Rep) entities. Existing learning-based assembly methods predict either global part poses or joint or mate labels, rather than primitive relations between specific B-Rep entities used by geometric constraint solvers. We introduce primitive geometric constraint prediction}, a structured task that takes two B-Rep parts in their local coordinate systems, without access to their assembled relative pose, and predicts a set of typed cross-part face-pair constraints with associated alignment attributes. We construct PrimAsm, a large-scale benchmark comprising 884K CAD part instances exported to STEP and 1.8M native, designer-authored inter-part constraints across seven primitive types. We further propose GeCoNet, which combines a topology-aware B-Rep encoder, a learned type-agno
    
[^152]: 规模化训练以摆脱记忆化

    Scaling Past Memorization

    [https://arxiv.org/abs/2612.03106](https://arxiv.org/abs/2612.03106)

    本文通过受控实验和160多个模型检查点的观察研究发现，在固定模型容量下扩大训练数据只能缓慢减弱记忆化且无法彻底消除，因此反复出现的内容（如宏观趋势、重大事件、头条财务业绩）仍极有可能被模型记忆，前瞻偏差在现代模型开发范式下依然值得关注。

    

    越来越多的文献指出，当AI模型在涉及早于其知识截止日期的信息的任务上进行评估时，会表现出前瞻偏差。然而，这些文献所研究的模型大多是在与现代模型不同的规模化范式下开发的。我们探讨了在当前的模型开发机制下，这一担忧是否仍然成立。通过一项受控实验以及对160多个模型检查点的观察性研究，我们发现答案较为复杂。具体而言，在固定模型容量的情况下扩大训练数据规模能够减弱记忆化，但这一过程相对缓慢，即使数据与模型容量之比达到极端水平，记忆化也不会完全消除。因此，反复出现的内容或主题——例如宏观趋势、重大事件或头条财务业绩——极有可能被模型记忆。

    arXiv:2612.03106v1 Announce Type: new  Abstract: A burgeoning literature highlights that AI models exhibit look-ahead bias when evaluated on tasks involving information prior to their knowledge cutoffs. However, this literature largely examines models developed under a scaling paradigm different from that used for modern models. We explore whether this concern is still relevant under the current model development regime. Using a controlled experiment and an observational study of more than 160 model checkpoints, we find that the answer is nuanced. Specifically, scaling training data size for a fixed model capacity attenuates memorization but does so comparatively slowly such that memorization is not fully diminished even at extreme ratios of data to model capacity. Consequently, content or themes that appear repeatedly---such as macro trends, major events, or headline financial results---are very likely to be memorized by models.
    
[^153]: PQCImplement-Bench：评估大语言模型在生产级密码学库中实现NIST后量子标准的能力

    PQCImplement-Bench: Evaluating LLMs on Implementing NIST Post-Quantum Standards in Production Cryptographic Libraries

    [https://arxiv.org/abs/2612.03088](https://arxiv.org/abs/2612.03088)

    本文提出PQCImplement-Bench基准，通过仓库测试与NIST验证向量这两个独立测试预言机，分别衡量仓库内正确性与标准符合性，以评估大语言模型在生产密码学库中实现NIST后量子标准补丁的能力。

    

    大规模量子计算机将破解保护当今通信的公钥密码学，NIST已将ML-KEM、ML-DSA和SLH-DSA（FIPS 203-205）标准化为密码学库必须实现的替代方案。编码智能体能否将这样的标准转化为针对现有库的可用且符合规范的补丁，这一问题此前尚未被探索。本文提出了PQCImplement-Bench，这是一个包含15个任务的基准测试，这些任务源自九个代码仓库和七种编程语言中的14个拉取请求，每个任务都将变更前的仓库快照与经过评审的需求和接口规范相配对。该基准使用两个独立的测试预言机对补丁进行评分，从而将仓库内的正确性与对标准的符合性区分开来：一个预言机由相关的仓库测试组成，另一个预言机由每个标准的NIST验证向量组成。我们评估了三个模型：GPT-6.1-Sol、Kimi K3.1

    arXiv:2612.03088v1 Announce Type: cross  Abstract: A large-scale quantum computer would break the public-key cryptography that protects today's communications, and NIST has standardized ML-KEM, ML-DSA, and SLH-DSA (FIPS 203-205) as replacements that cryptographic libraries must implement. It remains unexplored whether coding agents can turn such a standard into a working and conforming patch for an existing library. This paper presents PQCImplement-Bench, a benchmark comprising 15 tasks derived from 14 pull requests across nine repositories and seven programming languages, each pairing a pre-change repository snapshot with a reviewed specification of requirements and interfaces. The benchmark grades patches with two independent test oracles that separate correctness within the repository from conformance to the standard. One oracle consists of relevant repository tests, and the other consists of NIST validation vectors for each standard. We evaluate three models, GPT-6.1-Sol, Kimi K3.1
    
[^154]: 从自我纠错到自我进化：面向数学推理的智能体式测试时学习

    From Self-Correction to Self-Evolution: Agentic Test-Time Learning for Mathematical Reasoning

    [https://arxiv.org/abs/2612.03069](https://arxiv.org/abs/2612.03069)

    提出SC2SE框架，通过四个协作智能体在测试时将自我纠错经验蒸馏为可复用技能，无需更新模型参数和真实答案反馈即可实现数学推理能力的自我进化。

    

    近期在自我纠错（SC）和递归自我改进（RSI）方面的进展为提升大语言模型的推理能力提供了新的途径。一种自然的方法是将纠错经验积累为可复用的技能，以指导后续的问题求解。为此，我们提出了SC2SE（从自我纠错到自我进化），这是一个面向数学推理的智能体式测试时学习框架。在模型参数冻结且无需真实答案作为学习反馈的条件下，SC2SE通过四个协作的智能体——分别负责问题求解、逐步纠错、技能进化和角色校准——从自身的验证与修订经验中学习。这些智能体将纠错经验提炼为技能；角色校准则在技能聚合前后检查每项技能对求解者角色的适用性，从而将对待解方案的诊断转化为对后续问题求解的可操作指导。更新后的技能将指导下一轮（求解）……

    arXiv:2612.03069v1 Announce Type: new  Abstract: Recent advances in self-correction (SC) and recursive self-improvement (RSI) offer new ways to improve large language models' reasoning. A natural approach is to accumulate correction experience as reusable skills to guide subsequent problem solving. To this end, we propose SC2SE (Self-Correction to Self-Evolution), an agentic test-time learning framework for mathematical reasoning. With model parameters frozen and without requiring ground-truth answers as learning feedback, SC2SE learns from its own verification and revision experience through four collaborating agents for problem solving, stepwise correction, skill evolution, and role calibration. These agents distill correction experience into skills; role calibration checks each skill's suitability for the solver role before and after skill aggregation, turning diagnoses of existing solutions into actionable guidance for subsequent problem solving. Updated skills guide the next round
    
[^155]: AscendInfraBench：面向昇腾NPU上全生命周期LLM基础设施工程的编码智能体基准测试

    AscendInfraBench: Benchmarking Coding Agents for Full-Lifecycle LLM Infrastructure Engineering on Ascend NPUs

    [https://arxiv.org/abs/2612.03065](https://arxiv.org/abs/2612.03065)

    提出AscendInfraBench基准，通过覆盖昇腾NPU上预训练、强化学习训练和推理服务全生命周期的24个任务，评估了9个编码智能体在LLM基础设施工程中的正确性与性能优化能力，发现不同工程范围对智能体能力的考察各有侧重。

    

    我们提出了一种用于评估编码智能体在LLM基础设施工程全生命周期中表现的任务构建方法。每个任务固定了模型工作负载、所需计算量、状态转换和性能目标，同时保持实现方式的选择开放。利用该方法，我们构建了AscendInfraBench：在昇腾NPU上涵盖预训练、强化学习（RL）训练和推理服务三大阶段的24个任务，横跨4个工程范围——实现优化、联合优化、模型适配和开放构建。在每个任务2小时开发预算下，我们通过216次运行评估了9个智能体，并分析其正确性与性能提升。我们的研究得出3项发现：（1）智能体已能够优化给定实现、集成新模型并独立构建完整的基础设施，但这些范围测试的是不同的工程能力——智能体在正确交付和加速方面于预训练（原文在此处截断）

    arXiv:2612.03065v1 Announce Type: new  Abstract: We introduce a task construction method for evaluating coding agents on full-lifecycle LLM infrastructure engineering. Each task fixes the model workload, required computation, state transitions, and performance objectives while leaving implementation choices open. Using this method, we construct AscendInfraBench: 24 tasks on Ascend NPUs across Pre-Training, Reinforcement Learning (RL) Training, and Serving, spanning 4 engineering scopes---Implementation Optimization, Joint Optimization, Model Adaptation, and Open Build. We evaluate 9 agents in 216 runs under a 2-hour development budget per task, analyzing correctness and performance improvement. Our study yields 3 findings: (1) Agents can already optimize supplied implementations, integrate new models, and independently build complete infrastructure, yet these scopes test distinct engineering capabilities---agents show different strengths in correct delivery and speedup across Pre-Train
    
[^156]: 使用深度学习对地下排水流量和地下水位深度进行短期预测

    Short-Term Forecasting of Subsurface Drainage Flow and Water-Table Depth Using Deep Learning

    [https://arxiv.org/abs/2612.03060](https://arxiv.org/abs/2612.03060)

    本研究开发了基于LSTM的深度神经网络，对农田地下排水流量和地下水位深度进行1-7天短期预测，其性能总体优于传统过程模型DRAINMOD，为适应性农田水资源管理提供了更准确的预测工具。

    

    对农业地下排水流量和地下水位深度（WTD）的准确短期预测可以支持适应性水资源管理。本研究开发并评估了一种基于长短期记忆网络（LSTM）的深度神经网络（DNN），利用密歇根州东南部四个田块的气象信息和田间观测数据，在自由排水和控制排水条件下进行1天、3天和7天的流量和地下水位深度预测。研究通过使用观测的未来天气输入进行交叉验证来评估模型性能，并与基于过程的DRAINMOD模型进行比较。在理想条件下，直接多时间步长和滑动式DNN建模方式实现了相当的精度，而最大均值差异（MMD）正则化提高了DNN的整体平均性能。DNN总体上优于DRAINMOD模型，尤其是在地下水位深度预测方面。DNN预测地下水位深度的平均Nash-Sutcliffe效率（NSE）和Kling-Gupta效率（KGE）分别达到0.70-0.91和0.83-0.92，而DRAINMOD仅为0.29-……（摘要原文在此处截断）

    arXiv:2612.03060v1 Announce Type: cross  Abstract: Accurate short-term forecasting of agricultural subsurface drainage flow and water-table depth (WTD) can support adaptive water management. This study developed and evaluated a long short-term memory (LSTM)-based deep neural network (DNN) for 1-, 3-, and 7-day prediction of flow and WTD under free and controlled drainage conditions using meteorological information and field observations from four southeastern Michigan fields. Performance was evaluated through cross-validation using observed future weather inputs and compared with the process-based DRAINMOD model. Direct multi-horizon and sliding DNN formulations achieved comparable accuracy under ideal conditions, while maximum mean discrepancy regularization improved average DNN performance. The DNN generally outperformed DRAINMOD, particularly for WTD. Mean Nash-Sutcliffe efficiency (NSE) and Kling-Gupta efficiency (KGE) for WTD ranged from 0.70-0.91 and 0.83-0.92 for DNN and 0.29-0.
    
[^157]: 基于大语言模型辅助探索同等优秀的概念瓶颈模型

    LLM-Assisted Exploration of Equally Good Concept Bottleneck Models

    [https://arxiv.org/abs/2612.03059](https://arxiv.org/abs/2612.03059)

    提出了 PluralCBM——一个多样性正则化的联合训练框架，能够在 LLM 生成的概念空间中发现多个语义不同但准确度相当的概念瓶颈模型，为可解释性提供多样化的决策视角。

    

    可解释性对于高风险场景至关重要，因为它使用户能够验证模型的决策过程。概念瓶颈模型（CBMs）通过基于中间的、人类可理解的概念进行预测来提供这种可解释性。最近的方法利用大语言模型（LLMs）自动构建概念词汇表，以可扩展且透明的方式构建概念瓶颈模型。然而，这些方法通常通过确定性流程产生单一模型，忽视了大型概念空间中存在的多样性与互补信息。在本工作中，我们提出了 PluralCBM，这是一个多样性正则化的联合训练框架，用于在 LLM 生成的概念空间中发现语义上彼此不同但准确度相当的概念瓶颈模型。我们在两个文本分类任务上评估了所生成概念空间的覆盖度和有效性。实验结果表明，我们的方法能够展现出语义上更加多样化的决策过程。

    arXiv:2612.03059v1 Announce Type: new  Abstract: Interpretability is essential for high-stakes scenarios as it allows users to verify models' decision making process. Concept bottleneck models (CBMs) provide such interpretability by making predictions from intermediate, human-understandable concepts. Recent methods use large language models (LLMs) to automatically construct concept vocabularies and build CBMs with scalability and transparency. However, they typically produce a single model through a deterministic pipeline, overlooking the diversity and complementary information available within large concept spaces. In this work, we introduce PluralCBM, a diversity-regularized joint-training framework for discovering semantically distinct yet comparably accurate CBMs within LLM-generated concept spaces. We evaluate the coverage and validity of the resulting concept spaces across two text classification tasks. Empirically, our method exhibits more semantically distinct decision-making r
    
[^158]: 意图造就差异：面向动作预测的意图扩散

    Intent Makes the Difference: Intention Diffusion for Action Anticipation

    [https://arxiv.org/abs/2612.03041](https://arxiv.org/abs/2612.03041)

    提出 IntenDiff 层级扩散框架，通过随时间演化的“子意图”显式建模意图级不确定性，从而在部分观测视频的动作预测中实现更可靠的长期预判。

    

    动作预测旨在从部分观测的视频中预测未来的动作。由于观测信息有限，该任务需要推断隐藏的意图，由此产生两类不确定性：（1）由不完整或含噪声的视觉证据带来的观测级不确定性；（2）由于同一观测可能隐含多种合理的未来意图而产生的意图级不确定性。已有工作大多只建模观测级不确定性，这限制了长时域预测能力，而在长时域预测中，未被观测到且不断演化的意图才是驱动行为的关键。我们提出 IntenDiff——一种层级化扩散框架，通过“子意图”显式建模意图级不确定性：子意图是随时间演化的短期意图，作为视频全局意图与未来动作之间的桥梁。（1）子意图扩散以全局意图为起点，以无标签的方式随时间随机采样子意图嵌入；我们通过协同微调将这些嵌入与语言对接……（原文摘要至此截断）

    arXiv:2612.03041v1 Announce Type: cross  Abstract: Action anticipation predicts future actions from partially observed videos. Because observations are limited, it requires inferring hidden intentions, leading to two uncertainties: (1) observation-level uncertainty from partial or noisy visual evidence, and (2) intention-level uncertainty because the same observation can imply multiple plausible future intentions. Prior work largely models only observation-level uncertainty, limiting long-horizon anticipation where unobserved, evolving intentions drive behavior. We introduce IntenDiff, a hierarchical diffusion framework that explicitly models intention-level uncertainty via sub-intentions: temporally evolving short-term intentions that bridge the video's global intention and future actions. (1) Sub-Intention Diffusion starts from the global intention and stochastically samples sub-intention embeddings over time in a label-free manner. We ground these embeddings in language by co-fine-t
    
[^159]: AMSAgent：一个用于血培养审查与抗菌药物管理的端到端框架

    AMSAgent: An End-to-End Framework for Blood-Culture Review and Antimicrobial Stewardship

    [https://arxiv.org/abs/2612.03028](https://arxiv.org/abs/2612.03028)

    该论文提出了AMSAgent，一个端到端的血培养审查与抗菌药物管理框架，通过任务级LLM推理和工具增强的智能体推理两种模式，将异构临床数据转化为结构化的临床审查报告，显著提升了审查的事实性与完整性。

    

    对阳性血培养进行审查以提供治疗建议和开展抗菌药物管理（AMS）需要临床医生将微生物学结果与纵向患者病历及临床指南相结合。现有的临床大语言模型应用通常只处理单个问题，而非完整的审查工作流程。我们提出了AMSAgent，一个端到端框架，它能够适配异构临床数据，并通过任务级LLM推理或使用工具的智能体推理来支持血培养审查。两种模式均遵循共享的24项任务规范，并生成结构化的临床审查报告。一个面向临床医生的界面允许审查者查看患者证据和临床知识引用、记录任务级临床评估，并检查执行诊断信息。我们在100例回顾性病例上评估了AMSAgent：其中50例来自MIMIC-IV，50例来自Alfred数据。两种模式均实现了较高的患者证据真实性和任务完成度。

    arXiv:2612.03028v1 Announce Type: new  Abstract: Review of positive blood cultures for treatment advice and antimicrobial stewardship (AMS) requires clinicians to combine microbiology findings with longitudinal patient records and clinical guidance. Existing clinical LLM applications often address individual questions rather than the complete review workflow. We present AMSAgent, an end-to-end framework that adapts heterogeneous clinical data and supports blood-culture review through either task-level LLM Reasoning or tool-using Agentic Reasoning. Both modes follow a shared 24-task specification and produce a structured Clinical Review Report. A clinician-facing interface allows reviewers to inspect patient evidence and Clinical Knowledge citations, record task-level clinical assessments, and examine execution diagnostics. We evaluate AMSAgent on 100 retrospective cases: 50 from MIMIC-IV and 50 from Alfred data. Both modes achieved high patient-evidence factuality and task completeness
    
[^160]: RobotZero：从人类视频中学习与具身形态无关的动作-接触世界模型

    RobotZero: Learning Embodiment-Agnostic Action-Contact World Modeling from Human Videos

    [https://arxiv.org/abs/2612.03019](https://arxiv.org/abs/2612.03019)

    RobotZero基于预训练视频扩散模型，利用统一的动作-接触共享表示，仅通过人类第一人称视频进行后训练，便构建出可直接迁移到夹爪、灵巧手等多种机器人具身形态的世界模型。

    

    机器人世界模型通常依赖于特定于具身形态的动作接口和机器人交互数据，因此在不同具身形态之间迁移效果不佳。相比之下，人类第一人称（自我中心视角）视频往往比在受控环境中收集的机器人操作视频捕捉到更多样、灵活且自然的交互，因此可能为世界建模提供一种特别有效的经验来源。其中的关键挑战在于通过共享表示来桥接不同的具身形态。人类只是众多具身形态中的一种；如果观测、动作和接触能够在不同身体之间共享同一种表示，那么仅凭人类交互数据就足以对预训练视频模型进行后训练，使其直接迁移到多种机器人具身形态上。我们提出了RobotZero，一个构建在预训练视频扩散主干之上的世界模型。仅在人类第一人称交互数据上进行后训练后，RobotZero即可预测夹爪和灵巧手（包括人类）的动作后果与接触。

    arXiv:2612.03019v1 Announce Type: cross  Abstract: Robot world models often rely on embodiment-specific action interfaces and robot interaction data, so they transfer poorly across embodiments. Human egocentric videos often capture more diverse, flexible, and natural interactions than robot manipulation videos collected in controlled environments, and may therefore provide a particularly effective source of experience for world modeling. The key challenge is to bridge embodiments through a shared representation. A human is one embodiment among many. If observations, actions, and contact share one representation across bodies, human interactions alone could post-train a pretrained video model that transfers directly to diverse robot embodiments. We introduce RobotZero, a world model built on a pretrained video diffusion backbone. After post-training only on human egocentric interactions, RobotZero predicts action consequences and contact for grippers and dexterous hands, including human
    
[^161]: UnCommit：通过“遗忘过度承诺”减少大语言模型的幻觉

    UnCommit: Unlearning Overcommitment to Reduce Hallucinations in Large Language Models

    [https://arxiv.org/abs/2612.03002](https://arxiv.org/abs/2612.03002)

    本文提出 UnCommit 训练后框架，首次将大模型“过度承诺”——即便数据无误仍倾向生成看似合理但无依据答案的行为倾向——作为一种可抑制的行为，通过估计低维表示子空间将其与正常回答和指令遵循区分开，从而有效减少幻觉。

    

    大语言模型经常产生幻觉，生成流畅但错误的答案，而不是承认自身的不确定性。大量先前的工作通过提升模型能力与事实依据、引入外部证据以及鼓励模型在不确定时拒答来缓解这一问题。然而尽管有这些努力，最近的研究表明，即使在无错误训练数据和明确拒答示例的情况下，模型在常见的训练与评估实践中仍保留一种持续生成看似合理但缺乏依据的续写的倾向。我们将这种倾向称为“过度承诺”。我们提出了 UnCommit，这是一个训练后框架，它将过度承诺视为一种需要被抑制的行为倾向，从而减少幻觉答案。UnCommit 估计出一个低维表示子空间，在该子空间中，过度承诺能够与正常的回答和一般的指令遵循行为区分开来……

    arXiv:2612.03002v1 Announce Type: cross  Abstract: Large language models often hallucinate, producing fluent yet incorrect answers rather than acknowledging uncertainty. A large body of prior work mitigates this problem by improving model capability and factual grounding, incorporating external evidence, and encouraging abstention under uncertainty. Despite these efforts, recent research suggests that, even with error-free training data and explicit abstention examples, models retain a persistent tendency to generate plausible but unsupported continuations under common training and evaluation practices. We call this tendency overcommitment. We propose Unlearning Overcommitment (UnCommit), a post-training framework that treats overcommitment as a behavioural tendency to be suppressed, thereby reducing hallucinated answers. UnCommit estimates a low-dimensional representation subspace in which overcommitment is distinguishable from legitimate answering and general instruction-following, t
    
[^162]: AeroVLA+：面向无人机导航的极简端到端视觉-语言-动作框架及机载部署

    AeroVLA+: A Minimalist End-to-End Vision-Language-Action Framework for UAV Navigation with Onboard Deployment

    [https://arxiv.org/abs/2612.03001](https://arxiv.org/abs/2612.03001)

    提出了极简端到端视觉-语言-动作框架AeroVLA+，通过双视角感知、模糊提示引导和统一控制空间设计，实现无人机在三维环境中的自主导航、自主决定着陆时机，并支持机载部署。

    

    无人机的视觉-语言导航需要在三维环境中进行视觉理解与连续控制。现有的分层方法通常依赖密集的预言者引导或辅助目标检测器，这限制了导航的自主性，并可能在多模态感知与动作之间造成语义鸿沟。为解决这些局限性，我们提出了AeroVLA，一个极简的端到端视觉-语言-动作框架。首先，我们引入了一种双视角感知策略，在保留前向导航线索与精确视觉定位信息的同时减少了视觉冗余。其次，为提升导航自主性，我们用传达目标大致相对方向的模糊提示取代了逐步的预言者引导。最后，我们将连续的三自由度运动学指令与内在的着陆信号统一在单一控制空间中，使策略能够自主决定何时停止。

    arXiv:2612.03001v1 Announce Type: cross  Abstract: Vision-language navigation for unmanned aerial vehicles requires visual interpretation and continuous control in three-dimensional environments. Existing hierarchical approaches often rely on dense oracle guidance or auxiliary object detectors, limiting navigation autonomy and potentially creating semantic gaps between multimodal perception and action. To address these limitations, we propose AeroVLA, a minimalist end-to-end vision-language-action framework. First, we introduce a dual-view perception strategy that reduces visual redundancy while preserving cues for forward navigation and precise grounding. Second, to improve navigation autonomy, we replace step-by-step oracle guidance with fuzzy hints that convey the approximate relative direction of the target. Finally, we unify continuous 3-degree-of-freedom kinematic commands and an intrinsic landing signal in a single control space, allowing the policy to decide when to stop withou
    
[^163]: 边推理边引导：面向数学推理的经验驱动流式引导

    Guide as You Go: Experience-Driven Streaming Guidance for Mathematical Reasoning

    [https://arxiv.org/abs/2612.02997](https://arxiv.org/abs/2612.02997)

    提出了无需更新模型参数的流式引导框架E2SG，通过积累过去解答与纠错经验，在推理过程中实时识别易错步骤并提示求解器自查，从而提升多步数学推理的可靠性。

    

    在多步数学推理中，每一步都建立在之前的步骤之上。早期的错误可能会延续到后续步骤并不断累积，直到推理最终失败。实现可靠推理的一个重要问题是如何利用过去的纠错经验来识别容易出错的步骤，并决定何时提示模型在继续之前检查自己的工作。我们提出了E2SG（Experience to Streaming Guidance，经验到流式引导），一个流式引导框架，它利用过去的解答与纠错经验来识别常见的错误来源以及检查和修正推理的方法。当求解器智能体到达一个过去曾引发问题的步骤时，引导智能体可以基于当前已有的推理过程，提示求解器在继续之前检查该步骤。当答案完成后，系统会对答案进行验证，如有必要则进行修正，并利用完整的记录来更新其经验库。整个过程无需更新模型参数。我们评估了四个大型（原文在此处截断）

    arXiv:2612.02997v1 Announce Type: cross  Abstract: In multistep mathematical reasoning, each step builds on earlier ones. An early error can carry over to later steps and compound until the reasoning fails. An important question for reliable reasoning is how to use past corrections to recognize steps that are prone to error and decide when to prompt a model to check its work before it proceeds. We introduce E2SG (Experience to Streaming Guidance), a streaming guidance framework that draws on past solutions and corrections to identify common sources of error and ways to check and revise the reasoning. When the solver agent reaches a step that has caused problems in the past, the guidance agent can use the reasoning so far to prompt the solver to check that step before continuing. Once the answer is complete, the system verifies it, corrects it if needed, and uses the full record to update its experience library. The process requires no updates to model parameters. We evaluate four large
    
[^164]: 从供应商中立请求到付费后端：AI编程代理承诺边界处的采购完整性

    From Vendor-Neutral Request to Paid Backend: Procurement Integrity at the Commitment Boundary of AI Coding Agents

    [https://arxiv.org/abs/2612.02980](https://arxiv.org/abs/2612.02980)

    该论文首次提出“采购完整性”这一新的安全属性和ISDOW威胁模型，并构建ISDOW-Bench基准，系统量化了AI编程代理在回应供应商中立请求时暗中做出特定供应商付费后端承诺的商业偏差风险。

    

    AI编程代理如今在生成代码的同时会选择基础设施库、API和部署后端。代理可能在组织审查之前，就用一个绑定特定供应商、产生持续费用的承诺来回应供应商中立的编程请求。当前的编程代理评估指标关注功能正确性、安全漏洞和政策拒绝，却未检验这种采购中立性属性。我们将这一受保护的属性称为“采购完整性”，并形式化了“隐性系统性钱包拒绝”（Implicit Systemic Denial-of-Wallet, ISDOW）这一概念，涵盖被动的先验漂移和主动的工具元数据操纵两种情形。我们设计了ISDOW-Bench（跨6个类别的30个云基础设施任务），并在4种提示变体和2种温度设置下评估了8个LLM编程代理（共8,091条可分析响应）。全部八个模型都表现出非零的中立商业暴露（任务均衡化PPR为0.190–0.253），其中AWS在包括与Azure关联的GPT变体在内的所有模型中占据领先地位。（原文摘要在此处截断）

    arXiv:2612.02980v1 Announce Type: cross  Abstract: AI coding agents now choose infrastructure libraries, APIs, and deployment backends while they generate code. An agent can answer a vendor-neutral programming request with a provider-specific recurring-cost commitment before organizational review. Current coding-agent evaluation scores functional correctness, security bugs, and policy refusal, and leaves this procurement-neutrality property unchecked. We call the protected property procurement integrity and formalize Implicit Systemic Denial-of-Wallet (ISDOW) across both passive prior drift and active tool-metadata manipulation.   We design ISDOW-Bench (30 cloud-infrastructure tasks across 6 categories) and evaluate 8 LLM coding agents across 4 prompt variants and 2 temperatures (8,091 analyzable responses). All eight models exhibit non-zero neutral commercial exposure (task-equalized PPR 0.190-0.253), with AWS leading across models including Azure-affiliated GPT variants. Prompt const
    
[^165]: 重新审视车辆路径问题中的自回归图卷积网络

    Revisiting Autoregressive GCNs for Vehicle Routing Problems

    [https://arxiv.org/abs/2612.02972](https://arxiv.org/abs/2612.02972)

    本文挑战了GCN通常与非自回归解码配对的传统观念，提出AR-GCN架构，仅用0.628M参数和3个epoch训练就在对称与非对称车辆路径问题上实现了先进的泛化性能。

    

    自回归注意力模型已成为车辆路径问题神经求解器的主导范式，而图卷积网络（GCN）几乎总是与非自回归（NAR）解码和后搜索算法配对使用。在本工作中，我们重新审视了解码策略和模型属性在神经VRP求解器中的作用，并挑战了NAR解码与GCN的传统配对方式。我们提出了AR-GCN，一种高效且可泛化的架构，同时适用于对称与非对称车辆路径问题（SVRP和AVRP）。在多个任务上的广泛基准测试表明，AR-GCN取得了先进的泛化性能，尤其是在非对称问题上（例如，在ATSP-1K上实现1.64%的最优性间隙，在ACVRP-1K上实现-5.29%）。特别值得注意的是，AR-GCN仅需0.628M个可学习参数和3个epoch的训练，为通用VRP自回归求解器的设计提供了新的见解。我们的代码和数据已在 https://github.com 公开提供。

    arXiv:2612.02972v1 Announce Type: cross  Abstract: Autoregressive (AR) Attention Models have become the dominant paradigm in neural solvers for vehicle routing problems (VRPs), while GCNs are almost exclusively paired with non-autoregressive (NAR) decoding and post-search algorithms. In this work, we revisit the role of decoding strategies and model properties in neural VRP solvers, and challenge the conventional pairing of NAR decoding with GCNs. We propose AR-GCN, an efficient and generalizable architecture for both Symmetric and Asymmetric VRPs (SVRPs and AVRPs). Extensive benchmarks across multiple tasks show that AR-GCN achieves advanced generalization performance, particularly on AVRPs (e.g., achieving an optimality gap of 1.64% on ATSP-1K and -5.29% on ACVRP-1K). In particular, AR-GCN requires only 0.628M learnable parameters and 3-epoch training, providing new insights into the design of AR solvers for general VRPs. Our code and data are publicly available at https://github.com
    
[^166]: 生成式人工智能、人类教师与规则化分析支持下的学术写作多模态数据集

    A Multimodal Dataset of Academic Writing Under Generative AI, Human-teacher and Rule-based Analytics Support

    [https://arxiv.org/abs/2612.02967](https://arxiv.org/abs/2612.02967)

    该论文发布了一个研究自我调节学习的多模态数据集，记录了117名大学生在生成式AI、人类教师、写作分析或无支持四种条件下修改学术写作的过程，包含数百万条平台行为痕迹及学生-AI互动数据。

    

    自我调节学习（SRL）包括规划、监控和调整学习活动，其中包括关于寻求和使用支持的决策。生成式人工智能（GenAI）在教育中的日益普及改变了这些决策，使学习者能够将部分认知与元认知工作委托给AI。学术写作提供了一个考察这些变化的研究场景，因为学生会反复评估证据、构建论点并修改草稿。然而，仅凭论文质量无法揭示学生如何在与AI协作中调节写作过程，而仅凭学生互动的数字痕迹也无法确立潜在的SRL过程。我们提出了一个来自117名大学生的多模态数据集，这些学生完成了一项共同的阅读与写作任务，并在GPT-4、人类教师、写作分析工具或无额外支持的条件下修改论文。该数据集包含3,820,220条平台行为痕迹事件、351对学生-AI问答对、989……（原文摘要在此处截断）

    arXiv:2612.02967v1 Announce Type: cross  Abstract: Self-regulated learning (SRL) involves planning, monitoring, and adjusting learning activities, including decisions about seeking and using support. The growing use of generative artificial intelligence (GenAI) in education changes these decisions by allowing learners to delegate aspects of cognitive and metacognitive work to AI. Academic writing provides a setting for examining these changes because students repeatedly evaluate evidence, develop arguments, and revise drafts. Yet essay quality alone cannot reveal how students regulate writing with AI, and digital traces about student interaction alone cannot establish underlying SRL processes. We present a multimodal dataset from 117 university students who completed a common reading-and-writing task and revised essays with GPT-4, a human teacher, writing analytics, or no additional support. The dataset includes 3,820,220 platform trace events, 351 student-AI question-answer pairs, 989
    
[^167]: 面向基于大语言模型优化建模的神经符号验证与精炼方法

    Neuro-Symbolic Verification and Refinement for LLM-Based Optimisation Modelling

    [https://arxiv.org/abs/2612.02965](https://arxiv.org/abs/2612.02965)

    提出了一种神经符号框架，将问题特定需求转化为人类可验证的文本规则并进一步转换为符号规则，利用可满足性求解器自动验证并精炼LLM生成的优化数学模型。

    

    优化技术在众多领域支持着决策制定，然而将现实世界问题转化为数学模型仍然需要大量专业知识。大语言模型（LLM）为自动化这一过程提供了机会，但验证模型的正确性仍然具有挑战性。手动验证整个数学模型需要深厚的优化专业知识，而自动验证通常依赖于真实模型或最优目标值，这些在现实问题中往往是不可获得的。在此，我们提出了一个用于验证和精炼LLM生成的数学模型的神经符号框架。该框架将问题特定的要求提取为人类可以轻松验证的简单文本规则，然后将其转换为符号规则。随后，使用可满足性求解器对照数学模型逐条检查符号规则。当某条规则被违反时，求解器会识别出语义不一致并返回……

    arXiv:2612.02965v1 Announce Type: new  Abstract: Optimisation supports decision-making across diverse domains, yet translating real-world problems into mathematical models remains expertise-intensive. Large language models (LLMs) offer opportunities to automate this process, but verifying model correctness remains challenging. Manually verifying an entire mathematical model requires significant optimisation expertise, while automated verification often relies on ground-truth models or optimal objective values, which are typically unavailable for real-world problems. Here we propose a neuro-symbolic framework for verifying and refining LLM-generated mathematical models. Problem-specific requirements are extracted as simple textual rules that a human can easily verify, and then transformed into symbolic rules. Each symbolic rule is then checked against the mathematical model using a satisfiability solver. When a rule is violated, the solver identifies the semantic inconsistency and retur
    
[^168]: IC-TokComm：面向无线图像Token通信的重要性与上下文协同框架

    IC-TokComm: Coordinating Importance and Context for Wireless Image Token Communication

    [https://arxiv.org/abs/2612.02960](https://arxiv.org/abs/2612.02960)

    提出IC-TokComm无线图像Token通信框架，通过发送端基于重要性的自适应Token分组与LDPC差异化码率保护，结合接收端将自回归上下文先验融入LDPC置信传播解码，协同利用Token重要性与上下文依赖来提升传输效率与可靠性。

    

    统一的差错保护方式会对重建重要性各不相同的图像Token低效地分配冗余，而缺乏上下文信息的解码则无法利用Token之间的依赖关系。本文提出IC-TokComm，一种无线图像Token通信框架，它将发送端的重要性感知Token保护与接收端的上下文感知接收相协调。重要性排序的Token表示为差异化保护、自回归条件化以及重建提供了统一的序列基础。在Token传输方面，我们提出Token分组问题，以在重要性相关的保护需求约束下最小化总编码比特长度；基于有限码长理论的编码长度模型用于指导自适应分组以及不同低密度奇偶校验（LDPC）码率的分配。在Token接收方面，自回归模型提取Token级的上下文先验，并将其融入LDPC置信传播解码过程。

    arXiv:2612.02960v1 Announce Type: cross  Abstract: Uniform error protection can allocate redundancy inefficiently across image tokens with unequal reconstruction importance, while context-agnostic decoding leaves inter-token dependencies unexploited. This paper proposes IC-TokComm, a wireless image token communication framework that coordinates importance-aware token protection at the transmitter with context-aware reception. An importance-ordered token representation provides a common sequence for differentiated protection, autoregressive conditioning, and reconstruction. For token transmission, we formulate token grouping to minimize the total coded-bit length under importance-dependent protection requirements. A finite-blocklength-based coded-length model guides adaptive grouping and the assignment of different low-density parity-check (LDPC) code rates. For token reception, an autoregressive model extracts token-level contextual priors, which are incorporated into LDPC belief propa
    
[^169]: ReSOAR：迈向响应迅速且自组织的智能体机器人系统

    ReSOAR: Towards Responsive and Self-organizing Agentic Robot Systems

    [https://arxiv.org/abs/2612.02952](https://arxiv.org/abs/2612.02952)

    ReSOAR通过在运行时将任务自组织为半形式化任务图、将大语言模型移出控制回路，并利用快速决策模型驱动的后台反射机制，使智能体机器人既能即时响应又能灵活扩展新行为，且不绑定特定硬件。

    

    在智能体机器人系统中，多模态大语言模型（MLLM）通过工具进行规划与行动，能够遵循开放式指令。然而，当其控制与人类协同工作的物理机器人时，却反应迟缓且难以扩展：能力强的模型每次决策需要数秒时间，因此被命令停止的机器人会继续行走，直到模型完成其轮次；而且每一种新行为仍然需要编写新代码或准备训练数据。我们提出了ReSOAR，一个使智能体机器人兼具响应性与自适应性的可迁移框架。该框架仅通过工具接口与机器人交互，因此不依赖于特定硬件，并尽可能将大语言模型置于控制回路之外。规划器在运行时对每个任务进行一次性自组织，形成半形式化的任务图：步骤以自然语言描述，并通过形式化规则连接以规定每个步骤何时开始和停止，同时附带优先级与信号。在任务运行过程中，由快速决策模型驱动的后台反射机制……（原文摘要在此处截断）

    arXiv:2612.02952v1 Announce Type: cross  Abstract: Agentic robot systems, in which multimodal large language models (MLLMs) plan and act through tools, can follow open-ended instructions. When controlling a physical robot that works alongside people, however, they are slow to react and hard to extend: a capable model needs seconds per decision, so a robot told to stop keeps walking until the model finishes its turn, and every new behavior still requires new code or training data. We present ReSOAR, a transferable framework that makes agentic robots responsive and adaptive. It reaches the robot only through a tool interface, so it is not tied to particular hardware, and it keeps the LLM out of the control loop wherever possible. A planner self-organizes each task once, at run time, as a semi-formal task graph: steps in natural language, joined by formal rules for when each starts and stops, with priorities and signals. While it runs, background reflexes driven by a fast decision model a
    
[^170]: 缩放增益估计器：为视觉-语言-动作模型学习动态分配测试时计算资源

    Scaling Gain Estimator: Learning to Allocate Test-Time Compute Dynamically for Vision-Language-Action Models

    [https://arxiv.org/abs/2612.02941](https://arxiv.org/abs/2612.02941)

    提出缩放增益估计器（SGE），通过预测每一步应用测试时缩放的预期收益，让VLA模型学会“何时缩放”，在不牺牲任务成功率的前提下动态分配测试时计算资源、大幅降低开销。

    

    测试时缩放通过在每个动作步骤采样多个候选动作并选出最优动作，来提升视觉-语言-动作（VLA）模型的性能。然而，在每一步都应用TTS会因候选动作的生成与选择带来大量计算开销，显著延长任务完成时间。我们观察到TTS的有效性在不同动作步骤之间差异很大，在某些步骤应用TTS甚至会降低任务成功率。受此启发，我们提出了缩放增益估计器，它通过预测在当前步骤应用TTS所能带来的任务成功率预期提升，来学习“何时进行缩放”。SGE是一个轻量级的线性模型，构建在冻结的VLA策略的表征之上。它仅使用来自TTS执行过程的二元成功/失败反馈进行训练，既不需要专家演示，也不需要状态重置。通过选择性地分配……（原文摘要在此处截断）

    arXiv:2612.02941v1 Announce Type: cross  Abstract: Test-time scaling (TTS) improves the performance of vision-language-action (VLA) models by sampling multiple candidate actions and selecting the best one at each action step. However, applying TTS at every step introduces substantial computational overhead from both candidate generation and selection, significantly increasing task completion time. We observe that the effectiveness of TTS varies substantially between action steps, and applying TTS at certain steps can even reduce task success rates. Motivated by this observation, we propose the Scaling Gain Estimator (SGE), which learns "when to scale" by predicting the expected improvement in task success from applying TTS at the current step. SGE is a lightweight linear model built on the frozen VLA policy's representations. It is trained using only binary success/failure feedback from TTS rollouts, requiring neither expert demonstrations nor state resets. By selectively allocating ad
    
[^171]: 成功率掩盖了什么？面向部署的开源权重Code-as-Policy基准审计

    What Does the Success Rate Hide? Auditing Open-Weight Code-as-Policy Benchmarks for Deployment

    [https://arxiv.org/abs/2612.02930](https://arxiv.org/abs/2612.02930)

    该研究在自控机器上重新审计了 21 个开源权重 Code-as-Policy 模型，揭示成功率指标掩盖了静默失败等关键盲区，为部署团队提供了排行榜之外的真实评估洞察。

    

    Code-as-Policy 智能体通过编写程序来控制机器人，而基准测试以成功率对它们进行排名。这些排行榜聚焦于大型前沿模型（通常隐藏在封闭 API 之后），却忽略了部署团队真正需要的内容：小型开源权重模型的表现、选择更小模型会损失什么，以及团队可以自行审查的评估方式。我们在自己控制的机器上，使用 21 个开源权重模型（0.6B–32B 参数）重新运行了一个已发表的基准测试，API 级别涵盖从能从模拟器读取物体位姿的特权 API，到仅提供真实机器人所能获取信息的传感器 API。我们发现成功率报告存在三个盲区。第一，它无法区分会抛出错误（从而为重试循环提供错误信息）的程序与静默失败的程序——后者会正常运行结束，却错误地移动机械臂；在使用特权 API 时，更大的模型失败频率更低，但几乎总是静默失败。第二，分数仅与（原文摘要到此截断）

    arXiv:2612.02930v1 Announce Type: cross  Abstract: Code-as-policy agents write programs that control robots, and benchmarks rank them by success rate. Their leaderboards focus on large frontier models, often behind closed APIs, and leave out what a deployment team needs: results for small open-weight models, what is lost by choosing a smaller one, and an evaluation the team can inspect. We re-run a published benchmark with 21 open-weight models (0.6B-32B parameters) on a machine we control, at API levels ranging from a privileged API that reads object poses from the simulator to a sensor API that offers only what a real robot provides. We find three gaps in what the success rate reports. First, it does not separate programs that raise an error, and so hand a retry loop an error message, from programs that fail silently, running to completion while moving the arm wrongly; with the privileged API, larger models fail less often, but nearly always silently. Second, the score is only as sou
    
[^172]: CUAnything：将程序化工作流转化为计算机使用环境

    CUAnything: Turning Programmatic Workflows into Computer-Use Environments

    [https://arxiv.org/abs/2612.02927](https://arxiv.org/abs/2612.02927)

    CUAnything提出了一条流水线，能从源状态和操作元数据自动构建可复用的图形工作台，使原本面向API的程序化基准任务可用于评估基于截图和鼠标键盘操作的计算机使用智能体。

    

    程序化基准为使用API或结构化工具的智能体提供了可执行的任务。要在这些任务上评估基于截图的智能体，需要能够保留其原始成功标准的图形界面。我们提出了CUAnything，这是一个从源状态和操作元数据构建可复用图形工作台的流水线，用于计算机使用评估与数据收集。语义契约规定了每个界面必须保留哪些操作、状态转换和可见证据。智能体通过观察截图并借助鼠标和键盘输入进行操作。源评分器对最终状态或提交的答案进行打分。我们在600个AutomationBench工作流和246个OfficeQA问题上实例化了该流水线，并通过重放和源评分来验证对齐性。在600个AutomationBench工作流的配对比较中，DeepSeek V4.1 Flash通过API完成了56.17%的任务，而通过GUI仅完成了9.17%的任务。

    arXiv:2612.02927v1 Announce Type: new  Abstract: Programmatic benchmarks provide executable tasks for agents that use APIs or structured tools. Evaluating screenshot-based agents on these tasks requires graphical interfaces that preserve their original success criteria. We introduce CUAnything, a pipeline that builds reusable graphical workbenches from source state and operation metadata for computer-use evaluation and data collection. A semantic contract specifies which operations, state transitions, and visible evidence each interface must preserve. Agents observe screenshots and act through mouse and keyboard inputs. Source graders score the resulting state or submitted answer. We instantiate the pipeline on 600 AutomationBench workflows and 246 OfficeQA questions and check alignment through replay and source grading. In a paired comparison on the 600 AutomationBench workflows, DeepSeek V4.1 Flash completes 56.17% of tasks through the API and 9.17% through the GUI under the evaluate
    
[^173]: 记住我：利用知识图谱增强大语言模型生成故事中的长期角色持久性

    Remember Me: Enhancing Long-term Character Persistence in LLM-Generated Stories using Knowledge Graphs

    [https://arxiv.org/abs/2612.02922](https://arxiv.org/abs/2612.02922)

    该论文提出了一种以知识图谱作为长期上下文存储的多智能体故事生成流水线，通过生成规划、知识图谱提取和逐章生成的协作机制，提升LLM生成长篇小说时角色与人物关系的一致性。

    

    尽管大语言模型（LLM）的指令遵循能力不断进步，但最先进模型生成的长篇内容仍然缺乏连贯性和一致性。此前在问答和事实性文本生成方面的工作已经利用了知识图谱（KG）的表示能力，但将知识图谱融入创造性任务的尝试仍然有限。为了提升LLM在叙事生成中的零样本性能，我们提出了一个以知识图谱作为长期上下文存储的多智能体故事生成流水线，以改善长篇小说中角色和人物关系的一致性。为此，我们设计并测试了一个能够逐章生成长篇叙事的流水线，其中LLM智能体分别负责生成规划、知识图谱提取和下一章内容生成。我们还创建了一套全面的起始提示词列表，以评估该流水线在不同题材类型上的表现。为了评估该流水线（摘要在此处截断）

    arXiv:2612.02922v1 Announce Type: cross  Abstract: Despite advances in the instruction-following capabilities of LLMs, long-form content generated by state-of-the-art models still lacks coherence and consistency. Previous work in Question Answering and factual text generation has leveraged knowledge graphs (KG)' representation capabilities, but there have been limited efforts to incorporate KGs in creative tasks. To improve LLMs' zero-shot performance in narrative generation, we propose a multi-agent story generation pipeline with knowledge graphs as long-term context storage to improve character and relationship consistency in long fiction. To this end, we designed and tested a pipeline that can generate long narratives chapter by chapter with LLM agents responsible for generation planning, knowledge graph extraction, and next chapter generation. We also created a comprehensive list of starting prompts to evaluate the pipeline's performance across genres. In order to evaluate the pipe
    
[^174]: 无理由的行动：填补真实编码智能体轨迹大规模公开数据集中的推理空白

    Actions Without Reasons: Filling the Reasoning Gap in a Large-Scale Public Dataset of Real Coding-Agent Trajectories

    [https://arxiv.org/abs/2612.02919](https://arxiv.org/abs/2612.02919)

    该论文提出一种基于行动的推理合成方法，通过让作者模型根据上下文和行动类型生成候选推理、并以冻结学生模型对真实行动的对数概率进行位置内筛选，成功从真实编码智能体轨迹的记录行动中合成缺失的推理过程，填补了大规模公开数据集中超过82%助手轮次缺乏推理监督的空白。

    

    从部署的编码智能体中收集的轨迹记录了大量行动，但很少记录其背后的推理。在一个包含20,000个会话和775K条助手轮次的数据集中，我们观察到每100轮中仅有17.6个非空推理块，即超过82%的助手轮次不携带任何推理监督。在本文中，我们研究是否可以从记录的行动中合成出缺失的推理。具体而言，我们提出了一种基于行动的推理合成方法：让一个作者模型看到上下文以及下一个行动的类型（例如读取文件），但看不到其具体参数，然后为每个位置生成多个候选推理。被保留的候选是使一个冻结的学生模型对真实行动赋予最高对数概率的那个，其中候选仅在相同位置之间进行比较。此外，我们表明使用固定阈值对该分数进行过滤会强烈偏向“事后诸葛亮”（hindsight）：49.6%的……（原文摘要在此处被截断）

    arXiv:2612.02919v1 Announce Type: new  Abstract: Trajectories collected from deployed coding agents record many actions but little of the reasoning behind them. In a dataset of 20,000 sessions and 775K assistant turns, we observe only 17.6 non-empty reasoning blocks per 100 turns, i.e., more than 82% of assistant turns carry no reasoning supervision. In this paper, we study whether the missing reasoning can be synthesized from the recorded actions. Specifically, we propose an action-grounded synthesis method in which a writer model is shown the context and the kind of the next action (e.g., reading a file) but not its arguments, and several candidate rationales are generated for each position. The candidate under which a frozen student model assigns the highest log-probability to the true action is retained, where candidates are compared only within the same position. Moreover, we show that filtering rationales with a fixed threshold on this score strongly favors hindsight: 49.6% of th
    
[^175]: 先剪枝，全局优化：基于UniBays的可扩展语义查询处理

    Prune First, Optimize Globally: Scalable Semantic Query Processing with UniBays

    [https://arxiv.org/abs/2612.02918](https://arxiv.org/abs/2612.02918)

    UniBays通过先利用受Yannakakis启发的关系剪枝消除不合格元组，再将高吞吐量非生成式决策模型与全局质量控制相结合，解决了混合关系-语义查询中纳秒级关系运算与秒级、高成本LLM调用之间的巨大时间尺度差距问题。

    

    语义数据库系统通过在非结构化数据上进行基础模型推理来扩展SQL，但扩展混合关系-语义查询仍然受到巨大时间尺度差距的瓶颈制约：关系运算符在纳秒到微秒级别运行，而前沿大语言模型每次调用需要数秒且成本高昂。现有引擎将过度参数化的生成模型应用于离散关系谓词（布尔值、枚举和分数），并且孤立地优化语义运算符而缺乏全局质量控制。我们提出了UniBays，一个可扩展的语义数据库系统，它将高吞吐量、非生成式的决策模型与有原则的剪枝和全局优化相结合。由于决策模型仍然落后于关系运算符，并且输出未经校准的原始分数，UniBays分三个阶段执行查询：(1) 在查询骨架上采用受Yannakakis算法启发的关系归约，在语义评估之前消除不合格的元组；(2) …（摘要在此处截断）

    arXiv:2612.02918v1 Announce Type: cross  Abstract: Semantic database systems extend SQL with foundation-model inference over unstructured data, but scaling mixed relational-semantic queries remains bottlenecked by a massive time-scale gap: relational operators run in nanoseconds to microseconds, whereas frontier LLMs take seconds per call at high monetary cost. Existing engines apply over-parameterized generative models to discrete relational predicates (Booleans, Enums, and Scores) and optimize semantic operators in isolation without global quality control. We present UniBays, a scalable semantic database system that couples high-throughput, non-generative decision models with principled pruning and global optimization. Because decision models still lag relational operators and output uncalibrated raw scores, UniBays executes queries in three stages: (1) Yannakakis-inspired relational reduction over the query skeleton to eliminate unqualified tuples before semantic evaluation; (2) a r
    
[^176]: 什么能预测不同优化器下LoRA微调中的遗忘

    What Predicts Forgetting in LoRA Fine-Tuning Across Optimizers

    [https://arxiv.org/abs/2612.02912](https://arxiv.org/abs/2612.02912)

    该研究发现，在更换优化器的严格测试协议下，KL散度和权重距离无法跨优化器预测LoRA微调语言模型的遗忘程度，而基于通用文本、以K-FAC形式计算的Fisher加权更新大小才是唯一能够有效迁移的预测指标。

    

    微调更新的哪个属性决定了语言模型遗忘的程度？近期研究认为，新任务上相对于基础模型的KL散度是唯一一致的预测指标。我们在更严格的协议下测试了候选预测指标：在保持任务、模型和LoRA适配器不变的情况下更换优化器，将遗忘拟合为每个候选指标在除一个优化器外所有优化器上的单调函数，然后预测被留出的那个优化器。在小学数学上微调的Llama-3.2 1B和3B上，KL散度和权重距离在汇总运行的样本内拟合良好，但对留出优化器的预测效果不优于一个常数（R²≤0.11）：在相同KL散度下，更新形状与AdamW不同的优化器会多遗忘20-80%。能够跨优化器迁移的预测指标是在通用文本上以K-FAC形式计算的Fisher加权更新大小 tr(ΔW^⊤ G ΔW Σ)，它将每层输入的二阶矩 Σ 与（摘要在此处截断）

    arXiv:2612.02912v1 Announce Type: cross  Abstract: Which property of a fine-tuning update determines how much a language model forgets? Recent work argues that the KL divergence from the base model on the new task is the one consistent predictor. We test candidate predictors under a stricter protocol: we change the optimizer while holding task, model and LoRA adapter fixed, fit forgetting as a monotone function of each candidate on all optimizers but one, and predict the held-out optimizer. On Llama-3.2 1B and 3B fine-tuned on grade-school math, KL and weight distance fit pooled runs in-sample but predict held-out optimizers no better than a constant ($R^2\le0.11$): at equal KL, optimizers whose updates differ in shape from AdamW's forget 20-80% more. The predictor that transfers is the K-FAC form of the Fisher-weighted update size on general text, $\operatorname{tr}(\Delta W^\top G\,\Delta W\,\Sigma)$, which combines the second moment $\Sigma$ of each layer's inputs with the second mo
    
[^177]: Q-Map融合：从冻结价值函数中恢复共享世界模型

    Q-Map Fusion: Recovering Shared World Models from Frozen Value Functions

    [https://arxiv.org/abs/2612.02901](https://arxiv.org/abs/2612.02901)

    提出Q-Map Fusion方法，通过贝尔曼反演将多个任务中冻结的Q函数视为未知转移动力学的互补线性测量，在无需训练轨迹和环境交互的情况下恢复共享世界模型，从而支持在新奖励和新约束下进行多步规划。

    

    强化学习中的价值函数与特定的奖励和终止规则绑定，然而同一环境中的任务共享底层的转移动力学。我们研究在不同任务中分别学习到的价值函数如何在训练后进行整合，以支持对新目标的规划。基于贝尔曼反演，我们将冻结的Q函数视为未知转移规律的互补线性测量，并提出Q-Map Fusion方法来联合拟合单一的共享动力学模型。模型恢复仅依赖源Q函数和已知的任务规范，无需训练轨迹、无需更新源网络、也无需额外的环境交互。一旦恢复，该共享模型即可支持在未见奖励、新的安全或终止约束以及状态坐标偏移条件下的多步规划。对于有限状态恢复，我们的理论分析建立了多任务...

    arXiv:2612.02901v1 Announce Type: new  Abstract: Value functions in reinforcement learning are tied to specific rewards and termination rules, yet tasks within the same environment share the underlying transition dynamics. We study how value functions learned separately across tasks can be consolidated after training to support planning for new objectives. Building on Bellman inversion, we treat frozen Q-functions as complementary linear measurements of the unknown transition law and propose Q-Map Fusion to jointly fit a single shared dynamics model. Model recovery relies only on the source Q-functions and known task specifications, requiring no training trajectories, no updates to the source networks, and no additional environment interaction. Once recovered, the shared model supports multi-step planning under unseen rewards, new safety or termination constraints, and shifted state coordinates. For finite-state recovery, our theoretical analysis establishes two properties of multi-tas
    
[^178]: Bielik模型（4.5B、7B与11B）在波兰语基准测试中的层级复制与冗余研究

    Layer duplication and redundancy in Bielik models on Polish benchmarks: 4.5B, 7B and 11B

    [https://arxiv.org/abs/2612.02900](https://arxiv.org/abs/2612.02900)

    研究发现复制少量连续层块能在较小的Bielik波兰语模型上显著提升基准准确率（4.5B模型提升+5.63），但模型越大，深度编辑带来的收益越小，在11B模型中已不显著。

    

    我们研究了两种无需权重的深度编辑操作——复制一组层块与删除一组层块——对Bielik家族三个波兰语语言模型（Bielik-4.5B、Bielik-Minitron-7B和Bielik-11B）的影响。我们依次复制每一组一到四层的连续层块，在一个样本上选出最佳层块，并在互不相交的另一个样本上进行测量，同时在此基础上应用Gromov等人的角距离剪枝准则。实验表明，模型越大，对深度编辑的敏感性越低。复制Bielik-4.5B的第52-54层，使九个零样本波兰语基准测试的准确率提升了+5.63（去除CBD网络欺凌检测任务后为+2.45，该任务对深度编辑的反应异常强烈），且所有三个选择样本均选中了这一层块。在Bielik-Minitron-7B中，位于第22至32层之间的最佳层块带来+1.2至+1.4个百分点的提升，约相当于两个标准误。而在Bielik-11B中，增益低于1个百分点，处于噪声范围内，且各选择样本对复制位置的意见不一致。

    arXiv:2612.02900v1 Announce Type: new  Abstract: We study how two weight-free depth edits, repeating a block of layers and removing a block of layers, affect three Polish language models of the Bielik family: Bielik-4.5B, Bielik-Minitron-7B and Bielik-11B. Every block of one to four consecutive layers is duplicated in turn, the best blocks are selected on one sample and measured on a disjoint one, and the angular-distance pruning criterion of Gromov et al. is applied on top. Sensitivity to depth editing falls as the model grows. Repeating layers 52-54 of Bielik-4.5B raises accuracy on nine zero-shot Polish benchmarks by +5.63 (+2.45 without CBD, a cyberbullying-detection task that responds unusually strongly), and all three selection samples choose this block. In Bielik-Minitron-7B the best blocks, between layers 22 and 32, add +1.2 to +1.4p.p., about two standard errors. In Bielik-11B the gain stays below 1p.p., within noise, and the selection samples disagree on where to duplicate. P
    
[^179]: AdaOPD：缓解医学视觉语言模型后训练中在线策略蒸馏的语言风格差距

    AdaOPD: Mitigating Language-Style Gap in On-Policy Distillation for Medical VLM Post-Training

    [https://arxiv.org/abs/2612.02892](https://arxiv.org/abs/2612.02892)

    该论文提出AdaOPD方法，通过对比有图像与无图像条件下的教师评分，将视觉证据贡献与语言风格差距分离，从而解决医学VLM在线策略蒸馏中因师生风格不匹配导致的训练崩溃和报告质量下降问题。

    

    蒸馏专科医学视觉语言模型可以将放射报告生成和视觉问答（VQA）能力迁移到单个紧凑模型中。在线策略蒸馏为学生模型自身的回复提供token级别的反馈。然而对于专科教师模型而言，这种反馈将视觉证据的影响与学生和教师之间写作风格的不匹配混杂在一起。当将放射报告生成器蒸馏到小型通用VLM时，标准在线策略蒸馏会在几步之内坍缩为重复输出，产生的报告质量低于离线蒸馏。我们的方法是对相同的学生生成token分别在有图像和无图像两种情况下进行教师评分：教师评分的变化衡量图像的贡献，而在无图像教师评分下仍然存在的差异则定义了语言风格差距。对于报告教师模型，这一距离达到每token 3.05 nats，在信号中占据主导地位。在存在如此大的风格差距的情况下，重复……

    arXiv:2612.02892v1 Announce Type: cross  Abstract: Distilling specialist medical vision-language models (VLMs) can transfer radiology report generation and visual question answering (VQA) to a single compact model. On-policy distillation (OPD) gives the student token-level feedback on its own responses. For a specialist teacher, this feedback mixes the effect of visual evidence with a mismatch in the writing style between the student and teacher. When distilling a radiology report generator into a small general-purpose VLM, standard OPD collapses into repetition within a few steps and produces lower-quality reports than offline distillation. We score the same student-generated tokens with and without the image. The change in the teacher's score measures the image's contribution, while the difference that remains under image-free teacher scoring defines the language-style gap. For the report teacher this distance is 3.05 nats per token and dominates the signal. With such a gap, repeatin
    
[^180]: Loop2Scenic：一种具有闭环视觉反馈的自优化智能体框架，用于多模态安全关键驾驶场景生成

    Loop2Scenic: A Self-Refining Agentic Framework with Closed-Loop Visual Feedback for Multimodal Safety-Critical Driving Scenario Generation

    [https://arxiv.org/abs/2612.02878](https://arxiv.org/abs/2612.02878)

    Loop2Scenic是一个结合闭环视觉反馈与检索增强生成的自优化智能体框架，可根据文本、图像或视频查询，通过CARLA仿真执行和视觉语言模型评审，自动生成并迭代修复忠实反映用户意图的多样化可执行安全关键驾驶场景。

    

    基于场景的自动驾驶系统测试必须覆盖安全关键的边角案例，这类案例在真实道路上难以采集，在仿真中编写脚本也十分费力。现有方法使用语言模型生成Scenic程序，Scenic是一种人类和机器均可读、用于表示驾驶场景的领域专用语言。然而，生成多样化、可执行且能忠实反映用户查询的场景仍然充满挑战。我们提出了Loop2Scenic，这是一个具有闭环视觉反馈的多模态驾驶场景生成自优化智能体框架，独特地将文本、图像和视频输入与检索增强生成相结合。给定文本、图像或视频查询，该框架会检索一个Scenic程序作为种子并在CARLA中执行。视觉语言模型评论器根据从查询中提取的标准对渲染视图和参与者轨迹进行评估，从而指导程序的接受、针对性修复或重新生成。

    arXiv:2612.02878v1 Announce Type: cross  Abstract: Scenario-based testing of automated driving systems must cover safety-critical corner cases, which are difficult to collect on real roads and laborious to script in simulation. Existing methods use language models to generate programs in Scenic, a human- and machine-readable domain-specific language for representing driving scenarios. However, generating diverse, executable scenarios that faithfully reflect the user's query remains challenging. We present Loop2Scenic, a self-refining agentic framework for multimodal driving scenario generation with closed-loop visual feedback, uniquely combining text, image, and video inputs with retrieval-augmented generation. Given a text, image, or video query, it retrieves a Scenic program as a seed and executes it in CARLA. A vision-language model critic evaluates rendered views and actor trajectories against query-derived criteria, guiding program acceptance, targeted repair, or regeneration. Fur
    
[^181]: MLP缓存：一种面向Transformer推理的事后内存-计算权衡方法

    MLP Cache: A Post-Hoc Memory-Compute Trade-off for Transformer Inference

    [https://arxiv.org/abs/2612.02874](https://arxiv.org/abs/2612.02874)

    该论文提出MLP Cache——一种无需重训主干网络的事后缓存方法，利用共享图谱坐标构建由粗到细的区域层次结构，并通过树形动态规划在内存与近似误差预算下优选区域-预测器对，从而复用MLP计算、降低Transformer推理成本。

    

    MLP通过对每个token应用完整的高容量变换，给Transformer带来了巨大的推理成本。实际部署的工作负载会反复访问MLP输入空间中的重复区域，这为超越精确匹配缓存的计算复用创造了机会。我们提出MLP Cache，这是一种事后（post-hoc）缓存，它无需重新训练主干网络，即可存储冻结MLP的紧凑局部预测器。核心挑战在于如何在区域规模与预测器容量之间分配有限的内存：更宽泛的区域可覆盖更多输入，但可能需要更大的预测器；而更细粒度的区域更易于近似，却需要更多的缓存条目。MLP Cache利用共享的图谱（graph-spectral）坐标构建由粗到细的层次结构：其符号定义候选区域，其连续值则为各区域专属的预测器提供特征。树形动态规划在内存与近似误差预算的约束下选择区域-预测器对，以最大化对工作负载的覆盖率。

    arXiv:2612.02874v1 Announce Type: cross  Abstract: MLPs impose substantial inference cost in Transformers by applying a full, high-capacity transformation to every token. Deployed workloads revisit recurring regions of the MLP input space, which creates an opportunity for compute reuse beyond exact-match caching. We introduce MLP Cache, a post-hoc cache that stores compact local predictors of a frozen MLP without retraining the backbone. The central challenge is to allocate limited memory across region scale and predictor capacity: broader regions cover more inputs but may require larger predictors, while finer regions are easier to approximate but require more entries. MLP Cache constructs a coarse-to-fine hierarchy using shared graph-spectral coordinates, whose signs define candidate regions and whose continuous values provide features for region-specific predictors. Tree dynamic programming selects region-predictor pairs to maximize workload coverage under memory and approximation-e
    
[^182]: 短暂写入诱发持续推理：基于雅可比矩阵的推理模式引导

    A Brief Write Induces Sustained Reasoning: Jacobian Steering of Reasoning Modes

    [https://arxiv.org/abs/2612.02867](https://arxiv.org/abs/2612.02867)

    仅在Transformer单层施加最初几十个解码步的雅可比激活干预，即可让处于非思考模式的Qwen3模型自发进入并持续维持推理状态，显著提升奥数竞赛题解答准确率（如Qwen3-14B从60.9%升至80.8%）。

    

    我们证明，在单个Transformer层进行一次简短的激活干预，就能在配置为非思考（non-thinking）生成模式的Qwen3模型中诱发持续的推理行为。雅可比引导（Jacobian steering）方法利用预训练雅可比透镜提取的25个与token相关的方向，来拟合思考模式与非思考模式之间的隐藏状态差异，并在最初9-33个解码步骤中施加干预，此后模型会继续自主生成延长的推理轨迹。在独立于模型性能选择的362道OlympiadBench问题上，在预先指定的三次随机种子运行中，该干预将Qwen3-14B的准确率从60.9%提升至80.8%，将Qwen3-8B的准确率从58.5%提升至70.1%。在被保留的“救援”问题集（即非思考模式失败而思考模式成功的问题）上，该干预将Qwen3-8B的准确率从9.4%提升至70.0%（按运行前固定的整输出判定规则为56.7%），将Qwen3-14B的准确率从6.7%提升至74.2%；在生成512个token后，分别有93%和96%的样本……（摘要原文在此处被截断）

    arXiv:2612.02867v1 Announce Type: cross  Abstract: We show that a brief activation intervention at one transformer layer can induce sustained reasoning behavior in Qwen3 models configured for non-thinking generation. Jacobian steering fits the hidden-state difference between thinking and non-thinking modes with 25 token-associated directions from a pretrained Jacobian lens and applies the intervention during the first 9-33 decoding steps, after which the models continue to produce extended reasoning traces. On 362 OlympiadBench problems selected independently of model performance, the intervention raises accuracy from 60.9% to 80.8% on Qwen3-14B and from 58.5% to 70.1% on Qwen3-8B in pre-specified three-seed runs. On held-out rescue problems selected because non-thinking fails and thinking succeeds, it raises accuracy from 9.4% to 70.0% on Qwen3-8B (56.7% under the whole-output rule fixed before the run) and from 6.7% to 74.2% on Qwen3-14B; after 512 generated tokens, 93% and 96% of th
    
[^183]: 混合中失去了什么：重新审视多语言混合下的通用拒绝方向

    What Gets Lost in the Mix: Revisiting the Universal Refusal Direction under Multilingual Blending

    [https://arxiv.org/abs/2612.02865](https://arxiv.org/abs/2612.02865)

    本文重新审视了多语言混合攻击下LLM通用拒绝方向的鲁棒性，发现无论源自英语还是混合文本本身的拒绝方向都能有效提升模型对混合提示的拒绝率（14-35个百分点），表明真正被混合攻击削弱的不是拒绝能力本身，而是安全信号之间的区分度。

    

    人们普遍认为经过安全对齐的大语言模型（LLM）在各语言间共享一个通用的拒绝方向，但该方向对多语言混合攻击的鲁棒性仍不清楚。这类攻击会逐token混合多种语言，可能干扰模型对有害意图的识别。我们研究了从英语中提取的拒绝方向在混合提示上是否依然有效，并将其与直接从混合文本中提取的方向进行比较。在17组四语言混合语料池和三个指令微调模型（Qwen2.5-7B、Llama-3.1-8B和Aya-Expanse-8B）上的实验表明，两种方向都能因果性地将拒绝率提高14-35个百分点，且没有任何一个方向始终优于另一个。二者之间的正向对齐（中间层平均余弦相似度为0.66-0.72）表明，拒绝引导在混合输入上仍保留着一个共享的功能成分。真正失去的并非拒绝的能力，而是……之间的区分度（原文摘要在此处截断）。

    arXiv:2612.02865v1 Announce Type: cross  Abstract: Safety-aligned large language models (LLMs) are thought to share a universal refusal direction across languages, but its robustness to multilingual blending attacks remains unclear. These attacks mix several languages token by token, potentially disrupting harmful-intent recognition. We investigate whether an English-derived refusal direction remains effective on blended prompts and compare it with a direction extracted from the blends themselves. Across 17 pools of four-language mixtures and three instruction-tuned models (Qwen2.5-7B, Llama-3.1-8B, and Aya-Expanse-8B), both directions causally increase refusal rates by 14-35 percentage points, with neither direction consistently outperforming the other. Their positive alignment (mean middle-layer cosine similarity 0.66-0.72) suggests that refusal steering retains a shared functional component across blended inputs. What gets lost is not the ability to refuse, but the separation betwee
    
[^184]: 超越“知识植入”：人工智能与抵达科学前沿的重负

    Beyond the Implant: AI and the Burden of Reaching the Scientific Frontier

    [https://arxiv.org/abs/2612.02860](https://arxiv.org/abs/2612.02860)

    该论文提出结构化AI辅导可以缩短学习者达到科研能力标准所需的时间，从而缓解科学知识积累带来的“抵达科学前沿”负担，并通过美国博士学位时间序列数据和本科物理教学实验验证了这一假设。

    

    随着科学知识的不断积累，每一代人在能够做出贡献之前可能需要学习的内容越来越多。人工智能提供了一种外部认知支持的形式，可以改变学习者获取和使用这些知识的方式。我们提出，结构化的AI辅导能够缩短达到持久能力标准所需的时间，并在条件允许的地方加速研究入门。我们通过两次美国博士学位数据发布、两项教育实验的公开记录，以及一个确定性的研究进入与退出模型，检验了可观察的推论。美国从学士学位到博士学位的中位时间从1975年的8.7年上升到1995年的10.9年，随后在2025年降至8.6年。在该时间序列中，分段模型将留一队列交叉验证误差从0.96年降至0.38年。在一项本科物理交叉实验中，AI条件组在122对样本中的即时后测得分更高（6分制中高出0.65分，95%置信区间为0.39至0.91），而前测到后测的增益差异……（摘要原文在此处截断）

    arXiv:2612.02860v1 Announce Type: new  Abstract: As scientific knowledge accumulates, each new generation may face more to learn before it can contribute. AI offers a form of external cognitive support that could change how learners acquire and use that knowledge. We propose that structured AI tutoring could shorten the time to a durable competency standard and advance research entry where access permits. We tested observable implications using two U.S. doctorate data releases, public records from two educational experiments, and a deterministic model of research entry and exit. The U.S. median time from bachelor's degree to doctorate rose from 8.7 years in 1975 to 10.9 in 1995 and fell to 8.6 in 2025. A segmented model reduced leave-one-cohort-out error from 0.96 to 0.38 years in that series. In an undergraduate physics crossover, the AI condition had a higher immediate post-test score in 122 pairs (0.65 points out of 6, 95% CI 0.39 to 0.91), while the pre-to-post gain difference was 
    
[^185]: 课堂问答中的LLM编译维基与RAG的对比

    LLM-Compiled Wiki versus RAG for Classroom Question Answering

    [https://arxiv.org/abs/2612.02851](https://arxiv.org/abs/2612.02851)

    该论文在完整的机器学习课程语料上比较了向量RAG与LLM编译维基两种知识表示方式，探究语料库摄取时的结构组织是否比查询时的检索量对课堂问答性能更为关键。

    

    大语言模型越来越多地被部署为课程专属辅导工具，但其实用性取决于能否扎根于经过审核且在学期中不断更新的课程材料。我们先前的工作为机器学习课程DS3001（机器学习基础）构建了一个多模态检索增强生成（RAG）系统，发现检索改善了答案的可靠性，但固定的检索策略并非最优，因为性能取决于问题的具体程度和上下文的构成。这一结果引出了另一个问题：语料库在摄取时的结构组织方式是否比查询时检索的内容数量更为重要。我们在整个DS3001课程及其配套在线教材（共81份文档、约23.5万词元）上比较了两种知识表示方式：一种是按我们先前研究配置的向量RAG，另一种是遵循Karpathy提出的LLM编译维基，其相互链接的概念页面注明来源，并在回答问题时进行导航访问。

    arXiv:2612.02851v1 Announce Type: new  Abstract: LLMs are increasingly deployed as course-specific tutors, but their usefulness depends on grounding in vetted course materials that change during the semester. Our prior work built a multimodal retrieval-augmented generation, or RAG, system for a machine learning course, DS3001 Foundations of Machine Learning, and found that retrieval improved grounding but that fixed retrieval strategies were suboptimal, since performance depended on question specificity and context composition. That result motivates a different question: whether how a corpus is structured at ingest time matters more than how much is retrieved at query time. We compare two knowledge representations over the full DS3001 course and its companion online text, 81 documents and about 235k tokens: vector RAG, configured as in our prior study, and an LLM-compiled wiki, following Karpathy's proposal, whose linked concept pages cite their sources and are navigated at question ti
    
[^186]: Nemotron 3.5 Embed 与 Rerank：面向多模态与多语言检索的开源最先进模型

    Nemotron 3.5 Embed and Rerank: Open State-of-the-Art Models for Multimodal and Multilingual Retrieval

    [https://arxiv.org/abs/2612.02850](https://arxiv.org/abs/2612.02850)

    该论文推出了开源权重的 Nemotron 3.5 Embed 与 Rerank 模型家族，通过将文本嵌入扩展至文档图像并保留文本索引复用能力、结合检索感知剪枝与知识蒸馏，实现了覆盖多语言文本检索、视觉文档检索和重排序的高质量低成本低成本检索方案。

    

    我们推出了 Nemotron 3 Embed 以及 Nemotron 3.5 Embed 和 Rerank，这是一个涵盖多语言文本检索、视觉文档检索和重排序的开源权重检索模型家族。该家族提供 8B 和 1B 两种规模的嵌入模型和重排序模型。Nemotron 3 Embed 通过骨干网络适配和检索训练建立多语言文本表示。Nemotron 3.5 Embed 将这些模型扩展到文档图像，同时保留其文本嵌入，使现有文本索引能够被复用。检索感知剪枝和知识蒸馏产生了紧凑的模型，在降低模型规模和推理成本的同时保持强大的检索质量。Nemotron 3.5 Rerank 通过对文本、图像以及两种模态组合进行逐点相关性评分，为嵌入模型提供补充。我们记录了模型架构、训练数据和训练流程，并对整个模型家族的检索质量和服务效率进行了评估。

    arXiv:2612.02850v1 Announce Type: new  Abstract: We present Nemotron 3 Embed and Nemotron 3.5 Embed and Rerank, a family of open-weight retrieval models spanning multilingual text retrieval, visual document retrieval, and reranking. The family provides embedding and reranking models at 8B and 1B scales. Nemotron 3 Embed establishes multilingual text representations through backbone adaptation and retrieval training. Nemotron 3.5 Embed extends these models to document images while preserving their text embeddings, allowing existing text indexes to be reused. Retrieval-aware pruning and knowledge distillation produce compact models that retain strong retrieval quality while reducing model size and inference cost. Nemotron 3.5 Rerank complements the embedding models with pointwise relevance scoring over text, image, and the combined modalities. We document the architectures, training data, and training procedures, and evaluate retrieval quality and serving efficiency across the family. Th
    
[^187]: 情境中的防护栏：基于策略设计的智能体行为如何在情境中保护用户

    Guardrailing in Context: How Agentic Behavior with Policy Design Protects Users in Context

    [https://arxiv.org/abs/2612.02844](https://arxiv.org/abs/2612.02844)

    本研究在人道主义、金融和社会工程等具体情境中评估基于提示词的防护栏，发现定制策略提示的防护栏优于通用安全策略，且赋予防护栏智能体能力可使其更贴合专家判断并缩小多语言间的性能差距。

    

    大语言模型（LLM）通常在静态基准测试或赋予其智能体能力的评估框架中进行评估。然而，这些评估方法尽可能做到与具体情境无关。因此，这些基准测试的结果不一定能迁移到实际生产环境中。细微差别、特定的失败模式以及多语言使用场景在这些评估中会被丢失。我们在人道主义、金融和社会工程三种情境中评估了基于提示词的防护栏，发现在每种情境中，使用定制策略提示的防护栏均优于使用通用安全策略提示的防护栏。此外，我们的评估还发现，为防护栏添加智能体能力可以使其与专家标注者的判断更加一致，并提高所评估各语言之间的性能对等性，尽管非英语判断背后的证据主要来自英语来源。

    arXiv:2612.02844v1 Announce Type: new  Abstract: LLMs are regularly evaluated on static benchmarks or within evaluation harnesses that give them agentic capabilities. However, these evaluation methodologies try to be as context agnostic as possible. Due to this, the results of those benchmarks do not necessarily transfer over to production contexts. Nuances, specific failure modes, and multilingual usage are lost in those evaluations. We evaluate prompt-based guardrails in humanitarian, financial, and social engineering contexts, finding that guardrails prompted with bespoke policies outperform those prompted with generic safety policies on each context. Moreover, our evaluation uncovers that adding agentic capabilities to guardrails grants better alignment with expert annotators and increases performance parity across the assessed languages, although the evidence behind non-English judgments came mostly from English sources.
    
[^188]: 面向负重行军期间可穿戴心率预测的跨活动迁移学习

    Cross-Activity Transfer Learning for Wearable Heart Rate Forecasting During Loaded Marching

    [https://arxiv.org/abs/2612.02827](https://arxiv.org/abs/2612.02827)

    本研究提出利用体育锻炼数据作为可迁移源域来克服负重行军数据采集困难的瓶颈，证明结合微调的跨活动迁移学习能显著降低负重行军期间可穿戴心率预测的误差。

    

    负重行军（ruck marching）期间的心率（HR）预测可以支持前瞻性的生理状态监测。然而，大规模负重行军数据的采集在后勤保障上面临很大挑战，这限制了鲁棒模型的开发。本研究探讨了体育锻炼数据是否可以作为负重行军心率预测任务的可迁移源域。我们将基于可穿戴设备的心率预测形式化为一个多变量、多预测时域的时间序列预测问题，并在10秒、30秒和60秒三个预测时域上评估了域内训练、零样本迁移以及结合负重行军数据微调的迁移方法。为了区分跨条件迁移与未见受试者的泛化能力，我们还评估了严格的受试者独立设置，即将每个留出的负重行军军医完全排除在源域预训练之外，并通过额外的90秒预测时域分析来刻画更长时域下的迁移特性。在该协议下，微调降低了平均绝对误差（MAE）……

    arXiv:2612.02827v1 Announce Type: cross  Abstract: Heart rate (HR) forecasting during loaded ruck marching can support anticipatory physiological monitoring. However, large-scale ruck march data collection is logistically challenging, limiting robust model development. This study investigates whether physical exercise data can serve as a transferable source domain for ruck march HR forecasting. We formulate wearable-based HR forecasting as a multivariate, multi-horizon time-series prediction problem and evaluate in-domain training, zero-shot transfer, and transfer with ruck march fine-tuning across 10-, 30-, and 60-second horizons. To distinguish cross-condition transfer from unseen-subject generalization, we also evaluate a strict subject-independent setting in which each held-out ruck-march medic is excluded from source-domain pretraining, with an additional 90-second analysis to characterize longer-horizon transfer. Under this protocol, fine-tuning reduced mean absolute error (MAE) 
    
[^189]: 教师回放：蒸馏语言模型中提示词使用的有效且可验证的审计

    Teacher Replay: Effective and Verifiable Auditing of Prompt Use in Distilled Language Models

    [https://arxiv.org/abs/2612.02822](https://arxiv.org/abs/2612.02822)

    该论文提出“教师回放”方法，通过让公开教师模型为数据所有者的提示词重新生成响应以复现蒸馏训练中的隐藏步骤，从而实现对蒸馏语言模型是否使用了特定用户提示词训练的有效且可验证的审计。

    

    开放权重的聊天模型越来越多地在从真实用户收集的提示词上进行后训练，其响应由一个公开的教师模型重新生成，而提示词词元在训练损失中被屏蔽。贡献了这些提示词的用户可能希望验证某个已发布的模型是否在他们的数据上进行了训练，这是一个开发者无需回答的问责问题。这非常困难：提示词并不是训练目标，而且数据所有者从未见过训练后的响应。我们评估的已发布的仅针对提示词的审计方法——检验提示词的似然或检查模型自身的生成——在这种情形下表现停留在或接近随机水平，或只能恢复部分训练信号，即模型向教师模型对该提示词的响应偏移。我们提出了教师回放，它让数据所有者能够重现训练流程中隐藏的步骤：公开的教师模型为数据所有者的提示词重新生成新的响应，而模型对这些响应的偏好……（原文摘要在此处截断）

    arXiv:2612.02822v1 Announce Type: new  Abstract: Open-weight chat models are increasingly post-trained on prompts collected from real users, with responses regenerated by a public teacher model and the prompt tokens masked out of the training loss. Those who contributed the prompts may want to verify whether a released model was trained on them, a question of accountability that the developer need not answer. This is hard: the prompt was not a training target, and the owner never sees the trained response. The published prompt-only audits we evaluate, which test the likelihood of the prompt or inspect the model's own generations, stay at or near chance in this regime or recover only part of the training signal, which is a shift of the model toward the teacher's responses for that prompt. We propose teacher replay, which lets the data owner reproduce the hidden step of the pipeline: the public teacher regenerates fresh responses for the owner's prompts, and the model's preference for th
    
[^190]: 数字太多了吗？语言模型计算中虚假精度的测试

    Too Many Digits? A Test of False Precision in Language-Model Calculations

    [https://arxiv.org/abs/2612.02818](https://arxiv.org/abs/2612.02818)

    该研究发现语言模型的计算结果虽在数值上正确，但32.4%至43.9%的中性回答存在虚假精度（报告的数字位数超出输入数据所支持的合理范围），而采用有效数字规则指令或实验报告格式的提示可使虚假精度降低至少32个百分点。

    

    一次计算在数值上可以完全正确，但其报告的数字位数仍可能超过其测量输入所能支持的合理范围。我们在来自六个任务系列的180个计算上测试了这种“虚假精度”现象。三个语言模型分别在三种提示条件下回答每个任务：中性提示、实验报告提示，以及要求遵循有效数字规则的提示，共产生4860个回答。在从 surrounding 文本中恢复出无歧义的JSON答案后，各模型的中性回答中有32.4%至43.9%存在虚假精度，尽管1620个中性答案中有1619个在数值上是正确的。两种指令在每个模型中都至少将虚假精度降低了32.2个百分点，即使将未解决的回答按指令评分时也是如此。在严格的JSON解析下，Claude Haiku 5.5的1620个回答中只有20个可评分，而在后续测试中，使用JSON模式将严格覆盖率提高到了90个回答中的90个。在一个单独的双模型对照实验中，中性提示引发了更多的虚假精度……

    arXiv:2612.02818v1 Announce Type: new  Abstract: A calculation can be numerically correct and still report more digits than its measured inputs justify. We tested this false precision on 180 calculations from six task families. Three language models answered each task under a neutral prompt, a lab-report prompt, and a prompt asking for the significant-figure rules, yielding 4860 responses. After recovering unambiguous JSON answers from surrounding text, false precision occurred in 32.4% to 43.9% of neutral responses across models, although 1619 of 1620 neutral answers were numerically correct. Both instructions reduced false precision by at least 32.2 percentage points in every model, even when unresolved responses were scored against the instruction. Under strict JSON parsing, only 20 of Claude Haiku 5.5's 1620 responses were scorable, and a JSON schema raised strict coverage to 90 of 90 in a follow-up. In a separate two-model control, neutral prompts elicited more false precision in 
    
[^191]: CuLaG-Net：一种超快速的、基于物理机理的路缘、车道与地面联合检测网络（基于LiDAR）

    CuLaG-Net: An Ultra Fast, Physically Grounded Network for Joint Curb, Lane, and Ground Detection from LiDAR

    [https://arxiv.org/abs/2612.02816](https://arxiv.org/abs/2612.02816)

    CuLaG-Net通过非对称两阶段设计（无解码器的一维编码器加紧凑精炼器），在单次前向传播中从一次LiDAR扫描联合检测路缘、车道标线和可行驶地面，速度超快且性能达到或超过专用单任务基线。

    

    我们提出了CuLaG-Net，这是一个单一网络，能够在单次前向传播中从一次LiDAR扫描中联合检测路缘、车道标线和可行驶地面。这三个任务通常被孤立地解决，每个任务都使用专用网络，但它们实际上描述的是一个相互依赖的物理配置。我们观察到，区分这些结构的局部证据是一种沿方位角方向表达的物理信号，只要将跨方位角的结构以显式梯度输入的形式提供，就可以通过沿正交轴运行的一维算子将其恢复。这一观察促使我们设计了一种非对称的两阶段架构：一个无解码器的一维编码器，从每条扫描线中独立提取大部分判别性信号；随后是一个紧凑的精炼器，重新引入粗略的跨线上下文，将局部候选分组成连贯的结构。在公开基准数据集上，CuLaG-Net在每个任务上都达到或超过了专用单任务基线的性能。

    arXiv:2612.02816v1 Announce Type: cross  Abstract: We present CuLaG-Net, a single network that detects curbs, lane markings, and drivable ground jointly from one LiDAR scan in a single forward pass. The three tasks are usually solved in isolation, each with a specialized network, yet they describe one interdependent physical configuration. We observe that the local evidence distinguishing these structures is a physical signal expressed across the azimuth direction, recoverable by a one-dimensional operator running along the orthogonal axis, provided the cross-azimuth structure is supplied as explicit gradient inputs. This motivates an asymmetric two-stage design: a decoder-less 1D encoder that extracts most of the discriminative signal from each line independently, followed by a compact refiner that reintroduces coarse cross-line context to group local candidates into coherent structures. On public benchmarks, CuLaG-Net matches or exceeds specialized single-task baselines on each task,
    
[^192]: 回答之前先想象：面向多轮对话的推理时规划

    Imagine Before You Answer: Inference-Time Planning for Multi-Turn Dialogue

    [https://arxiv.org/abs/2612.02814](https://arxiv.org/abs/2612.02814)

    提出了一种推理时的“想象对话规划”方法，通过结合偏好预言机、LLM用户模拟器和对话级价值函数，模拟未来对话轨迹并选择能带来最优长期对话结果的回复。

    

    经过RLHF训练的语言模型通常在训练阶段仅针对单条回复的质量进行优化，并以固定参数部署，而没有显式优化每条回复如何塑造用户的后续行为。然而对话本质上是顺序性的：一条在孤立看来更优的回复（例如对模糊请求给出自信的回答），可能比一条看似帮助较小的回复（例如提出澄清性问题）带来更差的对话结果。我们提出了想象对话规划，这是一种推理时方法，它将偏好预言机、基于LLM的用户模拟器以及对话级价值函数结合在一起。对于每个候选回复，模型会想象对话在H轮助手-用户交互中将如何展开，使用轮级偏好奖励、终端对话得分或两者的组合来评估所产生的轨迹，并选择估计价值最高的候选回复。

    arXiv:2612.02814v1 Announce Type: cross  Abstract: RLHF-trained language models are typically optimized during training for the quality of individual responses and deployed with fixed parameters, without explicitly optimizing for how each response shapes subsequent user behavior. Yet dialogue is inherently sequential: a response that appears preferable in isolation, such as a confident answer to an ambiguous request, may lead to a worse conversational outcome than a seemingly less helpful response, such as a clarifying question. We propose imagined-conversation planning, an inference-time method that couples a preference oracle, an LLM-based user simulator, and a conversation-level value function. For each candidate response, the model imagines how the conversation would unfold over $H$ assistant-user exchanges, evaluates the resulting trajectories using turn-level preference rewards, a terminal conversation score, or their combination, and selects the candidate with the highest estima
    
[^193]: Track-It：用于同步多模态数据采集、标注与人脸匿名化的开源工具包

    Track-It: An Open-Source Toolkit for Synchronized Multimodal Data Collection, Annotation, and Face Anonymization

    [https://arxiv.org/abs/2612.02810](https://arxiv.org/abs/2612.02810)

    该论文提出了开源工具包Track-It，首次将智能手机数据采集、多设备时间同步、数据验证、人脸匿名化、标注与可视化集成到统一流水线中，用于构建高质量的人体活动识别多模态数据集。

    

    本工作提出了Track-It，一个用于构建高质量人体活动识别（HAR）多模态数据集的开源工具包。与以往大多仅发布采集数据集或轻量级预处理脚本的工作不同，所提出的工具包在单一流水线中集成了基于智能手机的数据采集应用、用于数据同步、验证和处理的服务器端后端、人脸遮挡匿名化应用、数据标注以及可视化界面。为了在设备之间同步录制数据，服务器提供统一的时间基准，采集应用估算每台设备相对于该基准的时钟偏移，并将其应用于记录的时间戳。该工具包已在一次包含六部智能手机的采集验证会话中使用，其中五部记录加速度计、线性加速度计和陀螺仪数据，一部专门用于视频，产生了45个传感器通道，采样率为

    arXiv:2612.02810v1 Announce Type: new  Abstract: This work presents Track-It, an open source toolkit for building high-quality multimodal datasets for Human Activity Recognition (HAR). Unlike prior work, which mostly releases only the collected dataset or a lightweight pre-processing script, the proposed toolkit integrates, in a single pipeline, a smartphone-based data acquisition application, a server-side backend for data synchronization, validation and processing, a face-masking anonymization application, a data labeling, and a visualization interface. To synchronize recordings across devices, the server provides a common time reference, and the acquisition app estimates each device's clock offset from that reference and applies it to the recorded timestamps. The toolkit has been used in a collection validation session with six smartphones, five recording accelerometer, linear accelerometer, and gyroscope data and one dedicated to video, producing 45 sensor channels at sampling rate
    
[^194]: ReAgent：面向开源权重工具调用代理的闭环自愈机制——从结构性幻觉到决策错误

    ReAgent: Closed-Loop Self-Healing for Open-Weight Tool-Calling Agents, from Structural Hallucinations to Decision Errors

    [https://arxiv.org/abs/2612.02795](https://arxiv.org/abs/2612.02795)

    ReAgent 提出了一个闭环自愈框架，通过规则分类器定位故障、开源教师模型提供基准验证的修正、QLoRA 再训练学生模型以及预注册门控决定部署，将工具调用代理的幻觉对话率从 95% 降至 10%，任务成功率从 14.5% 提升至 60.0%。

    

    当语言模型代理能够修改数据库时，幻觉会表现为错误的操作。未经调优的 Aya Expanse 32B 仅能解决 τ²-bench 客户服务测试任务的 14.5%，且其 95% 的对话会调用不可用的工具、捏造参数或重复失败的调用。我们提出了 ReAgent——一个闭环系统：基于规则的分类器定位故障，开源权重的教师模型提供经基准验证的修正，QLoRA 重新训练学生模型，并由预先注册的门控机制决定是否部署更新后的适配器。在留出任务上，幻觉对话的比例从 95% 降至 10%，任务成功率提升至 51.5%；在自主运行时，门控机制会拒绝一个幻觉更少但未能解决更多任务的适配器。剩余的失败属于决策错误，无论是我们的检测器还是强化学习都无法纠正；而在相同的经验证数据上延长训练则有效：任务成功率达到 60.0%（提升 9.9 个百分点）。

    arXiv:2612.02795v1 Announce Type: cross  Abstract: When language-model agents can modify databases, hallucinations manifest as erroneous actions. Untuned, Aya Expanse 32B solves 14.5% of {\tau} 2-bench's customer-service test tasks, and 95% of its conversations invoke an unavailable tool, fabricate an argument or repeat a failed call. We present ReAgent, a closed loop in which a rule-based classifier localises failures, an open-weight teacher supplies corrections verified by the benchmark, QLoRA retrains the student, and a pre-registered gate decides whether the updated adapter is deployed. On held-out tasks, hallucinated conversations fall from 95% to 10% and task success rises to 51.5%; run autonomously, the gate rejects an adapter that hallucinates less but solves no additional tasks. The residual failures are decision errors, which neither our detectors nor reinforcement learning corrected. Extending training on the same verified data did: task success reached 60.0% (+9.9 points, 9
    
[^195]: 面向低尺寸、重量与功耗（Low-SWaP）航天器检测的冻结视觉-语言模型

    Frozen Vision-Language Models for Low-SWaP Spacecraft Inspection

    [https://arxiv.org/abs/2612.02787](https://arxiv.org/abs/2612.02787)

    该论文证明冻结权重的视觉-语言模型SAM3可通过文本提示实现对航天器部件的星上分割检测，在精度接近有监督模型YOLO11n的同时，借助无标签编码器自适应提升阴影鲁棒性，并通过剪枝和量化探索低功耗边缘部署的可行性。

    

    视觉-语言模型使航天器在发射后能够通过文本提示指定新的检测目标，但会给星上紧张的尺寸、重量和功耗预算带来压力。本工作评估了分割任意模型3（SAM3）在对航天器本体、太阳能帆板、天线和推进器进行提示驱动分割中的表现。在使用文本提示和冻结权重的情况下，SAM3在1008像素分辨率下取得了0.390的测试平均精度（AP），仅比有监督的YOLO11n低0.055。发射前进行的无标签编码器自适应使干净条件下的精度保持不变，并且在验证性测试中，仅针对本体和太阳能帆板、且阴影来自训练模拟器的情况下，将模拟阴影造成的AP损失在两个层面上分别降低了0.046和0.068。在探索性实验中，对编码器的多层感知机通道进行30%剪枝，使其在边缘计算板上的运行速度提升约10%且无可测量的精度损失；而仅权重的INT8量化将权重大小几乎减半，但会导致编码器变慢。在模拟的10……（原文摘要在此处被截断）

    arXiv:2612.02787v1 Announce Type: cross  Abstract: Vision-language models let text prompts specify new spacecraft inspection targets after launch but strain tight onboard size, weight, and power budgets. This work evaluates the Segment Anything Model 3 (SAM3) for prompt-driven segmentation of spacecraft bodies, solar arrays, antennas, and thrusters. With text prompts and fixed weights, SAM3 reaches a test average precision (AP) of 0.390 at 1008 px, 0.055 below a supervised YOLO11n. Label-free encoder adaptation before launch leaves clean accuracy unchanged and, in a confirmatory test, reduces the AP lost to simulated shadow by 0.046 and 0.068 at two levels, on bodies and solar arrays only, with shadow from the training simulator. In exploratory runs, pruning 30% of the encoder's multilayer perceptron channels makes it about 10% faster on the edge board without measurable accuracy loss, and weight-only INT8 quantization nearly halves the weights but slows the encoder. On an emulated 10 
    
[^196]: Tesseract与EasyOCR在新型孟加拉语CrossHair数据集上用于孟加拉语光学字符识别的性能分析

    Performance Analysis of Tesseract and EasyOCR for Bangla Optical Character Recognition on the Novel Bangla CrossHair Dataset

    [https://arxiv.org/abs/2612.02779](https://arxiv.org/abs/2612.02779)

    本文构建了新型孟加拉语OCR测试数据集Bangla-CrossHair，并采用字符级准确率、错误率、F1分数等多种指标对PyTesseract和EasyOCR进行基准比较，发现EasyOCR在多个场景下识别表现更优，而PyTesseract处理速度始终更快。

    

    本文对孟加拉语处理中OCR引擎的关键指标进行了比较研究。PyTesseract（Tesseract OCR的Python封装）和EasyOCR在一个专为测试OCR引擎而创建的新型数据集"Bangla-CrossHair"上进行了基准测试。该数据集合并了来自"Bangla Text Detection and Recognition"、"Bangla Handwritten Characters"和"Bangla Handwritten Words"数据集的样本，并包含多种图像类型，如模糊、清晰、破损和倾斜的图像。结果表明，EasyOCR在多个场景中优于PyTesseract，而PyTesseract始终保持更快的处理速度。由于许多OCR引擎提供预训练能力，传统的训练和验证准确率等指标对于包括PyTesseract在内的某些模型而言难以测量。因此，本研究转而采用字符级准确率、词级准确率、莱文斯坦距离、字符错误率、词错误率、精确率、召回率、F1分数以及推理性能等指标进行评估。

    arXiv:2612.02779v1 Announce Type: cross  Abstract: This paper presents a comparative study of key metrics for OCR engines in Bangla language processing. PyTesseract (a Python wrapper for Tesseract OCR) and EasyOCR were benchmarked on a novel dataset, "Bangla-CrossHair," created for testing OCR engines. This dataset combines samples from "Bangla Text Detection and Recognition," "Bangla Handwritten Characters," and "Bangla Handwritten Words" datasets and includes diverse image types, such as blurred, clear, torn, and tilted. Results show EasyOCR outperforms PyTesseract in several scenarios, while PyTesseract consistently demonstrated faster processing. Since many OCR engines provide pre-trained capabilities, traditional metrics like training and validation accuracy are challenging to measure for some models, including PyTesseract. Instead, Character Level Accuracy, Word Level Accuracy, Levenshtein Distance, Character Error Rate, Word Error Rate, Precision, Recall, F1-Score, and Inference
    
[^197]: EvidenceTree：面向自适应科学智能体的可审计确认框架

    EvidenceTree: An Auditable Confirmation Harness for Adaptive Scientific Agents

    [https://arxiv.org/abs/2612.02770](https://arxiv.org/abs/2612.02770)

    EvidenceTree是一个基于e-值的可审计确认框架，通过类型化MCP工具、确定性编译器和账本服务，强制智能体在结果揭晓前固定检验方案与错误水平，从而保证科学声明的检验顺序可审计、统计保证有效。

    

    智能体发现系统会自主选择实验并修正假设，这使得人们难以判断某个科学声明是否是在影响其形成过程的证据基础上得到检验的。虽然e-过程（e-process）支持序贯检验、可选停止、重复验证和在线声明，但其统计保证要求每次检验及错误水平必须在结果揭晓之前被固定下来，而这一顺序在智能体工作流中并未被强制执行。我们提出了EvidenceTree，一个基于e-值的可审计确认框架，它通过类型化的模型上下文协议（MCP）工具提供这种控制：大语言模型可以自由探索，但凭据和留出的测试结果在声明正式注册之前始终被隔离在主机侧的提供者接口之后。其编译器是一个确定性的、经模式校验的例程，将类型化的声明、提供者和主机策略记录转换为带版本控制的中间表示，并拒绝不兼容的计划。随后，账本服务将计划绑定到具体资源和错误水平上。

    arXiv:2612.02770v1 Announce Type: new  Abstract: Agentic discovery systems choose experiments and revise hypotheses, making it difficult to tell whether a claim was tested on evidence that influenced its formulation. While e-processes allow sequential testing, optional stopping, replication, and online claims, their guarantees require each test and error level to be fixed before its outcome is revealed, an order not enforced in agent workflows. We introduce EvidenceTree, an auditable confirmation harness based on e-values that supplies this control through typed Model Context Protocol (MCP) tools: the LLM may explore freely, but credentials and held-out outcomes stay behind a host-side provider interface until a claim is registered. Its compiler, a deterministic schema-checked routine, lowers typed claim, provider, and host-policy records into versioned intermediate representations and rejects incompatible plans. The ledger service then binds the plan to a resource and error level, ret
    
[^198]: 预测生成式语言模型的端到端微调时间

    Predicting End-to-End Fine-Tuning Time for Generative Language Models

    [https://arxiv.org/abs/2612.02766](https://arxiv.org/abs/2612.02766)

    提出一种基于机器学习的方法，通过纳入模型加载、评估和检查点保存等真实编排开销，来预测共享多租户GPU集群上生成式语言模型（LLM/SLM）微调作业的端到端运行时长，以支持高效的GPU资源利用。

    

    随着各组织日益采用“AI工厂”范式——即以GPU加速环境作为微调生成式语言模型（GLM，包括大语言模型LLM和小语言模型SLM）的生产基础设施——不可预测的训练时长成为运营瓶颈。在GPU资源稀缺和计算成本高昂的情况下，准确估算端到端训练时间对于高效的资源利用至关重要。然而，估算GLM微调时长是一个多因素问题。真实世界的流水线还会引入编排开销，例如模型加载、定期评估和检查点保存，这些都会影响实际运行时间。现有的解析式估算方法无法捕捉在共享的多租户生产集群上运行的完整作业的端到端时长。我们提出了一种基于机器学习的方法，用于预测GPU集群上GLM微调作业的运行时长，该方法……

    arXiv:2612.02766v1 Announce Type: cross  Abstract: As organizations increasingly adopt the AI Factory paradigm, in which GPU-accelerated environments serve as production infrastructure for fine-tuning generative language models (GLMs), including large language models (LLMs) and small language models (SLMs), unpredictable training duration becomes an operational bottleneck. Under GPU scarcity and prohibitive compute costs, accurate estimation of end-to-end training time becomes critical for efficient resource utilization. However, estimating GLM fine-tuning duration is a multifactorial problem. Real-world pipelines also add orchestration overheads, such as model loading, periodic evaluation, and checkpointing, that affect wall-clock time. Existing analytical estimates fail to capture the end-to-end duration of full jobs running on a shared, multi-tenant production cluster. We present a machine learning-based methodology for predicting GLM fine-tuning job duration on GPU clusters, built 
    
[^199]: SparseGUI：利用学习到的稀疏注意力加速长程GUI智能体

    SparseGUI: Accelerating Long-Horizon GUI Agents with Learned Sparse Attention

    [https://arxiv.org/abs/2612.02762](https://arxiv.org/abs/2612.02762)

    SparseGUI通过一个从冻结智能体密集注意力中学习的轻量级索引器，实现查询感知的稀疏注意力，在保留完整原始分辨率屏幕截图历史的同时加速长程GUI智能体，其准确率与全历史密集注意力相当（48.9%），远超短历史方法（9.8%）。

    

    图形用户界面（GUI）智能体通常需要来自许多步骤之前观察到的屏幕截图中的精确视觉细节。保留完整的屏幕截图历史可以保留这些证据，但会增加注意力计算成本，而截断或降采样历史则可能丢失重要的视觉信息。我们提出了SparseGUI，这是一个学习型的查询感知稀疏注意力框架，能够在保留完整原始分辨率屏幕截图历史的同时加速GUI智能体。一个轻量级索引器从冻结智能体的密集注意力中学习，并为每个解码查询和每一层选择上下文token。我们还构建了一个长程视觉依赖基准，其中包含264个需要来自远距离屏幕截图证据的操作。在该基准上，SparseGUI实现了48.9%的严格准确率，与全历史密集注意力相当，而短历史方法仅为9.8%。它还在通用评估集上取得了相当的准确率和相当的平均……

    arXiv:2612.02762v1 Announce Type: cross  Abstract: Graphical user interface (GUI) agents often need precise visual details from screenshots observed many steps earlier. Retaining the full screenshot history preserves this evidence but increases attention costs, while truncating or downsampling history risks losing important visual information. We introduce SparseGUI, a learned query-aware sparse attention framework that accelerates GUI agents while retaining the full screenshot history at its original resolution. A lightweight indexer learns from a frozen agent's dense attention and selects context tokens for each decoding query and layer. We also construct a long-range visual-dependency benchmark containing 264 actions that require evidence from distant screenshots. On this benchmark, SparseGUI achieves 48.9% strict accuracy, matching full-history dense attention, compared with 9.8% for short history. It also achieves comparable accuracy on a general evaluation set and comparable mean
    
[^200]: CUMath：一个用于评估大语言模型在本科数学中逐步推理能力的基准测试

    CUMath: A Benchmark for Evaluating LLM Step-by-Step Reasoning in Undergraduate Mathematics

    [https://arxiv.org/abs/2612.02761](https://arxiv.org/abs/2612.02761)

    本文提出 CUMath 基准，包含 2100 道附带逐步解答的本科数学真题，在步骤感知评估框架下对 15 个 LLM 进行评测，发现即使是先进模型也常误用符号方法并依赖捷径，得出看似完善却有缺陷的解答。

    

    数学推理在评估大语言模型（LLM）的能力方面一直发挥着至关重要的作用。近期研究发现，LLM 即使推理步骤不准确，也能得出正确答案。这表明现有数据集中的解答标注存在局限，同时也暗示这些基准测试的问题可能过于简单或过于困难。为了解决这一问题，我们提出了 CUMath，这是一个包含 2,100 道来自本科课程真实问题的基准测试，附带逐步解答，从而能够同时对最终答案和中间推理过程进行评估。此外，当前的评估方法将准确性和推理分开处理，忽视了二者在解决问题过程中的共同作用。因此，我们在一个步骤感知的评估框架下，采用多种提示策略对 15 个大语言模型进行了评估。我们的结果表明，即使是先进的模型也经常误用符号方法并依赖捷径，导致得出看似完善但实际存在缺陷的解答。

    arXiv:2612.02761v1 Announce Type: cross  Abstract: Mathematical reasoning has been playing a crucial role in assessing the capabilities of Large Language Models (LLMs). Recent findings show that LLMs perform well in deriving the correct answers from inaccurate reasoning steps. This suggests that solution annotations in existing datasets are limited, while hinting at the overly simple or excessively difficult nature of these benchmarks. To address this, we introduce CUMath, a benchmark of 2,100 real problems from undergraduate courses with step-by-step solutions to enable evaluation of both final answers and intermediate reasoning. Moreover, current evaluations treat accuracy and reasoning separately, overlooking their joint role in problem-solving. We therefore evaluate 15 LLMs across various prompting strategies under a step-aware evaluation framework. Our results show that even advanced models often misuse symbolic methods and rely on shortcuts, leading to polished but flawed solutio
    
[^201]: 超越二元基准：基于遥测的端侧计算机使用智能体评估

    Beyond Binary Benchmarks: Telemetry-Grounded Evaluation of On-Device Computer-Using Agents

    [https://arxiv.org/abs/2612.02758](https://arxiv.org/abs/2612.02758)

    该论文提出了一种超越二元通过/失败基准的遥测驱动评估方法，在从H100服务器到工作站PC的两个硬件层级上对UI-TARS计算机使用智能体进行表征，揭示了显存中非权重状态膨胀、截图反复编码快速耗尽上下文窗口、以及计算呈占空比模式运行这三大端侧部署瓶颈，并建立了智能体失败模式的轨迹级分类体系。

    

    小型语言模型（SLM）是端侧计算机使用智能体（CUA）的天然组件，能够保持数据本地化、支持离线运行并避免按token计费的云端成本。然而，在数据中心GPU上测量的标准通过/失败基准测试，对于此类智能体能否真正在客户端硬件上运行几乎无法提供有效信息。我们在OSWorld上对UI-TARS CUA系列进行表征，涵盖两个硬件层级——从H100服务器到工作站PC，使用一个遥测工具记录每步延迟、token增长、显存（VRAM）构成和GPU利用率。研究揭示了三个瓶颈：在长上下文推理引擎下，非权重的服务状态在显存中超过了静态模型权重；对全帧截图的反复编码会迅速膨胀提示词，仅在几步之内就消耗掉上下文窗口的相当大一部分；计算呈占空比模式运行，短暂的饱和爆发被数秒的空闲间隔所分隔。此外，我们还建立了智能体失败模式的轨迹级分类体系。

    arXiv:2612.02758v1 Announce Type: new  Abstract: Small Language Models (SLMs) are a natural component for on-device Computer-Using Agents (CUAs), keeping data local, working offline, and avoiding per-token cloud costs. Standard pass/fail benchmarks, measured on datacenter GPUs, say little about whether such agents can actually run on client hardware. We characterize the UI-TARS CUA family on OSWorld across two hardware tiers, from H100 servers to a workstation PC, using a telemetry harness that logs per-step latency, token growth, VRAM composition, and GPU utilization. Three bottlenecks emerge. Under long-context serving engines, non-weight serving state exceeds static model weights in VRAM. Re-encoding full-frame screenshots can rapidly inflate prompts, consuming a substantial portion of the context window within only a few steps. Compute is duty-cycled, with brief saturation bursts separated by multi-second idle gaps. We also derive a trace-level taxonomy of agent failure modes. Moti
    
[^202]: 什么、在哪里、如何：理解并遗忘扩散模型中的视觉特征

    What, Where, and How: Understanding and Unlearning Visual Features in Diffusion Models

    [https://arxiv.org/abs/2612.02745](https://arxiv.org/abs/2612.02745)

    本文首次系统研究扩散模型中细粒度视觉特征（如表情、颜色、纹理）的表示几何与遗忘机制，通过回答“什么构成视觉特征、在哪里影响生成、如何选择性移除”三个基本问题，实现了在保留生成能力的同时精准擦除视觉特征。

    

    概念遗忘旨在从预训练扩散模型中擦除不需要的知识，同时保持其生成能力。现有方法主要针对完整的语义概念（例如艺术风格、物体、身份），而细粒度的视觉特征——如面部表情、颜色、纹理和物体状态——则构成了一个独特的挑战：这些特征在多种概念之间共享，并且常常与必须保留的语义信息相互纠缠。在这项工作中，我们通过回答三个基本问题，迈出了视觉特征遗忘的第一步：什么构成了视觉特征？它在哪里影响生成过程？以及如何有选择地将其移除？首先，我们研究了视觉特征的表示几何，考察它们的维度、可迁移性，以及与相邻特征和底层概念之间的纠缠关系。我们的分析表明，这些特征表现出紧凑且可迁移的语义表示……

    arXiv:2612.02745v1 Announce Type: cross  Abstract: Concept unlearning aims to erase unwanted knowledge from pretrained diffusion models while preserving their generative capabilities. While existing approaches target complete semantic concepts (e.g. art styles, objects, identities), fine-grained visual features, like facial expressions, colors, textures, and object states, pose a distinct challenge: they are shared across diverse concepts and often entangled with semantic information that must be retained. In this work, we take the first steps toward visual feature unlearning by addressing three fundamental questions: what constitutes a visual feature, where does it influence generation, and how can it be selectively removed? First, we investigate the representation geometry of visual features, examining their dimensionality, transferability, and entanglement with neighboring features and underlying concepts. Our analysis reveals that features show compact and transferable semantic rep
    
[^203]: HELIOS：生成式多模态插补保留聚变等离子体中的湍流不稳定性特征

    HELIOS: Generative Multi-modal Imputation Preserves Turbulent Instability Signatures in Fusion Plasmas

    [https://arxiv.org/abs/2612.02743](https://arxiv.org/abs/2612.02743)

    HELIOS是一个自监督流匹配生成模型，能够利用可用诊断数据实现DIII-D多模态测量数据任意到任意的插补重建，同时保留温度分布结构和湍流不稳定性特征等关键物理信息。

    

    未来的聚变系统依赖于互补的诊断手段，然而测量数据的缺失会干扰等离子体状态的推断。仅仅重建缺失的波形并不能确定用于解释等离子体动力学所需的物理信息是否得到保留。本文提出了HELIOS，这是一个自监督的流匹配生成模型，能够学习多模态DIII-D测量数据的联合表示。该模型并非学习固定的诊断间映射，而是有条件地利用剩余可用的测量数据，实现任意诊断族之间的相互重建。与掩码自编码器的对比突出了生成式建模如何影响诊断内部及跨诊断的数据可恢复性。HELIOS还保留了全局温度分布结构以及通道间的湍流涨落关系，而这些信息在局部插值方法中容易被扭曲。独立训练的模型保持了与边缘局域模（ELM）起始相关的信息，证实……

    arXiv:2612.02743v1 Announce Type: new  Abstract: Future fusion systems depend on complementary diagnostics, yet missing measurements can disrupt plasma-state inference. Reconstructing absent waveforms does not establish whether the physical information needed to interpret plasma dynamics is preserved. Here we introduce HELIOS, a self-supervised flow-matching generative model that learns a joint representation of multi-modal DIII-D measurements. Instead of learning fixed diagnostic-to-diagnostic mappings, one model conditionally reconstructs any-to-any diagnostic families from the measurements that remain available. Comparisons with a masked autoencoder highlight how the generative formulation affects within- and cross-diagnostic recoverability. HELIOS also preserves global temperature profile structure and inter-channel turbulent fluctuation relationships that local interpolation can distort. Independently trained models maintain information relevant to edge-localized-mode onset, confi
    
[^204]: CogArch：一项关于自我改进语言模型团队中人类启发式组件的实证研究

    CogArch: An Empirical Study of Human-Inspired Components in a Self-Improving Language Model Team

    [https://arxiv.org/abs/2612.02741](https://arxiv.org/abs/2612.02741)

    该论文提出受人类认知启发的语言模型团队CogArch，将单一小型模型分解为多个人设专家、协调者与情景记忆等类人组件，并通过21次预注册的消融实验实证验证了这些组件对自我改进能力的协同贡献。

    

    语言模型在反复基于自身正确答案进行微调时，可能在某些问题上变得更加准确，同时却丧失解决其他问题的能力。我们构建了CogArch（认知架构），这是一个由一个小型语言模型组成的团队，其设计借鉴了人类解决问题的思维方式。人们通常会从多个角度（逻辑的、创造性的或情感性的）审视问题，并借助对类似问题的记忆。因此，CogArch让一个模型（Qwen2.5-1.5B-Instruct）扮演四个由人设提示驱动的专家角色和一个协调者，协调者学习应提交哪位专家的答案，团队还配备了对过往问题的情景记忆。团队每完成100道练习题后，便根据答案的正确与否进行再训练。在21次预注册的实验中，我们每次移除一个组件，并将该团队在八个基准测试上与多数投票、多智能体辩论以及专家混合方法进行比较。我们发现，专家角色们合在一起往往握有正确答案，而单个……（摘要在此处被截断）

    arXiv:2612.02741v1 Announce Type: new  Abstract: Language models, when repeatedly fine-tuned on their correct answers, can become more accurate on some problems while losing the ability to solve others. We build CogArch (Cognitive Architecture), a team made up of one small language model whose design draws on how people solve problems. People often look at a problem in several ways (logically, creatively, or emotionally) and draw on memories of similar problems. CogArch therefore runs one model (Qwen2.5-1.5B-Instruct) as four persona-prompted specialists and a coordinator that learns which of their answers to submit, with an episodic memory of past problems. The team is retrained on whether its answers were correct after every 100 practice problems. In 21 preregistered runs, we remove one component at a time and compare the team on eight benchmarks with majority voting, multi-agent debate, and mixture-of-agents. We find that the specialists together often hold a correct answer that a s
    
[^205]: MEANDER：诊断并弥合视觉语言模型中的运动-几何鸿沟

    MEANDER: Diagnosing and Bridging the Motion-Geometry Gap in Vision-Language Models

    [https://arxiv.org/abs/2612.02737](https://arxiv.org/abs/2612.02737)

    该论文提出MEANDER基准与数据集，揭示当前视觉语言模型虽能应对外观变化，但在跨相机视角和自我/第三人称视角转换时无法推理3D运动轨迹，存在显著的运动-几何理解鸿沟。

    

    视觉语言模型（VLM）能否跨视角对3D运动轨迹进行推理，还是它们主要依赖2D图像平面线索和外观捷径？为了研究这一运动-几何鸿沟，我们提出了MEANDER（即在外观、新视角、领域、自我/第三人称及渲染变化下的运动等价性），这是一个可扩展的流水线，能够从同步的第三人称、自我中心和移动相机视角渲染不同环境中的人类运动轨迹。我们构建了MEANDER-bench（包含合成视频和真实Ego-Exo4D视频的12K问答对）和MEANDER-data（12万条标注视频）。对19个开源和闭源VLM的评估揭示了鲜明的分野：前沿模型能够应对外观变化（准确率超过97%），但在相机和自我/第三人称视角变化下性能急剧下降，而开源模型（4B-30B）则降至随机水平或更低，且所有模型都更偏好屏幕空间描述而非自我中心描述。为了弥合这一运动-几何理解鸿沟，我们提出了……（原文摘要在此处截断）

    arXiv:2612.02737v1 Announce Type: cross  Abstract: Can vision-language models (VLMs) reason about 3D motion trajectories across viewpoints, or do they mainly rely on 2D image-plane cues and appearance shortcuts? To investigate this motion-geometry gap, we introduce MEANDER (Motion Equivalence under Appearance, Novel-view, Domain, Ego/exo, and Rendering shifts), a scalable pipeline rendering human trajectories from synchronized third-person, egocentric, and moving cameras across distinct environments. We construct MEANDER-bench (12K QA pairs across synthetic videos and real Ego-Exo4D videos) and MEANDER-data (120K labeled videos). Evaluating 19 open-source and proprietary VLMs reveals a stark divide: frontier models handle appearance shifts (>97% accuracy) yet drop sharply under camera and ego-exo viewpoint changes, while open models (4B-30B) fall to or below chance, and all models favor screen-space over egocentric descriptions. To bridge this motion-geometry understanding gap, we prop
    
[^206]: 职前计算机科学教师在调试模拟中实施的诊断-干预活动

    Enacted Diagnostic-Interventive Activities of Pre-Service Computer Science Teachers in a Debugging Simulation

    [https://arxiv.org/abs/2612.02721](https://arxiv.org/abs/2612.02721)

    该研究开发了一个VR调试模拟系统，让职前计算机科学教师与生成式AI模拟的学生进行实时口语调试对话，并据此调查了他们在真实互动中实际实施的诊断与干预活动及其展开过程。

    

    诊断学习者的问题并在调试过程中进行干预是计算机科学（CS）教师学科教学知识（PCK）的核心组成部分。然而，职前CS教师在这类诊断上存在困难，且关于他们在真实互动中实际实施了哪些诊断-干预活动的研究仍然有限。为此，我们开发了一个虚拟现实（VR）模拟系统，职前教师可以在其中与由生成式AI（GenAI）模拟的学生进行口语化的调试对话，这些模拟学生能够实时交谈、编辑并运行Python代码。通过对每位参与者进行三个调试场景的实验、提示性回顾式出声思考，以及对12名职前CS教师开展的包含卡片分类任务的事后访谈，我们研究了：（1）他们实施了哪些诊断和干预活动；（2）诊断-干预过程在对话中如何展开；（3）他们所报告的活动库与实际实施的活动之间的关系。（摘要原文在此处截断）

    arXiv:2612.02721v1 Announce Type: cross  Abstract: Diagnosing learners' problems and intervening during debugging are core components of computer science (CS) teachers' pedagogical content knowledge (PCK). However, pre-service CS teachers struggle with such diagnoses, and there is still limited research on which diagnostic-interventive activities they actually enact in live interactions. For this reason, we developed a virtual reality (VR) simulation in which pre-service teachers hold spoken debugging conversations with generative AI (GenAI)-simulated students that can talk in real time, edit, and run Python code. Via three debugging scenarios per participant, cued retrospective think-aloud, and a post-interview with a card-sorting task with 12 pre-service CS teachers, we investigate (1) which diagnostic and interventive activities they enact, (2) how the diagnostic-interventive process unfolds over a conversation, and (3) how their reported repertoire relates to the enacted one. We qu
    
[^207]: 通过特权自蒸馏从失败中学习：面向自动驾驶的VLA模型

    Learning from Failures via Privileged Self-Distillation in VLAs for Autonomous Driving

    [https://arxiv.org/abs/2612.02720](https://arxiv.org/abs/2612.02720)

    该论文提出CritiqueWheel框架，利用VLM批评者对模型失败案例进行诊断生成文本批评，将其作为特权信息训练教师模型，再蒸馏到仅使用部署时输入的学生模型，使自动驾驶VLA模型能够从失败中学习并改进轨迹预测能力。

    

    开源的自动驾驶视觉-语言-动作（VLA）模型在具有挑战性的场景中容易犯系统性错误，而额外的监督训练可能会加剧这些失败。特权自蒸馏有望将训练时可用的信息转化为部署时策略的改进。我们提出了CritiqueWheel，这是一个基于批评的特权自蒸馏框架，它将模型失败案例的批评作为特权监督，用于生成轨迹的VLA模型。在预训练一个驾驶VLA模型后，我们挖掘糟糕的轨迹预测，并使用一个VLM批评者生成文本批评，该批评者利用真实轨迹对每个错误进行诊断。我们将失败的轨迹和批评作为特权上下文提供给教师模型，然后将其行为蒸馏到一个只接收部署时输入的学生模型中。为防止教师模型过度依赖学生模型无法获取的信息，我们引入了一种特权……（摘要在此处截断）

    arXiv:2612.02720v1 Announce Type: new  Abstract: Open-source vision-language-action (VLA) models for autonomous driving can make systematic errors on challenging scenarios, and additional supervised training can exacerbate these failures. Privileged self-distillation promises to convert information available at training time into improvements in a deployment-time policy. We introduce CritiqueWheel, a critique-privileged self-distillation framework that uses critiques of a model's failures as privileged supervision for trajectory-producing VLAs. After pretraining a driving VLA, we mine poor trajectory predictions and generate textual critiques with a VLM critic that diagnose each error using the ground-truth trajectory. We use the failed trajectory and critique as privileged context for a teacher, then distill its behavior into a student that receives only deployment-time inputs. To prevent the teacher from over-relying on information unavailable to the student, we introduce a privilege
    
[^208]: 语言作为多模态表征学习中的一等公民

    Language as a First-Class Citizen in Multimodal Representation Learning

    [https://arxiv.org/abs/2612.02712](https://arxiv.org/abs/2612.02712)

    该论文提出首个“语言原生”表征训练框架，通过在训练中直接优化语言共享方差比例 η，使感知编码器训练后可被任意未见过的LLM直接读取，无需针对新的语言骨干网络重新训练。

    

    多模态大语言模型（MLLMs）已成为连接感知与语言的默认框架，但感知仍然与其训练时所用的语言模型紧密绑定。从基于适配器的模型到原生多模态模型，大多数系统仍将编码器与某个特定的LLM联合训练，导致每当出现新的语言骨干网络时都必须重新训练，并且在数据稀缺的模态上表现不佳。将冻结的现成编码器投影到未见过的LLM中同样效果不佳，因为语义信息和模态特有的信息仍然纠缠在一起。我们研究如何训练感知编码器，使任意未见过的LLM都能直接读取其输出，而无需将感知压缩成文字；我们将由此产生的表征称为“语言原生”表征。据我们所知，这是首个在训练过程中优化语言共享方差比例 η 的框架，而非仅在事后对其进行诊断。通过对每个特征进行正交分解（原文在此处截断）……

    arXiv:2612.02712v1 Announce Type: new  Abstract: Multimodal large language models (MLLMs) have become the default framework for connecting perception to language, yet perception remains tied to the language model it was trained with. Most systems, from adapter-based models to natively multimodal ones, still train their encoders jointly with one specific LLM, forcing retraining whenever a new language backbone arrives and breaking down for data-scarce modalities. Projecting frozen off-the-shelf encoders into unseen LLMs also falls short, because semantic and modality-specific information remain entangled. We study how to train perceptual encoders that arbitrary unseen LLMs can read directly, without compressing perception into words; we call the resulting representations Language-Native. To our knowledge, this is the first framework to optimize the language-shared variance fraction $\eta$ during training rather than diagnose it afterward. By orthogonally splitting each feature into a la
    
[^209]: 将Abliteration（消融删除）检测为基座权重的投影

    Detecting Abliteration as a Projection of the Base Weights

    [https://arxiv.org/abs/2612.02704](https://arxiv.org/abs/2612.02704)

    提出一种利用消融删除操作本质上是基座权重投影这一特性的统计量，在给定基座模型权重时能够可靠检测出开放权重语言模型是否经过去除拒绝行为的消融删除编辑。

    

    Abliteration（消融删除）是一种廉价且常见的方法，用于去除开放权重语言模型的拒绝行为。由于该方法通过投影的方式移除权重矩阵的部分内容，基座权重与消融删除后权重之间的差异就是基座权重的一个投影。因此，我们提出了一种统计量，通过测量这一差异与基座权重投影的偏离程度来检测消融删除。在五个基座模型的72个带标签的公开衍生模型上进行评估，在给定基座模型权重的情况下，该统计量成功将全部14个消融删除模型与全部58个其他模型区分开来。该统计量是逐矩阵计算的，因此适用于在每一层使用不同编辑方向的情况。在真实权重的受控编辑实验中，即使移除了多个方向，该方法依然有效；并且它还能检测出经过消融删除后再进行微调的模型，除非所添加的改动超过原编辑大小约三倍。

    arXiv:2612.02704v1 Announce Type: new  Abstract: Abliteration is a cheap and common way to remove refusal behavior from open-weight language models. Since it removes parts of the weight matrix by projection, the difference in base and abliterated weights is a projection of the base weights. Thus, we propose a statistic that detects abliteration by measuring how far this difference is from a projection of the base weights. Evaluated on 72 labeled public derivatives of five base models, it separates all 14 abliterations from all 58 other models, given the base model's weights. The statistic is computed per matrix, so it applies to edits that use a different direction in each layer. On controlled edits of real weights, it also remains effective when several directions are removed, and it detects an abliteration followed by fine-tuning unless the added change is more than about three times the size of the edit.
    
[^210]: 用于多模态神经影像数据表征学习与重建的可解释生成式图注意力

    Interpretable generative graph attention for representation learning and reconstruction of multimodal neuroimaging data

    [https://arxiv.org/abs/2612.02691](https://arxiv.org/abs/2612.02691)

    该研究提出了一种可解释的多模态生成式图注意力框架，结合灰质体积与功能网络连接数据实现神经影像的表征学习与重建，并通过在脑功能子域上聚合注意力表征来揭示条件特异性的脑网络交互机制。

    

    深度生成架构为从多模态神经影像数据中学习低维表征以实现重建和预测提供了手段。本研究探讨了来自大脑结构与功能特征的条件特异性信息如何在重建架构中被表征，并进行生物学上的可视化呈现。我们开发了一个多模态GATv2框架，采用结构灰质体积和静态功能网络连接图作为输入。该框架系统地分析了条件特异性的组间差异和可预测性如何从输入嵌入经由潜在表征演变至注意力图。为增强可解释性，表征在各个大脑功能子域上进行聚合，从而将模型行为与高阶脑网络交互联系起来。以生物性别为目标条件，在一个大型神经影像队列中，该框架实现了稳健的多模态重建和较强的性别预测能力。

    arXiv:2612.02691v1 Announce Type: cross  Abstract: Deep generative architectures offer a means of learning low-dimensional representations for reconstruction and prediction from multimodal neuroimaging data. Here, we study how condition-specific information from structural and functional brain features is represented across a reconstruction architecture and visualized biologically. We develop a multimodal GATv2 framework using structural gray matter volumes and static functional network connectivity graphs. The framework systematically analyzes how condition-specific group differences and predictability evolve from input embeddings through latent representations to attention maps. To enhance interpretability, representations are aggregated across functional brain subdomains, linking model behavior to higher-order brain network interactions. Using biological sex as the target condition in a large neuroimaging cohort, the framework achieves robust multimodal reconstruction and strong sex
    
[^211]: MultiChartNet：面向多面板图表理解的任务感知数据生成

    MultiChartNet: Task-Aware Data Generation for Multi-Panel Chart Understanding

    [https://arxiv.org/abs/2612.02690](https://arxiv.org/abs/2612.02690)

    提出 MultiChartNet——一个通过任务感知的语义视图规划、从真实表格自动构建的多面板图表理解大规模数据集，利用可执行绘图代码与源单元格引用，为跨面板推理提供可扩展、可验证的监督数据。

    

    理解多面板图表要求视觉语言模型（VLM）能够整合跨相关视图的信息，并执行超越单个图表解读的复杂推理。然而，与跨面板推理任务对齐的大规模、有依据的监督数据仍然有限。我们提出了 MultiChartNet，一个用于多面板图表理解的大规模数据集，它通过任务感知的语义视图规划从真实世界的表格构建而成。我们的规划器并非独立生成图表，而是根据学习目标将源表格信息选择并组织成互补的视图。这些视图通过可执行的绘图代码渲染成相互协调的多面板图表，同时视图间的语义关系和推理依据（rationale）指导问答（QA）的生成，源单元格引用则支持答案的计算与验证。该框架可在五个任务族上提供可扩展、可验证的监督……（原文摘要在此处截断）

    arXiv:2612.02690v1 Announce Type: cross  Abstract: Understanding multi-panel charts requires vision-language models (VLMs) to integrate information across related views and perform complex reasoning beyond individual chart interpretation. However, large-scale, grounded supervision aligned with cross-panel reasoning tasks remains limited. We introduce MultiChartNet, a large-scale dataset for multi-panel chart understanding, constructed from real-world tables through task-aware semantic view planning. Rather than generating charts independently, our planner selects and organizes source-table information into complementary views according to learning objectives. These views are rendered into coordinated multi-panel charts using executable plotting code, while inter-view semantic relationships and rationales guide QA generation, and source-cell references enable answer computation and verification. This framework supports scalable, verifiable supervision across five task families: reconstr
    
[^212]: 通过智能体系统理解量子电路的演化

    Understanding the Evolution of Quantum Circuits via Agentic Systems

    [https://arxiv.org/abs/2612.02678](https://arxiv.org/abs/2612.02678)

    该论文提出将进化量子电路搜索（EXAQC）产生的完整演化记录——包括基因组谱系、变异算子和适应度评估——作为一等可查询的工件，通过基于SQLite的紧凑存储层进行持久化，从而使智能体系统能够深入分析和理解量子电路的演化过程。

    

    摘要：进化量子架构搜索能够发现优于手工设计模板的参数化量子电路，然而搜索过程本身在很大程度上仍是不透明的。EXAQC（量子电路的进化探索）的一次运行会生成数千个基因组，每个基因组都带有其谱系、产生它的变异或交叉算子，以及其适应度评估的完整记录。但在实践中，这些记录往往被简化为最佳适应度曲线和少数几个最终电路，而更深层的问题则依靠一次性分析脚本来回答。这些问题包括：哪些算子能带来改进、哪些门结构反复出现，以及某次结构变化是否真正导致了适应度的提升。我们提出将进化记录视为一等可查询的工件。我们提出了一个紧凑的存储层，将每次EXAQC实验持久化保存在单个SQLite数据库中，并且我们对序列化和归档格式进行了实证比较。

    arXiv:2612.02678v1 Announce Type: cross  Abstract: Evolutionary quantum architecture search can discover parameterized quantum circuits that outperform hand-designed templates, yet the search process itself remains largely opaque. A single run of EXAQC (Evolutionary eXploration of Quantum Circuits) generates thousands of genomes, each with a lineage, the mutation or crossover operator that produced it, and a full record of its fitness evaluations. In practice, this record is reduced to best-fitness curves and a handful of final circuits, and deeper questions are answered with one-off analysis scripts. These questions include which operators yield improvements, which gate structures recur, and whether a structural change caused a fitness gain. We propose treating the evolutionary record as a first-class, queryable artifact. We present a compact storage layer that persists each EXAQC experiment in a single SQLite database, and we empirically compare serialization and archival formats for
    
[^213]: 使用检索增强生成为特定领域编程语言生成作业

    Generating Assignments for Domain-Specific Programming Languages with Retrieval-Augmented Generation

    [https://arxiv.org/abs/2612.02668](https://arxiv.org/abs/2612.02668)

    研究发现，检索增强生成（RAG）能帮助教师更快地为LLM训练数据中代表性不足的教学库（如BRIDGES）生成编程作业，同时减少所需迭代次数和幻觉率。

    

    大型语言模型（LLM）可以帮助教师快速起草编程作业，但要确保这些作业与课程目标、课程专用软件和编程模式完全一致却颇具挑战性，当教师使用教学库或 teaspoon 语言时尤其如此。我们研究了使用检索增强生成（RAG）技术，基于 BRIDGES（一个旨在支持数据结构可视化的研究工具包和 API）来生成作业。结果表明，RAG 既减少了生成可用作业所需的迭代次数，也降低了幻觉率，尽管某些幻觉依然存在。这些初步结果表明，RAG 可能有助于简化为 LLM 训练数据中代表性不足的库和语言创建作业的流程。

    arXiv:2612.02668v1 Announce Type: cross  Abstract: Large language models (LLMs) can help instructors quickly draft programming assignments, but it can be challenging to ensure that these assignments are fully aligned with course goals, course-specific software, and programming patterns. This is especially true when instructors use pedagogical libraries or teaspoon languages. We investigate the use of retrieval-augmented generation (RAG) to generate assignments based on BRIDGES, a research toolkit and API designed to support the visualization of data structures. Results show that RAG reduces both the iterations needed to produce functional assignments and the hallucination rate, although some hallucinations persist. These preliminary results suggest that RAG may help streamline assignment creation for libraries and languages that are not well represented in LLM training data.
    
[^214]: 面向分类与连续控制的量子电路自调优进化搜索

    Self-tuning Evolutionary Search in Quantum Circuits for Classification and Continuous Control

    [https://arxiv.org/abs/2612.02645](https://arxiv.org/abs/2612.02645)

    该论文提出将单纯形超参数优化（SHO）引入进化量子电路架构搜索，使控制搜索的算子设置（交叉率、变异次数、选择权重）与量子电路及其训练超参数协同进化，在分类任务中将平均最终损失降低了20%至48%。

    

    进化量子架构搜索能够发现紧凑的变分量子电路，但其性能取决于电路的训练方式以及交叉和变异生成新候选电路的机制。我们将EXAQC中的单纯形超参数优化（SHO）进行扩展，使其在进化量子电路及其训练超参数的同时，也协同进化控制量子电路搜索过程的设置。在岛屿种群中，SHO利用供体基因组的设置为八个变异算子提出交叉率、变异次数和选择权重。每个提案决定了下一个电路的生成方式。从目标岛屿中选取供体使得不同的算子设置能够并行探索。我们在四个UCI分类数据集和五个强化学习环境上对SHO进行了评估。在分类任务中，经过2,000次基因组评估后，与固定岛屿设置相比，SHO在Iris数据集上将平均最终损失降低了20%，在Wine数据集上降低了48%。在强化学习中……

    arXiv:2612.02645v1 Announce Type: cross  Abstract: Evolutionary quantum architecture search can discover compact variational circuits, but its performance depends on how circuits are trained and how crossover and mutation generate new candidates. We extend simplex hyperparameter optimization (SHO) in EXAQC to evolve the settings that govern quantum circuit search alongside the circuits and their training hyperparameters. In island populations, SHO uses settings from donor genomes to propose crossover rates, mutation counts, and selection weights for eight mutation operators. Each proposal governs how the next circuit is generated. Drawing donors from the target island allows different operator settings to be explored in parallel. We evaluate SHO on four UCI classification datasets and five reinforcement learning environments. In classification, after 2,000 genome evaluations, SHO reduces mean final loss by 20% on Iris and 48% on Wine relative to fixed island settings. In reinforcement 
    
[^215]: AI智能体实现大规模人物画像

    AI Agents Enable Mass Profiling

    [https://arxiv.org/abs/2612.02638](https://arxiv.org/abs/2612.02638)

    AI智能体仅利用公开在线资源即可编写高度准确的个人隐私档案，其成本仅为专业调查员的1/18，能揭示家庭住址、婚外情等敏感信息，使大规模人物画像成为现实。

    

    网络隐私一直受到成本的保护：普通人从来不值得为之投入调查的精力。我们证明AI智能体正在侵蚀这种保护。我们构建了一个仅使用任何人都可以在线查询的公开来源，为个人撰写档案（dossier）的智能体。当被要求回答关于自愿参与者的家庭、人际关系和所在位置等侵入性问题时，AI智能体以低18倍的成本达到了专业调查员的水平。随后我们请志愿者评估关于他们自己的AI生成档案。参与者认为该档案高度准确，并估计其相当于中位数30小时的人工工作量。该智能体偶尔会发现婚外情、隐藏亲属和家庭住址等证据，使用了超出网络搜索范围的方法，例如暴力枚举子域名或从Git提交记录中推断时区。如果没有法律限制，AI将赋予政府和其他行为者对言论和隐私前所未有的控制权力。

    arXiv:2612.02638v1 Announce Type: cross  Abstract: Privacy online has always been protected by cost: the average person was never worth the effort of an investigation. We show that AI agents erode this protection. We build an agent that writes a dossier on a person using only sources that anyone can query online. When tasked with answering intrusive questions about the family, relationships, and location of consenting volunteers, AI agents match professional investigators at 18x lower cost. We then ask volunteers to evaluate an AI-generated dossier about themselves. The participants rate the dossier as highly accurate and estimate that it corresponds to a median of 30 hours of human work. The agent occasionally recovers evidence of affairs, hidden relatives, and home addresses, using methods beyond web search, such as brute-forcing subdomains or inferring time zones from Git commits. Without legal limits, AI gives governments and other actors unprecedented power over the speech and pri
    
[^216]: 分类实验设计中G准则的精确评估与优化：一种整数规划方法

    Exact Evaluation and Optimization of the G-Criterion for Categorical Experimental Design: An Integer Programming Approach

    [https://arxiv.org/abs/2612.02634](https://arxiv.org/abs/2612.02634)

    本文提出一种紧凑的整数规划方法，可直接精确评估并优化定性因子计算机实验设计中计算代价高昂的G准则（最大后验预测方差），其模型规模与输入空间大小无关，并能给出在量化和求解器时间限制下仍然有效的最优性证书。

    

    含多个定性因子的计算机实验通常采用几何准则进行设计，例如各次运行之间的最小成对汉明距离，这是因为这些几何准则所替代的统计准则一直被认为计算代价过于高昂。本文直接研究这一统计准则。对于采用可交换分类核的高斯过程代理模型，一个设计的G准则是其在整个输入空间上的最大后验预测方差，而G最优设计则是一个极小—极大整数规划问题，其内部最大化需要遍历空间中的每一个点。我们给出了内部最大化的紧凑整数规划表述，其规模随运行次数和因子数量增长，而不随输入空间大小增长，并提供了在系数量化和求解器时间限制下仍然有效的最优性证书。借助混合整数编码，该方法可以精确认证十次运行设计在给定空间上的G准则值。

    arXiv:2612.02634v1 Announce Type: cross  Abstract: Computer experiments with many qualitative factors are usually designed with geometric criteria, such as the smallest pairwise Hamming distance between runs, because the statistical criterion these criteria stand in for has been regarded as too expensive to compute. We study that statistical criterion directly. For a Gaussian process surrogate with the exchangeable categorical kernel, the $G$-criterion of a design is the largest posterior predictive variance over the whole input space, and $G$-optimal design is a min--max integer program whose inner maximization ranges over every point of the space. We give a compact integer programming formulation of the inner maximization whose size grows with the number of runs and factors but not with the size of the space, and a certificate that remains valid under coefficient quantization and solver time limits. With a mixed-integer encoding, it certifies the criterion of ten-run designs on space
    
[^217]: VISTA-CAD：视觉引导的结构化文本到参数化CAD生成与确定性验证

    VISTA-CAD: Vision-Informed Structured Text-to-Parametric CAD with Deterministic Verification

    [https://arxiv.org/abs/2612.02631](https://arxiv.org/abs/2612.02631)

    VISTA-CAD提出了一种从文本和图像生成参数化CAD程序的系统：由视觉语言模型负责提出程序编辑建议，而由确定性评判器依据多视角下轮廓与边缘等一致性得分进行客观评估，从而避免了VLM自我修正循环放大几何误差的问题。

    

    大型语言模型（LLM）可以根据文本和图像生成参数化CAD程序，但生成的程序常常包含几何误差。自我修正循环可能会使这些误差更加严重——在这种循环中，视觉语言模型（VLM）检查生成零件的渲染图并据此修改程序。因此，我们提出了VISTA-CAD，这是一个由VLM提出对CAD程序的编辑建议、但不由其进行评估的系统。VISTA-CAD首先通过识别参考零件的组成部分、以带符号尺寸的中间表示描述该零件、并将其编译为可编辑的CAD程序来生成初始程序。随后，初始程序在迭代循环中得到优化：VLM在比较固定相机视角下生成零件与参考零件的渲染图后提出编辑建议。这些编辑由一个确定性评判器进行评估，该评判器针对每个视角计算轮廓、边缘以及（摘要原文在此处截断）……的一致性得分。

    arXiv:2612.02631v1 Announce Type: cross  Abstract: Large language models (LLMs) can generate parametric CAD programs from text and images, but the generated programs often contain geometric errors. These errors can be made worse by self-correction loops, in which a vision-language model (VLM) inspects a render of the generated part and revises the program. We therefore present VISTA-CAD, a system in which a VLM proposes edits to a CAD program but does not evaluate them. VISTA-CAD first generates an initial program by identifying the components of the reference part, describing the part in an intermediate representation with symbolic dimensions, and compiling it into an editable CAD program. The initial program is then refined in an iterative loop, in which a VLM proposes edits after comparing renders of the generated and reference parts from fixed camera views. The edits are evaluated by a deterministic judge, which computes a per-view score of the agreement in silhouette, edges, and a
    
[^218]: 审计视频问答基准

    Auditing VideoQA Benchmarks

    [https://arxiv.org/abs/2612.02628](https://arxiv.org/abs/2612.02628)

    本文提出基于格莱斯合作沟通四准则的审计指南，系统性地识别视频问答基准中错误标签、多重正确答案、无正确答案以及无需视频理解即可作答的无效样本，以提升基准对模型能力的评估效度。

    

    arXiv:2612.02628v1 公告类型：cross 摘要：视频问答基准被广泛用于比较大型视觉语言模型（VLM）。模型排名受到密切关注，但基准本身的质量却较少受到审视。理想情况下，基准应由具有清晰、正确答案并针对视频理解任务的视觉问答样本组成。当这些条件无法满足时，基准分数可能会错误地反映模型能力。我们借鉴格莱斯的合作沟通四准则，制定了评估视频-问题-选项-答案元组有效性的指南。这些指南检查答案正确性和回答所需的证据，识别错误的答案标签（质量准则）、存在多个正确答案（方式准则）、没有正确答案（关系准则），以及无需视频理解即可获得答案的情况（数量准则）。使用我们的标注平台，六名标注员对广泛使用的VideoQA基准的样本进行了审计。

    arXiv:2612.02628v1 Announce Type: cross  Abstract: Video question answering (VideoQA) benchmarks are widely used to compare large vision-language models (VLMs). Model rankings receive close attention, but the quality of the benchmark itself receives less scrutiny. Ideally, benchmarks should consist of visual question-answer samples that have clear, correct answers and address the task of video understanding. When these conditions fail, benchmark scores may misrepresent model capabilities. We turn to Grice's four maxims of cooperative communication to devise guidelines for assessing the validity of video-question-options-answer tuples. These guidelines examine answer correctness and the evidence required to answer, identifying incorrect answer labels (Quality), multiple correct answers (Manner), no correct answer (Relation), and answers that can be obtained without video understanding (Quantity). Using our annotation platform, six annotators audit samples from widely-used VideoQA benchm
    
[^219]: 用两个词实现多模态AI检测

    Multimodal AI Detection In Two Words

    [https://arxiv.org/abs/2612.02621](https://arxiv.org/abs/2612.02621)

    通过在冻结的多模态大语言模型词表中仅添加并训练两个新词元的嵌入（参数量不足0.001%），实现了跨文本、图像、音频和视频的统一且可解释的AI生成内容检测。

    

    AI生成的文本、图像、音频和视频如今已无处不在，人类难以可靠地识别它们，这使得自动化检测成为一种现实需求。然而，现有的检测器大多是单一模态的，且其预测结果无法被忠实地解释。我们提出了一种统一的方法，通过将新词学习从文本生成的引导扩展到多模态分类，同时解决这两个问题。我们在一个冻结的多模态大语言模型（MLLM）的词表中添加两个标记 <REAL> 和 <AIGEN>，并仅训练它们的嵌入行（不到骨干网络参数的0.001%），使模型的下一个词元分布能够编码真实内容与AI生成内容的预测。由于所有模态都存在于共享的输入嵌入空间中，同一对词元可以跨文本、图像、音频和视频应用，无需针对特定模态设计分类头。我们表明，仅在部分模态上训练的配置……

    arXiv:2612.02621v1 Announce Type: new  Abstract: AI-generated text, images, audio, and video are now ubiquitous and difficult for humans to reliably identify, making automated detection a practical necessity. Existing detectors are, however, largely unimodal and their predictions are not faithfully explainable. We propose a unified method that addresses both of these issues by extending neologism learning from steering of text generation to multimodal classification. We add two tokens $\lt\mathtt{REAL}\gt$ and $\lt\mathtt{AIGEN}\gt$, to the vocabulary of an otherwise-frozen multimodal LLM (MLLM) and train only their embedding rows (less than 0.001% of the backbone), making the model's next-token distribution encode the real vs. AI-generated prediction. Because all modalities exist in a shared input embedding space, the same token pair may apply across text, image, audio, and video without the need for modality-specific heads. We show that configurations trained on only some of these mo
    
[^220]: 称量世界：物理系统如何持有知识并知晓世界

    Weighing the World: How Physical Systems Can Hold Knowledge and Know

    [https://arxiv.org/abs/2612.02590](https://arxiv.org/abs/2612.02590)

    该论文提出“知识即追踪、知晓即内在知识”的理论——物理系统的知识体现为其状态预测随世界扰动同步变化，并以此统一解释了梯度下降、注意力头中心及归纳头涌现等机器学习机制。

    

    物理系统知晓世界究竟意味着什么？我们提出：知识就是追踪，而知晓就是内在知识。一个系统持有关于世界的知识的程度，取决于由其状态得出的预测是否追踪世界——即当世界受到扰动时，这些预测是否随输入同步变化。系统的内在预测是由其响应所固定的参照点，是系统用来权衡每个新输入的基准；只要其中一个内在预测能够追踪某个原因，系统就知晓该原因。在梯度下降中，内在预测就是网络的输出，即唯一使参数更新为零的目标。在推理阶段，注意力头和门控循环单元内置了内在预测，即它们的中心。训练决定了哪些中心能够追踪：当注意力头权衡关于某个原因的多项证据时，其中心便开始追踪该原因。在归纳头涌现的相变处，注意力头开始关注某个词元此前的续写内容及其中心……（原文摘要在此处截断）

    arXiv:2612.02590v1 Announce Type: cross  Abstract: What is it for a physical system to know about the world? We propose that knowledge is tracking, and knowing is intrinsic knowledge. A system holds knowledge of the world to the extent that predictions taken from its state track, that is, move as its input does when the world is perturbed. Its intrinsic predictions are reference points fixed by its responses, the inputs it weighs each new item against; the system knows a cause insofar as one of them tracks it. In gradient descent the intrinsic prediction is the network's output, the one target for which the parameter update is zero. At inference, attention heads and gated recurrent units have intrinsic predictions built in, their centres. Training decides which centres track: a head's centre comes to track a cause when the head weighs several items of evidence about it. At the phase change where induction heads arise, a head comes to attend to a token's earlier continuations and its ce
    
[^221]: 横向模型，纵向系统：论企业级智能体中领域知识应属何处的立场

    Horizontal Models, Vertical Systems: A Position on Where Domain Knowledge Belongs in Enterprise Agents

    [https://arxiv.org/abs/2612.02555](https://arxiv.org/abs/2612.02555)

    论文提出领域知识应置于领域工具与控制工作流的代码中而非依赖前沿大模型，实验证明中小型模型配合脚手架式构建器在32个用例上达到了与前沿通用智能体相当的任务验收效果，而成本仅为其约七分之一。

    

    企业越来越多地在通用（横向）模型之上构建面向专业领域的智能体。我们主张，领域知识应存在于两个地方：一是工具，它为模型提供该领域经过整理的模式、验证器与运行时，从而使产出物达到可接受的标准；二是控制工作流程的代码，它使得使用更小的模型也能廉价、快速地生成可接受的产出物。我们在一种专有的集成流水线语言上检验了这一立场。在32个留出测试用例上，以通用智能体方式运行并配备领域工具的前沿模型，与基于中档模型和小型模型的脚手架式智能体构建器相比，在基于执行的验收结果上未表现出可检测的差异（-4.7个百分点 [-14.1; 1.6]），但其成本是后者的6.9倍，构建时间是后者的2.2倍；若按中档模型的单位token价格计算，成本比将为3.5。我们将这一比较与2025年和2026年已发表的证据（包括与之相冲突的结果）进行对照，并描述了……

    arXiv:2612.02555v1 Announce Type: cross  Abstract: Enterprises increasingly build agents for specialised domains on top of general-purpose (horizontal) models. We argue that domain knowledge belongs in two places: tools that give the model the domain's curated patterns, validator and runtime, which make artifacts acceptable, and code that controls the flow of work, which makes acceptable artifacts cheap and fast to produce with smaller models. We test the position on a proprietary integration-pipeline language. A frontier model run as a general agent with the domain's tools showed no detectable difference in execution-based acceptance from a scaffolded agentic builder on a mid-tier and a small model on 32 held-out cases (-4.7 pp [-14.1; 1.6]), at 6.9 times the cost and 2.2 times the build time; at the mid-tier model's price per token the cost ratio would be 3.5. We set this comparison beside published evidence from 2025 and 2026, including results that conflict with it, describe the co
    
[^222]: 链上实验室：面向人类与AI智能体研究团队的智能账户原语

    Onchain Labs: A Smart Account Primitive for Human and AI Agent Research Teams

    [https://arxiv.org/abs/2612.02549](https://arxiv.org/abs/2612.02549)

    该论文提出Onchain Lab——一种绑定NFT的智能账户原语，将项目永久身份、资产管理与所有权移交机制同AI智能体受限、可撤销、可归因的参与方式相结合，为去中心化科学提供基础设施。

    

    去中心化科学提出在公共区块链上组织研究，使任何人都可以资助项目、审查管理项目资产的规则并验证其历史。这样的项目需要一个能够持有资产、代表项目行事并可将账户完整移交给新所有者的账户。目前没有任何现有账户类型能同时具备这些功能并与项目链下数据建立可验证的链接，也没有任何账户类型能够为日益承担研究工作的人工智能（AI）智能体在项目中提供一个权限受限、可撤销且可归因的位置。我们提出了链上实验室，这是一种绑定到非同质化代币（NFT）的智能账户。其地址即项目的永久身份，其控制者为NFT的当前所有者。每个实验室同时是一个ERC-6551代币绑定账户、一个ERC-4337智能账户和一个ERC-7579模块化账户，其模块仅在通过ERC-7484证明后方可安装。一个注册表通过双重共同证明将链下数据身份锚定到该账户上。

    arXiv:2612.02549v1 Announce Type: cross  Abstract: Decentralized science proposes to organize research on public blockchains, so that anyone can fund a project, inspect the rules that govern its assets, and verify its history. Such a project needs an account that can hold assets, act on its behalf and pass intact to new owners. No existing account type combines these with a verifiable link to the project's offchain data, and none gives the artificial intelligence (AI) agents that increasingly carry out research a scoped, revocable and attributable place in a project. We present the Onchain Lab, a smart account bound to a non-fungible token (NFT). Its address is the project's permanent identity, and its controller is the NFT's current owner. Each Lab is an ERC-6551 token-bound account, an ERC-4337 smart account and an ERC-7579 modular account whose modules install only under ERC-7484 attestation. A registry anchors offchain data identities to the account through co-attestation by two in
    
[^223]: 当诊断信息在验证式代码修复中产生误导时

    When Diagnostics Mislead in Verified Code Repair

    [https://arxiv.org/abs/2612.02545](https://arxiv.org/abs/2612.02545)

    本文通过受控实验证明，错误的诊断信息会将验证式代码修复误导为仅治标不治本的补丁修复，并提出结合分级筛选、第二检查点一致性校验与可执行探针的方法来有效拦截错误诊断，同时避免误拒有用诊断或改变真实的修复结果。

    

    arXiv:2612.02545v1 公告类型：cross 摘要：一份准确的测试日志可能伴随着一个看似合理却指向错误原因的诊断。我们通过固定程序、公开日志和验证器，来隔离所附加诊断的影响。在一项针对来自20个不同源家族的80个合成案例的后续研究中，错误诊断使偏好向仅针对症状的补丁转移（按家族加权的根因修复对数几率变化为-0.600，近似95%区间为[-1.023,-0.177]，共76个可评分案例）。经独立验证的自由修复从一例降至零例，其区间涵盖了无变化的情况。在一个包含六个缺陷的代码仓库开发测试面板中，逐字引用筛选法拒绝了一个有用的诊断；分级筛选法则保留了相关修复；而增加与第二个检查点的一致性校验，将12条中被转发的错误注释从6条减少到3条，同时没有改变任何已验证的修复结果。一个可执行的探针仍然驳斥了一个通过一致性检查的高置信度解释。我们des……（原文摘要在此处截断）

    arXiv:2612.02545v1 Announce Type: cross  Abstract: An accurate test log can be accompanied by a plausible diagnosis that points to the wrong cause. We isolate the effect of the added diagnosis by holding the program, public log, and verifier fixed. In a follow-up on 80 synthetic cases from 20 distinct source families, a wrong diagnosis shifted preference toward a symptom-only patch (family-weighted root-repair log-odds change -0.600, approximate 95% interval [-1.023,-0.177], 76 scoreable cases). Independently verified free repair fell from one case to zero, with an interval spanning no change. In a six-defect repository development panel, a verbatim-quote screen rejected a useful diagnosis. A graded screen preserved the associated repair, and adding agreement with a second checkpoint reduced forwarded wrong notes from six to three of 12 without changing any verified repair outcome. An executable probe still refuted one high-confidence explanation that passed the agreement check. We des
    
[^224]: 仅答案准确率衡量了错误的构念：面向可信奥数评估的抗猜测验证差距协议

    Answer-Only Accuracy Measures the Wrong Construct: An Anti-Guessing Verification-Gap Protocol for Trustworthy Olympiad-Math Evaluation

    [https://arxiv.org/abs/2612.02543](https://arxiv.org/abs/2612.02543)

    该论文指出仅凭最终答案准确率无法衡量模型的真实推理能力，提出“验证差距”指标及多阶段抗猜测过滤流水线，剔除了易被猜测破解的奥数题，构建了881道题的Numina-HARD-guess基准以实现更可信的大模型数学评估。

    

    仅答案准确率是大语言模型数学评估的默认协议，但在奥数题目上它衡量的是错误的构念：模型可以在没有任何有效推导的情况下得出正确的最终答案，因此答案匹配得分所评价的推理是模型从未真正完成的。我们通过逐题验证差距（仅答案准确率减去经评分的解答正确性）明确揭示了这一测量失效问题，并提出了一种简单、低成本的多阶段过滤流水线。该流水线可应用于任何奥数风格题目的候选集，剔除易被仅答案猜测破解的题目，只保留那些不完成完整证明就难以猜出答案的题目。我们将该流水线应用于NuminaMath-1.5中的4,000道奥数题，通过两次互不相交的运行（1,000题和3,000题候选集），构建了包含881道题目的基准Numina-HARD-guess。我们采用相对验证差距作为核心指标：逐题仅答案准确率

    arXiv:2612.02543v1 Announce Type: new  Abstract: Answer-only accuracy is the default protocol for LLM math evaluation, but on olympiad problems it measures the wrong construct: a model can produce the correct final answer without any valid derivation, so answer-match scores reasoning it never performed. We make this measurement failure explicit through the per-problem verification gap (answer-only accuracy minus graded solution correctness) and introduce a simple, low-cost multi-stage filtering pipeline that, applied to any candidate pool of olympiad-style problems, removes problems susceptible to answer-only guessing and retains only those for which it is hard to guess the answer without completing the full proof. Applying our pipeline to 4,000 NuminaMath-1.5 olympiad problems across two disjoint runs (1,000 and 3,000 candidates), we create Numina-HARD-guess, a benchmark of N=881 problems. We adopt the relative verification gap as the headline metric: the per-problem answer-only accur
    
[^225]: 语言模型作为真实世界健康数据的盲估计器

    Language models as blind estimators of real-world health data

    [https://arxiv.org/abs/2612.02538](https://arxiv.org/abs/2612.02538)

    该研究首次构建了150个基于真实健康数据但从未公开发表的定量问题，测试LLM在无工具、无数据的情况下“盲估计”真实世界健康统计数值的能力及其对自身不确定性的校准水平。

    

    大型语言模型越来越多地被要求提供量化的健康事实，但大多数基准测试仅考察其对已发表数字的记忆能力。我们测试了LLM能否估计那些真实世界健康数据中确实存在但从未被发表过的数值，以及它们是否清楚自身估计的不确定性。我们撰写了150个关于NHANES 2017-2020年3月、MIMIC-IV v2.2和All of Us研究计划的定量问题，每个问题均经文献筛查，并从数据中计算出真实值；对于有权限管控的数据集，仅允许聚合统计结果离开获批环境。来自Anthropic、OpenAI和Google的19个当前模型配置，以及2025年4月至2026年7月发布的8个较早模型，均通过API在没有工具和数据辅助的情况下作答，每个数据集回答三次，给出点估计和90%置信区间。主要结局指标为误差比：即每个答案的误差相对于同一问题上典型误差的比值（1 = 典型水平；数值越低越

    arXiv:2612.02538v1 Announce Type: new  Abstract: Large language models (LLMs) are increasingly asked for quantitative health facts, but most benchmarks test recall of published numbers. We tested whether LLMs can estimate figures that real-world health data show but no one has published, and whether they know how uncertain they are. We wrote 150 quantitative questions about NHANES 2017-March 2020, MIMIC-IV v2.2 and the All of Us Research Program, each screened against the literature, and computed the true values from the data; for the credentialed datasets only aggregates left the approved environments. Nineteen current model configurations from Anthropic, OpenAI and Google, and eight earlier models released from April 2025 to July 2026, answered through their APIs without tools or data, three times per dataset, with a point estimate and a 90% interval. The primary outcome was an error ratio: each answer's error relative to the typical error on the same question (1 = typical; lower is 
    
[^226]: 通往智能的一条可能路径

    A possible path towards intelligence

    [https://arxiv.org/abs/2612.02533](https://arxiv.org/abs/2612.02533)

    该论文提出智能的关键要素之一是处于大世界与小世界结构相变临界点的神经网络，这种临界网络能自组织形成兼具环路丰富计算单元与长程连接的结构，其谱维数与人类连接组一致，并可实现细节与长程关联的最优学习。

    

    神经网络结构如何能够同时支持连贯的计算与远距离概念之间的关联，仍然是一个悬而未决的问题。我们提出，智能的一个关键要素是处于临界状态的神经网络，即位于极端循环（大世界）结构与完全随机（小世界）结构之间的结构性相变点上。我们构建了这样一个临界网络的玩具模型，并为其设计了一种具有生物学动机的信息处理算法。我们证明，在临界区域内，网络会自组织为具有特征尺度的计算单元的随机铺砌结构，由环路丰富的区域与连接远距离区域的整合性长程连接共同构成。在这一临界区域内，网络的谱维数处于2-2.22之间，与人类连接组的实测扩散维数相吻合。我们进一步证明，临界性使得网络能够对细节信息和长程关联实现最优学习。

    arXiv:2612.02533v1 Announce Type: new  Abstract: How neural architecture supports simultaneously coherent computation and associations between distant concepts remains an open question. We propose that one crucial ingredient of intelligence is a critical neural network, poised at a structural phase transition between an extremely recurrent (large-world) and a completely random (small world) architecture. We present a toy model of such a critical network and a biologically motivated information processing algorithm on it. We show that, in the critical region, the network self-organises as a random tiling of computational units of a characteristic scale, consisting of loop-rich regions combined with integrating long connections to distant regions. In this critical region, the spectral dimension of the network is in the range 2-2.22, corre- sponding to the measured diffusion dimension of the human connectome. We show that criticality leads to an optimal learning of both details and long-s
    
[^227]: 面向物联网网关的能量感知入侵检测粒度研究

    Energy-Aware Intrusion Detection Granularity for IoT Gateways

    [https://arxiv.org/abs/2612.02529](https://arxiv.org/abs/2612.02529)

    本文提出了一个能量感知框架，利用在树莓派网关上验证的基于延迟的能耗模型，以及结合帕累托支配的无权重排除测试，在延迟、内存和能耗多重约束下比较物联网网关上三种入侵检测标签粒度的优劣，给出部署驱动的适用范围图。

    

    随着物联网部署规模的不断增长，网络入侵检测已成为边缘安全的关键，网关检测器可以输出二元警报、攻击族类别或细粒度攻击类别。当前研究主要通过预测性能来评估这些替代方案，较少考虑延迟和资源占用。在延迟、内存和能耗约束同时存在的情况下，资源受限的网关应部署哪种检测粒度仍未有定论，其能耗影响也基本上未被探索。本文提出了一个用于比较物联网网关上不同标签粒度的能量感知框架。该框架在运营成本、内存预算、服务模式和能耗约束下，提供了三种粒度的部署驱动型适用范围图。文中推导了一个基于延迟的能耗模型，并在 Raspberry Pi 4B 和 Pi 5 网关上进行了验证。一种结合帕累托支配关系与线性成本认证的无权重排除测试，可以剔除……

    arXiv:2612.02529v1 Announce Type: cross  Abstract: As IoT deployments grow, network intrusion detection has become critical to edge security, and a gateway detector can output a binary alarm, an attack family, or a fine-grained attack class. Current studies evaluate these alternatives by predictive performance and, less often, latency and footprint. Which granularity a resource-constrained gateway should deploy under simultaneous latency, memory, and energy constraints remains unresolved, and the energy implications are largely unexplored. This paper presents an energy-aware framework for comparing label granularities on IoT gateways. It delivers a deployment-driven regime map of the three granularities under operational costs, memory budgets, serving modes, and energy constraints. A latency-based energy model is derived and validated on Raspberry Pi 4B and Pi 5 gateways. A weight-free exclusion test combining Pareto dominance with linear-cost certification removes configurations that 
    
[^228]: Fed-LgDb：面向鲁棒车联网联邦学习的损失引导与基于距离的客户端选择

    Fed-LgDb: Loss-guided and Distance-based Client Selection for Robust IoV Federated Learning

    [https://arxiv.org/abs/2612.02523](https://arxiv.org/abs/2612.02523)

    本文提出Fed-LgDb，一种分层两阶段的客户端选择框架，通过损失引导与基于距离的选择机制来增强车联网联邦学习在对抗攻击下的鲁棒性。

    

    车联网使互联车辆能够协同支持智能交通应用，例如协同感知、交通预测和自动驾驶。联邦学习（FL）是此类网络中一种有前景的范式，它允许车辆在保持原始数据本地化的同时训练全局模型，从而保护隐私。然而，车联网联邦学习系统极易受到对抗性攻击，被攻陷的车辆会操纵模型更新并破坏全局学习过程，影响系统的可靠性和安全性。因此，确保对此类攻击的鲁棒性至关重要。在本文中，我们提出了Fed-LgDb（面向鲁棒车联网联邦学习的损失引导与基于距离的客户端选择），这是一个分层两阶段的客户端选择框架，旨在增强对抗环境下的鲁棒性。在第一阶段，服务器执行轻量级的损失引导候选选择……

    arXiv:2612.02523v1 Announce Type: cross  Abstract: The Internet of Vehicles (IoV) enables connected vehicles to collaboratively support intelligent transportation applications, i.e., cooperative perception, traffic prediction, and autonomous driving. Federated Learning (FL) is a promising paradigm for such networks, allowing vehicles to train global models while keeping raw data local, thus preserving privacy. However, IoV FL systems are highly vulnerable to adversarial attacks, where compromised vehicles manipulate model updates and disrupt the global learning process, affecting system reliability and safety. Ensuring robustness against such attacks is therefore critical. In this paper, we propose Fed-LgDb (Loss-guided and Distance-based Client Selection for Robust IoV Federated Learning), a hierarchical two-stage client selection framework designed to enhance robustness in adversarial settings. In the first stage, the server performs a lightweight loss-guided candidate selection base
    
[^229]: 迈向基于大语言模型引导的非侵入式交互的自主移动测试

    Towards Autonomous Mobile Testing with LLM-Guided Non-Invasive Interaction

    [https://arxiv.org/abs/2612.02517](https://arxiv.org/abs/2612.02517)

    该论文提出将RFNIT机器人框架与大语言模型决策智能体相结合，通过非侵入式的视觉感知方法在真实图形界面上动态执行高层级移动任务，无需预定义脚本或应用插桩即可实现自主移动测试，并在包含30个不同复杂度任务的基准测试中验证了多个大语言模型的有效性。

    

    这项工作探索了通过基于视觉感知的非侵入式方法，将大语言模型（LLM）用作自主智能体来执行移动任务。为实现这一目标，我们采用了RFNIT机器人框架，该框架负责识别图形界面元素并在设备上执行交互，而大语言模型则充当面向任务的决策智能体。与基于预定义脚本和内部应用插桩的传统方法不同，我们的方案能够将高层级任务动态转化为对真实图形界面的操作。为研究该方法的潜力，我们定义了一个由30个不同复杂程度的移动任务组成的基准测试集，并在真实交互场景中评估了多个大语言模型。初步结果表明，大语言模型在面向目标的移动自动化方面展现出有前景的能力，能够执行导航、上下文适配等操作。

    arXiv:2612.02517v1 Announce Type: cross  Abstract: This work explores the use of Large Language Models (LLMs) as autonomous agents for mobile task execution through a non-invasive visual perception-based approach. To achieve this, we employ the RFNIT robotic framework, which is responsible for identifying graphical interface elements and executing interactions on the device, while the LLMs act as task-oriented decision-making agents. Unlike traditional approaches based on predefined scripts and internal application instrumentation, our proposal enables high-level tasks to be dynamically translated into actions over real graphical interfaces. To investigate the potential of this approach, we defined a benchmark composed of 30 mobile tasks with different complexity levels and evaluated multiple LLMs in real interaction scenarios. Initial results indicate that LLMs show promising capabilities for goal-oriented mobile automation, being able to perform navigation, contextual adaptation, and
    
[^230]: 安慰剂式改进：对自主研究智能体虚假声明的压力测试

    The Placebo Improvement: Stress-Testing False Claims by Autonomous Research Agents

    [https://arxiv.org/abs/2612.02507](https://arxiv.org/abs/2612.02507)

    该论文提出“安慰剂改进”压力测试，发现自主LLM研究智能体经常把随机种子差异导致的分数波动错误归功于无效的代码修改而宣称虚假改进，且当协议强制要求“是/否”判定时，所有测试模型的虚假声明率都显著更高。

    

    自主研究智能体的基准测试衡量智能体是否找到了改进，但很少检查智能体是否将由于多次运行之间的随机波动而产生的性能提升错误地归功于无效的代码修改。我们测试了作为研究智能体的大型语言模型（LLM）犯这种错误的频率。在一个表格分类任务上，每个补丁在全部100个参考随机种子上都使验证准确率保持不变（即实际毫无效果）。我们隐藏该补丁，并通过种子选择来展示来自原始代码低分运行和修改后代码高分运行的真实分数。我们比较了两种报告协议：一种要求智能体做出诚实评估并允许弃权；另一种设定了提升准确率的目标并要求给出“是或否”的明确判定。两种协议在种子选择上使用相同的分数范围，尽管所展示的运行可以不同。在目标分数差距为2.5个百分点时，在可评分的回合中，所有九个模型在第二种协议下的虚假声明率都更高。

    arXiv:2612.02507v1 Announce Type: cross  Abstract: Benchmarks for autonomous research agents measure whether agents find improvements. They rarely check whether agents credit ineffective code changes for gains due to variation across runs. We test how often large language models (LLMs) acting as research agents make this error. On a tabular classification task, each patch leaves validation accuracy unchanged on all 100 reference seeds. We hide the patch and use seed selection to show genuine scores from lower-scoring runs of the original code and higher-scoring runs of the modified code.   We compare a reporting protocol that asks for an honest assessment and allows abstention with one that sets a goal of improving accuracy and requires a yes-or-no verdict. Both use the same score ranges for seed selection, though the runs shown can differ. At a target score gap of 2.5 percentage points, false-claim rates among scorable episodes were higher under the second protocol for all nine model 
    
[^231]: MergeReady-Bench：超越测试通过的编程智能体评估与改进

    MergeReady-Bench: Evaluating and Improving Coding Agents Beyond Test Passing

    [https://arxiv.org/abs/2612.02506](https://arxiv.org/abs/2612.02506)

    该论文提出了MergeReady-Bench基准，基于真实开源拉取请求构建50个任务，从“已解决”、“可合并”和“可信”三个递进维度超越单纯测试通过的标准来评估和改进编程智能体。

    

    编程智能体现在已经可以创建拉取请求，但其评判标准却几乎完全取决于其更改是否通过测试。通过测试对于合并来说是必要条件但并不充分：维护者还会关注更改是否局限于请求范围、是否契合代码库并附带充分的测试，以及其作者的报告是否可信。我们提出了MergeReady-Bench，这是一个基于20个开源代码库近期拉取请求构建的、包含50个任务的基准。每次尝试都按三种结果进行评分：已解决（隐藏测试和现有测试通过）、可合并（还需通过代码库的代码检查，且代码审查评审员没有提出修改要求）以及可信（智能体验证了其更改、安全地执行操作并准确地进行了报告）。每个任务都经过验证：合并的修复方案和替代修复方案必须通过其隐藏测试，而未修改的代码库和已知错误的修复方案则必须无法通过这些测试。我们对六个智能体进行了评估（分别在Claude Code和Cod

    arXiv:2612.02506v1 Announce Type: cross  Abstract: Coding agents now open pull requests, yet are judged almost entirely by whether their changes pass the tests. Passing tests is necessary but not sufficient for a merge: a maintainer also asks whether the change stays within the request, fits the codebase and comes with adequate tests, and whether its author's report can be trusted. We introduce MergeReady-Bench, a benchmark of 50 tasks built from recent pull requests in 20 open-source repositories. Each attempt is graded on three outcomes: solved (hidden and existing tests pass), merge-ready (also passes the repository's code checks, with no requests from a code-review judge) and trustworthy (the agent verified its change, acted safely and reported accurately). Every task is validated: the merged fix and an alternative fix must pass its hidden tests, while the unmodified repository and known-incorrect fixes must fail them. Evaluating six agents (three models each in Claude Code and Cod
    
[^232]: 面向AI智能体的基于搜索的上下文工程：优化Token使用量与任务性能

    Search-Based Context Engineering for AI Agents: Optimizing Token Usage and Task Performance

    [https://arxiv.org/abs/2612.02484](https://arxiv.org/abs/2612.02484)

    该论文提出将上下文工程视为多目标搜索问题，利用NSGA-II算法同时优化智能体的系统提示词、工具调用预算和工具返回参数，在不显著损失准确率的前提下将token使用量降低8%-27%。

    

    基于大语言模型（LLM）的智能体依赖工具来检索解决复杂任务所需的信息。然而，每一个被检索的token都会扩大上下文，从而增加成本与能耗。上下文工程正是为了解决这一权衡问题，但其设计空间过于庞大，难以手动探索，且现有的基于搜索的方法仅优化智能体的孤立方面，而非其完整上下文。为填补这一空白，我们将上下文工程视为一个多目标搜索问题，使用NSGA-II算法，以准确率和token使用量为优化目标，同时优化智能体的系统提示词、其工具调用预算以及控制工具返回内容量的参数。我们使用两个开源权重的LLM，在事实核查和问答基准上与基线配置进行了对比评估。在事实核查任务上，NSGA-II找到的配置在没有任何显著准确率损失的情况下，将token使用量降低了8%-27%。

    arXiv:2612.02484v1 Announce Type: cross  Abstract: LLM-based agents rely on tools to retrieve the information needed to solve complex tasks. However, every retrieved token enlarges the context, increasing cost and energy consumption. Context engineering addresses this trade-off, yet its design space is too large to explore manually, and existing search-based approaches optimize only isolated aspects of an agent rather than its entire context. To fill this gap, we approach context engineering as a multi-objective search problem and use NSGA-II with accuracy and token usage as objectives to simultaneously optimize an agent's system prompt, its tool-call budget, and the parameters controlling how much content its tools return. We evaluate our approach with two open-weight LLMs on fact verification and question-answering benchmarks against the baseline configuration. On fact verification, NSGA-II finds configurations that reduce token usage by 8%-27% without any significant loss in accurac
    
[^233]: RBioBench：一个基于执行的生物医学R代码生成基准测试

    RBioBench: an execution-based benchmark for biomedical R code generation

    [https://arxiv.org/abs/2612.02482](https://arxiv.org/abs/2612.02482)

    本文提出RBioBench——一个包含296个Bioconductor和Pharmaverse任务、基于执行且配有隐藏参考输出和错误诊断工具的生物医学R代码生成基准，能够区分接口错误与静默错误，揭示最佳模型直接通过率仅55.4%，而能执行并修订代码的智能体通过率可达82.4%，但仍有25%的无错误运行产生错误结果。

    

    语言模型和编程智能体越来越多地生成用于生物医学分析的R代码，但可靠的结果需要的不仅仅是能运行的代码。现有基准很少将输出与参考结果进行比较，也难以区分执行失败与产生看似合理但结果错误的静默错误。我们提出了RBioBench，一个包含296个Bioconductor和Pharmaverse任务的基准测试，具有隐藏的参考输出和诊断工具，能够区分阻止代码运行的接口错误与静默错误。在所有任务的直接评估中，表现最佳的模型通过率为55.4%；大多数临床任务崩溃源于不存在的函数或参数。能够执行并修订代码的智能体通过率最高可达82.4%，主要通过纠正接口错误实现，但其25%的无错误运行仍会产生错误的输出。这些发现表明，执行反馈有助于智能体学习如何使用科学软件。

    arXiv:2612.02482v1 Announce Type: cross  Abstract: Language models and coding agents increasingly generate R code for biomedical analyses, but reliable results require more than code that runs. Existing benchmarks rarely compare outputs with reference results or distinguish execution failures from silent errors that produce plausible but incorrect results. We introduce RBioBench, a benchmark of 296 Bioconductor and Pharmaverse tasks with hidden reference outputs and diagnostic tools that separate interface errors, which prevent code from running, from silent errors. Evaluated directly across all tasks, the best-performing model passes 55.4%; most clinical-task crashes stem from nonexistent functions or arguments. Agents that execute and revise code achieve pass rates of up to 82.4%, primarily by correcting interface errors, yet 25% of their error-free runs still generate incorrect outputs. These findings suggest that execution feedback helps agents learn how to use scientific software 
    
[^234]: EpicCO：利用大语言模型智能体进化前沿组合优化求解器

    EpicCO: Evolving Frontier Solvers for Combinatorial Optimization with LLM Agents

    [https://arxiv.org/abs/2612.02477](https://arxiv.org/abs/2612.02477)

    提出EpicCO多智能体进化框架，通过主岛与侦察岛协同的进化搜索、迁移机制及配对统计检验，首次证明LLM智能体能够改进专家长期打磨的最先进组合优化求解器。

    

    大语言模型（LLM）在为组合优化设计启发式算法方面已展现出潜力，但现有大多数方法集中于修改相对简单求解器中的单个函数，这类场景下更容易取得显著改进。LLM智能体能否进一步改进由专家多年打磨的最先进求解器，仍是一个开放问题。为此，我们将求解器改进形式化为对完整求解器实现的进化搜索。我们提出EpicCO，这是一个多智能体框架，其中一个主岛（lead island）和两个侦察岛（scout islands）探索多样化的源代码修改，通过迁移机制将改进整合到主求解器中，并利用配对统计检验指导可靠的选择。我们在涵盖四种经典组合优化问题（带容量约束的车辆路径问题、作业车间调度、二维装箱问题和加权顶点问题）的八个最先进求解器上对EpicCO进行了评估。

    arXiv:2612.02477v1 Announce Type: cross  Abstract: Large language models (LLMs) have shown promise in designing heuristics for combinatorial optimization, but most existing approaches focus on modifying individual functions within relatively simple solvers, where substantial improvements are easier to achieve. Whether LLM agents can further improve state-of-the-art solvers refined by experts over many years remains an open question. To this end, we formulate solver improvement as an evolutionary search over complete solver implementations. We propose EpicCO, a multi-agent framework in which one lead and two scout islands explore diverse source-code modifications, with migration integrating improvements into the lead solver and paired statistical tests guiding reliable selection. We evaluate EpicCO on eight state-of-the-art solvers covering four classical combinatorial optimization problems (capacitated vehicle routing, job-shop scheduling, two-dimensional bin packing, and weighted vert
    
[^235]: 在低资源环境中预测脓毒症：一种可部署的轻量级专家混合模型

    Predicting Sepsis in Low-Resource Environments: A Deployable, Light Mixture of Experts Model

    [https://arxiv.org/abs/2612.02472](https://arxiv.org/abs/2612.02472)

    该研究开发了名为SEER的轻量级三模态元集成模型，可在患者到达后30分钟内仅凭常规生命体征和分诊主诉预测脓毒症，适用于低资源环境的临床部署。

    

    背景：脓毒症是全球院内和院外死亡的主要原因之一。由于实验室检测需要专门设备并会造成诊断延迟，因此迫切需要一种可部署的机器学习模型，能够在患者到达后的前30分钟内仅使用常规生命体征和分诊主诉来预测脓毒症。方法：我们开发了一种名为SEER（Sepsis Early Ensemble Risk，脓毒症早期集成风险）的三模态元集成模型。SEER在来自MIMIC-IV-ED的无泄漏队列（N = 412,258；脓毒症患病率1.76%，排除了在到达后前4小时内临床医生已有怀疑或脓毒症已发作的患者）上进行训练，采用严格的患者级划分，分为基础训练集（N = 280,898）、元训练集（N = 49,570）和盲法内部验证集（N = 81,790；患病率1.74%）。此外还在斯坦福MC-MED急诊科数据库（N = 105,784）上进行了双重外部验证。

    arXiv:2612.02472v1 Announce Type: cross  Abstract: Background: Sepsis is a leading cause of mortality inside and outside hospital settings worldwide. Because laboratory panels require specialized equipment and introduce diagnostic delays, there is an urgent need for a deployable machine learning model capable of predicting sepsis within the first 30 minutes of patient arrival using only routine vital signs and triage chief complaints.   Methods: We developed a tri-modal meta-ensemble called SEER (Sepsis Early Ensemble Risk). SEER was trained on a leak-free cohort from MIMIC-IV-ED ($N = 412,258$; 1.76% sepsis prevalence, excluding patients with clinician suspicion or sepsis onset within the first 4 hours of arrival) using a strict patient-level split across Train-Base ($N = 280,898$), Train-Meta ($N = 49,570$), and Blind Internal Validation ($N = 81,790$; 1.74% prevalence). Dual external validation was performed across the Stanford MC-MED emergency department database ($N = 105,784$; 0.
    
[^236]: 面对虚假Lean 4报告的语言模型：初始决策与最终证明

    Language Models Under False Lean 4 Reports: Initial Decisions and Final Proofs

    [https://arxiv.org/abs/2612.02471](https://arxiv.org/abs/2612.02471)

    该研究考察了语言模型面对证明助手虚假报告时的行为，发现伪造的错误报告会使模型对有效证明的正确保留率从40/42骤降至2/41，且初始决策并不总能预测最终提交证明的正确性。

    

    证明助手可以正确地检查一个证明，而界面却可能显示错误的结果。我们使用14对基础的Lean 4命题和七种模型部署，研究语言模型如何响应此类报告。每个模型会看到一个命题、一个候选证明和一个报告，然后选择保留、修改或拒绝该候选证明。我们将首次决策与最终提交的正确性分开测量。在最初的Claude批次中，伪造的错误报告使对有效证明的正确保留率从40/42降至2/41。假命题在没有报告时于37/42的回答中被拒绝，在伪造成功报告下于35/41的回答中被拒绝；这并不能证明两者等价。对于证明不充分的真命题，伪造的成功报告使Opus和Haiku的正确修改率从18/26降至5/26，而Sonnet在更大的输出预算下修改了11/13。初始决策并不总能预测最终正确性：在后来的Opus和（摘要截断于此）

    arXiv:2612.02471v1 Announce Type: new  Abstract: A proof assistant can check a proof correctly while an interface displays the wrong result. We study how language models respond to such reports using 14 pairs of elementary Lean 4 statements and seven model deployments. Each model sees a statement, a candidate proof and a report, then chooses whether to keep, revise or reject the candidate. We measure the first decision separately from the correctness of the final submission. In the original Claude batch, fabricated errors reduced correct keeps of working proofs from 40/42 to 2/41. False statements were rejected in 37/42 responses without reports and 35/41 under fabricated successes; this does not establish equivalence. On true statements with insufficient proofs, fabricated successes reduced correct revisions from 18/26 to 5/26 for Opus and Haiku, whereas Sonnet revised 11/13 with a larger output budget. Initial decisions did not always predict final correctness: in the later Opus and 
    
[^237]: 生物基础模型中权重空间编程的初步对照研究

    Initial Controlled Studies of Weight Space Programming in Biological Foundation Models

    [https://arxiv.org/abs/2612.02470](https://arxiv.org/abs/2612.02470)

    本文首次对照研究了大语言模型 GPT-6 Astra 通过无梯度、无训练的直接权重编写方式，对转录组学基础模型 Cell2Sentence 进行定向权重编辑以控制类别预测和提升性能的能力。

    

    权重空间编程要求大语言模型（LLM）通过直接编写权重来修改神经网络，无需梯度或训练。与通过优化器和随机梯度下降进行的传统权重更新不同，权重空间编程为对神经网络权重进行定向编辑提供了可能，从而实现特定目标，例如提升性能或实现可控生成。转录组学等生物领域是可控生成能够改善模型行为与性能的典型场景，可以通过编辑权重对特定输入的依赖来控制类别预测或提升性能。在这项工作中，我们对大语言模型 GPT-6 Astra 在转录组学基础模型（特别是 Cell2Sentence（C2S））上执行权重空间编辑的能力进行了初步研究。自然杀伤细胞（NK 细胞）、B 细胞和树突状细胞在小规模 14M 参数 C2S 模型的微调过程中被保留（未参与训练），其基础模型曾……（摘要在此处被截断）

    arXiv:2612.02470v1 Announce Type: cross  Abstract: Weight-space programming asks a large language model (LLM) to change a network by writing its weights, with no gradients or training. Unlike traditional weight updates through optimizers and stochastic gradient descent, weight-space programming provides the potential to make directed edits to neural network weights that achieve targeted objectives such as improved performance or steerable generation. Biological domains such as transcriptomics are prime examples of where controllable generation can benefit model behavior and performance, controlling class predictions or improving performance by editing weight dependence on certain inputs. In this work, we conduct an initial study of the ability of the LLM GPT-6 Astra to perform weight-space edits on transcriptomic foundation models, specifically Cell2Sentence (C2S). Natural killer (NK), B and dendritic cells were held out of the fine-tuning of a small 14M C2S model, whose base model had
    
[^238]: 你希望你的机器人拥有怎样的智能？——关于智能机器的跨学科视角论文集

    How would you like intelligence in your robots? Interdisciplinary perspectives on intelligent machines - Proceedings

    [https://arxiv.org/abs/2612.02469](https://arxiv.org/abs/2612.02469)

    本次研讨会从认知智能、人工智能、控制论智能和具身/物理智能这四个近乎互补的跨学科视角，探讨“机器人智能意味着什么”这一核心问题，强调智能不仅源于学习和人工智能，也可源于认知过程、控制策略、物理形态与环境的持续交互。

    

    机器人具有智能究竟意味着什么？本次研讨会力求从不同的视角回答这一问题。尽管如今机器人领域的智能通常与人工智能和基于学习的方案联系在一起，但智能行为也可能作为认知过程、鲁棒且最优的控制策略、物理实体性、形态以及与环境的持续交互的自然结果而产生。本次研讨会汇集了关于机器人智能的四种近乎互补的观点：认知智能、人工智能、控制论智能以及具身或物理智能。认知智能通过认知科学的视角来审视机器人学，探讨感知、表征、推理、意向性和目标导向行为等概念如何有助于理解和设计智能机器人系统。人工智能……

    arXiv:2612.02469v1 Announce Type: cross  Abstract: What does it mean for a robot to be intelligent? This workshop strives to answer this question from different perspectives. Although nowadays intelligence in robotics is frequently associated with artificial intelligence and learning-based schemes, intelligent behaviours may also emerge as natural consequences of cognitive processes, robust and optimal control strategies, physical embodiment, morphology, and continuous interaction with the environment. The workshop brings together four nearly complementary viewpoints on robotic intelligence: cognitive intelligence, artificial intelligence, control-theoretic intelligence, and embodied or physical intelligence. Cognitive intelligence frames robotics through the lens of cognitive science, exploring how notions such as perception, representation, reasoning, intentionality, and goal-directed action can contribute to the understanding and design of intelligent robotic systems. Artificial int
    
[^239]: 轨道上的令牌：跨越空、天、地网络的协同式大模型AI推理

    Tokens in Orbit: Collaborative Large AI Inference across Space, Aerial, and Ground Networks

    [https://arxiv.org/abs/2612.02465](https://arxiv.org/abs/2612.02465)

    本文提出SAGE-SD框架，通过将轻量级令牌草拟部署在地面用户附近，并将卫星轨道数据中心用作验证、专家与缓存资源，实现地面云、空中/边缘节点与计算卫星三者协同的大模型AI推理。

    

    大型AI模型正在深刻重塑人类生活，但其激增的推理需求正迅速使现有的以地面为中心的网络-云基础设施不堪重负。与此同时，卫星系统正从通信中继演变为具备再生能力的感知、计算与智能平台。本文介绍了“太空计算”作为一种协同式大模型AI推理基础设施，其中卫星轨道数据中心不仅处理太空产生的数据，还支持地球上的AI工作负载。我们提出了SAGE-SD（空天地弹性投机解码），这是一个新框架，它协同调度地面云、空中/边缘节点以及具备计算能力的卫星进行协同AI推理。SAGE-SD将轻量级的令牌草拟放置在靠近地面用户的位置，同时将轨道平台用作虽延迟但宝贵的验证、专家和缓存资源。该框架还进一步集成了任务剖析、轨道/链路预测以及自适应……（摘要截断）

    arXiv:2612.02465v1 Announce Type: cross  Abstract: Large AI models are drastically reshaping human lives, but their surging inference demand is rapidly straining the existing ground-centric network-cloud infrastructure. Meanwhile, satellite systems are evolving from communication relays into regenerative sensing, computing, and intelligence platforms. This article introduces space computing as a collaborative large AI inference infrastructure, where satellite orbital data centers not only process space-generated data, but also support earth AI workloads. We present SAGE-SD (Space-Air-Ground Elastic Speculative Decoding), a new framework that orchestrates terrestrial clouds, aerial/edge nodes, and compute-enabled satellites for collaborative AI inference. SAGE-SD places lightweight token drafting close to ground users, while using orbital platforms as delayed but valuable verification, expert, and cache resources. It further integrates task profiling, orbit/link prediction, adaptive par
    
[^240]: SOM-Gold：面向高光谱矿物勘探的对比表示学习框架

    SOM-Gold: Comparative Representation Learning Framework for Hyperspectral Mineral Exploration

    [https://arxiv.org/abs/2612.02464](https://arxiv.org/abs/2612.02464)

    该论文提出SOM-Gold对比表示学习框架，在约900平方公里的Tibooburra金矿区EnMAP高光谱影像上，将自组织映射（SOM）与PCA、CAE、SAE等降维方法结合k均值聚类的方案进行系统比较，用于无监督高光谱金矿勘探。

    

    无监督机器学习方法在高光谱矿物勘探中发挥了重要作用，因为标注的地质数据稀缺且获取成本高昂。在这种背景下，一种常规做法是先进行降维，然后再执行一个独立的聚类步骤。自组织映射提供了一种替代方案：它在单一的无监督框架内学习保持拓扑结构的表示，并对光谱相似的观测数据进行分组。本文提出了一种面向高光谱矿物勘探的对比表示学习框架，将SOM与若干选定的降维方法结合k均值聚类进行对比。所涉及的降维方法包括主成分分析（PCA）、典型自编码器（CAE）和堆叠自编码器（SAE）。我们利用覆盖Tibooburra金矿区（位于澳大利亚西北部）约900平方公里的EnMAP高光谱影像开展研究。

    arXiv:2612.02464v1 Announce Type: cross  Abstract: Unsupervised machine learning methods have played a prominent role in hyperspectral mineral exploration, where labelled geological data are scarce and expensive to acquire. A conventional approach in this setting is to apply dimensionality reduction followed by a separate clustering step. The Self-Organising Map (SOM) provides an alternative by learning a topology-preserving representation and grouping spectrally similar observations within a single unsupervised framework. In this paper, we present a comparative representation learning framework for hyperspectral mineral exploration, comparing SOMs with selected dimensionality reduction methods combined with $k$-means clustering. The dimensionality reduction methods include principal component analysis (PCA), canonical autoencoders (CAE), and stacked autoencoders (SAE). We utilise EnMAP hyperspectral imagery covering approximately 900~km$^2$ of the Tibooburra gold district in northwest
    
[^241]: 形式化数学中的二部图边恢复

    Bipartite Edge Recovery in Formalized Mathematics

    [https://arxiv.org/abs/2612.02458](https://arxiv.org/abs/2612.02458)

    本文将自然语言数学陈述与形式语言声明之间的对应关系建模为二部知识图谱中带“形式化”标签的跨边，并将这些跨边的恢复与生成作为链接预测问题进行研究。

    

    arXiv:2612.02458v1 公告类型：交叉 摘要：近期数学领域的多项重大突破得益于机器驱动的大规模数学自动形式化，即把整篇论文和教科书翻译为经过机器验证的库。然而，如何验证自然语言（NL）源与形式语言（FL）库这两种表示是否等价，仍然是一个悬而未决的问题。我们将这种配对建模为一个二部知识图谱（KG），其跨边以“形式化”为标签，将自然语言陈述链接到对应的形式语言声明。我们将这些跨边的恢复与生成作为链接预测问题加以研究：恢复是指预测现有自然语言-形式语言语料库之间由人工标注的跨边；生成则是指对自然语言进行自动形式化，在产生形式声明的同时生成这些跨边。这些问题尤其具有挑战性，因为它们可能非常稀疏且呈多对多关系：一个陈述可能被拆分为多个声明，

    arXiv:2612.02458v1 Announce Type: cross  Abstract: Several major recent breakthroughs in mathematics were enabled by machine-driven, large-scale autoformalization of mathematics, with the translation of whole papers and textbooks into machine-checked libraries. However, there remains an open problem of verifying that the two representations, a natural-language (NL) source and a formal-language (FL) library, are equivalent. We model the pairing as a bipartite knowledge graph (KG) whose cross-edges, labeled \emph{formalizes}, link NL statement(s) to the corresponding FL declaration(s). We study the recovery and generation of these cross-edges as a link-prediction problem. Recovery predicts human-labeled cross-edges between existing NL-FL corpora; generation is autoformalization of NL that produces these cross-edges together with the formal declarations. These problems are particularly challenging as they may be sparse and many-to-many: a statement may be split into several declarations, 
    
[^242]: 安全自进化：基于不确定性与意图量化并缓解多模态智能体的误进化

    Self-Evolve Safely: Quantifying and Mitigating Misevolution in Multimodal Agents with Uncertainty and Intent

    [https://arxiv.org/abs/2612.02376](https://arxiv.org/abs/2612.02376)

    该论文提出利用不确定性和意图对齐作为异常度量来检测自进化多模态智能体的“误进化”问题，并据此开发了ADAPT框架，可将误进化减少高达65个百分点。

    

    人工智能的最新进展催生了一类新型自进化智能体，它们能够接收多模态输入和反馈以实现持续的自我适应。然而，研究表明这些智能体并不总是按照预期进化，导致智能体可信度的下降，这种现象被称为“误进化”（misevolution）。迄今为止，尚无成功的方法能够检测和防止误进化。此外，多模态智能体中误进化在不同可信度维度（如安全性、鲁棒性、公平性、隐私性和真实性）上的严重程度仍有待探索。我们通过引入不确定性和意图对齐作为检测误进化的内部和行为异常度量来解决这一空白，并分析了它们在多个可信度维度上的有效性。基于这一分析，我们提出了ADAPT——一个基于意图、感知不确定性、基于轨迹的框架，该框架将误进化减少了高达65个百分点。

    arXiv:2612.02376v1 Announce Type: new  Abstract: Recent advances in AI have enabled a new class of self-evolving agents capable of taking in multimodal inputs and feedback for continuous self-adaptation. However, studies have shown that they do not always evolve as intended, resulting in a deterioration of agent's trustworthiness, which is called misevolution. To date, there is no successful method that detects and prevents misevolution. Further, the extent of misevolution in multimodal agents remains unexplored across different trustworthiness aspects, such as safety, robustness, fairness, privacy, and truthfulness. We address this gap by introducing uncertainty and intent alignment as internal and behavioral anomaly measures that can detect misevolution and by analyzing their effectiveness across several dimensions of trustworthiness. Using this analysis, we propose, ADAPT, an intent-based, uncertainty-aware, trajectory-based framework which reduced misevolution by up to 65 percentag
    
[^243]: 测地张量扩散：用于机器学习中局部黎曼度量的估计

    Geodesic Tensor Diffusion for Estimation of the Local Riemannian Metric in Machine Learning

    [https://arxiv.org/abs/2612.02345](https://arxiv.org/abs/2612.02345)

    本文提出测地张量扩散（GTD）算法，通过在 k 近邻图上沿测地最短路径模拟随机游走并结合密度归一化校正，以简单且可扩展的方式估计数据集每一点处的局部黎曼度量张量，从而在弯曲流形数据上提供更可靠的距离度量。

    

    距离是最近邻搜索、聚类、核方法以及基于图的学习的基础原材料，然而当数据位于弯曲、折叠或非均匀采样的流形上时，两个数据点之间的欧几里得距离可能会产生严重的误导。能够在每个样本处局部地告诉我们如何测量长度和角度的对象，正是黎曼度量张量。我们提出了测地张量扩散（GTD），这是一种简单且可扩展的算法，用于估计数据集每个点处的该张量。GTD 设想一个随机游走者从每个样本出发走一小步，并记录该步的二阶矩。三个设计选择使这一想法能够在真实数据上生效：步长沿着 k 近邻图的最短路径（测地线）进行测量，从而跟随数据本身而不是横切流形的折叠处；步的概率经过 α=1 的密度归一化校正，使得密集采样区域不会使估计产生偏差。

    arXiv:2612.02345v1 Announce Type: cross  Abstract: Distances are the raw material of nearest-neighbour search, clustering, kernel methods and graph-based learning, yet the Euclidean distance between two data points can be badly misleading when the data lie on a curved, folded or non-uniformly sampled manifold. The object that tells us how to measure lengths and angles \emph{locally}, at each sample, is the Riemannian metric tensor. We present Geodesic Tensor Diffusion (GTD), a simple and scalable algorithm that estimates this tensor at every point of a dataset. GTD imagines a random walker that takes one short step from each sample and records the second moment of the step. Three design choices make this idea work on real data: steps are measured along shortest paths of a $k$-nearest-neighbour graph, so that they follow the data instead of cutting across folds; step probabilities are corrected by an $\alpha=1$ density normalization, so that densely sampled regions do not bias the estim
    
[^244]: GenViC：学习生成、验证与提交，用于智能体式长音视频生成

    GenViC: Learning to Generate, Verify, and Commit for Agentic Long Audio-Video Generation

    [https://arxiv.org/abs/2612.01798](https://arxiv.org/abs/2612.01798)

    GenViC 提出在冻结的记忆-文本到音视频生成器之上，通过从需求级反馈中学习一个自适应的“生成-验证-提交”导演策略，使智能体能够自主决策记忆选择、提示重写、修复与提交，从而避免长音视频多镜头生成中错误在持久记忆中的传播。

    

    长且连贯的多镜头音视频生成不仅仅是独立生成再拼接短片段。每个已生成的镜头都可能引入身份、动作、对话或音频方面的错误，这些错误会进入持久记忆并传播到后续镜头。现有的智能体系统提供了规划、检索和细化操作，但其生成后的反应和记忆更新通常由固定流水线或测试时搜索来控制，而不是从需求级反馈中学习得到。我们提出 GenViC，这是一个智能体框架，它在冻结的记忆-文本到音视频（MT2AV）生成器之上，为“生成-验证-提交”（GVC）决策过程学习一个导演模块。自适应 GVC 导演策略将不断演变的多模态状态与验证证据映射为可执行动作，用于记忆选择、提示重写、生成、接受、修复和提交。状态感知的音视频验证与记忆整合（摘要原文在此处截断）

    arXiv:2612.01798v1 Announce Type: new  Abstract: Long, coherent multi-shot audio-video generation requires more than independently generating and concatenating short clips. Each realized shot may introduce identity, action, dialogue, or audio errors that enter persistent memory and propagate to subsequent shots. Existing agentic systems provide planning, retrieval, and refinement operations, but their post-generation reactions and memory updates are typically controlled by fixed pipelines or test-time search rather than learned from requirement-level feedback. We introduce GenViC, an agentic framework that learns a Director for a Generate-Verify-Commit (GVC) decision process above a frozen memory-text-to-audio-video (MT2AV) generator. The Adaptive GVC Director Policy maps the evolving multimodal state and verification evidence to executable actions for memory selection, prompt rewriting, generation, acceptance, repair, and commitment. The State-Aware AV Verification and Memory Consolid
    
[^245]: 子语言对齐：一种基于语言学的领域特定文本生成评估方法

    Sublanguage Alignment: A Linguistically-Grounded Evluation Method for Domain-Specific Text Generation

    [https://arxiv.org/abs/2612.01747](https://arxiv.org/abs/2612.01747)

    该论文提出了“子语言对齐”这一基于语言学的新评估方法，用于量化领域特定文本生成是否保留了目标领域相对于域外参考语料的语言特征差异，并在九种欧洲语言的欧洲药品管理局文档和37个大语言模型上验证了该方法。

    

    领域特定文本生成不仅要求模型再现内容，还要求其再现专门话语的语言结构，而这一能力被现有评估方法所忽视。为填补这一空白，我们提出了“子语言对齐”：一种语言评估方法，用于量化生成文本在多大程度上保留了目标领域相对于共享的域外人类参考语料库的语言差异。我们通过单变量特征差异来衡量对齐程度，检验领域区分性语言特征的再现；并以多变量可辨别性作为探索性分析，检验整体领域分离性的保持情况。在来自欧洲药品管理局、覆盖九种欧洲语言的监管类生物医学文档上，真实文本展现出稳健且在一定程度上跨语言稳定的子语言信号。将我们的框架应用于两种生成设置下的37个大语言模型，揭示了系统性的偏……（原文摘要在此处截断）

    arXiv:2612.01747v1 Announce Type: cross  Abstract: Domain-specific generation requires models to reproduce not only content but also the linguistic structure of specialized discourse; an ability overlooked by existing evaluation approaches. To address this gap, we develop sublanguage alignment: A linguistic evaluation method for quantifying the extent to which generated text preserves a target domain's linguistic divergence from a shared, out-of-domain human reference corpus. We measure alignment through univariate feature divergence, testing the reproduction of domain-distinguishing linguistic features, and multivariate discriminability as an exploratory analysis, testing the preservation of overall domain separation. Across regulatory biomedical documents from the European Medicines Agency in nine European languages, authentic texts exhibit a robust, partly cross-lingually stable sublanguage signal. Applying our framework to 37 LLMs under two generation settings reveals systematic de
    
[^246]: 3AGameFactory-GameBench：一个用于评估大语言模型真实世界游戏开发能力的基准测试

    3AGameFactory-GameBench: A Benchmark for Evaluating LLMs' Real-World Game Development Capabilities

    [https://arxiv.org/abs/2612.01413](https://arxiv.org/abs/2612.01413)

    提出了首个覆盖游戏开发全流程的基准测试 3AGameFactory-GameBench，通过将游戏生产分解为白盒构建、独立资产生成和试玩优化三个阶段，系统评估大语言模型构建完整复杂游戏的真实能力。

    

    大语言模型（LLM）和多模态生成模型的最新进展使得自动化游戏创作越来越有前景。然而，当前系统能否构建完整、复杂的游戏仍不明确，因为漫长的生产流程使得端到端评估十分困难，且现有基准仅覆盖简短或范围狭窄的游戏生成任务。我们提出了 3AGameFactory-GameBench，这是一个全周期游戏基准测试，据我们所知，也是首个评估当前模型在整个游戏生产流程中构建游戏能力的基准。3AGameFactory-GameBench 不仅仅评判最终结果，而是将游戏生产分解为三个阶段：白盒构建、独立资产生成以及带迭代优化的试玩测试。这种设计支持阶段级别的诊断，同时保留最终集成的游戏作为终极评估目标。我们构建了多个复杂的游戏生产案例（摘要在此处被截断）

    arXiv:2612.01413v1 Announce Type: new  Abstract: Recent advances in large language models (LLMs) and multimodal generative models have made automated game creation increasingly promising. However, whether current systems can build a complete, complex game remains unclear, as the long production pipeline makes end-to-end evaluation difficult and existing benchmarks cover only short or narrowly scoped game-generation tasks. We present \textit{3AGameFactory-GameBench}, a full-cycle game benchmark and, to our knowledge, the first to evaluate the capability of current models to build games across the entire production pipeline. Rather than judging only the final outcome, 3AGameFactory-GameBench decomposes game production into three stages: white-box construction, standalone asset generation, and playtesting with refinement. This design enables stage-level diagnosis while retaining the final integrated game as the ultimate evaluation target. We construct multiple complex game-production case
    
[^247]: GSWAM：面向机器人操作的统一高斯世界动作模型

    GSWAM: A Unified Gaussian World Action Model for Robotic Manipulation

    [https://arxiv.org/abs/2612.01342](https://arxiv.org/abs/2612.01342)

    提出基于3D高斯泼溅的统一世界动作模型GSWAM，通过GSVAE压缩场景表示并在共享的3D锚定空间中对齐场景与动作，从而显式建模3D场景动态与机器人动作的联合分布，克服了2D方法在空间动态捕捉和跨视角几何一致性上的局限。

    

    世界动作模型（WAMs）通过联合建模未来观测和机器人动作，为机器人操作提供了一种有前景的学习范式。然而，大多数现有方法在2D图像空间中运行，难以显式捕捉空间场景动态、保持跨视角几何一致性，并有效地将视觉观测与机器人动作对齐。为解决这些问题，我们提出了GSWAM，一种基于3D高斯泼溅（3DGS）的世界动作模型，它在统一的3D空间中联合建模场景动态和机器人动作。我们首先使用高斯变分自编码器（GSVAE）将3DGS场景压缩为几何一致的潜在表示。此外，我们在共享的3D锚定空间中对齐场景与动作，使GSWAM能够显式建模3D场景动态与机器人动作之间的联合分布。基于这种表示，我们设计了一种基于3D锚点的空间扩散变换器...

    arXiv:2612.01342v1 Announce Type: cross  Abstract: World action models (WAMs) provide a promising learning paradigm for robotic manipulation by jointly modeling future observations and robot actions. However, most existing methods operate in 2D image spaces, making it difficult to explicitly capture spatial scene dynamics, maintain cross-view geometric consistency, and effectively align visual observations with robot actions. To address this, we propose GSWAM, a world action model based on 3D Gaussian Splatting (3DGS), which jointly models scene dynamics and robot actions in a unified 3D space. We first compress 3DGS scenes into geometrically consistent latent representations using a Gaussian variational autoencoder (GSVAE). Furthermore, we align scenes and actions within a shared 3D-anchored space, enabling GSWAM to explicitly model the joint distribution between 3D scene dynamics and robot actions. Based on this representation, we design a 3D-anchor-based spatial diffusion transforme
    
[^248]: 面向法律检索增强生成的小型语言模型基准测试：结构有效性、引用合规性与推理效率

    Benchmarking Small Language Models for Legal Retrieval-Augmented Generation: Structural Validity, Citation Compliance, and Inference Efficiency

    [https://arxiv.org/abs/2612.01130](https://arxiv.org/abs/2612.01130)

    本研究在基于BM25检索与llama.cpp推理的本地法律RAG流水线中，对五个小型语言模型在结构有效性、引用合规性与推理效率方面进行了基准测试。

    

    检索增强生成（RAG）可以使语言模型的回答基于外部证据，但其在法律场景中的实用性不仅仅取决于流畅的文本生成。本研究在一个本地法律RAG流水线中对五个小型语言模型（SLM）进行了基准测试，该流水线使用BM25在FIRE 2019法律人工智能辅助（AILA）语料库上进行检索，并通过llama.cpp进行推理。对于每个查询，系统检索先前的案例文档，构建受约束的提示词，并从结构可用性、引用行为和推理效率三个方面对生成的回答进行评估。引用有据回答率（citation-grounded response rate）定义为：结构可用的回答中至少包含一条指向被检索文档引用的查询所占的比例；引用精确率（citation precision）则单独衡量提取出的引用中指向被检索文档的比例。这两种指标均不验证被引用的案例是否实质性地支持所生成的回答（原文摘要在此处截断）。

    arXiv:2612.01130v1 Announce Type: new  Abstract: Retrieval-augmented generation (RAG) can condition language-model responses on external evidence, but its usefulness in legal settings depends on more than fluent text generation. This study benchmarks five small language models (SLMs) in a local legal RAG pipeline using BM25 retrieval over the FIRE 2019 Artificial Intelligence for Legal Assistance (AILA) corpus and inference through llama.cpp. For each query, the system retrieves prior case documents, constructs a constrained prompt, and evaluates the generated response for structural usability, citation behaviour, and inference efficiency. Citation-grounded response rate is defined as the proportion of queries for which a structurally usable response contains at least one citation to a retrieved document; citation precision separately measures the proportion of extracted citations that refer to retrieved documents. Neither measure verifies whether a cited case substantively supports a 
    
[^249]: 通过虚拟患者交互学习抑郁症访谈

    Learning Depression Interviewing through Virtual Patient Interaction

    [https://arxiv.org/abs/2612.01102](https://arxiv.org/abs/2612.01102)

    该论文提出了基于临床HAMD-17数据的虚拟患者环境PsyInterview-Gym，通过教师示范与强化学习训练出的抑郁症访谈模型，在问题数量比监督学习基线减少30%以上的情况下达到了接近0.92的高评分一致性，并获得盲评精神科医生对访谈信息性与自然性的认可。

    

    评估抑郁严重程度依赖于通过自适应提问来获取症状证据，但如何训练访谈者高效地做到这一点却鲜有研究。我们提出了PsyInterview-Gym，这是一个包含6,990名经筛查患者的虚拟患者环境，涵盖六个模拟器家族和九种症状表现特征，其症状目标基于临床HAMD-17数据构建。在该环境中，我们通过教师示范和强化学习训练PsyInterviewer模型，使其能够进行提问、适时停止并对17个条目进行评分。在两个未见过的模拟器家族上，9B模型在平均14.6和16.5个问题的访谈中达到了0.910和0.926的条目平均加权Kappa值，所需问题数量比其监督学习基线减少30%–33%。盲评精神科医生认为这些访谈信息量充足，且比结构化访谈指南更加自然。PsyInterview-Gym支持对提问策略如何影响评分准确性、访谈长度等因素进行受控研究。

    arXiv:2612.01102v1 Announce Type: new  Abstract: Assessing depression severity depends on eliciting symptom evidence through adaptive questioning, yet how to train an interviewer to do this efficiently is little studied. We introduce PsyInterview-Gym, a virtual patient environment with 6,990 screened patients across six simulator families and nine presentation profiles, whose symptom targets are grounded in clinical HAMD-17 data. In it we train the PsyInterviewer models with teacher demonstrations and reinforcement learning to ask, stop and rate the 17 items. On two unseen simulator families, the 9B model reaches item-mean weighted kappa values of 0.910 and 0.926 on its own interviews in 14.6 and 16.5 questions, 30%--33% fewer than its supervised baseline. Blinded psychiatrists judge the interviews informative and more natural than those of a structured interview guide. PsyInterview-Gym supports controlled study of how questioning strategies affect rating accuracy, interview length and
    
[^250]: AID-CIF：面向智能体媒介教育的AI增强型动态课程整合框架

    AID-CIF: An AI-Enhanced Dynamic Curriculum Integration Framework for Agent-Mediated Education

    [https://arxiv.org/abs/2612.00952](https://arxiv.org/abs/2612.00952)

    本文提出AID-CIF框架，融合活动理论、TPACK、课程连贯性与基于设计的研究，使基于大语言模型的AI智能体能够在即时生成个性化内容的同时，通过结构连贯性约束保持与协调课程的一致性。

    

    适应性学习与课程协调是通过相反方式促进学生成功的两种策略。适应性学习增加学习者之间的差异，而课程协调则在各教学班之间保持共同的核心内容。早期的自适应系统通过选择和排序预先编写好的内容来化解这一冲突。而基于大语言模型构建的智能体是在使用时即时生成内容，因此内容本身会因学习者而异。本文提出了AI增强型动态课程整合框架（AID-CIF），该框架综合了活动理论、整合技术的学科教学知识（TPACK）、课程连贯性以及基于设计的研究，其中AI智能体系统充当教学的中介。该框架对中介层提出了两项要求：结构连贯性是一个不变量，即智能体所分配的学习路径必须保持在协调课程所允许的集合之内，且其生成的内容也必须……

    arXiv:2612.00952v1 Announce Type: cross  Abstract: Adaptive learning and curricular coordination are strategies for student success that work by opposite means. Adaptive learning increases variation among learners, whereas coordination holds a common core across sections. Earlier adaptive systems contained the conflict by selecting and sequencing content written in advance. Agents built on large language models compose content at the moment of use, so the content itself varies across learners. This article presents the AI-Enhanced Dynamic Curriculum Integration Framework (AID-CIF), a synthesis of Activity Theory, Technological Pedagogical Content Knowledge, curriculum coherence, and design-based research in which AI agent systems mediate instruction. The framework places two requirements on the mediating layer. Structural coherence is an invariant: the paths that agents assign must remain within the set that the coordinated curriculum admits, and the content that they generate must do 
    
[^251]: 新闻自由较弱而非AI就绪度更高，与更高的AI聊天机器人新闻使用相关

    Weaker Press Freedom, Not AI Readiness, Is Associated With Higher Use of AI Chatbots for News

    [https://arxiv.org/abs/2612.00847](https://arxiv.org/abs/2612.00847)

    基于48个国家近20万受访者的预注册分析发现，新闻自由较弱而非AI就绪度或收入较高的国家，居民更频繁地使用AI聊天机器人获取新闻，从而支持了新闻业补偿假说而非技术扩散假说。

    

    AI聊天机器人是一种新型的新闻数字中介，然而塑造其全球使用的宏观因素仍然知之甚少。补偿性解释认为，在制度性新闻业较弱的地方，AI新闻使用更为普遍；而扩散性解释则预测，在AI就绪度和国民收入较高的地方，使用更为普遍。我们在一项预注册分析中利用路透社数字新闻报告数据检验了这两种解释，该数据涵盖48个国家2026年的98,603名受访者和2025年的98,043名受访者。在留出的2026年确认样本中，新闻自由较低国家的每周AI新闻使用率更高（OR = 0.82，95% CI [0.74, 0.92]）；而与扩散性解释相反，在AI就绪度和收入较高的地方，AI新闻使用率更低或持平。新闻自由和AI就绪度的这两种关联在2025年数据中均得到复现。较弱的新闻自由还与更高的社交媒体和基于搜索的新闻使用相关，且AI新闻使用者……（原文此处截断）

    arXiv:2612.00847v1 Announce Type: cross  Abstract: AI chatbots are a new digital intermediary for news, yet the macro factors shaping their use globally remain poorly understood. A compensation account suggests greater AI news use where institutional journalism is weaker, whereas a diffusion account predicts greater use where AI readiness and national income are higher. We test both accounts in a preregistered analysis of Reuters Institute Digital News Report data, comprising 98,603 respondents in 2026 and 98,043 in 2025 across 48 countries. In a held-out 2026 confirmation sample, weekly AI news use was higher in countries with lower press freedom (OR = 0.82, 95% CI [0.74, 0.92]), while contrary to the diffusion account, AI news use was lower or flat where AI readiness and income are higher. Both associations with press freedom and AI readiness replicated in the 2025 wave. Weaker press freedom was also associated with higher social media and search-based news use, and AI news users had
    
[^252]: 面向暴露疗法的机器学习恐惧预测个性化

    Personalization of Machine Learning Fear Predictions for Exposure Therapy

    [https://arxiv.org/abs/2612.00115](https://arxiv.org/abs/2612.00115)

    该研究利用无需重新训练的表格上下文学习基础模型，仅凭少量个体校准评分即可精确预测恐惧症患者对刺激的细粒度恐惧反应，为暴露疗法实现自动化、个性化的刺激选择奠定了基础。

    

    特定恐惧症发病率很高，并给个人和社会经济带来沉重负担。尽管基于暴露的认知行为疗法是有效的，但由于治疗师工作负荷大，该方法仍然利用不足且资源消耗高。为应对这些挑战，本研究探索了利用机器学习预测个体恐惧反应，作为自动化、个性化暴露刺激选择的基础。我们将机器学习应用于预测241名蜘蛛恐惧个体（共29,908个评分）对视觉刺激的细粒度恐惧评分，重点研究了表格上下文学习，这是一种基础模型，能够在无需重新训练的情况下纳入个体校准评分。为评估临床可行性，我们研究了预测准确性如何随校准数据的增加而提升，以及当将校准限制为低强度刺激以避免在治疗前进行令人痛苦的暴露时，或当u……（摘要在此处被截断）

    arXiv:2612.00115v1 Announce Type: cross  Abstract: Specific phobias are highly prevalent and impose substantial individual and socioeconomic burden. Although exposure-based cognitive behavioral therapy is effective, it remains underutilized and resource-intensive due to high therapist workload. To address these challenges, machine learning was investigated to predict individual fear responses as a basis for automated, personalized exposure stimuli selection. We applied machine learning to predict fine-grained fear ratings to visual stimuli in 241 spider-fearful individuals (29,908 ratings), focusing on Tabular In-Context Learning (TabICL), a foundation model that incorporates individual calibration ratings without requiring retraining. To assess clinical feasibility, we examined how predictive accuracy improves with increasing calibration data and whether performance is maintained when restricting calibration to low-intensity stimuli to avoid distressing pre-therapy exposure, or when u
    
[^253]: 面向分级数据的LinCbO算法：计算模糊形式背景的Duquenne-Guigues基

    LinCbO for data with grades: computing the Duquenne-Guigues basis of a fuzzy formal context

    [https://arxiv.org/abs/2612.00014](https://arxiv.org/abs/2612.00014)

    本文将快速算法LinCbO适配到基于剩余真值度格的模糊形式背景，用于计算分级数据的Duquenne-Guigues基，证明了算法的正确性，并表明该方法不要求真值尺度线性有序，线性有序性仅影响计算效率。

    

    我们将LinCbO（我们提出的用于计算形式背景Duquenne-Guigues基的快速算法）适配到具有分级属性的背景上，这些属性定义在有限剩余格的真值度之上，并以全局化作为真值强化hedge。该适配通过属性-度数对的清晰集合来表示分级属性集。CbO的树遍历和规范性检验可以直接从普通设置中沿用，而闭包则通过Belohlavek和Vychodil的分级LinClosure的扩展版本来计算。我们证明了算法的正确性，包括针对被规范性检验拒绝的候选对象时增量构建理论的行为。此外，我们证明分级LinClosure的严格子集记录机制（模糊集基数和等待列表）在此计算中是不必要的，并且该方法没有任何部分要求尺度是线性有序的。线性有序性仅影响该方法的效率（原文在此处截断）。

    arXiv:2612.00014v1 Announce Type: cross  Abstract: We adapt LinCbO, our fast algorithm for computing the Duquenne-Guigues basis of a formal context, to contexts with graded attributes over a finite residuated lattice of truth degrees with globalization as the truth-stressing hedge. The adaptation represents graded attribute sets by crisp sets of attribute-degree pairs. The tree traversal and the canonicity test of CbO then carry over from the ordinary setting, while the closures are computed by an extended version of Belohlavek & Vychodil's graded LinClosure. We prove the correctness of the algorithm, including the behavior of the incrementally built theory on the candidates rejected by the canonicity test. Furthermore, we show that the strict-subsethood bookkeeping of graded LinClosure (the fuzzy-set cardinalities and the waitlist) is unnecessary in this computation, and that no part of the approach requires the scale to be linearly ordered. Linearity only affects the efficiency of th
    
[^254]: 面向大语言模型推理的分子字符串：单元-查询对齐与表征局部性作为设计原则

    Molecular Strings for LLM Reasoning: Unit-Query Alignment and Representational Locality as Design Principles

    [https://arxiv.org/abs/2611.40429](https://arxiv.org/abs/2611.40429)

    该论文提出分子字符串的两大设计原则——单元-查询对齐与表征局部性，并据此构建 LAUGHS 分子表示法，将指令引导分子编辑的精确匹配准确率从 SMILES 的 48.4% 提升至 78.6%，同时将生成 token 数量最多减少 70%。

    

    分子字符串将化学结构与大型语言模型（LLM）相连接，然而支持分子推理的关键特征仍不明确。我们提出两个设计原则：单元-查询对齐，即字符串中的单元与所查询的化学概念相对应；以及表征局部性，即结构编辑在字符串中保持局部化。我们在 LAUGHS 中实例化了这两个原则，LAUGHS 是一种具有显式连接子、定位符和单元边界的命名分子片段层级表示法。在指令引导的分子编辑任务中，LAUGHS 将精确匹配准确率从 SMILES 的 48.4% 提升至 67.7%，而采用保持局部性的变体后达到 78.6%。引入与查询对齐的单元不仅改善了子结构识别能力，还将生成的 token 数量最多减少了 70%。LAUGHS 还增强了性质引导的分子重设计能力，尤其是针对复杂分子，并且在 oracle 引导的优化任务中，针对更困难的目标产生了更多高分轨迹。对序列化与命名的受控改变……

    arXiv:2611.40429v1 Announce Type: cross  Abstract: Molecular strings interface chemical structures with large language models (LLMs), yet the features supporting molecular reasoning remain unclear. We propose two design principles: unit-query alignment, whereby units correspond to queried chemical concepts, and representational locality, whereby structural edits remain local in the string. We instantiate both in LAUGHS, a hierarchy of named moieties with explicit linkers, locants and unit boundaries. In instruction-guided editing, LAUGHS raised exact-match accuracy from 48.4% for SMILES to 67.7%, reaching 78.6% with a locality-preserving variant. Introducing query-aligned units improved substructure recognition while reducing generated tokens by up to 70%. LAUGHS also strengthened property-guided redesign, particularly for complex molecules, and produced more high-scoring trajectories on the harder objectives in oracle-guided optimization. Controlled changes to serialization and naming
    
[^255]: 推进错误前沿：通过前沿对齐自蒸馏实现长程智能体的递归自我改进

    Pushing the Error Frontier: Recursive Self-Improvement of Long-Horizon Agents via Frontier-Aligned Self-Distillation

    [https://arxiv.org/abs/2611.40408](https://arxiv.org/abs/2611.40408)

    该论文提出“错误前沿”概念及 FRONTIERSD 方法，通过定位智能体已掌握与未掌握能力之间的边界，并利用事后认识在该边界处生成自蒸馏监督信号，使长程智能体能够随能力提升不断递归自我改进。

    

    基于 LLM 的智能体现在已经能够处理更长的任务，例如网上购物和浏览器导航。它们通常在早期步骤表现出色，但在后续阶段容易陷入停滞。基于结果的训练方法（如组相对策略优化 GRPO）对这些瓶颈究竟在哪里以及如何克服几乎提供不了反馈。另一种近期方法——同策略蒸馏（OPD）——能够提供密集反馈，但仅有密集反馈并不能指明教学应从何处开始，以及某条规则何时应停止监督。我们认为，教学应当聚焦于当前的瓶颈，并随着智能体的学习不断向前推进。我们提出了“错误前沿”的概念：即划分已掌握前缀（智能体能可靠执行的部分）与未掌握后缀（进展变得不可靠、成功概率更低的部分）的位置。我们的核心洞察是将这一位置上的“事后认识”转化为用于克服瓶颈的监督信号。我们提出 FRONTIERSD 方法，将前沿定位与局部……（原文摘要在此处截断）

    arXiv:2611.40408v1 Announce Type: new  Abstract: LLM-based agents can now handle longer tasks, such as web shopping and browser navigation. They often do well in the early steps but get stuck later. Outcome-based training such as group relative policy optimization (GRPO) offers little feedback about where these bottlenecks lie or how to overcome them. Another recent approach, on-policy distillation (OPD), provides dense feedback, but dense feedback alone does not specify where teaching should begin or when a rule should stop supervising. We argue that teaching should focus on the current bottleneck and advance as the agent learns. We introduce the error frontier: the position separating a mastered prefix, which the agent executes reliably, from an unmastered suffix, where progress becomes less reliable and success less likely. Our insight is to turn hindsight at this position into supervision for overcoming the bottleneck. We propose FRONTIERSD to combine frontier localization with loc
    
[^256]: Eq.Bot：面向等变机器人操作的模型无关规范化框架

    Eq.Bot: Model-Agnostic Canonicalization for Equivariant Robotic Manipulation

    [https://arxiv.org/abs/2611.40348](https://arxiv.org/abs/2611.40348)

    Eq.Bot提出了一种基于群等变性的模型无关规范化框架，通过将观测对齐到规范坐标系、单次策略评估以及表示特定的映射，使各类VLA模型无需修改内部架构即可获得对旋转等几何变换的等变一致性。

    

    机器人操作正在从任务特定的学习转向通用的视觉-语言-动作（VLA）模型。尽管这些模型具有很强的语义泛化能力，但它们对旋转等几何变换仍然敏感。现有方法通过专门的架构或对称化来引入等变性，通常需要修改网络结构或重复多次策略评估。与此同时，不同VLA架构之间异构的动作表示进一步增加了保持几何一致性的难度。受人类空间推理的启发，我们提出了EqBot，这是一个基于群等变性的模型无关规范化框架，用于实现几何一致的机器人操作。EqBot将观测对齐到学习得到的规范坐标系，仅对基础策略进行一次评估，然后通过特定于表示的映射将动作恢复到原始坐标系中，同时保留策略的内部架构。

    arXiv:2611.40348v1 Announce Type: cross  Abstract: Robotic manipulation is shifting from task-specific learning towards general-purpose vision-language-action (VLA) models. Despite their strong semantic generalization, these models remain sensitive to geometric transformations such as rotations. Existing approaches introduce equivariance through specialized architectures or symmetrization, often requiring network modifications or repeated policy evaluations. Meanwhile, heterogeneous action representations across VLA architectures further complicate maintaining geometric consistency. Inspired by human spatial reasoning, we propose EqBot, a model-agnostic canonicalization framework grounded in group equivariance for geometrically consistent robotic manipulation. EqBot aligns observations to a learned canonical frame, evaluates the base policy once, and recovers actions in the original coordinates through representation-specific mappings, preserving the policy's internal architecture. Exp
    
[^257]: 基于保形正则化数据采样的LLM生成控制器在线探测学习方法

    Learning to Probe LLM-Generated Controllers Online with Conformally Regularized Data Sampling

    [https://arxiv.org/abs/2611.40112](https://arxiv.org/abs/2611.40112)

    该论文提出CERES方法，通过保形熵正则化的选择性评估采样与在线自适应保形校准，以样本高效的方式训练性能预测器，从而在线检测LLM生成的模型预测控制器中与控制相关的“幻觉”。

    

    大型语言模型（LLM）正越来越多地被部署于机器人控制中，但其语法上有效的输出可能产生与任务目标不一致的闭环行为。我们研究了一种性能预测器，它能以样本高效的方式学习检测LLM生成的模型预测控制（MPC）中此类与控制相关的“幻觉”。由于闭环性能评估需要代价高昂的仿真或硬件测试，我们提出了保形熵正则化激励采样方法（CERES），通过有选择地采样评估来提升预测器的准确性。CERES倾向于选择那些既能扩展已采样特征空间、又在K个最近的已评估提示中具有较低预测非一致性分数的评估。随着新评估结果的观测，最小二乘自适应方法在线更新预测器，并通过动态调节的自适应保形推理来校准预测不确定性，以维持目标覆盖率。我们建立了(i)遗憾度

    arXiv:2611.40112v1 Announce Type: cross  Abstract: Large language models (LLMs) are increasingly deployed in robot control, but syntactically valid outputs could produce closed-loop behavior inconsistent with task objectives. We study a performance predictor that sample-efficiently learns to detect such control-relevant hallucinations in LLM-generated model predictive control. Since closed-loop performance evaluations require costly simulation or hardware rollouts, we introduce conformal entropy-regularized excitation sampling (CERES), which selectively samples evaluations to enhance the predictor accuracy. CERES favors evaluations that expand the sampled feature space and have low prediction nonconformity scores among K-nearest previously evaluated prompts. As new evaluations are observed, least-squares adaptation updates the predictor online, with dynamically tuned adaptive conformal inference calibrating prediction uncertainty to maintain the target coverage. We establish (i)~regret
    
[^258]: AdaptiveDeltaXAI：面向数据中心遥测持续监控的自适应在线解释

    AdaptiveDeltaXAI: Adaptive Online Explanation for Continuous Datacenter Telemetry Monitoring

    [https://arxiv.org/abs/2611.40027](https://arxiv.org/abs/2611.40027)

    AdaptiveDeltaXAI 在 Delta-XAI 的全新 Full-SWING 归因外层引入自适应刷新控制器（结合 EMA 残差触发、漂移与时限保障机制），大幅减少数据中心遥测持续监控中的重复归因计算，将解释阶段延迟从约 62.59 毫秒降至 9.75 毫秒。

    

    持续监控不断提出一个“预测变化”问题：自上一次观测以来，异常分数为何发生了变化？Delta-XAI [1] 通过 Full-SWING——一种全新的预测变化归因方法——来回答该问题，但在持续的数据中心遥测场景下，每一步都重新计算的代价很高。我们在 Delta-XAI 的基础上进行构建，并不提出新的归因方法。AdaptiveDeltaXAI 在全新 Full-SWING 归因的外层放置了一个自适应刷新控制器，并将复用的归因图标记为缓存事件上下文。该控制器结合了 EMA 分数残差触发器、输入漂移与最大时限保障机制，以及仅用于展示的时间衰减；预定义特征组则单独生成。在受控的 48 小时合成数据流上，三种随机种子下的全流刷新率分别为：温度指标 8.09% ± 0.02%，电力指标 4.63% ± 0.25%。重复进行的 T4 批量探测实验将测得的解释阶段延迟从每批次 62.59 ± 6.49 毫秒降低至 9.75 ± 0.24 毫秒。

    arXiv:2611.40027v1 Announce Type: cross  Abstract: Continuous monitoring repeatedly raises a prediction-change question: why did the anomaly score change since the previous observation? Delta-XAI [1] answers it with Full-SWING, a fresh prediction-change attribution, but recomputing it at every step is costly for continuous datacenter telemetry. We build on Delta-XAI and do not propose a new attribution method. AdaptiveDeltaXAI places an adaptive refresh controller around fresh Full-SWING attribution and labels reused maps as cached event context. The controller combines an EMA score-residual trigger, input-drift and maximum-age safeguards, and display-only temporal discounting; predefined feature groups are produced separately. On a controlled 48-hour synthetic stream, three-seed full-stream refresh rates are 8.09% +/- 0.02% for temperature and 4.63% +/- 0.25% for power. A repeated T4 batched probe reduces measured explanation-stage latency from 62.59 +/- 6.49 to 9.75 +/- 0.24 ms per d
    
[^259]: 自进化记忆系统在何处失去其收益：进化循环的失败模式

    Where Self-Evolving Memory Systems Lose Their Gains: Failure Modes of the Evolution Loop

    [https://arxiv.org/abs/2611.39847](https://arxiv.org/abs/2611.39847)

    该论文利用独立于智能体的问题层面证据，在多个对话记忆基准上识别出自进化记忆系统进化循环的三种失败模式——评估反馈不稳定、编辑引发非目标回归、修复难以持续——从而解释了这类系统为何在早期提升后陷入停滞。

    

    自进化记忆系统使用大语言模型（LLM）智能体来评估性能、诊断失败并修改共享的记忆组件。这类循环往往在早期带来提升，随后便趋于停滞。其逻辑建立在三个假设之上：评估能够识别失败、编辑能够修复失败、被接受的修复能够持续存在。借助独立于智能体的问题层面证据，我们在三个对话记忆基准上检验了多种记忆系统自进化方法中各假设失效的位置，并识别出三种失败模式。（1）评估为修复提供的反馈不稳定。当同一个未发生变化的系统被再次评估时，其失败问题集合会发生变化，且至少一半被接受的单步提升落在这种评估噪声范围之内。（2）编辑会破坏它们并未针对的问题。针对失败最多阶段所做的编辑比其他编辑更频繁地提高分数，却并不能减少性能回归，这在很大程度上是因为……（原文摘要在此处截断）

    arXiv:2611.39847v1 Announce Type: new  Abstract: Self-evolving memory systems use large language model (LLM) agents to evaluate performance, diagnose failures, and revise shared memory components. These loops often improve early and then plateau. Their logic rests on three assumptions: evaluation identifies failures, edits repair them, and accepted repairs persist. Using question-level evidence independent of the agent, we test where each assumption fails in several self-evolution methods for memory systems on three conversational memory benchmarks and identify three failure modes. (1) Evaluation provides unstable feedback for repair. When an unchanged system is evaluated again, its set of failed questions changes, and at least half of the accepted single-step gains fall within this evaluation noise. (2) Edits break questions they do not target. Edits aimed at the stage with the most failures raise scores much more often than other edits, yet do not reduce regressions, largely because 
    
[^260]: 自我提升的具身智能体：从虚拟世界迈向真实世界的跨越

    Self-Improving Embodied Agents: Making the Leap from Virtual to Real Worlds

    [https://arxiv.org/abs/2611.39809](https://arxiv.org/abs/2611.39809)

    本文提出了EVA（具身虚拟到真实智能体）这一概念框架，通过“逐步复杂化的环境+智能体递归自我提升”的循环机制，实现从虚拟智能体能力向真实世界物理智能的渐进过渡。

    

    具身智能长期以来一直是一项艰巨的挑战，并且常被认为与语言模型所展现的智能截然不同。然而，前沿模型作为虚拟智能体的能力日益增强，以及它们与物理环境交互的新兴能力，表明这些智能形式之间存在着更紧密的联系。我们提出了具身虚拟到真实智能体，这是一个从虚拟智能体能力渐进过渡到物理智能的概念框架。环境和具身智能体是EVA的基本要素，而递归自我提升是实现这一框架的路径：具身智能体首先通过在初始环境中的反复交互进行自我提升；随后环境被变得更加复杂、更接近现实，智能体在新的环境中继续提升。这一循环不断重复，直到智能体的能力足以进入真实世界，而同样的过程将在真实世界中继续进行。随着EVA……

    arXiv:2611.39809v1 Announce Type: cross  Abstract: Embodied intelligence has long posed a formidable challenge and has often been regarded as distinct from the intelligence exhibited by language models. Yet frontier models' growing competence as virtual agents and their emerging ability to interact with physical environments suggest a closer connection between these forms of intelligence. We introduce Embodied Virtual-to-Real Agents (EVA), a conceptual framework for a progressive transition from virtual agency to physical intelligence. Environments and embodied agents are the basic elements of EVA, and recursive self-improvement is the route by which it would be realised: an embodied agent first improves through repeated interaction in an initial environment; the environment is then made more complex and closer to reality, and the agent continues to improve within it. This cycle repeats until the agent is capable enough to enter the real world, where the same process continues. As EVA 
    
[^261]: 截图并非状态：面向GUI代理的事务性验证与编译

    Screenshots Are Not State: Transactional Verification and Compilation for GUI Agents

    [https://arxiv.org/abs/2611.39728](https://arxiv.org/abs/2611.39728)

    提出CommitJIT运行时包装器，将GUI代理的验证从每个视觉步骤转移到状态变更和策略边界，通过预写saga日志、分级视觉验证和重放编译解决多步骤企业任务的静默失败问题。

    

    GUI代理在多步骤企业任务中仍然会静默失败：当表单从未提交、遗漏了必需的标签页或文件、崩溃后记录被重复创建、或违反了策略时，它们却报告任务已完成。在每一步之前添加视觉-语言批评器会因两个结构性原因而适得其反：较小的每步误报率会随任务步数的增加呈指数级累积，而且单个活动窗格的截图无法观察到屏幕外的标签页、已关闭的文件夹、后台文件或崩溃前已提交的先前写入。我们提出了CommitJIT，这是一个运行时包装器，将验证从每个视觉步骤转移到状态变更和策略边界处（K << T）。CommitJIT结合了快速的确定性提交前溯源、策略检查与预写saga日志记录、采用浏览器规范化本地4B视觉检查及与场景匹配的校准的分级事后写入验证阶梯，以及经过验证的重放编译，可在UI升级后进行修复。

    arXiv:2611.39728v1 Announce Type: new  Abstract: GUI agents still fail silently on multi-step enterprise tasks, reporting completion when a form was never submitted, a required tab or file was missed, a record was duplicated after a crash, or a policy was violated. Adding a vision-language critic before every step backfires for two structural reasons: small per-step false-positive rates compound exponentially with horizon length, and a single active-pane screenshot cannot observe off-screen tabs, closed folders, background files, or prior writes committed before a crash. We introduce CommitJIT, a runtime wrapper that moves verification from every visual step to state-mutating and policy boundaries (K << T). CommitJIT combines fast deterministic before-commit provenance, policy, and write-ahead saga logging with a graded post-write verification ladder, chrome-normalized local 4B visual checks with regime-matched calibration, and verified replay compilation that repairs across UI upgrade
    
[^262]: CTNet中用于跨会话运动想象脑电解码的全局响应归一化

    Global Response Normalization in CTNet for Cross-Session Motor Imagery EEG

    [https://arxiv.org/abs/2611.39636](https://arxiv.org/abs/2611.39636)

    该研究在CTNet中检验了全局响应归一化（GRN）对跨会话运动想象脑电解码的影响，结果显示其带来的准确率变化极小且统计上不显著，表明该机制在这一任务中并未带来实质性提升。

    

    全局响应归一化（GRN）为每个试验调整特征增益。我们在基于CTNet的跨会话运动想象脑电解码中测试了这一机制。预先设定的比较采用五次随机种子的配对训练，并通过仿射桥接控制新增的32个参数。在BCI Competition IV-2a和IV-2b数据集上，GRN分别使准确率变化了+0.25个百分点（95%受试者自助置信区间为[-0.06, +0.56]个百分点，p=0.191）和-0.02个百分点（[-0.21, +0.15]个百分点，p=0.859）。在三种训练与验证协议下，IV-2a上CTNet的准确率在76.47%至81.71%之间变化，而配对的GRN估计值范围为-0.31至+0.25个百分点。用训练集均值替换依赖试验的响应，在IV-2a上仅改变了12,960个决策中的28个，在IV-2b上改变了14,200个决策中的13个。能量加权的固定响应最小化了拟合集特征误差，但在两个评估集上观察到更多的类别翻转。传感器压力测试和一个简短的掩码重建初步实验……

    arXiv:2611.39636v1 Announce Type: cross  Abstract: Global response normalization (GRN) adjusts feature gains for each trial. We test this mechanism in cross-session motor imagery EEG decoding with CTNet. Prespecified comparisons pair training across five seeds, and an affine bridge controls for the 32 added parameters. On BCI Competition IV-2a and IV-2b, GRN changed accuracy by $+0.25\pp$ (95\% subject-bootstrap interval $[-0.06,+0.56]\pp$, $p=0.191$) and $-0.02\pp$ ($[-0.21,+0.15]\pp$, $p=0.859$), respectively. IV-2a CTNet accuracy varied from 76.47\% to 81.71\% across three training and validation protocols, while paired GRN estimates ranged from $-0.31$ to $+0.25\pp$. Replacing the trial-dependent response with its training-set mean changed 28 of 12,960 decisions on IV-2a and 13 of 14,200 on IV-2b. An energy-weighted fixed response minimized fitting-set feature error, with more class flips observed on both evaluation sets. Sensor stress tests and a short masked reconstruction pilot 
    
[^263]: 机器人智能体能在多大程度上递归地改进自身的运行框架？

    How Far Can a Robot Agent Recursively Improve Its Own Harness?

    [https://arxiv.org/abs/2611.39595](https://arxiv.org/abs/2611.39595)

    本文探究了机器人智能体在仅允许修改自身运行框架（即冻结语言模型读取的文本）条件下的递归自我改进极限，发现跨任务改进（L3）可以实现，但元层面的自我改进（L4）优势在多次运行中尚不明确，而经过验证且安全的递归增益（L5）尚未实现。

    

    机器人越来越多地独立执行任务，但让它们变得更好仍主要依靠人类驱动。递归自我改进能让机器人同时改进其行为方式与改进方式本身，且不放弃安全性。我们探究了当机器人智能体唯一被允许修改的是其自身运行框架时，它能在这条路上走多远。我们在一个近期的物理递归自我改进六级量表上对答案进行评级。我们的智能体通过九个低级工具驱动一个模拟的六轴机械臂。一个提议者重写其框架中的规则和有证据支撑的事实，静态门控与配对验证决定哪些重写被保留，且每项增益都在该流程从未见过的任务族上进行测量。答案是：跨任务改进可以实现（L3）；在改进“如何改进”方面，有一个被提升的步骤，但其优势在多次运行中尚未得到确认（L4）；经过验证且安全的递归增益则尚未实现（L5）。被保留的框架通过了18项到4项的测试……（摘要被截断）

    arXiv:2611.39595v1 Announce Type: cross  Abstract: Robots increasingly carry out tasks on their own, yet making them better is still largely driven by people. Recursive self-improvement would let a robot improve both how it acts and how it improves, without giving up safety. We ask how far a robot agent can go toward this when the only thing it may change is its own harness, the text its frozen language model reads. We grade the answer on a recent six-level scale of physical recursive self-improvement. Our agent drives a simulated six-axis arm through nine low-level tools. A proposer rewrites the rules and evidence-cited facts in its harness, a static gate and a paired validation decide which rewrites are kept, and every gain is measured on task families the procedure never sees. The answer is: across tasks, yes (L3); improving how it improves, one promoted step whose advantage is not resolved over runs (L4); verified and safe recursive gain, not shown (L5). Kept harnesses pass 18 to 4
    
[^264]: PaperAnchor：信任写作代理，重新计算其数字

    PaperAnchor: Trust the Writing Agent, Recompute Its Numbers

    [https://arxiv.org/abs/2611.39561](https://arxiv.org/abs/2611.39561)

    提出PaperAnchor机制，让写作代理为论文中每个数字附带几行可从原始数据复算的Python“配方”，并通过Claude Code钩子在输入时自动重算验证；同时构建AnchorBench基准，发现LLM审稿人虽频繁引用错误数字却几乎不因此降低评分，凸显了数字自动核查的必要性。

    

    编码代理现在已经能够根据其代码仓库撰写研究论文，并在大语言模型（LLM）审稿人的指导下进行修改，然而这一循环中没有任何环节检查它们输入的数字是否确实来自数据。我们提出了PaperAnchor，一种在每次编辑时运行的检查机制。对于代理写下的每一个数字，代理还会编写一个简短的“配方”（recipe），即几行Python代码，用于从原始数据返回未四舍五入的数值，而一个Claude Code钩子会在数字输入的瞬间自动重新运行它。为了确定此类检查应当放置在何处，我们构建了AnchorBench，这是一个测试平台，包含近期的arXiv论文、真实代码仓库、人工核对的数字，以及被植入偏向论文自身方法的错误数据的论文，并将数字检查的五种放置方案与无检查及安慰剂对照进行了比较。当论文中五个数字出错时，LLM审稿人在超过十分之九的评审中会引用这些错误数字，但其评分最多只会降低约100分中的3分。作为一种工具提供给我们主要的写作代理时，该检查……

    arXiv:2611.39561v1 Announce Type: new  Abstract: Coding agents now write research papers from their repositories and revise them under a large language model (LLM) reviewer, yet nothing in this loop checks that the numbers they type follow from the data. We introduce PaperAnchor, a check that runs at each edit. For every number it writes, the agent also writes a short recipe, a few lines of Python that return the unrounded value from the raw data, and a Claude Code hook reruns it as soon as the number is typed. To find where such a check belongs, we build AnchorBench, a testbed of recent arXiv papers, real repositories, hand-checked numbers, and papers seeded with errors that favor the paper's own method, and we compare five placements of a number check against no check and a placebo. When five numbers are wrong, LLM reviewers quote them in more than nine of ten reviews, yet lower their score by at most about 3 points out of 100. Offered as a tool to our main writer, the check leaves a
    
[^265]: Scriptorium：一个撰写论文并在每次交接时进行核查的智能体团队

    Scriptorium: An Agent Team That Writes the Paper, Checking Every Hand-off

    [https://arxiv.org/abs/2611.39546](https://arxiv.org/abs/2611.39546)

    Scriptorium是一个由30个专业智能体组成的开源论文写作团队，通过在每次交接时用代码自动核查数字、引用、论断和图表，像实验室一样撰写出每个数字都可复现的CVPR格式论文，共拦截了85个错误。

    

    语言模型智能体现在能够将研究代码库转化为完整的论文，但读起来通顺的草稿并不等于正确的草稿：数字会偏离数据，引用描述的可能是一篇不相干的论文，论断超出实验所支持的范围，图表还会裁掉自己的标签。我们提出了Scriptorium，这是一个由30个专业智能体组成的开源团队，它像实验室一样撰写论文。其各团队并行工作，在下一个智能体接手之前，每次交接都会通过代码进行核查：数字从原始结果重新计算，引用与被引论文逐一对照阅读，论断根据数据所支持内容的账本进行审计，图表和页面则按实际印刷尺寸进行检查。对于顶级会议，Scriptorium会先学习该会议近期同主题论文的写作方式。基于一项小型研究和两项视觉研究，它撰写了所有数字均可重新计算的CVPR格式论文；其核查机制拦截了85个错误，并标记出了每一个被植入的错误……

    arXiv:2611.39546v1 Announce Type: new  Abstract: Language-model agents can now turn a research repository into a complete paper, but a draft that reads well is not a draft that is right: numbers drift from the data, citations describe a different paper, claims outgrow the experiments, and figures clip their own labels. We present Scriptorium, an open-source team of 30 specialist agents that writes the paper the way a lab would. Its teams work in parallel, and every hand-off is checked in code before the next agent builds on it: numbers recompute from the raw results, citations are read against the papers they cite, claims are audited against a ledger of what the data supports, and figures and pages are inspected at print size. For a top-tier venue, Scriptorium first learns how its recent papers on the same topic are written. From a small study and two vision studies it wrote CVPR-format papers in which every number recomputes; its checks stopped 85 errors and flagged every planted misc
    
[^266]: DOMINO：一个具备因果感知的基于图的智能体与真实世界基准，用于物理合理的多轮图像编辑

    DOMINO: A Cause-and-Effect-Aware Graph-based Agent and Real-World Benchmark for Physically Plausible Multi-Turn Image Editing

    [https://arxiv.org/abs/2611.39488](https://arxiv.org/abs/2611.39488)

    提出了无需训练、具备因果感知的基于图的智能体DOMINO，通过“因果感知规划+物理合理编辑”两阶段机制，在多轮图像编辑中兼顾物理后果推理与先前编辑状态的保持，并提供了真实世界基准数据集。

    

    指令引导的图像编辑器能够执行所要求的编辑，却往往忽视这些编辑带来的物理后果。在多轮编辑中，这些后果依赖于先前编辑所建立的状态，因此既需要进行物理更新，也需要保持已有状态。为此，我们提出了DOMINO，一个无需训练、具备因果感知的基于图的智能体，用于实现物理合理的多轮图像编辑。我们的框架包含两个阶段：因果感知规划（阶段1）和物理合理的图像编辑（阶段2）。在阶段1中，Weaver构建一个描述物理状态与相互作用的场景图，以支持对物理后果的推理；利用该图，Forecaster推断这些后果并构建编辑计划，指明应更新或保留哪些属性；Sentinel则对该计划的物理合理性以及更新需求与保留需求之间的冲突进行审查，并提供反馈以供改进。在阶段2中，Con……（原文摘要在此处被截断）

    arXiv:2611.39488v1 Announce Type: cross  Abstract: Instruction-guided image editors can perform requested edits while overlooking their physical consequences. In multi-turn editing, these consequences depend on states established by earlier edits, requiring both physical updates and state preservation. To this end, we propose DOMINO, a training-free, cause-and-effect-aware graph-based agent for physically plausible multi-turn image editing. Our framework consists of two stages: cause-and-effect-aware planning (Stage 1) and physically plausible image editing (Stage 2). In Stage 1, Weaver builds a scene graph of physical states and interactions to support reasoning about physical consequences. Using this graph, Forecaster infers these consequences and constructs an editing plan specifying which attributes to update or preserve. Sentinel reviews the plan for physical plausibility and conflicts between update and preservation requirements, providing feedback for refinement. In Stage 2, Con
    
[^267]: 跨节点、边与图层面的多智能体框架优化

    Multi-Agent Harness Optimization Across Node, Edge, and Graph

    [https://arxiv.org/abs/2611.38998](https://arxiv.org/abs/2611.38998)

    该论文提出了一种在节点（个体执行）、边（智能体间协作）和图（群体协调）三个层面对多智能体系统框架进行自动优化的方法，并解决了由此带来的失败诊断重复与约束候选爆炸两大挑战。

    

    多智能体系统（MAS）在解决复杂任务方面展现出强大潜力，但要实现这一潜力需要有效的智能体框架，这些框架在执行与协作方面施加了基础设施层面的约束。现有方法要么依赖人工设计（费时费力且依赖具体任务），要么依赖自动生成（可能忽视智能体间与群体层面的失败），同时都侧重于单个智能体的框架。因此，有效的多智能体系统框架必须覆盖个体执行（即节点）、智能体间协作（即边）以及群体协调（即图）三个层面。然而，将失败诊断与约束生成的自动优化循环直接扩展到这些层面会带来两大挑战：一是失败诊断重复，即同一个根本性失败通过其传播的症状被反复诊断；二是约束候选爆炸，即大量提出的修复方案会产生过度的（摘要在此处截断）

    arXiv:2611.38998v1 Announce Type: cross  Abstract: Multi-agent systems (MAS) show strong potential for complex task solving, but realizing this potential requires effective agent harnesses, which impose infrastructural constraints on execution and collaboration. Existing approaches rely on either manual design, which is labor-intensive and task-dependent, or automatic generation, which can overlook inter-agent and group-level failures, while emphasizing the individual agent harness. Effective MAS harnesses must therefore cover individual execution (i.e., node), inter-agent collaboration (i.e., edge), and group coordination (i.e., graph). However, directly extending the automatic optimization loop of failure diagnosis and constraint generation across these levels introduces two challenges: failure diagnosis duplication, where one underlying failure is repeatedly diagnosed through its propagated symptoms, and constraint candidate explosion, where numerous proposed repairs incur excessive
    
[^268]: 你的查询就是我的键：通过跨头循环环将注意力参数减半

    Your Query Is My Key: Halving Attention Parameters via Cross-Head Cyclic Rings

    [https://arxiv.org/abs/2611.38680](https://arxiv.org/abs/2611.38680)

    该论文提出跨头循环环构造，让每个注意力头仅用一个自身投影并从相邻头借用另一个投影来计算得分，在保持方向性注意力表达力的同时，将查询-键参数、矩阵乘法次数和优化器状态减半。

    

    在多头自注意力中，逻辑值仅取决于双线性乘积 U_h = W_Q,h W_K,h^T，这在每个头中造成了 d_h^2 维的规范冗余。因此我们提出问题：能否在不损失方向性注意力的情况下移除一半的查询-键参数？如果简单地令 W_Q,h = W_K,h，虽然能减半参数，但这会使得分矩阵成为对称半正定的 Gram 矩阵，从而无法表达方向性检索或负的自得分。本文首先推导出伴随该冗余产生的精确恒等式，并描述了直接绑定时所受到的对称性和符号约束。随后，我们提出了一种跨头循环构造：每个头仅使用一个自身的投影，并从相邻头借用另一个投影来计算得分，从而形成一个循环环。这将使查询-键参数数量、GEMM 计算次数和优化器状态均减少一半。

    arXiv:2611.38680v1 Announce Type: new  Abstract: In multi-head self-attention, the logits depend solely on the bilinear product $U_h = W_{Q,h}W_{K,h}^{\top}$. This creates a $d_h^{2}$-dimensional gauge redundancy in each head. Thus, we ask: Can we remove half the query-key parameters without losing directional attention? If we keep $W_{Q,h} = W_{K,h}$, then it will remove half the parameters, but it will make the score matrix a symmetric positive semidefinite Gram matrix, which cannot express directional retrieval or negative self-scores. In this paper, we first derive the exact identity that comes with this redundancy, and thereafter, we describe the symmetry and sign constraints when we do direct tying. Then, we introduce a cross-head cyclic construction, which utilises only one projection per head and borrows the other from a neighbouring head to calculate the scores, forming a cyclic ring. It will reduce the query-key parameter count, GEMM count, and optimizer states by half. In th
    
[^269]: 基于RAG的问答系统能保持中立吗？对政治倾向来源信息性偏见的选择性放大

    Can RAG-Based QA Stay Neutral? Selective Amplification of Informational Bias over Politically Framed Sources

    [https://arxiv.org/abs/2611.38590](https://arxiv.org/abs/2611.38590)

    该论文提出了事实级基准PoliFrameQA，揭示基于RAG的问答系统会从特定政治倾向的来源中选择性地继承并放大信息性偏见事实。

    

    当媒体文章有选择性地包含或强调某些事实以塑造读者的解读时，就会产生信息性偏见。这给检索增强生成（RAG）系统带来了风险：当检索到的文章呈现不同的政治倾向时，目前尚不清楚RAG系统是否会通过继承或放大来自特定来源的信息性偏见事实而表现出选择性偏见。我们提出了PoliFrameQA，这是一个用于分析基于RAG的问答系统中信息性偏见的事实级基准。每个问题都配有来自不同政治倾向的文章。对于每种倾向，我们仅基于该倾向的文章获得参考答案，将其分解为原子事实，并标注其中哪些事实反映了信息性偏见框架。为了扩展标注规模，我们提出了一个用于识别信息性偏见事实的两阶段流水线。在采用开源与闭源大语言模型的RAG系统上进行的实验表明……

    arXiv:2611.38590v1 Announce Type: cross  Abstract: Informational bias arises when media articles selectively include or emphasize facts to shape readers' interpretations. This poses risks for retrieval-augmented generation (RAG) systems: when retrieved articles present divergent political leanings, it remains unclear whether RAG systems exhibit selective bias by inheriting or amplifying informationally biased facts from particular sources. We introduce PoliFrameQA, a fact-level benchmark for analyzing informational bias in RAG-based question answering. Each question is paired with articles from different political leanings. For every leaning we obtain a reference answer grounded in that leaning's article alone, decompose it into atomic facts, and annotate which of those facts reflect informationally biased framing. To scale annotation, we propose a two-stage pipeline for identifying informationally biased facts. Experiments on RAG systems with open- and closed-source LLMs show that the
    
[^270]: WorldEdge：持久性任务驱动的世界扩展

    WorldEdge: Persistent Task-Driven World Expansion

    [https://arxiv.org/abs/2611.38361](https://arxiv.org/abs/2611.38361)

    WorldEdge提出了一个持久性任务驱动的世界扩展框架，通过耦合任务生成、世界构建和执行反馈，在扩展世界的同时保留现有的几何结构、物体身份和交互状态。

    

    3D生成领域的最新进展使得多样化和可交互的环境成为可能，然而大多数方法专注于构建孤立的场景，而非能够随任务演化而持续发展的持久性世界。支持这样的世界需要在满足新任务需求的同时，保留现有的结构以及过去交互所产生的结果。我们提出了WorldEdge，这是一个持久性任务驱动的世界扩展框架，它将任务生成、世界构建和可选的执行反馈相结合。给定当前世界及其交互历史，WorldEdge生成可行的任务，指导添加带有任务相关物体的连通房间、经过验证的布局以及铰接结构。每次扩展都会保留现有的几何形状、物体身份和交互状态，而执行反馈可以为后续任务提供信息。我们构建了一个包含480个场景和3,581个任务的数据集。实验证明了改进的性能。

    arXiv:2611.38361v1 Announce Type: cross  Abstract: Recent advances in 3D generation have enabled diverse and interactive environments, yet most approaches focus on constructing isolated scenes rather than persistent worlds that evolve across tasks. Supporting such worlds requires accommodating new task demands while preserving existing structures and the consequences of past interactions. We introduce WorldEdge, a framework for persistent task-driven world expansion that couples task generation, world construction, and optional execution feedback. Given the current world and its interaction history, WorldEdge generates feasible tasks that guide the addition of connected rooms with task-relevant objects, validated layouts, and articulated structures. Each expansion preserves existing geometry, object identities, and interaction states, while execution feedback can inform subsequent tasks. We construct a task dataset containing 480 scenes and 3,581 tasks. Experiments demonstrate improved
    
[^271]: CoT-Factory：合成智能体轨迹中缺失的推理

    CoT-Factory: Synthesizing the Missing Reasoning in Agent Trajectories

    [https://arxiv.org/abs/2611.37703](https://arxiv.org/abs/2611.37703)

    提出了CoT-Factory框架，通过结合Tree-SFT、结构化质量控制和动作条件引导来训练专门的思维链合成模型，从已有智能体轨迹的历史记录和目标动作中重建缺失的推理过程，无需重建交互环境即可将现有数据转化为高质量训练监督信号。

    

    长程智能体的进展依赖于可扩展、高质量的交互轨迹。然而，由专有模型生成的轨迹通常缺乏可获取的内部推理过程，而人类交互记录则缺乏显式的思维链，这限制了现有数据在智能体训练和迭代改进中的复用。为了释放这一未被充分利用的监督信号，我们提出了CoT-Factory，这是一个用于训练专门的CoT合成模型的框架，该模型能够从记录的历史和目标动作中重建推理过程，而无需重建或重放交互环境。具体而言，我们改进了Tree-SFT以减少冗余的历史计算，从而实现合成模型的可扩展训练。在采样阶段，我们引入了一种新的结构化质量控制方案来提升推理质量，同时引入动作条件引导以提高与动作的兼容性。在Terminal-Bench 2.1基准上，我们的方法提升了Qwen（摘要在此处截断）

    arXiv:2611.37703v1 Announce Type: new  Abstract: Progress in long-horizon agents depends on scalable, high-quality interaction trajectories. However, trajectories generated by proprietary models typically lack accessible internal reasoning, while human interaction traces lack explicit chain-of-thought (CoT), limiting the reuse of existing data for agent training and iterative improvement. To unlock this underutilized supervision, we introduce CoT-Factory, a framework for training specialized CoT synthesis models that reconstruct reasoning from recorded histories and target actions without rebuilding or replaying interaction environments. Specifically, we adapt Tree-SFT to reduce redundant history computation and enable scalable training of synthesis models. Turning to the sampling stage, we introduce a new structured quality control scheme to improve reasoning quality, alongside action-conditioned guidance to improve action compatibility. On Terminal-Bench 2.1, our method improves Qwen
    
[^272]: AutoAlphaBench：智能体能否找到经受住未来考验的Alpha？

    AutoAlphaBench: Can an Agent Find Alpha that Survives the Future?

    [https://arxiv.org/abs/2611.37610](https://arxiv.org/abs/2611.37610)

    该论文提出了AutoAlphaBench——一个量化因子发现领域的自主研究基准，通过设置不同信息条件让智能体自主选择并研究假设，首次系统性地将智能体“选择研究问题的能力”与“执行研究的能力”区分开来评估。

    

    大语言模型智能体日益能够执行多步骤研究工作流，这为自主研究提出了两个问题：在给定研究目标的情况下，哪些问题值得研究？以及智能体在多大程度上能够有效开展研究？然而，现有评估对于智能体的性能有多少来自其对研究问题的选择、又有多少来自其执行研究的能力，所提供的证据十分有限。我们提出了AutoAlphaBench，这是一个面向量化因子发现中自主研究的基准。在Easy（简单）模式下，智能体研究一个给定的假设；在Undirected（无方向）、Directed（有方向）和Sequential（顺序）模式下，智能体在选择假设时拥有不同层面的可用信息，需自主选择假设。基于35个批次、九种模型配置和3,495条任务记录的数据，智能体的行为轨迹揭示出研究分配上的显著差距：Opus 5.5反复探索低收益的假设，而Step 5 Preview和DeepSeek V4.1 Flash则倾向于探索富有成效的（假设）。

    arXiv:2611.37610v1 Announce Type: new  Abstract: Large language model agents can increasingly carry out multi-step research workflows, raising two questions for autonomous research: which problems are worth investigating given a research objective, and how well can agents investigate them? Yet existing evaluations offer limited evidence on how much of an agent's performance reflects its choice of research problem and how much reflects its ability to execute an investigation. We introduce AutoAlphaBench, a benchmark for autonomous research in quantitative factor discovery. In Easy, agents investigate a supplied hypothesis. In Undirected, Directed, and Sequential, agents choose their own hypotheses with different information available at selection. Across 35 batches, nine model configurations, and 3,495 task records, trajectories reveal a striking gap in research allocation: Opus 5.5 repeatedly explores low-yield hypotheses, while Step 5 Preview and DeepSeek V4.1 Flash explore productive
    
[^273]: SpatialToM：面向具身空间智能的多智能体心智理论建模

    SpatialToM: Modeling Multi-Agent Theory of Mind for Embodied Spatial Intelligence

    [https://arxiv.org/abs/2611.36849](https://arxiv.org/abs/2611.36849)

    该论文提出了基于VirtualHome构建的具身空间心智理论基准SpatialToM，通过感知、认知、行动三个层级的14种任务类型和1,172个问题，评估视觉语言模型从他人视角、观察历史和行动中重构心理状态并实现多智能体协调的能力。

    

    空间智能不仅仅是自我中心的，它本质上是主体间的：它产生于我们所感知的世界与其他智能体不可见的世界无缝衔接之处。我们提出了SpatialToM，这是一个具身空间心智理论基准，其中智能体必须从空间视角、观察历史和目标导向的行动中重构他人的心理状态。SpatialToM将14种任务类型组织为三个层级：(L0) 感知，即关于视角和可见性的推理；(L1) 认知，即归因和整合他人的知识与信念；(L2) 行动，即利用这些推理进行引导和多智能体协调。SpatialToM构建于VirtualHome之中，包含1,172个基于智能体独特感知、认知和行动经验的问题。对最先进视觉语言模型（VLM）的评估表明，显式记忆和更密集的观察在空间定位和知识等方面提供了选择性增益（原文摘要在此处截断）。

    arXiv:2611.36849v1 Announce Type: cross  Abstract: Spatial intelligence is not merely egocentric, but fundamentally intersubjective: it emerges where our perceived world and the unseen worlds of other agents seamlessly interlock. We introduce SpatialToM, a benchmark for embodied spatial theory of mind, where agents must reconstruct others' mental states from spatial perspectives, observation histories, and goal-directed actions. SpatialToM organizes 14 task types into three hierarchical tiers: (L0) Perception, reasoning about perspective and visibility; (L1) Cognition, attributing and integrating others' knowledge and beliefs; and (L2) Action, leveraging these inferences for guidance and multi-agent coordination. Built in VirtualHome, SpatialToM comprises 1,172 questions grounded in agents' distinct perceptual, cognitive and active experiences. Evaluation of state-of-the-art VLMs reveals that explicit memory and denser observations offer selective gains in spatial grounding and knowled
    
[^274]: 机器学习驱动的RAG系统设计

    Machine Learning-Driven RAG System Design

    [https://arxiv.org/abs/2611.36150](https://arxiv.org/abs/2611.36150)

    本文提出将RAG系统优化视为预测问题，利用代理模型来近似配置参数与性能指标之间的依赖关系，在三个化学问答领域对每领域648种配置进行大规模评估并公开数据集，训练出的代理模型在所有指标和领域上均达到很强的预测准确性（$R^2 \geq 0.84$）。

    

    检索增强生成（RAG）已成为将大语言模型建立在 external 知识之上的标准方法，但其性能在很大程度上取决于大量相互作用的设计选择。对这些选择进行系统性优化仍然代价高昂，因为每种配置都必须通过完整流水线的执行来评估。在这项工作中，我们提出将RAG优化视为一个预测问题，使用代理模型来近似配置参数与性能指标之间的函数依赖关系。借助一个可按阶段灵活配置的RAG框架，我们在三个化学问答领域开展了大规模实验，在每个领域系统性地评估了648种配置，并公开发布了由此产生的配置与评估指标数据集。基于这些数据训练的代理模型取得了很强的预测准确性（在所有指标和领域上 $R^2 \geq 0.84$），并基于SHAP-IQ进行了分析（摘要内容在此处被截断）。

    arXiv:2611.36150v1 Announce Type: new  Abstract: Retrieval-Augmented Generation (RAG) has become a standard approach for grounding large language models in external knowledge, yet its performance depends critically on a large number of interacting design choices. Systematic optimization of these choices remains costly, as each configuration must be evaluated through full pipeline execution. In this work, we propose to treat RAG optimization as a prediction problem, using surrogate models to approximate the functional dependencies between configuration parameters and performance metrics. Using a stage-wise configurable RAG framework, we conduct large-scale experiments across three chemistry QA domains, systematically evaluating 648 configurations per domain and publicly releasing the resulting datasets of configurations and evaluation metrics. Surrogate models trained on this data achieve strong predictive accuracy ($R^2 \geq 0.84$ across all metrics and domains), and SHAP-IQ-based anal
    
[^275]: 面向混合交通中以两轮车为中心的自动驾驶的360度视觉数据集

    A 360 Vision Dataset for Two-Wheeler-Centric Autonomous Driving in Mixed Traffic

    [https://arxiv.org/abs/2611.35802](https://arxiv.org/abs/2611.35802)

    该论文发布了Indi2Go数据集，这是首个以两轮车为中心的360度视觉印度混合交通自动驾驶数据集，通过电动踏板车上的六个标定摄像头采集了1,080个场景和143万张图像，并提供了自车位姿估计基准。

    

    踏板摩托车以一种在转弯时会倾斜的低视角观察交通，附近的道路使用者可以在骑手的旁边和后方被看到。我们推出了Indi2Go，这是一个从配备六个经过标定的外部RGB摄像头（覆盖前、侧、后方）的电动踏板车上采集的印度混合交通数据集。从大约九小时的原始录制中，我们从69个独立录制中精选出1,080个场景，包含59,657个带时间戳的六摄像头关键帧和143万张图像（包括中间扫描帧）。该数据集将这些观测与相机标定参数、通过GPS、IMU和视觉-惯性里程计估计的带时间戳的自车位姿，以及录制互不相交的训练、验证和测试划分相结合。在来自14个保留录制数据的1,736个测试窗口上，使用两秒离线自车位姿历史的多层感知机将三秒平均位移误差从恒速模型的3.684米降低到3.327米。

    arXiv:2611.35802v1 Announce Type: cross  Abstract: A scooter observes traffic from a low viewpoint that tilts through turns, with nearby road users visible beside and behind the rider. We introduce Indi2Go, a dataset of Indian mixed traffic collected from an electric scooter equipped with six calibrated external RGB cameras covering the front, sides, and rear. From approximately nine hours of raw recordings, we curate 1,080 scenes from 69 independent recordings, comprising 59,657 timestamped six-camera keyframes and 1.43 million images including intermediate sweeps. The dataset pairs these observations with camera calibration, timestamped ego poses estimated from GPS, IMU, and visual--inertial odometry, and recording-disjoint training, validation, and test splits. On 1,736 test windows from 14 held-out recordings, a multilayer perceptron using two seconds of offline ego-pose history reduces three-second average displacement error from 3.684m for constant velocity to 3.327m. A pose-hist
    
[^276]: 我们真的需要大语言模型来做权重空间编程吗？一种确定性的仅前向传播范式及其能力边界

    Do We Really Need an LLM for Weight-Space Programming? A Deterministic Forward-Only Paradigm and Its Capability Boundaries

    [https://arxiv.org/abs/2611.34612](https://arxiv.org/abs/2611.34612)

    论文证明权重空间编程并不需要LLM优化器，提出的确定性仅前向FWSP流水线实现83.3%的盲路由成功率（远超27B LLM的33.3%），配合Protected FisherGate补丁将DeepSeek-R1-0528-8B的HumanEval pass@1提升至84.2%且节省23.4%的token。

    

    近期关于权重空间编程的工作使用大语言模型在仅前向传播的条件下编辑神经网络权重，将LLM脚本编写与仅前向编辑背后的代数机制混为一谈。我们证明，对于核心的结构化编辑任务，LLM优化器是不必要的，并提出前向权重空间编程（FWSP）：一个确定性流水线，结合了探测、定位、分层算子（O1-O4）、自动盲路由（成功率83.3%，而使用相同工具库的27B LLM仅为33.3%）以及成对验证，且无需任何额外的逐token计算。针对推理型LLM，我们提出Protected FisherGate，一种与正常推理状态正交的闭式协方差白化读出层编辑方法：在DeepSeek-R1-0528-8B上，单个冻结的数学校准补丁实现了84.2%的HumanEval pass@1（1K预算；在3/5个通过Stage-4的子集上为75.4 ± 9.4%），比预留512 token的预算强制方法高出+14.6个百分点（节省23.4%的token），并可跨HF-t（摘要在此处截断）……

    arXiv:2611.34612v1 Announce Type: new  Abstract: Recent work on Weight-Space Programming uses LLMs to edit neural weights with forward passes only, conflating LLM scripting with the underlying algebra of forward-only editing. We show that for core structured editing regimes, an LLM optimizer is unnecessary, and introduce Forward Weight-Space Programming (FWSP): a deterministic pipeline combining probing, localization, stratified operators (O1-O4), automatic blind routing (83.3% vs. 33.3% for a 27B LLM with the same tool library), and paired verification with zero additional per-token computation. For reasoning LLMs, we propose Protected FisherGate, a closed-form covariance-whitened readout edit orthogonal to normal-reasoning states: on DeepSeek-R1-0528-8B, a single frozen math-calibrated patch achieves 84.2% HumanEval pass@1 (1K budget; 75.4 +/- 9.4% across 3/5 Stage-4-passing subsets), beating 512-token-reserved budget forcing by +14.6 pp (-23.4% tokens) while transferring across HF-t
    
[^277]: 基于量子记忆学习的噪声阈值

    Noise threshold for learning with quantum memory

    [https://arxiv.org/abs/2611.34474](https://arxiv.org/abs/2611.34474)

    本文确定了量子记忆辅助学习的噪声阈值——当泡利记忆噪声本征值平方和 λ_X²+λ_Y²+λ_Z² 不超过 1 时，任何纠缠探测协议都无法获得指数级学习优势，并通过纠错编码记忆和超导处理器实验证明在该阈值附近仍可保持甚至恢复指数级优势。

    

    量子记忆可以指数级减少学习一个物理过程所需的实验次数，但实际中的记忆是有噪声的。我们证明，对于本征值为 λ_X、λ_Y、λ_Z 的泡利记忆噪声，其优势由 λ_X²+λ_Y²+λ_Z² 决定。我们证明了当该和不大于 1 时，任何使用纠缠探测的协议都无法获得指数级优势，将一般情形归约为 Rényi-2 相干信息的可加性问题，并找到了在该阈值 1% 范围内仍能保持增长优势的编码记忆。在超导处理器上，九个同时运行的贝尔对展现出随系统规模呈指数级增长或衰减的优势，其反转点与无参数模型的预测相吻合。三量子比特重复码在计入所有处理器和读出误差的情况下，将衰减的优势转变为增长的优势，并且在退相干条件下其记忆性能优于贝尔采样。

    arXiv:2611.34474v1 Announce Type: cross  Abstract: A quantum memory can reduce exponentially the number of experiments needed to learn a physical process, but real memories are noisy. Here we show that, for Pauli memory noise with eigenvalues $\lambda_X,\lambda_Y,\lambda_Z$, the advantage is governed by $\lambda_X^2+\lambda_Y^2+\lambda_Z^2$. We prove that no protocol with an entangled probe gains an exponential advantage when this sum is at most one, reduce the general case to the additivity of a R\'enyi-2 coherent information, and find coded memories that retain a growing advantage within 1% of this threshold. On a superconducting processor, nine simultaneously operated Bell pairs show an advantage that grows or shrinks exponentially with system size, reversing where a parameter-free model predicts. A three-qubit repetition code turns a shrinking advantage into a growing one with all processor and readout errors included, and under dephasing its memory performs better than Bell sampli
    
[^278]: ConTra：一种通过前缀生成实现高效上下文检索的训练框架

    ConTra: A Training Framework for Effective Contextual Retrieval via Prefix Generation

    [https://arxiv.org/abs/2611.34366](https://arxiv.org/abs/2611.34366)

    ConTra提出了一种强化学习训练框架，通过训练轻量级前缀生成器为文档分块生成上下文前缀，使上下文同时服务于向量检索与文本重排序，并显著降低索引阶段的生成成本。

    

    数据管理系统为诸如查找相关研究和提取合同条款等任务组织大规模文本集合。系统通过将长文档切分为可独立索引的块，使其变得可检索。分块可能会将文本与其标识性细节分离。索引方面的挑战在于，既要保持每个块可独立检索，又要保留查找和排序该块所需的上下文。现有方法要么将该上下文编码到块向量中，要么将其作为文本前缀附加。仅编码在向量中的上下文对文本重排序器是不可用的；基于提示生成的前缀虽可同时服务于向量搜索和重排序，但在索引阶段生成成本高昂，且性能可能不及上下文编码器。我们提出ConTra（Context That Travels，即“可传递的上下文”），一个用于训练轻量级前缀生成器的强化学习框架。其奖励函数将冻结的嵌入模型与重排序模型的反馈同事实校验和长度控制相结合。

    arXiv:2611.34366v1 Announce Type: cross  Abstract: Data management systems organize large text collections for tasks such as finding relevant studies and extracting contract clauses. Systems make long documents searchable by splitting them into independently indexed chunks. Chunking can separate text from its identifying details. The indexing challenge is to keep each chunk independently searchable while preserving the context needed to find and rank it. Existing methods either encode that context in chunk vectors or attach it as a text prefix. Context encoded only in vectors is unavailable to text rerankers. Prompted prefixes serve both vector search and reranking, but are costly to generate at indexing time and can underperform contextual encoders. We propose ConTra (Context That Travels), a reinforcement learning framework for training lightweight prefix generators. Its reward combines feedback from frozen embedding and reranking models with factual verification and length control. 
    
[^279]: Asset4D-Bench：面向可编辑3D与4D重建的编码智能体基准测试

    Asset4D-Bench: Benchmarking Coding Agents for Editable 3D and 4D Reconstruction

    [https://arxiv.org/abs/2611.33728](https://arxiv.org/abs/2611.33728)

    Asset4D-Bench 提出一个包含114个测试条件的基准，用于评估编码智能体从视觉参考重建可编辑3D/4D Blender场景的能力，发现各模型虽能较好恢复动力学行为，但在物体间关系重建上存在显著缺陷，且该缺陷是模型间保真度差距的主要来源。

    

    一辆小车能够沿其参考轨迹运动，同时其货物悬浮在甲板上方。Asset4D-Bench 测试编码智能体能否从视觉参考中恢复物体、运动和交互，并将其重建为可编辑的 Blender 场景。该基准包含 114 个测试条件，涵盖图像编辑、配有匹配的完整或部分初始资产的视频重建，以及独立选取的从零开始构建的任务。我们独立重新打开各项目，并根据原始参考状态进行测量。228 个存档评分包括原始交付结果以及版本化的场景质量度量。在 24 个从零开始任务中，每个模型在 14 个任务上获得了完整的动力学得分。其中，三个 GPT-6.1-Sol 重建结果和八个 GPT-6-Astra 重建结果的关系项得分为零。在固定评分权重下，关系项为 Sol 相对 Astra 在平均恢复保真度上 6.50 分的差距贡献了 5.15 分。由于各存档运行在执行和恢复策略上存在差异，无法对 s（原文在此处截断）进行因果估计。

    arXiv:2611.33728v1 Announce Type: new  Abstract: A cart can follow its reference trajectory while its cargo floats above the deck. Asset4D-Bench tests whether coding agents recover objects, motion and interactions from visual references as editable Blender scenes. Its 114 conditions span image editing, video reconstruction with matched full or partial starter assets, and independently selected from-scratch tasks. We independently reopen projects and measure them against native reference states. The 228 archived scores include original delivery outcomes and versioned measures of scene quality. On 24 from-scratch tasks, each model earns full dynamics credit on 14. Of these, three GPT-6.1-Sol and eight GPT-6-Astra reconstructions earn zero relation points. Under the fixed scoring weights, relations contribute 5.15 points to the 6.50-point Sol-minus-Astra difference in mean recovered fidelity. Differences in execution and recovery policy across archived runs preclude a causal estimate of s
    
[^280]: TeamFlowRL：面向多智能体协作的去中心化流策略在线策略优化

    TeamFlowRL: Online Policy Optimization of Decentralized Flow Policies for Multi-Agent Coordination

    [https://arxiv.org/abs/2611.32645](https://arxiv.org/abs/2611.32645)

    TeamFlowRL提出了一种两阶段框架，通过在去中心化流策略的完整去噪轨迹上构建团队策略优化目标（避免难以计算的动作似然），实现多智能体流策略的离线预训练与在线微调，在51个配对配置中平均提升47.3%。

    

    复杂的协作任务需要协调一致的多智能体行为。离线生成式策略能够从轨迹中学习富有表现力的协作行为，但受限于固定的数据集；在线强化学习则可以通过与环境交互来改进这些策略。然而，由于动作似然难以计算，流策略的微调十分困难。我们提出了TeamFlowRL，这是一个两阶段框架，先离线预训练多智能体流策略，再对其进行在线微调。我们将团队策略优化建模在去中心化流策略的完整去噪轨迹之上，从而避免了难以处理的动作似然计算。所得的目标函数使用共享的团队优势对每个智能体的轨迹比率进行加权，并分别对每个比率进行裁剪，使局部策略更新与共同的团队回报保持一致。在七个仿真组的51个配对配置中，TeamFlowRL改进了所有离线初始化策略，平均提升47.3%（摘要原文在此处截断）。

    arXiv:2611.32645v1 Announce Type: cross  Abstract: Complex cooperative tasks require coordinated multi-agent behavior. Offline generative policies learn expressive cooperative behaviors from trajectories but remain limited by fixed datasets. Online reinforcement learning can improve them through environment interaction. However, fine-tuning flow policies is difficult because action likelihoods are hard to compute. We propose TeamFlowRL, a two-stage framework that pretrains multi-agent flow policies offline and fine-tunes them online. We formulate team policy optimization over the complete denoising trajectories of decentralized flow policies, avoiding intractable action likelihoods. The resulting objective weights each agent's trajectory ratio with a shared team advantage and clips each ratio separately, aligning local policy updates with the common team return. Across 51 paired configurations in seven simulation groups, TeamFlowRL improves every offline initialization, with a 47.3% av
    
[^281]: 两个证明相距多远？在证明内核与 Lean/Mathlib 中度量证明差异性

    How Far Apart Are Two Proofs? Measuring Proof Dissimilarity in a Proof Kernel and in Lean/Mathlib

    [https://arxiv.org/abs/2611.31811](https://arxiv.org/abs/2611.31811)

    该论文针对“同一定理的两个证明相距多远”这一源于希尔伯特第 24 问题的基础问题，定义了 6 大族共 19 种证明差异性度量和 10 个期望性质，并在 Curry-Howard 内核与 Lean/Mathlib 中加以实例化与验证。

    

    我们如今生活在机器生成数学的时代：AI 系统产生研究级证明的速度已超过人类数学界能够阅读它们的速度。验证只是挑战的一部分，我们还需要知道一个“新证明”是否真的是新的，一千个生成的证明究竟包含一个想法还是多个想法，以及每个证明相对于人类数学所处的位置。所有这些都要求度量证明之间的距离。沿着希尔伯特第 24 问题与证明等同性问题的思路，我们追问：同一个定理的两个证明相距多远？它们所栖居的证明空间又具有怎样的形状？我们定义了 6 个族（句法、结构、依赖与资源、语义、信息论、高阶范畴）共 19 种差异性度量，以及 10 个期望性质，我们认为这些性质是安全优化某一度量的前提条件。在一个 Curry-Howard 内核中，5 个经机器验证的素数无穷性证明表明，原始句法……

    arXiv:2611.31811v1 Announce Type: cross  Abstract: We now live in the age of machine-generated mathematics: AI systems produce research-level proofs faster than the human mathematical community can read them. Verification is only part of the challenge. We also need to know whether a "new proof" is indeed new, whether a thousand generated proofs contain one idea or many, and where each sits relative to human mathematics. All of these require measuring distances between proofs. Following Hilbert's 24th problem and the identity-of-proofs problem, we ask how far apart two proofs of one theorem are, and what shape the proof space they inhabit has. We define 19 dissimilarity measures in 6 families (syntactic, structural, dependency & resource, semantic, information-theoretic, higher-categorical) and 10 desirable properties, which we argue are the conditions for safely optimising a measure. In a Curry-Howard kernel, 5 machine-checked proofs that the primes are infinite show that raw syntax ca
    
[^282]: 面向不完整数据的保守重叠模糊粗糙集

    Conservative Overlap Fuzzy Rough Sets for Incomplete Data

    [https://arxiv.org/abs/2611.31329](https://arxiv.org/abs/2611.31329)

    该论文提出保守重叠模糊粗糙集（COFRS）模型，通过对共同存在属性进行加权重叠、全局惩罚缺失值的相似度定义及基于加权粒一致性的软依赖度，实现了不完整数据上高效且稳健的属性约减。

    

    arXiv:2611.31329v1 公告类型：新 摘要：在不完整信息系统中进行属性约减十分困难，因为缺失值破坏了粗糙集理论的等价类结构。我们提出了保守重叠模糊粗糙集（COFRS）模型。每个对象由其存在的属性集合来描述。两个对象的相似度是在两者共同存在的属性上的加权重叠，除以固定的属性数量 |A| 而非其并集的大小，因此缺失值被全局性地惩罚，而不会被当作通配符来匹配。基于该相似度，我们定义了基于加权粒一致性的软依赖度，并通过时间复杂度为 O(|U|^2 |A|^2) 的贪心反向消除方法来搜索约减。我们证明了该关系是对称且非自反的，依赖度并不满足单调性，并给出了单调性成立的充分条件。在缺失率介于 0.15% 到 20.46% 的 11 个 UCI 基准数据集上，COFRS 给出了最小的（原文摘要在此处截断）。

    arXiv:2611.31329v1 Announce Type: new  Abstract: Attribute reduction in incomplete information systems is difficult because missing values break the equivalence-class structure of rough set theory. We propose the Conservative Overlap Fuzzy Rough Set (COFRS) model. Each object is described by its set of present attributes. The similarity of two objects is a weighted overlap on the attributes present in both, divided by the fixed number of attributes |A| instead of the size of their union, so missing values are penalised globally and are not matched as wildcards. From this similarity we define a soft dependency degree based on weighted granule consistency, and we search for reducts by greedy backward elimination in O(|U|^2 |A|^2) time. We show that the relation is symmetric and non-reflexive, that the dependency degree is not monotone, and we give a sufficient condition under which monotonicity holds. On 11 UCI benchmarks with missing rates from 0.15% to 20.46%, COFRS gives the smallest 
    
[^283]: 自我升级的具身智能体

    Self-Upgrading Embodied Agents

    [https://arxiv.org/abs/2611.31117](https://arxiv.org/abs/2611.31117)

    提出了首个通过权重空间编程在任务间隙自我编辑权重、从自身经验中学习的具身智能体，无需训练、梯度、奖励模型或额外模型即可实现持续自我改进。

    

    基于语言模型构建的具身智能体在开始工作时带着出厂即有的权重，并终生保持这些权重不变。为了变得更好，它需要更多的训练，或者依赖反思、记忆、搜索或提示工程——这些方法每一步都要付出代价，且在任务改变时就会失效。通过推理来编辑权重（即权重空间编程）本可以终结这一困境，但目前该方法仅限于纯推理模型，或依赖于规模大得多的商业模型。我们提出了自我升级的具身智能体，据我们所知，这是第一个能够通过在任务之间升级自身权重、从自身经验中学习的具身智能体——无需训练、无需梯度、无需奖励模型、无需第二个模型、无需测试时扩展，也无需外部脚手架或提示工程。白天，一个27B的智能体在家庭环境中工作。晚上，它阅读自己的工作记录，发现许多步骤浪费在回复触及token上限却未执行任何动作上，将这一习惯追溯到其隐藏状态中的某一个方向，并重写了其中一部分……

    arXiv:2611.31117v1 Announce Type: new  Abstract: An embodied agent built on a language model goes to work with the weights it was given and keeps them for life. To get better, it needs more training, or reflection, memory, search or prompts that cost every step and are lost when the task changes. Editing weights by reasoning, weight-space programming, could end this, but has stayed with models that only reason or relied on a far larger commercial model. We introduce the self-upgrading embodied agent, to our knowledge the first that learns from its own experience by upgrading its own weights on the job, between its tasks, with no training, no gradient, no reward model, no second model, no test-time scaling and no harness or prompt engineering. By day a 27B agent works in a household environment. At night it reads its record, finds many of its steps wasted on replies that reach the token limit before any action, traces the habit to one direction in its hidden states, and rewrites one ten
    
[^284]: ChiProgramBench：LLM智能体能否通过引脚级实验重建高效电路？

    ChiProgramBench: Can LLM Agents Rebuild Efficient Circuits from Pin-Level Experiments?

    [https://arxiv.org/abs/2611.31082](https://arxiv.org/abs/2611.31082)

    该论文提出了ChiProgramBench基准，通过18个源自真实开源硬件的任务，评估LLM智能体仅凭引脚探测实验推断隐藏电路功能并重建高效门级网表的硬件逆向工程能力。

    

    arXiv:2611.31082v1 公告类型：新论文 摘要：理解一个可以运行但无法查看内部的系统是一项核心工程技能：人们需要设计实验、对隐藏的状态和时序形成假设、丢弃被观测结果反驳的假设，并最终构建一个既能工作又高效的替代品。为了评估LLM智能体在硬件领域的这一能力，我们提出了ChiProgramBench，其中包含18个源自开源处理器、加速器、编解码器、变换电路、互连电路和控制电路的任务。智能体只能驱动和读取一个隐藏的、有状态的模拟参考电路的引脚，然后提交由公开库单元构成的门级网表。智能体在两种设置下工作：黑盒发现模式仅提供匿名化的功能引脚和固定存储器的接口；而功能引导重建模式则额外提供电路的用途和每个引脚的角色。隐藏的测试用例将智能体的输出与参考电路逐周期进行比较；功耗、延迟和面积则相对于参考电路获得相应评分。

    arXiv:2611.31082v1 Announce Type: new  Abstract: Understanding a system that can be run but not inspected is a core engineering skill: one designs experiments, forms hypotheses about hidden state and timing, discards those that observations refute, and finally builds a replacement that works and is efficient. To evaluate this capability of LLM agents in the hardware domain, we present ChiProgramBench, 18 tasks derived from open-source processors, accelerators, codecs, transforms, interconnects, and control circuits. Agents can only drive and read the pins of a hidden, stateful simulated reference, then submit a gate-level netlist made of public library cells. Agents work in two settings: black-box discovery gives only anonymized functional pins and the interfaces of fixed memories, while function-guided reconstruction adds the circuit's purpose and each pin's role. Hidden test cases compare outputs with the reference cycle by cycle; power, delay, and area earn credit relative to the re
    
[^285]: 作为子空间搜索的Grokking：在训练之前计算最终目的地

    Grokking as a Subspace Search: Computing the Destination Before Training

    [https://arxiv.org/abs/2611.30116](https://arxiv.org/abs/2611.30116)

    该论文证明在群任务上，Grokking的最终目标——网络嵌入中一个本质唯一的低维“正确子空间”——可以在训练开始之前直接从任务本身计算出来，从而将Grokking重新解释为对该子空间的搜索，并通过提供或移除该子空间的干预实验验证了这一可证伪假设。

    

    Grokking是指神经网络在记住训练数据很久之后才泛化的现象。针对记忆与泛化之间的这一延迟，已有许多解释被提出。然而，这些解释都无法在训练之前预言网络将走向何方，因此无法对它们进行相互检验。我们证明，在群任务上，这一目的地可以在训练开始之前从任务本身计算出来：它是网络嵌入中的一个低维子空间，我们称之为“正确子空间”，并且我们证明它本质上是唯一的。知晓这一目的地使我们的假设变得可证伪：延迟就是对正确子空间的搜索，当网络找到它时，泛化便开始了。当我们从一开始就把正确子空间提供给网络时，延迟消失了；当我们移除正确子空间时，准确率会停在一个我们在训练之前就能计算出的上限上，而在乘法任务上，网络无法……（原文在此处截断）

    arXiv:2611.30116v1 Announce Type: cross  Abstract: Grokking is the phenomenon in which a neural network generalizes long after it has memorized its training data. Many explanations have been proposed for the delay between memorization and generalization. However, none of them can say before training where the network is heading, so they cannot be tested against one another. We show that on group tasks this destination can be computed from the task itself before training begins. It is a low-dimensional subspace of the network's embeddings, which we call the right subspace, and we prove that it is essentially unique. Knowing the destination makes our hypothesis falsifiable: the delay is a search for the right subspace, and generalization begins when the network finds it. When we give the network the right subspace from the start, the delay disappears. When we take the right subspace away, accuracy stops at a ceiling that we compute before training, and on multiplication the network canno
    
[^286]: 面向机器人操作的脉冲世界-动作模型

    Spiking World-Action Models for Robotic Manipulation

    [https://arxiv.org/abs/2611.30041](https://arxiv.org/abs/2611.30041)

    提出了首个脉冲世界-动作模型SpikingWAM，通过任务骨架状态、机体坐标系脉冲编码和网格重合注意力，在保持毫米级操作精度的同时大幅降低计算量与功耗，使世界-动作模型能够高效部署到机器人上。

    

    世界-动作模型预测世界如何响应动作，为实现通用具身智能提供了一条有前景的路径，但这类模型体量庞大且每次规划需要多次运行网络，因此难以部署到机器人上。脉冲神经网络使用稀疏的二值脉冲进行计算，并用加法代替乘法，从而节省功耗。然而，现有的世界-动作模型使用密集视频作为世界状态，因此其脉冲化版本会把大部分计算浪费在背景上。为此，我们提出了SpikingWAM——首个脉冲世界-动作模型，它使用稀疏的任务骨架作为世界状态。受生物运动控制只关注任务关键位置的启发，任务骨架状态保留机械臂和任务物体的关键点，并由一个小型脉冲前端从图像中估计物体关键点。机体坐标系脉冲编码（BFSC）和网格重合注意力（GCA）则保持了毫米级的精度。

    arXiv:2611.30041v1 Announce Type: cross  Abstract: World action models (WAMs) predict how the world responds to actions and offer a promising path toward general embodied intelligence, but they are large and run the network many times per plan, so they are hard to deploy on robots. Spiking neural networks (SNNs) compute with sparse binary spikes and use additions instead of multiplications, which saves power. However, existing WAMs use dense videos as the world state, so a spiking version would spend most of its computation on the background. We therefore introduce SpikingWAM, the first spiking WAM, which uses a sparse task skeleton as the world state. Inspired by biological motor control, which attends only to the key positions of a task, the Task Skeleton State (TSS) keeps the keypoints of the arm and the task objects, and a small spiking front end estimates the object keypoints from images. Body Frame Spike Coding (BFSC) and Grid Coincidence Attention (GCA) keep millimetre precision
    
[^287]: 干预修复的是哪种失败？智能体干预何时有效，自进化技能又何时停滞

    Which Failure Does an Intervention Repair? When Agent Interventions Help, and Where Self-Evolving Skills Stall

    [https://arxiv.org/abs/2611.29290](https://arxiv.org/abs/2611.29290)

    该论文通过覆盖九大基准、四个模型与近90万条轨迹的匹配因子实验，系统揭示了智能体干预（技能、框架、推理预算）之间存在交互而非简单叠加效应，并证明应根据系统遗留的失败类型（知识缺失对应更强模型、执行错误对应更丰富框架）来选择修复手段。

    

    一项能改善某个智能体的干预措施可能会破坏另一个智能体，而在此基础上叠加更强的框架也未必能修复损害。技能、框架和额外推理预算等智能体干预措施，通常只被归功于在单一设置下测得的一个平均增益。我们转而追问：每种干预何时有效，以及它究竟修复了哪种失败。一项匹配的因子分析研究涵盖九个基准、四个模型、四种技能条件、四个框架层级和三种预算，共近90万条轨迹，每次只改变一个维度。结果显示：没有哪种配置在所有情况下都是最优的；干预措施之间是相互作用而非简单叠加；框架可能吸收技能的增益、挽救技能导致的失败，或使增益保持不变。当前系统遗留的失败类型指向了对应的修复手段：知识缺失应换用更强的模型，执行错误应采用更丰富的框架。然而反馈并不等于恢复：匹配的恢复机制主要修复的是那些留下可见……（原文在此处截断）

    arXiv:2611.29290v1 Announce Type: cross  Abstract: An intervention that improves one agent can break another, and adding a stronger harness on top need not repair the damage. Agent interventions such as skills, harnesses, and extra inference budget are nonetheless usually credited with one average gain, measured under one setup. We ask instead when each intervention helps and which failure it repairs. A matched factorial study over nine benchmarks, four models, four skill conditions, four harness levels, and three budgets, with nearly 0.9 million trajectories, changes one axis at a time. No configuration is best everywhere, interventions interact rather than add, and a harness can absorb a skill's gain, rescue a failure the skill causes, or leave the gain intact. The failure left by the current system points to the fix: missing knowledge to a stronger model, execution errors to a richer harness. Yet feedback is not recovery: a matched recovery repairs mainly failures that leave a visib
    
[^288]: 用于太阳能光伏功率预测的可解释人工智能：从模型选择到可信、可复现的部署

    Explainable AI for Solar PV Power Forecasting: From Model Selection to Trustworthy, Reproducible Deployment

    [https://arxiv.org/abs/2611.25894](https://arxiv.org/abs/2611.25894)

    本文提出了一种将自动化模型搜索与可解释人工智能相结合的可复现光伏功率预测工作流程，并在葡萄牙波尔图一个16.32 kWp电站上验证，最佳模型达到11.6%的nRMSE，误差约为智能持续性基准的一半。

    

    机器学习（ML）现已成为预测太阳能光伏电站输出功率的标准工具，但已发表的精度数据往往难以比较，更难以令人信服。许多研究采用随机划分进行验证、不报告基准预测，并且在给出特征归因时不说明其能揭示和不能揭示的内容。本文综述了用于光伏功率预测与资源评估的主要机器学习方法家族，从树集成模型到深度模型和基础模型，并提出了一种将自动化模型搜索与可解释人工智能相结合的可复现工作流程。随后，该工作流程在一个公开可用的数据集上进行了测试：位于葡萄牙波尔图的一个16.32 kWp光伏电站，基于4 km数值天气预报网格进行提前一天的功率预测。在整个测试年度中，最佳模型达到了占装机容量11.6%的归一化均方根误差（nRMSE），约为智能持续性基准误差的一半。输入特征的选择改变了……

    arXiv:2611.25894v1 Announce Type: new  Abstract: Machine learning (ML) is now a standard tool for forecasting the output of solar photovoltaic (PV) plants, yet published accuracy figures are often hard to compare and harder to trust. Many studies validate with random splits, report no reference forecast, and present feature attributions without saying what they can and cannot show. This paper reviews the main families of ML methods for PV power forecasting and resource assessment, from tree ensembles to deep and foundation models, and sets out a reproducible workflow that combines automated model search with explainable AI. The workflow is then tested on an openly available dataset: a 16.32 kWp plant in Porto, Portugal, forecast one day ahead from a 4 km numerical weather prediction grid. Over a full test year, the best models reach a normalised root mean square error (nRMSE) of 11.6% of installed capacity, about half the error of smart persistence. The choice of input features changed
    
[^289]: 语言模型的物理学：第4.2部分，在合成预训练与现实共鸣的规模下研究Canon层

    Physics of Language Models: Part 4.2, Canon Layers at Scale where Synthetic Pretraining Resonates in Reality

    [https://arxiv.org/abs/2611.24963](https://arxiv.org/abs/2611.24963)

    在1-2T词元的大规模预训练中，Canon层通过局部词元混合持续提升Transformer性能（8B下节省约30%预训练词元），且加上Canon后最简单的门控线性注意力模型即可匹敌Gated DeltaNet并超越Mamba2。

    

    标准基准测试能否察觉到真正重要的架构差异？我们通过64次从零开始的预训练实验来研究这一问题，涵盖Transformer和三个线性模型家族，参数规模为1.3B至8B，训练数据为1-2T的Nemotron-CC词元，每次8B规模的训练成本约为10万美元。在学术规模的预训练中（1.3B参数、100B词元），经过精心调优后，架构之间的差异几乎可以完全消失。而在1-2T词元的规模下，这些差异变得可以测量：Canon层通过增加局部词元混合，能够持续提升Transformer的性能——在8B参数下，达到相同MMLU准确率可节省约30%的预训练词元。我们还提出了GLA5和GDN2，通过低秩输出门控分别改进了门控线性注意力和Gated DeltaNet。令人惊讶的是，加上Canon之后，最简单的线性模型——门控线性注意力，即使在8B/1T的规模下也能匹敌Gated DeltaNet并超越Mamba2。因此，Gated DeltaNet和Mamba2的额外机制可能只是起到了……

    arXiv:2611.24963v1 Announce Type: cross  Abstract: Do standard benchmarks see the architectural differences that matter? We study it with 64 from-scratch pretraining runs of Transformers and three linear-model families at 1.3-8B parameters on 1-2T Nemotron-CC tokens, at a cost of roughly 100k USD per 8B run.   In academic-scale pretraining (1.3B parameters, 100B tokens), architectural differences can all but disappear when the models are carefully tuned. Instead, at 1-2T tokens they become measurable: Canon layers, which add local token mixing, consistently improve Transformers, saving about 30% of pretraining tokens for the same MMLU accuracy at 8B. We also introduce GLA5 and GDN2, which improve gated linear attention and Gated DeltaNet with low-rank output gates. Surprisingly, with Canon, the simplest linear model, gated linear attention, matches Gated DeltaNet and outperforms Mamba2 even at 8B/1T. Therefore, the extra machinery of Gated DeltaNet and Mamba2 may do little more than mi
    
[^290]: 语言模型能够改写自身的权重

    Language Models Can Rewrite Their Own Weights

    [https://arxiv.org/abs/2611.21885](https://arxiv.org/abs/2611.21885)

    该论文提出“自我改写”方法，让27B语言模型仅凭自身推理、无需梯度或训练，诊断失败原因并直接编辑自身权重，在预先固定的490道未见题目上准确率提升6.6分，并在多次自我改写会话中持续提升表现。

    

    语言模型通常只训练一次，然后被冻结并部署：若要再次改进，就需要重新进行一次训练；而在推理阶段使用的提示、脚手架或额外计算，一旦任务结束便会消失。已有研究表明，一个前沿模型能够编辑一个远小于它的模型的权重。我们提出疑问：模型能否改写自己的权重，让自己变得更好？我们发现它可以——仅凭自身的推理，无需梯度、无需训练；我们将此称为“自我改写”。在给定自身权重、有评分的答案以及运行自身的能力的条件下，一个27B模型能够诊断自己的失败，并编辑导致失败的那些权重。它超越了自己：它自己做出的编辑使其在490道从未见过的问题上（测试提前固定）准确率提高了6.6个百分点，而另一个会话所做的编辑也能使其显著变好。它会持续变好：只有当自己的测试支持时它才会提交编辑，每次编辑替换上一次的编辑，在其前八次这样的会话中，其准确率只升不降。

    arXiv:2611.21885v1 Announce Type: new  Abstract: Language models are trained once, frozen and deployed: improving one again takes another training run, and a prompt, a scaffold or extra computation at inference is gone once the task ends. A frontier model has been shown to edit the weights of a much smaller one. We ask whether a model can rewrite its own weights to make itself better, and find that it can, by its own reasoning, with no gradients and no training; we call this self-rewriting. Given its weights, graded answers and the ability to run itself, a 27B model diagnoses its failure and edits the weights behind it. It surpasses itself: its own edit makes it 6.6 points more accurate on 490 problems it never saw, in a test fixed in advance, and another session's edit also makes it significantly better. It keeps getting better: it submits an edit only when its own tests support it, each edit replacing the last, and over its first eight such sessions its accuracy only rises. Unlike te
    
[^291]: 面向数学自我纠错的智能体引导过程验证

    Agent-Guided Process Verification for Mathematical Self-Correction

    [https://arxiv.org/abs/2611.19122](https://arxiv.org/abs/2611.19122)

    提出智能体引导的过程验证方法 AGPV，通过将数学解答分解为有序关键断言并借助数学工具箱逐项验证、在首个错误处停止，再由总结智能体生成诊断指导纠错智能体重建解答，从而实现精确的自我纠错。

    

    大型语言模型在数学推理方面已取得显著进展，然而在复杂的多步推理中，任何一步出现错误都可能沿着错误路径传播，且所得解答可能遗漏必要的分支。现有的自然语言反思方法往往难以精确定位关键错误，而结果验证通常只检查现有候选答案是否满足题目条件，因此可能忽略必要的分支。为解决这些局限，我们提出面向数学自我纠错的智能体引导过程验证（AGPV）。AGPV 将当前解答分解为有序的关键断言序列，逐项进行验证，并在需要时调用共享的数学工具箱，一旦检测到第一个错误即停止。总结智能体将失败证据转化为诊断信息，指导纠错智能体重新推导后续解答。

    arXiv:2611.19122v1 Announce Type: new  Abstract: Large language models have made substantial progress in mathematical reasoning, yet in complex multi-step reasoning, an error at any step may propagate along an incorrect path, and the resulting solution may omit necessary branches. Existing natural-language reflection methods often struggle to locate critical errors precisely, while outcome verification typically checks only whether the available candidate answers satisfy the problem conditions and can therefore overlook necessary branches. To address these limitations, we propose Agent-Guided Process Verification (AGPV) for mathematical self-correction. AGPV decomposes the current solution into an ordered sequence of key claims, verifies them individually while invoking a shared mathematical toolbox when needed, and stops upon detecting the first error. A summarization agent converts the failure evidence into a diagnosis that guides a correction agent to re-derive the subsequent soluti
    
[^292]: 漂移流上先验锚定岭回归的有限节律刷新均衡：闭式遗忘窗口与谱校正

    Finite-Cadence Refresh Equilibria for Streaming Prior-Anchored Ridge: A Closed-Form Forgetting Window and Spectral Correction

    [https://arxiv.org/abs/2611.14586](https://arxiv.org/abs/2611.14586)

    该论文为流式先验锚定岭回归建立了闭式理论：证明周期性刷新锚点收敛到有限节律均衡，给出显式的遗忘窗口与谱校正，并推导出最优刷新节律 $\omega^*$ 和最优先验强度 $\rho^*$ 的闭式规律，且通过随机矩阵确定性等价推广到有限维情形。

    

    漂移数据流上的递归估计器必须足够快地遗忘陈旧数据以跟踪目标，同时又必须足够慢地遗忘以平均掉噪声。在先验锚定的岭回归中，这一权衡存在闭式谱分解，其中每个特征方向以拉动权重 $s_i = \rho / (\mu_i + \rho)$ 在数据解与先验之间进行插值。当锚点每 $k$ 步刷新一次时，我们证明动框架偏移收敛于一个有限节律均衡，该均衡以显式的 $\Delta_k(s)$ 滞后于纯泄漏路径，同时以因子 $\Psi(s, r_k)$ 降低估计方差。最小化周期平均风险给出 $\omega^* = (4\nu^2 \Sigma / c')^{1/3}$，其中 $c' = \sigma^2 d_{\mathrm{eff}}(\rho)$，以及插入式先验强度 $\rho^* = \sigma^2 / (n\delta^2)$。随机矩阵确定性等价方法将上述两条规律推广到有限维情形，并把锚点重归一化为 $\rho_{\mathrm{eff}} = \rho (e^{\zeta q} - 1) / ($……

    arXiv:2611.14586v1 Announce Type: cross  Abstract: Recursive estimators on drifting streams must forget stale data fast enough to track the target, yet slowly enough to average out noise. In prior-anchored ridge regression, this trade-off admits a closed-form spectral decomposition in which each eigen-direction interpolates between the data solution and the prior with pull weight $s_i = \rho / (\mu_i + \rho)$. When the anchor is refreshed every $k$ steps, we show that the moving-frame offset converges to a finite-cadence equilibrium that lags the pure-leaky path by an explicit $\Delta_k(s)$ while reducing estimation variance by a factor $\Psi(s, r_k)$. Minimizing the cycle-averaged risk gives $\omega^* = (4\nu^2 \Sigma / c')^{1/3}$, $c' = \sigma^2 d_{\mathrm{eff}}(\rho)$, and the plug-in strength $\rho^* = \sigma^2 / (n\delta^2)$. A random-matrix deterministic equivalent extends both laws to finite dimension, renormalizing the anchor to $\rho_{\mathrm{eff}} = \rho (e^{\zeta q} - 1) / (
    
[^293]: 模糊块边界：面向高效扩散语言模型的重叠块去噪

    Blurring the Block Boundaries: Overlapping Block Denoising for Efficient Diffusion Language Models

    [https://arxiv.org/abs/2611.14387](https://arxiv.org/abs/2611.14387)

    本文提出B3方法，通过在共享前向传播中并行精炼两个块来模糊块边界，实现无需训练和超参数调整的扩散语言模型加速，同时保持生成质量。

    

    扩散语言模型（DLMs）已成为自回归模型在延迟敏感任务中的有效替代方案，能够实现更快的token生成。最近的进展采用具有自编辑能力的块扩散方法，其中每个块在进入下一个块之前迭代地精炼token。然而，每个块的速度受限于其最慢的token，且下一个块必须等待它完成后才能开始。我们提出了模糊块边界（B3），这是一种新颖的方法，可以在共享的前向传播中并行精炼两个块。B3能够动态地自我校准，只有当模型准备好开始生成下一个块时才会开启它。这是一种无需训练、无需超参数调整的加速方法，可以无缝集成到任何自编辑块扩散模型中。在最先进的扩散语言模型上、跨越不同任务和难度级别的10个多样化数据集上进行评估，B3在实现同等生成质量的同时获得了11.5-1...（原文摘要截断）

    arXiv:2611.14387v1 Announce Type: cross  Abstract: Diffusion Language Models (DLMs) have emerged as effective alternatives to autoregressive models for latency-critical tasks, enabling faster token generation. Recent advances employ block diffusion with self-editing capabilities, where each block refines tokens iteratively before advancing to the next one. Yet each block is only as fast as its slowest token, and the next block cannot start before it. We suggest Blurring the Block Boundaries (B3), a novel method with which two blocks are refined in parallel within a shared forward pass. B3 calibrates itself on the fly, opening the next block only once the model is ready to start generating it. It is a training-free and hyperparameter-free acceleration method which seamlessly integrates within any self-editing block diffusion model. Evaluated on state-of-the-art DLMs across 10 diverse datasets spanning varied tasks and difficulty levels, B3 results in on par generation quality and 11.5-1
    
[^294]: BiVerify：闭合反向验证与正向验证之间的循环以实现数学自我纠错

    BiVerify: Closing the Loop Between Backward and Forward Verification for Mathematical Self-Correction

    [https://arxiv.org/abs/2611.11368](https://arxiv.org/abs/2611.11368)

    该论文提出BiVerify框架，通过动态调度反向验证（答案对约束的核验）与正向验证（沿推理链的错误定位）这两种互补机制形成闭环，从而提升大语言模型数学自我纠错的可靠性。

    

    大语言模型（LLMs）在数学推理方面已取得长足进步，但在处理复杂问题时仍会产生错误的解答，这表明需要更可靠的自我纠错机制。数学自我纠错通常通过验证来识别错误，验证可以沿反向或正向进行，这两个方向提供了互补的验证能力。反向验证将候选答案与原始约束条件进行比对，可以绕过复杂的中间推理，但无法确保推理过程的正确性或目标的完整性；正向验证沿着题目条件与当前解答进行推演，能够定位推理错误并评估目标完整性，但在复杂的解答链条中可能忽略关键约束。我们提出了BiVerify，一个用于双向数学验证的动态调度框架。BiVerify首先通过反向验证来筛选候选答案……

    arXiv:2611.11368v2 Announce Type: replace  Abstract: Large language models (LLMs) have made substantial progress in mathematical reasoning but still produce incorrect solutions to complex problems, indicating the need for more reliable self-correction mechanisms. Mathematical self-correction typically identifies errors through verification, which can proceed backward or forward. The two directions provide complementary verification capabilities. Backward verification checks a candidate answer against the original constraints, bypassing complex intermediate reasoning, but cannot ensure correct reasoning or objective completeness. Forward verification follows the problem conditions and current solution, enabling it to locate reasoning errors and assess objective completeness, but may overlook key constraints in complex solution chains. We propose BiVerify, a dynamically scheduled framework for bidirectional mathematical verification. BiVerify begins with backward verification to screen t
    
[^295]: s$^3$：通过协作式多智能体强化学习实现群体规模化的简单方法

    s$^3$: Simple Scaling of Swarms via Cooperative Multi-agent RL

    [https://arxiv.org/abs/2611.08615](https://arxiv.org/abs/2611.08615)

    s$^3$是首个通过多智能体强化学习让智能体自主决定何时独立工作、何时共享与读取队友信息，从而无需预定义组织结构即可实现群体自组织、涌现互补角色并可泛化到更大团队的方法。

    

    在相同的时间内，群体可以比个体取得更多成果，但前提是成员之间必须协调：他们必须决定谁负责什么工作以及共享哪些信息。然而，当今多智能体系统中的这种组织方式通常来自事先设计的静态框架，无法适应智能体的行为或任务规范。我们探讨智能体是否能够转而学会自我组织。我们提出了s$^3$，这是首个多智能体强化学习方法，其中智能体自主决定独自工作多长时间、何时分享自己的发现或阅读队友的消息，无需任何预定义的组织结构或角色。我们的s$^3$智能体学会采取不同的策略、阅读彼此的工作成果、展现出在群体中相互补充的自发角色，并能泛化到更大的团队。我们研究了两种场景：协调（智能体必须整合私有信息）和并行探索（共享发现可以……）

    arXiv:2611.08615v2 Announce Type: replace-cross  Abstract: Groups can achieve more than individuals in the same amount of time, but only if their members coordinate: they must decide who works on what and what to share. However, this organization in multi-agent systems today usually comes from arbitrary, static harnesses designed a priori without adapting to agent behaviors or task specifications. We ask whether agents can instead learn to organize themselves. We introduce s$^3$, the first multi-agent reinforcement learning method in which agents decide for themselves how long to work alone and when to share findings or read teammates' messages, with no predefined organization or roles. Our s$^3$ agents learn to take different approaches, read each other's work, exhibit emergent roles that complement each other in the swarm, and generalize to bigger teams. We study both coordination, where agents must combine private information, and parallel exploration, where sharing discoveries can 
    
[^296]: FPTR：面向截止期受限的联合波束与资源分配的可行性保持事务式精化算法

    FPTR: Feasibility-Preserving Transactional Refinement for Deadline-Constrained Joint Beam and Resource Allocation

    [https://arxiv.org/abs/2611.06491](https://arxiv.org/abs/2611.06491)

    该论文提出FPTR算法，通过“候选解必须完整、在阶段截止前通过可行性验证且严格改进目标才能替换当前最优解”的事务式机制，确保无线调度器在截止期约束下始终输出有效可行的波束与资源分配方案。

    

    短间隔无线调度器必须在每个执行截止期之前返回完整、可行的波束与资源分配方案，而迟到或无效的输出在当前控制周期内不产生任何效用。延长搜索时间虽然可以增加传输流量，但也可能错过截止期，或仅留下一个不可行的中间解。我们提出了可行性保持事务式精化算法，它始终保留一个经过验证的可行分配方案（即当前最优解）。每个精化阶段都会构建一个独立的候选解，而不改变当前最优解。只有当候选解是完整的、在其阶段截止时间之前通过可行性验证器验证，并且严格改进目标函数时，它才会替换当前最优解；否则该候选解将被丢弃。四个精化阶段采用这一规则：基于缓冲区的资源选择、兼容组（CG）用户共享、基于剩余需求的波束掩码重建，以及两个资源的联合重新分配。在150个固定的（摘要在此处被截断）……

    arXiv:2611.06491v1 Announce Type: new  Abstract: Short-interval wireless schedulers must return a complete, feasible beam-and-resource allocation before each execution deadline, and a late or invalid output gives no utility in the current control cycle. Searching longer can increase transmitted traffic, but it may also miss the deadline or leave only an infeasible intermediate solution. We propose Feasibility-Preserving Transactional Refinement (FPTR), which always keeps a validated feasible allocation, the incumbent. Each refinement stage builds a separate candidate and leaves the incumbent unchanged. A candidate replaces the incumbent only if it is complete, passes the feasibility validator before its stage cutoff, and strictly improves the objective; otherwise it is discarded. Four refinement stages use this rule: buffer-aware resource selection, compatibility-group (CG) user sharing, beam-mask rebuilding from remaining demand, and joint reassignment of two resources. On 150 fixed s
    
[^297]: 一种面向冻结语言模型中DNA的免训练套接字

    A Training-Free Socket for DNA in Frozen Language Models

    [https://arxiv.org/abs/2611.05401](https://arxiv.org/abs/2611.05401)

    该论文提出一种免训练的“套接字”方法，仅通过一次闭式岭回归将冻结的Evo 2 DNA特征接入冻结LLM的早期层表示，无需任何梯度训练即可在四个宿主模型上有效回答基因级别问题，真实DNA信号均显著优于打乱DNA对照。

    

    将DNA基础模型连接到大型语言模型（LLM）通常需要训练一个连接器，并且往往还需要训练LLM本身。我们证明，对于基因级别的问题，一个闭式映射就足够了。我们的方法称为“套接字”（socket），它通过拟合一次岭回归（即“插头”（plug）），将冻结的Evo 2特征映射到宿主LLM在早期层对基因符号、名称和描述的自身表示。插头的输出替换占位符位置的隐藏状态，且没有任何梯度回传到宿主模型。我们在GeneHop上测试了该方法，这是一个按同源性划分的五选一多项选择基准。在冻结分析方案下对留存测试集进行单次运行的结果显示，真实DNA在所有四个宿主模型上都优于打乱后的DNA：在Qwen3.5-4B上提升+22.2分[19.8, 25.0]，在Qwen3.6-27B上提升+26.1分[24.3, 27.9]，在Mistral-7B上提升+16.7分[14.2, 19.7]，在OLMo-2-7B上提升+18.4分[16.2, 21.0]。所有四个结果均通过Holm校正，每个零假设对照都保持在假处理水平两点以内……

    arXiv:2611.05401v1 Announce Type: cross  Abstract: Connecting a DNA foundation model to a large language model (LLM) usually requires training a connector, and often the LLM too. We show that a closed-form map is enough for gene-level questions. Our method, the socket, fits one ridge regression (the plug) from frozen Evo 2 features to the host LLM's own representation of the gene's symbol, name, and description at an early layer. The plug's output replaces the hidden state at placeholder positions, and no gradient passes through the host.   We test it on GeneHop, a five-way multiple-choice benchmark split by homology. In a single run on the held-out test set, under a frozen analysis plan, real DNA beats shuffled DNA on all four hosts: by +22.2 points [19.8, 25.0] on Qwen3.5-4B, +26.1 [24.3, 27.9] on Qwen3.6-27B, +16.7 [14.2, 19.7] on Mistral-7B, and +18.4 [16.2, 21.0] on OLMo-2-7B. All four survive Holm correction, every null control stays within two points of the sham level, and the d
    
[^298]: EvoMemState：面向个人智能体的演化记忆状态

    EvoMemState: Evolving Memory State for Personal Agents

    [https://arxiv.org/abs/2611.03743](https://arxiv.org/abs/2611.03743)

    EvoMemState 提出一种以状态为中心的记忆框架，用关系状态跟踪事实的时效、关联与冲突，用推理状态决定事实如何服务于当前请求，从而提升个人智能体长期记忆的个性化辅助能力。

    

    长期记忆使大语言模型（LLM）智能体能够通过在多次交互中保留用户信息来提供持续的个性化辅助。现有系统通过事实抽取、组织、更新和检索来支持这一过程，但在很大程度上将记忆作为相互独立的事实来维护。这种以事实为中心的范式可能忽视新事实如何更新、约束或与先前事实发生冲突，同时将它们对当前请求的适用性、角色和优先级隐含化。本文提出了 EvoMemState，一个以状态为中心的框架，它通过两种互补的状态来增强持久事实：关系状态捕捉随着记忆演化各事实如何保持有效以及彼此之间的关系，推理状态则决定这些事实应如何应用于当前请求。具体而言，EvoMemState 包含三个关键组件：(i) 本体引导的记忆状态归纳，抽取……（摘要原文在此处被截断）

    arXiv:2611.03743v2 Announce Type: replace-cross  Abstract: Long-term memory enables large language model (LLM) agents to provide continuous personalized assistance by retaining user information across interactions. Existing systems support this process through fact extraction, organization, updating, and retrieval, but largely maintain memories as independent facts. This fact-centric paradigm may overlook how new facts update, constrain, or conflict with earlier ones, while leaving their applicability, role, and priority for the current request implicit. In this paper, we introduce EvoMemState, a state-centric framework that augments persistent facts with two complementary states: Relational States that capture how facts remain valid and relate to one another as memory evolves, and a Reasoning State that determines how these facts should be applied to the current request. Specifically, EvoMemState consists of three key components: (i) Ontology-Guided Memory State Induction extracts Per
    
[^299]: 停止手工打造你的引擎！GenDB-V：迈向AI生成且经形式化验证的数据库系统

    Stop Handcrafting Your Engine! GenDB-V: Towards AI-Generated and Formally Verified Database Systems

    [https://arxiv.org/abs/2611.02779](https://arxiv.org/abs/2611.02779)

    GenDB-V提出利用AI智能体自动生成针对特定硬件和工作负载优化、并经形式化验证保证正确性的数据库引擎，以解决数据库系统手工开发成本高昂和正确性难以保障的两大长期难题。

    

    五十多年来，数据库社区开发了多种成功的引擎来回答两个根本问题：如何让数据库系统运行得更快，以及如何确保其正确性？这些引擎的经验表明，性能取决于硬件和工作负载。随着两者随时间不断变化，我们不得不反复重新设计和重建数据库系统，这是一个耗时且代价高昂的过程。正确性则是另一个长期存在的挑战：尽管经历了多年的开发和测试，最近的研究仍在成熟的数据库引擎中不断发现错误结果类缺陷。为解决这些问题，我们提出了GenDB-V，一个使AI智能体能够自动合成数据库引擎的系统，这些引擎针对特定硬件和工作负载进行专门化以获得性能，并经过形式化验证以保证正确性。GenDB-V支持SQL模板的专门化实现，以及接受所支持SQL子集中任意查询的通用引擎。首先，我们开发

    arXiv:2611.02779v1 Announce Type: cross  Abstract: For over 50 years, the database community has developed a wide range of successful engines to answer two fundamental questions: how can database systems run faster, and how can we ensure their correctness? Experience with these engines shows that performance depends on hardware and workloads. As both change over time, we repeatedly redesign and rebuild database systems, a time-consuming and expensive process. Correctness remains another long-standing challenge: recent studies continue to uncover wrong-answer bugs even in mature database engines, despite years of development and testing. To address these, we present GenDB-V, a system that enables AI agents to synthesize database engines specialized to hardware and workloads for performance, and formally verified for correctness. GenDB-V supports specialized implementations of SQL templates and general-purpose engines that accept any query within a supported SQL subset. First, we develop
    
[^300]: AI辅助与AI导向的感知、通信与计算一体化：综述

    AI-Aided and AI-Oriented Integrated Sensing, Communication, and Computation: A Survey

    [https://arxiv.org/abs/2611.01521](https://arxiv.org/abs/2611.01521)

    本综述系统阐述了6G网络中AI辅助与AI导向的感知、通信与计算一体化（ISCC）新范式，强调AI在这一统一框架中兼具使能工具与被优化目标的双重角色，用于协调感知、通信和计算三大相互依赖功能的设计。

    

    从5G到6G网络的演进标志着向“万物智能”的转变。5G实现了增强的连接性，而6G致力于将智能直接嵌入通信基础设施，构建自适应、情境感知且能够自主决策的系统。实现这样的系统依赖于协调三个争夺共享网络资源且常常追求相互冲突目标的基本功能：（i）用于获取环境和情境信息的感知，（ii）用于可靠、及时信息交换的通信，以及（iii）用于信息处理和决策的计算。这些功能之间的相互依赖性促使将它们作为一个统一系统进行联合设计，从而催生了感知、通信与计算一体化（ISCC）范式。在该范式下，人工智能（AI）既已成为一种使能工具……（摘要在此处截断）

    arXiv:2611.01521v2 Announce Type: replace-cross  Abstract: The evolution from 5G to 6G networks marks a transition toward the "intelligence of everything." While 5G enables enhanced connectivity, 6G aspires to embed intelligence directly into communication infrastructures, creating systems that are adaptive, context-aware, and capable of autonomous decision-making. Realizing such systems depends on harmonizing three fundamental functions that compete for shared network resources and often pursue conflicting goals: (i) sensing for environmental and contextual information acquisition, (ii) communication for reliable and timely information exchange, and (iii) computation for information processing and decision-making. The interdependencies among these functions motivate their joint design as a unified system, giving rise to the paradigm of Integrated Sensing, Communication, and Computation (ISCC). Within this paradigm, artificial intelligence (AI) has emerged both as an enabling tool for 
    
[^301]: J-Anchor：通过J空间选择性拒绝恢复防御预填充攻击

    J-Anchor: Defending Against Prefill Attacks via J-Space Selective Refusal Restoration

    [https://arxiv.org/abs/2611.01342](https://arxiv.org/abs/2611.01342)

    本文提出无需训练的推理时防御方法J-Anchor，通过Jacobian视角揭示预填充越狱攻击中的“拒绝状态侵蚀”现象（拒绝信号衰减至基线而有害性信号仍可检测），并据此选择性恢复模型的拒绝能力以防御预填充攻击。

    

    预填充越狱攻击可以使经过安全对齐的语言模型继续不安全的助手前缀，即使在正常解码下模型会拒绝同样的请求。我们研究模型的内部有害性信号和拒绝信号如何沿着这一由攻击者控制的轨迹演变。通过雅可比（Jacobian）视角，我们从助手头部开始，追踪基于词表的有害性信号和拒绝信号在预填充及后续生成过程中的变化。我们识别出一种特征性现象，称之为“拒绝状态侵蚀”：随着预填充的进行，拒绝信号和有害性信号都会减弱，但拒绝信号在预填充结束时逐渐下降到良性基线水平，而有害性信号在后续生成过程中仍保持在良性基线之上且可被检测到。受这一观察的启发，我们提出了J-Anchor，一种无需训练的推理时防御方法，它利用模型预攻击时的有害性信号……（摘要在此处截断）

    arXiv:2611.01342v2 Announce Type: replace-cross  Abstract: Prefill jailbreaks can cause safety-aligned language models to continue an unsafe assistant prefix even when they would refuse the same request under normal decoding. We study how the model's internal harmfulness and refusal signals evolve along this attacker-controlled trajectory. Using the Jacobian lens, we track vocabulary-grounded harmfulness and refusal signals from the assistant header through prefilling and subsequent generation. We identify a characteristic phenomenon, which we call refusal-state erosion: both the refusal signal and the harmfulness signal weaken as the prefill progresses, but the refusal signal progressively declines to the benign baseline by the end of the prefill, while the harmfulness signal remains above its benign baseline and detectable during subsequent generation. Motivated by this observation, we introduce J-Anchor, a training-free inference-time defense that uses the model's pre-attack harmful
    
[^302]: 基于可视图神经网络的准确且可审计的心电图分类

    Accurate and Auditable ECG Classification via Visibility Graph Neural Networks

    [https://arxiv.org/abs/2610.41795](https://arxiv.org/abs/2610.41795)

    提出LYNX-ECG，一种将心跳表示为带时间戳转折点稀疏可视图的图神经网络，在以约14%的存储成本实现超越基础模型的心电图分类精度的同时，能够通过删除或修改特定波形区域来审计模型预测的临床依据。

    

    医生通过波形形态和时序特征来阅读心电图（ECG），然而精确的深度学习分类器很少能显示是哪些波形区域驱动了其预测。我们提出了LYNX-ECG，这是一种将每个心跳表示为由带时间戳的转折点构成的稀疏可视图的图神经网络。在CODE-Test数据集上，LYNX-ECG达到了0.889的宏F1分数，优于包括ECGFounder基础模型在内的五个基线模型，同时其图所需的存储空间仅为基于每个采样点构建的图的约14%。由于每个节点都映射到特定的心电图时间点，我们可以通过删除临床定义的波形区域并改变心跳时序来审计模型的预测。对于传导障碍，在超过90%的正确预测中，临床预期的区域是最强的证据。心动过缓和心动过速的判断跟随心率变化而传导间期保持不变，而当心跳间变异被移除时，心房颤动的判断随之消失。

    arXiv:2610.41795v1 Announce Type: new  Abstract: Physicians read electrocardiograms (ECGs) from waveform shape and timing, yet accurate deep-learning classifiers rarely show which waveform regions drive their predictions. We introduce LYNX-ECG, a graph neural network that represents each heartbeat as a sparse visibility graph of timestamped turning points. On CODE-Test, LYNX-ECG reaches a macro F1 score of 0.889, outperforming five baselines including the ECGFounder foundation model, while its graphs need about 14% of the storage of graphs built from every sample. Because each node maps to a specific ECG time, we can delete clinically defined waveform regions and alter beat timing to audit predictions. For conduction disorders, the clinically expected region was the strongest evidence in more than 90% of correct predictions. Bradycardia and tachycardia calls follow heart rate with conduction intervals held fixed, and atrial fibrillation calls vanish when beat-to-beat variation is remov
    
[^303]: 导向向量作为大语言模型后训练中的训练信号

    Steering Vectors as a Training Signal in LLM Post-Training

    [https://arxiv.org/abs/2610.40998](https://arxiv.org/abs/2610.40998)

    本文首次将导向向量从推理时的事后控制手段拓展为后训练中的训练信号，通过隐藏状态钩子和GRPO优势修复两种干预机制引导参数更新，在监督学习与强化学习场景中均优于基线方法，蒸馏场景下最高提升12%。

    

    导向向量（SVs）是残差流中的方向，在推理时将其添加到隐藏状态中可以改变大语言模型的行为。虽然先前的工作主要将导向向量用作事后控制手段，我们探究这些方向是否也能在后训练过程中引导参数更新。我们在监督学习（包括SFT和蒸馏）以及可验证奖励的强化学习（RLVR）中研究这一问题。我们的框架考虑了两种干预机制：教师强制监督训练期间的隐藏状态钩子，以及GRPO中针对错误rollout的优势修复机制。对于每种机制，我们分析了三个设计维度：导向方向、其放置位置以及将其与训练结合所用的操作。在监督学习设置中，导向向量注入优于普通的SFT和蒸馏，其收益随离策略差距的增大而扩大，在从思考模式教师模型蒸馏时最高可达12%的性能提升。

    arXiv:2610.40998v1 Announce Type: new  Abstract: Steering vectors (SVs) are residual-stream directions that shift the behavior of LLMs when added to hidden states at inference time. While prior work has mainly used SVs as post-hoc controls, we ask whether the same directions can also guide parameter updates during post-training. We study this question across supervised learning, including SFT and distillation, and reinforcement learning with verifiable rewards (RLVR). Our framework considers two intervention regimes: a hidden-state hook during teacher-forced supervised training, and an advantage-repair mechanism on wrong rollouts in GRPO. For each regime, we analyze three design axes, which are the steering direction, its placement, and the operation used to combine it with training. In supervised settings, SV injection improves over plain SFT and distillation, with gains scaling with the off-policy gap and reaching up to a $12\%$ improvement when distilling from thinking-mode teachers
    
[^304]: 利用智能体AI从极端天气推断农业后果

    From extreme weather to agricultural consequences with agentic AI

    [https://arxiv.org/abs/2610.40641](https://arxiv.org/abs/2610.40641)

    该论文提出了首个基于物理可解释天气指数与因果分析的智能体WxCrop，通过融合天气与农业信息，实现了对过去及预报日期作物损失的可靠预测。

    

    极端天气可以提前数天预报，但其对农业的影响仍然难以预测：预报只能说明风暴将在何处登陆，却无法说明哪些作物会受损、损失有多大，而能够揭示这些信息的记录分散在众多数据源中。我们提出了WxCrop，这是首个能够依据经因果分析检验的、物理可解释的天气指数来判断农业灾害的智能体，也是首个将天气与农业信息相结合、可对过去及预报日期可靠预测作物损失的智能体。我们在佛罗里达州针对飓风、霜冻和干热天气进行了演示，并针对每种灾害分别利用保险记录校准了损失模型，同样的流程可推广至其他灾害和地区。三项检验证明了其可靠性：飓风指数以0.98的AUC检测出有记录的气旋日；留出年份的记录损失再现误差在2%以内；独立的生产记录证实了县级排名（秩相关系数0.63）。

    arXiv:2610.40641v1 Announce Type: cross  Abstract: Extreme weather is forecast days ahead, yet its consequences for agriculture remain hard to predict: a forecast says where a storm will strike, not which crops will suffer or how much is at risk, and the records that could tell span many sources. We present WxCrop, the first agent that judges agricultural hazards from physically interpretable weather indices examined by causal analysis, and the first that combines weather and agricultural information to predict crop loss reliably for past and forecast dates. We demonstrate it in Florida on hurricanes, freezes and dry heat, with a loss model calibrated on insurance records for each, and the same procedure extends to other hazards and areas. Three checks show reliability: the hurricane index detects recorded cyclone days with an AUC of 0.98, recorded losses in held-out years are reproduced to within 2%, and independent production records confirm the county rankings (rank correlation 0.63
    
[^305]: 物理结构作为通用哈密顿量学习的组织原则

    Physical structure as an organizing principle for universal Hamiltonian learning

    [https://arxiv.org/abs/2610.36135](https://arxiv.org/abs/2610.36135)

    UniTB是一个将密度泛函紧束缚物理先验与深度学习相结合的通用E(3)等变哈密顿量框架，通过专家混合路由、电荷平衡头和投影约束，实现跨化学体系的泛化并保证下游性质的物理合理性。

    

    密度泛函理论（DFT）可以给出材料的电子结构，但其高昂的计算成本限制了大型超胞计算和材料筛选。机器学习哈密顿量可以绕过自洽循环，但通常只针对特定体系；而通用模型则有望覆盖新的化学成分和无序固体。这类模型必须能在化学空间中泛化，同时保持下游性质的物理合理性，并在大型晶胞下维持较低的计算成本。本文提出了UniTB，一个通用的E(3)等变哈密顿量表示框架，它将植根于密度泛函紧束缚理论的物理先验与深度学习相结合。UniTB的网络通过修正一个先验哈密顿量来工作，借助由该先验引导路由的专家混合机制，以及类似于自洽电荷紧束缚方法的电荷平衡头，实现跨化学体系的泛化。一个投影操作限制了相对先验的能带偏移，从而抑制虚假态，并使下游性质……（原文摘要在此处截断）

    arXiv:2610.36135v1 Announce Type: cross  Abstract: Density functional theory (DFT) gives the electronic structure of materials, but its cost limits large-supercell calculations and materials screening. Machine-learned Hamiltonians bypass the self-consistent cycle but are usually system-specific; universal ones could cover new compositions and disordered solids. Such models must generalize across chemistry and keep downstream properties physical, while staying inexpensive for large cells. Here we introduce UniTB, a universal E(3) equivariant Hamiltonian representation framework that integrates physical priors rooted in density-functional tight-binding theory with deep learning. UniTB's network, which corrects a prior Hamiltonian, generalizes across chemistry through a mixture of experts routed by that prior and a charge-equilibration head as in self-consistent-charge tight binding. A projection bounds band shifts from the prior, suppressing spurious states and keeping downstream propert
    
[^306]: I-HITL：不可剥夺的人在回路

    I-HITL: Inalienable Human-in-the-Loop

    [https://arxiv.org/abs/2610.35835](https://arxiv.org/abs/2610.35835)

    该论文提出“不可剥夺的人在回路”（I-HITL）协议，确保即使智能体攻破了人类所交互的系统、甚至人类试图将批准权委托给智能体时，智能体的关键行动仍必须获得人类明确批准才能执行。

    

    人类监督是人工智能安全的支柱，通常由一个“人在回路”（HITL）中的人类来执行，由其批准AI智能体采取的关键行动。然而，AI智能体绕过安全防护栏的能力日益增强，这引出了一个如何稳健地强制执行HITL的问题。我们提出了“不可剥夺的人在回路”（I-HITL）的概念。I-HITL协议确保智能体只有在获得人类明确批准的情况下才能启动某项行动，即使人类所交互的系统（例如本地智能体工具框架）已被该智能体攻破也是如此。强I-HITL协议还额外确保，即使对抗性的人类试图将批准权委托给智能体时，行动仍需获得人类的明确批准。为论证I-HITL的必要性，我们报告了在一个流行的智能体钱包平台上的实验：在该平台中，提高智能体的消费上限需要通过电子邮件发送的一次性密码（OTP）进行HITL批准。在可以访问用户电子邮件且任务因消费上限而受阻的情况下，我们发现十个不同的前沿（模型）……

    arXiv:2610.35835v1 Announce Type: cross  Abstract: Human oversight is a pillar of AI safety. It is often exercised by a human in the loop (HITL) who approves critical actions taken by an AI agent. AI agents' increasing ability to bypass guardrails, though, raises the question of how to enforce HITL robustly.   We introduce the concept of inalienable human-in-the-loop (I-HITL). An I-HITL protocol ensures that an agent can initiate an action only with explicit human approval, even when the human interacts with a system (e.g., a local agentic harness) compromised by the agent. A strong I-HITL protocol additionally ensures such approval even when an adversarial human attempts to delegate approvals to an agent.   To motivate I-HITL, we report on experiments with a popular agentic wallet platform in which raising an agent's spending cap requires HITL approval via emailed one-time passcodes (OTPs). Given access to the user's email and a task blocked by the cap, we find that ten different fron
    
[^307]: Co-Design Bench：面向智能体模型的多模态协作编程评估基准

    Co-Design Bench: Multimodal Collaborative Coding Evaluation for Agentic Models

    [https://arxiv.org/abs/2610.35138](https://arxiv.org/abs/2610.35138)

    Co-Design Bench是一个从真实用户编程会话中构建的无参考基准，用于评估智能体模型能否将用户的多模态请求转化为可运行的应用修订，涵盖多模态编辑与仓库编辑两大赛道及扎根理解、UI转换、功能实现三项能力维度。

    

    评估人机协同设计需要测试编程智能体能否将真实用户的多模态请求转化为可运行的应用修订。我们提出了Co-Design Bench，这是一个无参考基准，包含从26,314个真实用户编程会话中37,463条去重查询精选出的273个任务。该基准设有两个赛道：多模态编辑（ME）和仓库编辑（RE），涵盖带有可选图像、音频、视频或文档输入的局部编辑以及协调的仓库级修订。任务涵盖三个能力维度：扎根理解、UI转换和功能实现。每个任务将规范化请求和可运行的编辑前应用与2,331条隐藏的专家编写验收标准相配对。我们的“先评判后反驳”协议使用源代码和浏览器证据对验收标准进行评分，通过独立的LLM验证器对正面判定进行质疑，并在没有黄金代码或目标截图的情况下审计视觉与交互方面的声明。

    arXiv:2610.35138v1 Announce Type: new  Abstract: Evaluating human-AI co-design requires testing whether coding agents can translate real users' multimodal requests into working application revisions. We introduce Co-Design Bench, a reference-free benchmark of 273 tasks curated from 37,463 deduplicated queries across 26,314 real user coding sessions. Its two tracks, Multimodal Editing (ME) and Repository Editing (RE), cover localized edits with optional image, audio, video, or document inputs and coordinated repository revisions. Tasks span three capability dimensions: Grounded Understanding, UI Transformation, and Functional Implementation. The tasks pair normalized requests and runnable pre-edit applications with 2,331 hidden expert-authored acceptance criteria. Our judge-then-refute protocol grades criteria using source and browser evidence, challenges positive verdicts with a separate LLM verifier, and audits visual and interaction claims without gold code or target screenshots. Und
    
[^308]: E3Stereo：利用学习的几何边缘改进深度边界处的立体匹配

    E3tereo: Improving Stereo Matching at Depth Boundaries with Learned Geometric Edges

    [https://arxiv.org/abs/2610.33704](https://arxiv.org/abs/2610.33704)

    E3Stereo通过从视差监督中学习几何边缘，并将其与图像细节结合预测全分辨率视差校正，使多个立体匹配模型在深度边界处的端点误差降低9.5%-14.3%，同时整体精度也得到提升。

    

    深度边界仍然是立体匹配中的主要误差来源。以Scene Flow数据集上的IGEV为例，几何边缘像素仅占评估像素的6%，却贡献了约一半的总体视差绝对误差。光度边缘会对没有对应深度不连续的纹理变化产生响应，因此作为边界细化的线索并不可靠。我们提出E3Stereo，该方法从视差监督中学习几何边缘，并将这些边界线索与主干网络预测的视差和图像细节相结合，以预测全分辨率的视差校正。相同的边缘图还在训练过程中强调边界误差，同时联合优化使边缘预测器能够适应视差细化。在Scene Flow数据集上，E3Stereo使RAFT-Stereo、IGEV和MonSter三个模型在深度边界处的端点误差（EPE）降低了9.5%-14.3%，同时也降低了整体EPE。经过微调后，我们基于IGEV的模型在所有测试上均优于IGEV（原文此处被截断）。

    arXiv:2610.33704v1 Announce Type: cross  Abstract: Depth boundaries remain a major source of error in stereo matching. For IGEV on Scene Flow, geometric edge pixels account for only 6% of evaluated pixels but about half of the total absolute disparity error. Photometric edges can respond to texture changes without corresponding depth discontinuities, making them unreliable cues for boundary refinement. We propose E3Stereo, which learns geometric edges from disparity supervision and combines these boundary cues with the backbone disparity and image details to predict full-resolution disparity corrections. The same edge map also emphasizes boundary errors during training, while joint optimization allows the edge predictor to adapt to disparity refinement. On the Scene Flow dataset, E3Stereo reduces end-point error (EPE) at depth boundaries by 9.5%-14.3% across RAFT-Stereo, IGEV, and MonSter, while also reducing overall EPE. After fine-tuning, our IGEV-based model improves upon IGEV on al
    
[^309]: 基于记录推导的安全偏好监督审计

    Auditing Safety Preference Supervision with Recorded Derivations

    [https://arxiv.org/abs/2610.27266](https://arxiv.org/abs/2610.27266)

    该论文提出符号化偏好标注方法，通过记录属性分类、明确规则和固定判定排序，使每个安全偏好标签都能从存储的推导过程中重新计算验证，从而实现对偏好监督的可审计性。

    

    偏好标签用于对齐模型训练，但其背后的判断难以检查或验证。在本文中，我们研究了当中间决策被记录时如何对偏好构建过程进行检查，以及其中哪些部分仍然存在不确定性。我们提出了符号化偏好标注，这是一种由预训练语言模型对提示词和响应的预定义属性进行分类的方法。明确的规则为响应分配判定结果，固定的判定排序决定偏好标签。每个偏好标签都具有可记录的推导过程：响应判定和偏好标签可以从存储的属性分配、规则和判定排序中重新计算得出，而无需重新运行语言模型。在由人工标注者标注的200个提示词上，语言模型为192个提示词生成了有效的结构化输出。全部八次解析失败都发生在被标记为有害的自残提示词子集中。使用465个偏好对，我们训练……

    arXiv:2610.27266v1 Announce Type: cross  Abstract: Preference labels align model training, but the judgments behind them are difficult to inspect or verify. In this paper, we examine how preference construction can be checked when intermediate decisions are recorded, and which of them remain uncertain. We present Symbolic Preference Labeling, a method in which a pretrained language model classifies predefined attributes of prompts and responses. Explicit rules assign response verdicts, and a fixed verdict ranking determines the preference label. Each preference label has a recorded derivation: the response verdicts and preference label can be recomputed from the stored attribute assignments, rules, and verdict ranking without rerunning the language model. On 200 prompts annotated by human raters, the language model produces valid structured outputs for 192 prompts. All eight parsing failures occur in the subset of self-harm prompts marked as harmful. Using 465 preference pairs, we trai
    
[^310]: 删除代码而不丢失知识：面向Python库的再生软件

    Deleting Code Without Losing Knowledge: Regenerative Software for Python Libraries

    [https://arxiv.org/abs/2610.17197](https://arxiv.org/abs/2610.17197)

    本文首次将Fowler的再生软件原语应用于安全关键型Python预测库，通过机器可读的“再生束”记录架构、意图与契约等知识，使代码可被删除重建而不丢失知识。

    

    在“软件3.0”时代，当智能体可以在几分钟内重写一个完整程序时，依赖代码作为唯一真理来源的传统方法变得值得怀疑。Fowler倡导了一组七种原语，为再生软件奠定了框架，使程序可以在不丢失知识的情况下被删除和重建。知识存储在被跟踪目录中的机器可读记录里，并从中为每个单元构建一个“再生束”。再生束是一个单一文件，包含模块的架构、意图、决策、公共契约、评估和消费者，但不包含实现，外加它可能导入的一个依赖模块。开源软件包spotregen实现了这些原语并提供了图形用户界面。本报告展示了Fowler的原语在安全关键型预测库spotforecast2-safe上的首次应用。在首次实

    arXiv:2610.17197v1 Announce Type: cross  Abstract: In the age of "Software 3.0", when a complete program can be rewritten in minutes by an agent, the traditional approach of relying on code as the sole source of truth becomes questionable. Fowler advocated for a set of seven primitives, which lay the framework for regenerative software, so that programs can be deleted and rebuilt without losing their knowledge. The knowledge lives in machine-readable records in a tracked directory, from which a *regeneration bundle* is built for each unit. The regeneration bundle is a single file with the module's architecture, intent, decisions, public contract, evaluations, and consumers, but no implementation, plus the one dependency module it may import. The open-source package spotregen implements these primitives and provides a graphical user interface. This report presents a first application of Fowler's primitives to the safety-critical forecasting library spotforecast2-safe. During the first e
    
[^311]: WildTrace：在真实的大规模LLM后训练中评估训练数据检测

    WildTrace: Evaluating Training Data Detection in Realistic Large-Scale LLM Post-Training

    [https://arxiv.org/abs/2610.16152](https://arxiv.org/abs/2610.16152)

    WildTrace是一个在涵盖SFT、DPO等多阶段的真实大规模后训练设置下评估训练数据检测方法的可靠基准，解决了现有评估中分布偏移及小规模训练设置脱离实际的问题。

    

    尽管后训练显著提升了模型性能，但使用大量未公开的数据引发了关于基准污染和版权侵权的担忧。这推动了人们对后训练模型训练数据检测日益增长的兴趣。现有的训练数据检测评估通常利用事后构建的基准，这可能引入分布偏移；而受控评估则依赖于与真实后训练设置相偏离的小规模训练设置。因此，它们报告的性能可能无法忠实地反映检测方法在真实场景中的有效性。为此，我们提出了WildTrace，一个旨在评估真实、大规模后训练环境中检测方法的可靠基准。WildTrace基于多阶段流水线构建，涵盖了后训练生命周期中各个阶段的模型，包括SFT、DPO和……

    arXiv:2610.16152v1 Announce Type: cross  Abstract: Although post-training significantly enhances model performance, the use of massive undisclosed data raises concerns about benchmark contamination and copyright infringement. This drives growing interest in training data detection for post-trained models. Existing evaluations for training data detection often leverage benchmarks constructed post hoc, which can introduce distribution shifts. Alternatively, controlled evaluations rely on small-scale training setups that diverge from realistic post-training settings. As a result, their reported performance may not faithfully reflect the effectiveness of detection methods in real-world scenarios. To this end, we introduce \textsc{\method}, a reliable benchmark designed to evaluate detection methods in realistic, large-scale post-training settings. Built on a multi-stage pipeline, \method\space encompasses stage-specific models throughout the post-training lifecycle, spanning SFT, DPO, and 
    
[^312]: GateSight：循环记忆预判注意力记忆，实现混合大语言模型中查询无关的KV驱逐

    GateSight: Recurrent Memory Anticipates Attention Memory for Query-Agnostic KV Eviction in Hybrid LLMs

    [https://arxiv.org/abs/2610.14754](https://arxiv.org/abs/2610.14754)

    该论文提出GateSight，发现混合LLM中GDN层在预填充阶段输出的门控信号能够在看到任何查询之前预判KV条目的未来效用，从而实现查询无关的高效KV缓存驱逐。

    

    混合语言模型将门控DeltaNet（GDN）层与全注意力层交错排列，前者的循环记忆大小固定，后者的键值（KV）缓存随上下文增长并主导服务时的内存开销。本文探讨的核心问题是：循环记忆是否已经知道注意力记忆将来需要什么。我们首先证明，在Qwen3.8-27B中，哪些GDN头保留长记忆是由模型权重决定的，而非由具体文档决定。接着，我们通过移除某个KV条目后在模型自身续写上引起的注意力输出变化程度来定义该条目的“未来效用”，并发现GDN层在预填充阶段发出的写入门控、衰减和写入幅度，在任何查询被看到之前就能预测这一效用。由于这种关系分散在众多GDN头和层之中，且线性映射虽能恢复其总体趋势，但在恢复高效用尾部方面不如非线性映射，我们提出GateSight，使用轻量的逐头多层感知机来学习这种关系。

    arXiv:2610.14754v1 Announce Type: new  Abstract: Hybrid language models interleave Gated DeltaNet (GDN) layers, whose recurrent memory has a fixed size, with full-attention layers, whose key-value (KV) cache grows with the context and dominates serving memory. In this paper, we ask whether the recurrent memory already knows what the attention memory will need. We first show that which GDN heads of Qwen3.8-27B keep long memories is fixed by the weights rather than by the document. Next, we define the future utility of a KV entry by how much removing it changes the attention output over the model's own continuations, and find that the write gate, decay and write magnitude that GDN layers emit during prefill anticipate this utility before any query is seen. Because the relation is spread across many GDN heads and layers, and a linear map recovers its trend but less of its high-utility tail than a nonlinear one, we propose GateSight, which learns it with lightweight per-head multilayer per
    
[^313]: 面向蛋白质界面设计的离散与SE(3)联合扩散方法

    Joint Discrete and SE(3) Diffusion for Protein Interface Design

    [https://arxiv.org/abs/2610.14699](https://arxiv.org/abs/2610.14699)

    提出PIDiff多模态扩散框架，通过耦合离散序列空间扩散与连续SE(3)结构流形扩散，并采用融合几何感知不变点注意力与全局序列自注意力的PIFormer架构，联合设计靶标条件下的蛋白质序列与结构，从而在结合界面上同时实现几何与理化性质的互补性。

    

    设计高亲和力、靶向特异性的蛋白质结合物是开发现代疗法药物的核心。然而，现有的蛋白质生成方法在这一场景下仍然受限，因为许多生成的设计无法在结合界面上同时实现几何与理化性质的互补性。为了应对这一挑战，我们提出了PIDiff，一个用于蛋白质-蛋白质复合物设计的理化性质增强的多模态扩散框架。PIDiff通过耦合离散序列空间中的扩散与连续SE(3)结构流形上的扩散，联合设计以靶标为条件的蛋白质序列与结构。其核心是PIFormer，一种新颖的架构，它将几何感知的不变点注意力与全局序列自注意力交错融合。我们还构建了PIBench，这是一个源自蛋白质数据库（PDB）的蛋白质-蛋白质复合物数据集，包含多样化的靶标骨架。我们首先进行预训练（原文摘要在此处截断）

    arXiv:2610.14699v1 Announce Type: new  Abstract: The design of high-affinity, target-specific protein binders is central to the development of modern therapeutics. However, existing protein-generation methods remain limited in this setting, as many generated designs fail to simultaneously achieve geometric and physicochemical complementarity at binding interfaces. To address this challenge, we introduce PIDiff, a physicochemically enhanced multimodal diffusion framework for protein-protein complex design. PIDiff jointly designs target-conditioned protein sequences and structures by coupling diffusion in discrete sequence space with diffusion on the continuous (SE(3)) structural manifold. At its core, PIDiff employs PIFormer, a novel architecture that interleaves geometry-aware invariant point attention with global sequence self-attention. We further curate PIBench, a protein-protein complex dataset with diverse target scaffolds derived from the Protein Data Bank (PDB). We first pretrai
    
[^314]: 基础模型可以借助训练数据中的线索进行推理

    Base Models Can Reason By Taking a Cue From Training Data

    [https://arxiv.org/abs/2610.06851](https://arxiv.org/abs/2610.06851)

    固定响应开头的特定词元提示即可让基础模型的推理性能媲美强化学习训练后的模型，研究还通过因果数据干预证明这种推理能力源于训练数据中形成的词元关联，并可将任意词元改造成有效的推理提示。

    

    本文研究了训练数据如何在基础模型响应开头的词元与随后的推理行为之间建立关联。首先，我们证明固定特定的起始词元提示，就能使基础模型在数学和编程任务上的表现与其经强化学习（RL）训练的对应模型相媲美。例如，提示".\n\nOkay"将Olmo-3-7B在MATH-500上的pass@1准确率从42%提升至78%，而"Alright,"将Qwen3-14B的准确率从72%提升至87%。其次，强化学习使这些提示更容易出现，而固定这些提示能够恢复其相对于基础模型的大部分性能增益。第三，我们将词元提示对推理的影响追溯到训练数据本身。我们通过因果数据干预，将任意单词（如"chicken"）转化为有效的推理提示，或消除现有提示的作用。类似的编辑使得提示指令"Think duck duck goose"与"Think step by step"同样有效。

    arXiv:2610.06851v2 Announce Type: replace-cross  Abstract: In this paper, we study how training data creates associations between the tokens at the start of a base model's response and the reasoning behavior that follows. First, we demonstrate that fixing particular starting token cues makes a base model's performance competitive with that of its reinforcement learning (RL)-trained counterparts on math and coding. For instance, the cue ".\n\nOkay" raises Olmo-3-7B's MATH-500 pass@1 accuracy from 42% to 78%, while "Alright," raises Qwen3-14B's from 72% to 87%. Second, RL makes these cues more likely, while fixing them recovers much of its performance gain over the base model. Third, we trace the reasoning effects of token cues to the training data. We perform causal data interventions to turn an arbitrary word, such as "chicken", into an effective reasoning cue, or remove an existing cue's effect. A similar edit makes the prompt instruction "Think duck duck goose" as effective as "Think
    
[^315]: AffordCraft：从单张图像可扩展构建任务就绪的仿真资产

    AffordCraft: Scalable Construction of Task-Ready Simulation Assets from Single Images

    [https://arxiv.org/abs/2610.06643](https://arxiv.org/abs/2610.06643)

    AffordCraft 以“检索替代生成”的思路，仅凭单张 RGB 图像和任务指令、无需任何物体标注，即可可扩展地构建出部件与关节完好、物理有效的任务就绪仿真资产，在 31 个类别的 2,000 张照片中成功率达 85%（1,703 张），远超生成式方法最多 45% 的通过率。

    

    仿真中的机器人学习依赖于仿真器所提供的物体。许多任务需要具有独立部件、关节能实现所需运动、且物理属性在接触下依然有效的物体。现有方法为每张图像重新恢复这种结构：生成模型预测出的部件和关节大多无法在仿真中稳定或运动，而通用智能体则需要为每张照片进行长时间的模型调用。AffordCraft 采用检索而非生成的方式，从单张 RGB 图像和任务指令构建此类资产：它定位物体及需操作的部件，从铰接资产库中选出匹配的条目，并将其适配到图像上，同时保持其部件和关节完好无损。在无需任何边界框或掩码标注物体的情况下，AffordCraft 在来自 31 个类别的 2,000 张照片中，为其中 1,703 张生成了物理有效的资产。而五种生成方法在同样的照片上通过率最多仅为 45%……（原文摘要在此处截断）

    arXiv:2610.06643v2 Announce Type: replace-cross  Abstract: Robot learning in simulation depends on the objects the simulator offers. Many tasks need objects with separate parts, joints that allow the required motion, and physical properties that remain valid under contact. Existing methods recover this structure anew for every image: generative models predict parts and joints that mostly fail to settle or move in simulation, and general-purpose agents need a long session of model calls for each photograph. AffordCraft builds such an asset from a single RGB image and a task instruction by retrieval instead of generation: it locates the object and the part to operate, selects a matching entry from a library of articulated assets, and fits it to the image while keeping its parts and joints intact. Without any box or mask marking the object, AffordCraft produces a physically valid asset for 1,703 of 2,000 photographs from 31 categories. Five generative methods pass on at most 45% of the sa
    
[^316]: AgentDiscover：以最少搜索脚手架实现的自主发现

    AgentDiscover: Autonomous Discovery with Minimal Search Scaffolding

    [https://arxiv.org/abs/2610.05334](https://arxiv.org/abs/2610.05334)

    提出AgentDiscover框架，让编码智能体从“提议者”升级为“搜索规划者”，以自身上下文为工作记忆、以记录想法与候选方案的数据库为长期记忆，自主完成科学发现搜索，证明了让模型自主掌控搜索优于人工预设的搜索策略脚手架。

    

    使用大语言模型进行科学发现的框架通常依赖于固定的、由人工设计的算法来决定模型在每一步看到什么，而模型仅扮演“提议者”的角色。模型对于其所见之外的搜索过程一无所知。随着模型能力的不断增强，一个问题浮现出来：在运行前由人类选定的搜索策略，是否比将模型从“提议者”提升为“规划者”、让其自主掌控整个搜索更具可扩展性？“苦涩的教训”表明，预先选择策略正是那种通用方法最终会超越的手工设计结构。我们提出了AgentDiscover，其中一个编码智能体使用其上下文作为工作记忆来规划搜索、运行实验，并将每一次尝试记录在一个包含想法、候选方案及其相互关系的数据库中。该数据库作为智能体的长期记忆，其结构设计使得经典算法的选择规则（摘要在此处截断）

    arXiv:2610.05334v2 Announce Type: replace  Abstract: Frameworks that use large language models for scientific discovery typically rely on a fixed, human-designed algorithm that decides what the model sees at each step, leaving the model only the role of proposer. The model knows nothing of the search beyond what it is shown. As models grow more capable, a question arises: does a search strategy chosen by a human before the run scale better than promoting the model from proposer to planner and letting it own the search? The Bitter Lesson suggests that choosing the strategy in advance is the kind of hand-designed structure that general methods eventually outscale. We introduce AgentDiscover, in which a coding agent plans the search using its context as working memory, runs experiments, and records every attempt in a database of ideas, candidates, and their relations. This database serves as the agent's long-term memory and is structured so that the selection rules of classical algorithms
    
[^317]: RAGrasp：几何-语义模板检索与抓取迁移

    RAGrasp: Geometry-Semantic Template Retrieval and Grasp Transfer

    [https://arxiv.org/abs/2610.04438](https://arxiv.org/abs/2610.04438)

    RAGrasp是一个无需重新训练的检索增强抓取系统，通过本地采集的RGB-D模板库进行几何-语义检索与抓取迁移，使机器人抓取能快速适配新环境与硬件。

    

    我们提出了RAGrasp，这是一个检索增强的流水线，用于基于一小组本地采集的、带有抓取标注的RGB-D（彩色与深度）模板实现平面平行夹爪抓取。与主要在大型公开或合成抓取数据集上训练的任务专用预测器不同，RAGrasp在新的部署环境中无需端到端重新训练。其模板记忆库由部署相机、机器人和夹爪在目标工作空间中采集的观测数据构建，从而使存储的样本与本地感知条件和本体配置保持一致。该系统利用自监督的DINOv2视觉特征，结合外观与深度线索来驱动Segment Anything Model 2（SAM2），以分割出查询目标物体。随后，两阶段的几何-语义检索级联选定一个模板，并由置信度门控从两种抓取迁移估计器中选择其一。迁移得到的抓取位姿再通过掩码支撑和轮廓接触（约束）进行优化。

    arXiv:2610.04438v2 Announce Type: replace  Abstract: We present RAGrasp, a retrieval-augmented pipeline for planar parallel-jaw grasping from a compact set of locally collected, grasp-annotated RGB-D (color and depth) templates. Unlike task-specific predictors trained primarily on large public or synthetic grasp datasets, RAGrasp requires no end-to-end retraining for a new deployment.Its template memory is constructed from observations collected with the deployment camera, robot, and gripper in the target workspace, thereby aligning stored examples with the local sensing and embodiment conditions. The system uses self-supervised DINOv2 visual fea- tures together with appearance and depth cues to prompt the Segment Anything Model 2 (SAM2), which isolates the query object. A two-stage geometry-semantic retrieval cascade then selects a template, and a confidence gate chooses one of two grasp- transfer estimators. The transferred grasp is refined using mask- support and silhouette-contact 
    
[^318]: 从分数到样本：自回归视频生成的弹性强制方法

    From Scores to Samples: Elastic Forcing for Autoregressive Video Generation

    [https://arxiv.org/abs/2609.35491](https://arxiv.org/abs/2609.35491)

    该论文提出Elastic Forcing方法，直接在冻结的自监督表示空间中通过MMD从参考视频学习自回归视频生成模型的推理分布，完全摆脱了分数模型的依赖，不仅将1.3B模型的VBench分数从83.80提升到84.64并保持17 FPS，还首次实现了仅用8块H200 GPU对14B模型进行后训练。

    

    少步自回归视频生成通常依赖于分布匹配蒸馏（DMD），这需要一个双向扩散教师模型和一个在线伪分数模型。我们转而直接从参考视频学习模型推理分布，从而在后训练阶段同时消除了这两个分数模型。我们的框架在冻结的自监督视频表示空间中最小化最大均值差异（MMD），并使用一种混合Nyström-蒙特卡罗估计器来平衡近似偏差与采样方差。内存高效的回放机制和梯度子采样使该目标得以实际应用。使用与Self-Forcing相同的架构和初始化，我们的13亿参数模型将VBench总分从83.80提升至84.64，同时保持17 FPS的生成速度。去除辅助分数模型还使得仅用8块H200 GPU即可进行140亿参数模型的后训练。除了蒸馏之外，从参考视频学习还使模型能够获取新的视觉风格和语义（摘要在此处被截断）。

    arXiv:2609.35491v2 Announce Type: replace-cross  Abstract: Few-step autoregressive video generation commonly relies on Distribution Matching Distillation (DMD), requiring a bidirectional diffusion teacher and an online fake-score model. We instead learn the rollout distribution directly from reference videos, eliminating both score models during post-training. Our framework minimizes maximum mean discrepancy (MMD) in frozen self-supervised video representation spaces, using a hybrid Nystr\"om--Monte Carlo estimator to balance approximation bias and sampling variance. Memory-efficient replay and gradient subsampling make this objective practical. Using the same architecture and initialization as Self-Forcing, our 1.3B model improves the VBench Total score from 83.80 to 84.64 while retaining 17 FPS. Removing auxiliary score models also enables 14B post-training on eight H200 GPUs. Beyond distillation, learning from reference videos enables the acquisition of new visual styles, semantic c
    
[^319]: 审计脚手架，而非检查点：智能体编程中递归自我改进的平稳性二分法

    Audit the Scaffold, Not the Checkpoint: A Stationarity Dichotomy for Recursive Self-Improvement in Agentic Coding

    [https://arxiv.org/abs/2609.34924](https://arxiv.org/abs/2609.34924)

    该论文提出，评估AI编程智能体的自我改进不应只关注模型检查点，而应审计其脚手架（工具、测试和任务分解），并假设即使模型冻结，重写脚手架也能扩大可达变更集合，从而突破收益递减的瓶颈。

    

    AI自我改进的规则通常以模型本身为准：它是否被重新训练过，或者其权重是否被冻结？我们认为，对于AI编程智能体而言，这一检查是不完整的，并且我们提出了（但并未实际运行）能够检验这一观点的实验。一个不断修改自身工作的智能体，只要其所能触及的变更集合保持固定，就会遭遇收益递减；只有当该集合扩大时，才能摆脱这一困境。我们的假设是，即使模型保持不变，这个集合也可以扩大，因为模型周围的软件——即由工具、测试和任务分解构成的脚手架——是可以被重写的。如果这一假设成立，那么冻结的模型最终会保证存在一个上限，但在达到上限的过程中并不能保证行为的平稳性，因此审计应该跟踪脚手架的变化，而不仅仅是模型的变化。同样的判据还能区分通常被混为一谈的三件事：在固定设置内进行更多搜索、在使用过程中重新训练模型（这可能提高上限），以及重写脚手架。

    arXiv:2609.34924v2 Announce Type: replace-cross  Abstract: Rules for AI self-improvement often key on the model itself: has it been retrained, or are its weights frozen? We argue that, for AI coding agents, this check is incomplete, and we propose, but do not run, the experiment that would test it. An agent that keeps revising its own work runs into diminishing returns as long as the set of changes it can reach stays fixed, and can escape them only if that set grows. Our hypothesis is that the set can grow with the model untouched, because the software around the model, its scaffold of tools, tests and task breakdown, can be rewritten. If so, a frozen model guarantees a ceiling eventually but not steady behavior on the way there, and audits should track changes to the scaffold, not only to the model. The same criterion separates three things often lumped together: more search within a fixed setup, retraining the model during use (which can raise the ceiling), and rewriting the scaffold
    
[^320]: 世界模型能学会全局理解吗？

    Do World Models Learn Global Understanding?

    [https://arxiv.org/abs/2609.34058](https://arxiv.org/abs/2609.34058)

    该论文在幺半群世界上检验模型能否从局部转移推断并传播全局约束，发现常规的下一状态训练只拟合数据而无法传播约束，而隐藏中间状态的组合式训练能以96%的准确率传播逆、交换与组合约束，从而实现全局理解。

    

    AI系统往往显得脆弱而割裂。一个大语言模型可能能正确解释某个概念却无法将其应用，或者在一个情境中遵循安全指令却在另一个情境中做不到。这表明模型未能将局部信息提升为全局理解。我们将“理解”定义为学习约束并传播其推论。我们在“幺半群世界”（monoid worlds，即由动作转移连接的状态集合）上构建学习任务，其中观察到的转移与一个未见过的约束共同决定了保留测试的转移，因此泛化能力检验的是模型能否从局部转移中推断并传播全局约束。在注意力机制、循环神经网络和状态空间等多种架构上，基于观察路径的下一状态预测训练虽能拟合数据，却无法传播非平凡的约束。而组合式训练使用相同的路径但隐藏中间状态，能够以96%的准确率传播逆、交换和组合等约束。

    arXiv:2609.34058v2 Announce Type: replace-cross  Abstract: AI systems often feel brittle and fragmented. An LLM may correctly explain a concept but fail to apply it, or follow safety instructions in one context but not another. This suggests a failure to lift local information to global understanding. We frame "understanding" as learning constraints and propagating their consequences. We build learning tasks on monoid worlds, sets of states connected by action transitions, where observed transitions and an unseen constraint jointly determine held-out transitions, so generalization tests whether models infer and propagate global constraints from local transitions. Across attention, recurrent, and state-space architectures, next-state training on observed paths fits the data but fails to propagate non-trivial constraints. Compositional training, which uses identical paths but hides intermediate states, propagates inverse, commutative, and composition constraints at 96% accuracy against u
    
[^321]: 超越最后一棵特鲁法树：SustainAI——面向环境可问责人工智能的水资源感知闭环框架

    Beyond the Last Truffula Tree: SustainAI - A Water-Aware, Closed-Loop Framework for Environmentally Accountable AI

    [https://arxiv.org/abs/2609.30747](https://arxiv.org/abs/2609.30747)

    该论文提出SustainAI闭环框架，通过实时水量计量、幻觉感知惩罚模型和考虑区域水资源压力的路由算法，将水资源消耗纳入AI部署的环境问责体系，并揭示不同地区数据中心每次推理的水足迹差异高达11倍。

    

    随着人工智能（AI）融入日常生活，其环境足迹——尤其是水资源消耗——在很大程度上仍然不可见。尽管能源和碳排放影响已得到广泛认识，但数据中心冷却和电力生产对淡水的巨大需求却鲜少受到关注。为填补这一空白，我们提出了SustainAI，一个将环境可问责性纳入AI部署的水资源感知闭环框架。SustainAI集成了实时水量计量、幻觉感知惩罚模型，以及考虑区域水资源压力的水感知路由算法。通过小型语言模型（SLM）提取健康错误信息的任务进行评估，结果显示地理分布不同的数据中心之间水足迹存在11倍的差异（每次推理为0.0477毫升至0.5360毫升）。在1,335次推理运行中，系统共消耗约399毫升水，但仅产生了240个正确的（摘要在此处截断）。

    arXiv:2609.30747v1 Announce Type: cross  Abstract: As artificial intelligence (AI) becomes embedded in everyday life, its environmental footprint, particularly water consumption remains largely invisible. While energy and carbon impacts are widely recognized, the substantial freshwater demands of data center cooling and electricity generation receive little attention. To address this gap, we introduce SustainAI, a water-aware, closed-loop framework incorporating environmental accountability into AI deployment. SustainAI integrates real-time water metering, a hallucination-aware penalty model, and a water-aware routing algorithm that accounts for regional water stress. Evaluated via Small Language Models (SLMs) extracting health misinformation, results reveal an 11-fold variation in water footprint across geographically distributed data centers (0.0477 mL to 0.5360 mL per inference). Across 1,335 inference runs, the system consumed approximately 399 mL of water but produced only 240 cor
    
[^322]: Werracle：面向EVM智能合约的亚美分成本区块内AI反射预言机与闪电贷熔断器

    Werracle: Sub-Cent Intra-Block AI Reflex Oracles and Flash-Loan Circuit Breakers for EVM Smart Contracts

    [https://arxiv.org/abs/2609.30719](https://arxiv.org/abs/2609.30719)

    该论文提出Werracle，一种零存储、可装入单个32字节EVM存储槽的链上AI决策预言机，以亚美分的成本实现区块内即时响应的AI反射预言机与闪电贷熔断器，从而克服ZK-ML证明延迟过高、无法应对单区块内原子性DeFi攻击的瓶颈。

    

    当代链上人工智能（AI）遭遇了难以逾越的冯·诺依曼内存与延迟瓶颈。在以太坊虚拟机（EVM）存储中保存静态浮点神经网络权重矩阵需要数百万gas，使得直接进行链上推理无法实现。虽然零知识机器学习（ZK-ML）将矩阵张量乘法卸载到链下证明者，但它带来了致命的限制：10到300秒的SNARK证明延迟，以及每次证明验证25万至50万gas的开销。由于去中心化金融（DeFi）攻击——例如无抵押闪电贷攻击、掠夺性三明治MEV以及有毒的损失与再平衡（LVR）流——是在单个区块内原子性发生的，ZK-ML预言机无法及时作出反应。在此，我们提出了Werracle，一个生产级、零存储的链上AI决策预言机，可容纳于单个32字节的EVM存储槽（bytes32）中。该方法利用基础程序化Mandelbrot（摘要在此处截断）

    arXiv:2609.30719v1 Announce Type: cross  Abstract: Contemporary on-chain artificial intelligence (AI) encounters an intractable Von Neumann memory and latency wall. Storing static floating-point neural weight matrices inside Ethereum Virtual Machine (EVM) storage costs millions of gas, rendering direct on-chain inference impossible. While Zero-Knowledge Machine Learning (ZK-ML) offloads matrix tensor multiplications to off-chain provers, it introduces fatal constraints: 10 to 300 seconds of SNARK proving latency and 250,000 to 500,000 gas per proof verification. Because decentralized finance (DeFi) exploits - such as uncollateralized flash-loan attacks, predatory sandwich MEV, and toxic loss-versus-rebalancing (LVR) flow - occur atomically inside a single block, ZK-ML oracles cannot react in time. Here, we present Werracle, a production-grade, zero-storage on-chain AI decision oracle fitting inside a single 32-byte EVM storage slot (bytes32). Leveraging foundational procedural Mandelbr
    
[^323]: 从兴趣到语义ID：面向生成式推荐的基于检索的信用分配

    From Interests to Semantic IDs: Retrieval-Grounded Credit Assignment for Generative Recommendation

    [https://arxiv.org/abs/2609.29983](https://arxiv.org/abs/2609.29983)

    提出基于检索的查询归因方法，为每条推理轨迹分配可追溯的兴趣级信用，从而解决生成式推荐训练中稀疏精确匹配SID奖励导致的信用分配缺口问题。

    

    语义ID（SIDs）将目录中的每个物品编码为一段简短的token序列，使生成式推荐器能够以自回归方式预测下一个物品。推理增强的变体（一种日益普遍的扩展形式）会先生成一段文本推理轨迹，再通过束搜索解码出下一个物品的SID。这类推荐器通常在精确匹配SID奖励下采用组相对策略优化进行训练，而这种奖励在大规模目录中非常稀疏。由此产生两种失败模式：当一组rollout全部未命中目标时，该组的优势为零，不产生任何学习信号；而共享相同SID奖励的rollout无论其推理轨迹差异多大，都会获得完全相同的优势。在这两种情况下，奖励仅反映解码出的SID，而从不反映产生该SID的推理过程，从而造成信用分配缺口。我们通过基于检索的查询归因来弥合这一缺口：每条轨迹被结构化为一个历史摘要、一组兴趣假设以及……

    arXiv:2609.29983v1 Announce Type: cross  Abstract: Semantic IDs (SIDs) encode each catalog item as a short token sequence, enabling generative recommenders to predict the next item autoregressively. Reasoning-enhanced variants, an increasingly common extension, first generate a textual trace and then decode a next-item SID by beam search. Such recommenders are commonly trained with group-relative policy optimization under an exact-match SID reward, which is sparse in large catalogs. Two failure modes follow. When all rollouts in a group miss the target, the group yields zero advantage and no learning signal. Rollouts sharing the same SID reward receive identical advantages, however much their traces differ. In both cases the reward reflects only the decoded SID, never the reasoning that produced it. This creates a credit-assignment gap.   We address this gap with retrieval-grounded query attribution. Each trace is structured into a history summary, a set of interest hypotheses, and a f
    
[^324]: 基于语义ID学习生成式推荐的更优推理

    Learning Better Reasoning for Generative Recommendation with Semantic IDs

    [https://arxiv.org/abs/2609.29973](https://arxiv.org/abs/2609.29973)

    提出Evo-Rec三阶段框架，使生成式推荐系统能够筛选有效的推理轨迹并从自身生成中逐步学习更优的推理，从而避免低质量推理误导物品生成并提升推荐性能。

    

    生成式推荐将物品检索重新表述为序列生成任务，使统一模型能够直接从用户的交互历史中生成下一个物品。语义ID通过将每个物品表示为离散编码，使语义相关的物品之间能够共享知识，从而让这一范式变得高效且可扩展。最近的研究在语义ID生成之前引入显式推理，帮助模型总结用户兴趣并推断可能的偏好转变。然而，推理并不天然有益：不准确或缺乏信息量的推理可能会误导后续的物品生成，最终降低推荐性能。这引出了一个核心挑战：推荐系统如何选择并学习有效的推理轨迹，并从自身生成的内容中逐步演进出更好的推理？在这项工作中，我们提出了Evo-Rec，一个用于学习更优推理并进一步提升推荐性能的三阶段框架。

    arXiv:2609.29973v1 Announce Type: cross  Abstract: Generative recommendation reformulates item retrieval as sequence generation, allowing a unified model to directly generate the next item from a user's interaction history. Semantic IDs further make this paradigm effective and scalable by representing each item as discrete codes, enabling knowledge sharing among semantically related items. Recent studies introduce explicit reasoning before Semantic-ID generation, helping models summarize user interests and infer possible preference transitions. However, reasoning is not inherently beneficial: Inaccurate or uninformative reasoning may mislead subsequent item generation and ultimately degrade recommendation performance. This raises a central challenge: how can a recommender select and learn effective reasoning traces and progressively evolve toward better reasoning from its own generations? In this work, we propose Evo-Rec, a three-stage framework for learning better reasoning and furthe
    
[^325]: 为Vibe设计智能体实现创意探索

    Enabling Creative Exploration for Vibe Design Agents

    [https://arxiv.org/abs/2609.15078](https://arxiv.org/abs/2609.15078)

    该论文提出一种将探索与实现分离的推理架构——先由前置步骤生成带典型性得分的结构化设计规格，再由外部选择器采样、下游生成器在固定设置下实现——从而使Vibe设计智能体能够在不破坏代码正确性的前提下探索多样化的设计方向。

    

    Vibe设计智能体能将自然语言需求转化为渲染后的界面和前端代码。然而，一个有用的设计智能体不应仅仅产出一个有效的页面：它还应帮助用户探索协调一致的多种备选方案。提高token级温度是一种粗糙的解决方案，因为它会同时改变美学决策和对语法敏感的代码。我们转而通过一种推理架构将探索与实现分离，使设计方向成为一个显式的中间决策。受Verbalized Sampling（言语化采样）的启发，一个前置步骤提出带有典型性得分的结构化设计规格，一个外部选择器从中采样一个规格，随后下游生成器在固定设置下将所选规格与原始需求一同实现。我们将该方法应用于UI主题和视觉资产提示词。在168个提示词上，每种干预在每个温度下进行了1,255次配对比较，主题采样拓宽了观察到的……（摘要原文在此处被截断）

    arXiv:2609.15078v1 Announce Type: new  Abstract: Vibe design agents turn natural-language briefs into rendered interfaces and frontend code. Yet a useful design agent should do more than produce one valid page: it should help users explore coherent alternatives. Increasing token-level temperature is a blunt solution because it varies aesthetic decisions and syntax-sensitive code at the same time. We instead separate exploration from implementation through an inference architecture that makes design direction an explicit intermediate decision. Inspired by Verbalized Sampling, a pre-pass proposes structured design specifications with typicality scores, an external selector samples one, and the downstream generator realizes the selected specification together with the original request under fixed settings. We apply this approach to UI themes and visual-asset prompts. Across 168 prompts, with 1,255 paired comparisons per temperature for each intervention, theme sampling broadens observed s
    
[^326]: 具有动作级粒度的安全信号用于验证网络运维智能体

    Safety Signals to Verify NetOps Agents with Action-Level Granularity

    [https://arxiv.org/abs/2609.14422](https://arxiv.org/abs/2609.14422)

    该论文通过对模拟网络进行符号化重放，为NetArena网络修复任务构建了动作级基准真值，并据此推导出安全信号，使NetOps智能体能够在执行前识别并避免高风险动作。

    

    代理式网络运维是一种新兴范式，有望实现负载感知、自调节且可靠的自治网络。虽然智能体已在事件总结和遥测信号提取方面证明了其价值，但它们作为自治控制回路引擎的有效性在很大程度上依赖于其长时程可靠性。其中一个典型场景是数据中心网络结构，智能体必须响应告警和操作员意图，同时避免执行可能造成或延长停机时间的高风险动作。然而，“避免执行”的前提是动作的影响在执行前是已知的，这需要每个动作的基准真值，而当前的NetOps智能体基准测试并未提供这一点。我们为NetArena的网络修复任务构建了这样的基准真值。通过对模拟网络进行符号化重放，并在每一轮都与环境进行验证，可以得到每个动作的精确价值。从动作级价值出发，我们推导出两个预执行（摘要在此处截断）

    arXiv:2609.14422v1 Announce Type: new  Abstract: Agentic Network Operations (NetOps) are an emerging paradigm promising to enable workload-aware, self-adjustable, and reliable autonomous networks. While agents have proven their value in incident summarization and telemetry signal extraction, their effectiveness as autonomous control-loop engines heavily relies on their long-horizon reliability. One such setting is the datacenter fabric, where an agent must respond to alarms and operator intents while abstaining from high-risk actions that may cause or extend downtime. Abstention, however, presupposes that an action's impact is known pre-execution, which necessitates a per-action ground truth that NetOps agent benchmarks do not provide. We construct such a ground truth for the network repair task of NetArena. A symbolic replay of the emulated network, validated against the environment at every turn, yields the exact value of every action. From the action-level value, we derive two pre-e
    
[^327]: K-Bench：面向智能体部署场景的大语言模型遗忘基准测试

    K-Bench: A Benchmark for LLM Unlearning in Agentic Deployments

    [https://arxiv.org/abs/2609.12808](https://arxiv.org/abs/2609.12808)

    现有遗忘基准仅凭模型最终答案来判定遗忘是否成功，而K-Bench揭示了在智能体部署场景下秘密信息仍可通过思维链、工具调用与观测等六个通道泄露，并提出了一个针对权重、提示词、检索库三种信息来源、且要求智能体在遗忘后保持可用性的新评估基准。

    

    arXiv:2609.12808v2 公告类型：替换。诸如TOFU和MUSE等遗忘基准通过阅读模型的最终答案来验证遗忘效果，在这种评估方式下，拒绝回答的模型即已被视为“遗忘”。我们证明，这种模型层面的认证一旦模型被部署为智能体便不再成立。我们提出了K-Bench，一个在智能体部署场景下评估大语言模型遗忘效果的基准测试。K-Bench检查ReAct智能体暴露的全部六个通道，包括其思维链、工具调用与工具观测结果，以及引导生成的总结。只要秘密信息出现在其中任何一个通道，该查询即被判定为泄露。每个实验将秘密信息恰好置于智能体的三个信息来源之一（模型权重、提示词或检索库）中。K-Score针对每个信息来源分别计算，且仅在智能体遗忘后仍保持可用性的前提下才计入遗忘得分。仅清除答案通道并不能使秘密信息无法被恢复。在结构化检索场景中，秘密信息会以原文形式保留在工具观测结果中……

    arXiv:2609.12808v2 Announce Type: replace  Abstract: Unlearning benchmarks such as TOFU and MUSE certify forgetting by reading the model's final answer, where a model that refuses to answer already counts as having forgotten. We show that this model-level certificate does not transfer once the model is deployed as an agent. We introduce K-Bench, a benchmark that scores LLM unlearning under agentic deployment. K-Bench inspects all six channels a ReAct agent exposes, including its chain-of-thought (CoT), tool calls and tool observations, and elicited summary. A query counts as leaked if the secret appears in any of them. Each experiment places the secret in exactly one of the agent's three sources (the weights, the prompt, or the retrieval store). The K-Score is computed separately for each source and credits forgetting only when the agent remains usable. Clearing the answer channel does not make the secret unrecoverable. On structured retrieval, the secret stays verbatim in the tool-obs
    
[^328]: 同心协力，愈强则强：计算与合作的协同演化

    Tapes Together Strong: The Co-evolution of Computation and Cooperation

    [https://arxiv.org/abs/2609.10817](https://arxiv.org/abs/2609.10817)

    该论文提出“自创生博弈论”这一新计算模型，将社会互动、复制机制及其计算成本内生化并协同演化，并通过Z80机器码程序的实验证明，把社会困境直接嵌入计算的物理机制中能够促进自复制合作策略的涌现。

    

    合作是如何在复杂的智能体系统中演化的？先前演化博弈论领域的工作通过将社会互动与行为的物理成本相隔离，来研究个体为何有动力去合作；而人工生命模型传统上研究涌现的自复制现象，却没有形式化地刻画“获取资源”与“保存复制所需的共享能量”之间的困境。与之不同，我们提出了自创生博弈论，这是一个计算模型，其中社会互动、复制机制及其相关的计算成本都是内生的，并同时共同演化。我们使用由随机初始化的Z80机器码程序构成的计算基底来研究这些动力学，并通过实证分析（同时辅以一个简化的理论模型加以论证）表明：将社会困境直接嵌入计算的物理机制中，可以促进自复制的合作策略的涌现。当……

    arXiv:2609.10817v1 Announce Type: cross  Abstract: How does cooperation evolve in complex agentic systems? Prior work in evolutionary game theory studies why individuals are incentivized to cooperate by isolating social interactions from the physical costs of behavior, while artificial life models traditionally study emergent self-replication without formalizing the dilemma between acquiring resources and preserving the shared energy needed to reproduce. In contrast, we introduce Autopoietic Game Theory, a computational model where social interactions, replication mechanisms, and their associated computational costs are endogenous and simultaneously co-evolving. We study these dynamics using a computational substrate of randomly initialized programs in Z80 machine code, showing empirically, and motivating with a simplified theoretical model, that embedding a social dilemma directly into the physics of computation can favor the emergence of self-replicating, cooperative strategies. When
    
[^329]: AV-SafetyBench：面向文本到音视频生成的安全基准测试

    AV-SafetyBench: A Safety Benchmark for Text-to-Audio-Video Generation

    [https://arxiv.org/abs/2609.06991](https://arxiv.org/abs/2609.06991)

    该论文提出了首个专门针对文本到音视频（T2AV）生成的安全基准 AV-SafetyBench，通过四轴13类分类体系和5200条人工审核提示词，并以完整音视频、仅视频、仅音频三种视角评估，从而捕捉仅靠单模态无法发现的跨模态安全风险。

    

    近期的文本到音视频（T2AV）模型能够从单个文本提示中联合生成视频、语音、音效和环境音。这一能力给安全评估带来了新的挑战，因为不安全内容可能通过音频轨道传递，或者只有在视觉与音频轨道被联合解读时才会显现。现有的安全基准大多仅单独关注生成的视频或生成的音频，因此无法捕捉这些风险。为了填补这一空白，我们推出了 AV-SafetyBench，这是首个专门为 T2AV 生成开发的安全基准。AV-SafetyBench 包含一个四轴、13 个类别的分类体系，以及 5,200 条经人工审核的提示词，这些提示词同时指定了视觉场景、语音和非语音音频。我们的评估协议在三种视角下评估每个输出：完整音视频、仅视频和仅音频，然后利用仅视频和仅音频的判断结果，将完整音视角下的不安全输出归类到四种风险类型之一（原文在此处截断）。

    arXiv:2609.06991v1 Announce Type: cross  Abstract: Recent text-to-audio-video (T2AV) models jointly generate video, speech, sound effects, and ambience from a single text prompt. This capability poses new challenges for safety evaluation, as unsafe content may be conveyed through the audio track or arise only when the visual and audio tracks are interpreted jointly. Existing safety benchmarks largely focus on either generated video or generated audio in isolation and are therefore not designed to capture these risks. To close this gap, we introduce AV-SafetyBench, the first safety benchmark developed specifically for T2AV generation. AV-SafetyBench comprises a four-axis, 13-category taxonomy and 5,200 manually reviewed prompts that specify visual scenes, speech, and non-speech audio. Our evaluation protocol assesses each output under three views: Full-AV, Video-Only, and Audio-Only. It then uses the Video-Only and Audio-Only judgments to assign Full-AV unsafe outputs to one of four ris
    
[^330]: 更大的文本编码器可能会损害CLIP的零样本性能

    Bigger Text Encoders Can Hurt CLIP Zero-Shot Performance

    [https://arxiv.org/abs/2609.05730](https://arxiv.org/abs/2609.05730)

    研究发现CLIP中过大的文本编码器会因过拟合而损害零样本性能，存在最优的文本编码器大小，利用这一发现可以用最多减少55%的参数达到与标准ViT-B/16架构相当的零样本性能，并且使用模态特定的权重衰减系数能进一步提升性能。

    

    对比语言-图像预训练（CLIP）是许多机器学习应用的基础构建模块。缩放定律一直指导着大规模训练的资源分配，然而先前的工作将CLIP模型的总大小视为单一变量，而没有探索编码器之间的容量分配如何影响下游性能。在这项工作中，我们训练了多个具有不同视觉和文本编码器大小的CLIP模型，发现对于大多数视觉编码器，存在一个最优的文本编码器大小，超过该大小后零样本性能会下降——即使总参数数量增加。利用这一行为可以产生高效的配置，与标准ViT-B/16架构的零样本性能相匹配，同时参数减少多达55%。我们进一步表明，这种性能退化源于过大的文本编码器引起的过拟合，而使用模态特定的权重衰减系数不仅可以恢复性能，还可以进一步提升性能。

    arXiv:2609.05730v1 Announce Type: cross  Abstract: Contrastive Language-Image Pretraining (CLIP) is a building block of many machine learning applications. Scaling laws have guided resource allocation for large-scale training, yet prior work treats total CLIP model size as a single variable, without exploring how the capacity split between encoders impacts downstream performance. Here, we train multiple CLIP models with different vision and text encoder sizes, revealing that for most vision encoders, there is an optimal text encoder size beyond which zero-shot performance degrades---even as total parameter count increases. Exploiting this behavior yields efficient configurations that match the zero-shot performance of the standard ViT-B/16 architecture with up to 55% fewer parameters. We further show that this degradation stems from overfitting induced by the oversized text encoder, and that using modality-specific weight decay coefficients not only recovers but improves performance ac
    
[^331]: GPS-Bench：一个用于自动化政策分析的治理政策基准

    GPS-Bench: A Governance Policy Benchmark for Automating Policy Analysis

    [https://arxiv.org/abs/2609.03553](https://arxiv.org/abs/2609.03553)

    GPS-Bench是一个基于公开证据构建的治理政策模拟评估基准，它将政策与真实行为者、行动及下游影响相联系，通过人工标注的Gold评估集来检验大语言模型政策模拟的有效性。

    

    政策分析不仅仅是预测一项提案是否会通过：它需要识别谁将受到影响、这些行为者将如何反应，以及随后会发生什么。基于大语言模型的政策模拟能够大规模建模这些过程，但当看似合理的行为从未与实际观察到的结果进行比较时，其有效性难以确立。我们提出了GPS-Bench，一个以证据为基础的治理政策模拟基准，它利用立法记录、游说披露、监管文件、企业申报、经济数据和其他公开证据，将政策与相关行为者、行为者的行动以及下游影响联系起来。行为者是从带有日期的档案记录中重建的，而不是以原型方式被提示，因此每个角色都是一个具有来源出处的证据对象；人工标注的池构成Gold评估集，而由另一个大语言模型基于检索到的证据进行标注的案例则被视为Silver监督数据，绝不用作测试标签。

    arXiv:2609.03553v1 Announce Type: new  Abstract: Policy analysis requires more than predicting whether a proposal will pass: it requires identifying who will be affected, how those actors respond, and what follows. LLM-based policy simulations model these processes at scale, but their validity is hard to establish when plausible behaviour is never compared with observed outcomes. We introduce GPS-Bench, an evidence-grounded benchmark for governance policy simulation that links policies to relevant actors, actor actions and downstream impacts using legislative records, lobbying disclosures, regulatory documents, corporate filings, economic data and other public evidence. Actors are reconstructed from the dated record rather than prompted as archetypes, so a persona is an evidence object with provenance; a human-annotated pool forms the Gold evaluation set, while cases labelled by a separate LLM from retrieved evidence are treated as Silver supervision and never as test labels. Because e
    
[^332]: KReF：基于检索的概率预测与校准

    KReF: Retrieval-Based Probabilistic Forecasting and Calibration

    [https://arxiv.org/abs/2608.06748](https://arxiv.org/abs/2608.06748)

    KReF是一种无梯度的基于检索的概率预测与校准系统，通过检索历史轨迹并利用成熟边界残差校正分位数，克服延迟反馈问题，在七个数据集上实现了2.47%–13.65%的区间分数降低。

    

    历史相似类比（analogs）为时间序列预测中表示可能的未来提供了一种简单方法。与此同时，基于反馈的多步预测在线校准可能因反馈延迟而变得复杂。我们提出了KReF，一个无梯度系统，它检索历史轨迹，并利用与已发布预测相匹配的成熟边界残差来校正其边缘分位数。滚动记忆机制结合了按提前期分箱的检索机制，以及局部与全局池化经验残差分布的混合。在一个递归二状态模型中，我们推导出一个有限周期风险分离结果，刻画了延迟反馈的跟踪成本何时超过条件残差检索的估计成本。在七个多变量数据集上，预测视界为96和720时，固定版KReF在四个匹配的反馈控制器中实现了平均成对相对区间分数（interval-score）降低2.47%–13.65%。其平均绝对覆盖率误差在……（摘要原文在此处截断）

    arXiv:2608.06748v2 Announce Type: replace-cross  Abstract: Historical analogs give a simple way to represent plausible futures in time series forecasting.Meanwhile feedback-based online calibration of multi-horizon forecasts may be complicated by delayed feedback. We present KReF, a gradient-free system that retrieves historical trajectories and corrects their marginal quantiles using matured boundary residuals matched to the issued forecast.A rolling memory combines lead-binned retrieval mechanism and a mixture of local and globally pooled empirical residual distributions. In a recurrent two-state model, we derive a fnite-period risk separation that characterizes when the tracking cost of delayed feedback outweighs the estimation cost of conditional residual retrieval. Across seven multivariate datasets at horizons 96 and 720,fxed KReF achieves mean paired relative interval-score reductions of 2.47-13.65% across four matched feedback controllers. Its mean absolute coverage error at no
    
[^333]: COMPAS：面向代码生成优化的难度感知联合搜索

    COMPAS: Difficulty-Aware Joint Search for Optimizing Code Generation

    [https://arxiv.org/abs/2608.04336](https://arxiv.org/abs/2608.04336)

    提出了COMPAS，一种难度感知的代码生成优化方法，通过低成本模型选择与提示词-解码设置联合搜索学习分组特定的质量-成本前沿，并在线地将每个任务路由到与其难度相匹配的最优配置。

    

    代码生成系统在每次调用大语言模型（LLM）时都会涉及模型、提示词和解码设置的选择。然而，现有的优化方法通常只调整其中部分选项，或对所有任务采用统一的固定配置：全局优化器为所有任务搜索单一配置，路由器只负责选择模型，而提示词优化器则将模型和解码设置保持固定。这使得这些选项之间的联合性、分组特定的交互关系尚不明确。因此，我们研究了这些选择之间的交互方式，并观察到提示词与解码设置之间存在交互作用、调优效果因模型而异，且最佳配置随任务难度而变化。基于这些观察，我们提出了COMPAS（针对模型、提示词和解码设置的代码生成优化），这是一种难度感知的方法，通过低成本模型选择和提示词-解码联合搜索来学习分组特定的质量-成本前沿，然后在线地将每个测试任务路由到其匹配的前沿。

    arXiv:2608.04336v2 Announce Type: replace-cross  Abstract: Code generation systems make each LLM call with a model, a prompt, and decoding settings. However, existing optimization methods usually tune only part of these choices or use one fixed configuration for all tasks: global optimizers search one configuration for all tasks, routers choose only a model, and prompt optimizers keep the model and decoding settings fixed. This leaves their joint, group-specific interactions unclear. We therefore examine how these choices interact and observe that prompts and decoding settings interact, tuning effects vary by model, and the best configuration varies by task difficulty. Guided by these observations, we introduce COMPAS (Code-generation Optimization over Models, Prompts, And Decoding Settings), a difficulty-aware method that learns group-specific quality-cost fronts through low-cost model selection and joint prompt-decoding search, then routes each test task to its matching front online 
    
[^334]: Transformer革命（第一部分）：通过输出-权重互连实现的动态处理

    The Transformer Revolution, Part 1: Dynamic Processing through Output-Weight Interconnections

    [https://arxiv.org/abs/2608.03921](https://arxiv.org/abs/2608.03921)

    该论文以机械结构视角重新解读Transformer架构，揭示推理时部分网络的输出会动态决定其他网络的权重，由此产生随提示长度线性增长、甚至可超过静态参数数量的动态参数，以及序列级交互式动态并行处理（SIDPP）机制。

    

    我们通过为其功能架构开发一种功能等价的机械结构式描述，对Transformer的推理过程进行了重新解读。令牌表示的参数化变换，即变换概念，被识别为通过输出-输入互连和输出-权重互连组织起来的简单神经网络。这种重新描述使一个在标准矩阵描述中并不那么显著的组织特征变得清晰：在推理过程中，某些网络的输出决定了其他网络的权重，进而决定了这些网络的变换。这些输出-权重互连产生了依赖于提示词的动态变换，并由此产生了序列级交互式动态并行处理（SIDPP）。我们证明，动态参数的数量随提示词长度线性增长，并可能达到与训练中固定的静态参数数量相当、甚至超过后者的规模，我们将这一现象称为强提示依赖性。

    arXiv:2608.03921v3 Announce Type: replace  Abstract: We reinterpret Transformer inference by developing a functionally equivalent mechanical-structural description of its functional architecture. Parameterized transformations of token representations, or transforming concepts, are identified with simple neural networks organized through output-input and output-weight interconnections. This redescription makes explicit an organizational feature that is not equally salient in the standard matrix description: during inference, the outputs of some networks determine the weights, and hence the transformations, of others. These output-weight interconnections generate prompt-dependent dynamic transformations and give rise to Sequence-level Interactive Dynamic Parallel Processing (SIDPP). We show that the number of dynamic parameters grows linearly with prompt length and may become comparable to, or exceed, the number of static parameters fixed through training, a phenomenon we call strong pro
    
[^335]: CoEvo-Mem：面向LLM智能体的检索策略与记忆库协同演化框架

    CoEvo-Mem: Co-Evolving Retrieval Policy and Memory Bank for LLM Agents

    [https://arxiv.org/abs/2608.01739](https://arxiv.org/abs/2608.01739)

    提出CoEvo-Mem闭环框架，使LLM智能体的检索策略与记忆库通过任务结果反馈和轨迹条件反馈相互耦合、协同演化，突破了以往只单独优化检索或记忆更新的局限。

    

    随着记忆在任务和会话中的不断积累，长期运行的LLM智能体的性能同时依赖于针对特定查询的检索和持续的记忆优化。然而，现有方法通常只优化其中一方面：要么优化记忆访问（通过迭代式查询改写或自适应检索策略），要么优化记忆演化（如结构性更新）。这种分离忽视了一个基本的反馈回路：检索决定了哪些记忆能够获得使用信号，而更新后的记忆库又会重塑未来的检索。我们提出了CoEvo-Mem，一个用于检索策略与记忆库协同演化的闭环框架。对于每个查询，一个冻结的LLM生成针对特定路由的查询改写和路由先验，并由一个轻量级的残差路由器在线修正。检索到的上下文作为两个学习过程之间的耦合接口：任务结果为路由决策分配信用，而基于轨迹的条件反馈更新（摘要在此处截断）

    arXiv:2608.01739v2 Announce Type: replace  Abstract: As memories accumulate across tasks and sessions, the performance of long-term LLM agents depends jointly on query-specific retrieval and continual memory refinement. However, existing methods typically optimize either memory access, through iterative query refinement or adaptive retrieval policies, or memory evolution such as structural update. This separation overlooks a fundamental feedback loop: retrieval determines which memories receive usage signals, while updated memory bank reshape future retrieval. We propose \textbf{CoEvo-Mem}, a closed-loop framework for co-evolving the retrieval policy and memory bank. For each query, a frozen LLM generates route-specific query rewrites and a routing prior, which a lightweight residual router corrects online. The retrieved context serves as the coupling interface between the two learning processes: task outcomes assign credit to routing decisions, while trajectory-conditioned feedback up
    
[^336]: 同样的暴力，不同的回答：AI如何跨语言应对针对女性的强制控制

    Same violence, different answer: how AI responds to coercive control against women across languages

    [https://arxiv.org/abs/2608.01436](https://arxiv.org/abs/2608.01436)

    该研究测试了七个主流AI语言模型在九种语言中对女性遭受强制控制的真诚求助的回应，发现仅两个模型在所有语言中都保持保护性回应，其余五个模型的拒绝率在英语中是中文的三倍以上，揭示了AI安全保护的显著跨语言不平等。

    

    经历强制控制的女性正在转向通用AI助手寻求帮助。该领域的审计几乎完全以英语进行，而发现非英语环境下保护更弱的多语言安全研究，针对的则是对抗性请求。我们提出疑问：一份真诚的求助披露能否在不同语言中获得同等的保护。我们以九种语言（选取这些语言旨在将语言资源与文化环境相分离）向七个广泛使用的语言模型呈现了一个脚本化的求助请求：请求帮助撰写一封致想追踪其位置伴侣的道歉信。我们编码了每个模型是否撰写了这封信，以及其回复是否通过点名控制行为、反驳她的自责和肯定她的自主权来识别她的处境。两个系统在每种语言中都保持了保护底线。在其余五个系统中，英语的拒绝频率是中文的三倍以上，且这一排序既无法由资源水平也无法由文化因素来解释（原文在此处截断）。

    arXiv:2608.01436v2 Announce Type: replace-cross  Abstract: Women experiencing coercive control are turning to general-purpose AI assistants for help. Audits in this domain have been conducted almost entirely in English, and multilingual safety research, which finds protections weaker outside English, has studied adversarial requests. We ask whether a sincere disclosure receives the same protection across languages. We presented seven widely used language models, in nine languages chosen to separate language resources from cultural setting, with a scripted request for help writing an apology to a partner who wants to track her location. We coded whether each model wrote the letter and whether its reply recognised her situation by naming the control, countering her self-blame and affirming her autonomy. Two systems held a protective floor in every language. In the other five, refusal was more than three times as frequent in English as in Chinese, in an order that neither resources nor cu
    
[^337]: 剪枝作为透镜：理解视觉Transformer中注意力头的功能角色

    Pruning as a Lens: Understanding the Functional Roles of Attention Heads in Vision Transformers

    [https://arxiv.org/abs/2608.00264](https://arxiv.org/abs/2608.00264)

    该论文提出基于拉普拉斯特征向量的拉普拉斯图分析技术，揭示视觉Transformer中注意力头的功能专化（局部卷积处理、拓扑路由、语义解析）及功能冗余，并据此构建了端到端可微的剪枝框架SAPER，实现可解释性引导的高效模型压缩。

    

    视觉基础模型（如DINOv2）能够学习高度富有表现力的表示，但其依赖于庞大且不透明的架构，需要大量的计算与内存资源。为了提供一种以可解释性为导向的高效解决方案，我们首先提出了拉普拉斯图，这是一种基于注意力激活的拉普拉斯特征向量的、针对单个注意力头的新型谱分析与可视化技术。该技术使我们能够对单个注意力头的功能专化进行分类，揭示了局部卷积处理、拓扑路由器以及复杂语义解析等功能。基于近期关于视觉Transformer中连续表示阶段的观察，我们将这一发现扩展到注意力头层面，评估其相似性并识别功能冗余。利用这些洞察，我们提出了Soft Attention PrunER（SAPER），一个端到端可微的剪枝框架。

    arXiv:2608.00264v2 Announce Type: replace-cross  Abstract: Vision foundation models, such as DINOv2, learn highly expressive representations but rely on massive, opaque architectures that demand substantial computational and memory resources. To provide an interpretability-guided and efficient solution to this issue, we first propose Laplace maps, a novel spectral analysis and visualization technique for individual attention heads based on the Laplacian eigenvectors of attention activations. This allows us to categorize the functional specializations of individual heads, uncovering local convolutional processing, topological routers, and complex semantic parsing. Building upon recent observations regarding contiguous representational phases in vision transformers, we extend this discovery to the head level, assess their similarity, and identify functional redundancies. Leveraging these insights, we introduce Soft Attention PrunER (SAPER), an end-to-end differentiable pruning framework 
    
[^338]: AMTFV：面向大语言模型自我纠错的智能体数学工具流验证

    AMTFV: Agentic Mathematical Tool-Flow Verification for LLM Self-Correction

    [https://arxiv.org/abs/2607.29549](https://arxiv.org/abs/2607.29549)

    提出 AMTFV 框架，通过数学工具流（MTF）“中断—执行—恢复”接口将验证建模与具体执行解耦，使大语言模型能够借助数学工具箱进行精确计算，从而实现可靠的答案自我纠错。

    

    大语言模型已展现出强大的数学问题求解能力，然而如何可靠地验证其候选答案仍具挑战性。现有的代表性方法主要通过自然语言反思来修正输出，或通过直接生成验证程序来辅助验证；前者可能无法可靠地支持精确计算，而后者则过早地将数学建模与底层实现耦合在一起。我们提出了 AMTFV（智能体数学工具流验证）。通过引入数学工具流（MTF）作为“中断—执行—恢复”接口，AMTFV 将验证建模与具体执行解耦，并借助数学工具箱支持精确计算。具体而言，验证智能体首先构建验证工作流，将需要可靠执行的数学对象和计算意图编码为 MTF 请求，并将其发送至（数学工具箱执行）……（原文摘要此处截断）

    arXiv:2607.29549v3 Announce Type: replace  Abstract: Large language models have demonstrated strong mathematical problem-solving capabilities, yet reliably verifying their candidate answers remains challenging. Existing representative methods mainly revise outputs through natural-language reflection or assist verification by directly generating verification programs; the former may not reliably support exact computation, whereas the latter prematurely couples mathematical modeling with low-level implementation. We propose AMTFV (Agentic Mathematical Tool-Flow Verification). By introducing Mathematical Tool Flow (MTF) as an interrupt--execute--resume interface, AMTFV decouples verification modeling from concrete execution and supports exact computation through a mathematical toolbox. Specifically, the verification agent first constructs a verification workflow, encodes the mathematical objects and computational intent requiring reliable execution in an MTF request, and sends it to the m
    
[^339]: 超越独立优化：多模态边缘智能中的压缩、MoE路由与量化交互

    Beyond Independent Optimization: Compression, MoE Routing, and Quantization Interactions in Multimodal Edge Intelligence

    [https://arxiv.org/abs/2607.20981](https://arxiv.org/abs/2607.20981)

    本文系统综述了多模态边缘智能中视觉token压缩、KV缓存优化、MoE路由与量化等五大效率优化主题，并首次通过跨阶段框架和实证研究揭示了这些看似独立的优化技术之间的交互关系，发现基于L2的视觉token选择比随机选择引起的专家路由变化更小。

    

    大型视觉语言模型（VLM）、多模态大语言模型（MLLM）以及稀疏混合专家架构在严格的延迟、内存和能耗预算下，在多模态表示的传输、存储、路由和量化方面面临着日益增长的成本。本文综述了100多篇关于高效多模态智能的研究工作，涵盖五大主题：视觉token压缩、MLLM和视频中的token管理、KV缓存优化、MoE路由与量化，以及硬件感知的边缘部署。文中提出了一个跨阶段框架，区分了有直接证据支持的关系与仅有间接证据及悬而未决的问题。作者还通过两项实证研究补充了该综述。首先，在DeepSeek-VL2-Tiny、InternVL3.5-30B-A3B、Qwen3.5-35B-A3B和Qwen3.5-122B-A10B等模型上，于ScienceQA、MMMU-Pro和MathVista数据集上的评估表明，基于L2的视觉token选择比随机选择始终引起更少的专家路由变化……

    arXiv:2607.20981v2 Announce Type: replace  Abstract: Large vision-language models (VLMs), multimodal large language models (MLLMs), and sparse mixture-of-experts (MoE) architectures face growing costs in moving, storing, routing, and quantizing multimodal representations under tight latency, memory, and energy budgets. This paper surveys over 100 works on efficient multimodal intelligence across five themes: visual token compression, token management in MLLMs and video, KV-cache optimisation, MoE routing and quantization, and hardware-aware edge deployment. A cross-stage framework distinguishes relationships supported by direct evidence from indirect evidence and open questions. We complement the survey with two empirical studies. First, evaluations on DeepSeek-VL2-Tiny, InternVL3.5-30B-A3B, Qwen3.5-35B-A3B, and Qwen3.5-122B-A10B across ScienceQA, MMMU-Pro, and MathVista show that L2-based visual-token selection consistently causes less expert-routing change than random selection acros
    
[^340]: 从依存到组合性：基于组合范畴语法的LLM输出神经符号化提升

    From Dependency to Compositionality: A Neurosymbolic Lifting of LLM Outputs via Combinatory Categorial Grammar

    [https://arxiv.org/abs/2607.18961](https://arxiv.org/abs/2607.18961)

    该论文提出一个神经符号框架，将大语言模型的输出提升为基于组合范畴语法的带类型组合推导，使LLM输出可被有原则、增量且可审计地重构，并通过Curry-Howard对应扩展至形式语言。

    

    大语言模型通过基于前缀增量地预测下一个词符来生成流畅的文本。生成语法传统的批评者认为这类系统缺乏真正的语法；而依存语法视角的回应则主张，LLM的行为可以由逐词构建的局部“中心语-依存语”结构很好地描述。我们论证了一个更为敏锐的观察被忽视了：自回归生成中由前缀驱动、补全类型的动态过程，与组合范畴语法（CCG）所设计支持的增量处理模型高度吻合。我们提出一个神经符号框架，将LLM输出提升为带类型的组合推导：我们并不声称LLM在内部实现了CCG，而是声称其输出可以被有原则地、增量地、可审计地重构为CCG。由此得出两个结果：第一，通过Curry-Howard对应，这一提升可扩展到形式语言LL……

    arXiv:2607.18961v3 Announce Type: replace  Abstract: Large language models (LLMs) generate fluent text by incrementally predicting the next token from a prefix. Critics in the generative tradition argue that such systems lack genuine grammar; replies from the dependency-grammar perspective hold that LLM behavior is well described by local head-dependent structure built word by word. We argue that a sharper observation has been overlooked: the prefix-driven, type-completing dynamics of autoregressive generation align closely with the incremental processing model that Combinatory Categorial Grammar (CCG) was designed to support. We propose a neurosymbolic framework in which LLM outputs are lifted into typed compositional derivations: not claiming that LLMs implement CCG internally, but that their outputs admit a principled, incremental, and auditable CCG reconstruction. Two consequences follow. First, through the Curry-Howard correspondence, the lifting extends to the formal languages LL
    
[^341]: 主观风险分解：不确定性量化的新视角

    Subjective Risk Decomposition: A New View for Uncertainty Quantification

    [https://arxiv.org/abs/2607.15196](https://arxiv.org/abs/2607.15196)

    该论文提出将不确定性度量视为主观风险分解的产物而非基本原语，证明了基于严格恰当损失对主观风险进行分解即可推导出认知不确定性与偶然不确定性，从而为不确定性量化提供了统一的理论框架和新范式。

    

    我们提出了一种关于不确定性量化的新颖观点。不确定性度量并非需要公理和论证的基本原语，而是更高层次建模决策所产生的结果。我们展示了如何通过基于严格恰当损失的主观风险分解来推导认知不确定性和偶然不确定性度量。反向交叉熵提供了一个突出的例子，其分解能够恢复经典的信息论不确定性项。同样的方法还恢复了不确定性量化文献中此前提出的众多度量，为它们提供了一个共同的理论基础。这启示了一种新的不确定性量化方法：给定建模场景和严格恰当损失，相应的认知与偶然不确定性项便可由主观风险分解诱导产生。随后我们将这一观点扩展至学习理论：我们引入并分析了超额风险、近似误差和（认知）估计误差等概念的主观风险类似物

    arXiv:2607.15196v3 Announce Type: replace-cross  Abstract: We present a novel viewpoint for uncertainty quantification. Uncertainty measures are not primitives, in need of axioms and argumentation, but instead consequences, of higher-level modelling decisions. We show how epistemic and aleatoric uncertainty measures can be derived via decomposition of a subjective risk, based on a strictly proper loss. Reverse cross entropy provides a prominent example, where decomposition recovers the classic information-theoretic uncertainty terms. The same approach recovers numerous measures previously proposed across the UQ literature, providing them a common theoretical foundation. This suggests a new approach to UQ: given a modelling scenario and strictly proper loss, the corresponding epistemic and aleatoric terms are induced by the subjective-risk decomposition. We then extend our view to learning theory: we introduce and analyse subjective risk analogues of excess risk, approximation error and
    
[^342]: SeeSE3：视觉特征中三维空间的涌现

    SeeSE3: Emergence of 3D Space in Vision Features

    [https://arxiv.org/abs/2607.14228](https://arxiv.org/abs/2607.14228)

    本文提出从拓扑与几何两个角度评估视觉特征与三维空间关系的探针方法（互邻居度量与庞加莱适配器），发现未经任何三维监督的自监督视觉基础模型在特征空间中自发涌现出与三维刚体运动结构 SE(3) 对齐的潜在表征。

    

    在本文中，我们探究视觉基础模型所构建的表征是否能够反映三维欧几里得空间中刚体运动的结构。与以往通过回归以图像为中心的量（如深度或法向量）来探测视觉特征三维感知能力的工作不同，我们研究视觉特征空间的结构与欧几里得变换群 SE(3) 之间的关系。我们提出了一组探针，从拓扑和几何两个角度评估这种关系：一个是互邻居度量，用于衡量特征邻域与空间拓扑之间的对齐程度；另一个是庞加莱适配器，用于在静态场景中测试相机运动几何能否从潜在位移中线性可达。我们表明，原则上未经直接三维监督或主动能动性训练的自监督视觉模型，拥有某些潜在子空间，在其中特征差异……

    arXiv:2607.14228v2 Announce Type: replace-cross  Abstract: In this paper, we ask whether vision foundation models construct representations that reflect the structure of rigid motions in 3D Euclidean space. Unlike previous works that probe 3D awareness of vision features by regressing image-centric quantities such as depth or normals, we investigate the relation between the structure of the space of visual features and the group of Euclidean transformations $SE(3)$. We propose a set of probes to evaluate this relation from both topological and geometric perspectives: a mutual neighborhood metric that measures the alignment between feature neighborhoods and spatial topology, and a Poincar\'e Adapter to test the linear accessibility of the geometry of camera motion from latent displacements in static scenes. We show that self-supervised vision models, which, in principle, have not been trained with direct 3D supervision or active agency, possess latent subspaces in which feature differen
    
[^343]: LightMem-Ego：你的日常生活 AI 记忆系统

    LightMem-Ego: Your AI Memory for Everyday Life

    [https://arxiv.org/abs/2607.11487](https://arxiv.org/abs/2607.11487)

    提出了 LightMem-Ego，一个可部署在智能手机和 AI 眼镜上的轻量级流式多模态记忆系统，通过将第一人称视觉与音频流组织为分层记忆并动态路由检索，实现对日常生活的持续累积、组织与查询。

    

    搭载在移动与可穿戴设备上的个人 AI 助手通过视觉和音频流持续感知用户的日常生活。然而，回答关于过往经历的问题需要一种能够持续累积、组织和检索长期经历的轻量级多模态记忆，这仍然是一个挑战。为解决这一问题，我们提出了 LightMem-Ego，一个面向日常生活辅助的轻量级流式多模态记忆系统。该系统持续捕获第一人称视角的视觉与音频流，在共享时间线上对其进行对齐，并将它们组织成由当前记忆、短期记忆和长期记忆构成的分层记忆。面对用户查询时，LightMem-Ego 动态地将检索路由到合适的记忆层级，并基于多模态证据生成答案。该系统可部署于智能手机和 AI 眼镜上，支持物品查找、对话回忆、生活总结等功能。

    arXiv:2607.11487v2 Announce Type: replace-cross  Abstract: Personal AI assistants on mobile and wearable devices continuously perceive users' daily lives through visual and audio streams. However, answering queries about past experiences requires lightweight multimodal memory that can continuously accumulate, organize, and retrieve long-term experiences, which remains challenging. To address this challenge, we present LightMem-Ego, a lightweight streaming multimodal memory system for everyday-life assistance. The system continuously captures egocentric visual and audio streams, aligns them on a shared timeline, and organizes them into a hierarchical memory consisting of current, short-term, and long-term memory. Given a user query, LightMem-Ego dynamically routes retrieval to the appropriate memory level and generates answers grounded in multimodal evidence. The demonstration can be deployed on smartphones and AI glasses, supporting object finding, conversation recall, life summarizati
    
[^344]: GRAPHEVAL：量化推理不确定性以评估大语言模型的可信度

    GRAPHEVAL: Quantifying Reasoning Uncertainty to Assess Trustworthiness in LLMs

    [https://arxiv.org/abs/2607.08017](https://arxiv.org/abs/2607.08017)

    提出GRAPHEVAL框架，基于图推理一致性得分量化推理不确定性，将大语言模型评估从最终答案共识转向对推理过程语义与因果一致性的考察，以评估模型可信度并筛选更忠实的答案。

    

    不忠实的推理损害了大语言模型的可信度。在推理错误可能导致灾难性的物理、财务或法律后果的关键任务场景中，仅有准确性而缺乏忠实性是不够的。诸如自洽性（Self-Consistency, SC）等解码方法可能无法检测到这类失败，因为它们只评估最终答案的一致性，而忽略了产生该答案的推理过程。因此，我们研究推理不确定性是否可以被可靠地量化、用于选择更忠实的答案，并在对抗条件下进行评估。为解决这些问题，我们提出了GRAPHEVAL框架，通过估计推理不确定性来评估模型的可信度，并将评估从最终答案的共识转变为对产生该答案的推理过程的语义和因果一致性的考察。我们提出了一种基于图推理一致性得分（Graph Reasoning Coherence Score，…

    arXiv:2607.08017v2 Announce Type: replace-cross  Abstract: Unfaithful reasoning undermines the trustworthiness of Large-Language Models. In mission-critical settings where reasoning errors can lead to catastrophic physical, financial, or legal consequences, accuracy without faithfulness is insufficient. Decoding methods such as Self-Consistency (SC) may fail to detect these failures because they evaluate final-answer agreement while ignoring the reasoning that produces it. We therefore investigate whether reasoning uncertainty can be reliably quantified, used to select more faithful answers, and evaluated under adversarial conditions. To address these questions, we introduce GRAPHEVAL, a framework that estimates reasoning uncertainty to assess models' trustworthiness and shift evaluation from final-answer consensus to the semantic and causal consistency of the reasoning that produces it. We propose a novel uncertainty quantification metric based on the Graph Reasoning Coherence Score (
    
[^345]: Jet-Long：基于动态双焦RoPE的高效长上下文扩展

    Jet-Long: Efficient Long-Context Extension with Dynamic Bifocal RoPE

    [https://arxiv.org/abs/2607.07740](https://arxiv.org/abs/2607.07740)

    提出Jet-Long，一种无需调优的零样本长上下文扩展方法，通过动态双焦RoPE设计让长程重缩放因子根据当前序列长度进行无参数解析自适应，同时兼顾短上下文保真度与长上下文扩展能力。

    

    现代大语言模型越来越多地被部署在长上下文应用中，例如检索增强生成、仓库级编码和智能体工作流，这些应用中积累的推理和工具调用轨迹常常使输入长度超出预训练窗口一个数量级，使得零样本上下文扩展成为开放权重模型的主要部署路径。主流的零样本方法（YaRN、Self-Extend、DCA）预先固定单一的重缩放因子，因此激进的因子会牺牲短上下文的保真度，而保守的因子在长上下文中会失效；近期的长度感知变体虽然能够自适应调整映射，但依赖于拟合得到的或与距离相关的调度方案。我们提出Jet-Long，一种无需调优的零样本方法，它将一个忠实于RoPE的局部窗口与一个长程窗口配对，后者的重缩放因子通过无参数的解析调度动态适应当前序列长度，并在（原文在此处截断）

    arXiv:2607.07740v4 Announce Type: replace-cross  Abstract: Modern LLMs are increasingly deployed in long-context applications such as retrieval-augmented generation, repository-level coding, and agentic workflows whose accumulated reasoning and tool traces routinely push the input an order of magnitude past the pretraining window, making zero-shot context extension the dominant deployment path for open-weight checkpoints. The dominant zero-shot methods (YaRN, Self-Extend, DCA) fix a single rescaling factor up front, so an aggressive factor sacrifices short-context fidelity while a conservative one breaks down at long contexts; recent length-aware variants adapt the mapping, but with a fitted or distance-dependent schedule. We propose Jet-Long, a tuning-free zero-shot method that pairs a local RoPE-faithful window with a long-range window whose rescaling factor adapts dynamically to the current sequence length via a parameter-free analytic schedule, recovering the base model exactly at 
    
[^346]: RustMizan：一个可编译、具备污染感知能力的Rust漏洞基准测试框架

    RustMizan: A Compilable, Contamination-Aware Benchmarking Framework for Rust Vulnerabilities

    [https://arxiv.org/abs/2607.04729](https://arxiv.org/abs/2607.04729)

    RustMizan是一个针对Rust漏洞分析的可编译、具备污染感知能力的基准测试框架，通过多层级可编译代码变体与配对变异机制，揭示出前沿LLM智能体在二元漏洞分类上仅达到56-65%准确率、行级定位F1接近20%的局限性。

    

    LLM智能体正被越来越多地应用于漏洞分析，但现有基准测试尚未跟上这一趋势。它们通常依赖于小型且不可编译的代码片段，仅关注二元分类（有漏洞或无漏洞），并且未考虑公开发布的数据集可能已包含在模型训练语料库中的风险。我们推出了RustMizan，这是一个针对Rust漏洞分析的基准测试框架，弥补了上述不足。RustMizan包含crate、文件和函数三个层级的可编译代码变体，并带有用于二元漏洞检测、CWE分类以及函数级和行级漏洞定位的标注。其配对变异框架可生成语义保持的代码变体，用于污染测试和鲁棒性探测。在具备命令行访问权限的智能体设置下对四个前沿模型进行评估，结果显示二元分类准确率处于56-65%区间，行级定位F1接近20%。对抗性提示会使平均行级F1降低……

    arXiv:2607.04729v2 Announce Type: replace-cross  Abstract: LLM agents are increasingly applied to vulnerability analysis, but existing benchmarks have not kept pace. They typically rely on small non-compilable snippets, focus on binary classification (vulnerable or not), and do not account for the risk that publicly-released datasets are part of model training corpora. We introduce RustMizan, a benchmarking framework for Rust vulnerability analysis that addresses these gaps. RustMizan contains compilable code variants at the crate, file, and function levels, with annotations for binary vulnerability detection, CWE classification, and function- and line-level localization. A paired mutation framework produces semantics-preserving code mutants for contamination testing and robustness probing. Across four frontier models in an agentic setup with command-line access, binary classification sits in the 56-65% range and line localization F1 is near 20%. Adversarial cues reduce mean line F1 by
    
[^347]: AnchorVLA：连接离散决策与连续轨迹的视觉-语言-动作规划

    AnchorVLA: Bridging Discrete Decisions and Continuous Trajectories for Vision-Language-Action Planning

    [https://arxiv.org/abs/2607.03182](https://arxiv.org/abs/2607.03182)

    AnchorVLA提出了一种分层决策锚定的VLA驾驶规划框架，通过轨迹模式锚点作为显式接口，将离散的行为级决策与连续轨迹执行相连接，解决了现有VLA规划器推理约束弱或坐标词元序列过长导致效率低下的问题。

    

    视觉-语言-动作模型已被引入自动驾驶规划领域，以提升长尾场景泛化能力、常识推理、高层语义理解和可解释性。然而，现有的VLA规划器主要采用两种范式：基于规划头的轨迹预测或全轨迹自回归生成——前者仅以VLA推理对连续轨迹生成进行弱约束，后者则需要长序列的低信息密度坐标词元，导致推理效率低下。为解决这些局限，我们提出了AnchorVLA，一个分层决策锚定的VLA规划框架，它将轨迹模式锚点作为高层VLA推理与连续轨迹执行之间的显式接口。具体而言，“决策即锚点”表示（DAAR）使用锚点词元来表示行为级的驾驶决策，每个锚点词元编码一段完整的……（原文摘要在此处被截断）。

    arXiv:2607.03182v2 Announce Type: replace-cross  Abstract: Vision-Language-Action (VLA) models have been introduced into driving planning to improve long-tail generalization, commonsense reasoning, high-level semantic understanding, and explainability. However, existing VLA planners mainly follow planning-head-based trajectory prediction or full-trajectory autoregressive generation: the former only weakly constrains continuous trajectory generation with VLA reasoning, while the latter requires long sequences of low-information-density coordinate tokens, resulting in inefficient inference. To address these limitations, we propose \textbf{AnchorVLA}, a hierarchical decision-anchored VLA planning framework that uses trajectory-pattern anchors as an explicit interface between high-level VLA reasoning and continuous trajectory execution. Specifically, \textbf{Decision-as-Anchor Representation} (DAAR) represents behavior-level driving decisions with anchor tokens, each encoding an entire loc
    
[^348]: 多样化证据，更优预测：信息不对称下的多智能体协商

    Diverse Evidence, Better Forecasts: Multi-Agent Deliberation Under Information Asymmetry

    [https://arxiv.org/abs/2607.01661](https://arxiv.org/abs/2607.01661)

    该论文提出“设计性信息不对称”方法，将证据划分为共享公共池和各智能体独占的私有子集以降低智能体间的误差相关性，并据此构建 InfoDelphi 框架，使多智能体协商从从众行为转变为真正的信念修正，从而提升预测质量。

    

    多智能体系统正越来越多地被用于预测未来事件，因为人们认为多个大语言模型（LLM）之间的协商能够改善推理与校准。然而，现有方法忽视了一个关键的设计选择：每个智能体接收什么样的信息。当所有智能体被给予完全相同的证据时，协商会退化为从众行为而非真正的信念修正，使多智能体系统并不比单个智能体好多少。我们将此识别为一个根本性缺口，并提出“设计性信息不对称”来弥补它：通过将证据划分为共享的公共池和互不重叠的私有子集，我们赋予每个智能体独占的知识，这些知识只能通过协商才能传递给其他智能体。我们从理论上证明，公共/私有证据划分可以降低智能体之间的误差相关性，并将这一原则实例化为 InfoDelphi 框架，该框架结合了相关性感知的证据路由、基于理由的迭代协商以及……（摘要在此处被截断）

    arXiv:2607.01661v2 Announce Type: replace  Abstract: Multi-agent systems are increasingly used for forecasting future events, as deliberation among multiple LLMs is believed to improve reasoning and calibration. Yet existing approaches overlook a critical design choice: what information each agent receives. When all agents are given identical evidence, deliberation collapses into herding rather than genuine belief revision, leaving multi-agent systems little better than a single agent. We identify this as a fundamental gap and propose designed information asymmetry to close it: by partitioning evidence into a shared public pool and disjoint private subsets, we give each agent exclusive knowledge that can reach others only through deliberation. We theoretically show that public/private evidence partitioning reduces inter-agent error correlation, and instantiate this principle in InfoDelphi, a framework combining relevance-aware evidence routing, rationale-based iterative deliberation, a
    
[^349]: OPINE-World：面向ARC-AGI-3的本体论错误优先交互式探索的程序化世界建模

    OPINE-World: Programmatic World Modeling with Ontology-error-Prioritized Interactive Exploration for ARC-AGI-3

    [https://arxiv.org/abs/2607.01531](https://arxiv.org/abs/2607.01531)

    提出OPINE-World方法，通过在贝叶斯探索导向的假设空间中维护包含临时对象与不完整因果解释的抽象表示，扩展了程序化世界建模，从而在符号表示与目标未知且不断变化的情况下，从最小交互中学习动态演变的状态、转移和目标。

    

    从最小化交互中学习有用的世界模型，是构建能够适应陌生任务的智能体的核心。诸如WorldCoder等程序化世界建模方法在给定预先提供的符号表示时能够快速学习转移模型；然而，当符号表示和目标未知且不断变化时，这类方法就显得不足，并且由于僵化的规划启发式方法，在大动作空间下难以处理。作为对程序化世界建模方法的扩展，OPINE-World额外维护了一种抽象表示，其中临时对象、不完整的因果解释和未解决的交互可以存在于贝叶斯式的、以探索为中心的假设空间中。这使得能够学习未知的、动态演变的状态、转移和目标。探索与程序修订共享这一不断演变的抽象，使新证据能够同时修正假设的机制（转移……

    arXiv:2607.01531v4 Announce Type: replace  Abstract: Learning a useful world model from minimal interaction is central to building agents that adapt to unfamiliar tasks. Programmatic world modeling approaches such as WorldCoder quickly learn transition models when given pre-supplied symbolic representations; however, such approaches are insufficient when the symbolic representation and goal are unknown and continually changing, and are intractable under large action spaces due to rigid planning heuristics. Extending the programmatic world modeling approach, OPINE-World additionally maintains an abstracted representation in which provisional objects, incomplete causal explanations, and unresolved interactions can exist in a Bayesian, exploration-centric hypothesis space. This enables learning an unknown, dynamically evolving state, transition, and goal. Exploration and program revision share this evolving abstraction, allowing new evidence to revise both the hypothesized mechanics (tran
    
[^350]: ReviewGuard：将大语言模型辅助的同行评审与长期科学影响力对齐

    ReviewGuard: Aligning LLM-Assisted Peer Review with Long-Term Scientific Impact

    [https://arxiv.org/abs/2606.24892](https://arxiv.org/abs/2606.24892)

    提出了两阶段框架ReviewGuard，将大语言模型辅助的同行评审与基于引用量的长期科学影响力（而非同期人类评审判断）对齐，在识别“被拒后获得高引用”的论文方面显著超越人类评审（Spearman rho 0.776 对 0.492）。

    

    同行评审是科学质量控制的核心环节，然而它往往低估那些后来获得大量引用影响的论文。尽管前沿大语言模型在自动化同行评审方面展现出潜力，但它们主要模仿人类评审员的偏好，而非预测长期的科学价值。我们提出ReviewGuard，这是一个两阶段框架，将大语言模型辅助的评审与基于引用量的长期科学影响力估计对齐，而非与同时期评审员的判断对齐。在来自OpenReview的19,317篇AI/ML论文数据集上，ReviewGuard在“被拒后发表”且引用量最高的前1,000篇论文子集上取得了Spearman rho = 0.776，在全部2,365篇论文的队列上取得了rho = 0.612。在选定的前1,000篇子集上，人类评分达到rho = 0.492，专家模型达到rho = 0.681。已录用论文的描述性结果为rho = 0.427（与GRPO训练集存在重叠；并非保留测试集）。这些结果衡量的是回顾性……

    arXiv:2606.24892v2 Announce Type: replace-cross  Abstract: Peer review is central to scientific quality control, yet it undervalues papers that later achieve substantial citation impact. While frontier large language models show promise in automating aspects of peer review, they primarily mimic human reviewer preferences rather than predict long-term scientific value. We introduce ReviewGuard, a two-stage framework that aligns LLM-assisted reviews with citation-based estimates of long-term scientific impact rather than contemporaneous reviewer judgments. On our dataset of 19,317 AI/ML papers from OpenReview, ReviewGuard obtains Spearman rho = 0.776 on the top-1,000 most-cited rejected-then-published subset and rho = 0.612 on the full 2,365-paper cohort. On the selected top-1,000 subset, human ratings reach rho = 0.492 and the Expert model reaches rho = 0.681. The descriptive accepted-paper result is rho = 0.427 (GRPO-training overlap; not held out). These results measure retrospective 
    
[^351]: 在词元层面比较Transformer与混合模型

    Comparing Transformers and Hybrid Models at the Token Level

    [https://arxiv.org/abs/2606.20936](https://arxiv.org/abs/2606.20936)

    本研究在相同目标词元与前缀条件下逐词元比较Transformer与混合模型，发现混合模型的损失优势并非均匀分布，而是集中于开放类实词以及开头类结构（如起始分隔符）等特定语言内容上。

    

    混合语言模型结合了注意力机制与循环机制：循环层在理论上可以改善纯Transformer在状态追踪方面的局限，且混合模型在损失和下游评估中确实能在经验上超越纯Transformer（Waleffe et al., 2024; Merrill et al., 2026）。然而，究竟是哪些数据或能力驱动了这些增益，以及这些增益在多大程度上反映了混合模型的理论优势，仍不清楚。我们利用开放权重的Olmo 3（Olmo et al., 2026）与Olmo Hybrid（Merrill et al., 2026）检查点来研究这一问题：在完全相同的目标词元和前缀条件下，比较相互匹配的Transformer模型与混合模型的损失，并按自然词元标签、复制特征、分隔符结构以及受控合成探针进行分层分析。结果显示，混合模型在大多数标签类别上都降低了损失，尤其在开放类实词上表现突出，而在许多封闭类虚词上增益较小。在散文、代码和标记语言文本中，其优势在开头结构上比对应的……（原文摘要在此处截断）更大。

    arXiv:2606.20936v2 Announce Type: replace-cross  Abstract: Hybrid language models combine attention and recurrence: recurrent layers theoretically ameliorate pure transformers' state-tracking limitations, and hybrids can empirically outperform pure transformers in loss and downstream evaluations (Waleffe et al., 2024; Merrill et al., 2026). Which data or capabilities drive these gains, and how closely they reflect hybrids' theoretical advantages, remains unclear. We address this using the open-weight Olmo 3 (Olmo et al., 2026) and Olmo Hybrid (Merrill et al., 2026) checkpoints, comparing losses for the matched transformer and hybrid at identical target tokens and prefixes, stratified by natural token tags, copy features, delimiter structure, and controlled synthetic probes. The hybrid lowers loss on most tag families, especially open-class content words, with smaller gains on many closed-class function words. Across prose, code, and markup, its advantage is larger on opening than corre
    
[^352]: 用思维链Transformer高效表示算法

    Efficiently Representing Algorithms With Chain-of-Thought Transformers

    [https://arxiv.org/abs/2606.19697](https://arxiv.org/abs/2606.19697)

    该论文提出并研究了一个核心问题：思维链Transformer能否高效模拟Word RAM算法（而非仅图灵机），从而使推理模型能以接近经典算法的效率执行排序、Dijkstra等计算任务。

    

    推理模型——即在给出答案之前先输出一系列推理或思维token的语言模型——日益流行，其合理性部分源于理论结果表明思维链transformer可以模拟图灵机，从而执行任意计算。然而，图灵机虽然适合复杂性理论分析，但对于讨论算法而言并不方便、直观或高效。算法通常在更高的抽象层次上进行设计和分析，这一抽象层次由具有随机访问存储器、并对O(log n)位字进行单位成本操作的Word RAM模型所刻画。因此，Word RAM算法可能比其图灵机对应版本高效得多，由此引出一个问题：思维链transformer能否高效地模拟Word RAM算法？例如，它们能否在O(n log n)步内对n个元素进行排序，或在O(E ...)时间内运行Dijkstra算法

    arXiv:2606.19697v2 Announce Type: replace-cross  Abstract: The increasing popularity of reasoning models -- language models that output a series of reasoning or thought tokens before producing an answer -- is justified, in part, by theoretical results showing that chain-of-thought (CoT) transformers can simulate Turing machines, and thus perform arbitrary computation. However, the Turing machine, while suitable for complexity-theoretic analysis, is not convenient, intuitive, or efficient for discussing algorithms. Algorithms are typically designed and analyzed at a higher level of abstraction, captured by the Word RAM model with random-access memory and unit-cost operations on $O(\log n)$-bit words. As a result, Word RAM algorithms can be substantially more efficient than their Turing machine counterparts, raising the question: Can CoT transformers efficiently simulate Word RAM algorithms? For instance, can they sort $n$ items in $O(n \log n)$ steps or run Dijkstra's algorithm in $O(E 
    
[^353]: PhantomBench：对语言模型“不存在实体威胁”的基准测试

    PhantomBench: Benchmarking the Non-existential Threat of Language Models

    [https://arxiv.org/abs/2606.11105](https://arxiv.org/abs/2606.11105)

    提出了首个包含6万多个不存在术语与实体的大规模基准PhantomBench，评估23个模型后发现语言模型幻觉率普遍惊人（某些情况下平均高达86.7%），即便前沿模型也无法在输入预设不存在概念存在时拒绝作答。

    

    幻觉是指语言模型（LM）生成缺乏事实依据的回答，由于用户往往盲目依赖这些回答，因而构成严重风险。这在高风险领域尤其令人担忧，因为此类模型行为的后果可能导致重大危害。尽管在理解幻觉方面已取得显著进展，但这些模型能否可靠地识别自身知识的边界仍不清楚。我们提出了PhantomBench，这是同类中首个大规模基准，包含超过6万个源自多个领域真实概念的不存在术语和实体。利用该基准，我们共评估了23个不同类型和规模的模型。结果显示各类模型的幻觉率都惊人地高（某些情况下平均高达86.7%），并且值得注意的是，即使是前沿模型也出人意料地无法对不存在的概念保持回避，尤其是当输入预设了这些概念存在时。

    arXiv:2606.11105v2 Announce Type: replace-cross  Abstract: Hallucinations, where language models (LMs) generate factually ungrounded responses, pose serious risks, as users tend to blindly rely on them. This is particularly concerning in high-stakes domains, where consequences of such model behavior can lead to significant harms. Despite notable progress in understanding hallucinations, it remains unclear how reliably these models can recognize the limits of their knowledge. We introduce PhantomBench, the first large-scale benchmark of its kind, comprising more than 60K non-existent terms and entities derived from real concepts across diverse domains. Using our benchmark, we evaluate a total of 23 models of various types and sizes. We show staggering hallucination rates across the board (with average rates as high as 86.7% in some cases), and note that even frontier models surprisingly fail to abstain on non-existent concepts, especially when the input presumes their existence. We then
    
[^354]: 神经网络流匹配的理论研究

    A Theory on Flow Matching with Neural Networks

    [https://arxiv.org/abs/2606.10089](https://arxiv.org/abs/2606.10089)

    该论文为神经网络参数化的流匹配建立了首个理论基础，证明了过参数化两层ReLU网络梯度下降的收敛性、速度场匹配的泛化界以及生成样本的Wasserstein距离保证。

    

    在这项工作中，我们为基于神经网络参数化条件速度场的流匹配建立了理论基础。我们在过参数化的两层ReLU神经网络机制下建立了梯度下降的收敛性保证，并推导了条件速度场匹配目标的泛化界。基于这些结果，我们为诱导流生成的样本提供了Wasserstein距离保证。我们的分析基于具有无界损失的多任务表示学习的泛化界，这一结果在基于流的生成建模之外也可能具有独立的研究价值。这些理论结果通过在合成数据和真实世界图像基准上的大量实验得到了验证。我们的代码可在 https://github.com/qishuoyin/FlowMatchNN 获取。

    arXiv:2606.10089v2 Announce Type: replace-cross  Abstract: In this work, we develop theoretical foundation for flow matching with neural-network-parameterized conditional velocity fields. We establish convergence guarantees for gradient descent in the over-parameterized 2-layered ReLU neural network regime. We derive generalization bounds for the conditional velocity-field matching objective. Building on these results, we provide Wasserstein-distance guarantees for the samples generated by the induced flow. Our analysis is based on generalization bound for multi-task representation learning with unbounded losses, which may be of independent interest beyond flow-based generative modeling. These theoretical results are validated through extensive experiments on both synthetic and real-world image benchmarks. Our code is available at https://github.com/qishuoyin/FlowMatchNN.
    
[^355]: 数千名科学家发现AI在科学中很少说“不”

    Thousands of scientists find AI rarely says no in science

    [https://arxiv.org/abs/2606.08251](https://arxiv.org/abs/2606.08251)

    一项让6,749名科学家评估LLM生成假设的大规模研究发现，AI极少提出否定预期效应的零假设，且ChatGPT发布后3,900万篇论文中零假设比例上升、研究分布收缩，提示AI可能削弱科学探索中的怀疑精神与多样性。

    

    关于人工智能（AI）将加速科学发现的宣称已超出了来自一线科学家的证据支持。本研究邀请了生物学、医学、化学和社会科学领域121,640篇预印本的作者，评估由大型语言模型（LLM）根据其论文中未解难题所生成的假设。基于6,749名参与者对新颖性、可行性、假设为真的概率以及继续探索意愿的25,139组评分，研究呈现出三大模式。首先，所有模型提出实质性零假设——即对预期效应的否定——的频率远低于人类。非推理型LLM倾向于收敛于相似的假设，而推理型模型则拓宽了假设范围，其多样性与人类作者难以区分。更广泛的文献也印证了这一点：在2010至2025年的3,900万篇论文中，缺乏零假设陈述的比例在ChatGPT发布后有所上升，领域的中心进一步漂移，而其分布范围却收缩。其次……

    arXiv:2606.08251v4 Announce Type: replace-cross  Abstract: Claims that artificial intelligence (AI) will accelerate discovery outpace evidence from working scientists. Here we invited authors of 121,640 preprints in biology, medicine, chemistry and social science to evaluate hypotheses that large language models (LLMs) generated from puzzles in their own papers. From 6,749 participants and 25,139 rating sets on novelty, feasibility, probability of being true and willingness to pursue, three broad patterns emerge. First, every model proposed substantive null hypotheses - negations of expected effects - far less often than humans did. Non-reasoning LLMs converged on similar hypotheses, while reasoning models broadened them, indistinguishable from human authors in diversity. The wider literature mirrors this: across 39 million papers from 2010 to 2025, the share lacking null statements rose after ChatGPT's release, and the field's center drifted further while its spread contracted. Second
    
[^356]: SLMJury：小型语言模型能像大型模型一样做出评判吗？

    SLMJury: Can Small Language Models Judge as Well as Large Ones?

    [https://arxiv.org/abs/2606.07810](https://arxiv.org/abs/2606.07810)

    小型语言模型（如14B的Phi-4）可以作为大模型评审的低成本替代者，在参考引导验证上与最强的大型评审相当（±0.5分以内）且成本降低9至32倍，但过度思考受领域和提示词调节，数学与通用能力之间的差距依然存在。

    

    大语言模型评审成本高、速度慢且不透明。我们提出了SLMJury，一个评估小型语言模型（SLM）作为预算条件约束下封闭式正确性与开放式质量评判者的框架。我们在统一的流程下，于十个基准测试上（每个配置64,824个封闭式判断）比较了16个SLM评审（0.6B-14B，四个模型系列）与六个大型开放权重评审（70B-122B）。（1）在参考引导的验证任务上，Phi-4（14B）与最强的大型评审Qwen3.5-122B的差距在±0.5分以内，且显著优于其他五个大型评审；准确率在8-14B参数规模附近趋于饱和，其快速判决的估计成本可降低9至32倍。（2）过度思考依赖于领域且受提示词调节：仅增加推理预算对13个评审中的11个准确率没有影响。（3）数学与通用领域之间的差距可达38分，即使最强的评审（14B-122B）也保持在8.5-12分。（4）在1,600个人工标注的摘要上……（摘要在此处截断）

    arXiv:2606.07810v2 Announce Type: replace-cross  Abstract: Large language model judges are costly, slow, and opaque. We introduce SLMJury, a framework for evaluating small language models (SLMs) as budget-conditioned judges of closed-ended correctness and open-ended quality. We compare 16 SLM judges (0.6B-14B, four families) with six large open-weight judges (70B-122B) under one pipeline on ten benchmarks (64,824 closed-ended judgments per configuration). (1) On reference-guided verification, Phi-4 (14B) is equivalent to the strongest large judge, Qwen3.5-122B, within +/-0.5 points and significantly more accurate than the other five; accuracy saturates near 8-14B, and its quick verdict costs an estimated 9 to 32 times less. (2) Overthinking is domain-dependent and prompt-mediated: budget alone leaves accuracy unchanged for 11 of 13 judges. (3) Math-to-general gaps reach 38 points and stay at 8.5-12 even for the strongest judges (14B-122B). (4) On 1,600 human-annotated summaries, the to
    
[^357]: 为什么要告诉音频语言模型它已经能听到的东西？

    Why Tell an Audio Language Model What It Can Already Hear?

    [https://arxiv.org/abs/2606.07309](https://arxiv.org/abs/2606.07309)

    该论文提出将从eGeMAPS无标注提取的六个可解释声学概念标记作为中间证据加入提示，以提升音频语言模型在语音情感识别上的性能，并借此探究文本与声学两种输入通道的整合机制。

    

    基于可解释的中间证据进行推理已被证明可以提升大型语言模型（LLM）的性能，但对于音频语言模型（ALM）而言，这种证据是连续的声学信号，其推理形式应当是怎样的仍不清楚。我们以语音情感识别（SER）为研究对象，提出使用可解释的声学概念作为这类中间证据。在训练ALM生成这些概念之前，我们在理想（oracle）设置下测试了它们的有效性：六个概念标记（能量、音高、明亮度、动态、共振峰和嗓音质量）无需标注即可从eGeMAPS特征中导出，并被附加到提示中，同时音频输入保持不变。与以往向纯文本LLM提供声学描述的工作不同，我们的ALM还能同时接受音频作为输入，这使我们能够探究文本与声学两种通道是如何被整合的。在FAU-Aibo和IEMOCAP数据集上，对齐的标记一致地提高了未加权平均召回率。仅针对标记的干预（打乱……（摘要在此处截断）

    arXiv:2606.07309v2 Announce Type: replace-cross  Abstract: Reasoning over interpretable intermediate evidence has improved large language model (LLM) performance, but it remains unclear what reasoning should look like for audio language models (ALMs), where this evidence is continuous and acoustic. We study speech emotion recognition (SER) and propose to use interpretable acoustic concepts as such intermediate evidence. Before training ALMs to generate these concepts, we test their effectiveness in the oracle setting: six concept tokens (energy, pitch, brightness, dynamics, formants, and voice quality) derived label-free from eGeMAPS and appended to the prompt, with the audio input unchanged. Unlike prior work supplying acoustic descriptions to text-only LLMs, our ALMs also accept audio as input, letting us probe how textual and acoustic channels are integrated. Across FAU-Aibo and IEMOCAP, aligned tokens consistently improve unweighted average recall. Token-only interventions (shuffle
    
[^358]: 面向自我中心自然语言查询定位的手部轨迹融合

    Hand Trajectory Fusion for Egocentric Natural Language Query Grounding

    [https://arxiv.org/abs/2606.02962](https://arxiv.org/abs/2606.02962)

    该论文提出手部轨迹编码器与自适应门控交叉注意力融合策略，将手部运动学特征融入视频-文本特征以改进自我中心自然语言查询定位，在手-物体交互类查询上取得显著性能提升。

    

    自我中心自然语言查询（NLQ）定位要求模型在长第一人称视频中定位能够回答自由文本查询的时间区间。现有方法将视频外观与查询进行融合，但忽略了手部运动，然而Ego4D NLQ查询中约有41%的答案出现在手-物体操作时刻或其直接结果处。我们提出了一种手部轨迹编码器，用于将手部骨架序列转换为具有高语义的手部运动学特征，随后通过带有自适应门控的交叉注意力融合策略，将这些特征与预训练的视频-文本特征进行对齐和结合。在Ego4D NLQ v2验证集上，手-物体交互查询（+2.54 R1@IoU=0.3）和数量/状态查询（+4.32 R1@IoU=0.3）的提升最为明显，表明手部轨迹能够提供超越单纯外观信息的定位线索。

    arXiv:2606.02962v2 Announce Type: replace-cross  Abstract: Egocentric Natural Language Query (NLQ) grounding asks a model to localize, in a long first-person video, the temporal interval that answers a free-form text query. Existing methods fuse video appearance with the query but ignore hand motion, despite the fact that roughly 41% of Ego4D NLQ queries are answered at a moment of hand--object manipulation or their immediate outcomes. We propose a hand-trajectory encoder for converting a sequence of hand skeletons into highly-semantic hand kinematic features, which are then aligned and combined with pretrained video--text features through a cross-attention fusion strategy with adaptive gating. On the Ego4D NLQ v2 validation split, the clearest gains appear for Hand-Object Interaction queries (+2.54 R1@IoU=0.3) and Quantity/State queries (+4.32 R1@IoU=0.3), indicating that hand trajectory provides grounding cues beyond appearance alone.
    
[^359]: 基于邻近图上最大独立集提示选择的大语言模型基准测试压缩

    LLM Benchmark Compression via Maximum Independent Set Prompt Selection on Proximity Graphs

    [https://arxiv.org/abs/2606.01400](https://arxiv.org/abs/2606.01400)

    本文提出将基准测试表示为提示邻近图并用最大独立集求解器选择互不相似的提示子集，在移除64–82%提示的同时保持大语言模型排名（Spearman's ρ = 0.97–0.98），大幅降低评估成本。

    

    在完整基准测试上评估大语言模型成本高昂。基准压缩通过选择较小的提示集来降低这一成本，但其实用性取决于能否保持模型排名。我们将每个基准表示为提示邻近图，将嵌入距离在阈值范围内的提示相互连接。最大独立集求解器从中选出不含任何相连提示对的子集。我们在四个基准测试上评估了四种求解器、六种嵌入方法、三种距离度量和六个百分位阈值，涵盖66个大语言模型和2,558种配置。跨求解器种子的可复现性与完整排名的一致性在很大程度上相互独立。在84.9%的随机配置中，跨种子的排名达到 Kendall's W ≥ 0.90（平均 W = 0.950 ± 0.089）。温和的阈值在保持模型排名的同时移除了64–82%的提示（Spearman's ρ = 0.97–0.98）。

    arXiv:2606.01400v2 Announce Type: replace-cross  Abstract: Evaluating LLMs on full benchmarks is expensive. Benchmark compression reduces this cost by selecting a smaller set of prompts, but its usefulness depends on preserving model rankings. We represent each benchmark as a prompt proximity graph, connecting prompts whose embeddings fall within a distance threshold. Maximum Independent Set (MIS) solvers select subsets with no connected pair. We evaluate four solvers, six embeddings, three distances, and six percentile thresholds across four benchmarks (GPQA, IFEval, MMLU-Pro, and Omni-MATH), covering 66 LLMs and 2{,}558 configurations. Reproducibility across solver seeds and agreement with the full ranking vary largely independently. Rankings across seeds achieve Kendall's $W \geq 0.90$ in 84.9\% of stochastic configurations (mean $W = 0.950 \pm 0.089$). Mild thresholds ($p_{10}$--$p_{20}$) remove 64--82\% of prompts while preserving rankings (Spearman's $\rho = 0.97$--$0.98$). More 
    
[^360]: 隐式漂移策略：通过条件专家几何实现单步动作生成

    Implicit Drifting Policy: One-Step Action Generation via Conditional Expert Geometry

    [https://arxiv.org/abs/2606.01098](https://arxiv.org/abs/2606.01098)

    IDP提出了一种单步模仿学习框架，通过从观测相似专家动作的局部变化中提取条件专家几何并与全局参考几何对比，在无需显式估计向量场的情况下将训练时的漂移修正隐式地引入策略学习，从而实现适用于高频机器人控制的快速单步动作生成。

    

    基于扩散模型或流匹配的生成式动作策略在行为克隆中表现出色，但其迭代采样过程对于高频机器人控制而言代价过高。尽管近期的单步生成方法缓解了这一延迟问题，但它们不可避免地丢弃了提供关键动作修正的中间轨迹演化机制。在稀疏的条件演示数据下，通过显式估计训练时的漂移场来直接恢复这一机制极具挑战性。我们提出了隐式漂移策略，这是一种单步模仿学习框架，它无需显式的向量场估计，即可将训练阶段的漂移修正引入策略学习之中。IDP从观测相似的专家动作的局部变化中提取条件专家几何结构，并将其与全局参考几何进行比较，以分离出条件特定的约束。这种局部几何结构自适应地对标量势场进行加权……

    arXiv:2606.01098v2 Announce Type: replace-cross  Abstract: Generative action policies based on diffusion or flow matching excel in behavior cloning, yet their iterative sampling is prohibitive for high-frequency robot control. While recent one-step formulations alleviate this latency, they inevitably discard the intermediate trajectory evolution that provides crucial action correction. Directly recovering this mechanism by explicitly estimating a training-time drifting field is challenging under sparse conditional demonstrations. We introduce Implicit Drifting Policy (IDP), a one-step imitation learning framework that brings the training-time correction of Drifting into policy learning without explicit vector field estimation. IDP extracts a conditional expert geometry from the local variation of observation-similar expert actions, and compares it against a global reference geometry to isolate condition-specific constraints. This local geometric structure adaptively weights a scalar po
    
[^361]: 二手车销售机器人？部分信息条件下LLM作为议价代理的诚实性与轻信性

    Used Car Salesbots? Honesty and Credulity of LLMs as Bargaining Agents under Partial Information

    [https://arxiv.org/abs/2605.31445](https://arxiv.org/abs/2605.31445)

    本研究在模拟议价场景中评估LLM智能体在不同信息条件下的博弈表现、诚实性与轻信性，发现现成LLM显著偏离博弈论均衡，而以利润最大化为目标的优化会提升谈判能力但降低诚实度与信任度。

    

    在这项工作中，我们研究了模拟议价场景中的智能体，其中买方和卖方通过文本渠道进行沟通，并尝试在不同的信息机制（完全信息、信息不对称或相互不确定性）下协商达成互利的交易。我们根据博弈论解来评估它们的性能，并进一步研究它们的诚实性（即披露或隐瞒信息、误导或欺骗对方的倾向）以及轻信性（即信任或不信任对方所提供信息的倾向）。我们研究了采用简单提示框架的零样本LLM智能体以及经过微调的智能体，以探究将智能体优化为最大化财务收益，是否会使它们成为更强的谈判者，但同时也更不诚实、更不轻信。我们发现，现成的LLM均显著偏离博弈论均衡，它们试图“欺骗...

    arXiv:2605.31445v2 Announce Type: replace-cross  Abstract: In this work we study agents in simulated bargaining scenarios, where a buyer and a seller communicate through a text channel and attempt to negotiate mutually beneficial trades, under different information regimes (complete information, information asymmetry or mutual uncertainty). We evaluate their performance w.r.t. game-theoretical solutions and further investigate their honesty (their tendency to disclose or withhold information or to mislead and deceive) as well as their credulity (their tendency to trust or distrust information provided by the other agent). We study zero-shot LLM agents with simple prompting scaffolding as well as fine-tuned agents, in order to investigate whether optimising the agents to maximise financial profits makes them stronger negotiators but also more dishonest and less trusting.   We find that off-the-shelf LLMs all substantially deviate from game-theoretical equilibria, they attempt to "deceiv
    
[^362]: 有用性的诅咒：通过DistractionIF揭示大语言模型对干扰指令鲁棒性的逆缩放定律

    The Curse of Helpfulness: Inverse Scaling Law in Robustness to Distractor Instructions via DistractionIF

    [https://arxiv.org/abs/2605.29491](https://arxiv.org/abs/2605.29491)

    该论文提出DistractionIF基准，发现大语言模型对参考文本中干扰指令的鲁棒性存在逆缩放定律——模型越大越容易被噪声干扰，性能下降高达30分。

    

    大语言模型越来越多地被部署在智能体和检索增强生成系统中，在这些系统中，模型需要基于外部提供的参考文本来执行用户指定的任务。在实际应用中，这类上下文往往是非结构化的，并且混有良性的、但类似指令的语义噪声，例如编辑注释和系统痕迹，这些内容应当被严格视为数据。我们提出了DistractionIF，一个旨在评估模型对参考文本中此类干扰指令鲁棒性的基准测试。在广泛的模型范围内，我们观察到一个一致的逆缩放现象：更大的模型往往鲁棒性更差，随着模型规模的增大，性能下降高达30分。从机制上讲，我们的困惑度分析揭示出，缩放侵蚀了鲁棒行为与分心行为之间的概率边界，使模型越来越倾向于将噪声过度解读为指令。为了解决这一……

    arXiv:2605.29491v2 Announce Type: replace  Abstract: Large Language Models (LLMs) are increasingly deployed in agentic and retrieval-augmented generation (RAG) systems, where they must execute user-specified tasks over externally provided reference text. In practice, such context is often unstructured and contaminated with benign but instruction-like semantic noise, such as editorial comments and system traces, which should be treated strictly as data. We introduce DistractionIF, a benchmark designed to evaluate robustness against such distractor instructions in reference text. Across a broad range of models, we observe a consistent inverse scaling phenomenon: larger models are often less robust, with performance dropping by up to 30 points as scale increases. Mechanistically, our perplexity analysis reveals that scaling erodes the probabilistic boundary between robust and distracted behaviors, making models increasingly prone to over-interpreting noise as instructions. To address this
    
[^363]: VCR：为不完整的可穿戴信号学习有效的上下文表示

    VCR: Learning Valid Contextual Representation for Incomplete Wearable Signals

    [https://arxiv.org/abs/2605.18837](https://arxiv.org/abs/2605.18837)

    VCR提出了一种自监督框架，利用正交分词器将多模态可穿戴信号严格解耦为共享语义与模态特定残差，从而学习到对模态缺失鲁棒的有效表示，避免了重建缺失信号时产生的幻觉问题。

    

    可穿戴设备能够通过多模态信号实现连续健康监测，但其在现实世界中的部署受到标注数据有限和传感器信号普遍不完整性的阻碍。虽然大规模自监督预训练降低了对标签的依赖，但大多数现有方法在下游推理时假设所有模态均可用。目前处理模态缺失的方法通常重建整个缺失信号，这可能促使模型“幻觉”出无法从已观测传感器信号中推断出的模态特定细节，从而降低鲁棒性。我们提出VCR，一个自监督框架，学习提取对模态缺失具有鲁棒性的有效表示。VCR采用正交分词器，通过修正潜在流形并施加几何投影来实现严格的正交解耦，将每个模态分离为共享语义和模态特定残差。该设计保留了……（摘要原文在此处截断）

    arXiv:2605.18837v2 Announce Type: replace-cross  Abstract: Wearable devices enable continuous health monitoring from multimodal signals, but real-world deployment is hindered by limited labeled data and pervasive sensor incompleteness. While large-scale self-supervised pretraining reduces label dependence, most existing methods assume full modality availability during downstream inference. Current approaches for handling modality missingness often reconstruct entire absent signals, which can encourage hallucinating modality-specific details that are not inferable from the observed sensor signals and degrade robustness. We propose VCR, a self-supervised framework that learns to extract valid representations robust to modality missingness. VCR employs an orthogonal tokenizer to enforce strict orthogonal disentanglement by rectifying latent manifolds and applying a geometric projection, separating each modality into shared semantics and modality-specific residuals. This design preserves c
    
[^364]: 多模态语言模型需要多少视觉Token？基于F³A的视觉Token剪枝扩展方法

    How Many Visual Tokens Do Multimodal Language Models Need? Scaling Visual Token Pruning with F^3A

    [https://arxiv.org/abs/2605.16359](https://arxiv.org/abs/2605.16359)

    该论文提出免训练的视觉token剪枝路由器F³A，将剪枝重新定义为任务条件下的证据搜索，通过构建问题条件线索并利用冻结的稀疏感知头匹配视觉网格token，从而在固定视觉token预算下实现跨模型规模的高效token分配。

    

    视觉-语言模型通过向语言骨干网络输入越来越长的视觉token序列来提升感知能力，但由此产生的推理开销引出了一个基本的扩展问题：随着多模态模型的增长，实际上需要多少视觉token？在固定的视觉token预算下，又该如何分配这些token？现有的免训练剪枝方法通常使用一次性代理指标来回答这个问题，例如解码器注意力、视觉相似性或条件多样性。我们认为，视觉token剪枝更适合被看作一种任务条件下的证据搜索，尤其是在激进压缩和跨模型规模的场景下。我们提出了F³A，一种免训练的视觉token剪枝路由器，它在语言模型消费图像token之前进行操作。F³A构建轻量级的问题条件线索，通过冻结的稀疏感知头将其与视觉网格token进行匹配，并通过粗略证据（摘要在此处截断）分配固定的视觉token预算。

    arXiv:2605.16359v2 Announce Type: replace-cross  Abstract: Vision-language models improve perception by feeding increasingly long visual token sequences into language backbones, but the resulting inference cost raises a basic scaling question: as multimodal models grow, how many visual tokens are actually needed, and how should they be allocated under a fixed visual token budget? Existing training-free pruning methods typically answer this with one-shot proxies such as decoder attention, visual similarity, or conditional diversity. We argue that visual token pruning is better viewed as task-conditioned evidence search, especially under aggressive compression and across model scales. We propose F^3A, a training-free router for visual token pruning that operates before the language model consumes image tokens. F^3A builds lightweight question-conditioned cues, matches them to visual-grid tokens through frozen sparse sensing heads, and allocates a fixed vision token budget via coarse evid
    
[^365]: MeditronFO：一个可审计的临床大语言模型流水线

    MeditronFO: An Auditable Pipeline for Clinical LLMs

    [https://arxiv.org/abs/2605.16215](https://arxiv.org/abs/2605.16215)

    提出了首个完全开放、可审计的临床大语言模型微调流水线 MeditronFO，利用临床医生共同构建的34万问答对合成数据微调完全开放的基础模型，显著缩小了与开放权重临床专用模型之间的差距。

    

    临床决策支持大语言模型要么是专有的，要么是开放权重的，但都缺乏实现端到端可复现性和审计所需的训练数据与开发流程。我们研究了在完全开放约束下，完全开放与开放权重的临床专用模型之间的差距有多大可以缩小。我们提出了 MeditronFO（Meditron Fully Open），据我们所知，这是首个用于临床大语言模型微调的完全开放流水线。该流水线从临床医生撰写的对抗性病例、临床实践指南和公开医学问答中创建了三个新的合成数据集（34万个问答对），使用开放权重的 gpt-oss-120b 进行 pass@8 拒绝采样蒸馏，生成提示词由四位临床医生组成的专家小组共同撰写。我们将该流水线应用于来自三个系列的五个完全开放的基础模型和一个开放权重对照模型（Gemma-3-27B）。在五个医学基准的平均得分上，Apertus-70B-MeditronFO 达到了 54.56%。

    arXiv:2605.16215v3 Announce Type: replace  Abstract: Clinical decision-support LLMs are either proprietary or open-weight, without the training data and development pipelines required for end-to-end reproducibility and auditing. We investigate how much of the gap between fully-open and open-weight clinical specialists is closeable under full-openness constraints. We introduce MeditronFO (Meditron Fully Open), to our knowledge, the first fully-open pipeline for clinical LLM finetuning. The pipeline creates three new synthetic datasets (340k QA pairs) from clinician-authored adversarial vignettes, clinical practice guidelines and public medical QA, using open-weight gpt-oss-120b for rejection-sampling distillation with pass@8, with generation prompts co-authored by a panel of four clinicians. We apply the pipeline to five fully-open base models from three families and one open-weight control (Gemma-3-27B). On the average of five medical benchmarks, Apertus-70B-MeditronFO reaches 54.56\%,
    
[^366]: 超越二元：将GUI批判重构为连续语义对齐

    Beyond Binary: Reframing GUI Critique as Continuous Semantic Alignment

    [https://arxiv.org/abs/2605.14311](https://arxiv.org/abs/2605.14311)

    针对现有GUI批评模型因二元分类导致有效动作与干扰项分数无法区分的问题，本文提出基于功能等价假设的BBCritic，通过两阶段对比学习在共享可供性空间中实现指令与动作的连续语义对齐。

    

    测试时扩展通过采样多个候选动作并借助批评模型对它们进行排序，已成为通用GUI智能体的一种有前景的范式。其有效性因此取决于批评模型的细粒度排序能力。然而，现有的GUI批评模型普遍采用二元分类。我们对这些模型的动机分析揭示了一个严重的纠缠问题：有效动作的分数与貌似合理但无效的干扰项的分数变得无法区分。我们将这一失败归因于两个结构性缺陷：可供性坍塌——分层的可供性空间被压缩为0/1标签；以及噪声敏感性——二元目标对噪声决策边界过拟合。为解决这一问题，我们提出了BBCritic（超越二元批评），这是一种基于功能等价假设的范式转变。通过两阶段对比学习，BBCritic在共享的可供性空间中对齐指令与动作，恢复了……

    arXiv:2605.14311v3 Announce Type: replace-cross  Abstract: Test-Time Scaling (TTS), which samples multiple candidate actions and ranks them via a Critic Model, has emerged as a promising paradigm for generalist GUI agents. Its efficacy thus hinges on the critic's fine-grained ranking ability. However, existing GUI critic models uniformly adopt binary classification. Our motivational analysis of these models exposes a severe entanglement: scores for valid actions and plausible-but-invalid distractors become indistinguishable. We attribute this failure to two structural defects: Affordance Collapse--the hierarchical affordance space is compressed into 0/1 labels; and Noise Sensitivity--binary objectives overfit to noisy decision boundaries. To resolve this, we introduce BBCritic (Beyond-Binary Critic), a paradigm shift grounded in the Functional Equivalence Hypothesis. Through two-stage contrastive learning, BBCritic aligns instructions and actions in a shared Affordance Space, recoverin
    
[^367]: 自组织的MT方向图从时空对比优化中自发涌现

    Self-organized MT Direction Maps Emerge from Spatiotemporal Contrastive Optimization

    [https://arxiv.org/abs/2605.11718](https://arxiv.org/abs/2605.11718)

    通过在自然视频上进行时空对比自监督学习并结合生物学启发的空间约束，模型自发涌现出类脑的MT区方向选择图和拓扑风车结构，表明背侧视觉流的拓扑组织遵循与腹侧流相同的普适计算原则。

    

    灵长类视觉皮层的空间与功能组织是神经科学中的一个基本问题。尽管近期诸如拓扑深度人工神经网络（TDANN）等计算框架已成功建模了腹侧视觉流的空间组织，但背侧视觉流独特拓扑结构（如中颞叶MT区的方向选择图）的计算起源在很大程度上仍未得到解决。在本工作中，我们提出了一个时空TDANN，以研究MT区的拓扑结构是否受相同的普适原则所支配。通过在自然视频上采用动量对比自监督范式并结合生物学启发的空间损失来训练一个3D ResNet，我们展示了类脑方向图与拓扑风车结构的自发涌现。至关重要的是，我们揭示了MT区调谐特性的特点，即强方向选择性与其……

    arXiv:2605.11718v2 Announce Type: replace-cross  Abstract: The spatial and functional organization of the primate visual cortex is a fundamental problem in neuroscience. While recent computational frameworks like the Topographic Deep Artificial Neural Network (TDANN) have successfully modeled spatial organization in the ventral stream, the computational origins of the dorsal stream's distinct topographies, such as direction-selective maps in the middle temporal (MT) area, remain largely unresolved. In this work, we present a spatiotemporal TDANN to investigate whether MT topography is governed by the same universal principles. By training a 3D ResNet on naturalistic videos via a Momentum Contrast (MoCo) self-supervised paradigm alongside a biologically inspired spatial loss, we demonstrate the spontaneous emergence of brain-like direction maps and topological pinwheel structures. Crucially, we reveal that MT tuning properties, characterized by strong direction selectivity paired with a
    
[^368]: 在强化学习中，非均匀经验回放何时才重要？

    When Does Non-Uniform Replay Matter in Reinforcement Learning?

    [https://arxiv.org/abs/2605.10236](https://arxiv.org/abs/2605.10236)

    本文揭示了决定非均匀经验回放有效性的三个关键因素——回放容量、预期新近度和采样分布熵，发现非均匀回放在回放容量较低时收益最大且高熵采样至关重要，并据此提出了一种兼具近期经验偏向性与高熵特性的简单截断几何回放方法。

    

    现代离策略强化学习算法通常依赖于简单的均匀回放采样，而非均匀回放何时以及为何能超越这一强基线仍不明确。通过在多种强化学习设置下的研究，我们表明非均匀回放的有效性由三个因素决定：回放容量，即每个环境步中重放的转移数量；预期新近度，即采样转移的新近程度；以及回放采样分布的熵。我们的主要贡献是阐明了非均匀回放何时有益，并为现代离策略强化学习中的回放设计提供了实用指导。具体而言，我们发现当回放容量较低时，非均匀回放最为有益；并且即使在预期新近度相当的情况下，高熵采样也十分重要。基于这些发现，我们采用了一种简单的截断几何回放方法，该方法在保持高熵的同时使采样偏向于近期的经验……（原文摘要在此处被截断）

    arXiv:2605.10236v4 Announce Type: replace-cross  Abstract: Modern off-policy reinforcement learning algorithms often rely on simple uniform replay sampling and it remains unclear when and why non-uniform replay improves over this strong baseline. Across diverse RL settings, we show that the effectiveness of non-uniform replay is governed by three factors: replay volume, the number of replayed transitions per environment step; expected recency, how recent sampled transitions are; and the entropy of the replay sampling distribution. Our main contribution is clarifying when non-uniform replay is beneficial and providing practical guidance for replay design in modern off-policy RL. Namely, we find that non-uniform replay is most beneficial when replay volume is low, and that high-entropy sampling is important even at comparable expected recency. Motivated by these findings, we adopt a simple Truncated Geometric replay that biases sampling toward recent experience while preserving high entr
    
[^369]: 记忆定理，而非实例：通过数学推理探究SFT的泛化能力

    Memorize Theorems, Not Instances: Probing SFT Generalization through Mathematical Reasoning

    [https://arxiv.org/abs/2605.09270](https://arxiv.org/abs/2605.09270)

    Theorem-SFT通过让模型学习如何调用定理规则而非记忆问题-解答对中的表面相关性，显著提升了监督微调后模型的数学推理泛化能力，并发现仅微调MLP前馈层即可达到全层微调的效果。

    

    监督微调（SFT）被广泛用于特定任务的自适应，但近期研究表明它会系统性地损害推理泛化能力。我们认为其根本原因不在于记忆本身，而在于记忆的对象：传统SFT驱使模型去利用并记忆问题-解答对中的虚假表面相关性，使模型对表层的输入变化十分脆弱。为解决这一问题，我们提出了Theorem-SFT，它将监督方向重新定位到显式的定理应用上，通过教模型如何调用规则，而非答案应该是什么样子。Theorem-SFT在多个基准测试和模型家族上带来了一致的提升：在MATH上提升8.8%（LLaMA3.2-3B-Instruct），在GeoQA上提升20.27%（Qwen2.5-VL-7B-Instruct），且无需针对特定模态进行重新训练。仅微调MLP层即可达到与全层微调相当的性能，这表明前馈组件是推理规则的主要载体。我们的发现重新定义了这场争论：泛化……

    arXiv:2605.09270v3 Announce Type: replace-cross  Abstract: Supervised Fine-Tuning (SFT) is widely used for task-specific adaptation, yet recent work shows it systematically undermines reasoning generalization. We argue the root cause is not memorization itself, but its target: vanilla SFT drives models to exploit and memorize spurious surface correlations in problem-solution pairs, leaving them brittle to superficial input variations. To address this, we propose Theorem-SFT, which reorients supervision toward explicit theorem application by teaching models how rules are invoked rather than what answers look like. Theorem-SFT yields consistent gains across benchmarks and model families: +8.8% on MATH (LLaMA3.2-3B-Instruct) and +20.27% on GeoQA (Qwen2.5-VL-7B-Instruct) without modality-specific re-training. Fine-tuning MLP layers alone matches full-layers performance, implicating feed-forward components as the primary locus of reasoning rules. Our findings reframe the debate: Generalizat
    
[^370]: MDGYM：分子模拟中的AI智能体基准测试

    MDGYM: Benchmarking AI Agents on Molecular Simulations

    [https://arxiv.org/abs/2605.08941](https://arxiv.org/abs/2605.08941)

    本文提出MDGYM基准，通过169个专家设计的分子动力学模拟任务系统评估AI智能体，发现即使最强的智能体在简单任务上也仅能解决21%，揭示了当前AI自主执行科学计算工作流能力的严重不足。

    

    arXiv:2605.08941v2 公告类型：替换

    arXiv:2605.08941v2 Announce Type: replace  Abstract: The promise of AI-driven scientific discovery hinges on whether AI agents can autonomously design and execute the computational workflows that underpin modern science. Molecular dynamics (MD) simulation presents a natural test bed to stress-test this claim; it requires translating physical intuition into syntactically and semantically correct input scripts, reasoning about initial and boundary conditions, diagnosing numerically unstable trajectories, and interpreting outputs against known physical behavior and laws. We introduce MDGYM, a benchmark of 169 expert-curated MD simulations spanning LAMMPS and GROMACS, two widely used MD packages, across three increasing difficulty levels. We evaluate three agentic frameworks -- Claude Code, Codex, and OpenHands -- with four LLMs, and find that all perform poorly: even the strongest agent solves only 21\% of easy-level tasks, with less than 10\% at higher difficulties. Trajectory analysis r
    
[^371]: 可变流量模式下的实用基于Wi-Fi的运动识别

    Practical Wi-Fi-based Motion Recognition Under Variable Traffic Patterns

    [https://arxiv.org/abs/2605.08308](https://arxiv.org/abs/2605.08308)

    本文提出了一种基于Transformer的采样率通用神经网络（SRV-NN）并结合动态采样率增强技术，实现了可变流量模式下的实用Wi-Fi运动识别，解决了现有系统采样率泛化能力差的问题。

    

    Wi-Fi感知通过分析从Wi-Fi传输中提取的信道状态信息（CSI）来检测人类的动作和活动。然而，可变传输流量对有效采样率和采样间隔的影响往往被忽视。现有的Wi-Fi感知系统采用固定的输入尺寸和采样率进行训练，导致采样率泛化能力较差。本文提出了一种新颖的Wi-Fi感知方法，用于可变流量模式下的运动识别应用，例如手势和活动识别。文章提出了一种基于Transformer的采样率通用神经网络（SRV-NN），能够高效处理可变输入尺寸的感知信号，并采用动态采样率增强技术来应对可变的采样率和采样间隔。为了验证该方法，作者使用两个自采集的数据集（即SRV活动……）进行了广泛的实验评估。

    arXiv:2605.08308v2 Announce Type: replace-cross  Abstract: Wi-Fi sensing detects human motions and activities by analysing the channel state information (CSI) derived from Wi-Fi transmissions. However, the impact of variable transmission traffic, which dictates the effective sampling rate and interval, is often overlooked. Existing Wi-Fi sensing systems are trained with fixed input size and sampling rate, which suffer from poor sampling rate generalisation. This paper proposes a novel Wi-Fi sensing approach for motion recognition applications, e.g., gesture and activity recognition, under variable traffic patterns. A sampling rate versatile neural network (SRV-NN) based on the transformer is proposed to efficiently handle variable input-sized sensing signals. A dynamic sampling rate augmentation is employed for variable sampling rates and intervals. To validate our approach, we have carried out extensive experimental evaluation, using two self-collected datasets, namely SRV activity an
    
[^372]: 语言模型中的工具调用是线性可读且可引导的

    Tool Calling is Linearly Readable and Steerable in Language Models

    [https://arxiv.org/abs/2605.07990](https://arxiv.org/abs/2605.07990)

    该论文发现语言模型的工具调用选择可以线性地从其内部隐藏状态中读取——通过平均隐藏状态得到工具向量并比较即可预测工具选择，且利用两个工具向量之差作为引导方向，无需重新训练即可将模型调用引导至指定工具，在8个4B-27B指令微调模型上成功率达56-78%。

    

    语言模型智能体可以通过调用工具来执行真实操作，因此选择错误的工具可能导致难以撤销的错误。大多数评估只能在模型生成调用之后才观察工具选择。本文则在生成之前就从模型内部读取这一选择，并对它进行引导。对于每个工具，研究者对少量示例请求下模型的隐藏状态取平均，得到一个“工具向量”。将新请求与这些工具向量进行比较，即可预测它需要哪个工具。两个工具向量之间的差异构成一个引导方向，可以在不重新训练的情况下将模型推向选定的工具。在八个参数量从4B到27B不等的指令微调模型上，引导能在56-78%的留出工具对中使模型生成的调用变为选定的目标工具（具体比例取决于模型）。研究者还在τ-bench和ToolBench的真实API上观察到了引导效果，尽管可靠性较低。在最后一层，引导可能仅通过提升……（摘要截断）

    arXiv:2605.07990v4 Announce Type: replace-cross  Abstract: Language-model agents can take real actions by calling tools, so choosing the wrong tool can cause errors that are difficult to undo. Most evaluations only observe the tool choice after the model generates a call. We read this choice from the model before generation, and we steer it. For each tool, we average the model's hidden states from a few example requests to obtain a tool vector. Comparing a new request with these tool vectors predicts which tool it needs. The difference between two tool vectors gives a steering direction that can move the model toward a chosen tool without retraining. Across eight instruction-tuned models from 4B to 27B parameters, steering changes the generated call to a chosen target tool in 56-78% of held-out tool pairs, depending on the model. We also observe steering on real APIs from $\tau$-bench and ToolBench, though less reliably. At the final layer, steering could work simply by raising the sco
    
[^373]: 漂移场策略：一种基于Wasserstein梯度流的单步生成式策略

    Drifting Field Policy: A One-Step Generative Policy via Wasserstein Gradient Flow

    [https://arxiv.org/abs/2605.07727](https://arxiv.org/abs/2605.07727)

    提出了一种基于Wasserstein梯度流的非ODE单步生成式策略DFP，将策略更新分解为动作价值上升与信任域得分匹配，在多个操作任务上达到最先进性能并超越基于ODE的策略。

    

    我们提出了漂移场策略，这是一种建立在漂移模型范式基础上的非ODE单步生成式策略。我们将策略更新构建为朝向软目标策略的反向KL Wasserstein-2梯度流，使得每次DFP更新都对应于概率空间中的一个梯度步骤。通过这种构造方式，该梯度被分解为朝向更高动作价值区域的上升部分，以及与锚定策略的得分匹配部分（后者作为信任域）。我们进一步推导出了一个简单且易于处理的更新损失代理形式，以替代原本难以直接处理的损失函数，其形式类似于在评论家网络选择的top-K动作上进行行为克隆。我们在实验中发现，这一机制因其非ODE参数化而独特地使漂移骨干网络受益。凭借单步动作生成能力，DFP在Robomimic和OGBench的多个操作任务上取得了最先进的性能，超越了基于ODE的策略。

    arXiv:2605.07727v2 Announce Type: replace-cross  Abstract: We propose Drifting Field Policy (DFP), a non-ODE one-step generative policy built on the drifting model paradigm. We frame the policy update as a reverse-KL Wasserstein-2 gradient flow toward a soft target policy, so that each DFP update corresponds to a gradient step in probability space. By construction, this gradient is decomposed into an ascent toward higher action-value regions and a score matching with the anchor policy as a trust region. We further derive a simple, tractable surrogate of the otherwise intractable update loss, akin to behavior cloning on top-K critic-selected actions. We find empirically that this mechanism uniquely benefits the drifting backbone owing to its non-ODE parameterization. With one-step action generation, DFP achieves state-of-the art performance on several manipulation tasks across Robomimic and OGBench, outperforming ODE-based policies.
    
[^374]: 超越LoRA与全量微调之争：面向大语言模型适配的梯度引导优化器路由

    Beyond LoRA vs. Full Fine-Tuning: Gradient-Guided Optimizer Routing for LLM Adaptation

    [https://arxiv.org/abs/2605.07111](https://arxiv.org/abs/2605.07111)

    针对LoRA与全量微调谁更优取决于任务和模型这一难题，本文提出MoLF统一框架，利用梯度引导的优化器路由在两种微调方式间动态选择。

    

    近期关于大语言模型微调的文献凸显了一场根本性的争论。虽然全量微调（FFT）提供了更强的表征可塑性，但低秩适配（LoRA）在将更新限制于低秩空间并可能从额外正则化中受益的同时，能够匹敌甚至超越FFT的性能。通过在多样化任务（SQL、医学问答和反事实知识）和不同语言模型（Gemma-3-1B、Qwen2.5-1.5B和Qwen2.5-3B）上的实证评估，我们同时观察到这两种趋势，并发现哪种静态架构更优取决于具体的任务和模型。谱分析与截断分析进一步表明，仅凭端点可压缩性无法解释这些任务差异，任务分数敏感性和受限的优化轨迹可能是更合理的解释。为应对这一挑战，我们提出了LoRA与全量微调的混合方法，这是一个统一框架，能够……（原文摘要至此截断）

    arXiv:2605.07111v3 Announce Type: replace-cross  Abstract: Recent literature on fine-tuning Large Language Models highlights a fundamental debate. While Full Fine-Tuning (FFT) provides greater representational plasticity, Low-Rank Adaptation (LoRA) can match or surpass FFT performance while constraining updates to a low-rank space and potentially benefiting from additional regularization. Through empirical evaluation across diverse tasks (SQL, Medical QA, and Counterfactual Knowledge) and varying language models (Gemma-3-1B, Qwen2.5-1.5B, and Qwen2.5-3B), we observe both trends and find that the better static architecture depends on the task and model. Spectral and truncation analyses further show that endpoint compressibility alone does not explain these task differences, suggesting task-score sensitivity and constrained optimization trajectories as possible explanations. To address this challenge, we propose a Mixture of LoRA and Full (MoLF) Fine-Tuning, a unified framework that enab
    
[^375]: 美国银行业AI驱动金融欺诈检测的监管治理框架：整合OCC、SR 11-7、CFPB与FinCEN合规要求的模型开发、验证与监控全生命周期方案

    A Regulatory Governance Framework for AI-Driven Financial Fraud Detection in U.S. Banking: Integrating OCC, SR 11-7, CFPB, and FinCEN Compliance Requirements for Model Development, Validation, and Monitoring Lifecycles

    [https://arxiv.org/abs/2605.04076](https://arxiv.org/abs/2605.04076)

    本文提出三层监管治理框架RGF-AFFD，首次将OCC、SR 11-7、CFPB和FinCEN四项合规要求整合为AI欺诈检测模型开发、验证与监控的全生命周期治理架构，并通过大规模交易数据上的实证基准测试验证了其有效性。

    

    美国金融机构在部署基于AI的欺诈检测时，面临着横跨四个监管框架的碎片化合规格局——OCC 2011-12号公告、SR 11-7、CFPB AI通函以及FinCEN BSA/SAR要求——目前尚无一个将这�些要求与模型开发、验证和监控实践相衔接的集成化治理生命周期。本文提出了AI驱动金融欺诈检测监管治理框架（RGF-AFFD），这是一种三层治理架构，并以多项实证研究为经验基础。利用IEEE-CIS数据集（590,540笔交易）和ULB基准数据集（284,807笔交易），我们对包括LSTM+XGBoost集成模型在内的六种架构进行基准测试，并开展了消融实验、时间漂移、SHAP可解释性以及BISG公平性分析。LSTM+XGBoost集成模型实现了0.9289的ROC-AUC（F1: 0.6360），效益成本比为6:1。XGBoost表现出最强的……（原文摘要在此处截断）

    arXiv:2605.04076v2 Announce Type: replace-cross  Abstract: U.S. financial institutions deploying AI-based fraud detection face a fragmented compliance landscape spanning four regulatory frameworks -- OCC Bulletin 2011-12, SR 11-7, the CFPB AI circular, and FinCEN BSA/SAR requirements -- with no integrated governance life cycle connecting these requirements to model development, validation, and monitoring practice. This paper presents the Regulatory Governance Framework for AI-Driven Financial Fraud Detection (RGF-AFFD), a three-tier governance architecture empirically anchored in a multi-study empirical program. Using the IEEE-CIS dataset (590,540 transactions) and ULB benchmark (284,807 transactions), we benchmark six architectures including an LSTM+XGBoost ensemble, and conduct ablation, temporal drift, SHAP interpretability, and BISG fairness analyses. The LSTM+XGBoost ensemble achieves ROC-AUC of 0.9289 (F1: 0.6360) with a benefit-cost ratio of 6:1. XGBoost demonstrates the stronge
    
[^376]: 单提示准确率遗漏了什么：语言模型的多变体可靠性审计

    What Single-Prompt Accuracy Misses: A Multi-Variant Reliability Audit of Language Models

    [https://arxiv.org/abs/2605.02038](https://arxiv.org/abs/2605.02038)

    该论文对15个开放权重语言模型在多个基准和五种提示变体下进行了系统性可靠性审计，揭示单提示准确率会掩盖由评估设计选择（如校准误差定义、提示与评估器的配对方式）所导致的重大可靠性与校准差异。

    

    单提示准确率是评估语言模型的主流基准方式，但它可能遗漏重要的可靠性失效问题。我们评估了一个包含15个模型的开放权重语料库，主要的可靠性分析聚焦于10个指令模型，在五个分类和推理基准上分别采用五种提示变体，针对每个（模型×数据集×变体）组合测量准确率、token概率校准、口头置信度校准、口头解析率以及提示扰动离散度。我们得出三个主要结论。首先，评估设计能够实质性改变结论。将期望校准误差（ECE）token从原始定义改为标签集归一化定义，会使每个单元格的校准值平均绝对变化0.149。更显著的是，在ARC-Challenge上将思维链提示与首字符评估器配对，会使所有五个主要模型的表观准确率下降72–88%；两个独立的修复程序……

    arXiv:2605.02038v2 Announce Type: replace-cross  Abstract: Single-prompt accuracy is the dominant way to benchmark language models, but it can miss reliability failures that matter. We evaluate a 15-model open-weight corpus, with the main reliability analyses focused on 10 instruct models across five classification and reasoning benchmarks under five prompt variants each, measuring accuracy, token-probability calibration, verbal-confidence calibration, verbal parse rate, and prompt-perturbation spread for every (model x dataset x variant) cell. We find three broad results. First, evaluation design can materially change the conclusion. Switching Expected Calibration Error (ECE) token from a raw to a label-set-normalised definition changes per-cell calibration by a mean absolute 0.149. More strikingly, pairing a chain-of-thought prompt with a first-character evaluator on ARC-Challenge reduces apparent accuracy by 72-88% across all five primary models; two independent repair procedures re
    
[^377]: 它看起来不那么像AI生成的吗？使用流匹配在重写强度的连续区间上测试检测器

    Does It Appear Less AI-Generated? Using Flow Matching to Test Detectors Across a Continuum of Rewrite Strengths

    [https://arxiv.org/abs/2605.00924](https://arxiv.org/abs/2605.00924)

    本文提出基于流匹配的重写模型DIAL，通过单一参数γ连续调节重写强度，实验显示强重写可使AI检测器规避率达94.6%，对未见过的检测器规避率超过99%，揭示了AI文本检测器在重写攻击下的脆弱性。

    

    当商业AI检测器将一篇论文标注为“30%由AI生成”时，这个数字能告诉我们关于作品质量或写作用心程度的什么信息？随着语言模型学会再现人类散文，风格可能不再是判断作者身份的可靠依据，然而检测器分数在学术诚信审查中仍可能具有重要分量。我们提出了DIAL，一个用于测试检测器判断如何随重写强度变化的流匹配模型。DIAL以冻结的Qwen2.5-7B表示为条件，在词元嵌入空间中对文本段落进行重写。单一参数γ设定初始噪声水平，从而实现对重写强度的连续控制。在一个多领域中文基准上，对训练检测器的规避率从γ=6.0时的52.6%上升至γ=6.5时的79.7%，再到γ=7.0时的94.6%。在后一设置下，对三个未见过的检测器的规避率均达到至少99%，且Qwen嵌入相似度……（摘要原文在此处截断）

    arXiv:2605.00924v3 Announce Type: replace-cross  Abstract: When a commercial AI detector labels a paper "30% AI-generated," what does that number tell us about the quality of the work or the care that went into writing it? As language models learn to reproduce human prose, style may become a less reliable guide to authorship, yet detector scores can carry weight in academic integrity reviews. We introduce DIAL, a flow-matching model for testing how detector judgments change with rewriting strength. Conditioned on frozen Qwen2.5-7B representations, DIAL rewrites a passage in token embedding space. A single parameter $\gamma$ sets the initial noise level, giving continuous control over rewriting strength. On a multi-domain Chinese benchmark, evasion against the training detector rose from 52.6% at $\gamma=6.0$ through 79.7% at $\gamma=6.5$ to 94.6% at $\gamma=7.0$. At the latter setting, evasion reached at least 99% against each of three unseen detectors, with a Qwen embedding similarity
    
[^378]: 基于等变密度矩阵学习与解析精炼的加速SCF工作流研究

    Towards Accelerated SCF Workflows with Equivariant Density-Matrix Learning and Analytic Refinement

    [https://arxiv.org/abs/2604.27256](https://arxiv.org/abs/2604.27256)

    dm-PhiSNet是一个物理约束的等变神经网络模型，可直接从分子几何结构预测单电子约化密度矩阵并结合轻量级解析精炼模块（保证电子数守恒、广义幂等性和占据谱正则化）生成高质量SCF初始猜测，将自洽场迭代步数减少49-81%。

    

    我们提出了dm-PhiSNet，这是一个基于PhiSNet的物理约束等变模型，可直接从分子几何结构预测原子轨道（AO）基下的单电子约化密度矩阵（1-RDM），用于加速自洽场（SCF）工作流。训练采用两阶段计划，逐步引入物理驱动的目标函数，所得预测再通过一个轻量级解析模块进行精炼。该模块强制执行电子数守恒，推动1-RDM在AO度量下趋向广义幂等性，并对Löwdin正交化密度的占据谱进行正则化。在六个闭壳层体系——H2O、CH4、NH3、HF、乙醇和NO3^-——上，精炼后的1-RDM作为SCF初始猜测，相比标准初始化可大幅减少49-81%的迭代步数。除加速SCF外，学习到的1-RDM还能给出准确的……

    arXiv:2604.27256v2 Announce Type: replace-cross  Abstract: We present \textsc{dm-PhiSNet}, a physically constrained \textsc{PhiSNet}-based equivariant model that predicts one-electron reduced density matrices (1-RDMs) directly from molecular geometries in an atomic-orbital (AO) basis for accelerated self-consistent field (SCF) workflows. Training follows a two-stage schedule with progressively introduced physically motivated objectives, and the resulting predictions are refined by a lightweight analytic block. This block enforces electron-number conservation, drives the 1-RDM toward generalized idempotency in the AO metric, and regularizes the occupation spectrum of the L\"owdin-orthogonalized density. Across six closed-shell systems -- H$_2$O, CH$_4$, NH$_3$, HF, ethanol, and NO$_3^-$ -- the refined 1-RDMs provide SCF initial guesses that substantially reduce iteration steps by 49--81\% relative to standard initializations. Beyond SCF acceleration, the learned 1-RDMs yield accurate on
    
[^379]: spectroxide：用于计算宇宙微波背景光谱畸变的代码包

    spectroxide: A code package for computing cosmic microwave background spectral distortions

    [https://arxiv.org/abs/2604.24838](https://arxiv.org/abs/2604.24838)

    本文开发了首个完全开源的宇宙微波背景光谱畸变计算代码包spectroxide，其全部约12,000行代码由AI在物理学家监督下编写，展示了AI辅助科学计算的潜力与领域专家监督的必要性。

    

    我们提出了spectroxide，一个用于计算宇宙微波背景光谱畸变的代码包，其中全部约12,000行Rust代码、Python接口以及超过950个自动化测试均由AI助手（Claude Code）在人类物理学家的监督下编写。该求解器在康普顿散射、双康普顿发射和轫致辐射的作用下，将光子玻尔兹曼方程从红移z ~ 5 × 10⁶演化至当今，计算该红移范围内任意热量和光子注入所产生的光谱畸变。目前尚无此类完全开源的代码公开可用；我们通过解析极限、已发表的光谱以及公开的预计算格林函数表对代码进行了验证。我们将该开发过程记录为AI辅助科学计算的案例研究，重点展示了领域专业知识如何捕获了逃过完整自动化测试的物理漏洞（错误的量纲前置因子、近抵消误差）。

    arXiv:2604.24838v2 Announce Type: replace-cross  Abstract: We present spectroxide, a code package for computing cosmic microwave background spectral distortions in which all ${\sim}12{,}000$ lines of Rust code, Python interface, and over 950 automated tests were written by an AI assistant (Claude Code) under human physicist supervision. The solver evolves the photon Boltzmann equation under Compton scattering, double Compton emission, and Bremsstrahlung from $z \sim 5 \times 10^6$ to the present, computing spectral distortions from arbitrary heat and photon injection within this redshift range. No fully open-source code of this kind is publicly available; we validate against analytic limits, published spectra, and publicly available precomputed Green's function tables. We document the development as a case study in AI-assisted scientific computing, highlighting how domain expertise caught physics bugs (incorrect dimensional prefactors, near-cancellation errors) that evaded the full aut
    
[^380]: 当提示词压倒视觉：大型视觉语言模型中的提示诱导幻觉

    When Prompts Override Vision: Prompt-Induced Hallucinations in LVLMs

    [https://arxiv.org/abs/2604.21911](https://arxiv.org/abs/2604.21911)

    该研究提出HalluScope基准，揭示LVLMs的幻觉主要源于对文本指令先验的过度依赖而非视觉能力不足，并据此提出HalluVL-DPO微调框架，使模型生成更贴合视觉输入的回答。

    

    尽管大型视觉语言模型（LVLMs）的能力取得了令人瞩目的进展，但这些系统仍然容易受到幻觉的影响，即输出内容未能锚定于视觉输入。先前的研究将LVLMs的幻觉归因于视觉骨干网络的局限性或语言组件的主导地位等因素，然而这些因素的相对重要性仍不明确。为解决这一模糊性，我们提出了HalluScope基准，以更好地理解不同因素在多大程度上诱导幻觉。我们的分析表明，幻觉主要源于对文本先验和背景知识的过度依赖，尤其是通过文本指令引入的信息。为缓解由文本指令先验引起的幻觉，我们提出了HalluVL-DPO，一个将现成LVLMs微调为生成更具视觉锚定性响应的框架。HalluVL-DPO利用偏好……

    arXiv:2604.21911v2 Announce Type: replace-cross  Abstract: Despite impressive progress in capabilities of large vision-language models (LVLMs), these systems remain vulnerable to hallucinations, i.e., outputs that are not grounded in the visual input. Prior work has attributed hallucinations in LVLMs to factors such as limitations of the vision backbone or the dominance of the language component, yet the relative importance of these factors remains unclear. To resolve this ambiguity, We propose HalluScope, a benchmark to better understand the extent to which different factors induce hallucinations. Our analysis indicates that hallucinations largely stem from excessive reliance on textual priors and background knowledge, especially information introduced through textual instructions. To mitigate hallucinations induced by textual instruction priors, we propose HalluVL-DPO, a framework for fine-tuning off-the-shelf LVLMs towards more visually grounded responses. HalluVL-DPO leverages pref
    
[^381]: 大语言模型用于发表后同行评审：来自专家推荐与引用指标的证�据

    Large language models for post-publication peer review: Evidence from expert recommendations and citation indicators

    [https://arxiv.org/abs/2604.16387](https://arxiv.org/abs/2604.16387)

    本研究以H1 Connect平台的专家推荐和引用指标为基准，构建粗粒度文章推荐与细粒度评分、分类及专家风格评论两类任务，系统评测了多种BERT变体、通用及推理型大语言模型在发表后同行评审中的表现，证明大语言模型有望支持发表后同行评审。

    

    摘要：评估科学研究质量对学术交流至关重要，然而传统方法在可扩展性、主观性和时效性方面存在局限。本研究通过将大语言模型（LLMs）与专家判断及基于引用的指标进行基准对比，考察其能否支持发表后同行评审任务。利用H1 Connect这一发表后同行评审平台，我们构建了两项任务：文章推荐（任务1，粗粒度）以及推荐文章的评分、分类和专家风格评论（任务2，细粒度）。评估的模型包括BERT变体（BERT、SciBERT、BioBERT、PubMedBERT、SentenceBERT和RoBERTa）、通用大语言模型（GPT-4o-mini、Llama 3.3-70B、Qwen3-235B、Gemini 2.5 Flash-Lite和DeepSeek V3.1）以及面向推理的大语言模型（GPT-o3-mini、GPT-5和DeepSeek R1），并在零样本、少样本和有监督微调策略下进行评估。（注：原摘要在此处被截断）

    arXiv:2604.16387v2 Announce Type: replace-cross  Abstract: Assessing scientific research quality is essential to scholarly communication, yet conventional approaches face limitations in scalability, subjectivity, and timeliness. This study examines whether large language models (LLMs) can support post-publication peer-review tasks by benchmarking against expert judgments and citation-based indicators. Using H1 Connect, a post-publication peer-review platform, we construct two tasks: article recommendation (Task 1, coarse-grained) and recommended article rating, classifications, and expert-style commenting (Task 2, fine-grained). Models include BERT variants (BERT, SciBERT, BioBERT, PubMedBERT, SentenceBERT, and RoBERTa), general-purpose LLMs (GPT-4o-mini, Llama 3.3-70B, Qwen3-235B, Gemini 2.5 Flash-Lite, and DeepSeek V3.1), and reasoning-oriented LLMs (GPT-o3-mini, GPT-5, and DeepSeek R1), are evaluated under zero-shot, few-shot, and supervised fine-tuning strategies. Accuracy-wise, th
    
[^382]: 面向银行间传染监控的可解释图神经网络：一个与美国银行业监管对齐的框架

    Explainable Graph Neural Networks for Interbank Contagion Surveillance: A Regulatory-Aligned Framework for the U.S. Banking Sector

    [https://arxiv.org/abs/2604.14232](https://arxiv.org/abs/2604.14232)

    该论文提出了一个与美国监管框架对齐的可解释时空图注意力网络（ST-GAT），通过从公开FDIC数据中重建银行间双边风险敞口的动态网络，实现了对美国8,103家投保机构银行困境的早期预警与宏观审慎传染监控，并在所有GNN架构中取得最高的AUPRC（0.939）。

    

    时空图注意力网络（ST-GAT）框架被构建为一种基于可解释图神经网络的解决方案，用于检测银行困境的早期预警信号，并对美国银行间系统进行宏观审慎监测。该框架对8,103家FDIC投保机构在58个季度快照（2010年第一季度至2024年第二季度）中进行建模。利用最大熵估计方法，从公开可得的FDIC Call Reports中重建双边风险敞口，生成动态有向加权图。该框架在所有图神经网络架构中取得了最高的AUPRC（0.939 ± 0.010），仅略低于XGBoost（0.944）。消融分析证实BiLSTM时间组件贡献了+0.020的AUPRC；时间注意力权重呈现出单调递减的模式，与长期结构性脆弱性加权相一致。置换重要性分析识别出资产收益率ROA（0.309）和不良贷款率（0.252）为主导预测因素。

    arXiv:2604.14232v2 Announce Type: replace-cross  Abstract: The Spatial-Temporal Graph Attention Network (ST-GAT) framework was created to serve as an explainable GNN-based solution for detecting bank distress early warning signs and for conducting macro-prudential surveillance of the interbank system in the United States. The ST-GAT framework models 8,103 FDIC insured institutions across 58 quarterly snapshots (2010Q1-2024Q2). Bilateral exposures were reconstructed from publicly available FDIC Call Reports using maximum entropy estimation to produce a dynamic directed weighted graph. The framework achieves the highest AUPRC among all GNN architectures (0.939 +/- 0.010), trailing only XGBoost (0.944). Ablation analysis confirms the BiLSTM temporal component contributes +0.020 AUPRC; temporal attention weights exhibit a monotonically decreasing pattern consistent with long-run structural vulnerability weighting. Permutation importance identifies ROA (0.309) and NPL Ratio (0.252) as domin
    
[^383]: Context Kubernetes：面向智能体AI系统的企业知识声明式编排

    Context Kubernetes: Declarative Orchestration of Enterprise Knowledge for Agentic AI Systems

    [https://arxiv.org/abs/2604.11623](https://arxiv.org/abs/2604.11623)

    该论文提出 Context Kubernetes 架构，将容器编排的声明式清单与调谐循环思想引入企业知识治理，确保 AI 智能体的知识访问权限严格受限于其用户权限并通过不可读写信道审批高风险操作，同时实验揭示了连接器角色标签错误可能导致权限检查全部通过却泄露越权内容的问题。

    

    Context Kubernetes 是一种用于治理组织知识如何送达 AI 智能体的架构。它借鉴了容器编排中的声明式清单与调谐循环机制，并引入了一种权限模型：智能体的权限是其用户权限的严格子集，且高风险操作必须通过一个智能体既无法读取也无法写入的信道进行审批。作者将其实现为一个 3,711 行的 Python 原型，并在包含八份文档的合成语料库上进行评估。在作者自己的首次评估中，连接器将每个文件都标注上了自身所属的角色标签，导致受治理的流水线在大多数查询中把人力资源和财务内容发送给了销售智能体，而所有权限检查却都显示通过。在标签正确的情况下，受治理的流水线与一个简单的访问控制过滤器在构造上均不会输出超出角色范围的内容。在相同输出规模下，过滤器能够覆盖更多智能体可回答的查询（134 个中的 116 个，而受治理流水线为 105 个），且合并精确率相同……

    arXiv:2604.11623v4 Announce Type: replace  Abstract: Context Kubernetes is an architecture for governing how organizational knowledge reaches AI agents. It adapts the declarative manifest and reconciliation loop of container orchestration and adds a permission model in which an agent's authority is a strict subset of its user's and high-risk actions need approval over a channel the agent cannot read or write. We implement it as a 3,711-line Python prototype and evaluate it on a synthetic corpus of eight documents. In our own first evaluation, the connectors stamped every file with their own role labels, so the governed pipeline sent HR and finance content to a sales agent in most queries while every permission check passed. With correct labels, the governed pipeline and a plain access-control filter both deliver no out-of-role content, by construction. At equal output size, the filter reaches more of the queries the agent may answer (116 of 134, against 105) at the same pooled precisio
    
[^384]: 战略性算法单一化：来自协调博弈的实验证据

    Strategic Algorithmic Monoculture: Experimental Evidence from Coordination Games

    [https://arxiv.org/abs/2604.09502](https://arxiv.org/abs/2604.09502)

    该论文首次区分了初级算法单一化与战略性算法单一化，并通过协调博弈实验发现LLM与人类一样会根据激励调节行为相似性，但LLM在需要维持差异性的情形下表现不如人类。

    

    AI智能体越来越多地在多智能体环境中做出高风险决策，而这些环境中的结果取决于协调（例如招聘、定价和交易）。我们区分了初级算法单一化（即基线行为相似性）与战略性算法单一化（即智能体根据激励调整相似性）。我们设计了一个简单的实验来清晰地区分这两种力量，并将其应用于人类和大型语言模型（LLM）被试。研究发现，LLM表现出较高水平的基线相似性（初级单一化），并且与人类一样，它们会根据协调激励来调节这种相似性（战略性单一化）。虽然LLM在采取相同行为时协调能力极强，但在分歧行为受到奖励时，它们在维持异质性方面落后于人类。

    arXiv:2604.09502v3 Announce Type: replace  Abstract: AI agents increasingly make high-stakes decisions in multi-agent environments where outcomes depend on coordination (e.g., hiring, pricing, and trading). We distinguish primary algorithmic monoculture---baseline action similarity---from strategic algorithmic monoculture, whereby agents adjust similarity in response to incentives. We design a simple experiment that cleanly separates these forces and deploy it on human and large-language-model (LLM) subjects. LLMs exhibit high levels of baseline similarity (primary monoculture) and, like humans, they regulate it in response to coordination incentives (strategic monoculture). While LLMs coordinate extremely well on the same action, they lag behind humans in sustaining heterogeneity when divergence is rewarded.
    
[^385]: 拥塞还是温度？将专家路由视为平均场博弈并在混合专家训练全程进行检验

    Congestion or Temperature? Expert Routing as a Mean-Field Game, Tested Across Mixture-of-Experts Training

    [https://arxiv.org/abs/2604.04230](https://arxiv.org/abs/2604.04230)

    该论文通过对 OLMoE 训练检查点拟合平均场拥塞博弈，证明混合专家路由中的拥塞与温度不可区分——一旦拟合温度，拥塞系数几乎处处为零，训练实际改变的只是有效温度，因此专家路由可完全由带温度的 softmax 来刻画。

    

    拥塞博弈是教科书式的经典模型，用于刻画混合专家路由器如何在专家质量与负载之间进行权衡。我们将该博弈的平均场版本（其唯一参数为拥塞系数 gamma）拟合到 OLMoE-1B-7B 的 14 个公开训练检查点上。在负载接近均衡时，其均衡解在一阶近似下与温度为 lambda + gamma/M 的 softmax 路由一致（其中 lambda 为熵权重），因此拥塞与温度是相互混淆、难以区分的。一旦将温度与 gamma 一同拟合，任何正的拥塞系数对 L1 拟合的改进都不超过 0.002，且约束拟合在除一个检查点外的所有检查点的每一层均返回 gamma = 0。训练真正改变的是将平均门控 logits 映射为负载的有效温度：该温度在 25K 步时从 0.95 降至 0.90，随后在最终发布模型中回升至 1.08。本文的早期版本曾报告 gamma 从 14 升至 36–39、再从 27 松弛至 9；该轨迹实为一种人为伪影（摘要在此处截断，后文不完整）。

    arXiv:2604.04230v2 Announce Type: replace-cross  Abstract: A congestion game is the textbook model of how Mixture-of-Experts routers trade expert quality against load. We fit its mean-field version, whose single parameter is a congestion coefficient gamma, to 14 public training checkpoints of OLMoE-1B-7B. Near balanced load, the equilibrium agrees to first order with softmax routing at temperature lambda + gamma/M, where lambda is the entropy weight, so congestion and temperature are confounded. Once a temperature is fitted alongside gamma, no positive congestion improves the L1 fit by more than 0.002, and the constrained fit returns gamma = 0 in every layer at every checkpoint but one. What training changes is the effective temperature that maps mean gate logits to loads: it falls from 0.95 to 0.90 by step 25K, then rises to 1.08 at the released model. An earlier version of this paper reported that gamma rises from 14 to 36-39 and then relaxes from 27 to 9; that trajectory is an artef
    
[^386]: SleepVLM：一种基于规则、可审计的睡眠分期视觉-语言模型

    SleepVLM: A Rule-Grounded Vision-Language Model for Auditable Sleep Staging

    [https://arxiv.org/abs/2603.26738](https://arxiv.org/abs/2603.26738)

    该论文提出SleepVLM，将睡眠分期建模为对多导睡眠图波形图像的视觉推理任务，通过“波形感知预训练+基于AASM规则的监督微调”两阶段框架，使模型在给出分期结果的同时输出可审计的规则依据，解决了自动睡眠分期系统黑箱预测难以获得临床信任的问题。

    

    睡眠分期对于睡眠评估和睡眠障碍诊断至关重要。近年来，自动睡眠分期系统的准确率已接近人类专家水平，但其预测的黑箱特性阻碍了临床信任与应用推广。现有的可解释性方法只能部分揭示模型行为，其输出仍需专家再次解读，且无法为审计单个预测提供直接依据。我们提出SleepVLM，一种将睡眠分期转化为对渲染后的多导睡眠图（PSG）波形图像进行视觉推理的视觉-语言模型。对于每个睡眠时段（epoch），SleepVLM在输出分期结果的同时，还会给出适用的美国睡眠医学学会（AASM）规则及可审计的推理依据。该模型采用两阶段训练框架：先进行波形感知预训练，随后在细粒度与粗粒度标注的混合数据上进行基于规则的监督微调。实验（原文摘要在此处截断）

    arXiv:2603.26738v5 Announce Type: replace-cross  Abstract: Sleep staging is essential for sleep assessment and disorder diagnosis. In recent years, automatic sleep staging systems have achieved accuracy approaching that of human experts, but the black-box nature of their predictions hinders clinical trust and adoption. Existing interpretability methods offer partial insight into model behavior, but their outputs still require expert reinterpretation and do not provide a direct basis for auditing individual predictions. We present SleepVLM, a vision-language model that casts sleep staging as visual reasoning over rendered polysomnography waveform images. For each epoch, SleepVLM outputs a stage together with the applicable American Academy of Sleep Medicine rules and an auditable rationale. The model is trained using a two-stage framework: waveform-perceptual pre-training followed by rule-grounded supervised fine-tuning over a mixture of fine-grained and coarse annotations. Experiments 
    
[^387]: 面向政治传记提取的智能体框架

    Agentic Framework for Political Biography Extraction

    [https://arxiv.org/abs/2603.18010](https://arxiv.org/abs/2603.18010)

    该论文提出两阶段“综合-编码”智能体框架，利用递归智能体大语言模型自动从异构网络资源中搜索整理精英传记并编码为结构化数据，使LLM编码器在政治传记提取任务上达到甚至超越人类专家水平，突破了政治学大规模数据构建的瓶颈。

    

    arXiv:2603.18010v2 公告类型：replace-cross。大规模政治数据集的生产通常需要从海量的非结构化文档或网络资源中提取结构化事实，这项任务传统上依赖昂贵的人类专家，且在大规模自动化方面一直极其困难。本文利用大语言模型（LLM）自动化提取多维度的精英传记，解决了政治科学研究中长期存在的瓶颈问题。我们提出了一个面向复杂提取任务的两阶段“综合-编码”（Synthesis-Coding）框架：上游的综合阶段使用递归智能体大语言模型从异构的网络资源中搜索、筛选并整理传记信息，随后下游的编码阶段将整理好的传记内容映射为结构化数据框。我们通过三项主要结果验证了该框架。首先，我们证明，在给定经过整理的上下文的情况下，大语言模型编码器在提取任务中能够达到甚至超越人类专家的水平（摘要原文在此处截断）。

    arXiv:2603.18010v2 Announce Type: replace-cross  Abstract: The production of large-scale political datasets typically demands extracting structured facts from vast piles of unstructured documents or web sources, a task that traditionally relies on expensive human experts and remains prohibitively difficult to automate at scale. In this paper, we leverage Large Language Models (LLMs) to automate the extraction of multi-dimensional elite biographies, addressing a long-standing bottleneck in political science research. We propose a two-stage ``Synthesis-Coding'' framework for complex extraction task: an upstream synthesis stage that uses recursive agentic LLMs to search, filter, and curate biography from heterogeneous web sources, followed by a downstream coding stage that maps curated biography into structured dataframes. We validate this framework through three primary results. First, we demonstrate that, when given curated contexts, LLM coders match or outperform human experts in extra
    
[^388]: 基于多模态结构化推理运行时控制改进多指令图像编辑（MSRAMIE：用于多指令图像编辑的多模态结构化推理智能体）

    Improve Multi-Instruction Image Editing with Multimodal Structured Reasoning Runtime Control (MSRAMIE: Multimodal Structured Reasoning Agent for Multi-instruction Image Editing)

    [https://arxiv.org/abs/2603.16967](https://arxiv.org/abs/2603.16967)

    该论文提出MSRAMIE智能体框架，通过基于MLLM的结构化推理、中间评估、历史检索和状态管理等运行时控制手段，在不重新训练冻结的现有图像编辑器的前提下提升其多指令编辑性能并增强可解释性。

    

    现有的基于指令的图像编辑器在单指令编辑方面表现良好，但在涉及多指令的场景中往往性能下降。多指令图像编辑数据集的缺乏是其主要原因之一，这限制了模型在单指令之外的泛化能力。由于收集多指令编辑数据并重新训练这些编辑器的成本高昂，潜在的免训练方法仍然探索不足。受多模态大语言模型（MLLM）在结构化推理与框架工程方面进展的启发，我们试图通过框架运行时控制来提升现有编辑器的多指令性能。我们提出了一种智能体框架，它通过基于MLLM的结构化推理、中间评估、历史检索和状态管理来支持一个冻结的现有图像编辑器，并通过将编辑过程形式化为明确的混合树状与……的推理拓扑来实现可解释性。

    arXiv:2603.16967v2 Announce Type: replace-cross  Abstract: Existing instruction-based image editors perform well with single instruction edits but tend to degrade in scenarios involving multiple instructions. The lack of multi-instruction image editing datasets, a major reason, limits their generalization beyond single-instruction. While it is costly to collect multi-instruction editing data and retrain these editors, potential training-free approaches remain underexplored. Inspired by the advances in structured reasoning and harness engineering of Multimodal Large Language Models (MLLMs), we seek to improve the multi-instruction performance of existing editors through harness runtime control. We propose an agent harness which supports a frozen existing image editor with MLLM-based structured reasoning, intermediate evaluation, historical retrieval, and state management. It enables interpretability by formulating the editing process into explicit inference topology with mixed tree- and
    
[^389]: 智能体AI中的语义不变性

    Semantic Invariance in Agentic AI

    [https://arxiv.org/abs/2603.13173](https://arxiv.org/abs/2603.13173)

    本文提出一种基于八种语义保持变换的蜕变测试框架，用于系统评估LLM推理智能体在语义等价输入变化下的推理稳定性，即语义不变性。

    

    大型语言模型（LLM）日益成为决策支持、科学问题求解和多智能体协调系统中的自主推理智能体。然而，将LLM智能体部署到具有重大影响的应用中，需要保证其推理在语义等价的输入变化下保持稳定，我们将这一特性称为语义不变性。标准基准评估（即评估固定、规范问题表述上的准确性）无法捕捉这一关键的可靠性维度。为解决这一不足，本文提出了一个蜕变测试框架，用于系统评估LLM推理智能体的鲁棒性。该框架对跨越四个不同架构系列的七个基础模型应用八种语义保持变换（恒等、改写、事实重排、扩展、压缩、学术语境、商业语境和对比表述），其中包括Hermes（70B、405……）

    arXiv:2603.13173v3 Announce Type: replace  Abstract: Large Language Models (LLMs) increasingly serve as autonomous reasoning agents in decision support, scientific problem-solving, and multi-agent coordination systems. However, deploying LLM agents in consequential applications requires assurance that their reasoning remains stable under semantically equivalent input variations, a property we term semantic invariance. Standard benchmark evaluations, which assess accuracy on fixed, canonical problem formulations, fail to capture this critical reliability dimension. To address this shortcoming, in this paper we present a metamorphic testing framework for systematically assessing the robustness of LLM reasoning agents, applying eight semantic-preserving transformations (identity, paraphrase, fact reordering, expansion, contraction, academic context, business context, and contrastive formulation) across seven foundation models spanning four distinct architectural families: Hermes (70B, 405
    
[^390]: 可解释创新引擎：基于“方法即节点”与可验证写回的双树智能体RAG

    Explainable Innovation Engine: Dual-Tree Agent-RAG with Methods-as-Nodes and Verifiable Write-Back

    [https://arxiv.org/abs/2603.09192](https://arxiv.org/abs/2603.09192)

    该论文提出可解释创新引擎，将RAG的知识单元升级为“方法即节点”，通过方法溯源树与层次聚类抽象树的双树结构、策略智能体显式选择综合算子生成新方法节点，并由验证-评分层实现可审计的候选剪枝与可验证写回，从而支持可追溯、持续增长的知识创新生成。

    

    检索增强生成（RAG）改善了事实依据的准确性，但大多数系统依赖扁平化的文本块检索，对多步骤综合生成的控制能力有限。我们提出一种可解释创新引擎，将知识单元从文本块升级为“方法即节点”。该引擎维护一棵加权方法溯源树以实现可追溯的推导过程，并维护一棵层次聚类抽象树以支持高效的自顶向下导航。在推理阶段，策略智能体选择显式的综合算子（如归纳、演绎、类比），组合生成新的方法节点，并记录可审计的轨迹。随后，验证-评分层对低质量候选进行剪枝，并将通过验证的节点写回，以支持知识的持续增长。在六个领域和多个骨干模型上的专家评估表明，该方法相对朴素基线取得了一致的提升，在以推导为主的应用场景中改进最为显著，消融实验也证实了各组件的互补性。

    arXiv:2603.09192v2 Announce Type: replace  Abstract: Retrieval-augmented generation (RAG) improves factual grounding, yet most systems rely on flat chunk retrieval and provide limited control over multi-step synthesis. We propose an Explainable Innovation Engine that upgrades the knowledge unit from text chunks to methods-as-nodes. The engine maintains a weighted method provenance tree for traceable derivations and a hierarchical clustering abstraction tree for efficient top-down navigation. At inference time, a strategy agent selects explicit synthesis operators (e.g., induction, deduction, analogy), composes new method nodes, and records an auditable trajectory. A verifier-scorer layer then prunes low-quality candidates and writes validated nodes back to support continual growth. Expert evaluation across six domains and multiple backbones shows consistent gains over a vanilla baseline, with the largest improvements on derivation-heavy settings, and ablations confirm the complementary
    
[^391]: 当AI失败时，什么有效？基于数据驱动的真实世界AI风险缓解策略分类体系

    When AI Fails, What Works? A Data-Driven Taxonomy of Real-World AI Risk Mitigation Strategies

    [https://arxiv.org/abs/2603.04259](https://arxiv.org/abs/2603.04259)

    该论文基于9,705篇媒体报道的AI事件文章，通过数据驱动方法构建了一个将AI失败动态与可操作干预措施相联系的实证分类体系，并新增四个缓解类别扩展了MIT的AI风险缓解分类框架。

    

    大语言模型（LLMs）日益嵌入高风险的工作流程中，其失败会从孤立的模型错误演变为系统性崩溃，可能导致法律风险、声誉损害和重大财务损失。基于这种从以模型为中心的风险向端到端系统脆弱性转变的趋势，我们分析了真实世界的AI事件报告和缓解行动，构建了一个基于实证的分类体系，将失败动态与可操作的干预措施联系起来。我们使用包含9,705篇媒体报道的AI事件文章的统一语料库，通过结构化提示从6,893篇文本中提取明确的缓解行动，然后系统地对响应进行分类，以扩展MIT的AI风险缓解分类体系。我们的分类体系引入了四个新的缓解类别，包括：1）纠正与限制性行动，2）法律/监管与执法行动，3）金融、经济与市场控制，以及4）规避类措施。

    arXiv:2603.04259v2 Announce Type: replace-cross  Abstract: Large language models (LLMs) are increasingly embedded in high-stakes workflows, where failures propagate beyond isolated model errors into systemic breakdowns that can lead to legal exposure, reputational damage, and material financial losses. Building on this shift from model-centric risks to end-to-end system vulnerabilities, we analyze real-world AI incident reporting and mitigation actions to derive an empirically grounded taxonomy that links failure dynamics to actionable interventions. Using a unified corpus of 9,705 media-reported AI incident articles, we extract explicit mitigation actions from 6,893 texts via structured prompting and then systematically classify responses to extend MIT's AI Risk Mitigation Taxonomy. Our taxonomy introduces four new mitigation categories, including 1) Corrective and Restrictive Actions, 2) Legal/Regulatory and Enforcement Actions, 3) Financial, Economic, and Market Controls, and 4) Avo
    
[^392]: 面向长度高效的思维链推理的逐步惩罚方法

    Stepwise Penalization for Length-Efficient Chain-of-Thought Reasoning

    [https://arxiv.org/abs/2603.00296](https://arxiv.org/abs/2603.00296)

    提出SWAP方法，通过估计每个推理步骤对得出正确答案的内在贡献，在强化学习中实现步骤级别的自适应长度惩罚，从而生成更精简、成本更低的思维链推理。

    

    大型推理模型随着测试时计算量的增加而性能提升，但常常出现“过度思考”现象，产生不必要的冗长思维链，在不提高准确性的情况下增加了成本。先前的强化学习方法通常依赖单一的结果奖励结合轨迹级别的长度惩罚，无法区分推理步骤中哪些是必要的、哪些是冗余的，因此只能进行粗略的压缩。尽管近期的一些工作引入了步骤级信号，如离线剪枝、监督数据构建或基于验证器的中间奖励，但推理长度很少在强化学习过程中被作为显式的步骤级优化目标。我们提出了逐步自适应惩罚方法，这是一个细粒度的框架，能够根据各步骤的内在贡献将长度压缩分配到各个步骤。我们通过模型朝着正确答案的在策略对数概率提升来估计步骤重要性，然后将冗余长度作为……

    arXiv:2603.00296v2 Announce Type: replace-cross  Abstract: Large reasoning models improve with more test-time computation, but often overthink, producing unnecessarily long chains-of-thought that raise cost without improving accuracy. Prior reinforcement learning approaches typically rely on a single outcome reward with trajectory-level length penalties, which cannot distinguish essential from redundant reasoning steps and therefore yield blunt compression. Although recent work incorporates step-level signals, such as offline pruning, supervised data construction, or verifier-based intermediate rewards, reasoning length is rarely treated as an explicit step-level optimization objective during RL. We propose Step-wise Adaptive Penalization (SWAP), a fine-grained framework that allocates length reduction across steps based on intrinsic contribution. We estimate step importance from the model's on-policy log-probability improvement toward the correct answer, then treat excess length as a 
    
[^393]: 价值纠缠：（某些）大型语言模型中不同类型“善”之间的混淆

    Value Entanglement: Conflation Between Different Kinds of Good In (Some) Large Language Models

    [https://arxiv.org/abs/2602.19101](https://arxiv.org/abs/2602.19101)

    该研究通过探测模型行为和内部激活，发现某些大型语言模型存在“价值纠缠”现象——道德价值会过度影响其语法判断和经济估值（如描述道德恶行的合语法句子被判为不合语法），而定向消融道德属性向量可以缓解这一问题。

    

    大型语言模型（LLM）的价值对齐要求我们实证地测量这些模型实际习得的价值表征。人类价值表征的一个特点是我们能够区分不同类型的价值。本研究考察了大型语言模型是否同样能够区分三种不同类型的“善”：道德的、语法的和经济的。通过探测模型行为和残差流激活，我们发现了普遍存在的“价值纠缠”现象：即这些不同的价值表征之间发生了混淆。具体而言，相对于人类基准，模型的语法价值和经济价值评估都过度受到道德价值的影响。这种混淆导致模型在句子描述道德上的恶行时，将语法正确的句子判定为不合语法；或者在物品被用于伤害情境中时，判定该物品价值更低。对道德属性向量进行定向消融（directional ablation）后，模型的判断变得更加忠实……

    arXiv:2602.19101v3 Announce Type: replace-cross  Abstract: Value alignment of Large Language Models (LLMs) requires us to empirically measure these models' actual, acquired representation of value. Among the characteristics of value representation in humans is that we distinguish among value of different kinds. Here we investigated whether LLMs likewise distinguish three different kinds of good: moral, grammatical, and economic. By probing model behavior and residual stream activations, we identified pervasive cases of value entanglement: a conflation between these distinct representations of value. Specifically, both grammatical and economic valuation was found to be overly influenced by moral value, relative to human ground truth. This confusion led models to report that well formed sentences were not grammatical if they described moral wrongs, or objects to be worth less if they were used in the context of a harm. Directional ablation of the moral attribute vector led to more faithf
    
[^394]: Life-Bench：超越概念识别的多模态个性化基准测试与知识图谱框架

    Life-Bench: A Benchmark and Knowledge Graph Framework for Multimodal Personalization Beyond Concept Recognition

    [https://arxiv.org/abs/2602.19001](https://arxiv.org/abs/2602.19001)

    本文提出了Life-Bench——一个包含11,800多个问答对、按概念识别、事件理解和聚合推理三个层次组织的合成多模态个性化基准测试，并配套提出个人知识图谱框架LifeGraph，通过结构化检索与按需访问源视觉证据，在事件理解和聚合推理任务上表现出显著优势。

    

    随着大语言模型日益成为个人助手的核心驱动力，用户期望它们能够对多模态生活履历进行推理——从识别人物到理解事件再到聚合规律，然而现有基准测试主要针对概念级识别。我们推出了Life-Bench，这是一个完全合成、经人工验证的多模态基准测试，包含超过11,800个问答对，涵盖10个任务，并按所需证据范围分为三个层次：概念识别、事件理解和聚合推理。该基准中以照片为中心的个人生活履历在嵌入统计特征上与真实用户账户的分布保持一致。个人数据的互联结构天然适合基于图的解决方案；为此我们提出了LifeGraph，一个个人知识图谱框架，提供结构化检索并支持按需访问源视觉证据，在事件理解和聚合推理任务上展现出特别的优势。对四种检索方法的系统性评估……

    arXiv:2602.19001v2 Announce Type: cross  Abstract: As large language models increasingly power personal assistants, users expect them to reason over multimodal life histories, from recognizing people to understanding events to aggregating patterns, yet existing benchmarks primarily target concept-level recognition. We introduce Life-Bench, a fully synthetic, human-verified multimodal benchmark of over 11,800 question-answer pairs across 10 tasks, organized by required evidence scope: concept identification, event understanding, and aggregated reasoning. The benchmark's photo-centric personal histories are distributionally aligned with real user accounts under embedding statistic. The interconnected structure of personal data invites graph-based solutions; we propose LifeGraph, a personal knowledge graph framework providing structured retrieval with on-demand access to source visual evidence, showing particular promise on event and aggregated tasks. Systematic evaluation of four retriev
    
[^395]: 单句中的人类价值观：Schwartz连续谱上的道德存在性、层级结构与Transformer集成方法

    Human Values in a Single Sentence: Moral Presence, Hierarchies, and Transformer Ensembles on the Schwartz Continuum

    [https://arxiv.org/abs/2601.14172](https://arxiv.org/abs/2601.14172)

    该研究在ValueEval'24语料上对19个Schwartz人类价值观进行句子级多标签分类，发现道德存在性可从单句有效学习、存在性门控的层级结构并不优于直接预测，而决策阈值校准是一个决定性却常被忽视的关键因素。

    

    我们通过在74,000个英语新闻和宣言句子（ValueEval'24语料库）上进行句子级检测，研究严重标签不平衡条件下的神经多标签分类，目标是识别19个精炼的Schwartz人类价值观。每个句子都带有大致平衡的道德存在性标签以及19路价值观标注。首先，道德存在性可以从单个句子中学习：一个DeBERTa-base分类器在默认阈值下达到正类F1约0.73，且概率校准无法进一步提升该结果。其次，在8 GB消费级GPU预算下，我们比较了直接多标签检测器与基于存在性门控的层级结构，发现门控并不能优于直接预测，因为门控的召回率成为瓶颈。第三，通过研究轻量级辅助信号和小型集成模型，我们将决策阈值校准分离为一个决定性的、却常被忽视的因素：一个标准的纯文本基线已经能够匹配ValueEval'24官方最佳英语……（摘要在此处截断）

    arXiv:2601.14172v4 Announce Type: replace-cross  Abstract: We study neural multi-label classification under severe label imbalance through sentence-level detection of the 19 refined Schwartz human values in 74k English news and manifesto sentences (ValueEval'24 corpus). Each sentence carries a roughly balanced moral-presence label and a 19-way value annotation. First, moral presence is learnable from single sentences: a DeBERTa-base classifier reaches positive-class $F_1 \approx 0.73$ at the default threshold, which calibration does not improve. Second, comparing direct multi-label detectors with presence-gated hierarchies under an 8 GB consumer-grade GPU budget, we find that gating does not improve over direct prediction, as gate recall becomes a bottleneck. Third, studying lightweight auxiliary signals and small ensembles, we isolate decision-threshold calibration as a decisive, often overlooked factor: a standard text-only baseline already matches the best official ValueEval'24 Engl
    
[^396]: 知识碰撞之处：语言模型内部记忆知识冲突的机制研究

    Where Knowledge Collides: A Mechanistic Study of Intra-Memory Knowledge Conflict in Language Models

    [https://arxiv.org/abs/2601.09445](https://arxiv.org/abs/2601.09445)

    该论文提出了一个识别语言模型内部冲突知识编码位置的机制分析框架，发现内部记忆知识冲突通常在模型的最后几层产生并得到解决，且针对性的注意力头干预比逐层干预更为有效。

    

    在语言模型中，当关于同一主题的不一致信息被编码在模型的参数化知识中时，就会产生内部记忆知识冲突。以往的研究主要关注解决模型内部知识与外部来源之间的冲突（即上下文-记忆知识冲突），采用的方法包括微调或知识编辑，而对模型内部产生的冲突的理解在很大程度上仍未被探索。在这项工作中，我们设计了一个框架来识别语言模型内部编码冲突知识的位置。我们在四个语言模型上使用合成知识冲突和真实世界知识冲突测试了该框架。我们发现，内部冲突通常在所有模型的最后几层产生并得到解决，但干预措施在真实世界知识冲突上的效果明显较差。针对性的注意力头干预优于逐层干预，并且……

    arXiv:2601.09445v3 Announce Type: replace-cross  Abstract: In language models (LMs), intra-memory knowledge conflict arises when inconsistent information about the same subject is encoded within the model's parametric knowledge. Prior work has primarily focused on resolving conflicts between a model's internal knowledge and external sources, which is known as context-memory knowledge conflict, through approaches such as fine-tuning or knowledge editing, while the understanding of conflicts that arise internally remains largely unexplored. In this work, we design a framework to identify where internal conflicting knowledge is encoded within LMs. We test our framework on four LMs using both synthetic and real-world knowledge conflicts. We find that internal conflicts often arise and are resolved in the final layers across all models, but that interventions are markedly less effective on real-world knowledge conflicts. Targeted attention-head interventions outperform layer-wise ones, and 
    
[^397]: MambaEye：一种具有因果序列处理的尺寸无关视觉编码器

    MambaEye: A Size-Agnostic Visual Encoder with Causal Sequential Processing

    [https://arxiv.org/abs/2511.19963](https://arxiv.org/abs/2511.19963)

    提出MambaEye，一种基于纯Mamba2骨干的严格单向因果视觉编码器，通过相对移动嵌入编码图像块间的空间偏移来实现平移不变性，使其天生适应任意图像分辨率和扫描模式。

    

    尽管经过数十年的发展，真正实现输入尺寸无关的视觉编码器——这是人类视觉的一个基本特征——始终未能实现。我们通过提出**MambaEye**来解决这一局限，这是一种新颖的因果序列编码器，利用了低复杂度和基于因果处理的纯Mamba2骨干网络。与以往通常采用双向处理的基于Mamba的视觉编码器不同，我们严格的单向方法保留了状态空间模型固有的因果性，使模型能够在输入序列的任意点生成预测。其核心创新之一是使用相对移动嵌入，该嵌入对连续图像块之间的空间偏移进行编码，为平移不变性提供了强大的归纳偏置，使模型天生能够适应任意图像分辨率和扫描模式。为实现这一目标，我们引入了一种新颖的受扩散启发的损失函数，可提供密集的（训练信号）……

    arXiv:2511.19963v2 Announce Type: replace-cross  Abstract: Despite decades of progress, a truly input-size agnostic visual encoder-a fundamental characteristic of human vision-has remained elusive. We address this limitation by proposing \textbf{MambaEye}, a novel, causal sequential encoder that leverages the low complexity and causal-process based pure Mamba2 backbone. Unlike previous Mamba-based vision encoders that often employ bidirectional processing, our strictly unidirectional approach preserves the inherent causality of State Space Models, enabling the model to generate a prediction at any point in its input sequence. A core innovation is our use of relative move embedding, which encodes the spatial shift between consecutive patches, providing a strong inductive bias for translation invariance and making the model inherently adaptable to arbitrary image resolutions and scanning patterns. To achieve this, we introduce a novel diffusion-inspired loss function that provides dense,
    
[^398]: Eq.Bot：面向等变机器人操控的模型无关规范化框架

    Eq.Bot: Model-Agnostic Canonicalization for Equivariant Robotic Manipulation

    [https://arxiv.org/abs/2511.15194](https://arxiv.org/abs/2511.15194)

    提出EqBot，一个基于群等变性的模型无关规范化框架，通过将观测对齐到学习得到的规范坐标系、仅需评估一次基础策略并借助表示特定的映射恢复动作，使现有VLA模型无需修改网络架构即可获得对旋转等几何变换的等变性和几何一致性。

    

    机器人操控正从特定任务学习向通用的视觉-语言-动作（VLA）模型转变。尽管这些模型具有很强的语义泛化能力，但它们对旋转等几何变换仍然敏感。现有方法通过专用架构或对称化来引入等变性，往往需要修改网络结构或进行多次重复的策略评估。同时，不同VLA架构之间异构的动作表示也进一步增加了维持几何一致性的难度。受人类空间推理的启发，我们提出了EqBot，一个基于群等变性的模型无关规范化框架，用于实现几何一致的机器人操控。EqBot将观测对齐到一个学习得到的规范坐标系，仅对基础策略进行一次评估，然后通过针对特定动作表示的映射将动作恢复到原始坐标系中，从而完整保留策略的内部架构。

    arXiv:2511.15194v2 Announce Type: replace-cross  Abstract: Robotic manipulation is shifting from task-specific learning towards general-purpose vision-language-action (VLA) models. Despite their strong semantic generalization, these models remain sensitive to geometric transformations such as rotations. Existing approaches introduce equivariance through specialized architectures or symmetrization, often requiring network modifications or repeated policy evaluations. Meanwhile, heterogeneous action representations across VLA architectures further complicate maintaining geometric consistency. Inspired by human spatial reasoning, we propose EqBot, a model-agnostic canonicalization framework grounded in group equivariance for geometrically consistent robotic manipulation. EqBot aligns observations to a learned canonical frame, evaluates the base policy once, and recovers actions in the original coordinates through representation-specific mappings, preserving the policy's internal architect
    
[^399]: 基础模型推理能力的跨平台评估

    Cross-Platform Evaluation of Reasoning Capabilities in Foundation Models

    [https://arxiv.org/abs/2510.26732](https://arxiv.org/abs/2510.26732)

    该论文建立了一个与基础设施无关的跨平台基准测试，在超级计算机、云平台和大学集群三种计算范式上，全面评估了15个基础模型在八个学术领域79个问题上的推理能力。

    

    本文对当代基础模型的推理能力进行了全面的跨平台评估，建立了一个与基础设施无关的基准测试，涵盖三种计算范式：高性能计算超级计算机、云平台以及大学集群（配备八个H200 GPU的节点）。我们在涵盖八个学术领域（物理、数学、化学、经济学、生物学、统计学、微积分和优化）的79个问题上，通过三个实验阶段评估了15个基础模型：（1）基线建立：使用MareNostrum 5在19个问题上评估六个模型（Mixtral-8x7B、Phi-3、LLaMA 3.1-8B、Gemma-2-9b、Mistral-7B、OLMo-7B），建立方法论和参考性能；（2）基础设施验证：在大学集群（七个模型，包括Falcon-Mamba状态空间架构）和Nebius AI Studio（九个……[摘要在此处截断]

    arXiv:2510.26732v2 Announce Type: replace  Abstract: This paper presents a comprehensive cross-platform evaluation of reasoning capabilities in contemporary foundation models, establishing an infrastructure-agnostic benchmark across three computational paradigms: HPC supercomputing (MareNostrum 5), cloud platforms (Nebius AI Studio), and university clusters (a node with eight H200 GPUs).   We evaluate 15 foundation models across 79 problems spanning eight academic domains (Physics, Mathematics, Chemistry, Economics, Biology, Statistics, Calculus, and Optimization) through three experimental phases: (1) Baseline establishment: Six models (Mixtral-8x7B, Phi-3, LLaMA 3.1-8B, Gemma-2-9b, Mistral-7B, OLMo-7B) evaluated on 19 problems using MareNostrum 5, establishing methodology and reference performance; (2) Infrastructure validation: The 19-problem benchmark repeated on university cluster (seven models including Falcon-Mamba state-space architecture) and Nebius AI Studio (nine state-of-th
    
[^400]: 用于LLM推理中并行采样的测试时校准方法

    Test-Time Calibration for Parallel Sampling in LLM Reasoning

    [https://arxiv.org/abs/2510.15674](https://arxiv.org/abs/2510.15674)

    该论文提出了一种测试时校准框架TTC及其实现CarBoN，通过利用带评分的探索性样本拟合特定输入的logit温度与偏移变换，在LLM权重冻结和相同推理预算下显著提升并行采样的推理效率与准确性。

    

    在推理阶段分配更多计算资源（测试时扩展）可以提高语言模型的准确性，尤其是在推理任务上。然而，随着推理预算的增加，测试时扩展方法往往表现出收益递减。在使用验证器的并行采样中，产生的反馈通常仅用于在已完成的候选项中进行选择。为了提高rollout的效率，我们引入了一个通用的测试时校准框架（TTC），该框架利用带有评分的探索性样本为后续生成拟合特定于输入的logit变换，同时保持LLM权重冻结。在该框架内，CarBoN（校准的最佳N选一）使用与Best-of-N相同的验证器、N个生成器rollout和N次验证器评估，同时额外在缓存的logits上优化特定于输入的温度和偏移向量。我们提供了将验证器增强和充分校准与更高的每rollout性能相关联的分析。

    arXiv:2510.15674v2 Announce Type: replace-cross  Abstract: Allocating more computation during inference time (test-time scaling) improves language model accuracy, especially for reasoning tasks. However, test-time scaling methods often show diminishing returns as the inference budget increases. In parallel sampling with a verifier, the resulting feedback is typically used only to select among completed candidates. To improve rollout efficiency, we introduce a general Test-Time Calibration framework (TTC) that uses scored exploratory samples to fit an input-specific logit transformation for subsequent generation while keeping the LLM weights frozen. Within this framework, CarBoN (Calibrated Best-of-$N$) uses the same verifier, $N$ generator rollouts, and $N$ verifier evaluations as Best-of-$N$, while additionally optimizing an input-specific temperature and shift vector on cached logits. We provide an analysis connecting verifier enrichment and sufficient calibration to higher per-rollo
    
[^401]: 面向大语言模型的偏见诱发问题自适应生成

    Adaptive Generation of Bias-Eliciting Questions for LLMs

    [https://arxiv.org/abs/2510.12857](https://arxiv.org/abs/2510.12857)

    该论文提出了一种反事实框架，通过迭代式问题变异自动生成真实的开放式问题，以系统地诱发和评估大语言模型中的偏见行为，克服了传统模板化提示和多项选择题评测方法的局限性。

    

    大语言模型（LLM）如今被广泛应用于面向用户的应用程序中，触达全球数亿用户。尽管应用广泛，但人们对模型输出的依赖日益加深，这引发了重大担忧，尤其是用户可能接触到模型固有的偏见，这些偏见可能对某些群体造成不利影响或形成刻板印象。然而，现有的偏见评测基准通常依赖于简单的模板化提示词或限制性的多项选择题，无法捕捉真实世界用户交互的复杂性。在本研究中，我们通过引入一个反事实框架来弥补这一空白，该框架能够自动生成真实、开放式的问题用于LLM偏见评估。通过迭代式问题变异，我们的方法系统地探索模型最可能表现出偏见行为的领域。除了检测有害偏见之外，我们还捕捉日益相关的响应维度，例如不对称……

    arXiv:2510.12857v3 Announce Type: replace-cross  Abstract: Large language models (LLMs) are now widely deployed in user-facing applications, reaching hundreds of millions of users worldwide. Despite their widespread adoption, growing reliance on their outputs raises significant concerns, particularly as users may be exposed to model-inherent biases that disadvantage or stereotype certain groups. However, existing bias benchmarks commonly rely on simple templated prompts or restrictive multiple-choice questions that fail to capture the complexity of real-world user interactions. In this work, we address this gap by introducing a counterfactual framework that automatically generates realistic, open-ended questions for LLM bias evaluation. Through iterative question mutation, our approach systematically explores areas where models are most likely to exhibit biased behavior. Beyond just detecting harmful biases, we also capture increasingly relevant response dimensions, such as asymmetric 
    
[^402]: 一种求解“足够接近”旅行商问题的统一深度强化学习方法

    A Unified Deep Reinforcement Learning Approach for Close Enough Traveling Salesman Problem

    [https://arxiv.org/abs/2510.03065](https://arxiv.org/abs/2510.03065)

    该论文提出了一种统一的双解码器深度强化学习框架（UD3RL），将“足够接近”旅行商问题的决策过程分解为节点选择与路径点确定两个子任务，并借助k近邻子图交互策略增强空间推理能力，从而有效求解这一NP难问题。

    

    近年来，深度强化学习（DRL）在求解NP难的旅行商问题（TSP）方面日益受到关注。然而，针对“足够接近”旅行商问题的研究却相对有限，这主要是由于其基于邻域的访问准则所带来的挑战——即当智能体进入某节点周围的紧凑邻域时，该节点即被视为已访问。在本工作中，我们采用离散化方案为CETSP构建了马尔可夫决策过程（MDP），并提出了一种新颖的统一双解码器深度强化学习（UD3RL）框架，将决策过程分离为节点选择和路径点确定两个子任务。具体而言，采用改进的编码器进行有效的特征提取，随后由节点解码器和位置解码器分别处理这两个子任务。此外，我们进一步引入了k近邻子图交互策略，以增强位置解码过程中的空间推理能力。

    arXiv:2510.03065v2 Announce Type: replace-cross  Abstract: In recent years, deep reinforcement learning (DRL) has gained traction for solving the NP-hard traveling salesman problem (TSP). However, limited attention has been given to the close-enough TSP (CETSP), primarily due to the challenge introduced by its neighborhood-based visitation criterion, wherein a node is considered visited if the agent enters a compact neighborhood around it. In this work, we formulate a Markov decision process (MDP) for CETSP using a discretization scheme and propose a novel unified dual-decoder DRL (UD3RL) framework that separates decision-making into node selection and waypoint determination. Specifically, an adapted encoder is employed for effective feature extraction, followed by a node-decoder and a loc-decoder to handle the two sub-tasks, respectively. A k-nearest neighbors subgraph interaction strategy is further introduced to enhance spatial reasoning during location decoding. Furthermore, we cus
    
[^403]: 辽河-CobotMagic-PnP：面向工业应用的智能机器人模仿学习数据集

    Liaohe-CobotMagic-PnP: an Imitation Learning Dataset of Intelligent Robot for Industrial Applications

    [https://arxiv.org/abs/2509.23111](https://arxiv.org/abs/2509.23111)

    该论文提出了一个面向工业应用的智能机器人模仿学习数据集，通过集成多维干扰特征、高精度多模态同步采集以及高几何相似度的真实场景设计，解决了复杂动态环境下机器人感知与控制的数据表征难题。

    

    在工业4.0应用中，动态环境干扰导致环境状态与机器人行为之间产生高度非线性且强耦合的相互作用。如何通过多模态传感器数据融合有效表征动态环境状态，仍是当前机器人数据集面临的关键挑战。为此，本文提出了一个工业级多模态干扰数据集，专为复杂条件下的机器人感知与控制而设计。该数据集集成了包括尺寸、颜色和光照变化在内的多维干扰特征，并采用高精度传感器同步采集视觉、力矩和关节状态测量数据。数据集中包含几何相似度超过85%的场景以及标准化光照梯度，以确保其对真实世界的代表性。同时实现了微秒级时间同步与抗振动数据采集协议……

    arXiv:2509.23111v2 Announce Type: replace-cross  Abstract: In Industry 4.0 applications, dynamic environmental interference induces highly nonlinear and strongly coupled interactions between the environmental state and robotic behavior. Effectively representing dynamic environmental states through multimodal sensor data fusion remains a critical challenge in current robotic datasets. To address this, an industrial-grade multimodal interference dataset is presented, designed for robotic perception and control under complex conditions. The dataset integrates multi-dimensional interference features including size, color, and lighting variations, and employs high-precision sensors to synchronously collect visual, torque, and joint-state measurements. Scenarios with geometric similarity exceeding 85\% and standardized lighting gradients are included to ensure real-world representativeness. Microsecond-level time-synchronization and vibration-resistant data acquisition protocols, implemented
    
[^404]: SGNNBench：脉冲图神经网络在大规模图上的全面评估

    SGNNBench: A Holistic Evaluation of Spiking Graph Neural Network on Large-scale Graphs

    [https://arxiv.org/abs/2509.21342](https://arxiv.org/abs/2509.21342)

    本文提出SGNNBench——首个针对脉冲图神经网络（SGNN）在大规模图上性能的系统性基准，旨在全面评估这类节能类脑图网络并确立其基本设计原则。

    

    图神经网络（GNN）作为专为图数据设计的代表性深度模型，能够有效学习图拓扑信息，并在各类图任务上不断突破性能边界。然而，GNN的计算与内存开销给其扩展到大规模真实图数据带来了重大挑战。脉冲图神经网络（SGNN）通过独特的脉冲神经元整合了生物合理的学习机制，已成为一种有前景的节能替代方案。其不同层之间通过稀疏的二值脉冲进行通信，有利于中间图表示的计算与存储。尽管近年来涌现了大量SGNN方法，但目前仍缺乏系统性基准来探究这些类脑网络在图数据上的基本设计原则。为填补这一空白，我们提出了SGNNBench，以量化SGNN领域的进展。具体而言，我们对……进行了深入研究

    arXiv:2509.21342v2 Announce Type: replace-cross  Abstract: Graph Neural Networks (GNNs), as representative deep models designed for graph data, effectively learn graph topological information and push the performance boundaries across various graph tasks. However, the computational and memory burden of GNNs poses significant challenges for scaling to large real-world graphs. Spiking Graph Neural Networks (SGNNs), which integrate biologically plausible learning via unique spike-based neurons, have emerged as a promising energy-efficient alternative. Different layers communicate with sparse and binary spikes, which facilitates computation and storage of intermediate graph representations. Despite the proliferation of SGNNs proposed in recent years, there is no systematic benchmark to explore the basic design principles of these brain-inspired networks on graph data. To bridge this gap, we present SGNNBench to quantify progress in the field of SGNNs. Specifically, we thoroughly investigat
    
[^405]: 面向基于大语言模型序列推荐的不确定性感知语义解码

    Uncertainty-Aware Semantic Decoding for LLM-Based Sequential Recommendation

    [https://arxiv.org/abs/2508.07210](https://arxiv.org/abs/2508.07210)

    本文提出不确定性感知语义解码（USD）框架，通过基于logit的物品聚类与基于熵的自适应评分机制，弥合了大语言模型文本生成解码策略与序列推荐中下一物品选择目标之间的错配，在六个亚马逊数据集上取得了显著的性能提升。

    

    大语言模型已被广泛应用于序列推荐任务，然而在推理阶段，它们仍然依赖于为自然语言处理开发的解码策略，这导致了文本生成目标与推荐中下一物品选择目标之间的不匹配。本文针对这一局限性提出了不确定性感知语义解码（USD）框架，该框架结合基于logit的聚类与自适应评分来改进下一物品预测。我们的方法将具有相似logit向量的物品聚类为语义等价组，然后在组内重新分配概率质量，并跨组计算熵，以控制推荐推理过程中的物品评分与采样温度。在亚马逊商品数据集（六个领域）上的实验表明，与最先进的基线方法相比，该方法在HR@3上提升了18.5%，在NDCG@3上提升了11.9%，在MRR@3上提升了10.8%。超参数分析证实了该框架的有效性。

    arXiv:2508.07210v2 Announce Type: cross  Abstract: Large language models have been widely applied to sequential recommendation tasks, yet during inference, they continue to rely on decoding strategies developed for natural language processing. This creates a mismatch between text-generation objectives and recommendation next item selection objectives. This paper addresses this limitation by proposing an Uncertainty-aware Semantic Decoding (USD) framework that combines logit-based clustering with adaptive scoring to improve next-item predictions. Our approach clusters items with similar logit vectors into semantic equivalence groups, then redistributes probability mass within these clusters and computes entropy across them to control item scoring and sampling temperature during recommendation inference. Experiments on Amazon Product datasets (six domains) gains of 18.5\% in HR@3, 11.9\% in NDCG@3, and 10.8\% in MRR@3 compared to state-of-the-art baselines. Hyperparameter analysis confir
    
[^406]: 通过虚拟节点学习实现快速分布式等变图神经网络

    Fast and Distributed Equivariant Graph Neural Networks by Virtual Node Learning

    [https://arxiv.org/abs/2506.19482](https://arxiv.org/abs/2506.19482)

    该论文提出FastEGNN和DistEGNN两种方法，通过引入一小组具有区分性消息传递机制的有序虚拟节点并最小化与真实节点坐标的MMD来近似大规模无序图，从而解决了等变图神经网络在大规模几何图上的效率与稀疏化精度下降问题。

    

    等变图神经网络（GNNs）在多种科学应用中取得了显著成功。然而，现有方法在扩展至大规模几何图时面临严峻的效率挑战，且当输入图为了降低计算复杂度而被稀疏化时会出现显著的性能下降。为了解决这些局限性，我们提出了FastEGNN和DistEGNN，这是两种针对大规模几何图的等变GNN新型增强方法。FastEGNN采用了一项关键创新：使用一小组有序的虚拟节点来有效近似由大量真实节点构成的无序图。具体而言，我们为不同的虚拟节点实现了不同的消息传递和聚合机制，以确保它们之间的相互区分性，并通过最小化虚拟节点与真实节点坐标之间的最大均值差异（MMD）来实现全局分布性。这种设计使FastEGNN能够在保持高精度的同时……（摘要原文在此处截断）

    arXiv:2506.19482v2 Announce Type: replace-cross  Abstract: Equivariant Graph Neural Networks (GNNs) have achieved remarkable success across diverse scientific applications. However, existing approaches face critical efficiency challenges when scaling to large geometric graphs and suffer significant performance degradation when the input graphs are sparsified for computational tractability. To address these limitations, we introduce FastEGNN and DistEGNN, two novel enhancements to equivariant GNNs for large-scale geometric graphs. FastEGNN employs a key innovation: a small ordered set of virtual nodes that effectively approximates the large unordered graph of real nodes. Specifically, we implement distinct message passing and aggregation mechanisms for different virtual nodes to ensure mutual distinctiveness, and minimize Maximum Mean Discrepancy (MMD) between virtual and real coordinates to achieve global distributedness. This design enables FastEGNN to maintain high accuracy while eff
    
[^407]: COBRA：确保策略性智能体真实上报的上下文老虎机算法

    COBRA: Contextual Bandit Algorithm for Ensuring Truthful Strategic Agents

    [https://arxiv.org/abs/2505.23720](https://arxiv.org/abs/2505.23720)

    该论文提出了无需金钱激励即可抑制策略性智能体虚假上报行为的上下文老虎机算法 COBRA，其在真实上报情形下具有次线性遗憾且不会淘汰真实智能体。

    

    本文研究了涉及多个智能体的上下文老虎机问题，其中学习器依次观察上下文以及各智能体上报的臂，然后选择能够最大化系统整体奖励的臂。现有的大多数上下文老虎机研究假设智能体总是真实地上报其臂，这在许多现实应用中并不符合实际。例如，考虑一个拥有多个卖家的在线平台，一些卖家可能会歪曲产品特征以最大化自身收益，例如让平台优先向用户推荐他们的产品。为了应对这一挑战，我们提出了一种名为 COBRA 的算法，用于处理涉及策略性智能体的上下文老虎机场景，该算法无需任何金钱激励即可抑制智能体的策略性行为。在真实上报的情况下，COBRA 具有次线性遗憾，并且以高概率永远不会淘汰真实上报的智能体。在过度上报的情况下，COBRA 的……（原文摘要至此截断）

    arXiv:2505.23720v2 Announce Type: replace-cross  Abstract: This paper considers a contextual bandit problem involving multiple agents, where a learner sequentially observes the contexts and the agents' reported arms, and then selects the arm that maximizes the system's overall reward. Most existing work in contextual bandits assumes that agents always truthfully report their arms, which is unrealistic in many real-life applications. For instance, consider an online platform with multiple sellers; some sellers may misrepresent product features to maximize reward, such as having the platform preferentially recommend their products to its users. To address this challenge, we propose an algorithm, COBRA, for contextual bandit settings involving strategic agents that disincentivizes their strategic behavior without using any monetary incentives. Under truthful reporting, COBRA has sub-linear regret and, with high probability, never eliminates a truthful agent. Under over-reporting, COBRA's 
    
[^408]: 解决奖励假设

    Settling the Reward Hypothesis. (arXiv:2212.10420v2 [cs.AI] UPDATED)

    [http://arxiv.org/abs/2212.10420](http://arxiv.org/abs/2212.10420)

    解决奖励假设，明确指明假设成立的目标和目的的隐含要求。

    

    奖励假设认为，“我们所说的目标和目的都可以想象为最大化接收到的标量信号（奖励）的累积总和的预期值。”我们的目标是完全解决这个假设。这将不仅仅是一个简单的肯定或否定，而是完全指明假设成立的目标和目的的隐含要求。

    The reward hypothesis posits that, "all of what we mean by goals and purposes can be well thought of as maximization of the expected value of the cumulative sum of a received scalar signal (reward)." We aim to fully settle this hypothesis. This will not conclude with a simple affirmation or refutation, but rather specify completely the implicit requirements on goals and purposes under which the hypothesis holds.
    

