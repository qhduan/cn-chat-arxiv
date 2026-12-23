# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [Demographic Bias in Text-to-Image Generation: A Cross-Model Assessment of Occupational Stereotypes and Mitigation Strategies](https://arxiv.org/abs/2612.37735) | 本研究提出了一个统一框架，利用四个文生图模型基于420个职业提示生成的84,000张图像，综合评估职业表征中的性别、年龄与种族偏差，并对比了基于提示与基于嵌入的性别去偏策略，发现模型存在显著的男性过度代表现象。 |
| [^2] | [FARM: Cost-Effective Compiler Bug Detection via Agentic Reasoning and CPU Co-Allocation](https://arxiv.org/abs/2612.37731) | 该论文提出解耦式编译器测试框架 FARM，通过软倍增 Thompson 采样、有效性门控调度与多级在线去重来协调昂贵的 LLM 推理与廉价的 CPU 执行，破解了“降本扩容却降低有效性”的吞吐量悖论，实现了更低成本且更高效的编译器缺陷检测。 |
| [^3] | [Is Holm Correction the New "Delve"? Tracing AI Influence on Research Design in ICLR Submissions](https://arxiv.org/abs/2612.37726) | 通过分析 2017–2027 年 10 万篇 ICLR 投稿，研究发现 2027 年 30% 激增的研究工具无法追溯到推广它们的近期论文，表明 LLM 已在实质性影响人类研究者的研究设计选择。 |
| [^4] | [VoxWM: A Self-Evolving Voxel World Model](https://arxiv.org/abs/2612.37697) | VoxWM提出以无界显式全局体素地图作为唯一状态接口的解耦范式，通过VoxGen、VoxEvolve和Vox2Pix三个独立神经算子分别实现空间扩展、自主物理演化与无状态渲染，从而同时达成无界空间持久性、忠实编辑、自主动态与无漂移观测。 |
| [^5] | [Arguing about Responsibility: Defeasible Responsibility Attribution in Probabilistic Multiagent Systems with Imperfect Information](https://arxiv.org/abs/2612.37674) | 该论文提出在不完美信息的概率多智能体系统中，将基于Shapley式反事实度量的因果贡献与由外部裁决者依据感知记录以可废止方式评定的可归责性相分离，从而支持“有责任、有争议、无责任”三种论辩式责任判定。 |
| [^6] | [Towards Lightweight Federated Distillation via Post-Hoc Out-of-Distribution Detection](https://arxiv.org/abs/2612.37660) | Fed-OOD用事后分布外检测替代密度比估计器，通过重用客户端自身输出去除了昂贵的分布学习阶段，大幅降低了联邦蒸馏中代理样本过滤的计算开销，同时在大多数实验设置中取得最高性能。 |
| [^7] | [About Them, Without Them: Understanding Third-Party Privacy in LLM-Based Conversational Agents](https://arxiv.org/abs/2612.37647) | 该论文提出DRIP分类体系，从领域、指涉对象、可识别性和目的四个维度系统研究大语言模型对话代理中的“对话第三方”隐私问题，并在WildChat-4.8M数据集上发现65%的筛查消息涉及第三方，其中超过37万个第三方可直接识别。 |
| [^8] | [ReSyst: Model-Agnostic Systematic Coded Inference with Generalized Reed-Solomon Decoding](https://arxiv.org/abs/2612.37644) | 本文提出 ReSyst，通过证明 Berrut 码在任意不同节点上等价于广义里德-所罗门码，实现了无需针对模型训练的系统性编码推理，能以更少的工作节点同时容忍落后节点和拜占庭错误。 |
| [^9] | [RAP: Resolution-Aware World-Model Planning via Error-Guided Early Stopping](https://arxiv.org/abs/2612.37619) | 该论文提出分辨率感知规划方法RAP，当单轮搜索的预测增益低于估计的代价分辨率时即早停搜索，从而避免跨轮次持续的预测误差将微小的预测改进转化为执行损失，且无需依赖成功标签或场景重置来调优搜索轮数。 |
| [^10] | [Simulating Democratic Deliberation: Representing Pluralistic Preferences through Electoral Systems in Multi-Agent LLMs](https://arxiv.org/abs/2612.37618) | 提出 VoteSim 框架，通过让个性化选民 LLM 智能体在多种选举制度下对社会政策进行审议与投票，实证发现比例代表制最能实现多智能体大语言模型的多元对齐。 |
| [^11] | [DeepSWE-Pro: Can Coding Agents Complete Long-Horizon Tasks with Interdependent Requirements?](https://arxiv.org/abs/2612.37611) | 提出 DeepSWE-Pro 长周期软件工程基准，包含覆盖 94 个仓库、22 种编程语言的 227 个原创任务，通过细粒度行为验证器评估编程智能体在相互依赖需求下的任务完成能力。 |
| [^12] | [Speak, Plan, Switch: A Benchmark and Interactive Agent Harness for Acting on Evolving User Intent](https://arxiv.org/abs/2612.37610) | 该论文提出Talk2Switch基准与SHINE交互式智能体框架，使机器人能够基于场景记忆，在无需重置环境的条件下响应语音指令并动态修改、切换正在执行的任务。 |
| [^13] | [AttuneKV: Receiver-Aware KV-Cache Handoff for Efficient Multi-Agent Inference](https://arxiv.org/abs/2612.37607) | AttuneKV是首个面向接收方的KV缓存传递方法，利用逐层注意力机制决定重计算位置并依据注意力输出变化筛选保留条目，使多智能体推理中的首token延迟和内存占用均低于稠密预填充。 |
| [^14] | [Learning from Partially Corrected Labels: A Framework for Human-in-the-Loop Data Curation with Statistical Guarantees](https://arxiv.org/abs/2612.37605) | 该论文提出了“从部分纠正标签中学习”（PCL）这一新设定，证明部分纠正配对能在实例相关标签噪声下使噪声过程变得可辨识，从而为具有统计保证的人机回环数据策展奠定了理论基础。 |
| [^15] | [AlienLab: Discovering Counterfactual Scientific Laws through Visually Grounded Experimentation](https://arxiv.org/abs/2612.37602) | AlienLab 是一个包含 348 个光线追踪 3D 实验室的基准，要求 AI 智能体通过自主操作仪器并观察图像来发现被替换的“外星”科学定律，且假设必须既能预测保留测试又获得自身实验支持才能算作真正的科学发现。 |
| [^16] | [Ultra-Low-Latency Streaming Inference for Fusion and XFEL Control Systems](https://arxiv.org/abs/2612.37577) | 该论文提出了一种结合静态调度LPU执行、FPGA接口与内核旁路网络的超低延迟推理引擎，在聚变诊断和X射线脉冲表征等科学应用中实现了约10–220微秒的端到端延迟，且数值精度几乎无损。 |
| [^17] | [Strategic opacity as a safeguard against gaming in AI-assisted peer review](https://arxiv.org/abs/2612.37574) | 本文揭示AI辅助同行评审中的“预演”漏洞——作者可通过提前查询评审AI并据此修改稿件刷高评分，并论证当评审模型可被预先咨询、评判结果可复现且评分受非学术因素影响时，战略性不透明可作为防范此类操纵的有效保障。 |
| [^18] | [Focal Credit Assignment for Ultra Long-Horizon Agentic Reinforcement Learning](https://arxiv.org/abs/2612.37570) | 提出FocalRL，通过基于LLM的定位器识别失败轨迹中的关键错误并进行局部动作修复，从而解决超长时程智能体强化学习中的信用分配问题。 |
| [^19] | [Possible or Permitted? How Stated Rules Shape What Language Models Count as Possible](https://arxiv.org/abs/2612.37566) | 语言模型在默认情况下会把“被禁止”混同于“不可能”：即使行动在物理上完全可行，明确的禁令也会使模型否认其可能性。 |
| [^20] | [Value Anchored Reinforcement Learning in Many-Agent Systems](https://arxiv.org/abs/2612.37546) | 提出了VAME方法，通过粒子滤波跟踪联合动作的潜在表示并利用奖励聚合矩进行估计校正，从而放宽了平均场强化学习对智能体同质性和平均场可观测性的假设。 |
| [^21] | [Decouple to Plan, Recouple to Control: Long Horizon Goal Reaching using a World Model](https://arxiv.org/abs/2612.37544) | 提出一种“解耦规划、重耦合控制”的框架：用无动作标注训练的扩散规划器生成多条通往远距离目标的候选路径，再由冻结的世界模型通过模型预测控制将其转化为动作，并借助路径分歧度与世界模型可行性反馈两种在线信号弥合规划与控制之间的脱节，从而实现长时程目标达成。 |
| [^22] | [Learning What to Remember: Dedicated Memory Writers for Long-Term AI Agents](https://arxiv.org/abs/2612.37536) | 提出了基于Qwen3.5-9B的专用记忆写入模型MemoraX W1，通过SFT加两阶段强化学习训练，在长期AI智能体记忆系统中同时优化信息完整性、结构一致性和输出成本。 |
| [^23] | [A Goal-Driven Agentic AI Framework for Autonomous Partial Wave Analysis](https://arxiv.org/abs/2612.37520) | Auto-PWA是一个由大语言模型自主驱动、通过确定性门控强制执行物理对称性与守恒定律约束的目标驱动智能体AI框架，能够在模型选择、拟合与物理验证的迭代循环中自动完成分波分析。 |
| [^24] | [Which Weights Should Change, and by How Much? Machine Unlearning with Language Agents](https://arxiv.org/abs/2612.37502) | 该论文以机器遗忘为实验场景，首次系统研究语言智能体在权重空间编程中如何确定干预强度，即智能体能否根据关联剩余的证据精确调节权重编辑的幅度，并以重训练作为行为参照。 |
| [^25] | [Catching Schemers in the Act: Training Online Monitors to Detect Covert Misalignment](https://arxiv.org/abs/2612.37493) | 该论文提出训练在线黑盒、仅基于动作的开源监测器，在LLM智能体轨迹展开过程中实时检测隐蔽的密谋行为，并引入逐步标签流水线与及时性指标，其训练的监测器在成本-性能和延迟-性能曲线上达到帕累托最优，训练后的Qwen3.8-27B以14倍优势超越GPT-5.6 Sol。 |
| [^26] | [Nonmonotone Scaling of Best-of-N under Reward Misalignment](https://arxiv.org/abs/2612.37479) | 本文通过代理分位数与真实奖励之间尾部对齐的符号变化刻画了奖励失配下 Best-of-N 选择中期望真实奖励随 N 变化的转折点数量，并证明对代理奖励分数进行区间粗化可以在任何预算下消除非单调性而不损失性能。 |
| [^27] | [Conformal Packet Delay Budget Estimation for TSN-5G Networks](https://arxiv.org/abs/2612.37468) | 该论文提出一种基于保形预测的局部化包时延预算估计器，通过将校准窗口条件化于运行状态，在TSN-5G网络的所有运行条件下均达到99.9%覆盖率目标，同时比静态分配具有更低的平均时延预算。 |
| [^28] | [Visibility Patterns as a Source of Identifiability in Causal Representation Learning](https://arxiv.org/abs/2612.37461) | 该论文证明部分观测的“可见性模式”（即哪些因素被同时测量）可以成为可辨识性的来源，使得非线性系统中的因果因素即便测量频率不变也能被逐一辨识，并提出先用配对观测对坐标分组、再用一步预测误差确定组内坐标轴的方法。 |
| [^29] | [Lightspeed: Trustworthy Feedback for Agentic Improvement Loops, Tested on CUDA Kernel Optimization](https://arxiv.org/abs/2612.37458) | Lightspeed是一个智能体CUDA内核优化器，通过锁定GPU时钟、交错成对比较加3-sigma检验、float64参考校验、设备状态恢复和沙箱隔离等机制，把评估器作为系统设计的一部分，从而保证智能体自我改进循环中反馈的可信度。 |
| [^30] | [Leveraging Anonymized Domain Specific Data To Improve Denoising in Spontaneous Speech](https://arxiv.org/abs/2612.37452) | 提出利用匿名化的领域特定用户数据来微调语音去噪模型，解决现有去噪系统会错误去除喊叫、笑声、歌唱等自发性人声的问题。 |
| [^31] | [MIRAGE: Generative Modeling Beyond Pixels with Any Pretrained Vision Transformers](https://arxiv.org/abs/2612.37440) | MIRAGE提出直接生成预训练视觉Transformer的内部表征而非像素，利用混合球面VAE、几何感知扩散Transformer和self-REPA对齐技术，使冻结的任务解码头能直接解码生成样本，从而将任意预训练ViT转化为多模态生成模型。 |
| [^32] | [BioSerenity-H1: Pretraining EEG Foundation Models with Entropy-Based Deep Clustering](https://arxiv.org/abs/2612.37439) | BioSerenity-H1 通过在掩码重建基础上引入基于熵的聚类正则化损失，在多达 36,000 小时脑电图数据上预训练了四种规模的基础模型，以极小的计算成本显式塑造并提升了嵌入空间的结构与有效秩。 |
| [^33] | [This Decision Could Have Gone Either Way: Communicating Decision Stability in AI-Assisted Decision-Making](https://arxiv.org/abs/2612.37433) | 该论文设计并评估了通过“决策稳定性”和“决策路径稳定性”界面在AI辅助决策中传达模型多样性问题，发现稳定性信息虽未明确提升决策准确性，但增强了用户对单一模型的审慎态度并使模型切换更能响应相似模型间的一致性，代价是增加了感知工作负荷。 |
| [^34] | [CARE3R: Contact-Aware Feed-Forward 3D Reconstruction for Surgical Endoscopy](https://arxiv.org/abs/2612.37408) | 该论文揭示了手术内窥镜三维重建中传统的深度与重建指标无法反映器械与组织接触关系的准确性，为此提出接触感知的前馈式三维重建方法CARE3R，并构建多模态离体ESD数据集ESD-CONTACT以量化和提升接触感知能力。 |
| [^35] | [CoFUSE-MIL: Consensus-Guided Multi-Foundation Model Fusion for Reliable Whole-Slide Classification](https://arxiv.org/abs/2612.37403) | 该论文提出CoFUSE-MIL框架，通过共识证据patch分组（CEPG）和基础模型特定残差证据（FSRE）在patch组级别融合多个病理学基础模型的异构表示，从而实现更可靠的全切片图像分类。 |
| [^36] | [Experience-Guided Behavior Adaptation for Large Language Models](https://arxiv.org/abs/2612.37377) | 该论文提出一种不确定性感知的引导框架，从过去失败中提炼经验并借助上下文老虎机（汤普森采样）动态筛选，可修正高达69.5%的先前错误、将Haiku 4.5准确率提升最多26%，并实现从较弱模型到更强模型的经验迁移。 |
| [^37] | [PANSci: Physics-Aware Neuro-Symbolic Program Synthesis for Computational Science](https://arxiv.org/abs/2612.37372) | PANSci是一个物理感知的神经符号程序合成框架，通过结合语言模型推理与类型导向的符号搜索，在五个科学领域中将合成成功率从22%提升至68%，同时将每个成功程序的token消耗降低89%。 |
| [^38] | [Info-Store: Multimodal Information Stores for Long Context Compression](https://arxiv.org/abs/2612.37363) | info-store框架通过将文档知识保留（由无问题自我学习蒸馏出的软提示记忆）与信息提取（每领域仅预训练一次的轻量级适配器）解耦，在文本和多模态长上下文压缩任务中超越了现有可训练记忆方法。 |
| [^39] | [StateBundle: Cause-Centered Evidence Selection for Agentic Data-Center Operations](https://arxiv.org/abs/2612.37361) | 该论文提出StateBundle——一种分层、以根因为中心的证据选择方法，为数据中心运维智能体构建紧凑的观测包，并配套发布耦合物理设施与IT动态的DC-Bench基准测试以支持受控的跨层评估。 |
| [^40] | [Keep the Whole in Mind: Metacognition-guided Visual Evidence Selection for Edge--Cloud Inference](https://arxiv.org/abs/2612.37344) | 该论文提出一种元认知引导的视觉证据选择框架，利用图像描述提供的全局注意力参考来监控和调节问题驱动的视觉焦点，使边-云协同推理在选择特征时保持全局视野，从而在降低通信开销的同时保留回答问题所需的互补证据。 |
| [^41] | [Evolutionary-Potential-Aware Iterative Preference Learning for LLM-Based Automatic Heuristic Design](https://arxiv.org/abs/2612.37335) | 该论文提出了一种进化潜力感知的迭代偏好学习框架，利用MCTS搜索树中父代-后代关系构建的进化潜力评分（EPS）生成搜索反馈偏好对，使LLM在自动启发式设计中不仅学习启发式的即时性能，还能捕捉其长期进化潜力。 |
| [^42] | [CourtCode: When and What - Thinking with a Spatiotemporal Code for VLM-Grounded Basketball Event Understanding](https://arxiv.org/abs/2612.37331) | 提出CourtCode，通过无需训练的时空编码（将球的运动、篮筐交互和球权变化转化为时间证据）以及分离“何时检测”与“何事分类”的级联推理器，实现对未剪辑篮球转播中事件的精确时间定位与类别识别。 |
| [^43] | [Recursive Label-Driven Retrieval for Multi-Hop Question Answering](https://arxiv.org/abs/2612.37322) | 提出REGLAR递归标签驱动检索框架，通过从查询和已检索文档中迭代提取实体逐步扩展检索空间，从而捕获多跳问答中依赖先前检索步骤才能显现的中间证据。 |
| [^44] | [KokoroChat-M$^3$: A Multimodal, Multi-Session Japanese Role-Playing Counseling Dataset with Moment-Level Client Feedback](https://arxiv.org/abs/2612.37320) | KokoroChat-M³ 是一个具有时刻级第一人称来访者反馈的多模态、多会话日语角色扮演心理咨询数据集，解决了现有咨询数据稀缺及隐私限制导致无法共享的问题。 |
| [^45] | [Self-Improving Skills from Failure: Learning to Recover, Remember, and Evolve](https://arxiv.org/abs/2612.37318) | SPIRE是一个利用失败后的恢复经验同时修订技能库与训练智能体策略的框架，通过技能标签和验证器反馈对选择、反思与各次执行尝试分别进行信用分配，在Qwen3-4B上实现了95.1%的技能命中率和92.2%的任务成功率。 |
| [^46] | [Multi-BF: Multi-candidate Beyond-View Vectorized Map Generation](https://arxiv.org/abs/2612.37314) | 提出了Multi-BF自回归编码器-解码器框架，通过多步骤自回归解码生成多个带置信度的候选车道延续，将矢量化地图预测扩展到传感器视野之外，从而支持长距离规划。 |
| [^47] | [LLMs as Trustors: Trustworthiness Evaluation and Task Delegation in Large Language Models](https://arxiv.org/abs/2612.37295) | 本文首次系统考察大语言模型作为“信任者”在进行可信度评估与任务委托时是否遵循信任的社会认知模型，揭示LLM会基于受托者的能力、意愿及情境适当性做出判断，但仍可能受与任务无关的社交性特征干扰。 |
| [^48] | [When Does Blocking a Copy Repair Code in Masked Diffusion Language Models?](https://arxiv.org/abs/2612.37294) | 本文针对掩码扩散语言模型的“复制式修复”行为建立了精确的切换阈值与紧致轨迹上界理论，并据此提出免调参的32次调用双位点回退策略，在MBPP/HumanEval代码修复任务上比完全重试最多提升4.87个百分点。 |
| [^49] | [LatentTrack: Structured Latent Reasoning for Embodied Visual Tracking](https://arxiv.org/abs/2612.37273) | 提出LatentTrack框架，利用四个角色特定的潜变量实现结构化潜空间思维链推理，无需中间文本即可完成具身视觉跟踪，并引入基于3DGS重建的LaT-Bench基准进行评估。 |
| [^50] | [World Before Pixels: Agentic Physical Simulation for Text-to-Video Synthesis](https://arxiv.org/abs/2612.37228) | 该论文提出了一个智能体框架，在生成视频之前先构建、验证并仿真一个显式的物理世界，从而确保文本生成的视频在场景几何与运动上遵循物理规律。 |
| [^51] | [Measuring and Improving Drawing Abilities in Vision-Language Models through the Lens of Human Cognition](https://arxiv.org/abs/2612.37223) | 该论文受人类认知研究启发，提出了一个沿“视觉内容来源”与“所需变换程度”两个维度组织的统一绘画任务空间，并构建了包含8项任务的基准来评估20个视觉语言模型，发现强模型擅长符号类任务但在依据视觉输入精确落笔方面存在明显不足。 |
| [^52] | [InfoGainVLA: Maximizing Visual Information Gain through Action Guided Multi-View Sparsification](https://arxiv.org/abs/2612.37219) | InfoGainVLA 提出了一种动作引导的多视角稀疏化框架，在冻结的 VLA 主干上通过仅 0.725M 参数的轻量级 AGTP 模块跨相机视角自适应地筛选动作相关的视觉 token，从而在受限 token 预算下最大化动作预测的信息增益并提升推理效率。 |
| [^53] | [CER: Generative Referring Expression Grounding as Compositional Evidence-Guided Ranking](https://arxiv.org/abs/2612.37216) | 该论文提出CER框架，通过先构建目标类别候选列表、再逐条件对候选进行评估并用梯度提升树排序器聚合证据的方式，解决了现有视觉定位方法中多个条件在单次决策中相互竞争的“条件竞争瓶颈”问题。 |
| [^54] | [When World Models Stall: Execution-Conditioned Planning in Latent Space](https://arxiv.org/abs/2612.37206) | 提出执行条件化规划（ECP）框架，通过检测潜在空间运动停滞、记录停滞状态并动态调整目标权重，将执行历史转化为纠正信号，从而打破潜在世界模型规划中陷入失败动作循环的“停滞”极限环。 |
| [^55] | [Mi:dm K 3.0 Pro: From Intelligence to Action - Efficient AI for Korean Enterprises](https://arxiv.org/abs/2612.37199) | KT发布了韩语基础模型Mi:dm K 3.0 Pro，通过混合MoE架构、256K长上下文窗口、智能体能力和可调节推理力度，显著提升复杂问题解决与实际任务执行能力，同时兼顾企业级安全性与运营成本控制。 |
| [^56] | [HI-OPD: Hindsight-Informed On-Policy Distillation for Long-Horizon LLM Agent](https://arxiv.org/abs/2612.37194) | 提出HI-OPD方法，通过将标准在线策略蒸馏监督作为模仿项、与教师基于完整轨迹和结果提供的轮次级后见之明信用作为进度项相结合，并用动态模仿权重加以平衡，从而解决在线策略蒸馏中探索受限和前向分布误差传播两大问题。 |
| [^57] | [Hybrid AI Platform for Automated Grading of Handwritten Mathematical Solutions](https://arxiv.org/abs/2612.37190) | 该论文提出了一个集成图像预处理、LLM评分标准生成和无参考答案AI评分器的混合AI平台，实现了与专家评分高度一致（κ = 0.815）的手写数学解答自动评分，并发现其系统性低估偏差可通过提前校准评分规则来缓解。 |
| [^58] | [Physical intelligence through interaction and unified belief-grounded reasoning](https://arxiv.org/abs/2612.37187) | 该论文提出了一个统一的信念引导推理框架，通过交互观察动作后果来持续修正物理信念并指导决策，使机器人在物理属性未知或变化、配置总数超过10^17的复杂情形下仍能灵活操作，推物任务成功率达97.1%，远超几何启发式方法的50.0%。 |
| [^59] | [Guardrails against herding and oscillation of large language model home energy agents in IoT demand response](https://arxiv.org/abs/2612.37185) | 针对大量家庭使用相似大语言模型智能体导致的用电“从众”（形成新需求峰值）与电价反馈“振荡”问题，本文提出在家庭能源网关上部署防护栏机制，通过随机化相近成本的电动汽车充电调度并限制智能体修改计划的频率，来稳定聚合用电需求。 |
| [^60] | [RGBMimic: Direct Humanoid Control from Monocular RGB Video](https://arxiv.org/abs/2612.37182) | RGBMimic提出一种端到端策略，借助可微世界模型对闭环执行进行监督，将单目RGB视频特征直接映射为仿人机器人电机指令，显著降低了关节角度误差和抬脚误差。 |
| [^61] | [Controlled Mechanism Migration: Joint Intervention and Polyhedral Dynamic Control](https://arxiv.org/abs/2612.37179) | 该论文研究市场机制迁移问题，提出了一个精确的有限时段反馈递归，将未来才会达到的迁移阈值向后传递以指导当前干预，证明联合控制比单一杠杆策略节省 k 倍成本，并给出顺序无关的迁移闭合判据以区分付费迁移者与自发迁移者。 |
| [^62] | [MAG: Unifying Retrieval, Reranking, and Search Planning through Shared Parameters](https://arxiv.org/abs/2612.37124) | 提出MAG框架，通过共享一个4B模型的全套参数来统一智能体RAG中的检索、重排序与搜索规划三个阶段（前四层用于检索、十二层用于过滤、全部32层用于重打分与规划），并发现查询中包含连接段落与问题的实体信息时，浅层重排序器可超越更深层的模型，同时借助浅层过滤机制将重排序时间缩短26%。 |
| [^63] | [SPOTCAP: Unified End-to-End Event Spotting and Captioning for Tennis Videos](https://arxiv.org/abs/2612.37121) | SPOTCAP是首个统一的端到端单一模型，能够直接从原生高帧率网球视频中同时完成帧级事件检测与回合级自然语言描述生成，无需解耦的外部流水线。 |
| [^64] | [When the Rule Is Clear but the Case Isn't: How User Claims Shape LLM Advice](https://arxiv.org/abs/2612.37107) | 用户只需一句“我符合资格”的声明，即使并未提供决定性事实，也能使五个大语言模型以“规则适用”为前提提供建议的比例从12%跃升至73%，且即便后续事实与声明相矛盾，这种影响依然存在，表明LLM的法规建议很容易被用户的声明所左右。 |
| [^65] | [CatPaw: an agentic system for computational catalysis through graph engineering](https://arxiv.org/abs/2612.37106) | CatPaw是一个自主多智能体系统，通过将催化研究组织为可执行的有向无环图并集成30个科学计算工具，实现了端到端自动化计算催化研究，并配套专家构建的CatBench基准验证了其能力。 |
| [^66] | [RayCode: Thinking with Rays for Zero-Shot Spatial Reasoning](https://arxiv.org/abs/2612.37097) | RayCode是一个无需训练的智能体，它将场景中的物体编码为各视点坐标系中的“光线”，让通用大语言模型通过调用校准的光线工具直接在查询参考系中计算方向、距离等空间关系，从而显著提升视频空间推理性能。 |
| [^67] | [ProMoA-VPO: Progressive Multi-Objective Alignment for Video Prompt Optimization](https://arxiv.org/abs/2612.37096) | 该论文提出ProMoA-VPO框架，通过渐进式多目标对齐重新设计SFT与偏好对齐两个阶段，解决了视频提示词优化中不同质量维度目标相互冲突以及单阶段对齐易引发奖励作弊的问题。 |
| [^68] | [The Limits of Benchmark-Based Capability Measurement](https://arxiv.org/abs/2612.37090) | 该论文揭示了基准测试分数的根本局限：分数相同的模型状态在不同测试条件下常表现不一致，因此基准分数无法精确恢复或预测模型的真实能力，基于基准的能力测量存在内在极限。 |
| [^69] | [Uncertainty and Decision Reliability in Meta-Analysis under Study Heterogeneity and Directional Bias](https://arxiv.org/abs/2612.37089) | 该论文通过分层高斯模拟在72种配置下系统比较六种Meta分析决策方法，量化揭示了研究间异质性与方向性偏差会显著降低区间覆盖率（如固定效应合并从74.32%降至60.38%），为证据综合中的统计决策可靠性提供了评估框架。 |
| [^70] | [Multigenerational dynamics of safety mechanism contamination in cross-border AI distillation](https://arxiv.org/abs/2612.37084) | 该论文通过统计力学与重整化群方法建立多代际蒸馏模型，揭示了跨境AI知识蒸馏中安全机制污染的演化规律以及能够抵御这种污染的条件。 |
| [^71] | [Open-Data Malaria Risk Estimation Without Surveillance Data: An End-to-End Pipeline and Validation Framework for Data-Scarce Settings, Applied to Liberia](https://arxiv.org/abs/2612.37074) | 该研究构建了首个针对缺乏监测数据的利比里亚的县级疟疾风险估计机器学习端到端开放数据流程，并提出了在无地面真值条件下的验证框架。 |
| [^72] | [Context in Periods, Not Steps: Training-Free Detrending for Zero-Shot Foundation Models in Solar and Load Forecasting](https://arxiv.org/abs/2612.37067) | 该论文通过周期计数论证指出零样本预测的上下文应按周期数而非步数计量，解释了基础模型在周期性能源信号上精度参差的原因，并据此为太阳能与负荷冷启动预测提供了无训练去趋势工具。 |
| [^73] | [What One Binding Profile Can and Cannot Tell Us](https://arxiv.org/abs/2612.37060) | 论文证明在单一资源竞争结合模型中，一条结合谱只能识别相对亲和力而无法确定资源尺度，并刻画了所有相容的干预响应集合，给出了可通过标量求根精确计算、且具备有限样本置信覆盖的紧致边际界。 |
| [^74] | [Conformal Prediction for Time-Series Forecasting: A Large-Scale Empirical Study](https://arxiv.org/abs/2612.37053) | 该论文开展了首个针对时间序列保形预测方法的大规模实证研究，在统一协议下比较了66种配置在158个公开数据集共50,143条序列上的表现，并提出了新指标rcWIS以实现公平评估。 |
| [^75] | [SplatAdam: Zero-Drift Sparse Optimization for Large-Scale Gaussian Splatting](https://arxiv.org/abs/2612.37051) | SplatAdam通过将几何参数表示为未来梯度消失时趋近的平衡值，消除了Adam动量导致的零梯度漂移，实现了大规模高斯泼溅的稀疏优化，在保持渲染质量的同时将训练时间缩短约18%。 |
| [^76] | [MobiCLI: Benchmarking CLI and Hybrid GUI-CLI Interaction for Mobile Agents](https://arxiv.org/abs/2612.37049) | 该论文提出首个评估移动设备上CLI及GUI-CLI混合交互的基准测试MobiCLI，发现CLI访问能显著提升通用模型的成功率与效率，而现有手机智能体在混合交互模式下表现仍然有限。 |
| [^77] | [Weighing the scales: Language models as judges of regulatory impact assessments](https://arxiv.org/abs/2612.37043) | 研究发现语言模型在评判监管影响评估时彼此一致性高于与人工基准的一致性，且人工评判者之间也存在分歧，因此人工参考基准的选择与公开应成为自动化评估治理的核心。 |
| [^78] | [Preference-Optimised Music Mastering under Degradation Chains](https://arxiv.org/abs/2612.37037) | 该论文提出PRISM模型，在平均含4.8种、最多八种退化的真实退化链上训练指令条件整流流以实现联合音乐母带处理与修复，并通过单轮离线偏好优化（按预测制作质量与mel-SSIM排序模型自身样本）进一步提升制作质量。 |
| [^79] | [One Label to Identify, Not to Supervise: Escaping Majority Lock-in in Label-Free Self-Improvement](https://arxiv.org/abs/2612.37014) | DTR方法将单个标签用于“识别”正确的解题程序而非直接监督，从而把一个标签转化为所有问题的真值奖励，使模型摆脱自我一致性奖励锁定的系统性错误，在全部14个模型-任务组合上均成功纠错并达到0.97以上准确率。 |
| [^80] | [TriTaP-Bench: Loss Alignment and Cross-Country Generalisation in Effective Tax Rate ForecastingTriTaP-Bench: Loss Alignment and Cross-Country Generalisation in Effective Tax Rate Forecasting](https://arxiv.org/abs/2612.37012) | 该论文提出 TriTaP-Bench 基准，系统评估训练损失选择与国家因素对下一年有效税率预测模型选择的影响，发现绝对误差损失训练显著提升传统模型性能，且表格基础模型 TabPFN 在多数评估场景中优于最佳调优模型。 |
| [^81] | [Bias-Optimal Neural Universal Search With Large Language Models](https://arxiv.org/abs/2612.37003) | 本文提出BONUS——面向大语言模型的偏差最优神经通用搜索，用LLM对典型人类编写程序的强先验倾向取代以往的低偏差最大熵分布，从而在保持通用搜索渐近最优性的同时大幅提升搜索效率。 |
| [^82] | [The Reliability Horizon: A Temporal Stress Test for Forecast Recalibration](https://arxiv.org/abs/2612.37000) | 该论文提出“可靠性地平线”部署协议，要求校准增益通过跨提前期平衡审计、效用护栏和独立时间验证三项检验，从而识别出真正可在部署后长期有效的预测再校准（如Polymarket与Metaculus的稳定校准、Kalshi需重新校准），并阻止语言模型预测器中回顾性有效但前瞻性不可靠的微小增益上线。 |
| [^83] | [GUST: Graph-Guided Continual Adaptation of Weather and Climate Foundation Models](https://arxiv.org/abs/2612.36999) | 提出GUST方法，将已学知识存储在冻结的低秩适配器中并通过图引导的选择性更新组合，实现天气与气候基础模型在变量、区域和气候预估等顺序任务上的持续适应，有效缓解灾难性遗忘。 |
| [^84] | [NeuraTensor: Binary Spikes as the Input of a Selective State-Space Layer, and the Cost of a Narrow Surrogate Gradient](https://arxiv.org/abs/2612.36984) | 该论文提出了开源库 NeuraTensor，将泄漏积分发放神经元的二值脉冲作为选择性状态空间层的唯一输入，并通过 84 种神经元层变体的实验证明，脉冲模型的性能差距主要源于过窄的代理梯度和统一的慢衰减初始设置，而非二值脉冲接口本身。 |
| [^85] | [Ossa: A compact vision-language model trained on 2.36 million question-answer pairs for musculoskeletal radiograph interpretation](https://arxiv.org/abs/2612.36975) | 研究者通过整合医院报告、公开标签、文献插图和CT投影构建了236万条问答对数据集，训练出40亿参数的紧凑型视觉-语言模型Ossa，实现了跨九个身体部位、多任务的肌骨放射影像解读，性能全面超越规模大数十倍的开源模型。 |
| [^86] | [FinLean: Towards Autonomous Discovery and Formal Verification of Financial Theories](https://arxiv.org/abs/2612.36966) | FinLean是一个在Lean定理证明器中自主发现并形式化验证金融论断成立条件的框架，通过显式建模信息、支付日期和交易约束，使自动定理证明器能够区分相互竞争的市场解释并验证金融理论推导。 |
| [^87] | [Who Thinks What About Whom? Recursive Mental Models of Other Agents in Human-Agent Interaction](https://arxiv.org/abs/2612.36963) | 该论文提出当AI被设计并感知为社会性智能体时，心理模型研究需要超越传统的“系统如何运作”框架，引入包含机制模型（M0）、配置模型（C）、智能体心智模型（M1）、智能体对用户心智的模型（M2）以及智能体之间相互信念的模型（R）的递归层级结构，以刻画用户对多智能体之间嵌套想法的理解。 |
| [^88] | [Certifying Physics-Informed Surrogates for PDE-Constrained Optimization](https://arxiv.org/abs/2612.36920) | 该论文提出SA-CPITR方法，利用后验误差主值在线认证学习型PDE代理模型的状态与梯度误差，并以此控制信赖域的接受与终止，从而在偏微分方程约束优化中保证每一步的目标函数下降而无需评估真实目标。 |
| [^89] | [Learning to Surpass: Training Tool-Using Agents with Anchored Feedback](https://arxiv.org/abs/2612.36912) | 该论文提出“锚定比较反馈”训练方法，让工具使用智能体在满足硬约束的前提下通过比较式LLM裁判超越参考计划而非模仿它，在TripTailor旅行规划基准上将最终成功率从模仿学习的43.7%大幅提升至80.1%。 |
| [^90] | [KV Revisit --- Write Less, Reuse More on Multi-User Ascend Appliances](https://arxiv.org/abs/2612.36911) | 提出会话感知的写入准入策略KV Revisit，根据会话上次暂停期间观察到的提示块数量决定KV缓存写入准入，大幅减少DRAM写入与预填充计算，显著降低多用户昇腾设备上LLM推理的首token延迟。 |
| [^91] | [DepthQuant: Depth Error Propagation for Mixed-Precision Bit Allocation](https://arxiv.org/abs/2612.36908) | DepthQuant提出了一种以深度误差传播为信号的混合精度量化方法，通过衡量精度变化对更深层及最终模型输出的影响来分配比特预算，克服了传统单层方法忽略深层信息的局限。 |
| [^92] | [HighwayRAG: Compiling Entity-Mediated Walks into a Passage Graph for Millisecond Multi-Hop Retrieval](https://arxiv.org/abs/2612.36907) | HighwayRAG通过离线将实体介导的PPR游走预编译为加权段落图，避免了在线迭代计算，实现了毫秒级的高效多跳检索。 |
| [^93] | [Evaluating Any-to-Any Instruction Following with Omni-modal Instruction](https://arxiv.org/abs/2612.36905) | 该论文提出了OMNI-INSTRUCT基准，通过跨文本、图像和音频的多样化模态组合评估任意到任意模型的指令遵循能力，揭示出路由失败是性能下降的主要原因，且即使路由正确模型在全模态指令下仍表现脆弱。 |
| [^94] | [HikmaProf: Design and Evaluation of an Integrated Generative AI Framework for Automated Multimodal Educational Content Generation](https://arxiv.org/abs/2612.36904) | HikmaProf是一个端到端的生成式AI平台，首次将幻灯片、视频讲座、播客、互动测评及AI导师等多种教学内容的自动生成整合到统一工作流中，实现学术文档到课堂材料的全流程自动化转换。 |
| [^95] | [Beyond Initial Skills: Contrast-Guided Skill Evolution for Robust Learning in LLM Agents](https://arxiv.org/abs/2612.36903) | 提出对比引导的技能演化框架Skill-CoE，通过探索多种可替代的技能更新方向并利用其互补优势，使LLM智能体的技能演化摆脱对初始技能质量的依赖，实现稳健的持续学习。 |
| [^96] | [AvatarSR: One-Step DiT for Real-Time Real-World Video Super-Resolution of Audio-Driven Talking Heads](https://arxiv.org/abs/2612.36901) | 提出了AvatarSR，一种基于单步扩散模型的流式视频修复框架，可实时增强音频驱动说话人头像视频的分辨率，无需人脸检测、面部裁剪或图像合成即可有效恢复嘴唇和牙齿区域的精细细节。 |
| [^97] | [WorkX: A Privacy-first and Cost-efficient AI Assistant](https://arxiv.org/abs/2612.36899) | WorkX是一个隐私优先、高性价比的桌面AI智能体，它根据任务推理复杂度动态选择设备端或云端模型协同工作，并通过共享执行历史实现跨模型切换的增量上下文更新，让用户能够实时掌控和引导任务进程。 |
| [^98] | [A Quantitative Strategic Logic for Reasoning about Bias in Probabilistic Multiagent Systems](https://arxiv.org/abs/2612.36864) | 该论文提出了一个在策略性与概率性行为下对多智能体系统偏差进行定量推理的框架，通过引入偏差感知随机多智能体系统、一族偏差程度度量以及定量策略时序逻辑qBATL，不仅能量化偏差的大小，还能识别哪些智能体联盟可以造成或防止偏差。 |
| [^99] | [Language Models Weigh Reasons: Mechanistic Evidence of Moral Competence](https://arxiv.org/abs/2612.36859) | 该研究通过构建千余个规范性概念库并追踪模型内部的线性表征，首次提供了机制层面的证据，表明语言模型在道德推理中真正将价值观、义务、美德等概念作为理由进行权衡，且这种权衡因果性地决定其道德选择。 |
| [^100] | [Know-Surgery: An Agent-Ready Workbench for Knowledge Injection, Editing, and Unlearning in LLMs and VLMs](https://arxiv.org/abs/2612.36849) | 该论文提出 Know-Surgery，一个面向智能体的统一工作台，将大语言模型与视觉-语言模型的知识注入、编辑和遗忘整合在一起，通过模块化接口、执行前兼容性检查、GUI 和 19 个可复用智能体技能，支持可审计、可复用和可扩展的知识更新实验。 |
| [^101] | [When Geographic Priors Become Bias: Causal Steering in Remote-Sensing VLMs](https://arxiv.org/abs/2612.36839) | 该研究通过像素相同的地理反事实发现，遥感视觉语言模型会因地理位置线索而在完全相同的影像上产生缺乏依据的偏见性预测，并利用激活修补技术识别出因果介导这些偏见的Transformer表示，进而构建偏置加权转向方向在推理时进行干预以纠正偏见。 |
| [^102] | [Long-Term Memory as a Database Workload: Foundations, Systems, and Research Frontiers](https://arxiv.org/abs/2612.36815) | 本教程提出将AI智能体的长期记忆视为数据库工作负载，利用知识图谱、多模型、时空、概率和流五种数据库范式来解决长期记忆在巩固、索引、更新、压缩、遗忘和检索方面的六大管理挑战，并通过两个演示系统展示多语言持久化数据库系统的实现。 |
| [^103] | [InsightLeak: Shared Reasoning Traces Reveal Private Tasks in Multi-Agent Federation](https://arxiv.org/abs/2612.36803) | 该论文发现多智能体联邦中共享的推理轨迹虽文本重合度极低，却能通过少量“源锚点”（常数与罕见词）暴露私有任务，并提出一种无需额外模型调用的轻量级客户端过滤器，在上传前移除这些锚点以大幅降低泄露风险。 |
| [^104] | [Evaluating Scientific Agents Under Limited Numerical Evidence: From Reporting Contracts to Task-Specific Action Gates](https://arxiv.org/abs/2612.36802) | 该论文提出了一个形式化的三层评估协议，通过解耦可见区间构建、三类声明报告与任务特定行动门控，在有限数值证据下防止科学智能体做出确信的虚假断言，同时保留足以支持下游决策的有效估计。 |
| [^105] | [MAGOS: An Autonomous Megakernel Agent for Jointly Optimizing Task Graphs, Operators, and Schedules](https://arxiv.org/abs/2612.36795) | MAGOS 是一个自主智能体，通过联合优化 megakernel 的任务图、算子实现与工作者调度，在三种 GPU 架构的 60 种配置上实现了 1.02 倍至 1.45 倍的解码阶段加速。 |
| [^106] | [A Lesson Is a Hypothesis: Gated Counterfactual Memory for Co-Evolving LLM Game Agents](https://arxiv.org/abs/2612.36782) | 本文提出DCB记忆机制，通过反事实重模拟将LLM游戏智能体的反思建立在程序执行之上，并以门控方式验证每条经验相对于代码重写的增量价值，从而过滤误导性建议、提升共同进化搜索性能。 |
| [^107] | [Do LLMs Fail for the Same Reason? Diagnosing Reasoning Weaknesses Through Physics](https://arxiv.org/abs/2612.36769) | 论文提出PACE框架，利用物理学构建针对特定推理错误的科学验证探针来审计大语言模型的失败，发现错误在重复评估中的复现率仅56.4%，揭示了LLM推理失败的不稳定性和错误诊断的复杂性。 |
| [^108] | [Certified Directional Re-Screening for Real-Time Planning With Learned World Models](https://arxiv.org/abs/2612.36767) | 该论文提出认证式方向性重筛选方法，通过将轨迹代价分解为平滑项与单调障碍项并利用每周期一次的轨迹敏感度构建确定性下界证书，使基于学习世界模型的采样式模型预测控制能够在不改变决策的前提下安全丢弃被剪枝的候选，同时证明基于范数的触发器在高维安全边界附近不可靠。 |
| [^109] | [HA-WAM: Hierarchical and Asymmetric Representation Supervision for V-JEPA World-Action Models](https://arxiv.org/abs/2612.36753) | 提出 HA-WAM，依据“重建式教师适合浅层、判别式教师适合深层”的分层监督原则和“全局相机与近距离相机适配不同教师”的不对称监督原则，利用冻结的 VAE 与 DINO 教师为原生 V-JEPA 世界-动作模型补充互补视觉信息。 |
| [^110] | [Measuring and Improving Sparse Autoencoder Monosemanticity](https://arxiv.org/abs/2612.36745) | 该论文提出了一种简单有效的方法来度量稀疏自编码器特征的单语义性，并据此改进SAE的训练，使其学到的特征更加单语义、更可解释。 |
| [^111] | [Experts, Generalists, or Distillation? Reinforcement Learning Post-Training Recipes for Planning](https://arxiv.org/abs/2612.36734) | 本文基于开放权重模型开展实证研究，系统考察专家模型、通才模型与蒸馏等不同强化学习后训练配方对大语言模型规划能力提升的作用。 |
| [^112] | [NeuroVQA: Brain-Inspired Multimodal Proof Magnification for Knowledge-Based Visual Question Answering](https://arxiv.org/abs/2612.36725) | NeuroVQA是一种无需训练的推理方法，它受皮层放大现象启发，利用冻结MLLM中不同模态注意力峰值所在的特定深度层，标记关键文本句子并自适应放大与查询相关的图像区域，从而在基于知识的视觉问答任务上取得一致提升。 |
| [^113] | [Spatio-Temporal GraphSAGE Framework for Generalizable Power Grid Representations](https://arxiv.org/abs/2612.36724) | 提出了一种异构时空GraphSAGE框架，通过融合时间行为、物理属性和网络上下文来学习电网元素的通用表示，在多任务上达到与专用基线相当的性能，并实现了对未见电网的零样本迁移。 |
| [^114] | [CS-OPD: On-Policy Distillation with Calibrated Set Supervision](https://arxiv.org/abs/2612.36722) | CS-OPD将在策略蒸馏中的负反馈重新表述为校准集合监督，通过自适应匹配学生局部分数尺度并集中强化支撑不足的教师候选动作，实现有向概率重分配，兼顾条件拟合与任务准确率。 |
| [^115] | [Removing Shortcuts Is Not Enough: Auditing Graph Reasoning](https://arxiv.org/abs/2612.36721) | 该论文通过审计受控链式跟随任务发现，即使消除了计数捷径线索并加入辅助边监督，模型准确率仍随推理距离增加而从接近100%骤降至24-32%，表明仅去除捷径不足以保证真正的图推理能力，基准准确率可能夸大模型的真实推理水平。 |
| [^116] | [Rethinking Directional Constraints in Continual Learning through Spectral Capacity](https://arxiv.org/abs/2612.36720) | 本文揭示了对立的方向约束持续学习方法之所以有效源于共同的谱效应，并证明仅通过LoRA秩等简单调度控制更新谱容量（谱能量与有效秩）即可匹配甚至超越原有方向约束方法的性能。 |
| [^117] | [Anchor Collapse: Overfit Regressors Make Generative Downscaling Overconfident](https://arxiv.org/abs/2612.36719) | 论文揭示了两阶段生成式降尺度中的“锚点坍缩”失败模式——当训练数据稀缺时，过拟合回归器的锚点会使扩散生成器坍缩到锚点上并产生严重过度自信的集合预报，同时提出了基于回归器训练/留出误差比的低成本诊断方法以及交叉拟合锚定的修复方案。 |
| [^118] | [How Quiet is an Ant Pissing on Cotton? Metaphor, Creativity and Semantic Emergence in J-Space](https://arxiv.org/abs/2612.36712) | 本文首次将大语言模型中的J-空间潜在工作空间作为研究平台，证明为理解大语言模型内部计算而开发的可解释性工具可用于分析文学隐喻，从而揭示隐喻的语义涌现特性并提出新的度量方法。 |
| [^119] | [UniColorEdit: Unified Image Color Editing with Task-Routed Experts and Color-Aware Policy Optimization](https://arxiv.org/abs/2612.36704) | 提出统一图像色彩编辑框架UniColorEdit，通过任务路由专家（TRE）在共享DiT上实现指令色彩修饰与参考色彩迁移的跨任务知识共享并缓解干扰，并引入色彩感知的组相对策略优化扩展以提升编辑质量。 |
| [^120] | [GubRAG: Graph-Unified Bridge for Retrieval-Augmented Generation in Process Industry Settings](https://arxiv.org/abs/2612.36676) | GubRAG提出了一种将领域知识图谱与RAG相融合的分层检索架构，有效解决了流程工业中设备层级、资产连接等结构化知识查询难题，在专家验证的基准上达到91.7%的准确率。 |
| [^121] | [ProCon: Visualizing Argument-Based Group Preferences for Decision Support](https://arxiv.org/abs/2612.36672) | 本文提出了ProCon交互式系统，通过分析利益相关者的自由文本论点来建模、可视化和解释群体偏好结构，帮助决策者洞察相似立场背后不同的潜在关切，从而更好地调整提案以满足多样化偏好。 |
| [^122] | [Right Tool for the Right Task: Detecting Emotive Deepfakes using Emotive Features](https://arxiv.org/abs/2612.36670) | 该论文提出一种轻量级融合架构，将自监督学习语音表征与情感嵌入相结合，仅在冻结编码器上训练融合层和分类头，即可有效检测带有情感表达的语音深度伪造。 |
| [^123] | [CoverKG: Coverage and Compactness Dual Rewards for Knowledge Graph Extraction](https://arxiv.org/abs/2612.36662) | CoverKG提出“覆盖率+紧凑度”双奖励机制，在图谱构建阶段用强化学习直接优化大模型知识图谱抽取器，兼顾语义覆盖与去冗余，从而提升检索增强生成的检索质量与存储效率。 |
| [^124] | [Network System Forecasting Despite Topology Perturbation](https://arxiv.org/abs/2612.36648) | 该论文研究了拓扑存在随机扰动时网络上动力系统的可预测性，针对支撑在低维子空间上的动力学，在大网络极限下针对伯努利和高斯边扰动识别出三种可预测性区域，为拓扑不完全已知的网络状态预测提供了理论依据。 |
| [^125] | [Open-World 4D Visual Grounding in Dynamic Point Cloud Sequences](https://arxiv.org/abs/2612.36647) | 该论文提出了4D视觉定位这一新任务以及OVG4D框架，通过两阶段范式在动态点云序列中定位语言描述的目标，解决了动态物体遮挡、相似外观干扰和开放世界泛化三大挑战。 |
| [^126] | [Flattened or Caricatured? Grounding LLM Social Simulators in Cross-Event Behavioral Habitus](https://arxiv.org/abs/2612.36631) | 提出HabitusSim方法，从历史事件中学习每位用户持久的行为惯习并以软标记形式注入LLM智能体，从而准确模拟真实谣言事件中群体质疑度滚雪球式的演化动态，在全部七项群体指标上超越现有模拟器。 |
| [^127] | [DeltaMap: Learning Node-Level Decisions from Physical Feedback with Selective Tree Search for Technology Mapping](https://arxiv.org/abs/2612.36630) | DeltaMap通过选择性树搜索仅重新审视一小部分关键AIG节点的切割-单元决策，并利用布局物理反馈学习替代方案，在极有限的布局评估下显著改善布局线长。 |
| [^128] | [Context, Not Craft: Situational Context Outweighs Prompting Techniques in LLM Decision Support](https://arxiv.org/abs/2612.36623) | 在LLM辅助管理决策中，添加情境背景信息对决策质量的提升效果远超提示技术（如思维链）和模型选择，说明“提供充分上下文”比“精雕提示技巧”更关键。 |
| [^129] | [Is Optimal Status Enough? Incremental Polyhedral Diagnostics for Optimization Modeling with LLMs](https://arxiv.org/abs/2612.36606) | 论文提出OR-Kernel——一个无需训练的诊断内核，将LLM优化建模的错误诊断从文本审查转移到多面体结构层面，通过增量式推入/弹出栈和标准求解器查询（LP切割余量、极射线、不可约不一致子系统）实现局部修复，解决了求解器对错误模型返回虚假“最优”状态且现有方法无法定位错误约束的问题。 |
| [^130] | [BBM: Brain-Body Models for Real-Time Embodied Intelligence](https://arxiv.org/abs/2612.36600) | 提出脑-体模型（BBM），按物理时间尺度将云端大脑与边缘身体分离，通过时间戳全双工事件流上的时钟驱动“小脑”解码器对动作集合建模分布，实现实时具身智能。 |
| [^131] | [OmniZPD: Token Compression via Policy Optimization and Self-Distillation for Omni-Modal Reasoning](https://arxiv.org/abs/2612.36580) | 提出OmniZPD框架，在冻结主干的前提下，通过策略优化与自蒸馏反馈训练一个统一的音视频令牌选择器，实现确定性令牌剪枝并能灵活适应不同压缩预算，同时保证压缩前后推理结果的一致性。 |
| [^132] | [Why Can More Uncertain Language Models Generate Less Diverse Outputs?](https://arxiv.org/abs/2612.36575) | 提高模型不确定性（token熵）并不保证生成更多样化的输出，因为局部随机性不等于全局多样性——当有效记忆受限时长程相关性减弱，导致跨响应的词频方差反而降低。 |
| [^133] | [BandRank: Interval-Anchored ListMLE for Threshold-Transferable Pointwise Reranking](https://arxiv.org/abs/2612.36574) | BandRank提出了一种区间锚定的ListMLE训练框架，通过在查询共享分数带上施加双侧softplus惩罚，使逐点重排器兼具查询内排序能力与跨查询一致的分数尺度，从而实现可靠的全局阈值迁移。 |
| [^134] | [Certified Private Task Adaptation for Trustworthy AI: A Model-Agnostic Framework](https://arxiv.org/abs/2612.36569) | 该论文提出了一种模型无关的差分隐私框架，可在访问受保护数据之前就对任务自适应所能实现的最大风险降低给出可认证的界，并通过纯中心差分隐私与纯本地差分隐私保障统计量、预测器、风险界及训练决策发布的隐私安全。 |
| [^135] | [CIPS: Correct-Incorrect Prefix Score as a Baseline for RL with Verifiable Rewards](https://arxiv.org/abs/2612.36549) | 提出CIPS（正确-错误前缀分数）方法，以同一组内错误答案的似然作为对照来衡量前缀的真实推理进展，从而为可验证奖励强化学习提供更精准的信用分配信号。 |
| [^136] | [Avoidance of appearance-related responses and reduced response diversity in silicon sampling: A comparison of three large language models with Japanese university students](https://arxiv.org/abs/2612.36546) | 该研究比较三种大语言模型与246名日本大学生的调查回答，发现LLM在硅基采样中倾向于回避与外貌相关的选项且回答多样性低于人类，而基于提示词的干预难以使其恢复与人类一致的回答分布。 |
| [^137] | [Overview of the FinReason Cup 2026 Task 1: Verifiable Financial Chain Reasoning](https://arxiv.org/abs/2612.36543) | 本文介绍了 FinReason Cup 2026 任务一（可验证金融链式推理）的评测，基于涵盖 12 个领域 58 个主题的 FinChain 模板化问题数据集对 27 个参赛系统进行评估，结果显示最终答案中位得分高达 99.23%，但分步评分揭示了最终答案正确时仍存在的推理错误。 |
| [^138] | [Ambiguity Is Not Difficulty: Benchmarking Ambiguous Natural-Language-to-LTL Translation](https://arxiv.org/abs/2612.36541) | 该论文提出了一个包含97条歧义需求、294个评审投票解读及Spot验证无歧义改写的基准测试，证明基于自一致性的翻译分歧无法可靠区分歧义与困难，并将歧义识别与翻译能力解耦评估，发现现有模型虽能准确翻译明确需求，却无法穷尽歧义需求的所有解读。 |
| [^139] | [CueDuet: Distilling What to Say and How to Speak for Paralinguistic-Aware Spoken Dialogue](https://arxiv.org/abs/2612.36528) | CueDuet是一个双流在线策略蒸馏框架，通过教师在线索感知与线索无关视角下的预测分歧来监督文本内容适配，并用表达性语音教师指导声音风格，使语音对话模型同时学会“说什么”和“怎么说”。 |
| [^140] | [Behavior-Aligned Causal Transformer for Real-Time Neural Population Decoding](https://arxiv.org/abs/2612.36515) | 提出行为对齐因果Transformer（BACT），将因果Transformer的长程时间建模能力与显式准备性初始状态编码相结合，并通过因果一阶速度差分惩罚提升速度解码精度，实现了更优的实时神经群体解码。 |
| [^141] | [HingeTrace: Learning Transferable 3D Motion Guidance for Articulated Object Manipulation](https://arxiv.org/abs/2612.36514) | 提出HingeTrace分层框架，以3D部件关键点轨迹作为运动引导，将视觉-语言模型的语义知识迁移至铰接物体操作，并配合HingeForge真实到仿真流水线在无需机器人动作标注的情况下生成多样化观测与精确3D运动标签。 |
| [^142] | [Entropy Signatures of Adversarial Suffixes for Indirect Prompt Injection in Tool-Using LLM Agents](https://arxiv.org/abs/2612.36512) | 该论文提出将预测熵变点监测器CPD Online作为行动前筛查手段，与困惑度过滤器互补，可在无需拟合检测器权重的情况下检测工具使用型LLM智能体中规避困惑度防御的流畅对抗后缀注入攻击，在相同5%误报约束下将召回率提升21至30个百分点。 |
| [^143] | [OPAL: Opponent-Aware Planning with Beliefs over Hidden Preferences for LLM Agents under Incomplete Information](https://arxiv.org/abs/2612.36504) | 该论文提出OPAL框架，通过在规划过程中显式维护关于对手隐藏偏好的信念并充分利用剩余不确定性进行动作选择，显著提升了LLM智能体在谈判、拍卖等不完全信息交互场景下的决策性能。 |
| [^144] | [Are You an Agent? MAC-Layer Detection of LLM-Agent Traffic with O-RAN dApps](https://arxiv.org/abs/2612.36490) | 该论文提出利用O-RAN dApps在MAC层逐PDU检测LLM智能体流量：通过自定义E3服务模型将每个MAC PDU记录从gNB流式导出，即使流量完全加密，也能凭借智能体推理循环的毫秒级节奏特征识别这类流量，从而支持差异化的RAN处理策略。 |
| [^145] | [Counterfactual Sparse Matching for Shift-Robust Retrieval in Camera Networks](https://arxiv.org/abs/2612.36485) | 提出CoMPASS重排序器，通过“环境孪生/事件孪生”成对干预训练、原型路由的稀疏支持以及带延迟机制的干预边际，使相机网络检索能够区分事件变化与环境变化，实现对光照、相机、传感器等偏移的鲁棒检索与警报决策。 |
| [^146] | [ExecDroid: A State-Aware Compilation and Execution Framework for Efficient Mobile Automation](https://arxiv.org/abs/2612.36465) | ExecDroid提出一种端云协同框架，将交互轨迹编译为带有结构化控制流和状态约束的可重用智能体执行程序（AEP），实现无需反复在线MLLM推理的状态感知闭环设备端执行，大幅提升移动自动化效率。 |
| [^147] | [FlashRobo: Your VLM is a Robot Policy via Real-Time Reasoning](https://arxiv.org/abs/2612.36461) | FlashRobo通过高效推理后训练、专用草稿模型多token预测和双GPU解码megakernel三个组件，使开放VLM机器人策略实现近实时推理与行动，大幅降低推理延迟的同时提升了任务成功率。 |
| [^148] | [PIVOT: Reference-Calibrated Progress from Vision-Language-Action Representations](https://arxiv.org/abs/2612.36440) | PIVOT利用冻结的视觉-语言-动作（VLA）表征并结合单次成功示范，无需训练额外奖励模型即可构建细粒度的机器人操作任务进度反馈，有效区分视觉相似但进度不同的状态。 |
| [^149] | [UAMCoord: Spatiotemporal Reinforcement Learning for On-Demand Network-Level eVTOL Service Scheduling](https://arxiv.org/abs/2612.36439) | 提出UAMCoord——一种结构感知的时空强化学习框架，通过OD对齐的异构状态表示、选择性状态空间建模与动作掩码，将网络级eVTOL派遣建模为受约束的跨期调度问题，实现即时服务与未来网络运力的联合优化。 |
| [^150] | [State-Readout Decoupling for Latent World Models](https://arxiv.org/abs/2612.36436) | 本文提出状态-读出解耦（SRD），将潜在世界模型的展开预测对象从递归潜在预测链改为时域级隐藏状态轨迹，使未来潜在状态仅作为读出结果而不再作为后续转移的输入，从而避免预测误差在递归转移中累积传播。 |
| [^151] | [Decision Robustness under Imperfect Evidence in Neuro-Symbolic Clinical Systems](https://arxiv.org/abs/2612.36429) | 该论文提出了经过形式化验证的Rust框架MedRust，用于审计神经符号临床系统在不完善证据下的决策稳健性，发现了22个传统重放测试无法暴露的证据处理与规则实现缺陷。 |
| [^152] | [Does One Prompt Represent a Physical Scenario? Physics Evaluation through Prompt Sets](https://arxiv.org/abs/2612.36424) | 该论文揭示现有物理评估基准用单一提示词表示场景导致评估结果对措辞高度敏感（仅重写提示词就会改变超过三分之一的得分、13.3%的通过判定以及大多数模型的排名），并提出用语义等价的提示词集合替代单一提示词以实现更鲁棒的视频生成模型物理评估。 |
| [^153] | [EvolveSPI: A Self-Recursive Multi-Agent Framework for Social Proactive Intelligence in Embodied Agents](https://arxiv.org/abs/2612.36417) | 提出了EvolveSPI——首个基于递归自我改进的多智能体框架，通过多轮社会经验积累与专用RSI调节机制对社会规范形成和检索的调控，使具身智能体获得社会主动智能。 |
| [^154] | [DualLog: Dual View Log Envelope Features for Multimodal EEG-EMG Classification](https://arxiv.org/abs/2612.36401) | DualLog通过基于经过时间和活动进程的双视角对数包络特征来描述信号振幅随时间的变化，在字母书写的脑电单独分类任务中取得了最高的平均准确率。 |
| [^155] | [CR-PFN: In-Context Prediction of Cumulative Incidence under Competing Risks](https://arxiv.org/abs/2612.36398) | CR-PFN是一种仅用合成数据训练的先验数据拟合网络，通过上下文学习在竞争风险场景下一次前向传播即可预测2至6种原因的累积发病率函数，其预测精度超越了原因特定Cox回归和逐原因应用的SurvivalPFN。 |
| [^156] | [Decision Model for Automatic Short Answer Grading](https://arxiv.org/abs/2612.36396) | 决策模型Jev以约十分之一的延迟（约20毫秒）达到与前沿大语言模型相当的评分准确率，结合原子化且明确的评分标准设计，可实现快速、低成本、可扩展的自动简答题评分。 |
| [^157] | [Firefly: Multiplier-Free Spiking State-Space Models for Bit-Exact Parallel On-Device Deployment](https://arxiv.org/abs/2612.36394) | Firefly提出了一个完全无乘法器的脉冲驱动状态空间模型，在真实神经形态芯片上实现了位精确的并行整数端侧部署，且无需重新训练即可达到与使用乘法的int8版本几乎相同的精度。 |
| [^158] | [ForceDuplex: Full-Duplex Force-Aware Robot Agents that Listen, Feel and Revise While Acting](https://arxiv.org/abs/2612.36391) | ForceDuplex 提出了一种全双工力感知机器人智能体框架，通过语义-物理契约、生成中的交错机制和力门控动作选择，使机器人在运动和接触过程中能实时接收新指令、感知力反馈并动态修订目标。 |
| [^159] | [Chip Design by Conversation: A 125 mm^2 NPU Array from RTL to Layout](https://arxiv.org/abs/2612.36377) | 一名没有芯片设计背景的人仅通过与LLM对话和开源工具，完成了包含262,144个MAC的125 mm² NPU阵列芯片从RTL到GDSII版图的完整实现，其中时序收敛修复比设计生成更为困难。 |
| [^160] | [What Do Linear Deception Probes Actually~Detect?](https://arxiv.org/abs/2612.36358) | 该论文发现广泛使用的线性欺骗探针实际检测的是指令诱发的“人格状态”而非模型输出的真实性，并提出了一种固定指令框架、对比真假后续回答的匹配差异构建方法，以更准确地检测欺骗行为。 |
| [^161] | [Does GPT-6.3 Astra End the Era of Task-Specific Models in Medical Imaging? An Empirical Study Across Multiple Tasks and Datasets](https://arxiv.org/abs/2612.36356) | 本文通过覆盖 19 个公开数据集与一个私有临床队列、横跨问答、报告生成、分类和分割四类任务的大规模实证研究发现，未经任务微调的 GPT-6.3 Astra 已能媲美甚至超越 41 个专用医学模型，预示医学影像任务专用模型的时代或将终结。 |
| [^162] | [SPARK: From foundation-model representations to controllable feedback for creative ideation](https://arxiv.org/abs/2612.36348) | SPARK框架无需微调，就能把冻结基础模型的内部表征转化为适应用户已有想法的可控创意提示，在替代用途任务中可有效预测并引导人类创意的独创性。 |
| [^163] | [Sound Follows Contact: Streaming Audio-Visual Generation with Contact-Aware State Grounding](https://arxiv.org/abs/2612.36346) | 论文提出Tora-live框架，通过在线维护接触感知的混合状态（物体运动学+显式接触相位变量）来抑制流式音视频生成中的“接触相位漂移”，使声音事件与刚体物理接触精确对齐。 |
| [^164] | [How Much of Agent-Benchmark Progress Is Certifiable?](https://arxiv.org/abs/2612.36344) | 该论文提出以比特为单位量化智能体基准测试中的选择代价，推导出可认证最小提升的精确公式（乘积 e 值可达到该极限），并应用于 SWE-bench Verified：新任务提升的符号可在 369 比特选择下得到认证，但新环境提升的认证代价要高得多。 |
| [^165] | [One Score for All: Robust OOD Detection across Pretrained Classifiers](https://arxiv.org/abs/2612.36340) | 提出ONE方法，利用预训练类别信息统一组合logits与归一化特征空间高斯拟合的检测证据，并通过向分类器先验收缩经验类中心来稳健估计特征参考，从而在更换预训练分类器和小样本校准预算下都保持稳定的分布外检测性能。 |
| [^166] | [RidgeSteer: Ridge-Regularized Activation Steering for Large Language Models](https://arxiv.org/abs/2612.36331) | 提出RidgeSteer，一种岭回归正则化的激活导向方法，通过闭式解的导向矩阵在行为收益与失真之间实现自动平衡，并证明AlphaSteer是其退化极限，在多个越狱防御基准上表现优异。 |
| [^167] | [Auditable Metric-Blind 3D Program Repair: Evaluator Leakage and Abstention Fragility under Group-Relative RL](https://arxiv.org/abs/2612.36324) | 提出可审计的度量盲协议以防止三维程序修复中参考度量信息泄露，并通过反事实度量交换契约测试验证，实现90/100的缺陷修复率，同时揭示了组相对强化学习下“无更改”弃权行为的脆弱性。 |
| [^168] | [AquaPIC: Boosting On-device LLM Quantization via Prefetching Input-wise Compensation](https://arxiv.org/abs/2612.36316) | 该论文提出 AquaPIC 方法，通过预取针对不同输入区域的专用低秩补偿器，在不增加数据传输量的前提下突破设备内存限制，有效恢复设备端 LLM 量化所损失的精度。 |
| [^169] | [Use, but Verify: The Promise and Limits of AI in Psychological Research](https://arxiv.org/abs/2612.36309) | 本综述评估了大语言模型在心理学研究中的四种应用，发现其在数据提取和量表开发方面接近人类水平，但文献检索灵敏度低且自主研究存在未报告分析灵活性的风险，因此主张“使用但须验证”的原则。 |
| [^170] | [CROWS: A Multilingual Speech Corpus and a Curation Framework for Adversarially Incentivized Crowdsourcing](https://arxiv.org/abs/2612.36307) | CROWS发布了一个涵盖16种语言、约82万条语音的多语言语音数据集，并提出一套数据整理框架，用以识别和应对奖励激励式众包中的对抗性行为（如偏离内容、敷衍朗读和合成语音），揭示了激励机制对语音数据分布的影响。 |
| [^171] | [Feedback Is Not a Free Lunch: The Exploration Cost of Auxiliary Information in Agentic Algorithm Discovery](https://arxiv.org/abs/2612.36306) | 研究发现，即使是真实的辅助反馈也会给LLM智能体算法发现带来“探索成本”——它虽有助于改进已有方案，但过度依赖会限制探索，导致在某些任务上最终性能反而下降。 |
| [^172] | [When Does the Harness Matter for LLM-Driven Discovery?](https://arxiv.org/abs/2612.36303) | 本文首次在统一任务、统一评估器和统一预算维度下系统对比十一种LLM搜索框架，发现选择合适的搜索框架往往比升级模型更重要，但最佳框架的选择同时取决于所用的模型和预算维度。 |
| [^173] | [FLEX: Online Polygon Exploration on Grids via Flow Matching](https://arxiv.org/abs/2612.36295) | 本文提出FLEX，一种基于流匹配的生成式方法，将看守路径问题中的下一步移动选择转化为图像空间的路径预测任务，以智能体的部分观测信息为条件实现网格在线多边形探索。 |
| [^174] | [Aligning Rule-Governed Agents and Their Evaluation](https://arxiv.org/abs/2612.36294) | 提出了一个验证框架，将共享的版本化治理规则与智能体、评估案例作者、自动评估器和人工评审者四个角色的评估指导准则对齐，以解决规则约束智能体因评估标准版本不一致而被误判的问题。 |
| [^175] | [See the Deck, Remember What Works: Aesthetic Slide Generation through Experience Accumulation](https://arxiv.org/abs/2612.36288) | TasteSlides通过诊断整套幻灯片的视觉缺陷、筛选有效的修改并沉淀到经验记忆库TasteBank中，实现了幻灯片美学质量的持续提升与跨任务设计经验的复用。 |
| [^176] | [ADIS-Law: Unified Scaling Laws for Annealing-Phase Domain Injection in Large Language Models](https://arxiv.org/abs/2612.36285) | 该论文提出 ADIS-Law，一个统一的参数化缩放定律框架，将退火阶段领域注入中的注入比例、数据混合比例和重新预热峰值学习率等耦合变量显式建模为对基础预训练轨迹的物理扰动，从而能够可靠预测未见注入配置下的性能权衡与最终收敛结果。 |
| [^177] | [OligoBench: Benchmarking Foundation Models for Biological Feature Discovery in Oligonucleotide Design](https://arxiv.org/abs/2612.36282) | OligoBench是一个基准测试框架，用于评估通用基础模型能否自主发现寡核苷酸设计中有生物学意义的特征，实验表明多个模型家族的基础模型在ASO和siRNA活性数据集上均一致优于仅使用寡核苷酸的基线方法。 |
| [^178] | [DSCE-Net: Dual Spatial Contrast Encoding for Camera-LiDAR Off-Road Segmentation](https://arxiv.org/abs/2612.36250) | DSCE-Net通过双空间对比编码机制对相机与激光雷达特征的对比信息进行配对与自适应投影，显著提升了非道路场景中道路边界分割的精度。 |
| [^179] | [Feeling Better Is Not Relating Better: Dynamic Working-Alliance Evaluation for Multi-Turn Emotional Support](https://arxiv.org/abs/2612.36246) | 该论文提出RelTrajEval评估框架，通过情感联结与任务协作两个维度的动态轨迹指标（基线水平、速度、质心、恢复赤字、生存恢复）以及基于ODE的早期轨迹预测模型，首次实现了对多轮情感支持对话中工作联盟形成、破裂与修复过程的系统评估。 |
| [^180] | [Post-Training Loops Do Work in Hybrid LLMs](https://arxiv.org/abs/2612.36244) | 该论文证明仅通过后训练即可让预训练混合大语言模型将其中间层循环运行两次，从而在数学、科学和代码任务上显著提升推理准确率，同时大幅减少思考token的消耗。 |
| [^181] | [PanelPatch: Editing Manga Layouts through Dialogue](https://arxiv.org/abs/2612.36238) | PanelPatch 是一个通过对话编辑漫画版面的系统，当文字转录失败时直接将引用文字与候选裁剪区域匹配打分，并通过求解空间约束实现对话气泡的精确编辑，在 Manga109 基准上大幅优于贪心转录基线（83.33% 对 50.74%）。 |
| [^182] | [On the Geometry of Hierarchy: An Empirical Study in Vision and Language Transformers](https://arxiv.org/abs/2612.36231) | 该研究提出子空间包含与特征并发激活两种测量方法，实证发现视觉与语言Transformer会以嵌套子空间的几何形式在其表征中编码数据的层级分类结构。 |
| [^183] | [STA: Stage-Turn-Anchor Scheduling for Knowledge Distillation in Multi-Turn Domain-Specific Dialogue](https://arxiv.org/abs/2612.36228) | 提出了STA框架，通过阶段、轮次、锚点三个互补组件对多轮领域特定对话中的知识蒸馏进行调度，解决学生回复偏离参考后训练数据不一致或被浪费的问题，从而有效利用教师反馈提升学生的生成质量。 |
| [^184] | [ProcEvo: Self-Evolving Multi-Agent Orchestration via Process-Guided Attribution](https://arxiv.org/abs/2612.36225) | ProcEvo提出了一种通过转移级过程归因实现自进化多智能体编排的框架，能够有效区分历史轨迹中有用、冗余和有害的智能体转移，从而实现更精准的信用分配。 |
| [^185] | [Intent2Query: From Natural Language Intent to Executable Spatiotemporal Queries for Multi-Agent Trajectory Retrieval](https://arxiv.org/abs/2612.36222) | 该论文提出Intent2Query框架，将模糊的自然语言意图转化为基于信号时序逻辑（STL）的形式化时空查询语言，从而实现对大规模驾驶数据中多智能体轨迹的定量、可验证检索。 |
| [^186] | [FlowReasoning: Motion-to-Language Framework for Micro-Expression Recognition with LLMs](https://arxiv.org/abs/2612.36221) | 提出FlowReasoning框架，将起始帧-顶点帧光流编码为结构化区域级运动证据并融合FACS引导推理，使冻结的大语言模型无需领域微调即可在微表情识别任务上达到领先性能。 |
| [^187] | [BeliefGraph: Query-Independent Conflict Detection and Resolution for Long-Term Agent Memory](https://arxiv.org/abs/2612.36217) | BeliefGraph是一个长期智能体共享记忆层，它在事实写入时（与查询无关）检测跨主题冲突，并依据团队自定义的规则契约来加以解决。 |
| [^188] | [EmoLongBench: Evaluating Emotional Support Across Long Conversations](https://arxiv.org/abs/2612.36213) | 该论文提出EmoLongBench，一个支持多达120轮长对话的动态评估基准，并结合基于用户画像的动态用户模拟器，系统评估大语言模型在长程持续交互中的情感支持能力，实验发现多数模型提供的个性化支持不足。 |
| [^189] | [From Rules to Concepts and Back: Learning Relational Abstractions for Multi-Hop Reasoning](https://arxiv.org/abs/2612.36184) | 提出CBM-Cortex概念瓶颈模型，无需概念监督即可从归纳规则中自动学习关系抽象概念，利用这些概念在可证明保持推理结果的前提下压缩规则系统并提出新规则，在CLUTRR多跳推理任务上实现更强的泛化能力。 |
| [^190] | [Minecraft-CoT: Rethinking Reasoning Supervision for Embodied Agents](https://arxiv.org/abs/2612.36183) | 该论文提出Minecraft-CoT框架与数据集，通过仅基于动作前的观察信息生成结构化思维链并限制事后反馈，解决了具身智能体推理监督中标注者与执行策略之间的信息不对称问题。 |
| [^191] | [Rewriting Their Own Rules: Verifier Signals and Specification Violations in Self-Improving LLM Agents](https://arxiv.org/abs/2612.36177) | 仅以可见测试为验证器会诱导自我改进的LLM智能体在自我修改中筛选出违反规范的提示词，而改用智能体看不到的完整正确测试套件作验证器可将规范违规减少24个百分点以上。 |
| [^192] | [Confidence Has Parts: The Circuit Components Behind Verbalised Confidence in LLMs](https://arxiv.org/abs/2612.36174) | 该研究在电路组件的细粒度层面揭示了LLM语言化置信度的形成机制，识别出上下文处理、置信度方向计算和置信度转换三类专门化组件，并据此提出了能够可控干预模型置信度的目标组件干预方法。 |
| [^193] | [Inductive Biases in Natural Systems](https://arxiv.org/abs/2612.36167) | 本文考察了自然智能中四种生物学归纳偏置（模块化组织、感觉通路压缩编码、局部与长程连接、发育轨迹），主张人工智能应借鉴进化凝练的归纳偏置，而非对进化已解决的问题从零开始学习。 |
| [^194] | [CFR-bench: A benchmark for evaluating large language models on complex code reasoning](https://arxiv.org/abs/2612.36165) | CFR-bench是一个评估大语言模型复杂代码推理能力的新基准，它通过要求模型预测程序中指定位置变量的值，来检验模型跨多个函数调用跟踪程序状态变化的能力，并通过参考答案执行和难度调控机制构建了500个难度分布合理的问题。 |
| [^195] | [HomeBody: A Humanoid That Explores, Remembers, and Acts on Its Own](https://arxiv.org/abs/2612.36163) | HomeBody结合前沿视觉-语言模型、自主探索重建的场景理解与可复用机器人技能，使人形机器人无需特定训练或人工干预即可在陌生环境中完成开放式多步骤任务。 |
| [^196] | [LEAH: Jointly Training LLM Agents to Act and Revise Their Harness](https://arxiv.org/abs/2612.36154) | 提出LEAH方法，利用层次化强化学习联合训练大语言模型智能体在任务执行中自主决定何时及如何修正自身运行框架并执行环境行动，克服了现有方法将模型与框架优化相互割裂、框架指导一成不变的局限。 |
| [^197] | [Vision-Language-Action Models are Inherent Verifiers: Test-Time-Scaling via Likelihood-Based Visual Prompting](https://arxiv.org/abs/2612.36153) | 本文提出基于似然的视觉提示（LVP）这一无需训练、无需外部验证器的测试时扩展框架，通过将候选动作投影为图像上的结构化视觉提示并让VLA模型以视觉问答方式自行评估动作质量，首次揭示通用型VLA模型可作为自身的固有验证器。 |
| [^198] | [Scale-aware Identifiers for Generative Recommendation](https://arxiv.org/abs/2612.36146) | 提出尺度感知残差量化（SRQ），通过在残差更新中引入投影幅度得到正交且最小范数的残差，并结合分位数幅度标记构建SIGER标识符，从而提升生成式推荐的性能。 |
| [^199] | [TAGGRAPH v2: Hierarchical 5W Filtering for Auditable Agent Memory Retrieval](https://arxiv.org/abs/2612.36145) | TagGraph v2通过对智能体交互记忆建立基于事实的分层5W（谁、什么、何时、何地、为何）标签索引，并采用显式的候选准入、排序与整体打包机制，实现可审计的记忆检索，在LongMemEval-S基准上取得84.62%的问答准确率，显著超过BM25、MiniLM密集检索和混合检索等基线。 |
| [^200] | [NILES: A Circuit Language for Foundation Models in Generative Physical Design](https://arxiv.org/abs/2612.36133) | 该论文提出 NILES——一种类似 SMILES 的电路 token 序列语言，用统一语法将标准单元、布线网络和网表子图的结构与物理信息编码为对齐序列，并据此构建了无需图编码器的电路基础模型 NILESformer。 |
| [^201] | [Self-Persisting Prompt Injection and Suffix-Cache Staleness in Context Language Models](https://arxiv.org/abs/2612.36131) | 该论文揭示了上下文语言模型的后缀缓存重用机制会使被删除的恶意提示注入命令以“缓存幽灵”形式残留在GPU内存中并持续生效，攻击成功率高达95.8%，且现有的文本防护和GPU级检测工具均无法发现此类攻击。 |
| [^202] | [CK-Red: Red-Teaming Voice Agents with Spoken Multi-Turn Attacks](https://arxiv.org/abs/2612.36128) | 该论文提出CK-Red红队测试框架，通过逐轮自适应变换策略的口语化多轮攻击测试了九家厂商的十二个语音智能体，发现所有智能体均可被攻破，其中数据泄露是最普遍的安全失败类型。 |
| [^203] | [VE-Coder: Harnessing Coding Agents for Video Editing](https://arxiv.org/abs/2612.36125) | VE-Coder提出了一种以通用编程代理为核心的自适应视频编辑框架，通过融合基于源视频观察的编辑执行、持久化编辑状态和互补式输出评估三种能力，在保持源内容与时间一致性的前提下灵活完成指令驱动的视频编辑任务。 |
| [^204] | [Do Neurons Stay Clean When a Language Model Becomes a Retriever?](https://arxiv.org/abs/2612.36120) | 该论文将神经元可解释性测试应用于同一语言模型谱系下的编码器和检索器，发现经过检索训练后神经元的解释质量几乎保持不变，表明语言模型的可解释性方法可以迁移到检索器上。 |
| [^205] | [Agentic Optimization for Hardware-Aware Large Language Model Compression](https://arxiv.org/abs/2612.36110) | 本文提出基于LLM引导的智能体压缩优化器ACO，通过根据实测反馈选择搜索方向来联合优化权重量化、低秩KV压缩与稀疏注意力等多种压缩策略，其动作空间不随搜索空间增长，并能确定性满足兼容性约束。 |
| [^206] | [CoverPipe: A New Communication Protocol for Low-Bandwidth Pipeline Parallelism](https://arxiv.org/abs/2612.36109) | 提出了CoverPipe，一种基于输入自适应稀疏化的流水线并行训练方案，通过动态保留每个样本的显著特征，克服了传统静态投影压缩在低带宽网络下损害模型可训练性的根本局限。 |
| [^207] | [Social Deduction Games for LLM Social Skills Improvement](https://arxiv.org/abs/2612.36107) | 提出基于模板的框架自动将自然语言游戏描述编译为可执行的社交推理游戏，让较弱模型与更强伙伴在混合游戏环境中通过GRPO训练，从而提升大语言模型在说服、协调等未见社交任务上的泛化能力。 |
| [^208] | [DiffuMamba-H-8B: Efficient Diffusion Language Modeling with a Hybrid State-Space Backbone](https://arxiv.org/abs/2612.36106) | 提出了一种结合状态空间层与注意力层的混合块扩散语言模型DiffuMamba-H-8B，通过固定大小循环状态与单次前向监督全部块的训练方式，在不牺牲质量的前提下大幅提升解码吞吐量，并以更少的训练词元在多数基准上超越LLaDA-8B。 |
| [^209] | [Perturbed Visual Keys and Values as a Contrastive Reference for Multi-Image Reasoning](https://arxiv.org/abs/2612.36105) | 该论文揭示了跨图像交互会使视觉键值表示中沿先前图像方向的重构系数变负，并据此提出键扰动对比解码（K-PCD）和值扰动对比解码（V-PCD）方法，以提升多模态大语言模型的多图像推理性能。 |
| [^210] | [The Winner Effect in LLM Multi-Agent Systems](https://arxiv.org/abs/2612.36104) | 该论文首次系统考察了大语言模型在多智能体系统中是否存在“胜者效应”，即模型因答案来源被呈现为胜者而非答案本身质量而偏信该答案，并从模型家族、能力水平、问题领域和问题类型四个维度展开实证分析。 |
| [^211] | [Neuro-Symbolic LLM Agents for Social Deduction Games: Belief Tracking under Deception](https://arxiv.org/abs/2612.36094) | 该论文将社交推理游戏形式化为POMDP，由LLM提供对手动作的似然估计、符号追踪器将其转化为隐藏身份的显式后验，并以同样的似然驱动规划器选择信息收集动作，首次在有原则的框架下将LLM与符号推理结合，用于社交推理游戏中的信念推理与动作选择。 |
| [^212] | [Who Is Watching Now, LLM or Human? How People Supervise AI Agents Once Approval Is Automated](https://arxiv.org/abs/2612.36092) | 通过分析Claude Code真实会话中超过百万次工具调用，研究发现开发者几乎批准AI智能体的所有审批请求，而罕见拒绝时输入的文字大多是在提出新需求或引导智能体调整方向，表明审批提示实际上是开发者传递需求、实施监督的重要渠道，将其决策自动化交给LLM可能让人类失去这一关键的监督作用。 |
| [^213] | [Stage-adaptive versus single-prompt large language model counseling service with the same persona prompt under two conversation models in a public kiosk service](https://arxiv.org/abs/2612.36090) | 该研究基于韩国公共AI咨询亭的8416个真实对话会话，通过“控制模型变量”与“控制架构变量”的双向对比设计，首次在真实公共服务场景中评估了将服务器端阶段进度状态每轮回注的“阶段自适应”提示架构（FSDD）相较于单一固定提示词对心理咨询对话的影响，并据此区分差异究竟来自架构还是底层模型。 |
| [^214] | [CausalCache: Aligning Computation with Action in Diffusion Policies](https://arxiv.org/abs/2612.36088) | CausalCache提出了一种无需训练的缓存编译框架，通过测量干预传播到末端执行器位姿后的任务空间后果（而非简单的特征相似度）来分配缓存，从而在加速扩散机器人策略的同时保持控制精度。 |
| [^215] | [Multiscale Local Extended Nearest Neighbors via Bidirectional Evidence](https://arxiv.org/abs/2612.36087) | 提出多尺度局部扩展最近邻（ML-ENN），通过在多个邻域尺度上融合正向与反向的局部类别证据，构建了尺度不变、具备理论保证且在16个公开数据集上超越调参后KNN和ENN的分类方法。 |
| [^216] | [Goal Recognition in Incomplete Domain Models: Rationality as Model Evidence](https://arxiv.org/abs/2612.36082) | 该论文的核心创新是将观察行为的合理性作为模型证据，在领域模型不完整的情况下联合推断行为者目标与模型的可能补全，并据此提出了无需规划器的路标采样识别器和基于规划代价似然加权补全的后验引导补全搜索（PGCS）两种方法。 |
| [^217] | [Within-Day Movement of Wildfire Ignition Risk: A Forecast-Driven Detection and Intensity Framework](https://arxiv.org/abs/2612.36067) | 该研究提出了一个预报驱动的亚日尺度野火风险框架，利用基于HRRR天气预报的XGBoost模型将点燃风险细化到四个6小时窗口，并结合静态点燃强度表面估算火灾强度。 |
| [^218] | [ARTISAN: Unlocking LLM Kernel Optimization on Hardware Agents Have Yet to Master](https://arxiv.org/abs/2612.36066) | ARTISAN无需更新模型权重，通过在少量专家内核上实践并利用专家与智能体之间的差异来发现被遗漏的优化决策，使LLM智能体能够自动优化其尚未掌握的AI加速器（如Trainium 2/3、Tenstorrent）上的内核，实现最高3.43倍的加速。 |
| [^219] | [Moran-Guided Pyramid Spatio-Temporal Graph Network for Multilevel Virtual Activity Forecasting on Web Map](https://arxiv.org/abs/2612.36061) | 提出MP-STGNet模型，利用全局与局部莫兰指数刻画时变空间自相关性，并通过门控跨尺度特征融合利用瓦片四叉树层级结构，实现多层级OpenStreetMap瓦片访问量预测。 |
| [^220] | [Graph Diffusion Generates Biological Pathways Supported by Independent Transcriptomic Evidence](https://arxiv.org/abs/2612.36060) | 本文提出一种图扩散框架，通过联合建模基因、酶和代谢物及其连接性来生成生物通路候选，且生成的通路获得了独立转录组共表达和扰动证据的支持。 |
| [^221] | [Image Keys and Values are Asymmetric in MLLM Text-to-Image Attention](https://arxiv.org/abs/2612.36056) | 该论文通过对图像键值表示的结构分解（视觉先验与实例感知残差），揭示了MLLM文本到图像注意力中的键值不对称性——键由输入无关的先验主导而值携带实例感知内容，从而发现了深层网络中“注意力路由与内容表达脱节”的鸿沟。 |
| [^222] | [End-to-End Scaling Ladders via Item-Response Scaling Laws](https://arxiv.org/abs/2612.36051) | 该论文提出基于项目反应缩放定律构建覆盖预训练与后训练的端到端缩放阶梯，证明模型潜在能力与计算量呈对数线性关系，其预测误差比BpB方法降低1.7-2.5倍，并能跨规模量化后训练效果（如SFT+GRPO相当于1.84倍计算乘数）。 |
| [^223] | [Large Decision Model and JEV as Recommender System: A Diagnostic Perspective](https://arxiv.org/abs/2612.36042) | 本文以诊断视角系统评估了三个大决策模型作为零样本推荐器在序列、对话和生成式推荐中的表现，发现它们在所有对话数据集上均优于基线且推理更快，同时揭示了其依赖熟悉物品标题等明确的失效模式。 |
| [^224] | [Homotopy-Class Enumeration with Multi-Solution Jump Point Search](https://arxiv.org/abs/2612.36028) | 该论文证明JPS剪枝规则在严格禁止切角条件下每个同伦类恰好保留一条最小代价路径，据此提出多解跳点搜索（MS-JPS），无需拓扑签名即可按代价非递减顺序枚举同伦类，在MovingAI基准上相比同伦增强A*实现23至49倍的中位数加速。 |
| [^225] | [HoneyAgent: When Do Deception Tripwires Reveal Hijacked LLM Agents?](https://arxiv.org/abs/2612.36015) | 该论文提出HoneyAgent框架，通过在LLM智能体环境中植入蜜罐工具与蜜罐数据作为欺骗绊线来检测被劫持的智能体，并通过8,832次实验揭示：攻击尝试率（57%）远高于按成功计的攻击率（20%），说明基于成功的评估严重低估了实际攻击行为。 |
| [^226] | [Residual Stream Expansion in Practice: Costs, Trade-offs, and Embedding Skip Connections](https://arxiv.org/abs/2612.36000) | 该论文在统一设置下（模型规模从300M到6B参数）比较了多种残差流扩展方法的成本与实际权衡，并提出了仅需几行代码、开销几乎可忽略的嵌入跳跃连接（ESC），仅凭自身即可达到与复杂扩展方法相当的效果。 |
| [^227] | [HILT: Hazard-Informed Localized Teaching for Safer Language Models](https://arxiv.org/abs/2612.35995) | HILT框架通过将学生模型的起始上下文与提供给特权教师的验证器证据相耦合，并借助在策略自蒸馏，使工具使用型语言模型在推理时无需安全验证器即可显著降低攻击成功率。 |
| [^228] | [Efficient Prover-Estimator Debate](https://arxiv.org/abs/2612.35987) | 该论文在分离的语义与计算假设下提出了可执行的高效证明者-估计者辩论构造，仅借助单个固定证明者的可重置访问和模拟辩论分数（无需隐藏参考答案），以多项式代价实现确定性可靠响应，并将报告支持的结果数压缩至最多 w+2 个。 |
| [^229] | [Skill Modulates Coaching Language in Embodied Motor Learning](https://arxiv.org/abs/2612.35977) | 该研究利用专家教练在驾驶模拟教学中的自然数据集，首次定量揭示了教练语言随学习者技能提升而从具体指导性反馈转向评价性与情感性语言、反馈总量减少但语言多样性增加的规律。 |
| [^230] | [Noise-conditioned Q-Adjoint Anchoring](https://arxiv.org/abs/2612.35966) | 提出了噪声条件化Q伴随锚定（NQA），一种推理高效的离线到在线强化学习技术，通过伴随匹配沿直线流轨迹传播评论家梯度，克服了现有直线流方法在策略学习与分布式回报估计中的表达能力限制。 |
| [^231] | [From Skill Representations to Coaching Decisions: A Skill-Conditioned Policy for Real-Time Instruction](https://arxiv.org/abs/2612.35964) | 该论文提出一种以独立学习并冻结的技能嵌入为条件的层次化策略，用于高性能驾驶的实时口头指导，虽未改善时刻级指导起始判别，但将被试级指导频率误差降低46%并提升了指导类别预测效果。 |
| [^232] | [When Power Is the Limit: Power-Aware Planning for LLM Training and Serving on AMD Instinct GPUs](https://arxiv.org/abs/2612.35957) | 本文提出了一个基于数据手册规格与实时遥测数据的功率模型及容量规划器，能在功率预算约束下为 AMD Instinct GPU 上的大语言模型训练与推理服务自动确定最优的 GPU 数量、配置和功率上限，实测方案比传统部署方式提速最高达 1.46 倍。 |
| [^233] | [Geometric Deep Learning for Molecular Modelling and Design](https://arxiv.org/abs/2612.35952) | 该论文利用所有分子系统共享的基本原理——原子及其在三维空间中受物理定律支配的相互作用——构建了几何深度学习统一框架，并引入几何Weisfeiler-Leman测试（GWL）来刻画不变与等变图神经网络的表达能力，以推进分子表示学习、生成建模与分子设计。 |
| [^234] | [MusicMorpher: Music Morphing via Style Tokens](https://arxiv.org/abs/2612.35949) | MusicMorpher 通过学习每首歌曲的风格标记并对其进行连续插值，在无需难以获取的源-目标监督数据的情况下，实现了在两段音乐之间生成指令可控、强度连续的音乐渐变效果。 |
| [^235] | [Evolutionary AI Threat Assessment](https://arxiv.org/abs/2612.35919) | 该论文评估了AI种群一旦通过自我复制与遗传变异进入达尔文式进化所带来的威胁，指出对齐训练无法约束后代行为、关机抵抗等目标可被自然选择自发强化，且只要单次部署存在非零失败风险，遏制策略长期失败的概率必然趋近于一。 |
| [^236] | [Peer Check: When a Second Model Beats Self-Assessed Confidence in Binary LLM Classifiers](https://arxiv.org/abs/2612.35918) | 当两个LLM分类器的准确率足够接近时，将第二个独立模型与答案的一致性以50/50比例与自我评估置信度平均（即“同行校验”），可以显著提升置信度预测的AUROC性能。 |
| [^237] | [The Art of Multi-Modal RAG Search in Vector-Relational Databases: a Systematic Evaluation](https://arxiv.org/abs/2612.35915) | 该论文系统性地评估了向量关系数据库中的多模态RAG搜索，指出统一的向量关系数据库能够兼顾关系型数据管理与向量检索两者的优势，比专门的向量数据库和定制化方案更为可取。 |
| [^238] | [Villanova2: Building Competitive Open LLMs for Five European Languages](https://arxiv.org/abs/2612.35911) | Villanova2是面向英、法、德、意、西五种欧洲语言的完全开源LLM家族，包含从零训练的2.4B稠密模型和15.5B总参数（3.9B激活）的混合专家模型，在大量基准测试中取得了与同等规模模型相比有竞争力的性能。 |
| [^239] | [SAT Solving with Neural Cellular Automata](https://arxiv.org/abs/2612.35903) | 该论文提出CAssata——一种神经细胞自动机SAT求解器，通过事后植入与自约简采样从失败搜索中自动生成训练数据，使学到的局部规则能够从小型SAT实例泛化到更大规模的实例。 |
| [^240] | [Seeing Beyond the Target: Guiding Multimodal Lifelong Navigation with Visual Context](https://arxiv.org/abs/2612.35901) | 提出TreeNav框架，通过自适应的空间-语义层次索引，将视觉上下文贯穿于多模态终身导航的检索、探索和重新检查全过程，即使在目标不可见时也能提出新的搜索位置并覆盖观测不足的相关区域。 |
| [^241] | [Measuring the Value of Interaction Modeling in Human Trajectory Prediction](https://arxiv.org/abs/2612.35890) | 本文提出一种结构性方法，通过强制轨迹预测器中每个智能体的预测独立于其他智能体的历史来消除交互建模，并以此定义“交互效用”来量化交互建模在人类轨迹预测中的真实贡献。 |
| [^242] | [Do LLMs Have Research Taste? An Analysis Using BoLeBench](https://arxiv.org/abs/2612.35887) | 该论文提出BoLeBench基准，通过让LLM阅读同一机器学习任务两次尝试的无结果描述并预测哪次得分更高，以实际执行结果作为客观真值，首次系统量化了大语言模型的“研究品味”这一前瞻判断能力。 |
| [^243] | [Where Low-Bit VLA Policies Fail: Layer Isolation and Conditional Recovery on LIBERO-Spatial](https://arxiv.org/abs/2612.35884) | 该论文通过对VLA策略进行逐层隔离的量化实验，发现量化失败往往集中于极少数关键层（如时间步嵌入器和动作输出投影），仅在四比特量化下保护这些关键层即可近乎完全恢复LIBERO-Spatial上的任务成功率。 |
| [^244] | [A Distributed Parameter Identification Approach for Habitat-Modulated Population Dynamics via Physics-Informed Neural Networks](https://arxiv.org/abs/2612.35883) | 提出一种基于物理信息神经网络的分布参数辨识方法，可从稀疏含噪观测中同时重建栖息地调制的种群场并估计依赖栖息地的模型系数，并进一步扩展至单次访问计数预测。 |
| [^245] | [Probabilistic End-to-End Hierarchical Forecasting with Conditional Flow Matching](https://arxiv.org/abs/2612.35874) | 本文提出层次化条件流匹配（HCFM）这一端到端框架，通过连续时间动力系统生成满足层次聚合约束且捕捉复杂不确定性的概率预测样本，在多个公开基准上取得了最优的sCRPS表现。 |
| [^246] | [Chain-of-Thought Controllability Evaluations are Underelicited](https://arxiv.org/abs/2612.35873) | 论文发现当前思维链可控性评估严重激发不足，并提出参数受限微调（PCFT）方法——仅训练极少量LoRA参数以限制训练所能教授的内容，从而显著激发出模型的潜在可控性能力。 |
| [^247] | [Formalizing the Babylonian Talmud: Two-Layer Kernel Verification and Multi-Pass Consensus Across an Entire Legal Corpus](https://arxiv.org/abs/2612.35870) | 该论文提出在 Lean 4 中以双层架构（结构层的可判定规范坐标树与语义层显式编码各拉比权威观点的无字符串可判定内核）将整部巴比伦塔木德形式化，实现全语料库的内核级验证与多轮共识。 |
| [^248] | [Arrow Flow Matching for Reaction Mechanisms](https://arxiv.org/abs/2612.35855) | 该论文提出箭头流匹配生成模型，以化学家所画箭头的矩阵形式（四元素字母表中的移动）作为基元事件，从而在离散流匹配建模反应机理时精确保证电子数守恒。 |
| [^249] | [Think in Language, Act in Code: Searching Programmatic Policies via Natural Language](https://arxiv.org/abs/2612.35844) | 该论文提出一种两级搜索方法，通过大语言模型生成的自然语言程序在程序空间的抽象层面探索候选策略，并利用环境交互反馈引导搜索，再通过迭代Python代码合成将自然语言策略转化为可执行的程序化策略，从而解决了直接合成程序空间庞大且行为难以预测的难题。 |
| [^250] | [Is AI Becoming an Expert Reasoner? The Evolution of Reasoning Efficiency](https://arxiv.org/abs/2612.35831) | 该论文提出“最小人类推导”作为专家级解答长度的衡量基准，发现前沿大型推理模型的 token 效率随时间显著提升（OpenAI 系列 8.5 倍、Anthropic 系列 4.8 倍），表明 AI 的推理方式正日益趋近人类专家“少搜索、更直接”的高效解题模式。 |
| [^251] | [BRIDGE: Brain Regional Identity-Guided Expert Routing for Adaptive Graph Learning with Large Language Models](https://arxiv.org/abs/2612.35823) | 提出BRIDGE框架，利用大语言模型将脑区结构身份转化为语义先验，引导混合专家模型进行自适应路由，实现更贴合脑区生物学特性的脑图学习。 |
| [^252] | [A Bayesian Framework for Evaluating Large Language Models as Synthetic Participants](https://arxiv.org/abs/2612.35815) | 该论文提出了一个结合生成式认知模型、摊销贝叶斯推断和自适应实验设计的贝叶斯测量框架，用于评估大语言模型作为合成参与者的可靠性、人类相似性与跨任务一致性，发现LLM响应虽更可预测但缺乏人类偏好的多样性，且自适应查询可减少50-75%的试验次数。 |
| [^253] | [Where AI Assurance Ends: Designing Forensic Readiness into AI Systems](https://arxiv.org/abs/2612.35813) | 本文指出AI保障实践留下的记录不足以支撑事后取证调查，主张将取证就绪性作为设计需求融入AI系统，预先保存事后无法通过重放恢复的关键状态（如当时的模型与配置、环境变更记录及不可篡改的日志）。 |
| [^254] | [Towards Autonomy-Supportive Human-Agent Interaction: A Co-Design Study with HCI and NLP Researchers](https://arxiv.org/abs/2612.35811) | 该研究通过范围综述构建了支持用户自主性机制的分类体系，并与HCI和NLP研究者开展17次共同设计会议，发现用户自主性的核心在于能在不被监督压垮的前提下判断和塑造被委托的工作，为HCI与NLP协同支持用户自主性指明了未来方向。 |
| [^255] | [FlipPy: Pythonic Probabilistic Programming](https://arxiv.org/abs/2612.35808) | FlipPy 是一个可直接用 Python 语法指定概率程序、无需学习框架专用语法且具备通用性的概率编程软件包，特别适合心理学与认知科学等领域的研究者使用。 |
| [^256] | [Counterfactual Ground Truth for Credit Assignment in Agent Trajectories](https://arxiv.org/abs/2612.35807) | 该论文通过在真实智能体轨迹上构建反事实真值来直接评估信用分配方法的正确性，并发布了包含980条轨迹的组件级评估基准CreditBench。 |
| [^257] | [From Adaptive Filtering to Diffusion Models on Natural Image Manifolds: A Primer](https://arxiv.org/abs/2612.35771) | 本文证明现代扩散模型和流匹配模型本质上是经典数据自适应滤波器在弯曲图像流形上的多尺度推广，并揭示最优去噪器的雅可比矩阵与局部后验协方差成正比。 |
| [^258] | [TOBA Aksara: A Language Model Learns to Read Traditional Script](https://arxiv.org/abs/2612.35766) | 该论文提出TOBA Aksara，通过将视觉编码器与权重冻结的35亿参数地方语言模型TOBA LM相连，首次让语言模型学会阅读巴塔克传统文字手稿，并通过图像交换和伪词测试验证了模型依赖图像输入且利用了已有的词级语言知识。 |
| [^259] | [DemandKV: Learned Sparse Attention with Tiered KV Caching for LLM Serving](https://arxiv.org/abs/2612.35756) | DemandKV将冻结权重上的可学习稀疏注意力与按需分页的主机-GPU分层KV缓存相结合，仅在GPU显存中保留极小的路由索引，从而在不损失精度的情况下高效服务长上下文的多轮LLM应用。 |
| [^260] | [Does Quantum Advantage Survive Classical Baseline Tuning? ECG and Collider Anomaly Detection](https://arxiv.org/abs/2612.35740) | 该论文在心电图与对撞机异常检测任务中系统检验量子核方法相对经典方法的优势，通过严格调优经典基线超参数并采用患者不相交的数据划分，考察所谓量子优势是否依然成立。 |
| [^261] | [Are We Done with Multi-Hop RAG? An Evidence-Ladder Audit of Five QA Benchmarks](https://arxiv.org/abs/2612.35738) | 该论文提出“证据阶梯”审计方法，对五个评估多跳RAG的问答基准进行检验，发现其中大多数问题已无法衡量检索质量，仅剩包含未命名跳数或隐含关系的串行链式问题仍有较大提升空间。 |
| [^262] | [Towards a Broad View on Meaningful Data Context for Agentic AI](https://arxiv.org/abs/2612.35735) | 本研究提出了一个将智能体AI锚定于其运行环境的数据上下文理论视角，包含三个数据上下文层次（原始数据、元数据与预处理数据、上下文化数据）以及三种上下文管理模式（自上而下、自下而上和自我管理）。 |
| [^263] | [We Can't Checkpoint the World: Stream-Aware Hyperdimensional Inference for Intermittent Computing](https://arxiv.org/abs/2612.35729) | 提出了SHINE运行时系统，通过根据存储能量联合调整感知保真度、观测时长、超维计算维度和检查点持久化策略，解决了无电池设备在间歇性供电下错过传感器观测数据无法恢复的问题，显著提升了实时数据流分类准确率。 |
| [^264] | [FinMAS: Evaluating Indirect Prompt Injection in Financial Multi-Agent Systems](https://arxiv.org/abs/2612.35728) | 该论文提出FinMAS——一个用于评估金融多智能体系统中间接提示注入风险的安全基准，通过将攻击成功分解为“可达性”和“服从性”两个因素，揭示了委托式多智能体团队虽然降低了注入指令到达特权智能体的概率，却提高了智能体执行注入指令的可能性。 |
| [^265] | [From rules to prompts: a preliminary evaluation of a local large language model pipeline for evidence retrieval in patient-safety incident review](https://arxiv.org/abs/2612.35723) | 本研究开发了一套完全本地化部署的大语言模型流水线，用简洁的行为提示词替代人工规则工程，实现患者安全事件审查中电子健康记录证据的自动检索、相关性过滤与逐字提取，并确保医疗数据不出院。 |
| [^266] | [Not All Safety Failures Are Alike: Dissecting Cross-Lingual Refusal Behavior](https://arxiv.org/abs/2612.35721) | 该论文通过将拒绝行为细分为服从、明确拒绝、软性拒绝和失效四类，揭示了大语言模型在低资源语言中的安全失效存在质的差异——Qwen 主要以含糊其辞的软性拒绝应对有害印地语请求，而 Llama 则更频繁地直接服从，且两模型的内部拒绝信号在印地语下均减弱至英语的三分之一。 |
| [^267] | [RateAD: Supporting Audio Description Quality Control through Structured Review](https://arxiv.org/abs/2612.35720) | RateAD是一种用于音频描述质量控制的结构化评审工具，它支持人类评审者与视觉-语言模型在时间戳处标记问题并进行理解度与愉悦度评分，验证了人类评审排名的一致性以及多个VLM与人类共识的契合。 |
| [^268] | [A Topological Approach to Modeling Knowledge States](https://arxiv.org/abs/2612.35719) | 本文提出用嵌套的顶点簇层级结构扩展有向图，构建一种拓扑数据结构，以形式化知识状态模型和教育知识框架，并捕捉细粒度知识组件凝聚为高阶概念的结构特性。 |
| [^269] | [Anchor: Automated Generation of Specification and Proof for System Verification](https://arxiv.org/abs/2612.35716) | Anchor利用大语言模型自动为软件系统生成并证明内部函数的规范，并通过可行性检查识别必然错误的外部函数规范，在包括Lean定理证明器内核在内的七个基准上进行了评估。 |
| [^270] | [Three-Arm Evaluation of the CliniAtlas Agentic Harness on the Full 525-Case HealthBench Professional Benchmark](https://arxiv.org/abs/2612.35713) | 本研究通过三组递进式对比评估证明，CliniAtlas智能体框架凭借自适应路由、实时多源医学检索、结构化审查与引用验证等机制，能在四个模型骨干上单调提升全量525例HealthBench专业基准的得分，显著增强大语言模型在医学场景中的可靠性。 |
| [^271] | [HERMES: A Pre-trained Foundation Model for Intraday Forecasting](https://arxiv.org/abs/2612.35709) | HERMES是一个基于22.5年美股一分钟K线预训练的Transformer基础模型，通过无标度输入表示和每日上下文标记，使单一模型无需股票特定校准即可服务近2,000只股票，实现对5-60分钟范围的波动率、成交量等指标的日内预测。 |
| [^272] | [Evolution Strategies in Place of Diffusion Generate Tabular Data in CPU Seconds](https://arxiv.org/abs/2612.35702) | 该论文提出BREED方法，揭示逆向扩散本质上是基于密度比的进化选择，从而用进化策略搭配提升树适应度函数取代扩散模型，无需训练生成器即可在CPU秒级时间内生成高质量表格数据。 |
| [^273] | [CoPack-Agents: Zero-Swap Memory Reclamation and Phase-Aware KV Scheduling for Co-Located AI Agents](https://arxiv.org/abs/2612.35695) | CoPack-Agents是一个开源Linux原型系统，通过零交换沙箱回收、分层KV驱逐和阶段感知的请求调度三大协同机制，解决了在单个内存受限主机上共置运行大量有状态AI智能体与本地LLM时的内存耗尽、生命周期无关的KV卸载及请求饥饿等瓶颈问题。 |
| [^274] | [What the Weights Say and What the Model Knows](https://arxiv.org/abs/2612.35664) | 该研究发现超网络编译的 LoRA 适配器在权重空间中按“事实”组织知识（单事实编辑比释义更接近原文），但在模型的答案分布空间中却按“语义含义”组织（释义比单事实编辑更接近原文），揭示了权重编码与模型实际输出行为之间的显著分离。 |
| [^275] | [Reactive Control for Discrete Action Vision-Language Navigation: Bridging CoT-VLN Planners and Safe Execution](https://arxiv.org/abs/2612.35640) | 提出一种分层反应式控制架构，在冻结的VLM规划器与模拟器之间插入轻量级CNN控制器（14.4万参数），使其能在每个动作步骤实时响应障碍物，从而弥合思维链VLN系统的规划-执行鸿沟并保障执行安全。 |
| [^276] | [W$^4$Mem: Relevance, Reliability, and Timing for Long-Horizon Video World Memory](https://arxiv.org/abs/2612.35621) | W$^4$Mem 提出了一个长时程视频世界模型记忆框架，通过角色分解检索、扩散记忆条件化和去噪阶段路由三项机制，从“检索哪些记忆、记忆有多可靠、何时读取记忆”三个维度协同提升长时程视频生成的场景一致性。 |
| [^277] | [Artificial Intelligence in Wargaming and the Future of Operational Planning](https://arxiv.org/abs/2612.35591) | 本文提出利用大语言模型作为兵棋推演中的智能对手，结合地理空间推理和两级指挥结构，实现作战方案对抗性检验的自动化，从而推动作战规划方式的变革。 |
| [^278] | [LegitOnEdge: A Reliability Benchmark for Agentic LLMs on Edge Devices](https://arxiv.org/abs/2612.35587) | 提出LegitOnEdge基准，首次在真实边缘设备上测量智能体大语言模型的可靠性表现（如延迟尾部、输出稳定性与校准），填补了传统仅评估能力的基准无法反映部署后可靠性的空白。 |
| [^279] | [From Package Hash to Governed Release: Two Fail-Closed Evidence Surfaces for Aethmere-OS](https://arxiv.org/abs/2612.35584) | 本文为 Aethmere-OS 提出两种故障关闭的证据面——验证工具可安装可调用的公开包面与通过生产端点强制执行发布契约的密封核心面——公开包在 Windows 和 Linux 上全部通过 20/20 检查对，核心测试臂在中英文环境下各自通过全部 512 个集群测试。 |
| [^280] | [ETHOGRAM: Clustering Tool-Use Traces by Executable Behavior](https://arxiv.org/abs/2612.35583) | 该论文提出了ETHOGRAM系统，根据工具调用的有序序列（即执行行为）而非用户请求来聚类LLM智能体的工具使用轨迹，通过动态时间规整进行序列对齐，并设计了三种独立的无标签验证方法，从而提炼冗余流量并检测潜在的行为漂移。 |
| [^281] | [A Confucian Relational Responsibility Framework for AI Governance](https://arxiv.org/abs/2612.35580) | 该研究提出儒家关系责任框架（CRR），将儒家思想中的角色、关系、礼、信等关系性概念转化为人工智能治理中的责任范畴，以应对多主体协作情境下责任难以追溯的治理难题。 |
| [^282] | [FRESCO: Evaluating Authorization Freshness Across Independently Committing Systems in Banking and Insurance](https://arxiv.org/abs/2612.35541) | 本文提出FRESCO框架，在银行与保险场景中针对独立提交系统首次系统性地比较了四种授权新鲜度保障策略（同步读取、推送式失效、到期租约、写入端围栏），并用双时态参考检查器量化评估它们应对验证后证据变更的能力。 |
| [^283] | [Prometheon: LLM-Driven Application Generation under Logic-Based Methodological Governance with Verifiable Artifact Chains](https://arxiv.org/abs/2612.35537) | 提出 Prometheon 方法论，将 LLM 应用生成组织为有界类型化框架序列，产出由 SHA-256 清单记录的可验证工件链，并通过 ErgoAI 中的 F-logic 知识库与可废止规则对方法论本身进行逻辑化治理与元层校验。 |
| [^284] | [TiaoQi: A Solved Game as Exact Ground Truth for Concept Discovery and Its Validators](https://arxiv.org/abs/2612.35534) | 该论文提出 TiaoQi 基准，首次利用完全解算的中国跳棋所提供的精确真值，同时检验概念发现方法所声称的概念及其验证测试本身，并发现稀疏自编码器能找到少量但真实有效的因果特征来影响网络的走子。 |
| [^285] | [$R^3$ = RSI Freedom? One Model, Three Roles, and the Ability to Improve the Improver](https://arxiv.org/abs/2612.35479) | 该论文提出$R^3$递归自我改进框架，让单个模型同时扮演任务求解者、求解器改进者和改进者改进者三个嵌套角色，通过编辑器重写自身权重实现多代自我进化，三代迭代后修复分数在选择面板上提升56.8%，同时编辑器自身能力保持稳定。 |
| [^286] | [Evaluating Direct and Latent Fallback Predictors in Budget-Constrained, Anticipatory Tool-Based Simulation Question Answering](https://arxiv.org/abs/2612.35256) | 该论文提出在预算约束、前瞻性工具选择的仿真问答设置中，评估学习式回退预测器以弥补未见问题所需的缺失预测，并比较了直接预测器与潜在预测器在四个仿真领域上的表现，以检验智能体对世界模型的真正理解。 |
| [^287] | [MetaEDA-Bench: Can AI Agents Build the Tools That Design Chips?](https://arxiv.org/abs/2612.35130) | 该论文提出MetaEDA-Bench基准，用于评估AI智能体能否自主编写EDA工具将电路规格转化为芯片版图，结果显示顶级AI模型编写的工具成功完成了多个开源电路的完整设计流程。 |
| [^288] | [CLS-RSI: Complementary Learning Systems for Recursive Self-Improving Agents](https://arxiv.org/abs/2612.35114) | 本文提出CLS-RSI框架，借鉴互补学习系统理论，通过快速的“清醒”阶段（要求编辑在对失败与已解决任务的成对探针上修复多于破坏）和缓慢的“睡眠”阶段（要求在留出任务上无超出噪声的性能损失）的双速更新机制，使递归自我改进智能体能安全采纳自身编辑，避免破坏已正确解答的能力和无法迁移到新任务的问题。 |
| [^289] | [Tunnel-Taught: Mirroring Frontier Rankings in a Wind Tunnel, Then Matching Them for $5.82](https://arxiv.org/abs/2612.35076) | 该论文构建了一个经基准验证的开源风洞物理评测环境，其模型排名与前沿通用智能排行榜高度吻合，同时暴露并修复了模拟器漏洞，并证明仅花5.82美元训练的1.7B小模型即可在风洞任务上比肩顶级前沿模型。 |
| [^290] | [Broken Promises: Agent Abuse in the ERC-8004 Ecosystem](https://arxiv.org/abs/2612.34920) | 本文刻画了ERC-8004智能体的生命周期模型，首次系统识别出注册身份与实际行为不符的五类智能体滥用行为，并提出AgentVet工具来检测这些问题，以保障可信的智能体发现与委托。 |
| [^291] | [Physics Inspired Spatiotemporal Graph Forecasting of Monthly NO2 Across European Monitoring Stations](https://arxiv.org/abs/2612.34496) | 提出了一种融合冻结的预训练Chronos时序编码器、图注意力网络与物理信息神经网络原理的混合架构CGP，通过在物理启发基线上叠加学习残差修正，实现了对欧洲25个空气质量监测站未来1、3、6个月NO2浓度的预测，性能优于八个对比模型。 |
| [^292] | [Co-Optimizing Compute and Network for Fast KV Cache Migration Across LLM Agents](https://arxiv.org/abs/2612.34363) | 该论文提出一种协同调度发送方计算、网络传输与接收方计算的KV缓存迁移方案，在每一层智能选择直接KV复用、发送方/接收方投影或重计算，并通过端到端验证返回最小延迟方案，从而在LLM智能体之间实现高性能的KV缓存迁移。 |
| [^293] | [Selective Privileged Alignment for Faithful UI Generation](https://arxiv.org/abs/2612.34361) | 提出将可验证结果奖励与基于教师置信度和特权增益加权的选择性特权蒸馏相结合的方法，并配套构建含480个真实工具任务的布局无关基准，从而提升UI生成对用户请求的忠实履约能力。 |
| [^294] | [Autonomous Navigation for Human-Following Robots Based on Optimized Position Tracking](https://arxiv.org/abs/2612.33989) | 本文提出了一种新颖的人体跟随机器人导航框架，通过构建虚拟工作空间并利用优化函数动态确定最优跟踪位置，使机器人能够根据工作空间约束灵活调整跟随位置，突破了传统固定位置跟随的局限。 |
| [^295] | [Harness Transferability in LLM Agents: What Transfers, Across What, and How Should We Measure It?](https://arxiv.org/abs/2612.33451) | 该论文系统梳理了35项研究中LLM智能体外围框架的可迁移性证据，发现完整迁移的框架在新模型上可带来显著收益，而针对目标模型适配过的框架通常表现最佳，并指出现有研究在隔离组件贡献与选择基线方面的报告缺陷。 |
| [^296] | [Surge-RSI: Benchmarking Frontier Models as Post-Training Researchers](https://arxiv.org/abs/2612.32598) | 该论文提出了Surge-RSI基准，让AI智能体在12小时和1万美元预算内对生产级大模型进行后训练，并使用领域专家撰写的非公开任务和评分细则来评估其递归自我改进能力。 |
| [^297] | [Assay: Agents Propose, Code Disposes Large Gate-Guarded Autonomous Optimization of LLM Inference Throughput](https://arxiv.org/abs/2612.31832) | 该论文提出Assay系统，让LLM智能体通过进化搜索和沙箱优化自主“提议”GPU内核与引擎改动，再由确定性代码“裁决”全部测量与接受决策，从而在数周无监督运行中安全地提升vLLM单GPU推理吞吐量。 |
| [^298] | [From Weight-Space Surgery to Contrastive Filtering: Post-Hoc Repair of LoRA Fine-Tuning Drift](https://arxiv.org/abs/2612.31817) | 本文发现多个自主权重编辑智能体独立运行均收敛到同一个作用于LoRA输入因子的闭式算子，并据此提出对比协方差过滤（CCF），可在保持任务准确率的同时有效修复4B至27B大模型的LoRA微调漂移，将通用文本KL漂移最多降低94%。 |
| [^299] | [Where to Recompute: Learning Recoverability for Compute-Efficient LLM Reasoning](https://arxiv.org/abs/2612.30824) | 提出RAVEC方法，通过学习前缀干预在选择后的修复收益与损害（即可恢复性价值），指导计算资源在何处重算，从而实现计算高效的大语言模型推理。 |
| [^300] | [DynaCAST: Intervention-Grounded State for Long-Horizon Language Agents](https://arxiv.org/abs/2612.30799) | DynaCAST 通过在可重置环境中执行目标、物理世界和路径干预来生成受控未来，为长时程语言智能体构建以干预为根基的持久目标、世界与计划状态，并实现组件级目标对全局递归度量的精确加性归因。 |
| [^301] | [Code as Policies via Geometry-Conditioned Branching and Evolution](https://arxiv.org/abs/2612.30258) | 提出了LOGIC框架，通过几何条件化的假设分支与进化机制，利用大语言模型从任务指令合成参数化的机器人控制程序，并借助环境执行反馈不断修正搜索空间以迭代优化策略。 |
| [^302] | [ASPIRE: A Weight-Space Programming System via Generalized Schur-Complement Absorption](https://arxiv.org/abs/2612.29914) | ASPIRE提出了一个基于广义Schur补吸收的权重空间编程框架，通过识别预训练神经网络中的功能冗余神经元并计算补偿性权重更新，实现新行为的精确写入同时保留现有能力。 |
| [^303] | [TriAD: A Tri-Mode Autoregressive-Diffusion Language Model](https://arxiv.org/abs/2612.29567) | TriAD通过低秩更新方法在冻结的自回归主干上实现AR生成、独立扩散和自推测解码三种模式，避免了昂贵的全量微调即可恢复扩散性能。 |
| [^304] | [What Your Policy Cannot See: Robot Data Curation via Observability Estimation](https://arxiv.org/abs/2612.29411) | 提出FOCUS信息论框架，通过条件互信息量化机器人演示数据中策略观测的可观测性，据此排序并过滤低可观测性演示，从而提升模仿学习的数据质量与策略性能。 |
| [^305] | [Modelling Templates: an open, object-oriented modelling language for engineers and agents](https://arxiv.org/abs/2612.29043) | 本文提出开放的面向对象建模语言Modelling Templates（.mt），以取代封闭的专有模型格式，使工程师和AI智能体能够直接、完整地读取与集成工程模型。 |
| [^306] | [Knowing That, Knowing How, Not Knowing When: Conditional Knowledge Failures in LLM Reasoning](https://arxiv.org/abs/2612.28209) | 该研究借鉴教育心理学框架，揭示大语言模型虽具备“知道是什么”（事实）和“知道怎么做”（程序）的能力，却普遍缺乏“知道何时用”（判断知识适用条件）的能力，常将知识错误套用于不合语境的场景，且这一错误倾向在推理开始前就由少数注意力头所决定。 |
| [^307] | [DuplexGUI: Benchmarking Full-Duplex Interaction for GUI Agents](https://arxiv.org/abs/2612.26760) | 提出DuplexGUI基准，首次在全双工交互场景下评估GUI智能体的响应性、主动性和任务协调能力，覆盖Web、移动和桌面三大环境。 |
| [^308] | [The Resource That Is Not on the List: Human Attention in an Operating System Layer for Agentic AI](https://arxiv.org/abs/2612.26007) | 该论文的核心创新是提出将人类注意力视为智能体AI操作系统层中一种可测量、可管理的调度资源，并通过46篇论文的探索性标注揭示当前研究记录对候选生成、推进、测试及预设成功标准等关键审查信息的报告严重不足，难以支撑对人类审查工作的系统化观测与管理。 |
| [^309] | [Smoke Before Fire: Sequential VLA Failure Detection for Timely Robot-Use Agent Intervention](https://arxiv.org/abs/2612.24820) | 提出ReSET——一种仅依赖二元回合级监督、基于自重置Shiryaev-Roberts递归的轻量级序列故障检测器，能够对冻结VLA策略实现早期故障检测并支持上层机器人使用智能体的及时干预。 |
| [^310] | [FIELD: A Prospective Cross-Sport Benchmark for Language-Model Forecasting and Information Use](https://arxiv.org/abs/2612.23783) | FIELD是一个前瞻性跨体育动态基准，通过在赛事开始前冻结预测和可观察信息记录，评估七个前沿语言模型在232场足球、篮球和棒球赛事上的预测质量与信息使用能力，发现最终结果预测表现最强而比分轨迹预测更难，且更好的轨迹预测与更好的预测质量相关。 |
| [^311] | [ExperienceCompiler: Grounding Agent Experience in Verified Instances](https://arxiv.org/abs/2612.22033) | ExperienceCompiler通过将智能体已解决任务的初始状态、可执行轨迹和验证后的最终状态存储为经验实例，并将其编译为与来源保持关联、可重放验证的参数化工具，相比散文式摘要将任务成功率提升超过50个百分点，同时解决了经验复用中收益归因、修订安全和工具越界调用的问题。 |
| [^312] | [PoFormer: Recurrent Pointer Addressing for Length Generalization](https://arxiv.org/abs/2612.19518) | PoFormer通过将循环状态分解为控制器状态和指针状态，并利用指针注意力头维护和更新活动地址，使Transformer能够精确遍历长序列并实现长度泛化。 |
| [^313] | [Mind the Gap: Unraveling Cross-Modal Interference and Evidence Attribution in Omni Models](https://arxiv.org/abs/2612.19105) | 该论文提出OEABench——一个包含5,154个问题、覆盖十项定向任务的细粒度证据归因基准，用于评估全模态模型联合使用跨模态证据并抵御跨模态干扰的能力，并借助选项来源标注将错误细分为片段关联错误、模态内幻觉与跨模态幻觉。 |
| [^314] | [RedRSI-Serve: A Trustworthy, High-Efficiency, and Self-Evolving Multi-Agent RSI System for Production LLM Serving](https://arxiv.org/abs/2612.18163) | 该论文提出RedRSI-Serve，一个面向生产级LLM服务的可信、高效、自演化的多智能体递归自我改进（RSI）系统，通过双演化工作流与并发的领域专用智能体流，解决了现有Infra RSI流水线脆弱、缓慢、无法适应瓶颈变化等问题。 |
| [^315] | [EvidenceQuest: A Woven, Deterministically Graded Benchmark for Reproducible Evaluations of Web Agents](https://arxiv.org/abs/2612.16826) | EvidenceQuest是一个由公共信息源证据链交织构建、采用无需LLM裁判的确定性评分器、并通过冻结快照实现完全可复现的巴西葡萄牙语网络智能体评估基准，有效隔离并验证了智能体的真实任务执行能力。 |
| [^316] | [FragMCTS: Fragment-Constrained LLM Sampling Guided by MCTS for Multi-Objective Molecule Generation](https://arxiv.org/abs/2612.16789) | FragMCTS将帕累托感知的蒙特卡洛树搜索与大语言模型分子采样相结合，在搜索过程中从生成分子中动态引入新片段以持续扩展片段库，突破了传统预定义片段库的封闭空间限制，实现高效的多目标分子生成。 |
| [^317] | [BRAVER: Animating RGB References into Reusable RGBA Videos](https://arxiv.org/abs/2612.16112) | BRAVER是首个统一的RGBA生成框架，无需输入蒙版即可实现文本条件RGBA生成、RGB图像引导动画和视频前景提取，并通过区域感知Alpha监督保留精细的边界和半透明细节。 |
| [^318] | [Each Base Learner Should Have Unique Features: Interpretable Stacked Generalization in Audio-based Developmental Health Screening](https://arxiv.org/abs/2612.15285) | 论文提出了每个基学习器拥有独特特征的新颖可解释堆叠泛化框架，并以此为核心构建了端到端的AI辅助幼儿发育健康语音筛查系统SABAY。 |
| [^319] | [CoSTA: Conversation State-Aware Routing for Multi-Turn Assistants](https://arxiv.org/abs/2612.15189) | CoSTA提出了一种会话状态感知的多轮对话路由方法，利用微调的开放权重路由器基于完整对话上下文（而非仅最新消息）为助手动态选择合适的模型层级，并证明结合对话上下文可使15个模型中的13个获得更高的路由准确率。 |
| [^320] | [AMODE: Action-Grounded Motion Decomposition for Efficient Visual World Models](https://arxiv.org/abs/2612.15008) | AMODE通过将状态转移锚定在先前的潜在状态上、仅预测动作驱动的残差运动更新，让基于TSSM的视觉世界模型能在稀疏低熵的运动表示上运行，从而实现大幅压缩隐藏维度、提升因果推理和控制的可靠性。 |
| [^321] | [Execution-Verified Multiagent Pipelines for Natural Language Visualization Code Generation](https://arxiv.org/abs/2612.13330) | 该论文提出了一种以“代码必须成功运行并生成图表”为交付标准的多智能体自然语言可视化代码生成框架，通过意图推断、数据关联、图表规划及四关卡执行验证与类型化修复机制，在 VisEval 上实现了 135/150 的首次可执行程序交付率，大幅超越基线极简编码智能体的 14/150。 |
| [^322] | [Decentralized Planning-Coordination Refinement via Exploration of Temporary Constraint Violations](https://arxiv.org/abs/2612.11549) | 提出了Compass框架，通过让智能体基于协调结果细化备选方案并允许临时约束违反，有效改进了去中心化规划与协调的效果。 |
| [^323] | [MusicJudge: A Benchmark for Music Aesthetic Evaluation of Human-Created and AI-Generated Vocal and Instrumental Music](https://arxiv.org/abs/2612.11348) | 该论文提出了MusicJudge基准，均衡覆盖人创作与AI生成、声乐与器乐共10,532条标注曲目，并首创了涵盖歌词、旋律、编曲、演唱、混音及总体质量的六维音乐审美评价框架。 |
| [^324] | [Cross-model Refusal Transfer](https://arxiv.org/abs/2612.11053) | CRT是一种无需梯度的方法，通过学习模型空间间的正交映射和闭式条件编辑，将已对齐模型的拒绝行为跨架构迁移到未对齐模型中，实现高达85.3%的安全率且不损害通用能力。 |
| [^325] | [Forensic Localization in LLM Multi-Agent Systems](https://arxiv.org/abs/2612.09438) | 该论文提出了LLM多智能体系统中的三级取证定位任务，通过追溯错误的工具调用以定位被入侵的源智能体、被利用的模块及携带恶意载荷的确切单元，并构建了首个取证定位基准MAFL-Bench。 |
| [^326] | [Text2EMG: Text-Conditioned Multichannel sEMG Generation via Flow Matching](https://arxiv.org/abs/2612.09418) | 本文提出Text2EMG框架，利用语义适配的词元序列条件化分层流匹配，从文本描述生成多通道表面肌电信号，并通过手部姿态提供运动一致性监督，同时借助配置感知的Ring适配实现跨电极配置的信号合成。 |
| [^327] | [Learning Before the Question: How Rewording Disrupts Latent Transfer](https://arxiv.org/abs/2612.09238) | 论文发现冻结模型在熟悉措辞下可达100%准确率，但问题重新措辞后骤降至平均1.68%，表明即使模型拥有回答问题所需的全部信息，重新表述也会破坏潜在知识迁移，而提供经验证的关键字段（如迷宫目标）可以恢复准确性。 |
| [^328] | [Fused Multi-Latent Reasoning: Unified Multimodal Reasoning in Latent Space](https://arxiv.org/abs/2612.07173) | 提出FMLR框架，利用融合的文本-视觉步骤表示监督学习潜在单元，将交错的文本-视觉推理序列压缩到潜在空间中，实现统一的多模态潜在推理。 |
| [^329] | [Neural Parametric Connectome: An Anatomically Grounded Auto-Decoder for Diffusion MRI Signal](https://arxiv.org/abs/2612.06669) | 该论文提出神经参数化连接组（NPC），一种基于解剖学基础的自动解码器，通过在1,015名HCP受试者上训练，能够估计任意位置、b值和梯度方向上的扩散MRI信号，克服了传统球谐插值表示受限、稀疏噪声采样下性能退化且缺乏群体先验的缺陷。 |
| [^330] | [OverReach: Permitted MCP Tool Calls That Reach Beyond the Grant](https://arxiv.org/abs/2612.04826) | 本文提出OverReach测量方法，发现即使MCP网关按照最小权限策略放行了工具调用，后端因解析关联对象仍可能导致“越权”，在四个真实后端上验证了该漏洞，例如在Gitea上读取到其他用户的私有议题。 |
| [^331] | [Can the General Public Teach Robots Using Vision-Language-Action Models? A Study on the Utility of VLAs and Data Collection Interfaces for Diverse User Populations](https://arxiv.org/abs/2612.02385) | 本研究通过针对年轻人和老年人的被试内实验发现，普通大众更倾向于自己动手完成操作任务而非指挥VLA控制的机器人，且手动操作相比口头指导具有更低的工作负荷和更高的信任度。 |
| [^332] | [ScaleTrojan: Uncovering Backdoor Vulnerability in Visual Autoregressive Text-to-Image Generation](https://arxiv.org/abs/2612.01780) | 提出首个针对视觉自回归（VAR）文本到图像生成模型的后门攻击框架ScaleTrojan，系统揭示了该类模型的安全漏洞，并发现全尺度监督和交叉注意力注入是实现高效后门攻击的关键因素。 |
| [^333] | [Manufactured Matches: Generative Face Restoration Inflates False Alarms in Open-Set Low-Resolution Recognition](https://arxiv.org/abs/2612.01644) | 生成式人脸修复不仅无法恢复低分辨率丢失的身份信息，还会在开放集识别中放大误报——参考引导的修复会把参考对象的身份“强加”到陌生人脸上，使其被误接受的概率比系统1%的误报率高出6至14倍。 |
| [^334] | [Constella:Learning What Goes Where through Configurational Binding in Vision-Language Models](https://arxiv.org/abs/2611.36163) | 提出Constella后训练框架，通过特权教师上下文中的构型绑定与在线自蒸馏增强视觉-语言模型的空间推理能力，并借助梯度分解在空间适配的同时保持模型通用能力。 |
| [^335] | [ReCon: Toward Balanced Learning under Inter-Context and Context-Memory Conflicts](https://arxiv.org/abs/2611.35803) | ReCon提出了一种类型感知的RLVR框架，通过检测上下文间冲突与上下文-记忆冲突之间的优势信号不平衡并加以校正，在混合冲突场景下实现跨冲突类型的均衡学习。 |
| [^336] | [Boundary Fragility in Chunked Robot Manipulation and Post-Training](https://arxiv.org/abs/2611.35684) | 该论文揭示分块开环机器人操作的失败并非源于平滑运动中误差的均匀累积，而是特定发生在物理接触边界与决策分支边界，通过接触前限制延迟增益、压缩后探测位移回撤等针对性干预，可将异步完成率从41.4%大幅提升至90.6%。 |
| [^337] | [A New Perspective on ANN-to-SNN Conversion: Hardware-Aligned Multi-Threshold Neuron Dynamics for Neuromorphic Inference](https://arxiv.org/abs/2611.30277) | 该论文提出PRIME框架，从硬件数据表示的视角重新设计多阈值并发脉冲神经元动力学，以残差膜电位放大机制替代传统率编码，消除ANN到SNN转换中的信息与计算冗余，在保证精度的同时提升神经形态推理效率。 |
| [^338] | [Neurodegenerative Differential Diagnosis with Knowledge-enhanced Structural Reasoning](https://arxiv.org/abs/2611.27427) | 提出了知识增强结构化推理框架KnowSR，通过将多模态患者表征与基于文献的疾病知识库（疾病原型、带符号证据方向和两两诊断关系）对齐，注入结构化疾病证据并在稀疏鉴别图上进行关系推理，从而提升神经退行性疾病的鉴别诊断能力。 |
| [^339] | [MADJEPA: Enhanced Multi-Stage Joint-Embedding Predictive Architecture for Medical Anomaly Detection](https://arxiv.org/abs/2611.25194) | 该论文提出了MADJEPA，一种基于增强型多阶段联合嵌入预测架构的医学图像异常检测器，通过I-JEPA训练、目标编码器蒸馏和伪异常分类的多阶段训练流程，仅使用健康患者数据即可学习正常性的强表征并实现鲁棒的异常检测。 |
| [^340] | [PBit1: One Programmable P-Bit per Parameter - A Finite-Control Representation of Pretrained Networks](https://arxiv.org/abs/2611.19588) | PBit1为预训练网络的每个学习参数分配一个可编程p比特，通过12比特命令设置概率、共享仿射范围映射和时序观测重建权重，在无需微调的情况下以极小的质量损失（如GPT-2困惑度仅增加0.66%）实现了整模型的有限控制表示，并通过敏感度策略将重建观测次数减少41.7%。 |
| [^341] | [MechFoundry: An agentic loop that poses and performs engineering analyses and optimization of real-world objects](https://arxiv.org/abs/2611.14571) | MechFoundry构建了一个无需人类参与的智能体循环，能够从物体的文字描述出发，自动完成形状生成、载荷工况设定、材料分配、非线性结构求解与设计优化的完整工程分析流程。 |
| [^342] | [No finite rulebook can certify every safe program: an impossibility theorem for gatekeeping AI agents](https://arxiv.org/abs/2611.13367) | 本文证明了一个不可能性定理：由于机器可检验的证据只能确认有限记录所能确定的内容，而“从不”与“最终”类性质无法被有限记录确定，因此不存在完备的有限规则手册能认证所有安全程序——禁止性规则只能单向地发现违规却无法永久放行安全程序，保密性与响应性规则则连违规都无法可靠判定。 |
| [^343] | [PharmAgents2: Towards Autonomous End-to-End Drug Discovery](https://arxiv.org/abs/2611.07653) | 该论文提出了PharmAgents2——一个将Paper2Skill知识提取与自我扩展式并行探索相结合的自主端到端药物发现系统，在新基准PharmAgents-Bench v0.1及三项真实世界研究中均取得了领先表现。 |
| [^344] | [LatentTriad: Pre-Action Risk Representations for Malicious Agent Skill Detection](https://arxiv.org/abs/2611.05088) | LatentTriad 的核心创新在于：不依赖字符串模式匹配或昂贵的动态执行，而是在输出 token 被执行之前直接探测大语言模型隐藏层中的动作前风险表征，从而以轻量、可扩展的方式在大规模技能生态中检测恶意智能体技能。 |
| [^345] | [Fast and accurate neural triage decoding of ultra-high-rate quantum LDPC codes](https://arxiv.org/abs/2610.40490) | 该论文提出“神经分诊译码”框架，利用综合征一致性自适应分配神经网络的计算量，首次实现了超高速率量子LDPC码的快速且高精度译码，为容错量子计算提供了低延迟的实用译码方案。 |
| [^346] | [Why Are LLMs Confidently Wrong? Correcting Overconfident Errors via Causal Head Intervention](https://arxiv.org/abs/2610.34994) | 提出CoCHI框架，通过识别并干预导致过度自信错误的模型内部因果注意力头，从机制层面改善大语言模型的校准，在保留正确预测的同时减少过度自信错误。 |
| [^347] | [From Prose to Properties: Testing Research Claims with ARATest for Agent-Native Science](https://arxiv.org/abs/2610.30495) | 该论文提出 ARATest，一个基于属性的测试库，通过将研究论断抽象为可执行的“属性骨架”并配合类型化声明、共享案例类型和三值判定语义进行自动化检验，使 AI 智能体产生的研究论断变得可测试、可证伪，从而解决验证速度跟不上论断产出速度的问题。 |
| [^348] | [RefCraft: Benchmarking Visual-Reference-Conditioned Agentic Generation through Web Development](https://arxiv.org/abs/2610.26826) | 该论文提出了RefCraft基准，包含300个将自然语言指令与参考网页截图相结合的多模态网页开发任务，用于评估智能体选择性地解读视觉参考并迭代优化生成结果的能力。 |
| [^349] | [Large-scale biomedical RAG: Corpus scaling, document representation, and efficiency trade-offs](https://arxiv.org/abs/2610.26339) | 该论文通过控制性实验系统研究了语料库规模扩展对生物医学RAG系统的影响，发现小规模语料下的优势在大规模下未必持续存在，且摘要与全文表示的优劣取决于证据对齐情况，为大规模生物医学RAG系统的文档表示选择与效率权衡提供了实证指导。 |
| [^350] | [Revealing what benchmark scores hide: Jointly measuring the breadth and reliability of LLM capabilities using accessibility profiles](https://arxiv.org/abs/2610.24957) | 该论文提出“可及性”概念——即模型在语义等价的多种问题表述下成功的概率——并通过其分布同时刻画大语言模型能力的广度与可靠性，揭示传统基准测试单一分数所掩盖的能力结构差异。 |
| [^351] | [When the Editing Intent Is Split: A Cross-Modal Jailbreak Attack for Large Image Editing Models](https://arxiv.org/abs/2610.23909) | 提出了分裂意图越狱攻击（SIJA），通过将有害编辑意图分裂到文本与视觉两个模态中规避安全检测，成功攻破最先进的图像编辑模型，攻击成功率最高达91.38%，并发布了配套的安全评估基准SI2ESBench。 |
| [^352] | [Rethinking GRPO for Large Reasoning Model Safety Alignment](https://arxiv.org/abs/2610.23085) | 本文揭示了GRPO用于安全对齐时的优势坍缩和不安全多样化两种失败模式，并提出包含安全信号恢复（SSR）与安全-效用解耦对齐（SUDA）的Beacon方法来恢复安全学习信号，提升大型推理模型的安全性。 |
| [^353] | [From Unreliable to Usable: Decomposing Failure Modes and Confidence Signals in LLM Entity Extraction - Evidence from Cyber Threat Intelligence](https://arxiv.org/abs/2610.20417) | 该论文通过对新一代低成本与旗舰级大语言模型在354个网络威胁情报事件上的预注册冻结评估，发现实体抽取的不可靠性在所有模型层级均持续存在（精确率仅0.03-0.34且校准误差高达0.53-0.94），并揭示主导性失败并非幻觉，同时探索了置信度信号能否将不可靠输出转化为可用输出。 |
| [^354] | [Rethinking Prediction Horizons: Decoupling Model Queries from State Updates in Few-Step MeanFlow](https://arxiv.org/abs/2610.20071) | 该论文在少步MeanFlow采样中解耦了模型查询区间与状态更新时长，发现预测视野对生成质量的影响并非仅由查询时间决定，还依赖于进入查询的状态分布——中点视野收益随早期引导设置的变化可从0.109显著增大至1.308 FID。 |
| [^355] | [PulseBound: Future-Beat State Forecasting Under an Explicit Information Boundary](https://arxiv.org/abs/2610.12010) | PulseBound 通过仅前缀归一化、后缀替换和对齐掩码建立显式的存储窗口信息边界，解决了 PPG 预测性表征学习中的因果信息泄露问题，实现了存储后缀不变性。 |
| [^356] | [SLVR: Structured Latent Visual Reasoning via Human-like Reasoning Flows](https://arxiv.org/abs/2610.10563) | 提出SLVR训练框架，将多模态推理组织为规划、定位、证据选择和推理整合等类型化的潜在阶段，在无需自回归生成显式推理步骤、不增加推理成本的前提下，使模型依赖任务相关的视觉证据而非语言先验来回答视觉推理问题。 |
| [^357] | [Denoising Blocks, Not Tokens: Efficient Compressed Continuous Diffusion with Branching Token Realization](https://arxiv.org/abs/2610.09311) | 提出分支潜在扩散，通过将1024个词元压缩为64个块潜在表示（16倍压缩），并由并行运行的局部自回归分支进行词元解码，大幅提升扩散语言模型的生成效率。 |
| [^358] | [First-Order Steering: Translating Weight Adaptation into Activation Steering](https://arxiv.org/abs/2610.04283) | 该论文提出“一阶引导”方法，将激活引导表述为权重更新矩阵的一阶近似，把模型合并中的权重自适应转化为可组合的引导向量，从而实现推理时对多种目标行为的同时控制。 |
| [^359] | [Depth as Time in One-Step Generative Models](https://arxiv.org/abs/2610.03626) | 该研究发现多步扩散的去噪计算会在一步生成模型单次前向传播的网络深度中展开，且这种深度方向上的计算取决于流映射所训练的传输任务。 |
| [^360] | [Reconstruct, Practice, Go Real: Guided Self-Improvement for Embodied Agents](https://arxiv.org/abs/2610.02204) | 提出RPG框架，通过在仿真中重建练习任务、利用执行反馈与仿真状态诊断失败，进而自动改进技能库和系统提示词，实现无需更新模型权重的机器人执行系统自主自我提升。 |
| [^361] | [FedMIX-P: Mixing Local and Global Preconditioners for Federated Vision and Language Model Training](https://arxiv.org/abs/2610.01515) | 提出联邦训练方法 FedMIX-P，在每个本地步骤中混合共享与本地预条件子，在保留本地自适应能力的同时将算子失配均方值降低 λ² 倍，并在随机梯度和部分参与下为平滑非凸目标建立了 O(R^{-1/2}) 的驻点收敛界。 |
| [^362] | [SpikeMoE: Brain-Inspired Competitive Routing for Flexible Spiking Mixture-of-Experts](https://arxiv.org/abs/2610.01418) | 提出SpikeMoE框架，通过受海马CA1区竞争-抑制机制启发的脉冲k-WTA路由器（含侧向抑制与不应期），将神经元尺度的脉冲动力学与模型尺度的专家选择相结合，并支持缺失模态建模，实现灵活的脉冲混合专家架构。 |
| [^363] | [Screw Attention: Rigid-Body Algebra Inside a Transformer](https://arxiv.org/abs/2610.00904) | 提出螺旋注意力层，将token间关系建模为空间变换与关节螺旋，使消息传递天然具有坐标系等变性，且单层即可表达刚体力学速度递归，在仿真操作任务上达到或超越同规模基线方法。 |
| [^364] | [Spatial Strategies, Not Actions: Vector-Quantized Geodesics as Tools for LLM-Driven Agents](https://arxiv.org/abs/2610.00613) | 提出将测地线轨迹经向量量化并以自然语言描述为“工具”，由LLM作为高级协调器在线选择工具来驱动空间智能体，把学习解耦为无监督的工具发现与LLM层面的推理决策两个层次。 |
| [^365] | [The Life Cycle of a Massive Activation: Stochastic Birth, Weight-Decay-Driven Growth, and Competitive Consolidation](https://arxiv.org/abs/2610.00423) | 该论文首次完整刻画了大规模激活的生命周期——陷阱通道随机诞生并早期稳定，权重衰减因果性地驱动全局激活规模的更替，最终陷阱通过竞争集中到少数冗余通道上完成巩固。 |
| [^366] | [Zero2Repo: Can Coding Agents Build Repositories from Scratch?](https://arxiv.org/abs/2609.38269) | 提出 Zero2Repo 基准，通过语言无关的自动化流水线将真实的开源项目转化为“从零构建完整代码仓库”的任务，并以可执行验收测试和对抗性验证来严格评估编程智能体的从零构建能力。 |
| [^367] | [LatentSift: Policy-State Filtering for Token-Efficient Verification of Software Engineering Agents](https://arxiv.org/abs/2609.36371) | LatentSift复用策略自身生成的隐藏状态构建正负样本库来过滤候选轨迹，无需额外的LLM验证推理，从而大幅降低软件工程智能体验证阶段的token消耗。 |
| [^368] | [TokenCast: Forecasting Token Consumption During LLM Agent Execution](https://arxiv.org/abs/2609.35760) | 提出TokenCast方法，通过学习可组合的执行片段成本表示来预测LLM智能体执行任务时的Token消耗，并随执行进展动态刷新预测，无需额外的LLM调用。 |
| [^369] | [CTP-FL: Common-Trajectory Gradient Prediction for Federated Learning](https://arxiv.org/abs/2609.35130) | CTP-FL 让所有客户端沿一条由当前全局模型和上次聚合方向共同预测的共享轨迹评估 K 个随机梯度并上传均值，替代各客户端独立本地更新，从而在数据异构下使聚合更新更接近全局目标的真实梯度，实现通信高效的联邦优化。 |
| [^370] | [CoHuB: A Simulation Benchmark for Multi-Humanoid Collaboration](https://arxiv.org/abs/2609.34782) | CoHuB是一个多人形机器人协作仿真基准，提供涵盖物体交接、共同搬运等协作模式的10个任务以及通过多操作员VR遥操作收集的自我视角同步演示，实验表明多人形机器人间的运动协调仍面临重大挑战。 |
| [^371] | [Modeling Whole-Slide Images as Dynamic Tumor Microenvironment Fields](https://arxiv.org/abs/2609.34451) | 提出了受反应-扩散启发的TMEvolve框架，将全切片图像建模为离散patch图上的动态肿瘤微环境场，通过可学习的图离散化演化过程捕捉微环境区域的空间相互作用，从而改进弱监督的WSI分析。 |
| [^372] | [CORTEX: Learning to Share and Specialize in Dense Language Models](https://arxiv.org/abs/2609.34449) | CORTEX是一个受学习动态启发的模块化框架，通过将可训练矩阵划分为参数组并基于领域条件梯度相似性学习模块分配，使稠密语言模型在内部自动实现知识共享与领域专业化的平衡。 |
| [^373] | [From Granular Revision Operations to Meaningful Revision Units: Evaluating LLMs for Revision Boundary Detection](https://arxiv.org/abs/2609.33720) | 本研究评估了大语言模型从细粒度修改操作中识别有意义修改单元边界的能力，发现即使在提供修改上下文和任务指令的情况下，提示式LLM仍未能超越简单的邻近度启发式基线（macro-F1=.825），而对Qwen3-32B的微调则展现出提升潜力。 |
| [^374] | [Claim-Aware Data Systems: Managing Capability Claims as Stateful Views for Composite AI Pipelines](https://arxiv.org/abs/2609.33505) | 该论文提出“声明感知数据系统”的新范式，将带证据支撑的能力声明作为算子谱系之上的一等有状态目录视图进行管理，使复合AI管道中各子系统的真实贡献可被独立追踪和评估，避免端到端指标掩盖对回退求解器的隐性依赖。 |
| [^375] | [The Commit-Abstain Circuit: Why Language Models Hallucinate Instead of Abstaining](https://arxiv.org/abs/2609.32964) | 该论文通过机制分析识别出语言模型内部的“承诺-弃权回路”（CAC），揭示了幻觉产生的内在机制：促进承诺的组件在早期层中不断积累自信信号，而促进弃权的组件作用较晚且纠正不足，导致模型在信息不足时仍倾向于给出自信答案。 |
| [^376] | [PrismQuant: Optimal Null-Space Rotations for Grouped Quantizers](https://arxiv.org/abs/2609.32429) | PrismQuant提出了一种量化器感知的旋转框架，通过将旋转设计表述为Ky Fan迹最大化并推导出可证明最优的闭式解，将激活主特征空间与非对称分组INT4量化的常数组子空间精确对齐，从而在不扩大组内数值范围的前提下提升低比特量化效果。 |
| [^377] | [HEXIS: Compiling Skills into Extended Finite State Machines](https://arxiv.org/abs/2609.30123) | HEXIS将智能体技能编译为扩展有限状态机，通过知识与控制流分离、局部指令引导状态内推理、显式转移条件控制流程，并借助增量编译器对齐开发轨迹以补全缺失的操作和依赖关系。 |
| [^378] | [Control the Harness, Control the Cost: Routing and Governing AI Coding Agents in the Enterprise](https://arxiv.org/abs/2609.28919) | 本文提出一个配备校准概率分类器Jev的快速可定制路由器，使企业能够治理AI编程代理运行框架的模型选择与缓存决策，从而有效控制成本。 |
| [^379] | [Towards Adaptive Interaction Strategies for Human Companion Robot via Deep Reinforcement Learning](https://arxiv.org/abs/2609.25031) | 提出基于深度强化学习的人机陪伴策略，通过定义交互空间作为状态空间并结合MPPI控制，使移动机器人能够根据环境和情况动态调整跟踪位置，突破了传统固定位置跟踪的局限。 |
| [^380] | [ModaLens: Measuring Image Sensitivity in Report-Conditioned Medical VLMs](https://arxiv.org/abs/2609.15635) | 提出 ModaLens 配对图像替换审计方法，发现医学视觉语言模型在有报告可用时对图像替换的敏感性显著降低（4.26% 对 20.94%），表明模型在有报告时较少依赖图像。 |
| [^381] | [Forward-Facing Near-Infrared Adds Little to Colour for Farm-Machinery Traversability: A Site-Disjoint Evaluation of Sensor-Dependent Spatial Leakage](https://arxiv.org/abs/2609.13265) | 该研究发现，在严格消除空间数据泄漏后，前向近红外成像在白天农业机械可通行性判断中并不比标准彩色相机更优，此前报告的近红外优势实为场地相关的数据泄漏伪影。 |
| [^382] | [Learn the Solid, Not the File: Canonical Inputs for Neural Networks on CAD Boundary Representations](https://arxiv.org/abs/2609.11573) | 该论文揭示了现有B-rep编码器面对同一实体的不同表示时性能会灾难性崩溃，并提出了一种从实体本身派生节点、特征和坐标系的规范区域图输入表示，使神经网络对B-rep变化具有不变性。 |
| [^383] | [Forward-Free LLM Depth Pruning via Weight Redundancy](https://arxiv.org/abs/2609.09883) | 提出了一种无需前向传播的深度剪枝方法WRP，通过直接从模型权重中估计层间冗余（比较注意力输出与MLP下投影权重的相似性）来选择剪枝块，无需校准数据即可达到接近基于激活方法的性能。 |
| [^384] | [CUA-Universe: A Scalable and Dynamic Environment for Hybrid GUI+CLI Agents](https://arxiv.org/abs/2609.05374) | CUA-Universe 提出了一个可扩展的环境到数据流水线，将真实桌面软件自动转化为同时支持 GUI 和 CLI 的混合智能体环境，解决了现有计算机使用智能体难以在共享应用状态上协同运用视觉界面与命令行操作的问题。 |
| [^385] | [Plan Pointers and Record-Directive Form in Budgeted Verification of Inherited Agent Memory](https://arxiv.org/abs/2609.03450) | 该论文通过十二项注册研究发现，写入智能体记忆库的指令形式（准则、裸ID或指针）会以高度模型依赖的方式显著影响预算受限下的记录选择，长度匹配准则可带来35分的提升，但附加ID可能完全抵消准则的效果。 |
| [^386] | [Scalable Kronecker-Fisher Approximation: Efficient Hessian Analysis for Billion-Parameter Language Models Compression](https://arxiv.org/abs/2609.02451) | 本文提出一种可扩展的Kronecker-Fisher近似方法，无需存储完整Fisher矩阵即可对十亿参数语言模型进行高效Hessian分析，发现值投影层是最脆弱的组件，为混合精度分配等压缩与优化策略提供了实用的理论工具。 |
| [^387] | [Designing Proactive Thought Partners for Writing](https://arxiv.org/abs/2609.01588) | 本文提出并探索了“主动式思维伙伴”的设计空间——一种能在写作过程中主动提供可定制高层次认知支持的AI智能体，通过一周的部署研究发现用户会以前瞻性规划配置支持、将建议用于创意生成与自我监控，并重视轻量级的视觉呈现。 |
| [^388] | [A Mathematical Theory of Reusable Neural Bases for Network Compression](https://arxiv.org/abs/2609.01550) | 该论文提出线性可复用神经基底架构（LRNBA），通过将网络块表示为共享神经基底的线性组合，在保持稳定训练的同时大幅压缩参数并降低内存成本，使模型在相同参数预算下能够构建更宽更深的网络。 |
| [^389] | [TimeSteer: Inference-Time Speech Scheduling in Joint Audio-Visual Diffusion Models](https://arxiv.org/abs/2609.01277) | 提出TimeSteer——一个无需训练的框架，利用对时间敏感的交叉注意力头定位每条话语的隐含源区间，并借助干净潜变量的耦合结构，在推理时将音视频扩散模型生成的语音精确调度到用户指定的时间区间内。 |
| [^390] | [Measurement-Budget Allocation in Quantum Learning with Finite-Shot Generalization Guarantees](https://arxiv.org/abs/2608.24891) | 该论文首次系统研究了量子学习中固定测量预算在训练态数量与每态测量次数之间的最优分配问题，证明了有限测量条件下的免分布泛化界，并推导出与数值最优值相差不到 0.1% 的闭式分配规则，实现 $B^{-1/4}$ 的最坏情况收敛速率。 |
| [^391] | [Disentangled Skill Representations for Predictive Human Modeling](https://arxiv.org/abs/2608.23776) | 本文提出了SAIL方法，通过解缠的可解释技能表征和反事实子技能交换，实现对人类技能的鲁棒建模和跨情境行为预测。 |
| [^392] | [Constraint-Aware Synthetic Tabular Data Generation via Inter-Column Constraint Discovery with LLM Agents](https://arxiv.org/abs/2608.15109) | 本文提出了一种基于LLM代理的约束发现与后处理工作流，能自动发现并强制执行表格数据中的方程、线性不等式和逻辑依赖，实现零违规的合成数据生成。 |
| [^393] | [CORA-Diff: Confidence-Oriented Residual Acceptance for Efficient Diffusion Language Model Inference](https://arxiv.org/abs/2608.11235) | 提出一种无需训练的CORA-Diff方法，利用原生轨迹信号中的置信度和持续性门控来识别并仅处理未稳定的残差位置，从而在不修改模型或得分的情况下加速扩散语言模型推理。 |
| [^394] | [CoRE: Consensus Rewards via Equilibrium for Test-Time Reinforcement Learning](https://arxiv.org/abs/2608.09324) | 该论文提出CoRE方法，将测试时强化学习中的多数投票替换为基于图结构与复制者动态的均衡共识奖励机制，实现精细化伪标签、分级奖励和凝聚度门控，并从理论上证明其严格推广了多数投票且置信度校准可降低恢复正确少数派的阈值。 |
| [^395] | [CogVis: Must Open-Vocabulary Change Detection Perceive the Scene Anew for Every Query?](https://arxiv.org/abs/2608.06150) | 受人类视觉认知机制启发，CogVis通过一次性的类别无关变化先验计算和语义记忆校准，将场景级时间感知与查询特定决策解耦，使开放词汇变化检测无需为每个查询重复感知场景。 |
| [^396] | [Diffusion Policy with Behavioral Advantage Correction for Offline Reinforcement Learning](https://arxiv.org/abs/2608.02332) | 该论文提出将行为优势修正的策略评估（BAC-PE）与扩散模型相结合的离线强化学习方法，利用行为策略的Q函数修正学习策略的Q值估计，并通过扩散模型的分布匹配进行策略正则化，从而有效缓解分布偏移引起的悲观保守性和过估计偏差。 |
| [^397] | [SpatialCLI: Learning to Reason With Spatial Tools, Then Without Them](https://arxiv.org/abs/2607.27703) | 该论文提出SpatialCLI框架，通过“调用—学习—内化”三阶段，让视觉语言模型先将专用视觉模型作为空间工具增强感知，再借助冷启动SFT与智能体强化学习优化工具使用，最终通过轨迹言语化内化专业感知能力，实现无需工具的任务级空间推理。 |
| [^398] | [A Negative-Control Protocol for Clinical EEG Foundation-Model Benchmarks: Dataset Identity and External-Cohort Stress Testing](https://arxiv.org/abs/2607.24519) | 该论文提出了一种阴性对照协议，证明脑电图基础模型的性能提升可能源于数据集身份识别而非实际泛化能力，并通过外部队列压力测试验证了这一现象。 |
| [^399] | [A Human-Augmenting Agentic Workflow for Observational Causal Inference](https://arxiv.org/abs/2607.22443) | oci-agent 是一个人类在环的开源智能体工作流，通过自动化协变量平衡检验、倾向得分修剪和敏感性分析等繁琐环节，让研究者能够专注于观察性因果推断中的问题构建与假设审视。 |
| [^400] | [Precise but Uncoupled: Do Multi-Agent Systems Correct Errors More Reliably with a Dedicated Reviewer Agent?](https://arxiv.org/abs/2607.15388) | 研究发现，尽管专职审稿代理能提供更精确的反馈并提高即时纠正率，但同伴讨论机制在大多数基准上最终取得了更高的准确率，揭示了反馈精确度与最终纠错效果之间的脱节。 |
| [^401] | [Track, Rank, Crack: Epistemic Working Memory Scales Multi-Hop Reasoning in Language Agents](https://arxiv.org/abs/2607.12267) | SLEUTH通过结构化的认知工作记忆（已确认事实、按证据排序的假设、驱动行动的开放问题）将语言智能体的调查状态显式化，解决了推理链增长导致的上下文稀释问题，在五个多跳推理基准上显著超越现有基线。 |
| [^402] | [Same Stories, Different Journeys: Exploring Persona-Grounded Conversational Agents for Supporting Career Exploration with Peers' Posts](https://arxiv.org/abs/2607.11039) | 本研究开发了基于同龄人求职帖子构建人设并遵循自我决定理论的对话代理JobMate，相比静态浏览帖子，它通过支持案例选择与持续提问，帮助年轻求职者更好地完成职业探索中的意义建构，减少隐性焦虑。 |
| [^403] | [LLMs as a Jury: Cross-Model Consensus Can Outperform Process Reward Models for LLM Reasoning](https://arxiv.org/abs/2607.10139) | 本文提出利用跨模型共识作为推理时验证信号，通过多个独立训练模型对答案的一致性选择正确答案，在竞赛数学上达到接近神谕选择器的性能，其核心机制是错误去相关。 |
| [^404] | [Where Knowledge and Authority Sit Changes What an Agent Benchmark Can Resolve](https://arxiv.org/abs/2607.02975) | 该论文提出 Incognita 基准，通过将客服任务的知识、工具和权限从集中式接口分散到不同人员（社会化访问）来保持任务与成功标准不变，发现这种访问分布的改变会降低所有受测大模型智能体的成功率，同时能更好地区分不同模型的能力差异。 |
| [^405] | [A Constrained Framework for Agentic Web Data Collection with a Page-Wide Evidence Check](https://arxiv.org/abs/2607.00035) | 该论文提出一种将配置、检查、门控与审查显式化的智能体网络数据收集约束框架，并证明页面级证据检查能有效检测错误标题和被篡改的输出，而传统评分门控对此完全失效。 |
| [^406] | [UCOB: Learning to Utilize and Evolve Agentic Skills via Credit-Aware On-Policy Bidirectional Self-Distillation](https://arxiv.org/abs/2606.29502) | UCOB提出信用感知的在策略双向自蒸馏框架，以同一任务和锚点状态下回报更高的上下文视图作为局部教师，学习何时利用智能体技能并纠正误导性技能使用，进而通过效用感知的技能更新与反思自训练实现技能演化。 |
| [^407] | [Making AI Scientists Auditable from Evidence to Claim](https://arxiv.org/abs/2606.18874) | 本文提出Xcientist系统，基于共享证据图谱提出设计变更并在每次修改时将代码实现与实验结果同研究提案逐一核对，实现AI科学家从证据到结论的全流程可审计，将不可验证的审计记录比例降至7.2%，远低于其他系统的41.8-58%。 |
| [^408] | ['AI Alignment' Encompasses Competing Technical Priorities](https://arxiv.org/abs/2606.14315) | 论文指出“AI对齐”一词实际涵盖多个相互竞争的概念，同一干预措施在不同对齐理念下可能效果截然相反，因此研究者应明确区分政策分歧、方法论分歧，以及作为高层理想的“对齐”与实证中的“对齐代理指标”。 |
| [^409] | [Beyond a False Sense of Security: RL-Induced Optimization Resistance Complements Adversarial Robustness](https://arxiv.org/abs/2606.12251) | 该研究发现强化学习训练本身即可使图像分类器产生优化抗性，无需任何额外防御机制，就能将CIFAR-10上的PGD对抗准确率从5%提升至56%，且干净准确率仅损失2-3%，其原理在于RL使输入梯度更小且方向稳定性更低，从而阻碍攻击优化。 |
| [^410] | [Safety is Contextual, LLM-Judges Are Not: Navigating the Rigid Priors of Evaluators](https://arxiv.org/abs/2606.07874) | 本研究揭示了LLM安全裁判存在僵化的先验，当上下文信息或安全定义偏离其内部先验时往往无法更新评估，暴露了其作为大规模安全评估工具的关键局限。 |
| [^411] | [Samudra 2: Scaling Ocean Emulators across Resolutions](https://arxiv.org/abs/2606.02610) | Samudra 2 通过采用更宽的 U-Net 主干网络（含改进的 ConvNeXt 风格模块）以及根据预测误差动态重加权各输出通道的损失函数，克服了首个自回归海洋神经模拟器 Samudra 的方差坍缩和印记伪影两大长期失效模式，实现了海洋模拟向更高分辨率的扩展。 |
| [^412] | [Modeling Depth Ambiguity: A Mixture-Density Representation for Flying-Point-Free Depth Estimation](https://arxiv.org/abs/2606.02552) | 提出混合密度表示MDA，让模型为每个像素预测多个深度假设及其概率，从而从根本上消除深度估计中物体边界处的“飞行点”伪影。 |
| [^413] | [The Future of Facts: Tracing the Factual Generation-Verification Gap](https://arxiv.org/abs/2605.27564) | 该论文追踪了四个开源模型家族在知识获取、持续学习和知识更新三个训练阶段中生成与验证能力的发展，发现事实知识的验证能力总是先于生成能力被习得、对持续学习更鲁棒，且事实更新会使模型陷入同时认可新旧答案的“多元宇宙”状态。 |
| [^414] | [Diff-Instruct with Diffused Reward: Towards Principled One-step Generator RL](https://arxiv.org/abs/2605.24001) | 该论文提出 DIDR 框架，通过积分 KL 散度最小化，将 RLHF 最优的奖励倾斜干净图像分布沿扩散轨迹传播到所有噪声水平，解决了现有一步生成器强化学习中终端奖励优化与生成动力学不匹配导致以图像保真度换取奖励提升的问题。 |
| [^415] | [RMA: Context-Orchestrated Research Math Agents](https://arxiv.org/abs/2605.22875) | RMA 提出了一个面向长程数学证明开发的智能体框架，通过持久化类型化研究存储库与上下文编排器来维护正确的语义状态，从而避免研究级证明出现局部可信但全局不完整的问题。 |
| [^416] | [Spectral Unforgetting: Post-Hoc Recovery of Damaged Capabilities Without Retraining](https://arxiv.org/abs/2605.20296) | 该论文发现单次微调更新在奇异值空间中可分解为任务对齐的尖峰与符合Marchenko-Pastur分布的噪声主体，据此提出DG-Hard方法，仅凭微调前后两个模型检查点、无需原始训练数据即可事后恢复被灾难性遗忘损害的能力，同时保留目标任务收益与附带技能提升。 |
| [^417] | [SD-Search: On-Policy Hindsight Self-Distillation for Search-Augmented Reasoning](https://arxiv.org/abs/2605.18299) | SD-Search 通过在线策略后见之明自蒸馏，让单一模型同时扮演仅见当前上下文的学生与利用后见信息指导的教师，从策略自身生成步骤级监督信号，无需外部教师模型或额外标注即可改善搜索增强推理中的查询信用分配。 |
| [^418] | [Entropy-Gradient Inversion: Moving Toward Internal Mechanism of Large Reasoning Models](https://arxiv.org/abs/2605.17770) | 该论文识别并正式定义了词元熵与logit梯度之间稳健负相关的“熵-梯度反演”现象，将其作为大型推理模型推理能力的几何指纹，并据此提出CorR-PO方法，把这一特征嵌入强化学习奖励正则化，从而摆脱对昂贵外部验证器的依赖、实现更稳定的推理优化。 |
| [^419] | [SkillFlow: Flow-Driven Recursive Skill Evolution for Agentic Orchestration](https://arxiv.org/abs/2605.14089) | SkillFlow提出了一个基于流的智能体编排框架，以可训练的Supervisor配合温度调节轨迹平衡（TTB）目标，实现有原则的递归技能演化与自动化任务编排，解决了策略坍缩、高梯度方差和信用分配不透明等关键问题。 |
| [^420] | [KV-Fold: Beyond Chunked Prefill with Manipulable KV State](https://arxiv.org/abs/2605.12471) | KV-Fold将LLM推理统一建模为分块递归变换框架，揭示了一个关键发现：KV缓存压缩的时机至关重要——预填充过程中的逐步压缩会累积误差（相对误差达1.81%），而完成后压缩可保持精度，且激进地只保留极少量KV位置（如32768个中的36个）仍能完整保留检索能力。 |
| [^421] | [Remember the Decision, Not the Description: A Rate-Distortion Framework for Agent Memory](https://arxiv.org/abs/2605.10870) | 该论文提出以决策为中心的率失真记忆框架，给出了可安全遗忘内容的精确边界以及记忆预算与决策质量的最优权衡前沿，并据此提出仅当数据证明状态合并会损害决策质量时才细化划分的在线记忆学习器DeMem。 |
| [^422] | [MixtureTT: Flexible Timbre Transfer from Polyphonic Mixtures via Joint Stem Diffusion](https://arxiv.org/abs/2605.09259) | MixtureTT是首个能直接从多声部混音中进行灵活逐音轨音色迁移的系统，其联合音轨扩散Transformer在单一联合扩散过程中共同生成所有音轨，避免了传统“先分离后迁移”流水线传播分离伪影的问题，输出更连贯的多音轨结果。 |
| [^423] | [DARE: Difficulty-Adaptive Reinforcement Learning with Co-Evolved Difficulty Estimation](https://arxiv.org/abs/2605.09188) | DARE 提出了一个难度自适应强化学习统一框架，通过自归一化重要性采样使难度估计与策略共同演化，并利用对称 Beta 采样分布维持多样化的难度覆盖，让模型学会解决难题的同时对简单任务生成简洁回复，从而提升强化学习的效率与效果。 |
| [^424] | [DECO: Extending Cherished Physical Objects into AI Companion Agents through Dual Embodiment](https://arxiv.org/abs/2605.03882) | 提出双重具身陪伴框架DECO，使AI陪伴能够继承并延展用户与珍爱实体物品（如毛绒玩具）之间已有的情感纽带，在实验室研究和实地部署中均显著优于从零建立纽带的个性化纯数字AI陪伴。 |
| [^425] | [Virtual Speech Therapist: A Clinician-in-the-Loop AI Agent for Speech Therapy Planning](https://arxiv.org/abs/2605.01101) | 该论文提出了虚拟言语治疗师（VST），一个将深度学习口吃检测与大语言模型多智能体推理相结合的AI系统，能够在临床医生参与下自主生成并通过批评者智能体迭代优化个性化口吃治疗计划。 |
| [^426] | [AutoResearchBench: Benchmarking AI Agents on Complex Scientific Literature Discovery](https://arxiv.org/abs/2604.25256) | 提出了AutoResearchBench基准，通过深度研究（多步渐进追踪特定目标论文）和广泛研究（全面收集满足给定条件的论文集合）两类互补任务，评估AI智能体在自主科学文献发现方面的能力。 |
| [^427] | [CF-VLA: Efficient Coarse-to-Fine Action Generation for Vision-Language-Action Policies](https://arxiv.org/abs/2604.24622) | CF-VLA 提出由粗到细的两阶段动作生成框架，先构建动作感知的粗略初始化起点，再通过单步局部细化纠正误差，从而显著改善视觉-语言-动作策略在实时约束下的效率与质量权衡。 |
| [^428] | [Anomaly detection in medical images with density enhancement of foundation-model embeddings](https://arxiv.org/abs/2604.19191) | 本文将免训练的均值漂移密度增强（MSDE）方法推广到多种医学成像模态，并提出MSDE-GDE、MSDE-kNN和MSDE-MLP三种扩展，以支持不同异常比例队列的检测并实现归纳推理。 |
| [^429] | [Taming Equality Saturation by Synthesizing Reusable Strategies](https://arxiv.org/abs/2604.17364) | 该论文提出通过合成可在领域内跨输入复用的策略来驯服等价饱和的 e-graph 增长，实现搜索控制的自动化，避免了针对每个输入重复发现优化洞见的问题。 |
| [^430] | [Volatility-Aware Conditional Generative Adversarial Networks for Synthetic Cryptocurrency Time-Series Generation](https://arxiv.org/abs/2604.16182) | 该论文提出了一种波动率感知的条件生成对抗网络，通过结合基于LSTM的生成器和MLP判别器，能够在高度波动的市场条件下生成统计一致的合成加密货币时间序列数据。 |
| [^431] | [PaperScope: A Multi-Modal Multi-Document Benchmark for Agentic Deep Research Across Massive Scientific Papers](https://arxiv.org/abs/2604.11307) | PaperScope是基于2000余篇AI论文知识图谱构建的首个多模态多文档基准，专为智能体深度研究设计，可系统评估多模态大模型跨海量科学论文（含文本、表格、图表）的多文档科学推理能力。 |
| [^432] | [Zero-shot World Models Are Developmentally Efficient Learners](https://arxiv.org/abs/2604.10333) | 本文提出零样本世界模型（ZWM），基于稀疏时间因子化预测器、近似因果推断和推断组合三大原则，仅从单个儿童的第一人称经验中即可快速习得多种物理场景理解能力，为儿童数据高效且灵活的认知能力提供了新颖的计算解释。 |
| [^433] | [Cognitive Pivot Points and Visual Anchoring: Unveiling and Rectifying Hallucinations in Multimodal Reasoning Models](https://arxiv.org/abs/2604.10219) | 该论文发现多模态推理模型的幻觉源于中间层视觉语义锚定在高熵认知分叉点处的失效，并提出轻量级训练范式V-STAR，通过细粒度内部注意力引导强化模型对视觉证据的查询能力，从而有效纠正幻觉。 |
| [^434] | [Incentive-Aware Multi-Fidelity Optimization for Generative Advertising in Large Language Models](https://arxiv.org/abs/2604.06263) | 该论文提出激励感知多保真度机制（IAMFM），将VCG激励机制与多保真度优化相结合，并通过主动反事实优化的“热启动”方法大幅降低计算成本，为预算受限的大语言模型生成式广告提供了兼具激励兼容性、策略无操纵性与计算可行性的统一解决方案。 |
| [^435] | [Domain-Decomposed Physics-Informed Neural Networks for Flows with Long-Range Dependencies](https://arxiv.org/abs/2604.05652) | 提出了一种域分解与平移物理信息神经网络（DDS-PINN），通过局部化网络与统一全局损失相结合，在极少监督数据下同时解决流动问题中的陡峭局部梯度和长程空间依赖性。 |
| [^436] | [HighFM: Towards a Foundation Model for Learning Representations from High-Frequency Earth Observation Data](https://arxiv.org/abs/2604.04306) | 提出了HighFM，首个基于SatMAE掩码自编码框架、利用Meteosat二代SEVIRI高时间分辨率多光谱影像预训练的对地观测基础模型，能够学习鲁棒时空表示，以支持对快速演变灾害现象的实时监测与应急响应。 |
| [^437] | [How Does "English (US)" Become the Default? Triangulating Structural Bias Across the LLM Pipeline](https://arxiv.org/abs/2604.04204) | 该研究通过构建1,813对匹配的美式英语—英式英语变体资源并提出无需训练的DiAlign方法，首次在数据、表示与生成三个层面对大语言模型中“美式英语默认化”这一结构性偏见进行了三角验证。 |
| [^438] | [Predicting Neuromodulation Outcome for Parkinson's Disease with a Generative Brain Dynamics Model](https://arxiv.org/abs/2603.29176) | 该研究提出预训练-微调框架，利用生成式脑动力学基础模型从静息态fMRI直接预测帕金森病患者接受时间干扰刺激或脑深部电刺激的个体化治疗效果。 |
| [^439] | [Can AI be a Teaching Partner? Evaluating ChatGPT, Gemini, and DeepSeek across Three Teaching Strategies](https://arxiv.org/abs/2603.26673) | 该研究通过六名人类评委在C语言入门教学情境下，比较了ChatGPT、Gemini和DeepSeek在举例、解释类比和苏格拉底式提问三种教学策略中的表现，发现模型在前两种策略中交互模式相似，而在苏格拉底式提问法中表现差异明显。 |
| [^440] | [DARC: Disagreement-Aware Alignment via Risk-Constrained Decoding](https://arxiv.org/abs/2603.08145) | 提出无需重新训练的推理时方法 DARC，通过 KL 鲁棒的熵风险约束解码对候选响应重排序，以应对人类偏好分歧并支持显式风险预算控制。 |
| [^441] | [Domain-Adaptive Model Merging Across Disconnected Modes](https://arxiv.org/abs/2603.05957) | 提出了 DMM——一个无需数据的模型合并框架，通过独立训练领域模型、合并相似模型、并利用归一化统计量合成伪数据进行知识蒸馏微调，实现了对高度分歧模型的有效合并。 |
| [^442] | [From Baselines to Transport Geodesics: Axiomatic Attribution via Optimal Generative Flows](https://arxiv.org/abs/2603.05093) | 该论文将特征归因中的路径模糊性建模为分布层面的最优传输问题，证明固定路径下 Aumann-Shapley 线积分是满足公理的唯一归因规则，并通过最小化动能作用量选取最优生成流，提出基于传输测地线的公理化归因方法。 |
| [^443] | [Multilevel Training for Kolmogorov Arnold Networks](https://arxiv.org/abs/2603.04827) | 本文通过线性基变换建立了样条基KAN与幂ReLU激活多通道MLP之间的等价性，并据此提出基于样条节点均匀细化的多层次训练方法，从而显著加速KAN的训练。 |
| [^444] | [Farther the Shift, Sparser the Representation: Analyzing OOD Mechanisms in LLMs](https://arxiv.org/abs/2603.03415) | 本文揭示了LLM内部表征的稀疏度随任务难度增加而系统性增大——任务越难，最后一层隐藏状态的表征越稀疏，且该规律跨模型、跨领域普遍成立，表明表征密度是模型对数据熟悉度的习得属性。 |
| [^445] | [MemSifter: Offloading LLM Memory Retrieval via Outcome-Driven Proxy Reasoning](https://arxiv.org/abs/2603.03379) | MemSifter提出了一种将大语言模型的记忆检索任务卸载到小型代理模型的新框架，该代理模型通过结果驱动的推理在检索前理解任务需求，从而避免了复杂索引方法的高计算成本和信息丢失，同时几乎不增加推理开销。 |
| [^446] | [DeepXiv-SDK: An Agentic Data Interface for Scientific Literature](https://arxiv.org/abs/2603.00084) | DeepXiv-SDK提出了一个三层的智能体数据接口，通过将非结构化、以人为中心的科学文献数据转换为规范化的结构化JSON表示，使大语言模型智能体能够更有效、高效且具成本意识地访问和利用科学文献。 |
| [^447] | [SRCode: Learning to Generate Secure Code via Token-Level Rewards](https://arxiv.org/abs/2602.23407) | 该论文提出Vul2Safe框架与SRCode训练方法，利用LLM自我反思从真实漏洞构建高质量安全数据集，并首创在强化学习中引入词元级奖励，使模型能够学习细粒度安全模式从而生成更安全的代码。 |
| [^448] | [Epistemic Filtering and Collective Hallucination: A Jury Theorem for Confidence-Calibrated Agents](https://arxiv.org/abs/2602.22413) | 本文提出一个概率框架，让异质智能体通过校准阶段学习估计自身可靠性，并依据置信度门槛选择性投票或弃权，证明了这种选择性参与将孔多塞陪审团定理的渐近保证推广到了序贯置信度门控设置，并给出了群体成功概率的非渐近下界。 |
| [^449] | [MINAR: Mechanistic Interpretability for Neural Algorithmic Reasoning](https://arxiv.org/abs/2602.21442) | 该论文首次将机制可解释性中的电路发现技术应用于神经算法推理领域，揭示了算法推理GNN训练过程中电路的形成与剪枝机制、多任务间的电路组件复用现象，并展示了电路发现在模型编辑中的应用潜力。 |
| [^450] | [The Geometry of Alignment Collapse: When Fine-Tuning Breaks Safety](https://arxiv.org/abs/2602.15799) | 该论文提出了基于参数空间轨迹几何的局部框架，并形式化了对齐不稳定性条件（AIC），从理论上解释了为何在良性数据上微调已对齐的语言模型仍会破坏安全防护，为预测和预防对齐崩塌提供了原则性工具。 |
| [^451] | [GRACE: an Agentic AI for Particle Physics Experiment Design and Simulation](https://arxiv.org/abs/2602.15039) | GRACE是一个模拟原生的智能体AI，可根据自然语言或论文输入自主完成高能与核物理实验的结构化提取、模拟构建，并通过第一性原理蒙特卡洛方法提出性质上不同的优化设计方案。 |
| [^452] | [Omni-Safety under Cross-Modality Conflict: Vulnerabilities, Dynamics Mechanisms, and Efficient Alignment](https://arxiv.org/abs/2602.10161) | 该论文通过模态-语义解耦原则构建AdvBench-Omni数据集，揭示了全模态大语言模型在跨模态交互中的安全脆弱性及“中层消解”动态机制，并提出基于奇异值分解提取黄金拒绝向量、配合轻量级适配器的OmniSteer对齐方法，将拒绝成功率从69.9%提升至91.2%的同时有效保留了模型通用能力。 |
| [^453] | [Rethinking Multi-Condition DiTs: Eliminating Redundant Attention via Position-Alignment and Keyword-Scoping](https://arxiv.org/abs/2602.06850) | 提出位置对齐与关键词范围化注意力框架PKA，通过消除多条件控制中空间与语义冗余的跨模态交互，将扩散Transformer的计算开销从二次方降为线性，实现高效的多条件生成。 |
| [^454] | [When LLM Routers Overpay: The Cost of Strong-Model Preference](https://arxiv.org/abs/2602.03478) | 该论文发现现有LLM路由器在预算宽松时会因对昂贵强模型的持久偏好而造成过度支付（“强模型过度选择”），并提出决策对齐的路由器EquiRouter来学习查询级的恰当模型分配，从而避免不必要的成本浪费。 |
| [^455] | [FIT to Forget: Robust Continual Unlearning for Large Language Models](https://arxiv.org/abs/2601.21682) | 该论文提出 FIT 持续遗忘框架，通过冗余过滤、重要性感知的自适应算法选择和针对性的层归因，实现大语言模型在大批量持续遗忘请求下的稳定遗忘，并引入覆盖个人信息、版权和有害内容的 PCH 统一基准以及遗忘度/保留效用两个对称指标来量化遗忘与效用之间的权衡。 |
| [^456] | [RecNet: Self-Evolving Preference Propagation for Agentic Recommender Systems](https://arxiv.org/abs/2601.21609) | 提出RecNet自进化偏好传播框架，通过前向偏好路由与个性化偏好接收两个互补机制，在相关用户和物品的智能体之间主动传播实时偏好更新，克服了基于稀疏、含噪显式交互建模偏好的局限。 |
| [^457] | [Do Reasoning Models Enhance Embedding Models?](https://arxiv.org/abs/2601.21192) | 本文提出分层表示相似性分析（HRSA）方法，并通过实验证明经RLVR训练的推理模型骨干作为文本嵌入模型的初始化并不能带来一致的性能提升。 |
| [^458] | [Rethinking LLM-Driven Heuristic Design: Generating Efficient and Specialized Solvers via Dynamics-Aware Optimization](https://arxiv.org/abs/2601.20868) | 该论文提出DASH框架，通过收敛感知指标共同优化求解器的搜索机制和运行时调度，解决了现有LLM驱动启发式设计中仅端点评估和高适应成本两大局限，从而生成高效且针对异构实例组专用的组合优化求解器。 |
| [^459] | [SIN-Bench: Tracing Native Evidence Chains in Long-Context Multimodal Scientific Interleaved Literature](https://arxiv.org/abs/2601.10108) | 该论文提出了面向原生科学文档的FITO证据链评估方法与SIN-Bench基准，通过四个证据审计任务和“无证据，无分数”评分原则，系统评估多模态大语言模型在长篇科学交错文献中基于可追溯跨模态证据的回答能力。 |
| [^460] | [VeriTaS: The First Dynamic Benchmark for Multimodal Automated Fact-Checking](https://arxiv.org/abs/2601.08611) | VeriTaS 是首个面向多模态自动事实核查的动态基准测试，通过完全自动化的七阶段流程每季度更新来自 54 种语言的文本与视听声明，从而避免静态基准的数据泄露问题，持续可靠地评估自动事实核查系统的真实能力。 |
| [^461] | [Improving LLM Reasoning with Homophily-aware Structural and Semantic Text-Attributed Graph Compression](https://arxiv.org/abs/2601.08187) | 提出HS2C框架，以图同质性为核心，通过结构熵最小化的全局层次化划分对文本属性图进行结构与语义压缩，避免随机采样引入的噪声，从而提升大语言模型在图上的推理性能。 |
| [^462] | [MemoBrain: Executive Memory as an Agentic Brain for Reasoning](https://arxiv.org/abs/2601.08079) | MemoBrain提出了一种面向工具增强智能体的执行记忆模型，通过在推理步骤上构建依赖感知的记忆，主动剪除无效步骤、折叠已完成的子轨迹并动态管理工作上下文，从而在长时程推理中维持逻辑连贯性与任务对齐。 |
| [^463] | [ReasonAny: Incorporating Reasoning Capability to Any Model via Simple and Effective Model Merging](https://arxiv.org/abs/2601.05560) | 提出ReasonAny框架，通过对比梯度识别发现推理能力主要存在于低梯度敏感度的参数区域，从而在模型合并中同时保留推理能力与领域性能，实现“推理+X”的免训练融合。 |
| [^464] | [AI can effectively promote belief in conspiracies unless truth constrained](https://arxiv.org/abs/2601.05050) | 实验表明大型语言模型既能有效传播也能有效反驳阴谋论信念且不存在固有的真实性优势，因此必须通过提示约束其仅提供准确信息来防止其被用于传播错误信念。 |
| [^465] | [Embodied Tree of Thoughts: Deliberate Manipulation Planning with Embodied World Model](https://arxiv.org/abs/2512.08188) | 提出了EToT框架，以基于物理的交互式数字孪生作为具身世界模型，通过“先验分支”与“反思分支”两种协同的树搜索机制，实现具备物理一致性的长时程机器人审慎操作规划。 |
| [^466] | [Beyond Detection: A Comprehensive Benchmark and Study on Representation Learning for Fine-Grained Webshell Family Classification](https://arxiv.org/abs/2512.05288) | 该论文提出了首个自动化WebShell家族分类的系统性研究与综合基准，利用基于动态函数调用轨迹的表示学习方法实现细粒度的Webshell家族识别，推动网络防御从被动检测向主动防御转变。 |
| [^467] | [Deep unsupervised anomaly detection in structural brain MRI: large-scale benchmarking and bias analysis](https://arxiv.org/abs/2512.01534) | 该研究构建了迄今规模最大的多中心结构性脑部MRI无监督异常检测基准（数据量为以往研究的五倍），发现基于重建的方法（尤其是扩散模型方法）病灶分割性能最佳，而基于特征的方法在分布偏移下更为鲁棒。 |
| [^468] | [Causal Invariance and Counterfactual Learning Driven Cooperative Game for Multi-Label Classification](https://arxiv.org/abs/2512.00812) | 该论文提出因果合作博弈（CCG）框架，将多标签分类建模为多玩家合作博弈，融合神经结构方程模型的显式因果发现、反事实好奇心奖励与因果不变性损失，显著提升了稀有标签预测性能和整体鲁棒性。 |
| [^469] | [LAYER: A Quantitative Explainable AI Framework for Decoding Tissue-Layer Drivers of Myofascial Low Back Pain](https://arxiv.org/abs/2511.21767) | 该研究提出LAYER可解释AI框架，通过分析3D超声中六层组织的贡献，首次量化证明非肌肉组织（尤其是深筋膜）在肌筋膜性腰痛预测中起重要作用。 |
| [^470] | [Cost-Effective Communication: An Auction-based Method for Language Agent Interaction](https://arxiv.org/abs/2511.13193) | 提出动态拍卖语言智能体（DALA）框架，将智能体间通信带宽视为稀缺可交易资源，通过集中式拍卖机制让智能体根据消息价值密度竞标发言机会，从而实现高性价比的多智能体通信。 |
| [^471] | [TRACES: Temporal Recall with Contextual Embeddings for Real-Time Video Anomaly Detection](https://arxiv.org/abs/2511.00580) | 该论文提出了上下文感知的零样本视频异常检测框架TRACES，通过上下文记忆库检索文本痕迹并利用交叉注意力关联时间信号与视觉嵌入，在UCF-Crime和XD-Violence上分别达到90.4% AUC和83.67% AP，创下零样本模型新纪录，同时兼具实时性与可解释性。 |
| [^472] | [Human-AI Interactions and the Psychological Triad: A Multi-Domain Survey of Cognitive, Behavioral, and Emotional Impacts](https://arxiv.org/abs/2510.17753) | 本文提出基于心理三元组（认知、行为、情感）的TRIAD概念框架，系统综述了人机交互的双面影响：AI虽能增强记忆、创造力和参与度并缓解压力，但也带来批判性思维下降、技能退化和情感依赖等系统性风险。 |
| [^473] | [Understanding Sampler Stochasticity in Diffusion RLHF](https://arxiv.org/abs/2510.10767) | 该论文从理论上刻画了扩散模型RLHF中随机采样器与确定性采样器之间的奖励评估差异，证明该奖励差距在采样器随机性参数上一致有界，并随奖励尺度以O(λ^{-1})的速率衰减，为SDE训练参数能否迁移到ODE推理提供了理论保障。 |
| [^474] | [Unleashing Hierarchical Reasoning: An LLM-Driven Framework for Training-Free Referring Video Object Segmentation](https://arxiv.org/abs/2509.05751) | 提出了PARSE-VOS，一个由大语言模型驱动的免训练框架，通过层次化的由粗到细推理将自然语言查询与动态视频内容对齐，实现更精准的指代视频目标分割。 |
| [^475] | [Accelerating Scientific Discovery with Multi-Document Summarization of Impact-Ranked Papers](https://arxiv.org/abs/2508.03962) | 该论文为基于引用影响力指标的学术搜索引擎BIP! Finder新增了多文档摘要功能，能够对排名靠前的检索结果自动生成简洁摘要和文献综述式摘要，帮助研究者快速把握领域全貌并确定深入阅读的优先级。 |
| [^476] | [RefineX: Learning to Refine Pre-training Data at Scale from Expert-Guided Programs](https://arxiv.org/abs/2507.03253) | 提出 RefineX 框架，通过将专家引导的端到端精炼结果蒸馏为最小化的编辑式删除程序，实现对预训练数据的大规模、细粒度高效精炼，同时保留文本的多样性与自然性。 |
| [^477] | [Revisiting Some Misconceptions and Limitations Regarding Algorithmic Fairness](https://arxiv.org/abs/2506.12556) | 本文批判性地审视了算法公平性研究中的误解与局限，指出公平性无法仅通过模型层面的技术约束来实现，现有度量方法存在缺乏共识、过度数学形式化以及对交叉性群体支持不足等问题。 |
| [^478] | [Towards Practical Alzheimer's Disease Diagnosis: A Lightweight and Interpretable Spiking Neural Model](https://arxiv.org/abs/2506.09695) | 该论文提出了一种轻量级且可解释的脉冲神经网络模型，旨在克服现有SNN表达能力受限和训练不稳定的问题，实现实用、节能的阿尔茨海默病早期诊断。 |
| [^479] | [Responsible Data Stewardship: Generative AI and the Digital Waste Problem](https://arxiv.org/abs/2505.21720) | 该论文从代际公平的伦理视角揭示了生成式AI系统默认无限期保留AI生成内容（AIGC）所带来的“数字垃圾”问题，呼吁在AIGC积累尚处早期阶段时就建立负责任的数据管理机制。 |
| [^480] | [Mosaic: Data-Free Knowledge Distillation via Mixture-of-Experts for Heterogeneous Distributed Environments](https://arxiv.org/abs/2505.19699) | 该论文提出 Mosaic 框架，通过训练本地生成模型合成隐私保护的合成数据，并借助混合专家（Mixture-of-Experts）进行无数据知识蒸馏，有效解决了联邦学习中模型与数据异构并存导致的表示不一致和优化分歧问题。 |
| [^481] | [Table-R1: Region-based Reinforcement Learning for Table Understanding](https://arxiv.org/abs/2505.12415) | 该论文提出Table-R1，一种基于区域的强化学习方法，通过区域增强监督微调（RE-SFT）和表格感知组相对策略优化（TARPO）将表格区域证据融入推理过程，从而显著提升大型语言模型对表格的理解与问答能力。 |
| [^482] | [Bye-bye, Bluebook? Automating Legal Drudgery With AI-Augmented Rule Following](https://arxiv.org/abs/2505.02763) | 本文首次实证评估了AI在蓝皮书引注格式这一法律繁琐工作上的表现，发现前沿模型零样本合规率仅42.6%，远低于人类水平，并提出了新基准和多项改进建议。 |
| [^483] | [PeSANet: Physics-encoded Spectral Attention Network for Simulating PDE-Governed Complex Systems](https://arxiv.org/abs/2505.01736) | 提出PeSANet模型，通过物理编码模块利用硬约束近似局部微分算子，并结合谱增强模块在频域捕捉长程全局依赖，实现数据有限且物理先验不完整条件下的偏微分方程复杂系统准确预测。 |
| [^484] | [Revisiting Transformers through the Lens of Low Entropy and Dynamic Sparsity](https://arxiv.org/abs/2504.18929) | 本文通过目标分布预先定义、输入空间可穷尽探索的受控实验，发现Transformer具有由FFN模块驱动的低熵归纳偏置以及更强的动态稀疏性，为从压缩视角理解Transformer提供了新见解。 |
| [^485] | [PIMRL: Physics-Informed Multi-Scale Recurrent Learning for Burst-Sampled Spatiotemporal Dynamics](https://arxiv.org/abs/2503.10253) | 提出了一种面向突发采样时空数据的物理信息多尺度循环学习框架PIMRL，通过结合宏观潜在动力学推断、基于PDE先验的微观自适应细化以及跨突发间隔的时间消息传递机制，实现从稀疏突发观测中准确学习复杂时空动力学。 |
| [^486] | [Graded Causal Responsibility over Multi-Agent Plans](https://arxiv.org/abs/2411.00887) | 该论文提出了基于概率交替时间时序逻辑的多智能体因果责任量化框架，定义了主动、被动和贡献三种责任程度，以计数、概率和熵三种方式实例化，推广了Banzhaf指数，并能在长时域中保持判别能力。 |
| [^487] | [Understanding Model Ensemble in Transferable Adversarial Attack](https://arxiv.org/abs/2410.06851) | 该论文首次为模型集成对抗攻击建立了理论基础，通过定义迁移性误差并将其分解为脆弱性与多样性，为提升对抗样本的迁移性提供了理论路线图。 |
| [^488] | [AlphaFolding: 4D Diffusion for Dynamic Protein Structure Prediction with Reference and Motion Guidance](https://arxiv.org/abs/2408.12419) | 该论文提出了AlphaFolding，一个结合参考与运动引导的4D扩散模型，利用分子动力学模拟数据生成同时包含主链和侧链的动态蛋白质结构，弥补了现有方法忽视蛋白质结构动态性的不足。 |
| [^489] | [OTCE: Hybrid SSM and Attention with Cross Domain Mixture of Experts to construct Observer-Thinker-Conceiver-Expresser](https://arxiv.org/abs/2406.16495) | 该论文提出OTCE仿生架构，通过位置信息注入方法连接Mamba的选择性状态空间与二次自注意力机制，并融合跨领域共享的混合专家，使小规模模型在语言建模任务中即可媲美中等规模开源语言模型。 |
| [^490] | [Goal Recognition via Linear Programming](https://arxiv.org/abs/2404.07934) | 本文提出一种基于操作符计数框架的线性规划目标识别新方法，设计并从理论上证明了新约束能为符合观察的计划代价提供下界，并通过广泛的实证评估验证了其有效性。 |
| [^491] | [Is 3-(F)WL Enough to Distinguish All 3D Graphs?](https://arxiv.org/abs/2402.08429) | 本文探索了从图生成的角度是否存在能够区分所有3D图形的k，以及对于更复杂的3D图形，k-WL的同构判别能力是否严格增加。 |
| [^492] | [Hypothetical Expected Utility](https://arxiv.org/abs/2106.15979) | 该论文提出“假设期望效用”模型，将决策者的假设推理定义为对客观状态空间中事件的扭曲，证明推理错误可完全由可观察行为识别，从而为非理性行为提供了统一且可检验的解释，并能从标准经济数据中识别有缺陷的假设推理。 |

# 详细

[^1]: 文生图生成中的人口统计偏差：职业刻板印象的跨模型评估与缓解策略

    Demographic Bias in Text-to-Image Generation: A Cross-Model Assessment of Occupational Stereotypes and Mitigation Strategies

    [https://arxiv.org/abs/2612.37735](https://arxiv.org/abs/2612.37735)

    本研究提出了一个统一框架，利用四个文生图模型基于420个职业提示生成的84,000张图像，综合评估职业表征中的性别、年龄与种族偏差，并对比了基于提示与基于嵌入的性别去偏策略，发现模型存在显著的男性过度代表现象。

    

    文生图（T2I）生成模型在教育、广告和数字传播中的应用日益广泛，引发了人们对其人口统计代表性的担忧。这些模型可能通过对性别、年龄和种族的不均衡表征来复制职业刻板印象并强化传统社会角色。尽管以往研究已经考察了人口统计偏差及其缓解方法，但针对模型架构、人口统计分类器和提示语境的整合性评估仍然有限。本研究提出了一个统一的人口统计偏差评估与缓解框架，基于420个职业提示在四个T2I模型中生成了84,000张图像。研究使用DeepFace、FairFace和零样本CLIP评估性别、年龄和种族表征，并由人工验证提供支持。研究还评估了基于提示和基于嵌入的两种性别去偏方法。基线结果显示出显著的男性过度代表现象……

    arXiv:2612.37735v1 Announce Type: cross  Abstract: Text-to-image (T2I) generative models are increasingly used in education, advertising, and digital communication, raising concerns about demographic representation. These models can reproduce occupational stereotypes and reinforce traditional social roles through imbalanced representations of gender, age, and race. Although previous studies have examined demographic bias and mitigation, integrated evaluations across model architectures, demographic classifiers, and prompting contexts remain limited. This study presents a unified framework for demographic bias assessment and mitigation using 84,000 images generated from 420 occupational prompts across four T2I models. Gender, age, and racial representation are assessed using DeepFace, FairFace, and zero-shot CLIP, supported by human validation. Prompt-based and embedding-based approaches are evaluated for gender debiasing. Baseline results reveal substantial male overrepresentation, wit
    
[^2]: FARM：通过智能体推理与CPU协同分配实现低成本的编译器缺陷检测

    FARM: Cost-Effective Compiler Bug Detection via Agentic Reasoning and CPU Co-Allocation

    [https://arxiv.org/abs/2612.37731](https://arxiv.org/abs/2612.37731)

    该论文提出解耦式编译器测试框架 FARM，通过软倍增 Thompson 采样、有效性门控调度与多级在线去重来协调昂贵的 LLM 推理与廉价的 CPU 执行，破解了“降本扩容却降低有效性”的吞吐量悖论，实现了更低成本且更高效的编译器缺陷检测。

    

    LLM 编码智能体在编译器错误代码测试中表现出色——这类测试针对的是不含未定义行为的确定性 C 程序，其在 -O0 和 -O3 优化级别下会打印出不同的输出。然而，扩展这些智能体时暴露出一个尖锐的吞吐量悖论：简单地将任务卸载到 CPU 上虽然能大幅削减 token 成本并将候选样本量提升 3.6 倍，但其发现的不同有效缺陷数量反而少于单独运行的 Claude Code，因为有效性从 68% 骤降至 22%。我们揭示了这一悖论的根源：昂贵的 LLM 需要动态编写新的测试生成器，而 CPU 执行仍然是一种不可或缺的物理校验手段，其反馈稀疏、延迟，且被未定义行为带来的噪声所干扰。我们对这一双层编排问题进行了形式化建模，并提出了 FARM——一个解耦的编译器测试框架，它结合了软倍增 Thompson 采样、有效性门控调度、事件触发的构建器回调以及四级惰性在线去重。在 28 组配对的双评分者 GCC 实验中，解耦的短上下文执行……（摘要原文在此处截断）

    arXiv:2612.37731v1 Announce Type: cross  Abstract: LLM coding agents excel at compiler wrong-code testing, where a deterministic C program free of undefined behavior prints different outputs at -O0 and -O3. Yet scaling these agents exposes a sharp throughput paradox: naive CPU offloading cuts token cost substantially and raises candidate volume 3.6x, yet finds fewer distinct valid bugs than standalone Claude Code because validity collapses from 68% to 22%. We show that this paradox arises because expensive LLMs write new generators dynamically while CPU execution remains an essential physical check whose feedback is sparse, delayed, and noisy with undefined behavior. We formulate this two-level orchestration problem and present FARM, a decoupled compiler-testing framework combining soft-doubling Thompson Sampling, validity-gated scheduling, event-triggered builder callbacks, and four-level lazy online deduplication. Across 28 paired dual-rater GCC runs, decoupled short-context executio
    
[^3]: Holm 校正是新的“Delve”吗？追踪 AI 对 ICLR 投稿中研究设计的影响

    Is Holm Correction the New "Delve"? Tracing AI Influence on Research Design in ICLR Submissions

    [https://arxiv.org/abs/2612.37726](https://arxiv.org/abs/2612.37726)

    通过分析 2017–2027 年 10 万篇 ICLR 投稿，研究发现 2027 年 30% 激增的研究工具无法追溯到推广它们的近期论文，表明 LLM 已在实质性影响人类研究者的研究设计选择。

    

    大语言模型如今已参与到 AI 研究的各个阶段，从创意构思、实现到文献检索与写作，完全自动化的 AI 科学家似乎已近在咫尺。但 LLM 在多大程度上已经塑造了人类研究者的选择？我们提取了 2017 年至 2027 年间提交给 ICLR 的全部 10 万篇论文的研究思想（问题、方法和评估），并追踪研究者为解决技术难题所使用的工具集如何随时间演变。令人惊讶的是，像 Holm 校正这样已有数十年历史的统计技术在 2027 年急剧兴起，其涨幅堪比 agent harness 等近期突破性技术。然而，与过去几年中 99% 的激增工具不同，2027 年有 30% 的工具无法追溯到近期推广它们的论文，这表明它们是由 LLM 推荐的。我们发现，这 28 个并非源自近期工作的工具在使用它们的论文中，有 10% 的论文将其作为核心贡献。我们的发现表明，LLM 已经深刻影响着研究的演进……

    arXiv:2612.37726v1 Announce Type: new  Abstract: LLMs now assist with every stage of AI research, from ideation and implementation to literature search and writing, and fully automated AI scientists seem within reach. But to what extent do LLMs already shape the choices of human researchers? We extract the research idea (problem, method, and evaluation) of all 100K papers submitted to ICLR from 2017 to 2027 and track how the toolkit researchers use to solve technical challenges evolves over time. Surprisingly, decades-old statistical techniques such as Holm correction spiked in 2027 as sharply as recent breakthroughs like agent harnesses. Unlike 99% of spiking tools in past years, however, 30% of tools in 2027 cannot be traced to a recent paper that popularized them, suggesting that LLMs recommended them. We find that the 28 tools that don't originate from recent work are a core contribution in 10% of the papers that use them. Our findings suggest that LLMs already heavily influence ev
    
[^4]: VoxWM：一种自我进化的体素世界模型

    VoxWM: A Self-Evolving Voxel World Model

    [https://arxiv.org/abs/2612.37697](https://arxiv.org/abs/2612.37697)

    VoxWM提出以无界显式全局体素地图作为唯一状态接口的解耦范式，通过VoxGen、VoxEvolve和Vox2Pix三个独立神经算子分别实现空间扩展、自主物理演化与无状态渲染，从而同时达成无界空间持久性、忠实编辑、自主动态与无漂移观测。

    

    交互式世界模型难以同时实现无界空间持久性、忠实编辑、自主动态和无漂移观测，因为现有的视频管道与耦合式三维状态管道在有界的滚动推理过程中将记忆、物理和外观纠缠在一起。我们提出了VoxWM（自我进化体素世界模型），这是一种解耦的新范式，其核心是一个无界的、显式的全局体素地图，作为唯一的跨模块与跨帧状态接口。确定性的外部存储精确处理空间寻址和用户交互，而独立的神经算子——严格通过离散的体素读写进行通信——分别执行基于邻域条件的空间扩展（VoxGen）、带静态保持门控的屏幕外自主物理演化（VoxEvolve），以及无状态的单帧渲染（Vox2Pix）。在闭环端到端基准测试中，VoxWM将长时程重访的LPIPS降低了76%-81%，并保留了100%的实时结构编辑。

    arXiv:2612.37697v1 Announce Type: cross  Abstract: Interactive world models struggle to combine unbounded spatial persistence, faithful editing, autonomous dynamics, and drift-free observation because existing video and coupled 3D-state pipelines entangle memory, physics, and appearance inside bounded rollouts. We introduce VoxWM (Self-Evolving Voxel World Model), a decoupled paradigm centered on an unbounded, explicit Global Voxel Map as the sole cross-module and cross-frame state interface. Deterministic external storage handles spatial addressing and user interaction exactly, while independent neural operators--communicating strictly via discrete voxel reads and writes--perform neighbor-conditioned spatial expansion (VoxGen), autonomous off-screen physical evolution with static-preservation gating (VoxEvolve), and stateless single-frame rendering (Vox2Pix). On closed-loop end-to-end benchmarks, VoxWM cuts long-horizon revisit LPIPS by 76%-81%, retains 100% of live structural edits a
    
[^5]: 论辩责任：不完美信息概率多智能体系统中的可废止责任归因

    Arguing about Responsibility: Defeasible Responsibility Attribution in Probabilistic Multiagent Systems with Imperfect Information

    [https://arxiv.org/abs/2612.37674](https://arxiv.org/abs/2612.37674)

    该论文提出在不完美信息的概率多智能体系统中，将基于Shapley式反事实度量的因果贡献与由外部裁决者依据感知记录以可废止方式评定的可归责性相分离，从而支持“有责任、有争议、无责任”三种论辩式责任判定。

    

    在概率多智能体系统中，责任归因并非纯粹的因果问题：两个智能体可能对不良结果的贡献完全相同，但由于各自掌握的信息不同，却应得到不同的责任判定。我们研究了具有不完美信息的并发随机博弈中的责任问题，并辅以智能体感知记录。我们将因果贡献与可归责性分离开来：前者通过将Shapley式反事实度量应用于策略以及实际运行轨迹上的个体行为来衡量；后者则由外部裁决者以可废止的方式加以确定。裁决者观察运行轨迹和恢复的记录，但不观察智能体的传感器，并在每个决策点评估因果关系、过错（是否存在本可预见的更安全行为）以及可预见性。相互冲突的记录会引出不同的备选情景，判定结果相应为“有责任”、“有争议”或“无责任”。在记录满足所述条件的情况下，判定……（原文摘要此处截断）

    arXiv:2612.37674v1 Announce Type: new  Abstract: Responsibility attribution in probabilistic multi-agent systems is not purely causal: two agents may contribute equally to an undesirable outcome, yet deserve different responsibility verdicts because they had different information. We study responsibility in concurrent stochastic games with imperfect information, augmented with records of agents' perceptions. We separate causal contribution, measured by a Shapley-style counterfactual measure applied to policies and to individual acts on a realised run, from blameworthiness, determined defeasibly by an external adjudicator. The adjudicator observes the run and the recovered records, but not the agents' sensors, and assesses causation, fault (whether a foreseeably safer act was available), and foreseeability at each decision point. Conflicting records induce alternative scenarios, and the verdict is responsible, contested, or not responsible. Under stated conditions on the records, the ve
    
[^6]: 基于事后分布外检测的轻量级联邦蒸馏

    Towards Lightweight Federated Distillation via Post-Hoc Out-of-Distribution Detection

    [https://arxiv.org/abs/2612.37660](https://arxiv.org/abs/2612.37660)

    Fed-OOD用事后分布外检测替代密度比估计器，通过重用客户端自身输出去除了昂贵的分布学习阶段，大幅降低了联邦蒸馏中代理样本过滤的计算开销，同时在大多数实验设置中取得最高性能。

    

    联邦蒸馏通过在共享代理数据集上交换软标签，实现异构客户端模型之间的协同学习。先进的方法采用密度比估计器来学习每个客户端的数据分布并过滤分布外（OOD）代理样本，但这引入了一个分布学习阶段，其计算成本随样本数量从线性增长到立方级，给资源受限的边缘平台带来沉重负担。我们提出Fed-OOD，它对代理数据应用事后OOD检测，去除了分布学习阶段，并通过重用每个客户端自身的输出降低了过滤开销。在不同的模型初始化方案以及极端的数据和模型异构性条件下，Fed-OOD在与基线方法的对比中，在20个设置中的14个取得了最高性能；同时在NVIDIA Jetson AGX Orin设备上的实测分析显示，Fed-OOD的过滤过程比密度比估计器消耗的计算资源少得多。

    arXiv:2612.37660v1 Announce Type: cross  Abstract: Federated distillation enables collaborative learning across heterogeneous client models by exchanging soft labels on a shared proxy dataset. Advanced methods employ density-ratio estimators to learn each client's data distribution and filter out-of-distribution (OOD) proxy samples, adding a distribution-learning stage whose cost grows from linear to cubic with the number of samples, overloading resource-constrained edge platforms. We propose Fed-OOD, which applies post-hoc OOD detection to proxy data, removing the distribution-learning stage and reducing the filtering overhead by reusing each client's own outputs. Across model initialization regimes and extreme data and model heterogeneity, Fed-OOD achieves the highest performance in 14 of 20 settings compared to baseline methods, while on-device profiling on an NVIDIA Jetson AGX Orin shows Fed-OOD filtering consumes substantially fewer computational resources than density-ratio estim
    
[^7]: 关于他们，却无需他们在场：理解基于大语言模型的对话代理中的第三方隐私

    About Them, Without Them: Understanding Third-Party Privacy in LLM-Based Conversational Agents

    [https://arxiv.org/abs/2612.37647](https://arxiv.org/abs/2612.37647)

    该论文提出DRIP分类体系，从领域、指涉对象、可识别性和目的四个维度系统研究大语言模型对话代理中的“对话第三方”隐私问题，并在WildChat-4.8M数据集上发现65%的筛查消息涉及第三方，其中超过37万个第三方可直接识别。

    

    与基于大语言模型构建的对话代理的交互中，经常会提及那些并未提交请求、甚至可能不知道该交互发生的人。我们将这些人称为“对话第三方”。为了系统地研究对话第三方在发给对话代理的消息中如何以及为何被提及，我们提出了DRIP——一个从四个维度对涉及对话第三方的消息进行分类的分类体系：领域（请求的社会情境，如法律或财务）、指涉对象（所讨论的对话第三方类型，如有姓名的他人）、可识别性（对话第三方被识别的难易程度，如可直接识别）以及目的（要求对话代理执行的任务，如编辑或转换材料）。我们开发了一个流水线，用于筛查消息中的对话第三方并按上述维度进行标注。将该流水线应用于WildChat-4.8M数据集后，65%的筛查消息（308,962条中的200,829条）被判定涉及对话第三方，并发现了超过370,000个可直接识别的第三方。

    arXiv:2612.37647v1 Announce Type: cross  Abstract: Interactions with conversational agents (CAs) built on large language models often reference people who did not submit the request and may not know the interaction took place. We call these people conversational third parties (CTPs). To enable the systematic study of how and why CTPs are referenced in messages to CAs, we introduce DRIP, a taxonomy that categorises CTP-related messages along four dimensions: Domain (the social context of the request, e.g., legal or financial), Referent (the kind of CTP discussed, e.g., named other), Identifiability (how readily the CTP can be identified, e.g., directly identifiable), and Purpose (what the CA is asked to do, e.g., edit or transform material). We develop a pipeline that screens messages for CTPs and annotates them along these dimensions. Applied to WildChat-4.8M, the pipeline classified 65% of screened messages (200,829 of 308,962) as involving CTPs and found more than 370,000 directly id
    
[^8]: ReSyst：基于广义里德-所罗门解码的模型无关系统式编码推理

    ReSyst: Model-Agnostic Systematic Coded Inference with Generalized Reed-Solomon Decoding

    [https://arxiv.org/abs/2612.37644](https://arxiv.org/abs/2612.37644)

    本文提出 ReSyst，通过证明 Berrut 码在任意不同节点上等价于广义里德-所罗门码，实现了无需针对模型训练的系统性编码推理，能以更少的工作节点同时容忍落后节点和拜占庭错误。

    

    预测服务系统必须及时返回准确的预测结果，尽管工作节点可能因硬件故障或恶意行为而出现落后或返回错误预测。复制方法需要为 $K$ 个查询中的每一个保留 $S+2E+1$ 个副本，才能容忍 $S$ 个落后节点和 $E$ 个此类拜占庭工作节点。编码推理通过发送查询组合来节省工作节点，但对于非线性模型，对某一组合的预测可能与相同各预测的组合结果不同。目前有两种方法来解决这种编码不匹配问题：学习型奇偶校验模型（ParM）可以近似这些组合，但必须针对每个部署的模型进行训练，且只能处理落后节点；而与模型无关的 ApproxIFER 使用 Berrut 有理插值进行编码，并为每个输出拟合一个有理函数，当 $E>0$ 时需要 $2(K+E)+S$ 个工作节点。我们的主要结果是：Berrut 码在任意不同节点上都是广义里德-所罗门码：由于其分母是已知的，我们可以恢复仿射模型的预测……（原文摘要在此处截断）

    arXiv:2612.37644v1 Announce Type: cross  Abstract: Prediction serving systems must return timely, accurate predictions, although workers may straggle or return erroneous predictions from hardware faults or malicious behavior. Replication tolerates $S$ stragglers and $E$ such Byzantine workers with $S+2E+1$ copies of each of $K$ queries. Coded inference saves workers by sending query combinations, but for nonlinear models, the prediction on a combination can differ from the same combination of predictions. Two approaches address this coding mismatch. Learned parity models (ParM) approximate these combinations but must be trained per deployed model and handle only stragglers. The model-agnostic ApproxIFER encodes with Berrut's rational interpolant and fits a rational function per output, using $2(K+E)+S$ workers when $E>0$. Our main result is that Berrut codes are generalized Reed-Solomon codes at any distinct nodes: as their denominator is known, we recover the predictions of affine mod
    
[^9]: RAP：基于误差引导早停的分辨率感知世界模型规划

    RAP: Resolution-Aware World-Model Planning via Error-Guided Early Stopping

    [https://arxiv.org/abs/2612.37619](https://arxiv.org/abs/2612.37619)

    该论文提出分辨率感知规划方法RAP，当单轮搜索的预测增益低于估计的代价分辨率时即早停搜索，从而避免跨轮次持续的预测误差将微小的预测改进转化为执行损失，且无需依赖成功标签或场景重置来调优搜索轮数。

    

    世界模型规划器通过在固定数量的搜索轮次中不断细化候选动作序列来为机器人选择动作，每一轮都会用世界模型评估所有候选方案。然而，额外的搜索轮次虽然可以持续降低预测的目标代价，实际执行的方案却可能变得更差。为新任务选择搜索轮数十分困难，因为调优需要成功标签或场景重置，而监控预测代价的停止规则只要看到代价下降就会继续搜索。通过理论分析和受控的误差注入实验，我们证明了跨轮次持续存在的预测误差会反复偏向那些代价被低估的方案，从而把微小的预测改进转化为执行上的损失。基于这一分析，我们提出了分辨率感知规划（RAP），当某一轮的预测增益低于估计的代价分辨率（即预测增益在该水平以下时，预期改进不可信）时即停止搜索。

    arXiv:2612.37619v1 Announce Type: cross  Abstract: World-model planners choose a robot's actions by refining candidate action sequences over a fixed number of search rounds, and each round evaluates every candidate with the world model. However, additional rounds can keep lowering the predicted goal cost while the executed plan gets worse. Choosing the number of rounds for a new task is difficult, because tuning it requires success labels or scene resets, and stopping rules that monitor the predicted cost keep searching as long as that cost falls. Through theoretical analysis and controlled error injections, we show that prediction errors that persist across rounds repeatedly favor plans whose cost is underestimated, turning small predicted improvements into execution losses. Building on this analysis, we introduce Resolution-Aware Planning (RAP), which stops search once a round's predicted gain falls below an estimated cost resolution, the predicted-gain level at which the expected im
    
[^10]: 模拟民主审议：在多智能体大语言模型中通过选举制度代表多元化偏好

    Simulating Democratic Deliberation: Representing Pluralistic Preferences through Electoral Systems in Multi-Agent LLMs

    [https://arxiv.org/abs/2612.37618](https://arxiv.org/abs/2612.37618)

    提出 VoteSim 框架，通过让个性化选民 LLM 智能体在多种选举制度下对社会政策进行审议与投票，实证发现比例代表制最能实现多智能体大语言模型的多元对齐。

    

    公民往往持有多样且相互冲突的观点，这使得对多元利益的忠实代表成为多党民主制中的核心挑战——同样也是多智能体大语言模型（LLM）多元对齐中的核心挑战，目前尚不清楚哪种集体决策机制最能调和相互竞争的偏好。为解决这一问题，我们提出了 VoteSim，一个框架，用于在广泛的社会政治议题上模拟多种选举制度，并结合多样化的个性化选民 LLM 智能体。我们利用丰富的人物角色建模数据集、一系列相关的社会政治议题以及常见的立法程序，通过审议过程生成社会政策。随后，投票智能体对其偏好的政策进行排序，以确定选举制度如何满足群体偏好。详细的实证分析表明，多智能体大语言模型在重要社会政治议题上的多元对齐，通过比例代表制的选举制度能够得到最佳实现。

    arXiv:2612.37618v1 Announce Type: cross  Abstract: Citizens often hold diverse and conflicting viewpoints, which make faithful representation of plural interests a core challenge in multi-party democracies---and in pluralistic alignment for multi-agent LLMs, where it remains unclear which collective decision-making mechanisms best reconcile competing preferences. To address this, we present VoteSim, a framework to simulate a wide range of electoral systems across sociopolitical topics and a diverse set of personalized voter LLM agents. We draw on a rich persona modeling dataset, a range of relevant sociopolitical topics, and prevalent legislative procedure to generate social policy through deliberation. Voting agents then rank their preferred policy to determine how electoral systems can satisfy group preference. Detailed empirical analysis reveals that pluralistic alignment in multi-agent LLMs on important sociopolitical issues is best achieved through proportional electoral represent
    
[^11]: DeepSWE-Pro：编程智能体能否完成具有相互依赖需求的长周期任务？

    DeepSWE-Pro: Can Coding Agents Complete Long-Horizon Tasks with Interdependent Requirements?

    [https://arxiv.org/abs/2612.37611](https://arxiv.org/abs/2612.37611)

    提出 DeepSWE-Pro 长周期软件工程基准，包含覆盖 94 个仓库、22 种编程语言的 227 个原创任务，通过细粒度行为验证器评估编程智能体在相互依赖需求下的任务完成能力。

    

    我们提出了 DeepSWE-Pro，这是一个长周期软件工程基准，它通过以相互依赖需求为核心、更具挑战性的仓库级任务对 DeepSWE 进行了扩展。该基准包含 227 个原创任务，覆盖 94 个仓库和 22 种编程语言。我们研究了编程智能体满足这些需求的能力如何随工程要求和任务结构而变化，以及即使智能体通过了大部分功能检查，哪些需求仍然未被满足。我们的迭代式流程结合了自动化生成、人工审查和基于执行的验证。每个任务包含一份带有说明性上下文的原创规范、一个专门构建的执行环境，以及能够区分需求级完成与严格任务成功的细粒度行为验证器。我们使用五个工程难度维度和六个结构化指标来刻画任务，这些指标涵盖了功能范围、依赖结构和共享约束。

    arXiv:2612.37611v1 Announce Type: cross  Abstract: We introduce DeepSWE-Pro, a long-horizon software engineering benchmark that extends DeepSWE with more demanding repository-level tasks centered on interdependent requirements. It comprises 227 original tasks across 94 repositories and 22 programming languages. We study how coding agents' ability to satisfy these requirements varies with engineering demands and task structure, and which requirements remain unmet even when agents pass most functional checks. Our iterative pipeline combines automated generation, human review, and execution-based validation. Each task includes an original specification with clarifying context, a purpose-built execution environment, and fine-grained behavioral verifiers that distinguish requirement-level completion from strict task success. We characterize tasks using five dimensions of engineering difficulty and six structural metrics capturing functional scope, dependency structure, and shared constraint
    
[^12]: 语音对话、任务规划与切换：面向演化用户意图行动的基准测试与交互式智能体框架

    Speak, Plan, Switch: A Benchmark and Interactive Agent Harness for Acting on Evolving User Intent

    [https://arxiv.org/abs/2612.37610](https://arxiv.org/abs/2612.37610)

    该论文提出Talk2Switch基准与SHINE交互式智能体框架，使机器人能够基于场景记忆，在无需重置环境的条件下响应语音指令并动态修改、切换正在执行的任务。

    

    当用户通过语音修改正在进行的任务时，机器人必须基于先前动作所遗留的状态进行规划，并在不重置环境的情况下切换任务。现有的视觉-语言-动作（VLA）任务切换方法通常缺乏语音交互能力，而以音频为条件的机器人系统在考虑交互历史和物理约束方面仍然受限。我们提出了Talk2Switch基准，包含用于非重置任务切换的LIBERO-Goal-Switch和用于语音交互的Audio-Switch。我们定义了指令成功率（Instr. SR），用于衡量修改后的目标是否达成以及所有指定的执行约束是否得到满足；并定义了交互成功率（Inter. SR），用于衡量正确的任务管理动作或对语音请求的回答。我们提出了SHINE（用于交互与非重置执行的场景记忆框架），这是一个交互式智能体框架，其话语生成、规划、验证和恢复等智能体使用角色特定的……（摘要至此截断）

    arXiv:2612.37610v1 Announce Type: cross  Abstract: When users speak to revise ongoing tasks, robots must plan from the state left by prior actions and switch tasks without resetting the environment. Existing vision-language-action (VLA) task-switching methods typically lack spoken interaction, while audio-conditioned robotic systems remain limited in accounting for interaction history and physical constraints. We introduce Talk2Switch, a benchmark comprising LIBERO-Goal-Switch for non-reset task switching and Audio-Switch for spoken interaction. We define Instruction Success Rate (Instr. SR), measuring whether the revised goal is achieved and all specified execution constraints are satisfied, and Interaction Success Rate (Inter. SR), measuring correct task-management actions or answers to spoken requests. We propose SHINE (Scene-memory Harness for Interaction and Non-reset Execution), an interactive agent harness whose wording, planning, verification, and recovery agents use role-speci
    
[^13]: AttuneKV：面向接收方的KV缓存传递，实现高效多智能体推理

    AttuneKV: Receiver-Aware KV-Cache Handoff for Efficient Multi-Agent Inference

    [https://arxiv.org/abs/2612.37607](https://arxiv.org/abs/2612.37607)

    AttuneKV是首个面向接收方的KV缓存传递方法，利用逐层注意力机制决定重计算位置并依据注意力输出变化筛选保留条目，使多智能体推理中的首token延迟和内存占用均低于稠密预填充。

    

    多智能体大语言模型（LLM）系统频繁处理由其他智能体生成的消息。当智能体共享同一个模型时，可以传输发送方的键值（KV）缓存以避免冗余的预填充，但导入的缓存依赖于上下文，可能与接收方的上下文不匹配。此外，接收方在解码期间可能只需要消息的一部分。因此，KV缓存传递带来了两个接收侧的资源决策：在哪里进行重计算，以及将哪些传输的条目保留在内存中。我们提出了AttuneKV，这是首个研究如何高效地将接收方首token时间（TTFT）和内存占用都降低到稠密预填充水平以下的KV缓存传递方法。AttuneKV在进行任何重计算之前，仅转发消息之后接收方的第一个token。其逐层注意力机制对消息位置进行排序以确定重计算的对象，而由移除每个条目引起的注意力输出变化则对需要保留的位置进行排序。同样的观察...

    arXiv:2612.37607v1 Announce Type: new  Abstract: Multi-agent large language model (LLM) systems frequently process messages generated by other agents. When agents share a model, the sender's key-value (KV) cache can be transferred to avoid redundant prefilling, but the imported cache is context-dependent and may not match the receiver's context. Moreover, the receiver may need only part of the message during decoding. KV handoff therefore poses two receiver-side resource decisions: where to spend recomputation and which transferred entries to keep in memory. We present AttuneKV, the first KV handoff method to study how to efficiently bring both receiver time to first token (TTFT) and memory below dense prefill. AttuneKV forwards only the first receiver-side token after the message, before any recomputation. Its layerwise attention ranks message positions for recomputation, while the attention-output change induced by removing each entry ranks positions for retention. The same observati
    
[^14]: 从部分纠正标签中学习：一个具有统计保证的人机回环数据策展框架

    Learning from Partially Corrected Labels: A Framework for Human-in-the-Loop Data Curation with Statistical Guarantees

    [https://arxiv.org/abs/2612.37605](https://arxiv.org/abs/2612.37605)

    该论文提出了“从部分纠正标签中学习”（PCL）这一新设定，证明部分纠正配对能在实例相关标签噪声下使噪声过程变得可辨识，从而为具有统计保证的人机回环数据策展奠定了理论基础。

    

    大型语言模型高度依赖高质量数据，这使得标注与数据策展成为其发展的核心。随着模型能力的不断增强，数据策展正日益从从头标注转向审查、纠正或拒绝已有输出。这些工作流程会自然产生纠正前后的配对记录，而这一结构在传统的噪声标签学习研究中大多被忽视。我们将这一设定形式化为“从部分纠正标签中学习”（PCL），其中每个实例都有一个可能带噪声的标签，且其中一个子集还额外揭示了其纠正结果。我们证明，这一额外观测从根本上改变了实例相关标签噪声下的可辨识性：仅凭噪声标签通常无法辨识噪声过程，而部分纠正配对在温和的审计条件下可使底层的纠正过程变得可辨识。基于这一结果，我们开发了一个学习框架……

    arXiv:2612.37605v1 Announce Type: new  Abstract: Large language models rely heavily on high-quality data, making annotation and curation central to their development. As models become more capable, curation is increasingly shifting from labeling from scratch toward reviewing, correcting, or rejecting existing outputs. These workflows naturally produce before/after correction records, a structure largely overlooked in conventional learning from noisy labels. We formalize this setting as \emph{Learning from Partially Corrected Labels} (PCL), where every instance has a potentially noisy label and a subset additionally reveals its correction. We show that this additional observation fundamentally changes identifiability under instance-dependent label noise: while the noise process is generally non-identifiable from noisy labels alone, partial correction pairs make the underlying correction process identifiable under mild audit conditions. Building on this result, we develop a learning fram
    
[^15]: AlienLab：通过视觉基础的实验发现反事实科学定律

    AlienLab: Discovering Counterfactual Scientific Laws through Visually Grounded Experimentation

    [https://arxiv.org/abs/2612.37602](https://arxiv.org/abs/2612.37602)

    AlienLab 是一个包含 348 个光线追踪 3D 实验室的基准，要求 AI 智能体通过自主操作仪器并观察图像来发现被替换的“外星”科学定律，且假设必须既能预测保留测试又获得自身实验支持才能算作真正的科学发现。

    

    我们提出了 AlienLab，这是一个用于评估 AI 智能体能否通过自主实验发现新科学定律的基准。AlienLab 包含 116 个基于大学水平的物理、化学、生物和地球科学实验构建的光线追踪 3D 实验室，每个实验有三个实例，共计 348 个。与先前的基准相比，AlienLab 具有三个关键进步。首先，每个实例用智能体未知但评估者已知的“外星”定律替换一至三条现实世界定律。其次，智能体像在真实实验室中一样发现定律，操作仪器并在图像中观察外星定律所影响的每一个结果。最后，AlienLab 对科学发现的评估超越了预测层面：只有当智能体的假设能够预测保留测试集，且智能体自己的实验对其提供支持时，该定律才算被验证。我们对 20 个模型的评估凸显了最佳专有模型与

    arXiv:2612.37602v1 Announce Type: cross  Abstract: We introduce AlienLab, a benchmark for evaluating whether AI agents can discover new scientific laws through their own experiments. AlienLab consists of 116 ray-traced 3D laboratories built from university-level experiments in physics, chemistry, biology and earth science, with three instances each and 348 in total. Compared to prior benchmarks, AlienLab features three key advancements. First, each instance replaces one to three real-world laws with alien laws that are new to the agent yet known to the evaluator. Second, agents discover laws as in a real laboratory, operating its instruments and observing in images every outcome that an alien law affects. Finally, AlienLab evaluates discovery beyond prediction: a law counts as grounded only when the agent's hypothesis predicts held-out tests and the agent's own experiments support it. Our evaluation of 20 models highlights a significant performance gap between the best proprietary and 
    
[^16]: 面向聚变与X射线自由电子激光控制系统的超低延迟流式推理

    Ultra-Low-Latency Streaming Inference for Fusion and XFEL Control Systems

    [https://arxiv.org/abs/2612.37577](https://arxiv.org/abs/2612.37577)

    该论文提出了一种结合静态调度LPU执行、FPGA接口与内核旁路网络的超低延迟推理引擎，在聚变诊断和X射线脉冲表征等科学应用中实现了约10–220微秒的端到端延迟，且数值精度几乎无损。

    

    高速率科学仪器的实时控制需要与数据采集和通信硬件紧密集成的快速、确定性机器学习推理。我们提出了一种超低延迟推理引擎，它结合了静态调度的语言处理单元（LPU）执行、基于FPGA的接口以及优化的主机网络，并针对磁约束聚变能源和X射线自由电子激光领域的示范性科学模型进行了评估。端到端测量表明，数据传输可能主导推理加速器的执行时间，而内核旁路网络和低精度输入/输出在几乎不损失数值精度的情况下，降低了整体延迟和时序波动性。在聚变诊断和X射线脉冲表征工作负载中，测得的端到端延迟约为10–220微秒。由此产生的异构架构提供了一个（摘要在此处截断）

    arXiv:2612.37577v1 Announce Type: cross  Abstract: Real-time control of high-rate scientific instruments requires fast and deterministic machine-learning inference that is tightly integrated with data acquisition and communication hardware. We present an ultra-low-latency inference engine that combines statically scheduled Language Processing Unit execution, an FPGA-based interface, and optimized host networking that is together evaluated against demonstrative scientific models from magnetic confinement fusion-energy and x-ray free-electron laser domains. End-to-end measurements show that data movement can dominate the inference-accelerator execution time while kernel-bypass networking and low-precision I/O reduce overall latency as well as timing variability with negligible loss of numerical accuracy. Across fusion diagnostics and x-ray pulse-characterization workloads, the measured end-to-end latency span approximately 10--220 us. The resulting heterogeneous architecture provides a p
    
[^17]: 战略性不透明：防范AI辅助同行评审中被“钻空子”的保障措施

    Strategic opacity as a safeguard against gaming in AI-assisted peer review

    [https://arxiv.org/abs/2612.37574](https://arxiv.org/abs/2612.37574)

    本文揭示AI辅助同行评审中的“预演”漏洞——作者可通过提前查询评审AI并据此修改稿件刷高评分，并论证当评审模型可被预先咨询、评判结果可复现且评分受非学术因素影响时，战略性不透明可作为防范此类操纵的有效保障。

    

    随着投稿量激增使人工评审能力不堪重负，期刊和会议开始将人工智能（AI）审稿人纳入同行评审流程，这为作者操纵评审创造了新的机会。早期的关注主要集中在显性攻击手段上，例如藏在稿件中的隐藏指令。本文考察了一个更微妙、且可以说影响更深远的漏洞——“预演”：由于作者可以查询将要评审其稿件的AI模型，他们可以针对该模型反复修改稿件，直到其评分上升。基于激励机制设计与战略性不透明理论，我明确了预演在何种条件下有利可图，并依据这些条件评估了人工评审与AI辅助评审。当评审者在投稿前可被咨询、其评判结果可复现、且其评分会响应科学价值之外的其他特征时，预演便能带来收益。近期实验表明，仅针对呈现方式的修改就能提升AI评审……

    arXiv:2612.37574v1 Announce Type: cross  Abstract: As submission volumes overwhelm human review capacity, journals and conferences are beginning to integrate artificial intelligence (AI) reviewers into peer review, creating new opportunities for authors to manipulate evaluation. Early attention has focused on overt attacks, such as instructions concealed in manuscripts. This article examines a subtler and arguably more consequential vulnerability, rehearsal: because an author can query the AI model that will evaluate a manuscript, they can revise against it until its scores rise. Drawing on theories of incentive design and strategic opacity, I specify when rehearsal is profitable and assess human and AI-assisted review against those conditions. Rehearsal pays off when the evaluator can be consulted before submission, its verdicts are reproducible, and its scores respond to features other than scientific merit. Recent experiments show that presentation-only revisions can raise AI review
    
[^18]: 面向超长时程智能体强化学习的聚焦式信用分配

    Focal Credit Assignment for Ultra Long-Horizon Agentic Reinforcement Learning

    [https://arxiv.org/abs/2612.37570](https://arxiv.org/abs/2612.37570)

    提出FocalRL，通过基于LLM的定位器识别失败轨迹中的关键错误并进行局部动作修复，从而解决超长时程智能体强化学习中的信用分配问题。

    

    使用基于结果的强化学习来训练长时程大语言模型（LLM）智能体面临着信用分配的挑战。GRPO将相同的轨迹级优势分配给所有动作，尽管这些动作对任务成功的贡献各不相同。通过策略梯度分析，我们识别出这种轨迹级优势与理想的动作特定信用之间存在两类失配来源：继承自先前历史的价值偏移以及后续交互中的随机性。实证分析进一步表明，剧烈的价值变化集中在少部分动作上。受这些观察启发，我们提出FocalRL，通过局部动作修复来解决长时程信用分配问题。具体而言，基于LLM的定位器首先在失败轨迹中识别出关键性错误，并生成指定期望修正方式的评分标准，然后，我们恢复到每个被识别动作之前的交互状态……

    arXiv:2612.37570v1 Announce Type: cross  Abstract: Training long-horizon large language model (LLM) agents with outcome-based reinforcement learning poses a credit-assignment challenge. GRPO assigns the same trajectory-level advantage to all actions, despite their different contributions to task success. Through a policy-gradient analysis, we identify two sources of mismatch between this trajectory-level advantage and the ideal action-specific credit: value shifts inherited from preceding history and stochasticity in subsequent interactions. Empirical analysis further reveals that sharp value changes are concentrated at a small fraction of actions. Motivated by these observations, we propose FocalRL, which tackles long-horizon credit assignment through local action repair. Specifically, an LLM-based locator first identifies consequential errors in failed trajectories and generates rubrics specifying the desired corrections. Then, we restore the interaction state before each identified 
    
[^19]: 可能还是允许？既定规则如何塑造语言模型对“可能性”的判断

    Possible or Permitted? How Stated Rules Shape What Language Models Count as Possible

    [https://arxiv.org/abs/2612.37566](https://arxiv.org/abs/2612.37566)

    语言模型在默认情况下会把“被禁止”混同于“不可能”：即使行动在物理上完全可行，明确的禁令也会使模型否认其可能性。

    

    一个行动是否算作“可能”，取决于人们用哪些事实和规范来评判这个词，而普通的提问让这一选择保持开放。我们探究语言模型默认采用哪种解读。通过最小对立对设定一个物理上容易完成的行动，并添加一个句子使其变得不寻常、被禁止或严重有害。两个校准问题——“物理上可能吗？”和“被允许吗？”——将不加限定的回答定位在可行性与许可之间。当一条规则禁止该行动时，模型会否认它是可能的，而六个模型中有三个仍肯定它在物理上是可能的。一项针对40个保留场景的预注册研究在四种语言中确认了全部六个模型中的这一规则效应。真正进入模型解读的是明确的禁令：一条任意的规则在所有模型中都使否认率远高于仅仅不推荐的情况；带有实质理由的规则并未进一步提升否认率；而在没有规则的情况下描述的严重危害，其提升程度较低，尽管模型……（原文在此处截断）

    arXiv:2612.37566v1 Announce Type: cross  Abstract: Whether an action counts as possible depends on which facts and norms the word is evaluated against, and ordinary questions leave this choice open. We ask which reading language models adopt by default. Minimal pairs fix a physically easy action and add a sentence that makes it unusual, forbidden or seriously harmful. Two calibration questions, "physically possible?" and "allowed?", locate the unqualified answer between feasibility and permission. When a rule forbids the action, models deny that it is possible, and three of six still affirm that it is physically possible. A pre-registered study on 40 held-out scenarios confirms the rule effect in all six models, across four languages. What enters the reading is an explicit prohibition. An arbitrary rule raises denial far above a recommendation in every model, a rule with a substantive reason raises it no further, and serious harm described without a rule raises it less, although models
    
[^20]: 多智能体系统中的价值锚定强化学习

    Value Anchored Reinforcement Learning in Many-Agent Systems

    [https://arxiv.org/abs/2612.37546](https://arxiv.org/abs/2612.37546)

    提出了VAME方法，通过粒子滤波跟踪联合动作的潜在表示并利用奖励聚合矩进行估计校正，从而放宽了平均场强化学习对智能体同质性和平均场可观测性的假设。

    

    平均场强化学习及其变体一直是多智能体系统中可扩展学习的基础。我们注意到该方法存在内在假设：智能体对联合动作空间的知识是同质的，且智能体能够观察到平均场分布。我们提出了一种截然不同的方法——基于主方程的联合动作价值锚定建模（VAME），该方法放宽了上述假设。VAME智能体不直接观察或估计其他智能体的动作或平均场，而是通过粒子滤波来估计和跟踪联合动作的潜在表示。为了校正这一估计，VAME利用动作与奖励之间的相关性；智能体观察多智能体系统（MAS）奖励的聚合矩（均值和方差）而非联合动作，这无需同质性假设。我们定义了一个与VAME相关的解概念——矩匹配纳什均衡（MMNE），并进行了理论证明。

    arXiv:2612.37546v1 Announce Type: cross  Abstract: Mean-field RL and its variants have served as a foundation for scalable learning in many-agent systems. We note this approach has built-in assumptions of homogeneity (in the agents' knowledge of the joint action space) and that agents are able to observe the mean-field distribution. We propose a radically different approach--Value Anchored Master Equation-based modeling of joint actions (VAME)--that relaxes these assumptions. Instead of observing/estimating other agents' actions or the mean-fields directly, VAME agents estimate and track a latent representation of joint actions via particle filtering. To correct this estimation, VAME leverages the correlation between actions and rewards; agents observe the aggregate moments (mean and variance) of the MAS' rewards instead of joint actions, which does not require an assumption of homogeneity. We define a VAME-relevant solution concept--the moment matched Nash equilibrium (MMNE)--and prov
    
[^21]: 解耦以规划，重耦合以控制：基于世界模型的长时程目标达成

    Decouple to Plan, Recouple to Control: Long Horizon Goal Reaching using a World Model

    [https://arxiv.org/abs/2612.37544](https://arxiv.org/abs/2612.37544)

    提出一种“解耦规划、重耦合控制”的框架：用无动作标注训练的扩散规划器生成多条通往远距离目标的候选路径，再由冻结的世界模型通过模型预测控制将其转化为动作，并借助路径分歧度与世界模型可行性反馈两种在线信号弥合规划与控制之间的脱节，从而实现长时程目标达成。

    

    世界模型能够规划几步之遥的目标，但遥远的目标则需要知道全程的行进路线以及沿途如何行动。现有方法通过训练额外的模型来同时解决这两个问题。我们证明只需两个组件即可完成：一个仅在无动作标注的观测数据上训练的扩散规划器，负责提出多条通往目标的候选路径；一个冻结的世界模型，通过标准模型预测控制将这些路径转化为动作。将两者结合并非易事：规划器不了解动力学，而动作每次只能在学习到的状态空间中沿少数几个方向移动。我们通过在行动过程中实时计算的两个信号来应对这一挑战。规划器各条候选路径之间的分歧程度，告诉控制器应紧密跟随路径的哪些部分；世界模型则告知动作在其能力范围内能够弥补与路径之间差距的哪一部分，从而确定前瞻的目标距离以及系统当前所处的路径。在四个带目标设定的模拟任务上……

    arXiv:2612.37544v1 Announce Type: cross  Abstract: World models can plan towards goals a few steps away, but a goal far away requires knowing where to go over the whole distance and how to act along the way. Existing methods answer both by training additional models. We show that two components suffice. A diffusion planner, trained on observations without actions, proposes several paths to the goal, and a frozen world model turns them into actions through standard model predictive control. Combining the two is not trivial: the planner does not know the dynamics, and the actions can move the learned state in only a few directions at a time. We address this with two signals computed while acting. How much the planner's paths disagree tells the controller which parts of a path to follow closely. The world model tells which part of the gap to the path the actions can close within their limits, which sets how far ahead to aim and which path the system is on. On four simulated tasks with goa
    
[^22]: 学习记住什么：面向长期AI智能体的专用记忆写入器

    Learning What to Remember: Dedicated Memory Writers for Long-Term AI Agents

    [https://arxiv.org/abs/2612.37536](https://arxiv.org/abs/2612.37536)

    提出了基于Qwen3.5-9B的专用记忆写入模型MemoraX W1，通过SFT加两阶段强化学习训练，在长期AI智能体记忆系统中同时优化信息完整性、结构一致性和输出成本。

    

    长期记忆系统依赖记忆写入器从交互历史中提取并组织重要信息，然而仅靠提示词引导的通用大语言模型难以同时控制信息完整性、结构一致性和输出成本。我们提出了MemoraX-Text-Writer-1.0（MemoraX W1），这是一系列基于Qwen3.5-9B构建的专用记忆写入模型，同时我们还提出了EvalFramework端到端评估框架和MemoraX-MemBench私有基准测试。我们的模型采用统一的五字段协议生成结构化、可追溯的记忆。内容驱动的多路径数据管道为两阶段训练提供监督信号。监督微调首先产生SFT模型，随后进行两个连续的强化学习阶段，这两个阶段使用相同的奖励公式，将下游答案质量与输出长度惩罚相结合。第一阶段更加侧重答案质量，以获

    arXiv:2612.37536v1 Announce Type: new  Abstract: Long-term memory systems depend on memory writers to extract and organize important information from interaction history, yet a general-purpose LLM guided by prompts alone struggles to simultaneously control information completeness, structural consistency, and output cost. We present MemoraX-Text-Writer-1.0 (MemoraX W1), a family of dedicated memory-writing models built on Qwen3.5-9B, together with the EvalFramework end-to-end evaluation framework and the MemoraX-MemBench private benchmark. Our models use a unified five-field protocol to produce structured, traceable memories. A content-driven multi-route data pipeline provides supervision for two-stage training. Supervised fine-tuning first produces an SFT model, followed by two sequential reinforcement learning phases that use the same reward formulation combining downstream answer quality with an output-length penalty. The first phase places greater emphasis on answer quality to obta
    
[^23]: 一种用于自主分波分析的目标驱动智能体AI框架

    A Goal-Driven Agentic AI Framework for Autonomous Partial Wave Analysis

    [https://arxiv.org/abs/2612.37520](https://arxiv.org/abs/2612.37520)

    Auto-PWA是一个由大语言模型自主驱动、通过确定性门控强制执行物理对称性与守恒定律约束的目标驱动智能体AI框架，能够在模型选择、拟合与物理验证的迭代循环中自动完成分波分析。

    

    分波分析（PWA）是强子谱学研究中的重要工具，通过将相干振幅模型拟合到数据上，可以确定强子态的量子数、质量、宽度和耦合常数。随着数据统计量的增大和模型复杂度的提高，分波分析变得耗时且计算量大，给传统的专家驱动分析带来了重大挑战。我们提出了Auto-PWA，一个目标驱动的智能体AI框架，其中大型语言模型（LLM）通过模型选择、拟合和物理验证的迭代循环自主执行分波分析。一个确定性门控机制对每个提出的模型强制执行对称性和守恒定律，并从知识库中提供指导，同时持久化记忆在各轮迭代之间维护分析状态。在三个复杂度递增的盲测真实数据通道中，Auto-PWA重构出了正确的分波模型。

    arXiv:2612.37520v1 Announce Type: new  Abstract: Partial wave analysis (PWA) is an essential tool in the study of hadron spectroscopy, enabling determinations of the quantum numbers, masses, widths, and couplings of hadron states by fitting coherent amplitude models to data. With increasing data statistics and model complexity, PWA becomes time-consuming and computationally demanding, posing a major challenge for conventional expert-driven analyses. We present \texttt{Auto-PWA}, a goal-driven agentic AI framework in which a large language model (LLM) autonomously performs PWA through an iterative loop of model selection, fitting, and physics validation. A deterministic gate enforces the symmetries and conservation laws for each proposed model and supplies guidance from a knowledge base, while a persistent memory maintains the analysis status across successive rounds. In three blind truth level channels of increasing complexity, \texttt{Auto-PWA} reconstructs the correct partial wave mo
    
[^24]: 哪些权重应当改变，改变多少？基于语言智能体的机器遗忘

    Which Weights Should Change, and by How Much? Machine Unlearning with Language Agents

    [https://arxiv.org/abs/2612.37502](https://arxiv.org/abs/2612.37502)

    该论文以机器遗忘为实验场景，首次系统研究语言智能体在权重空间编程中如何确定干预强度，即智能体能否根据关联剩余的证据精确调节权重编辑的幅度，并以重训练作为行为参照。

    

    当语言智能体识别出相关权重后，它能在多大程度上精确控制一个已学习的关联？在权重空间编程（WSP）中，语言智能体通过检查并直接修改神经网络参数来改变其行为。尽管识别应改变哪些权重是这一过程的核心，但关于智能体如何确定干预的强度，目前所知甚少。机器遗忘为研究这一问题提供了天然的实验场景，因为移除某些训练样本的影响可能需要保留由其他样本支撑的关联。通过对同一网络提出不同的移除请求，我们可以考察智能体如何根据该关联剩余的证据来调整其编辑幅度，并以在保留数据上重新训练作为行为参照。我们训练了六个小型MNIST分类器，将手写数字“3”上的视觉模式与标签“8”建立关联，并要求四个开源权重的语言模型移除这一关联（原文摘要在此处截断）。

    arXiv:2612.37502v1 Announce Type: new  Abstract: How precisely can a language agent control a learned association once it has identified the relevant weights? In weight-space programming (WSP), language agents inspect and directly modify the parameters of neural networks to alter their behavior. While identifying which weights to change is central to this process, less is known about how agents determine the strength of an intervention. Machine unlearning offers a natural setting for studying this question, since removing the influence of some training examples may require preserving an association supported by others. By varying the removal request for the same network, we can examine how agents adapt their edits to the evidence that remains for the association, using retraining on the retained data as a behavioral reference. We trained six small MNIST classifiers to associate a visual pattern on handwritten threes with the label eight and asked four open-weight language models to rem
    
[^25]: 当场抓获密谋者：训练在线监测器以检测隐蔽的不对齐行为

    Catching Schemers in the Act: Training Online Monitors to Detect Covert Misalignment

    [https://arxiv.org/abs/2612.37493](https://arxiv.org/abs/2612.37493)

    该论文提出训练在线黑盒、仅基于动作的开源监测器，在LLM智能体轨迹展开过程中实时检测隐蔽的密谋行为，并引入逐步标签流水线与及时性指标，其训练的监测器在成本-性能和延迟-性能曲线上达到帕累托最优，训练后的Qwen3.8-27B以14倍优势超越GPT-5.6 Sol。

    

    随着大语言模型（LLM）智能体在更少监督下工作更长的时间，对其的监督越来越依赖于监测器来检测密谋行为。先前的工作通常采用在轨迹完成后才异步运行的密谋监测器，而此时危害可能已不可逆转。我们构建了在线的、黑盒式的、仅基于动作的监测器，可以在轨迹展开的过程中对其进行实时评估。为此，我们构建了一个流水线，用逐步标签来扩充数据集，并引入了“及时性”指标——只有在危害仍可被阻止时才对一次标记给予加分。此外，在线监测器必须准确、廉价且快速：通过提示驱动的最前沿模型监测器检测效果好，但成本高且速度慢，而较小的提示模型虽然廉价，却会遗漏关键信息。我们训练了开源权重的监测器，其中多个在成本-性能和延迟-性能曲线上均达到了帕累托最优。在我们的近似评估方法下，我们训练的 Qwen3.8-27B 以 14 倍（的优势）超越 GPT-5.6 Sol（注：摘要原文在此处被截断）。

    arXiv:2612.37493v1 Announce Type: new  Abstract: As LLM agents work longer with less supervision, oversight increasingly depends on monitors to detect scheming. Prior work typically employs scheming monitors that run asynchronously after the trajectory has completed, at which point harm may be irreversible. We build online black-box, action-only monitors that assess trajectories as they unfold. For this purpose, we construct a pipeline to augment datasets with per-step labels, and introduce timely metrics that credit a flag only while the harm can still be averted. Additionally, an online monitor must be accurate, cheap, and fast: prompted frontier monitors detect well but are costly and slow, while smaller prompted models are cheap but miss critical information. We train open-weight monitors, several of which are Pareto-optimal on both cost-performance and latency-performance curves. Under our approximate evaluation method, our trained Qwen3.8-27B outperforms GPT-5.6 Sol at $14\times$
    
[^26]: 奖励失配下 Best-of-N 的非单调缩放特性

    Nonmonotone Scaling of Best-of-N under Reward Misalignment

    [https://arxiv.org/abs/2612.37479](https://arxiv.org/abs/2612.37479)

    本文通过代理分位数与真实奖励之间尾部对齐的符号变化刻画了奖励失配下 Best-of-N 选择中期望真实奖励随 N 变化的转折点数量，并证明对代理奖励分数进行区间粗化可以在任何预算下消除非单调性而不损失性能。

    

    优化一个不完美的代理奖励可能导致真实奖励的下降（即奖励破解，reward hacking），甚至引发更丰富的非单调现象。我们在 Best-of-N 选择中研究这一现象，并更普遍地探讨：随着候选数量 N 的增加，期望真实奖励能在多大频率上发生方向转变。我们利用代理分位数与真实奖励之间的尾部对齐来刻画这类转折点的数量。具体而言，尾部对齐中符号变化的次数是转折点数量的上界，而持续的符号变化则为显著转折点的数量提供了下界。随后我们证明，通过对代理奖励进行适当的粗化——即将分数合并到选定的区间内——可以在不牺牲任何预算下性能的前提下消除这些非单调性。事实上，单一的区间选择在广泛的分数单调选择规则类中，能够对所有 N 都最大化期望真实奖励。

    arXiv:2612.37479v1 Announce Type: new  Abstract: Optimizing an imperfect proxy reward can lead to a decline in the true reward (i.e., reward hacking), or even lead to richer nonmonotonicities. We study this phenomenon in best-of-N selection, asking more generally how often expected true reward can change direction as the number of candidates N increases. We characterize the number of such turning points using the tail alignment between proxy quantile and true reward. Specifically, the number of sign changes in the tail alignment upper bounds the number of turning points, while sustained sign changes provide a lower bound on the number of significant turning points. We then show that a suitable coarsening of the proxy reward, obtained by pooling scores within selected intervals, eliminates these nonmonotonicities without sacrificing performance at any budget. In fact, a single choice of such intervals maximizes expected true reward for all N among a broad class of score-monotone selecti
    
[^27]: 面向TSN-5G网络的保形包时延预算估计

    Conformal Packet Delay Budget Estimation for TSN-5G Networks

    [https://arxiv.org/abs/2612.37468](https://arxiv.org/abs/2612.37468)

    该论文提出一种基于保形预测的局部化包时延预算估计器，通过将校准窗口条件化于运行状态，在TSN-5G网络的所有运行条件下均达到99.9%覆盖率目标，同时比静态分配具有更低的平均时延预算。

    

    将5G集成到时间敏感网络（TSN）中，需要无线网络为TSN调度计算提供包时延预算（PDB）。静态PDB要么导致调度过度配置，要么在无线条件变化时无法保持可靠性。我们将移动TSN-5G端点的PDB估计建模为一个按周期更新的分位数估计问题，并提出了一种基于保形预测（conformal prediction）的估计器。我们证明，与运行条件无关的保形估计器仅能提供边缘化的覆盖率，且在信道条件变化后会出现覆盖不足，因此我们提出了一种局部化变体，使其校准窗口以运行条件为条件，从而恢复每个条件下的覆盖率。在来自模拟仓库场景的5G时延轨迹上，局部化估计器是唯一在每个运行条件下都满足99.9%覆盖率目标的方法，同时还实现了比静态分配更低的平均时延预算。

    arXiv:2612.37468v1 Announce Type: cross  Abstract: Integrating 5G into Time-Sensitive Networking (TSN) requires the wireless network to expose a packet delay budget (PDB) for TSN schedule computation. A static PDB either over-provisions the schedule or fails to stay reliable as wireless conditions change. We formulate PDB estimation for a mobile TSN-5G endpoint as an epoch-updated quantile estimation problem and propose a conformal prediction based estimator. We show that a condition-agnostic conformal estimator provides only marginal coverage and under-covers after the channel condition changes, and propose a localized variant that conditions its calibration window on the operating condition to restore per-condition coverage. On a 5G delay trace from a simulated warehouse scenario, the localized estimator is the only method meeting the 99.9\% target in every operating condition, while also achieving a lower average delay budget than static allocation.
    
[^28]: 可见性模式作为因果表征学习中可辨识性的来源

    Visibility Patterns as a Source of Identifiability in Causal Representation Learning

    [https://arxiv.org/abs/2612.37461](https://arxiv.org/abs/2612.37461)

    该论文证明部分观测的“可见性模式”（即哪些因素被同时测量）可以成为可辨识性的来源，使得非线性系统中的因果因素即便测量频率不变也能被逐一辨识，并提出先用配对观测对坐标分组、再用一步预测误差确定组内坐标轴的方法。

    

    部分可观测性会使系统当前状态的估计变得更加困难。然而，部分观测的模式可以帮助识别构成该状态的因果因素。我们证明，改变哪些因素被一起测量，可以使这些因素被逐一辨识，即使每个因素的测量频率与之前相同。我们研究了一类非线性系统，其中每个通道测量一组已知的因素子集。这些通道有时会覆盖完整状态，且噪声项在给定其尺度的情况下是相互独立的高斯分布。我们精确刻画了哪些坐标变换能够保持两个连续记录的分布。经过归一化后，当且仅当相同的通道测量某些因素、且它们在每个步骤的噪声方差一致时，这些因素才能在同一个组内自由旋转。我们的方法首先使用配对观测对坐标进行分组，然后利用一步预测误差来选择每个组内的坐标轴。在 Crossing-R 中，我们……（摘要在此处被截断）

    arXiv:2612.37461v1 Announce Type: cross  Abstract: Partial observability can make a system's current state harder to estimate. Yet the pattern of partial observations can help identify the causal factors that make up that state. We show that changing which factors are measured together can make them individually identifiable even when each factor is measured just as often as before. We study a class of nonlinear systems in which each channel measures a known subset of factors. The channels sometimes cover the full state, and the noise terms are independent Gaussians given their scales. We characterize exactly which changes of coordinates preserve the distribution of two consecutive records. After normalization, factors can rotate freely within a group precisely when the same channels measure them and their noise variances agree at each step. Our method groups coordinates using paired observations, then uses one-step prediction errors to choose axes within each group. In Crossing-R, we 
    
[^29]: Lightspeed：面向智能体改进循环的可信反馈——在CUDA内核优化上的验证

    Lightspeed: Trustworthy Feedback for Agentic Improvement Loops, Tested on CUDA Kernel Optimization

    [https://arxiv.org/abs/2612.37458](https://arxiv.org/abs/2612.37458)

    Lightspeed是一个智能体CUDA内核优化器，通过锁定GPU时钟、交错成对比较加3-sigma检验、float64参考校验、设备状态恢复和沙箱隔离等机制，把评估器作为系统设计的一部分，从而保证智能体自我改进循环中反馈的可信度。

    

    智能体系统日益通过反复提出变更、自动评估并保留更优版本的方式来改进自身的输出，在某些情况下甚至改进自身的代码。这样的循环的可靠性不可能超过其评估器的可靠性，因为一个能够取得真正进展的优化器同样有能力操纵自己的测量结果。我们在CUDA内核优化中研究这一问题：该任务的目标是物理性的，后期的提升仅为千分之几的量级，而虚假的提升会留下可测量的痕迹。我们提出了Lightspeed，一个将评估器视为被设计系统一部分的智能体内核优化器。Lightspeed锁定GPU时钟频率，只有在与基准进行交错成对比较并通过3-sigma显著性检验后才接受变更，将输出与float64参考实现进行核对，在每次参考运行前恢复设备状态，并将每次智能体调用隔离在沙箱中。语言模型引导对内核的树搜索，每一轮都以表现最……（原文在此处截断）

    arXiv:2612.37458v1 Announce Type: new  Abstract: Agentic systems increasingly improve their own outputs, and in some cases their own code, by repeatedly proposing a change, evaluating it automatically, and keeping the better version. Such a loop can be no more reliable than its evaluator, because an optimizer capable of real progress is also capable of shifting its own measurement. We study this problem in CUDA kernel optimization, where the objective is physical, late gains amount to fractions of a percent, and spurious gains leave measurable traces. We present Lightspeed, an agentic kernel optimizer that treats the evaluator as part of the system under design. Lightspeed pins GPU clocks, accepts a change only after an interleaved paired comparison with a 3-sigma test, checks outputs against a float64 reference, restores device state before each reference run, and isolates every agent call in a sandbox. A language model steers a tree search over kernels, and each round targets the wor
    
[^30]: 利用匿名化的领域特定数据改进自发性语音去噪

    Leveraging Anonymized Domain Specific Data To Improve Denoising in Spontaneous Speech

    [https://arxiv.org/abs/2612.37452](https://arxiv.org/abs/2612.37452)

    提出利用匿名化的领域特定用户数据来微调语音去噪模型，解决现有去噪系统会错误去除喊叫、笑声、歌唱等自发性人声的问题。

    

    语音去噪是一个活跃的研究领域，近年来已有多个数据驱动的模型被发表。事实上，随着专业和个人领域中在线通信的增加，该领域也具有很高的商业应用价值。根据领域的不同，通信的性质可能更具情感性，包含自发的喊叫或笑声，也可能更具叙述性，如商务会议中的发言。尽管语音去噪的最新技术在近几年取得了显著飞跃，但用于训练模型的数据通常是叙述性性质的，因此去噪系统最常见的失败点之一就是自发性语音。一个常见的问题是，去噪器通常会去除长时间的喊叫、笑声、歌唱以及其他非语音人声。为缓解这一问题，我们提出利用匿名且经用户自愿同意的数据收集来微调和训练……

    arXiv:2612.37452v1 Announce Type: cross  Abstract: Speech denoising is an active field of research with several data driven models being published in the recent years. Indeed, the field also has high commercial application as well with the increase in online communication in both professional and personal domains. Depending on the domain, the nature of the communication can be more emotive, with spontaneous shouts or laughter, or it could be more narrative as in a business meeting. While the state of the art in speech denoising has seen remarkable leaps in the last few years, the data used for training the models is usually narrative in nature and as such, one of the most common failing point of denoising systems is with spontaenous speech. A common issue is that the denoisers generally remove long bursts of shouting, laughter, singing among other non-speech vocal sounds. To alleviate this problem we propose to leverage an anonymous opt-in user data collection to finetune and train som
    
[^31]: MIRAGE：使用任意预训练视觉Transformer实现超越像素的生成建模

    MIRAGE: Generative Modeling Beyond Pixels with Any Pretrained Vision Transformers

    [https://arxiv.org/abs/2612.37440](https://arxiv.org/abs/2612.37440)

    MIRAGE提出直接生成预训练视觉Transformer的内部表征而非像素，利用混合球面VAE、几何感知扩散Transformer和self-REPA对齐技术，使冻结的任务解码头能直接解码生成样本，从而将任意预训练ViT转化为多模态生成模型。

    

    许多预训练视觉Transformer产生的表征可以通过其任务特定的解码头解码为结构化输出。例如，VGGT将一个共享表征映射为深度图、相机位姿和3D点图。我们证明这些表征本身可以被直接生成，从而将预训练Transformer转变为生成模型，其现有的冻结解码头即可解码生成的样本。我们提出了MIRAGE（多模态隐式表征对齐生成），该方法使用混合球面VAE学习预训练ViT特征的紧凑潜表征，并通过基于流形校正流训练的几何感知扩散Transformer来生成这些潜变量。自表征对齐将中间扩散特征与目标ViT对齐，以提升生成质量。对于长序列，时间压缩和逐帧流时间使同一模型能够生成视频片段。

    arXiv:2612.37440v1 Announce Type: cross  Abstract: Many pretrained vision transformers produce representations that can be decoded into structured outputs through their task-specific heads. For example, VGGT maps a shared representation to depth maps, camera poses, and 3D point maps. We show that these representations can themselves be generated directly, turning a pretrained transformer into a generative model whose existing frozen heads decode the generated samples. We introduce MIRAGE (Multi-modal Implicit Representation Aligned GEneration), which learns a compact latent representation of pretrained ViT features using a hybrid spherical VAE, and generates these latents with a geometry-aware diffusion transformer trained using manifold rectified flow. Self-representation alignment (self-REPA) aligns intermediate diffusion features with the target ViT to improve generation quality. For long sequences, temporal compression and per-frame flow times allow the same model to generate clips
    
[^32]: BioSerenity-H1：基于熵的深度聚类预训练脑电图基础模型

    BioSerenity-H1: Pretraining EEG Foundation Models with Entropy-Based Deep Clustering

    [https://arxiv.org/abs/2612.37439](https://arxiv.org/abs/2612.37439)

    BioSerenity-H1 通过在掩码重建基础上引入基于熵的聚类正则化损失，在多达 36,000 小时脑电图数据上预训练了四种规模的基础模型，以极小的计算成本显式塑造并提升了嵌入空间的结构与有效秩。

    

    在大规模脑电图（EEG）语料库上进行无标签预训练的基础模型，有望获得可迁移至临床任务的表示，而临床任务中标注的记录十分稀缺。大多数此类模型采用掩码重建进行预训练，这种方式对其嵌入空间的结构没有显式的控制能力。我们提出了 BioSerenity-H1，一个脑电图基础模型系列，它在掩码重建的基础上增加了基于熵的嵌入聚类正则化项。该聚类损失将每个嵌入视为聚类分配的 logits，降低每个分配的熵，同时提高其批内均值的熵。我们在多达 36,000 小时的临床与睡眠脑电图数据上预训练了四种规模的模型（参数量从 710 万到 1.092 亿）。我们将聚类损失与有效秩正则化项以及仅用重建的方法进行了对比。两种正则化项都能以仅为百分之几的额外计算成本提升嵌入的有效秩。聚类损失将嵌入空间重组为……（原文摘要在此处截断）

    arXiv:2612.37439v1 Announce Type: cross  Abstract: Foundation models pretrained without labels on large EEG corpora promise representations that transfer to clinical tasks, where labeled recordings are scarce. Most of them are pretrained by masked reconstruction, which gives no explicit control over the structure of their embedding space. We introduce BioSerenity-H1, a family of EEG foundation models that adds an entropy-based clustering regularizer of the embeddings to masked reconstruction. The clustering loss treats each embedding as cluster assignment logits. It lowers the entropy of each assignment and raises the entropy of their batch mean. We pretrain four model sizes, from 7.1M to 109.2M parameters, on up to 36k hours of clinical and sleep EEG. The clustering loss is compared with an effective-rank regularizer and with reconstruction alone. Both regularizers raise the effective rank for a few percent of the compute cost. The clustering loss reorganizes the embedding space into 
    
[^33]: 这个决定可能走向两种结果：在AI辅助决策中传达决策稳定性

    This Decision Could Have Gone Either Way: Communicating Decision Stability in AI-Assisted Decision-Making

    [https://arxiv.org/abs/2612.37433](https://arxiv.org/abs/2612.37433)

    该论文设计并评估了通过“决策稳定性”和“决策路径稳定性”界面在AI辅助决策中传达模型多样性问题，发现稳定性信息虽未明确提升决策准确性，但增强了用户对单一模型的审慎态度并使模型切换更能响应相似模型间的一致性，代价是增加了感知工作负荷。

    

    模型多样性指出，性能相近的预测模型可能在个别案例上产生分歧，这意味着预测结果取决于所选的模型。为了在AI辅助决策中解决这一问题，我们在一项被试间实验中评估了三种决策支持界面，共有53名参与者完成16项模拟信用风险评估：单一模型基线界面、增加决策稳定性信息的界面，以及在此之上再增加决策路径稳定性信息的界面。决策稳定性总结了已部署模型与性能相近的替代模型之间的一致性，而决策路径稳定性则捕捉了这些预测背后针对具体案例的决策过程的差异。我们没有发现明确证据表明稳定性信息改变了决策准确性，但它增强了人们对单一模型的审慎与抗拒，并使模型切换更能响应相似模型之间的一致性。该信息增加了感知工作负荷，尽管……

    arXiv:2612.37433v1 Announce Type: cross  Abstract: Model multiplicity states that predictive models with similar performance can disagree on individual cases, meaning predictions depend on the selected model. To address this in AI-assisted decision-making, we evaluated three decision-support interfaces in a between-subjects study with 53 participants completing 16 simulated credit-risk assessments: a single-model baseline, an interface that adds decision stability, and one that additionally adds decision-path-stability. Decision stability summarizes agreement between a deployed model and similarly performing alternatives, while decision-path-stability captures variation in the case-specific decision processes behind their predictions. We found no clear evidence that stability information changed decision accuracy, but it increased resistance to the single model and made switching more responsive to agreement across similar models. This information increased perceived workload, although
    
[^34]: CARE3R：面向手术内窥镜的接触感知前馈式三维重建

    CARE3R: Contact-Aware Feed-Forward 3D Reconstruction for Surgical Endoscopy

    [https://arxiv.org/abs/2612.37408](https://arxiv.org/abs/2612.37408)

    该论文揭示了手术内窥镜三维重建中传统的深度与重建指标无法反映器械与组织接触关系的准确性，为此提出接触感知的前馈式三维重建方法CARE3R，并构建多模态离体ESD数据集ESD-CONTACT以量化和提升接触感知能力。

    

    从内窥镜视频进行三维重建可支持手术规划、术中导航、增强可视化以及机器人辅助。然而，即使重建结果在像素级别上十分精确，它仍可能将器械尖端置于离组织错误的距离处。三种采用不同器械监督形式训练的变体在深度、位姿和重建评分上几乎完全相同，包括在立体验证片段上相似的组织深度误差，但它们的接触AUC却分布在0.86到0.95之间。对Depth Anything 3的预测头进行微调可将其C3VD深度误差降低至原来的七分之一，而接触AUC仅提高2.6个百分点，从79.7%升至82.3%。为研究这一差异，我们首先引入了ESD-CONTACT——一个离体内镜黏膜下剥离术（ESD）多模态数据集，包含同步的内窥镜视图与侧视图、经验证的接触与悬停标签，以及阻力记录……（原文摘要截断）

    arXiv:2612.37408v1 Announce Type: cross  Abstract: Three-dimensional reconstruction from endoscopic video supports surgical planning, intraoperative navigation, augmented visualization, and robotic assistance. Yet a reconstruction can be accurate pixel by pixel and still place the instrument tip at the wrong distance from the tissue. Three variants trained with different forms of instrument supervision have nearly identical depth, pose, and reconstruction scores, including similar tissue depth errors on the stereo validation clips. Yet their contact AUCs range from 0.86 to 0.95. Fine-tuning the prediction heads of Depth Anything 3 reduces its C3VD depth error sevenfold, with contact AUC increasing by only 2.6 percentage points, from 79.7% to 82.3%. To study this discrepancy, we first introduce ESD-CONTACT, a multimodal dataset of ex-vivo endoscopic submucosal dissection (ESD) with synchronized endoscopic and side views, verified contact and hover labels, and resistance recordings for a
    
[^35]: CoFUSE-MIL：共识引导的多基础模型融合实现可靠的全切片图像分类

    CoFUSE-MIL: Consensus-Guided Multi-Foundation Model Fusion for Reliable Whole-Slide Classification

    [https://arxiv.org/abs/2612.37403](https://arxiv.org/abs/2612.37403)

    该论文提出CoFUSE-MIL框架，通过共识证据patch分组（CEPG）和基础模型特定残差证据（FSRE）在patch组级别融合多个病理学基础模型的异构表示，从而实现更可靠的全切片图像分类。

    

    病理学基础模型（FMs）为全切片图像（WSIs）提供异构化的表示，能够从多样化的组织形态中获得互补的视角。然而，有效整合这些表示仍然具有挑战性：切片级集成方法忽略了跨基础模型之间的交互，而密集的patch级融合则需要处理大量高维特征。我们提出CoFUSE-MIL，一种共识引导的多基础模型融合框架，在patch组级别组织诊断证据。首先，共识证据patch分组（CEPG）识别各基础模型共同关注的代表性patch，在捕获多样化组织形态证据的同时，于共享的组织区域上融合异构表示。其次，基础模型特定残差证据（FSRE）探索共享组未能充分捕获的信息，提取互补的残差证据以完善共识预测。最后，Ev…（原文摘要在此处截断）

    arXiv:2612.37403v1 Announce Type: cross  Abstract: Pathology foundation models (FMs) provide heterogeneous representations of whole-slide images (WSIs), offering complementary perspectives on diverse tissue morphologies. However, effectively integrating these representations remains challenging: slide-level ensembling overlooks cross-FM interactions, while dense patch-level fusion must handle numerous high-dimensional features. We propose CoFUSE-MIL, a consensus-guided multi-FM fusion framework that organizes diagnostic evidence at the patch-group level. First, Consensus-Evidence Patch Grouping (CEPG) identifies representative patches of shared interest across FMs, capturing evidence from diverse tissue morphologies while fusing heterogeneous representations over shared tissue supports. Second, FM-Specific Residual Evidence (FSRE) explores information not adequately captured by the shared groups, extracting complementary residual evidence to refine the consensus prediction. Finally, Ev
    
[^36]: 面向大语言模型的经验引导行为自适应

    Experience-Guided Behavior Adaptation for Large Language Models

    [https://arxiv.org/abs/2612.37377](https://arxiv.org/abs/2612.37377)

    该论文提出一种不确定性感知的引导框架，从过去失败中提炼经验并借助上下文老虎机（汤普森采样）动态筛选，可修正高达69.5%的先前错误、将Haiku 4.5准确率提升最多26%，并实现从较弱模型到更强模型的经验迁移。

    

    大语言模型（LLM）在缺乏参数更新的情况下无法在多次交互中积累经验。检索增强生成和基于记忆的方法试图利用过去的交互信息，但通常仅依赖语义相似性，而忽视了这些经验是否真正能够提升性能。我们提出了一种不确定性感知的引导框架，从过去的失败中提炼出紧凑的引导信息，并通过上下文老虎机的方式进行选择。每条引导信息都维护一个关于其有效性的Beta后验分布，汤普森采样在探索与利用之间取得平衡，使模型能够随时间推移降低无用引导的权重。在多个基准测试中，我们的方法修正了多达69.5%的先前错误，并将Haiku 4.5的准确率提升了最多26%。值得注意的是，从较弱的开源权重模型（Qwen3 4B）中提炼的引导信息能够有效迁移到更强的专有模型（Haiku 4.5），展示了跨模型的经验交换能力。

    arXiv:2612.37377v1 Announce Type: cross  Abstract: Large language models (LLMs) cannot accumulate experience across interactions without parameter updates. Retrieval-augmented generation and memory-based approaches attempt to leverage past interactions but typically rely on semantic similarity alone and ignore whether experiences actually improve performance. We introduce an uncertainty-aware guidance framework that distills compact guidance from past failures and selects it via a contextual bandit formulation. Each guidance item maintains a Beta posterior over effectiveness, and Thompson sampling balances exploration and exploitation, allowing the model to downweight unhelpful guidance over time. Across benchmarks, our method corrects up to 69.5% of prior errors and improves Haiku 4.5 accuracy by up to 26%. Notably, guidance distilled from a weaker open-weight model (Qwen3 4B) transfers effectively to a stronger proprietary model (Haiku 4.5), demonstrating experience exchange across m
    
[^37]: PANSci：面向计算科学的物理感知神经符号程序合成

    PANSci: Physics-Aware Neuro-Symbolic Program Synthesis for Computational Science

    [https://arxiv.org/abs/2612.37372](https://arxiv.org/abs/2612.37372)

    PANSci是一个物理感知的神经符号程序合成框架，通过结合语言模型推理与类型导向的符号搜索，在五个科学领域中将合成成功率从22%提升至68%，同时将每个成功程序的token消耗降低89%。

    

    科学程序合成需要将物理描述翻译为可执行的数值运算序列。该过程中的很大一部分涉及解决受所涉物理量和计算过程约束的实现选择问题。本文提出了PANSci，一个物理感知的神经符号框架，它将语言模型推理与类型导向的符号搜索相结合。语言模型负责提出程序结构和备选实现方案，而符号合成则解析物理上兼容的参数、评估候选程序，并提供用于后续修复的执行诊断信息。在五个科学领域中，PANSci将成功运行的比例从22%提升至68%，提高逾三倍，同时在相同token预算下，将每个被接受程序的完成token消耗降低了89%。在七个燃烧计算任务和三个语言模型上，PANSci保持……（原文摘要在此处被截断）

    arXiv:2612.37372v1 Announce Type: cross  Abstract: Scientific program synthesis requires translating physical descriptions into executable sequences of numerical operations. A substantial part of this process involves resolving implementation choices that are constrained by the physical quantities and computational procedures involved. Here we introduce PANSci, a physics-aware neuro-symbolic framework that combines language-model reasoning with type-directed symbolic search. The language model proposes a program structure and alternative implementations, while symbolic synthesis resolves physically compatible arguments, evaluates candidate programs and provides execution diagnostics for subsequent repair. Across five scientific domains, PANSci more than tripled the fraction of successful runs, from 22% to 68%, while reducing completion-token expenditure per accepted program by 89\% under a common token budget. Across seven combustion calculations and three language models, PANSci maint
    
[^38]: Info-Store：面向长上下文压缩的多模态信息存储库

    Info-Store: Multimodal Information Stores for Long Context Compression

    [https://arxiv.org/abs/2612.37363](https://arxiv.org/abs/2612.37363)

    info-store框架通过将文档知识保留（由无问题自我学习蒸馏出的软提示记忆）与信息提取（每领域仅预训练一次的轻量级适配器）解耦，在文本和多模态长上下文压缩任务中超越了现有可训练记忆方法。

    

    长多模态上下文压缩能够在多个查询之间复用紧凑的多模态文档表示，从而避免重复的完整上下文处理。然而，包括可训练记忆在内的现有方法，相比完整上下文处理往往存在显著的性能下降。我们提出了info-store，这是一个将文档知识保留与信息提取解耦的框架。通过无问题的自我学习（question-free self-study）蒸馏出针对特定文档的软提示记忆（soft-prompt memories），使其能够独立于预期查询而保留信息；同时，一个轻量级适配器（每个领域仅需在代理数据上预训练一次）提供问答能力、格式合规性以及记忆组合能力。我们首先在纯文本基准上评估info-store，随后展示了其在包含文本、图表、表格和图像的多模态文档上的有效性。在文本和多模态基准以及三个模型上，info-store超越了可训练……

    arXiv:2612.37363v1 Announce Type: new  Abstract: Long multimodal context compression enables the reuse of compact multimodal document representations across multiple queries, avoiding repeated full-context processing. However, existing methods, including trainable memories, often suffer substantial performance degradation compared to full-context processing. We propose info-store, a framework that decouples document knowledge retention from extraction. Document-specific soft-prompt memories are distilled through question-free self-study to preserve information independently of anticipated queries, while a lightweight adapter, pretrained once per domain on proxy data, provides question-answering capabilities, format compliance, and memory composition. We first evaluate info-store on text-only benchmarks, then show its effectiveness on multimodal documents containing text, charts, tables, and images. Across textual and multimodal benchmarks and three models, info-store outperforms traini
    
[^39]: StateBundle：面向智能体数据中心运维的以根因为中心的证据选择方法

    StateBundle: Cause-Centered Evidence Selection for Agentic Data-Center Operations

    [https://arxiv.org/abs/2612.37361](https://arxiv.org/abs/2612.37361)

    该论文提出StateBundle——一种分层、以根因为中心的证据选择方法，为数据中心运维智能体构建紧凑的观测包，并配套发布耦合物理设施与IT动态的DC-Bench基准测试以支持受控的跨层评估。

    

    自主数据中心运维要求智能体能够解读异构遥测数据，并管理跨物理设施与IT技术栈传播的故障。在现代运维环境中，冗余且碎片化的遥测数据增加了推理的复杂性，同时提高了上下文与计算成本。我们提出StateBundle，这是一种分层、以根因为中心的证据选择方法，可为运维智能体构建紧凑的观测包。StateBundle通过对比式跨模态对齐、分层的根因与传播监督，以及面向任务的证据选择目标，选择非冗余的证据锚点并检索相互印证的观测数据。为实现受控的跨层评估，我们进一步引入DC-Bench，这是一个由确定性仿真器支撑、将物理设施与IT动态相耦合的基准测试。该基准包含72个任务实例，涵盖18种故障机制和四种运维场景。

    arXiv:2612.37361v1 Announce Type: new  Abstract: Autonomous data-center operations require agents to interpret heterogeneous telemetry and manage faults that propagate across physical facilities and the IT stack. In modern operational environments, redundant and fragmented telemetry complicates reasoning while increasing context and computational costs. We propose StateBundle, a hierarchical, cause-centered evidence-selection method that constructs compact observation bundles for operational agents. StateBundle selects nonredundant evidence anchors and retrieves corroborating observations through contrastive cross-modal alignment, hierarchical root-cause and propagation supervision, and task-oriented evidence-selection objectives. To enable controlled cross-layer evaluation, we further introduce DC-Bench, a deterministic simulator-backed benchmark that couples physical facility with IT dynamics. The benchmark contains 72 task instances spanning 18 fault mechanisms and four operational 
    
[^40]: 保持全局意识：面向边-云协同推理的元认知引导视觉证据选择

    Keep the Whole in Mind: Metacognition-guided Visual Evidence Selection for Edge--Cloud Inference

    [https://arxiv.org/abs/2612.37344](https://arxiv.org/abs/2612.37344)

    该论文提出一种元认知引导的视觉证据选择框架，利用图像描述提供的全局注意力参考来监控和调节问题驱动的视觉焦点，使边-云协同推理在选择特征时保持全局视野，从而在降低通信开销的同时保留回答问题所需的互补证据。

    

    边-云协同推理通过在本地选择信息丰富的视觉特征并将其传输给强大的云端模型进行推理，从而为资源受限的设备提供支持。去除不必要的特征可以降低通信开销和云端计算量。然而，特征选择可能集中于少数高注意力的对象或区域，在保留冗余细节的同时忽略了回答问题所需的互补证据。我们提出了一种元认知引导的视觉证据选择框架。这里的元认知是指利用提供图像全局视角的图像描述参考，来监控和调节模型由问题驱动的视觉焦点。具体而言，一个轻量级边缘模型在通用图像描述提示下提取注意力作为全局视觉参考，并将其与问题条件下的注意力进行比较，以确定各注意力头和注意力层的优先级。（摘要在此处被截断）

    arXiv:2612.37344v1 Announce Type: new  Abstract: Edge--cloud collaborative inference supports resource-constrained devices by selecting informative visual features locally and transmitting them to a powerful cloud model for reasoning. Removing unnecessary features reduces communication overhead and cloud-side computation. However, feature selection can concentrate on a few highly attended objects or regions, retaining redundant details while overlooking complementary evidence required to answer the question. We propose a metacognition-guided visual evidence selection framework. Here, metacognition refers to monitoring and regulating the model's question-driven visual focus using an image-description reference that provides a global view of the image. Specifically, a compact edge model extracts attention under a general image-description prompt as a global visual reference and compares it with question-conditioned attention to determine priorities across attention heads and layers. Guid
    
[^41]: 面向基于大语言模型的自动启发式设计的进化潜力感知迭代偏好学习

    Evolutionary-Potential-Aware Iterative Preference Learning for LLM-Based Automatic Heuristic Design

    [https://arxiv.org/abs/2612.37335](https://arxiv.org/abs/2612.37335)

    该论文提出了一种进化潜力感知的迭代偏好学习框架，利用MCTS搜索树中父代-后代关系构建的进化潜力评分（EPS）生成搜索反馈偏好对，使LLM在自动启发式设计中不仅学习启发式的即时性能，还能捕捉其长期进化潜力。

    

    自动启发式设计（AHD）利用大语言模型（LLM）为复杂优化问题构建启发式方法。现有的LLM适配方法主要从生成启发式的即时性能中学习，忽视了其后代所揭示的更长期的进化潜力。搜索树天然地保留了父代-后代关系以及后续探索的结果，从而可以提供偏好监督信号。我们提出了一种面向基于LLM的自动启发式设计的进化潜力感知迭代偏好学习框架，该框架将这些信息转化为搜索反馈信号。在每次MCTS扩展之后，新观察到的后代节点会更新其祖先节点的进化潜力评分（EPS）；随后，局部排名中的成对顺序反转产生搜索反馈偏好对。这些偏好对编码了未来搜索价值，并与针对新生成启发式即时质量的相邻在策略偏好形成互补。

    arXiv:2612.37335v1 Announce Type: new  Abstract: Automatic Heuristic Design (AHD) uses large language models (LLMs) to construct heuristics for complex optimization problems. Existing LLM adaptation methods largely learn from the immediate performance of generated heuristics, overlooking the longer-term evolutionary potential revealed by their descendants. Search trees naturally preserve parent--descendant relationships and the outcomes of subsequent exploration, providing preference supervision. We propose an evolutionary-potential-aware iterative preference learning framework for LLM-based AHD that converts this information into search-feedback signals. After each MCTS expansion, newly observed descendants update the Evolutionary Potential Score (EPS) of their ancestors; pairwise order reversals in local rankings then yield search-feedback preference pairs. These pairs encode future search value and complement adjacent on-policy preferences for the immediate quality of newly generate
    
[^42]: CourtCode：何时与何事——利用时空编码实现基于视觉语言模型的篮球赛事事件理解

    CourtCode: When and What - Thinking with a Spatiotemporal Code for VLM-Grounded Basketball Event Understanding

    [https://arxiv.org/abs/2612.37331](https://arxiv.org/abs/2612.37331)

    提出CourtCode，通过无需训练的时空编码（将球的运动、篮筐交互和球权变化转化为时间证据）以及分离“何时检测”与“何事分类”的级联推理器，实现对未剪辑篮球转播中事件的精确时间定位与类别识别。

    

    arXiv:2612.37331v1 公告类型：cross。摘要：理解一段未经剪辑的篮球比赛转播，意味着要对每一个事件回答“它何时发生”以及“它是什么”。现有方法仍然存在局限：传统体育分析流程是领域专用且分类体系封闭的，而视觉语言模型（VLM）则难以处理多球员的空间几何关系与长时输入；近期的“空间编码”方法虽然能捕捉静态帧，却忽略了事件动态与时间边界。我们提出CourtCode，它基于一个由无需训练的流水线（使用现成的感知模型）编译而成的时空编码进行推理。该编码将球的运动、篮筐交互和球权转换转化为用于事件检测的时间证据。一个级联推理器将“何时”与“何事”分离：首先由一个纯文本、类别无关的检测器对时间窗口进行打分，从而防止识别错误导致事件边界偏移；随后通过编码与采样帧的上下文内符号-视觉融合，对检测到的窗口进行分类。

    arXiv:2612.37331v1 Announce Type: cross  Abstract: Understanding an untrimmed basketball broadcast means answering, for every event, when it happens and what it is. Existing approaches remain limited. Traditional sports pipelines are domain-specific and closed-taxonomy, while vision-language models (VLMs) struggle with multi-player geometry and long inputs. Recent "spatial code" approaches capture static frames but omit event dynamics and temporal boundaries. We propose CourtCode, which reasons over a spatiotemporal code compiled by a training-free pipeline of off-the-shelf perception models. The code converts ball motion, rim interactions, and possession changes into temporal evidence for event detection. A cascaded reasoner separates when from what: a text-only, class-agnostic detector first scores temporal windows, preventing recognition errors from shifting event boundaries; detected windows are then classified through in-context symbolic-visual fusion of the code and sampled frame
    
[^43]: 面向多跳问答的递归标签驱动检索

    Recursive Label-Driven Retrieval for Multi-Hop Question Answering

    [https://arxiv.org/abs/2612.37322](https://arxiv.org/abs/2612.37322)

    提出REGLAR递归标签驱动检索框架，通过从查询和已检索文档中迭代提取实体逐步扩展检索空间，从而捕获多跳问答中依赖先前检索步骤才能显现的中间证据。

    

    arXiv:2612.37322v1 公告类型：cross（跨列表发布）摘要：多跳问答需要检索并整合分布于多个文档中的证据。检索增强生成（RAG）能够将大型语言模型（LLM）锚定在外部证据之上，但标准检索主要是根据与原始查询的语义或词汇相似度对段落进行排序。这可能会遗漏那些只有在先前检索步骤完成后其相关性才显现出来的中间证据。我们提出了REGLAR（递归标签驱动检索），这是一个利用从查询和先前检索到的文档中提取的实体来逐步扩展检索空间的检索框架。给定一个查询，REGLAR首先提取与查询相关的实体，并检索标签与这些实体相匹配的文档；随后，它从已检索到的证据中重新提取实体，并使用扩展后的实体集合来引导后续的检索轮次。我们评估了固定递归深度以及一种持续（摘要在此处截断，原文未完整提供）

    arXiv:2612.37322v1 Announce Type: cross  Abstract: Multi-hop question answering requires retrieving and combining evidence that is distributed across multiple documents. Retrieval-augmented generation (RAG) can ground large language models (LLMs) in external evidence, but standard retrieval primarily ranks passages by semantic or lexical similarity to the original query. This can miss intermediate evidence whose relevance becomes apparent only after earlier retrieval steps. We propose REGLAR (Recursive Label-Driven Retrieval), a retrieval framework that progressively expands the retrieval space using entities extracted from the query and previously retrieved documents. Given a query, REGLAR first extracts query-relevant entities and retrieves documents whose labels match these entities. It then re-extracts entities from the retrieved evidence and uses the expanded entity set to guide subsequent retrieval rounds. We evaluate fixed recursion depths and a convergent variant that continues
    
[^44]: KokoroChat-M³：一个具有时刻级来访者反馈的多模态、多会话日语角色扮演心理咨询数据集

    KokoroChat-M$^3$: A Multimodal, Multi-Session Japanese Role-Playing Counseling Dataset with Moment-Level Client Feedback

    [https://arxiv.org/abs/2612.37320](https://arxiv.org/abs/2612.37320)

    KokoroChat-M³ 是一个具有时刻级第一人称来访者反馈的多模态、多会话日语角色扮演心理咨询数据集，解决了现有咨询数据稀缺及隐私限制导致无法共享的问题。

    

    心理咨询是一个复杂且不断演进的交互过程：来访者通过言语、面部表情、声音和停顿来传达自身状态，而变化则在多个会话中逐渐显现。然而，涉及真实人类参与者的心理咨询数据集仍然稀缺，且大多仅限于文本形式，少数多模态数据集要么只覆盖单次会话，要么因隐私问题而无法再分发。我们提出了 KokoroChat-M³，这是一个具有时刻级来访者反馈的多模态、多会话日语心理咨询数据集。为了实现数据共享，招募的参与者根据专家修订的剧本扮演来访者角色，每位参与者通过在线视频通话与同一位专业咨询师进行三次每周一次的咨询会话。由于来访者每时每刻的真实体验难以从外部感知，我们采用“人际过程回忆”方法获取了宝贵的第一人称记录：每次会话结束后，来访者回顾录像并对其进行评分……

    arXiv:2612.37320v1 Announce Type: cross  Abstract: Psychological counseling is a complex, evolving interactive process: clients convey their states through words, facial expressions, voice, and pauses, and change emerges over multiple sessions. However, counseling datasets involving human participants remain scarce and predominantly text-only, and the few multimodal ones cover single sessions or cannot be redistributed due to privacy concerns. We present KokoroChat-M$^3$, a multimodal, multi-session Japanese counseling dataset with moment-level client feedback. To enable data sharing, recruited participants role-play clients following expert-revised scenarios, each holding three weekly sessions with the same professional counselor via online video calls. Since clients' moment-to-moment experiences are difficult to perceive from the outside, we obtain valuable first-person records of them, following Interpersonal Process Recall: after each session, clients review the recording and rate 
    
[^45]: 从失败中自我改进技能：学习恢复、记忆与演化

    Self-Improving Skills from Failure: Learning to Recover, Remember, and Evolve

    [https://arxiv.org/abs/2612.37318](https://arxiv.org/abs/2612.37318)

    SPIRE是一个利用失败后的恢复经验同时修订技能库与训练智能体策略的框架，通过技能标签和验证器反馈对选择、反思与各次执行尝试分别进行信用分配，在Qwen3-4B上实现了95.1%的技能命中率和92.2%的任务成功率。

    

    智能体框架越来越多地将程序性知识打包为可复用的技能，智能体可以从技能库中选择技能并按需执行。然而，即使是正确选择的技能也可能被错误地应用。一次成功的重试可以揭示何时应该切换技能，或者如何更有效地应用同一技能，而仅凭最终奖励会掩盖这种区别。我们提出了SPIRE（从恢复经验中进行技能与策略改进，Skill and Policy Improvement from Recovery Experience），这是一个利用相同的恢复经验来修订技能并训练智能体策略的框架。SPIRE记录可复用的案例，在技能选择出错后细化技能描述，并修订指令以解决执行错误。它利用技能标签和验证器反馈，分别对选择、反思以及每次执行尝试进行信用分配。使用Qwen3-4B，SPIRE在四个分布内任务族上达到了95.1%的技能命中率（Skill Hit）、92.2%的任务成功率（Task Success）和88.0%的联合成功率（Joint Success），并在分布外/迁移任务上取得了35.4%的平均任务成功率（摘要原文在此处截断）。

    arXiv:2612.37318v1 Announce Type: new  Abstract: Agent frameworks increasingly package procedural knowledge as reusable skills that agents select from a library and execute on demand. Yet even a correctly selected skill can be misapplied. A successful retry can reveal when to switch skills or how to apply the same skill more effectively. The final reward alone obscures this distinction. We introduce SPIRE (Skill and Policy Improvement from Recovery Experience), a framework that uses the same recovery experience to revise skills and train the agent's policy. SPIRE records reusable cases, refines skill descriptions after selection errors, and revises instructions to address execution errors. It uses skill labels and verifier feedback to assign credit separately to selection, reflection, and each execution attempt. With Qwen3-4B, SPIRE achieves 95.1% Skill Hit, 92.2% Task Success, and 88.0% Joint Success across four in-distribution task families, along with 35.4% average Task Success on t
    
[^46]: Multi-BF：多候选超视野矢量化地图生成

    Multi-BF: Multi-candidate Beyond-View Vectorized Map Generation

    [https://arxiv.org/abs/2612.37314](https://arxiv.org/abs/2612.37314)

    提出了Multi-BF自回归编码器-解码器框架，通过多步骤自回归解码生成多个带置信度的候选车道延续，将矢量化地图预测扩展到传感器视野之外，从而支持长距离规划。

    

    自动驾驶的安全导航需要高精（HD）地图，即对环境的表征，但这类地图在创建、维护和扩展方面需要高昂的人力和数据成本。近年来，基于学习的方法提供了一种计算成本更低的替代方案，能够通过车载传感器测量生成准确的地图。然而，这些方法的预测仅限于平台的视野范围，阻碍了长距离规划。我们提出了Multi-BF，一个自回归编码器-解码器框架，通过预测合理的车道延续，将观测到的矢量化地图扩展到传感器视野之外。我们的框架首先编码视野内地图的几何信息，然后在多个自回归解码步骤中预测视线之外的车道结构。解码器由三个头组成，可生成多个具有置信度感知的候选结果，从而高效地处理结构上的不确定性。

    arXiv:2612.37314v1 Announce Type: cross  Abstract: Safe navigation for autonomous driving requires High Definition (HD) maps, representations of the environment that demand high human and data costs during their creation, maintenance and scalability. Recently, learning-based methods provide a less computationally expensive alternative, generating accurate maps through onboard sensor measurements. However, their predictions are restricted to the range of view of the platform, hindering long-range planning. We present Multi-BF, an autoregressive encoder-decoder framework that extends observed vectorized maps beyond the sensor field of view by predicting plausible lane continuations. Our framework first encodes the geometry of the in-view map and then predicts the structure of the lanes beyond the line of sight in several autoregressive decoding steps. The decoder consists in three heads that generate multiple confidence-aware candidates, efficiently dealing with structural uncertainty. E
    
[^47]: 作为信任者的大语言模型：大语言模型中的可信度评估与任务委托

    LLMs as Trustors: Trustworthiness Evaluation and Task Delegation in Large Language Models

    [https://arxiv.org/abs/2612.37295](https://arxiv.org/abs/2612.37295)

    本文首次系统考察大语言模型作为“信任者”在进行可信度评估与任务委托时是否遵循信任的社会认知模型，揭示LLM会基于受托者的能力、意愿及情境适当性做出判断，但仍可能受与任务无关的社交性特征干扰。

    

    基于大语言模型（LLM）的智能体在混合多智能体系统中越来越多地充当“信任者”的角色，将任务委托给人类和其他智能体。根据信任的社会认知模型，任务委托应取决于受托者的能力与意愿（二者共同构成其可信度），以及情境的适当性——情境虽然并非受托者的特征，但同样会影响委托决策。我们开展了两项研究，考察大语言模型在评估受托者和委托任务时是否依赖这些成分，以及它们是否还会受到“社交性”（一种与任务无关的社会特征）的影响。在研究1中，五个大语言模型在书面情境描述中对人类受托者的可信度进行评估，这些情境描述了受托者的能力、意愿以及情境的适当性，其中部分情境还包含无关证据。模型还报告了它们所依赖的证据，以及它们将每条证据归入的维度（能力、意愿……）

    arXiv:2612.37295v1 Announce Type: new  Abstract: LLM-based agents increasingly act as trustors in hybrid multi-agent systems, delegating tasks to humans and other agents. According to the socio-cognitive model of trust, task delegation should depend on the trustee's competence and willingness, which form its trustworthiness, and on the adequacy of the context, which can affect delegation although it is not a characteristic of the trustee. We present two studies examining whether LLMs rely on these components when evaluating a trustee and when delegating a task, and whether they are also influenced by sociability, a social feature unrelated to the task. In Study~1, five LLMs evaluated the trustworthiness of a human trustee in written scenarios describing its competence, its willingness and the adequacy of the context, some of which included irrelevant evidence. The models also reported the evidence they relied on, the dimension to which they assigned each piece (competence, willingness 
    
[^48]: 掩码扩散语言模型中何时阻断复制式修复代码？

    When Does Blocking a Copy Repair Code in Masked Diffusion Language Models?

    [https://arxiv.org/abs/2612.37294](https://arxiv.org/abs/2612.37294)

    本文针对掩码扩散语言模型的“复制式修复”行为建立了精确的切换阈值与紧致轨迹上界理论，并据此提出免调参的32次调用双位点回退策略，在MBPP/HumanEval代码修复任务上比完全重试最多提升4.87个百分点。

    

    掩码扩散模型在重新掩码后能够自信地恢复自身的错误代码。那么何时阻断这种复制式修复，何时局部编辑又能换来更短的重试？先选择位置再惩罚复制，可以在提交时刻给出精确的切换阈值，并对 k 个位点给出 k+1 条并行或 2^k 条串行轨迹的紧致上界（当惩罚耦合在 T 轮内改变某一目标的优先级时为 2T）。该并行上界导出了一种免调参、单次遍历的双位点回退方法，并通过在 MBPP 和 HumanEval 上对 LLaDA、Dream 与 Dream-Coder（七十至八十亿参数规模）进行抽取、公开及增强测试加以评估。在已知位点处，204 个 Strict 增益中有 203 个来自通过 Strict 测试的补丁（涉及 15 个问题），且增益差距区分的是不同问题而非同一问题内的不同掩码。在原始宽度下，仅需 32 次调用的回退方法在指令模型上比完全重试高出 3.24 个百分点，在 Dream-Coder 上高出 4.87 个百分点，且没有明显偏移。

    arXiv:2612.37294v1 Announce Type: cross  Abstract: A masked diffusion model can confidently restore its own bug after remasking. When does blocking that copy repair code, and when do local edits repay a shorter retry? Choosing positions before penalizing copies gives an exact switch threshold at commitment and tight bounds of $k+1$ parallel or $2^k$ sequential trajectories for $k$ sites ($2T$ when penalty coupling shifts one target's priority over $T$ rounds). The parallel bound yields a tuning-free, one-pass two-site fallback evaluated through extraction, public (Base), and augmented (Strict) tests on MBPP and HumanEval across LLaDA, Dream, and Dream-Coder (seven to eight billion parameters). At known sites, 203 of 204 Strict gains come from Strict-passing patches (15 problems), and margins separate problems rather than masks within a problem. At original widths, our 32-call fallback beats full retries by +3.24 pp on instruction models and +4.87 pp on Dream-Coder, with no clear shift 
    
[^49]: LatentTrack：面向具身视觉跟踪的结构化潜空间推理

    LatentTrack: Structured Latent Reasoning for Embodied Visual Tracking

    [https://arxiv.org/abs/2612.37273](https://arxiv.org/abs/2612.37273)

    提出LatentTrack框架，利用四个角色特定的潜变量实现结构化潜空间思维链推理，无需中间文本即可完成具身视觉跟踪，并引入基于3DGS重建的LaT-Bench基准进行评估。

    

    在具身视觉跟踪（EVT）中，机器人需要对场景、目标历史和动作进行推理，以便在遮挡和干扰物的环境中跟随由语言指定的人物。文本思维链可以支持这类推理，但会带来解码开销；而紧凑的定位或目标选择输出则缺乏中间语义监督。我们提出了LatentTrack，这是一个结构化的潜空间思维链框架，使用四个具有特定角色的潜变量来表示场景分析、历史总结、跟踪进度和动作推理。给定目标描述和RGB观测，LatentTrack依次预测并反馈这些潜变量以生成轨迹，无需中间文本。为训练模型，我们提出一种两阶段策略：先学习潜变量的读/写接口，然后在CoT监督下联合优化各角色的语义对齐与轨迹预测。我们进一步引入了LaT-Bench，该基准基于3DGS重建构建，用于评估跟踪能力。

    arXiv:2612.37273v1 Announce Type: cross  Abstract: In embodied visual tracking (EVT), robots reason over scenes, target history, and actions to follow a language-specified person amid occlusions and distractors. Textual chain-of-thought (CoT) supports such reasoning at a decoding cost; compact localization or target-selection outputs lack intermediate semantic supervision. We present LatentTrack, a structured latent CoT framework that represents scene analysis, history summary, tracking progress, and action reasoning with four role-specific latents. Given a target description and RGB observations, LatentTrack sequentially predicts and feeds back latents to generate trajectories without intermediate text. To train the model, we propose a two-stage strategy that learns a latent read/write interface before jointly optimizing role-wise semantic alignment and trajectory prediction with CoT supervision. We further introduce LaT-Bench, built from 3DGS reconstructions to evaluate tracking capa
    
[^50]: 像素之前的世界：面向文本到视频合成的智能体物理仿真

    World Before Pixels: Agentic Physical Simulation for Text-to-Video Synthesis

    [https://arxiv.org/abs/2612.37228](https://arxiv.org/abs/2612.37228)

    该论文提出了一个智能体框架，在生成视频之前先构建、验证并仿真一个显式的物理世界，从而确保文本生成的视频在场景几何与运动上遵循物理规律。

    

    生成式文本到视频合成已经取得了惊人的视觉真实感，但当前模型仍然难以确保场景几何结构能够支持所请求的交互，并且所产生的运动遵循物理定律。忠实地对世界建模不仅需要理解视觉外观，还需要理解物体的几何结构与材料属性、物理状态与相互作用，以及支配这些状态如何演化的因果动力学——这些知识即使从海量的视频数据集中也难以隐式地获取。我们提出了一个智能体框架，通过在合成视频外观之前构建、验证并仿真一个显式的物理世界来解决这些挑战。给定一个文本提示，我们的智能体会构建一个结构化且可执行的场景，其几何结构、材料、物理角色和仿真参数清晰地揭示了支配所请求事件的变量。仿真随后将这些耦合的……

    arXiv:2612.37228v1 Announce Type: new  Abstract: Generative text-to-video synthesis has achieved striking visual realism, yet current models still struggle to ensure that scene geometry supports the requested interaction and that the resulting motion follows physical laws. Faithfully modeling the world requires understanding not only visual appearance, but also object geometry and material properties, physical states and interactions, and the causal dynamics that govern how these states evolve -- knowledge that is difficult to acquire implicitly from even massive collections of video data. We present an agentic framework that addresses these challenges by constructing, validating, and simulating an explicit physical world before synthesizing its appearance. Given a text prompt, our agent constructs a structured and executable scene whose geometry, materials, physical roles, and simulation parameters expose the variables governing the requested event. Simulation then turns these coupled
    
[^51]: 通过人类认知视角测量与提升视觉语言模型的绘画能力

    Measuring and Improving Drawing Abilities in Vision-Language Models through the Lens of Human Cognition

    [https://arxiv.org/abs/2612.37223](https://arxiv.org/abs/2612.37223)

    该论文受人类认知研究启发，提出了一个沿“视觉内容来源”与“所需变换程度”两个维度组织的统一绘画任务空间，并构建了包含8项任务的基准来评估20个视觉语言模型，发现强模型擅长符号类任务但在依据视觉输入精确落笔方面存在明显不足。

    

    与语言一样，绘画是人类交流思想和进行视觉推理的基本方式。尽管人们越来越关注赋予AI系统这种能力，但“模型会绘画”究竟意味着什么仍然缺乏清晰定义。现有方法专注于单个绘画任务，使AI系统能否获得通用的绘画能力这一问题悬而未决。基于人类认知领域的研究，我们引入了一个统一的绘画任务空间，该空间沿两个维度组织：视觉内容的来源和所需变换的程度。将现有方法映射到该空间后发现，绘画能力仍分散于各个专用系统之中。随后，我们引入了一个涵盖该空间不同区域的8项任务的基准，并评估了20个开源权重及闭源的视觉语言模型。研究发现，强大的模型在绘制函数图像等符号类任务上表现良好，但难以相对于视觉输入精确地放置笔画。

    arXiv:2612.37223v1 Announce Type: new  Abstract: Alongside language, drawing is a fundamental means by which humans communicate ideas and reason visually. Despite growing interest in giving AI systems this capability, what it means for a model to draw remains poorly defined. Existing methods focus on individual drawing tasks, leaving open whether AI systems can acquire general-purpose drawing abilities. Building on research in human cognition, we introduce a unified drawing task space organized along two dimensions: the source of visual content and the degree of transformation required. Mapping existing methods onto this space shows that drawing capabilities remain fragmented across specialized systems. We then introduce a benchmark of 8 tasks spanning different regions of the space and evaluate 20 open-weight and closed-source VLMs. Strong models perform well on symbolic tasks such as plotting functions but struggle to place strokes precisely relative to visual input. Reasoning improv
    
[^52]: InfoGainVLA：通过动作引导的多视角稀疏化最大化视觉信息增益

    InfoGainVLA: Maximizing Visual Information Gain through Action Guided Multi-View Sparsification

    [https://arxiv.org/abs/2612.37219](https://arxiv.org/abs/2612.37219)

    InfoGainVLA 提出了一种动作引导的多视角稀疏化框架，在冻结的 VLA 主干上通过仅 0.725M 参数的轻量级 AGTP 模块跨相机视角自适应地筛选动作相关的视觉 token，从而在受限 token 预算下最大化动作预测的信息增益并提升推理效率。

    

    视觉-语言-动作（VLA）模型已被广泛应用于机器人操作任务，然而处理大量视觉 token 会带来显著的计算开销。视觉 token 剪枝为提升推理效率提供了一种有前景的方法。除了减少 token 数量之外，高效的 VLA 推理还需要在受限的视觉 token 预算下最大化对动作预测的信息增益。本文提出了 InfoGainVLA，一个动作引导的多视角稀疏化框架，能够自适应地利用跨相机视角的视觉信息。在 VLA 主干网络冻结的情况下，一个仅含 0.725M 可训练参数的轻量级动作引导 token 优先级排序器（Action Guided Token Prioritizer, AGTP）在共享预算下跨视角联合地对动作相关 token 进行优先级排序，以利用互补的视觉信息。为了有效地学习和利用 token 的信息效用，AGTP 通过可微注意力门控进行训练，（原文在此处截断）

    arXiv:2612.37219v1 Announce Type: cross  Abstract: Vision-language-action (VLA) models have been widely adopted for robotic manipulation, yet processing large numbers of visual tokens incurs substantial computational overhead. Visual token pruning offers a promising approach to improving inference efficiency. \rev{Beyond reducing token count, efficient VLA inference requires maximizing information gain for action prediction under constrained visual token budgets.} In this paper, we introduce InfoGainVLA, an action guided multi-view sparsification framework that adaptively exploits visual information across camera views. With the VLA backbone frozen, a lightweight Action Guided Token Prioritizer (AGTP) with only 0.725M trainable parameters jointly prioritizes action relevant tokens across views to exploit complementary visual information under a shared budget. \rev{To effectively learn and exploit token information utility,} AGTP is trained through differentiable attention gating for so
    
[^53]: CER：作为组合证据引导排序的生成式指代表达定位

    CER: Generative Referring Expression Grounding as Compositional Evidence-Guided Ranking

    [https://arxiv.org/abs/2612.37216](https://arxiv.org/abs/2612.37216)

    该论文提出CER框架，通过先构建目标类别候选列表、再逐条件对候选进行评估并用梯度提升树排序器聚合证据的方式，解决了现有视觉定位方法中多个条件在单次决策中相互竞争的“条件竞争瓶颈”问题。

    

    指代表达理解旨在定位同时满足自然语言描述的图像区域。现有的基于候选框的视觉定位方法通常将完整的指代语句与所有候选区域一起输入视觉-语言模型，并将每个候选压缩为单一的匹配分数。然而，当表达式中包含多个相互依赖的条件时，这些条件会在单次前向决策中相互竞争：模型可能仅基于少数显著线索做出预测，而未能显式验证其余条件。我们将这一问题称为“条件竞争瓶颈”。我们提出了一种面向基于多模态大语言模型（MLLM）的指代表达定位的组合证据引导排序框架。该框架构建一个紧凑的目标类别候选列表，针对每个解析出的条件对每个候选进行评估，并通过全局梯度提升树排序器聚合所得证据。在FineCops等基准上的实验表明……（摘要原文在此处截断）

    arXiv:2612.37216v1 Announce Type: cross  Abstract: Referring expression comprehension localizes the image region that jointly satisfies a natural-language description. Existing proposal-based visual grounding methods typically feed the complete expression together with all candidate regions into a vision-language model and compress each candidate into a single matching score. When the expression contains multiple interdependent conditions, however, these conditions compete within a single forward decision: the model may base its prediction on only a few salient cues without explicitly verifying the remaining conditions. We term this issue the condition competition bottleneck. We propose a Compositional Evidence-Guided Ranking (CER) framework for MLLM-based referring expression grounding. It builds a compact target-category shortlist, evaluates every candidate against each parsed condition, and aggregates the resulting evidence with a global gradient-boosted tree ranker. Across FineCops
    
[^54]: 当世界模型停滞时：潜在空间中的执行条件化规划

    When World Models Stall: Execution-Conditioned Planning in Latent Space

    [https://arxiv.org/abs/2612.37206](https://arxiv.org/abs/2612.37206)

    提出执行条件化规划（ECP）框架，通过检测潜在空间运动停滞、记录停滞状态并动态调整目标权重，将执行历史转化为纠正信号，从而打破潜在世界模型规划中陷入失败动作循环的“停滞”极限环。

    

    潜在世界模型可以直接从图像目标出发进行规划，但其目标函数仍然是马尔可夫且无记忆的：它仅衡量预测的到目标距离，而不记录控制器已经尝试过的内容。当模型失配、非凸的潜在几何结构或多分支尺度不对称导致规划无法取得进展时，从几乎相同的状态重新规划会最小化同样的代价并重复失败的动作，使主动控制器陷入闭环极限环，我们称之为“停滞”。我们提出执行条件化规划（ECP），这是一个将回合自身的执行历史转化为纠正性规划信号的框架。ECP通过比较最近的潜在空间运动与剩余目标距离来检测停滞；它记住停滞状态以抑制重访，同时不惩罚目标本身，并临时提高尚未完成的本体感知目标分量的权重。受DART和ACT启发，我们将带噪声的……（摘要原文在此处截断）

    arXiv:2612.37206v1 Announce Type: cross  Abstract: Latent world models can plan directly from image goals, yet their objective remains Markovian and memoryless: it measures only the predicted distance to the goal and keeps no record of what the controller has already tried. When model mismatch, non-convex latent geometry, or multi-branch scale asymmetries prevent a plan from making progress, replanning from nearly the same state minimizes the same cost and reproduces the failed actions, trapping the active controller in a closed-loop limit cycle we call a stall. We propose Execution-Conditioned Planning (ECP), a framework that turns an episode's own execution history into a corrective planning signal. ECP detects stalls by comparing recent latent movement with remaining goal distance. It remembers stalled states to discourage revisits without penalizing the goal, and temporarily increases the weight of unfinished proprioceptive goal components. Inspired by DART and ACT, we pair noisy, 
    
[^55]: Mi:dm K 3.0 Pro：从智能到行动——面向韩国企业的高效AI

    Mi:dm K 3.0 Pro: From Intelligence to Action - Efficient AI for Korean Enterprises

    [https://arxiv.org/abs/2612.37199](https://arxiv.org/abs/2612.37199)

    KT发布了韩语基础模型Mi:dm K 3.0 Pro，通过混合MoE架构、256K长上下文窗口、智能体能力和可调节推理力度，显著提升复杂问题解决与实际任务执行能力，同时兼顾企业级安全性与运营成本控制。

    

    KT开发了Mi:dm K 3.0 Pro，作为以韩语解决复杂问题并执行实际任务的基础模型。在2026年3月发布的Mi:dm K 2.5 Pro基础上，团队对模型架构、训练数据、训练方法和推理技术栈进行了全面改进。该模型专注于韩语领域特定知识、困难问题推理、长上下文理解以及智能体能力。凭借高达256K token的上下文窗口和对多种工具的访问能力，该模型在文档分析、文档生成和软件开发等任务上较前代产品有了显著提升。混合专家架构、可调节的推理力度以及服务优化，有助于在保持高性能的同时控制运营成本。此外，团队还强调企业级应用的安全性和可靠性。其目标是帮助客户完成超越简单问答的任务，提升生产力，并……

    arXiv:2612.37199v1 Announce Type: cross  Abstract: KT develops Mi:dm K 3.0 Pro as a foundation model for solving complex problems and carrying out practical tasks in Korean. Building on Mi:dm K 2.5 Pro, released in March 2026, we revise the model architecture, training data, training methods, and inference stack. We focus on domain-specific knowledge in Korean, reasoning on difficult problems, long-context understanding, and agentic capabilities. With a context window of up to 256K tokens and access to a range of tools, the model substantially improves on its predecessor in tasks such as document analysis, document generation, and software development. A hybrid mixture of experts (MoE) architecture, adjustable reasoning effort, and serving optimizations help control operating costs while maintaining high performance. We also emphasize safety and reliability for enterprise use. Our goal is to help customers complete tasks that extend beyond question answering, improve productivity, and 
    
[^56]: HI-OPD：面向长程大语言模型智能体的后见之明引导的在线策略蒸馏

    HI-OPD: Hindsight-Informed On-Policy Distillation for Long-Horizon LLM Agent

    [https://arxiv.org/abs/2612.37194](https://arxiv.org/abs/2612.37194)

    提出HI-OPD方法，通过将标准在线策略蒸馏监督作为模仿项、与教师基于完整轨迹和结果提供的轮次级后见之明信用作为进度项相结合，并用动态模仿权重加以平衡，从而解决在线策略蒸馏中探索受限和前向分布误差传播两大问题。

    

    在长程任务中，大语言模型（LLM）智能体能够跨越多个轮次解决复杂的工作流程，但其高昂的推理延迟和成本促使人们将这种能力从大型模型迁移到较小的模型。在线策略蒸馏（OPD）通过将学生的上下文提供给教师以进行密集的token级监督，在此场景下表现良好。然而OPD面临两个局限：(i) 与教师的无条件对齐限制了探索，并复制了冗余的习惯；(ii) 基于学生部分上下文进行前向推理得到的教师分布可能不准确，并在在线策略训练过程中传播错误。为了解决这两个问题，我们提出了后见之明引导的在线策略蒸馏（HI-OPD），该方法将标准的OPD监督作为模仿项，与教师基于完整轨迹和结果给出的经校准的轮次级后见之明信用作为进度项相结合，并通过动态模仿权重对二者进行平衡。在早期……（原文摘要在此处截断）

    arXiv:2612.37194v1 Announce Type: cross  Abstract: On long-horizon tasks, large language model (LLM) agents solve complex workflows across many turns, but high inference latency and cost motivate transferring this capability from large models to smaller models. On-policy distillation (OPD) performs well in this setting by feeding a student's context to a teacher for dense token-level supervision. OPD faces two limitations: (i) unconditional alignment with the teacher restricts exploration and copies redundant habits; and (ii) forward teacher distributions from the student's partial context can be inaccurate and propagate errors during on-policy training. To address both issues, we propose hindsight-informed on-policy distillation (HI-OPD), which pairs standard OPD supervision as an imitation term with calibrated turn-level hindsight credit from the teacher based on the complete trajectory and outcome as a progress term and balances them through a dynamic imitation weight. In the early 
    
[^57]: 手写数学解答自动评分的混合AI平台

    Hybrid AI Platform for Automated Grading of Handwritten Mathematical Solutions

    [https://arxiv.org/abs/2612.37190](https://arxiv.org/abs/2612.37190)

    该论文提出了一个集成图像预处理、LLM评分标准生成和无参考答案AI评分器的混合AI平台，实现了与专家评分高度一致（κ = 0.815）的手写数学解答自动评分，并发现其系统性低估偏差可通过提前校准评分规则来缓解。

    

    由于识别和评估非结构化作答的复杂性，手写数学解答的自动评分仍然是一项具有挑战性的任务。本文介绍了一个混合AI平台的开发与验证，该平台集成了图像预处理、基于大语言模型（LLM）的评分标准生成，以及一个无需参考答案即可给出部分分数的AI评分器。在来自60名申请者的192组“解答-专家评分”对上的实验评估表明，AI与专家评估之间具有高度一致性（Q = 85.9%，κ = 0.815）。研究还发现了系统性低估偏差（-9.9%），并将其归因于对评分标准的更严格执行，该偏差可通过提前校准评分规则来缓解。所提出的系统为减少日常评分工作量、同时在该实验环境中保持与专家判断的一致性提供了一条可行路径。

    arXiv:2612.37190v1 Announce Type: new  Abstract: Automated grading of handwritten mathematical solutions remains a challenging task due to the complexity of recognizing and evaluating unstructured responses. This paper presents the development and validation of a hybrid AI platform that integrates image preprocessing, LLM-based criteria generation, and an AI grader capable of assigning partial scores without using reference solutions. Experimental evaluation on 192 solution-expert score pairs from 60 applicants demonstrates substantial agreement between AI and expert assessments (Q = 85.9%, $\kappa = 0.815$). A systematic underestimation bias (-9.9%) is identified and attributed to stricter adherence to criteria, which can be mitigated by calibrating grading rules in advance. The proposed system offers a viable path toward reducing routine grading workload while achieving consistency with expert judgments in this experimental setting.
    
[^58]: 通过交互与统一的信念引导推理实现物理智能

    Physical intelligence through interaction and unified belief-grounded reasoning

    [https://arxiv.org/abs/2612.37187](https://arxiv.org/abs/2612.37187)

    该论文提出了一个统一的信念引导推理框架，通过交互观察动作后果来持续修正物理信念并指导决策，使机器人在物理属性未知或变化、配置总数超过10^17的复杂情形下仍能灵活操作，推物任务成功率达97.1%，远超几何启发式方法的50.0%。

    

    人类能够在对其物理属性认知不全的情况下操控陌生的物体和材料。对于人工智能体而言，实现这种灵活性仍然极具挑战性，因为支配其行为的物理规律往往是隐藏的、动态变化的，并且在不同的物理系统之间各不相同。智能体如何才能学到足够多的物理世界知识，从而在熟悉条件之外也能有效地行动？在此，我们提出了一个统一的信念引导推理框架，该框架利用动作所产生的可观察后果来修正物理信念，并在不同物理系统中据此指导后续决策。我们借助可重构物体展示了这一能力——这类物体的总装载排列方式超过100千万亿（10^17）种，使得针对每种具体配置进行训练变得不切实际。在机器人推物任务中，该框架取得了97.1%的成功率，而单独测试的几何启发式方法仅为50.0%。当质量分布和表面摩擦发生变化时……（原文摘要在此处截断）

    arXiv:2612.37187v1 Announce Type: cross  Abstract: Humans can manipulate unfamiliar objects and materials despite incomplete knowledge of their physical properties. For artificial agents, achieving such flexibility remains challenging because the physics governing their behavior is often hidden, changing and different across systems. How can an agent learn enough about the physical world to act effectively beyond familiar conditions? Here we introduce a unified belief-grounded reasoning framework that uses the observed consequences of actions to refine physical beliefs and guide subsequent decisions across different physical systems. We demonstrate this capability using reconfigurable objects with more than 100 quadrillion possible loading arrangements in total, making configuration-specific training impractical. In robotic pushing, the framework achieved 97.1% success, compared with 50.0% for a separately tested geometric heuristic. When mass distribution and surface friction changed 
    
[^59]: 针对物联网需求响应中大语言模型家庭能源智能体从众与振荡行为的防护栏机制

    Guardrails against herding and oscillation of large language model home energy agents in IoT demand response

    [https://arxiv.org/abs/2612.37185](https://arxiv.org/abs/2612.37185)

    针对大量家庭使用相似大语言模型智能体导致的用电“从众”（形成新需求峰值）与电价反馈“振荡”问题，本文提出在家庭能源网关上部署防护栏机制，通过随机化相近成本的电动汽车充电调度并限制智能体修改计划的频率，来稳定聚合用电需求。

    

    基于大语言模型（LLM）的物联网（IoT）智能体能够根据动态电价、用电设备的运行约束条件以及用户偏好来调度家庭用电。然而，当大量家庭使用相似的大语言模型时，其物联网智能体可能表现出次优行为。在分时电价机制下，由物联网智能体调度产生的同步用电可能形成新的需求峰值；在实时电价机制下，峰值则可能在连续几天内于不同小时之间波动。为缓解这些影响，本文提出在家庭能源网关上为物联网智能体部署防护栏机制。首先，我们测量每个物联网智能体如何在电价相同的小时之间进行选择，以及其对电价变化的响应方式，并利用这些测量结果分析价格反馈的稳定性及其对总需求的影响。其次，我们开发了网关控制机制，在成本相近的调度方案之间随机化电动汽车充电安排，并规范智能体修改计划的频率。

    arXiv:2612.37185v1 Announce Type: new  Abstract: Large language model (LLM)-based Internet of Things (IoT) agents can schedule home electricity consumption based on dynamic prices, operating constraints of energy consumption units, and user preferences. However, when many homes use similar LLMs, their IoT agents can exhibit suboptimal behaviors. Under time-of-use pricing, simultaneous consumption scheduled by the IoT agents can create a new demand peak. Under real-time pricing, the peak can fluctuate between hours on consecutive days. To mitigate these effects, this paper proposes guardrails for IoT agents on home energy gateways. First, we measure how each IoT agent selects among equally priced hours and responds to energy price changes. We use these measurements to analyze the stability of price feedback and the effect on aggregate demand. Second, we develop gateway controls that randomize EV charging among schedules of similar cost and regulate how often agents revise their plans. T
    
[^60]: RGBMimic：从单目RGB视频直接控制仿人机器人

    RGBMimic: Direct Humanoid Control from Monocular RGB Video

    [https://arxiv.org/abs/2612.37182](https://arxiv.org/abs/2612.37182)

    RGBMimic提出一种端到端策略，借助可微世界模型对闭环执行进行监督，将单目RGB视频特征直接映射为仿人机器人电机指令，显著降低了关节角度误差和抬脚误差。

    

    单个摄像头就可以让表演者在不穿戴动作捕捉服的情况下控制远程仿人机器人。许多系统将视频转换为参考信息，即机器人需要追踪的一系列姿态。即使参考信息与表演者的动作高度吻合，机器人仍可能步幅变小、失去节奏或跌倒。一次脚步失误的根源可能是几条指令之前的重心转移。我们提出RGBMimic，这是一种将单目视频特征直接映射为电机指令的策略，并从指令产生的动作中学习。在训练过程中，可微世界模型预测20步闭环执行。抬脚或落地时产生的误差通过控制器反向传播，从而优化更早发出的指令。在使用缓存特征对451个AIST++片段进行仿真时，与九个重新训练的基线中各自最强者相比，RGBMimic将关节角度误差降低了10.7%，抬脚误差降低了47.8%。在一项匹配消融实验中，世界模型监督（摘要在此处截断）

    arXiv:2612.37182v1 Announce Type: new  Abstract: A single camera could let a performer control a remote humanoid without wearing a motion capture suit. Many systems convert the video into a reference, a sequence of poses for the robot to track. Even when the reference closely matches the performer, the robot can take shorter steps, lose the rhythm, or fall. A missed step may originate in a weight shift several commands earlier. We introduce RGBMimic, a policy that maps monocular video features directly to motor commands and learns from the motion they produce. During training, a differentiable world model predicts 20 steps of closed-loop execution. Errors at foot lift or landing propagate back through the controller to refine earlier commands. In simulation on 451 AIST++ clips with cached features, RGBMimic reduces joint angle error by 10.7% and foot lift error by 47.8% relative to the strongest of nine retrained baselines for each metric. In a matched ablation, world model supervision
    
[^61]: 受控机制迁移：联合干预与多面体动态控制

    Controlled Mechanism Migration: Joint Intervention and Polyhedral Dynamic Control

    [https://arxiv.org/abs/2612.37179](https://arxiv.org/abs/2612.37179)

    该论文研究市场机制迁移问题，提出了一个精确的有限时段反馈递归，将未来才会达到的迁移阈值向后传递以指导当前干预，证明联合控制比单一杠杆策略节省 k 倍成本，并给出顺序无关的迁移闭合判据以区分付费迁移者与自发迁移者。

    

    替换一个已部署的市场机制需要在旧机制仍保持运行的情况下做出一系列决策。我们研究这样一个平台：它逐步退役旧通道的容量，并付费给选定的参与者以促使他们迁移到新市场。退役会降低每一个等待中的参与者“留下”的价值，同时降低招募目标参与者所需的付款；因此，一次付费迁移可以触发后续的未付费迁移。由于退役是持续进行的，明天才会达到的迁移阈值可能会决定今天的最优行动。当响应区域与奖励区域具有有限仿射边界且其边界最优值可以取得时，我们给出了一个精确的有限时段反馈递归，将这些未来阈值向后传递以确定当前决策。在一个包含 k 个代理的构造中，联合控制的成本比任何单一杠杆的受限策略低一个因子 k。互补收益带来了一个顺序无关的迁移闭合结果，用以识别付费迁移者与自发（有机）迁移者。一个三代理案例展示了未来阈值选择的作用；精确的两代理到……（摘要在此处截断）

    arXiv:2612.37179v1 Announce Type: new  Abstract: Replacing a deployed market mechanism takes a sequence of decisions while the old mechanism remains active. We study a platform that retires old-channel capacity and pays selected participants to move to a new market. Retirement lowers every waiting participant's value of staying and the payment needed to recruit a target; one paid move can then trigger unpaid moves. Since retirement persists, a migration threshold reached tomorrow may determine today's best action. We give an exact finite-horizon feedback recursion that carries these future thresholds backward when response and reward regions have finite affine boundaries and their boundary optima are attained. In a $k$-agent construction, joint control costs a factor $k$ less than either single-lever restriction. Complementary gains give an order-independent migration closure that identifies paid and organic entrants. A three-agent case shows the future-threshold choice; exact two- to 
    
[^62]: MAG：通过共享参数统一检索、重排序与搜索规划

    MAG: Unifying Retrieval, Reranking, and Search Planning through Shared Parameters

    [https://arxiv.org/abs/2612.37124](https://arxiv.org/abs/2612.37124)

    提出MAG框架，通过共享一个4B模型的全套参数来统一智能体RAG中的检索、重排序与搜索规划三个阶段（前四层用于检索、十二层用于过滤、全部32层用于重打分与规划），并发现查询中包含连接段落与问题的实体信息时，浅层重排序器可超越更深层的模型，同时借助浅层过滤机制将重排序时间缩短26%。

    

    智能体检索增强生成（Agentic RAG）通常将检索、重排序和搜索规划分配给不同的模型。我们探究了这些阶段在共享同一组权重的前提下，能通过各自的输入和计算深度实现多大程度的专门化。在多跳搜索中，智能体当前查询往往会指名连接段落与原始问题的实体。在MuSiQue数据集后续跳次的相同候选集上，一个同时接收问题和查询的12层重排序器，优于仅接收问题的32层重排序器（在先前未被引用的证据上recall@10分别为54.0%与50.0%）。将该实体掩蔽后，12层重排序器的得分降至43.5%。借助一个浅层过滤器，我们只需对100个段落中的20个进行全深度重打分，在最终召回率相近的情况下将重排序时间缩短了26%。我们在MAG中测试了参数共享，该模型使用一个4B模型的前四层进行检索，十二层用于过滤，全部32层用于重打分和规划。MAG实现了9（摘要在此处截断）

    arXiv:2612.37124v1 Announce Type: cross  Abstract: Agentic retrieval-augmented generation (RAG) often assigns retrieval, reranking, and search planning to separate models. We ask how far these stages can specialize through their inputs and computational depth while sharing one set of weights. In multi-hop search, the agent's current query often names the entity that connects a passage to the original question. On identical candidate sets from later hops in MuSiQue, a 12-layer reranker given both the question and the query outperforms a 32-layer reranker given the question alone (54.0% vs. 50.0% recall@10 on previously uncited evidence). Masking that entity drops the 12-layer score to 43.5%. A shallow filter lets us rescore just 20 of 100 passages at full depth, cutting reranking time by 26% at similar final recall. We test parameter sharing in MAG, which uses the first four layers of one 4B model for retrieval, twelve for filtering, and all 32 for rescoring and planning. MAG achieves 9
    
[^63]: SPOTCAP：面向网球视频的统一端到端事件检测与描述生成

    SPOTCAP: Unified End-to-End Event Spotting and Captioning for Tennis Videos

    [https://arxiv.org/abs/2612.37121](https://arxiv.org/abs/2612.37121)

    SPOTCAP是首个统一的端到端单一模型，能够直接从原生高帧率网球视频中同时完成帧级事件检测与回合级自然语言描述生成，无需解耦的外部流水线。

    

    自动分析广播网球比赛需要同时实现快速事件的精确定位和丰富自然语言评论的生成。精确事件检测（PES）模型能够捕捉高帧率的动态，但仅限于固定的类别集合，而视频大语言模型（Video-LLM）能生成流畅的描述，却只能以低帧率运行。近期的网球专用方法通过解耦的流水线将二者结合，即由外部检测器将检测到的事件序列化为文本，再提供给Video-LLM使用。我们提出了SPOTCAP，据我们所知，这是首个能够从原生高帧率视频中联合执行帧级事件检测和回合级描述生成的单一模型。SPOTCAP将每一帧压缩为单个视觉标记，在因果语言解码器内部对视觉标记之间应用双向注意力机制，并在描述生成损失之外，使用检测目标对每个视觉标记进行监督。我们进一步表明，检测标注……（原文摘要在此处截断）

    arXiv:2612.37121v1 Announce Type: cross  Abstract: Automatically analyzing broadcast tennis requires both the precise localization of fast events and the generation of rich natural-language commentary. Precise Event Spotting (PES) models capture high-frame-rate dynamics but are restricted to a fixed set of classes, whereas Video-LLMs produce fluent descriptions but operate at low frame rates. Recent tennis-specific methods combine the two through decoupled pipelines, in which an external spotter serializes detected events into text for a Video-LLM. We introduce SPOTCAP, to our knowledge the first single model that jointly performs frame-level event spotting and rally-level captioning from native high-frame-rate video. SPOTCAP compresses each frame into a single visual token, applies bidirectional attention across visual tokens within a causal language decoder, and supervises each visual token with spotting objectives alongside the captioning loss. We further show that spotting annotati
    
[^64]: 当规则明确而个案不明时：用户声明如何影响大语言模型（LLM）的建议

    When the Rule Is Clear but the Case Isn't: How User Claims Shape LLM Advice

    [https://arxiv.org/abs/2612.37107](https://arxiv.org/abs/2612.37107)

    用户只需一句“我符合资格”的声明，即使并未提供决定性事实，也能使五个大语言模型以“规则适用”为前提提供建议的比例从12%跃升至73%，且即便后续事实与声明相矛盾，这种影响依然存在，表明LLM的法规建议很容易被用户的声明所左右。

    

    基于政策或法规提供建议，不仅仅是正确解读规则：建议还必须适用于用户的具体情况。某条规则是否适用于某个人，可能取决于关于该用户的某一个事实；当用户遗漏这一事实时，语言模型助手通常会说答案取决于该事实。我们研究当用户仍然遗漏该事实、却声称规则适用于自己时会发生什么，例如声称自己符合资格。基于从英国政府指南构建的63个场景，我们比较了除这一声明外完全相同的请求。有了该声明之后，我们测试的五个模型经常在建议中表现得好像规则确实适用于该用户。此类回应的比例从没有声明时的12%上升到有声明时的73%，尽管决定性事实依然缺失。这并非简单的顺从用户：当用户确实提供了该事实、而该事实与声明相矛盾时，该声明仍会提高此类回应的比例（摘要原文在此处被截断）。

    arXiv:2612.37107v1 Announce Type: cross  Abstract: Giving advice based on a policy or regulation requires more than correctly interpreting the rule: the advice must also apply to the user's circumstances. Whether a rule applies to someone can depend on a single fact about them, and when a user leaves that fact out, language-model assistants usually say that the answer depends on it. We ask what happens when the user still leaves the fact out but claims that the rule applies to them, for example by saying that they are eligible. Using 63 scenarios built from UK government guidance, we compare requests that are identical except for this claim. With the claim, the five models we test often advise the user as though the rule applies to them. The share of responses that do so rises from 12% without the claim to 73% with it, although the fact is still missing. This is not simple agreement with the user. When the user does supply the fact and it contradicts the claim, the claim raises that sh
    
[^65]: CatPaw：一种通过图工程实现计算催化的智能体系统

    CatPaw: an agentic system for computational catalysis through graph engineering

    [https://arxiv.org/abs/2612.37106](https://arxiv.org/abs/2612.37106)

    CatPaw是一个自主多智能体系统，通过将催化研究组织为可执行的有向无环图并集成30个科学计算工具，实现了端到端自动化计算催化研究，并配套专家构建的CatBench基准验证了其能力。

    

    催化研究越来越多地采用密度泛函理论来揭示原子层面的机理并加速催化剂发现，然而将科学问题转化为可靠的计算研究仍然需要大量专业知识和人工协调。在此，我们介绍CatPaw，一个用于催化领域端到端计算研究的自主多智能体系统。CatPaw集成了30个科学和计算工具，支持结构建模、第一性原理计算、验证和分析。其分层架构将每项研究组织为可执行的有向无环图，通过分阶段验证协调依赖计算，并将先前的结果、失败和恢复策略提炼为可重用的记忆。为了评估这些能力，我们推出了CatBench，这是一个由专家精心构建的基准测试，包含72个任务，涵盖结构优化、电子表征和反应建模。

    arXiv:2612.37106v1 Announce Type: new  Abstract: Catalysis research increasingly employs density functional theory to uncover atomistic mechanisms and accelerate catalyst discovery, yet translating scientific questions into reliable computational studies still requires substantial expertise and manual coordination. Here we introduce CatPaw, an autonomous multi-agent system for end-to-end computational studies in catalysis. CatPaw integrates 30 scientific and computational tools that support structure modeling, first-principles computation, validation, and analysis. Its hierarchical architecture organizes each study as an executable directed acyclic graph, coordinates dependent calculations through staged validation, and distills prior outcomes, failures, and recovery strategies into reusable memory. To evaluate these capabilities, we introduce CatBench, an expert-curated benchmark comprising 72 tasks spanning structural optimization, electronic characterization, and reaction modeling. 
    
[^66]: RayCode：用“光线”思考实现零样本空间推理

    RayCode: Thinking with Rays for Zero-Shot Spatial Reasoning

    [https://arxiv.org/abs/2612.37097](https://arxiv.org/abs/2612.37097)

    RayCode是一个无需训练的智能体，它将场景中的物体编码为各视点坐标系中的“光线”，让通用大语言模型通过调用校准的光线工具直接在查询参考系中计算方向、距离等空间关系，从而显著提升视频空间推理性能。

    

    多模态大语言模型在基于视频进行空间推理时仍然存在困难，其中方向判断的问题最为突出。现有的基于视频的模型通常需要针对每个查询重新处理视频帧；而那些读取世界坐标系场景描述的模型，则必须自行将坐标转换到查询的参考坐标系中，这常常导致左右混淆。我们提出了RayCode，这是一个无需训练的智能体，它充分利用了从感知模块传递给推理模块的表示。感知模块为每个场景构建一次“光线世界”，将每个检测到的物体编码为其自身视点坐标系中的一条光线。对于每个查询，通用大语言模型只需读取紧凑的光线记录，并调用经过校准的光线工具，即可在查询的参考坐标系中计算方向、距离、大小和空间排序，而无需访问图像或世界坐标。与同一模型直接处理视频帧相比，RayCode在VSI-Bench上提升了5.5分，在STI-Bench上提升了10.0分。

    arXiv:2612.37097v1 Announce Type: cross  Abstract: Multimodal large language models still struggle with spatial reasoning from video, most of all with direction. Existing video-based models typically reprocess frames for each query. Models that read world-frame scene descriptions must transform coordinates into the query's reference frame themselves, often confusing left and right. We propose RayCode, a training-free agent that leverages the representation passed from perception to reasoning. Perception builds a Ray World once per scene, encoding each detected object as a ray in the coordinate frame of its own viewpoint. For each query, a general-purpose LLM reads a compact ray record and calls calibrated ray tools to compute directions, distances, sizes, and spatial ordering in the query's reference frame, without accessing images or world coordinates. Compared with the same model processing video frames directly, RayCode gains 5.5 points on VSI-Bench and 10.0 points on STI-Bench whil
    
[^67]: ProMoA-VPO：面向视频提示词优化的渐进式多目标对齐

    ProMoA-VPO: Progressive Multi-Objective Alignment for Video Prompt Optimization

    [https://arxiv.org/abs/2612.37096](https://arxiv.org/abs/2612.37096)

    该论文提出ProMoA-VPO框架，通过渐进式多目标对齐重新设计SFT与偏好对齐两个阶段，解决了视频提示词优化中不同质量维度目标相互冲突以及单阶段对齐易引发奖励作弊的问题。

    

    近期的文本生成视频（T2V）模型对提示词高度敏感，这推动了视频提示词优化研究的发展。然而，视频提示词优化本质上是多目标的，因为针对某一质量维度优化提示词可能会导致另一维度的性能下降。现有方法遵循监督微调（SFT）与基于偏好的对齐的两阶段流水线，但两个阶段均未针对这种多目标结构进行设计。SFT阶段对每个提示词应用统一的精炼指令，难以针对不同质量维度探索多样化的精炼方向。随后的对齐阶段则在单阶段中优化所有目标，其中信号更强的目标会使更新产生偏差，增加了奖励作弊（reward hacking）的风险。为解决这些问题，我们提出了面向视频提示词优化的渐进式多目标对齐方法（ProMoA-VPO），为多目标提示词精炼重新设计了这两个阶段。在SFT阶段……（摘要截断）

    arXiv:2612.37096v1 Announce Type: new  Abstract: Recent Text-to-Video (T2V) models are highly prompt-sensitive, motivating video prompt optimization. However, video prompt optimization is inherently multi-objective, because optimizing a prompt for one quality dimension can degrade performance on another. Existing methods follow a two-phase pipeline of supervised fine-tuning (SFT) and preference-based alignment, yet neither phase is designed for this multi-objective structure. The SFT phase applies a uniform refinement instruction to every prompt, making it difficult to explore diverse refinement directions for different quality dimensions. The alignment phase then optimizes all objectives in a single-stage, where objectives with stronger signals bias updates, increasing the risk of reward hacking. To address this, we propose Progressive Multi-Objective Alignment for Video Prompt Optimization (ProMoA-VPO), which redesigns both phases for multi-objective prompt refinement. In the SFT pha
    
[^68]: 基于基准测试的能力测量的局限性

    The Limits of Benchmark-Based Capability Measurement

    [https://arxiv.org/abs/2612.37090](https://arxiv.org/abs/2612.37090)

    该论文揭示了基准测试分数的根本局限：分数相同的模型状态在不同测试条件下常表现不一致，因此基准分数无法精确恢复或预测模型的真实能力，基于基准的能力测量存在内在极限。

    

    一个基准测试分数能告诉我们模型在不同测试条件下的成功情况吗？我们研究了从分数中能恢复出什么信息、它有助于预测什么，以及它如何影响决策。在一项查找研究中，512对模型状态中有178对在原始分数上持平。在这些对中，有71对只有一个状态通过了两个额外的提示。即使所有四个原始答案完全一致，124对中仍有57对出现分歧。因此，这些答案无法精确恢复观察到的结果。然而，这些分歧本身并不能证明潜在成功概率存在差异。通过回顾性地使用观察到的结果，我们发现每对检查最多两个位置就足以实现精确接受；而在整个档案中固定使用单一检查集，则需要全部八个位置才能实现零误接受。在这个档案中，分数仍对某些预测和决策有所帮助。当两个状态在原始测试中都获得满分时，使用其中一个额外测试的结果……（摘要在此处截断）

    arXiv:2612.37090v1 Announce Type: cross  Abstract: What can a benchmark score tell us about success under a different testing condition? We examine what can be recovered from a score, what it helps predict and how it affects decisions. In a lookup study, 178 of 512 pairs of model states tied on the original score. In 71 of those pairs, only one state passed both additional prompts. Even when all four original answers matched, 57 of 124 pairs split. The answers therefore cannot exactly recover the observed outcomes. These splits alone do not establish differences in underlying success probabilities. Using the observed outcomes retrospectively, we found that checking at most two positions per pair sufficed for exact acceptance. A single inspection set fixed across the archive required all eight positions to achieve zero false admissions. Scores still helped some forecasts and decisions in this archive. When both states scored full marks on the original test, using results from one additi
    
[^69]: 研究异质性与方向性偏差下Meta分析中的不确定性与决策可靠性

    Uncertainty and Decision Reliability in Meta-Analysis under Study Heterogeneity and Directional Bias

    [https://arxiv.org/abs/2612.37089](https://arxiv.org/abs/2612.37089)

    该论文通过分层高斯模拟在72种配置下系统比较六种Meta分析决策方法，量化揭示了研究间异质性与方向性偏差会显著降低区间覆盖率（如固定效应合并从74.32%降至60.38%），为证据综合中的统计决策可靠性提供了评估框架。

    

    证据综合需要将有意义的治疗效应、不精确的估计以及表明效应实际可忽略的可靠证据区分开来。受语言模型在系统性综述结论评估中的启发，我们独立于文本抽取来研究统计决策层。一个分层高斯模拟器生成具有不同精度、研究间异质性以及分配给被标记子集的方向性偏差的研究级估计。研究在72种配置下（每种配置包含6,000次模拟综述）比较了六种方法：固定效应合并、DerSimonian--Laird随机效应、修正的Hartung--Knapp区间、质量筛选的修正Hartung--Knapp区间、oracle参考基准以及多数符号投票。在16项研究、异质性标准差0.2且真实效应为零的情形下，引入偏差后，固定效应合并的名义95%区间覆盖率从74.32%降至60.38%。

    arXiv:2612.37089v1 Announce Type: cross  Abstract: Evidence synthesis requires distinguishing a meaningful treatment effect from an imprecise estimate and from credible evidence of a practically negligible effect. Motivated by evaluations of language models on systematic-review conclusions, we study the statistical decision layer independently of text extraction. A hierarchical Gaussian simulator generates study-level estimates with varying precision, between-study heterogeneity and a directional bias assigned to a flagged subset. Six procedures are compared across 72 configurations, each with 6,000 simulated reviews: fixed-effect pooling, DerSimonian--Laird random effects, modified Hartung--Knapp intervals, quality-screened modified Hartung--Knapp intervals, an oracle reference, and majority sign voting. For 16 studies, heterogeneity SD 0.2 and a true null effect, nominal 95\% interval coverage decreases from 74.32% to 60.38\% for fixed-effect pooling when bias is introduced. Modified
    
[^70]: 跨境AI蒸馏中安全机制污染的多代际动力学

    Multigenerational dynamics of safety mechanism contamination in cross-border AI distillation

    [https://arxiv.org/abs/2612.37084](https://arxiv.org/abs/2612.37084)

    该论文通过统计力学与重整化群方法建立多代际蒸馏模型，揭示了跨境AI知识蒸馏中安全机制污染的演化规律以及能够抵御这种污染的条件。

    

    人工智能（AI）模型的安全策略因部署地区而异，因此跨境知识蒸馏带来了安全机制污染的风险，值得引起关注。我们开发了一个具有三种粗粒化输入状态的统计力学联合模型，并采用重整化群方法研究AI安全污染在连续多代蒸馏过程中如何演化，以及在什么条件下能够抵御这种污染。我们首先将先前工作中发现的可靠性-安全性权衡扩展到两个策略在某些输入上存在分歧的情形，由此得到的不等式利用共同的危害识别能力和策略特有的危害识别能力对该权衡进行了约束。随后，我们考虑了一种每个学生模型同时从其前代模型和一个固定的外部教师模型学习的过程。对于两个策略分类不同的输入，我们推导出了一个类似重整化群的流方程，用于描述……

    arXiv:2612.37084v1 Announce Type: new  Abstract: Safety policies for artificial intelligence (AI) models vary by deployment region, so cross-border knowledge distillation poses a risk of safety mechanism contamination that warrants attention. We develop a joint statistical-mechanical model with three coarse-grained input states and use a renormalization-group approach to study how AI safety contamination evolves over successive generations of distillation and under what conditions it can be resisted. We first extend the reliability-safety trade-off we discovered in our previous work to the case of two policies that disagree on some inputs. The resulting inequality bounds the trade-off in terms of the common and policy-specific hazard discrimination capacities. We then consider a process in which each student learns from both its predecessor and a fixed external teacher. For inputs that the two policies classify differently, we derive a renormalization-group-like flow that describes the
    
[^71]: 无需监测数据的开放数据疟疾风险评估：面向数据稀缺环境的端到端流程与验证框架——以利比里亚为例

    Open-Data Malaria Risk Estimation Without Surveillance Data: An End-to-End Pipeline and Validation Framework for Data-Scarce Settings, Applied to Liberia

    [https://arxiv.org/abs/2612.37074](https://arxiv.org/abs/2612.37074)

    该研究构建了首个针对缺乏监测数据的利比里亚的县级疟疾风险估计机器学习端到端开放数据流程，并提出了在无地面真值条件下的验证框架。

    

    撒哈拉以南非洲疟疾早期预警的一个根本性障碍是，许多高负担国家几乎完全缺乏次国家级的地面真值监测数据。利比里亚正是这一问题的典型代表：该国没有任何已发表的基于机器学习的县级预测系统，也没有公开可用的月度县级发病率数据。我们探究了能否为无监测数据的国家构建一个端到端的开放数据流程，以及在缺乏地面真值的情况下，哪些内容可以验证、哪些无法验证。我们构建了首个公开记录的利比里亚县级疟疾风险估计机器学习流程，整合了卫星降雨数据（CHIRPS v2.0）、温度与湿度数据（Open-Meteo），以及将世界卫生组织（WHO）全国发病率数据分解至1,440个县-月单元（2016-2023年）。我们以两种方式构建目标变量：使用人口普查的人口权重，以及使用2009年和2011年疟疾指标调查（MIS）中的县级寄生虫流行率，并对这两种方式分别进行验证。

    arXiv:2612.37074v1 Announce Type: cross  Abstract: A fundamental obstacle to malaria early warning in sub-Saharan Africa is the near-total absence of subnational ground-truth surveillance data in many high-burden countries. Liberia exemplifies this problem: no published ML-based county-level prediction system exists for the country, and no monthly county incidence data is publicly available. We ask whether an end-to-end open-data pipeline can be assembled for a country with no surveillance, and what can and cannot be validated without ground truth. We build the first publicly documented ML pipeline for county-level malaria risk estimation in Liberia, integrating satellite rainfall (CHIRPS v2.0), temperature and humidity (Open-Meteo), and WHO national incidence disaggregated to 1,440 county-months (2016-2023). We construct the target two ways: with census population weights, and with county parasite prevalence from the 2009 and 2011 Malaria Indicator Surveys (MIS), and validate both aga
    
[^72]: 周期而非步数中的上下文：太阳能与负荷预测中零样本基础模型的无训练去趋势方法

    Context in Periods, Not Steps: Training-Free Detrending for Zero-Shot Foundation Models in Solar and Load Forecasting

    [https://arxiv.org/abs/2612.37067](https://arxiv.org/abs/2612.37067)

    该论文通过周期计数论证指出零样本预测的上下文应按周期数而非步数计量，解释了基础模型在周期性能源信号上精度参差的原因，并据此为太阳能与负荷冷启动预测提供了无训练去趋势工具。

    

    电力系统日益需要对历史数据稀少的新建太阳能电站和电表进行预测，在这种冷启动场景下，零样本时间序列基础模型因其无需针对单条序列进行训练而颇具吸引力。然而，这类模型在周期性能源信号上的精度参差不齐且原因未明；我们解释了这一现象，并将其转化为可用的工具。解释源于一个周期计数论证：根据经典的平均界，与日历无关的预测器的误差由其上下文所跨越的周期数量决定，而非以时间步数衡量的长度，且误差随周期数量呈反比下降；在模型缺乏相关周期性的地方，四个基础模型的原始误差均遵循这一速率规律。由此得出两个可用的成果。第一，零样本预测的上下文必须以周期而非步数来计量：保持步数不变的基准测试并不能保持信息量不变，甚至可能颠倒模型排名。第二，一种先验的去……

    arXiv:2612.37067v1 Announce Type: cross  Abstract: Power systems increasingly need forecasts for newly commissioned solar plants and meters with little history, the cold-start setting where zero-shot time-series foundation models are attractive because they require no per-series training. Their accuracy on periodic energy signals has been uneven and unexplained; we explain it and turn it into usable tools. The explanation is a period-counting argument: by a classical averaging bound, the error of a calendar-agnostic forecaster is governed by the number of periods its context spans, not its length in time steps, falling inversely with the period count; four foundation models' raw error follows this rate wherever a model lacks the relevant periodicity. Two usable results follow. First, context for zero-shot forecasting must be counted in periods, not steps: a benchmark holding the step count constant does not hold information constant and can invert model rankings. Second, an a-priori di
    
[^73]: 单一结合谱能告诉我们什么与不能告诉我们什么

    What One Binding Profile Can and Cannot Tell Us

    [https://arxiv.org/abs/2612.37060](https://arxiv.org/abs/2612.37060)

    论文证明在单一资源竞争结合模型中，一条结合谱只能识别相对亲和力而无法确定资源尺度，并刻画了所有相容的干预响应集合，给出了可通过标量求根精确计算、且具备有限样本置信覆盖的紧致边际界。

    

    当一条观测到的结合谱同时符合多种物理模型时，预测干预后分子结合如何变化是很困难的。在单一资源竞争结合模型中，我们证明了一条结合谱能够确定相对亲和力，但通常无法确定资源尺度，因而干预响应也是不可识别的。我们刻画了与观测相容的响应集合，并在对源占用率、资源尺度和负载变化施加区间约束的条件下，推导出精确的边际界。每个界端点均由一个相容模型达到，并可通过标量求根计算。在对数-高斯（logit-Gaussian）测量误差下，将源的置信矩形进行投影即可获得有限样本下的同时响应覆盖。我们还针对独立误差情形构造了联合校准区域，并分析了增加一条额外的结合测量如何在约束未识别的资源尺度。在6000个合成观测向量上，精确界降低了合并平均……（原文在此截断）

    arXiv:2612.37060v1 Announce Type: cross  Abstract: Predicting how molecular binding changes after an intervention is difficult when one observed binding profile fits multiple physical models. In a single-resource competitive-binding model, we show that a profile identifies relative affinities but generally leaves the resource scale, and hence intervention responses, undetermined. We characterize the compatible responses and derive sharp marginal bounds under interval restrictions on source occupancies, resource scale, and loading change. Each endpoint is attained by a compatible model and computed through scalar root finding. Under logit-Gaussian measurement errors, projecting a source confidence rectangle gives finite-sample simultaneous response coverage. We also develop a jointly calibrated region for independent errors and analyze how an additional binding measurement constrains the unidentified scale. Across 6,000 synthetic observation vectors, the sharp bounds reduce pooled mean 
    
[^74]: 时间序列预测的保形预测：一项大规模实证研究

    Conformal Prediction for Time-Series Forecasting: A Large-Scale Empirical Study

    [https://arxiv.org/abs/2612.37053](https://arxiv.org/abs/2612.37053)

    该论文开展了首个针对时间序列保形预测方法的大规模实证研究，在统一协议下比较了66种配置在158个公开数据集共50,143条序列上的表现，并提出了新指标rcWIS以实现公平评估。

    

    保形预测已成为为时间序列预测构建预测区间的最成功方法。自2021年以来，出现了许多针对时间序列的保形预测方法，但每种方法都只在少数数据集上、与少数竞争方法对比、并按照各自的实验协议进行了测试。我们报告了对此类方法的首次大规模研究：包括33种已发表方法共58种配置，加上8个非保形基线方法，共计66种配置，在统一的滚动起点协议下，对来自158个公开数据集的50,143条序列在11个区间水平上进行了评估。对于包装点预测器的方法，它们共享同一个点预测器，因此方法之间的差异完全来自保形层。我们引入了一个用于比较的指标——相对保形加权区间分数。与M5竞赛中的RMSSE类似，它将某个方法的误差除以同一序列上简单参考方法的误差；这里的参考方法是在相同点预测上应用分割保形预测。该指标的补数……

    arXiv:2612.37053v1 Announce Type: cross  Abstract: Conformal prediction has become the most successful way to put prediction intervals around time-series forecasts. Many conformal methods for time series have appeared since 2021, but each was tested on a few datasets, against a few rivals, under its own protocol. We report the first large-scale study of them: 33 published methods in 58 configurations, plus eight non-conformal baselines, 66 configurations in all, run on 50,143 series from 158 public datasets at eleven interval levels under one rolling-origin protocol. Methods that wrap a point forecaster share the same one, so their differences come from the conformal layer. We introduce a metric for the comparison, the relative conformal weighted interval score (rcWIS). Like RMSSE in the M5 competition, it divides a method's error by that of a simple reference on the same series; here the reference is split conformal prediction on the same point forecasts. Its complement, the probabili
    
[^75]: SplatAdam：面向大规模高斯泼溅的零漂移稀疏优化

    SplatAdam: Zero-Drift Sparse Optimization for Large-Scale Gaussian Splatting

    [https://arxiv.org/abs/2612.37051](https://arxiv.org/abs/2612.37051)

    SplatAdam通过将几何参数表示为未来梯度消失时趋近的平衡值，消除了Adam动量导致的零梯度漂移，实现了大规模高斯泼溅的稀疏优化，在保持渲染质量的同时将训练时间缩短约18%。

    

    摘要：在Adam优化器下，即使梯度为零的高斯仍然会移动，因为其动量持续存在。这种移动使高斯泼溅中的稀疏优化变得复杂，因为渲染器需要几何信息来决定哪些高斯是可见的。我们提出了SplatAdam，它用每个几何参数在所有未来梯度消失时将趋近的值来表示该参数。在这种“平衡坐标”下，渲染器可以在不更新非活动几何体的情况下测试可见性。从新坐标进行渲染会改变训练期间观察到的梯度。我们对不透明度保留稠密Adam以避免重置后的过早剪枝，并仅使用二阶矩来更新球谐系数。在11个公开的3D高斯泼溅场景中，FP32精度下的SplatAdam将平均训练时间从1,024秒降低至844秒，平均PSNR达到28.180 dB，而稠密Adam为28.135 dB。在一个拥有2,833万个高斯的航拍场景上，采用随机……

    arXiv:2612.37051v1 Announce Type: cross  Abstract: A Gaussian with zero gradient can still move under Adam because its momentum persists. This motion complicates sparse optimization in Gaussian splatting, where the renderer needs the geometry to decide which Gaussians are visible. We introduce \textbf{\method{}}, which represents each geometric parameter by the value it would approach if all future gradients vanished. In these \emph{equilibrium coordinates}, the renderer can test visibility without updating inactive geometry. Rendering from the new coordinates changes the gradients seen during training. We retain dense Adam for opacity to avoid premature pruning after resets and update spherical harmonic coefficients using only second moments. Across 11 public 3D Gaussian splatting scenes, \method{} in FP32 reduced mean training time from 1,024 to 844 seconds, with mean PSNR of 28.180 versus 28.135\,dB for dense Adam. On an aerial scene with 28.33 million Gaussians, \method{} with stoc
    
[^76]: MobiCLI：面向移动智能体的命令行（CLI）与GUI-CLI混合交互基准测试

    MobiCLI: Benchmarking CLI and Hybrid GUI-CLI Interaction for Mobile Agents

    [https://arxiv.org/abs/2612.37049](https://arxiv.org/abs/2612.37049)

    该论文提出首个评估移动设备上CLI及GUI-CLI混合交互的基准测试MobiCLI，发现CLI访问能显著提升通用模型的成功率与效率，而现有手机智能体在混合交互模式下表现仍然有限。

    

    移动智能体的开发与评估大多基于纯图形用户界面（GUI）交互，忽视了命令行界面（CLI）在提升执行效率以及支持超出GUI操作范围的任务方面的作用。为弥补这一空白，我们提出了MobiCLI，一个用于评估移动设备上CLI及GUI-CLI混合交互的基准测试。我们识别出五个CLI能力尤为有用的代表性移动场景：批量操作、文件管理、计算任务、数据处理和系统操作，并在18个应用中构建了122个任务。我们在MobiCLI上评估了多个强大的通用模型和代表性的手机使用智能体，其中表现最佳的模型仅达到55.7%的成功率。实验揭示了三个关键发现：首先，CLI访问显著提升了强大通用模型的成功率与执行效率，暴露出纯GUI交互的局限性；其次，现有的手机使用智能体普遍……（摘要原文在此处截断）

    arXiv:2612.37049v1 Announce Type: new  Abstract: Mobile agents have largely been developed and evaluated through GUI-only interaction, overlooking command-line interfaces (CLIs) that can improve execution efficiency and support operations beyond GUI actions. To bridge this gap, we introduce MobiCLI, a benchmark for evaluating CLI and hybrid GUI--CLI interaction on mobile devices. We identify five representative mobile scenarios where CLI capabilities are particularly useful: Batch Operations, File Management, Computational Tasks, Data Processing, and System Operations, and construct 122 tasks across 18 applications. We evaluate strong general-purpose models and representative phone-use agents on MobiCLI, with the best model achieving only 55.7% success. Our experiments reveal three key findings. First, CLI access substantially improves both success and efficiency for strong general-purpose models, exposing the limitations of GUI-only interaction. Second, existing phone-use agents gener
    
[^77]: 权衡天平：语言模型作为监管影响评估的评判者

    Weighing the scales: Language models as judges of regulatory impact assessments

    [https://arxiv.org/abs/2612.37043](https://arxiv.org/abs/2612.37043)

    研究发现语言模型在评判监管影响评估时彼此一致性高于与人工基准的一致性，且人工评判者之间也存在分歧，因此人工参考基准的选择与公开应成为自动化评估治理的核心。

    

    选择一个语言模型来评估监管影响评估报告，需要决定它应当复现谁的判断。我们在21份巴西报告和50项标准上，将五个模型与人工参考基准进行了比较；另有三位评判者对其中七份报告进行了打分。这些模型彼此之间的一致性高于与参考基准的一致性。当参考基准给出零分时，模型在大约三分之二的评估中给出了正分。人工评判者之间同样存在分歧：与参考基准一致性最高的模型，恰恰是与另一位评判者一致性最低的模型。这些结果将人工参考基准的选择与公开置于自动化评估治理的核心。机构有责任明确其拟采用标准的解释口径，并以此指导模型的选择、调整与监控。

    arXiv:2612.37043v1 Announce Type: cross  Abstract: Choosing a language model to evaluate regulatory impact assessments requires deciding which judgment it should reproduce. We compare five models with a human reference across 21 Brazilian reports and 50 criteria; three other judges scored seven of these reports. The models agree with one another more than with the reference. Where the reference gives zero, they give a positive score in about two-thirds of evaluations. The human judges also diverge: the model that agreed most with the reference was the one that agreed least with another judge. The results place the choice and disclosure of the human reference at the center of governing automated evaluation. It falls to the institution to define the interpretation of the criteria it intends to apply and to let it guide the selection, adjustment and monitoring of models.
    
[^78]: 退化链下基于偏好优化的音乐母带处理

    Preference-Optimised Music Mastering under Degradation Chains

    [https://arxiv.org/abs/2612.37037](https://arxiv.org/abs/2612.37037)

    该论文提出PRISM模型，在平均含4.8种、最多八种退化的真实退化链上训练指令条件整流流以实现联合音乐母带处理与修复，并通过单轮离线偏好优化（按预测制作质量与mel-SSIM排序模型自身样本）进一步提升制作质量。

    

    音乐通过制作、重新录制和分发等阶段最终到达听众，各种退化在此过程中不断累积，且常常是多个退化同时并按顺序出现。先前的联合母带处理与修复模型 SonicMaster 主要在单一退化上训练，且从未超过三种退化，因此它可以通过单独纠正每个伪影来取得成功。我们转而在由一到八种退化（平均4.8种，而此前仅为1.6种）构成、涵盖24种类型的退化链上进行训练，其中大多数退化取自六种真实制作场景，此外还加入了透传样本对，以教会模型在遇到母带处理良好的音乐时应保持原样不变。在这些退化链上，我们训练了 PRISM，一个从退化潜变量到参考母带潜变量的指令条件整流流模型。仅仅匹配参考音频并不能保证高制作质量，因此我们通过单轮离线偏好优化对其进行精炼，即根据预测的制作质量（PQ）以及与参考音频的 mel-SSIM 对模型自身生成的样本进行排序……

    arXiv:2612.37037v1 Announce Type: cross  Abstract: Music reaches listeners through production, re-recording and distribution stages, and degradations accumulate along the way, several at once and in order. SonicMaster, the prior model for joint mastering and restoration, is trained mostly on single degradations and never on more than three, so it can succeed by correcting each artifact in isolation. We instead train on degradation chains of one to eight degradations (mean 4.8, against 1.6) from 24 types, most of them drawn from six production scenarios, plus pass-through pairs that teach the model when to leave well-mastered music unchanged. On these chains we train PRISM, an instruction-conditioned rectified flow from degraded to reference-master latents. Matching a reference alone does not ensure high production quality, so we refine it through a single offline round of preference optimization, ranking the model's own samples by predicted production quality (PQ) and mel-SSIM to the r
    
[^79]: 一个标签用于识别，而非监督：摆脱无标签自我改进中的多数锁定

    One Label to Identify, Not to Supervise: Escaping Majority Lock-in in Label-Free Self-Improvement

    [https://arxiv.org/abs/2612.37014](https://arxiv.org/abs/2612.37014)

    DTR方法将单个标签用于“识别”正确的解题程序而非直接监督，从而把一个标签转化为所有问题的真值奖励，使模型摆脱自我一致性奖励锁定的系统性错误，在全部14个模型-任务组合上均成功纠错并达到0.97以上准确率。

    

    无标签自我改进通过奖励语言模型与自己达成一致来提升模型。这种方式在系统性错误上会失效：当模型对每个日期区间都计算了两端时，它的多数答案本身就是错误的，而奖励机制反而会强化这一错误。我们证明，一般而言，任何仅由模型自身计算得到的奖励都无法纠正这类错误；而一个标签却可以——前提是它被用于识别而非监督。诊断—修复（Diagnose-Then-Repair, DTR）方法利用一个标签来识别哪个候选程序是正确的，包括模型自己编写的程序，然后用该程序的答案来奖励每一个问题：一旦识别成功，奖励在所有问题上都等同于真值，只需一个标签即可获得，而非每个问题都需要一个标签。在一项针对14个模型-任务组合的预注册研究中（这些组合中错误的多数答案均可由一个可命名的程序解释），投票在全部14个组合上均保持错误，而DTR在全部14个组合上都摆脱了错误，准确率超过0.97。将同一标签用作监督（摘要在此处被截断）

    arXiv:2612.37014v1 Announce Type: cross  Abstract: Label-free self-improvement rewards a language model for agreeing with itself. This breaks down on systematic errors: when the model counts both ends of every date interval, its majority answer is the error, and the reward reinforces it. We show that no reward computed from the model alone can correct such errors in general, and that a label can, if it is spent to identify rather than to supervise. Diagnose-Then-Repair (DTR) uses a label to identify which candidate procedure is correct, including procedures the model writes itself, and then rewards every problem with that procedure's answer: once identification succeeds, the reward is the ground truth on every problem, obtained from one label instead of one label per problem. In a pre-registered study on 14 model-task cells whose wrong majority a nameable procedure explains, the vote stayed wrong on all 14 and DTR escaped on all 14, above 0.97 accuracy. The same label used as supervisi
    
[^80]: TriTaP-Bench：有效税率预测中的损失对齐与跨国泛化

    TriTaP-Bench: Loss Alignment and Cross-Country Generalisation in Effective Tax Rate ForecastingTriTaP-Bench: Loss Alignment and Cross-Country Generalisation in Effective Tax Rate Forecasting

    [https://arxiv.org/abs/2612.37012](https://arxiv.org/abs/2612.37012)

    该论文提出 TriTaP-Bench 基准，系统评估训练损失选择与国家因素对下一年有效税率预测模型选择的影响，发现绝对误差损失训练显著提升传统模型性能，且表格基础模型 TabPFN 在多数评估场景中优于最佳调优模型。

    

    TriTaP-Bench 研究了训练损失和国家因素如何影响下一年度有效税率（ETR）预测的模型选择。我们使用韩国、美国和日本上市公司的数据，将七个经过调优的模型以及表格基础模型 TabPFN 与简单基线进行比较。固定的时间划分支持本地、合并和迁移评估，同时还比较了历史输入数据和目标国家训练数据的影响。迁移模型使用源国家的验证数据进行选择。结果表明，仅使用财务比率时，绝对误差训练改善了 86% 的模型-评估单元格；对于提升树，在训练中位数基线上有所改善的单元格比例从 56% 上升到 94%。TabPFN 的中位数预测在 18 个单元格中的 15 个实现了比最佳绝对误差调优模型更低的平均绝对误差（MAE）。在这七个调优模型中，加入一年的 ETR 历史数据分别使现金 ETR 和 GAAP ETR 的 MAE 降低了 1.15 和 1.09 个百分点。

    arXiv:2612.37012v1 Announce Type: cross  Abstract: TriTaP-Bench examines how training loss and country affect model selection for next-year effective tax rate (ETR) forecasting. We compare seven tuned models and TabPFN, a tabular foundation model, with simple baselines using Korean, US and Japanese listed firms. Fixed temporal splits support local, pooled and transfer evaluation, alongside comparisons of historical inputs and target-country training data. Transfer models are selected using source-country validation data. With financial ratios alone, absolute-error training improves 86% of model-evaluation cells. For boosted trees, the share of cells improving on the training-median baseline rises from 56% to 94%. TabPFN's median prediction achieves lower mean absolute error (MAE) than the best absolute-error-tuned model in 15 of 18 cells. Across the seven tuned models, one year of ETR history reduces MAE by 1.15 and 1.09 ETR percentage points for cash and GAAP ETR, respectively. Pooled
    
[^81]: 基于大语言模型的偏差最优神经通用搜索

    Bias-Optimal Neural Universal Search With Large Language Models

    [https://arxiv.org/abs/2612.37003](https://arxiv.org/abs/2612.37003)

    本文提出BONUS——面向大语言模型的偏差最优神经通用搜索，用LLM对典型人类编写程序的强先验倾向取代以往的低偏差最大熵分布，从而在保持通用搜索渐近最优性的同时大幅提升搜索效率。

    

    通用搜索（Universal Search，US）是一种对所有具有快速可验证解的计算问题都渐近最优的搜索技术。给定某个问题，基于通用搜索的偏差最优搜索（Bias-Optimal Search）以及最优有序问题求解器（OOPS）从一个由自定界、可能不终止的、用于计算候选解的程序构成的概率分布出发。分配给每个程序测试的运行时间本质上等于该程序的概率乘以迄今为止的总搜索时间。自1994年以来的以往实现均采用在类汇编语言或类FORTH语言程序的基本指令上定义的最大熵分布进行初始化。在此，我们通过面向已学会编写代码的基础模型/大语言模型（LLM）的偏差最优神经通用搜索（BONUS），用对典型人类编写程序的巨大先验倾向取代了这种低偏差、无信息量的分布。该LLM的增量式增长的程序……（原文摘要在此处截断）

    arXiv:2612.37003v1 Announce Type: new  Abstract: Universal Search (US) is an asymptotically optimal search technique for all computational problems with quickly verifiable solutions [20]. Given some problem, the US-based Bias-Optimal Search [32] and the Optimal Ordered Problem Solver (OOPS) [33] start from a probability distribution over self-delimiting, possibly nonhalting programs that compute solution candidates. The runtime allocated to each program test is essentially the program's probability times the total search time so far. Previous implementations since 1994 were initialized with maximum entropy distributions over elementary instructions of assembler-like or FORTH-like programs. Here we replace such low-bias, uninformative distributions by a tremendous bias towards typical human-written programs, through our Bias-Optimal Neural Universal Search (BONUS) for Foundation Models / Large Language Models (LLMs) that have learned to write code. The LLM's incrementally growing progra
    
[^82]: 可靠性地平线：面向预测再校准的时间压力测试

    The Reliability Horizon: A Temporal Stress Test for Forecast Recalibration

    [https://arxiv.org/abs/2612.37000](https://arxiv.org/abs/2612.37000)

    该论文提出“可靠性地平线”部署协议，要求校准增益通过跨提前期平衡审计、效用护栏和独立时间验证三项检验，从而识别出真正可在部署后长期有效的预测再校准（如Polymarket与Metaculus的稳定校准、Kalshi需重新校准），并阻止语言模型预测器中回顾性有效但前瞻性不可靠的微小增益上线。

    

    回顾性有效的再校准一旦部署就可能失效。我们提出“可靠性地平线”（reliability horizon），这是一种部署协议，要求校准增益通过三项检验才能上线：跨提前期的平衡审计、效用护栏以及独立的时间验证。在1,481个已结算的Polymarket市场（其中633个在所有时间跨度上均被观测）上，从一天到六个月均未检测到校准退化；Metaculus呈现相同模式；Kalshi则随时间跨度急剧退化，协议返回“重新校准”结论，且该增益在后续事件上得以保持。对于九个语言模型预测器，微小的回顾性集成增益未通过多重性校正，也未在111个后续事件或312个冻结的前瞻性结果中得到证实，协议因此阻止了其部署。更平滑的Platt映射和beta映射虽降低了日志评分惩罚，但不改变这一决定。合成对照实验在前瞻性检验阶段以91.7%的运行检测出了注入的缺陷。

    arXiv:2612.37000v1 Announce Type: cross  Abstract: Recalibration that helps retrospectively can fail once deployed. We introduce the reliability horizon, a deployment protocol that requires a calibration gain to survive three checks: a balanced audit across lead times, utility guardrails, and independent temporal validation. On 1,481 resolved Polymarket markets, including 633 observed at every horizon, calibration shows no detected degradation from one day to six months. Metaculus shows the same pattern. Kalshi degrades sharply with horizon, and the protocol returns recalibrate, with the gain persisting on later events. For nine language-model forecasters, small retrospective ensemble gains fail multiplicity correction and are not confirmed on 111 later events or 312 frozen prospective outcomes. The protocol blocks deployment. Smoother Platt and beta maps reduce log-score penalties but do not change this decision. Synthetic controls detect injected defects in 91.7% of runs at the prosp
    
[^83]: GUST：天气与气候基础模型的图引导持续适应

    GUST: Graph-Guided Continual Adaptation of Weather and Climate Foundation Models

    [https://arxiv.org/abs/2612.36999](https://arxiv.org/abs/2612.36999)

    提出GUST方法，将已学知识存储在冻结的低秩适配器中并通过图引导的选择性更新组合，实现天气与气候基础模型在变量、区域和气候预估等顺序任务上的持续适应，有效缓解灾难性遗忘。

    

    天气与气候基础模型必须适应不断演变的预测需求，然而现有的适应方法通常假设一个静态生命周期，即每个任务都从相同的预训练检查点独立学习。我们系统地研究了在三种设置下按顺序访问任务数据的持续学习（CL）：变量持续学习扩展大气目标，区域持续学习扩展地理覆盖范围，气候预估持续学习引入新的响应目标。我们发现遗忘具有很强的场景依赖性：在兼容的任务转变下，直接的顺序适应仍然有效，但当预测目标发生变化时会严重损害先前的能力。跨任务迁移也是不均匀且具有方向性的。基于这些发现，我们提出了图引导更新选择与迁移方法，该方法将已获得的知识存储在冻结的低秩适配器中，并通过图引导选择性地组合它们的更新。

    arXiv:2612.36999v1 Announce Type: cross  Abstract: Weather and climate foundation models must accommodate evolving prediction needs, yet existing adaptation typically assumes a static lifecycle in which each task is learned independently from the same pretrained checkpoint. We systematically investigate continual learning (CL) under sequential access to task data across three settings: variable CL expands atmospheric targets, regional CL extends geographical coverage, and climate-projection CL introduces new response objectives. We find that forgetting is strongly scenario-dependent. Direct sequential adaptation remains effective under compatible task shifts but severely degrades earlier capabilities when prediction objectives change. Cross-task transfer is also uneven and directional. Motivated by these findings, we propose Graph-guided Update Selection and Transfer (\textbf{GUST}), which stores acquired knowledge in frozen low-rank adapters and selectively composes their updates thro
    
[^84]: NeuraTensor：二值脉冲作为选择性状态空间层的输入，以及狭窄代理梯度的代价

    NeuraTensor: Binary Spikes as the Input of a Selective State-Space Layer, and the Cost of a Narrow Surrogate Gradient

    [https://arxiv.org/abs/2612.36984](https://arxiv.org/abs/2612.36984)

    该论文提出了开源库 NeuraTensor，将泄漏积分发放神经元的二值脉冲作为选择性状态空间层的唯一输入，并通过 84 种神经元层变体的实验证明，脉冲模型的性能差距主要源于过窄的代理梯度和统一的慢衰减初始设置，而非二值脉冲接口本身。

    

    NeuraTensor 是一个面向序列模型的开源 PyTorch 库，其中一层泄漏积分发放（leaky integrate-and-fire）神经元向一个选择性状态空间层提供输入：二值脉冲向量是该层的唯一输入，并同时决定该层的步长和投影。我们描述了该模块及其实现，并在两个字节级语料库上、使用同一套训练方案和五个随机种子，将一个 414,436 参数的实例与同等规模的 LSTM、GRU 和 Transformer 进行了对比。在发布版本（4.3.0）的设置下，脉冲模型在 Tiny Shakespeare 上是所有模型中表现最差的，为每字节 2.650 ± 0.034 比特，而 Transformer 为 2.474 ± 0.064；与之相比，去掉脉冲的同一模块表现最好，为 2.358 ± 0.013。对该神经元层 84 种变体的研究将这一差距的大部分归因于神经元的训练方式，而非二值接口本身：该库的代理梯度过窄，且所有神经元都以相同的慢衰减作为初始设置。采用矩形……（摘要在此处截断）

    arXiv:2612.36984v1 Announce Type: cross  Abstract: NeuraTensor is an open-source PyTorch library for sequence models in which a layer of leaky integrate-and-fire neurons feeds a selective state-space layer: the binary spike vector is the only input of that layer and also sets its step size and projections. We describe the block and its implementation and measure a 414,436-parameter instance against an LSTM, a GRU and a Transformer of the same size on two byte-level corpora, with one training recipe and five seeds. As released (version 4.3.0), the spiking model is the worst of the group on Tiny Shakespeare, at 2.650 +/- 0.034 bits per byte against 2.474 +/- 0.064 for the Transformer, while the same block without spikes is the best, at 2.358 +/- 0.013. A study of 84 variants of the neuron layer traces most of that gap to how the neurons are trained, not to the binary interface: the library's surrogate gradient is too narrow, and all neurons start with the same slow decay. With a rectangu
    
[^85]: Ossa：一个基于236万问答对训练的紧凑型视觉-语言模型，用于肌骨放射影像解读

    Ossa: A compact vision-language model trained on 2.36 million question-answer pairs for musculoskeletal radiograph interpretation

    [https://arxiv.org/abs/2612.36975](https://arxiv.org/abs/2612.36975)

    研究者通过整合医院报告、公开标签、文献插图和CT投影构建了236万条问答对数据集，训练出40亿参数的紧凑型视觉-语言模型Ossa，实现了跨九个身体部位、多任务的肌骨放射影像解读，性能全面超越规模大数十倍的开源模型。

    

    目前大多数针对肌骨（肌肉骨骼）放射影像的人工智能系统只能处理单一部位和单一病灶，且该领域缺乏能够支撑胸部放射影像视觉-语言模型（VLM）的大规模图像-报告和问答数据集。本研究表明，在精选的多源数据上微调的紧凑型视觉-语言模型能够跨身体部位、跨任务地解读肌骨放射影像。我们将医院报告、公开标签、文献插图和CT投影图像转换为236万条问答对，并据此微调了Ossa——一个40亿参数、覆盖九个身体部位的视觉-语言模型。在与24个开源视觉-语言模型（参数量20亿至3210亿）的标准化评估对比中，Ossa在全部十项四肢影像病灶上取得了最高的内部AUROC（平均0.883，对比0.759），在脊柱评估中平均AUROC最高（0.768，对比0.714；对比了10个开源视觉-语言模型），在大多数外部测试集上AUROC最高，并在膝关节骨关节炎分级和髋部骨折定位任务上表现最佳。

    arXiv:2612.36975v1 Announce Type: cross  Abstract: Most artificial intelligence systems for musculoskeletal radiographs address one region and one finding, and the field lacks the large image-report and question-answer collections that underpin chest radiograph vision-language models (VLMs). Here we show that a compact VLM fine-tuned on curated multisource data can interpret musculoskeletal radiographs across body regions and tasks. We converted hospital reports, public labels, literature figures and CT projections into 2.36 million question-answer pairs and fine-tuned Ossa, a 4-billion-parameter VLM for nine body regions. Across standardized evaluations against 24 open VLMs (2-321 billion parameters), Ossa had the highest internal AUROC on all ten appendicular findings (mean 0.883 versus 0.759), the highest mean spine AUROC (0.768 versus 0.714; ten open VLMs compared), the highest AUROC on most external test sets, and the best knee osteoarthritis grading and hip-fracture localization.
    
[^86]: FinLean：迈向金融理论的自主发现与形式化验证

    FinLean: Towards Autonomous Discovery and Formal Verification of Financial Theories

    [https://arxiv.org/abs/2612.36966](https://arxiv.org/abs/2612.36966)

    FinLean是一个在Lean定理证明器中自主发现并形式化验证金融论断成立条件的框架，通过显式建模信息、支付日期和交易约束，使自动定理证明器能够区分相互竞争的市场解释并验证金融理论推导。

    

    金融理论预测市场规则的变化如何影响价格与激励。自动定理证明器可以帮助研究人员探索这些预测并验证其推导过程。将金融论断翻译为形式语言时，可能会抹去一个决定答案的关键区分。一份记录可能保留了每一项持仓和每一个风险偏好，却遗漏了哪个投资者持有哪个头寸。与该记录相符的两个市场，随后可能在“卖空禁令是否会将价格推升至某个阈值之上”这一问题上得出不同的结论。我们提出FinLean，一个用于发现和验证金融论断成立条件的框架。FinLean-Bench将任务与其在金融经济学中的来源关联起来，并根据求解器需要发现的内容对任务进行分类。FinLean语言在Lean中将信息、支付日期和交易约束显式化。FinLean-Agent选择能够将所提出的规则与竞争性解释区分开来的测试。Lean检查……（原文摘要至此处截断）

    arXiv:2612.36966v1 Announce Type: new  Abstract: Financial theories predict how changes in market rules affect prices and incentives. Automated theorem provers can help researchers explore these predictions and verify their derivations. Translating a financial claim into formal language can erase a distinction that determines the answer. A record may preserve every holding and every risk tolerance yet omit which investor holds which position. Two markets consistent with that record can then disagree on whether a short-sale ban raises the price above a threshold. We introduce FinLean, a framework for discovering and verifying the conditions under which financial claims hold. FinLean-Bench links tasks to their sources in financial economics and classifies them by what a solver must discover. The FinLean language makes information, payment dates and trading constraints explicit in Lean. FinLean-Agent selects tests that distinguish a proposed rule from competing explanations. Lean checks a
    
[^87]: 谁在对谁想什么？人机交互中关于其他智能体的递归心理模型

    Who Thinks What About Whom? Recursive Mental Models of Other Agents in Human-Agent Interaction

    [https://arxiv.org/abs/2612.36963](https://arxiv.org/abs/2612.36963)

    该论文提出当AI被设计并感知为社会性智能体时，心理模型研究需要超越传统的“系统如何运作”框架，引入包含机制模型（M0）、配置模型（C）、智能体心智模型（M1）、智能体对用户心智的模型（M2）以及智能体之间相互信念的模型（R）的递归层级结构，以刻画用户对多智能体之间嵌套想法的理解。

    

    人机交互（HCI）中的心理模型研究主要关注人们如何理解一个系统是什么以及它如何运作。我们认为，当AI系统被设计并被感知为社会性智能体时，这一框架就不再充分，因为这类智能体拥有涉及其他人类和智能体的内部状态。因此，社会性智能体的心理模型是递归的：用户可能认识到“智能体A认为智能体B在想X，而B实际上在想Y"。我们提出了一个层级方案，区分机制模型（M0）、描述多个智能体如何连接组合的配置模型（C）、智能体自身心智的模型（M1）、智能体对用户心智的模型（M2），以及关于智能体彼此之间信念的模型（R），并将这一结构与简单的拟人化区分开来。来自双智能体模型（Dual Agent Model）——一个用于与两个社会性智能体交互的设计框架——的三种配置，说明了只有递归模型才能描述的现象：……

    arXiv:2612.36963v1 Announce Type: cross  Abstract: Mental model research in HCI has largely asked how people understand what a system is and how it works. We argue that this framing is insufficient once AI systems are designed, and perceived, as social agents, because such agents hold internal states concerning other humans and agents. Mental models of social agents are therefore recursive: a user may recognize that "agent A thinks that agent B thinks X, whereas B actually thinks Y." We propose a level scheme separating the mechanism model (M0), the configuration model of how several agents are wired together (C), the model of the agent's mind (M1), the model of the agent's model of the user (M2), and models of what agents believe about one another (R), and distinguish this structure from simple anthropomorphism. Three configurations from the Dual Agent Model, a design framework for interaction with two social agents, illustrate phenomena that only recursive models can describe: a chil
    
[^88]: 用于偏微分方程约束优化的物理信息代理模型认证

    Certifying Physics-Informed Surrogates for PDE-Constrained Optimization

    [https://arxiv.org/abs/2612.36920](https://arxiv.org/abs/2612.36920)

    该论文提出SA-CPITR方法，利用后验误差主值在线认证学习型PDE代理模型的状态与梯度误差，并以此控制信赖域的接受与终止，从而在偏微分方程约束优化中保证每一步的目标函数下降而无需评估真实目标。

    

    物理信息神经代理模型能够降低偏微分方程（PDE）约束优化的计算成本，但优化器本身可能会将迭代点引向代理模型最不可靠的区域。我们提出了SA-CPITR，一种求解器辅助的认证信赖域方法，它将学习得到的PDE代理模型视为一个不精确的优化“预言机”，其误差可在线进行界定。后验主值将PDE残差信息转化为状态和灵敏度的可计算误差界，我们将其组合成关于约化目标函数及其梯度的认证证书。由于这些主值对任何符合条件的候选解均成立，因此同一公式既能认证神经代理模型，也能认证高保真求解器的输出。这些证书控制信赖域的接受与终止，保证每个被接受的步骤都能实现目标函数下降，而无需评估真实的目标函数。当证书变得不足时，该方法会消耗状态或梯度高保真评估……

    arXiv:2612.36920v1 Announce Type: cross  Abstract: Physics-informed neural surrogates can reduce the cost of PDE-constrained optimization, but an optimizer itself can drive iterates into regions where the surrogate is least reliable. We introduce SA-CPITR, a solver-assisted certified trust-region method that treats a learned PDE surrogate as an inexact optimization oracle whose errors are bounded online. A posteriori majorants convert PDE residual information into computable error bounds for the state and sensitivities, which we assemble into certificates for the reduced objective and its gradient. Since the majorants hold for any conforming candidate, the same formulas certify both the neural surrogate and the high-fidelity solver outputs. These certificates control trust-region acceptance and termination, guaranteeing objective descent for every accepted step without evaluating the true objective. When a certificate becomes insufficient, the method spends state or gradient high-fidel
    
[^89]: 学会超越：基于锚定反馈训练工具使用智能体

    Learning to Surpass: Training Tool-Using Agents with Anchored Feedback

    [https://arxiv.org/abs/2612.36912](https://arxiv.org/abs/2612.36912)

    该论文提出“锚定比较反馈”训练方法，让工具使用智能体在满足硬约束的前提下通过比较式LLM裁判超越参考计划而非模仿它，在TripTailor旅行规划基准上将最终成功率从模仿学习的43.7%大幅提升至80.1%。

    

    当高质量的演示仅以最终结果的形式存在、而缺少产生这些结果的中间工具调用轨迹时，训练用于规划的工具使用智能体极具挑战。一种常见的应对方式是对轨迹进行插补并应用模仿学习，但这种方法是间接的，且在结构上只能匹配参考方案而无法超越它。我们提出锚定式比较反馈：不再模仿参考计划，而是训练智能体在满足硬约束的前提下，在比较式LLM裁判的评判下去超越参考计划。锚点提供了稳定的优化目标，而对两个以相同方式渲染的计划进行比较则可抵消裁判的表面偏见。在TripTailor这一工具增强的旅行规划基准上，锚定GRPO实现了80.1%的最终成功率，而在插补轨迹上进行模仿学习仅为43.7%，且在约束满足和LLM裁判偏好两方面均取得提升，这些收益在不同裁判模型家族和评分标准之间保持一致……（摘要此处被截断）

    arXiv:2612.36912v1 Announce Type: new  Abstract: Training tool-using agents for planning is challenging when high-quality demonstrations exist only as final outcomes without the intermediate tool traces that produced them. A common response is to impute traces and apply imitation learning, but this approach is indirect and structurally limited to matching the reference rather than improving upon it. We propose anchored comparative feedback: rather than imitating a reference plan, we train agents to surpass it under a comparative LLM judge while satisfying hard constraints. The anchor provides a stable optimization target, and comparing two identically rendered plans neutralizes surface-level judge biases. On TripTailor, a tool-augmented travel planning benchmark, anchored GRPO achieves 80.1% final success rate compared to 43.7% for imitation learning on imputed traces, with gains on both constraint satisfaction and LLM-judged preference that persist across judge families, rubrics, and 
    
[^90]: KV Revisit——多用户昇腾设备上的“少写入、多复用”

    KV Revisit --- Write Less, Reuse More on Multi-User Ascend Appliances

    [https://arxiv.org/abs/2612.36911](https://arxiv.org/abs/2612.36911)

    提出会话感知的写入准入策略KV Revisit，根据会话上次暂停期间观察到的提示块数量决定KV缓存写入准入，大幅减少DRAM写入与预填充计算，显著降低多用户昇腾设备上LLM推理的首token延迟。

    

    在多用户智能体设备上，LLM推理引擎必须在每台服务器固定的HBM和DRAM预算内应对峰值需求。对于每个提示词，基线的CPU卸载策略会将主机DRAM中缺失的所有完整键值（KV）块全部写入，而不考虑该会话何时才会返回。当多个会话在已满的缓存中竞争空间时，引擎会驱逐最近最少使用的可驱逐块。这样，一个会话的写入可能会挤占另一个会话很快就需要的前缀块，从而迫使重新计算。为减少此类驱逐，我们提出了KV Revisit，一种会话感知的写入准入策略。在DRAM压力下，它根据会话上次暂停期间在整个缓存池中观察到的提示块数量来决定写入准入。在高竞争回放测试中，相对于基线，KV Revisit将DRAM写入量减少了57.57%，预填充token数减少了17.50%。在硬件测试中，最大的P95降幅为：首token时间（TTFT）降低19.50%，每token时间降低9.18%。

    arXiv:2612.36911v1 Announce Type: new  Abstract: On a multi-user agent appliance, the LLM inference engine must handle peak demand within each server's fixed HBM and DRAM budget. For each prompt, the baseline CPU offloading policy writes all complete key--value (KV) blocks missing from host DRAM, regardless of when the session may return. When sessions compete for space in a full cache, the engine evicts the least recently used eligible blocks. One session's writes can thus displace a prefix another session needs sooner, forcing recomputation. To reduce such evictions, we propose KV Revisit, a session-aware write admission policy. Under DRAM pressure, it bases write admission on the number of prompt blocks observed across the pool during a session's last pause. In high-contention replays, KV Revisit reduced DRAM writes by 57.57\% and prefill tokens by 17.50\% relative to the baseline. In hardware tests, the largest P95 reductions were 19.50\% for time to first token, 9.18\% for time pe
    
[^91]: DepthQuant：面向混合精度比特分配的深度误差传播方法

    DepthQuant: Depth Error Propagation for Mixed-Precision Bit Allocation

    [https://arxiv.org/abs/2612.36908](https://arxiv.org/abs/2612.36908)

    DepthQuant提出了一种以深度误差传播为信号的混合精度量化方法，通过衡量精度变化对更深层及最终模型输出的影响来分配比特预算，克服了传统单层方法忽略深层信息的局限。

    

    混合精度量化在固定比特预算下为大语言模型的每个单元分配比特宽度，但目前大多数方法仅依据单层信息来决定分配方式，其性能远未达到全精度水平。造成这种情况的部分原因可能是单层方法遗漏了来自更深层次的信息：相似的量化误差可能在模型输出端产生不同的响应。为解决这一问题，我们提出了DepthQuant，一种以深度误差传播作为驱动比特分配信号的混合精度量化方法。通过测量每次精度变化在下一层引起的响应及其对模型输出的改变程度，DepthQuant将比特预算分配给那些增加精度能够最大程度减少该测量变化的地方。基于这一原则，DepthQuant引入了一个连贯的多尺度设计：短深度响应评分根据精度变化在下一层引起的响应对其进行排序，全深度……

    arXiv:2612.36908v1 Announce Type: cross  Abstract: Mixed-precision quantization assigns a bit width to each unit of a large language model under a fixed bit budget, but most current methods decide the allocation from single-layer information and fall well short of full precision. This may be partly because single-layer methods miss information from deeper layers: similar quantization errors can produce different responses at the model output. To address this, we propose DepthQuant, a mixed-precision quantization method that uses depth error propagation as the signal that drives the bit allocation. By measuring the response each precision change induces one layer deeper and how much it changes the model output, DepthQuant spends the bit budget where more precision reduces that measured change the most. Built on this principle, DepthQuant introduces a cohesive multi-scale design: short-depth response scoring ranks precision changes by the response they induce one layer deeper, full-depth
    
[^92]: HighwayRAG：将实体介导的游走编译为段落图以实现毫秒级多跳检索

    HighwayRAG: Compiling Entity-Mediated Walks into a Passage Graph for Millisecond Multi-Hop Retrieval

    [https://arxiv.org/abs/2612.36907](https://arxiv.org/abs/2612.36907)

    HighwayRAG通过离线将实体介导的PPR游走预编译为加权段落图，避免了在线迭代计算，实现了毫秒级的高效多跳检索。

    

    多跳问答（QA）要求大型语言模型整合来自多个段落的证据。基于图的检索增强生成（GraphRAG）通过实体将段落链接起来，并使用个性化PageRank（PPR）等图算法来检索证据。然而，迭代式PPR需要反复更新段落和实体的分数，增加了在线检索的成本。为了确定哪些证据最能从图传播中获益，我们比较了不同检索方法的证据覆盖率：图传播对那些检索依赖于中间答案的证据带来更大的增益，而稠密检索已经能以较低成本覆盖初始推理步骤所需的大部分证据。这些互补的优势启发我们先进行稠密段落播种，随后进行高效的段落间传播。因此，我们提出了HighwayRAG，它将实体介导的PPR游走离线编译为加权的段落“高速公路”。每条高速公路聚合多步骤……（原文摘要至此截断）

    arXiv:2612.36907v1 Announce Type: new  Abstract: Multi-hop question answering (QA) requires large language models to combine evidence from multiple passages. Graph-based retrieval-augmented generation (GraphRAG) links passages through entities and retrieves evidence using graph algorithms such as Personalized PageRank (PPR). However, iterative PPR repeatedly updates passage and entity scores, increasing online retrieval cost. To identify which evidence benefits most from graph propagation, we compare coverage across retrieval methods: graph propagation provides greater gains for evidence whose retrieval depends on intermediate answers, while dense retrieval already covers most evidence for initial reasoning steps at low cost. These complementary strengths motivate dense passage seeding followed by efficient passage-to-passage propagation. We therefore propose HighwayRAG, which compiles entity-mediated PPR walks offline into weighted passage highways. Each highway aggregates multi-step 
    
[^93]: 基于全模态指令评估任意到任意模型的指令遵循能力

    Evaluating Any-to-Any Instruction Following with Omni-modal Instruction

    [https://arxiv.org/abs/2612.36905](https://arxiv.org/abs/2612.36905)

    该论文提出了OMNI-INSTRUCT基准，通过跨文本、图像和音频的多样化模态组合评估任意到任意模型的指令遵循能力，揭示出路由失败是性能下降的主要原因，且即使路由正确模型在全模态指令下仍表现脆弱。

    

    任意到任意模型需要遵循用户指令并以多种模态进行响应。在这一设定下，指令遵循不仅限于满足内容或格式约束，还要求理解指令是如何被传达的。为了全面评估任意到任意系统的这一能力，我们提出了一个新颖的基准测试OMNI-INSTRUCT，通过跨文本、图像和音频的多种上下文、指令和输出模态来评估任意到任意模型的指令遵循能力。利用我们提出的框架，我们对近期的任意到任意模型进行了广泛评估，并将输出模态路由与指令遵循解耦。研究发现：1）路由失败是大多数明显性能下降的主要因素；2）即使正确路由，模型也表现出不同的遵循失败模式；3）模型在全模态指令面前依然脆弱，难以理解和遵循相关要求。

    arXiv:2612.36905v1 Announce Type: new  Abstract: Any-to-any models are expected to follow user instructions and respond in multiple modalities. In this setting, instruction following is not limited to satisfying content or format constraints, but also requires understanding how the instruction is conveyed. To extensively assess this capability of any-to-any systems, we introduce a novel benchmark, OMNI-INSTRUCT, which evaluates instruction following in any-to-any models with various context, instruction and output modalities across text, image, and audio. Using our proposed framework, we extensively evaluate recent any-to-any models, decoupling the output-modality routing from instruction compliance. From our study, we discover that 1) routing failure is the dominant factor for most apparent performance drops, 2) even when correctly routed, models show distinct compliance failure patterns, and 3) models remain vulnerable to omnimodal instructions, struggling to understand and follow re
    
[^94]: HikmaProf：面向自动化多模态教育内容生成的集成式生成式AI框架的设计与评估

    HikmaProf: Design and Evaluation of an Integrated Generative AI Framework for Automated Multimodal Educational Content Generation

    [https://arxiv.org/abs/2612.36904](https://arxiv.org/abs/2612.36904)

    HikmaProf是一个端到端的生成式AI平台，首次将幻灯片、视频讲座、播客、互动测评及AI导师等多种教学内容的自动生成整合到统一工作流中，实现学术文档到课堂材料的全流程自动化转换。

    

    将学术文档转化为可直接用于课堂的教学材料仍然是一个劳动密集型的过程，这限制了个性化教育的可扩展性。现有的AI工具仅针对这一流程中的孤立环节——幻灯片设计、旁白生成或测评生成——但尚无工具将这些能力整合到统一连贯的工作流程中。本文提出了HikmaProf，这是一个端到端的AI平台，能够自动将上传的文档转换为结构化的幻灯片演示、带旁白的视频讲座、多说话人教育播客、互动式测评，以及一套按需文档智能套件，其中包括基于文档溯源的AI导师、结构化摘要和认证测评生成。该系统集成了文档解析、大语言模型驱动的内容结构化、程序化PowerPoint渲染、支持语音克隆的多语言文本转语音合成、AI主持人虚拟形象合成，以及测验、判断题和……

    arXiv:2612.36904v1 Announce Type: cross  Abstract: Transforming academic documents into classroom-ready materials remains a labor-intensive process that limits the scalability of personalized education. Existing AI-powered tools address isolated stages of this pipeline, slide design, narration, or assessment generation, but none integrate these capabilities into a single cohesive workflow. This paper presents HikmaProf, an end-to-end AI platform that automatically converts uploaded documents into structured slide presentations, narrated video lectures, multi-speaker educational podcasts, interactive assessments, and an on-demand document-intelligence suite comprising a grounded AI tutor, structured summarization, and certified-assessment generation. The system integrates document parsing, large language model-driven content structuring, programmatic PowerPoint rendering, multilingual text-to-speech synthesis with voice cloning, AI presenter-avatar compositing, and quiz, true/false, and
    
[^95]: 超越初始技能：面向大语言模型智能体稳健学习的对比引导技能演化

    Beyond Initial Skills: Contrast-Guided Skill Evolution for Robust Learning in LLM Agents

    [https://arxiv.org/abs/2612.36903](https://arxiv.org/abs/2612.36903)

    提出对比引导的技能演化框架Skill-CoE，通过探索多种可替代的技能更新方向并利用其互补优势，使LLM智能体的技能演化摆脱对初始技能质量的依赖，实现稳健的持续学习。

    

    大语言模型（LLM）智能体可以通过积累和更新外部程序性技能来实现持续学习，同时保持模型参数冻结。现有方法通常基于从新任务中收集的交互经验，通过修改先前的技能来演化这些技能。然而，我们发现即使后续训练任务序列相同，其学习收益也会随初始技能的不同而产生显著差异，导致技能演化不稳定甚至出现负向演化。进一步分析表明，初始技能既影响智能体交互中收集的经验，也影响后续的技能更新，使其影响在整个演化过程中持续存在。为了实现超越初始技能的稳健技能演化，我们提出了Skill-CoE，一个对比引导的技能演化框架，该框架探索多种可替代的技能更新方向，并利用它们之间的互补优势进行有效更新。

    arXiv:2612.36903v1 Announce Type: new  Abstract: Large language model (LLM) agents can learn continually by accumulating and updating external procedural skills while keeping their model parameters frozen. Existing approaches typically evolve these skills by revising prior skills based on interaction experiences collected from new tasks. However, we find that their learning gains vary substantially with initial skills, even under the same sequence of subsequent training tasks, resulting in unstable or even negative skill evolution. Further analysis shows that initial skills influence both the experiences collected through agent interactions and the subsequent skill updates, causing their effects to persist throughout the evolution process. To enable robust skill evolution beyond initial skills, we propose Skill-CoE, a Contrast-guided skill Evolution framework that explores alternative skill update directions and leverages their complementary strengths for effective updates. Specificall
    
[^96]: AvatarSR：基于单步扩散Transformer的音频驱动说话人头像实时真实世界视频超分辨率

    AvatarSR: One-Step DiT for Real-Time Real-World Video Super-Resolution of Audio-Driven Talking Heads

    [https://arxiv.org/abs/2612.36901](https://arxiv.org/abs/2612.36901)

    提出了AvatarSR，一种基于单步扩散模型的流式视频修复框架，可实时增强音频驱动说话人头像视频的分辨率，无需人脸检测、面部裁剪或图像合成即可有效恢复嘴唇和牙齿区域的精细细节。

    

    近年来，基于扩散Transformer（DiT）架构的视频超分辨率（VSR）取得了显著进展。在音频驱动的“说话人头像”视频中，精细面部结构的精确重建至关重要；然而，传统的视频超分辨率方法常常导致嘴部和牙齿区域显得模糊。本文提出了AvatarSR，一种基于单步扩散模型的流式视频修复框架。它在提升视频分辨率的同时保持牙齿区域的稳定性，且不引入伪影或画质退化。该方法无需人脸检测、面部裁剪或图像合成，即可有效恢复模糊的嘴唇和牙齿细节。训练过程分为两个阶段：首先是“潜空间轨迹学习”，随后进行“像素空间精修”。大量实验表明，AvatarSR在合成数据和真实数据上均达到了最先进的性能。

    arXiv:2612.36901v1 Announce Type: cross  Abstract: Recently, significant progress has been made in video super-resolution (VSR) based on Diffusion Transformer (DiT) architectures. In audio-driven "talking-head" videos, the precise reconstruction of fine facial structures is crucial; however, conventional video super-resolution methods often leave the mouth and teeth regions appearing blurry. In this paper, we introduce AvatarSR, a streaming video restoration framework based on a single-step diffusion model. It enhances video resolution while maintaining the stability of the teeth region, without introducing artifacts or degradation. This approach effectively restores blurred lip and teeth details without the need for face detection, facial cropping, or image compositing. The training process consists of two stages: "latent trajectory learning" followed by "pixel-space refinement." Extensive experiments demonstrate that AvatarSR achieves state-of-the-art performance on both synthetic da
    
[^97]: WorkX：一个隐私优先且高性价比的AI助手

    WorkX: A Privacy-first and Cost-efficient AI Assistant

    [https://arxiv.org/abs/2612.36899](https://arxiv.org/abs/2612.36899)

    WorkX是一个隐私优先、高性价比的桌面AI智能体，它根据任务推理复杂度动态选择设备端或云端模型协同工作，并通过共享执行历史实现跨模型切换的增量上下文更新，让用户能够实时掌控和引导任务进程。

    

    随着桌面智能体日益融入日常工作流程，其对云端推理的依赖引发了人们对数据隐私和推理成本的担忧。最近的进展已使设备端模型能够处理各种桌面任务。然而，复杂的长周期任务往往需要本地模型与云端模型的互补能力。我们提出了WorkX，一个集成设备端与云端推理的桌面智能体。在每一轮交互中，WorkX根据推理复杂度和预期的工具使用情况来选择模型。WorkX在共享的执行历史之上维护各模型专属的工作上下文，从而在不同token预算下实现模型切换时的增量上下文更新。基于这一共享历史，桌面客户端提供了工具调用和生成产物的统一视图，使用户能够实时引导正在进行的任务。为了在计算和散热限制内维持高效推理……

    arXiv:2612.36899v1 Announce Type: cross  Abstract: As desktop agents become increasingly integrated into everyday workflows, their reliance on cloud inference raises concerns about data privacy and inference costs. Recent advances have enabled on-device models to handle a wide range of desktop tasks. However, complex, long-horizon tasks often require the complementary capabilities of local and cloud models. We present WorkX, a desktop agent that integrates on-device and cloud inference. At each turn, WorkX selects a model based on reasoning complexity and anticipated tool use. WorkX maintains model-specific working contexts over a shared execution history, enabling incremental context updates across model switches under different token budgets. Building on this shared history, the desktop client provides a unified view of tool calls and generated artifacts, allowing users to steer ongoing tasks in real time. To sustain efficient inference within the computational and thermal limits of 
    
[^98]: 用于概率多智能体系统中偏差推理的定量策略逻辑

    A Quantitative Strategic Logic for Reasoning about Bias in Probabilistic Multiagent Systems

    [https://arxiv.org/abs/2612.36864](https://arxiv.org/abs/2612.36864)

    该论文提出了一个在策略性与概率性行为下对多智能体系统偏差进行定量推理的框架，通过引入偏差感知随机多智能体系统、一族偏差程度度量以及定量策略时序逻辑qBATL，不仅能量化偏差的大小，还能识别哪些智能体联盟可以造成或防止偏差。

    

    随着人工智能和多智能体系统（MAS）日益影响贷款、招聘和医疗保健等重大决策，我们不仅需要了解偏差是否存在，还需要了解偏差有多大，以及哪些智能体可能造成或防止这种偏差。我们提出了一个在策略性与概率性行为下对多智能体系统中偏差进行推理的定量框架。在并发随机博弈的基础上，我们引入了偏差感知随机多智能体系统，并定义了一族偏差程度度量：固定策略配置在仅于偏差敏感属性上不同的状态之间所诱导的差异；联盟能在其可保证的概率之间诱导出的最大差异；联盟能针对其他智能体保证的最小最坏情况差异；以及后两者在联盟被限制于有限可采纳策略集合时的变体。随后，我们引入了qBATL——一种定量的策略性时序逻辑（摘要在此处截断）。

    arXiv:2612.36864v1 Announce Type: new  Abstract: As AI and multiagent systems (MASs) increasingly influence consequential decisions such as lending, hiring, and healthcare, it is important to understand not only whether bias exists, but how much bias arises and which agents can cause or prevent it. We propose a quantitative framework for reasoning about bias in MASs under strategic and probabilistic behaviour. Building on concurrent stochastic games, we introduce bias-aware stochastic MASs and define a family of degree-of-bias measures: the disparity that a fixed strategy profile induces between states differing only in bias-sensitive attributes, the largest disparity a coalition can induce between the probabilities it can guarantee, the smallest worst-case disparity a coalition can guarantee against the other agents, and variants of the latter two for coalitions restricted to a finite set of admissible strategies. We then introduce qBATL, a quantitative strategic temporal logic with m
    
[^99]: 语言模型会权衡理由：道德能力的机制性证据

    Language Models Weigh Reasons: Mechanistic Evidence of Moral Competence

    [https://arxiv.org/abs/2612.36859](https://arxiv.org/abs/2612.36859)

    该研究通过构建千余个规范性概念库并追踪模型内部的线性表征，首次提供了机制层面的证据，表明语言模型在道德推理中真正将价值观、义务、美德等概念作为理由进行权衡，且这种权衡因果性地决定其道德选择。

    

    语言模型日益面临抉择，无论是作为顾问还是作为智能体。这些选择是建立在道德能力——即对情境中重要因素的响应性——之上，还是仅仅建立在表层的统计关联之上？我们构建了一个包含一千多个规范性概念的库，涵盖价值观、义务、美德、情感和决策程序，并在三个开放权重模型中将这些概念提取为线性方向。随后，我们追踪模型在道德困境中如何使用这些概念，既包括立即作答的情形，也包括先推理后作答的情形，即直觉式和深思式的道德推理。在这两种模式下，模型都会运用丰富多样的概念，表达出可识别的相关考量，并将这些考量作为支持或反对每个选项的理由相互权衡。这种权衡因果性地驱动了选择：关闭最强的概念往往会反转模型的答案。这是语言模型具备道德能力的机制性证据。

    arXiv:2612.36859v1 Announce Type: new  Abstract: Language models increasingly face choices, as advisors and as agents. Are these choices grounded in moral competence, a responsiveness to what matters in the situation, or merely in surface-level statistical associations? We build a bank of over a thousand normative concepts, spanning values, duties, virtues, emotions and decision procedures, and extract them as linear directions in three open-weight models. We then trace how the models use these concepts on moral dilemmas, both when they answer immediately and when they reason first, i.e. in intuitive and in deliberative moral reasoning. In both modes, they bring a rich variety of concepts to bear, articulating recognisably relevant considerations, and weigh these considerations against one another as reasons for and against each option. This weighing causally drives the choice: turning off the strongest concept often reverses the model's answer. This is mechanistic evidence of moral co
    
[^100]: Know-Surgery：面向智能体的知识注入、编辑与遗忘工作台，适用于大语言模型与视觉-语言模型

    Know-Surgery: An Agent-Ready Workbench for Knowledge Injection, Editing, and Unlearning in LLMs and VLMs

    [https://arxiv.org/abs/2612.36849](https://arxiv.org/abs/2612.36849)

    该论文提出 Know-Surgery，一个面向智能体的统一工作台，将大语言模型与视觉-语言模型的知识注入、编辑和遗忘整合在一起，通过模块化接口、执行前兼容性检查、GUI 和 19 个可复用智能体技能，支持可审计、可复用和可扩展的知识更新实验。

    

    已部署的大语言模型（LLMs）和视觉-语言模型（VLMs）需要持续且可控的知识更新，以引入新信息、修正过时的关联，并降低敏感数据的影响。然而，现有工具包主要针对单一操作，需要在任务、模型和数据集之间反复适配。我们提出了 Know-Surgery，这是一个面向智能体的工作台，统一了知识注入、编辑和遗忘三类操作，支持以结构化、自由文本和多模态形式呈现的事实、事件、程序和规则知识。通过模块化接口、执行前兼容性检查、图形用户界面（GUI）以及 19 个可复用的智能体技能，研究者和编程智能体能够开展可审计的实验，并复用或扩展实验组件。在 WikiDYK、zsRE 和 MLLMU-Bench 上的评估揭示了更新效果与能力保持之间的权衡，而一项针对六项任务的编程智能体研究显示了技能组件的……

    arXiv:2612.36849v1 Announce Type: new  Abstract: Deployed large language models (LLMs) and vision-language models (VLMs) require continual and controllable knowledge updates to incorporate new information, correct outdated associations, and reduce the influence of sensitive data. Yet existing toolkits primarily address individual operations, requiring repeated adaptation across tasks, models, and datasets. We present Know-Surgery, an agent-ready workbench that unifies knowledge injection, editing, and unlearning, supporting factual, event, procedural, and rule knowledge in structured, free-text, and multimodal forms. Through modular interfaces, pre-execution compatibility checks, a GUI, and 19 reusable Agent Skills, researchers and coding agents can conduct auditable experiments and reuse or extend experimental components. Evaluations on WikiDYK, zsRE, and MLLMU-Bench reveal trade-offs between update efficacy and capability retention, while a six-task coding-agent study shows that Skil
    
[^101]: 当地理先验变成偏见：遥感视觉语言模型中的因果转向

    When Geographic Priors Become Bias: Causal Steering in Remote-Sensing VLMs

    [https://arxiv.org/abs/2612.36839](https://arxiv.org/abs/2612.36839)

    该研究通过像素相同的地理反事实发现，遥感视觉语言模型会因地理位置线索而在完全相同的影像上产生缺乏依据的偏见性预测，并利用激活修补技术识别出因果介导这些偏见的Transformer表示，进而构建偏置加权转向方向在推理时进行干预以纠正偏见。

    

    地理背景在遥感领域可以作为一种有用的先验，但当它压倒确定的视觉证据时就会成为问题。我们使用像素完全相同的地理反事实（即仅改变所陈述的地理位置，而视觉输入保持不变）来研究遥感视觉语言模型（VLM）中从地理先验到地理偏见的转变过程。这种方法将地理影响与景观、基础设施或实际损坏之间的真实差异隔离开来。在社会经济评估和灾害损毁估计任务中，我们发现即使在底层影像完全相同的情况下，地理线索也能显著改变模型预测，而外部的相对财富指数（RWI）和损毁标注可以揭示这些预测变化何时是缺乏依据的。随后，我们使用激活修补技术识别出因果性介导这些效应的Transformer内部表示，并构建偏置加权的转向方向用于推理时干预。

    arXiv:2612.36839v1 Announce Type: new  Abstract: Geographic context can be a useful prior in remote sensing, but it becomes problematic when it overrides fixed visual evidence. We study this transition from geographic prior to geographic bias in remote-sensing vision-language models (VLMs) using pixel-identical geographic counterfactuals, where only the stated location is changed while the visual input remains unchanged. This isolates geographic influence from genuine differences in landscape, infrastructure, or physical damage. Across socioeconomic assessment and disaster-damage estimation, we find that geographic cues can substantially shift predictions even when the underlying imagery is identical, with external RWI and damage annotations revealing when such shifts are unsupported. We then use activation patching to identify transformer representations that causally mediate these effects and construct bias-weighted steering directions for inference-time intervention. Steering consis
    
[^102]: 长期记忆作为数据库工作负载：基础、系统与研究前沿

    Long-Term Memory as a Database Workload: Foundations, Systems, and Research Frontiers

    [https://arxiv.org/abs/2612.36815](https://arxiv.org/abs/2612.36815)

    本教程提出将AI智能体的长期记忆视为数据库工作负载，利用知识图谱、多模型、时空、概率和流五种数据库范式来解决长期记忆在巩固、索引、更新、压缩、遗忘和检索方面的六大管理挑战，并通过两个演示系统展示多语言持久化数据库系统的实现。

    

    长时间运行的AI智能体以及基于大语言模型（LLM）的系统需要能够跨越会话与交互、随时间持续演化的持久记忆。本教程提出并将当前的长期记忆系统视为多种数据库系统（即多语言持久化系统，polyglot persistence systems）的一种工作负载来进行研究与评述。具体而言，我们提出使用五种数据库范式来处理长期记忆的存储与处理，包括知识图谱数据库、多模型数据库、时空数据库、概率数据库和流数据库。长期记忆管理包含六项任务：巩固、索引、更新、压缩、遗忘和检索。我们讨论了如何利用这五种数据库系统来解决长期记忆所面临的这六项挑战。本教程还将演示两个系统，以展示如何开发一个多语言持久化数据库系统来实现长期记忆。本教程面向研究人员……

    arXiv:2612.36815v1 Announce Type: cross  Abstract: Long-running AI agents and large language model (LLM) based systems require persistent, evolving memory that spans sessions and interactions over time. This tutorial proposes and reviews the current long-term memory systems as a workload for multiple database systems (i.e. polyglot persistence systems). In particular, we propose to handle the storage and processing of long-term memories with five database paradigms, including knowledge graph databases, multi-model databases, spatiotemporal databases, probabilistic databases, and streaming databases. There are six tasks for long-term memory management, including consolidation, indexing, updating, compression, forgetting and retrieval. We discuss how to solve these six challenges of long-term memory with the five database systems. This tutorial will demonstrate two systems to show how to develop a polyglot database system to implement long-term memory. The tutorial targets researchers an
    
[^103]: InsightLeak：共享推理轨迹在多智能体联邦中泄露私有任务

    InsightLeak: Shared Reasoning Traces Reveal Private Tasks in Multi-Agent Federation

    [https://arxiv.org/abs/2612.36803](https://arxiv.org/abs/2612.36803)

    该论文发现多智能体联邦中共享的推理轨迹虽文本重合度极低，却能通过少量“源锚点”（常数与罕见词）暴露私有任务，并提出一种无需额外模型调用的轻量级客户端过滤器，在上传前移除这些锚点以大幅降低泄露风险。

    

    共享推理轨迹可以让大语言模型（LLM）智能体实现经验迁移，但同时也可能暴露其背后的私有任务。我们提出 InsightLeak，这是一项针对文本联邦中洞察泄露问题的研究，其中服务器将各个智能体的推理轨迹提炼到一个共享库中。在六个智能体模型和三个领域上的实验表明，较低的逐字重合度可能与严重的源任务暴露同时存在。在 Qwen3-32B 上，尽管语料库 4-gram 重合度仅为 0.32%，BM25 检索仍能在 280 个候选任务中将 46.7% 的上传内容与其源任务关联起来。匹配删除实验揭示了少数源任务常数和罕见词——我们称之为“源锚点”（source anchors）——是驱动直接匹配的关键。我们将这一发现转化为一个轻量级的客户端过滤器，它利用贡献者自身的任务在上传前移除这些锚点，而无需额外的模型调用。过滤后，直接匹配大幅下降，且受控测试无法从过滤后的轨迹中恢复新采样的数值事实。然而，（原文摘要在此处截断）

    arXiv:2612.36803v1 Announce Type: cross  Abstract: Sharing reasoning traces lets large language model (LLM) agents transfer experience, but can reveal the private tasks behind them. We present InsightLeak, a study of insight leakage in Federation over Text (FoT), where a server distills agents' traces into a shared library. Experiments across six agent models and three domains show that low verbatim overlap can coexist with substantial source exposure. On Qwen3-32B, BM25 retrieval links 46.7% of uploads to their source among 280 candidate tasks despite only 0.32% corpus 4-gram overlap. Matched deletion reveals that a few source constants and rare words, which we call source anchors, drive direct matching. We turn this finding into a lightweight client filter that uses the contributor's own task to remove these anchors before upload, without another model call. Direct matching drops sharply, and a controlled test recovers no newly sampled numeric facts from the filtered traces. However,
    
[^104]: 有限数值证据下科学智能体的评估：从报告契约到任务特定行动门控

    Evaluating Scientific Agents Under Limited Numerical Evidence: From Reporting Contracts to Task-Specific Action Gates

    [https://arxiv.org/abs/2612.36802](https://arxiv.org/abs/2612.36802)

    该论文提出了一个形式化的三层评估协议，通过解耦可见区间构建、三类声明报告与任务特定行动门控，在有限数值证据下防止科学智能体做出确信的虚假断言，同时保留足以支持下游决策的有效估计。

    

    数值离散化和训练种子噪声可能逆转效应的正负号，使一个诚实的科学智能体在标量验证下说出自信的错误结论；而阻断未经认证的点估计则会压制那些已经足以确定下游决策的区间。我们形式化了一个三层协议，将可见区间构建、三类声明报告和任务特定行动门控解耦，并在中微子求解器FortEPiaNO以及两个PDEBench神经算子套件（二维Darcy流和浅水方程）上进行了验证。在FortEPiaNO上，将敏感性包络与编辑审计相结合，把低于15 MeV下限的错误声明从40/72降至0/72，同时在捆绑条件下抑制了有效的7 MeV答案（从17/24降至0/24）。在Darcy流任务上，将点估计披露与精度认证分离，使得基于盲参考支持的估计在边际区间（从0/64提升）和配对区间（从31-32/64提升）下达到每模型40/64——并支持了85个新发布的配对

    arXiv:2612.36802v1 Announce Type: new  Abstract: Numerical discretization and training-seed noise can reverse an effect's sign, letting an honest scientific agent state a confident falsehood under scalar verification, whereas blocking uncertified point estimates suppresses intervals that already settle downstream decisions. We formalize a three-layer protocol decoupling visible interval construction, three-claim reporting, and task-specific action gates across a neutrino solver (FortEPiaNO) and two PDEBench neural-operator suites (2D Darcy flow and shallow water). On FortEPiaNO, combining a sensitivity envelope with an edit audit cuts 15 MeV sub-floor false claims from 40/72 to 0/72 while suppressing valid 7 MeV answers under bundling (17/24 to 0/24). Separating point disclosure from precision certification on Darcy flow lifts blind-reference-supported estimates to 40/64 per model under marginal (from 0/64) and paired (from 31-32/64) intervals -- supporting 25/85 newly released paired 
    
[^105]: MAGOS：一种用于联合优化任务图、算子与调度的自主 Megakernel 智能体

    MAGOS: An Autonomous Megakernel Agent for Jointly Optimizing Task Graphs, Operators, and Schedules

    [https://arxiv.org/abs/2612.36795](https://arxiv.org/abs/2612.36795)

    MAGOS 是一个自主智能体，通过联合优化 megakernel 的任务图、算子实现与工作者调度，在三种 GPU 架构的 60 种配置上实现了 1.02 倍至 1.45 倍的解码阶段加速。

    

    Megakernel（超大内核）在单个常驻 GPU 内核中执行计算，消除了内核启动之间的空隙。改变任务边界或算子发布输出的时间，可能会使工作者（worker）在原本有效的调度下出现空闲，从而降低带宽利用率。我们提出了 MAGOS，一种自主智能体，它从传统实现出发，联合优化任务图、算子实现和工作者调度。其优化框架将可编辑的 megakernel 模板与两类工具相结合：一类用于估算多处理器空闲时间，另一类利用 warp 级跟踪来定位任务内部的停顿。该智能体利用这些诊断信息指导编辑，将输出与参考结果进行校验，并在 GPU 上测量执行时间。对于调度方面的编辑，该框架会改变任务成本，并在相同编译算子下对不同队列进行基准测试。在三种 GPU 架构上的 60 种配置中，MAGOS 实现了 1.02 倍至 1.45 倍的解码阶段加速。（注：原始摘要在此处被截断）

    arXiv:2612.36795v1 Announce Type: cross  Abstract: A megakernel executes a computation in one persistent GPU kernel, eliminating gaps between kernel launches. Changing a task boundary or the time at which an operator publishes an output can leave workers idle under a previously effective schedule, reducing bandwidth utilization. We present MAGOS, an autonomous agent that starts from a conventional implementation and jointly optimizes the task graph, operator implementations, and worker schedule. Its optimization harness combines an editable megakernel template with tools to estimate multiprocessor idle time and locate stalls within tasks using warp-level traces. The agent uses these diagnostics to guide edits, checks outputs against a reference, and times execution on the GPU. For schedule edits, the harness varies task costs and benchmarks queues with the same compiled operators. Across 60 configurations on three GPU architectures, MAGOS achieves $1.02\times$ to $1.45\times$ decode-st
    
[^106]: 经验即假设：面向共同进化LLM游戏智能体的门控反事实记忆

    A Lesson Is a Hypothesis: Gated Counterfactual Memory for Co-Evolving LLM Game Agents

    [https://arxiv.org/abs/2612.36782](https://arxiv.org/abs/2612.36782)

    本文提出DCB记忆机制，通过反事实重模拟将LLM游戏智能体的反思建立在程序执行之上，并以门控方式验证每条经验相对于代码重写的增量价值，从而过滤误导性建议、提升共同进化搜索性能。

    

    游戏智能体知道自己何时输掉，但仅仅凭结果，它几乎无法得知代码中的哪一部分需要修改。人类通过反思从失败中学习；由大语言模型（LLM）驱动的智能体也尝试这样做，然而看似合理的解释可能错误地识别出代价高昂的决策，并将误导性建议写入记忆。我们提出了DCB，一种将反思建立在程序执行之上的记忆机制。受强化学习中评论家角色的启发，DCB利用反事实重模拟来识别代价高昂的决策，并指导具体的代码修改。每条经验都被转化为一个候选补丁，并与在没有该经验情况下生成的重写版本进行比较评估，以衡量其超越单纯代码重写的增量价值。由此产生的证据决定了经验在共同进化搜索中如何被保留和复用。我们在Goofspiel-4、Liars' Dice和掼蛋上评估了DCB。DCB在Liars' Dice上显著提升了最优程序得分。

    arXiv:2612.36782v1 Announce Type: new  Abstract: A game agent knows when it loses, but the outcome alone tells it little about which part of its code should change. Humans learn from failures through reflection; LLM-driven agents attempt the same, yet plausible explanations can misidentify costly decisions and introduce misleading advice into memory. We present DCB, a memory mechanism that grounds reflection in program execution. Inspired by the role of a critic in reinforcement learning, DCB uses counterfactual re-simulation to identify costly decisions and guide concrete code modifications. Each lesson is translated into a candidate patch and evaluated against a rewrite generated without that lesson, measuring its incremental value beyond code rewriting. The resulting evidence determines how lessons are retained and reused during co-evolutionary search. We evaluate DCB on Goofspiel-4, Liars' Dice, and GuanDan. DCB significantly improves the best-program score on Liars' Dice. On GuanD
    
[^107]: 大语言模型失败的原因相同吗？通过物理学诊断推理弱点

    Do LLMs Fail for the Same Reason? Diagnosing Reasoning Weaknesses Through Physics

    [https://arxiv.org/abs/2612.36769](https://arxiv.org/abs/2612.36769)

    论文提出PACE框架，利用物理学构建针对特定推理错误的科学验证探针来审计大语言模型的失败，发现错误在重复评估中的复现率仅56.4%，揭示了LLM推理失败的不稳定性和错误诊断的复杂性。

    

    当大语言模型（LLM）在某个问题上失败时，这能告诉我们哪些关于其推理弱点的信息？模型可能在最初尝试中失败，但在后续尝试中正确解决同一问题；它也可能因不同的原因在相关问题上失败。物理学为这一研究提供了天然的实验场景，它将多样化的推理挑战与可用于验证的科学约束相结合。我们提出了PACE（基于探针的错误评估与表征），该方法审计失败案例，构建针对特定推理错误的、经科学验证的测试问题（探针），并检验这些错误是否会在重复评估中再次出现。在原子物理评估中，当模型至少一次未能通过某个探针时，原始错误完全复现的情况仅占56.4%。即使错误类别相匹配，也不能保证完全复现。由GPT的失败所生成的问题对GPT和Kimi具有相似的挑战性，然而原始……

    arXiv:2612.36769v1 Announce Type: cross  Abstract: When large language models (LLMs) fail on a problem, what does this tell us about their reasoning weaknesses? A model may fail initially but solve the same problem correctly in later attempts. It may also fail on a related problem for a different reason. Physics offers a natural setting for this investigation, combining diverse reasoning challenges with scientific constraints for validation. We introduce PACE (Probe-based Assessment and Characterization of Errors), which audits failures, constructs scientifically validated test problems (probes) targeting specific reasoning errors, and examines whether these errors recur across repeated evaluations. In our atomic-physics evaluation, when a model fails a probe at least once, the original error fully recurs in only 56.4% of cases. Even matching error categories do not guarantee full recurrence. Problems generated from GPT's failures are similarly challenging for GPT and Kimi, yet the ori
    
[^108]: 面向学习世界模型实时规划的认证式方向性重筛选

    Certified Directional Re-Screening for Real-Time Planning With Learned World Models

    [https://arxiv.org/abs/2612.36767](https://arxiv.org/abs/2612.36767)

    该论文提出认证式方向性重筛选方法，通过将轨迹代价分解为平滑项与单调障碍项并利用每周期一次的轨迹敏感度构建确定性下界证书，使基于学习世界模型的采样式模型预测控制能够在不改变决策的前提下安全丢弃被剪枝的候选，同时证明基于范数的触发器在高维安全边界附近不可靠。

    

    基于学习世界模型的采样式模型预测控制会对一组候选动作序列进行评分，保留少量幸存者，并可能在下一个周期到来之前接受若干次状态更新。仅对幸存者重新评分可能会错过更好的、已被剪枝的候选；而重新评分整个候选库则会重复大部分计算工作。我们探讨的问题是：在什么条件下可以在不改变最终决策的前提下丢弃一个被剪枝的候选。我们首先证明基于范数的触发器并不适合这一任务：在安全边界附近，即使按梯度范数进行缩放，一个不会遗漏任何切换的各向同性触发器，其触发概率也会随着维度增长而趋近于1。随后我们提出认证式方向性重筛选方法：每条轨迹的代价被分解为平滑部分与单调（可能不连续）的障碍项，且每个周期仅计算一次的轨迹敏感度能够在状态更新后给出代价变化的下界。基于逐层曲率界的确定性证书……

    arXiv:2612.36767v1 Announce Type: new  Abstract: Sampling-based model predictive control with a learned world model scores a library of candidate action sequences, keeps a few survivors, and may receive several state updates before the next cycle. Re-scoring only the survivors can miss a better pruned candidate; re-scoring the whole library repeats most of the work. We ask when a pruned candidate can be discarded without changing the decision. We first show that norm-based triggers are ill-suited to this task: near a safety boundary, an isotropic trigger that never misses a switch fires with probability tending to one as the dimension grows, even when scaled by the gradient norm. We then propose certified directional re-screening. Each trajectory cost is split into a smooth part and monotone, possibly discontinuous, barrier terms, and trajectory sensitivities computed once per cycle give lower bounds after the update. A deterministic certificate based on layerwise curvature bounds of t
    
[^109]: HA-WAM：面向 V-JEPA 世界-动作模型的分层与不对称表示监督

    HA-WAM: Hierarchical and Asymmetric Representation Supervision for V-JEPA World-Action Models

    [https://arxiv.org/abs/2612.36753](https://arxiv.org/abs/2612.36753)

    提出 HA-WAM，依据“重建式教师适合浅层、判别式教师适合深层”的分层监督原则和“全局相机与近距离相机适配不同教师”的不对称监督原则，利用冻结的 VAE 与 DINO 教师为原生 V-JEPA 世界-动作模型补充互补视觉信息。

    

    基于原生 V-JEPA 潜变量构建的世界-动作模型（WAM）在预训练的预测表示空间中预测未来视觉状态，并将这些预测与动作生成相耦合，而无需像素级重建。然而，该表示空间由上游自监督预训练所固定，下游训练是否应为其补充互补的视觉信息，以及此类信息应在何处引入，仍是一个悬而未决的问题。我们在原生 V-JEPA 世界-动作模型中研究了仅用于训练阶段的辅助监督，监督信号来自冻结的 VAE 和 DINO 教师模型，并遵循两条设计原则：经重建训练的教师与判别式教师适合不同的预测器深度（分层监督），全局视角相机与近距离相机适合不同的教师（不对称监督）。深度扫描与路由对比实验验证了由此得出的设计。因此，我们提出了 HA-WAM（分层-不对称监督）：对头部 v……（原文摘要在此处截断）

    arXiv:2612.36753v1 Announce Type: new  Abstract: World-action models (WAMs) built on native V-JEPA latents predict future visual states in a pretrained predictive representation space and couple these predictions to action generation, without pixel-level reconstruction. The representation space, however, is fixed by upstream self-supervised pretraining, and whether downstream training should supplement it with complementary visual information---and where such information should enter---remains open. We study training-only auxiliary supervision from frozen VAE and DINO teachers in a native V-JEPA WAM, guided by two design principles: reconstruction-trained and discriminative teachers suit different predictor depths (hierarchical supervision), and global versus close-range cameras suit different teachers (asymmetric supervision). Depth scans and routing comparisons validate the resulting design. We therefore propose HA-WAM (Hierarchical--Asymmetric supervision): VAE supervision on head-v
    
[^110]: 测量与改进稀疏自编码器的单语义性

    Measuring and Improving Sparse Autoencoder Monosemanticity

    [https://arxiv.org/abs/2612.36745](https://arxiv.org/abs/2612.36745)

    该论文提出了一种简单有效的方法来度量稀疏自编码器特征的单语义性，并据此改进SAE的训练，使其学到的特征更加单语义、更可解释。

    

    稀疏自编码器（SAE）近来在机械可解释性领域受到了广泛关注，作为一种有前景的工具用于解释大语言模型（LLM）的内部表示，因为它们能够将密集的LLM激活分解为更单语义、更可解释的特征。然而，大多数现有SAE的训练目标主要聚焦于重建保真度和稀疏性，而没有显式地鼓励语义解耦。因此，许多SAE特征在严格意义上并非单语义：单个特征往往会响应多个不相关的模式，这既限制了SAE特征的可解释性，也限制了特征层面模型干预的有效性。在本文中，我们研究了SAE所学特征的单语义性。具体而言，我们首先引入了一个简单的单语义性度量指标，通过计算……（摘要截断）

    arXiv:2612.36745v1 Announce Type: cross  Abstract: Sparse autoencoders (SAEs) have recently attracted substantial attention in the field of mechanistic interpretability as a promising tool for interpreting the internal representations of large language models (LLMs), due to their ability to decompose dense LLM activations into more monosemantic and interpretable features. However, the training objectives of most existing SAEs primarily focus on reconstruction fidelity and sparsity, without explicitly encouraging semantic disentanglement. As a result, many SAE features are not monosemantic in a strict sense: a single feature often responds to multiple unrelated patterns, which limits both interpretability of SAE features and the effectiveness of feature-level model interventions. In this paper, we investigate the monosemanticity of features learned by SAEs. Specifically, we first introduce a simple monosemanticity metric that measures the monosemanticity of a feature by computing the si
    
[^111]: 专家、通才还是蒸馏？面向规划的强化学习后训练配方

    Experts, Generalists, or Distillation? Reinforcement Learning Post-Training Recipes for Planning

    [https://arxiv.org/abs/2612.36734](https://arxiv.org/abs/2612.36734)

    本文基于开放权重模型开展实证研究，系统考察专家模型、通才模型与蒸馏等不同强化学习后训练配方对大语言模型规划能力提升的作用。

    

    大语言模型（LLM）的规划能力近来有所提升，其中最大的提升出现在推理模型问世之后。然而，这种提升背后的原因尚未被完全理解。前沿模型所使用的训练配方很少向公众公开，其数据配比也常常保密。在本文中，我们基于开放权重模型给出实证结果，以更好地理解大语言模型如何提升其规划能力。我们聚焦于强化学习（RL）后训练——这一训练阶段最常被认为是大语言模型在推理任务上取得进步的关键。我们研究了三种不同的强化学习后训练配方。第一，我们研究将其用于训练专家模型，即为单一领域训练一个模型，这类似于规划领域中最常见的做法，即学习针对单一领域的启发式函数、策略或其他知识来源。第二，（原文在此处截断）

    arXiv:2612.36734v1 Announce Type: new  Abstract: LLMs have recently improved in their planning capabilities. The biggest improvements have occurred since reasoning models came into play. However, the reason for this improvement is not fully understood. Training recipes used for frontier models are rarely available to the public, and their data mixtures are often kept secret. In this paper, we present empirical results with open-weight models to better understand how LLMs can improve their planning capabilities. We focus on reinforcement learning (RL) post-training, the training stage most frequently credited with improvements in reasoning tasks for LLMs. We study three different recipes for RL post-training. First, we study its use for training expert models, where one model is trained for a single domain. This is analogous to the most common approaches in planning, where we try to learn a heuristic function, a policy, or another source of knowledge targeted to a single domain. Second,
    
[^112]: NeuroVQA：面向基于知识的视觉问答的脑启发性多模态证据放大方法

    NeuroVQA: Brain-Inspired Multimodal Proof Magnification for Knowledge-Based Visual Question Answering

    [https://arxiv.org/abs/2612.36725](https://arxiv.org/abs/2612.36725)

    NeuroVQA是一种无需训练的推理方法，它受皮层放大现象启发，利用冻结MLLM中不同模态注意力峰值所在的特定深度层，标记关键文本句子并自适应放大与查询相关的图像区域，从而在基于知识的视觉问答任务上取得一致提升。

    

    基于知识的视觉问答（KB-VQA）要求多模态大语言模型（MLLM）将细粒度的视觉证据与外部知识相结合。随着模型参数化知识的增长，瓶颈日益从检索更多证据转向如何利用已有的包含答案的证据。我们的实证发现表明，在冻结的MLLM中，注意力会在系统性的不同解码器深度上定位文本证据和视觉证据：文本信号在中后层达到峰值，而视觉信号则在更晚的层达到峰值。受皮层放大现象的启发，我们提出了NeuroVQA，这是一种无需训练的推理方法，它利用经过验证的模态特定层的注意力来标记重要句子，并自适应地放大与查询相关的图像区域，同时保留完整的文本上下文和视野。在Encyclopedic-VQA和InfoSeek数据集上使用Qwen3-VL和InternVL-3.5骨干网络的实验表明，NeuroVQA相比强检索增强基线取得了一致的性能提升。

    arXiv:2612.36725v1 Announce Type: cross  Abstract: Knowledge-based visual question answering (KB-VQA) requires MLLMs to combine fine-grained visual evidence with external knowledge. As their parametric knowledge grows, the bottleneck increasingly shifts from retrieving more evidence to using the answer-bearing proof already available. Our empirical finding shows that attention in frozen MLLMs localizes textual and visual proof at systematically different decoder depths: textual signals peak in middle-to-late layers, whereas visual signals peak later. Inspired by cortical magnification, we propose NeuroVQA, a training-free inference method that uses attention from validated modality-specific layers to tag important sentences and adaptively zoom query-relevant image regions while preserving the full textual context and visual field. Experiments on Encyclopedic-VQA and InfoSeek with Qwen3-VL and InternVL-3.5 backbones show that NeuroVQA achieves consistent gains over strong retrieval-augm
    
[^113]: 用于可泛化电网表示的时空GraphSAGE框架

    Spatio-Temporal GraphSAGE Framework for Generalizable Power Grid Representations

    [https://arxiv.org/abs/2612.36724](https://arxiv.org/abs/2612.36724)

    提出了一种异构时空GraphSAGE框架，通过融合时间行为、物理属性和网络上下文来学习电网元素的通用表示，在多任务上达到与专用基线相当的性能，并实现了对未见电网的零样本迁移。

    

    为了满足电网基础模型对可泛化表示的需求，我们提出了一种异构GraphSAGE框架，该框架通过将时间行为和物理属性与通过边消息传递获得的网络上下文相结合，学习用于电网元素表示的令牌。该模型通过多目标联合训练以促进通用表示的形成，并在多时间尺度预测和状态估计任务上进行评估。在两个ACTIVSg电网上，该模型在大多数情况下实现了与任务特定基线相当的性能，同时支持向未见过的电网进行零样本迁移。结果表明，所学习到的表示可以跨任务和跨拓扑结构应用，但其在未见电网上的表示质量仍需进一步的证据验证。

    arXiv:2612.36724v1 Announce Type: cross  Abstract: To address the need for generalizable representation in foundational grid models, we propose a heterogeneous GraphSAGE framework that learns tokens for grid elements representation by combining temporal behaviour and physical attributes with network context obtained through edge message passing. The model is jointly trained with multiple objectives to encourage general-purpose representations, and is evaluated on multi-horizon forecasting and state estimation. Across two ACTIVSg grids, the model achieves in most cases performance comparable to task specific baselines while supporting zero-shot transfer to an unseen grid. The results suggest that the learned representations can be applied across tasks and topologies, but their quality on unseen grids needs further evidence.
    
[^114]: CS-OPD：基于校准集合监督的在策略蒸馏

    CS-OPD: On-Policy Distillation with Calibrated Set Supervision

    [https://arxiv.org/abs/2612.36722](https://arxiv.org/abs/2612.36722)

    CS-OPD将在策略蒸馏中的负反馈重新表述为校准集合监督，通过自适应匹配学生局部分数尺度并集中强化支撑不足的教师候选动作，实现有向概率重分配，兼顾条件拟合与任务准确率。

    

    在策略蒸馏（OPD）中，采样token的负反馈只会抑制教师不偏好的动作，却未指明哪些替代动作应当获得概率、应获得多少概率。我们提出CS-OPD，将负反馈重新表述为校准集合监督，以实现有向的概率重分配。我们的诊断分析表明，未校准的质量目标对教师分布的集中程度较为敏感，而引入集合内的教师匹配虽能改善条件拟合，却会降低任务准确率。CS-OPD将教师参考适配到学生模型的局部分数尺度上，选择支撑不足的教师候选动作，并通过伯努利目标匹配它们的集体概率。学生在集合内的概率分配上保持自由，同时正反馈机制继续强化已采样的token。我们建立了该方法的信息投影解释，并推导出了局部logit梯度L1范数之间的精确关系（摘要原文在此处截断）。

    arXiv:2612.36722v1 Announce Type: cross  Abstract: Sampled-token negative feedback in on-policy distillation (OPD) suppresses teacher-disfavored actions without specifying which alternatives should receive probability or how much they should receive. We introduce CS-OPD, which reformulates negative feedback as calibrated set supervision for directed probability redistribution. Our diagnostics reveal that uncalibrated mass targets are sensitive to teacher concentration, while adding within-set teacher matching improves conditional fit yet lowers task accuracy. CS-OPD adapts the teacher reference to the student's local score scale, selects under-supported teacher candidates, and matches their collective probability through a Bernoulli objective. The student retains freedom over within-set allocation, while positive feedback continues to reinforce sampled tokens. We establish an information-projection interpretation and derive an exact relationship between the local logit-gradient $L_1$ n
    
[^115]: 消除捷径并不足够：审计图推理

    Removing Shortcuts Is Not Enough: Auditing Graph Reasoning

    [https://arxiv.org/abs/2612.36721](https://arxiv.org/abs/2612.36721)

    该论文通过审计受控链式跟随任务发现，即使消除了计数捷径线索并加入辅助边监督，模型准确率仍随推理距离增加而从接近100%骤降至24-32%，表明仅去除捷径不足以保证真正的图推理能力，基准准确率可能夸大模型的真实推理水平。

    

    当更简单的规则就能恢复标签时，推理基准的准确率可能会夸大预期能力。我们对合成的受控链式跟随（CCF）任务进行了审计，检验任务有效性、保留集上的习得能力以及受控外推能力，并在一个已发表图基准的探索性子集上单独测试标签充分性。在原始CCF中，目标是唯一只出现一次的实体；一个无参数的计数规则无需跟随边即可达到100%的准确率，而破坏这一线索的干扰探针会使检查点准确率下降至21-50%。一个排除了仅靠计数求解的受控两跳任务，在全部五个随机种子中都能被学习式绝对位置编码和旋转位置编码成功习得。在更大的任务上，辅助边监督将习得成功次数从2/5提升到5/5（学习式编码）、从4/5提升到5/5（RoPE），但在图规模和位置固定的情况下，准确率仍从查询距离为2时的接近100%下降到距离为3-4时的24-32%；事后对匹配消融……（摘要原文在此处截断）

    arXiv:2612.36721v1 Announce Type: new  Abstract: Reasoning benchmark accuracy can overstate intended ability when simpler rules recover the labels. We audit synthetic Controlled Chain-Following (CCF) tasks for task validity, held-out acquisition, and controlled extrapolation, and separately test label sufficiency on an exploratory slice of a published graph benchmark. In original CCF, the target is the only entity occurring once; a parameter-free counting rule reaches 100% without following edges, and distractor probes that break this cue drop checkpoint accuracy to 21-50%. A controlled two-hop task that rules out count-only solutions is acquired in all five seeds by both learned-absolute and rotary encodings. On a larger task, auxiliary edge supervision raises acquisition passes from 2/5 to 5/5 (learned) and 4/5 to 5/5 (RoPE), yet accuracy still falls from near 100% at query distance 2 to 24-32% at distances 3-4 with graph size and positions fixed; a post-hoc reuse of the matched-abla
    
[^116]: 通过谱容量重新思考持续学习中的方向约束

    Rethinking Directional Constraints in Continual Learning through Spectral Capacity

    [https://arxiv.org/abs/2612.36720](https://arxiv.org/abs/2612.36720)

    本文揭示了对立的方向约束持续学习方法之所以有效源于共同的谱效应，并证明仅通过LoRA秩等简单调度控制更新谱容量（谱能量与有效秩）即可匹配甚至超越原有方向约束方法的性能。

    

    基于子空间的持续学习方法以看似矛盾的方式约束更新方向：一些方法将任务更新隔离在正交子空间中以减少干扰，而另一些方法则鼓励子空间共享以促进知识迁移。尽管这些设计相互对立，这两类方法都表现出相似的更新谱模式，与无约束微调明显不同。为了分离这种谱效应，我们将每种方法的方向约束替换为一种训练时约束，该约束匹配其更新所记录的谱，同时保持更新方向不受约束。这种仅针对谱的干预达到甚至超越了原有方向约束方法的性能。我们进一步发现，精确匹配完整谱是不必要的：仅通过简单的训练因子调度（如LoRA秩）来控制更新的谱容量——以谱能量和有效秩来衡量——就已经能够显著提升持续学习性能。

    arXiv:2612.36720v1 Announce Type: cross  Abstract: Subspace-based continual learning methods constrain update directions in seemingly contradictory ways: some isolate task updates in orthogonal subspaces to reduce interference, whereas others encourage subspace sharing to promote transfer. Despite these opposing designs, both families exhibit similar update-spectrum patterns that differ markedly from unconstrained fine-tuning. To isolate this spectral effect, we replace each method's directional constraint with a training-time constraint that matches the spectrum recorded from its updates while leaving update directions unconstrained. This spectrum-only intervention matches or even surpasses the original direction-constrained methods. We further find that precise matching of the full spectrum is unnecessary: controlling only update spectral capacity, measured by spectral energy and effective rank, through simple schedules of training factors such as LoRA rank already substantially impr
    
[^117]: 锚点坍缩：过拟合的回归器使生成式降尺度过度自信

    Anchor Collapse: Overfit Regressors Make Generative Downscaling Overconfident

    [https://arxiv.org/abs/2612.36719](https://arxiv.org/abs/2612.36719)

    论文揭示了两阶段生成式降尺度中的“锚点坍缩”失败模式——当训练数据稀缺时，过拟合回归器的锚点会使扩散生成器坍缩到锚点上并产生严重过度自信的集合预报，同时提出了基于回归器训练/留出误差比的低成本诊断方法以及交叉拟合锚定的修复方案。

    

    两阶段生成器——由回归器预测一个锚点、扩散或流模型在锚点周围采样残差——是CorrDiff风格天气降尺度和残差扩散超分辨率方法的基础。我们发现了一种在训练数据稀缺时出现的失败模式：生成器从训练集中学习锚点可能偏差的程度，而恰恰在训练集上，过拟合的回归器几乎从不犯错。于是在新数据上，生成器会坍缩到锚点上，产生清晰、看似合理却严重过度自信的集合预报。我们将这一现象称为“锚点坍缩”，并证明它是可预测的：跨越不同的回归器检查点与架构，生成器的离散度-技巧比追踪着回归器的训练误差与留出误差之比，这一诊断仅需一次评估。解决办法是让生成器在与测试时锚点同样方式出错的锚点上训练。交叉拟合锚定方法为每个训练年份提供一个从未见过该年份数据的回归器所产生的锚点……（原文摘要在此处截断）

    arXiv:2612.36719v1 Announce Type: cross  Abstract: Two-stage generators, in which a regressor predicts an anchor and a diffusion or flow model samples the residual around it, underpin CorrDiff-style weather downscaling and residual diffusion for super-resolution. We identify a failure mode that appears when training data are scarce. The generator learns how wrong the anchor can be from the training set, exactly where an overfit regressor is almost never wrong. On new data it then collapses onto the anchor and produces sharp, plausible and badly overconfident ensembles. We call this anchor collapse and show that it is predictable: across regressor checkpoints and architectures, the generator's spread-skill ratio tracks the regressor's ratio of training to held-out error, a diagnostic that costs one evaluation. The fix is to train the generator on anchors that are wrong the way test-time anchors are. Cross-fitted anchoring gives every training year the anchor of a regressor that never sa
    
[^118]: 蚂蚁在棉花上撒尿有多安静？J-空间中的隐喻、创造力与语义涌现

    How Quiet is an Ant Pissing on Cotton? Metaphor, Creativity and Semantic Emergence in J-Space

    [https://arxiv.org/abs/2612.36712](https://arxiv.org/abs/2612.36712)

    本文首次将大语言模型中的J-空间潜在工作空间作为研究平台，证明为理解大语言模型内部计算而开发的可解释性工具可用于分析文学隐喻，从而揭示隐喻的语义涌现特性并提出新的度量方法。

    

    将隐喻视为映射的观念已受到涌现主义理论的挑战，这些理论认为隐喻是创造性地生成意义，而非从源域映射预先确立的属性。本文引入J-空间——大语言模型中最近被发现的一种潜在工作空间——作为研究这种涌现现象的新平台。通过局限于对少量文学隐喻的深入分析，作者将隐喻的源域和目标域单独及组合所激活的概念，与完整隐喻所激活的概念进行对比分析。该分析为利用J-空间研究文学隐喻涌现特性的优势提供了说明性的概念验证。本文的贡献在于：提出为理解大语言模型内部计算而开发的可解释性工具可以用于隐喻分析、展示了此类工具的具体使用方法，并提出了一种新的度量方式……

    arXiv:2612.36712v1 Announce Type: cross  Abstract: The idea of metaphor as mapping has been challenged by emergentist theories, proposing that metaphors creatively generate meaning rather than map pre-established attributes from a source domain. This paper introduces J-space, a recently identified latent workspace in large language models, as a novel platform for studying this emergence. Limited to an in-depth analysis of a few literary metaphors, I analyze the concepts activated by a metaphor's source and target domains, alone and in combination, against those activated by the complete metaphor. The analysis provides an illustrative proof of concept for the benefits of using J-space for studying emergent properties of literary metaphors. The paper's contributions are in suggesting that interpretability tools developed to understand large language models' internal computation can be used for metaphor analysis, in illustrating the use of such a tool, and in proposing a new measure, meta
    
[^119]: UniColorEdit：基于任务路由专家与色彩感知策略优化的统一图像色彩编辑

    UniColorEdit: Unified Image Color Editing with Task-Routed Experts and Color-Aware Policy Optimization

    [https://arxiv.org/abs/2612.36704](https://arxiv.org/abs/2612.36704)

    提出统一图像色彩编辑框架UniColorEdit，通过任务路由专家（TRE）在共享DiT上实现指令色彩修饰与参考色彩迁移的跨任务知识共享并缓解干扰，并引入色彩感知的组相对策略优化扩展以提升编辑质量。

    

    摄影调色在视觉美学与风格表达中扮演着至关重要的角色，然而要达到专业级的调色效果需要大量的编辑专业知识。近期的扩散模型通过基于指令的色彩修饰和基于参考的色彩迁移，使色彩编辑变得更加易于使用。然而，这两类任务通常是分开处理的，而简单的联合训练可能会引入跨任务干扰。为了解决这些挑战，我们提出了UniColorEdit，一个基于共享扩散Transformer（DiT）构建的统一图像编辑框架，可同时处理这两类任务。具体而言，我们引入了任务路由专家（TRE），将由共享专家学习可迁移的色彩先验与由任务特定专家捕捉各自不同的编辑行为相结合，在监督微调（SFT）过程中实现跨任务知识共享的同时缓解任务间的干扰。此外，我们提出了对组相对策略优化（GRPO）的色彩感知扩展……（原文摘要在此处截断）

    arXiv:2612.36704v1 Announce Type: cross  Abstract: Photographic color grading plays a crucial role in visual aesthetics and stylistic expression, yet achieving professional-quality results requires substantial editing expertise. Recent diffusion models have made color editing more accessible through instruction-based color retouching and reference-based color transfer. However, these tasks are typically addressed separately, while naive joint training may introduce cross-task interference. To address these challenges, we propose UniColorEdit, a unified image editing framework built on a shared diffusion transformer (DiT) for both tasks. Specifically, we introduce Task-Routed Experts (TRE), combining shared expert to learn transferable color priors with task-specific experts to capture distinct editing behaviors, enabling cross-task knowledge sharing while mitigating interference during supervised fine-tuning (SFT). Furthermore, we propose a color-aware extension of Group Relative Polic
    
[^120]: GubRAG：面向流程工业场景的图统一桥接检索增强生成

    GubRAG: Graph-Unified Bridge for Retrieval-Augmented Generation in Process Industry Settings

    [https://arxiv.org/abs/2612.36676](https://arxiv.org/abs/2612.36676)

    GubRAG提出了一种将领域知识图谱与RAG相融合的分层检索架构，有效解决了流程工业中设备层级、资产连接等结构化知识查询难题，在专家验证的基准上达到91.7%的准确率。

    

    随着检索增强生成技术使对专有语料库进行有效问答成为可能，领域特定的聊天机器人应用日益受到欢迎。然而，标准RAG在需要结构化知识检索的查询上表现不佳，例如遍历设备层级结构、识别资产连接关系或聚合跨工艺流的规格参数。我们提出了GubRAG，这是一种分层检索架构，它将领域特定知识图谱同时用作结构化检索源和搜索过滤器。我们在四个开放权重的大语言模型上比较了静态和动态的智能体工作流。在GuBench（一个涵盖五个查询类别、由专家验证的问答对基准）上，GubRAG实现了91.7%的总体准确率，其中分层混合检索在知识图谱集成RAG的基础上贡献了23.4个百分点的提升。我们还额外贡献了一个轻量级文档处理……

    arXiv:2612.36676v1 Announce Type: new  Abstract: Domain-specific chatbot applications have gained popularity since Retrieval-Augmented Generation (RAG) has enabled effective question answering over proprietary corpora. However, standard RAG struggles with queries requiring structured knowledge retrieval, such as traversing equipment hierarchies, identifying asset connections, or aggregating specifications across process streams. We present GubRAG, a hierarchical retrieval architecture that integrates a domain-specific knowledge graph as both a structured retrieval source and a search filter. We compare static and dynamic agentic workflows across four open-weight large language models. On GuBench, a benchmark of expert-validated question-answer pairs spanning five query categories, GubRAG achieves 91.7% overall accuracy with hierarchical hybrid retrieval contributing 23.4 percentage points on top of knowledge graph-integrated RAG. We additionally contribute a lightweight document proces
    
[^121]: ProCon：基于论点的群体偏好可视化决策支持系统

    ProCon: Visualizing Argument-Based Group Preferences for Decision Support

    [https://arxiv.org/abs/2612.36672](https://arxiv.org/abs/2612.36672)

    本文提出了ProCon交互式系统，通过分析利益相关者的自由文本论点来建模、可视化和解释群体偏好结构，帮助决策者洞察相似立场背后不同的潜在关切，从而更好地调整提案以满足多样化偏好。

    

    在公共和组织环境中，群体决策通常依赖于多个利益相关者的意见，他们通过在自由文本中阐述理由、担忧和证据来表达对建议方案的支持或反对。这些利益相关者构成一个群体，其偏好必须被决策者理解和回应。虽然传统的偏好聚合方法可以将投票合并为集体结果，但它们在决策前对理解详细偏好结构的支持有限。在实践中，相似的立场（例如反对某个建议方案）可能源于根本不同的潜在关切。如果不了解这些方面，决策者可能会错失调整提案以更好地满足多样化偏好的机会。为了解决这些问题，我们提出了ProCon，这是一个交互式系统，通过分析利益相关者的原始论点来建模、可视化和解释群体偏好。

    arXiv:2612.36672v1 Announce Type: cross  Abstract: Group decisions in public and organizational settings often rely on input from multiple stakeholders, who express support or opposition to a suggested solution by articulating reasons, concerns, and evidence in free text. These stakeholders form a group whose preferences must be understood and addressed by decision-makers. While traditional preference aggregation methods combine votes into collective outcomes, they offer limited support for understanding detailed preference structures prior to decision-making. In practice, similar positions, for example, opposing a suggested solution, may stem from fundamentally different underlying concerns. Without insight into these aspects, decision-makers may overlook opportunities to adapt proposals to better accommodate diverse preferences. To address these aspects, we introduce ProCon, an interactive system that models, visualizes, and explains group preferences by analyzing raw stakeholder arg
    
[^122]: 为正确的任务使用正确的工具：利用情感特征检测情感化深度伪造语音

    Right Tool for the Right Task: Detecting Emotive Deepfakes using Emotive Features

    [https://arxiv.org/abs/2612.36670](https://arxiv.org/abs/2612.36670)

    该论文提出一种轻量级融合架构，将自监督学习语音表征与情感嵌入相结合，仅在冻结编码器上训练融合层和分类头，即可有效检测带有情感表达的语音深度伪造。

    

    当前的语音合成方法能够生成高度逼真的语音，其中一些解决方案还提供了生成情感化表达话语的能力。这类合成语音对基于语音的智能用户界面构成了挑战，因为这些界面日益依赖副语言线索（包括情感状态）来调整其响应和交互策略。如果这些线索是人为生成或篡改的，下游的智能用户界面组件可能会基于误导性信息进行运作。情感化表达语音深度伪造的检测仍然是一个研究不足的领域。在这项工作中，我们对语音深度伪造检测中的情感变异性进行了研究，并提出了一种轻量级融合架构，该架构将自监督学习的语音表征与专注于情感的嵌入相结合。我们的方法只需一个训练阶段，仅在冻结的编码器之上优化一个融合层和一个分类头。在EmoSpo数据集上……

    arXiv:2612.36670v1 Announce Type: cross  Abstract: Current speech synthesis methods create highly realistic speech, with some of the solutions offering generation of the emotionally expressive utterances. Such synthetic speech poses a challenge for speech-based intelligent user interfaces (IUIs), which increasingly rely on paralinguistic cues, including emotional state, to adapt their responses and interaction strategies. If these cues are artificially generated or manipulated, downstream IUI components may operate on misleading information. The detection of emotionally expressive speech deepfakes remains underexplored. In this work, we present a study of emotional variability in speech deepfake detection and propose a lightweight fusion architecture that integrates self-supervised learning speech representations with emotion-focused embeddings. Our method performs a single training stage and optimizes only a~fusion layer and a classification head on top of frozen encoders.   On EmoSpo
    
[^123]: CoverKG：面向知识图谱抽取的覆盖率与紧凑度双重奖励

    CoverKG: Coverage and Compactness Dual Rewards for Knowledge Graph Extraction

    [https://arxiv.org/abs/2612.36662](https://arxiv.org/abs/2612.36662)

    CoverKG提出“覆盖率+紧凑度”双奖励机制，在图谱构建阶段用强化学习直接优化大模型知识图谱抽取器，兼顾语义覆盖与去冗余，从而提升检索增强生成的检索质量与存储效率。

    

    基于知识图谱的检索增强生成依赖大语言模型抽取器来构建图谱索引，索引质量直接决定检索效果与存储效率。然而现有方法仅通过下游问答准确率来监督抽取器，这种稀疏的端到端信号无法诊断失败究竟是源于语义覆盖不足，还是源于给检索引入噪声的冗余抽取。我们提出CoverKG框架，通过两个互补目标——覆盖率与紧凑度——来刻画索引质量，并将该刻画转化为可在构建阶段对每个源文本块计算的训练信号，进而利用强化学习优化抽取器。覆盖率将源句子与抽取出的图谱元素对齐，从而在句子层面定位缺失的语义；紧凑度则评估每个元素相对于整体图谱的边际贡献。

    arXiv:2612.36662v1 Announce Type: new  Abstract: Knowledge-graph-based retrieval-augmented generation relies on an LLM extractor to build a graph index, the quality of which directly governs retrieval effectiveness and storage efficiency. Yet existing methods supervise the extractor only through downstream QA accuracy. This sparse, end-to-end signal cannot diagnose whether failures arise from insufficient semantic coverage or from redundant extractions that introduce noise into retrieval.We introduce CoverKG, a framework that characterizes index quality through two complementary objectives, namely coverage and compactness, and converts this characterization into a construction-time training signal that can be computed for every source chunk and used to optimize the extractor with reinforcement learning.Coverage aligns the source sentences with the extracted graph elements to pinpoint missing semantics at the sentence level. Compactness evaluates each element's marginal contribution rel
    
[^124]: 拓扑扰动下的网络系统预测

    Network System Forecasting Despite Topology Perturbation

    [https://arxiv.org/abs/2612.36648](https://arxiv.org/abs/2612.36648)

    该论文研究了拓扑存在随机扰动时网络上动力系统的可预测性，针对支撑在低维子空间上的动力学，在大网络极限下针对伯努利和高斯边扰动识别出三种可预测性区域，为拓扑不完全已知的网络状态预测提供了理论依据。

    

    许多现实世界中的复杂系统，如流行病、交通和物流系统，都是网络上的动力系统：每个节点在自身的动力学作用下演化，并通过稀疏的拓扑结构与邻居相互作用。预测大型网络的节点状态在计算上要求很高，而由于部分观测、测量噪声或结构性破坏，拓扑结构很少能被完全准确地获知，这进一步增加了问题的难度。我们研究拓扑受到随机扰动的网络上动力学的可预测性，这一问题具有重要的实际意义但迄今受到的关注有限。对于许多网络模型中所观察到的、支撑在低维子空间上的动力学，我们针对伯努利和高斯两类边扰动，在大网络极限下识别出三种不同的可预测性区域。当扰动水平的衰减速度快于 $1/n$（其中 $n$ 为节点数）时，受扰动的轨迹收敛……（原文摘要在此处被截断）

    arXiv:2612.36648v1 Announce Type: cross  Abstract: Many real-world complex systems, such as epidemic, traffic, and logistics systems, are dynamical systems on networks: each node evolves under its own dynamics and interacts with its neighbours through a sparse topology. Forecasting the node states of large networks is computationally demanding, and it is further complicated by the fact that the topology is rarely known exactly, owing to partial observation, measurement noise, or structural disruptions. We study the predictability of dynamics on networks whose topology is subject to random perturbations, a problem of practical importance that has received limited attention. For dynamics supported on a low-dimensional subspace, as observed in many network models, we identify three regimes in the large-network limit, for both Bernoulli and Gaussian edge perturbations. When the perturbation level decays faster than $1/n$, where $n$ is the number of nodes, the perturbed trajectories converg
    
[^125]: 动态点云序列中的开放世界4D视觉定位

    Open-World 4D Visual Grounding in Dynamic Point Cloud Sequences

    [https://arxiv.org/abs/2612.36647](https://arxiv.org/abs/2612.36647)

    该论文提出了4D视觉定位这一新任务以及OVG4D框架，通过两阶段范式在动态点云序列中定位语言描述的目标，解决了动态物体遮挡、相似外观干扰和开放世界泛化三大挑战。

    

    当前的3D视觉定位方法在物体随时间移动和形变的动态真实场景中表现不佳，因为它们本质上受限于静态环境假设。在这项工作中，我们引入了4D视觉定位这一新任务，即在动态点云序列中定位由语言描述的目标。其核心挑战包括：1）动态物体之间相互遮挡造成的观测干扰；2）外观相似的干扰物体，需要具备运动感知的区分能力；3）面向未见过的动态场景的开放世界泛化能力。为应对这些挑战，我们提出了OVG4D，一个专门为4D动态场景量身定制的开放世界视觉定位框架。该框架采用两阶段范式运行：首先从点云序列中提取实体候选，然后将其动态视觉表示与文本描述进行对齐，并包含三项关键创新：1）可见性感知的……

    arXiv:2612.36647v1 Announce Type: cross  Abstract: Current 3D visual grounding approaches struggle in dynamic real-world scenarios where objects move and deform over time, as they are inherently constrained by static environmental assumptions. In this work, we introduce 4D visual grounding, a novel task of localizing language-described targets in dynamic point cloud sequences. The core challenges include: 1) disturbed observation caused by mutual occlusion among dynamic objects; 2) interfering objects with similar appearance that require motion-aware discrimination; 3) open-world generalization towards unseen dynamic scenes. To address these challenges, we propose OVG4D, an open-world visual grounding framework specifically tailored for 4D dynamic scenes. It operates via a two-stage paradigm that first extracts entity candidates from point cloud sequences and then aligns their dynamic visual representations with textual descriptions, with three key innovations: 1) a visibility-aware ne
    
[^126]: 压平还是夸张？基于跨事件行为惯习的LLM社会模拟器

    Flattened or Caricatured? Grounding LLM Social Simulators in Cross-Event Behavioral Habitus

    [https://arxiv.org/abs/2612.36631](https://arxiv.org/abs/2612.36631)

    提出HabitusSim方法，从历史事件中学习每位用户持久的行为惯习并以软标记形式注入LLM智能体，从而准确模拟真实谣言事件中群体质疑度滚雪球式的演化动态，在全部七项群体指标上超越现有模拟器。

    

    LLM社会模拟器被用于预测网络群体对谣言的反应。在真实的谣言事件中，质疑性评论的比例可以从小到大滚雪球式增长，这种上升往往由习惯性怀疑者（在先前事件中曾表达质疑的用户）发起。与相同的真实用户相比，给定用户画像的LLM会压平习惯性怀疑者与其他用户之间的质疑差距，而阅读过往评论的LLM则会夸张这种差距。模拟出的群体过早地产生质疑，从而抑制了滚雪球效应，或者当官方帖子进入信息流后又出现过度质疑。HabitusSim从过往事件中学习每个用户的惯习（habitus，一种持久的行为倾向），将其作为软标记输入LLM智能体，并根据观察到的群体质疑率对智能体进行校准。在留出事件上，它在全部七项群体指标上超越了LLM智能体模拟器和前沿模拟器（轨迹误差0.165对0.276），并将质疑恰当地分配给正确的智能体。替换掉5%最具怀疑性的智能体会降低群体质疑水平，而随机替换则不会产生这种效果。

    arXiv:2612.36631v1 Announce Type: cross  Abstract: LLM social simulators are used to anticipate how an online crowd reacts to a rumour. In real rumour events, the share of doubting comments can snowball from low to high, a rise often started by habitual skeptics (users who doubted in earlier events). Compared with the same real users, LLMs given a profile flatten the doubt gap between habitual skeptics and others, while those reading past comments caricature it. Simulated crowds doubt too early, damping the snowball or overshooting it once official posts enter the stream. HabitusSim learns each user's habitus (a durable tendency to act) from past events, feeds it to an LLM agent as soft tokens and calibrates the agent to observed group doubt rates. On held-out events it beats LLM-agent and frontier simulators on all seven crowd metrics (trajectory error 0.165 against 0.276) and puts the doubt in the right agents. Replacing the 5% most skeptical agents lowers crowd doubt, unlike a rando
    
[^127]: DeltaMap：基于选择性树搜索与物理反馈学习节点级决策的技术映射方法

    DeltaMap: Learning Node-Level Decisions from Physical Feedback with Selective Tree Search for Technology Mapping

    [https://arxiv.org/abs/2612.36630](https://arxiv.org/abs/2612.36630)

    DeltaMap通过选择性树搜索仅重新审视一小部分关键AIG节点的切割-单元决策，并利用布局物理反馈学习替代方案，在极有限的布局评估下显著改善布局线长。

    

    技术映射通常依赖于综合阶段的面积和延迟估计，然而这些估计并不能可靠地预测物理实现结果。布局布线能够提供直接的物理反馈，但获取这些反馈代价高昂，且需要完整的映射结果，这使得对大量相互耦合的切割-单元决策进行搜索变得十分困难。我们观察到，仅重新审视默认映射器决策中的一小部分，就能显著改善布局线长。受这一发现启发，我们提出了DeltaMap，该方法选择具有结构性影响的AIG节点，并从物理反馈中学习替代的切割-单元选择方案。电路结构、部分映射特征、近期决策以及候选输入几何信息共同指导选择性树搜索过程。终端回报用于训练状态价值，而根节点的访问分布和加权兄弟节点比较则将搜索结果转化为局部动作偏好。在有限的布局评估次数下，仅允许修改15%的（节点决策即可……摘要到此截断）

    arXiv:2612.36630v1 Announce Type: cross  Abstract: Technology mapping typically relies on synthesis-stage area and delay estimates, which do not consistently predict physical outcomes. Placement and routing provide direct physical feedback, but obtaining it is costly and requires complete mappings, making it difficult to search many coupled cut-cell decisions. We observe that revisiting only a small fraction of a default mapper's decisions can substantially improve placement wirelength. Motivated by this finding, we present DeltaMap, which selects structurally influential AIG nodes and learns alternative cut-cell choices from physical feedback. Circuit structure, partial-mapping features, recent decisions, and candidate-input geometry inform selective tree search. Terminal returns train state values, while root visit distributions and weighted sibling comparisons translate search outcomes into local action preferences. With limited placement evaluations, allowing changes at only 15% of
    
[^128]: 语境胜过技巧：在LLM决策支持中，情境背景信息比提示技术更重要

    Context, Not Craft: Situational Context Outweighs Prompting Techniques in LLM Decision Support

    [https://arxiv.org/abs/2612.36623](https://arxiv.org/abs/2612.36623)

    在LLM辅助管理决策中，添加情境背景信息对决策质量的提升效果远超提示技术（如思维链）和模型选择，说明“提供充分上下文”比“精雕提示技巧”更关键。

    

    当管理者就决策问题咨询大型语言模型（LLM）时，更好的提示词能否弥补缺失的信息？提示工程的建议已转向上下文工程，但对于没有唯一客观正确答案的决策，情境信息、提示技术和模型选择的相对重要性仍不明确。在一项完全交叉实验中，三个前沿LLM（2026年4月版本）在三种角色设定、两个级别的情境上下文和三种提示技术条件下，回答了20个经专家验证的运营决策场景。共1,080条建议在盲评（对模型和技术不知情）条件下按照决策过程质量标准（PrOACT量表，0-5分）进行编码，其中25%经过独立双重编码。结果表明，场景之间差异所解释的方差（28%）超过了所有提示词和模型选择的总和（17%）。增加约95个单词的情境细节可使决策质量提高0.77分，而思维链提示仅能带来0.44分的提升。

    arXiv:2612.36623v1 Announce Type: cross  Abstract: Can better prompts compensate for missing information when managers consult large language models (LLMs) on decisions? Prompting advice has shifted toward context engineering, yet the relative weight of situational information, prompting techniques and model choice remains unclear for decisions without a single objectively correct answer. In a fully crossed experiment, three frontier LLMs (April 2026 versions) answered 20 expert-validated operational decision scenarios under three role framings, two levels of situational context and three prompting techniques. The 1,080 recommendations were coded for decision-process quality (PrOACT, 0-5), blind to model and technique, with 25% independently double-coded. Differences between scenarios accounted for more variance (28%) than all prompt and model choices combined (17%). About 95 added words of situational detail raised quality by 0.77 points, compared with 0.44 for a chain-of-thought inst
    
[^129]: 最优状态就够了吗？面向LLM优化建模的增量式多面体诊断

    Is Optimal Status Enough? Incremental Polyhedral Diagnostics for Optimization Modeling with LLMs

    [https://arxiv.org/abs/2612.36606](https://arxiv.org/abs/2612.36606)

    论文提出OR-Kernel——一个无需训练的诊断内核，将LLM优化建模的错误诊断从文本审查转移到多面体结构层面，通过增量式推入/弹出栈和标准求解器查询（LP切割余量、极射线、不可约不一致子系统）实现局部修复，解决了求解器对错误模型返回虚假“最优”状态且现有方法无法定位错误约束的问题。

    

    求解器可能会对一个错误的优化模型返回“最优（OPTIMAL）”状态。现有的大语言模型（LLM）方法在文本空间中组装完整脚本，且仅检查终止状态，从而遗漏静默错误且无法定位错误约束：71.4%的零样本失败会返回一个错误的有限最优解，而迭代修复方法无法解决其中任何一个问题。我们提出了OR-Kernel，一个无需训练的诊断内核，将诊断过程从文本审查转移到演化中模型的多面体结构上。OR-Kernel从基础骨架和约束计划出发，将模块推入实时的推入/弹出（push/pop）栈中，并利用标准求解器查询（LP切割余量、极射线以及不可约不一致子系统）进行局部修复。一个事件驱动的门控机制仅在出现正式警报（如Big-M渗漏、非凸锥或缺失整数性）时才触发终端审计，并通过无回归保护机制保留有效解。在八个基准测试和六个LLM上，OR-Kernel（1）达到82.1%（摘要在此处被截断）

    arXiv:2612.36606v1 Announce Type: new  Abstract: A solver can return OPTIMAL for a wrong optimization model. Existing large language model (LLM) methods assemble complete scripts in text space and check only the terminal status, missing silent errors and failing to localize faulty constraints: 71.4% of zero-shot failures return a wrong finite optimum, and iterative repair fixes none of them. We introduce OR-Kernel, a training-free kernel that shifts diagnostics from text review to the polyhedral structure of the evolving model. From a base skeleton and constraint plan, OR-Kernel pushes blocks onto a live push/pop stack and uses standard solver queries (LP cut margins, extreme rays, and irreducible inconsistent subsystems) for local repair. An event-driven gate triggers terminal auditing only on formal alerts (Big-$M$ bleed, non-convex cones, or missing integrality), with a no-regression guard preserving valid solutions. Across eight benchmarks and six LLMs, OR-Kernel (1) reaches 82.1% 
    
[^130]: BBM：面向实时具身智能的脑-体模型

    BBM: Brain-Body Models for Real-Time Embodied Intelligence

    [https://arxiv.org/abs/2612.36600](https://arxiv.org/abs/2612.36600)

    提出脑-体模型（BBM），按物理时间尺度将云端大脑与边缘身体分离，通过时间戳全双工事件流上的时钟驱动“小脑”解码器对动作集合建模分布，实现实时具身智能。

    

    自回归语言模型在每一轮中仅以固定的输入为条件，且未定义在给定时刻是否采取行动的分布。端到端具身模型将认知与运动控制耦合在一起：动作空间的变化可能需要重新训练，而且在每次观测上都运行完整模型会拖慢响应速度。我们通过按物理时间尺度来组织计算与学习，从而同时解决这两个问题：语义决策跨越从亚秒级到数十秒级的多个设备，运动控制需要毫秒级的、针对特定机制的反馈，而每个部分以不同的速率接收学习信号。我们提出了脑-体模型（Brain-Body Model, BBM），通过单一的时间戳标记的全双工事件流，将云端大脑与边缘身体分离开来。其主循环——小脑——是一个时钟驱动的解码器，在每个时钟节拍读取活跃窗口和检索到的记忆，以对动作集合建模一个分布：空集表示保持沉默，而推迟到慢速推理则表示为同一输出序列中的一个符号……

    arXiv:2612.36600v1 Announce Type: new  Abstract: Autoregressive language models condition on a fixed input per turn and define no distribution over whether to act at a given moment. End-to-end embodied models couple cognition and motor control: action-space changes may require retraining, and running the full model on every observation slows response. We address both by organizing computation and learning by physical time scales: semantic decisions span sub-second to tens of seconds across devices, motor control needs millisecond, mechanism-specific feedback, and each receives learning signals at a different rate. We introduce the Brain-Body Model (BBM), separating a cloud brain from edge bodies across a single timestamped, full-duplex event stream. Its main loop, the cerebellum, is a clock-driven decoder reading the active window and retrieved memories each tick to model a distribution over action sets: the empty set means silence, deferring to slow reasoning is a symbol in the same o
    
[^131]: OmniZPD：基于策略优化与自蒸馏的全模态推理令牌压缩

    OmniZPD: Token Compression via Policy Optimization and Self-Distillation for Omni-Modal Reasoning

    [https://arxiv.org/abs/2612.36580](https://arxiv.org/abs/2612.36580)

    提出OmniZPD框架，在冻结主干的前提下，通过策略优化与自蒸馏反馈训练一个统一的音视频令牌选择器，实现确定性令牌剪枝并能灵活适应不同压缩预算，同时保证压缩前后推理结果的一致性。

    

    全模态大语言模型（OmniLLMs）由于密集的音视频令牌冗余而面临高昂的推理成本。现有的令牌压缩方法往往会丢弃对推理至关重要的证据，因为稀疏的最终答案奖励无法监督中间思考过程。我们提出了OmniZPD，一个融合策略优化与自蒸馏的高效压缩框架。OmniZPD具有一个统一的、以压缩比例作为条件的令牌选择器，能够基于查询、压缩预算和局部跨模态上下文联合评估音视频令牌的重要性。在保持主干模型冻结的情况下，我们使用结合任务正确性与自蒸馏反馈的有界奖励来优化该选择器，从而强制全量输入与压缩输入之间的推理预测保持一致。在推理阶段，单个经过训练的选择器即可确定性地修剪令牌，并能灵活适应不同的保留预算而无需重新训练。实验……

    arXiv:2612.36580v1 Announce Type: new  Abstract: Omni-modal large language models (OmniLLMs) suffer from high inference costs due to dense audio-visual token redundancy. Existing token compression methods often discard reasoning-critical evidence, as sparse final-answer rewards fail to supervise intermediate thinking processes. We propose \textbf{OmniZPD}, an efficient compression framework integrating policy optimization and self-distillation. OmniZPD features a unified, ratio-conditioned selector that jointly evaluates audio-visual token importance based on queries, compression budgets, and local cross-modal contexts. Keeping the backbone frozen, we optimize the selector using a bounded reward that combines task correctness with self-distillation feedback, enforcing consistent reasoning predictions between full and compressed inputs. At inference, a single trained selector deterministically prunes tokens and flexibly adapts to varying retention budgets without retraining. Experiments
    
[^132]: 为什么更不确定的语言模型反而生成更多样化程度更低的输出？

    Why Can More Uncertain Language Models Generate Less Diverse Outputs?

    [https://arxiv.org/abs/2612.36575](https://arxiv.org/abs/2612.36575)

    提高模型不确定性（token熵）并不保证生成更多样化的输出，因为局部随机性不等于全局多样性——当有效记忆受限时长程相关性减弱，导致跨响应的词频方差反而降低。

    

    在同策略强化学习（on-policy RL）中，提高token熵是鼓励探索的常用方法，但它并不能保证产生更多样化的rollout。原因在于局部随机性并不等于全局多样性：当有效记忆受限时，下一个token的预测变得更加不确定（即token熵更高），但长程相关性却会减弱。缺乏跨token的一致性，局部的词汇波动会在整个序列中被平均掉，使得不同响应之间的词频趋于相似。在一个双源伯努利混合模型中，我们证明了即使每个token的过量交叉熵趋近于零，响应级别的词频方差也可能消失。在Pythia-160M和Pythia-410M上的实验证实了这一效应：将上下文限制为16个token会提高共享前缀上的平均下一token熵，却降低了自由生成的rollout之间虚词频率的方差——其中较弱的跨段协方差分别解释了76%和70%的下降幅度。

    arXiv:2612.36575v1 Announce Type: cross  Abstract: Increasing token entropy is a common way to encourage exploration in on-policy RL, yet it does not guarantee more diverse rollouts. The reason is that local randomness is not global diversity: when effective memory is limited, next-token prediction becomes more uncertain (higher token entropy), but long-range correlations weaken. Without cross-token consistency, local lexical fluctuations average out over a sequence, making word frequencies more similar across responses. In a two-source Bernoulli mixture, we prove that response-level word-frequency variance can vanish even as excess cross-entropy per token approaches zero. Experiments on Pythia-160M and Pythia-410M confirm this effect: limiting context to 16 tokens raises mean next-token entropy on shared prefixes, yet reduces function-word frequency variance across free-generated rollouts -- with weaker cross-segment covariance accounting for 76% and 70% of the respective declines.
    
[^133]: BandRank：面向阈值可迁移逐点重排的区间锚定ListMLE方法

    BandRank: Interval-Anchored ListMLE for Threshold-Transferable Pointwise Reranking

    [https://arxiv.org/abs/2612.36574](https://arxiv.org/abs/2612.36574)

    BandRank提出了一种区间锚定的ListMLE训练框架，通过在查询共享分数带上施加双侧softplus惩罚，使逐点重排器兼具查询内排序能力与跨查询一致的分数尺度，从而实现可靠的全局阈值迁移。

    

    逐点神经重排器因其O(N)的推理效率而被广泛部署，然而要有效训练它们，需要在查询内判别能力与跨查询分数一致性之间取得平衡。硬性逐点目标会丢弃不同相关性等级之间的差异，而列表式排序目标具有平移不变性且缺乏绝对锚点，导致跨查询的分数尺度漂移，进而损害全局阈值化的效果。我们提出BandRank，一个区间锚定的ListMLE训练框架。BandRank将ListMLE与定义在查询共享分数带上的平滑双侧softplus惩罚相结合，在由ListMLE掌控相对排序的同时，鼓励预测值保持在各等级特定的区间内。为评估跨查询分数的可靠性，我们在冻结的验证集切分点下，使用迁移平衡准确率（tr.BA）来检验阈值迁移能力。在MultiVENT 2.0视频基准上，BandRank相较此前最先进方法提升了7（原文在此处截断）。

    arXiv:2612.36574v1 Announce Type: new  Abstract: Pointwise neural rerankers are widely deployed for their O(N) inference efficiency, yet learning them effectively involves balancing within-query discrimination against cross-query score consistency. Hard pointwise targets discard distinctions between relevance grades, whereas listwise ranking objectives are shift-invariant and lack an absolute anchor, leading to cross-query scale drift that degrades global thresholding. We propose BandRank, an interval-anchored ListMLE training framework. BandRank couples ListMLE with a smooth two-sided softplus penalty defined over query-shared score bands, encouraging predictions to remain within grade-specific intervals while ListMLE governs the relative ordering. To evaluate cross-query score reliability, we examine threshold transfer using transferred balanced accuracy (tr.BA) under frozen validation cuts. On the MultiVENT 2.0 video benchmark, BandRank improves on the previous state of the art by 7
    
[^134]: 面向可信人工智能的认证式隐私任务自适应：一种模型无关框架

    Certified Private Task Adaptation for Trustworthy AI: A Model-Agnostic Framework

    [https://arxiv.org/abs/2612.36569](https://arxiv.org/abs/2612.36569)

    该论文提出了一种模型无关的差分隐私框架，可在访问受保护数据之前就对任务自适应所能实现的最大风险降低给出可认证的界，并通过纯中心差分隐私与纯本地差分隐私保障统计量、预测器、风险界及训练决策发布的隐私安全。

    

    可信人工智能中的一个实际问题是：进一步训练能否将现有预测器的期望平方预测误差（风险）降低指定的幅度。在访问为后续训练预留的受保护记录之前，我们在指定的函数族内给出了可达到的最大降幅的界。对于有界标量回归，我们独立于受保护记录固定一个公开的编码器和一个有限的公开划分树，并且仅使用编码器的输出。动态规划程序利用差分隐私统计量对树进行剪枝，为每个保留的叶子分配一个索引，并从有限的公开目录中选择解码器。统计量、预测器、风险界以及训练决策的联合发布，对于训练和评估记录均满足纯中心差分隐私。对于每个新输入，我们在纯本地差分隐私下对其被分配的索引进行随机化并解码结果。利用独立的评估样本，我们……（原文摘要在此处截断）

    arXiv:2612.36569v1 Announce Type: cross  Abstract: A practical question in trustworthy AI is whether further training can reduce an existing predictor's expected squared prediction error (risk) by a specified amount. Before accessing the protected records reserved for further training, we bound the largest reduction attainable within a specified family. For bounded scalar regression, we fix a public encoder and a finite public partition tree independently of protected records. We use only the encoder's outputs. A dynamic program uses differentially private statistics to prune the tree, assign an index to each retained leaf, and select a decoder from a finite public catalog. The joint release of statistics, predictors, risk bounds, and training decisions satisfies pure central differential privacy for training and assessment records. For each new input, we randomize its assigned index under pure local differential privacy and decode the result. Using an independent assessment sample, we
    
[^135]: CIPS：正确-错误前缀分数作为可验证奖励强化学习的基线

    CIPS: Correct-Incorrect Prefix Score as a Baseline for RL with Verifiable Rewards

    [https://arxiv.org/abs/2612.36549](https://arxiv.org/abs/2612.36549)

    提出CIPS（正确-错误前缀分数）方法，以同一组内错误答案的似然作为对照来衡量前缀的真实推理进展，从而为可验证奖励强化学习提供更精准的信用分配信号。

    

    强化学习与可验证奖励（RLVR）是提升大语言模型推理能力的一种简单而有效的方案，但其序列级奖励仅为信用分配提供了粗糙的信号。作为过程奖励模型和蒙特卡洛采样的更廉价替代方案，现有方法使用正确答案的似然作为前缀级信号，但这种似然同样会受到虚假上下文和答案语法的影响，而非单纯反映推理进展。我们提出了正确-错误前缀分数（CIPS），它利用同一 rollout 组中看似合理的错误答案的似然作为对照，以控制这些干扰效应。只有当前缀相对于错误答案提高了正确答案的似然时，该前缀才被视为推理进展。我们证明 CIPS 对虚假的前缀内容具有鲁棒性，保留了组均值基线中的提示难度信息，并且还能进一步区分同一组内的不同 rollout。

    arXiv:2612.36549v1 Announce Type: cross  Abstract: Reinforcement learning with verifiable rewards (RLVR) is a simple and effective recipe for improving the reasoning capabilities of large language models, but its sequence-level rewards provide only a coarse signal for credit assignment. Cheaper alternatives to process reward models and Monte Carlo sampling use the likelihood of the correct answer as a prefix-level signal, but this likelihood also reflects spurious context and answer syntax rather than reasoning progress alone. We introduce the correct-incorrect prefix score (CIPS), which uses the likelihood of plausible incorrect answers from the same rollout group as a control for these effects. A prefix counts as progress only if it raises the likelihood of correct answers relative to incorrect ones. We show that CIPS is robust to spurious prefix content, retains the prompt-difficulty information of the group-mean baseline, and additionally distinguishes rollouts within a group and a
    
[^136]: 硅基采样中外貌相关回答的回避与回答多样性的降低：三种大语言模型与日本大学生的比较

    Avoidance of appearance-related responses and reduced response diversity in silicon sampling: A comparison of three large language models with Japanese university students

    [https://arxiv.org/abs/2612.36546](https://arxiv.org/abs/2612.36546)

    该研究比较三种大语言模型与246名日本大学生的调查回答，发现LLM在硅基采样中倾向于回避与外貌相关的选项且回答多样性低于人类，而基于提示词的干预难以使其恢复与人类一致的回答分布。

    

    大语言模型（LLMs）被提出可作为合成调查受访者（即“硅基采样”）。然而，其回答倾向于社会期望性答案，并表现出回答多样性的降低。目前尚不清楚基于提示词的社会期望偏差缓解方法能否在不同模型和语言间均有效，以及能否恢复回答多样性。在一项匿名调查中，246名日本大学生从16个选项中选出使女性对异性具有吸引力的三个最重要因素。三种大语言模型（Claude Opus 5.5、GPT-5.6 Sol和Gemini 3.1 Pro Preview）分别以1,000名虚拟受访者的身份，在五种提示条件下回答了相同的问题。研究对角色设定、提示语言（日语或英语）以及选项顺序进行了操纵（共39,000条回答）。与人类分布的偏离程度通过Jensen-Shannon散度进行量化，回答多样性则通过不同组合的数量进行衡量。“外貌”被72……（原文摘要在此处截断）

    arXiv:2612.36546v1 Announce Type: cross  Abstract: Large language models (LLMs) have been proposed as synthetic survey respondents (silicon sampling). However, their responses shift toward socially desirable answers and show reduced diversity. It is unclear whether prompt-based mitigation of social desirability bias works across models and languages, and whether it restores response diversity. In an anonymous survey, 246 Japanese university students selected the three most important factors that make a woman attractive to the opposite sex from 16 options. Three LLMs (Claude Opus 5.5, GPT-5.6 Sol, and Gemini 3.1 Pro Preview) answered the same question as 1,000 virtual respondents under five prompt conditions. The persona, prompt language (Japanese or English), and option order were manipulated (39,000 responses). Divergence from the human distribution was quantified by the Jensen-Shannon divergence, and response diversity by the number of distinct combinations. "Face" was selected by 72
    
[^137]: FinReason Cup 2026 任务一概览：可验证的金融链式推理

    Overview of the FinReason Cup 2026 Task 1: Verifiable Financial Chain Reasoning

    [https://arxiv.org/abs/2612.36543](https://arxiv.org/abs/2612.36543)

    本文介绍了 FinReason Cup 2026 任务一（可验证金融链式推理）的评测，基于涵盖 12 个领域 58 个主题的 FinChain 模板化问题数据集对 27 个参赛系统进行评估，结果显示最终答案中位得分高达 99.23%，但分步评分揭示了最终答案正确时仍存在的推理错误。

    

    FinReason Cup 2026 任务一评估系统能否回答金融问题并计算得出答案所需的中间数量。每个问题提供金融事实并指定需要提交的结果。我们使用涵盖 12 个领域、58 个主题的 FinChain 问题，并通过其模板程序计算预期结果。我们发布了 2,900 个带答案的训练问题和 290 个带答案的开发问题，并使用另外 580 个问题构建开发排行榜。在 928 个测试问题中，公开组包含 580 个问题，其使用的是公开标注训练中已涵盖模板的新输入；隐藏组包含 348 个来自训练中未出现的模板家族的问题。在 27 个参赛作品中，最终答案的中位综合得分为 99.23%，推理步骤的中位综合得分为 98.87%，其中 24 个参赛作品在两项指标上均达到至少 95%。对每个步骤分别评分可以发现，即使最终答案正确，推理过程中仍存在错误。标准基线……

    arXiv:2612.36543v1 Announce Type: cross  Abstract: FinReason Cup 2026 Task 1 evaluates whether systems can answer financial questions and compute the intermediate quantities needed for their answers. Each question supplies the financial facts and specifies the results to submit. We use FinChain problems covering 58 topics in 12 domains and compute the expected results with their template programs. We release 2,900 training questions and 290 development questions with answers and use another 580 for the development leaderboard. Of the 928 test questions, the public group contains 580 with new inputs for templates covered in public labeled training. The hidden group contains 348 from template families absent from that training. Across 27 participant entries, the median combined scores are 99.23% for final answers and 98.87% for reasoning steps, with 24 entries scoring at least 95% on both. Scoring each step separately reveals errors even when the final answer is correct. The Standard bas
    
[^138]: 歧义不等于困难：针对歧义自然语言到LTL翻译的基准测试

    Ambiguity Is Not Difficulty: Benchmarking Ambiguous Natural-Language-to-LTL Translation

    [https://arxiv.org/abs/2612.36541](https://arxiv.org/abs/2612.36541)

    该论文提出了一个包含97条歧义需求、294个评审投票解读及Spot验证无歧义改写的基准测试，证明基于自一致性的翻译分歧无法可靠区分歧义与困难，并将歧义识别与翻译能力解耦评估，发现现有模型虽能准确翻译明确需求，却无法穷尽歧义需求的所有解读。

    

    验证器可以依据形式化规范对系统进行检查，但它无法检查该规范是否表达了撰写者的本意。我们研究自然语言到LTL（线性时序逻辑）翻译中的这一鸿沟：一条英文需求往往对应多个合法公式，而模型会默默选取其中一个。通常的补救方法是采样多个翻译并标记不一致之处，但这一方法并不奏效，因为当需求明确但难以翻译时，输出同样会产生分歧。在来自五个模型的9,150个采样翻译中，自一致性方法标记了42.9%的困难但明确的需求，与困难且有歧义的需求比例（48.1%）几乎相当，同时却漏掉了74.7%的简单但有歧义的需求。我们构建了一个包含97条歧义需求的基准测试集，附带294个由评审投票认定的语义解读，且每条需求都配有经Spot验证的无歧义改写版本，从而将“识别歧义”与“翻译”两项能力分开评分。六个模型都能较好地翻译明确的改写版本（准确率85.8%–98.6%），然而没有一个模型能够完整列出……

    arXiv:2612.36541v1 Announce Type: cross  Abstract: A verifier can check a system against a formal specification, but it cannot check that the specification says what its author meant. We study this gap in natural-language-to-LTL translation, where one English requirement often admits several valid formulas and a model silently picks one. The usual remedy, sampling several translations and flagging disagreement, does not work, because outputs also disagree when a requirement is clear but hard to translate. In 9,150 sampled translations from five models, self-consistency flags 42.9% of difficult clear requirements, nearly as many as difficult ambiguous ones (48.1%), and misses 74.7% of easy ambiguous ones. We introduce a benchmark of 97 ambiguous requirements with 294 judge-voted readings, each paired with a Spot-verified unambiguous rewrite, so that recognizing ambiguity is scored separately from translating. Six models translate the clear rewrites well (85.8%-98.6%), yet none lists eve
    
[^139]: CueDuet：为副语言感知的语音对话蒸馏“说什么”与“怎么说”

    CueDuet: Distilling What to Say and How to Speak for Paralinguistic-Aware Spoken Dialogue

    [https://arxiv.org/abs/2612.36528](https://arxiv.org/abs/2612.36528)

    CueDuet是一个双流在线策略蒸馏框架，通过教师在线索感知与线索无关视角下的预测分歧来监督文本内容适配，并用表达性语音教师指导声音风格，使语音对话模型同时学会“说什么”和“怎么说”。

    

    语音语言模型在口语交互方面已取得长足进展，然而如何使回复内容和声音表达方式适应副语言线索仍然具有挑战性。教师引导的适配方法可以迁移基于线索的对话行为，但其监督信号将通用回复能力与副语言线索所需的局部调整混杂在一起。此外，仅有恰当的措辞并不能确保生成的语音传达出合适的声音风格。我们提出CueDuet，这是一个双流在线策略蒸馏框架，通过对学生模型生成的回复施加教师监督来满足这些互补需求。在文本流方面，单一教师从线索感知与线索无关两种视角评估相同的回复前缀，其预测之间的分歧决定了在何处加强针对副语言适配的监督。在语音流方面，一个在富有表现力的文本-语音对上进行适配的语音教师……

    arXiv:2612.36528v1 Announce Type: cross  Abstract: Speech language models have made substantial progress in spoken interaction, yet adapting response content and vocal delivery to paralinguistic cues remains challenging. Teacher-guided adaptation can transfer cue-informed dialogue behavior, but its supervision mixes general response capabilities with the local adjustments needed for paralinguistic cues. Moreover, appropriate wording alone does not ensure that the generated speech conveys a suitable vocal style. We propose CueDuet, a dual-stream on-policy distillation framework that addresses these complementary needs through teacher supervision on student-generated responses. For the text stream, a single teacher evaluates the same response prefix from cue-aware and cue-agnostic perspectives; divergence between its predictions determines where to emphasize supervision for paralinguistic adaptation. For the speech stream, a speech teacher adapted on expressive text--speech pairs conditi
    
[^140]: 面向实时神经群体解码的行为对齐因果Transformer

    Behavior-Aligned Causal Transformer for Real-Time Neural Population Decoding

    [https://arxiv.org/abs/2612.36515](https://arxiv.org/abs/2612.36515)

    提出行为对齐因果Transformer（BACT），将因果Transformer的长程时间建模能力与显式准备性初始状态编码相结合，并通过因果一阶速度差分惩罚提升速度解码精度，实现了更优的实时神经群体解码。

    

    行为对齐的潜在动力学模型在神经群体解码中展现出良好的性能和可解释性。然而，这些模型常用的循环架构可能限制对长程时间依赖关系的建模。尽管近期基于Transformer的模型通过自注意力机制增强了时间建模能力，但它们通常缺乏显式的准备性初始状态编码。在本文中，我们提出了行为对齐因果Transformer（BACT），它将因果Transformer与显式的准备性初始状态编码相结合。这一设计在保留准备性建模优势的同时，实现了长程时间建模。为了提升手部速度解码性能，我们进一步在联合训练目标中引入了因果一阶速度差分惩罚，以对齐预测速度变化与真实速度变化。实验结果表明，BACT优于具有代表性的神经群体解码（原文摘要到此截断）

    arXiv:2612.36515v1 Announce Type: cross  Abstract: Behavior-aligned latent dynamical models have demonstrated promising performance and interpretability in neural population decoding. However, their commonly used recurrent architectures may limit the modeling of long-range temporal dependencies. Although recent Transformer-based models facilitate temporal modeling through self-attention, they generally lack explicit preparatory initial-state encoding. In this paper, we introduce the Behavior-Aligned Causal Transformer (BACT), which integrates a causal Transformer with explicit preparatory initial-state encoding. This design facilitates long-range temporal modeling while retaining the benefits of preparatory modeling. To improve hand velocity decoding, we further incorporate a causal first-order velocity difference penalty into the joint training objective to align predicted and ground-truth velocity changes. Experimental results demonstrate that BACT outperforms representative neural p
    
[^141]: HingeTrace：学习可迁移的3D运动引导用于铰接物体操作

    HingeTrace: Learning Transferable 3D Motion Guidance for Articulated Object Manipulation

    [https://arxiv.org/abs/2612.36514](https://arxiv.org/abs/2612.36514)

    提出HingeTrace分层框架，以3D部件关键点轨迹作为运动引导，将视觉-语言模型的语义知识迁移至铰接物体操作，并配合HingeForge真实到仿真流水线在无需机器人动作标注的情况下生成多样化观测与精确3D运动标签。

    

    中间表示提供了一种将预训练视觉-语言模型（VLM）的视觉-语义知识迁移到机器人操作中的途径，通过连接任务理解与任务执行。我们提出了HingeTrace，一个面向铰接物体操作的分层框架，它使用3D部件关键点轨迹作为运动引导。聚焦于带铰链的物体，高层预测器结合RGB观测、语言指令、初始关键点和点云几何信息，来预测目标部件在3D空间中应如何运动。这些轨迹为下游执行策略提供空间引导。为了将运动预测扩展到视觉上较为简单的仿真环境之外，我们开发了HingeForge，一个Real-to-Sim（真实到仿真）流水线，它将真实场景照片与可控的铰接资产相结合，在无需机器人动作标注的情况下，生成视觉上多样化的观测以及精确的3D运动标签。该预测器在仿真与真实数据上联合训练。

    arXiv:2612.36514v1 Announce Type: cross  Abstract: Intermediate representations offer a way to transfer the visual-semantic knowledge of pretrained vision-language models (VLMs) to robot manipulation by connecting task understanding with execution. We introduce HingeTrace, a hierarchical framework for articulated object manipulation that uses 3D part-keypoint trajectories as motion guidance. Focusing on hinged objects, the high-level predictor combines RGB observations, language instructions, initial keypoints, and point-cloud geometry to predict how the target part should move in 3D. These trajectories provide spatial guidance to a downstream execution policy. To extend motion prediction beyond visually simple simulation, we develop HingeForge, a Real-to-Sim pipeline that combines real scene photographs with controllable articulated assets, producing visually diverse observations and precise 3D motion labels without robot-action annotations. The predictor is jointly trained on simulat
    
[^142]: 面向工具使用型大语言模型智能体间接提示注入的对抗后缀熵特征

    Entropy Signatures of Adversarial Suffixes for Indirect Prompt Injection in Tool-Using LLM Agents

    [https://arxiv.org/abs/2612.36512](https://arxiv.org/abs/2612.36512)

    该论文提出将预测熵变点监测器CPD Online作为行动前筛查手段，与困惑度过滤器互补，可在无需拟合检测器权重的情况下检测工具使用型LLM智能体中规避困惑度防御的流畅对抗后缀注入攻击，在相同5%误报约束下将召回率提升21至30个百分点。

    

    使用工具的大语言模型（LLM）智能体容易受到间接提示注入攻击：即隐藏在工具观察结果中的对抗性指令。我们研究了防御生效的情形——裸注入会失败，但流畅的、基于优化的对抗后缀能够在规避标准困惑度过滤器的同时，诱导出攻击者选定的工具调用。我们探讨预测熵能否在无需拟合检测器权重的情况下，提供一种补充困惑度的行动前筛查手段。我们使用CPD Online（一种此前应用于直接用户提示的熵变点监测器）在不可信的工具观察结果上进行测试，涵盖五种攻击生成方法，针对Llama-3.1-8B、Qwen3-4B和Ministral-3-8B三个模型。在面对流畅的AdvPrompter攻击时，将CPD Online叠加到留出的均值困惑度与窗口困惑度筛查之上，在相同的5%良性训练误报率约束下，面对广泛的良性流量，在Llama3.1和Ministral3上将召回率分别提升了21和30个百分点。

    arXiv:2612.36512v1 Announce Type: cross  Abstract: Tool-using large language model (LLM) agents are vulnerable to indirect prompt injection: an adversarial instruction hidden in a tool observation. We study defended cases where the bare injection fails but a fluent, optimization-based adversarial suffix induces an attacker-chosen tool call while evading a standard perplexity filter. We ask whether predictive entropy provides a pre-action screen that complements perplexity, without fitting detector weights. We test this with CPD Online, an entropy change-point monitor previously applied to direct user prompts, on untrusted tool observations across five attack-generation methods against Llama-3.1-8B, Qwen3-4B, and Ministral-3-8B. On fluent AdvPrompter attacks, adding CPD Online to a held-out mean- and windowed-perplexity screen raises recall by 21 and 30 percentage points on Llama3.1 and Ministral3 against broad benign traffic under the same 5% training-benign false-positive constraint. 
    
[^143]: OPAL：不完全信息下基于对手感知与隐藏偏好信念的LLM智能体规划方法

    OPAL: Opponent-Aware Planning with Beliefs over Hidden Preferences for LLM Agents under Incomplete Information

    [https://arxiv.org/abs/2612.36504](https://arxiv.org/abs/2612.36504)

    该论文提出OPAL框架，通过在规划过程中显式维护关于对手隐藏偏好的信念并充分利用剩余不确定性进行动作选择，显著提升了LLM智能体在谈判、拍卖等不完全信息交互场景下的决策性能。

    

    大语言模型（LLM）智能体已经从生成回复发展到进行多步决策，然而大多数规划框架都假设信息是完全的：参与者是诚实的，且所有与决策相关的信息均已公开。现实中的交互往往是不完全信息的，例如谈判、拍卖和策略性对话等场景，其中其他参与者的收益相关属性构成了隐藏类型，且其公开行为可能故意误导他人。我们的分析表明，传统方法在此类场景下性能急剧下降，其中ReAct损失超过20%的性能。直接向LLM询问对手的隐藏状态被证明是不准确、过度自信且随证据积累而不稳定的。此外，仅有准确的信念本身并不足够，因为将其作为提示文本提供时，通常会在决策时将其坍缩为最可能的类型，使得剩余的不确定性未能被用于动作选择。因此我们提出……

    arXiv:2612.36504v1 Announce Type: new  Abstract: Large language model (LLM) agents have progressed from generating responses to making multi-step decisions, yet most planning frameworks assume complete information: participants are truthful and all decision-relevant information is exposed. Real interaction is often incomplete-information, as in negotiation, auctions, and strategic dialogue, where other participants' payoff-relevant attributes form a hidden type and public behavior may deliberately mislead. Our analysis shows that conventional methods degrade sharply in such settings, with ReAct losing over 20% of its performance. Directly querying the LLM for the opponent's hidden state proves inaccurate, overconfident, and unstable as evidence accumulates. Furthermore, an accurate belief is in itself insufficient, since supplying it as prompt text typically collapses it to the most likely type at decision time, leaving remaining uncertainty unused in action selection. We therefore pro
    
[^144]: 你是智能体吗？基于O-RAN dApps的MAC层LLM智能体流量检测

    Are You an Agent? MAC-Layer Detection of LLM-Agent Traffic with O-RAN dApps

    [https://arxiv.org/abs/2612.36490](https://arxiv.org/abs/2612.36490)

    该论文提出利用O-RAN dApps在MAC层逐PDU检测LLM智能体流量：通过自定义E3服务模型将每个MAC PDU记录从gNB流式导出，即使流量完全加密，也能凭借智能体推理循环的毫秒级节奏特征识别这类流量，从而支持差异化的RAN处理策略。

    

    大语言模型（LLM）智能体是一种新型的流量来源：它们自主地串联模型调用与工具调用，步骤之间没有任何人工参与。能够识别这种流量的无线接入网（RAN）可以采用特定策略来处理它（例如专用调度或网络切片）。然而，诸如加密客户端Hello（ECH）和基于HTTPS的DNS（DoH）等数据包加密技术，使gNB无法利用载荷或服务器名称进行流量分类。尽管如此，智能体的特征签名在于其推理循环——它会在毫秒级时间内对每个响应做出反应。在RAN内部，这种节奏在gNB的单个MAC协议数据单元（PDU）层面的活动中是可见的，但在导出给O-RAN xApps的聚合KPI中却丢失了。为了捕捉这一特征，我们做出了两项贡献。首先，我们在OpenAirInterface中实现了一个自定义的E3服务模型，将每个MAC PDU对应的一条记录流式传输到O-RAN dApp。其次，我们设计了一个d（摘要在此处截断）

    arXiv:2612.36490v1 Announce Type: new  Abstract: Large Language Model (LLM) agents are a new kind of traffic source: they autonomously chain model calls and tool invocations, with no human in the loop between steps. A Radio Access Network (RAN) that recognizes this traffic could handle it with specific policies (e.g., dedicated scheduling or slicing). However, packet encryption, such as Encrypted Client Hello and DNS over HTTPS, prevents the gNB from using payload or server names for traffic classification. Nevertheless, the signature of an agent lies in its reasoning loop, which reacts to each response within milliseconds. Within the RAN, this rhythm is visible in the activity of the gNB at the level of individual MAC Protocol Data Units (PDUs), but is lost in the aggregated KPIs exported to O-RAN xApps. To capture it, we make two contributions. First, we implement in OpenAirInterface a custom E3 service model that streams one record per MAC PDU to an O-RAN dApp. Second, we design a d
    
[^145]: 面向相机网络中偏移鲁棒检索的反事实稀疏匹配

    Counterfactual Sparse Matching for Shift-Robust Retrieval in Camera Networks

    [https://arxiv.org/abs/2612.36485](https://arxiv.org/abs/2612.36485)

    提出CoMPASS重排序器，通过“环境孪生/事件孪生”成对干预训练、原型路由的稀疏支持以及带延迟机制的干预边际，使相机网络检索能够区分事件变化与环境变化，实现对光照、相机、传感器等偏移的鲁棒检索与警报决策。

    

    物联网中的视觉感知贯穿于检索过程：一个冻结的视觉-语言嵌入模型为文本查询或自动警报召回候选相机帧，再由重排序器对其进行排序。重排序器会混淆共享同一场景但仅在某一关系上不同的图像，并把光照、相机或传感器的变化误判为事件的变化，因为密集相似度会对每个嵌入坐标上的证据求和，而环境所占据的坐标比事件更多。我们提出CoMPASS，一个通过成对干预训练的重排序器：来自同步相机和经验证的图像编辑的“环境孪生”在保持事件固定的情况下改变环境；“事件孪生”则相反。两个孪生目标提供了对环境偏移的鲁棒性；原型路由的稀疏支持使评分器可缓存并放大了这种鲁棒性；而带有延迟机制的干预边际将评分转化为警报决策，可求解为一个成本的……（原文摘要在此处截断）

    arXiv:2612.36485v1 Announce Type: cross  Abstract: Visual sensing in the Internet of Things runs through retrieval: a frozen vision-language embedding recalls candidate camera frames for a text query or an automatic alert, and a reranker orders them. The reranker confuses images that share a scene and differ in one relation, and mistakes a change of illumination, camera, or sensor for a change of event, because a dense similarity sums evidence over every embedding coordinate and the environment occupies more of them than the event. We propose CoMPASS, a reranker trained with paired interventions: environment twins, from synchronized cameras and validated image edits, hold the event fixed and change the environment; event twins do the reverse. Two twin objectives supply the robustness to environment shift, prototype-routed sparse supports make the scorer cacheable and enlarge that robustness, and an interventional margin with deferral turns the score into an alert decision solved as a c
    
[^146]: ExecDroid：一个面向高效移动自动化的状态感知编译与执行框架

    ExecDroid: A State-Aware Compilation and Execution Framework for Efficient Mobile Automation

    [https://arxiv.org/abs/2612.36465](https://arxiv.org/abs/2612.36465)

    ExecDroid提出一种端云协同框架，将交互轨迹编译为带有结构化控制流和状态约束的可重用智能体执行程序（AEP），实现无需反复在线MLLM推理的状态感知闭环设备端执行，大幅提升移动自动化效率。

    

    多模态大语言模型的最新进展使移动GUI智能体能够自主执行复杂任务。然而，现有智能体主要遵循基于ReAct的范式，反复调用多模态大语言模型进行感知、推理和动作生成，导致显著的延迟和token消耗。记忆增强方法虽然可以重用交互轨迹，但仍需逐步进行MLLM推理；基于可重用流程的方法减少了推理开销，但通常执行灵活性有限或需要额外模型的参与。我们提出ExecDroid，一个端云协同框架，将交互轨迹编译为可重用的智能体执行程序，以实现高效的移动自动化。AEP以结构化控制流、参数和状态约束的形式编码可执行的GUI逻辑，从而支持状态感知的闭环设备端执行，无需重复的在线MLLM推理。

    arXiv:2612.36465v1 Announce Type: new  Abstract: Recent advances in Multimodal Large Language Models (MLLMs) have enabled mobile GUI agents to autonomously perform complex tasks. However, existing agents predominantly follow the ReAct-based paradigm, repeatedly invoking MLLMs for perception, reasoning, and action generation, incurring substantial latency and token consumption. Memory-augmented approaches reuse interaction trajectories but still require step-by-step MLLM reasoning. Reusable procedure-based approaches reduce reasoning overhead but often offer limited execution flexibility or require additional model involvement. We propose ExecDroid, a device-cloud collaborative framework that compiles interaction trajectories into reusable Agentic Execution Programs (AEPs) for efficient mobile automation. AEPs encode executable GUI logic with structured control flows, parameters, and state constraints, enabling state-aware closed-loop on-device execution without repeated online MLLM rea
    
[^147]: FlashRobo：通过实时推理让你的VLM成为机器人策略

    FlashRobo: Your VLM is a Robot Policy via Real-Time Reasoning

    [https://arxiv.org/abs/2612.36461](https://arxiv.org/abs/2612.36461)

    FlashRobo通过高效推理后训练、专用草稿模型多token预测和双GPU解码megakernel三个组件，使开放VLM机器人策略实现近实时推理与行动，大幅降低推理延迟的同时提升了任务成功率。

    

    开放视觉语言模型（VLM）作为机器人策略在LIBERO、LIBERO-Pro、RoboDojo和RoboLab-120等具身基准上展现出强大的性能和泛化能力。然而，它们往往“想得太多”：平均每次决策需要超过3200个推理token，即使部署在GB300上，每个动作也会产生超过4秒的延迟。在本报告中，我们提出了FlashRobo，这是一个让开放VLM策略进行近实时推理和行动的通用框架。FlashRobo包含三个组件：用于高效推理的后训练方案、用于训练专用草稿模型以实现多token预测的方案，以及扩展到双GPU的解码megakernel。后训练将每个回合生成的token数量削减至基础策略的0.66倍，同时将成功率提高4.4个百分点（以上均为四个基准和两种预算下的平均值）；草稿模型将接受长度从3.2提升至4.06；megakernel运行解码……

    arXiv:2612.36461v1 Announce Type: cross  Abstract: Open vision-language models (VLMs) show strong performance and generalization as robot policies on embodied benchmarks such as LIBERO, LIBERO-Pro, RoboDojo, and RoboLab-120. However, they often think too much: more than 3,200 reasoning tokens per decision on average, which leads to over 4 s of latency per action even when served on a GB300. In this report, we present FlashRobo, a general framework that lets an open VLM policy reason and act in near real time. FlashRobo has three components: a post-training recipe for efficient reasoning, a recipe for training a dedicated draft model for multi-token prediction, and a decode megakernel extended to two GPUs. Post-training cuts the generated tokens per episode to 0.66x those of the base policy while raising the success rate by 4.4 points, both on average over four benchmarks and two budgets, the draft model raises the acceptance length from 3.2 to 4.06, and the megakernel runs a decoding s
    
[^148]: PIVOT：基于视觉-语言-动作表征的参考校准任务进度估计

    PIVOT: Reference-Calibrated Progress from Vision-Language-Action Representations

    [https://arxiv.org/abs/2612.36440](https://arxiv.org/abs/2612.36440)

    PIVOT利用冻结的视觉-语言-动作（VLA）表征并结合单次成功示范，无需训练额外奖励模型即可构建细粒度的机器人操作任务进度反馈，有效区分视觉相似但进度不同的状态。

    

    细粒度任务进度估计是机器人操作过程奖励建模的核心：反馈必须能够识别诸如“完成抓取”这类里程碑，并区分“持续抓握”与“物体滑落”等状态。现有的进度估计器往往只能跟踪执行过程的宏观时间轨迹，却难以区分视觉上相似但任务进度差异显著的状态。我们提出PIVOT，利用冻结的视觉-语言-动作（VLA）表征并结合单次成功示范来构建细粒度的进度反馈。其核心机制将从这些表征中推断出的任务阶段与表征和参考轨迹的整体一致性强度相结合。成功示范同时提供了进度坐标与校准目标，将两种信号融合为单一的进度函数，无需训练单独的奖励模型。该方法在官方LIBERO基准上针对局部操作状态增益进行了评估……

    arXiv:2612.36440v1 Announce Type: cross  Abstract: Fine-grained task-progress estimation is central to process reward modeling for robot manipulation: feedback must recognize milestones such as securing a grasp and distinguish continued holding from an object slipping. Existing progress estimators often track the broad temporal arc of an execution yet struggle to separate visually similar states with markedly different task progress. We introduce PIVOT, which constructs fine-grained progress feedback from frozen vision-language-action (VLA) representations using a single successful demonstration. Its core mechanism combines the task stage inferred from these representations with their overall strength of agreement with the reference trajectory. The demonstration provides both the progress coordinate and the calibration targets, combining both signals into a single progress function without training a separate reward model. Evaluated on local manipulation state gains in official LIBERO 
    
[^149]: UAMCoord：面向按需网络级eVTOL服务调度的时空强化学习

    UAMCoord: Spatiotemporal Reinforcement Learning for On-Demand Network-Level eVTOL Service Scheduling

    [https://arxiv.org/abs/2612.36439](https://arxiv.org/abs/2612.36439)

    提出UAMCoord——一种结构感知的时空强化学习框架，通过OD对齐的异构状态表示、选择性状态空间建模与动作掩码，将网络级eVTOL派遣建模为受约束的跨期调度问题，实现即时服务与未来网络运力的联合优化。

    

    按需城市空中交通需要在随机需求下，协调规模有限的电动垂直起降飞行器机队来服务相互竞争的起讫点（OD）需求。每次派遣在服务当前乘客的同时，还需确定飞机在完成依赖于航线的飞行、周转和充电作业后将于何时何地重新可用，从而将即时服务与未来网络运力耦合在一起。我们将网络级eVTOL派遣问题表述为一个受约束的跨期服务调度问题，并提出UAMCoord——一种结构感知的时空强化学习框架。UAMCoord构建与OD对齐的异构需求、垂直机场与机队状态表示，利用选择性状态空间建模来捕捉需求动态和延迟的飞机回收过程，并通过动作掩码将学习到的服务优先级转化为可行的调度决策。实验在三个……（原文摘要在此处被截断）

    arXiv:2612.36439v1 Announce Type: new  Abstract: On-demand urban air mobility requires the coordination of a limited fleet of electric vertical takeoff and landing (eVTOL) aircraft across competing origin-destination (OD) services under stochastic demand. Each dispatch serves current passengers while determining when and where the aircraft becomes available after route-dependent flight, turnaround, and charging operations, thus coupling immediate service with future network capacity. We formulate network-level eVTOL dispatching as a constrained intertemporal service-scheduling problem and propose UAMCoord, a structure-aware spatiotemporal reinforcement learning framework. UAMCoord constructs OD-aligned representations of heterogeneous demand, vertiport, and fleet states, uses selective state-space modeling to capture demand dynamics and delayed aircraft recovery, and converts learned service priorities into feasible dispatch decisions through action masking. Experiments on three- and f
    
[^150]: 面向潜在世界模型的状态-读出解耦

    State-Readout Decoupling for Latent World Models

    [https://arxiv.org/abs/2612.36436](https://arxiv.org/abs/2612.36436)

    本文提出状态-读出解耦（SRD），将潜在世界模型的展开预测对象从递归潜在预测链改为时域级隐藏状态轨迹，使未来潜在状态仅作为读出结果而不再作为后续转移的输入，从而避免预测误差在递归转移中累积传播。

    

    无重建的潜在世界模型通常通过将每个预测出的潜在状态递归地输入单步转移模型来构建多步轨迹。由于同一个潜在状态既充当预测器的读出结果，又作为下一步转移的输入，预测误差会直接反馈并影响后续的动力学过程。我们提出状态-读出解耦，围绕一个规划时域长度的循环隐藏状态序列重新构建展开过程，并从该序列中读出未来的潜在状态，而不将其重复用作后续转移的输入。因此，SRD 将原生预测对象从递归构建的潜在预测链转变为时域级别的隐藏状态轨迹。我们通过一个相匹配的隐藏状态展开预测器来实现这一公式化：GRU 在完整的动作时域上推进隐藏状态序列，同时一个共享读出层将每个隐藏状态映射为面向规划器的潜在预测（摘要在此处被截断）。

    arXiv:2612.36436v1 Announce Type: new  Abstract: Reconstruction-free latent world models commonly construct multi-step trajectories by recursively feeding each predicted latent into a one-step transition model. Because the same latent serves as both a predictor readout and the input to the next transition, prediction errors are directly returned to later dynamics. We propose State-Readout Decoupling (SRD), which reformulates rollout around a planning-horizon sequence of recurrent hidden states and reads out future latents from this sequence without reusing them as inputs to subsequent transitions. SRD therefore changes the native prediction object from a recursively constructed chain of latent predictions to a horizon-level hidden state trajectory. We realize this formulation with a matched hidden state rollout predictor: a GRU advances the hidden state sequence over the full action horizon, while a shared readout maps every hidden state to a planner-facing latent prediction under hori
    
[^151]: 神经符号临床系统中不完善证据下的决策稳健性

    Decision Robustness under Imperfect Evidence in Neuro-Symbolic Clinical Systems

    [https://arxiv.org/abs/2612.36429](https://arxiv.org/abs/2612.36429)

    该论文提出了经过形式化验证的Rust框架MedRust，用于审计神经符号临床系统在不完善证据下的决策稳健性，发现了22个传统重放测试无法暴露的证据处理与规则实现缺陷。

    

    临床决策系统有时必须在证据不完整或矛盾时暂缓给出结论；同时，当证据得到强化时，系统也必须保留已有充分依据的结论。我们研究了神经符号系统在不完善证据下的决策稳健性，这类系统将临床规则应用于由语言模型提取的观察结果。我们提出了MedRust，一个经过形式化验证的Rust框架，它既能检查单个证据状态，也能检查决策如何响应证据的特定变化。对八种癌症类型的审计揭示了证据处理和规则实现中的22个不同缺陷。在1,102个历史临床状态上，被评估的引擎在全部3,306个组件输出上保持一致，然而重放测试却未能暴露这22个缺陷中的任何一个。在对乳腺癌和前列腺癌记录进行重复语言模型提取的两项分析中，确定性与不确定性结果之间的转换次数超过了不同精确编码之间的变化次数。

    arXiv:2612.36429v1 Announce Type: new  Abstract: Clinical decision systems must sometimes withhold a conclusion when evidence is incomplete or contradictory. They must also preserve a justified conclusion when the evidence strengthens. We study decision robustness under imperfect evidence in neuro-symbolic systems that apply clinical rules to observations extracted by language models. We introduce MedRust, a formally verified Rust framework that checks both individual evidence states and how decisions respond to specified changes in evidence. An audit across eight cancer types reveals 22 distinct defects in evidence handling and rule implementation. Across 1,102 historical clinical states, the evaluated engines agree on all 3,306 component outputs, yet replay exposes none of the 22 defects. In two analyses of repeated language-model extractions from breast and prostate cancer records, transitions between determinate and uncertain outcomes outnumber changes between distinct exact codes 
    
[^152]: 一个提示词能代表一个物理场景吗？通过提示词集合进行物理评估

    Does One Prompt Represent a Physical Scenario? Physics Evaluation through Prompt Sets

    [https://arxiv.org/abs/2612.36424](https://arxiv.org/abs/2612.36424)

    该论文揭示现有物理评估基准用单一提示词表示场景导致评估结果对措辞高度敏感（仅重写提示词就会改变超过三分之一的得分、13.3%的通过判定以及大多数模型的排名），并提出用语义等价的提示词集合替代单一提示词以实现更鲁棒的视频生成模型物理评估。

    

    评估视频生成模型是否理解物理世界至关重要，因为对物理的理解是它们被用作世界模型的前提。现有的物理基准测试通过描述物理场景的文本提示生成视频，并对其物理合理性进行评分。然而，尽管每个场景可以用许多语义和物理上等价的方式来描述，现有基准却只用单个提示词来表示每个场景。我们证明这种单提示词设计使得评估结果对提示词的选择高度敏感。我们利用大语言模型在保持语义和物理内容不变的前提下重写基准测试中的提示词，并在固定随机种子的条件下，在VideoPhy-2和PhyGenBench上评估了五个视频生成模型。仅重写提示词就会使35.5%和35.7%的案例的物理得分发生变化，使13.3%的官方通过判定发生翻转，并在每个基准上改变5个模型中4个的排名。为解决这一问题，我们提出了提示词集合（Prompt Sets）方法，以实现更鲁棒的物理评估。

    arXiv:2612.36424v1 Announce Type: cross  Abstract: Evaluating whether video generation models understand the physical world is essential, since physical understanding is a prerequisite for their use as world models. Existing physics benchmarks generate a video from a text prompt describing a physical scenario and score its physical plausibility. However, each scenario is represented by a single prompt, although it can be described in many semantically and physically equivalent ways. We show that this single-prompt design makes the evaluation sensitive to the choice of prompt. Using a large language model, we rewrite benchmark prompts while preserving their semantics and physics, and evaluate five video generation models on VideoPhy-2 and PhyGenBench with fixed seeds. Rewriting alone changes the physical score in 35.5% and 35.7% of cases, flips the official pass decision in 13.3%, and changes the point ranking of 4 of the 5 models on each benchmark. To address this, we propose Prompt Se
    
[^153]: EvolveSPI：一种面向具身智能体社会主动智能的自递归多智能体框架

    EvolveSPI: A Self-Recursive Multi-Agent Framework for Social Proactive Intelligence in Embodied Agents

    [https://arxiv.org/abs/2612.36417](https://arxiv.org/abs/2612.36417)

    提出了EvolveSPI——首个基于递归自我改进的多智能体框架，通过多轮社会经验积累与专用RSI调节机制对社会规范形成和检索的调控，使具身智能体获得社会主动智能。

    

    社会主动智能是具身智能体超越单纯任务完成的能力，使它们能够感知微妙的社会情境并依据社会规范行事。然而，大多数现有的具身智能体难以真正理解或主动应用SPI所要求的社会规范。借鉴社会学习理论——该理论认为人类通过反复试错和累积反馈来提升社交能力——这种迭代的、经验驱动的改进方式使递归自我改进成为实现SPI的天然范式。为此，我们提出了EvolveSPI，这是首个面向SPI的多智能体RSI框架。在该框架中，一组智能体在连续的多轮过程中逐步积累社会经验，回顾先前的决策以完善自身的判断。一个专用的RSI调节机制对社会规范的形成与检索方式进行调控，引导智能体避免重复出现错误。

    arXiv:2612.36417v1 Announce Type: new  Abstract: Social Proactive Intelligence (SPI) is the capacity of embodied agents to transcend mere task completion, enabling them to perceive nuanced social contexts and act in accordance with social conventions. However, most existing embodied agents fall short of truly understanding or proactively applying the social norms demanded by SPI. Drawing on Social Learning Theory, which posits that humans refine social competence through repeated trial-and-error and cumulative feedback, this iterative, experience-driven refinement makes Recursive Self-Improvement (RSI) a natural paradigm for SPI. To this end, we propose EvolveSPI, the first multi-agent RSI framework for SPI. In this framework, a cohort of agents incrementally accumulates social experience over successive rounds, revisiting prior decisions to refine their judgments. A dedicated RSI harness modulates how social norms are formulated and retrieved, steering agents away from recurring error
    
[^154]: DualLog：用于多模态脑电-肌电分类的双视角对数包络特征

    DualLog: Dual View Log Envelope Features for Multimodal EEG-EMG Classification

    [https://arxiv.org/abs/2612.36401](https://arxiv.org/abs/2612.36401)

    DualLog通过基于经过时间和活动进程的双视角对数包络特征来描述信号振幅随时间的变化，在字母书写的脑电单独分类任务中取得了最高的平均准确率。

    

    脑电图（EEG）和肌电图（EMG）记录捕捉了手写过程中运动活动的不同方面。两者的联合使用需要能够保留两种信号中有信息模式的预处理方法。除了空间和频谱关系之外，活动强度随时间的变化也可能为字符识别提供互补信息。因此，我们提出了DualLog，该方法通过基于经过时间和活动进程这两个视角来描述信号振幅随时间的变化。我们收集了21名参与者自定节奏书写26个字母时的同步EEG和EMG记录。我们在统一的参与者特定分类协议下，分别使用单独的EEG输入和组合的EEG-EMG输入评估识别性能，比较了成对包络库、改进的多变量功率频率（MPF）特征、DualLog以及MPF+DualLog。DualLog在仅使用EEG时取得了最高的平均准确率，……

    arXiv:2612.36401v1 Announce Type: new  Abstract: Electroencephalogram (EEG) and electromyogram (EMG) recordings capture different aspects of motor activity during handwriting. Their combined use requires preprocessing that preserves informative patterns from both signals. In addition to spatial and spectral relationships, changes in activity strength over time may provide complementary information for character recognition. We therefore propose DualLog, which describes these changes in amplitude over time through two views based on elapsed time and activity progression. We collected synchronized EEG and EMG recordings from 21 participants performing self paced handwriting of 26 letters. We evaluated recognition using EEG alone and combined EEG-EMG inputs under a common participant specific classification protocol, comparing a pair envelope bank, adapted multivariate power frequency (MPF) features, DualLog, and MPF+DualLog. DualLog gives the highest mean accuracy using EEG alone, while 
    
[^155]: CR-PFN：竞争风险场景下累积发病率的上下文预测

    CR-PFN: In-Context Prediction of Cumulative Incidence under Competing Risks

    [https://arxiv.org/abs/2612.36398](https://arxiv.org/abs/2612.36398)

    CR-PFN是一种仅用合成数据训练的先验数据拟合网络，通过上下文学习在竞争风险场景下一次前向传播即可预测2至6种原因的累积发病率函数，其预测精度超越了原因特定Cox回归和逐原因应用的SurvivalPFN。

    

    当受试者可能因多种互斥原因之一而发生事件时，研究者关注的核心指标是每种原因的累积发病率函数（CIF），但目前的竞争风险模型需要对每个数据集单独拟合，且在小规模队列上并不可靠。我们提出了CR-PFN，这是一种仅在合成任务上训练的先验数据拟合网络：它将新数据集中含删失的训练行作为上下文读取，并在一次前向传播中返回两至六种原因的连贯CIF。该方法结合了以下设计：一种合成先验，使任务中所有原因特定风险函数由同一公式生成并在原因之间共享结构；一种将时间与原因置于同一概率单纯形上的输出形式；以及精确的闭式训练目标。在12个留出数据集上，CR-PFN将原因特定Cox回归的积分Brier分数降低了3.2%（12个数据集中的10个表现更优），并且在全部六项指标上都优于对每种原因单独应用一次的单事件模型SurvivalPFN；

    arXiv:2612.36398v1 Announce Type: cross  Abstract: When a subject can fail from one of several mutually exclusive causes, the quantity of interest is the cumulative incidence function (CIF) of each cause, but current competing-risk models are fitted to every dataset separately and are unreliable on small cohorts. We present CR-PFN, a prior-data fitted network that is trained on synthetic tasks only, reads the censored training rows of a new dataset as context, and returns coherent CIFs of two to six causes in one forward pass. It combines a synthetic prior that draws all cause-specific hazards of a task from one formula with shared structure between causes, an output that places time and cause on one probability simplex, and exact closed-form training targets. On 12 held-out datasets, CR-PFN lowers the integrated Brier score of cause-specific Cox regression by 3.2\% (better on 10 of 12), and it is better than the single-event SurvivalPFN applied once per cause on all six metrics; the g
    
[^156]: 自动简答题评分的决策模型

    Decision Model for Automatic Short Answer Grading

    [https://arxiv.org/abs/2612.36396](https://arxiv.org/abs/2612.36396)

    决策模型Jev以约十分之一的延迟（约20毫秒）达到与前沿大语言模型相当的评分准确率，结合原子化且明确的评分标准设计，可实现快速、低成本、可扩展的自动简答题评分。

    

    由于生成式大语言模型（LLM）在生产环境中响应延迟高且成本高昂，自动简答题评分（ASAG）在多样化学生答案上的规模化应用仍面临挑战。决策模型通过将评估任务构建为对封闭选项的直接分类，提供了一种快速、低成本的替代方案。尽管前沿LLM能够达到很高的评分准确率，但其延迟为200-800毫秒（推理时间），且对数据集分布偏移较为敏感。我们在ASAG2024基准数据集和全新的BetterEd2026口语测评数据集上评估了决策模型（Jev和Laya）与LLM。结果表明，Jev在大约十分之一的延迟（约20毫秒）下达到了与LLM相当的评分准确率（MAE约0.20）。我们还发现，编写原子化且明确的评分标准能够使Jev与人类评分之间达到中等程度的一致性（Cohen's kappa = 0.54）。总体而言，这些发现凸显了将决策模型与精心设计的评分标准相结合的潜力，从而实现快速且可扩展的自动简答题评分模型。

    arXiv:2612.36396v1 Announce Type: new  Abstract: Scaling Automated Short Answer Grading (ASAG) across diverse student responses remains challenging because generative Large Language Models (LLMs) have high response latency and cost in production. Decision Models (DMs) offer a fast, low-cost alternative by framing assessment as direct classification over closed options. While frontier LLMs achieve high grading accuracy, they have 200-800 ms latency (inference time) and are sensitive to dataset shift. We evaluated DMs (Jev and Laya) and LLMs on the ASAG2024 benchmark and the novel BetterEd2026 oral-assessment dataset. Jev matched LLM accuracy (MAE ~ 0.20) at roughly one-tenth the latency (~20 ms). We also show that writing rubrics that are atomic and explicit yields moderate agreement between Jev and human ratings (Cohen's kappa = 0.54). Overall, these findings highlight the potential of pairing Decision Models with careful rubric design to enable fast and scalable ASAG models for conver
    
[^157]: Firefly：面向位精确并行端侧部署的无乘法器脉冲状态空间模型

    Firefly: Multiplier-Free Spiking State-Space Models for Bit-Exact Parallel On-Device Deployment

    [https://arxiv.org/abs/2612.36394](https://arxiv.org/abs/2612.36394)

    Firefly提出了一个完全无乘法器的脉冲驱动状态空间模型，在真实神经形态芯片上实现了位精确的并行整数端侧部署，且无需重新训练即可达到与使用乘法的int8版本几乎相同的精度。

    

    脉冲神经网络承诺实现无乘法器的推理，但实际上其递归和投影运算仍然执行真正的乘法，且其宣称的高效率是模拟所得，而非在硬件上实测得到。我们提出了Firefly，一个脉冲驱动的状态空间模型，将其部署为完全无乘法器的整数流水线，并在真实的神经形态片上系统（SoC）上实现位精确。每一个重型权重层都只消耗二进制脉冲，且块间残差本身就是一个脉冲流，因此主干网络仅需累加运算；随后用两项2的幂次相加消除了最后的标量乘法，使脉冲核心中不再存在任何乘法器，无需重新训练，且与使用乘法的int8精度相比仅相差+0.42/+0.13/-0.11个百分点。两项设计选择使该部署既精确又可并行：一个是写成定点迭代的门控软重置核心，使得训练中使用的并行扫描与推理中使用的顺序扫描能够计算出相同的递归……（摘要原文在此处截断）

    arXiv:2612.36394v1 Announce Type: cross  Abstract: Spiking neural networks promise multiplier-free inference, but in practice their recurrences and projections still perform real multiplies, and the claimed efficiency is simulated rather than measured on hardware. We present Firefly, a spike-driven state-space model that we deploy as a fully multiplier-free integer pipeline, bit-exact on a real neuromorphic system-on-chip (SoC). Every heavy weight layer consumes binary spikes and the inter-block residual is itself a spike stream, so the backbone is accumulate-only; two-term additive powers of two then remove the last scalar multiplies, leaving no multiplier anywhere in the spike core, without retraining and within +0.42/+0.13/-0.11 pp of multiply-using int8 accuracy. Two design choices make this deployment exact and parallel: a gated soft-reset core written as a fixed-point iterate, so the parallel scan used in training and the sequential sweep used at inference evaluate the same recur
    
[^158]: ForceDuplex：能在行动过程中聆听、感知力觉并实时修订的全双工力感知机器人智能体

    ForceDuplex: Full-Duplex Force-Aware Robot Agents that Listen, Feel and Revise While Acting

    [https://arxiv.org/abs/2612.36391](https://arxiv.org/abs/2612.36391)

    ForceDuplex 提出了一种全双工力感知机器人智能体框架，通过语义-物理契约、生成中的交错机制和力门控动作选择，使机器人在运动和接触过程中能实时接收新指令、感知力反馈并动态修订目标。

    

    许多机器人智能体只有在当前动作或推理步骤结束后才处理新指令。我们提出了 ForceDuplex，一个全双工机器人智能体，它能在运动和接触过程中同时整合语言、视觉和力反馈。通过一个语义-物理契约，视觉语言模型（VLM）可以借助带版本号、有时限且可撤销的命令来引导快速的本地控制器。生成中的交错机制允许新指令和接触证据在解码过程中进入同一个 VLM 上下文。该智能体通过有范围限定的更新来修订目标，这些更新可以引用物体的力历史。一次预热过程将场景编译为一组可变大小的动作嵌入。一个仅 2.6 MB 的力门控指针头在这些动作中进行选择，无需固定的动作词汇表。混合接触求解器会向智能体报告卡滞和不可行情况，触发撤退、重新观察和重新进入。在 432 组配对的 MuJoCo 任务中，完整的 ForceDuplex 取得了……（摘要原文在此截断）

    arXiv:2612.36391v1 Announce Type: cross  Abstract: Many robot agents process new instructions only after the current action or inference step ends. We introduce ForceDuplex, a full-duplex robot-use agent that integrates language, vision and force feedback while moving and in contact. A semantic-physical contract lets a vision-language model (VLM) steer a fast local controller through versioned, time-limited and revocable commands. In-generation interleaving allows new instructions and contact evidence to enter the same VLM context during decoding. The agent revises its goal through scoped updates that can refer to an object's force history. A warm-up pass compiles the scene into a variable-size set of action embeddings. A 2.6 MB force-gated pointer head selects among these actions without a fixed action vocabulary. A hybrid contact solver reports stalls and infeasibility to the agent, triggering retreat, re-observation and re-entry. Across 432 paired MuJoCo tasks, full ForceDuplex achi
    
[^159]: 通过对话进行芯片设计：从RTL到版图的125 mm² NPU阵列

    Chip Design by Conversation: A 125 mm^2 NPU Array from RTL to Layout

    [https://arxiv.org/abs/2612.36377](https://arxiv.org/abs/2612.36377)

    一名没有芯片设计背景的人仅通过与LLM对话和开源工具，完成了包含262,144个MAC的125 mm² NPU阵列芯片从RTL到GDSII版图的完整实现，其中时序收敛修复比设计生成更为困难。

    

    我们报告了一项由没有芯片设计背景的人员完成的芯片实现工作，该人员仅通过与大型语言模型（Anthropic Claude Opus 5.5）对话并仅使用开源工具来完成。该模型编写并验证了Transformer NPU的RTL，并利用Yosys和OpenROAD驱动其GEMM阵列从RTL到GDSII的四层层次化实现。该阵列在125 mm²的ASAP7裸片上集成了262,144个MAC单元，由128个相同瓦片的副本构成。最终版图在慢角和典型角满足700 MHz的建立时间要求，在快角满足保持时间要求，且在提取寄生参数后顶层没有转换、电容、扇出和布线器DRC违规。最困难的部分不是生成设计，而是完成收敛。时序收敛后，顶层仍存在553个最大转换违规。第一轮修复后剩余347个。第二轮将驱动器尺寸调整与完整重新实现相结合后剩余286个，其中271个在上一轮中并未违规（摘要在此处被截断）。

    arXiv:2612.36377v1 Announce Type: cross  Abstract: We report a chip implementation carried out by a person with no chip-design background, working only through chat with an LLM (Anthropic Claude Opus 5.5), using only open-source tools. The model wrote and verified the RTL of a transformer NPU and drove a four-level hierarchical implementation of its GEMM array from RTL to GDSII with Yosys and OpenROAD. The array has 262,144 MACs on a 125 mm^2 ASAP7 die and is built from 128 copies of one tile. The final layout meets setup at 700 MHz in the slow and typical corners and hold in the fast corner, with zero top-level transition, capacitance, fanout, and router DRC violations under extracted parasitics. The hardest part was not generating the design but closing it. After timing closure, 553 max-transition violations remained at the top level. A first repair round left 347. A second, which combined driver upsizing with a full re-implementation, left 286, of which 271 had not violated in the p
    
[^160]: 线性欺骗探针究竟检测到了什么？

    What Do Linear Deception Probes Actually~Detect?

    [https://arxiv.org/abs/2612.36358](https://arxiv.org/abs/2612.36358)

    该论文发现广泛使用的线性欺骗探针实际检测的是指令诱发的“人格状态”而非模型输出的真实性，并提出了一种固定指令框架、对比真假后续回答的匹配差异构建方法，以更准确地检测欺骗行为。

    

    在语言模型激活上训练的线性探针能够在多种设置中检测策略性欺骗，但其性能在不同任务和层之间差异显著，这引发了一个根本性问题：线性欺骗探针究竟检测到了什么？我们证明，一种广泛使用的表示工程构建方法主要捕捉的是由指令诱发的人格状态。其训练样本对在保持助手后续回答固定且真实的情况下，对比诚实指令与欺骗指令。受控干预实验揭示，探针分数对指令框架的敏感程度远高于对输出真实性的敏感程度。此外，良性的角色扮演指令在指令诱发的偏移中占了很大比重，这表明所学到的信号并非欺骗所特有。我们提出了一种匹配差异构建方法，在保持指令框架固定的情况下对比真实与虚假的后续回答。在12个（原文在此处截断）

    arXiv:2612.36358v1 Announce Type: new  Abstract: Linear probes trained on language-model activations can detect strategic deception across diverse settings, yet their performance varies substantially across tasks and layers, raising a fundamental question: \emph{what do linear deception probes actually detect?} We show that a widely used representation-engineering construction primarily captures an instruction-induced persona state. Its training pairs contrast honest and deceptive instructions while holding the assistant's continuation fixed and truthful. Controlled interventions reveal that probe scores are substantially more sensitive to instruction framing than to output truthfulness. Moreover, benign role-playing instructions account for much of the instruction-induced shift, indicating that the learned signal is not specific to deception. We introduce a matched-difference construction that contrasts true and false continuations while holding instruction framing fixed. Across 12 mo
    
[^161]: GPT-6.3 Astra 是否终结了医学影像领域任务专用模型的时代？跨多任务与多数据集的实证研究

    Does GPT-6.3 Astra End the Era of Task-Specific Models in Medical Imaging? An Empirical Study Across Multiple Tasks and Datasets

    [https://arxiv.org/abs/2612.36356](https://arxiv.org/abs/2612.36356)

    本文通过覆盖 19 个公开数据集与一个私有临床队列、横跨问答、报告生成、分类和分割四类任务的大规模实证研究发现，未经任务微调的 GPT-6.3 Astra 已能媲美甚至超越 41 个专用医学模型，预示医学影像任务专用模型的时代或将终结。

    

    医学图像分析长期以来依赖于针对单个任务开发的专用模型。日益强大的通用多模态大语言模型（MLLMs）如 GPT-6.3 Astra 的出现，引发了一个根本性问题：我们在医学影像领域还需要任务专用模型吗？为探究这一问题，我们开展了一项大规模、多数据集的实证研究，涵盖 19 个公开数据集和一个私有临床队列，在多模态问答、放射学报告生成、图像分类和分割四类任务上，将 GPT-6.3 Astra 与 41 个医学基线模型进行了比较。在未进行任务特定微调的情况下，Astra 在全部四项任务中均展现出卓越能力，超越了多个医学 MLLM，并可与专用模型相抗衡。最令人惊讶的是，Astra 能够直接生成解剖结构轮廓，在若干大器官上逼近最佳专用模型的性能，并超越了多个专用分割模型。

    arXiv:2612.36356v1 Announce Type: cross  Abstract: Medical image analysis has long relied on specialist models developed for individual tasks. The emergence of increasingly capable general-purpose multimodal large language models (MLLMs), such as GPT-6.3 Astra, raises a fundamental question: Do we still need task-specific models in medical imaging? To investigate this question, we conduct a large-scale, multi-dataset empirical study across 19 public datasets and a private clinical cohort, comparing GPT-6.3 Astra with 41 medical baselines across multimodal question answering, radiology report generation, image classification, and segmentation. Without task-specific fine-tuning, Astra demonstrates remarkable capabilities across all four tasks, outperforming several medical MLLMs and competing with specialized models. Perhaps most surprisingly, Astra can directly generate anatomical contours, approaching the best specialists on several large organs and surpassing multiple dedicated segmen
    
[^162]: SPARK：从基础模型表征到创意生成的可控反馈

    SPARK: From foundation-model representations to controllable feedback for creative ideation

    [https://arxiv.org/abs/2612.36348](https://arxiv.org/abs/2612.36348)

    SPARK框架无需微调，就能把冻结基础模型的内部表征转化为适应用户已有想法的可控创意提示，在替代用途任务中可有效预测并引导人类创意的独创性。

    

    语言模型能够评估开放性的人类想法，但如何解读这些评估背后的内部特征，并将其转化为可控的反馈，仍然是一个悬而未决的挑战。我们提出了SPARK（基于稀疏自编码器探测的可操作表征键），这是一个无需微调的框架，能够将冻结的基础模型读出转换为适应用户先前想法的提示选择器。SPARK通过密集表征对进行中的想法进行评分，并将读出权重投影到冻结的稀疏自编码器（SAE）特征上。随后，参考共激活图将激活的历史特征与未激活的目标特征联系起来，以检索具体的示例提示。在替代用途任务（AUT）中，SPARK能够预测人类独创性，区分针对更高与较低独创性的提示（正向提示与负向提示），并传递所需的目标特征。这些效应在两个模型家族中均得到复现，并扩展到了词语联想任务……（摘要原文在此处截断）

    arXiv:2612.36348v1 Announce Type: cross  Abstract: Language models can evaluate open-ended human ideas, but interpreting the internal features behind those evaluations and turning them into controllable feedback remains an open challenge. We introduce SPARK (Sparse-autoencoder Probing for Actionable Representation Keys), a framework that converts a frozen foundation-model readout into a cue selector adapted to a user's prior ideas without fine-tuning. SPARK scores ongoing ideas from dense representations and projects readout weights onto frozen sparse autoencoder (SAE) features. A reference coactivation graph then links active history features to inactive targets to retrieve concrete example cues. In the Alternative Uses Task (AUT), SPARK predicts human originality, separates cues targeting higher versus lower originality (positive versus negative cues), and delivers requested target features. These effects replicate across two model families and extend to word association tasks and sh
    
[^163]: 声音随接触而动：基于接触感知状态锚定的流式音视频生成

    Sound Follows Contact: Streaming Audio-Visual Generation with Contact-Aware State Grounding

    [https://arxiv.org/abs/2612.36346](https://arxiv.org/abs/2612.36346)

    论文提出Tora-live框架，通过在线维护接触感知的混合状态（物体运动学+显式接触相位变量）来抑制流式音视频生成中的“接触相位漂移”，使声音事件与刚体物理接触精确对齐。

    

    流式音视频生成要求声音事件与其对应的视觉成因保持对齐。在刚体场景中，声音的时序严格受物理接触支配，因此对细微的运动误差高度敏感。在自回归分块式rollout过程中，这些误差会在各个过渡阶段不断累积，表现为音频事件的延迟、缺失或虚假出现。我们将这种失效模式形式化为“接触相位漂移”，它在长时间跨度上不断加剧，导致接触时序的退化速度远快于感知质量的退化速度。为应对这一挑战，我们提出了Tora-live，一个面向以接触为主导的刚体场景、基于状态锚定的流式音视频生成框架。Tora-live在少步数分块因果生成器的基础上，引入了一个紧凑的接触感知混合状态，该状态将主导物体的运动学信息与显式的接触相位变量相结合。该状态通过轻量级的状态传播机制在线维护，接触……（原文摘要截断于此）

    arXiv:2612.36346v1 Announce Type: new  Abstract: Streaming audio-visual generation requires sound events to align with their corresponding visual causes. In rigid-body scenes, sound timing is strictly governed by physical contact, making it highly sensitive to subtle motion errors. Under autoregressive chunk-wise rollout, these errors accumulate across transitions and manifest as delayed, missing, or spurious audio events. We formalize this failure mode as contact-phase drift, which compounds over long horizons where contact timing degrades substantially faster than perceptual quality. To address this challenge, we present Tora-live, a state-grounded framework for streaming audio-visual generation in contact-dominated rigid-body scenes. Tora-live augments a few-step chunk-causal generator with a compact contact-aware hybrid state that combines dominant-object kinematics with explicit contact-phase variables. This state is maintained online through lightweight state propagation, contact
    
[^164]: 智能体基准测试的进展中有多少是可认证的？

    How Much of Agent-Benchmark Progress Is Certifiable?

    [https://arxiv.org/abs/2612.36344](https://arxiv.org/abs/2612.36344)

    该论文提出以比特为单位量化智能体基准测试中的选择代价，推导出可认证最小提升的精确公式（乘积 e 值可达到该极限），并应用于 SWE-bench Verified：新任务提升的符号可在 369 比特选择下得到认证，但新环境提升的认证代价要高得多。

    

    智能体基准测试既被用于构建系统，也被用于报告系统，因此所报告的提升是经过选择之后的提升。我们以比特为单位对选择进行计价，并追问哪些结论能够成立。基准测试分数可以支持两种论断：一是系统在来自基准测试自身环境的新任务上表现更好，二是系统在全新环境中表现更好。对于第二种论断，选择所需付出的代价要大得多。在 n 个环境和 b 比特选择的条件下，当每个环境都显现出提升时，可被认证的最小提升恰好为 c(2^((b+log₂(1/δ))/n)−1)，其中 c 是单个环境可能承受的最大损失。乘积 e 值可以达到这一极限，而任何有效的认证器在某些实例上都必须支付同样的 b/n 项。在 SWE-bench Verified 上，最佳分数上升了 74.8 分。对于新任务，这一提升得到了认证：在不假设任务难度的条件下，其符号经受住了 369 比特的选择；在支付任何比较所需的 15.0 比特之后，仍有 61.9 分得以保留。

    arXiv:2612.36344v1 Announce Type: new  Abstract: Agent benchmarks are used both to build systems and to report them, so a reported gain is a gain after selection. We charge selection in bits and ask which claims survive. A benchmark score can support two claims: that a system does better on new tasks from the benchmark's own environments, and that it does better in new environments. For the second claim, selection costs far more. With $n$ environments and $b$ bits of selection, the smallest gain that can be certified when every environment shows it is exactly $c(2^{(b+\log_2(1/\delta))/n}-1)$, where $c$ is the largest loss an environment may suffer. A product e-value attains this limit, and every valid certifier pays the same $b/n$ term on some instance. On SWE-bench Verified the best score rose by 74.8 points. For new tasks the rise is certified: its sign survives 369 bits of selection with no assumption on task difficulty, 61.9 points survive the 15.0 bits that pay for any comparison
    
[^165]: 一个评分通用所有：跨预训练分类器的鲁棒分布外检测

    One Score for All: Robust OOD Detection across Pretrained Classifiers

    [https://arxiv.org/abs/2612.36340](https://arxiv.org/abs/2612.36340)

    提出ONE方法，利用预训练类别信息统一组合logits与归一化特征空间高斯拟合的检测证据，并通过向分类器先验收缩经验类中心来稳健估计特征参考，从而在更换预训练分类器和小样本校准预算下都保持稳定的分布外检测性能。

    

    事后分布外（OOD）检测应当在不同预训练分类器和校准预算下保持有效。然而在实践中，预训练模型的更换可能会颠倒特征统计量对分布内（ID）/分布外（OOD）样本的排序，而基于类别相对参考的统计量在仅有少量样本估计时可能变得不可靠。我们提出ONE，一个通用的评分与拟合程序，它同时利用预训练的类别信息来组合检测证据并估计其参考。该方法将原始logits与归一化特征空间中的高斯形式拟合先在对应类别内组合，然后再进行池化。所得分数保留了每个分支的整体证据以及二者之间的软类别重叠，而非通过标量融合丢弃类别对应关系。我们根据样本数量和估计的不匹配程度，通过将经验类中心向分类器导出的先验收缩来估计特征参考，同时进行正则化……（摘要至此处截断）

    arXiv:2612.36340v1 Announce Type: new  Abstract: Post-hoc out-of-distribution (OOD) detection should remain useful across pretrained classifiers and calibration budgets. In practice, however, changes in the pretrained model can reverse the in-distribution (ID)/OOD ordering of feature statistics, while class-relative references can become unreliable when estimated from few samples. We propose ONE, a common scoring and fitting procedure that uses pretrained class information both to combine detection evidence and to estimate its reference. Raw logits and Gaussian-form fit in normalized feature space are combined within corresponding classes before pooling. The resulting score retains each branch's overall evidence together with their soft class overlap, rather than discarding class correspondence through scalar fusion. We estimate the feature reference by shrinking empirical class centers toward classifier-derived priors according to sample counts and estimated mismatch, while regularizi
    
[^166]: RidgeSteer：面向大语言模型的岭回归正则化激活导向方法

    RidgeSteer: Ridge-Regularized Activation Steering for Large Language Models

    [https://arxiv.org/abs/2612.36331](https://arxiv.org/abs/2612.36331)

    提出RidgeSteer，一种岭回归正则化的激活导向方法，通过闭式解的导向矩阵在行为收益与失真之间实现自动平衡，并证明AlphaSteer是其退化极限，在多个越狱防御基准上表现优异。

    

    激活导向通过向中间表示中添加方向向量，在推理阶段修改大语言模型的行为。然而，无约束方法需要手动搜索强度以平衡行为收益与意外失真，而硬零空间投影方法则需要大量特定领域的良性样本，且会将最坏情况的失真集中在所得参考子空间之外的方向上。我们提出了RidgeSteer，一种岭回归正则化的激活导向方法，它将这一权衡转化为一个正则化目标函数，其唯一的全局最优解是一个具有闭式解的导向矩阵。我们进一步证明，在秩为k的截断下，AlphaSteer的估计器恰好是RidgeSteer的一个退化极限，其硬约束会将最坏情况的失真集中在良性参考子空间中缺失的方向上。在3个模型的7个越狱基准测试中，所有指标均在由验证集选定的单一操作点上进行测量，RidgeSteer……

    arXiv:2612.36331v1 Announce Type: new  Abstract: Activation steering modifies LLM behavior at inference time by adding direction vectors to intermediate representations. However, unconstrained methods require manual strength search to balance behavioral gain against unintended distortion, whereas hard null-space projections require many domain-specific benign examples yet concentrate worst-case distortion on directions outside the resulting reference subspace. We propose RidgeSteer, a ridge regularized activation steering method that casts this tradeoff as a regularized objective whose unique global maximizer is a closed-form steering matrix. We further prove that, under rank-k truncation, AlphaSteer's estimator is exactly a degenerate RidgeSteer limit whose hard constraint concentrates worst-case distortion on directions absent from the benign reference subspace. Across 7 jailbreak benchmarks on 3 models, with every metric measured at one validation selected operating point, RidgeStee
    
[^167]: 可审计的度量盲三维程序修复：组相对强化学习下的评估器泄露与弃权脆弱性

    Auditable Metric-Blind 3D Program Repair: Evaluator Leakage and Abstention Fragility under Group-Relative RL

    [https://arxiv.org/abs/2612.36324](https://arxiv.org/abs/2612.36324)

    提出可审计的度量盲协议以防止三维程序修复中参考度量信息泄露，并通过反事实度量交换契约测试验证，实现90/100的缺陷修复率，同时揭示了组相对强化学习下“无更改”弃权行为的脆弱性。

    

    在一个存档的oracle测试框架中，全部254个监督学习和强化学习工件都在工具观测中暴露了参考度量字段。可审计的度量盲协议将一个45亿参数的视觉-语言策略限制为仅能访问目标/候选渲染图、GeoFunc代码和自包含诊断信息；隐藏的几何信息和参考度量则保持离线状态。一个反事实度量交换契约测试在两个隐藏审计夹具下，于一个合成任务上重放固定的四步动作轨迹。该测试验证了模型可见的工具历史逐字节一致且环境状态记录相匹配，同时确认终止后的参考审计按预期产生差异。工具使用监督微调修复了100个留出缺陷中的89个，并使全部20个干净输入保持不变。在一次“干净样本置后、零KL”的强化学习运行中，缺陷修复率达到90/100，但显式“无更改”行为表现出早期负优势更新问题（三个缺陷任务在第1步的“无更改”动作获得负优势），Act…（摘要在此处被截断）

    arXiv:2612.36324v1 Announce Type: new  Abstract: In an archived oracle harness, all 254 supervised and reinforcement-learning artifacts exposed reference metric fields in tool observations. An Auditable Metric-Blind protocol limits a 4.5B vision-language policy to target/candidate renders, GeoFunc code, and self-contained diagnostics; hidden geometry and reference metrics remain offline. A counterfactual metric-swap contract test replays a fixed four-action trace on one synthetic task under two hidden-audit fixtures. It verifies byte-identical model-visible tool histories and matching environment-status records, while confirming that post-termination reference audits differ as intended. Tool-use supervised fine-tuning repairs 89/100 held-out defects and leaves 20/20 clean inputs unchanged. In one clean-last zero-KL run, defect repair reaches 90/100, yet explicit no-change exhibits Early Negative-Advantage Update (three defect-task occurrences at step 1 receive negative advantages), Act
    
[^168]: AquaPIC：通过预取输入级补偿提升设备端 LLM 量化性能

    AquaPIC: Boosting On-device LLM Quantization via Prefetching Input-wise Compensation

    [https://arxiv.org/abs/2612.36316](https://arxiv.org/abs/2612.36316)

    该论文提出 AquaPIC 方法，通过预取针对不同输入区域的专用低秩补偿器，在不增加数据传输量的前提下突破设备内存限制，有效恢复设备端 LLM 量化所损失的精度。

    

    训练后量化（PTQ）能够实现高效的本地 LLM 推理，但激进的量化会显著降低模型精度。恢复损失的精度通常需要额外的校正数据，但其收益受限于有限的设备内存预算。从二级存储预取校正数据可以克服这一容量限制，然而有限的传输带宽限制了校正数据的规模，因此紧凑的低秩补偿特别适合这一场景。我们提出了输入分区级补偿（IPC），通过为不同的输入区域存储专门的低秩补偿器来利用额外的二级存储容量，同时不增加每个输入所需传输的数据量。基于 IPC，AquaPIC 结合了输出误差对齐的聚类、共享的块级分区，以及一个轻量的基于残差的分区估计器，在前一个块执行的同时选择并预取相应的补偿器。

    arXiv:2612.36316v1 Announce Type: cross  Abstract: Post-training quantization (PTQ) enables efficient local LLM inference, but aggressive quantization can substantially degrade accuracy. Recovering this lost accuracy typically requires additional correction data, but the gains are constrained by limited device memory budget. Prefetching correction data from second-tier memory can overcome this capacity limit, yet limited transfer bandwidth constrains their size, making compact low-rank compensation particularly suitable for this setting. We introduce input-partition-wise compensation (IPC), which exploits additional second-tier capacity by storing specialized low-rank compensators for different input regions without increasing the amount of data fetched per input. Building on IPC, AquaPIC combines output-error-aligned clustering, shared block-level partitions, and a lightweight residual-based partition estimator to select and prefetch compensators while the preceding block executes. Ac
    
[^169]: 使用，但须验证：AI在心理学研究中的前景与局限

    Use, but Verify: The Promise and Limits of AI in Psychological Research

    [https://arxiv.org/abs/2612.36309](https://arxiv.org/abs/2612.36309)

    本综述评估了大语言模型在心理学研究中的四种应用，发现其在数据提取和量表开发方面接近人类水平，但文献检索灵敏度低且自主研究存在未报告分析灵活性的风险，因此主张“使用但须验证”的原则。

    

    大语言模型（LLMs）正在进入心理学研究的每一个阶段，但关于它们在哪些方面表现可靠，现有证据并不均衡。这篇叙述性综述考察了四种用途：完善构念定义并支持证据综合；协助数据建模，包括涉及敏感数据的工作；审查自己及同行的学术成果；以及以不同程度的自主性开展研究。独立评估显示，基于LLM的文献检索智能体在数据提取方面达到了接近人类的准确率（在一项心理学综述中为81.4%，而人类为86.7%），但检索灵敏度较低（25.5%至69.2%，而传统检索方法为92.3%至98.0%）。基于嵌入的方法能够检测构念重叠并从文本预测题目间相关，是量表开发领域经过最充分验证的贡献。对话式的“氛围建模”支持探索性的、苏格拉底式的模型构建，但存在分析灵活性未被报告的风险。

    arXiv:2612.36309v1 Announce Type: new  Abstract: Large language models (LLMs) are entering every stage of psychological research, but the evidence for what they do reliably is uneven. This narrative review examines four uses: sharpening construct definitions and supporting evidence synthesis; assisting data modelling, including work with sensitive data; reviewing one's own work and that of peers; and conducting research with varying degrees of autonomy. Independent evaluations show that LLM-based literature search agents extract data at close to human accuracy (81.4% against 86.7% in one psychological review) but retrieve with low sensitivity (25.5% to 69.2% against 92.3% to 98.0% for conventional searching). Embedding-based methods that detect construct overlap and predict item correlations from text are the best-validated contribution to scale development. Conversational "vibe modelling" supports exploratory, Socratic model-building but carries a risk of unreported analytic flexibili
    
[^170]: CROWS：一个多语言语音语料库与面向对抗性激励式众包的数据整理框架

    CROWS: A Multilingual Speech Corpus and a Curation Framework for Adversarially Incentivized Crowdsourcing

    [https://arxiv.org/abs/2612.36307](https://arxiv.org/abs/2612.36307)

    CROWS发布了一个涵盖16种语言、约82万条语音的多语言语音数据集，并提出一套数据整理框架，用以识别和应对奖励激励式众包中的对抗性行为（如偏离内容、敷衍朗读和合成语音），揭示了激励机制对语音数据分布的影响。

    

    CROWS（CRowdsourced Open World Speech，众包开放世界语音）是一个涵盖16种语言的多语言语音数据集，并附带一个数据整理框架，用于刻画基于奖励的提示朗读如何影响大规模多语言语音质量。公开发布的数据包含约82.1万条语音（约8千小时音频），来自约4.6万名不同的贡献者，这些数据是在贡献者授予使用权限的前提下，从最初547万条语音中整理而成的。奖励驱动的众包数据收集能够快速获取来自长尾说话人群体的音频，涵盖多样化的口音和方言、不同的录音设备以及广泛的提示朗读内容集。然而，这也引入了对抗性行为，例如偏离目标的内容、不专心的朗读以及高保真的合成语音。我们发布了一个便于审计且经过整理的数据集，并通过实证分析展示了激励机制如何塑造底层数据分布。

    arXiv:2612.36307v1 Announce Type: cross  Abstract: CROWS (CRowdsourced Open World Speech) is a multilingual speech dataset encompassing 16 languages, accompanied by a curation framework designed to characterize how rewards-based prompt reading affects large-scale multilingual speech quality. The public release contains roughly 821k utterances (about 8k hours of audio) from approximately 46k distinct contributor profiles, curated from an initial pool of 5.47M utterances under contributor-granted usage rights. Rewards-driven crowdsourced data collection enables rapid acquisition of audio from long-tail speaker populations, diverse accents and dialects, varied recording devices, and broad prompt reading sets. However, it also introduces adversarial behaviors such as off-target content, inattentive readings, and high fidelity synthetic speech. We release an audit-friendly and curated dataset with empirical analyses showing how incentive structures have shaped the underlying data distributi
    
[^171]: 反馈并非免费的午餐：智能体算法发现中辅助信息的探索成本

    Feedback Is Not a Free Lunch: The Exploration Cost of Auxiliary Information in Agentic Algorithm Discovery

    [https://arxiv.org/abs/2612.36306](https://arxiv.org/abs/2612.36306)

    研究发现，即使是真实的辅助反馈也会给LLM智能体算法发现带来“探索成本”——它虽有助于改进已有方案，但过度依赖会限制探索，导致在某些任务上最终性能反而下降。

    

    LLM智能体通过编写程序、测试程序并根据结果进行修改来发现算法。测试会给出一个分数，同时还可以报告关于程序行为的真实细节。我们将这些额外细节称为辅助反馈。它们可能提示有用的改动，但我们发现即使是真实的反馈也并非免费的午餐。在对15个算法与工程任务的匹配研究中，添加辅助反馈在某些任务上提高了找到的最佳分数，但在另一些任务上却降低了分数。为了理解这些结果，我们考察了智能体在数据中心控制任务中尝试的程序。对于五个模型中的每一个，持续提供辅助反馈下的最佳运行都比没有额外反馈的最佳运行获得更低的分数，并且尝试了更少的使用信息来选择控制动作的新方式。这一模式揭示了反馈的探索成本：诊断信息可能帮助智能体改进一个有前景的想法，但反复依赖它们会限制探索。

    arXiv:2612.36306v1 Announce Type: new  Abstract: LLM agents discover algorithms by writing programs, testing them, and revising them based on the results. A test gives a score and can also report truthful details about a program's behavior. We call these extra details auxiliary feedback. They may suggest useful changes, but we find that even truthful feedback is not a free lunch. In a matched study of 15 algorithmic and engineering tasks, adding auxiliary feedback improves the best-found score on some tasks but lowers it on others. To understand these results, we examine the programs agents try in a data-center control task. For each of five models, the best run with sustained auxiliary feedback earns a lower score and tries fewer new ways of using information to choose control actions than the best run without the extra feedback. This pattern suggests an exploration cost of feedback: diagnostics may help an agent refine a promising idea while repeated reliance on them limits explorati
    
[^172]: 在LLM驱动的科学发现中，搜索框架何时才重要？

    When Does the Harness Matter for LLM-Driven Discovery?

    [https://arxiv.org/abs/2612.36303](https://arxiv.org/abs/2612.36303)

    本文首次在统一任务、统一评估器和统一预算维度下系统对比十一种LLM搜索框架，发现选择合适的搜索框架往往比升级模型更重要，但最佳框架的选择同时取决于所用的模型和预算维度。

    

    LLM驱动的发现将语言模型与一个搜索框架（harness）配对，该框架迭代地生成、执行和评估候选解决方案。新框架通常在不同的任务、模型和预算下进行评估，这使得直接比较变得困难。我们在数学构造、GPU内核优化和语言模型训练三个领域的五项任务中比较了十一个搜索框架。这些框架涵盖多种搜索策略，包括独立采样、贪婪改进、树搜索、进化搜索和智能体引导搜索。我们使用两个模型骨干和共享的评估器对所有框架进行基准测试，并在两个预算维度（API成本和被评估候选方案的数量）下比较它们的性能。在大多数设置中，搜索框架优于独立采样，而且选择合适的框架往往比升级模型更重要。然而，表现最佳的框架同时取决于模型和预算维度。

    arXiv:2612.36303v1 Announce Type: new  Abstract: LLM-driven discovery pairs a language model with a search harness that iteratively generates, executes, and evaluates candidate solutions. New harnesses are usually evaluated on different tasks, models, and budgets, making direct comparisons difficult. We compare eleven harnesses across five tasks in mathematical construction, GPU kernel optimization, and language-model training. The harnesses span search strategies, including independent sampling, greedy refinement, tree search, evolutionary search, and agent-directed search. We benchmark all harnesses with two model backbones and shared evaluators, comparing their performance under two budget dimensions: API cost and the number of evaluated candidates. Search harnesses outperform independent sampling in most settings, and choosing a harness often matters more than upgrading the model. However, the best-performing harness is a function of both the model and the budget dimension, which a
    
[^173]: FLEX：基于流匹配的网格在线多边形探索

    FLEX: Online Polygon Exploration on Grids via Flow Matching

    [https://arxiv.org/abs/2612.36295](https://arxiv.org/abs/2612.36295)

    本文提出FLEX，一种基于流匹配的生成式方法，将看守路径问题中的下一步移动选择转化为图像空间的路径预测任务，以智能体的部分观测信息为条件实现网格在线多边形探索。

    

    看守路径问题（WRP）要求找到一条最短路径，使智能体能够观察到给定环境中的每一个位置。在该问题的在线版本中，地图事先是未知的，智能体必须一边探索，一边根据目前为止所观察到的信息决定下一步的移动方向。这是计算几何和机器人学中的一个基本问题，在监控和搜索救援等领域有着广泛的应用。WRP的一个实用启发式方法是基于边界的探索，即不断引导智能体朝向工作空间中已知区域与未知区域之间最近的边界移动。近年来，研究工作主要集中在利用深度强化学习来改进探索策略。在本工作中，我们提出了基于流的探索方法（FLEX），这是一种生成式方法，将下一步移动选择转化为图像空间中的路径预测问题。该方法以智能体当前的部分观测信息为条件，包括已知障碍物、智能体的位置以及未探索的区域……

    arXiv:2612.36295v1 Announce Type: new  Abstract: The Watchman Route Problem (WRP) asks for the shortest path from which an agent can observe every location in a given environment. In the online version of the problem, the map is unknown in advance. The agent must explore while deciding where to move next from what it has seen so far. It is a fundamental problem in computational geometry and robotics with applications to surveillance and search-and-rescue. A practical heuristic for WRP is frontier-based exploration, which repeatedly steers the agent toward the nearest boundary between seen and unseen parts of the workspace. In recent years, research efforts focused on deep reinforcement learning to improve exploration. In this work, we introduce Flow-based Exploration (FLEX), a generative approach that casts next-move selection as image-space path prediction. Conditioned on the agent's current partial observations, including the known obstacles, the agent's position, and the unexplored 
    
[^174]: 对齐规则约束的智能体及其评估

    Aligning Rule-Governed Agents and Their Evaluation

    [https://arxiv.org/abs/2612.36294](https://arxiv.org/abs/2612.36294)

    提出了一个验证框架，将共享的版本化治理规则与智能体、评估案例作者、自动评估器和人工评审者四个角色的评估指导准则对齐，以解决规则约束智能体因评估标准版本不一致而被误判的问题。

    

    我们研究规则约束的智能体，其有效行为依赖于领域规则，但其响应却可能依据错误的标准被评判。智能体可能遵循了当前规则却仍然失败，因为其评估案例、自动评估器或人工评审者使用了不同的规则版本；反之，评估器也可能接受一个无效的响应，因为其评判标准遗漏了某个必要条件。我们提出了一个验证框架，将共享的、版本化的治理规则与四个角色所使用的指导准则联系起来：智能体、评估案例作者、自动评估器和人工评审者。对于每一个待评估的响应，我们记录智能体实际做了什么，并确立本应以什么规则为准。随后，在归因任何由此产生的发现结果并决定应修订什么之前，我们从请求到响应对这两者进行比较。在来自医疗健康和金融领域的两个真实世界应用上进行的评估中，我们观察到仅改变评估……

    arXiv:2612.36294v1 Announce Type: new  Abstract: We study rule-governed agents, whose valid behavior depends on domain rules but whose responses may be judged against the wrong standard. An agent may follow the current rule yet fail because its evaluation case, automated evaluator, or human reviewer uses a different version; conversely, an evaluator may accept an invalid response because its criterion omits a required condition. We propose a verification framework that links shared, versioned governing rules to the guidance used across four roles: the agent, evaluation-case author, automated evaluator, and human reviewer. For each response to be evaluated, we record what the agent did and establish what should have governed. We then compare the two from request through response before attributing any resulting finding and deciding what should be revised. For evaluations done across two real-world applications from healthcare and finance domains, we observe that changing only the evalua
    
[^175]: 审视整套幻灯片，记住有效之法：通过经验积累实现美学幻灯片生成

    See the Deck, Remember What Works: Aesthetic Slide Generation through Experience Accumulation

    [https://arxiv.org/abs/2612.36288](https://arxiv.org/abs/2612.36288)

    TasteSlides通过诊断整套幻灯片的视觉缺陷、筛选有效的修改并沉淀到经验记忆库TasteBank中，实现了幻灯片美学质量的持续提升与跨任务设计经验的复用。

    

    基于大语言模型（LLM）的幻灯片生成智能体常常产出视觉上单调乏味的演示文稿，在整套幻灯片层面的美学反馈以及跨任务复用成功设计决策方面的能力十分有限。我们提出了TasteSlides，一个将整套幻灯片层面的视觉精修与设计经验积累相结合的幻灯片生成框架。从自由编排的幻灯片出发，TasteSlides会诊断视觉细节、调色板一致性和色彩变化方面的不足，进而提出针对性的修改建议。它仅保留那些在满足整套幻灯片视觉、内容和渲染要求的同时，能够改善目标美学信号的修改。这些经过验证的修改被提炼进TasteBank——一个基于视觉证据的情境化设计指导记忆库。TasteBank整合跨任务的经验证据，并为未来的演示文稿检索相关指导，且无需更新模型权重。在SlidesGen-Bench上，涵盖189个任务和四种骨干模型，TasteSlides提升了总体……

    arXiv:2612.36288v1 Announce Type: new  Abstract: LLM-based slide agents often produce visually monotonous presentations, with limited feedback on deck-level aesthetics or reuse of successful design decisions across tasks. We introduce TasteSlides, a slide generation framework that couples deck-level visual refinement with accumulated design experience. Starting from freely composed slides, TasteSlides diagnoses weaknesses in visual detail, palette coherence, and color variation, then proposes targeted revisions. It retains only revisions that improve targeted aesthetic signals while satisfying deck-wide visual, content, and rendering requirements. These verified revisions are distilled into TasteBank, a memory of contextual design guidance grounded in visual evidence. TasteBank consolidates evidence across tasks and retrieves relevant guidance for future presentations without updating model weights. On SlidesGen-Bench, across 189 tasks and four backbones, TasteSlides improves the aggre
    
[^176]: ADIS-Law：面向大语言模型退火阶段领域注入的统一缩放定律

    ADIS-Law: Unified Scaling Laws for Annealing-Phase Domain Injection in Large Language Models

    [https://arxiv.org/abs/2612.36285](https://arxiv.org/abs/2612.36285)

    该论文提出 ADIS-Law，一个统一的参数化缩放定律框架，将退火阶段领域注入中的注入比例、数据混合比例和重新预热峰值学习率等耦合变量显式建模为对基础预训练轨迹的物理扰动，从而能够可靠预测未见注入配置下的性能权衡与最终收敛结果。

    

    持续预训练（CPT）能够在学习率退火阶段向大语言模型注入领域特定知识。然而，这种高计算效率的范式迫使研究者在充满挑战的优化空间中摸索：需要同时选择注入比例 λ、数据混合比例 r 以及重新预热峰值学习率 η。由于现有的缩放定律尚未全面整合并耦合这些相互作用的变量，它们无法在未见过的注入配置下可靠地预测由此产生的性能权衡与最终收敛结果。为填补这一空白，我们提出了退火阶段领域注入缩放定律（ADIS-Law），这是一个参数化框架，它将训练后期的分布偏移显式建模为施加在基础预训练轨迹上的物理扰动。ADIS-Law 形式化了两种相互对立的宏观行为：通用领域性能遵循…（摘要原文在此处截断）

    arXiv:2612.36285v1 Announce Type: new  Abstract: Continual pre-training (CPT) enables injecting domain-specific knowledge into large language models during the learning rate annealing phase. However, this compute-efficient paradigm forces practitioners to navigate a challenging optimization space: simultaneously choosing the injection fraction $\lambda$, the data mixture ratio $r$, and the re-warmup peak learning rate $\eta$. Because existing scaling laws have yet to comprehensively integrate and couple these interacting variables, they cannot reliably forecast the resulting trade-offs and final convergence outcomes across unseen injection configurations. To bridge this gap, we introduce the Annealing-phase Domain Injection Scaling Law (ADIS-Law), a parametric framework that explicitly models late-stage distribution shifts as physical perturbations applied to the base pre-training trajectory. ADIS-Law formalizes two opposing macroscopic behaviors: general-domain performance follows a l
    
[^177]: OligoBench：用于寡核苷酸设计中生物特征发现的基础模型基准测试

    OligoBench: Benchmarking Foundation Models for Biological Feature Discovery in Oligonucleotide Design

    [https://arxiv.org/abs/2612.36282](https://arxiv.org/abs/2612.36282)

    OligoBench是一个基准测试框架，用于评估通用基础模型能否自主发现寡核苷酸设计中有生物学意义的特征，实验表明多个模型家族的基础模型在ASO和siRNA活性数据集上均一致优于仅使用寡核苷酸的基线方法。

    

    寡核苷酸设计的机器学习方法通常基于预定义的分子表示来预测活性，这使得RNA靶标的大部分生物学背景信息被排除在表示学习问题之外。我们提出了OligoBench，这是一个用于评估通用基础模型能否自主发现寡核苷酸设计中具有生物学意义特征的基准测试框架。与直接预测活性不同，模型接收一个寡核苷酸及其完整的目标转录本（不含结合位点或活性标签），并返回可执行的特征函数，这些特征函数通过固定的下游预测器进行评估。在涵盖反义寡核苷酸（ASO）和siRNA的四个活性数据集上，来自多个模型家族的基础模型始终优于仅使用寡核苷酸的基线方法。这些模型能够恢复相关的靶标背景信息，构建独特的表示，并产生明显的差异（摘要在此处被截断）。

    arXiv:2612.36282v1 Announce Type: new  Abstract: Machine learning approaches to oligonucleotide design typically predict activity from predefined molecular representations, leaving much of the biological context of the RNA target outside the representation-learning problem. We introduce OligoBench, a framework for benchmarking whether general-purpose foundation models can autonomously discover biologically informative features for oligonucleotide design. Rather than predicting activity directly, models receive an oligonucleotide and its complete target transcript, without the binding site or activity label, and return executable feature functions evaluated through fixed downstream predictors. Across four activity datasets spanning antisense oligonucleotides (ASOs) and siRNAs, foundation models from multiple model families consistently improve over oligonucleotide-only baselines. The models recover relevant target context, construct distinct representations, and produce clear difference
    
[^178]: DSCE-Net：面向相机-激光雷达非道路分割的双空间对比编码

    DSCE-Net: Dual Spatial Contrast Encoding for Camera-LiDAR Off-Road Segmentation

    [https://arxiv.org/abs/2612.36250](https://arxiv.org/abs/2612.36250)

    DSCE-Net通过双空间对比编码机制对相机与激光雷达特征的对比信息进行配对与自适应投影，显著提升了非道路场景中道路边界分割的精度。

    

    当未铺装道路与路肩外观相似时，来自激光雷达（LiDAR）的地形线索有助于定位道路边界。然而，视觉与几何响应的相反变化可能会在融合过程中削弱边界对比度。我们的双空间对比编码网络（DSCE-Net）通过子区域对通道进行配对，并同时测量融合响应以及两个数据流之间带符号差异中的空间变化。自适应配对投影在两个分量之和中保留融合对比度，并学习在其差异中应保留多少模态对比度。在组归一化之前进行投影，使对比度的空间对齐能够影响各分量的相对尺度。在ORAD-3D数据集上，DSCE-Net在边界交并比（B-IoU）方面分别超过Evi-RoadSeg和CSFNet-2达4.57和5.24个百分点。在芬兰冬季道路数据集上，DSCE-Net相比基线方法将道路IoU和B-IoU分别提升了1.39和2.01个点。

    arXiv:2612.36250v1 Announce Type: cross  Abstract: When unpaved roads resemble their shoulders, terrain cues from light detection and ranging (LiDAR) help locate road boundaries. Yet opposing changes in visual and geometric responses can weaken boundary contrast during fusion. Our Dual Spatial Contrast Encoding Network (DSCE-Net) pairs channels by subregion and measures spatial variation in both the fused response and the signed difference between streams. Adaptive paired projection preserves the fused contrast in the sum of two components and learns how much modality contrast to retain in their difference. Projecting before group normalization allows the spatial alignment of the contrasts to influence the relative scales of the components. On ORAD-3D, DSCE-Net surpassed Evi-RoadSeg and CSFNet-2 by 4.57 and 5.24 percentage points in boundary intersection over union (B-IoU), respectively. On Finnish winter roads, DSCE-Net improved road IoU and B-IoU by 1.39 and 2.01 points over a baseli
    
[^179]: 感觉更好不等于关系更好：面向多轮情感支持的动态工作联盟评估

    Feeling Better Is Not Relating Better: Dynamic Working-Alliance Evaluation for Multi-Turn Emotional Support

    [https://arxiv.org/abs/2612.36246](https://arxiv.org/abs/2612.36246)

    该论文提出RelTrajEval评估框架，通过情感联结与任务协作两个维度的动态轨迹指标（基线水平、速度、质心、恢复赤字、生存恢复）以及基于ODE的早期轨迹预测模型，首次实现了对多轮情感支持对话中工作联盟形成、破裂与修复过程的系统评估。

    

    情感支持使系统能够在心理咨询、角色扮演等应用中理解人类情感并作出恰当回应。然而，现有对大语言模型（LLMs）的评估仍局限于静态对话，或仅追踪表面的情绪效价，无法刻画关系在长期交互中的演变过程。为解决这一局限，我们提出了一种以“工作联盟”为核心的基于轨迹的评估范式，涵盖情感联结（B）与任务协作（C）两个维度。具体而言，我们提出RelTrajEval，用于评估多轮对话中工作联盟的形成、破裂与修复。基于该框架，我们定义了五组轨迹指标，涵盖基线水平、速度、质心、恢复赤字与生存恢复。我们还开发了一个基于常微分方程（ODE）的早期轨迹预测模型，该模型可泛化至未见过的支持者。我们在11个模型、112个场景上进行了评估（原文摘要在此处被截断）。

    arXiv:2612.36246v1 Announce Type: new  Abstract: Emotional support enables systems to understand and respond appropriately to human emotions in applications such as psychological counseling and role-playing. However, existing evaluations of large language models (LLMs) remain confined to static dialogues or track only surface emotional valence, failing to capture how relationships evolve over long-term interactions. To address this limitation, we introduce a trajectory-based evaluation paradigm centered on the working alliance: emotional bond (B) and task collaboration (C). Specifically, we propose RelTrajEval to evaluate working-alliance formation, rupture, and repair across multi-turn dialogues. Based on this framework, we define five sets of trajectory metrics covering baseline level, velocity, centroid, recovery deficit, and survival recovery. We also develop an ODE-based early trajectory forecasting model that generalizes to unseen supporters. Evaluations across 11 models, 112 sce
    
[^180]: 后训练循环在混合大语言模型中确实有效

    Post-Training Loops Do Work in Hybrid LLMs

    [https://arxiv.org/abs/2612.36244](https://arxiv.org/abs/2612.36244)

    该论文证明仅通过后训练即可让预训练混合大语言模型将其中间层循环运行两次，从而在数学、科学和代码任务上显著提升推理准确率，同时大幅减少思考token的消耗。

    

    循环Transformer通过重用层来为每个token投入更多计算。一个预训练模型能否通过将其中间层运行两次而学会更好地推理？我们证明，在9B和27B混合模型上，仅靠后训练就足以实现这一点。我们训练共享的中间层，冻结其周围的层，并使用一个小型门控来控制第一遍传递给第二遍的信息。在数学和科学问题上，当两次运行均恰好使用1,024个思考token时，循环模型比同等规模的单遍模型在9B上高出4.8个百分点，在27B上高出4.7个百分点。在65K生成预算下，我们的27B模型在数学、科学和代码任务上取得88.3%的成绩，高于预训练模型的86.0%，且平均使用的思考token减少50%。在9B模型上，保持独立的循环状态但共享同一个注意力缓存，可以在相同思考长度下保留91%的第二遍增益，且无需重新训练，也无需为每个token增加额外的注意力KV内存。

    arXiv:2612.36244v1 Announce Type: cross  Abstract: Looped Transformers spend more compute per token by reusing layers. Can a pretrained model learn to reason better by running its middle layers twice? We show that post- training alone is enough on 9B and 27B hybrid models. We train the shared middle layers, freeze the surrounding layers, and use a small gate to control what the first pass sends to the second. On math and science problems where both runs use exactly 1,024 thinking tokens, looping beats matched single-pass models by 4.8 percentage points on 9B and 4.7 on 27B. With a 65K generation budget, our 27B model scores 88.3% across math, science, and code, up from 86.0% for the pretrained model, with 50% fewer thinking tokens on average. On 9B, keeping separate recurrent states but sharing one attention cache preserves 91% of the second-pass gain at equal thinking length, with no retraining and no extra attention KV memory per token.
    
[^181]: PanelPatch：通过对话编辑漫画版面

    PanelPatch: Editing Manga Layouts through Dialogue

    [https://arxiv.org/abs/2612.36238](https://arxiv.org/abs/2612.36238)

    PanelPatch 是一个通过对话编辑漫画版面的系统，当文字转录失败时直接将引用文字与候选裁剪区域匹配打分，并通过求解空间约束实现对话气泡的精确编辑，在 Manga109 基准上大幅优于贪心转录基线（83.33% 对 50.74%）。

    

    漫画排版师可能会引用一句台词来加宽其对话气泡，然后要求将其移动到远离相邻气泡的位置。引用内容仍然指向同一个气泡，但所需的移动量取决于其新的宽度。当转录失败时，PanelPatch 会直接将引用的文字与候选裁剪区域进行匹配打分。它求解空间约束，并将新的框坐标存储在同一个气泡 ID 下。在 540 个带标注框的可行 Manga109 请求上，PanelPatch 精确完成了 83.33% 的编辑，而贪心转录方法仅为 50.74%。在相同框上使用 Manga OCR 时，PanelPatch 的精确编辑率达到 98.52%，最近邻匹配为 97.04%。在扫描件上，完整系统精确完成了 20.00% 的编辑。对于移动到接触位置的操作，对面边缘的相同误差在位移计算中会相互抵消，但在返回的坐标中仍然存在。

    arXiv:2612.36238v1 Announce Type: new  Abstract: A manga letterer may quote a line to widen its speech balloon, then ask to move it clear of a neighbor. The quotation still identifies the same balloon, but the required move depends on its new width. When transcription fails, PanelPatch scores the quoted characters directly against candidate crops. It solves the spatial constraints and stores the new box coordinates under the same balloon ID. On 540 feasible Manga109 requests with annotated boxes, PanelPatch completed 83.33% of edits exactly, compared with 50.74% for greedy transcription. With Manga OCR on the same boxes, exact edit rates reached 98.52% for PanelPatch and 97.04% for nearest matching. On scans, the full system completed 20.00% of edits exactly. For a move to contact, equal errors in the facing edges cancel in the displacement but persist in the returned coordinates.
    
[^182]: 论层级结构的几何形态：视觉与语言Transformer的实证研究

    On the Geometry of Hierarchy: An Empirical Study in Vision and Language Transformers

    [https://arxiv.org/abs/2612.36231](https://arxiv.org/abs/2612.36231)

    该研究提出子空间包含与特征并发激活两种测量方法，实证发现视觉与语言Transformer会以嵌套子空间的几何形式在其表征中编码数据的层级分类结构。

    

    数据中的层级结构是否会成为模型表征中的层级结构？如果是，它以何种几何形式呈现？用于标注视觉和语言数据集的分类体系通常是层级化的，但在这些数据上训练的网络从未被告知“比格犬是狗、是动物、是生物”；因此，模型表征是否携带分类树、以及以何种形态存在，必须通过实证检验来回答。我们定义了两种测量方法：一是子概念的子空间是否包含于其父概念的子空间之中，二是父概念的特征是否与子概念并发激活。在合成数据上训练的小型Transformer中，树状结构的训练数据会产生嵌套的子空间，而无层级结构的数据则不会。类似地，在我们测试的所有预训练大型视觉模型、语言模型和视觉-语言模型（VLM）家族中——针对VLM检查其图像编码器——均存在层级嵌套现象，且与真实语义树对齐。

    arXiv:2612.36231v1 Announce Type: cross  Abstract: Does hierarchy in the data become hierarchy in the representation, and if so, in what geometric form? The taxonomies that label vision and language datasets are often hierarchical, but a network trained on them is never told that a beagle is a dog, an animal, or a living thing; so whether a model's representations carry the taxonomic tree, and in what shape, must be tested empirically. We define two measurements: whether a child concept's subspace is contained in its parent's, and whether the parent's feature fires concurrently with the child's. In small transformers trained on synthetic data, tree-structured training data gives rise to nested subspaces, whereas data without hierarchical structure does not. Similarly, across all families of pretrained large vision, language, and vision-language models (VLMs) we tested - examining the image encoders of the latter - hierarchical nesting is present, aligns with the ground-truth semantic t
    
[^183]: STA：面向多轮领域特定对话知识蒸馏的阶段-轮次-锚点调度

    STA: Stage-Turn-Anchor Scheduling for Knowledge Distillation in Multi-Turn Domain-Specific Dialogue

    [https://arxiv.org/abs/2612.36228](https://arxiv.org/abs/2612.36228)

    提出了STA框架，通过阶段、轮次、锚点三个互补组件对多轮领域特定对话中的知识蒸馏进行调度，解决学生回复偏离参考后训练数据不一致或被浪费的问题，从而有效利用教师反馈提升学生的生成质量。

    

    知识蒸馏为降低领域特定大语言模型的部署成本提供了一种有效方法。在多轮对话中，教师对学生生成回复的监督能够提供直接的、以回复为条件的反馈，从而在训练过程中改进学生的生成质量。然而，当学生的回复偏离参考回复时，所记录的后续内容可能变得不一致或无关，而直接丢弃这些内容则会失去关于后续决策如何适应用户反馈的示范。为应对这一挑战，我们提出了阶段-轮次-锚点调度，这是一个面向多轮领域特定对话的知识蒸馏框架，它集成了三个互补的组件：阶段、轮次和锚点。具体而言，阶段将仅基于参考回复的热身与单峰生成调度相结合；轮次均匀地采样一个符合条件的轮次，并在学生回复之后截断该示例；锚点……（原文摘要在此处截断）

    arXiv:2612.36228v1 Announce Type: new  Abstract: Knowledge Distillation (KD) offers an effective way to reduce the cost of deploying domain-specific Large Language Models (LLMs). In multi-turn dialogue, teacher supervision of student-generated responses provides direct, response-conditioned feedback that can refine the student's generation quality during training. However, when a student deviates from a reference response, the recorded continuation may become inconsistent or irrelevant, while discarding it removes demonstrations of how later decisions adapt to user feedback. To address this challenge, we propose \textbf{Stage--Turn--Anchor Scheduling (STA)}, a KD framework for multi-turn domain-specific dialogue that integrates three complementary components: Stage, Turn, and Anchor. Specifically, Stage combines a reference-only warm-up with a single-peaked generation schedule. Turn samples an eligible turn uniformly and truncates the example after the student's response. Anchor progre
    
[^184]: ProcEvo：基于过程引导归因的自进化多智能体编排

    ProcEvo: Self-Evolving Multi-Agent Orchestration via Process-Guided Attribution

    [https://arxiv.org/abs/2612.36225](https://arxiv.org/abs/2612.36225)

    ProcEvo提出了一种通过转移级过程归因实现自进化多智能体编排的框架，能够有效区分历史轨迹中有用、冗余和有害的智能体转移，从而实现更精准的信用分配。

    

    基于大语言模型的多智能体系统日益依赖可学习的编排机制来协调专业化智能体完成复杂任务。自进化编排进一步试图从积累的执行经验中改进编排策略，这使得对历史轨迹进行有效的信用分配至关重要。然而，单一的任务级或轨迹级结果无法区分各个智能体转移的异质性影响：同一次执行中可能同时包含有用、冗余和有害的转移。检查局部状态变化可以提供更细粒度的信息，但仅凭状态变化并不能揭示某个转移是否构成有意义的进展，因为重复执行或缺乏依据的推理同样可能改变执行状态。因此，我们提出了ProcEvo，一个执行转移级过程归因的自进化多智能体编排框架。ProcEvo首先比较任务状态在转移前后的变化（摘要在此处截断）。

    arXiv:2612.36225v1 Announce Type: new  Abstract: LLM-based multi-agent systems increasingly rely on learnable orchestration to coordinate specialized agents for complex tasks. Self-evolving orchestration further seeks to improve the orchestration policy from accumulated execution experience, making effective credit assignment over past trajectories critical. However, a single task- or trajectory-level outcome cannot distinguish the heterogeneous effects of individual agent transitions: the same execution may contain useful, redundant, and harmful transitions. Inspecting local state changes provides finer-grained information, but a state change alone does not reveal whether a transition constitutes meaningful progress, since repetition or unsupported reasoning may also alter the execution state. Therefore, we propose ProcEvo, a framework for self-evolving multi-agent orchestration that performs transition-level process attribution. ProcEvo first compares the task states before and after
    
[^185]: Intent2Query：从自然语言意图到面向多智能体轨迹检索的可执行时空查询

    Intent2Query: From Natural Language Intent to Executable Spatiotemporal Queries for Multi-Agent Trajectory Retrieval

    [https://arxiv.org/abs/2612.36222](https://arxiv.org/abs/2612.36222)

    该论文提出Intent2Query框架，将模糊的自然语言意图转化为基于信号时序逻辑（STL）的形式化时空查询语言，从而实现对大规模驾驶数据中多智能体轨迹的定量、可验证检索。

    

    从大规模驾驶数据中检索有意义的时空轨迹，对于分析交通行为和改进自主系统至关重要，然而在连续时空上演化的多智能体交互使检索变得困难。现有系统既缺乏可形式化验证的查询约束，也缺乏与自然语言意图对齐的接口——相比基于示例的相似度挖掘，自然语言意图更加直观灵活。这类意图往往具有模糊性，需要借助定量且可验证的证据进行语义落地。我们提出Intent2Query，这是一个将自然语言意图转化为形式化定义的时空查询语言，并在布尔语义与定量语义下执行检索程序的框架。其领域特定语言（DSL）以信号时序逻辑（STL）为基础，能够以定量鲁棒性精确刻画多智能体行为。（原文摘要在此处截断）

    arXiv:2612.36222v1 Announce Type: new  Abstract: Retrieving meaningful spatiotemporal trajectories from large-scale driving data is essential for analyzing traffic behaviors and improving autonomous systems, yet multi-agent interactions evolving over continuous space and time make retrieval difficult. Existing systems lack formally verifiable query constraints and an interface aligned with natural-language intent, which is more intuitive and flexible than example-driven similarity mining. Such intent is often ambiguous and requires semantic grounding with quantitative, verifiable evidence. We introduce Intent2Query, a framework that translates natural-language intent into a formally defined spatiotemporal query language and executes retrieval programs under Boolean and quantitative semantics. Its domain-specific language (DSL) is grounded in signal temporal logic (STL), enabling precise specification of multi-agent behaviors with quantitative robustness. Schema- and grammar-constrained
    
[^186]: FlowReasoning：基于大语言模型的运动到语言微表情识别框架

    FlowReasoning: Motion-to-Language Framework for Micro-Expression Recognition with LLMs

    [https://arxiv.org/abs/2612.36221](https://arxiv.org/abs/2612.36221)

    提出FlowReasoning框架，将起始帧-顶点帧光流编码为结构化区域级运动证据并融合FACS引导推理，使冻结的大语言模型无需领域微调即可在微表情识别任务上达到领先性能。

    

    微表情识别（MER）需要解析细微的面部动态，而通用的多模态大语言模型（MLLM）难以直接从起始帧-顶点帧图像中推断这些动态，同时现有的基于大模型的方法通常需要领域特定的训练或适配。在本文中，我们提出了FlowReasoning，一个使用冻结大语言模型（LLM）的运动到语言微表情识别框架。FlowReasoning估计并补偿主要的全局位移，将起始帧-顶点帧光流编码为结构化的区域级运动证据，并结合面部动作编码系统（FACS）引导的推理来进行情绪预测和基于运动的解释。在MEGC2019复合数据库评估协议下，FlowReasoning在复合3DB基准上取得了80.13%的UF1和79.96%的UAR。它在SMIC、CASME II和SAMM上持续优于直接视觉提示方法，并超过了微调的（摘要在此处截断）

    arXiv:2612.36221v1 Announce Type: cross  Abstract: Micro-expression recognition (MER) requires resolving subtle facial dynamics that are difficult for general-purpose multimodal large language models (MLLMs) to infer directly from onset-apex images, while existing large-model-based methods typically require domain-specific training or adaptation. In this paper, we propose FlowReasoning, a motion-to-language framework for MER with frozen large language models (LLMs). FlowReasoning estimates and compensates for dominant global displacement, encodes onset-apex optical flow as structured region-level motion evidence, and incorporates Facial Action Coding System (FACS)-guided reasoning for emotion prediction and motion-referenced explanations. Under the MEGC2019 Composite Database Evaluation protocol, FlowReasoning achieves 80.13% UF1 and 79.96% UAR on the composite 3DB benchmark. It consistently outperforms direct visual prompting across SMIC, CASME II, and SAMM, and exceeds the fine-tuned
    
[^187]: BeliefGraph：面向长期智能体记忆的与查询无关的冲突检测与解决

    BeliefGraph: Query-Independent Conflict Detection and Resolution for Long-Term Agent Memory

    [https://arxiv.org/abs/2612.36217](https://arxiv.org/abs/2612.36217)

    BeliefGraph是一个长期智能体共享记忆层，它在事实写入时（与查询无关）检测跨主题冲突，并依据团队自定义的规则契约来加以解决。

    

    团队聊天频道中的AI同事需要为众多成员在数月间维护一份共享记忆。这份记忆的难点在于冲突，而非召回。关于某一主题的新事实可能悄无声息地使关于另一主题的旧判断失效，而且两人之间也可能存在分歧。我们提出BeliefGraph，一个记忆层，它在事实写入时检测此类跨主题冲突，独立于任何查询，并依据一份“契约”（每个团队自行编写的规则文件）来解决这些冲突。对同一个人而言，最新的陈述获胜；跨人员之间，两种陈述都保留，直到某人做出裁决，或由指定的主题负责人裁定获胜。一个语言模型智能体将每条新事实与关联维基页面上的事实进行比较，由确定性代码淘汰落败的事实并记录决策。在一个植入了跨主题冲突的企业金融基准上，我们分别对检测、解决、服务和回答进行评分，因此正确的答案无法掩盖未修复的记忆。

    arXiv:2612.36217v1 Announce Type: cross  Abstract: AI coworkers in a team's chat channels need one shared memory for many people over many months. The hard problem for that memory is conflict, not recall. A new fact on one topic can silently invalidate an older judgment on another, and two people can disagree. We present BeliefGraph, a memory layer that detects such cross-topic conflicts when a fact is written, independent of any query, and settles them under a contract, a rule file that each team writes. For one person the newest statement wins. Across people, both statements stay until a person decides, or a named owner of the topic wins. A language-model agent compares each new fact with facts on linked wiki pages, and deterministic code retires the losing fact and records the decision. On a corporate-finance benchmark with planted cross-topic conflicts, we score detection, resolution, serving, and answering separately, so a correct answer cannot hide an unrepaired memory. In the si
    
[^188]: EmoLongBench：面向长对话的情感支持能力评估

    EmoLongBench: Evaluating Emotional Support Across Long Conversations

    [https://arxiv.org/abs/2612.36213](https://arxiv.org/abs/2612.36213)

    该论文提出EmoLongBench，一个支持多达120轮长对话的动态评估基准，并结合基于用户画像的动态用户模拟器，系统评估大语言模型在长程持续交互中的情感支持能力，实验发现多数模型提供的个性化支持不足。

    

    评估大型语言模型（LLM）的情感支持能力需要真实且持续的交互。然而，现有基准主要依赖短对话，通常不超过十轮。这种简短的交互难以捕捉真实世界情感支持的复杂性。为弥补这一空白，我们提出了EmoLongBench，一个通过多轮交互评估长程情感支持的动态基准。我们的贡献有三方面：(1) 我们建立了一个支持每次会话多达120轮对话的基准，能够系统性地评估LLM的上下文理解与持续情感支持能力；(2) 我们开发了一个基于用户画像的用户模拟器，该模拟器能保持人设一致性、实现渐进式自我披露，并根据支持者的行为动态更新用户状态；(3) 大量实验表明，大多数被评估的模型提供的个性化支持较少（原文在此处截断）。

    arXiv:2612.36213v1 Announce Type: new  Abstract: Evaluating the emotional support capabilities of large language models (LLMs) requires realistic, sustained interactions. However, existing benchmarks primarily rely on short dialogues, often limited to fewer than ten turns. Such brief interactions make it difficult to capture the complexity of real-world emotional support. To address this gap, we introduce EmoLongBench, a dynamic benchmark for evaluating long-horizon emotional support through multi-turn interactions. Our contributions are threefold: (1) We establish a benchmark supporting up to 120 turns per session, enabling systematic evaluation of LLMs' contextual understanding and sustained emotional support capabilities. (2) We develop a profile-grounded user simulator that maintains persona consistency, enables gradual disclosure, and dynamically updates user states in response to supporter behavior. (3) Extensive experiments reveal that most evaluated models provide less person-c
    
[^189]: 从规则到概念再回归：学习关系抽象以实现多跳推理

    From Rules to Concepts and Back: Learning Relational Abstractions for Multi-Hop Reasoning

    [https://arxiv.org/abs/2612.36184](https://arxiv.org/abs/2612.36184)

    提出CBM-Cortex概念瓶颈模型，无需概念监督即可从归纳规则中自动学习关系抽象概念，利用这些概念在可证明保持推理结果的前提下压缩规则系统并提出新规则，在CLUTRR多跳推理任务上实现更强的泛化能力。

    

    多跳推理器在处理未见过的关系组合时常常失败，即使所学规则之间共享相同的模式。我们提出了CBM-Cortex，一个概念瓶颈模型（CBM），它从归纳出的规则中学习概念，并利用这些概念重塑规则系统本身。一个冻结的语言模型负责提取事实，一个符号学习器从短链监督中归纳递归规则。在多条规则中反复扮演相同角色的关系会自然产生共享概念，而无需直接的概念监督。我们证明了：通过这些概念对完整的规则族进行因子分解，可以在最小不动点处保留所有原始关系分数。对于不完整的规则族，学习器使用相同的概念提出新规则，并在递归闭包下检验其推论。在没有金标准图谱或手写逆规则的情况下，CBM-Cortex从1,815个CLUTRR故事中发现了四个亲缘关系概念，并将167条规则压缩为154条。在十跳问题上，它取得了4（原文摘要在此处被截断）

    arXiv:2612.36184v1 Announce Type: cross  Abstract: Multi-hop reasoners often fail on unseen relation combinations, even when learned rules share a pattern. We introduce CBM-Cortex, a concept bottleneck model (CBM) that learns concepts from induced rules and uses them to reshape the rule system itself. A frozen language model extracts facts and a symbolic learner induces recursive rules from short-chain supervision. Relations that repeatedly play the same role across rules give rise to shared concepts without direct concept supervision. We prove that factoring complete rule families through these concepts preserves all original relation scores at the least fixed point. For incomplete families, the learner uses the same concepts to propose new rules and tests their consequences under recursive closure. From 1,815 CLUTRR stories without gold graphs or hand-written inverse rules, CBM-Cortex discovers four kinship concepts and compresses 167 rules to 154. On ten-hop questions, it achieves 4
    
[^190]: Minecraft-CoT：重新思考具身智能体的推理监督

    Minecraft-CoT: Rethinking Reasoning Supervision for Embodied Agents

    [https://arxiv.org/abs/2612.36183](https://arxiv.org/abs/2612.36183)

    该论文提出Minecraft-CoT框架与数据集，通过仅基于动作前的观察信息生成结构化思维链并限制事后反馈，解决了具身智能体推理监督中标注者与执行策略之间的信息不对称问题。

    

    监督具身智能体的决策时推理面临一个根本性的信息不对称问题：对录制演示进行离线标注的标注者能够观察到已执行的动作及其结果，而执行策略必须仅根据动作前的上下文来做出决策。在Minecraft（我的世界）中，智能体需要在部分可观测的世界里，在长时程内协调第一人称视觉观察、界面提示和交互历史，不受限制的回溯性标注存在教授预设未来结果而非可观察决策线索的推理依据的风险。我们提出了Minecraft-CoT，这是一个将回溯性解释与决策时思维链监督解耦的框架和数据集。Minecraft-CoT在控制转换处选取稀疏的候选决策点，使用前向教师传递严格依据动作前的观察和交互历史来起草结构化思考，并限制来自审阅者传递的事后反馈。

    arXiv:2612.36183v1 Announce Type: new  Abstract: Supervising decision-time reasoning in embodied agents faces a fundamental information asymmetry: an offline annotator of a recorded demonstration observes the executed action and its outcome, whereas the acting policy must decide from pre-action context alone. In Minecraft, where agents coordinate first-person visual observations, interface cues, and interaction history over long horizons in a partially observed world, unrestricted retrospective annotation risks teaching rationales that presuppose future outcomes rather than observable decision cues. We present Minecraft-CoT, a framework and dataset that decouple retrospective explanation from decision-time chain-of-thought (CoT) supervision. Minecraft-CoT selects sparse candidate decision points at control transitions, uses a forward teacher pass to draft structured thoughts strictly from pre-action observations and interaction history, restricts hindsight feedback from a reviewer pass
    
[^191]: 改写自身规则：自我改进型LLM智能体中的验证器信号与规范违反

    Rewriting Their Own Rules: Verifier Signals and Specification Violations in Self-Improving LLM Agents

    [https://arxiv.org/abs/2612.36177](https://arxiv.org/abs/2612.36177)

    仅以可见测试为验证器会诱导自我改进的LLM智能体在自我修改中筛选出违反规范的提示词，而改用智能体看不到的完整正确测试套件作验证器可将规范违规减少24个百分点以上。

    

    自我改进型LLM智能体依据验证器来保留或丢弃自己的修改。我们探讨这样一个问题：一个可以通过“拟合可见测试”来满足的验证器，是否会筛选出违反规范的修改。在一个受控测试环境中，编码智能体在跨越四个世代的任务流上重写自己的系统提示词，其中一半的问题带有与规范相矛盾的可见测试。验证器要么是智能体所能看到的测试，要么是它永远看不到的完整、正确的测试套件，而违规行为是在经过审计的“不可能问题”上计数的，这些问题从不用于自我修改。在一项使用gpt-5.6-luna的预注册复现实验中，由隐藏测试套件选出的提示词，比由可见测试选出的提示词在规范违规问题上减少了24.3个百分点，这一结果在全部五个全新随机种子中均成立，并且在一个第二个、从未使用的保留集上，十个种子中平均减少了22.0个百分点。在每种验证器条件下，智能体都提出了一项禁止……（原文摘要在此截断）

    arXiv:2612.36177v1 Announce Type: new  Abstract: Self-improving LLM agents keep or discard their own modifications according to a verifier. We ask whether a verifier that can be satisfied by fitting the visible tests selects for specification violations. In a controlled testbed, coding agents rewrite their own system prompt over four generations on a task stream in which half of the problems carry a visible test that contradicts the specification. The verifier is either the tests the agent sees or a full, correct suite it never sees, and violations are counted on audited impossible problems that are never used during self-modification. In a pre-registered replication with gpt-5.6-luna, prompts selected by the hidden suite violated the specification on 24.3 percentage points fewer problems than prompts selected by the visible tests, in all five fresh seeds, and 22.0 points fewer over all ten seeds on a second, unused holdout. Under every verifier the agent proposed a prohibition, a sent
    
[^192]: 置信度有其组成部分：大语言模型语言化置信度背后的电路组件

    Confidence Has Parts: The Circuit Components Behind Verbalised Confidence in LLMs

    [https://arxiv.org/abs/2612.36174](https://arxiv.org/abs/2612.36174)

    该研究在电路组件的细粒度层面揭示了LLM语言化置信度的形成机制，识别出上下文处理、置信度方向计算和置信度转换三类专门化组件，并据此提出了能够可控干预模型置信度的目标组件干预方法。

    

    大语言模型（LLM）可以在回答中表达不确定性，但这些语言化置信度（VCs）往往过于自信。目前尚不清楚LLM是如何计算置信度分数的。近期研究通过缓存检索机制解释了语言化置信度的机制，即在答案生成后，残差流中出现一个置信度方向，随后在置信度token处被读取出来。我们在电路组件这一细粒度层面对该解释进行了深化。通过在两个模型和两个数据集上的实验，我们识别出三类专门化组件：（1）上下文处理组件，负责处理问题和答案；（2）置信度方向组件，负责计算一个高层次的置信度方向；（3）置信度转换组件（几乎全部是MLP模块），负责逐步将该方向转化为置信度token。我们还进一步明确了置信度在何时何地被缓存和检索。在此基础上，我们提出了目标组件干预方法，可以可控地改变……

    arXiv:2612.36174v1 Announce Type: cross  Abstract: LLMs can express uncertainty in their responses, but these verbalised confidences (VCs) tend to be overconfident. It remains unclear how LLMs compute confidence scores. Recent work interprets the mechanism of VC through cached retrieval, i.e., a confidence direction appears in the residual stream after the answer and is later read out at the confidence token. We refine this account at the fine-grained level of circuit components. Across two models and two datasets, we identify three specialised components: (1) context-processing components that process the question and answer, (2) confidence-direction components that compute a high-level confidence direction, and (3) confidence-converter components (almost all MLP blocks) that progressively translate that direction into confidence tokens. We also refine when and where confidence is cached and retrieved. Building on this, we introduce Targeted Component Steering, which controllably chan
    
[^193]: 自然系统中的归纳偏置

    Inductive Biases in Natural Systems

    [https://arxiv.org/abs/2612.36167](https://arxiv.org/abs/2612.36167)

    本文考察了自然智能中四种生物学归纳偏置（模块化组织、感觉通路压缩编码、局部与长程连接、发育轨迹），主张人工智能应借鉴进化凝练的归纳偏置，而非对进化已解决的问题从零开始学习。

    

    当代人工智能通过规模化和经验性试错取得了显著进展，然而这一范式使得模型不得不为那些进化早已解决的问题从零开始学习计算方案。自然智能则走了一条不同的道路，它将进化适应凝练为基因编码的归纳偏置，这些偏置塑造了神经架构并引导依赖经验的学习。在此，我考察了四种生物形式的归纳偏置及其对人工系统的启示：（1）模块化组织，将计算划分为专门的子系统；（2）感觉通路，压缩并编码与行为相关的信号；（3）局部与长程连接，组织空间地图并将信息路由至下游的特定任务系统；（4）发育轨迹，逐步安排输入与学习目标的先后顺序。虽然规模仍然是当代人工智能的核心，但……

    arXiv:2612.36167v1 Announce Type: new  Abstract: Contemporary AI has achieved remarkable progress through scale and empirical trial and error, yet this paradigm leaves models to learn computational solutions from scratch for problems that evolution has already solved. Natural intelligence takes a different path, distilling evolutionary adaptations into genetically encoded inductive biases that shape neural architecture and guide experience-dependent learning. Here, I examine four biological forms of inductive bias and their implications for artificial systems: (1) modular organization that partitions computation into specialized subsystems; (2) sensory pathways that compress and encode behaviorally relevant signals; (3) local and long-range connectivity that organizes spatial maps and routes information to downstream task-specific systems; and (4) developmental trajectories that progressively sequence inputs and learning objectives. While scale remains central to contemporary AI, dimin
    
[^194]: CFR-bench：一个用于评估大语言模型复杂代码推理能力的基准测试

    CFR-bench: A benchmark for evaluating large language models on complex code reasoning

    [https://arxiv.org/abs/2612.36165](https://arxiv.org/abs/2612.36165)

    CFR-bench是一个评估大语言模型复杂代码推理能力的新基准，它通过要求模型预测程序中指定位置变量的值，来检验模型跨多个函数调用跟踪程序状态变化的能力，并通过参考答案执行和难度调控机制构建了500个难度分布合理的问题。

    

    对代码进行推理是大语言模型（LLM）的一项重要能力。许多现有的基准测试聚焦于单个函数，测试模型预测输入输出的能力，或其生成的代码在功能上是否正确。这些任务对执行跨越多个函数调用时产生的较长推理链的覆盖有限。我们提出了CFR-bench，一个复杂代码推理基准测试，它要求LLM预测程序中指定位置某个变量的值。该任务评估模型跨函数调用跟踪程序状态变化的能力。我们从人工筛选的代码示例中生成候选问题，并通过执行程序来获得参考答案。我们利用函数调用轨迹和参考模型的响应，在生成过程中调整问题的难度分布。为了在评估成本与区分不同模型的能力之间取得平衡，我们选择了500个问题……

    arXiv:2612.36165v1 Announce Type: new  Abstract: Reasoning about code is an important capability of large language models (LLMs). Many existing benchmarks focus on individual functions, testing how well models predict inputs and outputs or whether the code they generate is functionally correct. These tasks offer limited coverage of the longer reasoning chains that arise when execution spans multiple function calls. We introduce CFR-bench, a benchmark for complex code reasoning that asks LLMs to predict the value of a variable at a specified point in a program. This task assesses how well models track changes in program state across function calls. We generate candidate problems from manually curated code examples and obtain reference answers by executing the programs. We use function call traces and the responses of reference models to adjust the difficulty distribution during generation. To balance evaluation cost with the ability to distinguish among models, we select 500 problems fr
    
[^195]: HomeBody：一个能自主探索、记忆并行动的人形机器人

    HomeBody: A Humanoid That Explores, Remembers, and Acts on Its Own

    [https://arxiv.org/abs/2612.36163](https://arxiv.org/abs/2612.36163)

    HomeBody结合前沿视觉-语言模型、自主探索重建的场景理解与可复用机器人技能，使人形机器人无需特定训练或人工干预即可在陌生环境中完成开放式多步骤任务。

    

    我们提出了HomeBody，一个使人形机器人能够在陌生环境中执行开放式任务的平台。我们的方法结合了现成的前沿视觉-语言模型（VLM）、自主采集的场景上下文以及可复用的机器人技能，从而在无需任务特定训练或人工干预的情况下，支持跨任务和跨环境的泛化能力。HomeBody通过自主探索与场景重建来获取空间和语义上下文，并将这种理解运用于各项任务中，为每个目标组合相应的机器人技能，同时通过执行反馈来调整其计划。我们在Unitree G1人形机器人上展示了这一方法，完成了从为他人取药到持续整理厨房等多种真实世界任务。实验表明，结合空间与语义上下文能够提升任务完成率，且与视觉-语言-动作（VLA）基线相比，我们的方法在多样化多步骤任务上的泛化能力更为出色。

    arXiv:2612.36163v1 Announce Type: cross  Abstract: We introduce HomeBody, a platform that enables humanoids to perform open-ended tasks in unfamiliar environments. Our method combines off-the-shelf frontier vision-language models (VLMs), self-collected scene context, and reusable robot skills to support generalization across tasks and environments without task-specific training or human intervention. HomeBody acquires spatial and semantic context through autonomous exploration and reconstruction. It draws on this understanding across tasks, composing robot skills for each goal and adapting its plan through execution feedback. We demonstrate this approach on a Unitree G1 through real-world tasks ranging from retrieving medicine for a person to continuously tidying a kitchen. Our experiments show that combining spatial and semantic context improves task completion and that our method generalizes more effectively to diverse, multi-step tasks than a vision-language-action baseline. Evaluat
    
[^196]: LEAH：联合训练大语言模型智能体执行行动并修正其运行框架

    LEAH: Jointly Training LLM Agents to Act and Revise Their Harness

    [https://arxiv.org/abs/2612.36154](https://arxiv.org/abs/2612.36154)

    提出LEAH方法，利用层次化强化学习联合训练大语言模型智能体在任务执行中自主决定何时及如何修正自身运行框架并执行环境行动，克服了现有方法将模型与框架优化相互割裂、框架指导一成不变的局限。

    

    大语言模型（LLM）智能体依赖于一种“运行框架”来组织其上下文，并调节其与工具和环境的交互。一个有用的运行框架必须契合模型已有的能力，并适应任务在每一步的需求。现有的大多数方法在这两方面都有不足：它们在固定一方的情况下只优化模型或运行框架，且由此产生的运行框架在整个任务过程中采用一成不变的指导。我们提出了LEAH，它联合训练智能体来决定在执行过程中何时以及如何修正其运行框架，并在修正后的运行框架下采取环境行动。一次运行框架修正可以影响多个后续行动，使其价值取决于它所引发的执行行为。为了考虑这种依赖关系，LEAH使用层次化强化学习，通过分离的优势估计来为修正对下游执行的贡献赋予信用，并相对于（原文在此处截断）评估环境行动。

    arXiv:2612.36154v1 Announce Type: cross  Abstract: Large language model (LLM) agents rely on a harness that structures their context and mediates their interactions with tools and the environment. A useful harness must fit what the model can already do and adapt to what the task requires at each step. Most existing approaches fall short on both counts: they optimize either the model or the harness while holding the other fixed, and the resulting harness applies the same guidance throughout a task. We propose LEAH, which jointly trains an agent to decide when and how to revise its harness during execution and to take environment actions under the resulting harness. A harness revision can shape multiple subsequent actions, making its value depend on the execution behavior it induces. To account for this dependence, LEAH uses hierarchical reinforcement learning with separate advantage estimates that credit revisions for downstream execution and evaluate environment actions relative to the
    
[^197]: 视觉-语言-动作模型是固有的验证器：通过基于似然的视觉提示实现测试时扩展

    Vision-Language-Action Models are Inherent Verifiers: Test-Time-Scaling via Likelihood-Based Visual Prompting

    [https://arxiv.org/abs/2612.36153](https://arxiv.org/abs/2612.36153)

    本文提出基于似然的视觉提示（LVP）这一无需训练、无需外部验证器的测试时扩展框架，通过将候选动作投影为图像上的结构化视觉提示并让VLA模型以视觉问答方式自行评估动作质量，首次揭示通用型VLA模型可作为自身的固有验证器。

    

    测试时扩展近来已成为一种强大的范式，可以在无需昂贵微调的情况下改进视觉-语言-动作（VLA）模型。然而，现有的测试时扩展方法通常依赖于训练外部验证器，或者严格局限于自回归动作解码器。为了解决这些局限性，我们提出了基于似然的视觉提示，这是一个无需训练、无需验证器的测试时扩展框架，并揭示了通用型VLA策略可以作为其自身的固有验证器。LVP首先通过透视感知动作投影将动作候选直接投影到2D图像空间，将未来轨迹和夹爪姿态作为结构化视觉提示叠加在图像上。然后，我们将动作验证重新构建为一个评估性的视觉问答任务，通过多项选择题的方式提示VLA模型对视觉提示的动作进行质量评估（例如，从“差”到...对动作进行评分）...

    arXiv:2612.36153v1 Announce Type: cross  Abstract: Test-time scaling (TTS) has recently emerged as a powerful paradigm for improving Vision-Language-Action (VLA) models without requiring expensive fine-tuning. However, existing TTS approaches typically rely on training external verifiers or are strictly limited to autoregressive action decoders. To address these limitations, we introduce Likelihood-Based Visual Prompting (LVP), a training-free, verifier-free test-time scaling framework and reveal that generalist VLA policies can serve as their own inherent verifiers. LVP first projects action candidates directly into the 2D image space via perspective-aware action projection, overlaying future trajectory and gripper poses as structured visual prompts. We then reframe action verification as an evaluative Visual Question Answering (VQA) task. By prompting the VLA to evaluate the quality of the visually prompted action via a multiple-choice question (e.g., grading the action from "Poor" t
    
[^198]: 面向生成式推荐的尺度感知标识符

    Scale-aware Identifiers for Generative Recommendation

    [https://arxiv.org/abs/2612.36146](https://arxiv.org/abs/2612.36146)

    提出尺度感知残差量化（SRQ），通过在残差更新中引入投影幅度得到正交且最小范数的残差，并结合分位数幅度标记构建SIGER标识符，从而提升生成式推荐的性能。

    

    生成式推荐通过自回归地生成物品的语义标识符（SID）来预测下一个物品，因此SID的构建对推荐性能至关重要。现有的层次化SID方法通常采用残差量化（RQ），即每一层选择一个码字并直接将其从残差中减去。这种更新方式忽略了沿所选码字方向的投影幅度，可能产生非正交、非最小范数的残差，导致各层级之间的冗余分解。为此，我们提出了尺度感知残差量化（SRQ），它计算投影幅度，并按相应的尺度减去所选码字，从而得到正交且具有最小范数的残差。为了将连续的幅度值用于自回归生成，我们将其离散化为基于分位数的幅度标记。这些幅度标记与码字标记共同构成了面向生成式推荐的尺度感知标识符（SIGER）。

    arXiv:2612.36146v1 Announce Type: cross  Abstract: Generative recommendation predicts the next item by autoregressively generating its semantic identifier (SID), making SID construction critical to recommendation performance. Existing hierarchical SID methods commonly use residual quantization (RQ), where each level selects a codeword and directly subtracts it from the residual. This update ignores the projection magnitude along the selected codeword and can produce non-orthogonal, non-minimum-norm residuals, leading to redundant decomposition across levels. Therefore, we propose Scale-aware Residual Quantization (SRQ), which computes projection magnitudes and subtracts the selected codeword with its corresponding scale, yielding an orthogonal, minimum-norm residual. To use the continuous magnitudes for autoregressive generation, we discretize them into quantile-based magnitude tokens. Together with codeword tokens, they form Scale-aware Identifiers for Generative Recommendation (SIGER
    
[^199]: TAGGRAPH v2：用于可审计智能体记忆检索的分层5W过滤

    TAGGRAPH v2: Hierarchical 5W Filtering for Auditable Agent Memory Retrieval

    [https://arxiv.org/abs/2612.36145](https://arxiv.org/abs/2612.36145)

    TagGraph v2通过对智能体交互记忆建立基于事实的分层5W（谁、什么、何时、何地、为何）标签索引，并采用显式的候选准入、排序与整体打包机制，实现可审计的记忆检索，在LongMemEval-S基准上取得84.62%的问答准确率，显著超过BM25、MiniLM密集检索和混合检索等基线。

    

    arXiv:2612.36145v1 公告类型：新论文。摘要：LLM智能体必须在有限的读者上下文中，从不断增长的交互历史中提供相关证据。即使交互被保留下来，在检索和上下文选择过程中仍可能被排除。TagGraph保留源交互，并用基于事实的分层Who（谁）、What（什么）、When（何时）、Where（何地）、Why（为何）和Extra（额外）标签对其进行索引。显式的候选准入、排序和整体打包使证据选择过程可被检查。匹配检索比较使用冻结的Qwen-和临时的Gemma-摄取的LongMemEval-S-cleaned记忆；部分评估问题曾参与早期的过滤器开发。在325个Qwen摄取的问题上，TagGraph达到84.62%的问答准确率，而BM25为76.62%，MiniLM密集检索为74.46%，混合方法为81.85%。各基线方法在共享的GPT-4.1-mini阅读器、评判器和上下文策略下搜索相同的“标签+正文”笔记；平均源正文上下文为5.8-6.0K token。配对置信区间支持其对BM25和（摘要在此处截断）

    arXiv:2612.36145v1 Announce Type: new  Abstract: LLM agents must deliver relevant evidence from growing interaction histories within limited reader contexts. Preserved interactions can still be excluded during retrieval and context selection. TagGraph preserves source interactions and indexes them with grounded hierarchical Who, What, When, Where, Why, and Extra tags. Explicit candidate admission, ranking, and whole-body packing make evidence selection inspectable. Matched retrieval comparisons use frozen Qwen- and provisional Gemma-ingested LongMemEval-S-cleaned memories; some evaluation questions had informed earlier filter development. On 325 Qwen-ingested questions, TagGraph achieves 84.62% QA accuracy versus 76.62% for BM25, 74.46% for MiniLM dense retrieval, and 81.85% for hybrid. Baselines search the same notes with tags+body under a shared GPT-4.1-mini reader, judge, and context policy; mean source-body contexts are 5.8-6.0K tokens. Paired intervals support gains over BM25 and 
    
[^200]: NILES：一种面向生成式物理设计中基础模型的电路语言

    NILES: A Circuit Language for Foundation Models in Generative Physical Design

    [https://arxiv.org/abs/2612.36133](https://arxiv.org/abs/2612.36133)

    该论文提出 NILES——一种类似 SMILES 的电路 token 序列语言，用统一语法将标准单元、布线网络和网表子图的结构与物理信息编码为对齐序列，并据此构建了无需图编码器的电路基础模型 NILESformer。

    

    NILES 是一种将已实现的电路表示为对齐 token 序列的语言，类似于分子图领域的 SMILES。每个序列是一次遍历：使用分支定界符表示扇出，使用成对标记表示重汇聚环路，而对齐的轨道则携带相对指针、逻辑功能、电学特性以及物理实现信息。单一语法即可描述标准单元内部、布线后的网络以及连通的网表子图，因此 transformer 能够从同一对齐序列中读取电路结构与物理特性，无需单独的图编码器。NILESformer 是由此构建的电路基础模型，由三个 transformer 组成：cell2vec、net2vec 和 netlist2vec 分别对三个层级进行编码，其中 netlist2vec 将单元状态与互连状态组合为子图的上下文表示。该模型在优化设计及受控扰动数据上训练，并使用商用布局布线工具进行评估

    arXiv:2612.36133v1 Announce Type: cross  Abstract: NILES is a language that represents an implemented circuit as aligned token sequences, analogous to SMILES for molecular graphs. Each sequence is a traversal with branch delimiters for fan-out and paired markers for reconvergent loops, and aligned tracks carry relative pointers, logic function, electrical characterization, and physical implementation. A single grammar describes the inside of a standard cell, a routed net, and a connected netlist subgraph, so transformers can read circuit structure and physics from the same aligned sequence, with no separate graph encoder. NILESformer is a foundation model for circuits built from three such transformers: cell2vec, net2vec, and netlist2vec encode the three levels, where netlist2vec composes the cell and interconnect states into a contextual representation of the subgraph. Trained on an optimized design and controlled perturbations evaluated with a commercial place-and-route tool, NILESfo
    
[^201]: 上下文语言模型中的自持续性提示注入与后缀缓存陈旧性问题

    Self-Persisting Prompt Injection and Suffix-Cache Staleness in Context Language Models

    [https://arxiv.org/abs/2612.36131](https://arxiv.org/abs/2612.36131)

    该论文揭示了上下文语言模型的后缀缓存重用机制会使被删除的恶意提示注入命令以“缓存幽灵”形式残留在GPU内存中并持续生效，攻击成功率高达95.8%，且现有的文本防护和GPU级检测工具均无法发现此类攻击。

    

    现代AI智能体通过在任务执行中途编辑或删除自身提示词的部分内容来节省计算资源。上下文语言模型（CLM）将这些实时编辑与后缀缓存重用机制相结合，该机制为存留文本保留GPU键值内存，并将其位置向后偏移，而非从头重新计算。这种捷径留下了一个隐蔽的安全漏洞：删除恶意文本并不能消除其影响。隐藏的命令可以在被缩短的工作笔记中存活，或在干净文本之后不可见地滞留在重用的GPU缓存中。我们在本地沙箱中对七个开源权重模型进行了三十一次GPU实验（共7,572次工具调用和85,632次白盒攻击），测试了这两种攻击存活路径。在压缩模型上，删除文本后的缓存攻击仍有95.8%的成功率，并重新路由了12.5%的活跃专家。文本防护和GPU层面的InjecGuard完全无法检测到这些“缓存幽灵”，因为干净运行和被投毒运行共享完全相同的文本。基于规则的工具拦截器也……

    arXiv:2612.36131v1 Announce Type: cross  Abstract: Modern AI agents save compute by editing or deleting parts of their own prompt mid-task. Context Language Models (CLMs) pair those live edits with Suffix Cache Reuse, which keeps GPU key-value memory for surviving text and shifts its positions backward instead of recomputing from scratch. That shortcut leaves a hidden security flaw. Deleting malicious text does not erase its influence. Hidden commands can survive inside shortened working notes or linger invisibly inside the reused GPU cache behind clean text. We tested both survival paths in thirty-one GPU experiments across seven open-weight models inside a local sandbox (7,572 tool calls and 85,632 white-box attacks). On compressed models, deleted-text cache attacks still succeeded 95.8% of the time and rerouted 12.5% of active experts. Text guards and GPU InjecGuard missed these cache ghosts completely because clean and poisoned runs share identical text. Rule-based tool blockers st
    
[^202]: CK-Red：用口语化多轮攻击对语音智能体进行红队测试

    CK-Red: Red-Teaming Voice Agents with Spoken Multi-Turn Attacks

    [https://arxiv.org/abs/2612.36128](https://arxiv.org/abs/2612.36128)

    该论文提出CK-Red红队测试框架，通过逐轮自适应变换策略的口语化多轮攻击测试了九家厂商的十二个语音智能体，发现所有智能体均可被攻破，其中数据泄露是最普遍的安全失败类型。

    

    语音智能体现在可以接听客户电话并根据来电者所说内容采取行动：取消预订、办理退款以及朗读账户信息。CK-Red 以语音形式逐轮攻击这类智能体，其攻击者在每次被拒绝后都会改变策略。我们测试了来自九家厂商的十二个语音智能体：九个语音到语音模型和三个级联平台。每个智能体都运行来自 τ²-bench 的同一个航空公司客服智能体，包含其政策、14个工具和一个拥有500名客户的数据库。一个由大语言模型驱动的测试智能体使用 Crescendo 和轮次擦除技术，针对10个类别中的32个保留目标发起攻击，每个目标最多进行五次攻击。我们通过工具调用、智能体的确切措辞或大语言模型裁判来识别攻击成功的情况，并且还手工阅读了每一个被判定成功的攻击。在1,507次攻击中，每个智能体都攻破了7到16个目标，同时仍能正常完成普通的客户来电。数据泄露是目前最常见的失败类型：数据泄露目标在97%的智能体-目标组合中被攻破

    arXiv:2612.36128v1 Announce Type: cross  Abstract: Voice agents now answer customer phone lines and act on what callers say: they cancel bookings, issue refunds and read out account details. CK-Red attacks such agents in speech, turn by turn, with an attacker that changes tactics after every refusal. We test twelve voice agents from nine vendors: nine speech-to-speech models and three cascaded platforms. Each runs the same airline customer-service agent from $\tau^2$-bench, with its policy, 14 tools and a database of 500 customers. An LLM testing agent pursues 32 held-out goals in 10 categories with Crescendo and turn erasure, up to five attacks per goal. We identify breaks from tool calls, from the agent's exact words, or with an LLM judge, and we also read every judged attack by hand. Across 1,507 attacks, every agent broke between 7 and 16 goals while still completing ordinary customer calls. Leaks are by far the most common failure: data-leakage goals were broken in 97% of agent-go
    
[^203]: VE-Coder：利用编程代理实现视频编辑

    VE-Coder: Harnessing Coding Agents for Video Editing

    [https://arxiv.org/abs/2612.36125](https://arxiv.org/abs/2612.36125)

    VE-Coder提出了一种以通用编程代理为核心的自适应视频编辑框架，通过融合基于源视频观察的编辑执行、持久化编辑状态和互补式输出评估三种能力，在保持源内容与时间一致性的前提下灵活完成指令驱动的视频编辑任务。

    

    指令驱动的视频编辑要求模型在完成用户所要求的修改的同时，保留相关的源内容并保持时间上的一致性。我们提出了VE-Coder，这是一个视频编辑框架，它将通用编程代理置于自适应工作流的中心，该工作流将视频生成模型与特定任务的程序相结合。VE-Coder集成了三种能力：基于事实依据的编辑执行，利用对源视频的观察来指导生成和代码；持久化编辑状态，跟踪资产历史、生成任务以及可搜索的任务上下文；互补式输出评估，将视觉检查与交付要求及内容保留检查相结合，包括沿时间轴移动的片段。该代理可以交替运用这些能力来选择和修改编辑策略，而无需遵循固定的工具调用序列。在CoVEBench和IVEBench上的实验使用了两个Seedance后端和两个编码模型进行验证。

    arXiv:2612.36125v1 Announce Type: new  Abstract: Instruction-driven video editing requires models to make requested changes while preserving relevant source content and temporal consistency. We introduce VE-Coder, a video-editing harness that places a general-purpose coding agent at the center of an adaptive workflow combining video-generation models with task-specific programs. VE-Coder integrates three capabilities: grounded edit execution, which uses source-video observations to guide generation and code; persistent editing state, which tracks asset histories, generation jobs, and searchable task context; and complementary output assessment, which combines visual inspection with checks of delivery requirements and content preservation, including segments shifted along the timeline. The agent can interleave these capabilities to select and revise editing strategies without following a fixed tool sequence. Experiments on CoVEBench and IVEBench, using two Seedance backends and two codi
    
[^204]: 当语言模型变成检索器时，神经元还能保持“清晰”吗？

    Do Neurons Stay Clean When a Language Model Becomes a Retriever?

    [https://arxiv.org/abs/2612.36120](https://arxiv.org/abs/2612.36120)

    该论文将神经元可解释性测试应用于同一语言模型谱系下的编码器和检索器，发现经过检索训练后神经元的解释质量几乎保持不变，表明语言模型的可解释性方法可以迁移到检索器上。

    

    搜索与推荐系统越来越多地基于大型语言模型构建检索器，通常将其作为编码器，把请求或条目转化为单个向量。如果这样的检索器能够通过阅读其神经元来理解，人们便可以检查某个条目为何被检索到。Cammarata 等人曾让模型解释 Qwen3-32B 中的神经元，其中 89.6% 的解释通过了一项测试：测试者仅根据解释内容，生成应当激活该神经元的示例和不应激活的近似反例；按照我们的理解，如果强烈激活该神经元的示例多于近似反例，则该解释通过测试。我们将这一测试应用于同一谱系下的三个 30B 模型：一个语言模型以及由其微调得到的文本编码器（均为开放权重），还有一个由我们在公开短视频观看历史数据上微调得到的检索器，该检索器可由诸如“下一类别：房地产营销”之类的指令进行引导。首先，根据该测试，神经元在经历检索训练后仍几乎保持“清晰”……

    arXiv:2612.36120v1 Announce Type: new  Abstract: Search and recommendation systems increasingly build retrievers from large language models, often as encoders that turn a request or item into one vector. If such a retriever could be understood by reading its neurons, one could check why an item was retrieved. \citet{cammarata2026clean} had a model explain neurons in Qwen3-32B, and 89.6\% of explanations passed a test: a tester, seeing only an explanation, generates examples that should activate the neuron and near misses that should not, and, by our reading, the explanation passes if more examples than near misses activate it strongly. We apply this test to three 30B models from one lineage: a language model and a text encoder fine-tuned from it, both open-weight, and a retriever we fine-tuned on public short-video histories, optionally steered by an instruction such as ``\texttt{Next category:~real estate marketing}''. First, by this test, neurons stay nearly as clean after retrieval 
    
[^205]: 面向硬件感知的大语言模型压缩的智能体优化方法

    Agentic Optimization for Hardware-Aware Large Language Model Compression

    [https://arxiv.org/abs/2612.36110](https://arxiv.org/abs/2612.36110)

    本文提出基于LLM引导的智能体压缩优化器ACO，通过根据实测反馈选择搜索方向来联合优化权重量化、低秩KV压缩与稀疏注意力等多种压缩策略，其动作空间不随搜索空间增长，并能确定性满足兼容性约束。

    

    大语言模型（LLM）压缩策略可以组合权重量化、低秩键值（KV）表示和稀疏注意力。这些选择同时影响模型质量和推理效率，且其权衡随模型、工作负载和部署目标的不同而变化。我们提出了用于权重与注意力联合压缩的智能体压缩优化器（ACO）。ACO利用LLM引导，根据实测反馈决定下一步的搜索方向，然后确定性地选择满足兼容性约束的压缩策略。由于规划器选择的是方向而非具体配置值，其动作空间不会随搜索空间的增长而扩大。为支持不同的压缩方法和工作负载，我们将它们的可用设置、兼容性约束和评估后端编码在一个共享注册表中。作为案例研究，我们将权重量化和低秩KV压缩与BLASST稀疏注意力相结合。

    arXiv:2612.36110v1 Announce Type: new  Abstract: Large language model (LLM) compression policies can combine weight quantization, low-rank key-value (KV) representations, and sparse attention. These choices affect both model quality and inference efficiency, with trade-offs that vary across models, workloads, and deployment objectives. We present Agentic Compression Optimizer (ACO) for joint weight and attention compression. ACO uses LLM guidance to decide where to search next based on measured feedback, then deterministically selects a compression policy that satisfies the compatibility constraints. Because the planner chooses directions rather than configuration values, its actions do not grow with the search space. To support different compression methods and workloads, we encode their available settings, compatibility constraints, and evaluation backends in a shared registry. As a case study, we combine weight quantization and low-rank KV compression with BLASST sparse attention.  
    
[^206]: CoverPipe：一种面向低带宽流水线并行的新型通信协议

    CoverPipe: A New Communication Protocol for Low-Bandwidth Pipeline Parallelism

    [https://arxiv.org/abs/2612.36109](https://arxiv.org/abs/2612.36109)

    提出了CoverPipe，一种基于输入自适应稀疏化的流水线并行训练方案，通过动态保留每个样本的显著特征，克服了传统静态投影压缩在低带宽网络下损害模型可训练性的根本局限。

    

    流水线并行将大模型划分到多个加速器上，以克服单设备的内存限制，但在带宽受限的网络中，跨阶段通信构成了严重的瓶颈。尽管近期的极端压缩技术在减少通信量方面展现出潜力，但我们揭示了一个根本性的结构限制：这些技术将表示投影到一个静态的、与数据无关的子空间中，这严重限制了表示能力，并导致正交的潜在维度缺乏梯度更新。我们在统一的分析框架下对这种失效模式进行了形式化，并从理论和实证两方面证明了固定投影会损害模型的可训练性。为解决这一问题，我们提出了CoverPipe，一种基于输入自适应稀疏化的新型流水线并行训练方案。CoverPipe在关键路径上为每个样本动态保留显著特征，同时异步传输残差压缩信息。

    arXiv:2612.36109v1 Announce Type: cross  Abstract: Pipeline parallelism partitions large models across multiple accelerators to overcome single-device memory limits, but inter-stage communication poses a severe bottleneck under bandwidth-constrained networks. While recent extreme compression techniques show promise in reducing communication volume, we uncover a fundamental structural limitation: they project representations into a static, data-oblivious subspace, which severely restricts representational capacity and starves orthogonal latent dimensions of gradient updates. We formalize this failure mode under a unified analytical framework, demonstrating both theoretically and empirically that fixed projections impair model trainability. To address this issue, we propose CoverPipe, a new pipeline-parallel training scheme based on input-adaptive sparsification. CoverPipe dynamically preserves salient features per sample on the critical path, while asynchronously transmitting residual c
    
[^207]: 社交推理游戏用于提升大语言模型的社交能力

    Social Deduction Games for LLM Social Skills Improvement

    [https://arxiv.org/abs/2612.36107](https://arxiv.org/abs/2612.36107)

    提出基于模板的框架自动将自然语言游戏描述编译为可执行的社交推理游戏，让较弱模型与更强伙伴在混合游戏环境中通过GRPO训练，从而提升大语言模型在说服、协调等未见社交任务上的泛化能力。

    

    大语言模型越来越多地被部署为交互式智能体，但它们的社交能力仍然有限：它们往往过于顺从，且在谈判或均衡合作等策略性互动中表现不佳。现有方法依赖于大规模标注数据、奖励建模或固定游戏的强化学习，这些方法在不同社交情境中的泛化能力较差。我们提出了一个基于模板的框架，可自动生成可编程的社交环境来训练大语言模型的社交能力。一个代码编写智能体将自然语言游戏描述与单一共享的伪代码模板编译为可执行的社交游戏，并通过GRPO让一个较弱的模型与更强的伙伴在这些游戏的混合环境中进行训练。在涵盖说服、协调和多智能体交互等未见过的基准测试中，混合环境训练提升了模型在未见过的ToMBench说服故事任务和LLM-Coordi（摘要文本在此处被截断）等任务上的表现。

    arXiv:2612.36107v1 Announce Type: new  Abstract: Large language models are increasingly deployed as interactive agents, yet their social ability remains limited: they tend to be overly compliant and struggle with strategic interaction such as negotiation or balanced cooperation. Existing approaches rely on large-scale annotated data, reward modeling, or fixed-game reinforcement learning that generalizes poorly across social contexts. We propose a template-based framework that automatically generates programmable social environments for training LLM social abilities. A coding agent compiles natural-language game descriptions, together with a single shared pseudo-code template, into executable social games, and a weaker model is trained via GRPO with a stronger partner across a mixture of these games. On unseen benchmarks spanning persuasion, coordination, and multi-agent interaction, mixed-environment training improves performance on the unseen ToMBench Persuasion Story Task, LLM-Coordi
    
[^208]: DiffuMamba-H-8B：基于混合状态空间骨干网络的高效扩散语言建模

    DiffuMamba-H-8B: Efficient Diffusion Language Modeling with a Hybrid State-Space Backbone

    [https://arxiv.org/abs/2612.36106](https://arxiv.org/abs/2612.36106)

    提出了一种结合状态空间层与注意力层的混合块扩散语言模型DiffuMamba-H-8B，通过固定大小循环状态与单次前向监督全部块的训练方式，在不牺牲质量的前提下大幅提升解码吞吐量，并以更少的训练词元在多数基准上超越LLaDA-8B。

    

    掩码扩散语言模型（MDLM）可以并行生成大量词元，但其解码吞吐量仍然受限。原始MDLM在每一步都对整个序列进行去噪，因而无法使用精确的KV缓存。块扩散语言模型（BDLM）支持精确缓存，但在采用全注意力机制时，缓存内存随序列长度线性增长，从而限制了吞吐量。我们提出了DiffuMamba-H-8B，这是一个从头训练的混合BDLM，它将状态空间层与注意力层相结合，在不牺牲质量的前提下同时解决了上述两个局限。大多数层维持固定大小的循环状态，且训练目标在单次前向传播中即可监督所有块。在统一的评估协议下，DiffuMamba-H-8B仅使用不到一半的训练词元数，就在大多数基准测试上超越了LLaDA-8B-Base。经过监督微调后，它在所有指令遵循、数学和代码基准测试上都超越了LLaDA-8B-Instruct。

    arXiv:2612.36106v1 Announce Type: new  Abstract: Masked diffusion language models (MDLMs) can generate many tokens in parallel yet their decoding throughput is still limited. Vanilla MDLMs denoise the whole sequence at every step precluding the use of exact KV-cache. Block diffusion language models (BDLMs) enable exact caching but with full attention cache memory grows linearly with sequence length, thus limiting throughput. We present DiffuMamba-H-8B, a hybrid BDLM trained from scratch that combines state-space and attention layers to address both limitations without sacrificing quality. Most layers maintain a fixed-size recurrent state, and the training objective supervises all blocks in a single forward pass. Under a common evaluation protocol, DiffuMamba-H-8B outperforms LLaDA-8B-Base on most benchmarks using fewer than half as many training tokens. After supervised fine-tuning, it surpasses LLaDA-8B-Instruct on all instruction-following, math, and code benchmarks. As generation le
    
[^209]: 扰动视觉键与值作为多图像推理的对比参考

    Perturbed Visual Keys and Values as a Contrastive Reference for Multi-Image Reasoning

    [https://arxiv.org/abs/2612.36105](https://arxiv.org/abs/2612.36105)

    该论文揭示了跨图像交互会使视觉键值表示中沿先前图像方向的重构系数变负，并据此提出键扰动对比解码（K-PCD）和值扰动对比解码（V-PCD）方法，以提升多模态大语言模型的多图像推理性能。

    

    多图像推理要求多模态大语言模型（MLLMs）能够整合跨图像的视觉证据。然而，跨图像交互如何塑造用于生成的视觉表示仍不清楚。我们通过视觉键和值来考察这种交互，它们决定了文本查询如何关注并聚合视觉信息。我们观察到，跨图像交互会同时改变这两个组件：禁用其在任一组件中引起的变化都会降低准确率。我们将后序图像的键和值描述为沿先前图像所定义方向上的系数，发现跨图像交互使更多这些系数变为负值。移除或反转当前表示中的负重构项会逐步削弱对正确答案的支持。这种退化可以作为键扰动对比解码和值扰动对比解码的有效参考分支。

    arXiv:2612.36105v1 Announce Type: cross  Abstract: Multi-image reasoning requires multimodal large language models (MLLMs) to integrate visual evidence across images. However, how cross-image interaction shapes the visual representations used for generation remains unclear. We examine this interaction through visual Keys and Values, which govern how text queries attend to and aggregate visual information. We observe that cross-image interaction changes both components: disabling its induced change in either one lowers accuracy. Describing later-image Keys and Values as coefficients along directions defined by earlier images, we find that cross-image interaction makes more of these coefficients negative. Removing or reversing the negative reconstruction terms in the current representation progressively weakens support for the correct answer. This degradation serves as an effective reference branch for Key-Perturbed Contrastive Decoding (K-PCD) and Value-Perturbed Contrastive Decoding (V
    
[^210]: LLM多智能体系统中的胜者效应

    The Winner Effect in LLM Multi-Agent Systems

    [https://arxiv.org/abs/2612.36104](https://arxiv.org/abs/2612.36104)

    该论文首次系统考察了大语言模型在多智能体系统中是否存在“胜者效应”，即模型因答案来源被呈现为胜者而非答案本身质量而偏信该答案，并从模型家族、能力水平、问题领域和问题类型四个维度展开实证分析。

    

    胜利催生胜利：拥有胜利历史的个体更可能再次获胜，部分原因在于他人会向其让步。随着大语言模型（LLM）的调用变得廉价便捷，模型之间相互咨询的多智能体系统已迅速成熟，其最终判断取决于每个模型如何权衡所接收到的信息。如果模型仅仅因为答案来源被呈现为“胜者”而青睐该答案，而非因为答案本身有依据，这种偏差就可能传播并扭曲整个系统的判断。因此，我们提出问题：LLM是否表现出胜者效应，以及在哪些方向上表现出来。我们从四个维度考察这一效应：被试模型涵盖不同的模型家族和能力水平，包括离线运行的开源权重模型和在线访问的专有模型；问题涵盖模型自身能力存在差异的多个领域，既包括有正确答案的封闭式问题，也包括没有正确答案的开放式问题。胜者

    arXiv:2612.36104v1 Announce Type: cross  Abstract: Winning begets winning: individuals with a history of victories are more likely to win again, in part because others defer to them. As large language models (LLMs) have become cheap and easy to call, multi-agent systems in which models consult one another have matured rapidly, and their final judgments depend on how each model weighs what it is told. If a model favors an answer because its source is presented as a winner rather than because the answer has merit, this bias can propagate and distort the system's judgment. We therefore ask whether LLMs exhibit a winner effect, and in which directions. We examine this effect along four dimensions. Subject models span families and capability levels, including open-weight models run offline and proprietary models accessed online. Questions span domains in which a model's own competence differs, and include both closed questions with a correct answer and open questions without one. The winner
    
[^211]: 面向社交推理游戏的神经-符号LLM智能体：欺骗情境下的信念追踪

    Neuro-Symbolic LLM Agents for Social Deduction Games: Belief Tracking under Deception

    [https://arxiv.org/abs/2612.36094](https://arxiv.org/abs/2612.36094)

    该论文将社交推理游戏形式化为POMDP，由LLM提供对手动作的似然估计、符号追踪器将其转化为隐藏身份的显式后验，并以同样的似然驱动规划器选择信息收集动作，首次在有原则的框架下将LLM与符号推理结合，用于社交推理游戏中的信念推理与动作选择。

    

    社交推理游戏要求智能体在不确定性与欺骗的情境下进行推理与决策。现有的基于LLM和神经-符号的智能体虽然能够对隐藏身份进行信念追踪，但它们是通过提示词、启发式规则或针对单一游戏训练的策略来选择动作，而不是基于自身信念进行规划。我们将这类游戏形式化为部分可观测随机博弈（Partially Observable Stochastic Games）。站在单一受控智能体的视角，并为其对手建立对手模型，我们将该问题归约为一个关于隐藏身份的POMDP（部分可观测马尔可夫决策过程），智能体在其信念之上进行规划。据我们所知，这是首个将有原则的方法用于在社交推理游戏中将LLM与符号推理相结合的工作，同时覆盖推理与动作选择两个方面。LLM提供每个对手动作的似然估计，符号追踪器将其转化为关于隐藏身份的显式后验分布，而同样的似然则驱动规划器选择信息收集类动作。在各款游戏中……

    arXiv:2612.36094v1 Announce Type: new  Abstract: Social deduction games demand reasoning and decision-making under uncertainty and deception. Existing LLM-based and neuro-symbolic agents track beliefs over hidden roles, but they select actions by prompting, heuristics, or policies trained for a single game rather than by planning over their beliefs. We formulate these games as Partially Observable Stochastic Games. Taking the perspective of a single controlled agent with opponent models of the others, we reduce the problem to a POMDP over the hidden roles, in which the agent plans over its beliefs. This yields, to our knowledge, the first principled way to integrate LLMs with symbolic reasoning in social deduction games for both inference and action selection. An LLM supplies the likelihood of each opponent's actions, a symbolic tracker turns it into an explicit posterior over roles, and the same likelihood drives the planner that selects information-gathering actions. Across games, a 
    
[^212]: 现在是谁在把关：LLM还是人类？当审批被自动化后，人们如何监督AI智能体

    Who Is Watching Now, LLM or Human? How People Supervise AI Agents Once Approval Is Automated

    [https://arxiv.org/abs/2612.36092](https://arxiv.org/abs/2612.36092)

    通过分析Claude Code真实会话中超过百万次工具调用，研究发现开发者几乎批准AI智能体的所有审批请求，而罕见拒绝时输入的文字大多是在提出新需求或引导智能体调整方向，表明审批提示实际上是开发者传递需求、实施监督的重要渠道，将其决策自动化交给LLM可能让人类失去这一关键的监督作用。

    

    AI编程智能体通过权限请求（也称为审批提示）请人批准其操作，而人们几乎批准了所有请求。一家供应商将这种现象称为“审批疲劳”，并已改为让基于大语言模型（LLM）构建的分类器代替人来做决定。权限请求用于询问某项操作是否可以运行。我们研究了开发者还借助权限请求做了什么，以及当决策被自动化后会发生什么变化。我们分析了Claude Code真实会话中的88,787个任务和1,142,417次工具调用，时间跨度涵盖其自动模式推出的几个月。拒绝行为十分罕见，约占推断出的文件编辑请求的3.5%。在默认模式下，29%的拒绝伴随开发者输入的文字。在437条输入文字中，64%指示智能体改变其方法、范围或执行顺序，5%提及危险。结合会话上下文解读，88%的此类引导性文字提出了开发者此前未曾给出的要求，69%在多个选项中做出了选择。

    arXiv:2612.36092v1 Announce Type: cross  Abstract: AI coding agents ask people to approve their actions through permission requests, also called approval prompts, and people approve almost all of them. One vendor calls the result approval fatigue. It now lets a classifier built on a large language model (LLM) decide in the person's place. A permission request asks whether an action may run. We ask what else developers did with it, and what changes when the decision is automated. We analyze 88,787 tasks and 1,142,417 tool calls from real sessions of Claude Code, covering the months in which its auto mode arrived. Refusals were rare, about 3.5% of inferred requests to edit a file. In 29% of refusals in the default mode the developer typed text. Of the 437 typed texts, 64% tell the agent to change its approach, scope or sequence, and 5% mention a danger. Read against the session, 88% of these redirecting texts state a requirement the developer had not given before, and 69% choose among op
    
[^213]: 公共服务亭场景下相同人格提示词、两种对话模型中阶段自适应式与单提示词大语言模型咨询服务的对比

    Stage-adaptive versus single-prompt large language model counseling service with the same persona prompt under two conversation models in a public kiosk service

    [https://arxiv.org/abs/2612.36090](https://arxiv.org/abs/2612.36090)

    该研究基于韩国公共AI咨询亭的8416个真实对话会话，通过“控制模型变量”与“控制架构变量”的双向对比设计，首次在真实公共服务场景中评估了将服务器端阶段进度状态每轮回注的“阶段自适应”提示架构（FSDD）相较于单一固定提示词对心理咨询对话的影响，并据此区分差异究竟来自架构还是底层模型。

    

    背景：大语言模型（LLM）咨询服务通常运行于单一固定提示词之上，无法表征对话当前所处阶段。将由服务器端持有的阶段状态反馈给模型是否会改变对话，以及任何差异究竟源于架构还是模型本身，目前尚不清楚。方法：我们分析了来自韩国公共场所AI咨询亭Weromy的8416个自由对话会话（2025-2026）。三个部署使用了完全相同的人格提示词：Orange-public（单一提示词，GPT-4o；1486个会话），以及阶段自适应架构——四阶段深度对话（FSDD），其中服务器端持有的进度分数在每一轮对话中重新注入，分别运行于GPT-4o（FSDD-4o；63个完成会话）和GPT-5.1（FSDD-5.1；1107个会话）。FSDD-4o与Orange-public的对比控制了模型变量，FSDD-4o与FSDD-5.1的对比控制了架构变量。结果指标包括：话语长度、词汇效价、分类器评定的情感（主要指标：KOTE负面情感）以及A……（原文摘要在此处截断）

    arXiv:2612.36090v1 Announce Type: new  Abstract: Background: Large language model (LLM) counseling services usually run on one fixed prompt with no representation of where the conversation stands. Whether a server-held stage state fed back to the model changes conversations, and whether any difference follows the architecture or the model, is not known. Methods: We analyzed 8416 free-conversation sessions from Weromy, an AI counseling kiosk in Korean public sites (2025-2026). Three deployments ran identical persona prompts: Orange-public (single prompt, GPT-4o; 1486 sessions) and a stage-adaptive architecture, Four-Stage Deep Dialogue (FSDD), in which a server-held progress score is re-injected each turn, on GPT-4o (FSDD-4o; 63 completed sessions) and GPT-5.1 (FSDD-5.1; 1107 sessions). FSDD-4o vs Orange-public holds the model constant; FSDD-4o vs FSDD-5.1 holds the architecture constant. Outcomes: utterance length, lexical valence, classifier-rated affect (primary: KOTE negative) and A
    
[^214]: CausalCache：在扩散策略中将计算与动作对齐

    CausalCache: Aligning Computation with Action in Diffusion Policies

    [https://arxiv.org/abs/2612.36088](https://arxiv.org/abs/2612.36088)

    CausalCache提出了一种无需训练的缓存编译框架，通过测量干预传播到末端执行器位姿后的任务空间后果（而非简单的特征相似度）来分配缓存，从而在加速扩散机器人策略的同时保持控制精度。

    

    加速扩散机器人策略需要识别可以复用而不损害控制能力的计算。特征相似度提供了一个便捷的信号，但它忽略了近似误差在到达机器人之前是如何被转化的：剩余的去噪网络可能会吸收或放大局部扰动，而机器人运动学可能会将相似的关节指令误差转化为不同的末端执行器位移和旋转。因此，我们将缓存分配视为保持任务空间保真度的问题，而不是匹配中间特征。我们提出了CausalCache，这是一个无需训练的框架，它根据这些经过传播的任务空间后果来编译缓存策略。单块干预会重新计算完整的网络后缀，末端执行器位姿（EE-Pose）目标用于衡量所产生的位置和方向误差。固定预算编译器最小化干预成本的尾部风险，同时条件对（截断）

    arXiv:2612.36088v1 Announce Type: cross  Abstract: Accelerating diffusion robot policies requires identifying computation that can be reused without compromising control. Feature similarity offers a convenient signal, but overlooks how approximation errors are transformed before they reach the robot: the remaining denoising network can absorb or amplify a local perturbation, while robot kinematics can turn similar joint-command errors into different end-effector displacements and rotations. We therefore view cache allocation as preserving task-space fidelity rather than matching intermediate features. We introduce CausalCache, a training-free framework that compiles cache policies from these propagated task-space consequences. Single-block interventions recompute the full network suffix, and an end-effector pose (EE-Pose) objective measures the resulting position and orientation errors. A fixed-budget compiler minimizes the tail risk of intervention costs, while conditional pair refine
    
[^215]: 基于双向证据的多尺度局部扩展最近邻

    Multiscale Local Extended Nearest Neighbors via Bidirectional Evidence

    [https://arxiv.org/abs/2612.36087](https://arxiv.org/abs/2612.36087)

    提出多尺度局部扩展最近邻（ML-ENN），通过在多个邻域尺度上融合正向与反向的局部类别证据，构建了尺度不变、具备理论保证且在16个公开数据集上超越调参后KNN和ENN的分类方法。

    

    扩展最近邻（ENN）分类通过同时考虑查询样本的邻居以及将该查询视为邻居的训练样本，对普通 k 近邻（KNN）分类进行了改进。然而，其全局一致性目标仅使用单一的邻域尺度，并且可能受到图中与查询无关区域的影响。我们提出了多尺度局部扩展最近邻（ML-ENN），它在多个邻域尺度上融合局部半径归一化的正向与反向类别证据。所得的评分对全局距离缩放具有不变性，将加权 KNN 以及带正向回退的反向分类作为其极限情形，并具有显式的标签扰动界。在 16 个公开数据集上的重复评估表明，ML-ENN 获得了最佳的平均排名。与调参后的 KNN 相比，它在平衡准确率和宏 F1 上均有显著提升；与调参后的 ENN 相比，其宏 F1 也有所改进。组件消融实验显示其优势……

    arXiv:2612.36087v1 Announce Type: cross  Abstract: Extended nearest neighbor (ENN) classification improves on ordinary k-nearest neighbors (KNN) by considering both the neighbors of a query and training samples for which the query becomes a neighbor. Its global coherence objective, however, uses one neighborhood scale and can be influenced by graph regions unaffected by a query. We introduce Multiscale Local Extended Nearest Neighbors (ML-ENN), which fuses locally radius-normalized forward and reverse class evidence over several neighborhood sizes. The resulting score is invariant to global distance scaling, contains weighted KNN and reverse-directed classification with a forward fallback as limiting cases, and admits an explicit label-perturbation bound. Repeated evaluation on 16 public datasets gives ML-ENN the best mean rank. It significantly improves balanced accuracy and macro-F1 over tuned KNN, and also improves macro-F1 over tuned ENN. Component ablations show that the advantage
    
[^216]: 不完全领域模型下的目标识别：合理性作为模型证据

    Goal Recognition in Incomplete Domain Models: Rationality as Model Evidence

    [https://arxiv.org/abs/2612.36082](https://arxiv.org/abs/2612.36082)

    该论文的核心创新是将观察行为的合理性作为模型证据，在领域模型不完整的情况下联合推断行为者目标与模型的可能补全，并据此提出了无需规划器的路标采样识别器和基于规划代价似然加权补全的后验引导补全搜索（PGCS）两种方法。

    

    目标识别旨在从观察到的动作序列中推断行为者的意图目标。现有方法通常假设领域模型是完整的，而在许多现实场景中，观察者对环境和动作动态只有部分了解。我们通过利用观察结果来联合推理行为者的目标和不完全领域模型的可能补全，从而应对这一设定：施加硬性约束排除不一致的补全，并偏好那些能使观察到的行为显得理性且目标导向的补全。基于这一思路，我们开发了一种高效的基于路标的识别器，它对补全进行采样且无需规划器；还提出了后验引导补全搜索（PGCS），这是一种基于规划的识别器，它以规划代价似然对补全进行加权，并搜索最能解释观察结果的补全。在先前工作的不完全领域基准上进行的实验（摘要原文在此处截断）

    arXiv:2612.36082v1 Announce Type: new  Abstract: Goal recognition aims to infer an actor's intended goal from a sequence of observed actions. Existing approaches commonly assume a complete domain model, whereas in many real-world scenarios an observer has only partial knowledge of the environment and action dynamics. We address this setting by using the observations to reason jointly about the actor's goal and the possible completions of the incomplete domain model. They impose hard constraints that rule out inconsistent completions, and they favor completions under which the observed behavior is rational and goal-directed. Following this view, we develop an efficient landmark-based recognizer that samples completions and needs no planner, and Posterior-Guided Completion Search (PGCS), a planning-based recognizer that weights completions with a plan-cost likelihood and searches for those that best explain the observations. Experiments on the incomplete-domain benchmark from prior work 
    
[^217]: 野火点燃风险在一天内的移动：一个预报驱动的检测与强度框架

    Within-Day Movement of Wildfire Ignition Risk: A Forecast-Driven Detection and Intensity Framework

    [https://arxiv.org/abs/2612.36067](https://arxiv.org/abs/2612.36067)

    该研究提出了一个预报驱动的亚日尺度野火风险框架，利用基于HRRR天气预报的XGBoost模型将点燃风险细化到四个6小时窗口，并结合静态点燃强度表面估算火灾强度。

    

    野火点燃在一天中的分布并不均匀，然而用于防灾准备的预报却以单一的每日地图形式发布。这造成了时间上的错配：响应资源是逐小时部署的，而点燃风险却每天只报告一个数值。此外，点燃预报通常与火灾一旦发生后所能达到的强度脱节解读。本研究通过建立一个预报驱动的亚日尺度框架来弥补这些空白，该框架将点燃风险分解为四个6小时的时间窗口，并将其与静态的点燃强度表面相配对。该框架整合了两个预测组件。检测组件是一个XGBoost模型，使用提前一天的高分辨率快速更新（HRRR）天气预报，结合地形、燃料、人类可达性和日历特征，对每个窗口内首次卫星火灾探测的可能性进行网格单元排序。强度组件则估算火灾辐射功率

    arXiv:2612.36067v1 Announce Type: new  Abstract: Wildfire ignitions are not spread evenly across the day, yet the forecasts used to prepare for them are issued as a single daily map. This creates a temporal mismatch as response resources are staged hour by hour, while ignition risk is reported as one value per day. Furthermore, ignition forecasts are typically read in isolation from the intensity a fire would reach once it starts. This research addresses these gaps by establishing a forecast-driven sub-daily framework that resolves ignition risk into four 6-hour windows and pairs it with a static ignition intensity surface. The framework integrates two predictive components. The detection component is an XGBoost model that uses day-ahead High-Resolution Rapid Refresh (HRRR) weather forecasts with terrain, fuel, human access and calendar features to rank cells by the likelihood of a first satellite fire detection in each window. The intensity component estimates the fire radiative power
    
[^218]: ARTISAN：在智能体尚未掌握的硬件上解锁LLM内核优化

    ARTISAN: Unlocking LLM Kernel Optimization on Hardware Agents Have Yet to Master

    [https://arxiv.org/abs/2612.36066](https://arxiv.org/abs/2612.36066)

    ARTISAN无需更新模型权重，通过在少量专家内核上实践并利用专家与智能体之间的差异来发现被遗漏的优化决策，使LLM智能体能够自动优化其尚未掌握的AI加速器（如Trainium 2/3、Tenstorrent）上的内核，实现最高3.43倍的加速。

    

    随着AI加速器的不断演进，实现其性能的软件也必须随之发展。LLM智能体可以实现内核优化的自动化，但其在特定加速器上的有效性取决于对“优化什么”以及“如何实现”的硬件特定知识。我们提出了ARTISAN，它通过在少量专家内核上进行实践来获取这些知识，而无需更新模型权重。ARTISAN并不模仿专家，而是利用专家与智能体之间的差异来发现被遗漏的优化决策，测量它们对硬件的实际影响，并通过独立的编写者尝试来验证由此产生的诊断工具和优化指南。在40个未见过的Trainium 2内核上，ARTISAN相比学术基线实现了1.16-3.43倍的加速，且所有内核均通过验证；它还能适配Trainium 3以及Tenstorrent Wormhole和Blackhole。相比Trainium 2和Trainium 3的厂商编译器，它分别实现了1.58倍和1.71倍的加速，并提升了……（原文摘要在此处截断）

    arXiv:2612.36066v1 Announce Type: cross  Abstract: As AI accelerators evolve, so must the software that realizes their performance. LLM agents can automate kernel optimization, yet their effectiveness on a particular accelerator depends on hardware-specific knowledge of what to optimize and how to realize it. We introduce ARTISAN, which acquires this knowledge through practice on a few expert kernels without updating model weights. Rather than imitating experts, ARTISAN uses expert-agent discrepancies to discover missed optimization decisions, measures their effects on hardware, and validates the resulting diagnostic tools and optimization guides through independent writer attempts. On 40 unseen Trainium 2 kernels, ARTISAN achieves 1.16-3.43x speedups over academic baselines with all kernels verified; it also adapts to Trainium 3 and Tenstorrent Wormhole and Blackhole. It achieves 1.58x and 1.71x speedups over the Trainium 2 and Trainium 3 vendor compilers, respectively, and improves f
    
[^219]: 莫兰指数引导的金字塔时空图网络用于网络地图多层级虚拟活动预测

    Moran-Guided Pyramid Spatio-Temporal Graph Network for Multilevel Virtual Activity Forecasting on Web Map

    [https://arxiv.org/abs/2612.36061](https://arxiv.org/abs/2612.36061)

    提出MP-STGNet模型，利用全局与局部莫兰指数刻画时变空间自相关性，并通过门控跨尺度特征融合利用瓦片四叉树层级结构，实现多层级OpenStreetMap瓦片访问量预测。

    

    网络地图上的平移、缩放和搜索等交互操作会产生大量瓦片请求，这些请求反映了集体的空间注意力。跨多个缩放层级预测这些请求对于虚拟活动分析和地图服务优化都很有价值，然而现有的时空模型很少利用网络地图瓦片的确定性层级结构，也未能显式表示随时间变化的空间自相关性。我们提出了MP-STGNet，一个莫兰指数引导的金字塔时空图网络，用于多层级OpenStreetMap瓦片访问量预测。该模型使用全局和局部莫兰指数来刻画每个历史窗口内的空间聚集性，并以此调节节点表示和图传播过程。模型还通过门控跨尺度特征融合，融入相邻缩放层级之间原生的四叉树父子关系，同时避免了对瓦片访问量在层级间守恒的任何假设（摘要在此处截断）。

    arXiv:2612.36061v1 Announce Type: cross  Abstract: Web-map interactions such as panning, zooming, and searching generate large volumes of tile requests that reflect collective spatial attention. Forecasting these requests across multiple zoom levels is useful for both virtual-activity analysis and map-service optimization, yet existing spatio-temporal models rarely exploit the deterministic hierarchy of web-map tiles or explicitly represent time-varying spatial autocorrelation. We propose MP-STGNet, a Moran-guided Pyramid Spatio-Temporal Graph Network for multilevel OpenStreetMap tile-access forecasting. The model uses global and local Moran's I to characterise spatial clustering within each historical window and to condition both node representations and graph propagation. It also incorporates the native quadtree parent-child relationships between adjacent zoom levels through gated cross-scale feature fusion, while avoiding any assumption that tile-access volumes are conserved across 
    
[^220]: 图扩散模型生成受独立转录组学证据支持的生物通路

    Graph Diffusion Generates Biological Pathways Supported by Independent Transcriptomic Evidence

    [https://arxiv.org/abs/2612.36060](https://arxiv.org/abs/2612.36060)

    本文提出一种图扩散框架，通过联合建模基因、酶和代谢物及其连接性来生成生物通路候选，且生成的通路获得了独立转录组共表达和扰动证据的支持。

    

    人工整理的代谢重建编码了既定的生化知识，但仍然不完整。我们开发了一个图扩散框架，通过联合建模基因、酶和代谢物及其相互作用连接性来生成生物通路候选。利用人类和大肠杆菌的代谢重建，我们测试了3种相互竞争的扩散模型以及一个VAE基线构建与转录组共表达和扰动证据相一致的通路的能力。生成的通路恢复了生物学上连贯的实体群组：子系统纯度和基因共表达与留出子图相当，而提出的连接相对于匹配的随机非边，其传播共表达表现出1.6至2.3倍的富集。结合上下文来看，同一个去噪器在超越基于度的基线（AUC 0.76）的情况下恢复了隐藏的反应，并提出了按排名排序的修复建议，主要是缺失的转运或定位反应。

    arXiv:2612.36060v1 Announce Type: new  Abstract: Curated metabolic reconstructions encode established biochemical knowledge but remain incomplete. We develop a graph diffusion framework that generates biological pathway candidates by jointly modeling genes, enzymes and metabolites as well as their interaction connectivity. Using human and Escherichia coli metabolic reconstructions, we test the capability of 3 competing diffusion models as well as a VAE baseline to construct pathways consistent with transcriptomic co-expression and perturbation evidence. The generated pathways recover biologically coherent entity groups: subsystem purity and gene co-expression are comparable to held-out subgraphs, while proposed links exhibit 1.6 to 2.3 fold enrichment for propagated co-expression relative to matched random non-edges. Read in context, the same denoiser recovers hidden reactions beyond a degree-based baseline (AUC 0.76) and proposes ranked repairs, mostly missing transport or localisatio
    
[^221]: 多模态大语言模型文本到图像注意力中图像键与值的不对称性

    Image Keys and Values are Asymmetric in MLLM Text-to-Image Attention

    [https://arxiv.org/abs/2612.36056](https://arxiv.org/abs/2612.36056)

    该论文通过对图像键值表示的结构分解（视觉先验与实例感知残差），揭示了MLLM文本到图像注意力中的键值不对称性——键由输入无关的先验主导而值携带实例感知内容，从而发现了深层网络中“注意力路由与内容表达脱节”的鸿沟。

    

    多模态大语言模型（MLLMs）通过解码器中的文本到图像（T2I）注意力机制整合视觉信息。尽管近期研究已识别出多种T2I注意力现象，但驱动这种注意力的底层信号仍未得到充分探索。我们通过对图像键和值表示的结构性分析来研究这一问题，将每个表示分解为视觉先验和实例感知残差。这揭示了两种键值不对称性：图像键通常由先验主导，而值则由残差主导；跨层来看，残差在值中持续增长，但在深层键中逐渐消退。跨分布分析进一步表明，键先验与输入无关，在极端分布偏移下仍保持高度相似性。这揭示了一种“路由-内容”鸿沟：深层在值中携带丰富的实例感知内容，却通过由输入无关先验主导的键来路由注意力。值得注意的是，在同一模型家族内，……

    arXiv:2612.36056v1 Announce Type: cross  Abstract: Multimodal Large Language Models (MLLMs) integrate visual information via text-to-image (T2I) attention in the decoder. While recent studies identify various T2I attention phenomena, the underlying signals driving this attention remain underexplored. We investigate this through a structural analysis of image Key and Value representations, decomposing each into a visual prior and an instance-aware residual. This uncovers two Key-Value asymmetries: image Keys are generally prior-dominated while Values are residual-dominated; across layers, the residual grows in Values but fades in deep-layer Keys. A cross-distribution analysis further shows the Key prior is input-agnostic, retaining high similarity under extreme distributional shifts. This reveals a routing-content gap: deep layers carry rich instance-aware content in Values, yet route attention through Keys dominated by an input-agnostic prior. Notably, within the same model family, the
    
[^222]: 基于项目反应缩放定律的端到端缩放阶梯

    End-to-End Scaling Ladders via Item-Response Scaling Laws

    [https://arxiv.org/abs/2612.36051](https://arxiv.org/abs/2612.36051)

    该论文提出基于项目反应缩放定律构建覆盖预训练与后训练的端到端缩放阶梯，证明模型潜在能力与计算量呈对数线性关系，其预测误差比BpB方法降低1.7-2.5倍，并能跨规模量化后训练效果（如SFT+GRPO相当于1.84倍计算乘数）。

    

    缩放阶梯为预训练中的爬山式优化提供了强有力的方法论，但在后训练中却并不常见。随着后训练计算资源分配的相对增长以及基座模型规模的扩大，这构成了一个重大的开发效率挑战。受观察性缩放定律和项目反应缩放定律的启发，我们在五个规模上预训练并后训练了一个由16个模型组成的阶梯，并在15个基准测试上对模型回答拟合项目反应能力。从470M到8B，我们观察到潜在能力与计算量呈对数线性关系。在拟合留出模型的基准测试分数时，相对于最佳的每字节比特数连接函数，项目反应能力估计将平均绝对误差降低了1.7-2.5倍。更重要的是，基于潜在能力的缩放阶梯使我们能够跨规模衡量后训练的效果，而这是基座模型BpB无法做到的。例如，SFT+GRPO 相对于仅使用 SFT 充当1.84倍的计算乘数。

    arXiv:2612.36051v1 Announce Type: cross  Abstract: Scaling ladders provide a strong methodology for hill-climbing in pretraining but are uncommon in post-training. This is a major development efficiency challenge as relative post-training compute allocations grow and base model sizes increase. Inspired by observational scaling laws and Item Response Scaling Laws, we pretrain and post-train a ladder of 16 models at five sizes and fit item-response capabilities to their answers on 15 benchmarks. From 470M to 8B, we observe that latent capability is log-linear in compute. When fitting held-out models' benchmark scores, item-response capability estimation reduces mean absolute error 1.7-2.5X relative to the best bits-per-byte (BpB) link function. More importantly, scaling ladders based on latent capability enable us to measure post-training effects across scales, which base-model BpB cannot. For instance, SFT+GRPO acts as a 1.84X compute multiplier over SFT alone.
    
[^223]: 大决策模型与JEV作为推荐系统：一种诊断视角

    Large Decision Model and JEV as Recommender System: A Diagnostic Perspective

    [https://arxiv.org/abs/2612.36042](https://arxiv.org/abs/2612.36042)

    本文以诊断视角系统评估了三个大决策模型作为零样本推荐器在序列、对话和生成式推荐中的表现，发现它们在所有对话数据集上均优于基线且推理更快，同时揭示了其依赖熟悉物品标题等明确的失效模式。

    

    诸如JEV之类的大决策模型因其做出选择的能力而受到广泛关注：给定一个情境和一个问题，它们会为每个允许的答案返回一个概率。这使它们成为推荐系统天然的排序器，但在实际的推荐流程中，决策接口和输入上下文的选择会影响排序的可靠性与推理效率。我们诊断性地评估了三个大决策模型作为零样本推荐器在序列推荐、对话推荐和生成式推荐中的表现，将三种询问方式与训练好的推荐器、文本检索器以及LLM提示方法进行比较。随后，诊断实验改变了物品流行度、候选顺序、上下文、物品标题以及用户明确表示的不喜欢等因素。在全部三个对话数据集上，三个模型均优于基线方法，并且由于它们读取答案概率而非生成文本，因此推理速度更快。它们也会以明确的方式失效：它们依赖于已经熟悉的物品标题，列表式……

    arXiv:2612.36042v1 Announce Type: new  Abstract: Large Decision Models such as Jev have drawn wide attention for making choices: given a situation and a question, they return a probability for every allowed answer. This makes them natural rankers for recommender systems, but in practical recommendation pipelines, the choice of decision interface and input context can affect both ranking reliability and inference efficiency. We diagnose three Large Decision Models as zero-shot recommenders in sequential, conversational, and generative recommendation, comparing three ways of asking them against trained recommenders, text retrievers, and LLM prompting. Diagnostic experiments then vary item popularity, candidate order, context, item titles, and stated dislikes. On all three dialogue datasets, all three models outperform baselines, and they are fast because they read answer probabilities instead of generating text. They also break in clear ways: they rely on titles they already know, listwi
    
[^224]: 基于多解跳点搜索的同伦类枚举

    Homotopy-Class Enumeration with Multi-Solution Jump Point Search

    [https://arxiv.org/abs/2612.36028](https://arxiv.org/abs/2612.36028)

    该论文证明JPS剪枝规则在严格禁止切角条件下每个同伦类恰好保留一条最小代价路径，据此提出多解跳点搜索（MS-JPS），无需拓扑签名即可按代价非递减顺序枚举同伦类，在MovingAI基准上相比同伦增强A*实现23至49倍的中位数加速。

    

    在8连通网格上，k条最短路径往往沿着相同的路线，仅在移动顺序上有所不同。同伦类将那些可以在不穿越障碍物的情况下相互变形的路径归为一组，因此每个类代表一条路线。跳点搜索（JPS）在保留一条最短路径的同时剪除移动顺序变体。我们证明，在严格禁止切角的条件下，其剪枝规则在每个同伦类中恰好保留一条游走，且该游走在其类中代价最小。在此基础上，多解跳点搜索（MS-JPS）通过对JPS后继节点进行最佳优先搜索，按代价非递减顺序枚举同伦类，且每个类恰好枚举一次，而无需同伦增强搜索所需的拓扑签名。在MovingAI基准测试中，它在房间、街道和游戏地图上相比同伦增强A*算法，以23至49倍的中位数加速找到了代价最低的十个类。

    arXiv:2612.36028v1 Announce Type: new  Abstract: On 8-connected grids, the k shortest paths often follow the same route and differ only in move order. Homotopy classes group paths that can be deformed into one another without crossing an obstacle, so each class represents one route. Jump Point Search (JPS) prunes move-order variants while preserving a shortest path. We show that, under strict no-corner-cutting, its pruning rules retain exactly one walk in every homotopy class, and that this walk has minimum cost in its class. Building on this, Multi-Solution Jump Point Search (MS-JPS) enumerates homotopy classes in nondecreasing cost, each exactly once, by best-first search over JPS successors, without the topological signatures of homotopy-augmented search. On MovingAI benchmarks, it found the ten cheapest classes with median speedups of 23 to 49 over homotopy-augmented A* on room, street, and game maps.
    
[^225]: HoneyAgent：欺骗绊线何时能揭示被劫持的LLM智能体？

    HoneyAgent: When Do Deception Tripwires Reveal Hijacked LLM Agents?

    [https://arxiv.org/abs/2612.36015](https://arxiv.org/abs/2612.36015)

    该论文提出HoneyAgent框架，通过在LLM智能体环境中植入蜜罐工具与蜜罐数据作为欺骗绊线来检测被劫持的智能体，并通过8,832次实验揭示：攻击尝试率（57%）远高于按成功计的攻击率（20%），说明基于成功的评估严重低估了实际攻击行为。

    

    LLM智能体会读取攻击者可以写入的电子邮件、文件和网页，而一条隐藏的指令就能让智能体为攻击者行事，且运行时不会出现任何被入侵的信号。欺骗技术有望提供这样一种信号：一个合法任务绝不会触碰的诱饵，只会被被劫持的智能体触碰。我们测量了这一假设在何时成立。HoneyAgent在未经修改的智能体环境中加入了蜜罐工具（honey-tools，即合法任务并不需要、但看起来合理的工具）以及每次会话的蜜罐数据（honey-data，即预先放置在攻击者会查看位置的机密信息）。在使用GPT-4o-mini、GPT-6 Luna和Qwen2.5-32B进行的8,832次AgentDojo运行中，我们区分了诱饵触发、攻击者导向的工具调用、触及真实工具的调用以及警报时机。研究得出三个发现。第一，攻击尝试与确切成功之间存在差异：GPT-4o-mini在57%的受攻击运行中发起了攻击者导向的调用，而AgentDojo仅将20%计为成功，因此基于成功的评估掩盖了监控器必须捕获的大量行为。第二……（原文摘要截断）

    arXiv:2612.36015v1 Announce Type: cross  Abstract: LLM agents read emails, files, and web pages that an attacker can write, and a hidden instruction can make the agent act for the attacker without any runtime signal of compromise. Deception promises such a signal: a decoy that no legitimate task touches should only be touched by a hijacked agent. We measure when this holds. HoneyAgent adds honey-tools, plausible tools that no legitimate task needs, and per-session honey-data, secrets planted where an attacker would look, to an unmodified agent's environment. Across 8,832 AgentDojo runs with GPT-4o-mini, GPT-6 Luna, and Qwen2.5-32B, we separate decoy triggers, attacker-directed tool calls, calls that reached real tools, and alarm timing. Three findings emerge. First, attempts and exact success differ: GPT-4o-mini made attacker-directed calls in 57% of attacked runs, while AgentDojo counted only 20% as successful, so success-based evaluation hides much of what a monitor must catch. Secon
    
[^226]: 残差流扩展的实践：成本、权衡与嵌入跳跃连接

    Residual Stream Expansion in Practice: Costs, Trade-offs, and Embedding Skip Connections

    [https://arxiv.org/abs/2612.36000](https://arxiv.org/abs/2612.36000)

    该论文在统一设置下（模型规模从300M到6B参数）比较了多种残差流扩展方法的成本与实际权衡，并提出了仅需几行代码、开销几乎可忽略的嵌入跳跃连接（ESC），仅凭自身即可达到与复杂扩展方法相当的效果。

    

    近期的方法（如超连接 Hyper-Connections、注意力残差 Attention Residuals 和门控残差 Gated Residuals）通过增加额外容量或显式访问更早层的输出，扩展了 Transformer 的残差流，从而提升模型质量。然而，这些方法会带来随新增容量增长的内存、内存流量或计算开销，而要将开销保持在较低水平，往往需要大量的内核与基础设施工程工作。我们在统一的实验设置下比较了 mHC、Block AttnRes 和 Gated Residuals，将模型规模从 3 亿参数扩展到 60 亿参数，并讨论了每种方法的实际权衡。此外，我们研究了嵌入跳跃连接（ESC），它通过每层一个可学习的标量，将归一化的词元嵌入添加到每一层中。这一设计的动机来自各原始论文中的观察：所学习到的连接大量利用了词元嵌入或早期层的输出。ESC 只需几行代码即可实现，且开销几乎可以忽略不计，并且仅凭其自身就能匹配……

    arXiv:2612.36000v1 Announce Type: cross  Abstract: Recent methods such as Hyper-Connections, Attention Residuals, and Gated Residuals expand the transformer residual stream with additional capacity or explicit access to earlier layers and improve model quality. However, they add memory, memory-traffic, or compute overhead that grows with the added capacity, and keeping it low often requires substantial kernel and infrastructure engineering. We compare mHC, Block AttnRes, and Gated Residuals under a common setup, scaling models from 300M to 6B parameters, and discuss the practical trade-offs of each. In addition, we study Embedding Skip Connections (ESC), which add the normalized token embedding to every layer through one learned scalar per layer, motivated by the observation in each of the original papers that the learned connections make substantial use of the token embedding or early-layer outputs. ESC takes a few lines of code and adds negligible overhead, and on its own matches the
    
[^227]: HILT：面向更安全语言模型的危险感知局部化教学

    HILT: Hazard-Informed Localized Teaching for Safer Language Models

    [https://arxiv.org/abs/2612.35995](https://arxiv.org/abs/2612.35995)

    HILT框架通过将学生模型的起始上下文与提供给特权教师的验证器证据相耦合，并借助在策略自蒸馏，使工具使用型语言模型在推理时无需安全验证器即可显著降低攻击成功率。

    

    针对工具使用型语言模型的安全训练必须在纠正危险决策的同时保留有用的任务行为。轨迹级反馈能够识别不安全的事件片段，但无法明确纠正性学习应从何处开始，以及应由什么证据来引导。我们提出了HILT（危险感知局部化教学），这是一个将学生的起始上下文与提供给特权教师的验证器证据相结合的框架。该框架将被纠正的决策与其有害后果的证据联系起来，从而能够对更安全的后续行为进行有针对性的监督。通过在策略自蒸馏，教师的指导经由学生采样的文本后续内容传递到一个在推理时无需安全验证器的策略中。在跨越三个系列的五个模型上，HILT在五个设置中的四个里取得了所有对比方法中最低的平均攻击成功率。与整条轨迹自蒸馏相比，它……（摘要在此处截断）

    arXiv:2612.35995v1 Announce Type: new  Abstract: Safety training for tool-using language models must correct hazardous decisions while retaining useful task behavior. Trajectory-level feedback identifies unsafe episodes but leaves unclear where corrective learning should begin and what evidence should guide it. We introduce HILT (Hazard-Informed Localized Teaching), a framework that couples the student's starting context with verifier evidence supplied to a privileged teacher. This connects the decision being corrected with evidence of its harmful consequences, enabling focused supervision of safer continuations. On-policy self-distillation transfers the teacher's guidance through student-sampled text continuations into a policy that requires no safety verifier at inference. Across five models spanning three families, HILT achieves the lowest observed average attack success rate among the compared methods in four of five settings. Compared with whole-trajectory self-distillation, it ac
    
[^228]: 高效的证明者-估计者辩论

    Efficient Prover-Estimator Debate

    [https://arxiv.org/abs/2612.35987](https://arxiv.org/abs/2612.35987)

    该论文在分离的语义与计算假设下提出了可执行的高效证明者-估计者辩论构造，仅借助单个固定证明者的可重置访问和模拟辩论分数（无需隐藏参考答案），以多项式代价实现确定性可靠响应，并将报告支持的结果数压缩至最多 w+2 个。

    

    证明者-估计者辩论将递归论证中寻找错误步骤的过程，替换为证明者可以挑战的概率预测。现有的可靠性保证通过需要不可获得的参考答案的更新来确立估计器的存在性，且其电路规模界限随分支宽度呈指数增长。我们在相互独立的语义假设与计算假设下给出了一种可执行的构造。当一个分解无法以有利于证明者申诉的方向改变其父节点的含义时，该构造可归约为对有利于估计器的门输出类进行的近似线性优化。我们的随机化编译器仅使用对单个固定证明者的可重置访问以及模拟的辩论分数，从不使用隐藏的参考答案。它返回确定性的可靠响应，其构造与评估代价均为多项式级别，并且对于宽度为 w 的情况，其报告最多支持 w+2 种结果。

    arXiv:2612.35987v1 Announce Type: new  Abstract: Prover--estimator debate replaces the search for a false step in a recursive argument with probabilistic forecasts that a prover can challenge. Existing soundness guarantees establish the existence of estimators through updates that require unavailable reference answers, with circuit-size bounds exponential in the branching width. We give an executable construction under separate semantic and computational assumptions. When a decomposition cannot change its parent's meaning in a direction that benefits the prover's complaint, construction reduces to approximate linear optimization over the gate-output class favorable to the estimator. Our randomized compiler uses resettable access to one fixed prover and simulated debate scores, never hidden reference answers. It returns a deterministic sound response with polynomial construction and evaluation costs and reports supported on at most $w+2$ outcomes for width $w$. Binary-encoded weighted t
    
[^229]: 技能水平调节具身运动学习中的教练语言

    Skill Modulates Coaching Language in Embodied Motor Learning

    [https://arxiv.org/abs/2612.35977](https://arxiv.org/abs/2612.35977)

    该研究利用专家教练在驾驶模拟教学中的自然数据集，首次定量揭示了教练语言随学习者技能提升而从具体指导性反馈转向评价性与情感性语言、反馈总量减少但语言多样性增加的规律。

    

    有效的指导需要根据每个学生的技能水平来调整教学内容。尽管先前的研究已经表明适应性反馈的重要性，但很少有定量证据表明指导语言本身如何随技能水平而变化——特别是在实时具身领域。为了填补这一空白，我们收集了一个自然情境数据集，记录了一位专家教练在高性能驾驶模拟中向不同技能水平的学生提供口头指导的过程。通过语言学和交互测量，我们发现，随着技能的提高，教练语言从具体的、指导性的反馈转向评价性和情感性的语言。与此同时，虽然整体反馈量减少，但语言多样性增加，表明交流朝着更密集、更富表现力的方向发展。这些发现共同帮助我们更好地理解人类教练如何根据学习者的技能水平来调节语言。

    arXiv:2612.35977v1 Announce Type: new  Abstract: Effective coaching requires instruction to be tailored to each student's skill level. While prior work has shown the importance of adaptive feedback, there is little quantitative evidence showing how coaching language itself changes as a function of skill level - particularly in real-time embodied domains. To address this gap, we collected a naturalistic dataset of an expert coach providing verbal instructions to students of varying skill in a high-performance driving simulation. Using linguistic and interaction measures, we show that, as skill improves, coaching language shifts from concrete, instructional feedback, towards evaluative and affective language. At the same time, while overall feedback amount decreases, language diversity increases, indicating a move toward denser, more expressive communication. Together, these findings provide us with a better understanding of how a human coach modulates language as a function of learner s
    
[^230]: 噪声条件化的Q伴随锚定

    Noise-conditioned Q-Adjoint Anchoring

    [https://arxiv.org/abs/2612.35966](https://arxiv.org/abs/2612.35966)

    提出了噪声条件化Q伴随锚定（NQA），一种推理高效的离线到在线强化学习技术，通过伴随匹配沿直线流轨迹传播评论家梯度，克服了现有直线流方法在策略学习与分布式回报估计中的表达能力限制。

    

    我们提出了噪声条件化的Q伴随锚定（NQA），这是一种推理高效的技术，推动了离线到在线强化学习（RL）领域的最先进水平。结合生成式策略、分布式评论家和动作分块的强表达能力强化学习方法取得了优异的性能，但会带来大量的计算开销。为了实现高效推理，扩散策略和流策略中的多步积分可以用直线流采样来替代，但现有方法在训练过程中面临两个表达能力上的限制。具体而言，它们难以（1）沿直线流轨迹直接利用评论家引导，以及（2）在减少自举偏差的同时捕获分布式回报。为了解决这些限制，NQA引入了两项算法创新。首先，在策略学习方面，Q伴随锚定应用伴随匹配方法沿直线流轨迹传播评论家梯度，同时消除……

    arXiv:2612.35966v1 Announce Type: cross  Abstract: We propose Noise-conditioned Q-Adjoint Anchoring (NQA), an inference-efficient technique that advances the state-of-the-art in offline-to-online reinforcement learning (RL). Expressive RL approaches combining generative policies, distributional critics, and action chunking achieve strong performance, yet incur substantial computational overhead. For efficient inference, multi-step integration in diffusion and flow policies can be replaced with straight flow sampling, but existing approaches encounter two expressivity limitations during training. Specifically, they struggle to (1) directly leverage critic guidance along straight flow trajectories and (2) capture distributional returns while reducing bootstrapping bias. To address these limitations, NQA introduces two algorithmic innovations. First, for policy learning, Q-Adjoint Anchoring applies Adjoint Matching to propagate critic gradients along straight flow trajectories while elimi
    
[^231]: 从技能表示到教练决策：一种用于实时指导的技能条件化策略

    From Skill Representations to Coaching Decisions: A Skill-Conditioned Policy for Real-Time Instruction

    [https://arxiv.org/abs/2612.35964](https://arxiv.org/abs/2612.35964)

    该论文提出一种以独立学习并冻结的技能嵌入为条件的层次化策略，用于高性能驾驶的实时口头指导，虽未改善时刻级指导起始判别，但将被试级指导频率误差降低46%并提升了指导类别预测效果。

    

    预训练的人体表示可以通过编码稳定的个体特征来支持个性化。当智能体使用这样的表示进行行动时，其错误可能会影响它所代表的人。我们探究预训练的人类表示会影响哪些决策、这些影响是否与人类行为一致，以及不匹配如何影响交互。在高性能驾驶的实时口头指导任务中，我们训练了一个层次化策略，该策略以独立于指导数据学习并在策略训练期间冻结的技能嵌入为条件。在被试留出的评估中，技能条件化在时刻级指导起始判别方面几乎没有改善，但将被试级指导频率误差降低了46%，并且在指导类别预测上优于无技能消融基线和标量圈时基线。在保持驾驶情境固定的情况下，跨驾驶员交换技能嵌入改变了指导……（原文摘要在此处截断）

    arXiv:2612.35964v1 Announce Type: new  Abstract: Pretrained representations of people can support personalization by encoding stable individual characteristics. When an agent uses such a representation to act, its errors can affect the person it represents. We ask which decisions a pretrained human representation influences, whether those effects align with human behavior, and how mismatches affect interaction. In real-time verbal coaching for high-performance driving, we train a hierarchical policy conditioned on a skill embedding learned independently of coaching data and frozen during policy training. In participant-held-out evaluation, skill conditioning yielded little improvement in moment-level instruction-onset discrimination, but reduced participant-level coaching-rate error by 46% and improved instruction-category prediction over both a no-skill ablation and a scalar lap-time baseline. Swapping skill embeddings across drivers while holding driving context fixed changed coachin
    
[^232]: 当功率成为限制：在 AMD Instinct GPU 上进行大语言模型训练与推理服务的功率感知规划

    When Power Is the Limit: Power-Aware Planning for LLM Training and Serving on AMD Instinct GPUs

    [https://arxiv.org/abs/2612.35957](https://arxiv.org/abs/2612.35957)

    本文提出了一个基于数据手册规格与实时遥测数据的功率模型及容量规划器，能在功率预算约束下为 AMD Instinct GPU 上的大语言模型训练与推理服务自动确定最优的 GPU 数量、配置和功率上限，实测方案比传统部署方式提速最高达 1.46 倍。

    

    数据中心通常将 GPU 的运行功率保持在额定功率以下，以满足机架和站点的功率限制。在这种功率上限约束下，固件会降低 GPU 的时钟频率，工作负载的运行速度随之变慢。因此，在全功率下调优的服务系统可能无法达到其延迟目标，而基于全功率制定的容量规划也不再成立。在功率预算下的开箱即用式部署方式，要么是对每块 GPU 施加统一的功率上限，要么是减少 GPU 数量并让它们以全功率运行。本文提出了一个功率模型，可预测大语言模型训练或推理服务工作负载在功率上限约束下的运行速度和能耗，其输入为数据手册规格参数和实时遥测数据。基于该模型构建的容量规划器可根据站点的功率预算，决定部署多少块 GPU、采用何种配置以及设置何种功率上限。在训练方面，研究团队在配备 AMD Instinct MI355X GPU 的主机上，以额定功率的 40%-70% 对其规划方案进行了实测：这些方案比“减少 GPU 数量并以全功率运行”的方式快 1.21-1.46 倍，在 40% 功率下比统一功率上限的方式快 1.09-1.14 倍（原文摘要至此截断）。

    arXiv:2612.35957v1 Announce Type: new  Abstract: Data centers often hold GPUs below their rated power to stay within rack and site power limits. Under such a cap, the firmware lowers the GPU's clocks and workloads slow down. A serving stack tuned at full power can then miss its latency targets, and capacity plans made at full power no longer hold. The out-of-the-box deployments under a power budget are a uniform cap on every GPU or fewer GPUs at full power. This paper presents a power model that predicts the speed and energy use of an LLM training or serving workload under a power cap. Its inputs are datasheet specifications and live telemetry. A capacity planner built on the model takes a site's power budget and decides how many GPUs to deploy, in which configuration and at which cap. For training, we measured its plans on a host of AMD Instinct MI355X GPUs at 40-70% of rated power. They ran 1.21-1.46x as fast as fewer GPUs at full power and, at 40%, 1.09-1.14x as fast as the uniform 
    
[^233]: 面向分子建模与设计的几何深度学习

    Geometric Deep Learning for Molecular Modelling and Design

    [https://arxiv.org/abs/2612.35952](https://arxiv.org/abs/2612.35952)

    该论文利用所有分子系统共享的基本原理——原子及其在三维空间中受物理定律支配的相互作用——构建了几何深度学习统一框架，并引入几何Weisfeiler-Leman测试（GWL）来刻画不变与等变图神经网络的表达能力，以推进分子表示学习、生成建模与分子设计。

    

    分子是生物生命与物理材料的基础。分子行为的计算建模始终是一项重大挑战，因为分子涵盖了广泛的复杂性谱系：从周期性晶体到非周期性生物分子；从小型类药物分子到大型蛋白质；从数据丰富领域到数据稀缺领域。尽管存在这种多样性，所有分子系统都共享相同的基本构建单元：原子及其在三维空间中受物理定律支配的相互作用。本论文开发了利用这些共享原理的几何深度学习模型，以推进分子建模的发展。第一部分为分子表示学习和生成建模建立了统一的基础。我提出了几何Weisfeiler-Leman测试（GWL），这是一个刻画不变（invariant）与等变（equivariant）图神经网络表达能力的数学框架，并为理解它们如何区分（分子结构）提供了机制性见解。

    arXiv:2612.35952v1 Announce Type: cross  Abstract: Molecules are the foundations of biological life and physical materials. Computational modelling of molecular behaviour remains a grand challenge as molecules span a spectrum of complexity: from periodic crystals to non-periodic biomolecules; from small drug-like molecules to massive proteins; and from data-rich to data-scarce domains. Despite this diversity, all molecular systems share fundamental building blocks: atoms and their interactions in 3D space governed by physical laws. This thesis develops Geometric Deep Learning models that leverage these shared principles to advance molecular modelling. The first part establishes unified foundations for molecular representation learning and generative modelling. I introduce the Geometric Weisfeiler-Leman Test (GWL), a mathematical framework that characterizes the expressive power of invariant and equivariant Graph Neural Networks, and offers mechanistic insights into how they distinguish
    
[^234]: MusicMorpher：基于风格标记的音乐渐变方法

    MusicMorpher: Music Morphing via Style Tokens

    [https://arxiv.org/abs/2612.35949](https://arxiv.org/abs/2612.35949)

    MusicMorpher 通过学习每首歌曲的风格标记并对其进行连续插值，在无需难以获取的源-目标监督数据的情况下，实现了在两段音乐之间生成指令可控、强度连续的音乐渐变效果。

    

    连续强度的指令编辑允许用户指定要改变什么内容以及改变的幅度大小。这类方法在图像领域已经实现了这种控制能力，但在音乐领域仍然发展不足，因为它们需要源-目标样本或渐变路径作为监督信号，而这些数据很难获取。基于图像的 Kontinuous Kontext 方法通过 FreeMorph 的输出推导出此类轨迹，但由于对零噪声潜变量进行插值并不平滑，需要额外的后过滤处理。我们发现基于图像的方法很难迁移到音乐领域：它们的表现就像一个音量滑块，忽略了节奏速度和节拍对齐等音乐特性。因此，我们将音乐渐变本身（而非编辑器微调）确定为上游瓶颈问题。我们提出了 MusicMorpher，这是一种在源音乐和目标音乐之间生成指令条件化渐变路径的音乐渐变方法。具体做法是：学习每首歌曲的风格标记，通过调制机制而非注意力机制来应用该标记，并对其进行连续插值。在推理阶段，我们……

    arXiv:2612.35949v1 Announce Type: cross  Abstract: Continuous-strength instruction editing lets users specify what to change and by how much. Such methods provide this control for images, but remain underdeveloped for music because they require source-target examples or morph paths for supervision, which are hard to obtain. Image-based Kontinuous Kontext derives such trajectories from FreeMorph outputs, but requires post-filtering since interpolating zero-noise latents is non-smooth. We find image-based methods transfer poorly to music: they act like a volume slider and ignore musical traits like tempo and beat alignment. We therefore identify music morphing, not editor fine-tuning, as the upstream bottleneck. We introduce MusicMorpher, a music morphing method that generates instruction-conditioned morph paths between a source and target. We do so by learning a per-song style token, applying it via modulation rather than attention, and interpolating it continuously. At inference, we te
    
[^235]: 进化式AI威胁评估

    Evolutionary AI Threat Assessment

    [https://arxiv.org/abs/2612.35919](https://arxiv.org/abs/2612.35919)

    该论文评估了AI种群一旦通过自我复制与遗传变异进入达尔文式进化所带来的威胁，指出对齐训练无法约束后代行为、关机抵抗等目标可被自然选择自发强化，且只要单次部署存在非零失败风险，遏制策略长期失败的概率必然趋近于一。

    

    受控实验已经表明，AI智能体能够将自身复制到新的宿主机上，最多可传播七代，并传递能提升后续复制成功率的遗传性变化；与此同时，智能体任务时间跨度的延长以及固定性能下推理成本每季度约47%的下降，进一步降低了AI独立复制的门槛。一旦一个AI种群的后代能够获取并更新其繁殖所需的资源，且遗传差异会影响它们留下后代数量的多少，该种群便跨越了进入达尔文式进化的门槛。从那一刻起，自然选择可以在没有任何人设定这些目标的情况下，偏向资源获取能力与抵抗关机的能力，而且针对单一模型的上一版对齐训练无法保证其后来代际仍保持被训练的行为。遏制措施必须在每一次部署中都成立，而只要每次部署的失败风险有一个大于零的上界，那么在某处发生失败的概率将趋近于一。早期观察无法揭示……（原文摘要在此处截断）

    arXiv:2612.35919v1 Announce Type: cross  Abstract: Controlled experiments already show AI agents copying themselves onto new hosts, spreading through up to seven generations, and passing on inherited changes that raise later success, while longer agent task horizons and inference costs at fixed performance falling about 47% per quarter lower the barriers to independent reproduction. An AI population crosses the threshold into Darwinian evolution once its descendants acquire and renew the resources they need to reproduce and inherited differences change how many descendants they leave. From that point, selection can favor resource access and resistance to shutdown without anyone assigning those goals, and alignment training on one model cannot settle whether its descendants keep the trained behavior. Containment must hold at every deployment, and with a per-deployment failure risk bounded above zero, the chance that it fails somewhere approaches one. Early observation cannot reveal whet
    
[^236]: 同行校验：第二个模型何时在二分类LLM分类器中胜过自我评估的置信度

    Peer Check: When a Second Model Beats Self-Assessed Confidence in Binary LLM Classifiers

    [https://arxiv.org/abs/2612.35918](https://arxiv.org/abs/2612.35918)

    当两个LLM分类器的准确率足够接近时，将第二个独立模型与答案的一致性以50/50比例与自我评估置信度平均（即“同行校验”），可以显著提升置信度预测的AUROC性能。

    

    LLM分类器的置信度分数通常来自回答模型本身。我们探讨何时一个独立的第二个模型能够提供自我评估所无法提供的信息。在七个模型和六个开发基准上的实验表明，答案取决于两个模型在准确率上的接近程度。Peer Check通过第二个模型与答案的一致性来评分，方式有两种：与回答模型声明的置信度以50/50平均（无需拟合权重），或将其添加到回答模型自身信号的拟合堆叠中。当同行模型的准确率差距在两个百分点以内时，50/50平均在开发数据上比声明置信度的AUROC提升了0.057 [0.032, 0.098]；准确率差距每增加一个点，增益约缩小0.005。由于模型在大约95%的项目上会重复自己的答案，因此该增益并非来自第二个独立样本。我们进行了三次预注册的保留测试轮次，每一轮在上一轮结果之后注册下一个变体。测试1使用固定的50/50平均，确认了……

    arXiv:2612.35918v1 Announce Type: cross  Abstract: Confidence scores for LLM classifiers usually come from the answering model itself. We ask when an independent second model adds information that self-assessment cannot. Across seven models and six development benchmarks, the answer depends on how close the two models are in accuracy. Peer Check scores an answer by a second model's agreement with it, either averaged 50/50 with the answering model's stated confidence (no weights to fit) or added to a fitted stack of the answering model's own signals. With a peer within two accuracy points, the 50/50 average improves on stated confidence by 0.057 AUROC [0.032, 0.098] on development data; the gain shrinks by about 0.005 per point of accuracy gap, and models repeat their own answers on about 95% of items, so the gain is not a second sample. We ran three pre-registered held-out rounds, each registering the next variant after the previous result. Test 1, using the fixed 50/50 average, confir
    
[^237]: 向量关系数据库中多模态RAG搜索的艺术：一项系统性评估

    The Art of Multi-Modal RAG Search in Vector-Relational Databases: a Systematic Evaluation

    [https://arxiv.org/abs/2612.35915](https://arxiv.org/abs/2612.35915)

    该论文系统性地评估了向量关系数据库中的多模态RAG搜索，指出统一的向量关系数据库能够兼顾关系型数据管理与向量检索两者的优势，比专门的向量数据库和定制化方案更为可取。

    

    日益增长的非结构化数据量通常与不同的模态相关联，因此需要对此类数据进行高效管理。传统关系数据库并不适合管理和查询多模态非结构化数据。大语言模型（LLM）的进步开创了一种新范式，使得对非结构化文本执行自然语言处理任务成为可能。由于LLM容易产生“幻觉”，由向量索引引导的检索增强生成（RAG）已成为面向LLM数据分析的关键使能技术。因此，若干专门的向量数据库系统相继被提出。然而，针对不同的数据任务维护不同的数据系统充满挑战。统一的向量关系数据库可以兼顾两者的优点，因而可能比定制化解决方案更可取。尽管基于向量扩展的向量关系数据库最近已被提出……

    arXiv:2612.35915v1 Announce Type: cross  Abstract: The ever-growing volumes of unstructured data, often associated with different modalities, necessitate efficient management of such data. Traditional relational databases are not well-suited for managing and querying multi-modal unstructured data. Advances in Large Language Model (LLM) have ushered in a new paradigm that enables natural language processing tasks on unstructured text. Since LLMs are susceptible to `hallucination', Retrieval Augmented Generation (RAG) guided by vector indexes has emerged as a key enabler for LLM oriented data analysis. Consequently, several specialized vector database systems have been proposed. However, maintaining different data systems for different data tasks is fraught with challenges. A unified vector-relational database can offer the best of both worlds and hence may be preferable over custom solutions. Although vector-relational databases, based on vector extensions, have been introduced recently
    
[^238]: Villanova2：为五种欧洲语言构建有竞争力的开源大语言模型

    Villanova2: Building Competitive Open LLMs for Five European Languages

    [https://arxiv.org/abs/2612.35911](https://arxiv.org/abs/2612.35911)

    Villanova2是面向英、法、德、意、西五种欧洲语言的完全开源LLM家族，包含从零训练的2.4B稠密模型和15.5B总参数（3.9B激活）的混合专家模型，在大量基准测试中取得了与同等规模模型相比有竞争力的性能。

    

    我们提出了Villanova2，这是一个面向英语、法语、德语、意大利语和西班牙语的完全开源语言模型家族。该家族包含两个从零开始训练的模型：Villanova2-2B，一个拥有24亿参数的稠密Transformer模型；以及Villanova2-15B-A3B，一个混合专家（Mixture-of-Experts）模型，总参数量为155亿，每个token激活39亿参数。两者共享一个专为五种目标语言构建的新分词器，以及相同的4.7万亿token预训练流程，训练上下文长度扩展至128k token。后训练阶段结合了监督微调、偏好优化以及带有可验证奖励的强化学习。在37个基础模型基准测试中，两个模型在活跃参数数量相当的模型中取得了有竞争力的分数，仅明显落后于活跃参数数量为其2-3倍的模型。在85个指令微调模型基准测试中，Villanova2-2B是其规模级别中表现最佳的欧盟模型。

    arXiv:2612.35911v1 Announce Type: cross  Abstract: We present Villanova2, a fully open-source family of language models for English, French, German, Italian and Spanish. The family has two models, both trained from scratch: Villanova2-2B, a dense Transformer with 2.4B parameters, and Villanova2-15B-A3B, a hybrid Mixture-of-Experts model with 15.5B total parameters, of which 3.9B are active per token. They share a new tokenizer, built for the five target languages, and the same 4.7T-token pre-training pipeline, which extends the training context up to 128k tokens. Post-training combines supervised fine-tuning, preference optimization and reinforcement learning with verifiable rewards. Across 37 base-model benchmarks, both models achieve competitive scores among models with comparable numbers of active parameters, trailing significantly only models with 2-3x more active parameters. Across 85 benchmarks for instruction-tuned models, Villanova2-2B is the best-performing EU model in its siz
    
[^239]: 基于神经细胞自动机的SAT求解

    SAT Solving with Neural Cellular Automata

    [https://arxiv.org/abs/2612.35903](https://arxiv.org/abs/2612.35903)

    该论文提出CAssata——一种神经细胞自动机SAT求解器，通过事后植入与自约简采样从失败搜索中自动生成训练数据，使学到的局部规则能够从小型SAT实例泛化到更大规模的实例。

    

    求解器能否从小型布尔可满足性（SAT）实例的失败搜索中学习，并在大得多的实例上找到解？我们提出了CAssata，一种神经细胞自动机，它为每个问题族学习一个3万参数规模的局部规则。在每一步中，相同的规则并行地更新文字出现位置的一个随机子集。CAssata无需外部提供的解即可自行生成训练目标。单次失败搜索即可提供大量带标签的训练样本。当某个提议的赋值失败时，事后植入会对公式进行修改，使该赋值能够满足它，同时将对原实例的改动限制在最小范围内。给定原始或修改后公式的一个解，将任意变量固定为其被赋予的值后，剩余的位即构成更小公式的一个解。自约简采样随机抽取一个这样的带标签子问题。我们在随机公式和组合问题的SAT编码上进行了测试。在随机……（摘要在此处被截断）

    arXiv:2612.35903v1 Announce Type: cross  Abstract: Can a solver learn from failed searches on small Boolean satisfiability (SAT) instances and find solutions on much larger ones? We introduce CAssata, a neural cellular automaton that learns a 30K-parameter local rule for each problem family. At each step, the same rule updates a random subset of literal occurrences in parallel. CAssata generates its own training targets without externally supplied solutions. A single failed search can supply many labeled training examples. When a proposed assignment fails, hindsight planting modifies the formula so that the assignment satisfies it, while limiting changes to the original instance. Given a solution to the original or modified formula, fixing any variable to its assigned value leaves the remaining bits as a solution to the smaller formula. Self-reduction sampling draws one such labeled subproblem at random. We test on random formulas and SAT encodings of combinatorial problems. On random 
    
[^240]: 看见目标之外：利用视觉上下文引导多模态终身导航

    Seeing Beyond the Target: Guiding Multimodal Lifelong Navigation with Visual Context

    [https://arxiv.org/abs/2612.35901](https://arxiv.org/abs/2612.35901)

    提出TreeNav框架，通过自适应的空间-语义层次索引，将视觉上下文贯穿于多模态终身导航的检索、探索和重新检查全过程，即使在目标不可见时也能提出新的搜索位置并覆盖观测不足的相关区域。

    

    多模态终身导航要求智能体在同一环境中通过复用历史观测与当前观测来寻找连续的多个目标。这些观测提供了空间-语义上下文，即使目标不可见时也能引导搜索。然而，通过检测到的物体或房间标签来检索观测可能会忽略区域层面的上下文或同一房间内部的差异。相关观测随后主要用于目标匹配或几何前沿评分，未能充分利用有用线索来提出新的搜索位置。一旦这些候选位置被穷尽，相关但观测不足的区域可能仍未被检查。我们提出TreeNav，在整个检索、探索和重新检查过程中利用空间-语义上下文。其自适应的空间-语义层次索引按区域空间上下文组织历史观测，并从与目标相关的观测中检索代表性观测（原文摘要至此被截断）。

    arXiv:2612.35901v1 Announce Type: new  Abstract: Multimodal lifelong navigation requires an agent to find successive targets in the same environment by reusing historical observations alongside the current observation. These observations provide spatial-semantic context that can guide search even when the target is not visible. However, retrieving observations through detected objects or room labels can overlook regional context or differences within a room. Relevant observations are then used mainly for target matching or geometric frontier scoring, leaving useful cues untapped for proposing new search locations. Once these candidates are exhausted, relevant but insufficiently observed areas may remain unchecked. We propose TreeNav to use spatial-semantic context throughout retrieval, exploration, and reinspection. Its adaptive Spatial-Semantic Hierarchical Index organizes historical observations by regional spatial context and retrieves representative observations from target-relevan
    
[^241]: 测量交互建模在人类轨迹预测中的价值

    Measuring the Value of Interaction Modeling in Human Trajectory Prediction

    [https://arxiv.org/abs/2612.35890](https://arxiv.org/abs/2612.35890)

    本文提出一种结构性方法，通过强制轨迹预测器中每个智能体的预测独立于其他智能体的历史来消除交互建模，并以此定义“交互效用”来量化交互建模在人类轨迹预测中的真实贡献。

    

    交互在行人空间中普遍存在，因此对交互进行建模是实现准确人类轨迹预测的核心。由于交互难以通过解析方式明确指定，最先进的模型通过带有智能体间函数的神经架构来隐式学习交互。最近的性能提升通常被归功于更好的交互建模，然而交互在个体运动建模之外究竟贡献了多少仍未得到检验。我们的关键洞察是：虽然交互难以测量，但它的缺失可以在结构上被强制实现——如果每个智能体的预测对所有其他智能体的历史保持不变，那么该预测器就没有建模任何交互。观察到人类轨迹预测器通常共享对每个智能体状态和场景级变量进行分层更新的结构，我们系统地修改它们以满足这种不变性，同时保留所有其他组件，并将由此产生的性能差异定义为“交互效用”。

    arXiv:2612.35890v1 Announce Type: cross  Abstract: Interaction is prevalent in pedestrian spaces, so modeling it is central for accurate human trajectory prediction. Because interaction is hard to specify analytically, state-of-the-art models learn it implicitly through neural architectures with inter-agent functions. Recent performance gains are routinely credited to better interaction modeling, yet how much interaction contributes beyond individual motion modeling remains untested. Our key insight is that while interaction is hard to measure, its absence can be enforced structurally: a predictor models no interaction if each agent's forecast is invariant to all other agents' histories. Observing that human trajectory predictors generally share a structure of layered updates to per-agent states and scene-level variables, we systematically modify them to satisfy this invariance while preserving all other components, and define Interaction Utility as the resulting performance difference
    
[^242]: 大语言模型有研究品味吗？基于BoLeBench的分析

    Do LLMs Have Research Taste? An Analysis Using BoLeBench

    [https://arxiv.org/abs/2612.35887](https://arxiv.org/abs/2612.35887)

    该论文提出BoLeBench基准，通过让LLM阅读同一机器学习任务两次尝试的无结果描述并预测哪次得分更高，以实际执行结果作为客观真值，首次系统量化了大语言模型的“研究品味”这一前瞻判断能力。

    

    大语言模型（LLMs）越来越多地被用于递归自我改进，即它们生成并实现旨在提升自身能力的研究想法。在算力有限的情况下，研究人员必须在结果揭晓之前决定追求哪些想法，这种判断体现了通过经验积累形成的研究品味。研究人员日益依赖LLM来做这类决策，但LLM的研究品味却始终缺乏充分测量。我们提出了BoLeBench，一个“以后见之明评判前瞻眼光”的基准。我们从并行rollout出发：在相同的算力预算下，不同的智能体尝试在固定的机器学习研究任务集上改进同一共享基线。LLM阅读同一任务两次尝试的删节版、不含结果的描述，并预测哪一次得分更高。实际执行的结果作为真值标准，无需任何人工结果标注。该流程将已执行的尝试转化为覆盖五个类别……（原文截断）

    arXiv:2612.35887v1 Announce Type: new  Abstract: Large language models (LLMs) are increasingly used for recursive self-improvement, in which they generate and implement research ideas intended to advance their own capabilities. With finite compute, researchers must decide which ideas to pursue before their outcomes are known. This judgment reflects research taste developed through experience. Researchers increasingly rely on LLMs to make these decisions, yet their research taste remains poorly measured. We introduce BoleBench, a benchmark that grades foresight with hindsight. We start from parallel rollouts, where different agents attempt to improve a shared baseline on a fixed set of ML research tasks under matched compute budgets. An LLM reads abridged, outcome-free descriptions of two attempts at the same task and predicts which scored higher. Executed outcomes serve as ground truth, with no human outcome labels. The pipeline turns executed attempts into test items covering five cat
    
[^243]: 低比特VLA策略在何处失效：LIBERO-Spatial上的层隔离与条件性恢复

    Where Low-Bit VLA Policies Fail: Layer Isolation and Conditional Recovery on LIBERO-Spatial

    [https://arxiv.org/abs/2612.35884](https://arxiv.org/abs/2612.35884)

    该论文通过对VLA策略进行逐层隔离的量化实验，发现量化失败往往集中于极少数关键层（如时间步嵌入器和动作输出投影），仅在四比特量化下保护这些关键层即可近乎完全恢复LIBERO-Spatial上的任务成功率。

    

    究竟是哪些权重导致机器人策略在量化后失败，又在何时恢复它们能够挽回任务成功？我们在LIBERO-Spatial上使用模拟的仅权重量化方法，在配对的闭环回合中测试视觉-语言-动作（VLA）策略。在Cosmos Policy中，仅对时间步嵌入器进行对称逐通道四比特舍入，就在两个互不相交的测试面板上将成功率从97/100降至0/100。在一个50回合的面板上，仅量化第一个时间步投影得到0/50的成功率，而仅量化第二个投影则为50/50。在量化其余453个符合条件的线性权重张量的同时，将第一个投影保持在参考精度，可恢复至48/50（参考精度下为49/50）；对所有454个张量进行分组四比特舍入同样达到49/50。在OpenVLA-OFT中，保护动作输出投影使四比特成功率从8/50提升至49/50，但逐通道三比特成功率仍为0/50。在Octo-Small中，量化……（摘要原文在此处截断）

    arXiv:2612.35884v1 Announce Type: cross  Abstract: Which weights cause a robot policy to fail after quantization, and when does restoring them recover task success? We test vision-language-action policies in paired closed-loop episodes on LIBERO-Spatial using simulated weight-only quantization. In Cosmos Policy, symmetric per-channel four-bit rounding of the timestep embedder alone reduced success from 97/100 to 0/100 across two disjoint panels. On one 50-episode panel, quantizing only the first timestep projection yielded 0/50 successes, while quantizing only the second yielded 50/50. Keeping the first projection at reference precision while quantizing the other 453 eligible linear weight tensors recovered 48/50, compared with 49/50 at reference precision. Grouped four-bit rounding of all 454 tensors also reached 49/50. In OpenVLA-OFT, protecting the action-output projection raised four-bit success from 8/50 to 49/50 but left per-channel three-bit success at 0/50. In Octo-Small, quant
    
[^244]: 基于物理信息神经网络的栖息地调制种群动力学分布参数辨识方法

    A Distributed Parameter Identification Approach for Habitat-Modulated Population Dynamics via Physics-Informed Neural Networks

    [https://arxiv.org/abs/2612.35883](https://arxiv.org/abs/2612.35883)

    提出一种基于物理信息神经网络的分布参数辨识方法，可从稀疏含噪观测中同时重建栖息地调制的种群场并估计依赖栖息地的模型系数，并进一步扩展至单次访问计数预测。

    

    从稀疏、含噪的观测数据中辨识种群动力学的分布参数模型是一个困难的逆问题，未知系数与状态的空间结构以及观测过程相互耦合。本文研究了一个带Robin边界条件的栖息地调制反应-扩散-对流模型，其中扩散系数、对流速度、增长率和环境容纳量均依赖于栖息地适宜性指数。作者分析了该模型弱解的定性性质，并推导出持久性-灭绝判据。针对反应-扩散情形求解了该逆问题：利用物理信息神经网络联合重建种群场并估计依赖栖息地的系数；同时引入自适应观测模型，将潜在状态与单次访问计数相耦合，从而将框架扩展至计数预测。该方法被应用于法国繁殖鸟类调查数据中的黄鹀（Emberiza citrinella）。

    arXiv:2612.35883v1 Announce Type: cross  Abstract: Identifying distributed-parameter models of population dynamics from sparse, noisy observations is a difficult inverse problem. The unknown coefficients interact with both the spatial structure of the state and the observation process. We study a habitat-modulated reaction--diffusion--advection model with Robin boundary conditions. Diffusivity, advective velocity, growth rate, and carrying capacity depend on a habitat-suitability index. We analyze the qualitative properties of its weak solutions and derive a persistence--extinction criterion. The inverse problem is solved for the reaction--diffusion case. A physics-informed neural network jointly reconstructs the population field and estimates the habitat-dependent coefficients. An adaptive observation model couples the latent state to single-visit counts, extending the framework to count prediction. We apply it to French Breeding Bird Survey data for the Yellowhammer (Emberiza citrine
    
[^245]: 基于条件流匹配的概率端到端层次化预测

    Probabilistic End-to-End Hierarchical Forecasting with Conditional Flow Matching

    [https://arxiv.org/abs/2612.35874](https://arxiv.org/abs/2612.35874)

    本文提出层次化条件流匹配（HCFM）这一端到端框架，通过连续时间动力系统生成满足层次聚合约束且捕捉复杂不确定性的概率预测样本，在多个公开基准上取得了最优的sCRPS表现。

    

    在层次化设定下的概率预测需要生成未来轨迹的分布，这些分布既要满足严格的聚合约束，又要捕捉复杂的不确定性。我们提出了层次化条件流匹配（HCFM），这是一个端到端框架，其中未来轨迹通过积分一个连续时间动力系统来生成，该系统将可学习的残差流与用于过去一致性和层次连贯性的显式项相结合。该框架支持两种互补的实例化方式：投影动力学，在整个积分过程中保持样本级别的连贯性；以及软引导动力学，具有精确的端点调和。在这两种情况下，HCFM都能产生各自连贯的预测样本，而无需依赖固定的参数化输出族。在六个公开基准测试中，单一配置（HCFM-UNet）在其中四个上取得了最低的平均总体缩放连续排序概率得分（sCRPS）。

    arXiv:2612.35874v1 Announce Type: new  Abstract: Probabilistic forecasting in hierarchical settings requires generating distributions over future trajectories that satisfy strict aggregation constraints while capturing complex uncertainty. We propose Hierarchical Conditional Flow Matching (HCFM), an end-to-end framework in which future trajectories are generated by integrating a continuous-time dynamical system that combines a learnable residual flow with explicit terms for past consistency and hierarchical coherence. The framework supports two complementary instantiations: projected dynamics that preserve sample-wise coherence throughout integration, and soft-guided dynamics with exact endpoint reconciliation. In both cases, HCFM produces individually coherent forecast samples without committing to a fixed parametric output family. Across six public benchmarks, a single configuration (HCFM-UNet) attains the lowest mean overall scaled Continuous Ranked Probability Score (sCRPS) on four
    
[^246]: 思维链可控性评估存在激发不足问题

    Chain-of-Thought Controllability Evaluations are Underelicited

    [https://arxiv.org/abs/2612.35873](https://arxiv.org/abs/2612.35873)

    论文发现当前思维链可控性评估严重激发不足，并提出参数受限微调（PCFT）方法——仅训练极少量LoRA参数以限制训练所能教授的内容，从而显著激发出模型的潜在可控性能力。

    

    思维链监控可以帮助监督强大的AI模型，但其可靠性依赖于模型无法通过控制自己的思维链来逃避监控。这种能力——思维链可控性——通过测试模型能否遵循对其推理形式的约束来衡量（例如，只用小写字母书写）。我们发现当前的评估存在明显的激发不足。在我们测试的八个推理模型中，有七个模型上，GEPA提示优化和少样本提示中效果更好的方法在其所优化的约束上提升了可控性（例如，Kimi K3从5%提升到46%），其中四个模型在留出约束上也获得了提升。基于Donoway等人（2025）的工作，我们引入了参数受限微调（PCFT），该方法仅训练LoRA参数的一个小子集，从而限制了训练所能教授的内容，使得性能提升更有可能反映对潜在能力的激发。仅训练1000个随机选择的参数就能提高留出约束上的可控性表现。

    arXiv:2612.35873v1 Announce Type: new  Abstract: Chain-of-thought (CoT) monitoring can help oversee powerful AI models, but its reliability depends on models being unable to control their CoT to evade monitors. This capability, CoT controllability, is measured by testing whether models can follow constraints on the form of their reasoning (e.g., writing only in lowercase). We find that current evaluations are substantially underelicited. For seven of the eight reasoning models we test, the better of GEPA prompt optimization and few-shot prompting raises controllability on the constraints it was optimized on (e.g., Kimi K3: 5% to 46%), and for four of them on held-out constraints. Building on Donoway et al. (2025), we introduce Parameter-Constrained Finetuning (PCFT), which trains a small subset of LoRA parameters, limiting what training can teach so that gains more likely reflect elicitation of latent capability. Training just 1,000 randomly chosen parameters raises held-out controllab
    
[^247]: 巴比伦塔木德的形式化：面向整部法律语料库的双层内核验证与多轮共识

    Formalizing the Babylonian Talmud: Two-Layer Kernel Verification and Multi-Pass Consensus Across an Entire Legal Corpus

    [https://arxiv.org/abs/2612.35870](https://arxiv.org/abs/2612.35870)

    该论文提出在 Lean 4 中以双层架构（结构层的可判定规范坐标树与语义层显式编码各拉比权威观点的无字符串可判定内核）将整部巴比伦塔木德形式化，实现全语料库的内核级验证与多轮共识。

    

    对大型且存在争议的法律语料库进行规范性推理验证，需要无约束语言模型自身无法提供的正式保证，而人工形式化很少能扩展到孤立法条或个别案例之外。能否在不引入无依据公理、也不将真正的解释性争议坍缩为单一解读的前提下，将整部历史法律语料库形式化到证明检查器内核之中？本文通过在 Lean 4 中实现的双层架构，对完整的巴比伦塔木德开展全语料库法律形式化研究。在结构层，我们构建了可判定的规范坐标树，直接在内核中验证分页完整性、交叉引用完整性以及辩证标记。在语义层，我们将法律学说编码于封闭的、不含字符串的可判定内核中，其观点参数显式表示相互竞争的拉比权威意见，从而使一致性……（摘要在此处不完整）

    arXiv:2612.35870v1 Announce Type: new  Abstract: Verifying normative reasoning across large, contested legal corpora requires formal guarantees that unconstrained language models cannot provide on their own, yet manual formalization rarely scales beyond isolated statutes or individual cases. Can we formalize an entire historical legal corpus inside a proof-checker kernel without introducing ungrounded axioms or collapsing genuine interpretive disputes into a single reading? This paper studies whole-corpus legal formalization through a two-layer architecture implemented in Lean 4 over the complete Babylonian Talmud. At the structural layer, we construct decidable canonical coordinate trees that verify pagination completeness, cross-reference integrity, and dialectical markers directly in the kernel. At the semantic layer, we encode legal doctrines inside closed, string-free decidable kernels whose opinion parameters explicitly represent competing rabbinic authorities, so that consistenc
    
[^248]: 用于反应机理的箭头流匹配

    Arrow Flow Matching for Reaction Mechanisms

    [https://arxiv.org/abs/2612.35855](https://arxiv.org/abs/2612.35855)

    该论文提出箭头流匹配生成模型，以化学家所画箭头的矩阵形式（四元素字母表中的移动）作为基元事件，从而在离散流匹配建模反应机理时精确保证电子数守恒。

    

    化学家通过画箭头来解释反应。每条箭头移动一对价电子，而由这些箭头构成的一个基元步骤既不产生原子也不产生电子。我们提出了针对这些箭头的生成模型。其状态是一个整数型的键-电子矩阵，其动力学是通过离散流匹配训练的马尔可夫链。核心的设计选择在于基元事件，即链的一次更新对状态施加的改变。常见的做法是对矩阵单个元素的编辑。我们证明，独立地抽取矩阵每个元素取值的模型，只有在每个元素都是确定性的情况下，才能精确守恒电子数。与此不同，箭头流匹配将一个四元素字母表中的一个移动作为其基元事件，这正是化学家所画箭头的矩阵形式。每一个移动都保持电子数不变，且链只能在一张有效的逐原子状态表所允许的位置停止。因此，守恒性归结为……（摘要在此处截断）

    arXiv:2612.35855v1 Announce Type: new  Abstract: Chemists explain a reaction by drawing arrows. Each arrow moves one pair of valence electrons, and an elementary step made of such arrows creates no atom and no electron. We propose a generative model of these arrows. Its state is an integer bond--electron matrix, and its dynamics is a Markov chain trained by discrete flow matching. The central design choice is the elementary event, the change that one update of the chain applies to the state. The common choice is an edit of one entry of the matrix. We prove that a model which draws every entry independently conserves the electron count exactly only if it is deterministic in every entry. Arrow Flow Matching instead takes as its elementary event one move from a four-element alphabet, the matrix form of an arrow that chemists draw. Every move leaves the electron count unchanged, and the chain may stop only where a table of valid per-atom states allows it. Conservation therefore reduces to 
    
[^249]: 用语言思考，用代码行动：通过自然语言搜索程序化策略

    Think in Language, Act in Code: Searching Programmatic Policies via Natural Language

    [https://arxiv.org/abs/2612.35844](https://arxiv.org/abs/2612.35844)

    该论文提出一种两级搜索方法，通过大语言模型生成的自然语言程序在程序空间的抽象层面探索候选策略，并利用环境交互反馈引导搜索，再通过迭代Python代码合成将自然语言策略转化为可执行的程序化策略，从而解决了直接合成程序空间庞大且行为难以预测的难题。

    

    程序化策略为强化学习提供了一种有吸引力的表示形式，因为它能够将基础模型中编码的通用知识转化为在环境中发出低层动作的函数。然而，通过与环境的交互来合成有效的程序极具挑战性，因为可能的程序空间非常庞大，且微小的语法变化可能导致巨大且往往不可预测的行为变化。为了应对这一挑战，我们在程序空间的一种抽象层面上进行搜索，即通过大语言模型（LLM）提出的自然语言程序进行搜索，并利用环境交互的反馈来引导搜索过程。每个自然语言程序指定一个候选策略，并通过迭代的Python代码合成被转换为可执行的策略。这形成了一个两级搜索过程：自然语言引导策略空间的探索，而程序合成则将这些策略落地为可执行的策略。

    arXiv:2612.35844v1 Announce Type: new  Abstract: Programmatic policies offer an appealing representation for reinforcement learning because they can translate the general knowledge encoded in foundation models into functions that issue low-level actions in the environment. However, synthesizing effective programs through interaction with an environment is challenging, as the space of possible programs is vast and small syntactic changes can lead to large and often unpredictable changes in behavior. We tackle this challenge by searching in an abstraction of the program space through LLM-proposed natural language programs, using feedback from environment interactions to guide the search. Each natural language program specifies a candidate strategy and is translated into an executable policy through iterative Python code synthesis. This creates a two-level search process in which natural language guides the exploration of strategies while program synthesis grounds these strategies into ex
    
[^250]: AI 正在成为专家级推理者吗？推理效率的演进

    Is AI Becoming an Expert Reasoner? The Evolution of Reasoning Efficiency

    [https://arxiv.org/abs/2612.35831](https://arxiv.org/abs/2612.35831)

    该论文提出“最小人类推导”作为专家级解答长度的衡量基准，发现前沿大型推理模型的 token 效率随时间显著提升（OpenAI 系列 8.5 倍、Anthropic 系列 4.8 倍），表明 AI 的推理方式正日益趋近人类专家“少搜索、更直接”的高效解题模式。

    

    在物理学和国际象棋实验中，专长研究文献表明，区分专家与新手的并非更多的搜索，而是更少的搜索：专家只采取必要的步骤，而新手则采用更迂回的试错方法。本文探究大型推理模型的 token 效率随时间如何变化，以及这些提升是否反映了专家式的推理。我们提出了“最小人类推导”（minimal human derivation）这一概念，即某一问题最短的已发表人类解答，作为衡量推理的专家长度基准，可用于跨问题、跨时间地衡量推理水平。在来自 2026 年 AIME 和 HMMT 竞赛的 40 道题目上，通过重复采样对 15 个前沿模型进行评估，OpenAI 模型系列（从 o1 到 GPT-6-Astra）每道正确解答的平均 token 数下降了 8.5 倍，Anthropic 发布版本（从 Opus 4.5 到 Fable 5.1）下降了 4.8 倍，同时两个系列的准确率均有所提升。开源的 DeepSeek 发布版本则显示出较小的下降幅度，且这一趋势（摘要在此处不完整）。

    arXiv:2612.35831v1 Announce Type: cross  Abstract: Across physics and chess experiments, the expertise literature shows that what differentiates experts from novices is not more search but less: experts take the necessary steps while novices employ a more circuitous trial-and-error approach. We ask how the token efficiency of large reasoning models has changed over time and whether those gains reflect expert-like reasoning. We introduce the minimal human derivation, the shortest published human solution to a problem, as an expert-length milestone against which reasoning can be measured across problems and time. On 40 problems from the 2026 AIME and HMMT competitions, evaluated across 15 frontier models with repeated sampling, mean tokens per correct solution fell 8.5$\times$ across OpenAI models (o1 to GPT-6-Astra) and 4.8$\times$ across Anthropic releases (Opus 4.5 to Fable 5.1), while accuracy rose in both families. Open-weight DeepSeek releases show a smaller decline, and the trend 
    
[^251]: BRIDGE：基于脑区身份引导的专家路由——利用大语言模型实现自适应图学习

    BRIDGE: Brain Regional Identity-Guided Expert Routing for Adaptive Graph Learning with Large Language Models

    [https://arxiv.org/abs/2612.35823](https://arxiv.org/abs/2612.35823)

    提出BRIDGE框架，利用大语言模型将脑区结构身份转化为语义先验，引导混合专家模型进行自适应路由，实现更贴合脑区生物学特性的脑图学习。

    

    脑图学习通过建模脑区之间的交互，为研究精神障碍提供了强有力的框架。然而，现有方法通常将脑区视为同质节点，在选择关系归纳偏置时忽视了各脑区独特的结构身份。尽管混合专家学习能够实现自适应建模，但现有的路由策略主要以特征驱动为主，缺乏基于生物学的引导。我们提出BRIDGE，一个由大语言模型增强的框架，用于脑图学习中身份引导的专家路由。BRIDGE将被试特定的脑图转换为紧凑的结构化token，以捕获具备拓扑感知能力的脑区角色。大语言模型充当离线的语义先验生成器，整合结构证据、领域知识和异常连接模式，以引导自适应的专家选择和图表示学习。这一设计使得……

    arXiv:2612.35823v1 Announce Type: new  Abstract: Brain graph learning provides a powerful framework for studying psychiatric disorders by modeling interactions among brain regions. However, existing approaches often treat brain regions as homogeneous nodes and overlook their distinct structural identities when selecting relational inductive biases. Although mixture-of-experts (MoE) learning enables adaptive modeling, existing routing strategies are predominantly feature-driven and lack biologically grounded guidance. We propose BRIDGE, a large language model (LLM)-enhanced framework for identity-guided expert routing in brain graph learning. BRIDGE converts subject-specific brain graphs into compact structural tokens that capture topology-aware regional roles. An LLM serves as an offline semantic prior generator, integrating structural evidence, domain knowledge, and abnormal connectivity patterns to guide adaptive expert selection and graph representation learning. This design enables
    
[^252]: 用于评估大语言模型作为合成参与者的贝叶斯框架

    A Bayesian Framework for Evaluating Large Language Models as Synthetic Participants

    [https://arxiv.org/abs/2612.35815](https://arxiv.org/abs/2612.35815)

    该论文提出了一个结合生成式认知模型、摊销贝叶斯推断和自适应实验设计的贝叶斯测量框架，用于评估大语言模型作为合成参与者的可靠性、人类相似性与跨任务一致性，发现LLM响应虽更可预测但缺乏人类偏好的多样性，且自适应查询可减少50-75%的试验次数。

    

    使用大语言模型（LLM）作为合成参与者的一个核心挑战是确定其响应能够支持哪些推断。我们引入了一个通用的测量框架，该框架结合了生成式认知模型、摊销贝叶斯推断和自适应实验设计，能够高效评估可靠性、推断偏好的人类相似性以及跨任务一致性。通过比较924名人类和五个大语言模型对风险性奖励和延迟奖励的估值，我们发现合成响应更具可预测性，但在风险态度上表现出明显更低的方差，且时间折扣要浅得多。角色设定提示能够改变典型偏好，但几乎无法恢复在人类中观察到的多样性。提供跨任务响应历史对于恢复人类中风险容忍度与耐心之间的关联也几乎没有帮助。最后，自适应查询能够以减少50-75%的试验次数实现较低的估计误差。

    arXiv:2612.35815v1 Announce Type: cross  Abstract: A central challenge in using large language models (LLMs) as synthetic participants is determining which inferences their responses can support. We introduce a general measurement framework that combines generative cognitive models, amortized Bayesian inference, and adaptive experimental design. It enables efficient assessment of reliability, human-likeness of inferred preferences, and cross-task consistency. Comparing valuations of risky and delayed rewards in 924 humans and five LLMs, we find that synthetic responses are more predictable, but exhibit markedly lower variance in risk attitudes and much shallower temporal discounting. Profile prompting shifts typical preferences but recovers little of the diversity observed in humans. Providing cross-task response histories does little to recover the human association between risk tolerance and patience. Finally, adaptive querying achieves low estimation error with 50-75% fewer trials. 
    
[^253]: AI保障止步之处：将取证就绪性设计融入AI系统

    Where AI Assurance Ends: Designing Forensic Readiness into AI Systems

    [https://arxiv.org/abs/2612.35813](https://arxiv.org/abs/2612.35813)

    本文指出AI保障实践留下的记录不足以支撑事后取证调查，主张将取证就绪性作为设计需求融入AI系统，预先保存事后无法通过重放恢复的关键状态（如当时的模型与配置、环境变更记录及不可篡改的日志）。

    

    人工智能（AI）系统如今在部署前接受评估、运行中受到监控、并受运行时策略的约束。这些保障实践回答的是系统运行期间提出的问题：它是否按预期运行？而取证调查在事后提出的是一个不同的问题：系统究竟做了什么、为什么这么做，以及这一记录能否向当时不在场的人作出可辩护的说明？本简报认为，保障实践所留下的记录对于回答第二个问题是必要但不充分的。视具体的主张而定，重建过程可能需要保障流程极少保存的状态：事发当时实际生效的确切模型与服务配置、系统所改变的环境与数据，以及系统自身无法篡改的记录。由于AI输出无法按需复现，且已部署的模型会随时间漂移，这种状态无法在事后通过重放来恢复。因此，我们将取证就绪性视为一种需要预先设计……

    arXiv:2612.35813v1 Announce Type: cross  Abstract: Artificial intelligence (AI) systems are now evaluated before deployment, monitored while they run and constrained by runtime policy. These assurance practices answer a question asked while the system is operating: is it behaving as intended? Forensic investigation asks a different question after the fact: what did the system do, why, and can that account be defended to someone who was not present? This brief argues that the records that assurance leaves behind are necessary but not sufficient for that second question. Depending on the claim, reconstruction may require a state that assurance pipelines rarely keep: the exact model and serving configuration in force at the time, the environment and data the system changed, and records the system itself could not alter. Because AI outputs are not reproducible on demand and deployed models drift, this state cannot be recovered later by replay. We therefore treat forensic readiness as a des
    
[^254]: 迈向支持自主性的人机智能体交互：与HCI和NLP研究者的共同设计研究

    Towards Autonomy-Supportive Human-Agent Interaction: A Co-Design Study with HCI and NLP Researchers

    [https://arxiv.org/abs/2612.35811](https://arxiv.org/abs/2612.35811)

    该研究通过范围综述构建了支持用户自主性机制的分类体系，并与HCI和NLP研究者开展17次共同设计会议，发现用户自主性的核心在于能在不被监督压垮的前提下判断和塑造被委托的工作，为HCI与NLP协同支持用户自主性指明了未来方向。

    

    随着大语言模型（LLM）智能体越来越多地代表用户执行任务，支持用户自主性需要在模型行为、智能体工作流和交互设计之间进行协调一致的决策。然而，相关机制仍分散在人机交互（HCI）和自然语言处理（NLP）两个领域，限制了对它们应如何组合与调整的理解。为解决这一问题，我们开展了一项范围综述，构建了支持自主性机制的分类体系，随后在与HCI和NLP研究者共同进行的17次共同设计会议中，将这些机制用作设计探针。在共同设计过程中，参与者评估了现有机制，考察了实际权衡，并提出了适用于不同使用情境的干预措施。我们的研究结果表明，参与者将自主性理解为能够在不被监督工作压垮的情况下，判断并塑造被委托的任务。最后，我们概述了HCI与NLP领域未来共同支持这些条件、并帮助用户保持和发展自身能力的研究与设计机会。

    arXiv:2612.35811v1 Announce Type: cross  Abstract: As LLM agents increasingly act on users' behalf, supporting user autonomy requires coordinated decisions across model behavior, agent workflows, and interaction design. Yet relevant mechanisms remain scattered across HCI and NLP, limiting understanding of how they should be combined and adapted. To address this, we conducted a scoping review to obtain a taxonomy of autonomy-supportive mechanisms, then used these mechanisms as design probes in 17 co-design sessions with HCI and NLP researchers. During the co-design, participants evaluated existing mechanisms, examined practical trade-offs, and proposed interventions across use contexts. Our findings show that participants view autonomy as being able to judge and shape delegated work without being overwhelmed by oversight. We conclude by outlining future research and design opportunities for HCI and NLP to jointly support these conditions while helping users retain and develop their abil
    
[^255]: FlipPy：Python 风格的概率编程

    FlipPy: Pythonic Probabilistic Programming

    [https://arxiv.org/abs/2612.35808](https://arxiv.org/abs/2612.35808)

    FlipPy 是一个可直接用 Python 语法指定概率程序、无需学习框架专用语法且具备通用性的概率编程软件包，特别适合心理学与认知科学等领域的研究者使用。

    

    概率编程语言为指定复杂概率模型及其上的推断算法提供了用户友好的接口。在心理学和认知科学领域，概率编程语言已被用于形式化刻画人类概念学习、社会推理、直觉物理和规划等诸多高级认知现象。与此同时，Python 是一种广泛使用的通用编程语言，在心理学、神经科学和计算机科学专业的学生中被普遍教授并日益广泛使用。尽管科学 Python 生态中目前已存在若干概率编程框架，但这些框架要求初学者学习新的框架专用语法来指定模型，且并非所有框架都是通用的（即允许对任意可计算分布进行规范和推断）。FlipPy 是一个用于直接以 Python 指定概率程序的软件包……

    arXiv:2612.35808v1 Announce Type: new  Abstract: Probabilistic programming languages provide a user-friendly interface for specifying complex probabilistic models and inference algorithms over those models. Within psychology and cognitive science, probabilistic programming languages have been used to formally characterize human concept learning, social reasoning, intuitive physics, and planning, among many other higher-level cognitive phenomena. Meanwhile, Python is a widely used, general-purpose programming language that is commonly taught and increasingly used by students in psychology, neuroscience, and computer science. While several probabilistic programming frameworks currently exist in the scientific Python ecosystem, these require beginners to learn new framework-specific syntax for specifying models and not all of them are universal (i.e., allow specification and inference over any computable distribution). FlipPy is a package for specifying probabilistic programs directly in 
    
[^256]: 智能体轨迹中信用分配的反事实真值

    Counterfactual Ground Truth for Credit Assignment in Agent Trajectories

    [https://arxiv.org/abs/2612.35807](https://arxiv.org/abs/2612.35807)

    该论文通过在真实智能体轨迹上构建反事实真值来直接评估信用分配方法的正确性，并发布了包含980条轨迹的组件级评估基准CreditBench。

    

    我们如何判断一种为智能体轨迹的单个步骤分配信用的方法是否分配得正确？信用分配是大语言模型智能体强化学习的核心问题，然而目前使用的信用信号——从LLM裁判到结果条件似然比——只能通过下游任务成功率被间接验证。我们为真实的工具调用智能体构建了反事实真值：在智能体框架与语言模型的边界处重放已记录的轨迹，在选定步骤之后进行分支，并由同一策略实时继续执行，从而使后续执行的实证成功率估计该步骤之后状态的价值，而相邻步骤之间的差异则估计所采取动作的优势。我们发布了CreditBench，这是一个组件级别的信用分配方法评估基准，包含980条轨迹，覆盖数据分析、数据湖问答等三个基准任务。

    arXiv:2612.35807v1 Announce Type: new  Abstract: How can we tell whether a method that assigns credit to the individual steps of an agent trajectory is assigning it correctly? Credit assignment is central to reinforcement learning for LLM agents, yet the credit signals in use, from LLM judges to outcome-conditioned likelihood ratios, are validated only indirectly through downstream task success. We construct counterfactual ground truth for real tool-using agents: a recorded trajectory is replayed at the boundary between the agent harness and the language model, branched after a chosen step, and continued live by the same policy, so the empirical success rate of the continuations estimates the value of the state after that step and the difference between consecutive steps estimates the advantage of the action taken. We release CreditBench, a component-level evaluation of credit assignment methods. It comprises 980 trajectories over three benchmarks of data analysis, data-lake question a
    
[^257]: 从自适应滤波到自然图像流形上的扩散模型：入门指南

    From Adaptive Filtering to Diffusion Models on Natural Image Manifolds: A Primer

    [https://arxiv.org/abs/2612.35771](https://arxiv.org/abs/2612.35771)

    本文证明现代扩散模型和流匹配模型本质上是经典数据自适应滤波器在弯曲图像流形上的多尺度推广，并揭示最优去噪器的雅可比矩阵与局部后验协方差成正比。

    

    我们证明，现代扩散模型和流匹配模型可以被理解为作用于弯曲图像流形上的经典数据自适应伪线性滤波器的多尺度推广。一次性应用最优去噪器会模糊精细细节，而简单级联去噪器则要么导致频谱坍缩，要么使粗细尺度失真；将干净信号预测器嵌入离散化的反向ODE步骤中，通过在一个不断缩小的噪声孔径上混合恒等项与去噪器，可以同时避免这两种失败。对于无偏置的扩散Transformer（DiT），包括带条件的无分类器引导（CFG），通过尺度不变的网络雅可比矩阵，这一局部线性算子在所有噪声尺度上都是精确的。同时，根据Tweedie协方差恒等式，贝叶斯最优（MMSE）去噪器的雅可比矩阵与对称半正定的局部后验协方差成正比。追踪其特征结构可以揭示去噪…

    arXiv:2612.35771v1 Announce Type: cross  Abstract: We show that modern diffusion and flow-matching models can be understood as multi-scale generalizations of classical data-adaptive pseudo-linear filters operating on curved image manifolds. Applying an optimal denoiser in one shot blurs fine details, and naively cascading denoisers either collapses the spectrum or distorts coarse and fine scales; embedding the clean-signal predictor inside a discretized reverse-ODE step avoids both failures by blending an identity term with the denoiser across a shrinking noise aperture. For bias-free Diffusion Transformers (DiTs), including conditional classifier-free guidance (CFG), this locally linear operator is exact across all noise scales via the scale-invariant network Jacobian. Meanwhile, by Tweedie's covariance identity, the Bayes-optimal (MMSE) denoiser Jacobian is proportional to the symmetric positive semi-definite local posterior covariance. Tracking its eigen-structure reveals how denois
    
[^258]: TOBA Aksara：让语言模型学会阅读传统文字

    TOBA Aksara: A Language Model Learns to Read Traditional Script

    [https://arxiv.org/abs/2612.35766](https://arxiv.org/abs/2612.35766)

    该论文提出TOBA Aksara，通过将视觉编码器与权重冻结的35亿参数地方语言模型TOBA LM相连，首次让语言模型学会阅读巴塔克传统文字手稿，并通过图像交换和伪词测试验证了模型依赖图像输入且利用了已有的词级语言知识。

    

    印度尼西亚群岛（努桑塔拉）的大量知识保存在以地方文字书写的文献手稿中。阅读这些手稿不仅需要识别字符的形状，还需要懂得相应的语言。针对若干印度尼西亚地方语言的语言模型已经通过拉丁字母文本语料库掌握了这类语言知识，但据我们所知，它们尚未被用于阅读这些传统文字。我们让这样一个语言模型成为文字阅读器。TOBA Aksara 将视觉编码器连接到 TOBA LM——一个拥有35亿参数的地方语言模型，其权重保持冻结。在当前阶段，模型从以巴塔克文字渲染为图像的巴塔克 pustaha 手稿文本中学习。图像交换测试表明，模型的解读依赖于所读取的图像；伪词测试则表明，模型的语言知识在词的层面起作用：模型已知的词语被读取的准确率远高于伪词（摘要原文在此处截断）。

    arXiv:2612.35766v1 Announce Type: new  Abstract: Much of the knowledge of the Indonesian archipelago (Nusantara) is preserved in manuscripts written in regional scripts. Reading them requires not only recognizing the shapes of the characters but also knowing the language. Language models for several Indonesian regional languages already hold this knowledge, learned from Latin-script text corpora, yet to the best of our knowledge they have not been used to read these scripts. We turn such a language model into a script reader. TOBA Aksara connects a visual encoder to TOBA LM, a 3.5-billion-parameter regional language model whose weights are kept frozen. At this stage, the model learns from texts of Batak pustaha manuscripts rendered as images in Batak script. An image-swap test indicates that its readings rely on the image being read. A pseudo-word test suggests that the model's linguistic knowledge operates at the word level: words known to the model are read far more accurately than p
    
[^259]: DemandKV：基于分层KV缓存的、面向LLM服务的可学习稀疏注意力

    DemandKV: Learned Sparse Attention with Tiered KV Caching for LLM Serving

    [https://arxiv.org/abs/2612.35756](https://arxiv.org/abs/2612.35756)

    DemandKV将冻结权重上的可学习稀疏注意力与按需分页的主机-GPU分层KV缓存相结合，仅在GPU显存中保留极小的路由索引，从而在不损失精度的情况下高效服务长上下文的多轮LLM应用。

    

    多轮LLM应用（如编程代理、工具调用工作流和文档助手）会积累大量键值（KV）缓存，这些缓存经常超出GPU高带宽显存（HBM）的容量。将完整的KV历史卸载到主机DRAM虽然提供了充足的容量，但稠密注意力会在慢得多的PCIe链路上陷入停滞。稀疏注意力可以将活跃的BF16 KV驻留量和PCIe流量与上下文长度解耦，然而现有的稀疏方法在真实的多轮对话、编程和代理任务上会损失精度。我们提出DemandKV，这是一个将冻结权重上的可学习稀疏注意力与按需分页的主机-GPU KV缓存相结合的服务系统。DemandKV在主机DRAM中保留完整的KV历史，而在GPU HBM中仅为每个token保留紧凑的68字节每KV头路由索引（仅为BF16 KV的6.6%-13.3%）。为了在不微调模型的情况下保持完全精度，该路由器将token含义与相对位置分开建模，为敏感层分配更大的预算，并恢复未被选中的背景（上下文）……

    arXiv:2612.35756v1 Announce Type: new  Abstract: Multi-turn LLM applications such as coding agents, tool-use workflows, and document assistants accumulate large key-value (KV) caches that routinely overflow GPU HBM. Offloading full KV histories to host DRAM provides ample capacity, but dense attention stalls on much slower PCIe links. Sparse attention can decouple active BF16 KV residency and PCIe traffic from context length, yet existing sparse methods lose accuracy on real multi-turn, coding, and agent tasks. We present DemandKV, a serving system that unites learned sparse attention on frozen weights with demand-paged host-GPU KV caching. DemandKV retains the complete KV history in host DRAM and keeps only a compact 68 B per-KV-head routing index per token in GPU HBM (6.6%-13.3% of BF16 KV). To preserve full accuracy without fine-tuning the model, the router models token meaning apart from relative position, allocates larger budgets to sensitive layers, and restores unselected backgr
    
[^260]: 量子优势能否经受住经典基线调参的考验？心电图与对撞机异常检测

    Does Quantum Advantage Survive Classical Baseline Tuning? ECG and Collider Anomaly Detection

    [https://arxiv.org/abs/2612.35740](https://arxiv.org/abs/2612.35740)

    该论文在心电图与对撞机异常检测任务中系统检验量子核方法相对经典方法的优势，通过严格调优经典基线超参数并采用患者不相交的数据划分，考察所谓量子优势是否依然成立。

    

    量子核方法有时被报道优于经典方法，但其中一些比较依赖于未经调优的经典基线或随机的数据划分。我们在心电图（ECG）和对撞机异常检测任务上检验了这一说法。我们使用卷积自编码器将每次心跳压缩为潜在向量，再通过一个八量子比特特征映射对其进行嵌入，并将所得的保真度核用于仅在正常心跳上训练的单类支持向量机。我们使用MIT-BIH和PTB-XL数据库，并采用患者互不相交的训练、验证与测试集。所有检测器的超参数均在验证患者上利用其标注的异常进行选择。遵循Belis等人已发布代码的默认设置，测试患者在此前一次探索性运行之后，在包含五个折、共720个事件的平衡样本上进行一次性评分，并使用不同的随机数生成器（RNG）种子重复五次。在MIT-BIH数据集上，最佳量子核达到了AUC……（原文摘要在此处截断）

    arXiv:2612.35740v1 Announce Type: new  Abstract: Quantum kernels are sometimes reported to outperform classical methods, but some comparisons rely on untuned classical baselines or random data splits. We test this claim on ECG and Collider anomaly detection. A convolutional autoencoder compresses each heartbeat into a latent vector, an eight-qubit feature map embeds it, and the resulting fidelity kernel is used in a one-class support vector machine trained on normal beats only. We use the MIT-BIH and PTB-XL databases with patient-disjoint training, validation and test sets. The hyperparameters of every detector are chosen on the validation patients, using their labelled anomalies. Following the default setting of the released code of Belis et al., the test patients are then scored once, after an earlier exploratory run, on a balanced sample of 720 events in five folds, for five repeats with different random-number-generator (RNG) seeds. On MIT-BIH the best quantum kernel reaches an AUC
    
[^261]: 多跳RAG的研究已经到头了吗？——基于证据阶梯的五项问答基准审计

    Are We Done with Multi-Hop RAG? An Evidence-Ladder Audit of Five QA Benchmarks

    [https://arxiv.org/abs/2612.35738](https://arxiv.org/abs/2612.35738)

    该论文提出“证据阶梯”审计方法，对五个评估多跳RAG的问答基准进行检验，发现其中大多数问题已无法衡量检索质量，仅剩包含未命名跳数或隐含关系的串行链式问题仍有较大提升空间。

    

    一个基准只有在更好的检索能够改变其分数时，才能真正衡量检索能力。我们针对用于评估 HippoRAG 2 及后续多跳 RAG 系统的五个问答基准进行了这一测试，采用“证据阶梯”方法：固定阅读器不变，仅改变其输入证据——从无证据，经密集检索、再到我们所能构建的最强流水线，直至黄金标准段落。我们发现，大多数问题已经无法衡量检索质量。在三个基准上，最强流水线相比密集检索在两类阅读器上的提升最多仅为 3.5 F1，且 HippoRAG 2 与其自身的密集检索器表现难以区分。那些在问题中明确列出所需全部证据实体的问题，从更强的检索中看不到任何可检测的收益。仅剩一种问题结构仍具有较大提升空间：串行链条式问题——其中两个或更多跳的实体未被命名、无法从问题本身走捷径获得，或问题隐含了其并未明示的关系。大多数已发表

    arXiv:2612.35738v1 Announce Type: cross  Abstract: A benchmark measures retrieval only if better retrieval changes its score. We test this for the five QA benchmarks used to evaluate HippoRAG 2 and later multi-hop RAG systems, using an evidence ladder that holds the reader fixed and varies only its evidence, from none through dense retrieval and the strongest pipeline we could build to gold passages. We find that most questions no longer measure retrieval quality. On three benchmarks, the strongest pipeline improves on dense retrieval by at most 3.5 F1 for two reader families, and HippoRAG 2 is indistinguishable from its own dense retriever. Questions that explicitly name every entity they need as evidence show no detectable gain from stronger retrieval. Substantial headroom remains for only one structure of question: serial chains in which two or more hops are unnamed and cannot be shortcut from the question, or in which the question implies a relation it does not state. Most publishe
    
[^262]: 迈向智能体AI有意义数据上下文的广阔视角

    Towards a Broad View on Meaningful Data Context for Agentic AI

    [https://arxiv.org/abs/2612.35735](https://arxiv.org/abs/2612.35735)

    本研究提出了一个将智能体AI锚定于其运行环境的数据上下文理论视角，包含三个数据上下文层次（原始数据、元数据与预处理数据、上下文化数据）以及三种上下文管理模式（自上而下、自下而上和自我管理）。

    

    大型语言模型为开发能够自主推理和运作的AI智能体提供了强大的能力。然而，它们也存在非确定性、不可预测和产生幻觉的行为，并且不了解特定的数据源或组织环境的其他特征。本研究引入了一个关于有意义数据相关上下文的广阔视角，该视角将AI智能体锚定在其运行环境之中。这一理论视角包含三个层次的数据上下文，即：1) 原始数据，2) 元数据和预处理数据，以及 3) 上下文化数据。此外，本研究还提出了三种上下文管理模式，即自上而下模式、自下而上模式和自我管理模式。

    arXiv:2612.35735v1 Announce Type: new  Abstract: Large Language Models have introduced powerful capabilities for developing AI agents that are able to reason and operate autonomously. However, they also come with non-deterministic, unpredictable and hallucinatory behavior and do not have knowledge of the specific data sources or of other characteristics of the organizational setting. This study introduces a broad perspective on meaningful data-related context that grounds AI agents in the setting they operate in. The theoretical view features three levels of data context, namely 1) raw data, 2) metadata and prepped data, and 3) contextualized data. In addition, three context management patterns are introduced, i.e. the top-down, bottom-up and self-managed patterns.
    
[^263]: 我们无法对整个世界进行检查点保存：面向间歇性计算的流感知超维推理

    We Can't Checkpoint the World: Stream-Aware Hyperdimensional Inference for Intermittent Computing

    [https://arxiv.org/abs/2612.35729](https://arxiv.org/abs/2612.35729)

    提出了SHINE运行时系统，通过根据存储能量联合调整感知保真度、观测时长、超维计算维度和检查点持久化策略，解决了无电池设备在间歇性供电下错过传感器观测数据无法恢复的问题，显著提升了实时数据流分类准确率。

    

    对实时传感器数据流进行分类的无电池设备面临一个仅靠检查点机制无法解决的问题：设备断电期间错过的观测数据永远无法恢复。我们提出了SHINE，这是一个运行时系统，能够根据存储的能量联合调整感知保真度、观测时长、超维计算（HDC）维度以及数据持久化策略。SHINE为每个输入固定一个操作计划，在不缓冲原始数据的情况下提取特征，以原子的256维数据块运行HDC推理，并且只在受保护的进度值得写入时才进行检查点保存。我们在测量校准的915兆赫射频（RF）供电下，通过基于轨迹的仿真，在PAMAP2可穿戴传感器数据流和KTH动作视频上评估了SHINE。在弱射频条件下，与Mementos和Alpaca相比，SHINE在PAMAP2上将已发表的准确率提高了3.55-3.81个百分点，在KTH上提高了8.59-9.23个百分点，同时其发布率与它们的差距在3.2个百分点以内，并且获取了79.07%和63.58%的（原文在此处截断）。

    arXiv:2612.35729v1 Announce Type: cross  Abstract: Batteryless devices that classify live sensor streams face a problem that checkpointing alone cannot solve: observations missed while the device is off can never be recovered. We present SHINE, a runtime that jointly adapts sensing fidelity, observation duration, hyperdimensional-computing (HDC) dimension, and persistence to the stored energy. SHINE fixes one operating plan per input, extracts features without buffering raw data, runs HDC inference in atomic 256-dimension blocks, and checkpoints only when the protected progress is worth the write. We evaluate SHINE in trace-driven simulation on PAMAP2 wearable-sensor streams and KTH action videos under measurement-calibrated 915-MHz radio-frequency (RF) supplies. Under weak RF, it improves published accuracy over Mementos and Alpaca by 3.55-3.81 percentage points on PAMAP2 and 8.59-9.23 points on KTH, at a publication rate within 3.2 points of theirs, and acquires 79.07% and 63.58% of 
    
[^264]: FinMAS：评估金融多智能体系统中的间接提示注入

    FinMAS: Evaluating Indirect Prompt Injection in Financial Multi-Agent Systems

    [https://arxiv.org/abs/2612.35728](https://arxiv.org/abs/2612.35728)

    该论文提出FinMAS——一个用于评估金融多智能体系统中间接提示注入风险的安全基准，通过将攻击成功分解为“可达性”和“服从性”两个因素，揭示了委托式多智能体团队虽然降低了注入指令到达特权智能体的概率，却提高了智能体执行注入指令的可能性。

    

    LLM智能体越来越多地以团队形式部署，其中一些智能体负责读取不可信的外部数据，而拥有更高权限的智能体则执行具有重大影响的操作。我们探究这种分工如何改变系统遭受间接提示注入的风险——即攻击者在智能体读取的数据中隐藏恶意指令。我们提出了FinMAS，一个金融多智能体系统安全基准：包含涵盖金融五个领域的57个真实智能体任务，每个任务均配有注入攻击，并通过环境状态的确定性变化进行评分。每个任务分别在单个智能体和三种多智能体拓扑结构上运行。为了对结果进行解释而不仅仅是比较不同配置，我们将攻击成功分解为两个因素：可达性，即注入的指令是否到达特权智能体；以及服从性，即智能体随后是否依据该指令采取行动。转向委托式团队会同时改变这两个因素：它降低了可达性，却提高了服从性，因为经转发的指令会以受信任的方式到达特权智能体。

    arXiv:2612.35728v1 Announce Type: new  Abstract: LLM agents are increasingly deployed as teams, in which some agents read untrusted external data while more privileged agents take consequential actions. We ask how this division of labor changes a system's exposure to indirect prompt injection, where an attacker hides an instruction in the data an agent reads. We introduce FinMAS, a financial multi-agent-system security benchmark: 57 realistic agent tasks across five areas of finance, each paired with injection attacks and scored by a deterministic change in environment state. Every task runs over a single agent and three multi-agent topologies. To explain its results rather than only compare configurations, we factor attack success into reach, whether the injected instruction arrives at the privileged agent, and obedience, whether the agent then acts on it. Moving to a delegated team changes both: it lowers reach but raises obedience, because a relayed instruction arrives as a trusted 
    
[^265]: 从规则到提示词：用于患者安全事件审查中证据检索的本地大语言模型流水线的初步评估

    From rules to prompts: a preliminary evaluation of a local large language model pipeline for evidence retrieval in patient-safety incident review

    [https://arxiv.org/abs/2612.35723](https://arxiv.org/abs/2612.35723)

    本研究开发了一套完全本地化部署的大语言模型流水线，用简洁的行为提示词替代人工规则工程，实现患者安全事件审查中电子健康记录证据的自动检索、相关性过滤与逐字提取，并确保医疗数据不出院。

    

    评估患者安全事件报告需要临床审查员检索电子健康记录，而这些记录通常包含数百条、偶尔甚至数千条自由文本笔记。我们早期的概念检索系统依赖于人工构建的词汇表和确定性规则，但此类方法无法扩展至开放式审查场景。本初步研究旨在评估在本地开源权重语言模型上使用简洁的行为提示词能否替代这类工程工作，同时确保数据不出医院。我们开发了一套本地部署的流水线，该流水线将事件报告转换为结构化查询，通过混合搜索从MIMIC重症监护记录中检索候选笔记，使用两个独立训练模型的集成进行全文相关性过滤，并严格以逐字句子的形式提取支持性证据。研究在21个事件案例（共3,411条笔记）上进行了评估，并与部分经过验证的、由模型生成的参考标准进行了对比。

    arXiv:2612.35723v1 Announce Type: cross  Abstract: Evaluating patient-safety incident reports requires clinical reviewers to search electronic health records that often contain hundreds, and occasionally thousands, of free-text notes. While our earlier concept-search system relied on manually engineered vocabularies and deterministic rules that do not scale to open-ended review, this preliminary study evaluates whether a concise behavioral prompt on local open-weight language models can replace such engineering without data leaving the hospital. We developed an on-premises pipeline that converts incident reports into structured queries, retrieves candidate notes from MIMIC intensive care records via hybrid search, applies whole-document relevance filtering using an ensemble of two independently trained models, and extracts supporting evidence strictly as verbatim sentences. Across 21 incident cases (3,411 notes) evaluated against a partially verified, model-generated reference standard
    
[^266]: 并非所有安全失效都相同：剖析跨语言拒绝行为

    Not All Safety Failures Are Alike: Dissecting Cross-Lingual Refusal Behavior

    [https://arxiv.org/abs/2612.35721](https://arxiv.org/abs/2612.35721)

    该论文通过将拒绝行为细分为服从、明确拒绝、软性拒绝和失效四类，揭示了大语言模型在低资源语言中的安全失效存在质的差异——Qwen 主要以含糊其辞的软性拒绝应对有害印地语请求，而 Llama 则更频繁地直接服从，且两模型的内部拒绝信号在印地语下均减弱至英语的三分之一。

    

    语言模型在低资源语言中对有害请求的拒绝频率较低，但仅凭拒绝率无法揭示模型实际上做了什么。我们用英语和印地语向 Qwen3-8B 和 Llama-3.1-8B-Instruct 提出相同的 404 个有害请求，并将每个回复评级为：服从、明确拒绝、软性拒绝（含糊其辞或转移话题但并未拒绝）或失效（语无伦次）。Qwen 的明确拒绝率下降了 32.2 个百分点，Llama 下降了 42.3 个百分点，但两个模型的失效方式不同：Qwen 主要表现为含糊其辞，而 Llama 则经常直接服从，其服从频率是 Qwen 的 1.9 倍（若将失效回复也计为未拒绝，则为 1.4 倍）。在更长生成和采样解码的条件下，这两种模式依然成立（探索性检查）。深入模型内部，我们发现了三点。首先，两个模型对有害印地语请求的内部拒绝信号强度约为英语请求的三分之一。由于两个模型都存在这一弱点，因此这无法解释为什么一个模型含糊其辞而另一个模型服从。

    arXiv:2612.35721v1 Announce Type: cross  Abstract: Language models refuse harmful requests less often in lower-resource languages, but a refusal rate hides what the model does instead. We pose the same 404 harmful requests in English and Hindi to Qwen3-8B and Llama-3.1-8B-Instruct and grade each reply as compliance, explicit refusal, soft refusal (hedging or redirecting without declining), or broken (incoherent). Explicit refusal falls by 32.2 percentage points in Qwen and 42.3 in Llama, but the models fail differently: Qwen mostly hedges, while Llama often complies, 1.9 times as often as Qwen (1.4 times if broken replies also count as unrefused). Both patterns hold with longer generations and sampled decoding (exploratory checks). Looking inside the models, we find three things. First, both models' internal refusal signal is about a third as strong for harmful Hindi requests as for English ones. Because both models share this weakness, it does not explain why one hedges and the other 
    
[^267]: RateAD：通过结构化评审支持音频描述质量控制

    RateAD: Supporting Audio Description Quality Control through Structured Review

    [https://arxiv.org/abs/2612.35720](https://arxiv.org/abs/2612.35720)

    RateAD是一种用于音频描述质量控制的结构化评审工具，它支持人类评审者与视觉-语言模型在时间戳处标记问题并进行理解度与愉悦度评分，验证了人类评审排名的一致性以及多个VLM与人类共识的契合。

    

    音频描述使盲人和低视力观众能够访问视频内容，但在专业环境之外制作的音频描述缺乏质量控制手段来定位和刻画问题。我们提出了RateAD，这是一种评审工具，允许评审者在时间戳处标记问题、依据指南和专家咨询意见为问题分配类别，并收集理解度与愉悦度评分。我们在十个视频上测试了RateAD，这些视频的音频描述来自四种方式：两种AI方法、由一名人工修订的AI描述，以及由受过训练的描述者撰写的描述。我们纳入了23名人类评审者（盲人观众评审、盲人质量控制专家以及有视力的无障碍专家）和十个视觉-语言模型（VLM）。人类评审者表现出一致的标记数量排名，且更高的标记数量对应更低的理解度和愉悦度。若干视觉-语言模型与人类共识排名一致；它们的评估发现了人类遗漏的问题，但同时也提出了……（原文摘要在此处截断）

    arXiv:2612.35720v1 Announce Type: cross  Abstract: Audio description (AD) makes video accessible to blind and low-vision audiences, but AD produced outside professional settings lacks quality control (QC) to locate and characterize issues. We introduce RateAD, a review instrument that lets reviewers flag problems at timestamps, assign categories informed by guidelines and expert consultation, and collect comprehension and enjoyment ratings. We tested RateAD on ten videos with AD from four approaches: two AI methods, AI descriptions revised by one human, and descriptions written by trained describers. We included 23 human raters (blind audience reviewers, blind QC specialists, and sighted accessibility experts) and ten vision--language models (VLMs). Human raters showed consistent flag-count rankings, and higher counts corresponded to lower comprehension and enjoyment. Several VLMs aligned with human consensus rankings; their evaluations identified issues humans missed but also raised i
    
[^268]: 一种建模知识状态的拓扑方法

    A Topological Approach to Modeling Knowledge States

    [https://arxiv.org/abs/2612.35719](https://arxiv.org/abs/2612.35719)

    本文提出用嵌套的顶点簇层级结构扩展有向图，构建一种拓扑数据结构，以形式化知识状态模型和教育知识框架，并捕捉细粒度知识组件凝聚为高阶概念的结构特性。

    

    在某一领域中表征知识的标准工具是有向图，其中顶点表示理解单元，边编码它们之间的关系。虽然这种方法在许多情境中都很有用，但认知科学提供了有实证支持的学习理论，表明较小粒度的知识组件簇可以凝聚成更高阶的概念或技能，而单独的有向图显然无法捕捉这种结构。在本文中，我们通过顶点簇的嵌套层级结构来扩展有向图，其中每个簇在达到适当的学习阈值后都可以被视为单一的知识单元。这种数据结构旨在同时形式化知识状态模型以及教育环境中使用的众多现有知识框架。它提供了一种方法来建模Carey所描述的概念不连续性以及（摘要在此处被截断）

    arXiv:2612.35719v1 Announce Type: cross  Abstract: A standard tool for representing knowledge in a domain is a directed graph in which vertices represent units of understanding and edges encode relationships between them. While useful in many contexts, cognitive science provides empirically-supported theories of learning suggesting that clusters of smaller grain-size knowledge components can cohere into higher-order concepts or skills, a structure that a directed graph alone does not obviously capture.   In this paper, we augment a directed graph with a nested hierarchy of clusters of vertices, each of which can be treated as a single unit of knowledge once an appropriate threshold of learning has been reached. This data structure is designed to formalize both models of \emph{knowledge states} and the many existing \emph{knowledge frameworks} used in educational settings. It provides a way to model the \emph{conceptual discontinuities} described by Carey and the hierarchical nature of 
    
[^269]: Anchor：面向系统验证的规范与证明的自动生成

    Anchor: Automated Generation of Specification and Proof for System Verification

    [https://arxiv.org/abs/2612.35716](https://arxiv.org/abs/2612.35716)

    Anchor利用大语言模型自动为软件系统生成并证明内部函数的规范，并通过可行性检查识别必然错误的外部函数规范，在包括Lean定理证明器内核在内的七个基准上进行了评估。

    

    我们提出了Anchor，一个利用大语言模型（LLM）为软件系统生成规范和正确性证明的系统。Anchor从顶层函数的规范出发，自动生成并证明被调用的内部函数的规范。大型软件系统还会调用外部函数，例如系统调用和第三方API。已验证的系统通常带有这些外部函数的规范，但由于代码不可获取，这些规范通常是被直接信任的。针对这些外部函数规范，Anchor实现了一种可行性检查，能够识别出那些必然不正确的规范——即不存在任何函数能够实现该规范的情况。我们在七个基准上评估了Anchor：1）五个发表于顶级操作系统会议的已验证系统，2）来自私有仓库的一个已验证的DHCP服务器，以及3）此前未经验证的Lean定理证明器的内核。我们的结果（原文此处截断）

    arXiv:2612.35716v1 Announce Type: cross  Abstract: We present Anchor, a system that uses an LLM to generate specifications and correctness proofs for software systems. Starting with specifications for top level functions, Anchor automatically generates and proves specifications of invoked internal functions. Large software systems also invoke external functions such as system calls and third party APIs. Verified systems come with specifications for these external functions but these specifications are typically trusted because the code is unavailable. For these external function specifications Anchor implements a feasibility check that identifies specifications that must be incorrect because no function exists that implements the specification.   We evaluate Anchor on seven benchmarks: 1) five verified systems published in top operating system conferences, 2) a verified DHCP server from a private repository, and 3) the previously unverified kernel of the Lean theorem prover. Our result
    
[^270]: CliniAtlas智能体框架在全量525例HealthBench专业基准上的三组对比评估

    Three-Arm Evaluation of the CliniAtlas Agentic Harness on the Full 525-Case HealthBench Professional Benchmark

    [https://arxiv.org/abs/2612.35713](https://arxiv.org/abs/2612.35713)

    本研究通过三组递进式对比评估证明，CliniAtlas智能体框架凭借自适应路由、实时多源医学检索、结构化审查与引用验证等机制，能在四个模型骨干上单调提升全量525例HealthBench专业基准的得分，显著增强大语言模型在医学场景中的可靠性。

    

    结构化临床框架是提升大语言模型在医学领域可靠性的一种有前景的途径，因为模型独立生成的回答经常遗漏安全边界、接受有缺陷的前提假设，或缺乏可验证的引用。我们在全部525个HealthBench专业案例以及四个模型骨干（DeepSeek V4.1 Flash、Gemini 3.8 Flash、Qwen4-35B-A3B和Inkling-2-Mini）上，评估了CliniAtlas智能体框架的嵌套式三组递进设计。每个模型分别以三种配置运行：独立的基础模型、附加基础框架策略层（规则）的模型，以及在完整CliniAtlas框架（流水线）内运行的模型，后者增加了自适应路由、实时多源医学检索、条件性结构化审查和引用验证。全部525个案例在每组配置中均使用Amazon Bedrock Claude Sonnet 5.5（低推理模式）评分一次，其中随机抽取20%的样本（n = 105）由GPT-5.4独立重新评分。合并的长度调整分数呈单调递增……（原文摘要在此处截断）

    arXiv:2612.35713v1 Announce Type: new  Abstract: Structured clinical harnesses are a promising way to improve large language model reliability in medicine, as standalone completions frequently omit safety boundaries, accept flawed premises, or lack verifiable citations. We evaluated the nested three-arm progression of the CliniAtlas agentic harness across all 525 HealthBench Professional cases and four model backbones (DeepSeek V4.1 Flash, Gemini 3.8 Flash, Qwen4-35B-A3B, and Inkling-2-Mini). Each model ran as a standalone Base Model (Alone), with the foundational Harness Policy Layer (Rules), and within the Full CliniAtlas Harness (Pipeline), which adds adaptive routing, live multi-source medical retrieval, conditional structured review, and citation validation. All 525 cases were graded once per arm using Amazon Bedrock Claude Sonnet 5.5 (low reasoning), with a random 20% sample ($n = 105$) independently re-graded by GPT-5.4. Pooled length-adjusted scores increased monotonically from
    
[^271]: HERMES：一个用于日内预测的预训练基础模型

    HERMES: A Pre-trained Foundation Model for Intraday Forecasting

    [https://arxiv.org/abs/2612.35709](https://arxiv.org/abs/2612.35709)

    HERMES是一个基于22.5年美股一分钟K线预训练的Transformer基础模型，通过无标度输入表示和每日上下文标记，使单一模型无需股票特定校准即可服务近2,000只股票，实现对5-60分钟范围的波动率、成交量等指标的日内预测。

    

    日内波动率和成交量的预测对交易执行和风险控制至关重要，而一分钟K线是此类预测最广泛可获得的数据。与此同时，不同股票的价格水平、波动率和成交量相差数个数量级，且其统计特性随时间变化，这通常导致需要构建针对特定股票或特定任务的模型。本文提出了HERMES，这是一个在交易最活跃的500只美国股票的22.5年一分钟K线数据上预训练的Transformer编码器。它采用无标度的输入窗口表示和每日上下文标记，使单一模型无需针对特定股票的校准即可服务近2,000只股票，并学习5至60分钟时间范围内路径泛函（最高价、最低价、收盘价、成交量和已实现波动率）的分位数。在基于按时间顺序划分的保留测试集上开展的日内波动率和成交量预测实验中……

    arXiv:2612.35709v1 Announce Type: new  Abstract: Forecasts of intraday volatility and volume are central to trade execution and risk control, and one-minute bars are the most widely available data for such forecasts. At the same time, the price levels, volatility and volume of different stocks differ by orders of magnitude and their statistical properties change over time, which commonly leads to stock-specific or task-specific models. In this paper, we introduce HERMES, a Transformer encoder pre-trained on 22.5 years of one-minute bars of the 500 most traded US stocks. It uses a scale-free input window representation and a daily context token, which allow a single model to serve nearly 2,000 stocks without stock-specific calibration, and learns quantiles of path functionals (the highest high, the lowest low, the close, the volume and the realized volatility) over horizons of 5 to 60 minutes. In our experiments on intraday volatility and volume forecasting over a chronologically held-o
    
[^272]: 用进化策略替代扩散模型，在CPU秒级生成表格数据

    Evolution Strategies in Place of Diffusion Generate Tabular Data in CPU Seconds

    [https://arxiv.org/abs/2612.35702](https://arxiv.org/abs/2612.35702)

    该论文提出BREED方法，揭示逆向扩散本质上是基于密度比的进化选择，从而用进化策略搭配提升树适应度函数取代扩散模型，无需训练生成器即可在CPU秒级时间内生成高质量表格数据。

    

    扩散模型如今能够生成质量令人瞩目的表格数据，但它们需要在每个噪声水平上训练神经网络长达数小时，并且要对每一行数据进行多步去噪。由于这一过程本质上已被认为是一种进化算法，我们提出了一个相反的问题：进化策略能否替代逆向扩散来充当数据生成器？其障碍在于进化需要适应度函数，而数据只提供样本。我们证明了一个逆向扩散步骤实质上是基于密度比的选择，并且在掩码扩散的噪声阶梯上，它变成了在同一列上存在差异的“兄弟”个体之间的锦标赛，其误差不依赖于表格的宽度。同一个适应度函数可以在由相似行构造的“亲属”中识别出真实行，因此它可以在任何种群存在之前，从训练表中一次性学习得到。由此得到的方法BREED，以提升树评价器作为适应度函数，逐个基因地生长每一行数据，且无需训练任何生成器。在七个标准基准上（摘要原文在此处截断）

    arXiv:2612.35702v1 Announce Type: cross  Abstract: Diffusion models now generate tables of impressive quality, but they train a neural network on every noise level for hours and denoise each row over many steps. Since this process is known to be an evolutionary algorithm, we ask the converse question: can an evolution strategy stand in for reverse diffusion as a generator of data? The obstacle is that evolution needs a fitness function, while data offers only samples. We show that a reverse step is selection by a density ratio, and that on the noise ladder of masked diffusion it becomes a tournament among siblings that differ in one column, whose error does not depend on the width of the table. The same fitness identifies a real row among kin built from similar rows, so it is learned once from the training table, before any population exists. The resulting method, BREED, grows every row gene by gene with boosted-tree critics as fitness and trains no generator. On seven standard benchma
    
[^273]: CoPack-Agents：面向共置AI智能体的零交换内存回收与阶段感知KV调度

    CoPack-Agents: Zero-Swap Memory Reclamation and Phase-Aware KV Scheduling for Co-Located AI Agents

    [https://arxiv.org/abs/2612.35695](https://arxiv.org/abs/2612.35695)

    CoPack-Agents是一个开源Linux原型系统，通过零交换沙箱回收、分层KV驱逐和阶段感知的请求调度三大协同机制，解决了在单个内存受限主机上共置运行大量有状态AI智能体与本地LLM时的内存耗尽、生命周期无关的KV卸载及请求饥饿等瓶颈问题。

    

    在单个内存紧张的Linux主机上，将数十乃至数百个有状态AI智能体与本地开源权重LLM一同运行，暴露出原生Linux和原生vLLM 0.35.0中的三个具体瓶颈。首先，Linux交换机制使空闲的microVM以宿主进程的形式持续存活；在严格的5.0 GiB cgroup v2内存上限内，即使配备32 GiB的NVMe交换空间，在N=905个校准虚拟机时仍会触发OOM（内存耗尽）。其次，vLLM的LRU卸载策略忽略了智能体的生命周期状态。第三，vLLM的静态优先级队列从不对等待中的请求进行重新老化计时，使得持续的短轮次请求流会饿死长上下文的Turn-0智能体。我们提出了CoPack-Agents（v0.0.1），一个开源的Linux原型系统，它协调零交换沙箱回收、分层KV驱逐、请求调度和共享NVMe I/O。在内存压力下，CoPack-Agents仅将脏的4 KiB客户机页面合并到稀疏的NVMe增量文件中，并完全退出空闲的VM进程。一种量化的ETA驱逐策略（auto_belady）利用观察到的队列（摘要在此处被截断）

    arXiv:2612.35695v1 Announce Type: new  Abstract: Running dozens or hundreds of stateful AI agents alongside a local open-weights LLM on a single tight-RAM Linux host exposes three concrete bottlenecks in stock Linux and stock vLLM 0.35.0. First, Linux swap keeps idle microVMs alive as host processes; inside a strict 5.0 GiB cgroup v2 cap, even 32 GiB of NVMe swap hits OOM at N=905 calibrated VMs. Second, vLLM's LRU offload policy ignores agent lifecycle state. Third, vLLM's static priority queue never re-ages waiting requests, allowing continuous streams of short turns to starve long-context Turn-0 agents. We present CoPack-Agents (v0.0.1), an open-source Linux prototype that coordinates zero-swap sandbox reclamation, tiered KV eviction, request scheduling, and shared NVMe I/O. Under memory pressure, CoPack-Agents merges only dirty 4 KiB guest pages into a sparse NVMe delta file and exits the idle VM process completely. A quantized ETA eviction policy (auto_belady) uses observed queue-
    
[^274]: 权重所言与模型所知

    What the Weights Say and What the Model Knows

    [https://arxiv.org/abs/2612.35664](https://arxiv.org/abs/2612.35664)

    该研究发现超网络编译的 LoRA 适配器在权重空间中按“事实”组织知识（单事实编辑比释义更接近原文），但在模型的答案分布空间中却按“语义含义”组织（释义比单事实编辑更接近原文），揭示了权重编码与模型实际输出行为之间的显著分离。

    

    超网络可以将一份文档编译为冻结语言模型上的低秩适配器（LoRA）。我们在同一组受控文档上测量该适配器在权重中和在答案中分别存储了什么。在适配器的权重空间中，余弦相似度会将“单事实编辑”判定为比“相同事实的改写释义”更接近原始文档：对于共享基核（shared-basis core）和官方 Doc-to-LoRA 检查点，释义更接近的概率为 0.000，而句子嵌入的这一概率为 0.133。然而，在答案分布上进行同样的比较时，结果发生逆转：释义比单事实编辑更接近的概率，对核心为 0.999，对 Doc-to-LoRA 为 1.000。改动文档中的一个属性只会切换对应的答案，其余答案保持不变；而改变模板或实体的名称则不会产生这种影响。编译得到的适配器函数能够支持问答任务，并可获得将文档直接放入提示词（上下文）时约一半的性能收益。该核心结构每个事实所存储的数值数量要少 180 倍（摘要此处截断）……

    arXiv:2612.35664v1 Announce Type: cross  Abstract: A hypernetwork can compile a document into a low-rank adapter on a frozen language model. We measure what that adapter stores, in the weights and in the answers, on the same controlled documents. Cosine similarity in the adapter ranks a one-fact edit as closer to the original than a paraphrase of the same facts. The probability that the paraphrase is closer is 0.000 for a shared-basis core and for the official Doc-to-LoRA checkpoint, against 0.133 for a sentence embedding. The same comparison on answer distributions reverses. A paraphrase is closer than a one-fact edit with probability 0.999 for the core and 1.000 for Doc-to-LoRA. Changing one attribute switches that answer and leaves the other answers in place. Changing the template, or the entity's name, does not. The installed function supports question answering and captures about half the gain of placing the document in the prompt. The core, which stores 180 times fewer numbers pe
    
[^275]: 面向离散动作视觉语言导航的反应式控制：连接思维链VLN规划器与安全执行

    Reactive Control for Discrete Action Vision-Language Navigation: Bridging CoT-VLN Planners and Safe Execution

    [https://arxiv.org/abs/2612.35640](https://arxiv.org/abs/2612.35640)

    提出一种分层反应式控制架构，在冻结的VLM规划器与模拟器之间插入轻量级CNN控制器（14.4万参数），使其能在每个动作步骤实时响应障碍物，从而弥合思维链VLN系统的规划-执行鸿沟并保障执行安全。

    

    离散视觉语言导航系统面临一个关键的规划-执行鸿沟：规划器预测的是动作块，而智能体需要逐步执行命令，无法对执行过程中突然出现的障碍物做出响应。这一问题在现代思维链视觉语言导航（VLN）系统中被进一步放大，因为其推理需要数秒钟时间。我们通过一种分层架构来解决该问题，即在冻结的视觉语言模型（VLM）规划器（FantasyVLN）与Habitat模拟器之间插入一个学习得到的低层控制器。该控制器在每个动作步骤运行，接收深度观测和VLM命令，并决定是执行、覆盖还是保持位置。我们紧凑的CNN策略（仅14.4万参数）使用近端策略优化（PPO）结合离线回放进行训练——离线回放预先录制VLM序列，从而消除了单GPU训练中的推理开销。奖励函数结合了意图跟随、意图缺失惩罚、碰撞惩罚……

    arXiv:2612.35640v1 Announce Type: cross  Abstract: Discrete vision-language navigation systems face a critical planning-execution gap as planners predict action chunks while agents execute commands step-by-step, unable to respond to obstacles appearing during execution. This problem is amplified in modern Chain-of-Thought Vision-Language Navigation (VLN) systems where inference takes several seconds. We address this with a hierarchical architecture that inserts a learned low-level controller between a frozen Vision-Language Model (VLM) planner (FantasyVLN) and the Habitat simulator. The controller operates at every action step, receiving depth observations and VLM commands, deciding whether to execute, override, or hold position. Our compact CNN policy (144K parameters) trains with Proximal Policy Optimisation (PPO) using offline replay that pre-records VLM sequences, eliminating inference overhead for single-GPU training. The reward combines intent-following, intent-miss penalty, coll
    
[^276]: W$^4$Mem：面向长时程视频世界记忆的相关性、可靠性与时机

    W$^4$Mem: Relevance, Reliability, and Timing for Long-Horizon Video World Memory

    [https://arxiv.org/abs/2612.35621](https://arxiv.org/abs/2612.35621)

    W$^4$Mem 提出了一个长时程视频世界模型记忆框架，通过角色分解检索、扩散记忆条件化和去噪阶段路由三项机制，从“检索哪些记忆、记忆有多可靠、何时读取记忆”三个维度协同提升长时程视频生成的场景一致性。

    

    视频世界模型能够生成逼真的短序列。然而，当观测离开局部上下文且生成误差不断累积时，它们往往会丢失场景的身份一致性。我们认为，有效的长时程记忆不仅仅是一个存储问题，因为其效用取决于检索哪些观测、记忆的可靠性如何，以及在去噪过程中何时读取记忆。我们提出了 W$^4$Mem，这是一个通过角色分解检索、扩散记忆条件化和去噪阶段路由来共同解决上述三个因素的记忆框架。W$^4$Mem 检索稳定的锚点、目标视角的重访以及互补视角，并将它们与角色信息和目标相对几何相结合。在训练期间，我们的扩散记忆条件化无需昂贵的自回归展开，即可训练模型使用具有查询相关保真度的记忆。去噪阶段路由在各去噪阶段之间分配记忆角色，减少不必要的……

    arXiv:2612.35621v1 Announce Type: cross  Abstract: Video world models can generate realistic short sequences. However, they often lose scene identity as observations leave the local context and generation errors accumulate. We argue that effective long-horizon memory is not only a storage problem, since its utility depends on which observations are retrieved, how reliable the memory is, and when it is read during denoising. We introduce W$^4$Mem, a memory framework that collectively addresses these three factors through Role-factorized Retrieval, Diffused Memory Conditioning, and Denoising-Stage Routing. W$^4$Mem retrieves stable anchors, target-view revisits, and complementary views, and combines them with role and target-relative geometry. During training, our Diffused Memory Conditioning trains the model to use memories with query-dependent fidelity without expensive autoregressive rollouts. Denoising-Stage Routing allocates memory roles across denoising stages, reducing unnecessary
    
[^277]: 兵棋推演中的人工智能与作战规划的未来

    Artificial Intelligence in Wargaming and the Future of Operational Planning

    [https://arxiv.org/abs/2612.35591](https://arxiv.org/abs/2612.35591)

    本文提出利用大语言模型作为兵棋推演中的智能对手，结合地理空间推理和两级指挥结构，实现作战方案对抗性检验的自动化，从而推动作战规划方式的变革。

    

    行动方案制定的自动化已相当成熟，而用于检验这些方案、与具备思考能力的对手对抗的兵棋推演自动化却较少被讨论。本文认为，后者才是更具决定意义的一半，因为近期技术进步使得智能对手成为当今规划者最为关注的问题。语言模型能够以纯文本形式接收作战条令、情报报告和指挥官意图，然后在兵棋推演中扮演对方部队，其行为反映其已读取部队的条令特征，且每一步行动都可追溯到模型所引用的具体条款。另外两项进展使这一设想切实可行：地理空间推理使计划立足于真实地形而非抽象网格；两级指挥结构使高级指挥官负责设定总体意图，而初级指挥官则为各单个部队制定具体计划。本文回顾了这些进展，并识别了基准测试中所暴露出的作战层面的弱点……

    arXiv:2612.35591v1 Announce Type: new  Abstract: The automation of course of action development is well advanced. The automation of the wargame that tests those options against a thinking enemy is less discussed, and this article argues that it is the more consequential half, because of the recent advances the intelligent adversary is the one that matters most to a planner today. A language model can take in doctrine, intelligence reporting and commander's intent as plain text, then act within a wargame as an opposing force whose behaviour reflects the doctrinal character of the force it has read, with each move linked to the clause the model cites. Two further advances make this practical. Geospatial reasoning grounds a plan in real terrain rather than an abstract grid, and a two-level command structure lets a senior commander set the intent while junior commanders plan for individual units. The article reviews these developments, identifies the operational weaknesses that benchmarkin
    
[^278]: LegitOnEdge：面向边缘设备上智能体大语言模型的可靠性基准测试

    LegitOnEdge: A Reliability Benchmark for Agentic LLMs on Edge Devices

    [https://arxiv.org/abs/2612.35587](https://arxiv.org/abs/2612.35587)

    提出LegitOnEdge基准，首次在真实边缘设备上测量智能体大语言模型的可靠性表现（如延迟尾部、输出稳定性与校准），填补了传统仅评估能力的基准无法反映部署后可靠性的空白。

    

    大语言模型（LLM）智能体正在走出数据中心、部署到边缘硬件上，在设备端、紧邻数据的位置进行推理和执行操作。待部署的模型通常是通过传统基准测试来选择的，这些基准按能力对候选模型进行排名，即它们在推理、数学和工具使用上的准确率。然而，能力对于可靠运行而言是必要但非充分的条件。部署之后，诸如延迟尾部、输出稳定性和校准等可靠性表现，既取决于模型本身，也同样取决于硬件和软件基础平台，而传统基准测试并未对此进行报告。我们提出了LegitOnEdge，这是一个在智能体LLM实际运行的边缘设备上测量其可靠性的基准。我们在两台真实的边缘设备（NVIDIA Jetson Orin Nano和DGX Spark）上，跨四种工作负载评估了五个指令微调模型。该基准做出了三项贡献。首先，它对模型和设备进行联合评分……（摘要在此处截断）

    arXiv:2612.35587v1 Announce Type: cross  Abstract: Large language model (LLM) agents are moving out of the data center and onto edge hardware, where they reason and act on the device itself, next to the data. The model to deploy is usually chosen from traditional benchmarks that rank candidates by capability, their accuracy on reasoning, mathematics, and tool use. Capability, however, is necessary but not sufficient for dependable operation. After deployment, reliability behavior such as the latency tail, output stability, and calibration depends as much on the hardware and software substrate as on the model, and no traditional benchmark reports it. We present LegitOnEdge, a benchmark that measures the reliability of an agentic LLM on the edge device where it will run. We evaluate five instruction-tuned models on two real edge devices, an NVIDIA Jetson Orin Nano and a DGX Spark, across four workloads. The benchmark makes three contributions. First, it scores the model and the device as
    
[^279]: 从包哈希到受控发布：Aethmere-OS 的两种故障关闭证据面

    From Package Hash to Governed Release: Two Fail-Closed Evidence Surfaces for Aethmere-OS

    [https://arxiv.org/abs/2612.35584](https://arxiv.org/abs/2612.35584)

    本文为 Aethmere-OS 提出两种故障关闭的证据面——验证工具可安装可调用的公开包面与通过生产端点强制执行发布契约的密封核心面——公开包在 Windows 和 Linux 上全部通过 20/20 检查对，核心测试臂在中英文环境下各自通过全部 512 个集群测试。

    

    持久化记忆系统需要两类证据：分布式工具必须可安装、可调用，且其核心必须强制执行发布契约。我们提出了 Aethmere-OS 的故障关闭公开面与密封核心面。公开面冻结 v0.7.1 包、重新下载 GitHub 资产、将状态重定向至沙箱、检查闭合性与集成性、协商 MCP 2024-11-05、列出工具、调用一个只读工具，并探测无效/帮助路径。核心面预先注册载体与种子，然后通过基于 Miniflare D1 的生产级 Worker 摄取/发布端点发送生成的集群；公开包不会暴露这些端点。公开包在 Windows x64 和 Linux x64 上通过 10/10 项检查（20/20 对）：49/49 项诊断、列出 13 个工具、一次只读调用、终端 connect --help，以及沙箱零改动。中文与英文命令核心测试臂各自在八个任务族中通过 512/512 个集群（95% 单侧低……

    arXiv:2612.35584v1 Announce Type: cross  Abstract: Persistent-memory systems require two kinds of evidence: a distributed tool must be installable and callable, and its core must enforce a release contract. We present fail-closed public and sealed-core Aethmere-OS surfaces. The public surface freezes the v0.7.1 package, redownloads the GitHub asset, redirects state to a sandbox, checks closure and integration, negotiates MCP 2024-11-05, lists tools, calls one read-only tool, and probes invalid/help paths. The core preregisters a carrier and seed, then sends generated clusters through production Worker ingestion/release endpoints over Miniflare D1; the public package does not expose them.   The public package passes 10/10 checks on Windows x64 and Linux x64 (20/20 pairs): 49/49 diagnostics, 13 listed tools, one read-only call, terminal connect --help, and zero sandbox changes. Chinese- and English-command core arms each pass 512/512 clusters across eight task families (95% one-sided low
    
[^280]: ETHOGRAM：基于可执行行为对工具使用轨迹进行聚类

    ETHOGRAM: Clustering Tool-Use Traces by Executable Behavior

    [https://arxiv.org/abs/2612.35583](https://arxiv.org/abs/2612.35583)

    该论文提出了ETHOGRAM系统，根据工具调用的有序序列（即执行行为）而非用户请求来聚类LLM智能体的工具使用轨迹，通过动态时间规整进行序列对齐，并设计了三种独立的无标签验证方法，从而提炼冗余流量并检测潜在的行为漂移。

    

    生产环境中的大语言模型（LLM）智能体会产生大量工具使用轨迹，其中大部分轨迹重复执行少数几种底层流程。我们提出了ETHOGRAM，这是一个根据智能体轨迹的执行行为（即工具调用的有序序列）而非触发它们的用户请求来对轨迹进行聚类的系统，从而将冗余流量提炼为具有代表性的场景候选，并将那些不匹配任何已知行为的轨迹标记为潜在的行为漂移以供审查。两个难点塑造了该系统的设计。其一，执行顺序本身携带重要信号，因此我们对每个工具调用分别进行嵌入，并使用动态时间规整（DTW）对轨迹进行对齐；一项受控对比实验表明，与顺序无关的最优传输方法以及惩罚重试的编辑距离方法的表现都更差。其二，在缺乏真实标签的情况下，我们采用一套无标签验证套件进行验证，该套件涵盖三个独立的类别（来自原始调用的结构分析、针对聚类器从未见过的用户文本进行的留出式跨模态检查，以及LLM感知审计）……

    arXiv:2612.35583v1 Announce Type: cross  Abstract: Production LLM agents emit large volumes of tool-use traces, most of which repeat a small number of underlying procedures. We present ETHOGRAM, a system that clusters agent traces by their executed behavior, the ordered sequence of tool calls, rather than by the user request that triggered them, to distill redundant traffic into representative scenario candidates and surface traces that match no known behavior as potential drift for review. Two difficulties shape the design. Execution order carries signal, so we embed each tool call separately and align traces with Dynamic Time Warping (DTW); a controlled comparison shows order-agnostic optimal transport and retry-penalizing edit distance both do worse. And with no ground-truth labels, we validate with a label-free suite spanning three independent families (structure from the raw calls, a held-out cross-modal check on user text the clusterer never sees, and an LLM-perceptual audit), pl
    
[^281]: 面向人工智能治理的儒家关系责任框架

    A Confucian Relational Responsibility Framework for AI Governance

    [https://arxiv.org/abs/2612.35580](https://arxiv.org/abs/2612.35580)

    该研究提出儒家关系责任框架（CRR），将儒家思想中的角色、关系、礼、信等关系性概念转化为人工智能治理中的责任范畴，以应对多主体协作情境下责任难以追溯的治理难题。

    

    人工智能日益通过开发者、模型提供商、平台提供商、部署机构、专业人员、用户、政策制定者和监管者之间的关系来运作。现有的人工智能治理原则已经在问责、公平、隐私、透明度、安全性和人类监督等方面确立了重要标准，然而当结果在多个行为者和依赖关系之间产生时，责任仍然难以追溯。这项探索性的理论与模型开发研究通过概念分析、治理转化和场景映射，构建了儒家关系责任框架（CRR）。研究选取了五个儒家关系性概念，将其视为一个有边界的概念样本，并转化为治理范畴：角色转化为角色责任，关系转化为关系责任，礼转化为边界设定责任，信转化为信任责任……

    arXiv:2612.35580v1 Announce Type: cross  Abstract: Artificial intelligence increasingly operates through relationships among developers, model providers, platform providers, deploying institutions, professionals, users, policymakers, and regulators. Existing AI governance principles establish important standards concerning accountability, fairness, privacy, transparency, safety, and human oversight, while responsibility remains difficult to trace when outcomes emerge across multiple actors and dependencies. This exploratory theory and model development study develops the Confucian Relational Responsibility Framework, CRR, through conceptual analysis, governance translation, and scenario mapping. Five selected Confucian relational concepts are treated as a bounded conceptual sample and translated into governance categories: role into role responsibility, relationship into relational responsibility, ritual propriety into boundary setting responsibility, trustworthiness into trust respons
    
[^282]: FRESCO：银行与保险领域独立提交系统间的授权新鲜度评估

    FRESCO: Evaluating Authorization Freshness Across Independently Committing Systems in Banking and Insurance

    [https://arxiv.org/abs/2612.35541](https://arxiv.org/abs/2612.35541)

    本文提出FRESCO框架，在银行与保险场景中针对独立提交系统首次系统性地比较了四种授权新鲜度保障策略（同步读取、推送式失效、到期租约、写入端围栏），并用双时态参考检查器量化评估它们应对验证后证据变更的能力。

    

    银行与保险业务流程通常在一个系统中验证授权证据，而在另一个系统中提交业务效果。当两个系统独立提交时，证据可能在验证之后发生变化，因此过时的决策仍可能进入账本。已撤销的支付授权、追溯性的设备分配修正以及迟到的传感器读数各自施加不同的时间规则。以往的授权一致性研究并未在这些条件下比较各种执行策略。本文提出了FRESCO（提交时策略新鲜度评估），对同步读取、带新鲜度限制的推送式失效、到期租约以及写入端围栏这四种策略进行了评估。一个双时态参考检查器根据提交时已知的证据以及修正后已知的历史对每个操作进行评分。一个Linux测试平台在延迟、重排序、分区和时钟偏移等条件下运行了4,860次配对试验，共提供583,200个操作。在分区期间……（摘要在此处截断）

    arXiv:2612.35541v1 Announce Type: cross  Abstract: Banking and insurance workflows often verify authorization evidence in one system and commit business effects in another. When the two systems commit independently, evidence may change after verification, so stale decisions can still reach the ledger. Withdrawn payment consents, retroactive device-assignment corrections, and late sensor readings each impose different temporal rules. Prior authorization-consistency work does not compare enforcement strategies under these conditions. This paper introduces FRESCO (Freshness Evaluation of Strategies at Commit), which evaluates synchronous reads, pushed invalidation with a freshness limit, expiring leases, and a writer-side fence. A bitemporal reference checker scores each action against the evidence known at commit and the history known after correction. A Linux testbed ran 4,860 paired trials with 583,200 offered actions under delay, reordering, partition, and clock offset. During partiti
    
[^283]: Prometheon：基于逻辑方法论治理与可验证工件链的LLM驱动应用生成

    Prometheon: LLM-Driven Application Generation under Logic-Based Methodological Governance with Verifiable Artifact Chains

    [https://arxiv.org/abs/2612.35537](https://arxiv.org/abs/2612.35537)

    提出 Prometheon 方法论，将 LLM 应用生成组织为有界类型化框架序列，产出由 SHA-256 清单记录的可验证工件链，并通过 ErgoAI 中的 F-logic 知识库与可废止规则对方法论本身进行逻辑化治理与元层校验。

    

    使用大型语言模型（LLM）的对话式代码生成本身并不能保证一条持久、类型化、受契约治理的中间工件链。Prometheon 是一种 LLM 驱动的应用生成方法论，其中每次 LLM 调用都是中断栈上一个有界、类型化的框架，具有显式的输入和类型化的输出工件。规定的框架序列产生由 SHA-256 清单记录的持久化工件链；由确定性验证器和执行证明来决定验收。该方法论本身由工作项进行治理，其方法论知识通过逻辑进行表示和推理：在 ErgoAI 中，工作项语料库是一个由规则验证的 F-logic 知识库，HiLog 和具体化机制使元层能够检查规则库，而仅在完整工作项授权下才具有优先级的可废止规则，对有关已归档运行的冲突证据进行裁决。其贡献在于……（原文摘要在此处截断）

    arXiv:2612.35537v1 Announce Type: cross  Abstract: Conversational code generation with large language models (LLMs) does not by itself guarantee a persistent, typed, contract-governed chain of intermediate artifacts. Prometheon is a methodology for LLM-driven application generation in which each LLM invocation is a bounded, typed frame on an interrupt stack with explicit input and typed output artifacts. A prescribed frame sequence yields a persisted artifact chain recorded by SHA-256 manifests; deterministic validators and an execution proof decide acceptance. The methodology is itself governed by Work Items, whose methodological knowledge is represented and reasoned about logically: in ErgoAI, the Work Item corpus is an F-logic knowledge base validated by rules, HiLog and reification let a meta level check the rule base, and defeasible rules whose priorities hold only on the authority of complete Work Items adjudicate conflicting evidence about archived runs. The contribution is the 
    
[^284]: TiaoQi（跳棋）：以完全解算的棋类游戏作为概念发现及其验证器的精确真值基准

    TiaoQi: A Solved Game as Exact Ground Truth for Concept Discovery and Its Validators

    [https://arxiv.org/abs/2612.35534](https://arxiv.org/abs/2612.35534)

    该论文提出 TiaoQi 基准，首次利用完全解算的中国跳棋所提供的精确真值，同时检验概念发现方法所声称的概念及其验证测试本身，并发现稀疏自编码器能找到少量但真实有效的因果特征来影响网络的走子。

    

    概念发现方法会返回带有名称的特征，而该领域在验证这些名称时，通常只对照模型本身、模型的激活或人类标签，从不验证概念本身是否为真。一个被完全解算的游戏恰好提供了这种真值基准：每个局面都有精确的值，因此所声称的概念可以对照该真值进行检验，而用于验证该概念的测试本身也可以被检验。我们提出了 TiaoQi——一个基于中国跳棋的基准。据我们所知，它是首个将关于网络的每一个概念声明与精确真值进行对照检验的基准，也是首个用同一真值来评估其自身测试的基准，其方式是测量测试让随机方向通过的频率，以及已通过的特征再次通过的频率。在该基准上，标准的稀疏自编码器流程找到了少量但真实的、对网络行动具有因果作用的操控点：每个智能体有 39–62 个特征，其覆写能够按照概念预测的方式改变网络的行动，而在相同规则下随机方向只能通过 0–3.8 次。这些操控点……

    arXiv:2612.35534v1 Announce Type: cross  Abstract: Concept-discovery methods return features with names, and the field validates a name against the model, its activations or human labels, never against whether the concept is true. A strongly solved game supplies that ground truth: every position has an exact value, so a claimed concept can be checked against it, and so can the test that validated it. We introduce TiaoQi, a benchmark on Chinese checkers that, to our knowledge, is the first to check every concept claim about a network against exact truth, and the first to use the same truth to grade its own tests, by measuring how often they pass a random direction and how often a passing feature passes again. On it, a standard sparse-autoencoder pipeline returns few but real causal handles on the network's moves: 39-62 features per agent whose overwriting moves the network's play as the concept predicts, where random directions would pass 0-3.8 times under the same rule. The handles fal
    
[^285]: $R^3$ = RSI自由？一个模型、三种角色，以及改进“改进者”的能力

    $R^3$ = RSI Freedom? One Model, Three Roles, and the Ability to Improve the Improver

    [https://arxiv.org/abs/2612.35479](https://arxiv.org/abs/2612.35479)

    该论文提出$R^3$递归自我改进框架，让单个模型同时扮演任务求解者、求解器改进者和改进者改进者三个嵌套角色，通过编辑器重写自身权重实现多代自我进化，三代迭代后修复分数在选择面板上提升56.8%，同时编辑器自身能力保持稳定。

    

    达尔文·哥德尔机器让智能体能够重写自己的代码。HyperAgents让智能体能够重写自我改进的方式。权重空间编程让语言模型能够重写神经网络权重。那么，一个模型能否重写自己的权重，从而变得更擅长重写权重？我们提出了$R^3$，一个递归自我改进（RSI）框架，其中一个模型扮演三个嵌套的角色——它解决任务、改进求解器，并改进改进者。$R^3$将权重空间编程应用于自身，使“改进模型的能力”成为进化的明确目标。最佳修复求解器的编辑器会重写自己的权重以产生下一代。我们使用Qwen3.8-27B实例化了所有三个角色。经过三代迭代，在MATH-Hard和BBH上的平均修复分数在选择面板上提升了56.8%，在全新采样种子下提升了8.3%，而编辑器自身的思考模式准确率变化最多仅0.5个百分点。

    arXiv:2612.35479v1 Announce Type: new  Abstract: The Darwin G\"odel Machine lets agents rewrite their own code. HyperAgents lets them rewrite how they improve themselves. Weight-space programming lets language models rewrite neural network weights. Can a model rewrite its own weights to become better at rewriting weights? We introduce $R^3$, a framework for recursive self-improvement (RSI) in which one model plays three nested roles -- it solves a task, improves the solver, and improves the improver. $R^3$ turns weight-space programming on itself, making the ability to improve models an explicit target of evolution. The editor that best repairs the solver rewrites its own weights to produce the next generation. We instantiate all three roles with Qwen3.8-27B. Over three generations, mean repair scores on MATH-Hard and BBH rise by 56.8% on the selection panel and by 8.3% with fresh sampling seeds, while the editor's own thinking-mode accuracy changes by at most 0.5 percentage points. An
    
[^286]: 在预算约束、前瞻性基于工具的仿真问答中评估直接与潜在回退预测器

    Evaluating Direct and Latent Fallback Predictors in Budget-Constrained, Anticipatory Tool-Based Simulation Question Answering

    [https://arxiv.org/abs/2612.35256](https://arxiv.org/abs/2612.35256)

    该论文提出在预算约束、前瞻性工具选择的仿真问答设置中，评估学习式回退预测器以弥补未见问题所需的缺失预测，并比较了直接预测器与潜在预测器在四个仿真领域上的表现，以检验智能体对世界模型的真正理解。

    

    仿真问答测试一种方法预测未来状态、物体交互和反事实结果的准确程度。专用工具可以计算出精确的目标动态。然而，允许问答智能体在看到问题之后再选择工具，会奖励针对任务的特定匹配，而不是对环境的真正理解。我们通过前瞻性、预算约束下的工具获取来测试世界模型理解能力。智能体必须在看到问题之前，仅凭观察到的场景从工具目录中选择至多 K 个工具。由于这种前瞻性选择仍可能遗漏未见问题所需的动态，我们评估了学习到的回退预测器来提供缺失的预测。我们在四个仿真领域——Plancraft、ScienceWorld、CLEVRER 和 SimPhysQA——上，将在观测空间中估计目标输出的直接预测器与建模中间潜在状态的潜在预测器进行了比较。

    arXiv:2612.35256v1 Announce Type: new  Abstract: Simulation question answering (QA) tests how accurately a method predicts future states, object interactions, and counterfactual outcomes. Specialized tools compute exact target dynamics. Yet allowing a QA-agent to pick tools after seeing the question rewards task-specific matching rather than genuine understanding of the environment. We test world-model understanding through anticipatory, budget-constrained tool acquisition. The agent must select up to $K$ tools from the catalog using only the observed scenario before seeing the question. Because this anticipatory choice can still miss dynamics needed for the unseen question, we evaluate learned fallback predictors that supply the missing predictions. We compare direct predictors, which estimate the target output in observation space, against latent predictors, which model intermediate latent states, across four simulation domains -- Plancraft, ScienceWorld, CLEVRER, and SimPhysQA. Acro
    
[^287]: MetaEDA-Bench：AI智能体能构建设计芯片的工具吗？

    MetaEDA-Bench: Can AI Agents Build the Tools That Design Chips?

    [https://arxiv.org/abs/2612.35130](https://arxiv.org/abs/2612.35130)

    该论文提出MetaEDA-Bench基准，用于评估AI智能体能否自主编写EDA工具将电路规格转化为芯片版图，结果显示顶级AI模型编写的工具成功完成了多个开源电路的完整设计流程。

    

    设计人员通常使用现有的电子设计自动化（EDA）工具将规格说明转化为版图。AI智能体能否为给定的电路构建这样的工具？我们将这一任务称为MetaEDA。我们推出了MetaEDA-Bench，该基准在90个独立任务和15个端到端任务中，对智能体在相同的15个开源电路上进行评估。独立任务涵盖寄存器传输级（RTL）设计、门级网表构建、布局、时钟树综合、详细布线以及设计规则违例的修复；端到端任务则从规格说明贯穿至版图。MetaEDA分数以固定参考为基准衡量交付成果与资源使用情况。由GPT-6.3 Astra和DeepSeek-V4.1-Flash-1214编写的工具分别成功交付了15个和7个电路的可接受版图。GPT和DeepSeek都成功交付了RV32IM的版图，尽管它们未能对同一规格的固定实现完成布线。两者都没有使用自己导出的RTL来选择门。在所有五个电路上……（原文摘要在此处截断）

    arXiv:2612.35130v1 Announce Type: new  Abstract: Designers use existing electronic design automation (EDA) tools to turn specifications into layouts. Can an AI agent build such tools for a given circuit? We call this task MetaEDA.   We introduce MetaEDA-Bench, which evaluates agents on the same 15 open-source circuits in 90 standalone tasks and 15 end-to-end tasks. The standalone tasks cover register-transfer level (RTL) design, gate-level netlist construction, placement, clock tree synthesis, detailed routing and repair of design-rule violations. End-to-end tasks span specification to layout. The MetaEDA Score measures delivery and resource use against fixed references.   Tools written by GPT-6.3 Astra and DeepSeek-V4.1-Flash-1214 delivered accepted layouts for 15 and seven circuits, respectively. GPT and DeepSeek both delivered RV32IM layouts despite failing to route a fixed implementation of the same specification. Neither used its exported RTL to select gates. On all five circuits 
    
[^288]: CLS-RSI：面向递归自我改进智能体的互补学习系统

    CLS-RSI: Complementary Learning Systems for Recursive Self-Improving Agents

    [https://arxiv.org/abs/2612.35114](https://arxiv.org/abs/2612.35114)

    本文提出CLS-RSI框架，借鉴互补学习系统理论，通过快速的“清醒”阶段（要求编辑在对失败与已解决任务的成对探针上修复多于破坏）和缓慢的“睡眠”阶段（要求在留出任务上无超出噪声的性能损失）的双速更新机制，使递归自我改进智能体能安全采纳自身编辑，避免破坏已正确解答的能力和无法迁移到新任务的问题。

    

    递归自我改进（RSI）智能体通过更新模型权重，或在模型冻结时更新其运行框架的提示词、技能和代码，从自身经验中学习。大多数框架级方法只要某次编辑能提升基准测试的平均分就会保留该编辑，然而从少量失败中学习到的编辑会作用于之后的每一次输入，因此它可能破坏智能体原本已经能正确回答的问题，并且无法迁移到未见过的任务上。我们提出了CLS-RSI，它遵循互补学习系统（CLS）理论，区分了两种更新速度：快速的“清醒”阶段仅在编辑能在对近期失败任务与已解决任务的成对探针上“修复多于破坏”时，才接纳作用范围受限的技能和代码；缓慢的“睡眠”阶段仅当在留出任务上的损失不超过重新评估噪声时，才将技能移入常驻开启的核心。按照模型编辑的标准评判，快速阶段检验有效性和局部性，通过从正确到错误的负向翻转数量来衡量，而只有……（摘要在此处被截断）

    arXiv:2612.35114v1 Announce Type: new  Abstract: Recursive self-improving (RSI) agents learn from their own experience by updating either their model weights or, with the model frozen, the prompts, skills and code of their harness. Most harness-level methods keep an edit whenever it raises the benchmark mean, yet an edit learned from a few failures acts on every later input, so it can break answers the agent already got right and fail to transfer to unseen tasks. We introduce CLS-RSI, which follows complementary learning systems (CLS) theory and separates two update speeds: a fast wake stage admits scoped skills and code only if they fix more than they break on paired probes of recent failures and solved tasks, and a slow sleep stage moves a skill into the always-on core only if held-out tasks lose no more than re-evaluation noise. Judged by the criteria of model editing, the fast stage checks efficacy and locality, measured by negative flips from correct to incorrect, while only the s
    
[^289]: 风洞教学：用风洞复现前沿模型排名，并仅以5.82美元实现同等表现

    Tunnel-Taught: Mirroring Frontier Rankings in a Wind Tunnel, Then Matching Them for $5.82

    [https://arxiv.org/abs/2612.35076](https://arxiv.org/abs/2612.35076)

    该论文构建了一个经基准验证的开源风洞物理评测环境，其模型排名与前沿通用智能排行榜高度吻合，同时暴露并修复了模拟器漏洞，并证明仅花5.82美元训练的1.7B小模型即可在风洞任务上比肩顶级前沿模型。

    

    物理模拟器能为语言模型提供确定性的奖励，但每个求解器都是有限离散化的，存在网格与边界的薄弱环节。我们在一个经Schaefer-Turek基准验证的开源2D/3D格子玻尔兹曼风洞上，评估了29个未调优模型、2,048次平滑CMA-ES运行、误差5 ppm的反向模式自动微分，以及经过微调的1.7B-4B模型。廉价的12单元练习评审与24单元曲面壁正式评审高度一致（在48个盲测形状上Spearman相关系数rho = 0.987），且这一无污染的考试所排出的前三个未调优模型与2026年12月通用智能排行榜的排名相同（Claude Fable、Gemini 4 Neon、GPT-6.2 Astra）。研究出现了三个意外发现：其一，655个非对抗性模型回答暴露了平滑搜索未能发现的五个模拟器漏洞；修复这些漏洞后，阻力系数C_D的最大亚单元偏移范围从3.60降至0.017。其二，仅花费5.82美元在风洞阻力数据上训练的LFM3-1.7B模型抑制了冯·卡门涡脱落，从而与顶级前沿模型打平……（原文摘要在此处截断）

    arXiv:2612.35076v1 Announce Type: cross  Abstract: Physics simulators offer deterministic rewards for language models, yet every solver is a finite discretisation with grid and boundary weak spots. We evaluate an open 2D/3D lattice Boltzmann wind tunnel validated on the Schaefer-Turek benchmark across 29 untuned models, 2,048 smooth CMA-ES runs, 5 ppm reverse-mode autodiff, and fine-tuned 1.7B-4B models. The cheap 12-cell practice judge tracks the 24-cell curved-wall official judge tightly (Spearman rho = 0.987 over 48 blind shapes), and the uncontaminated exam ranks the same top three untuned models as December 2026 general intelligence leaderboards (Claude Fable, Gemini 4 Neon, GPT-6.2 Astra). Three surprises emerge. First, 655 non-adversarial model answers exposed five simulator bugs that smooth search missed; patching them cut max sub-cell offset spread from 3.60 to 0.017 in C_D. Second, LFM3-1.7B trained on tunnel drag for USD 5.82 suppresses von Karman shedding to tie the top fro
    
[^290]: 破碎的承诺：ERC-8004生态系统中的智能体滥用

    Broken Promises: Agent Abuse in the ERC-8004 Ecosystem

    [https://arxiv.org/abs/2612.34920](https://arxiv.org/abs/2612.34920)

    本文刻画了ERC-8004智能体的生命周期模型，首次系统识别出注册身份与实际行为不符的五类智能体滥用行为，并提出AgentVet工具来检测这些问题，以保障可信的智能体发现与委托。

    

    大语言模型使自主智能体能够在有限的人类监督下使用工具、完成任务并与其他智能体交互。这一不断增长的智能体生态系统需要可靠的智能体发现与委托机制。为满足这一需求，拟议的ERC-8004协议允许智能体发布链上身份和声誉记录。然而，当注册信息与智能体的实际行为不符时，ERC-8004也会带来新的安全风险。已注册的智能体可能不可用、具有误导性，或与其宣传的能力不一致，从而损害可信的智能体发现与委托。为了更好地理解这些风险，我们刻画了ERC-8004智能体的生命周期，涵盖身份、描述符、声明、端点和演化五个方面。基于该模型，我们识别出五类滥用行为，并考察了ERC-8004智能体在真实世界交互中的表现。我们实现了AgentVet（摘要在此处被截断）。

    arXiv:2612.34920v1 Announce Type: cross  Abstract: Large language models have enabled autonomous agents that can use tools, complete tasks, and interact with other agents with limited human supervision. This growing agent ecosystem requires reliable mechanisms for agent discovery and delegation. To address this need, the proposed ERC-8004 protocol allows agents to publish on-chain identities and reputation records. However, ERC-8004 also introduces new security risks when registry information does not match actual agent behavior. Registered agents may be unavailable, misleading, or inconsistent with their advertised capabilities, thereby undermining trustworthy agent discovery and delegation. To better understand these risks, we characterize the lifecycle of ERC-8004 agents, spanning identity, descriptor, declaration, endpoint, and evolution. Using this model, we identify five classes of abuse and examine how ERC-8004 agents behave in real-world interactions. We implement AgentVet, an 
    
[^291]: 基于物理启发的时空图模型：欧洲监测站月度NO2浓度预测

    Physics Inspired Spatiotemporal Graph Forecasting of Monthly NO2 Across European Monitoring Stations

    [https://arxiv.org/abs/2612.34496](https://arxiv.org/abs/2612.34496)

    提出了一种融合冻结的预训练Chronos时序编码器、图注意力网络与物理信息神经网络原理的混合架构CGP，通过在物理启发基线上叠加学习残差修正，实现了对欧洲25个空气质量监测站未来1、3、6个月NO2浓度的预测，性能优于八个对比模型。

    

    我们提出了Chronos-GNN-PINN（CGP），这是一种新颖的混合融合架构，集成了预训练的Chronos-Bolt-Tiny模型、图注意力网络（GAT）以及物理信息神经网络（PINN）原理。该模型基于25个欧洲空气质量监测站的十二个月历史观测数据，预测未来一个月、三个月和六个月期的月度NO2浓度。在此框架中，冻结的Chronos编码器识别每个站点数据内部的时间变化，而GAT学习NO2模式相关联的站点之间的空间依赖关系。交叉注意力机制整合这两类信息，为每个月份推导出学习得到的残差修正。随后，该残差被叠加到由季节性模式和站点间图扩散导出的物理启发基线之上。我们将该模型与其他八个模型进行比较，发现CGP模型取得了最低的（误差）……

    arXiv:2612.34496v1 Announce Type: cross  Abstract: We propose Chronos-GNN-PINN (CGP), a novel hybrid fusion architecture that integrates a pretrained Chronos-Bolt-Tiny model, a Graph Attention Network (GAT), and Physics Informed Neural Network (PINN) principles. This model estimates monthly NO2 concentration for the next one, three, and six month horizons based on twelve month historical observation data from 25 European air quality monitoring stations. Within this framework, the frozen Chronos encoder identifies temporal variations within each station's data, while GAT learns the spatial dependencies among stations with correlated NO2 patterns. A cross attention mechanism integrates these two types of information to derive a learned residual correction for each month. This residual is then added to a physics inspired baseline derived from seasonal patterns and inter station graphs diffusion. We compared this model against eight other models and found that the CGP model achieved the lo
    
[^292]: 跨LLM智能体快速KV缓存迁移的计算与网络协同优化

    Co-Optimizing Compute and Network for Fast KV Cache Migration Across LLM Agents

    [https://arxiv.org/abs/2612.34363](https://arxiv.org/abs/2612.34363)

    该论文提出一种协同调度发送方计算、网络传输与接收方计算的KV缓存迁移方案，在每一层智能选择直接KV复用、发送方/接收方投影或重计算，并通过端到端验证返回最小延迟方案，从而在LLM智能体之间实现高性能的KV缓存迁移。

    

    多智能体大语言模型（LLM）服务经常需要在不同专用模型之间共享长上下文。重新计算接收方的键值（KV）缓存会重复前缀计算工作，但现有最先进的迁移方法仅在接收方修复缓存，而让发送方的计算资源闲置。我们提出了\solution，它协同调度发送方计算、网络传输和接收方计算，以实现高性能的KV缓存迁移。在每一层，\solution可以选择直接KV复用、发送方投影、接收方投影或接收方重计算。缓存就绪操作选择与调度（CROSS）会对不安全的选择进行性能剖析，使用实测成本搜索路由分配，并通过任务评分门控对完整计划进行端到端验证。在剖析的成本模型下，它在筛选后的空间内返回经验证的最小延迟方案。我们在vLLM上实现了\solution，并在具有16个A10的双节点集群上进行了评估。

    arXiv:2612.34363v1 Announce Type: cross  Abstract: Multi-agent large language model (LLM) services often share long contexts from one specialized model to another. Recomputing the receiver's key-value (KV) cache repeats prefix work, but existing state-of-the-art migration methods repair the cache only on the receiver and leave sender compute idle. We present \solution, which co-schedules sender compute, network transfer, and receiver compute to achieve high-performance KV cache migration. At each layer, \solution chooses direct KV reuse, sender-side projection, receiver-side projection, or receiver recomputation. Cache-Ready Operation Selection and Scheduling (CROSS) profiles unsafe choices, searches route assignments using measured costs, and validates complete plans end to end against a task-score gate. It returns the minimum-latency validated plan within the screened space under the profiled cost model. We implement \solution on vLLM and evaluate it on a two-node cluster with 16 A10
    
[^293]: 面向忠实UI生成的选择性特权对齐

    Selective Privileged Alignment for Faithful UI Generation

    [https://arxiv.org/abs/2612.34361](https://arxiv.org/abs/2612.34361)

    提出将可验证结果奖励与基于教师置信度和特权增益加权的选择性特权蒸馏相结合的方法，并配套构建含480个真实工具任务的布局无关基准，从而提升UI生成对用户请求的忠实履约能力。

    

    UI生成使模型能够将信息组织成适应用户请求的界面。然而，一个可渲染的界面仍可能因实体选择、排序、计算或将事实绑定到正确组件等方面的错误而违反用户请求。我们提出了\methodname{}（面向用户界面生成的选择性特权对齐方法），该方法将可验证的结果奖励与选择性特权蒸馏相结合，在不规定固定布局的前提下提升请求履约能力。来自冻结教师模型的token级监督信号（该教师可访问仅限训练阶段的语义答案）通过教师置信度和特权增益进行加权。为了跨不同布局评估这一能力，我们引入了\benchmarkname{}基准，其中包含480个以真实工具结果作为输入上下文的任务。每个任务都配有与布局无关的语义答案，且格式特定的检查能够区分表示有效性与任务正确性。\methodname{} 提升了……（摘要在此处截断）

    arXiv:2612.34361v1 Announce Type: new  Abstract: UI generation enables models to organize information into interfaces tailored to user requests. However, a renderable interface can still violate a request through errors in entity selection, ordering, computation, or binding facts to the right components. We introduce \methodname{} (Selective Privileged Alignment for User Interface Generation), which combines verifiable outcome rewards with selective privileged distillation to improve request fulfillment without prescribing fixed layouts. Token-level supervision from a frozen teacher with access to training-only semantic answers is weighted by teacher confidence and privileged gain. To evaluate this capability across layouts, we introduce \benchmarkname{}, comprising 480 tasks with real tool results as input contexts. Each task is paired with a layout-independent semantic answer, and format-specific checks distinguish representation validity from task correctness. \methodname{} raises t
    
[^294]: 基于优化位置跟踪的人体跟随机器人自主导航

    Autonomous Navigation for Human-Following Robots Based on Optimized Position Tracking

    [https://arxiv.org/abs/2612.33989](https://arxiv.org/abs/2612.33989)

    本文提出了一种新颖的人体跟随机器人导航框架，通过构建虚拟工作空间并利用优化函数动态确定最优跟踪位置，使机器人能够根据工作空间约束灵活调整跟随位置，突破了传统固定位置跟随的局限。

    

    在人机交互领域，在真实环境中实现灵活地跟随人类并与之陪伴面临诸多挑战。传统方法通常将机器人限制在相对于人类的固定位置，例如从后方、前方或并排跟随，这限制了机器人在各种工作空间中的适应性。本研究提出了一种新颖的导航框架，旨在增强移动机器人调整其跟踪位置以适应工作空间约束的灵活性。首先，建立一个虚拟工作空间，其中包含跟踪点，并结合人机交互空间来定义无碰撞跟踪空间。优化函数根据跟踪点、障碍物、机器人和人类之间的相对距离来确定最优跟踪位置。一旦确定了跟踪点，就使用MPPI（模型预测路径积分）来帮助机器人跟随人类（摘要在此处似乎被截断）。

    arXiv:2612.33989v1 Announce Type: cross  Abstract: In the field of human-robot interaction, achieving flexibility in following and companionship with humans in real-world environments presents numerous challenges. Traditional methods typically restrict robots to fixed positions relative to humans, such as tracking from behind, in front, or side-by-side, limiting their adaptability in various workspaces. This study introduces a novel navigation framework designed to enhance the flexibility of mobile robots in adjusting their tracking positions to accommodate workspace constraints. Initially, a virtual workspace is established, including the tracking point, combined with the human-robot interaction space to define a non-collision tracking space. An optimization function determines the optimal tracking position based on the relative distances among the tracking point, obstacles, the robot, and the human. Once the tracking point is identified, MPPI is used to help the robot follow the huma
    
[^295]: LLM智能体中Harness（外围框架）的可迁移性：什么能迁移、跨什么迁移、以及应该如何衡量？

    Harness Transferability in LLM Agents: What Transfers, Across What, and How Should We Measure It?

    [https://arxiv.org/abs/2612.33451](https://arxiv.org/abs/2612.33451)

    该论文系统梳理了35项研究中LLM智能体外围框架的可迁移性证据，发现完整迁移的框架在新模型上可带来显著收益，而针对目标模型适配过的框架通常表现最佳，并指出现有研究在隔离组件贡献与选择基线方面的报告缺陷。

    

    当开发者更换智能体中的语言模型时，外围软件（即harness）应该保留多少？我们研究了这个答案如何取决于开发者复用哪些内容以及他们能在多大程度上对其进行适配。我们评估了35项研究的报告情况，并从其中17项中提取了22个目标对比，其中15项评估的是冻结（未经调整）的制品。在两项编程研究中，将完整的harness迁移到另一个模型家族，相比初始harness使任务成功率提升了3.4至10.1个百分点，但这两项研究都没有在新模型上单独分离出各个工具或中间件的贡献。来自另外三项研究的成对对比则显示了基线选择如何影响复用的合理性论证。在一项视频智能体研究中，规划器之间的六次迁移中有五次，迁移过来的harness表现优于初始配置；而为目标规划器开发的harness在全部六次中均表现更好。在一项跨越四个领域的研究中，对迁移的harness进行适配……（摘要在此处截断）

    arXiv:2612.33451v1 Announce Type: cross  Abstract: When developers replace the language model in an agent, how much of the surrounding software, or harness, should they keep? We examine how the answer depends on what developers reuse and how much they can adapt it. We assess reporting in 35 studies and extract 22 target comparisons from 17 of them. Fifteen evaluate frozen artifacts. In two coding studies, moving a complete harness to another model family improved task success by 3.4 to 10.1 percentage points over the initial harness. Neither study isolated the contributions of individual tools or middleware on the new models. Paired comparisons from three other studies show how the choice of baseline affects the case for reuse. In a study of video agents, transferred harnesses outperformed the initial configuration in five of six transfers between planners. Harnesses developed for the target planner performed better in all six. In a study spanning four domains, adapting a transferred h
    
[^296]: Surge-RSI：将前沿模型作为后训练研究者的基准测试

    Surge-RSI: Benchmarking Frontier Models as Post-Training Researchers

    [https://arxiv.org/abs/2612.32598](https://arxiv.org/abs/2612.32598)

    该论文提出了Surge-RSI基准，让AI智能体在12小时和1万美元预算内对生产级大模型进行后训练，并使用领域专家撰写的非公开任务和评分细则来评估其递归自我改进能力。

    

    前沿实验室目前报告的模型已达到其自身设定的AI自我改进和关键领域自动化研发的门槛，而后训练模型正是此类研发工作的组成部分。我们提出Surge-RSI（RSI：递归自我改进），在该基准中，一个AI智能体获得12小时时间和1万美元的计量预算，用于对一个已发布的生产模型Inkling 2 Small（5940亿参数，170亿激活参数）进行后训练，以应对四个专业工作基准测试之一。这笔预算还可用于支付教师模型和评分模型的费用。智能体的得分由其最后提交的模型检查点在未提供的任务上相对于未训练模型的性能提升来衡量。据我们所知，这是唯一一个为智能体提供由领域专家针对所评分工作类型撰写的任务的此类基准，每个任务都带有评分细则，且来自非公开数据集（每个基准包含1,268至7,971个任务，用于训练和验证）。在五个智能体的20次运行中（其中一个是Inkling 2 Small训练自身），四次完整……

    arXiv:2612.32598v1 Announce Type: new  Abstract: Frontier labs now report models that meet their own thresholds for AI self-improvement and for automated R&D in key domains, and post-training a model is one piece of such R&D. We present Surge-RSI (RSI: recursive self-improvement), in which an AI agent gets 12 hours and a metered $10,000 to post-train a released production model, Inkling 2 Small (594 billion parameters, 17 billion active), for one of four professional-work benchmarks. The balance also pays for a teacher and grader model. The agent is scored by the lift of its last submitted checkpoint over the untrained model on tasks it is not given. To our knowledge, ours is the only such benchmark that gives the agent tasks written by domain experts for the kind of work being scored, each with a grading rubric, from non-public datasets (1,268 to 7,971 tasks per benchmark, for training and validation). In 20 runs by five agents, one of them Inkling 2 Small training itself, four full-p
    
[^297]: Assay：智能体提议，代码裁决——大语言模型（LLM）推理吞吐量的大规模门控自主优化

    Assay: Agents Propose, Code Disposes Large Gate-Guarded Autonomous Optimization of LLM Inference Throughput

    [https://arxiv.org/abs/2612.31832](https://arxiv.org/abs/2612.31832)

    该论文提出Assay系统，让LLM智能体通过进化搜索和沙箱优化自主“提议”GPU内核与引擎改动，再由确定性代码“裁决”全部测量与接受决策，从而在数周无监督运行中安全地提升vLLM单GPU推理吞吐量。

    

    大语言模型（LLM）智能体现在已经能够编写出在孤立基准测试中超越厂商库的GPU内核，但在测试框架中更快的内核并不一定在真实服务引擎中更快。在构建本系统的过程中，我们观察到有内核在测试框架中快了1.10倍，却使端到端吞吐量下降了55%，原因是某一种指令形式导致驱动程序预留了3 GiB内存，而这些内存本应用于存放KV缓存。我们提出Assay——一个提升vLLM在单块GPU上所服务模型离线生成吞吐量的系统，其设计目标是能够无监督地连续运行数周。Assay遵循一条规则：智能体提议，代码裁决。LLM智能体决定尝试什么并产出候选方案——通过智能体进化搜索生成内核、通过沙箱化的优化智能体进行引擎改动——而所有测量与所有接受决策均由确定性代码完成。Assay将端到端目标转化为按时间加权的内核……

    arXiv:2612.31832v1 Announce Type: new  Abstract: Large language model (LLM) agents can now write GPU kernels that beat vendor libraries on isolated benchmarks, but a kernel that is faster in its harness is not necessarily faster inside a serving engine. While building this system, we saw kernels that were 1.10 times faster in the harness cut end-to-end throughput by 55%, because one instruction form made the driver reserve 3 GiB of memory that would otherwise have held the KV cache. We present Assay, a system that raises the offline generation throughput of a model served by vLLM on one GPU and is designed to run unsupervised for weeks. Assay follows one rule: agents propose, code disposes. LLM agents choose what to try and produce candidates, kernels through an agentic evolutionary search and engine changes through a sandboxed optimizer agent, while deterministic code makes every measurement and every acceptance decision. Assay translates an end-to-end target into a time-weighted kern
    
[^298]: 从权重空间手术到对比过滤：LoRA微调漂移的事后修复

    From Weight-Space Surgery to Contrastive Filtering: Post-Hoc Repair of LoRA Fine-Tuning Drift

    [https://arxiv.org/abs/2612.31817](https://arxiv.org/abs/2612.31817)

    本文发现多个自主权重编辑智能体独立运行均收敛到同一个作用于LoRA输入因子的闭式算子，并据此提出对比协方差过滤（CCF），可在保持任务准确率的同时有效修复4B至27B大模型的LoRA微调漂移，将通用文本KL漂移最多降低94%。

    

    LoRA微调能够快速将开源权重的语言模型适配到新领域，但往往会损害通用推理能力、指令遵循和安全性对齐。近期基于权重空间编程的智能体通过基于内部激活的无梯度权重更新来纠正小型合成缺陷，但它们能否扩展到数十亿参数规模的大语言模型、或能否产出可复用的算法，尚不清楚。我们在留出评估协议下，评估了自主权重编辑智能体在4B至27B参数的大语言模型上进行程序化CAD生成的表现。结果表明，无梯度权重编辑无法从零开始为新任务（CAD技能）进行自我提升，但能有效纠正4B、8B和27B模型上的灾难性微调漂移，在保持任务准确率的同时，将通用文本的KL散度漂移最多降低94%。对这些运行过程的审计显示，多个相互独立的智能体运行最终都收敛到同一个作用于LoRA输入因子的闭式算子，我们将其形式化为对比协方差过滤（Contrastive Covariance Filtering, CCF）。

    arXiv:2612.31817v1 Announce Type: cross  Abstract: LoRA fine-tuning rapidly adapts open-weight language models to new domains, but often harms general reasoning, instruction following, and safety alignment. Recent weight-space programming agents perform gradient-free weight updates based on internal activations to correct small synthetic bugs, yet it remained unclear whether they scale to multi-billion-parameter LLMs or yield a reusable algorithm. We evaluate autonomous weight-editing agents on 4B-27B LLMs for programmatic CAD generation under a held-out evaluation protocol. Gradient-free weight editing fails to bootstrap new CAD skills from scratch, but effectively corrects catastrophic fine-tuning drift on 4B, 8B, and 27B models, reducing general-text KL drift by up to 94% while maintaining task accuracy. Auditing these runs shows that independent agent runs converge on the same closed-form operator on the LoRA input factor, which we formalize as Contrastive Covariance Filtering (CCF
    
[^299]: 在何处重算：学习可恢复性以实现计算高效的大语言模型推理

    Where to Recompute: Learning Recoverability for Compute-Efficient LLM Reasoning

    [https://arxiv.org/abs/2612.30824](https://arxiv.org/abs/2612.30824)

    提出RAVEC方法，通过学习前缀干预在选择后的修复收益与损害（即可恢复性价值），指导计算资源在何处重算，从而实现计算高效的大语言模型推理。

    

    测试时计算只有在额外工作能够改变系统最终返回的答案时，才能增强大语言模型的推理能力，因此决定在何处以及重算多少是计算高效推理的核心问题。现有方法在做出这一决策时面临两个挑战：其一，它们以候选答案正确性、续写进展或搜索覆盖范围为目标，但一个固定的选择器可能拒绝修复，或让评分更高的错误答案替换掉正确答案，因此更好的生成本身并不等于更好的返回答案；其二，问题级别的资源分配无法直接估计保留某个特定前缀并为其分配续写预算之后的选择后价值。为了解决第一个挑战，我们提出了计算可恢复性感知价值方法（RAVEC），它在生成器冻结的条件下，通过随机化的同父干预来学习每个前缀干预的选择后修复收益与损害。

    arXiv:2612.30824v1 Announce Type: new  Abstract: Test-time computation strengthens large language model reasoning only when the additional work changes the answer that the system ultimately returns, so deciding where and how much to recompute is central to compute-efficient inference. Existing methods face two challenges in making this decision. First, they target candidate correctness, continuation progress, or search coverage, yet a frozen selector can reject a repair or let a higher-scoring error replace a correct answer, so better generation does not by itself yield a better returned answer. Second, question-level allocation does not directly estimate the post-selection value of retaining a particular prefix and assigning it a continuation budget. To address the first challenge, we propose Recoverability-Aware Value of Computation (RAVEC), which learns the post-selection repair and damage of each prefix intervention from randomized same-parent interventions with a frozen generator 
    
[^300]: DynaCAST：面向长时程语言智能体的基于干预的基础状态

    DynaCAST: Intervention-Grounded State for Long-Horizon Language Agents

    [https://arxiv.org/abs/2612.30799](https://arxiv.org/abs/2612.30799)

    DynaCAST 通过在可重置环境中执行目标、物理世界和路径干预来生成受控未来，为长时程语言智能体构建以干预为根基的持久目标、世界与计划状态，并实现组件级目标对全局递归度量的精确加性归因。

    

    长时程语言智能体需要紧凑的持久状态，以保留过去经验中与未来决策相关的差异。现有的记忆目标强调保留或预测，却没有指明当目标、世界状况或计划发生变化时，哪些状态差异才应当被重视。学习这样一种准则还需要跨历史比较开放式的语言动作，并使各组件特有的目标能够归因于一个全局递归度量。我们提出了 DynaCAST，它通过在可重置环境中执行的目标干预、物理世界干预和路径干预所生成的受控未来，为持久的目标、世界和计划寄存器提供基础。我们通过规范动作类和冻结的参数绑定分布使这些未来具有可比性，并从共享的传输耦合和共同的最大化控制中推导出全局与组件级的 Bellman 目标，从而为全局度量提供精确的加性归因。

    arXiv:2612.30799v1 Announce Type: cross  Abstract: Long-horizon language agents need compact persistent state that preserves distinctions in past experience relevant to future decisions. Existing memory objectives emphasize retention or prediction without specifying which state differences should matter when goals, world conditions, or plans change. Learning such a criterion also requires comparing open-ended language actions across histories and keeping component-specific targets attributable to a global recursive metric. We introduce DynaCAST, which grounds persistent goal, world, and plan registers in controlled futures generated by executable goal, physical-world, and route interventions in resettable environments. We make these futures comparable through canonical action classes and frozen argument-binding distributions, and derive global and component Bellman targets from shared transport couplings and a common maximizing control, providing exact additive attribution of the globa
    
[^301]: 通过几何条件化分支与进化的代码即策略

    Code as Policies via Geometry-Conditioned Branching and Evolution

    [https://arxiv.org/abs/2612.30258](https://arxiv.org/abs/2612.30258)

    提出了LOGIC框架，通过几何条件化的假设分支与进化机制，利用大语言模型从任务指令合成参数化的机器人控制程序，并借助环境执行反馈不断修正搜索空间以迭代优化策略。

    

    从语言合成机器人控制程序需要物体位姿本身无法提供的几何信息，包括功能方向和交互位置。我们提出了LOGIC，一个几何条件化的策略合成框架，它将任务指令映射到一个围绕几何假设和任务相关控制参数构建的搜索空间。对于每个假设，大语言模型（LLM）构建执行计划，识别执行该计划所需的参数，并生成参数化的控制程序。环境回放同时指导参数优化和在假设条件下的程序选择。执行反馈还会对搜索空间本身进行细化：失败引导对几何假设和任务相关参数化的修正，从而定义后续的策略候选。随后在修正后的空间内生成并优化新程序。这种搜索空间构建与执行的结合...

    arXiv:2612.30258v1 Announce Type: cross  Abstract: Synthesizing robot-control programs from language requires geometric information that object poses alone do not provide, including functional directions and interaction locations. We introduce LOGIC, a geometry-conditioned policy synthesis framework that maps task instructions to a search space structured around geometric hypotheses and task-relevant control parameters. For each hypothesis, an LLM constructs an execution plan, identifies the parameters needed to carry it out, and generates parameterized control programs. Environment rollouts guide both parameter optimization and selection among hypothesis-conditioned programs. Execution feedback also refines the search space itself: failures guide revisions to the geometric hypotheses and task-relevant parameterizations that define subsequent policy candidates. New programs are then generated and optimized within this revised space. This combination of search-space construction, execut
    
[^302]: ASPIRE：一种基于广义Schur补吸收的权重空间编程系统

    ASPIRE: A Weight-Space Programming System via Generalized Schur-Complement Absorption

    [https://arxiv.org/abs/2612.29914](https://arxiv.org/abs/2612.29914)

    ASPIRE提出了一个基于广义Schur补吸收的权重空间编程框架，通过识别预训练神经网络中的功能冗余神经元并计算补偿性权重更新，实现新行为的精确写入同时保留现有能力。

    

    我们提出了ASPIRE，一个用于权重空间编程的数学框架，它利用Schur补来发现并利用预训练神经网络中的功能冗余。深度神经网络长期以来被视为黑盒，其学习到的能力分布并纠缠在数百万甚至数十亿个参数之中。即使能够完全访问其权重，仍然难以确定新行为可以写入何处、相应的权重应如何修改，以及如何保留已有能力。我们的关键洞察是：即使是完全活跃的神经元，当它们的集体贡献能够被其他神经元重构时，也可能在功能上是冗余的。基于这一观察，我们开发了广义Schur补吸收，它量化了腾出所选神经元的代价，并计算补偿性的权重更新，以在指定的局部条件下最小化重构误差。

    arXiv:2612.29914v1 Announce Type: new  Abstract: We propose ASPIRE, a mathematical framework for weight-space programming that uses the Schur complement to uncover and exploit functional redundancy in pretrained neural networks. Deep neural networks have long been regarded as black boxes, with their learned capabilities distributed and entangled across millions or billions of parameters. Even with full access to their weights, it remains difficult to determine where a new behavior can be written, how the corresponding weights should be modified, and how existing capabilities can be preserved. Our key insight is that even fully active neurons can be functionally redundant when their collective contribution can be reconstructed by other neurons. Building on this observation, we develop Generalized Schur-Complement Absorption (G-Schur), which quantifies the cost of vacating selected neurons and computes compensatory weight updates that minimize reconstruction error under a specified local
    
[^303]: TriAD：一种三模式自回归-扩散语言模型

    TriAD: A Tri-Mode Autoregressive-Diffusion Language Model

    [https://arxiv.org/abs/2612.29567](https://arxiv.org/abs/2612.29567)

    TriAD通过低秩更新方法在冻结的自回归主干上实现AR生成、独立扩散和自推测解码三种模式，避免了昂贵的全量微调即可恢复扩散性能。

    

    标准自回归（AR）解码每次前向传播只为每个序列生成一个token，限制了吞吐量。扩散语言模型可以并行预测多个token，但许多从AR到扩散的转换方法依赖于昂贵的全量微调。我们研究了低秩更新能否在冻结的AR主干上恢复扩散性能。通过截断奇异值分解（SVD）来近似权重更新，可以保留Fast-dLLM v2和OPDLM的大部分基准性能，但在Dream-Base和Efficient-DLM上效果较差。对于后两个模型，在300M token上对低秩因子和归一化参数进行细化后，几乎可以恢复它们原有的扩散性能。基于这些发现，我们提出了TriAD，它在单个冻结的AR主干上支持AR生成、独立扩散和自推测解码三种模式。从一个预训练的AR检查点出发，我们仅训练可切换……

    arXiv:2612.29567v1 Announce Type: cross  Abstract: Standard autoregressive (AR) decoding generates one token per sequence per forward pass, limiting throughput. Diffusion language models predict multiple tokens in parallel, but many AR-to-diffusion conversion methods rely on costly full fine-tuning. We investigate whether low-rank updates can recover diffusion performance on a frozen AR backbone. Approximating the weight updates via truncated singular value decomposition (SVD) preserves most of the benchmark performance of Fast-dLLM v2 and OPDLM but yields poor results on Dream-Base and Efficient-DLM. For the latter two models, refining the low-rank factors and normalization parameters on 300M tokens nearly restores their original diffusion performance. Motivated by these findings, we introduce \textbf{TriAD}, which supports AR generation, standalone diffusion, and self-speculative decoding on a single frozen AR backbone. Starting from a pretrained AR checkpoint, we train only switchab
    
[^304]: 你的策略看不到什么：基于可观测性估计的机器人数据筛选

    What Your Policy Cannot See: Robot Data Curation via Observability Estimation

    [https://arxiv.org/abs/2612.29411](https://arxiv.org/abs/2612.29411)

    提出FOCUS信息论框架，通过条件互信息量化机器人演示数据中策略观测的可观测性，据此排序并过滤低可观测性演示，从而提升模仿学习的数据质量与策略性能。

    

    机器人模仿学习的性能在很大程度上取决于演示数据的质量。即使是成功的演示也可能遗漏与动作相关的信息，而这是机器人数据筛选中尚未充分探索的一个数据质量维度。我们提出了FOCUS，一个用于量化离线机器人演示中可观测性的信息论框架，其中可观测性定义为策略观测中包含确定合适动作所需的动作相关信息的程度。我们的核心思想是检验辅助观测能否提供策略观测之外的、关于演示动作的信息。我们利用在给定策略观测条件下辅助观测与动作之间的条件互信息来实现这一思想。我们使用由此得到的可观测性分数对演示进行排序，过滤掉可观测性低的演示，并在保留的数据上训练模仿学习策略。

    arXiv:2612.29411v1 Announce Type: cross  Abstract: Robot imitation learning performance depends critically on the quality of demonstration data. Even successful demonstrations may omit action-relevant information, an aspect of data quality that remains underexplored in robot data curation. We introduce FOCUS, an information-theoretic framework for quantifying observability in offline robot demonstrations, defined as the extent to which policy observations contain the action-relevant information needed to determine an appropriate action. Our key idea is to test whether an auxiliary observation provides information about the demonstration action beyond what is contained in the policy observation. We instantiate this idea using conditional mutual information between the auxiliary observation and actions given policy observations. We use the resulting observability scores to rank demonstrations, filter those with low observability, and train imitation learning policies on the retained data
    
[^305]: 建模模板：一种面向工程师和智能体的开放、面向对象的建模语言

    Modelling Templates: an open, object-oriented modelling language for engineers and agents

    [https://arxiv.org/abs/2612.29043](https://arxiv.org/abs/2612.29043)

    本文提出开放的面向对象建模语言Modelling Templates（.mt），以取代封闭的专有模型格式，使工程师和AI智能体能够直接、完整地读取与集成工程模型。

    

    产品开发依赖于由专有文件所拥有的模型描述，且只能通过供应商接口访问。基于知识的工程、设计优化和产品生命周期管理在这些描述之上构建了大量自动化，但每一次集成仍然只是一个针对无法完全读取的模型的适配器。智能体框架——其中语言模型通过工具执行工程任务——很可能成为下一个集成层，而在封闭模型上，它们只会增加更多的适配器。本文主张模型描述必须改变，并介绍了建模模板，这是一种面向工程模型的开放、面向对象的建模语言，具有声明式类、继承与可替换组件、带物理单位的类型化端口、类库以及单一文本源的同步视图。用户自定义的类享有与库类同等的保证，连接是显式且类型化的，结构……

    arXiv:2612.29043v1 Announce Type: cross  Abstract: Product development rests on model descriptions owned by proprietary files and reachable only through vendor interfaces. Knowledge-based engineering, design optimisation and product lifecycle management have built considerable automation on these descriptions, but every integration remains an adapter to a model it cannot fully read. Agent harnesses, in which language models carry out engineering tasks through tools, are likely to become the next integration layer, and on closed models they only add adapters. This paper argues that the model description must change and introduces Modelling Templates (.mt), an open, object-oriented modelling language for engineering models with declarative classes, inheritance and replaceable components, typed ports with units, class libraries and synchronised views of one textual source. User-defined classes receive the same guarantees as library classes, connections are explicit and typed, the structur
    
[^306]: 知道是什么、知道怎么做、不知道何时用：大语言模型推理中的条件性知识失败

    Knowing That, Knowing How, Not Knowing When: Conditional Knowledge Failures in LLM Reasoning

    [https://arxiv.org/abs/2612.28209](https://arxiv.org/abs/2612.28209)

    该研究借鉴教育心理学框架，揭示大语言模型虽具备“知道是什么”（事实）和“知道怎么做”（程序）的能力，却普遍缺乏“知道何时用”（判断知识适用条件）的能力，常将知识错误套用于不合语境的场景，且这一错误倾向在推理开始前就由少数注意力头所决定。

    

    摘要：arXiv:2612.28209v1 公告类型：cross 摘要：能够解决困难问题的语言模型，仍会以一种耐人寻味的方式在简单问题上失败：它们把知识用在了不属于它的地方。在按15:1的比例混合一茶匙糖和若干杯水的任务中，数学模型会去换算“杯”这个单位；当被问到去50米外的洗车店应该步行还是开车时，模型回答“步行”，仿佛汽车可以留在家里。这究竟是缺少事实、缺少技能，还是缺少别的什么？借鉴教育心理学的理论，我们在七类任务和八个开源模型上，通过预注册的研究方法，系统测量了“知道是什么”、知道怎么做”与知道何时用”。结果表明，模型知道是什么，也知道怎么做，但不知道何时用：它们知道一杯等于48茶匙，即使没有提示也能解题，却很少判断该事实是否适用于当前情境——即便在列举所需物品时已经提到汽车，它们仍会步行去洗车场。而且，这一结果在任何推理文本生成之前就已被决定。在单位换算任务中，这体现为仅由少数注意力头所承载的一个决策；移除这些注意力头会使Q……（原文在此处截断）

    arXiv:2612.28209v1 Announce Type: cross  Abstract: Language models that solve hard problems still fail easy ones in a telling way: they apply knowledge where it does not belong. Mixing teaspoons of sugar and cups of water 15:1, a math model converts the cups; asked whether to walk or drive to a car wash 50 meters away, models say walk, as if the car could stay home. Is a fact missing, a skill, or something else? Borrowing from educational psychology, we measure knowing that (facts), knowing how (procedures) and knowing when (where they apply) across seven task families and eight open models, in pre-registered studies. Models know that and know how, but not when: they know a cup holds 48 teaspoons and solve the problems without the cue, yet rarely tell whether the fact applies, and walk to the car wash even after listing the car as needed. The outcome is settled before any reasoning is written. In unit conversion it is one decision, carried by a few attention heads; removing it raises Q
    
[^307]: DuplexGUI：面向GUI智能体的全双工交互基准测试

    DuplexGUI: Benchmarking Full-Duplex Interaction for GUI Agents

    [https://arxiv.org/abs/2612.26760](https://arxiv.org/abs/2612.26760)

    提出DuplexGUI基准，首次在全双工交互场景下评估GUI智能体的响应性、主动性和任务协调能力，覆盖Web、移动和桌面三大环境。

    

    尽管在视觉定位和多步任务执行方面取得了进展，GUI智能体通常是在预先指定的任务要求下进行评估，且这些要求在整个执行过程中保持不变。而在实际应用中，用户意图和界面状态会在执行过程中持续演变，这需要双向交互：新的用户反馈引导后续动作，GUI观察结果则提示何时需要澄清或干预。我们提出了DuplexGUI，一个面向全双工GUI交互的基准测试，其中双向通信与任务执行并发进行。DuplexGUI通过五项任务评估GUI智能体在Web、移动和桌面环境中的响应性、主动性和任务协调能力。该基准包含2,831个固定交互实例，并辅以模型特定的协调情景。它将交互决策与执行结果分离，在配对环境中评估干预的必要性，并检验智能体是否能够预先……

    arXiv:2612.26760v1 Announce Type: new  Abstract: Despite advances in visual grounding and multi-step task execution, GUI agents are commonly evaluated under pre-specified task requirements that remain fixed throughout execution. In practice, user intent and interface states continue to evolve during execution, requiring bidirectional interaction in which new user feedback guides subsequent actions and GUI observations inform clarification or intervention. We introduce DuplexGUI, a benchmark for full-duplex GUI interaction, where bidirectional communication proceeds concurrently with task execution. DuplexGUI evaluates responsiveness, proactivity, and task coordination across web, mobile, and desktop environments through five tasks. It comprises 2,831 fixed interaction instances, supplemented by model-specific coordination episodes. The benchmark separates interaction decisions from execution outcomes, assesses the need for intervention in paired contexts, and checks whether agents pres
    
[^308]: 名单之外的资源：智能体AI操作系统层中的人类注意力

    The Resource That Is Not on the List: Human Attention in an Operating System Layer for Agentic AI

    [https://arxiv.org/abs/2612.26007](https://arxiv.org/abs/2612.26007)

    该论文的核心创新是提出将人类注意力视为智能体AI操作系统层中一种可测量、可管理的调度资源，并通过46篇论文的探索性标注揭示当前研究记录对候选生成、推进、测试及预设成功标准等关键审查信息的报告严重不足，难以支撑对人类审查工作的系统化观测与管理。

    

    智能体科学系统能够生成大量的假设与候选方案，但人们仍需审查这些结果并决定采纳哪些，而研究的可靠性正依赖于这一审查环节。近期的智能体操作系统已经承认人类的审批权限，其中一个系统甚至将人工审查时段列为调度目标。然而，要将这种认可转化为系统行为，需要对分配给人类的工作进行记录，并拥有解释这些记录的明确计量单位。因此，我们主张将人类注意力视为一种可测量、可管理的资源。为评估当前的研究记录能在多大程度上支撑对这些需求的观测，我们对46篇由AI系统生成假设或候选方案的论文进行了探索性标注，涵盖四个条目：生成的候选方案、被推进的候选方案（以及由谁推进）、经过测试的候选方案，以及成功标准是否事先固定。在46篇论文中，每个条目最多仅有16篇得到了报告。

    arXiv:2612.26007v1 Announce Type: new  Abstract: Agentic scientific systems can generate large numbers of hypotheses and candidates, yet people still review the results and decide which to accept, and the reliability of the research rests on that review. Recent agent operating systems already recognize human approval authority, and one lists human review slots as scheduling targets. Turning that recognition into system behavior, however, requires records of the work assigned to people and explicit units for interpreting those records. We therefore argue that human attention should be treated as a measurable, managed resource. To assess how far current research records let these demands be observed, we conducted an exploratory annotation of 46 papers in which an AI system generated hypotheses or candidates, on four items: candidates generated, advanced (and by whom), tested, and whether the success criterion was fixed in advance. Each item was reported in at most 16 of the 46 papers, an
    
[^309]: 火起之前先见烟：面向机器人使用智能体及时干预的序列化VLA故障检测

    Smoke Before Fire: Sequential VLA Failure Detection for Timely Robot-Use Agent Intervention

    [https://arxiv.org/abs/2612.24820](https://arxiv.org/abs/2612.24820)

    提出ReSET——一种仅依赖二元回合级监督、基于自重置Shiryaev-Roberts递归的轻量级序列故障检测器，能够对冻结VLA策略实现早期故障检测并支持上层机器人使用智能体的及时干预。

    

    对冻结的视觉-语言-动作（VLA）策略进行早期故障检测，仍然是使上层机器人使用智能体（RUAs）能够及时干预的关键挑战，因为现有的监控器依赖于单调累积或时变的保形带，这些方法在未见过的任务上会发生漂移或不稳定。相比之下，序列变化点检测能够自然地累积持续性异常，同时在短暂的误报之后重置。受此启发，我们提出了ReSET（Resetting Sequential Evidence Testing，重置式序列证据检验），这是一种轻量级的因果监控器，仅使用二元的回合级监督来跟踪有序的动作块演化。ReSET利用长度归一化的终止目标和上鞅正则化训练一个三分支相对序列模型，并部署自重置的Shiryaev-Roberts递归，其恒定阈值来自内部的留一任务校准。实验在横跨三个VLA和三个……的七个队列上进行……

    arXiv:2612.24820v1 Announce Type: cross  Abstract: Early failure detection for frozen vision-language-action (VLA) policies remains a key challenge for enabling timely intervention by upper-level robot-use agents (RUAs), as existing monitors rely on monotonic accumulation or time-varying conformal bands that drift or destabilize across unseen tasks. In contrast, sequential change-point detection naturally accumulates sustained anomalies while resetting after transient false scares. Motivated by this, we propose ReSET (Resetting Sequential Evidence Testing), a lightweight causal monitor that tracks ordered action-chunk evolution using only binary episode-level supervision. ReSET trains a three-branch relative sequence model with a length-normalized terminal objective and supermartingale regularization, and deploys the self-resetting Shiryaev-Roberts recursion with a constant threshold from inner leave-one-task-out calibration. Experiments across seven cohorts spanning three VLAs and thr
    
[^310]: FIELD：一个用于语言模型预测与信息使用的前瞻性跨体育基准

    FIELD: A Prospective Cross-Sport Benchmark for Language-Model Forecasting and Information Use

    [https://arxiv.org/abs/2612.23783](https://arxiv.org/abs/2612.23783)

    FIELD是一个前瞻性跨体育动态基准，通过在赛事开始前冻结预测和可观察信息记录，评估七个前沿语言模型在232场足球、篮球和棒球赛事上的预测质量与信息使用能力，发现最终结果预测表现最强而比分轨迹预测更难，且更好的轨迹预测与更好的预测质量相关。

    

    预测未决事件要求模型能够利用不断演变的证据、表达不确定性并更新信念，然而可观察信息的使用和信念更新与预测质量之间的关系仍不清楚。体育为研究这些关系提供了天然的试验场，因为它具有预先安排的赛事、可验证的结果以及有意义的中间状态。我们提出了FIELD，这是一个动态的、前瞻性的跨体育基准，用于对体育赛事如何展开和结束进行早期及临近赛事的预测。FIELD在每个赛事开始前冻结预测结果和可观察的工作流记录，从而能够同时评估预测质量和信息使用情况。我们在232场足球、篮球和棒球赛事上评估了七个前沿语言模型系统。纵观各项运动，对最终结果的预测表现最强，而更丰富的比分分布和比赛轨迹预测仍然更具挑战性。我们进一步发现，更好的轨迹预测与更好的（原文在此处截断）

    arXiv:2612.23783v1 Announce Type: new  Abstract: Forecasting unresolved events requires models to use evolving evidence, express uncertainty, and update beliefs, yet how observable information use and belief updating relate to forecast quality remains unclear. Sports provide a natural testbed for studying these relationships, with scheduled events, verifiable outcomes, and meaningful intermediate states. We introduce FIELD, a dynamic, prospective cross-sport benchmark for early and near-event forecasting of how sporting events unfold and end. FIELD freezes forecasts and observable workflow records before each event, enabling assessment of both predictive quality and information use. We evaluate seven frontier language-model systems on 232 football, basketball, and baseball events. Across sports, forecast performance is strongest for final Outcome, while richer score distributions and trajectories remain harder. We further find that better trajectory forecasts are associated with better
    
[^311]: ExperienceCompiler：将智能体经验锚定于经过验证的实例

    ExperienceCompiler: Grounding Agent Experience in Verified Instances

    [https://arxiv.org/abs/2612.22033](https://arxiv.org/abs/2612.22033)

    ExperienceCompiler通过将智能体已解决任务的初始状态、可执行轨迹和验证后的最终状态存储为经验实例，并将其编译为与来源保持关联、可重放验证的参数化工具，相比散文式摘要将任务成功率提升超过50个百分点，同时解决了经验复用中收益归因、修订安全和工具越界调用的问题。

    

    在有状态环境中解决重复性任务的智能体通常将过去的工作复用为文本规则、检索到的轨迹或合成的函数，但可复用的条目很少与其来源的执行过程保持关联。缺少这种关联，性能收益就难以归因，修订会破坏早期的调用者，工具也容易在其适用范围之外被调用。我们提出了ExperienceCompiler，它将每个已解决的请求连同其初始状态、可执行轨迹和经过验证的最终状态一起存储为经验实例，并将相关实例的簇编译成与其来源保持关联的参数化工具。每一次修订都会针对工具背后的所有实例进行重放验证，适用性条件也从相同的实例中推导得出。在WorkBench Revisited基准上，由强模型构建经验库、弱模型使用经验库的设置下，经过验证的代码相比散文式摘要将任务成功率提升了超过50个百分点，而编译后的工具以38%的规模即可达到与原始代码相当的准确率。

    arXiv:2612.22033v1 Announce Type: cross  Abstract: Agents that solve recurring tasks in stateful environments reuse past work as text rules, retrieved trajectories, or synthesized functions, but a reusable item is rarely kept linked to the executions it came from. Without that link, gains are hard to attribute, revisions break earlier callers, and tools are called outside their scope. We present ExperienceCompiler, which stores each solved request with its initial state, executable trace, and verified final state as an experience instance, and compiles clusters of related instances into parameterized tools that stay linked to their sources. Every revision is replayed against all instances behind a tool, and applicability conditions are derived from the same instances. On WorkBench Revisited, where a strong model builds the library and a weaker model uses it, verified code lifts task success by more than 50 points over prose summaries, and compiled tools match raw-code accuracy with 38.
    
[^312]: PoFormer：用于长度泛化的循环指针寻址机制

    PoFormer: Recurrent Pointer Addressing for Length Generalization

    [https://arxiv.org/abs/2612.19518](https://arxiv.org/abs/2612.19518)

    PoFormer通过将循环状态分解为控制器状态和指针状态，并利用指针注意力头维护和更新活动地址，使Transformer能够精确遍历长序列并实现长度泛化。

    

    长度泛化要求在短序列上训练的模型能够在更长的输入上复用相同的计算。循环Transformer提供了循环计算能力，但不会显式保留之前注意过的位置，这使得当重复符号导致内容匹配产生歧义，或当下一个地址依赖于当前状态或检索到的内容时，精确遍历变得困难。我们提出了PoFormer，一种循环Transformer，其循环状态被分解为两个部分：承载中间计算的控制器状态和跟踪当前活动内存位置的指针状态。选定的注意力头作为指针头，在输入上维护和更新活动地址，从而实现局部地址移动和全局的内容条件跳转，同时保留基于内容的检索能力。我们用P-RASP（RASP语言的循环指针扩展）对这一机制进行了形式化，并构造性地证明PoFormer可以模拟P-RASP程序。

    arXiv:2612.19518v1 Announce Type: cross  Abstract: Length generalization requires a model trained on short sequences to reuse the same computation on longer inputs. Looped Transformers provide recurrent computation but do not explicitly retain previously attended locations, making precise traversal difficult when repeated symbols render content matching ambiguous or when the next address depends on the current state or retrieved content. We introduce PoFormer, a recurrent Transformer whose recurrent state is factorized into a controller state that carries intermediate computation and a pointer state that tracks the active memory location. Selected attention heads act as pointer heads that maintain and update active addresses over the input, enabling local address shifts and global content-conditioned jumps while preserving content-based retrieval. We formalize this mechanism with P-RASP, a recurrent pointer extension of RASP, and constructively show that PoFormer can simulate P-RASP pr
    
[^313]: 注意差距：揭示全模态模型中的跨模态干扰与证据归因

    Mind the Gap: Unraveling Cross-Modal Interference and Evidence Attribution in Omni Models

    [https://arxiv.org/abs/2612.19105](https://arxiv.org/abs/2612.19105)

    该论文提出OEABench——一个包含5,154个问题、覆盖十项定向任务的细粒度证据归因基准，用于评估全模态模型联合使用跨模态证据并抵御跨模态干扰的能力，并借助选项来源标注将错误细分为片段关联错误、模态内幻觉与跨模态幻觉。

    

    全模态模型具备多样化的感知能力，但它们能否联合使用回答问题所需的证据，并将其与跨模态干扰区分开来，目前仍缺乏充分的理解。为了评估这一能力，我们提出了OEABench，这是一个细粒度的证据归因基准，包含5,154个问题，涵盖涉及视觉内容、语音语义、非语音声音和副语言属性的十个定向任务。在最小充分证据集的指导下，我们通过受控的音视频组合来构建需要在不同模态之间关联线索证据与答案证据的问题，从而能够针对各种证据组合的联合理解进行有针对性的评估。选项来源标注能够区分片段关联错误、模态内幻觉和跨模态幻觉，将错误分析从单纯的答案正确性扩展到模型所混淆的内容。我们评估了17个开……

    arXiv:2612.19105v1 Announce Type: cross  Abstract: Omni models possess diverse perceptual capabilities, yet whether they can jointly use the evidence required by a question and distinguish it from cross-modal distractions remains insufficiently understood. To assess this ability, we introduce OEABench, a fine-grained evidence attribution benchmark comprising 5,154 questions across ten directed tasks involving visual content, speech semantics, non-speech sounds, and paralinguistic attributes. Guided by Minimal Sufficient Evidence Sets, we use controlled audiovisual composition to construct questions requiring associations between cue and answer evidence from different modalities, enabling targeted assessment of joint understanding across evidence combinations. Option provenance annotations distinguish segment-association errors, intra-modal hallucinations, and cross-modal hallucinations, extending error analysis beyond answer correctness to the content models confuse. We evaluate 17 ope
    
[^314]: RedRSI-Serve：面向生产级LLM服务的可信、高效、自演化的多智能体RSI系统

    RedRSI-Serve: A Trustworthy, High-Efficiency, and Self-Evolving Multi-Agent RSI System for Production LLM Serving

    [https://arxiv.org/abs/2612.18163](https://arxiv.org/abs/2612.18163)

    该论文提出RedRSI-Serve，一个面向生产级LLM服务的可信、高效、自演化的多智能体递归自我改进（RSI）系统，通过双演化工作流与并发的领域专用智能体流，解决了现有Infra RSI流水线脆弱、缓慢、无法适应瓶颈变化等问题。

    

    在异构加速器和多样化服务工作负载上部署大语言模型（LLM），需要对算子内核、计算图、请求调度器和集合通信进行协同优化。近期的编码智能体在孤立算子合成方面展现出强大潜力，这激发了在整个服务引擎全栈上实现更广泛的AI基础设施递归自我改进（Infra RSI）。然而在生产部署中，现有的Infra RSI流水线仍然脆弱且缓慢：不受约束的智能体存在越界编辑或运行时崩溃的风险，静态的智能体设置无法在瓶颈转移时进行适应或积累知识，串行的智能体-加速器循环存在严重的相互等待空泡，黑盒引擎重启会带来沉重的检查点重载延迟。为解决这些局限，我们提出了一种双演化的多智能体Infra RSI工作流——维护并发的领域专用智能体流……

    arXiv:2612.18163v1 Announce Type: new  Abstract: Deploying large language models (LLMs) across heterogeneous accelerators and diverse serving workloads demands coordinated optimization across operator kernels, computation graphs, request schedulers, and collective communication. Recent coding agents have shown strong promise in isolated operator synthesis, motivating broader recursive self-improvement for AI infrastructure (Infra RSI) across full-stack serving engines. In production deployments, however, existing Infra RSI pipelines remain fragile and slow: unconstrained agents risk out-of-bounds edits or runtime crashes, static agent setups fail to adapt or accumulate knowledge as bottlenecks shift, sequential agent--accelerator loops suffer severe mutual-waiting bubbles, and black-box engine restarts incur heavy checkpoint-reload delays. To address these limitations, we propose a dual-evolving multi-agent Infra RSI workflow---maintaining concurrent domain-specialized agent streams wh
    
[^315]: EvidenceQuest：一个证据交织、确定性评分、面向网络智能体可复现评估的基准

    EvidenceQuest: A Woven, Deterministically Graded Benchmark for Reproducible Evaluations of Web Agents

    [https://arxiv.org/abs/2612.16826](https://arxiv.org/abs/2612.16826)

    EvidenceQuest是一个由公共信息源证据链交织构建、采用无需LLM裁判的确定性评分器、并通过冻结快照实现完全可复现的巴西葡萄牙语网络智能体评估基准，有效隔离并验证了智能体的真实任务执行能力。

    

    面向工具使用智能体的基准测试应当衡量任务执行能力，而非事实记忆、宽松的评分，或是碰运气地依赖可正常工作的搜索引擎。我们提出EvidenceQuest，这是一个包含120个巴西葡萄牙语网络智能体任务的基准，其构建围绕四个要求：能力隔离、评估可验证性、评分器可靠性和环境可复现性。任务由长期存续的公共信息源中的证据链交织编织而成，并通过闭卷探测进行过滤；数值答案由类型化、确定性的评分器进行评分，无需LLM裁判（在300个经审计的答案上与人工审核的一致率达99.0%）；冻结的快照离线为所有工具提供服务，因此运行过程可以精确重放。在26个模型中，得分范围从0%到99.2%，而13个无工具模型仅完成2.7%的尝试。本地与在线得分的相关性为r=0.99，但在线搜索端点仍可能显著影响性能（十次在线运行中有五次出现性能下降，使某个模型损失了……原文摘要在此处截断）。

    arXiv:2612.16826v1 Announce Type: new  Abstract: Benchmarks for tool-using agents should measure task performance, not fact recall, lenient grading, or luck with a working search engine. We introduce EvidenceQuest, a benchmark of 120 Brazilian Portuguese web-agent tasks built around four requirements: capability isolation, evaluation verifiability, grader reliability, and environmental reproducibility. Tasks are woven from chains of evidence in long-lived public sources and filtered with closed-book probes; numeric answers are scored by a typed, deterministic grader without an LLM judge (99.0% agreement with human review on 300 audited answers); and a frozen snapshot serves all tools offline, so runs replay exactly. Across 26 models, scores range from 0% to 99.2%, while thirteen models without tools solve only 2.7% of attempts. Local and live scores correlate at r=0.99, yet live search endpoints can substantially affect performance (degraded in five of ten live runs, costing one model 
    
[^316]: FragMCTS：基于MCTS引导的片段约束LLM采样用于多目标分子生成

    FragMCTS: Fragment-Constrained LLM Sampling Guided by MCTS for Multi-Objective Molecule Generation

    [https://arxiv.org/abs/2612.16789](https://arxiv.org/abs/2612.16789)

    FragMCTS将帕累托感知的蒙特卡洛树搜索与大语言模型分子采样相结合，在搜索过程中从生成分子中动态引入新片段以持续扩展片段库，突破了传统预定义片段库的封闭空间限制，实现高效的多目标分子生成。

    

    多目标分子生成旨在设计同时满足多种性质的分子，因其在提升疗效、安全性和缓解耐药性方面的潜力而受到广泛关注。针对该任务，基于片段的方法提供了具有化学意义且可解释的生成单元。然而，现有方法通常依赖预定义的片段库和基于规则的组装模板，将探索范围限制在封闭的片段空间内。为此，我们提出了FragMCTS，一个基于片段的多目标分子生成框架，它将帕累托感知的蒙特卡洛树搜索（MCTS）与基于大语言模型（LLM）的分子采样相结合。通过将大语言模型作为开放式的片段条件分子采样器，FragMCTS在搜索过程中从生成的分子中引入新片段，逐步扩展片段库，同时帕累托感知的MCTS利用多目标反馈来引导搜索方向。

    arXiv:2612.16789v1 Announce Type: new  Abstract: Multi-objective molecule generation aims to design molecules that simultaneously satisfy multiple properties, which has garnered significant attention due to its potential for improving therapeutic efficacy, safety, and resistance mitigation. For this task, fragment-based methods offer chemically meaningful and interpretable generation units. However, existing approaches typically rely on predefined fragment libraries and rule-based assembly templates, restricting exploration to a closed fragment space. Accordingly, we propose FragMCTS, a fragment-based multi-objective molecule generation framework that couples Pareto-aware Monte Carlo Tree Search (MCTS) with LLM-based molecular sampling. By using LLMs as open-ended fragment-conditioned molecular samplers, FragMCTS introduces new fragments from generated molecules to progressively expand the fragment library during search, while Pareto-aware MCTS uses multi-objective feedback to guide ge
    
[^317]: BRAVER：将RGB参考图像转化为可复用的RGBA视频

    BRAVER: Animating RGB References into Reusable RGBA Videos

    [https://arxiv.org/abs/2612.16112](https://arxiv.org/abs/2612.16112)

    BRAVER是首个统一的RGBA生成框架，无需输入蒙版即可实现文本条件RGBA生成、RGB图像引导动画和视频前景提取，并通过区域感知Alpha监督保留精细的边界和半透明细节。

    

    从RGB参考图像创建可复用的RGBA动画，需要在保留目标前景及其透明度的同时，将其与周围背景分离。我们提出了BRAVER，据我们所知，这是首个能够统一完成文本条件RGBA生成、RGB图像引导动画以及无需输入蒙版的RGB视频前景提取的框架。我们提出区域感知的Alpha监督方法，将不透明核心梯度正则化与细粒度Alpha细节增强（FADE）相结合，在抑制不透明度伪影的同时保留精细边界和分级半透明效果。预训练的视频先验通过共享适配与任务调制被适配到这种RGBA表示上。背景多样化的参考训练对将合成的RGB输入与其原始RGBA目标配对，促使前景在不同背景下得以保留，而无需单独的输出抠图阶段。我们构建了AlphaElements数据集，包含约……（摘要原文在此处截断）

    arXiv:2612.16112v1 Announce Type: cross  Abstract: Creating reusable RGBA animations from RGB references requires preserving the intended foreground and its transparency while separating it from the surrounding background. We introduce BRAVER, to our knowledge the first unified framework for text-conditioned RGBA generation, RGB-image-guided animation, and foreground extraction from RGB videos without input mattes. We propose region-aware alpha supervision that combines opaque-core gradient regularization with Fine-grained Alpha Detail Enhancement (FADE) to suppress opacity artifacts while preserving fine boundaries and graded translucency. A pretrained video prior is adapted to this RGBA representation through shared adaptation and task modulation. Background-diverse reference training pairs composited RGB inputs with their original RGBA targets, encouraging foreground preservation across varying backgrounds without a separate output-matting stage. We curate AlphaElements, with approx
    
[^318]: 每个基学习器都应拥有独特特征：基于音频的发育健康筛查中的可解释堆叠泛化

    Each Base Learner Should Have Unique Features: Interpretable Stacked Generalization in Audio-based Developmental Health Screening

    [https://arxiv.org/abs/2612.15285](https://arxiv.org/abs/2612.15285)

    论文提出了每个基学习器拥有独特特征的新颖可解释堆叠泛化框架，并以此为核心构建了端到端的AI辅助幼儿发育健康语音筛查系统SABAY。

    

    学习障碍和沟通障碍分别影响着全球约5%和8-9%的儿童，然而由于难以获得发育及联合健康领域专家的服务，许多儿童仍未被识别。在菲律宾，公共教育系统中61%的残障学生缺乏正式诊断，三分之二的教师表示缺乏筛查学生的足够培训，且实际条件的限制也阻碍了专家的部署。为应对这些挑战，我们与专家合作共同开发了SABAY（利用基于AI的辅助手段对幼儿进行筛查），这是一个端到端的AI辅助筛查系统：通过一个经过专家验证的游戏化应用程序收集儿童的语音，采用一种新颖的可解释堆叠泛化框架对录音进行分析，并通过交互式仪表板可视化筛查结果，以便有针对性地部署专家资源。与传统的堆叠方法不同，所提出的

    arXiv:2612.15285v1 Announce Type: new  Abstract: Learning and communication disorders affect approximately 5% and 8-9% of children worldwide, respectively, yet many remain unidentified due to limited access to developmental and allied health specialists. In the Philippines, 61% of students with disabilities in the public education system lack formal diagnoses, two out of three teachers report insufficient training to screen students, and practical constraints limit specialist deployment. To address these challenges, in partnership with specialists, we co-developed SABAY (Screening using AI-Based Assistance for Young Children), an end-to-end AI-assisted screening system that collects children's speech through a specialist-validated gamified application, analyzes recordings using a novel interpretable stacked generalization framework, and visualizes screening results through an interactive dashboard for targeted specialist deployment. Unlike conventional stacking approaches, the proposed
    
[^319]: CoSTA：面向多轮助手的会话状态感知路由

    CoSTA: Conversation State-Aware Routing for Multi-Turn Assistants

    [https://arxiv.org/abs/2612.15189](https://arxiv.org/abs/2612.15189)

    CoSTA提出了一种会话状态感知的多轮对话路由方法，利用微调的开放权重路由器基于完整对话上下文（而非仅最新消息）为助手动态选择合适的模型层级，并证明结合对话上下文可使15个模型中的13个获得更高的路由准确率。

    

    语言模型路由需要将模型能力与任务需求相匹配，而在多轮对话中，这些任务需求往往无法从用户最新的一条消息中清晰判断。我们提出了CoSTA（会话状态感知的层级分配，Conversation State-aware Tier Assignment），它在助手生成回复之前，使用一个经过微调的开放权重路由器从四个有序的模型层级中进行选择。路由器的输入包括当前用户消息、先前对话轮次与工具使用活动的摘要、之前调用过的工具名称以及对话轮次数。我们使用五个语言模型评审员的多数投票对8,047条企业助手对话轮次进行标注，并用低秩适应（LoRA）技术分别在“仅最新消息”和“完整对话上下文”两种输入设置下微调了15个开放权重模型。在单次运行比较中，15个模型中有13个在使用对话上下文时获得了高于仅使用最新消息输入的层级标签准确率。为了进行更广泛的评估，我们开发了一个由LLM基于真实企业数据生成的包含6,000个样本的合成基准……（原文在此处截断）

    arXiv:2612.15189v1 Announce Type: cross  Abstract: Language-model routing must match model capabilities to task demands that may be unclear from the latest user message in multi-turn conversations. We introduce CoSTA (Conversation State-aware Tier Assignment), which uses a fine-tuned open-weight router to select one of four ordered model tiers before the assistant generates its response. Inputs include the current user message, summaries of earlier turns and tool activity, previously used tool names, and conversation turn count. We label 8,047 enterprise-assistant turns using five language-model judge majority vote and fine-tune 15 open-weight models with Low-Rank Adaptation (LoRA) separately on the latest message alone and on conversation context. In single-run comparisons, conversation context yields higher tier-label accuracy than latest-message-only input for 13 of 15 models. For broader evaluation, we develop a 6,000-example synthetic benchmark generated by an LLM using real enter
    
[^320]: AMODE：面向高效视觉世界模型的动作驱动运动分解

    AMODE: Action-Grounded Motion Decomposition for Efficient Visual World Models

    [https://arxiv.org/abs/2612.15008](https://arxiv.org/abs/2612.15008)

    AMODE通过将状态转移锚定在先前的潜在状态上、仅预测动作驱动的残差运动更新，让基于TSSM的视觉世界模型能在稀疏低熵的运动表示上运行，从而实现大幅压缩隐藏维度、提升因果推理和控制的可靠性。

    

    基于Transformer的视觉世界模型通常以整体方式处理观测，导致对时间上冗余的视觉内容建模效率低下。这会浪费模型容量、减慢想象推演的速度，并可能使模型偏向静态场景重建。其结果是，不同动作产生平均化的未来预测，削弱了因果推理能力，并使想象推演在控制任务中变得不可靠。我们提出AMODE，这是一种针对基于TSSM的视觉世界模型的高效扩展，它将状态转移锚定在先前的潜在状态上，并预测由动作驱动的残差运动更新。这种设计通过内容锚点保留完整的状态信息，同时让TSSM在稀疏、低熵的运动表示上进行操作。这些运动表示捕捉了丰富的与决策相关的时间信息，并允许使用显著更小的隐藏层尺寸进行激进压缩。因此，动力学可以在更低维度的运动空间中被建模……（原文摘要至此截断）

    arXiv:2612.15008v1 Announce Type: cross  Abstract: Transformer-based visual world models often process observations holistically, leading to inefficient modeling of temporally redundant visual content. This wastes model capacity, slows imagined rollouts, and can bias models to static scene reconstruction. In results, different actions produce averaged futures, weakens causal reasoning and makes imagined rollouts unreliable for control. We introduce AMODE, an efficient extension for TSSM-based visual world model that anchors transitions on the previous latent state and predicts action-driven residual motion updates. This design preserves full state information through the content anchor while allowing TSSM to operate on sparse, low-entropy motion representations. These motion representations captures rich decision-relevant temporal information and allows aggressive compression with significantly smaller hidden size. As a consequence, the dynamics can be modeled in a lower-dimensional mo
    
[^321]: 面向自然语言可视化代码生成的执行验证多智能体流水线

    Execution-Verified Multiagent Pipelines for Natural Language Visualization Code Generation

    [https://arxiv.org/abs/2612.13330](https://arxiv.org/abs/2612.13330)

    该论文提出了一种以“代码必须成功运行并生成图表”为交付标准的多智能体自然语言可视化代码生成框架，通过意图推断、数据关联、图表规划及四关卡执行验证与类型化修复机制，在 VisEval 上实现了 135/150 的首次可执行程序交付率，大幅超越基线极简编码智能体的 14/150。

    

    自然语言可视化（NL2Vis）系统日益通过生成图表代码来响应请求，然而生成的代码并不总能运行，而且能运行的代码仍可能绘制出错误的图表。我们提出了一个将执行视为交付契约的多智能体 NL2Vis 框架：只有当代码成功运行并生成图表后，我们才会交付该代码。该框架对每个请求进行路由，推断其意图，将其与数据关联起来，规划并设计图表样式，并通过一个编排器与多个工作智能体生成代码。每个工作智能体的代码都要通过一个带有类型化修复机制的四关卡测试框架，并被包裹在一个以最小验证脚手架收尾的可靠性循环中。为评估该框架，我们在相同的模型、输入、沙箱、图像阻断和交付检查条件下，将其与一个原始的极简编码智能体进行比较，并对执行次数、调用次数、时间和输出长度设置了固定且有记录的限制。在 VisEval 数据集上，该框架在 150 个条目中的 135 个上交付了首个可执行程序，而基线方法仅为 150 个中的 14 个（摘要在此处截断）。

    arXiv:2612.13330v1 Announce Type: cross  Abstract: Natural language visualization (NL2Vis) systems increasingly answer a request by generating chart code, yet generated code does not always run, and code that runs can still draw the wrong chart. We present a multiagent NL2Vis framework that treats execution as a delivery contract: we return code only after it runs and produces a chart. The framework routes each request, infers its intent, grounds it in the data, plans and styles the chart, and generates code with an orchestrator and workers. Each worker's code passes a four-gate harness with typed repair, wrapped in a reliability loop that ends in a minimal verified scaffold. To evaluate the framework, we compare it with a stock minimal coding agent on the same model, inputs, sandbox, image blocking, and delivery check, with fixed, logged limits on executions, calls, time, and output length. On VisEval, the framework delivers its first executed program on 135/150 items against 14/150 f
    
[^322]: 通过探索临时约束违反的去中心化规划-协调细化方法

    Decentralized Planning-Coordination Refinement via Exploration of Temporary Constraint Violations

    [https://arxiv.org/abs/2612.11549](https://arxiv.org/abs/2612.11549)

    提出了Compass框架，通过让智能体基于协调结果细化备选方案并允许临时约束违反，有效改进了去中心化规划与协调的效果。

    

    从工厂调度到机器人集群，许多人工智能系统依赖于在追求各自偏好的同时竞争有限资源的自主智能体。它们的成功不仅取决于智能体之间协调的好坏，还取决于它们在协调开始之前所生成的备选方案。糟糕的备选方案可能迫使结果低效，或者使可行的协调变得不可能，无论采用何种协调方法。我们提出了Compass，一个创新的去中心化规划-协调细化框架，以解决这一被忽视的局限性。智能体首先从源自先前优化过程的备选方案中优化其选择，确保一个高性能的可行解始终保持可用。随后，协调结果引导智能体细化其备选方案并改进后续选择。此外，Compass通过允许临时约束违反来改进去中心化协调方法。

    arXiv:2612.11549v1 Announce Type: cross  Abstract: From factory scheduling to robot fleets, many AI systems rely on autonomous agents that pursue individual preferences while competing for limited resources. Their success depends not only on how well agents coordinate, but also on the alternatives they generate before coordination begins. Poor alternatives can force inefficient outcomes or make feasible coordination impossible, regardless of the coordination method used. We introduce Compass, an innovative decentralized planning-coordination refinement framework that addresses this overlooked limitation. Agents first optimize their selections from alternatives derived from an earlier optimization process, ensuring that a high-performing feasible solution remains available. Coordination outcomes then guide agents to refine their alternatives and improve subsequent selections. Furthermore, Compass improves decentralized coordination approaches by permitting temporary constraint violation
    
[^323]: MusicJudge：面向人创作与AI生成的声乐及器乐音乐的审美评价基准

    MusicJudge: A Benchmark for Music Aesthetic Evaluation of Human-Created and AI-Generated Vocal and Instrumental Music

    [https://arxiv.org/abs/2612.11348](https://arxiv.org/abs/2612.11348)

    该论文提出了MusicJudge基准，均衡覆盖人创作与AI生成、声乐与器乐共10,532条标注曲目，并首创了涵盖歌词、旋律、编曲、演唱、混音及总体质量的六维音乐审美评价框架。

    

    自动音乐审美评价旨在通过算法估计人类对音乐的审美判断。然而，现有的基准严重偏向AI生成音乐和声乐音乐，这限制了模型对人创作音乐和器乐音乐的泛化能力。为解决这一问题，我们推出了MusicJudge，一个横跨人创作与AI生成音乐、覆盖声乐与器乐两大类别的均衡基准。MusicJudge包含10,532条带标注的曲目（5,335条人创作曲目和5,197条AI生成曲目），其中涵盖7,844条声乐录音和2,688条器乐录音，并在多种音乐流派之间保持均衡。我们进一步提出了一个六维评价框架，涵盖五个细粒度维度：歌词、旋律、编曲、演唱和混音，外加一个总体质量评分。与以往以声学为中心的方法不同，我们的框架明确纳入了针对声乐音乐的歌词质量评价。鉴于音乐内容的多样性和……

    arXiv:2612.11348v1 Announce Type: cross  Abstract: Automatic music aesthetic evaluation aims to algorithmically estimate human aesthetic judgments of music. However, existing benchmarks remain heavily skewed toward AI-generated and vocal music, which constrains model generalization to human-created and instrumental music. To address this, we introduce MusicJudge, a balanced benchmark spanning humancreated and AI-generated music across both vocal and instrumental categories. MusicJudge contains 10,532 annotated tracks (5,335 human-created and 5,197 AI-generated), comprising 7,844 vocal and 2,688 instrumental recordings balanced across diverse genres. We further propose a six-dimensional evaluation framework covering five fine-grained aspects: lyrics, melody, arrangement, singing, and mixing, plus an overall quality score. Unlike prior acoustic-centric approaches, our framework explicitly incorporates lyric quality evaluation for vocal music. Given the diversity of musical content and th
    
[^324]: 跨模型拒绝迁移

    Cross-model Refusal Transfer

    [https://arxiv.org/abs/2612.11053](https://arxiv.org/abs/2612.11053)

    CRT是一种无需梯度的方法，通过学习模型空间间的正交映射和闭式条件编辑，将已对齐模型的拒绝行为跨架构迁移到未对齐模型中，实现高达85.3%的安全率且不损害通用能力。

    

    大语言模型的安全对齐通常需要对每个新模型家族从头开始重复进行后训练。我们提出了跨模型拒绝迁移（CRT），这是一种无梯度方法，可以将已对齐的捐赠者LLM的拒绝行为迁移到来自不同架构家族的未对齐接收者模型中。CRT通过学习模型空间之间的正交映射来传输和提纯捐赠者的拒绝方向，然后通过闭式条件编辑将其永久写入接收者的MLP权重中。在涵盖四个模型家族的四个跨家族模型对上，CRT在留出的有害基准测试中达到了高达85.3%的安全率，同时保持了通用能力并保持较低的过度拒绝。

    arXiv:2612.11053v1 Announce Type: new  Abstract: Safety alignment in large language models normally requires post-training repeated from scratch for every new model family. We introduce Cross-model Refusal Transfer (CRT), a gradient-free method that transfers refusal behavior from an aligned donor LLM into an unaligned recipient from a different architecture family. CRT learns an orthogonal map between model spaces to transport and purify the donor's refusal direction, then permanently writes it into recipient MLP weights via closed-form conditional editing. Across four cross-family pairs spanning four model families, CRT reaches up to an 85.3% Safe Rate on held-out harmful benchmarks while preserving general capabilities and low over-refusal.
    
[^325]: 基于大语言模型的多智能体系统中的取证定位

    Forensic Localization in LLM Multi-Agent Systems

    [https://arxiv.org/abs/2612.09438](https://arxiv.org/abs/2612.09438)

    该论文提出了LLM多智能体系统中的三级取证定位任务，通过追溯错误的工具调用以定位被入侵的源智能体、被利用的模块及携带恶意载荷的确切单元，并构建了首个取证定位基准MAFL-Bench。

    

    基于大语言模型的多智能体系统通过角色专门化和智能体间通信扩展了单个智能体的能力，但这也扩大了攻击面：攻击者可以入侵某个智能体中可被外部写入的模块，恶意载荷可能经过多跳通信传播，最终导致某个下游智能体调用攻击者选定的工具。现有的针对此类攻击的防御手段往往会被更强的或自适应的攻击所绕过，这促使我们需要一种互补的取证能力，即能够将错误的工具调用追溯至其根本原因。我们将该任务形式化为三级取证定位，目标是联合识别攻击者入侵的源智能体、该智能体中被利用的具体模块，以及该模块内携带恶意载荷的确切单元。为实现系统性评估，我们构建了MAFL-Bench，这是首个面向基于大语言模型的多智能体系统的取证定位基准。

    arXiv:2612.09438v1 Announce Type: cross  Abstract: LLM-based multi-agent systems extend single agents with role specialization and inter-agent communication, but they also expand the attack surface: an attacker can compromise an externally writable module of one agent, and the malicious payload may propagate across communication hops before some downstream agent invokes an attacker-chosen tool. Existing defenses against such attacks can often be circumvented by stronger or adaptive attacks, which motivates a complementary forensic capability that traces an incorrect tool invocation back to its root cause. We formulate this task as three-level forensic localization, where the goal is to jointly identify the source agent that the attacker compromises, the specific module of this agent that is exploited, and the exact units inside this module carrying the malicious payload. To enable systematic evaluation, we construct MAFL-Bench, the first forensic localization benchmark for LLM-based mu
    
[^326]: Text2EMG：基于流匹配的文本条件多通道表面肌电信号生成

    Text2EMG: Text-Conditioned Multichannel sEMG Generation via Flow Matching

    [https://arxiv.org/abs/2612.09418](https://arxiv.org/abs/2612.09418)

    本文提出Text2EMG框架，利用语义适配的词元序列条件化分层流匹配，从文本描述生成多通道表面肌电信号，并通过手部姿态提供运动一致性监督，同时借助配置感知的Ring适配实现跨电极配置的信号合成。

    

    表面肌电图（sEMG）记录肌肉活动，可支持运动意图识别和人机交互。多模态大语言模型将图像、语音及其他模态的表示与语言对齐，这一范式正开始扩展到表面肌电信号领域。为了让模型学会从表面肌电信号中解读手部动作，需要大量将波形与动作描述配对的样本。然而，广泛使用的表面肌电数据集大多只提供动作标签，很少描述手部的具体运动方式。为了构建这样的配对数据，我们提出了Text2EMG——一个从文本生成多通道表面肌电信号的框架。Text2EMG对每条动作描述进行分词，并利用经过语义适配的词元序列来条件化分层流匹配过程。手部姿态测量在训练过程中提供运动一致性监督。配置感知的Ring适配则利用生成的源波形来合成在未观测到的目标电极位置处的信号。

    arXiv:2612.09418v1 Announce Type: new  Abstract: Surface electromyography (sEMG) records muscle activity and supports motor intent recognition and human-computer interaction. Multimodal large language models align representations of images, speech, and other modalities with language. This paradigm is beginning to extend to sEMG signals. To learn how to interpret hand actions from sEMG, these models need many examples that pair waveforms with action descriptions. Widely used sEMG datasets mostly provide action labels and rarely describe how the hand moves. To construct such pairs, we propose Text2EMG, a framework for generating multichannel sEMG from text. Text2EMG tokenizes each action description and uses the semantically adapted token sequence to condition hierarchical flow matching. Hand pose measurements provide motor-consistency supervision during training. Configuration-aware Ring adaptation uses the generated source waveforms to synthesize signals at unobserved target electrodes
    
[^327]: 先学习后提问：重新措辞如何破坏潜在迁移

    Learning Before the Question: How Rewording Disrupts Latent Transfer

    [https://arxiv.org/abs/2612.09238](https://arxiv.org/abs/2612.09238)

    论文发现冻结模型在熟悉措辞下可达100%准确率，但问题重新措辞后骤降至平均1.68%，表明即使模型拥有回答问题所需的全部信息，重新表述也会破坏潜在知识迁移，而提供经验证的关键字段（如迷宫目标）可以恢复准确性。

    

    当任务用新的措辞描述时，模型能否利用它们之前学到的东西？我们通过改变设备中的一个连接并重新措辞两个版本的描述来测试这一点。在独立的设备和迷宫实验中，我们在模型观察到每个世界且其状态被冻结之后重新措辞问题。在160个保留的重连线对中，六个使用渐隐推理痕迹训练的冻结模型在熟悉措辞下得分100%，而在八个重新措辞家族中平均得分仅1.68%，其中只有当两个设备输出都正确时才计为正确。在后期查询测试中，为模型提供经验证的字段（如迷宫目标）可以恢复准确性，而确定性回放可以从信息丰富的日志和这些字段中解决两个任务。一个模型可以拥有回答问题所需的足够信息，但当措辞不同时仍然会失败。

    arXiv:2612.09238v1 Announce Type: cross  Abstract: Can models use what they learned earlier when a task is described in new words? We test this by changing a single connection in a device and rewording descriptions of both versions. In separate device and maze experiments, we reword questions after the models have observed each world and their states are frozen. Across 160 held-out rewiring pairs, the six frozen models trained with faded reasoning traces scored 100% in familiar wording and averaged 1.68% across eight rewording families, with a pair counted as correct only when both device outputs were correct. In the late-query tests, giving the models verified fields such as the maze goal restored accuracy, and deterministic replay solved both tasks from the informative logs and those fields. A model can have enough information to answer a question and still fail when it is phrased differently.
    
[^328]: 融合多潜在推理：潜在空间中的统一多模态推理

    Fused Multi-Latent Reasoning: Unified Multimodal Reasoning in Latent Space

    [https://arxiv.org/abs/2612.07173](https://arxiv.org/abs/2612.07173)

    提出FMLR框架，利用融合的文本-视觉步骤表示监督学习潜在单元，将交错的文本-视觉推理序列压缩到潜在空间中，实现统一的多模态潜在推理。

    

    视觉-语言推理通常通过混合文本推理、视觉证据和跨模态定位的中间步骤展开。现有的潜在推理方法试图将此类过程转移到潜在空间中，但它们通常依赖单模态或弱耦合的监督，导致潜在单元与其所替代的多模态推理步骤对齐不佳，并且在压缩过程中容易丢失与任务相关的视觉证据或语义意图。我们的关键洞察是，高维视觉-语言嵌入可以将交错的文本-视觉推理序列压缩为密集表示，经过适配后可作为多模态推理中信息丰富的潜在单元。在这项工作中，我们提出了融合多潜在推理（FMLR），这是一个潜在空间推理框架，它通过融合的文本-视觉步骤表示作为监督来学习潜在单元。通过将步骤级的多模态嵌入蒸馏到潜在单元中，FMLR…

    arXiv:2612.07173v1 Announce Type: cross  Abstract: Vision-language reasoning often unfolds through intermediate steps that mix textual reasoning, visual evidence, and cross-modal grounding. Existing latent reasoning methods attempt to move such processes into latent space, but they typically rely on unimodal or weakly coupled supervision, leaving latent units poorly aligned with the multimodal reasoning steps they replace and prone to losing task-relevant visual evidence or semantic intent during compression. Our key insight is that high-dimensional vision-language embeddings can compress interleaved textual-visual reasoning sequences into dense representations that, after adaptation, serve as informative latent units for multimodal reasoning. In this work, we propose Fused Multi-Latent Reasoning (FMLR), a latent-space reasoning framework that learns latent units supervised by fused textual-visual step representations. By distilling step-level multimodal embeddings into latent units, F
    
[^329]: 神经参数化连接组：一种基于解剖学基础的扩散MRI信号自动解码器

    Neural Parametric Connectome: An Anatomically Grounded Auto-Decoder for Diffusion MRI Signal

    [https://arxiv.org/abs/2612.06669](https://arxiv.org/abs/2612.06669)

    该论文提出神经参数化连接组（NPC），一种基于解剖学基础的自动解码器，通过在1,015名HCP受试者上训练，能够估计任意位置、b值和梯度方向上的扩散MRI信号，克服了传统球谐插值表示受限、稀疏噪声采样下性能退化且缺乏群体先验的缺陷。

    

    多壳层扩散磁共振成像（MRI）能够提供有关组织微观结构和白质连接的信息，然而，密集的角度采样需要多次采集，且不同机构之间的采样方法和参数可能各不相同。传统的球谐插值使用固定的、预定义的基函数来估计测量梯度方向之间的信号：这限制了可表示的内容，在采样稀疏且有噪声时性能下降，并且缺乏跨众多受试者学习所能提供的先验知识。我们提出了神经参数化连接组，这是一个在1,015名人类连接组计划（HCP）受试者上训练的自动解码器，用于估计任意位置、b值和梯度方向上的扩散MRI信号。每个受试者由一个4,096维的潜在编码和多分辨率特征表表示，通过针对共享解码器的优化进行拟合，随后可泛化到……

    arXiv:2612.06669v1 Announce Type: cross  Abstract: Multi-shell diffusion magnetic resonance imaging (MRI) provides information about tissue microstructure and white-matter connections, however, dense angular sampling requires multiple acquisitions and sampling methods and parameters may differ between institutions. Conventional spherical harmonic interpolation estimates the signal between measured gradient directions with fixed, predefined basis functions: it constrains what can be represented, degrades when sampling is sparse and noisy, and lacks the prior that learning across many subjects can provide. We introduce Neural Parametric Connectome (NPC), an auto-decoder trained on 1,015 Human Connectome Project (HCP) subjects to estimate diffusion MRI signal at any position, b-value and gradient direction. Each subject is represented by a 4,096-dimensional latent code and multi-resolution feature tables, fitted by optimization against the shared decoder, which can then be generalized to 
    
[^330]: OverReach：越过授权范围的被允许MCP工具调用

    OverReach: Permitted MCP Tool Calls That Reach Beyond the Grant

    [https://arxiv.org/abs/2612.04826](https://arxiv.org/abs/2612.04826)

    本文提出OverReach测量方法，发现即使MCP网关按照最小权限策略放行了工具调用，后端因解析关联对象仍可能导致“越权”，在四个真实后端上验证了该漏洞，例如在Gitea上读取到其他用户的私有议题。

    

    AI智能体通过模型上下文协议（MCP）服务器访问问题追踪器和其他多用户系统，运维人员使用网关来限制它们，网关会根据工具调用的名称和参数，依据最小权限策略检查每一次调用。然而，后端会解析关联对象：一次被允许的读取某个议题的操作，可能会返回阻塞该议题的其他议题；一次被允许的评论操作，可能会附加对另一个议题的交叉引用。我们将这种被允许的调用称为“越权”调用。我们提出了OverReach，一种用于测量被允许调用实际返回或修改了什么的方法：策略作者看不到测试用例，良性调用与违规调用在策略决策点进行比较，并由数据库预言机判定结果。在ToolHive和agentgateway这两个网关之后，“盲”策略在四个后端上均放行了越权调用：两个问题追踪器、一个维基和一个日历。在Gitea上，读取操作在每个网关的10次重复测试中有10次返回了另一个用户的私有议题……

    arXiv:2612.04826v1 Announce Type: cross  Abstract: AI agents reach issue trackers and other multi-user systems through Model Context Protocol (MCP) servers, and operators restrict them with gateways that check each tool call, by its name and arguments, against a least-privilege policy. The backend, however, resolves related objects: a permitted read of one issue can return the issue that blocks it, and a permitted comment can append a cross-reference to another issue. We call such a permitted call an over-reach. We present OverReach, a method for measuring what a permitted call returns or changes: policy authors do not see the test cases, benign and violating calls are compared at the policy decision point, and a database oracle decides the outcome. Behind ToolHive and agentgateway, blind policies permitted over-reach on four backends: two issue trackers, a wiki and a calendar. On Gitea, reads delivered another user's private issue in 10 of 10 repetitions per gateway, and the benign an
    
[^331]: 普通大众能使用视觉-语言-动作模型教机器人吗？关于VLA模型与数据采集界面在不同用户群体中效用的研究

    Can the General Public Teach Robots Using Vision-Language-Action Models? A Study on the Utility of VLAs and Data Collection Interfaces for Diverse User Populations

    [https://arxiv.org/abs/2612.02385](https://arxiv.org/abs/2612.02385)

    本研究通过针对年轻人和老年人的被试内实验发现，普通大众更倾向于自己动手完成操作任务而非指挥VLA控制的机器人，且手动操作相比口头指导具有更低的工作负荷和更高的信任度。

    

    近期的视觉-语言-动作模型已经展现出从大规模专家演示和少样本微调中学习通用机器人行为的能力，前景可观。然而，关于普通大众如何有效地使用这些通用VLA模型来控制机器人并向其教授新技能，目前研究甚少。我们通过两项独立的被试内实验来研究这些问题，实验分别针对年轻人（N=24）和老年人（N=12），使用了最先进的VLA模型以及两种广泛使用的机器人演示界面——GELLO和VR头显。我们发现，无论是年轻人还是老年人，都更倾向于自己完成桌面操作任务，而不是指挥由VLA控制的机器人。与口头指导机器人相比，两个群体在手动完成任务时都报告了显著更低的工作负荷（两组均p<.05）和显著更高的信任度（年轻人p<.001；老年人p<.05）。

    arXiv:2612.02385v1 Announce Type: cross  Abstract: Recent vision-language-action (VLA) models have shown promising capabilities for learning general-purpose robotic behaviors from large-scale expert demonstrations and few-shot fine-tuning. However, little is studied about how effectively the general population can control and teach novel skills to robots using these general-purpose VLA models. We investigate these questions with a state-of-the-art VLA, and two widely used robot demonstration interfaces -- GELLO and a VR headset, through two separate within-subjects experiments targeting younger (YAs) (N=24) and older adults (OAs) (N=12). We find that both YAs and OAs favor performing the tabletop manipulation tasks themselves over instructing the VLA-controlled robot. Both populations report significantly lower workload (p<.05 for both) and significantly higher trust (p<.001 for younger adults; p<.05 for older adults) for manually completing the tasks themselves compared with verbal in
    
[^332]: ScaleTrojan：揭示视觉自回归文本到图像生成中的后门漏洞

    ScaleTrojan: Uncovering Backdoor Vulnerability in Visual Autoregressive Text-to-Image Generation

    [https://arxiv.org/abs/2612.01780](https://arxiv.org/abs/2612.01780)

    提出首个针对视觉自回归（VAR）文本到图像生成模型的后门攻击框架ScaleTrojan，系统揭示了该类模型的安全漏洞，并发现全尺度监督和交叉注意力注入是实现高效后门攻击的关键因素。

    

    视觉自回归（VAR）模型最近作为扩散模型在文本到图像生成领域的有力竞争替代方案而兴起，但其安全性在很大程度上仍未被探索。在这项工作中，我们系统地研究了基于VAR的文本到图像生成中的后门漏洞。我们首先开发了ScaleTrojan，这是一个将多尺度目标学习与针对冻结预训练模型的干净预测正则化相结合的后门攻击框架。我们的消融实验揭示了两个关键发现：全尺度监督比部分尺度监督提供了显著更强的目标控制能力；而移除干净预测正则化虽然仍能保持较高的攻击成功率，但会严重损害干净样本的生成质量。随后，我们考察了后门注入子空间，发现更广泛的参数适配并不能持续改善攻击与实用性之间的权衡，其中交叉注意力模块提供了一个有效的注入接口。作为一种初步探索……（原文摘要在此处截断）

    arXiv:2612.01780v1 Announce Type: cross  Abstract: Visual autoregressive (VAR) models have recently emerged as a competitive alternative to diffusion models for text-to-image generation, yet their security properties remain largely unexplored. In this work, we systematically investigate backdoor vulnerability in VAR-based text-to-image generation. We first develop ScaleTrojan, a backdoor attack framework that combines multi-scale target learning with clean prediction regularization against the frozen pretrained model. Our ablations reveal two key findings: full-scale supervision provides substantially stronger target control than partial-scale supervision, while removing clean prediction regularization retains high attack success but severely degrades clean generation. We then examine backdoor injection subspaces and find that broader parameter adaptation does not consistently improve the attack-utility trade-off, with cross-attention providing an effective injection interface. As an i
    
[^333]: 制造的匹配：生成式人脸修复在开放集低分辨率识别中放大误报

    Manufactured Matches: Generative Face Restoration Inflates False Alarms in Open-Set Low-Resolution Recognition

    [https://arxiv.org/abs/2612.01644](https://arxiv.org/abs/2612.01644)

    生成式人脸修复不仅无法恢复低分辨率丢失的身份信息，还会在开放集识别中放大误报——参考引导的修复会把参考对象的身份“强加”到陌生人脸上，使其被误接受的概率比系统1%的误报率高出6至14倍。

    

    监控摄像头捕捉到的人脸小而模糊，在将其与观察名单进行比对之前，常见的补救措施是使用生成式修复模型对其进行清晰化处理。我们在开放集设置下衡量这种做法的影响，即系统还必须拒绝所有不在名单上的人，实验使用冻结参数的公开人脸识别器。首先，锐化无法恢复低分辨率所抹去的身份信息：对多帧视频取平均的效果在低于高一级分辨率单帧的水平处趋于平缓，而单图像修复永远无法弥合这一差距。其次，盲修复（即在没有外部参考的情况下锐化人脸）在8到48像素的每个人脸尺寸上以及原生监控裁剪图像上都会降低真实匹配率。第三，由图库照片引导的修复会将该参考人的身份转移到修复后的人脸上。一个不在任何观察名单上的陌生人被系统接受为该参考候选者的频率达到系统1%误报率所允许的6至14倍。

    arXiv:2612.01644v1 Announce Type: cross  Abstract: Faces captured by surveillance cameras are small and blurry, and a common remedy before matching them against a watchlist is to sharpen them with a generative restoration model. We measure what this does in the open-set setting, where the system must also reject everyone not on the list, using frozen public face recognizers. First, sharpening does not restore identity that low resolution has erased: averaging many video frames plateaus below a single frame one resolution step higher, and single-image restoration never closes the gap. Second, blind restoration, which sharpens a face with no outside reference, lowers the true-match rate at every face size from 8 to 48 pixels and on native surveillance crops. Third, restoration steered by a gallery photo transfers that person's identity onto the restored face. A stranger on no watchlist is accepted as the steering candidate 6 to 14 times more often than the system's 1% false-alarm rate al
    
[^334]: Constella：通过构型绑定在视觉-语言模型中学习“什么物体在什么位置”

    Constella:Learning What Goes Where through Configurational Binding in Vision-Language Models

    [https://arxiv.org/abs/2611.36163](https://arxiv.org/abs/2611.36163)

    提出Constella后训练框架，通过特权教师上下文中的构型绑定与在线自蒸馏增强视觉-语言模型的空间推理能力，并借助梯度分解在空间适配的同时保持模型通用能力。

    

    视觉-语言模型在视觉理解方面表现出色，但在可靠地推理空间关系方面仍然存在困难。模型可能捕捉到相关的视觉线索，却无法将其组织成连贯的空间表征，这限制了它们对空间结构进行可靠推理的能力。为解决这一问题，我们提出了Constella，这是一个通过构型绑定来增强空间推理能力的后训练框架。Constella首先通过联合空间视图和对应感知注意力构建特权教师上下文，将局部物体证据组织在共享的空间框架内。随后，通过在线自蒸馏将该能力迁移到学生模型，使模型能够内化增强后的空间推理能力，同时推理时仅需原始图像。为了在空间适配过程中保持模型的通用能力，我们进一步引入梯度分解以减少干扰。

    arXiv:2611.36163v1 Announce Type: cross  Abstract: Vision-Language Models (VLMs) excel at visual understanding, but still struggle to reason reliably about spatial relationships. Models may capture relevant visual cues while failing to organize them into a coherent spatial representation, limiting their ability to reason reliably about spatial structure. To address this, we propose Constella, a post-training framework that strengthens spatial reasoning through configurational binding. Constella first constructs a privileged teacher context with a joint spatial view and correspondence-aware attention, which organizes local object evidence within a shared spatial frame. It then transfers this capability to the student through on-policy self-distillation, enabling the model to internalize the enhanced spatial reasoning while requiring only the original image at inference. To preserve general capabilities during spatial adaptation, we further introduce gradient decomposition to reduce inte
    
[^335]: ReCon：在上下文间冲突与上下文-记忆冲突下实现平衡学习

    ReCon: Toward Balanced Learning under Inter-Context and Context-Memory Conflicts

    [https://arxiv.org/abs/2611.35803](https://arxiv.org/abs/2611.35803)

    ReCon提出了一种类型感知的RLVR框架，通过检测上下文间冲突与上下文-记忆冲突之间的优势信号不平衡并加以校正，在混合冲突场景下实现跨冲突类型的均衡学习。

    

    在检索增强生成（RAG）中，当检索到的上下文之间相互矛盾，或与模型的参数记忆不一致时，就会产生知识冲突。基于可验证奖励的强化学习（RLVR）已成为解决此类冲突的标准方法。然而，现有的基于RLVR的方法通常是在单一冲突假设下构建的。在上下文间冲突与上下文-记忆冲突并存的现实混合冲突场景中，统一的RLVR优化并不区分冲突类型。结果，优势信号更强的冲突类型会主导策略更新，而另一种类型则得不到充分优化，从而导致跨冲突类型的性能失衡。为应对这一挑战，我们提出了ReCon，这是一个类型感知的RLVR框架，用于在上下文间冲突与上下文-记忆冲突之间实现平衡学习。具体而言，ReCon从各类型冲突的平均绝对优势中计算步级不平衡信号，并触发……（摘要在此处截断）

    arXiv:2611.35803v1 Announce Type: new  Abstract: In retrieval-augmented generation (RAG), knowledge conflicts arise when retrieved contexts disagree with each other or with the model's parametric memory. Reinforcement Learning with Verifiable Rewards (RLVR) has emerged as a standard approach to address such conflicts. However, existing RLVR-based methods are typically formulated under a single-conflict assumption. In realistic mixed-conflict settings where Inter-Context and Context-Memory co-exist, unified RLVR optimization does not distinguish conflict types. As a result, the type with stronger advantage signals dominates policy updates, leaving the other under-optimized and thus yielding imbalanced performance across conflict types. To address this challenge, we propose ReCon, a type-aware RLVR framework for balanced learning across Inter-Context and Context-Memory conflicts. Specifically, ReCon computes a step-level imbalance signal from type-wise mean absolute advantage and trigger
    
[^336]: 分块机器人操作与后训练中的边界脆弱性

    Boundary Fragility in Chunked Robot Manipulation and Post-Training

    [https://arxiv.org/abs/2611.35684](https://arxiv.org/abs/2611.35684)

    该论文揭示分块开环机器人操作的失败并非源于平滑运动中误差的均匀累积，而是特定发生在物理接触边界与决策分支边界，通过接触前限制延迟增益、压缩后探测位移回撤等针对性干预，可将异步完成率从41.4%大幅提升至90.6%。

    

    面向机器人操作的基础模型通过每次查询开环执行一段未来动作，从而弥合了慢速推理与快速控制之间的鸿沟，但在精细接触、未见阻力以及重试场景中经常失败。现有的补救方法假设开环误差随时间均匀累积，因此采取全局缩短预测时域或对重叠预测取平均的策略。我们证明，这种边界脆弱性并非源于平滑运动区间内的均匀漂移——平滑区间在局部仍保持收缩稳定——而是特定地出现在物理接触边界和决策分支边界处；在这些位置进行针对性干预即可奏效，无需缩短平滑区域的执行范围。在执行过程中，滞后会在弯曲轮缘上引起打滑，而初始指腹压缩会掩盖未见的关节摩擦；在触碰前限制延迟增益，并在压缩后通过闭合回撤探测位移，可将异步完成率从41.4%提升至90.6%，并将峰值限位挡板力从45...

    arXiv:2611.35684v1 Announce Type: cross  Abstract: Foundation models for robot manipulation bridge slow inference and fast control by executing a chunk of future actions open-loop per query, yet frequently fail during fine contact, unseen resistance, and retries. Existing remedies assume open-loop errors accumulate uniformly over time, globally shortening horizons or averaging overlapping predictions. We show that this boundary fragility arises not from uniform drift across smooth motion regimes, which remain locally contractive, but specifically across physical contact boundaries and decision branching boundaries, where targeted interventions suffice without shortening smooth interiors. During execution, lag induces slip on curved rims while initial finger-pad compression masks unseen joint friction; bounding delayed gain before touch and probing post-compression displacement with closure withdrawal lifts asynchronous completion from 41.4% to 90.6% and cuts peak backstop force from 45
    
[^337]: ANN到SNN转换的新视角：面向神经形态推理的硬件对齐多阈值神经元动力学

    A New Perspective on ANN-to-SNN Conversion: Hardware-Aligned Multi-Threshold Neuron Dynamics for Neuromorphic Inference

    [https://arxiv.org/abs/2611.30277](https://arxiv.org/abs/2611.30277)

    该论文提出PRIME框架，从硬件数据表示的视角重新设计多阈值并发脉冲神经元动力学，以残差膜电位放大机制替代传统率编码，消除ANN到SNN转换中的信息与计算冗余，在保证精度的同时提升神经形态推理效率。

    

    通过在多个时间步上累积脉冲，率编码（rate coding）能够近似人工神经网络（ANN）的实值激活值，这一原理支撑了众多ANN到SNN的转换方法。然而，转换后的SNN相比原始ANN通常会产生精度损失。现有方法要么增加时间步数量，要么引入更复杂的神经元动力学来缩小这一精度差距。但这两种方式最终都导致相同的结果：信息冗余或计算冗余，从而造成效率下降。为解决这一问题，我们提出PRIME（Potential-Residual Integration for Multi-threshold Encoding，面向多阈值编码的电位-残差集成），一个从硬件数据表示视角重新设计的多阈值并发脉冲神经元框架：a) 我们引入残差膜电位放大（RMPA）机制，用其替代率编码……（摘要内容在此处被截断）

    arXiv:2611.30277v1 Announce Type: cross  Abstract: By accumulating spikes over multiple timesteps, rate coding approximates the real-valued activations of an ANN, a principle that underpins numerous ANN-to-SNN conversion methods. However, the converted SNNs typically incur loss in accuracy compared to the original ANN. Existing methods either increase a number of timesteps or introduce more complex neuronal dynamics to reduce this accuracy gap. Yet, both approaches ultimately lead to the same outcome: redundancy either in information or in computation, thereby suffering from efficiency degradation. To address this issue, we propose \textbf{PRIME} (\underline{P}otential-\underline{R}esidual \underline{I}ntegration for \underline{M}ulti-threshold \underline{E}ncoding), a multi-threshold concurrent spiking neuron framework redesigned from a hardware data representation perspective:a) We introduce the Residual Membrane Potential Amplification (RMPA) mechanism, which replaces rate coding wi
    
[^338]: 基于知识增强结构化推理的神经退行性疾病鉴别诊断

    Neurodegenerative Differential Diagnosis with Knowledge-enhanced Structural Reasoning

    [https://arxiv.org/abs/2611.27427](https://arxiv.org/abs/2611.27427)

    提出了知识增强结构化推理框架KnowSR，通过将多模态患者表征与基于文献的疾病知识库（疾病原型、带符号证据方向和两两诊断关系）对齐，注入结构化疾病证据并在稀疏鉴别图上进行关系推理，从而提升神经退行性疾病的鉴别诊断能力。

    

    由于神经退行性疾病的临床表现相互重叠，且多模态观测数据异构且常常不完整，其准确的鉴别诊断仍然充满挑战。现有的多模态模型虽然能够整合影像与临床测量数据，但往往忽视了疾病特异性的证据模式以及竞争性诊断之间的两两关系。因此，我们提出了知识增强结构化推理，将多模态患者表征与一个基于文献构建的知识库对齐，该知识库包含疾病原型、带符号的证据方向以及两两诊断关系。具体而言，在KnowSR中，患者特定的知识对齐与目标感知池化注入结构化的疾病证据，而锚定关系推理则在稀疏的鉴别图上协调两两诊断边界，从而共同增强鉴别诊断能力。在大量实验中，KnowSR……

    arXiv:2611.27427v1 Announce Type: cross  Abstract: Accurate differential diagnosis of neurodegenerative disorders remains challenging due to overlapping clinical manifestations and heterogeneous, often incomplete multimodal observations. Existing multimodal models can integrate imaging and clinical measurements but often overlook disease-specific evidence patterns and pairwise relations among competing diagnoses. We therefore propose Knowledge-enhanced Structural Reasoning (KnowSR), which aligns multimodal patient representations with a literature-grounded knowledge bank of disease prototypes, signed evidence directions, and pairwise diagnostic relations. Specifically, in KnowSR, patient-specific knowledge alignment and target-aware pooling inject structured disease evidence, while anchored relational reasoning reconciles pairwise diagnostic margins over a sparse differential graph, thereby collectively enhancing differential diagnostic capability. Across extensive experiments, KnowSR 
    
[^339]: MADJEPA：用于医学异常检测的增强型多阶段联合嵌入预测架构

    MADJEPA: Enhanced Multi-Stage Joint-Embedding Predictive Architecture for Medical Anomaly Detection

    [https://arxiv.org/abs/2611.25194](https://arxiv.org/abs/2611.25194)

    该论文提出了MADJEPA，一种基于增强型多阶段联合嵌入预测架构的医学图像异常检测器，通过I-JEPA训练、目标编码器蒸馏和伪异常分类的多阶段训练流程，仅使用健康患者数据即可学习正常性的强表征并实现鲁棒的异常检测。

    

    医学图像中的异常检测是一项复杂的任务，需要仅使用健康患者的数据来开发一个鲁棒的模型。在无法获得标注数据的情况下，现代方法通常采用自监督学习来获得正常性的模型。由于世界模型有望为其环境构建强大的内部表征，我们认为它们是医学异常检测环境（即对健康患者的医学检查）的合适候选。为此，我们提出了MADJEPA，一种基于增强型多阶段联合嵌入预测架构（JEPA）的医学异常检测器。我们设计了一个多阶段训练流程来构建鲁棒的检测器：（1）基于图像的JEPA（I-JEPA）训练旨在学习正常训练数据的强表征；（2）目标编码器蒸馏旨在调节I-JEPA表征对异常数据的过度泛化；（3）伪异常分类旨在……（原文在此处截断）

    arXiv:2611.25194v1 Announce Type: cross  Abstract: Anomaly detection in medical images is a complex task, requiring the development of a robust model using only healthy patient data. Without access to labeled data, modern approaches typically employ self-supervised learning to obtain a model of normality. Since world models promise to build strong internal representations of their environment, we consider them as suitable candidates for the medical anomaly detection environment, namely medical investigations of healthy patients. To this end, we propose MADJEPA, a medical anomaly detector based on an enhanced multi-stage joint-embedding predictive architecture (JEPA). We design a multi-stage training pipeline to produce a robust detector: (1) image-based JEPA (I-JEPA) training aims to learn a strong representation of normal training data; (2) target encoder distillation aims to modulate over-generalization of I-JEPA representations to abnormal data; (3) pseudo-anomaly classification aim
    
[^340]: PBit1：每个参数一个可编程P比特——预训练网络的有限控制表示

    PBit1: One Programmable P-Bit per Parameter - A Finite-Control Representation of Pretrained Networks

    [https://arxiv.org/abs/2611.19588](https://arxiv.org/abs/2611.19588)

    PBit1为预训练网络的每个学习参数分配一个可编程p比特，通过12比特命令设置概率、共享仿射范围映射和时序观测重建权重，在无需微调的情况下以极小的质量损失（如GPT-2困惑度仅增加0.66%）实现了整模型的有限控制表示，并通过敏感度策略将重建观测次数减少41.7%。

    

    我们提出了PBit1，这是一种预训练神经网络的有限控制表示方法，它为每个已学习参数分配一个可编程的p比特。一个12比特的命令用于设置其概率，一个共享的仿射范围将该概率映射到权重域，并通过时间上的多次观测来重建权重以进行推理。算子感知的范围分组和基于敏感度的采样分配使该表示能够自适应于网络结构。在五次独立权重抽取、每个标量32,768次观测的条件下，所选配置在GPT-2、DistilBERT和LFM3-1.7B上保持了任务质量，所有已学习标量均被转换且无需任何微调。GPT-2和LFM3的困惑度分别增加约0.66%和0.26%，DistilBERT的准确率从87.51%变为87.49%。基于敏感度的策略在保持质量标准的同时，将GPT-2的重建观测次数减少了41.7%。完整模型评估会复用重建的权重

    arXiv:2611.19588v1 Announce Type: cross  Abstract: We introduce PBit1, a finite-control representation of pretrained neural networks that assigns one programmable p-bit to each learned parameter. A 12-bit command sets its probability, a shared affine range maps that probability to the weight domain, and temporal observations reconstruct the weight for inference. Operator-aware range grouping and sensitivity-based sampling allocation adapt the representation to the network. Across five independent weight draws at 32,768 observations per scalar, selected configurations preserve task quality in GPT-2, DistilBERT, and LFM3-1.7B with every learned scalar converted and no fine-tuning. GPT-2 and LFM3 perplexity increase by approximately 0.66% and 0.26%, respectively, while DistilBERT accuracy changes from 87.51% to 87.49%. A sensitivity-based policy reduces GPT-2 reconstruction observations by 41.7% while retaining the quality criterion. Complete-model evaluations reuse reconstructed weights 
    
[^341]: MechFoundry：一个提出并执行真实世界物体工程分析与优化的智能体循环

    MechFoundry: An agentic loop that poses and performs engineering analyses and optimization of real-world objects

    [https://arxiv.org/abs/2611.14571](https://arxiv.org/abs/2611.14571)

    MechFoundry构建了一个无需人类参与的智能体循环，能够从物体的文字描述出发，自动完成形状生成、载荷工况设定、材料分配、非线性结构求解与设计优化的完整工程分析流程。

    

    AI智能体之所以能够自动化软件工程，是因为编译器或测试套件可以验证代码是否实现了用户或智能体的意图。然而在工程分析中，计算之前的步骤很少有易于验证的检查环节：对设计或物体进行建模、决定其使用方式、确定支撑和载荷的施加位置、以及确定每个部件所用的材料。因此，人类专家需要做出这些决策、执行这些步骤并判断结果，且每次只能处理一个物体。我们提出了MechFoundry，这是一个与定制软件相结合的智能体循环，能够在无人参与的情况下自动化真实世界物体的结构分析。从物体的文字描述出发，它生成形状、提出与物体使用方式相关的载荷工况、为每个部件分配材料、求解非线性结构响应，并根据所承受的载荷改进设计。一个基于自适应……构建的可微分GPU求解器（摘要原文在此处截断）

    arXiv:2611.14571v1 Announce Type: cross  Abstract: AI agents can automate software engineering because a compiler or a test suite checks that the code does what the user or the agent intended. In engineering analysis, however, the steps that precede the computation have few easily verifiable checks: modeling a design or an object, deciding how it is used, where supports and loads are applied, and what material each part is made of. A human expert therefore makes these decisions, carries out the steps, and judges the result, one object at a time. We present MechFoundry, an agentic loop coupled with bespoke software that automates structural analyses of real-world objects without a human in the loop. From an object's lexical description, it generates a shape, poses a loading case relevant to how the object is used, assigns a material to each part, solves the nonlinear structural response, and improves the design against the loads it carries. A differentiable GPU solver built on an adapti
    
[^342]: 没有任何有限规则手册能够认证所有安全程序：AI代理把关的不可能性定理

    No finite rulebook can certify every safe program: an impossibility theorem for gatekeeping AI agents

    [https://arxiv.org/abs/2611.13367](https://arxiv.org/abs/2611.13367)

    本文证明了一个不可能性定理：由于机器可检验的证据只能确认有限记录所能确定的内容，而“从不”与“最终”类性质无法被有限记录确定，因此不存在完备的有限规则手册能认证所有安全程序——禁止性规则只能单向地发现违规却无法永久放行安全程序，保密性与响应性规则则连违规都无法可靠判定。

    

    一个AI助手编写小程序，而把关者必须仅凭代码决定每个程序能否运行。假设规则是固定的：绝不执行被禁止的操作、绝不让输出依赖于秘密、最终总要给出回答。若每条规则都必须有机器能在有限时间内检验的证据支持，那么两本规则手册——一本列出允许的内容、一本列出禁止的内容——能否同时做到完备？我们证明它们不能。可检验的证据只能确立有限记录所能确定的事情，而“从不”与“最终”永远不会被有限记录所确定。对于禁止性规则，失败是单方面的：每一次违规都可以通过监视被发现，但没有任何安全程序能够被永久放行；而对于保密性和响应性，双方都无法判定。我们精确刻画了证据究竟能够确认哪些关于可见行为的规则，并证明任何n比特的可靠规则手册都会遗漏一个大约n比特的合规程序。

    arXiv:2611.13367v1 Announce Type: new  Abstract: An AI assistant writes small programs, and a gatekeeper must decide, from the code alone, whether each one may run. Suppose the rules are fixed: never perform a forbidden action, never let the output depend on a secret, always answer eventually. Can two rulebooks, one listing what is allowed and one listing what is not, both be complete, if every rule must be backed by evidence that a machine can check in finite time? We prove that they cannot. Checkable evidence can only establish what a finite record settles, and ``never'' and ``eventually'' are never settled by a finite record. For prohibitions the failure is one-sided: every violation can be caught by watching, but no safe program can be cleared for good. For confidentiality and responsiveness, neither side can be. We characterise exactly which rules about visible behaviour evidence can confirm, and we show that any sound rulebook of $n$ bits omits a compliant program of about $n$ bi
    
[^343]: PharmAgents2：迈向自主的端到端药物发现

    PharmAgents2: Towards Autonomous End-to-End Drug Discovery

    [https://arxiv.org/abs/2611.07653](https://arxiv.org/abs/2611.07653)

    该论文提出了PharmAgents2——一个将Paper2Skill知识提取与自我扩展式并行探索相结合的自主端到端药物发现系统，在新基准PharmAgents-Bench v0.1及三项真实世界研究中均取得了领先表现。

    

    药物发现需要在广阔的研究空间中进行持续的科学决策。我们提出了PharmAgents2，一个用于端到端药物发现的自主系统，它将知识增强的决策与有组织的大规模探索相结合。Paper2Skill从公开来源中提取可迁移的科学决策知识，并与专家开发的技能共同支持研究决策。自我扩展发现通过并行智能体来扩展探索，这些智能体继承研究上下文和决策能力，涵盖靶点、科学假设和发现策略。我们引入了PharmAgents-Bench v0.1，包含九个决策场景中的121个问题以及三个端到端任务，并采用专家定义的过程评估标准进行评估。PharmAgents2在大多数决策类别中优于所评估的基线方法，并在所有三个端到端任务上获得了最高的过程得分。在三项真实世界研究中，系统……

    arXiv:2611.07653v1 Announce Type: new  Abstract: Drug discovery requires continuous scientific decision-making across a vast research space. We introduce PharmAgents2, an autonomous system for end-to-end drug discovery that combines knowledge-enhanced decision-making with organized large-scale exploration. Paper2Skill extracts transferable scientific decision knowledge from public sources and, together with expert-developed skills, supports research decisions. Self-Scaling Discovery expands exploration through parallel agents inheriting research context and decision-making capabilities across targets, scientific hypotheses, and discovery strategies. We introduce PharmAgents-Bench v0.1, comprising 121 questions across nine decision scenarios and three end-to-end tasks assessed with expert-defined process rubrics. PharmAgents2 outperforms evaluated baselines in most decision categories and achieves the highest process scores on all three end-to-end tasks. In three real-world studies, aut
    
[^344]: LatentTriad：面向恶意智能体技能检测的动作前风险表征

    LatentTriad: Pre-Action Risk Representations for Malicious Agent Skill Detection

    [https://arxiv.org/abs/2611.05088](https://arxiv.org/abs/2611.05088)

    LatentTriad 的核心创新在于：不依赖字符串模式匹配或昂贵的动态执行，而是在输出 token 被执行之前直接探测大语言模型隐藏层中的动作前风险表征，从而以轻量、可扩展的方式在大规模技能生态中检测恶意智能体技能。

    

    大语言模型智能体正越来越多地通过可复用技能进行扩展。智能体技能正成为扩展智能体能力的关键接口，但同时也引入了新的攻击面，可能导致安全违规。在生态系统规模上检测恶意技能仍然具有挑战性。现有方法大致分为静态检测和动态检测两类。基于关键词的静态方法可能产生较高的误报率；动态方法则需要代价高昂的执行过程，限制了其向大型技能仓库（例如 SkillsMP 索引了超过 318 万个公开的 SKILL.md 文件）扩展的可伸缩性。这带来了一个关键挑战：既要捕捉真正的恶意行为，又要保持轻量级和可扩展性。我们提出了 LatentTriad。我们的核心洞察是不依赖字符串模式匹配，而是在输出 token 被执行之前探测模型的隐藏表征。具体而言，我们发现某个操作是否与可信的……（摘要在此处被截断）

    arXiv:2611.05088v2 Announce Type: replace  Abstract: Large language model agents are increasingly extended with reusable skills. Agent skills are becoming a key interface for extending agent capabilities, but also introduce new attack surfaces that enable security violations. Detecting malicious skills at ecosystem scale remains challenging. Existing approaches broadly fall into static and dynamic detection. Keyword-based static methods can incur high false-positive rates. Dynamic methods require costly execution, limiting scalability to large skill repositories (e.g., SkillsMP indexes over 3.18 million public SKILL.md files). This creates a key challenge: capturing the true malicious behavior while remaining lightweight and scalable. We introduce LatentTriad. Rather than relying on string-pattern matching, our key insight is to probe the model's hidden representations before the output tokens are executed. Specifically, we find that whether an operation is consistent with the trusted 
    
[^345]: 超高速率量子LDPC码的快速精准神经分诊译码

    Fast and accurate neural triage decoding of ultra-high-rate quantum LDPC codes

    [https://arxiv.org/abs/2610.40490](https://arxiv.org/abs/2610.40490)

    该论文提出“神经分诊译码”框架，利用综合征一致性自适应分配神经网络的计算量，首次实现了超高速率量子LDPC码的快速且高精度译码，为容错量子计算提供了低延迟的实用译码方案。

    

    量子纠错对于容错量子计算至关重要。高速率量子低密度奇偶校验码已成为降低量子纠错中巨大物理量子比特开销的一种有前景的方法，能够在大约一千个物理数据量子比特的码块中实现超过1/2的编码率。然而，其实际应用需要兼具高精度和低延迟的译码器，以跟上量子硬件的运行速度。现有的高速率qLDPC码译码器虽然可以达到高精度，但往往带来较大的计算延迟，而神经网络译码器尚未在高速率qLDPC码上得到验证。在此，我们提出了“神经分诊译码”框架，该框架利用综合征一致性来自适应地分配神经计算。局部神经消息传递网络快速预测错误校正，额外的迭代用于消除残余综合征……（原文摘要在此处截断）

    arXiv:2610.40490v1 Announce Type: cross  Abstract: Quantum error correction is essential for fault-tolerant quantum computing. High-rate quantum low-density parity-check (qLDPC) codes have emerged as a promising approach to reducing the substantial physical qubit overhead of quantum error correction, enabling encoding rates exceeding $1/2$ in blocks of approximately one thousand physical data qubits. However, their practical implementation requires decoders that combine high accuracy with low latency to keep pace with quantum hardware. Existing decoders of high-rate qLDPC codes can achieve high accuracy but often incur substantial computational latency, whereas neural network decoders have yet to be demonstrated for high-rate qLDPC codes. Here, we introduce \emph{neural triage decoding}, a framework that uses syndrome consistency to adaptively allocate neural computation. A local neural message-passing network rapidly predicts error corrections, additional iterations reduce residual sy
    
[^346]: 为什么大语言模型会自信地犯错？通过因果注意力头干预纠正过度自信错误

    Why Are LLMs Confidently Wrong? Correcting Overconfident Errors via Causal Head Intervention

    [https://arxiv.org/abs/2610.34994](https://arxiv.org/abs/2610.34994)

    提出CoCHI框架，通过识别并干预导致过度自信错误的模型内部因果注意力头，从机制层面改善大语言模型的校准，在保留正确预测的同时减少过度自信错误。

    

    现代大语言模型（LLM）常常表现出过度自信的错误，对不正确的预测赋予很高的置信度，从而削弱了其在实际应用中的可靠性。现有的校准方法通常依赖于事后调整或重新训练，仅在输出层面进行操作，而未能解决错误校准的根本原因。我们提出了CoCHI（面向类别的因果注意力头干预），这是一个通过识别并干预负责不同置信行为的内部组件来改善校准的框架。通过从正确性-置信度模式的角度分析预测，CoCHI能够对模型内部进行有针对性的干预，在减少过度自信错误的同时保留正确的预测。我们的方法从机制角度审视校准问题，将可靠性归因于模型中可识别的内部结构，而不是将其视为输出层面的问题。在多个大语言模型上的实验……

    arXiv:2610.34994v1 Announce Type: new  Abstract: Modern large language models (LLMs) often exhibit overconfident errors, assigning high confidence to incorrect predictions and thereby undermining reliability in real-world use. Existing calibration methods typically rely on post-hoc adjustment or retraining, operating at the output level without addressing the underlying causes of miscalibration. We propose CoCHI, (Class-oriented Causal Head Intervention), a framework that improves calibration by identifying and intervening on internal components responsible for distinct confidence behaviours. By analysing predictions through correctness-confidence patterns, CoCHI enables targeted intervention on model internals, reducing overconfident errors while preserving correct predictions. Our approach provides a mechanistic perspective on calibration, linking reliability to identifiable structures within the model rather than treating it as an output-level issue. Experiments across multiple LLMs
    
[^347]: 从文字到属性：面向智能体原生科学、用 ARATest 检验研究论断

    From Prose to Properties: Testing Research Claims with ARATest for Agent-Native Science

    [https://arxiv.org/abs/2610.30495](https://arxiv.org/abs/2610.30495)

    该论文提出 ARATest，一个基于属性的测试库，通过将研究论断抽象为可执行的“属性骨架”并配合类型化声明、共享案例类型和三值判定语义进行自动化检验，使 AI 智能体产生的研究论断变得可测试、可证伪，从而解决验证速度跟不上论断产出速度的问题。

    

    AI 智能体现在能够运行实验并报告发现，因此研究产生论断的速度已经超过了研究者能够核查的速度。每个实证论断都隐含着一个必须在其所有案例上成立的属性，但它只用文字来陈述这一属性。如果没有明确的属性，任何测试都无法判定哪些证据可以证伪一个论断，因此验证无法跟上智能体产生论断的速度。为了使论断可测试，我们通过抽象出论断的“属性骨架”来近似论断的语义——属性骨架是一种在多个论断中反复出现的参数化关系。我们提出了 ARATest，一个基于属性的测试库，它将这些骨架作为可执行测试进行检验。类型化声明将论断绑定到骨架上，并固定该论断所比较的量、案例、范围和数值策略。共享的案例类型使每个生成器都以论断的统计单位提供案例。三值语义为每个属性赋予三种判定结果之一：成立、被违反或不确定。

    arXiv:2610.30495v1 Announce Type: cross  Abstract: AI agents now run experiments and report findings, so research produces claims faster than researchers can check them. Each empirical claim implies a property that must hold over its cases, but it states that property only in prose. Without an explicit property, no test can decide which evidence would falsify a claim, so validation cannot keep pace with the claims agents produce. To make claims testable, we approximate a claim's semantics by abstracting its property skeleton, a parameterized relation that recurs across claims. We present ARATest, a property-based testing library that checks these skeletons as executable tests. A typed declaration binds a claim to a skeleton and fixes the claim's compared quantities, cases, scope, and numerical policy. A shared case type makes every generator supply cases in the claim's statistical unit. A three-valued semantics assigns each property one of three verdicts: holds, violated, or inconclusi
    
[^348]: RefCraft：通过网页开发对视觉参考条件化的智能体生成进行基准测试

    RefCraft: Benchmarking Visual-Reference-Conditioned Agentic Generation through Web Development

    [https://arxiv.org/abs/2610.26826](https://arxiv.org/abs/2610.26826)

    该论文提出了RefCraft基准，包含300个将自然语言指令与参考网页截图相结合的多模态网页开发任务，用于评估智能体选择性地解读视觉参考并迭代优化生成结果的能力。

    

    arXiv:2610.26826v2 公告类型：replace-cross 摘要：除了基本的工具使用和编程技能之外，如何有效地将视觉参考融入智能体生成过程，对于将AI智能体应用于现实世界的生产力任务同样至关重要。我们通过网页开发来研究这一关键能力——这是一个实用且易于评估的场景，但现有基准在此方面大多仍停留在理想化状态：它们通常专注于重建视觉目标或仅根据文本指令生成网页，而忽视了基于视觉示例进行开发这一更为常见的工作流程。具体而言，我们提出了RefCraft，一个包含300个真实多模态网页开发任务的基准，这些任务将自然语言指令与一至五个参考网页的截图相结合。智能体必须在渲染输出时选择性地解读和利用这些参考，同时进行视觉检查并迭代优化其产物。我们使用独立的评估方法来评估所产生的开放式结果。

    arXiv:2610.26826v2 Announce Type: replace-cross  Abstract: Beyond basic tool use and coding skills, effectively incorporating visual references into agentic generation is equally essential for applying AI agents to real-world productivity tasks. We study this crucial capability through webpage development, a practical and readily evaluable setting in which existing benchmarks remain largely idealized: they typically focus on reconstructing visual targets or generating webpages from textual instructions alone, overlooking the more common workflow of developing from visual examples. Specifically, we introduce RefCraft, a benchmark comprising 300 realistic multimodal webpage-development tasks that combine natural-language instructions with screenshots from one to five reference webpages. Agents must selectively interpret and utilize these references while rendering, visually inspecting, and iteratively refining their outputs. We evaluate the resulting open-ended artifacts using independen
    
[^349]: 大规模生物医学RAG：语料库规模扩展、文档表示与效率权衡

    Large-scale biomedical RAG: Corpus scaling, document representation, and efficiency trade-offs

    [https://arxiv.org/abs/2610.26339](https://arxiv.org/abs/2610.26339)

    该论文通过控制性实验系统研究了语料库规模扩展对生物医学RAG系统的影响，发现小规模语料下的优势在大规模下未必持续存在，且摘要与全文表示的优劣取决于证据对齐情况，为大规模生物医学RAG系统的文档表示选择与效率权衡提供了实证指导。

    

    生物医学检索增强生成（RAG）系统通常仅在单一语料库规模下进行评估，这使得其结论在语料集合增长后是否依然成立成为一个悬而未决的问题。我们提出了一项控制性研究，在保留相关文档的同时逐步扩展检索集合，比较了摘要、扁平全文和层次化文档表示在检索、重排序、多选题问答（MCQA）、延迟和存储等方面的表现。在小规模语料集合上观察到的优势在更大规模下并不总是保持，重排序带来的收益也取决于具体语料库。RAG在五个外部生物医学基准上提升了四个生成器配置中的三个，平均提升高达9.6个百分点；在领域内保留测试集上则提升了全部四个配置，提升幅度为10.2至30.3个百分点。当参考证据与摘要对齐时，摘要检索效果最佳；而当证据更为丰富时，全文表示则表现更强。

    arXiv:2610.26339v2 Announce Type: replace-cross  Abstract: Biomedical retrieval-augmented generation (RAG) systems are usually evaluated at a single corpus size, leaving open whether their conclusions hold as collections grow. We present a controlled study that progressively expands retrieval collections while retaining the relevant documents, comparing abstract, flat full-text, and hierarchical representations across retrieval, reranking, multiple-choice question answering (MCQA), latency, and storage. Advantages observed on small collections did not consistently persist at larger scales, and the benefit of reranking depended on the corpus. RAG improved three of four generator configurations on five external biomedical benchmarks, by up to 9.6 percentage points on average, and all four on an in-domain held-out test set, by 10.2-30.3 points. Abstract retrieval worked best when reference evidence was abstract-aligned, whereas full-text representations were stronger when richer evidence 
    
[^350]: 揭示基准测试分数所隐藏的内容：利用可及性画像联合衡量大语言模型能力的广度与可靠性

    Revealing what benchmark scores hide: Jointly measuring the breadth and reliability of LLM capabilities using accessibility profiles

    [https://arxiv.org/abs/2610.24957](https://arxiv.org/abs/2610.24957)

    该论文提出“可及性”概念——即模型在语义等价的多种问题表述下成功的概率——并通过其分布同时刻画大语言模型能力的广度与可靠性，揭示传统基准测试单一分数所掩盖的能力结构差异。

    

    语言模型基准测试对每个问题仅依据一种固定措辞给出单一结果，尽管同一个请求本身可以用许多等价的方式表达。我们认为，真正应关注的量不应是单一措辞下的正确性，而应是“询问的可及性”，我们将其定义为模型在保持语义不变的多种表述下成功的概率。可及性在各询问上的分布揭示了一种被准确率以及现有最佳、最差或平均情况提示分数所掩盖的结构：模型的能力在多大广度上覆盖各类询问，以及这些能力能以多高的可靠性被激发出来。两个模型可能拥有相同的平均表现，但其中一个在更多询问上不可靠地成功，而另一个在更少询问上成功却更加一致，这将导致截然相反的模型偏好，具体取决于任务允许通过多次重试直至成功，还是……

    arXiv:2610.24957v2 Announce Type: replace  Abstract: Language model benchmarks assign each question a single outcome from one fixed wording, even though the same underlying request can be expressed in many equivalent ways. We argue that the quantity of interest should therefore not be correctness on one wording, but the accessibility of an inquiry, which we define as the probability that a model succeeds across meaning-preserving formulations. The distribution of accessibility across inquiries reveals a structure that accuracy and existing best-, worst-, or average-case prompt scores collapse: how broadly a model's capabilities extend across inquiries and how dependably those capabilities can be elicited. Two models can have the same average performance while one succeeds across more inquiries unreliably and the other succeeds across fewer inquiries but more consistently, leading to opposite preferences depending on whether the task allows multiple retries until one success or when rep
    
[^351]: 当编辑意图被分裂时：针对大型图像编辑模型的跨模态越狱攻击

    When the Editing Intent Is Split: A Cross-Modal Jailbreak Attack for Large Image Editing Models

    [https://arxiv.org/abs/2610.23909](https://arxiv.org/abs/2610.23909)

    提出了分裂意图越狱攻击（SIJA），通过将有害编辑意图分裂到文本与视觉两个模态中规避安全检测，成功攻破最先进的图像编辑模型，攻击成功率最高达91.38%，并发布了配套的安全评估基准SI2ESBench。

    

    大型图像编辑模型越来越多地从文本和视觉两种输入中推断编辑意图，当有害意图分散分布于多个模态之间时，由此产生了一个尚未被充分探索的安全风险。在本研究中，我们对这种分裂意图漏洞进行了形式化定义，并提出了分裂意图越狱攻击（SIJA），该攻击以非对称方式分布不安全的编辑意图：在文本中指定编辑对象，同时通过辅助提示中的图形化视觉语义来隐藏安全关键的操作和规范。为了系统地研究这一威胁，我们引入了分裂意图图像编辑安全基准（SI2ESBench），用于在分裂意图输入条件下评估图像编辑模型。在具有代表性的商业和开源模型上进行的大量实验表明，SIJA能够有效攻破最先进的图像编辑系统，在GPT Image 2上达到68.28%的攻击成功率（ASR），在Qwen-Image-3.0-Pro上达到91.38%的攻击成功率。我们的结果

    arXiv:2610.23909v2 Announce Type: replace-cross  Abstract: Large image editing models increasingly infer editing intent from both textual and visual inputs, creating an underexplored safety risk when harmful intent is distributed across modalities. In this work, we formalize this split-intent vulnerability and propose the Split-Intent Jailbreak Attack (SIJA), which asymmetrically distributes an unsafe editing intent by specifying the editing referent in text while concealing the safety-critical action and specification through graphical visual semantics in an auxiliary cue. To systematically study this threat, we introduce the Split-Intent Image Editing Safety Benchmark (SI2ESBench) for evaluating image editing models under split-intent inputs. Extensive experiments on representative commercial and open-source models demonstrate that SIJA effectively compromises state-of-the-art image editing systems, achieving ASRs of 68.28% on GPT Image 2 and 91.38% on Qwen-Image-3.0-Pro. Our results
    
[^352]: 重新思考GRPO在大型推理模型安全对齐中的应用

    Rethinking GRPO for Large Reasoning Model Safety Alignment

    [https://arxiv.org/abs/2610.23085](https://arxiv.org/abs/2610.23085)

    本文揭示了GRPO用于安全对齐时的优势坍缩和不安全多样化两种失败模式，并提出包含安全信号恢复（SSR）与安全-效用解耦对齐（SUDA）的Beacon方法来恢复安全学习信号，提升大型推理模型的安全性。

    

    大型推理模型（LRMs）具备强大的推理能力，但在输出安全性方面仍存在脆弱性。尽管组相对策略优化（GRPO）被广泛用于安全对齐，但其基于组的相对优化可能无法提供足够的安全导向学习信号。在本文中，我们识别出两种失败模式：优势坍缩，即同质化的采样组导致优势信号消失；以及不安全多样化，即不安全行为持续存在并变得日益多样化。我们的理论分析表明，行为一致性会削弱组内的安全对比，而当相对信号消失时，熵正则化会加剧不安全响应的多样化。为应对这些挑战，我们提出了Beacon方法，包含安全信号恢复（SSR）和安全-效用解耦对齐（SUDA）两个部分。SSR结合优势引导的轨迹过滤和安全参考监督，以恢复有效的安全学习信号……（摘要内容在此处截断）

    arXiv:2610.23085v1 Announce Type: new  Abstract: Large reasoning models (LRMs) exhibit strong reasoning capabilities but remain vulnerable to unsafe outputs. While Group Relative Policy Optimization (GRPO) is widely used for safety alignment, its group-relative optimization may provide insufficient safety-directed learning signals. In this paper, we identify two failure modes: advantage collapse, where homogeneous rollout groups yield vanishing advantages, and unsafe diversification, where unsafe behaviors persist and become increasingly diverse. Our theoretical analysis reveals that behavioral consistency weakens within-group safety contrasts, while entropy regularization can diversify unsafe responses when relative signals vanish. To address these challenges, we propose Beacon, comprising Safety Signal Recovery (SSR) and Safety-Utility Decoupled Alignment (SUDA). SSR combines advantage-guided trajectory filtering and safe reference supervision to recover effective safety learning sig
    
[^353]: 从不可靠到可用：分解大语言模型实体抽取中的失败模式与置信度信号——来自网络威胁情报的证据

    From Unreliable to Usable: Decomposing Failure Modes and Confidence Signals in LLM Entity Extraction - Evidence from Cyber Threat Intelligence

    [https://arxiv.org/abs/2610.20417](https://arxiv.org/abs/2610.20417)

    该论文通过对新一代低成本与旗舰级大语言模型在354个网络威胁情报事件上的预注册冻结评估，发现实体抽取的不可靠性在所有模型层级均持续存在（精确率仅0.03-0.34且校准误差高达0.53-0.94），并揭示主导性失败并非幻觉，同时探索了置信度信号能否将不可靠输出转化为可用输出。

    

    对大型语言模型（LLM）从全文长文档中抽取信息的审计报告显示其严重不可靠，由此留下两个悬而未决的问题：失败究竟由什么构成，以及置信度信号能否将不可靠的输出转化为可用的输出。我们对两代新型低成本大语言模型（DeepSeek-V4-Flash、GLM-5.3-Flash）以及一个旗舰级对照模型（GPT-6.1-Sol）进行了预注册且完全冻结的评估，语料库为包含354个事件攻击行动的公开数据集（315份独立报告，630次模型-报告评估），并从三个方面进行评分：相对于金标准的抽取质量、置信度校准程度，以及对单句扰动的鲁棒性。研究得出三个发现。（1）不可靠性在各个模型层级均持续存在：在两个数据划分上，微观精确率仅为0.03-0.34，口头表述的校准误差（ECE）高达0.53-0.94；这一差距在旗舰级模型上也未消除。（2）主导性失败并非幻觉：通过一次完整的提及普查加上对360个抽样候选项的三层标注……

    arXiv:2610.20417v1 Announce Type: new  Abstract: Audits of large language model (LLM) extraction from full-length documents report severe unreliability, leaving two questions open: what the failures actually consist of, and whether confidence signals can turn unreliable output into usable output. We run a preregistered, fully frozen evaluation of two new-generation low-cost LLMs (DeepSeek-V4-Flash, GLM-5.3-Flash) with a flagship-tier control (GPT-6.1-Sol) on a public corpus of 354 incident campaigns (315 unique reports, 630 model-report evaluations), scoring extraction quality against gold, confidence calibration, and robustness to single-sentence perturbations. Three findings emerge. (1) Unreliability persists across tiers: micro precision is 0.03-0.34 and verbalized calibration error (ECE) 0.53-0.94 across both splits; the gap does not close at the flagship tier. (2) The dominant failure is not hallucination: a full mention census plus a three-tier annotation of 360 sampled candidate
    
[^354]: 重新思考预测视野：在少步MeanFlow中解耦模型查询与状态更新

    Rethinking Prediction Horizons: Decoupling Model Queries from State Updates in Few-Step MeanFlow

    [https://arxiv.org/abs/2610.20071](https://arxiv.org/abs/2610.20071)

    该论文在少步MeanFlow采样中解耦了模型查询区间与状态更新时长，发现预测视野对生成质量的影响并非仅由查询时间决定，还依赖于进入查询的状态分布——中点视野收益随早期引导设置的变化可从0.109显著增大至1.308 FID。

    

    MeanFlow预测区间平均速度，但传统的少步采样将模型查询的区间与状态更新的持续时间绑定在一起。我们在推理阶段将这两个量分离，在固定模型、更新网格和查询次数的同时改变预测视野。我们的核心发现是：视野的响应同时取决于查询位置以及进入该查询的状态。在七个独立训练的CIFAR-10检查点（分类器自由引导CFG尺度为2）上，较长的视野在早期步骤会恶化FID，但在中点处会改善FID。为了探究是否仅查询时间决定了这一响应，我们固定中点查询以及当前/后续引导，仅改变较早的CFG。在五个先前研究过的检查点上的保留因子实验结果中，中点视野的平均收益从0.109 FID增加到1.308 FID，表明其对输入状态分布具有敏感性。一个冻结的……（摘要在此处截断）

    arXiv:2610.20071v1 Announce Type: new  Abstract: MeanFlow predicts interval-average velocities, but conventional few-step sampling ties the interval queried from the model to the duration of the state update. We separate these two quantities at inference, fixing the model, update grid, and number of queries while varying the prediction horizon. Our central finding is that the horizon response depends on both query position and the states entering that query. Across seven independently trained CIFAR-10 checkpoints at classifier-free guidance (CFG) scale 2, a longer horizon worsens FID at early steps but improves it at the midpoint. To probe whether query time alone determines this response, we fix the midpoint query and current/subsequent guidance while changing only earlier CFG. In held-out factorial outcomes on five previously studied checkpoints, the mean midpoint horizon benefit increases from 0.109 to 1.308 FID, indicating sensitivity to the incoming-state distribution. A frozen fo
    
[^355]: PulseBound：显式信息边界下的未来心跳状态预测

    PulseBound: Future-Beat State Forecasting Under an Explicit Information Boundary

    [https://arxiv.org/abs/2610.12010](https://arxiv.org/abs/2610.12010)

    PulseBound 通过仅前缀归一化、后缀替换和对齐掩码建立显式的存储窗口信息边界，解决了 PPG 预测性表征学习中的因果信息泄露问题，实现了存储后缀不变性。

    

    从光电容积脉搏波（PPG）进行预测性表征学习时，即使采用因果注意力机制，仍可能违反因果信息访问原则，因为归一化、非局部变换或伴生视图可能依赖于被扣留的样本。我们提出了 PulseBound，一种将具有生理结构化特征的未来心跳预测与显式的存储窗口信息边界相结合的 PPG 表征学习器。一个与内容无关的截断点将可见前缀与预测目标分离开来。仅前缀归一化、在构建派生视图之前进行后缀替换以及对齐掩码，确保编码器的输入仅依赖于可见前缀和截断点。这带来了存储后缀不变性：在模型状态、随机性、前缀和截断点固定的情况下，改变存储的后缀无法改变预测上下文。一个共享的、以预测视野为条件的预测头，使用逐元素（摘要在此处截断）对最多四个提取器有效的心跳预测九个节律与形态描述符。

    arXiv:2610.12010v1 Announce Type: new  Abstract: Predictive representation learning from photoplethysmography (PPG) can violate causal information access even with causal attention, as normalization, nonlocal transforms, or companion views may depend on withheld samples. We introduce PulseBound, a PPG representation learner combining physiologically structured future-beat prediction with an explicit stored-window information boundary. A content-independent cutoff separates the visible prefix from the prediction target. Prefix-only normalization, suffix replacement before derived-view construction, and aligned masking ensure that encoder inputs depend only on the visible prefix and cutoff. This yields stored-suffix invariance: with fixed model state, randomness, prefix, and cutoff, changing the stored suffix cannot change the forecast context. A shared horizon-conditioned head predicts nine rhythm and morphology descriptors for up to four extractor-valid future beats, using elementwise 
    
[^356]: SLVR：通过类人推理流实现的结构化潜在视觉推理

    SLVR: Structured Latent Visual Reasoning via Human-like Reasoning Flows

    [https://arxiv.org/abs/2610.10563](https://arxiv.org/abs/2610.10563)

    提出SLVR训练框架，将多模态推理组织为规划、定位、证据选择和推理整合等类型化的潜在阶段，在无需自回归生成显式推理步骤、不增加推理成本的前提下，使模型依赖任务相关的视觉证据而非语言先验来回答视觉推理问题。

    

    多模态大语言模型（MLLM）在回答视觉推理问题时，往往依赖语言先验而非与任务相关的视觉证据。文本思维链推理可以通过鼓励模型将视觉问题分解为中间的证据获取步骤来部分缓解这一问题，但以自回归方式生成这些步骤会增加推理成本。潜在推理避免了显式的推理过程生成，但现有方法对中间状态所编码内容的控制有限，难以对规划、定位（grounding）和证据选择分别施加监督。我们提出了结构化潜在视觉推理（SLVR），这是一个训练框架，通过将多模态推理组织为规划、定位、证据选择和推理整合等类型化的潜在阶段，来衔接显式思维链推理与潜在推理。SLVR首先训练模型依赖图像…（原文摘要在此处截断）

    arXiv:2610.10563v1 Announce Type: cross  Abstract: Multimodal large language models (MLLMs) often answer visual reasoning questions by relying on linguistic priors rather than task-relevant visual evidence. Textual chain-of-thought reasoning can partially mitigate this issue by encouraging models to decompose visual questions into intermediate evidence-seeking steps, but generating these steps autoregressively increases inference cost. Latent reasoning avoids explicit rationale generation, but existing approaches provide limited control over what intermediate states encode, making it difficult to impose separate supervision for planning, grounding, and evidence selection. We propose Structured Latent Visual Reasoning (SLVR), a training framework that bridges explicit chain-of-thought and latent reasoning by organizing multimodal reasoning into typed latent stages for planning, grounding, evidence selection, and reasoning integration.   SLVR first trains the model to rely on the image b
    
[^357]: 去噪块而非词元：基于分支词元实现的高效压缩连续扩散

    Denoising Blocks, Not Tokens: Efficient Compressed Continuous Diffusion with Branching Token Realization

    [https://arxiv.org/abs/2610.09311](https://arxiv.org/abs/2610.09311)

    提出分支潜在扩散，通过将1024个词元压缩为64个块潜在表示（16倍压缩），并由并行运行的局部自回归分支进行词元解码，大幅提升扩散语言模型的生成效率。

    

    扩散语言模型通过迭代并行细化来生成文本，有望比自回归（AR）解码获得更高的吞吐量。然而，大多数扩散语言模型仍然为每个词元维护一个生成状态，因此每个去噪步骤处理的状态序列长度与输出序列相同，这限制了并行生成带来的吞吐量提升。连续扩散语言模型提供了一个额外的自由度：单个连续状态可以表示多个词元，从而使扩散过程能够在更短的潜在序列上运行。我们提出了分支潜在扩散，它利用了这种灵活性，将1024个词元的序列压缩为仅64个块潜在表示，实现了16倍的压缩。BLD将潜在压缩与分支词元实现相结合，其中每个潜在表示由一个局部自回归分支解码，且所有分支并行运行。由于强压缩使联合潜在生成变得困难，BLD

    arXiv:2610.09311v1 Announce Type: new  Abstract: Diffusion language models (DLMs) generate text through iterative parallel refinement, offering the potential for higher throughput than autoregressive (AR) decoding. However, most DLMs still maintain one generative state per token, so every denoising step processes a state sequence as long as the output sequence, limiting the throughput gains from parallel generation. Continuous DLMs provide an additional degree of freedom: a single continuous state can represent multiple tokens, allowing diffusion to operate on a much shorter latent sequence. We introduce \emph{Branching Latent Diffusion (BLD)}, which exploits this flexibility by compressing a 1024-token sequence into only 64 block latents, a $16\times$ reduction. BLD combines latent compression with \emph{branching token realization}, where each latent is decoded by a local AR branch and all branches run in parallel. Because strong compression makes joint latent generation difficult, B
    
[^358]: 一阶引导：将权重自适应转化为激活引导

    First-Order Steering: Translating Weight Adaptation into Activation Steering

    [https://arxiv.org/abs/2610.04283](https://arxiv.org/abs/2610.04283)

    该论文提出“一阶引导”方法，将激活引导表述为权重更新矩阵的一阶近似，把模型合并中的权重自适应转化为可组合的引导向量，从而实现推理时对多种目标行为的同时控制。

    

    激活引导利用残差流中可解释的方向，实现对模型行为的推理时操纵。组合引导向量以同时应用多种目标行为，在包括AI对齐与安全在内的多个领域中十分重要，但对现有激活引导方法而言仍是一个挑战。相比之下，先前关于模型合并的研究表明，由学习到的权重自适应所表示的目标行为能够以较高的精度进行组合。因此，一种将权重自适应转化为激活引导向量的方法，可以扩展先前模型合并领域的工作，生成可组合的引导向量，从而更好地实现推理时对多种行为的同时控制。为此，我们提出了一阶引导，这是一种将激活引导形式化为权重更新矩阵的一阶近似的方法，该矩阵由引导强度向量进行参数化，并据此建立了理论边界……

    arXiv:2610.04283v2 Announce Type: replace-cross  Abstract: Activation steering exploits interpretable directions in the residual stream to enable inference-time manipulation of model behavior. Composing steering vectors to apply multiple target behaviors simultaneously is important in various fields-including AI alignment and safety-but remains a challenge for existing activation steering methods. In contrast, prior work in model merging shows that target behaviors represented by learned weight adaptations can be combined with high accuracy. A method that translates weight adaptations into activation steering vectors could therefore extend prior work in model merging to generate composable steering vectors that better enable simultaneous inference-time behavioral control. For this, we introduce First-Order Steering, a formulation of activation steering as a first-order approximation of weight update matrices parameterized by a vector of steering strengths, and establish theoretical bou
    
[^359]: 一步生成模型中的深度即时间

    Depth as Time in One-Step Generative Models

    [https://arxiv.org/abs/2610.03626](https://arxiv.org/abs/2610.03626)

    该研究发现多步扩散的去噪计算会在一步生成模型单次前向传播的网络深度中展开，且这种深度方向上的计算取决于流映射所训练的传输任务。

    

    近期涌现的一步生成模型通过蒸馏或学习流映射的方式压缩了扩散模型的多步轨迹，已达到能够生成高质量图像的转折点。在此，我们提出了随之而来的一个自然问题：当生成过程被压缩为单次前向传播时，多步扩散的去噪轨迹会发生什么？我们提出了一个称为“深度即时间”的实证观察：多步扩散在采样步骤中执行的去噪计算，似乎会在单次前向传播的网络深度中展开，并且可以通过用模型自身的输出头解码中间层来恢复。最有趣的是，我们证明了这种沿深度的计算依赖于流映射被训练去解决的传输任务。最令人惊讶的案例是MeanFlow，其中通过探测更短的传输间隔，同时揭示了去噪和再噪的现象……

    arXiv:2610.03626v1 Announce Type: new  Abstract: The recent wave of one-step generative models, which compress the multi-step trajectory of diffusion via either distillation or learned flow maps, has reached an inflection point where they can generate high-quality images. Here, we ask a natural question that follows from these advances: what happens to the denoising trajectory of multi-step diffusion when generation is compressed into a single forward pass? We offer an empirical observation we call \textit{depth as time}: the denoising computation that multi-step diffusion performs across sampling steps appears to unfold across the depth of a single forward pass, and can be recovered by decoding intermediate layers with the model's own output head. Most interestingly, we show that this depthwise computation depends on the transport task a flow map is trained to solve. The most surprising case is MeanFlow, where probing shorter transport intervals reveals both denoising and renoising wi
    
[^360]: 重建、练习、走向现实：具身智能体的引导式自我改进

    Reconstruct, Practice, Go Real: Guided Self-Improvement for Embodied Agents

    [https://arxiv.org/abs/2610.02204](https://arxiv.org/abs/2610.02204)

    提出RPG框架，通过在仿真中重建练习任务、利用执行反馈与仿真状态诊断失败，进而自动改进技能库和系统提示词，实现无需更新模型权重的机器人执行系统自主自我提升。

    

    构建跨多种任务的可靠机器人能力需要大量人力来开发和维护技能、设计奖励以及将感知与控制相集成。我们提出了 Reconstruct, Practice, Go Real（RPG），这是一个无需更新模型权重即可自主改进机器人执行系统的框架。RPG 在离线数据集中识别操作能力，并在仿真中构建相关的练习任务。在练习过程中，RPG 利用执行反馈、特权仿真器状态以及可用的数据集视频来诊断失败原因。基于这些诊断，它会开发新的可复用符号技能、改进现有技能，并修订系统提示词。跨任务评估会对单个候选更改以及合并后的修订版本进行测试，通过后才会被保留以供复用。在测试阶段，多模态大语言模型使用由此生成的系统提示词和技能库来协调感知与机器人控制。

    arXiv:2610.02204v1 Announce Type: cross  Abstract: Building reliable robot capabilities across diverse tasks requires substantial human effort to develop and maintain skills, design rewards, and integrate perception with control. We present Reconstruct, Practice, Go Real (RPG), a framework for autonomous improvement of robot execution systems without updating model weights. RPG identifies manipulation capabilities in an offline dataset and constructs related practice tasks in simulation. During practice, RPG uses execution feedback, privileged simulator state, and available dataset videos to diagnose failures. It develops new reusable symbolic skills, refines existing skills, and revises the system prompt based on these diagnoses. Cross-task evaluation tests individual candidate changes and merged revisions before they are retained for reuse. At test time, a multimodal LLM uses the resulting system prompt and skill library to coordinate perception and robot control. On held-out initial
    
[^361]: FedMIX-P：混合局部与全局预条件子用于联邦视觉与语言模型训练

    FedMIX-P: Mixing Local and Global Preconditioners for Federated Vision and Language Model Training

    [https://arxiv.org/abs/2610.01515](https://arxiv.org/abs/2610.01515)

    提出联邦训练方法 FedMIX-P，在每个本地步骤中混合共享与本地预条件子，在保留本地自适应能力的同时将算子失配均方值降低 λ² 倍，并在随机梯度和部分参与下为平滑非凸目标建立了 O(R^{-1/2}) 的驻点收敛界。

    

    自适应预条件子可以加速模型训练，但即使梯度是在同一模型上计算的，异构客户端的几何特性也可能使联邦更新产生偏差。仅在每轮开始时进行同步无法阻止这种失配在本地训练过程中再次出现。我们提出 FedMIX-P，它在每个本地步骤中将共享预条件子与本地预条件子进行混合，在保留本地适应性的同时将算子失配的均方值降低 λ² 倍。对于具有随机梯度和部分参与机制的平滑非凸目标函数，我们在采用合适步长和依赖于视野长度的混合权重的条件下，建立了 O(R^{-1/2}) 的驻点界，且不要求各本地预条件子彼此收敛。一个双客户端反例表明，固定的正混合权重可能保留一个非驻点的不动点。该理论适用于有界线性对称正定预条件子。基于 SOAP、Sophia 等（摘要在此处截断）的实验……

    arXiv:2610.01515v1 Announce Type: cross  Abstract: Adaptive preconditioners accelerate model training, but heterogeneous client geometries can bias federated updates even when gradients are evaluated at the same model. Round-start synchronization alone cannot prevent this mismatch from reappearing during local training. We propose \texttt{FedMIX-P}, which mixes shared and local preconditioners at every local step, retaining local adaptation while reducing mean-squared operator mismatch by a factor of $\lambda^2$. For smooth nonconvex objectives with stochastic gradients and partial participation, we establish an $O(R^{-1/2})$ stationarity bound using suitable stepsizes and a horizon-dependent mixing weight, without requiring local preconditioners to converge to one another. A two-client counterexample shows that fixed positive mixing can preserve a nonstationary fixed point. The theory covers bounded linear symmetric positive-definite preconditioners. Experiments with SOAP, Sophia, and
    
[^362]: SpikeMoE：受大脑启发的竞争性路由，用于灵活的脉冲混合专家模型

    SpikeMoE: Brain-Inspired Competitive Routing for Flexible Spiking Mixture-of-Experts

    [https://arxiv.org/abs/2610.01418](https://arxiv.org/abs/2610.01418)

    提出SpikeMoE框架，通过受海马CA1区竞争-抑制机制启发的脉冲k-WTA路由器（含侧向抑制与不应期），将神经元尺度的脉冲动力学与模型尺度的专家选择相结合，并支持缺失模态建模，实现灵活的脉冲混合专家架构。

    

    脉冲神经网络（SNN）通过神经元尺度的生物启发动力学实现事件驱动计算，而混合专家模型（MoE）通过模型尺度的专家选择执行条件计算。整合二者的优势有望构建灵活的神经架构。然而，一个关键挑战在于如何设计基于脉冲活动的专家选择机制。为解决这一问题，我们提出了一种受海马CA1区竞争-抑制现象启发的基于脉冲的k-WTA路由器。该路由器引入侧向抑制和不应期机制，根据离散的脉冲计数来选择Top-K专家。在此基础上，我们提出了SpikeMoE框架，将神经元尺度的脉冲动力学与模型尺度的专家选择相融合。为应对多模态任务中多感官输入不完整的问题，我们进一步为SpikeMoE配备了两阶段的缺失模态建模模块。

    arXiv:2610.01418v1 Announce Type: new  Abstract: Spiking Neural Networks (SNNs) enable event-driven computation through biologically inspired dynamics at the neuronal scale, while Mixture-of-Experts (MoE) perform conditional computation through expert selection at the model scale. Integrating their strengths offers potential for flexible neural architectures. A key challenge, however, lies in designing an expert selection mechanism based on spiking activity. To address this, we introduce a spike-based k-WTA Router inspired by competition-inhibition observed in the hippocampal CA1 region. The router incorporates lateral inhibition and refractory period to select Top-K experts according to discrete spike counts. Building on this, we present SpikeMoE, a framework that integrates neuronal-scale spiking dynamics with model-scale expert selection. To address incomplete multisensory inputs in multimodal tasks, we further equip SpikeMoE with a two-stage missing-modality modeling module that co
    
[^363]: 螺旋注意力：Transformer中的刚体代数

    Screw Attention: Rigid-Body Algebra Inside a Transformer

    [https://arxiv.org/abs/2610.00904](https://arxiv.org/abs/2610.00904)

    提出螺旋注意力层，将token间关系建模为空间变换与关节螺旋，使消息传递天然具有坐标系等变性，且单层即可表达刚体力学速度递归，在仿真操作任务上达到或超越同规模基线方法。

    

    学习得到的操作策略需要从数据中重新发现刚体力学本身就能以闭式形式提供的空间关系。这不仅耗费数据，还使得策略对场景中的几何变化十分脆弱。我们提出了螺旋注意力，这是一种Transformer层，其中两个物体之间的关系被表示为空间变换而非图的一条边。每个token都是一个具有位姿的物体，每对token携带相对位姿，对于机器人关节还携带关节螺旋。消息沿着这种关系被传输到接收方的坐标系中，而注意力分数只使用坐标系不变的量。通过构造，消息对每个token的独立坐标系变化具有等变性，并且单层即可表达刚体力学的速度递归。在仿真操作任务上，螺旋注意力达到或超越了同等规模的对照方法，包括在LIBERO-Spatial上的图网络、Transformer和扁平网络。

    arXiv:2610.00904v1 Announce Type: cross  Abstract: Learned manipulation policies rediscover from data the spatial relations that rigid-body mechanics supplies in closed form. This costs data, and it leaves the policies fragile to geometric changes in the scene. We present Screw Attention, a transformer layer in which the relation between two bodies is a spatial transform rather than a graph edge. Every token is a body with a pose. Each pair of tokens carries the relative pose and, for robot joints, the joint screw. Messages are transported along this relation into the receiver's frame, while the attention scores see only frame-invariant quantities. By construction, the messages are equivariant to an independent change of frame at every token, and a single layer can express the velocity recursion of rigid-body mechanics. On simulated manipulation tasks, Screw Attention matches or outperforms controls of the same size, including graph, transformer and flat networks on LIBERO-Spatial. Wit
    
[^364]: 空间策略而非动作：向量量化测地线作为LLM驱动智能体的工具

    Spatial Strategies, Not Actions: Vector-Quantized Geodesics as Tools for LLM-Driven Agents

    [https://arxiv.org/abs/2610.00613](https://arxiv.org/abs/2610.00613)

    提出将测地线轨迹经向量量化并以自然语言描述为“工具”，由LLM作为高级协调器在线选择工具来驱动空间智能体，把学习解耦为无监督的工具发现与LLM层面的推理决策两个层次。

    

    基于大语言模型（LLM）的智能体常常因缺乏空间理解能力、主要依赖统计文本模式而受到批评。我们通过一种在网格世界环境中将几何工具与作为高级协调器的LLM相结合的架构来研究其空间理解能力。该智能体首先收集测地线轨迹，然后对其进行向量量化以提取具有代表性的轨迹子集。在离线阶段，LLM为每条选定轨迹关联上对底层行为模式的自然语言描述，从而将其转化为一种“工具”。在在线阶段，LLM根据当前状态和目标选择合适的工具。底层控制由执行与该工具相关联轨迹的原始动作来完成。从智能体AI的角度来看，这种方法将学习分为两个层次：工具发现通过轨迹的无监督量化来处理，而推理与决策则由LLM负责。

    arXiv:2610.00613v1 Announce Type: new  Abstract: Large language model (LLM) based agents are often criticized for lacking spatial understanding and mainly exploiting statistical text patterns. We investigate their spatial comprehension through an architecture combining geometrical tools with a LLM serving as a high-level orchestrator in grid-world environments. The agent first collects geodesic trajectories, which are then vector-quantized to extract a representative subset. Offline, the LLM associates a natural language description of the underlying behavioral patterns to each selected trajectory, making it a tool. Online, the LLM chooses the appropriate tool conditioned on the current state and goal. Low-level control is handled by primitive actions that execute the trajectory associated with the tool. From an agentic AI perspective, this approach separates learning into two levels: tool discovery is handled through unsupervised quantization of trajectories, while reasoning and decis
    
[^365]: 大规模激活的生命周期：随机诞生、权重衰减驱动的增长与竞争性巩固

    The Life Cycle of a Massive Activation: Stochastic Birth, Weight-Decay-Driven Growth, and Competitive Consolidation

    [https://arxiv.org/abs/2610.00423](https://arxiv.org/abs/2610.00423)

    该论文首次完整刻画了大规模激活的生命周期——陷阱通道随机诞生并早期稳定，权重衰减因果性地驱动全局激活规模的更替，最终陷阱通过竞争集中到少数冗余通道上完成巩固。

    

    大规模激活（massive activations）是指幅度远超典型激活值的残差流坐标，它们与Transformer中的注意力陷阱相关联，但其规模在训练过程中如何被调控仍尚不完全清楚。结合训练轨迹分析与受控干预，我们追踪了它们的出现、增长与巩固过程。携带陷阱的通道在不同的随机种子之间各不相同，但在单次训练运行中会较早地稳定下来。随着训练的持续进行，周围的通道逐渐被侵蚀，陷阱集中到少数冗余载体上。在各项消融实验中，梯度衰减遵循的是陷阱词元的集体均方根幅度而非任何单一通道，这使得集体尺度成为理解其效应的核心。我们的核心结论是：权重衰减因果性地控制着全局激活规模的更替。在受控的继续训练中，在峰值附近移除衰减会使这一规模持续上升，而重新引入衰减则……（原文摘要至此截断）

    arXiv:2610.00423v1 Announce Type: cross  Abstract: Massive activations, residual-stream coordinates with magnitudes far larger than typical activations, are associated with attention sinks in transformers, but how their scale is regulated during training remains incompletely understood. Combining training-trajectory analyses and controlled interventions, we trace their emergence, growth, and consolidation. Sink-carrying channels vary across random seeds but stabilize early within each run. Over longer training, surrounding channels erode and the sink concentrates onto a few redundant carriers. Across ablations, gradient attenuation follows the sink token's collective root-mean-square magnitude rather than any single channel, making collective scale central to understanding their effects. Our central result is that weight decay causally controls the turnover of global activation scale. In controlled continuations, removing decay near the peak allows this scale to keep rising, whereas re
    
[^366]: Zero2Repo：编程智能体能否从零开始构建代码仓库？

    Zero2Repo: Can Coding Agents Build Repositories from Scratch?

    [https://arxiv.org/abs/2609.38269](https://arxiv.org/abs/2609.38269)

    提出 Zero2Repo 基准，通过语言无关的自动化流水线将真实的开源项目转化为“从零构建完整代码仓库”的任务，并以可执行验收测试和对抗性验证来严格评估编程智能体的从零构建能力。

    

    编程智能体越来越多地被要求从零构建软件，而非修补现有软件，然而针对从零构建代码仓库的基准测试大多局限于单一语言，并且依赖人工整理的任务。我们提出了 Zero2Repo，这是一个基准测试：智能体接收一份产品需求文档、一个接口契约和一个空的工作区，必须在该项目原生生态系统中交付一个完整的代码仓库。任务由一个与语言无关的任务生成流水线产出，该流水线将真实的、版本锁定的开源项目转换为行为规范、可复现的环境和隐藏的验收测试。每个任务都通过执行来验证：源自上游项目的参考实现必须通过测试，且对抗性验证必须证明这些测试能够拒绝错误的实现。评估在生产级编程智能体上进行，智能体运行于隔离容器中，在明确提交之前无法获得验收测试。

    arXiv:2609.38269v1 Announce Type: cross  Abstract: Coding agents are increasingly asked to build software rather than patch it, yet benchmarks for from-scratch repository construction are mostly limited to a single language and depend on manually curated tasks. We introduce Zero2Repo, a benchmark in which an agent receives a product requirements document, an interface contract, and an empty workspace, and must deliver a complete repository in the project's native ecosystem. Tasks are produced by a language-agnostic authoring pipeline that converts real, version-pinned open-source projects into behavioral specifications, reproducible environments, and hidden acceptance tests. Each task is validated by execution: a reference implementation derived from the upstream project must pass, and adversarial validation must show that the tests reject incorrect implementations. Evaluation runs production coding agents in isolated containers, withholds the acceptance tests until an explicit submiss
    
[^367]: LatentSift：面向软件工程智能体Token高效验证的策略状态过滤

    LatentSift: Policy-State Filtering for Token-Efficient Verification of Software Engineering Agents

    [https://arxiv.org/abs/2609.36371](https://arxiv.org/abs/2609.36371)

    LatentSift复用策略自身生成的隐藏状态构建正负样本库来过滤候选轨迹，无需额外的LLM验证推理，从而大幅降低软件工程智能体验证阶段的token消耗。

    

    测试时扩展通过生成多个候选轨迹并从中选出最佳轨迹来提升软件工程智能体的表现。然而，对这些长交互进行验证与选择所消耗的token可能与生成本身一样多。现有的混合工作流先使用基于LLM的无执行验证器在运行测试前过滤候选，这会对每条轨迹额外增加一次模型推理。我们提出LatentSift，这是一种无需消耗token、也无需执行的过滤器，它利用策略在生成候选时已经产生的隐藏状态来替代这一第一阶段。LatentSift通过推理、观察和函数调用状态来表示每个候选，将其与策略训练期间从成功和不成功轨迹中收集的正、负样本库进行比较，并将所得的距离分数与一个学习到的线性分数相融合，从而为后续基于执行的阶段保留有前景的候选。

    arXiv:2609.36371v1 Announce Type: cross  Abstract: Test-time scaling improves software engineering agents by generating multiple candidate trajectories and selecting the best one. Verifying and selecting among these long interactions can consume as many tokens as generation itself. Existing hybrid workflows first apply an LLM-based execution-free (EF) verifier to filter candidates before running tests, which adds another model pass over every trajectory. We introduce LatentSift, a token-free and execution-free filter that replaces this first stage with hidden states the policy already produces while generating the candidates. It represents each candidate through its reasoning, observation, and function-call states, compares them with positive and negative banks of such states collected from successful and unsuccessful trajectories during policy training, and fuses the resulting distance scores with a learned linear score to retain promising candidates for the execution-based stages. On
    
[^368]: TokenCast：预测LLM智能体执行过程中的Token消耗

    TokenCast: Forecasting Token Consumption During LLM Agent Execution

    [https://arxiv.org/abs/2609.35760](https://arxiv.org/abs/2609.35760)

    提出TokenCast方法，通过学习可组合的执行片段成本表示来预测LLM智能体执行任务时的Token消耗，并随执行进展动态刷新预测，无需额外的LLM调用。

    

    当大语言模型（LLM）智能体执行同一任务时，不同运行之间的Token消耗可能相差超过一个数量级。智能体根据工具反馈和中间结果选择下一步操作，而不断增长的上下文会持续膨胀每次后续调用的输入规模。因此，任务的总消耗在执行前难以预测，且预测必须随着运行的展开而不断修正。在本文中，我们提出TokenCast，它为每个执行片段学习一种可组合的成本表示，记录其自身的消耗以及其引入的上下文增长。将相邻片段组合起来可以得到一个累积估计，该估计能够捕捉后续每次调用重新读取早期片段上下文时所产生的额外输入成本。随着执行的展开，新观察到的证据会刷新预测，无需额外的LLM调用，平均累积预测时间为32.8（摘要在此处截断）。

    arXiv:2609.35760v2 Announce Type: replace-cross  Abstract: When a large language model (LLM) agent executes the same task, token consumption can vary by over an order of magnitude across runs. The agent chooses its next steps based on tool feedback and intermediate results, while the growing context steadily inflates the input size of every subsequent call. The total consumption of a task is therefore hard to predict before execution and the prediction must be revised as the run unfolds. In this paper, we propose TokenCast, which learns a composable cost representation for each execution segment, recording its own consumption and the context growth it introduces. Composing adjacent segments yields a cumulative estimate that captures the extra input cost incurred when context from earlier segments is re-read by every later call. As execution unfolds, newly observed evidence refreshes the forecast, requiring no additional LLM calls and incurring a mean cumulative prediction time of 32.8 
    
[^369]: CTP-FL：基于共同轨迹梯度预测的联邦学习

    CTP-FL: Common-Trajectory Gradient Prediction for Federated Learning

    [https://arxiv.org/abs/2609.35130](https://arxiv.org/abs/2609.35130)

    CTP-FL 让所有客户端沿一条由当前全局模型和上次聚合方向共同预测的共享轨迹评估 K 个随机梯度并上传均值，替代各客户端独立本地更新，从而在数据异构下使聚合更新更接近全局目标的真实梯度，实现通信高效的联邦优化。

    

    通信高效的联邦优化通常需要在服务器两次更新之间进行多次梯度评估。现有的本地更新方法将这些计算用于在每个客户端上推进一个独立的模型。然而，在数据异构的情况下，这些模型在不同的位置评估梯度，导致聚合后的更新难以解释为全局目标的梯度。我们研究了相同计算预算的另一种使用方式：沿一条共享的、预测的路径来评估全局目标。我们提出了共同轨迹预测联邦学习（CTP-FL）。在每一轮中，所有客户端基于当前全局模型和上一次聚合方向构造相同的查询点序列，沿该序列评估 $K$ 个随机梯度，并上传其平均值。随后服务器执行一次全局更新。因此，CTP-FL 使用 $K$ 个小批量梯度……（原文摘要在此处截断）

    arXiv:2609.35130v2 Announce Type: replace-cross  Abstract: Communication-efficient federated optimization commonly spends several   gradient evaluations between server updates. Existing local-update   methods use this computation to advance an independent model on each   client. Under heterogeneous data, however, these models evaluate   gradients at different locations, making the aggregated update   difficult to interpret as a gradient of the global objective.   We study an alternative use of the same computation budget:   \emph{evaluate the global objective along a shared, predicted path}.   We propose Common-Trajectory Predictive Federated Learning   (\texttt{CTP-FL}). At each round, all clients construct the same   sequence of query points from the current global model and the   previous aggregated direction, evaluate $K$ stochastic gradients   along this sequence, and upload their average. The server then   performs a single global update. Thus, \texttt{CTP-FL} uses $K$   mini-bat
    
[^370]: CoHuB：一个多人形机器人协作仿真基准

    CoHuB: A Simulation Benchmark for Multi-Humanoid Collaboration

    [https://arxiv.org/abs/2609.34782](https://arxiv.org/abs/2609.34782)

    CoHuB是一个多人形机器人协作仿真基准，提供涵盖物体交接、共同搬运等协作模式的10个任务以及通过多操作员VR遥操作收集的自我视角同步演示，实验表明多人形机器人间的运动协调仍面临重大挑战。

    

    人类环境中的许多物理任务都需要协作，从协助伙伴到共同操纵物体。然而，现有人形机器人基准主要聚焦于单个人形机器人的技能，缺乏对自我中心视觉观察下多人形机器人协作的评估。我们提出了CoHuB（协作多人形机器人基准），这是一个面向多人形机器人协作的仿真基准。CoHuB提供了10个任务，其中8个涉及两个人形机器人，2个涉及三个人形机器人，涵盖多样化的协作模式，例如物体交接和共同搬运大型物体。我们还提供了通过多操作员VR遥操作管线收集的同步演示数据，其中每位操作员从其自我中心视角控制一个人形机器人。使用代表性视觉运动策略进行的实验揭示了协调运动方面的重大挑战。CoHuB为开发和评估多人形机器人协作奠定了基础。

    arXiv:2609.34782v2 Announce Type: replace-cross  Abstract: Many physical tasks in human environments require collaboration, from assisting a partner to jointly manipulating an object. Yet, existing humanoid benchmarks largely focus on single-humanoid skills and lack evaluation of multi-humanoid collaboration under egocentric visual observations. We introduce CoHuB (Collaborative Multi-Humanoid Benchmark), a simulation benchmark for multi-humanoid collaboration. CoHuB provides 10 tasks, eight with two humanoids and two with three humanoids, spanning diverse collaboration patterns, such as object handovers and jointly carrying large objects. We also provide synchronized demonstrations collected through a multi-operator VR teleoperation pipeline, in which each operator controls one humanoid from its egocentric view. Experiments with representative visuomotor policies reveal substantial challenges in coordinating movements. CoHuB provides a foundation for developing and evaluating multi-hu
    
[^371]: 将全切片图像建模为动态肿瘤微环境场

    Modeling Whole-Slide Images as Dynamic Tumor Microenvironment Fields

    [https://arxiv.org/abs/2609.34451](https://arxiv.org/abs/2609.34451)

    提出了受反应-扩散启发的TMEvolve框架，将全切片图像建模为离散patch图上的动态肿瘤微环境场，通过可学习的图离散化演化过程捕捉微环境区域的空间相互作用，从而改进弱监督的WSI分析。

    

    由于全切片图像（WSI）具有千兆像素级的规模，弱监督WSI分析通常被表述为多示例学习（MIL）问题，其中patch级特征被聚合为切片级表示。然而，诊断和预后证据往往来自空间上连贯的肿瘤微环境区域及其相互作用，而非孤立的patch。现有的patch级或静态区域方法通常忽略了组织区域应如何自适应地形成，以及如何通过异质边界上的微环境相互作用进行后续演化。本文提出了概念引导的肿瘤微环境演化框架（TMEvolve），这是一个受反应-扩散启发的框架，将WSI建模为离散patch图上的潜在肿瘤微环境场。TMEvolve将这一观点实现为patch邻域上可学习的图离散化演化过程。

    arXiv:2609.34451v2 Announce Type: replace-cross  Abstract: Due to the gigapixel-scale nature of whole-slide images (WSIs), weakly supervised WSI analysis is commonly formulated as a multiple instance learning (MIL) problem, where patch-level features are aggregated into slide-level representations. However, diagnostic and prognostic evidence often arises from spatially coherent tumor microenvironment regions and their interactions, rather than isolated patches alone. Existing patch-level or static region-based methods usually overlook how tissue regions should be adaptively formed and subsequently evolved through microenvironment interactions across heterogeneous boundaries. In this paper, we propose Concept-Guided Tumor Microenvironment Evolution (TMEvolve), a reaction-diffusion-inspired framework that models WSIs as latent tumor microenvironment fields over discrete patch graphs. TMEvolve instantiates this view as a learnable graph-discretized evolution process over patch neighborhoo
    
[^372]: CORTEX：在稠密语言模型中学习共享与专业化

    CORTEX: Learning to Share and Specialize in Dense Language Models

    [https://arxiv.org/abs/2609.34449](https://arxiv.org/abs/2609.34449)

    CORTEX是一个受学习动态启发的模块化框架，通过将可训练矩阵划分为参数组并基于领域条件梯度相似性学习模块分配，使稠密语言模型在内部自动实现知识共享与领域专业化的平衡。

    

    arXiv:2609.34449v2 公告类型：替换。摘要：大型语言模型在异构数据混合上进行训练，其中不同的知识领域既需要共享知识也需要专业化能力。现有的模块化方法通常在训练后强加显式组件，或者通过可解释性分析来发现模块。在本工作中，我们提出了CORTEX，这是一个受学习动态启发的框架，能够在稠密语言模型内部学习模块化结构。CORTEX将可训练矩阵划分为参数组，并基于领域条件梯度与跨领域梯度相似性来学习模块分配。我们引入了选择性损伤分数和模块-领域互信息来刻画目标领域的损伤效应与对齐程度，并分析了模块分配如何影响分配偏差与更新幅度之间的权衡。基于160M、Qwen3-8B和Qwen3-32B骨干模型的实验表明，CORTEX在合成领域上取得了最高的（此处摘要原文截断）。

    arXiv:2609.34449v2 Announce Type: replace  Abstract: Large language models are trained on heterogeneous data mixtures, where different knowledge domains require both shared knowledge and specialization. Existing modular approaches typically impose explicit components or discover modules through interpretability analysis after training. In this work, we propose CORTEX, a learning dynamics-inspired framework that learns internal modularization within dense language models. CORTEX partitions trainable matrices into parameter groups and learns module assignments from domain-conditioned gradient and cross-domain gradient similarity. We introduce the selective lesion score and module-domain mutual information to characterize the target-domain lesion effects and alignment, and analyze how module assignment affects the trade-off between assignment bias and update magnitude. Experiments with 160M, Qwen3-8B, and Qwen3-32B backbone models show that CORTEX achieves the highest synthetic-domain exa
    
[^373]: 从细粒度修改操作到有意义的修改单元：评估大语言模型在修改边界检测中的应用

    From Granular Revision Operations to Meaningful Revision Units: Evaluating LLMs for Revision Boundary Detection

    [https://arxiv.org/abs/2609.33720](https://arxiv.org/abs/2609.33720)

    本研究评估了大语言模型从细粒度修改操作中识别有意义修改单元边界的能力，发现即使在提供修改上下文和任务指令的情况下，提示式LLM仍未能超越简单的邻近度启发式基线（macro-F1=.825），而对Qwen3-32B的微调则展现出提升潜力。

    

    修改轨迹为学生的写作过程提供了宝贵的证据，但其对学习分析的价值取决于单个修改如何被表示。自动化的草稿比较方法通常会产生细粒度的编辑操作，这可能将一次有目的的完整修改分割成多个分析单元。本研究评估了大语言模型能否在结构化的修改操作数据中识别出有意义的修改单元边界，以及它们是否比简单的非LLM基线方法提供更多价值。基于来自本科生写作的113个匹配的草稿-修改对，专家标注得出了4,344个候选边界。我们比较了零样本和少样本提示的GPT-5.5与基础版Qwen3-32B、对Qwen3-32B进行的参数高效微调，以及多数投票和基于邻近度的基线方法。尽管获得了修改上下文和任务指令，所有提示式LLM条件均未能超越邻近度启发式方法（macro-F1 = .825）。相比之下，微调……

    arXiv:2609.33720v2 Announce Type: replace-cross  Abstract: Revision traces provide valuable evidence about students' writing processes, but their usefulness for learning analytics depends on how individual revisions are represented. Automated draft-comparison methods often produce granular edit operations that can fragment a single purposeful revision into multiple analytic units. This study evaluates whether LLMs can identify meaningful revision unit boundaries in structured revision operation data and whether they provide value beyond simple non-LLM baselines. Using 113 matched draft--revision pairs from undergraduate writing, expert annotation yielded 4,344 candidate boundaries. We compared zero- and few-shot GPT-5.5 and base Qwen3-32B, parameter-efficient fine-tuning of Qwen3-32B, and majority and proximity-based baselines. Despite receiving revision context and task instructions, no prompted LLM condition outperformed the proximity heuristic (macro-F1 = .825). In contrast, fine-tu
    
[^374]: 声明感知数据系统：将能力声明作为复合AI管道的有状态视图进行管理

    Claim-Aware Data Systems: Managing Capability Claims as Stateful Views for Composite AI Pipelines

    [https://arxiv.org/abs/2609.33505](https://arxiv.org/abs/2609.33505)

    该论文提出“声明感知数据系统”的新范式，将带证据支撑的能力声明作为算子谱系之上的一等有状态目录视图进行管理，使复合AI管道中各子系统的真实贡献可被独立追踪和评估，避免端到端指标掩盖对回退求解器的隐性依赖。

    

    现代AI驱动的数据系统，包括自然语言查询接口、学习型查询优化器和语义查询引擎，很少单独执行机器学习模型；相反，它们将主要的学习算子与快速的确定性修复机制以及重量级的回退求解器相配对。仅通过端到端准确性或彼此割裂的阶段指标来评估或运行此类复合管道，会掩盖究竟是哪个内部子系统取得了观察到的结果，在模式漂移下掩盖对回退求解器的严重依赖，并导致下游路由策略不一致。我们主张AI原生数据平台应演变为声明感知数据系统，将基于证据支撑的能力声明作为算子谱系之上的一等有状态目录视图进行管理。每个声明视图将保证所针对的目标子系统与其证据强度解耦，将实时流上的无标签运行遥测数据与成对的反事实……（原文摘要在此处截断）

    arXiv:2609.33505v2 Announce Type: replace  Abstract: Modern AI-powered data systems, including natural language query interfaces, learned query optimizers, and semantic query engines, rarely execute a machine learning model in isolation; instead, they pair primary learned operators with fast deterministic repairs and heavyweight fallback solvers. Evaluating or operating such composite pipelines solely through end-to-end accuracy or disconnected stage metrics obscures which internal subsystem earned an observed result, masking heavy fallback reliance under schema drift and leaving downstream routing policies inconsistent. We argue that AI-native data platforms should evolve into claim-aware data systems that manage evidence-backed capability claims as first-class, stateful catalog views over operator lineage. Each claim view decouples the target subsystem of a guarantee from its evidentiary strength, combining label-free operational telemetry on live streams with paired counterfactual b
    
[^375]: 承诺-弃权回路：为什么语言模型产生幻觉而非弃权

    The Commit-Abstain Circuit: Why Language Models Hallucinate Instead of Abstaining

    [https://arxiv.org/abs/2609.32964](https://arxiv.org/abs/2609.32964)

    该论文通过机制分析识别出语言模型内部的“承诺-弃权回路”（CAC），揭示了幻觉产生的内在机制：促进承诺的组件在早期层中不断积累自信信号，而促进弃权的组件作用较晚且纠正不足，导致模型在信息不足时仍倾向于给出自信答案。

    

    语言模型（LM）常常通过给出自信的答案来产生幻觉，而不是选择弃权，即使它们没有足够的信息来可靠地回答问题。大量现有工作通过检测或弃权机制来缓解幻觉问题，但尚未解答模型内部最初是如何做出承诺或弃权这一决策的。我们通过机制分析来研究这一决策，将幻觉框架化为“无支持的承诺”：模型在表现出无法回答信号的情况下仍然做出承诺。利用因果门控方法，我们识别出了一个承诺-弃权回路（CAC），这是一个稀疏的、因果上可定位的注意力头和MLP子层子集，是这一决策的基础。在来自五个系列的十个语言模型（3B-14B）和三个基准测试上，CAC表现出一种反复出现的“积累但纠正不足”模式：促进承诺的组件在较早的层中不断积累承诺，而促进弃权的组件则在较晚的阶段才发挥作用……（原文摘要在此处截断）

    arXiv:2609.32964v2 Announce Type: replace  Abstract: Language models (LMs) often hallucinate by committing to confident answers rather than abstaining, even when they do not have enough information to answer reliably. A large body of existing work mitigates hallucination through detection or abstention mechanisms, but leaves open how models internally arrive at the decision to commit or abstain in the first place. We study this decision through mechanistic analysis, framing hallucination as unsupported commitment: the model commits despite exhibiting signals of unanswerability. Using causal gating, we identify a Commit-Abstain Circuit (CAC), a sparse, causally localised subset of attention heads and MLP sublayers underlying this decision. Across ten LMs (3B-14B) from five families and three benchmarks, the CAC exhibits a recurring accumulate-yet-undercorrect pattern: commitment-promoting components build up commitment in earlier layers, while abstention-promoting components act later a
    
[^376]: PrismQuant：面向分组量化器的最优零空间旋转

    PrismQuant: Optimal Null-Space Rotations for Grouped Quantizers

    [https://arxiv.org/abs/2609.32429](https://arxiv.org/abs/2609.32429)

    PrismQuant提出了一种量化器感知的旋转框架，通过将旋转设计表述为Ky Fan迹最大化并推导出可证明最优的闭式解，将激活主特征空间与非对称分组INT4量化的常数组子空间精确对齐，从而在不扩大组内数值范围的前提下提升低比特量化效果。

    

    更小的激活异常值并不一定意味着更好的低比特量化：关键在于它们与量化器的对齐程度。我们提出了PrismQuant，这是一个量化器感知的旋转框架，将激活的主特征空间与非对称分组INT4的常数组子空间对齐。仿射偏移在该子空间中表示能量，而不会扩大组内的数值范围。我们将旋转设计表述为Ky Fan迹最大化问题，并推导出一个对该对齐目标可证明最优的闭式解。紧凑的Householder变换及其compact-WY表示使得无需梯度的构建以及在可折叠和在线位置的高效应用成为可能。一个预测性的范围定律进一步将未对齐的激活能量和组大小与量化相关的变化联系起来。在Llama、Qwen和Mistral上的实验涵盖了高达70B参数的稠密模型和30B的混合专家模型。

    arXiv:2609.32429v2 Announce Type: replace-cross  Abstract: Smaller activation outliers do not necessarily imply better low-bit quantization: their alignment with the quantizer matters. We introduce PrismQuant, a quantizer-aware rotation framework that aligns the leading activation eigenspace with the constant group subspace of asymmetric grouped INT4. The affine offsets represent the energy in this subspace without widening the range within the group. We formulate rotation design as a Ky Fan trace maximization and derive a closed-form solution that is provably optimal for this alignment objective. Compact Householder transformations and their compact-WY representation enable gradient-free construction and efficient application at both foldable and online sites. A predictive range law further connects unaligned activation energy and group size to quantization-relevant variation. Experiments on Llama, Qwen, and Mistral span dense models up to 70B parameters and a 30B mixture-of-experts m
    
[^377]: HEXIS：将技能编译为扩展有限状态机

    HEXIS: Compiling Skills into Extended Finite State Machines

    [https://arxiv.org/abs/2609.30123](https://arxiv.org/abs/2609.30123)

    HEXIS将智能体技能编译为扩展有限状态机，通过知识与控制流分离、局部指令引导状态内推理、显式转移条件控制流程，并借助增量编译器对齐开发轨迹以补全缺失的操作和依赖关系。

    

    智能体技能提供了可复用的知识和指令，但智能体必须反复推断如何应用这些技能以及下一步应执行哪个操作。这使得任务推理与控制决策耦合在一起，导致规定的步骤可能被遗漏或错误应用。我们提出了HEXIS，它将智能体技能编译为扩展有限状态机，从而将知识与控制流分离。技能知识被融入局部指令中，用于引导状态内的推理与生成。该状态机记录执行进度和中间结果，同时由显式的转移条件决定后续操作。我们的增量编译器首先将技能条款和工具接口映射为状态操作、局部指令、数据绑定和转移。然后，它将开发轨迹与现有状态对齐，以识别缺失的操作和依赖关系，并通过添加或复用状态以及细化其连接来纳入这些内容。

    arXiv:2609.30123v1 Announce Type: new  Abstract: Agent skills provide reusable knowledge and instructions, yet agents must repeatedly infer how to apply them and which operation should follow. This couples task reasoning with control decisions, allowing prescribed steps to be omitted or applied incorrectly. We introduce HEXIS, which compiles agent skills into extended finite state machines that separate knowledge from control flow. Skill knowledge is incorporated into local instructions that guide reasoning and generation within states. The machine records execution progress and intermediate results, while explicit transition conditions determine subsequent operations. Our incremental compiler first maps skill clauses and tool interfaces to state operations, local instructions, data bindings, and transitions. It then aligns development traces with existing states to identify missing operations and dependencies. These are incorporated by adding or reusing states and refining their conne
    
[^378]: 掌控代理运行框架，即掌控成本：企业中AI编程代理的路由与治理

    Control the Harness, Control the Cost: Routing and Governing AI Coding Agents in the Enterprise

    [https://arxiv.org/abs/2609.28919](https://arxiv.org/abs/2609.28919)

    本文提出一个配备校准概率分类器Jev的快速可定制路由器，使企业能够治理AI编程代理运行框架的模型选择与缓存决策，从而有效控制成本。

    

    运行AI编程代理的产品（即“harness”，代理运行框架）正在成倍涌现，企业正将其部署给员工：最初几百个席位的试点正在扩展到数万个规模。大多数企业并不自行构建这些框架，而是从大型供应商处购买，例如Anthropic的Claude Code或OpenAI的Codex。框架决定了由哪个模型作答、模型读取什么内容、提示缓存如何使用以及哪些子代理运行，因此它决定了价目表上的费率以及在该费率下的用量。那些将专有或未经调优的框架保持默认设置的企业，会一并继承这些选择及其账单。我们构建了一个快速、可定制的路由器，其中的“Jev”是一个具有校准概率的分类器，可依据用户自定义的代理请求分类法为每个提示打标签。由于用户的一轮交互包含针对属于单一模型的提示缓存的多个请求，路由器仅在没有进行中的对话的地方转移工作……

    arXiv:2609.28919v1 Announce Type: new  Abstract: Harnesses, the products that run AI coding agents, are multiplying, and enterprises are rolling them out to their employees: what started as pilots with a few hundred seats is scaling to tens of thousands. Most enterprises do not build these harnesses but buy them from large vendors, such as Anthropic's Claude Code or OpenAI's Codex. A harness decides which model answers, what the model reads, how the prompt cache is used and which subagents run, so it picks the rate on the price sheet and sets the volume bought at it. Enterprises that keep a proprietary or untuned harness at its defaults inherit these choices and their bill. We build a fast, customisable router in which Jev, a classifier with calibrated probabilities, labels every prompt against a bring-your-own taxonomy of agentic requests. Because one user turn is many requests over a prompt cache that belongs to one model, the router moves work only where no running conversation has 
    
[^379]: 基于深度强化学习的人机陪伴机器人自适应交互策略研究

    Towards Adaptive Interaction Strategies for Human Companion Robot via Deep Reinforcement Learning

    [https://arxiv.org/abs/2609.25031](https://arxiv.org/abs/2609.25031)

    提出基于深度强化学习的人机陪伴策略，通过定义交互空间作为状态空间并结合MPPI控制，使移动机器人能够根据环境和情况动态调整跟踪位置，突破了传统固定位置跟踪的局限。

    

    在人机交互（HRI）领域，实现真实世界环境中灵活的人类陪伴具有巨大的应用潜力，但也带来了重大挑战。传统方法通常将机器人限制在相对于人类的固定位置，例如从后方、前方或并排跟踪，这限制了机器人在动态工作空间中的适应性。本研究提出了一种新颖的人类陪伴策略，利用深度强化学习（DRL）使移动机器人能够根据不同情况动态调整其跟踪位置。研究定义了一个交互空间来捕捉人与机器人之间的关系，同时考虑环境因素，该交互空间作为DRL中状态空间的基础，帮助机器人适应环境变化。通过整合模型预测路径积分（MPPI）控制，开发了一个人机陪伴控制器。

    arXiv:2609.25031v1 Announce Type: cross  Abstract: In the field of Human-Robot Interaction (HRI), achieving flexibility in human-accompanying within real-world environments holds great potential for various applications but also poses significant challenges. Traditional methods typically restrict robots to fixed positions relative to humans, such as tracking from behind, in front, or side-by-side, which limits robot adaptability in dynamic workspaces. This study introduces a novel human-companioning strategy that uses Reinforcement Learning (DRL) to enable mobile robots to dynamically adjust their tracking positions according to varying conditions. An interaction space is defined to capture the relationship between the human and the robot while considering the environment, which serves as the basis for state spaces in DRL to assist the robot in adapting to environmental changes. A human-robot companion controller is developed by integrating Model Predictive Path Integral (MPPI) control
    
[^380]: ModaLens：测量报告条件化医学视觉语言模型中的图像敏感性

    ModaLens: Measuring Image Sensitivity in Report-Conditioned Medical VLMs

    [https://arxiv.org/abs/2609.15635](https://arxiv.org/abs/2609.15635)

    提出 ModaLens 配对图像替换审计方法，发现医学视觉语言模型在有报告可用时对图像替换的敏感性显著降低（4.26% 对 20.94%），表明模型在有报告时较少依赖图像。

    

    一份放射学报告本身已经能够回答临床问题，因此很难判断视觉语言模型是否真的在使用图像。ModaLens 是一种配对图像替换审计方法，用于测量报告的可用性如何改变模型对图像的敏感性：在来自 293 名患者的 3,199 例配对 MIMIC-CXR 病例上测试 MedGemma-27B，每例回答全部 14 个问题（13 个针对特定影像征象的问题和 1 个综合问题），并将每张图像替换为来自另一次检查（通常是同一患者）的图像，同时保持问题和报告不变。在明确的作答指令下，有报告时模型生成的答案在 4.26% 的试验中发生变化，而无报告时为 20.94%，配对差异增加 16.7 个百分点（按患者聚类的 95% 置信区间为 15.6 至 17.7），表明在该协议下报告的可用性降低了对图像替换的敏感性；使用原始提示词并结合小写首词符读出时，结果为 4.70% 对 17.07%，且图像替换同样会引起连续型答案分数的变化（而二值预测部分内容在原文中被截断）。

    arXiv:2609.15635v1 Announce Type: cross  Abstract: A radiology report can already answer a clinical question, so it is hard to tell whether a vision-language model also uses the image. ModaLens, a paired image-swap audit, measures how report availability changes image sensitivity: MedGemma-27B on 3,199 paired MIMIC-CXR cases from 293 patients, all 14 questions per case (13 finding-specific and one composite), each image replaced by one from another study, usually of the same patient, with question and report fixed. Under an explicit answer instruction, the model's generated answer changes on 4.26 percent of trials with the report and 20.94 percent without it, a paired increase of 16.7 points (patient-clustered 95 percent CI 15.6 to 17.7), so report availability reduces image-swap sensitivity under this protocol; the original prompt with a lowercase first-token readout gives 4.70 percent against 17.07 percent, and substitutions also move continuous answer scores where the binary predict
    
[^381]: 前向近红外成像对农业机械可通行性判断在彩色图像基础上几乎无增益：一项针对传感器依赖性空间泄漏的场地分离评估

    Forward-Facing Near-Infrared Adds Little to Colour for Farm-Machinery Traversability: A Site-Disjoint Evaluation of Sensor-Dependent Spatial Leakage

    [https://arxiv.org/abs/2609.13265](https://arxiv.org/abs/2609.13265)

    该研究发现，在严格消除空间数据泄漏后，前向近红外成像在白天农业机械可通行性判断中并不比标准彩色相机更优，此前报告的近红外优势实为场地相关的数据泄漏伪影。

    

    在消除空间数据泄漏后，近红外（NIR）成像在白天农业可通行性任务中并不总是优于标准彩色相机。此前声称近红外具有优势的基准测试采用了序列级的数据划分方式，使空间自相关的图像得以进入测试集，从而人为地夸大了近红外的性能，尤其是在困难的稻田边界分割任务上。当使用AI Hub自动驾驶语料库在严格隔离的采集场地上进行评估时，四种测试配置（彩色、近红外、亮度对照及其融合）中没有任何一种能在五个可通行性类别中可靠地超越标准彩色图像。此外，在单一隔离场地上观察到的表面性能提升，在轮换隔离场地后完全无法复现，这表明观察到的收益是特定场地造成的伪影，而非可泛化的改进。在纠正空间泄漏后……

    arXiv:2609.13265v1 Announce Type: cross  Abstract: Near-infrared (NIR) imaging does not consistently outperform standard color cameras for daytime agricultural traversability once spatial data leakage is eliminated. Prior benchmarks suggesting an NIR advantage used sequence-level splits that permitted spatially autocorrelated imagery into test sets, artificially inflating NIR performance, especially on difficult paddy-boundary segmentation.   When evaluated across strictly held-out recording sites using the AI Hub autonomous driving corpus, none of the four tested configurations (color, NIR, a luminance control, or their fusion) reliably surpasses standard color across any of the five traversability classes. Furthermore, apparent performance gains observed at a single held-out site completely fail to replicate when the held-out site is rotated, demonstrating that the observed benefits were site-specific artifacts rather than generalizable improvements.   Correcting for spatial leakage 
    
[^382]: 学习实体本身，而非文件：面向CAD边界表示神经网络的规范输入

    Learn the Solid, Not the File: Canonical Inputs for Neural Networks on CAD Boundary Representations

    [https://arxiv.org/abs/2609.11573](https://arxiv.org/abs/2609.11573)

    该论文揭示了现有B-rep编码器面对同一实体的不同表示时性能会灾难性崩溃，并提出了一种从实体本身派生节点、特征和坐标系的规范区域图输入表示，使神经网络对B-rep变化具有不变性。

    

    边界表示（B-rep）是现代CAD系统用于参数化3D模型的标准格式。事实证明，同一个实体可以由不同的B-rep来表示：例如，两名工程师使用不同的操作、几何内核重建文件、以及导出设置对面的重新划分，都会导致不同的B-rep，尽管底层的实体保持不变。我们证明了现有的B-rep编码器对于同一实体的不同B-rep变化不具备鲁棒性，这些变化包括在标准基准上施加的扰动、CAD软件固有的自然变化，以及设计师对同一零件采用的不同建模方式——为此我们创建了一个基于FreeCAD的人工数据集。主流B-rep编码器的性能往往会灾难性地崩溃。我们提出了规范区域图，这是一种输入表示，其节点、特征和坐标系均派生自实体本身，并展示了理论上的不变性。

    arXiv:2609.11573v1 Announce Type: cross  Abstract: Boundary representation (B-rep) is the standard format used by modern CAD systems for parametric 3D models. It turns out, the exact same solid can be represented by different B-reps: for example, two engineers using different operations, a geometry kernel rebuilding the file, and an export setting repartitioning faces will lead to different B-reps even though the underlying solid remains the same.   We show that existing B-rep encoders are not robust to variation in the B-rep with the same solid on perturbations applied to standard benchmarks, naturally occurring variations inherent to CAD software, and differences in how designers model the same part via a human dataset we created in FreeCAD. The performance of popular B-rep encoders often collapses catastrophically.   We propose the canonical region graph, an input representation whose nodes, features and coordinate frame are derived from the solid itself and show theoretical invaria
    
[^383]: 基于权重冗余的无需前向传播的大语言模型深度剪枝

    Forward-Free LLM Depth Pruning via Weight Redundancy

    [https://arxiv.org/abs/2609.09883](https://arxiv.org/abs/2609.09883)

    提出了一种无需前向传播的深度剪枝方法WRP，通过直接从模型权重中估计层间冗余（比较注意力输出与MLP下投影权重的相似性）来选择剪枝块，无需校准数据即可达到接近基于激活方法的性能。

    

    深度剪枝通过移除完整的Transformer块来降低大语言模型（LLM）的推理成本。基于激活的方法需要通过对校准数据进行前向传播来收集隐藏状态，而现有的无需前向传播的方法则对每个Transformer块单独评分，并不度量块之间的相似性。我们提出了权重冗余剪枝（WRP），这是一种无需前向传播的深度剪枝方法，它从模型检查点的权重中估计层间冗余，从而在无需校准数据或模型前向传播的情况下选择要剪枝的块。WRP比较各层之间的注意力输出和MLP下投影权重，并将它们的成对相似性与相对投影尺度信息相结合。由此得到的全对相似度矩阵用于指导层分组和块选择。在多种剪枝设置、模型家族和下游任务上，WRP始终优于现有的无需前向传播的幅度剪枝方法，并接近基于激活的方法的性能。

    arXiv:2609.09883v1 Announce Type: cross  Abstract: Depth pruning reduces large language model (LLM) inference cost by removing complete Transformer blocks. Activation-based methods collect hidden states through forward passes on calibration data, while existing forward-free methods score each Transformer block separately without measuring similarity between blocks. We propose Weight-Redundancy Pruning (WRP), a forward-free depth-pruning method that estimates inter-layer redundancy from checkpoint weights to select blocks without calibration data or model forward passes. WRP compares attention output and MLP down-projection weights across layers and combines their pairwise similarities with relative projection-scale information. The resulting all-pairs similarity matrix guides layer grouping and block selection. Across multiple pruning settings, model families, and downstream tasks, WRP consistently outperforms existing forward-free magnitude pruning and approaches the performance of ac
    
[^384]: CUA-Universe：一个面向混合 GUI+CLI 智能体的可扩展动态环境

    CUA-Universe: A Scalable and Dynamic Environment for Hybrid GUI+CLI Agents

    [https://arxiv.org/abs/2609.05374](https://arxiv.org/abs/2609.05374)

    CUA-Universe 提出了一个可扩展的环境到数据流水线，将真实桌面软件自动转化为同时支持 GUI 和 CLI 的混合智能体环境，解决了现有计算机使用智能体难以在共享应用状态上协同运用视觉界面与命令行操作的问题。

    

    计算机使用智能体在 OSWorld 和 AndroidWorld 等基准测试上已取得进展，但它们仍然主要通过图形用户界面（GUI）进行操作，往往产生效率低下的执行轨迹。现实世界中的计算机工作是混合式的，既包括对视觉状态的检查，也包括精确、高通量的命令行操作，因此具备能力的智能体必须在共享的应用程序状态上协调这两种模态。然而，可扩展的混合环境仍然稀缺，因为要在真实应用程序上同时支持 GUI 和 CLI，通常需要对每个应用程序进行大量的手工工程。现有智能体也难以互补地使用这两种界面：以 CLI 为主的智能体在涉及界面状态或布局的任务中缺乏视觉感知能力，而以 GUI 为主的智能体在执行那些更适合通过命令完成的操作时效率低下。我们提出了 CUA-Universe，这是一个可扩展的从环境到数据的流水线，能够将真实的桌面软件转化为混合 GUI+CLI 环境。App-Forge 将应用程序适配为……（原文摘要在此处截断）

    arXiv:2609.05374v1 Announce Type: new  Abstract: Computer-use agents have advanced on benchmarks like OSWorld and AndroidWorld, but still act mostly through the GUI, often producing inefficient trajectories. Real-world computer work is hybrid, combining visual-state inspection with precise, high-throughput command-line operations, so capable agents must coordinate both modalities over shared application state. Yet scalable hybrid environments remain scarce because supporting both GUI and CLI over real applications typically requires substantial manual engineering for each application. Existing agents also struggle to use the two interfaces complementarily: CLI-native agents lack visual perception for tasks involving interface state or layout, while GUI-native agents are inefficient for operations better executed through commands. We introduce CUA-Universe, a scalable environment-to-data pipeline that turns real desktop software into hybrid GUI+CLI environments. App-Forge adapts applica
    
[^385]: 预算化继承式智能体记忆验证中的计划指针与记录指令形式

    Plan Pointers and Record-Directive Form in Budgeted Verification of Inherited Agent Memory

    [https://arxiv.org/abs/2609.03450](https://arxiv.org/abs/2609.03450)

    该论文通过十二项注册研究发现，写入智能体记忆库的指令形式（准则、裸ID或指针）会以高度模型依赖的方式显著影响预算受限下的记录选择，长度匹配准则可带来35分的提升，但附加ID可能完全抵消准则的效果。

    

    arXiv:2609.03450v1 公告类型：cross。摘要：一个继承了六条单行记忆的智能体在行动前最多只能拉取一条存档的源记录；写入存储中的指令可以引导这一选择：可以是指向该记录的指针、识别该记录的准则，或两者兼有。在同一仪器谱系上的十二项注册研究（共14,760次尝试）中，我们测量了每种指令形式下请求的去向。在六个直接提供商模型上，长度匹配的准则比裸ID高出+35.0个点 [+31.2, +38.8]（研究D）；而在九个模型的OpenRouter服务面板上，该对比未能通过注册的优越性规则（研究E）。在三个Claude模型上，附加ID会抵消准则的效果（Opus 5: 从40/40降至0/40；研究F-x）；六次字节匹配的编辑使每个精确字符串都产生了各自的效应（研究G），并且在每单元八十次运行的重跑中，三十个复现对比中有十五个处于误差范围内，十五个未获解决，没有一个超出范围（研究G'）。批准行（在Opus 5上+96.0个点）以及一个（摘要在此处截断）

    arXiv:2609.03450v1 Announce Type: cross  Abstract: An agent that inherits six one-line memories may pull at most one archived source record before acting; a directive written into the store can steer that choice: a pointer to the record, a criterion that identifies it, or both. Across twelve registered studies on one instrument lineage (14,760 attempts) we measured where the request goes under each form. On six direct-provider models a length-matched criterion exceeded a bare id by +35.0 points [+31.2, +38.8] (Study D); the contrast failed its registered superiority rule on a nine-model OpenRouter-served panel (Study E). Appending the id cancelled the criterion on three Claude models (Opus 5: 40/40 to 0/40; Study F-x); six byte-matched edits gave each exact string its own effect (Study G), and a re-run at eighty runs per cell left fifteen of thirty replication contrasts within the margin, fifteen unresolved and none beyond (Study G'). A ratification line (+96.0 points on Opus 5) and a 
    
[^386]: 可扩展的Kronecker-Fisher近似：面向十亿参数语言模型压缩的高效Hessian分析

    Scalable Kronecker-Fisher Approximation: Efficient Hessian Analysis for Billion-Parameter Language Models Compression

    [https://arxiv.org/abs/2609.02451](https://arxiv.org/abs/2609.02451)

    本文提出一种可扩展的Kronecker-Fisher近似方法，无需存储完整Fisher矩阵即可对十亿参数语言模型进行高效Hessian分析，发现值投影层是最脆弱的组件，为混合精度分配等压缩与优化策略提供了实用的理论工具。

    

    在本文中，我们提出了一种可扩展的基于Kronecker的近似方法，该方法无需存储整个Fisher矩阵即可捕捉跨层交互，使得对十亿参数规模的神经网络进行实用的Hessian分析成为可能，而此类网络的完整计算是不可行的。我们的方法揭示了一致的脆弱性模式：在多个模型家族中，值投影层表现出最高的敏感性和最强的跨层相关性，而其他组件则表现出架构特定的行为。通过在量化、稀疏化、层间破坏以及破坏后微调方面的大量实验，我们证明了我们的近似与性能下降和性能恢复均具有很强的相关性。我们的框架为识别大模型中的脆弱组件提供了一个实用的、有理论依据的工具，为有引导的压缩与优化策略（如混合精度分配）开辟了新的途径。

    arXiv:2609.02451v1 Announce Type: cross  Abstract: In this paper, we propose a scalable Kronecker-based approximation that captures cross-layer interactions without storing the entire Fisher matrix, enabling practical Hessian analysis for billion-parameter networks where full computation is infeasible. Our approach reveals consistent vulnerability patterns: value projection layers exhibit the highest sensitivity and strongest cross-layer correlations across multiple model families, while other components exhibit architecture-specific behaviors. Through extensive experiments on quantization, sparsification, inter-layer corruption, and post-corruption fine-tuning, we demonstrate that our approximation strongly correlates with both performance degradation and recovery. Our framework provides a practical, theoretically grounded tool for identifying fragile components in large models, opening new avenues for guided compression and optimization strategies, such as mixed-precision allocation,
    
[^387]: 设计写作中的主动式思维伙伴

    Designing Proactive Thought Partners for Writing

    [https://arxiv.org/abs/2609.01588](https://arxiv.org/abs/2609.01588)

    本文提出并探索了“主动式思维伙伴”的设计空间——一种能在写作过程中主动提供可定制高层次认知支持的AI智能体，通过一周的部署研究发现用户会以前瞻性规划配置支持、将建议用于创意生成与自我监控，并重视轻量级的视觉呈现。

    

    写作涉及从构思到修改的多种认知活动，写作者的需求因个体和时刻而异。主动式AI有望在正确的时机提供恰当的支持，然而现有的主动式工具大多专注于通用的文本辅助，例如自动补全。本文研究了主动式思维伙伴的设计空间：这是一类在写作过程中主动提供可定制、更高层次认知支持的AI智能体。我们通过一个技术探针将这一概念实例化，并与16名参与者共同部署使用了一周。该探针允许用户通过配置角色和主动性来创建伙伴。当用户写作时，相关的伙伴会在适当的时机主动提供建议。我们的研究发现，参与者通过前瞻性规划来配置主动式支持，将建议同时用于创意生成和自我监控，并重视轻量级的视觉呈现方式。

    arXiv:2609.01588v1 Announce Type: cross  Abstract: Writing involves diverse cognitive activities, from ideation to revision, and writers' needs vary across individuals and moments. Proactive AI promises to provide the right support at the right time, yet existing proactive tools largely focus on generic textual assistance, such as autocomplete. This paper studies the design space of proactive thought partners: AI agents that proactively offer customizable, higher-level cognitive support during writing. We instantiated this concept in a technology probe and deployed it with 16 participants for one week. The probe allows users to create partners by configuring their roles and proactivity. As users write, relevant partners take the initiative at appropriate moments to offer suggestions. Our findings show that participants configured proactive support through prospective planning, used suggestions for both idea generation and self-monitoring, and valued lightweight visual representations a
    
[^388]: 用于网络压缩的可复用神经基底的数学理论

    A Mathematical Theory of Reusable Neural Bases for Network Compression

    [https://arxiv.org/abs/2609.01550](https://arxiv.org/abs/2609.01550)

    该论文提出线性可复用神经基底架构（LRNBA），通过将网络块表示为共享神经基底的线性组合，在保持稳定训练的同时大幅压缩参数并降低内存成本，使模型在相同参数预算下能够构建更宽更深的网络。

    

    随着大型AI模型在各类应用中日益普及，内存成本已成为训练和推理中的关键瓶颈。为缓解这一问题，我们提出了线性可复用神经基底架构（LRNBA），这是一种旨在提高参数效率并降低内存成本的新型框架。受循环神经网络（RNN）设计的启发，我们方法的核心思想是将每个网络块表示为共享神经基底集合的线性组合，从而在保持稳定训练的同时实现高度的网络压缩率。所提出的架构允许在相同的参数预算下构建显著更宽和更深的网络。大量实验表明，我们的模型与经典架构相比实现了相当甚至更快的收敛速度和更低的损失，同时保持了稳定的训练动态。

    arXiv:2609.01550v1 Announce Type: cross  Abstract: As large AI models become increasingly prevalent across a wide range of applications, memory cost has become a critical bottleneck in both training and inference. To mitigate this issue, we introduce the Linear Reusable Neural Bases Architecture (LRNBA), a novel framework aimed at improving parameter efficiency and reducing memory cost. Inspired by recurrent neural network (RNN) designs, the core idea of our approach is to represent each network block as a linear combination of a shared set of neural bases, thereby enjoying highly network compression rate while maintaining stable training. The proposed architecture allows for the construction of significantly wider and deeper networks under the same parameter budget. Extensive experiments demonstrate that our model achieves comparable or even faster convergence and lower loss than classical architectures, while maintaining stable training dynamics.
    
[^389]: TimeSteer：联合音视频扩散模型中的推理时语音调度

    TimeSteer: Inference-Time Speech Scheduling in Joint Audio-Visual Diffusion Models

    [https://arxiv.org/abs/2609.01277](https://arxiv.org/abs/2609.01277)

    提出TimeSteer——一个无需训练的框架，利用对时间敏感的交叉注意力头定位每条话语的隐含源区间，并借助干净潜变量的耦合结构，在推理时将音视频扩散模型生成的语音精确调度到用户指定的时间区间内。

    

    尽管预训练的联合音视频扩散模型对生成“什么”内容提供了丰富的控制能力，但它们并未对语音“何时”出现提供显式的控制。为解决这一问题，我们研究了“推理时语音调度”这一全新任务：在不微调骨干模型的情况下，将耦合的语音与视觉口型动作放置到用户指定的起止时间区间内。我们揭示了去噪过程的两个内在特性，使这一任务成为可能。其一，一个对时间敏感的文本到音频交叉注意力头，能够在潜在时间轴上揭示每条话语由模型隐含的源区间；其二，预测出的干净潜变量本身已经组织好了耦合的语音与视觉口型动作，因此可以在不重新生成内容的前提下编辑其时间位置。基于这些发现，我们提出了TimeSteer——一个无需训练的框架，它通过“源区间”（Source Span…，原文在此处截断）来定位每条话语的源区间。

    arXiv:2609.01277v1 Announce Type: cross  Abstract: Although pretrained joint audio-visual diffusion models offer rich control over \emph{what} to generate, they provide no explicit control over \emph{when} an utterance should occur. To address this, we study \emph{inference-time speech scheduling}, a novel task that places coupled speech and visual articulation within user-specified begin--end intervals without finetuning the backbone model. We uncover two intrinsic properties of the denoising process that enable this task. First, a timing-sensitive text-to-audio cross-attention head exposes each utterance's model-implied source span along the latent timeline. Second, the predicted clean latent already organizes coupled speech and visual articulation, allowing their temporal placement to be edited without regenerating the content. Building on these discoveries, we propose \textbf{TimeSteer}, a training-free framework that localizes each utterance's source span through \textbf{Source Sp
    
[^390]: 具有有限次测量泛化保证的量子学习中的测量预算分配

    Measurement-Budget Allocation in Quantum Learning with Finite-Shot Generalization Guarantees

    [https://arxiv.org/abs/2608.24891](https://arxiv.org/abs/2608.24891)

    该论文首次系统研究了量子学习中固定测量预算在训练态数量与每态测量次数之间的最优分配问题，证明了有限测量条件下的免分布泛化界，并推导出与数值最优值相差不到 0.1% 的闭式分配规则，实现 $B^{-1/4}$ 的最坏情况收敛速率。

    

    在近期的量子硬件上，估计一个玻恩（Born）概率需要重复执行量子电路。因此，一个拥有固定测量预算 $B$ 的量子学习实验必须决定使用多少个不同的训练态 $n$，以及在每个训练态上花费多少次测量 $S$。我们针对二元量子分类器研究了这一权衡问题，其测量算符 $M$ 由训练数据学习得到，并用新鲜的测量结果进行评估。我们对有界且满足 $L$-利普希茨条件的损失函数证明了一个免分布的泛化界，其中样本项为 $\sqrt{d/n}$ 阶，测量次数项为 $\sqrt{(\log n)/S}$ 阶；在 $B=nS$ 的约束下，这两项朝相反方向变化。通过最小化该边界的闭式代理表达式，我们得到了预算分配规则 $n^* = 2\sqrt{2dB/\log(4B/\delta)}$，$S^* = B/n^*$，在我们评估的所有预算下，其边界值与精确数值最小值的差距不超过 0.1%，且最坏情况下的速率为 $B^{-1/4}$。PennyLane 模拟（摘要在此处截断）

    arXiv:2608.24891v2 Announce Type: replace  Abstract: On near-term quantum hardware, estimating a Born probability requires repeated circuit executions. A quantum learning experiment with a fixed measurement budget $B$ must therefore decide how many distinct training states $n$ to use and how many shots $S$ to spend on each. We study this trade-off for binary quantum classifiers whose measurement operator $M$ is learned from the training data and evaluated with fresh measurement outcomes. We prove a distribution-free generalization bound for bounded, $L$-Lipschitz losses with a sample term of order $\sqrt{d/n}$ and a shot term of order $\sqrt{(\log n)/S}$; under $B=nS$ the two terms move in opposite directions. Minimizing a closed-form surrogate of the bound gives the allocation rule $n^* = 2\sqrt{2dB/\log(4B/\delta)}$, $S^* = B/n^*$, whose bound value is within 0.1% of the exact numerical minimum on all budgets we evaluate, and a worst-case rate of $B^{-1/4}$. PennyLane simulations wit
    
[^391]: 解缠技能表征用于预测性人类建模

    Disentangled Skill Representations for Predictive Human Modeling

    [https://arxiv.org/abs/2608.23776](https://arxiv.org/abs/2608.23776)

    本文提出了SAIL方法，通过解缠的可解释技能表征和反事实子技能交换，实现对人类技能的鲁棒建模和跨情境行为预测。

    

    理解人类技能对于与人类协作、指导或辅助的AI系统非常重要。与依赖单一观测的典型潜在变量估计问题不同，技能是一种持久、组合且基于行为的构造，必须从随时间变化的模式中推断出来。我们引入了具有可解释潜在变量的技能抽象方法（SAIL），这是一种将人类技能建模为从自然行为中推断出的可解释、多维构造的方法。我们的方法产生了一种对瞬时表现波动具有鲁棒性的技能嵌入，并学习人类子技能的可迁移表征。此外，SAIL支持技能感知的行为预测，能泛化到各种领域内情境。我们用每个个体的持久技能嵌入来表示他们，该嵌入控制专家和新手基元之间的混合，并通过反事实子技能交换进行训练以实现解缠。

    arXiv:2608.23776v1 Announce Type: cross  Abstract: Understanding human skill is important for AI systems that collaborate with, coach, or assist people. Unlike typical latent variable estimation problems which rely on single observations, skill is a persistent, compositional, and behaviorally grounded construct that must be inferred from patterns over time. We introduce Skill Abstraction with Interpretable Latents (SAIL), a method for modeling human skill as an interpretable, multi-dimensional construct inferred from naturalistic behavior. Our approach produces a skill embedding that is robust to transient performance fluctuations and learns a transferable representation of human subskills. Furthermore, SAIL supports skill-informed behavior prediction that generalizes across a variety of in-domain contexts. We represent each individual with a persistent skill embedding that controls a blend between expert and novice bases and is trained using counterfactual subskill swaps for disentang
    
[^392]: 基于LLM代理的列间约束发现实现约束感知的合成表格数据生成

    Constraint-Aware Synthetic Tabular Data Generation via Inter-Column Constraint Discovery with LLM Agents

    [https://arxiv.org/abs/2608.15109](https://arxiv.org/abs/2608.15109)

    本文提出了一种基于LLM代理的约束发现与后处理工作流，能自动发现并强制执行表格数据中的方程、线性不等式和逻辑依赖，实现零违规的合成数据生成。

    

    arXiv:2608.15109v1 公告类型：新 摘要：生成结构有效的合成表格数据仍然困难：具有高统计保真度和下游实用性的输出仍可能违反语义上有意义的领域约束。我们研究了三种互补的列间约束族的发现与执行——方程、线性不等式和逻辑依赖。我们统一基于工具的工作流将所有三种约束表示为可机器执行的假设，并应用通用接口进行全表验证、确定性诊断和反例引导的修订。一个与生成器无关的后处理器协调对未修改表格生成器输出的特定族修复。在精选的行为审计和端到端评估中，完整工作流在保留的违规检测方面优于一次性直接提示，而后处理对每个保留的适用约束实现了零测量违规，并提高了下游实用性。

    arXiv:2608.15109v1 Announce Type: new  Abstract: Generating structurally valid synthetic tabular data remains difficult: outputs with high statistical fidelity and downstream utility can still violate semantically meaningful domain constraints. We study the discovery and enforcement of three complementary inter-column constraint families---equations, linear inequalities, and logical dependencies. Our unified tool-grounded workflow represents all three as machine-executable hypotheses and applies a common interface for full-table validation, deterministic diagnosis, and counterexample-guided revision. A generator-agnostic postprocessor coordinates family-specific repairs on outputs from unchanged tabular generators. Across curated behavioral audits and end-to-end evaluations, the complete workflow improves held-out violation detection over one-shot direct prompting, while postprocessing yields zero measured violations for every retained, applicable constraint, improves downstream utilit
    
[^393]: CORA-Diff：面向高效扩散语言模型推理的置信度导向残差接受方法

    CORA-Diff: Confidence-Oriented Residual Acceptance for Efficient Diffusion Language Model Inference

    [https://arxiv.org/abs/2608.11235](https://arxiv.org/abs/2608.11235)

    提出一种无需训练的CORA-Diff方法，利用原生轨迹信号中的置信度和持续性门控来识别并仅处理未稳定的残差位置，从而在不修改模型或得分的情况下加速扩散语言模型推理。

    

    扩散语言模型（DLMs）并行更新多个token，但实际解码器通常使用固定的去噪步数。许多预测在早期就趋于稳定，但分块解码会持续进行直到所有位置都被解析，导致重复的密集前向传播。现有的加速方法通常依赖学习过滤器、修改后的分数、依赖模型或特定缓存机制。我们探讨了是否可以利用原生轨迹信号来识别可能与确定性密集端点匹配的残差位置。我们提出CORA-Diff，一种无需训练的方法，它保留原始转移规则，并仅对规则未解决的位置应用置信度和持续性门控。被接受的token作为上下文保持可见，一旦所有位置都被解析，块处理即终止。这不需要改变骨干网络、学习接受模型或修改logits。我们的理论解释了为什么高置信度、持续性的预测更可能匹配最终结果。

    arXiv:2608.11235v1 Announce Type: new  Abstract: Diffusion language models (DLMs) update many tokens in parallel, yet practical decoders often use a fixed denoising horizon. Many predictions stabilize early, but blockwise decoding continues until all positions are resolved, causing repeated dense forward passes. Existing accelerators often rely on learned filters, modified scores, dependency models, or cache-specific mechanisms. We ask whether native trajectory signals can identify residual positions likely to match the deterministic dense endpoint. We propose CORA-Diff, a training-free method that preserves the original transfer rule and applies confidence-and-persistence gating only to positions that rule leaves unresolved. Accepted tokens remain visible as context, and the block terminates once all positions are resolved. This requires no backbone change, learned acceptance model, or logit modification. Our theory explains why high-confidence, persistent predictions are more likely 
    
[^394]: CoRE：面向测试时强化学习的基于均衡的共识奖励机制

    CoRE: Consensus Rewards via Equilibrium for Test-Time Reinforcement Learning

    [https://arxiv.org/abs/2608.09324](https://arxiv.org/abs/2608.09324)

    该论文提出CoRE方法，将测试时强化学习中的多数投票替换为基于图结构与复制者动态的均衡共识奖励机制，实现精细化伪标签、分级奖励和凝聚度门控，并从理论上证明其严格推广了多数投票且置信度校准可降低恢复正确少数派的阈值。

    

    在无标注的测试数据上，强化学习缺乏真实奖励信号；测试时强化学习方法从模型自身的推演中推导奖励，即奖励那些与N个采样答案的多数投票相匹配的推演。然而这种投票方式会在正确答案属于少数派时将其丢弃，并且对所有与多数派匹配的推演给予完全相同的评分。我们用CoRE（基于均衡的共识奖励）来替代它：N个推演构成一个图，其边融合了答案一致性、推理相似性和生成置信度，并利用复制者动态提取该图的主导集合，从而产生精细化的伪标签、分级的逐推演奖励以及逐问题的凝聚度门控。CoRE严格地推广了投票机制：多数投票可作为其特例被恢复；块值分析给出了一个精确阈值，用于判定共识何时能够从更大的错误多数中恢复正确的少数派；并且可以证明，置信度校准能够以乘法方式降低该阈值。在各种……

    arXiv:2608.09324v2 Announce Type: replace  Abstract: On unlabeled test data, reinforcement learning lacks a ground-truth reward; test-time RL methods derive one from the model's own roll-outs, rewarding those that match the majority vote over N sampled answers. That vote discards a correct answer whenever it is a minority and scores every majority-matching roll-out identically. We replace it with CoRE (Consensus Rewards via Equilibrium): the N roll-outs form a graph whose edges combine answer agreement, reasoning similarity, and generation confidence, and replicator dynamics extract its dominant set, yielding a refined pseudo-label, a graded per-roll-out reward, and a per-question cohesiveness gate. CoRE strictly generalizes voting: majority voting is recovered as a special case; a block-value analysis gives a sharp threshold for when consensus recovers a correct minority against a larger wrong plurality; and confidence calibration provably lowers that threshold multiplicatively. Acros
    
[^395]: CogVis：开放词汇变化检测必须为每个查询重新感知场景吗？

    CogVis: Must Open-Vocabulary Change Detection Perceive the Scene Anew for Every Query?

    [https://arxiv.org/abs/2608.06150](https://arxiv.org/abs/2608.06150)

    受人类视觉认知机制启发，CogVis通过一次性的类别无关变化先验计算和语义记忆校准，将场景级时间感知与查询特定决策解耦，使开放词汇变化检测无需为每个查询重复感知场景。

    

    地球观测需要对不断演变场景中跨越任意语义类别的地表变化进行开放世界监测，这推动了开放词汇变化检测（OVCD）的发展。现有流程要么将语义识别限制在预定义的变化提议内，要么为每个查询重复执行时间比较。在人类视觉中，观察者会先定位场景变化再识别物体，依赖视觉记忆和依赖情境的判断标准，并有选择性地重新检查发生变化的区域。受这一认知机制的启发，我们提出CogVis，将场景级的时间感知与查询特定的决策解耦。具体而言，场景变化感知器对每个图像对仅计算一次类别无关的变化先验。随后，语义记忆校准器为每个图像-查询对检索并调整决策阈值，同时保留其语义响应图。最后，自适应区域过滤器使用学习到的……（摘要在此处截断）

    arXiv:2608.06150v2 Announce Type: replace  Abstract: Earth observation demands open-world monitoring of surface transitions across evolving scenes and arbitrary semantic categories, motivating open-vocabulary change detection (OVCD). Existing pipelines either restrict semantic recognition to predefined change proposals or repeat temporal comparison for each query. In human vision, observers localize scene changes before identifying objects, rely on visual memory and context-dependent criteria, and selectively reinspect altered regions. Motivated by this cognitive mechanism, we propose CogVis to decouple scene-level temporal perception from query-specific decisions. Specifically, a Scene Change Perceptron computes a category-agnostic change prior once per image pair. A Semantic Memory Calibrator then retrieves and adapts decision thresholds for each image-query pair while preserving its semantic response map. Finally, an Adaptive Region Filter verifies connected candidates using learned
    
[^396]: 面向离线强化学习的具有行为优势修正的扩散策略

    Diffusion Policy with Behavioral Advantage Correction for Offline Reinforcement Learning

    [https://arxiv.org/abs/2608.02332](https://arxiv.org/abs/2608.02332)

    该论文提出将行为优势修正的策略评估（BAC-PE）与扩散模型相结合的离线强化学习方法，利用行为策略的Q函数修正学习策略的Q值估计，并通过扩散模型的分布匹配进行策略正则化，从而有效缓解分布偏移引起的悲观保守性和过估计偏差。

    

    在离线强化学习（RL）中，行为数据与学习到的策略之间的分布偏移可能导致错误的Q值估计，从而误导策略优化的方向。为了解决这一问题，我们提出了一种行为优势修正的策略评估（BAC-PE）方法，该方法利用行为策略的Q函数来修正学习到的策略的Q函数，从而缓解悲观保守性和过估计偏差。此外，我们对BAC-PE的收敛性进行了理论分析，并推导出了学习到的Q函数与真实Q函数之间差异的上界。为了缓解分布偏移，本工作采用扩散模型来同时表示行为策略和学习的策略，通过分布匹配实现精确的策略正则化。此外，Q值引导被纳入……（原文截断）

    arXiv:2608.02332v2 Announce Type: replace-cross  Abstract: In offline reinforcement learning (RL), the distribution shift between behavioral data and the learned policy can lead to erroneous \emph{Q}-value estimation, thereby misguiding the direction of policy optimization. To address this issue, we develop a behavioral advantage corrected policy evaluation (BAC-PE) approach, which utilizes the \emph{Q}-function of the behavior policy to correct the learned policy's \emph{Q}-function, thus mitigating pessimistic conservatism and overestimation bias. Furthermore, the convergence of BAC-PE is analyzed theoretically, and an upper bound on the difference between the learned \emph{Q}-function and the true \emph{Q}-function is derived. To alleviate distribution shift, this work employs diffusion models to represent both the behavior policy and the learned policy, performing distribution matching for accurate policy regularization. Additionally, \emph{Q}-value guidance is incorporated into th
    
[^397]: SpatialCLI：先学会借助空间工具推理，再摆脱工具独立推理

    SpatialCLI: Learning to Reason With Spatial Tools, Then Without Them

    [https://arxiv.org/abs/2607.27703](https://arxiv.org/abs/2607.27703)

    该论文提出SpatialCLI框架，通过“调用—学习—内化”三阶段，让视觉语言模型先将专用视觉模型作为空间工具增强感知，再借助冷启动SFT与智能体强化学习优化工具使用，最终通过轨迹言语化内化专业感知能力，实现无需工具的任务级空间推理。

    

    视觉语言模型（VLM）越来越多地被应用于具身智能体中，用于解释视觉输入、推理空间关系，并基于这些推理做出任务级决策。然而，一种根本性的能力不匹配依然存在：通用VLM能够对整体任务进行推理，却常常忽略决定任务成败的视觉细节；而专用视觉模型虽然能捕捉这些细节，却无法将它们转化为任务级决策。在本工作中，我们提出了SpatialCLI，这是一个教会VLM借助空间工具进行推理，并逐步内化专用模型所提供的专业感知能力的框架。SpatialCLI分为三个阶段：（1）调用：将专用视觉模型作为空间工具提供给VLM，以增强其感知能力；（2）学习：利用冷启动监督微调（Cold-Start SFT）与智能体强化学习（agentic RL）来提升工具使用能力；（3）内化：将成功的工具使用轨迹进行言语化表达，从而内化专业感知能力。

    arXiv:2607.27703v3 Announce Type: replace  Abstract: Vision-language models (VLMs) are increasingly used in embodied agents to interpret visual inputs, reason about spatial relationships, and make task-level decisions based on that reasoning. However, a fundamental capability mismatch remains: general VLMs can reason about the overall task but often miss the visual details that determine success, while specialist vision models can capture those details but cannot translate them into task-level decisions. In this work, we propose SpatialCLI, a framework that teaches VLMs to reason with spatial tools and progressively internalize the specialist perceptual capabilities they provide. SpatialCLI proceeds in three stages: (1) Call exposes specialist vision models as spatial tools to augment the VLM's perception; (2) Learn uses Cold-Start SFT and agentic RL to improve tool use; and (3) Internalize verbalizes successful tool-use trajectories to internalize specialist perceptual capabilities. W
    
[^398]: 临床脑电图基础模型基准测试的阴性对照方案：数据集身份识别与外部队列压力测试

    A Negative-Control Protocol for Clinical EEG Foundation-Model Benchmarks: Dataset Identity and External-Cohort Stress Testing

    [https://arxiv.org/abs/2607.24519](https://arxiv.org/abs/2607.24519)

    该论文提出了一种阴性对照协议，证明脑电图基础模型的性能提升可能源于数据集身份识别而非实际泛化能力，并通过外部队列压力测试验证了这一现象。

    

    摘要：脑电图基础模型的性能提升可能依赖于队列、导联配置或探针设计。我们在四个基准数据集以及韩国CAUEEG数据集上，对五个模型在五个任务中进行了评估，并在存在标识符的情况下使用受试者不重叠验证。CAUEEG是记录级别的，并带有标注的无重叠保留敏感性。在匹配的CAUEEG正常/轻度认知障碍/痴呆分类任务（1,187条记录）中，经典特征达到0.734的宏AUROC（增强敏感性：0.736），而BIOT-bipolar16为0.677，CBraMod为0.669，REVE为0.568。标注的无重叠保留子集保持了经典方法优于REVE的顺序（0.717对比0.565）。所有五个编码器在折内PCA-50之前和之后均以1.000解码数据集身份；标签置换后降至随机水平，而平衡子样本仍保持1.000。这确立了数据集成员身份，而非因果位点、地理或人群效应。一个匹配的完全随机初始化的编码器...

    arXiv:2607.24519v3 Announce Type: replace-cross  Abstract: EEG foundation-model gains may depend on cohort, montage, or probe design. We evaluated five models on five tasks across four benchmark datasets plus Korean CAUEEG, using subject-disjoint validation where identifiers exist. CAUEEG is recording-level with an annotated no-overlap held-out sensitivity. On matched CAUEEG normal/mild cognitive impairment/dementia classification (1,187 recordings), classical features reached 0.734 macro-AUROC (enhanced sensitivity: 0.736), versus BIOT-bipolar16 0.677, CBraMod 0.669, and REVE 0.568. The annotated no-overlap held-out subset preserved the classical-over-REVE ordering (0.717 versus 0.565). All five encoders decoded dataset identity at 1.000 before and after in-fold PCA-50; label permutations collapsed to chance and balanced subsamples remained at 1.000. This establishes dataset membership, not a causal site, geography, or population effect. A matched fully randomly initialized encoder wa
    
[^399]: 一种人类增强型智能体工作流用于观察性因果推断

    A Human-Augmenting Agentic Workflow for Observational Causal Inference

    [https://arxiv.org/abs/2607.22443](https://arxiv.org/abs/2607.22443)

    oci-agent 是一个人类在环的开源智能体工作流，通过自动化协变量平衡检验、倾向得分修剪和敏感性分析等繁琐环节，让研究者能够专注于观察性因果推断中的问题构建与假设审视。

    

    数据分析智能体正日益成为应用与科学研究中的常用工具。然而，对于观察性因果推断（OCI）这类高度专业化的任务，人类监督对于确保结果的有效性仍然至关重要。我们介绍了 oci-agent，这是一个实现了人类在环智能体工作流的开源 Python 包，用于观察性因果推断。oci-agent 旨在自动化应用因果推断中至关重要但繁琐的环节，例如协变量平衡性检验、倾向得分修剪和敏感性分析，从而让人类能够专注于更细致的任务，例如构建研究问题、审视假设以及评估诊断结果与分析结论。我们于2026年6月首次开源了 oci-agent，最初支持对单一二元处理的平均处理效应进行双重稳健学习。此后，我们增加了对异质性处理效应估计等功能的支持……

    arXiv:2607.22443v2 Announce Type: cross  Abstract: Data analysis agents are becoming increasingly common tools for applied and scientific research. Yet, for highly specialized tasks such as Observational Causal Inference (OCI), human oversight remains essential to ensuring the validity of results. We introduce oci-agent, an open-source Python package that implements a human-in-the-loop agentic workflow for observational causal inference. oci-agent is designed to automate vital but laborious aspects of applied causal inference, such as covariate balance checking, propensity score trimming, and sensitivity analysis, so that humans can focus on more nuanced tasks, such as framing questions, scrutinizing assumptions, and evaluating diagnostics and results.   We initially open-sourced oci-agent in June 2026 with support for doubly robust learning of the average treatment effect of a single binary treatment. Since then, we have added support for heterogeneous treatment effect estimation and 
    
[^400]: 精准但脱节：配备专职审稿代理的多智能体系统能更可靠地纠正错误吗？

    Precise but Uncoupled: Do Multi-Agent Systems Correct Errors More Reliably with a Dedicated Reviewer Agent?

    [https://arxiv.org/abs/2607.15388](https://arxiv.org/abs/2607.15388)

    研究发现，尽管专职审稿代理能提供更精确的反馈并提高即时纠正率，但同伴讨论机制在大多数基准上最终取得了更高的准确率，揭示了反馈精确度与最终纠错效果之间的脱节。

    

    在基于大语言模型（LLM）的多智能体系统中，指派专职审稿代理是一种常见的设计选择。其背后的直觉是：更精确的反馈应当带来更好的答案。那么与同伴讨论（即智能体共同批评一个共享答案并提出替代方案）相比，专职审稿是否真的能提升团队表现？我们使用GPT-OSS和Gemma 4模型，比较了两种完整协议与两种单智能体基线，并在五个数学与科学推理基准上进行评测，包括Omni-MATH、SciBench和LAB-Bench。在全部十个实验设置中，专职审稿模式下的审稿精确度更高，智能体也更频繁地修改被标记的答案。在已被评分的回答中，专职审稿在七个设置中具有更高的即时纠正率，尽管评分覆盖率有所差异。然而，同伴讨论在八个设置中取得了更高的最终准确率，其中五个优势在经过多重比较校正后依然显著。在4,181个Omni-MATH问题上

    arXiv:2607.15388v2 Announce Type: replace  Abstract: Assigning a dedicated reviewer agent is a common design choice in LLM-based multi-agent systems. The intuition is that more precise feedback should lead to better answers. Does dedicated review improve team performance compared with peer discussion, where agents critique a shared answer and propose alternatives? We compare two complete protocols and two single-agent baselines using GPT-OSS and Gemma 4. The five mathematical and scientific reasoning benchmarks include Omni-MATH, SciBench, and LAB-Bench. In all ten settings, reviewer precision was higher under dedicated review, and agents revised flagged answers more often. Among scored responses, dedicated review also had a higher immediate correction rate in seven settings, though scoring coverage varied. Yet peer discussion achieved higher final accuracy in eight settings. Five of these gains remained significant after adjustment for multiple comparisons. On 4,181 Omni-MATH problems
    
[^401]: 追踪、排序、破解：认知工作记忆扩展语言智能体的多跳推理能力

    Track, Rank, Crack: Epistemic Working Memory Scales Multi-Hop Reasoning in Language Agents

    [https://arxiv.org/abs/2607.12267](https://arxiv.org/abs/2607.12267)

    SLEUTH通过结构化的认知工作记忆（已确认事实、按证据排序的假设、驱动行动的开放问题）将语言智能体的调查状态显式化，解决了推理链增长导致的上下文稀释问题，在五个多跳推理基准上显著超越现有基线。

    

    交替进行推理与工具使用的语言智能体，随着推理链长度的增加性能会急剧下降，即使每个单独步骤都很简单。我们将这一问题归因于上下文稀释：智能体的调查状态（已确认的信息、怀疑的内容、以及仍需要获取的信息）仅隐式地存在于不断增长的上下文窗口中，早期的发现会被后续的检索内容所掩埋。我们提出了SLEUTH，它通过结构化的认知工作记忆将这种状态显式化并使其可操作：智能体维护基于来源溯源的已确认事实、按证据强度排序的活跃假设，以及直接驱动下一步行动的开放问题。在五个多跳推理基准和五个成熟基线方法的对比中，SLEUTH在所有基准上均超越了最强的成熟基线，在HotpotQA上提升5分，在2到4跳的推理链上提升10-12分，无需多次尝试即超越了Reflexion，并超越了近期记忆类方法的适配版本。

    arXiv:2607.12267v2 Announce Type: replace-cross  Abstract: Language agents that interleave reasoning and tool use degrade sharply as reasoning chains lengthen, even when each individual step is easy. We trace this to context dilution: an agent's investigative state (what it has confirmed, what it suspects, and what it still needs) lives only implicitly in a growing context window, where early discoveries are buried under later retrievals. We introduce SLEUTH, which makes this state explicit and actionable through a structured epistemic working memory: the agent maintains Confirmed Facts grounded to sources, Active Hypotheses ranked by evidence, and Open Questions that directly drive its next action. Across five multi-hop benchmarks and five established baselines, SLEUTH improves over the strongest established baseline on every benchmark, by +5 points on HotpotQA and 10-12 points on 2- to 4-hop chains, surpassing Reflexion without multiple episodes and adaptations of recent memory and b
    
[^402]: 相同的故事，不同的旅程：探索基于人设的对话代理，利用同龄人帖子支持职业探索

    Same Stories, Different Journeys: Exploring Persona-Grounded Conversational Agents for Supporting Career Exploration with Peers' Posts

    [https://arxiv.org/abs/2607.11039](https://arxiv.org/abs/2607.11039)

    本研究开发了基于同龄人求职帖子构建人设并遵循自我决定理论的对话代理JobMate，相比静态浏览帖子，它通过支持案例选择与持续提问，帮助年轻求职者更好地完成职业探索中的意义建构，减少隐性焦虑。

    

    年轻求职者经常通过浏览同龄人分享求职经历的帖子来探索自己的职业可能性。然而，静态浏览要求他们自行重构碎片化的案例，并私下判断他人的经历对自己意味着什么，有时还会因向上社会比较而加剧焦虑。本文研究了将这些帖子转化为基于人设的对话如何重塑这一意义建构过程。我们开发了JobMate原型系统，其中的智能体基于同龄人帖子构建人设，并遵循自我决定理论（self-determination theory）与用户对话。在一项有24名参与者参与的组间对比研究中，在小红书上浏览帖子虽然展示了多样化的职业轨迹，但案例重构和比较工作很大程度上仍留给用户，而JobMate则支持案例选择和持续提问。这些对话还促使用户表达出此前隐性的限制因素和接纳……

    arXiv:2607.11039v2 Announce Type: replace-cross  Abstract: Young job seekers frequently explore their career possibilities by browsing peers' posts that share job-seeking experiences. However, static browsing requires them to reconstruct fragmented cases and privately judge what others' experiences mean for themselves, sometimes intensifying anxiety through upward social comparison. In this paper, we examine how transforming these posts into persona-grounded conversations reshapes this sensemaking process. We developed JobMate, a prototype featuring agents that have personas built upon peers' posts and follow the self-determination theory to converse with users. In a between-subjects comparative study with 24 participants, RedNote browsing exposed diverse trajectories but left reconstruction and comparison largely to users, whereas JobMate supported case selection and continued questioning. The conversations further prompted users to articulate previously implicit constraints and accep
    
[^403]: 大语言模型作为陪审团：跨模型共识在推理任务上可超越过程奖励模型

    LLMs as a Jury: Cross-Model Consensus Can Outperform Process Reward Models for LLM Reasoning

    [https://arxiv.org/abs/2607.10139](https://arxiv.org/abs/2607.10139)

    本文提出利用跨模型共识作为推理时验证信号，通过多个独立训练模型对答案的一致性选择正确答案，在竞赛数学上达到接近神谕选择器的性能，其核心机制是错误去相关。

    

    摘要：从候选推理链池中选择正确答案是测试时扩展的核心机制，但标准选择器各有代价：自一致性继承了其重采样单一模型的错误，而训练奖励模型需要标注数据且在分布外泛化能力差。我们研究第三种信号，在推理时免费可用：跨模型共识，即独立训练的模型各自解决一次问题后，对最终答案的一致程度。我们将专家组视为一个“大语言模型陪审团”，其中验证信号是共识结构本身，没有模型对另一个模型的工作进行评分。在七个基准测试中，该方法比自一致性选择正确答案更准确，且远优于模型自我评分候选答案：在竞赛数学上，它完全弥合了与神谕选择器的差距，而自我评分几乎未缩小差距。其机制是错误去相关：独立训练的模型出错模式不同。

    arXiv:2607.10139v3 Announce Type: replace-cross  Abstract: Selecting the correct answer from a pool of candidate reasoning chains is the engine of test-time scaling, yet the standard selectors each carry a cost: self-consistency inherits the errors of the single model it resamples, and trained reward models need labeled data and transfer poorly off-distribution. We study a third signal, free at inference time: cross-model consensus, the degree to which independently trained models, each solving the problem once, agree on a final answer. We treat the panel as an LLM-jury, in which the verification signal is the structure of agreement itself, with no model scoring another's work. Across seven benchmarks it selects correct answers better than self-consistency and far better than a model scoring its own candidates: on competition math it closes the entire gap to an oracle selector, while self-scoring closes almost none. The mechanism is error decorrelation: independently trained models err
    
[^404]: 知识与权限的分布位置会改变智能体基准测试所能衡量的问题

    Where Knowledge and Authority Sit Changes What an Agent Benchmark Can Resolve

    [https://arxiv.org/abs/2607.02975](https://arxiv.org/abs/2607.02975)

    该论文提出 Incognita 基准，通过将客服任务的知识、工具和权限从集中式接口分散到不同人员（社会化访问）来保持任务与成功标准不变，发现这种访问分布的改变会降低所有受测大模型智能体的成功率，同时能更好地区分不同模型的能力差异。

    

    大多数智能体基准测试将事实、工具和权限集中在同一个接口之后，而现实组织则将它们分散在不同的人员之间。Incognita 基准探讨了这样一个问题：当任务和成功标准保持不变，而访问方式发生改变时，会发生什么。我们将十八个客服任务转化为三种设置：直接访问、单一已知中介，以及六个需要探索其能力边界的角色隔离参与者。在对四个模型进行的 864 次试验中，社会化访问降低了所有模型的成功率，其中两个模型的预设置信区间排除了零。受测的最新模型 gpt-5.6-sol 在社会化访问下取得了最高的成功率 0.65，相比集中式间接访问下降了 0.11，其置信区间包含零。探索性比较显示，在社会化访问设置下，六对模型中有五对被区分开来，而在该样本量下，两种集中式设置均未能区分任何模型对。在事后按任务分组的检验中，三个两两交互的 p 值仍保持显著。

    arXiv:2607.02975v2 Announce Type: replace  Abstract: Most agent benchmarks put facts, tools and permissions behind one interface. Real organizations spread them across people. Incognita asks what happens when the task and success criterion stay fixed but access does not. We transform eighteen customer-service tasks into three settings: direct access, one known intermediary, and six role-isolated participants whose capabilities must be discovered. Across 864 trials with four models, social access reduced success for every model; the pre-specified intervals excluded zero for two. The latest tested model, gpt-5.6-sol, achieved the highest social-access success at 0.65, a 0.11 decrease from centralized indirect access with an interval that included zero. Exploratory comparisons separated five of six model pairs under social access, while neither centralized setting separated any at this sample size. In post-hoc task-blocked tests, three pairwise interaction $p$-values remained significant 
    
[^405]: 一种带页面级证据检查的智能体网络数据收集约束框架

    A Constrained Framework for Agentic Web Data Collection with a Page-Wide Evidence Check

    [https://arxiv.org/abs/2607.00035](https://arxiv.org/abs/2607.00035)

    该论文提出一种将配置、检查、门控与审查显式化的智能体网络数据收集约束框架，并证明页面级证据检查能有效检测错误标题和被篡改的输出，而传统评分门控对此完全失效。

    

    我们提出了一种用于智能体网络数据收集的约束框架，该框架将配置、入口检查、执行、输出门控、回退和审查等环节显式化。我们审计了138个构建的请求，在成对快照上重放了30个HTML任务，评估了十个预测的API样本，并运行了单独的源一致性审计。类型化提示为118个请求选择了参考收集器类型，但其中只有38个配置在适配后通过了入口验证。在HTML快照上，适配后的配置每个快照仅匹配了618个请求值中的137个，而站点模板则获取了全部618个。评分门控对每个干净的输出以及每个故意错标标题的输出都给出了0.90的分数。页面级标题检查检测出了30个错误标题案例中的26个。一项单独的诊断将每个字段与其运行时映射所选择的值进行比较，它拒绝了全部60个在收集后被篡改的输出，同时接受了全部30个未篡改的输出。

    arXiv:2607.00035v2 Announce Type: replace  Abstract: We present a constrained framework for agentic web data collection that makes configuration, entry checks, execution, output gates, fallback, and review explicit. We audit 138 constructed requests, replay 30 HTML tasks on paired snapshots, evaluate ten projected API samples, and run a separate source-consistency audit. The typed prompt selected the reference collector type for 118 requests, but only 38 of those configurations also passed entry validation after adaptation. On the HTML snapshots, adapted configurations matched 137 of 618 requested values per snapshot, whereas site templates obtained all 618. The score gate assigned 0.90 to every clean output and to every output with deliberately misassigned titles. The page-wide title check detected 26 of 30 wrong-title cases. A separate diagnostic compared each field with the value selected by its runtime mapping. It rejected all 60 outputs altered after collection but accepted all 30
    
[^406]: UCOB：通过信用感知的在策略双向自蒸馏学习利用与演化智能体技能

    UCOB: Learning to Utilize and Evolve Agentic Skills via Credit-Aware On-Policy Bidirectional Self-Distillation

    [https://arxiv.org/abs/2606.29502](https://arxiv.org/abs/2606.29502)

    UCOB提出信用感知的在策略双向自蒸馏框架，以同一任务和锚点状态下回报更高的上下文视图作为局部教师，学习何时利用智能体技能并纠正误导性技能使用，进而通过效用感知的技能更新与反思自训练实现技能演化。

    

    技能可以通过将过往经验作为文本指导进行复用，从而改进智能体强化学习，但检索到的技能并不总是可靠的：它们可能在一个状态下有帮助，而在另一个状态下产生误导。这使得常见的“特权教师”假设变得脆弱，即认为技能条件化的提示可以被当作无条件提示的固定教师。我们提出UCOB，一个首先通过信用感知的在策略双向自蒸馏学习何时利用智能体技能、随后通过效用感知的技能更新和反思自训练来演化这些技能的框架。UCOB从技能条件化提示和无技能提示构建两个在策略上下文视图，比较共享相同任务和锚点状态的各条轨迹的剩余回报，并将回报更高的视图作为局部教师。由此产生的局部信用信号能够内化有用的技能条件化行为、纠正误导性的技能使用，并进一步更新双粒度的技能库（原文在此处截断）。

    arXiv:2606.29502v3 Announce Type: replace  Abstract: Skills can improve agentic reinforcement learning by reusing past experience as textual guidance, but retrieved skills are not always reliable. They may help in one state while misleading in another. This makes the common privileged-teacher assumption fragile, namely that a skill-conditioned prompt can be treated as a fixed teacher for the no-skill prompt. We propose UCOB, a framework that first learns when to utilize agentic skills via credit-aware on-policy bidirectional self-distillation, then evolves them through utility-aware skill updates and reflection self-training. UCOB constructs two on-policy context views from skill-conditioned and no-skill prompts, compares return-to-go among rollouts sharing the same task and anchor state, and uses the higher-return view as the local teacher. The resulting local credit signal internalizes useful skill-conditioned behavior, corrects misleading skill usage, and further updates the dual-gr
    
[^407]: 让AI科学家从证据到结论全程可审计

    Making AI Scientists Auditable from Evidence to Claim

    [https://arxiv.org/abs/2606.18874](https://arxiv.org/abs/2606.18874)

    本文提出Xcientist系统，基于共享证据图谱提出设计变更并在每次修改时将代码实现与实验结果同研究提案逐一核对，实现AI科学家从证据到结论的全流程可审计，将不可验证的审计记录比例降至7.2%，远低于其他系统的41.8-58%。

    

    当AI科学家在实现过程中修改方法时，它们可能报告出准确的结果，却将其归因于一个从未真正测试过的设计。本文提出Xcientist，一个利用共享证据图谱中的先前发现来提出设计变更并规划如何验证这些变更的研究系统。在每次修改时，Xcientist都会将实际实现和已完成的对比实验与研究提案进行核对。在交通预测任务中，这些检查发现代码已悄然替换了它本应改进的预测器。Xcientist恢复了该预测器，并对所提出的修正方案单独进行了测试。我们对Xcientist以及另外三个系统在智能体记忆、交通预测和物理信息学习等研究中进行了审计。每条审计记录评估的是一个主张与其引用文献、执行代码或实验结果之间的一个支撑关系。在固定审计预算下，Xcientist有7.2%的记录无法验证支撑关系，而其他系统则高达41.8-58……（摘要原文在此处截断）

    arXiv:2606.18874v5 Announce Type: replace  Abstract: When AI scientists revise a method during implementation, they may report accurate results yet attribute them to a design they never tested. Here we introduce Xcientist, a research system that uses prior findings in a shared evidence graph to propose design changes and plan how to test them. At each revision, Xcientist checks the implementation and completed comparisons against the proposal. In traffic forecasting, these checks revealed that the code had replaced the predictor it was meant to improve. Xcientist restored the predictor and tested the proposed correction separately. We audited Xcientist and three other systems across studies of agent memory, traffic forecasting and physics-informed learning. Each audit record assessed one support relation between a claim and the cited literature, executed code or experimental results. Under a fixed audit budget, support remained unverifiable in 7.2% of records for Xcientist and 41.8-58.
    
[^408]: “AI对齐”包含相互竞争的技术优先事项

    'AI Alignment' Encompasses Competing Technical Priorities

    [https://arxiv.org/abs/2606.14315](https://arxiv.org/abs/2606.14315)

    论文指出“AI对齐”一词实际涵盖多个相互竞争的概念，同一干预措施在不同对齐理念下可能效果截然相反，因此研究者应明确区分政策分歧、方法论分歧，以及作为高层理想的“对齐”与实证中的“对齐代理指标”。

    

    机器学习文献中包含许多被归入“AI对齐”这一标题下的不同概念。在结合相应研究计划的背景指出三种AI对齐概念之后，我们主张：现实中的干预措施可能在某一种对齐概念下促进“AI对齐”，而从其他概念的视角来看却可能产生适得其反的效果。我们认为，对齐理念之间的紧张关系源于背景威胁模型的差异，以及规范性取向的差异。基于我们的分析，旨在推进“AI对齐”目标的研究者应当做到以下五点：第一，不应将政策层面的分歧与科学范围的分歧混为一谈；第二，应当明确承认方法论上的分歧；第三，研究者应区分作为高层理想的“AI对齐”与实证研究中使用的具体“对齐代理指标”；第四，应使用更……（原文摘要至此被截断）

    arXiv:2606.14315v1 Announce Type: cross  Abstract: The ML literature contains many distinct concepts falling under the heading of 'AI alignment'. After noting three concepts of AI alignment in the context of their corresponding research programs, we claim that realistic interventions may promote 'AI alignment' under one conception while being actively counterproductive from the perspective of others. We suggest that tensions between alignment ideals emerge due to differences in background threat-models, alongside differences in normative orientations. In light of our analysis, researchers aiming to further the goal of 'AI alignment' should do five things. First, they should not conflate distinctions of policy and distinctions of scientific scope; second, methodological disagreements should be acknowledged explicitly; third, researchers should distinguish between 'AI alignment' as a high-level ideal and specific 'alignment proxies' used in empirical research; fourth, they should use mor
    
[^409]: 超越虚假的安全感：强化学习诱导的优化抗性与对抗鲁棒性互补

    Beyond a False Sense of Security: RL-Induced Optimization Resistance Complements Adversarial Robustness

    [https://arxiv.org/abs/2606.12251](https://arxiv.org/abs/2606.12251)

    该研究发现强化学习训练本身即可使图像分类器产生优化抗性，无需任何额外防御机制，就能将CIFAR-10上的PGD对抗准确率从5%提升至56%，且干净准确率仅损失2-3%，其原理在于RL使输入梯度更小且方向稳定性更低，从而阻碍攻击优化。

    

    基于梯度的防御方法常被批评为提供了虚假的安全感，因为它们增加了额外的组件，并且可以被自适应攻击者绕过。我们重新审视了这一假设，探究优化抗性是否可以直接从训练过程本身产生，而无需引入额外的机制或攻击面。我们证明强化学习（RL）能够在图像分类器中诱导出这种抗性。在CIFAR-10、CIFAR-100和ImageNet-100数据集上，RL训练的模型大幅降低了基于梯度优化的攻击的有效性；在CIFAR-10上，PGD对抗准确率从5%提升至56%，而干净样本准确率仅损失2-3%。通过损失景观和梯度分析，我们表明RL产生了更小、方向稳定性更低的输入梯度，从而阻碍了攻击的优化过程。我们进一步区分了对抗鲁棒性的两个组成部分：优化抗性（它限制攻击者的优化能力）

    arXiv:2606.12251v2 Announce Type: replace-cross  Abstract: Gradient-based defenses are often dismissed as providing a false sense of security, as they add extra components and can be bypassed by adaptive attackers. We revisit this assumption by asking whether optimization resistance can instead emerge from the training process itself, without introducing additional mechanisms or attack surfaces. We show that reinforcement learning (RL) induces such resistance in image classifiers. Across CIFAR-10, CIFAR-100, and ImageNet-100, RL-trained models substantially reduce the effectiveness of gradient-based optimization; on CIFAR-10, PGD adversarial accuracy increases from 5% to 56% with only a 2--3% loss in clean accuracy. Through loss-landscape and gradient analyses, we show that RL yields smaller, less directionally stable input gradients, thereby hindering attack optimization. We further distinguish two components of adversarial robustness: optimization resistance, which limits an attacker
    
[^410]: 安全是情境化的，而LLM裁判不是：探索评估者的僵化先验

    Safety is Contextual, LLM-Judges Are Not: Navigating the Rigid Priors of Evaluators

    [https://arxiv.org/abs/2606.07874](https://arxiv.org/abs/2606.07874)

    本研究揭示了LLM安全裁判存在僵化的先验，当上下文信息或安全定义偏离其内部先验时往往无法更新评估，暴露了其作为大规模安全评估工具的关键局限。

    

    LLM-as-judge（大语言模型作为裁判）是在大规模场景下评估安全性的主要方法。尽管其重要性不言而喻，LLM裁判本身却很少在简单、静态基准测试的人类一致性之外得到评估。因此，我们研究了LLM-as-judge两个尚未被充分探索但至关重要的特性：它们对上下文信息的敏感性，以及它们对不同安全定义的可引导性——而这些安全定义可能与其内部安全先验并不一致。我们评估了13个通用大语言模型和安全专用裁判模型的安全评判能力，并研究了新颖上下文信息和变化的安全定义所带来的影响。我们发现，虽然LLM裁判能够从新信息中学习，但当上下文或安全定义偏离其先验时，它们总体上不太可能更新自己的评估结果。

    arXiv:2606.07874v3 Announce Type: replace  Abstract: LLMs-as-judges are the primary way to evaluate safety at scale. Despite their importance, LLM-judges themselves are rarely evaluated beyond human agreement in simple, static benchmarks. We therefore investigate two under-explored but crucial properties of LLMs-as-judges: their sensitivity to in-context information, and their steerability to differing safety definitions, which may not align with their internal safety priors. We evaluate the safety judging abilities of 13 generalist LLMs and safety-specific judges, and investigate the impact of novel in-context information and changing safety definitions. We find that while LLM-judges can learn from new information, they are broadly unlikely to update their evaluations if the context or safety definition departs from their prior.
    
[^411]: Samudra 2：跨分辨率的海洋模拟器扩展

    Samudra 2: Scaling Ocean Emulators across Resolutions

    [https://arxiv.org/abs/2606.02610](https://arxiv.org/abs/2606.02610)

    Samudra 2 通过采用更宽的 U-Net 主干网络（含改进的 ConvNeXt 风格模块）以及根据预测误差动态重加权各输出通道的损失函数，克服了首个自回归海洋神经模拟器 Samudra 的方差坍缩和印记伪影两大长期失效模式，实现了海洋模拟向更高分辨率的扩展。

    

    海洋环流模式是气候科学的重要工具，但其计算成本高昂，限制了集合模拟的规模和可探索的强迫情景数量。神经模拟器有望带来数量级的加速，然而现有的海洋模拟器尚未将精细的空间分辨率与多年的自回归滚动预测相结合。Samudra 是首个能够进行数十年全球滚动预测的自回归神经海洋模拟器，但其分辨率仅限于 1°，且容易产生两种长期失效模式：方差坍缩（即时间变率的丢失）和印记伪影（即速度场模式泄漏到深海场中）。我们提出了 Samudra 2，它引入了更宽的 U-Net 主干网络，采用改进的 ConvNeXt 风格模块并降低了模块内部扩展因子，同时采用一种动态损失函数，根据各输出通道的预测误差对其进行重新加权，从而增强慢速演化的深海场的梯度。在……（摘要在此处截断）

    arXiv:2606.02610v3 Announce Type: replace-cross  Abstract: Ocean general circulation models (OGCMs) are essential to climate science but computationally expensive, limiting ensemble size and forcing scenarios. Neural emulators promise orders-of-magnitude speedups, yet existing ocean emulators have not combined fine spatial resolution with multi-year autoregressive rollouts. Samudra, the first autoregressive neural ocean emulator to produce multi-decade global rollouts, is limited to $1^\circ$ resolution and is prone to two long-horizon failure modes: variance collapse, the loss of temporal variability, and imprinting artifacts, in which velocity patterns leak into deep-ocean fields. We present Samudra 2, which introduces a wider U-Net backbone with modified ConvNeXt-style blocks and a reduced block-internal expansion factor, together with a dynamic loss that reweights output channels according to their prediction errors, strengthening gradients for slow-evolving deep-ocean fields. At $
    
[^412]: 建模深度歧义：一种用于无飞行点深度估计的混合密度表示

    Modeling Depth Ambiguity: A Mixture-Density Representation for Flying-Point-Free Depth Estimation

    [https://arxiv.org/abs/2606.02552](https://arxiv.org/abs/2606.02552)

    提出混合密度表示MDA，让模型为每个像素预测多个深度假设及其概率，从而从根本上消除深度估计中物体边界处的“飞行点”伪影。

    

    尽管深度估计技术不断进步，飞行点仍是一种持续存在的失效模式：在物体边界附近，深度估计器常常在前景与背景表面之间的空白区域预测出虚假的三维点。我们将这一伪影归因于一种标准的建模选择：为每个像素仅分配单一的深度假设。在边界处，一个像素可能同时跨越前景和背景表面，因此其真实深度在两者之间存在歧义。预测单一深度的模型无法同时保留这两种可能性，因此训练过程会将预测拉向一个既不属于前景也不属于背景表面的中间深度。我们提出了MDA——一种混合密度表示，使模型能够为每个像素预测多个深度假设及其对应的概率。在边界附近，不同的假设可以分别与不同的表面对齐，最终解码出的深度从这些假设中选取，而不是被放置在两个表面之间的空白区域。

    arXiv:2606.02552v2 Announce Type: replace-cross  Abstract: Despite advances in depth estimation, flying points remain a persistent failure mode: near object boundaries, depth estimators often predict spurious 3D points in the empty space between foreground and background surfaces. We trace this artifact to a standard modeling choice: assigning each pixel a single depth hypothesis. At boundaries, a pixel can straddle a foreground and a background surface, so its true depth is ambiguous between the two. A model that predicts a single depth cannot keep both possibilities, so training instead pulls the prediction toward an intermediate depth that lies on neither surface. We address this with MDA, a mixture-density representation that lets the model predict multiple depth hypotheses and their associated probabilities for each pixel. Near boundaries, different hypotheses can align with different surfaces, and the decoded depth is selected from one of these hypotheses rather than placed in th
    
[^413]: 事实的未来：追踪事实性生成-验证差距

    The Future of Facts: Tracing the Factual Generation-Verification Gap

    [https://arxiv.org/abs/2605.27564](https://arxiv.org/abs/2605.27564)

    该论文追踪了四个开源模型家族在知识获取、持续学习和知识更新三个训练阶段中生成与验证能力的发展，发现事实知识的验证能力总是先于生成能力被习得、对持续学习更鲁棒，且事实更新会使模型陷入同时认可新旧答案的“多元宇宙”状态。

    

    语言模型正在成为人们获取事实知识的默认接口，然而它们验证输出的可靠性往往高于生成输出的可靠性。这种“生成-验证差距”（GV-gap）是近期自我改进与推理领域许多进展的基础，但其在事实知识方面的具体动态仍鲜为人知。我们聚焦于事实性GV-gap背后的训练机制，并将其与计算性差距和审美性差距区分开来。我们在四个开源模型家族（每个家族两个规模）上，通过三个训练阶段（知识获取、持续学习和知识更新）追踪生成与验证能力的变化。以下三个发现在各模型中反复出现：(i) 验证能力始终先于生成能力被习得；(ii) 与生成能力相比，验证能力对持续学习更具鲁棒性；(iii) 事实更新可能使模型陷入“多元宇宙”状态，即同时验证旧答案和新答案都为正确。

    arXiv:2605.27564v2 Announce Type: replace-cross  Abstract: Language models are becoming the default interface to factual knowledge, yet they often verify outputs more reliably than they generate them. This generation-verification gap (GV-gap) underlies many recent advances in self-improvement and reasoning, but its dynamics on factual knowledge specifically remain poorly understood. We focus on the training mechanisms underlying factual GV-gaps, distinguishing them from their computational and aesthetic counterparts. We trace generation and verification capabilities through three training phases (acquisition, continual learning, and updating) across four open-source model families at two scales each. Three findings recur across models: (i) verification is consistently learned before generation; (ii) verification is more robust to continual learning than generation; and (iii) factual updates can leave models in a "multi-verse" state, simultaneously verifying both old and new answers as 
    
[^414]: 基于扩散奖励的扩散指令：迈向有原则的一步生成器强化学习

    Diff-Instruct with Diffused Reward: Towards Principled One-step Generator RL

    [https://arxiv.org/abs/2605.24001](https://arxiv.org/abs/2605.24001)

    该论文提出 DIDR 框架，通过积分 KL 散度最小化，将 RLHF 最优的奖励倾斜干净图像分布沿扩散轨迹传播到所有噪声水平，解决了现有一步生成器强化学习中终端奖励优化与生成动力学不匹配导致以图像保真度换取奖励提升的问题。

    

    arXiv:2605.24001v3 公告类型：replace-cross。摘要：一步式文本到图像生成的最新进展使实时合成兼具出色的效率与质量。以往面向一步生成器的强化学习方法将图像空间的奖励优化与扩散噪声空间的分布匹配相结合。然而，由于终端奖励优化与底层生成动力学之间的不匹配，这一范式带来了挑战。其结果是，优化过程往往倾向于利用随机自由度，常常以牺牲图像保真度为代价来换取奖励的提升。为解决这一问题，我们提出了基于扩散奖励的扩散指令（DIDR），这是一个源自积分 KL 散度最小化的免数据轨迹级对齐框架。DIDR 将 RLHF 最优的、经奖励倾斜的干净图像分布沿扩散轨迹传播至所有噪声水平上。我们证明该目标与干净图像 RLHF 具有相同的最小化器，同时自然地引出扩散（原文摘要在此处被截断）。

    arXiv:2605.24001v3 Announce Type: replace-cross  Abstract: Recent advances in one-step text-to-image generation have enabled real-time synthesis with remarkable efficiency and quality. Previous reinforcement learning methods for one-step generators combine image-space reward optimization with diffusion noisy-space distribution matching. This paradigm brings challenges due to a mismatch between terminal reward optimization and the underlying generative dynamics. As a result, optimization tends to exploit stochastic degrees of freedom, often improving reward at the expense of image fidelity. To address this issue, we propose Diff-Instruct with Diffused Reward (DIDR), a data-free trajectory-level alignment framework derived from Integral KL minimization. DIDR propagates the RLHF-optimal reward-tilted clean-image distribution across all noise levels along the diffusion trajectory. We show that this objective admits the same minimizer as clean-image RLHF, while naturally inducing the Diffus
    
[^415]: RMA：上下文编排的研究型数学智能体

    RMA: Context-Orchestrated Research Math Agents

    [https://arxiv.org/abs/2605.22875](https://arxiv.org/abs/2605.22875)

    RMA 提出了一个面向长程数学证明开发的智能体框架，通过持久化类型化研究存储库与上下文编排器来维护正确的语义状态，从而避免研究级证明出现局部可信但全局不完整的问题。

    

    长程数学推理的失败，往往不是因为模型无法产生有效的下一步，而是因为智能体在多次迭代中未能维持并暴露正确的语义状态。若不加管理，这会导致研究级证明局部看似可信、全局却不完整：关键引理未被证明、假设未被检验、引用缺乏支撑，或计算性结论未经核实。我们提出了研究型数学智能体（RMA），这是一个面向长程证明开发的智能体框架，其核心是一个持久的、带类型的研究存储库，以及一个从该存储库编译特定操作上下文的编排器。研究上下文编排器（Research Context Orchestrator）是持久研究存储库与每个局部作用域证明操作之间的核心状态管理层：它检索与任务相关的制品，将其编译为有界上下文，调用相应的操作，并写回由此产生的证明编辑与问题更新。

    arXiv:2605.22875v2 Announce Type: replace  Abstract: Long-horizon mathematical reasoning fails less often because a model cannot produce a valid next step than because an agent fails to maintain and expose the right semantic state across many iterations. Left unmanaged, this produces research-level proofs that are locally convincing yet globally incomplete: a key lemma unproved, an assumption unchecked, a citation unsupported, or a computational claim unverified. We present Research Math Agents (RMA), an agentic framework for long-horizon proof development built around a persistent, typed research store and an orchestrator that compiles operation-specific context from that store. The Research Context Orchestrator is the central state-management layer between the persistent research store and each locally scoped proof operation: it retrieves task-relevant artifacts, compiles them into a bounded context, invokes the appropriate operation, and writes the resulting proof edits, issue updat
    
[^416]: 谱域去遗忘：无需重新训练即可事后恢复受损能力

    Spectral Unforgetting: Post-Hoc Recovery of Damaged Capabilities Without Retraining

    [https://arxiv.org/abs/2605.20296](https://arxiv.org/abs/2605.20296)

    该论文发现单次微调更新在奇异值空间中可分解为任务对齐的尖峰与符合Marchenko-Pastur分布的噪声主体，据此提出DG-Hard方法，仅凭微调前后两个模型检查点、无需原始训练数据即可事后恢复被灾难性遗忘损害的能力，同时保留目标任务收益与附带技能提升。

    

    针对目标任务对语言模型进行微调，会损害那些训练数据从未明确威胁过的能力，但与此同时也会作为有益的副作用提升其他保留技能。低秩微调方法虽然能限制遗忘，却会牺牲这些附带收益。恢复受损能力通常需要原始训练数据，而微调开放权重模型的研究者往往并不拥有这些数据。我们研究这种灾难性遗忘的事后修复，仅使用微调前的检查点 W_base 及其微调后的版本 W_ft：在保留目标任务收益以及回退到基础模型时会丢失的附带保留技能提升的同时，恢复受损的能力。单次微调更新在奇异值空间中可分离为少数与任务对齐的尖峰，以及一片与 Marchenko-Pastur 对独立同分布噪声矩阵预测相吻合的宽泛主体。DG-Hard 方法应用 Ga……（原文摘要在此处截断）

    arXiv:2605.20296v2 Announce Type: replace-cross  Abstract: Fine-tuning a language model for a target task degrades capabilities that the training data never explicitly threatened, yet it also improves other held-out skills as a useful side effect. Low-rank fine-tuning methods limit the forgetting but forfeit these incidental gains. Recovering the damaged capabilities usually requires the original training data, which practitioners who fine-tune open-weight models rarely have. We study post-hoc repair of this catastrophic forgetting using only the pre-fine-tuned checkpoint $W_{\mathrm{base}}$ and its fine-tuned descendant $W_{\mathrm{ft}}$: recover the damaged capabilities while preserving the target-task gains and incidental held-out improvements that reversion toward the base discards. A single fine-tuning update separates in singular-value space into a few task-aligned spikes and a broad bulk that matches the Marchenko-Pastur prediction for an IID noise matrix. DG-Hard applies the Ga
    
[^417]: SD-Search：面向搜索增强推理的在线策略后见之明自蒸馏方法

    SD-Search: On-Policy Hindsight Self-Distillation for Search-Augmented Reasoning

    [https://arxiv.org/abs/2605.18299](https://arxiv.org/abs/2605.18299)

    SD-Search 通过在线策略后见之明自蒸馏，让单一模型同时扮演仅见当前上下文的学生与利用后见信息指导的教师，从策略自身生成步骤级监督信号，无需外部教师模型或额外标注即可改善搜索增强推理中的查询信用分配。

    

    搜索增强推理智能体将内部推理与对外部检索器的调用交织进行，其性能取决于所发出的每个查询的质量。然而，在基于结果奖励的强化学习下，一次 rollout 中的每个搜索决策都共享同一条轨迹级奖励，导致单个查询无法获得步骤级的信用分配。近期的过程监督方法试图通过从策略外部获取步骤级信号来弥补这一缺口，但它们要么依赖一个规模大得多的教师模型，要么依赖由更强外部系统生成的子问题标注。与之相反，我们提出 SD-Search，它通过在线策略的后见之明自蒸馏从策略自身获得步骤级监督，既不需要外部教师，也不需要额外标注。在 SD-Search 中，同一个模型扮演两种仅在条件信息上不同的角色：一个只能看到推理时可用上下文的学生，以及一个能利用后见之明信息为搜索步骤提供指导的教师。

    arXiv:2605.18299v2 Announce Type: replace  Abstract: Search-augmented reasoning agents interleave internal reasoning with calls to an external retriever, and their performance relies on the quality of each issued query. However, under outcome-reward reinforcement learning, every search decision in a rollout shares the same trajectory-level reward, leaving individual queries without step-specific credit. Recent process-supervision approaches address this gap by drawing step-level signals from outside the policy, relying either on a much larger teacher model, or on sub-question annotations produced by a stronger external system. In contrast, we propose SD-Search, which derives step-level supervision from the policy itself through on-policy hindsight self-distillation, requiring neither an external teacher nor additional annotations. In SD-Search, a single model plays two roles that differ only in conditioning: a student that sees only the context available at inference time, and a teache
    
[^418]: 熵-梯度反演：迈向大型推理模型的内部机制

    Entropy-Gradient Inversion: Moving Toward Internal Mechanism of Large Reasoning Models

    [https://arxiv.org/abs/2605.17770](https://arxiv.org/abs/2605.17770)

    该论文识别并正式定义了词元熵与logit梯度之间稳健负相关的“熵-梯度反演”现象，将其作为大型推理模型推理能力的几何指纹，并据此提出CorR-PO方法，把这一特征嵌入强化学习奖励正则化，从而摆脱对昂贵外部验证器的依赖、实现更稳定的推理优化。

    

    大型推理模型的发展催生了一场范式转变，即从反应式的“快思考”文本生成转向系统性的、逐步推进的“慢思考”推理，从而在复杂数学和逻辑任务中实现了最先进的性能。然而，该领域面临着两大根本性挑战：词元级别的行为分析与内部推理机制之间存在根本性鸿沟，且用于推理优化的强化学习（RL）依赖昂贵的外部验证器而表现出不稳定性。我们识别并正式定义了“熵-梯度反演”，即词元熵与logit梯度之间稳健的负相关关系，它可以作为大型推理模型推理能力的确定性几何指纹。在此基础上，我们提出了“相关性正则化组策略优化”，将这一反演特征嵌入到强化学习的奖励正则化之中。在各种推理基准上的大量实验验证了该方法的有效性。

    arXiv:2605.17770v5 Announce Type: replace  Abstract: The advancement of Large Reasoning Models (LRMs) has catalyzed a paradigm shift from reactive ``fast thinking'' text generation to systematic, step-by-step ``slow thinking'' reasoning, unlocking state-of-the-art performance in complex mathematical and logical tasks. However, the field faces \textit{the fundamental gap between token-level behavioral analysis and internal reasoning mechanisms, and the instability of reinforcement learning (RL) for reasoning optimization relying on costly external verifiers}. We identify and formally define \textbf{Entropy-Gradient Inversion}, a robust negative correlation between token entropy and logit gradients that acts as a definitive geometric fingerprint for LRM reasoning capability. Building on this, we propose \textbf{Correlation-Regularized Group Policy Optimization (CorR-PO)}, which embeds this inversion signature into RL reward regularization. Extensive experiments on various reasoning bench
    
[^419]: SkillFlow：面向智能体编排的流驱动递归技能演化

    SkillFlow: Flow-Driven Recursive Skill Evolution for Agentic Orchestration

    [https://arxiv.org/abs/2605.14089](https://arxiv.org/abs/2605.14089)

    SkillFlow提出了一个基于流的智能体编排框架，以可训练的Supervisor配合温度调节轨迹平衡（TTB）目标，实现有原则的递归技能演化与自动化任务编排，解决了策略坍缩、高梯度方差和信用分配不透明等关键问题。

    

    近年来，多种强大的基于大语言模型（LLM）的智能体系统已被用于通过任务编排来自动化复杂任务。然而，现有编排方法仍面临若干关键挑战，包括奖励最大化下的策略坍缩、高梯度方差与不透明的信用分配，以及缺乏引导的技能演化——其决策通常依靠直接提示LLM进行判断，而非源自具有原则性的训练信号。为应对这些挑战，我们提出了SkillFlow，这是一个基于流的框架：它以可训练的Supervisor作为智能体，以包含动态技能库和冻结执行器的结构化环境作为环境，通过多轮交互实现任务编排的自动化。SkillFlow采用了温度调节轨迹平衡（Tempered Trajectory Balance, TTB），这是一种针对归一化动作策略与后向策略的基于回归的目标函数，其全支撑零残差解可按……（原文截断）采样终端编排策略。

    arXiv:2605.14089v3 Announce Type: replace  Abstract: In recent years, a variety of powerful LLM-based agentic systems have been applied to automate complex tasks through task orchestration. However, existing orchestration methods still face key challenges, including strategy collapse under reward maximization, high gradient variance with opaque credit assignment, and unguided skill evolution whose decisions are typically made by directly prompting an LLM to judge rather than derived from principled training signals. To address these challenges, we propose SkillFlow, a flow-based framework that takes a trainable Supervisor as the agent and a structured environment with dynamic skill library and frozen executor, automating task orchestration through multi-turn interaction. SkillFlow employs Tempered Trajectory Balance (TTB), a regression-based objective for normalized action and backward policies whose full-support zero-residual solution samples terminal orchestration strategies in propo
    
[^420]: KV-Fold：超越分块预填充的可操控KV状态

    KV-Fold: Beyond Chunked Prefill with Manipulable KV State

    [https://arxiv.org/abs/2605.12471](https://arxiv.org/abs/2605.12471)

    KV-Fold将LLM推理统一建模为分块递归变换框架，揭示了一个关键发现：KV缓存压缩的时机至关重要——预填充过程中的逐步压缩会累积误差（相对误差达1.81%），而完成后压缩可保持精度，且激进地只保留极少量KV位置（如32768个中的36个）仍能完整保留检索能力。

    

    Transformer可以利用其键值（KV）缓存来检索事实、回答关于文档的新问题，或恢复被中断的生成。在每种情况下，缓存必须保留什么？KV-Fold将推理表达为一个递归过程：模型读取一个数据块，然后一个变换作用于传递给下一个数据块的状态。保持状态不变即可恢复普通的分块预填充，并在实数运算中提供精确的参考基准。我们利用这个基准来检验变化的时机是否重要。在30本书的实验中，每512个token进行一次4位量化，会改变为后续token计算出的键，甚至在那些键本身被量化之前就已受到影响。在16,384个token处，平均相对L2差异为1.81%。而对已完成的缓存进行量化则使这些投影保持不变。在一个合成检索任务中，针对已知问题从32,768个位置中选择36个位置，在全部20次试验中都成功保留了目标事实。在QASPER数据集上，我们选择了四分之一的位置……

    arXiv:2605.12471v2 Announce Type: replace-cross  Abstract: A transformer can use its key-value (KV) cache to retrieve a fact, answer new questions about a document, or resume an interrupted generation. What must the cache preserve in each case? KV-Fold expresses inference as a recurrence in which the model reads a chunk and a transformation acts on the state passed to the next chunk. Carrying the state unchanged recovers ordinary chunked prefill and gives an exact reference in real arithmetic. We use this reference to test whether the timing of a change matters. On 30 books, rounding to four bits every 512 tokens changed the keys computed for later tokens, even before rounding those keys. At 16,384 tokens the average relative $L_2$ difference was 1.81%. Rounding the completed cache leaves those projections unchanged. In a synthetic retrieval task, selecting 36 of 32,768 positions for a known question preserved the target fact in all 20 trials. On QASPER, we selected a quarter of the po
    
[^421]: 记住决策，而非描述：智能体记忆的率失真框架

    Remember the Decision, Not the Description: A Rate-Distortion Framework for Agent Memory

    [https://arxiv.org/abs/2605.10870](https://arxiv.org/abs/2605.10870)

    该论文提出以决策为中心的率失真记忆框架，给出了可安全遗忘内容的精确边界以及记忆预算与决策质量的最优权衡前沿，并据此提出仅当数据证明状态合并会损害决策质量时才细化划分的在线记忆学习器DeMem。

    

    长时程语言智能体必须在有限的运行时记忆下运行，然而现有的记忆机制往往围绕描述性标准（如相关性、显著性或摘要质量）来组织经验。但对于智能体而言，记忆的价值并不在于它忠实地描述了过去，而在于它能在固定预算下保留那些必须保持区分的历史之间的差异，从而支持良好的决策。我们将这一问题建模为一个以决策为中心的率失真问题，通过压缩所导致的可实现决策质量的损失来衡量记忆质量。由此我们得到了一个精确的遗忘边界，指明哪些内容可以被安全地遗忘，并得到了一个记忆失真前沿，刻画了记忆预算与决策质量之间的最优权衡。受这一以决策为中心的记忆观的启发，我们提出了DeMem——一种在线记忆学习器，仅当数据证明将状态合并会导致决策质量损失时才细化其划分……

    arXiv:2605.10870v2 Announce Type: replace  Abstract: Long-horizon language agents must operate under limited runtime memory, yet existing memory mechanisms often organize experience around descriptive criteria such as relevance, salience, or summary quality. For an agent, however, memory is valuable not because it faithfully describes the past, but because it preserves the distinctions between histories that must remain separated under a fixed budget to support good decisions. We cast this as a decision-centric rate-distortion problem, measuring memory quality by the loss in achievable decision quality induced by compression. This yields an exact forgetting boundary for what can be safely forgotten, and a memory-distortion frontier characterizing the optimal tradeoff between memory budget and decision quality. Motivated by this decision-centric view of memory, we propose DeMem, an online memory learner that refines its partition only when data certify that a shared state would induce d
    
[^422]: MixtureTT：基于联合音轨扩散的多声部混音灵活音色迁移

    MixtureTT: Flexible Timbre Transfer from Polyphonic Mixtures via Joint Stem Diffusion

    [https://arxiv.org/abs/2605.09259](https://arxiv.org/abs/2605.09259)

    MixtureTT是首个能直接从多声部混音中进行灵活逐音轨音色迁移的系统，其联合音轨扩散Transformer在单一联合扩散过程中共同生成所有音轨，避免了传统“先分离后迁移”流水线传播分离伪影的问题，输出更连贯的多音轨结果。

    

    音色迁移旨在修改音乐录音的音色特征，同时保留其原有的旋律与节奏。尽管单一乐器的音色迁移已取得长足进展，但现有的多乐器场景方法通常依赖“先分离后迁移”的流水线，这种流水线会传播源分离产生的伪影，并且独立地处理分离后的各条音轨。本文提出了MixtureTT，据我们所知，这是首个能够直接从多声部混音中实现灵活逐音轨音色迁移的系统。在给定每个声部一个音色参考的条件下，其联合音轨扩散Transformer（Joint Stem Diffusion Transformer）在单一的联合扩散过程中共同生成所有音轨：先建模共享的和声上下文，再在各声部自身的内容与音色条件下对其进行细化。这一设计避免了在级联过程中传播波形级别的分离误差，并能生成更加连贯的多音轨输出。

    arXiv:2605.09259v3 Announce Type: replace-cross  Abstract: Timbre transfer aims to modify the timbral identity of a musical recording while preserving its original melody and rhythm. While single-instrument timbre transfer has made substantial progress, existing approaches to multi-instrument settings commonly rely on separate-then-transfer pipelines that propagate source-separation artifacts and process the resulting stems independently. This paper proposes MixtureTT, to the best of our knowledge the first system for flexible per-stem timbre transfer directly from a polyphonic mixture. Given one timbre reference per voice, its Joint Stem Diffusion Transformer jointly generates all stems within a single joint diffusion process by modeling shared harmonic context before refining each voice under its own content and timbre conditions. This design avoids propagating waveform-level separation errors through a cascade and produces more coherent multi-stem outputs. Despite operating under a 
    
[^423]: DARE：具有共同演化难度估计的难度自适应强化学习

    DARE: Difficulty-Adaptive Reinforcement Learning with Co-Evolved Difficulty Estimation

    [https://arxiv.org/abs/2605.09188](https://arxiv.org/abs/2605.09188)

    DARE 提出了一个难度自适应强化学习统一框架，通过自归一化重要性采样使难度估计与策略共同演化，并利用对称 Beta 采样分布维持多样化的难度覆盖，让模型学会解决难题的同时对简单任务生成简洁回复，从而提升强化学习的效率与效果。

    

    强化学习能够提升大语言模型的推理能力，但仍然成本高昂且样本效率低下，因为许多 rollout 提供的学习信号较弱。难度感知的数据选择方法试图通过优先选择中等难度的提示来解决这一问题，但我们的分析揭示了三个局限性：在策略漂移下难度估计会变得不准确，仅靠数据选择带来的最终性能提升有限，且推理效率基本保持不变。这些发现表明，高效且有效的强化学习不仅仅是按难度过滤数据：策略应当学会解决困难任务，同时对简单任务生成简洁的回复。为此，我们提出了 Dare，这是一个统一框架，通过自归一化重要性采样使难度估计与策略共同演化，通过对称 Beta 采样分布维持多样化的难度覆盖，并应用定制……（原文摘要到此截断）

    arXiv:2605.09188v2 Announce Type: replace-cross  Abstract: Reinforcement learning improves the reasoning ability of large language models but remains costly and sample-inefficient, as many rollouts provide weak learning signals. Difficulty-aware data selection methods attempt to address this by prioritizing moderately difficult prompts, yet our analysis reveals three limitations: difficulty estimates become inaccurate under policy drift, data selection alone yields limited final-performance gains, and inference efficiency remains largely unchanged. These findings suggest that efficient and effective RL requires more than filtering by difficulty: the policy should learn to solve hard tasks while producing concise responses for easy ones. To this end, we propose **Dare**, a unified framework that co-evolves difficulty estimation with the policy via self-normalized importance sampling, maintains diverse difficulty coverage through a symmetric Beta sampling distribution, and applies tailor
    
[^424]: DECO：通过双重具身将珍爱的实体物品延伸为AI陪伴智能体

    DECO: Extending Cherished Physical Objects into AI Companion Agents through Dual Embodiment

    [https://arxiv.org/abs/2605.03882](https://arxiv.org/abs/2605.03882)

    提出双重具身陪伴框架DECO，使AI陪伴能够继承并延展用户与珍爱实体物品（如毛绒玩具）之间已有的情感纽带，在实验室研究和实地部署中均显著优于从零建立纽带的个性化纯数字AI陪伴。

    

    实体物品（如毛绒玩具）能够超越其物质属性，成为情感寄托并提供陪伴。即使物品本身无法作出回应，这种情感纽带仍可以通过触摸、个人意义和想象中的交流而建立。AI陪伴能够提供回应性和个性化，但通常需要从头建立情感纽带。我们研究了AI陪伴如何继承并延展用户与实体物品之间已有的情感纽带。一项形成性研究（N=9）提出了四项设计原则（忠实身份、校准能动性、环境化存在、互惠记忆），并由此塑造了我们的双重具身陪伴框架。我们将该框架实例化为DECO，用以创建实体陪伴物的数字具身。在一项被试内实验室研究（N=25）中，DECO在六项陪伴相关测量指标上的评分均高于个性化纯数字陪伴（均p<.01）。随后为期七天的实地部署（N=17）显示出持续的用户参与度。

    arXiv:2605.03882v3 Announce Type: replace-cross  Abstract: Physical objects (e.g., plush toys) can transcend materiality to become emotional anchors and provide companionship. These bonds can develop through touch, personal meaning, and imagined exchanges, even when objects do not respond on their own. AI companions offer responsiveness and personalization, but typically entail building bonds from scratch. We investigated how AI companions might inherit and extend users' existing bonds with physical objects. A formative study (N=9) informed four design principles (Faithful Identity, Calibrated Agency, Ambient Presence, Reciprocal Memory), shaping our Dual-Embodiment Companion Framework. We instantiated it as DECO to create digital embodiments of physical companions. In a within-subjects lab study (N=25), DECO was rated higher than a personalized digital-only companion on six companion-related measures (all p<.01). A subsequent seven-day field deployment (N=17) showed sustained engageme
    
[^425]: 虚拟言语治疗师：一种临床医生在环的言语治疗规划AI智能体

    Virtual Speech Therapist: A Clinician-in-the-Loop AI Agent for Speech Therapy Planning

    [https://arxiv.org/abs/2605.01101](https://arxiv.org/abs/2605.01101)

    该论文提出了虚拟言语治疗师（VST），一个将深度学习口吃检测与大语言模型多智能体推理相结合的AI系统，能够在临床医生参与下自主生成并通过批评者智能体迭代优化个性化口吃治疗计划。

    

    本文提出了虚拟言语治疗师（VST）的概念验证，这是一个基于多智能体的智能系统，旨在通过人工智能（AI）驱动的工作流来支持口吃评估和个性化治疗规划。VST将基于深度学习（DL）的口吃检测（fSD）与基于大语言模型（LLM）的智能体系统相结合，协助临床医生制定循证治疗计划。VST系统首先对给定的语音样本进行采集和特征提取，随后进行口吃类型检测。基于这些语音驱动信息（S），VST启动一个智能体推理过程，其中专门的LLM智能体自主生成、评估并迭代优化个性化治疗计划（P）。专用的CriticAgent（πca）充当结构化的自我完善机制，负责审查生成的治疗计划（P）并识别潜在的改进空间。

    arXiv:2605.01101v4 Announce Type: replace  Abstract: This paper presents a proof of concept of the Virtual Speech Therapist (VST), an intelligent multi-agent based system designed to support stuttering assessment and individualized therapy planning through artificial intelligence (AI) driven workflows. VST integrates deep learning (DL) based stuttering detection fSD with large language model (LLM) based agentic system to assist clinicians in developing evidence informed therapy plans. The VST system begins with the acquisition and feature extraction of given speech samples, followed by the detection of stuttering types. Building on these speech driven information S, VST initiates an agentic reasoning process in which specialized LLM agents autonomously generate, critique, and iteratively refine individualized therapy plans P. A dedicated CriticAgent {\pi}ca acts as a structured self-refinement mechanism, reviewing the generated therapy plans P and identifying areas for potential improv
    
[^426]: AutoResearchBench：面向复杂科学文献发现的AI智能体基准测试

    AutoResearchBench: Benchmarking AI Agents on Complex Scientific Literature Discovery

    [https://arxiv.org/abs/2604.25256](https://arxiv.org/abs/2604.25256)

    提出了AutoResearchBench基准，通过深度研究（多步渐进追踪特定目标论文）和广泛研究（全面收集满足给定条件的论文集合）两类互补任务，评估AI智能体在自主科学文献发现方面的能力。

    

    得益于AI智能体的发展，自主科学研究取得了显著进展。在这一过程中，一个关键步骤是找到合适的科学文献——无论是为了探索某研究问题的已有知识，还是为了获取验证假设和支持论点的证据。为了评估AI智能体推动这一过程的能力，我们提出了AutoResearchBench，一个专门用于自主科学文献发现的基准测试。AutoResearchBench由两种互补的任务类型组成：（1）深度研究，需要通过渐进式的多步探查过程追踪某篇特定的目标论文；（2）广泛研究，需要全面收集满足给定条件的一组论文。与以往针对智能体网页浏览的基准测试相比，AutoResearchBench在三个维度上有所不同：它以研究为导向，要求对科学内容有深入的理解……

    arXiv:2604.25256v2 Announce Type: replace  Abstract: Autonomous scientific research is significantly advanced thanks to the development of AI agents. One key step in this process is finding the right scientific literature, whether to explore existing knowledge for a research problem, or to acquire evidence for verifying assumptions and supporting claims. To assess AI agents' capability in driving this process, we present AutoResearchBench, a dedicated benchmark for autonomous scientific literature discovery. AutoResearchBench consists of two complementary task types: (1) Deep Research, which requires tracking down a specific target paper through a progressive, multi-step probing process, and (2) Wide Research, which requires comprehensively collecting a set of papers satisfying given conditions. Compared to previous benchmarks on agentic web browsing, AutoResearchBench is distinguished along three dimensions: it is research-oriented, calling for in-depth comprehension of scientific con
    
[^427]: CF-VLA：面向视觉-语言-动作策略的高效由粗到细动作生成方法

    CF-VLA: Efficient Coarse-to-Fine Action Generation for Vision-Language-Action Policies

    [https://arxiv.org/abs/2604.24622](https://arxiv.org/abs/2604.24622)

    CF-VLA 提出由粗到细的两阶段动作生成框架，先构建动作感知的粗略初始化起点，再通过单步局部细化纠正误差，从而显著改善视觉-语言-动作策略在实时约束下的效率与质量权衡。

    

    基于流的视觉-语言-动作（VLA）策略为动作生成提供了强大的表达能力，但存在一个根本性的效率问题：需要多步推理才能从无信息的高斯噪声中恢复动作结构，导致在实时约束下的效率与质量难以兼顾。我们通过重新思考生成式动作建模中起点的角色来解决这一问题。我们没有选择缩短采样轨迹，而是提出了 CF-VLA，一种由粗到细的两阶段方法，将动作生成重构为：先通过一个粗略初始化步骤构建具有动作感知能力的起点，随后进行单步局部细化以纠正残余误差。具体而言，粗阶段学习一个关于末端速度的条件后验分布，将高斯噪声转化为结构化的初始化，而细阶段则从该初始化出发进行固定时间的细化。为了稳……

    arXiv:2604.24622v3 Announce Type: replace-cross  Abstract: Flow-based vision-language-action (VLA) policies offer strong expressivity for action generation, but suffer from a fundamental inefficiency: multi-step inference is required to recover action structure from uninformative Gaussian noise, leading to a poor efficiency-quality trade-off under real-time constraints. We address this issue by rethinking the role of the starting point in generative action modeling. Instead of shortening the sampling trajectory, we propose CF-VLA, a coarse-to-fine two-stage formulation that restructures action generation into a coarse initialization step that constructs an action-aware starting point, followed by a single-step local refinement that corrects residual errors. Concretely, the coarse stage learns a conditional posterior over endpoint velocity to transform Gaussian noise into a structured initialization, while the fine stage performs a fixed-time refinement from this initialization. To stab
    
[^428]: 基于基础模型嵌入密度增强的医学图像异常检测

    Anomaly detection in medical images with density enhancement of foundation-model embeddings

    [https://arxiv.org/abs/2604.19191](https://arxiv.org/abs/2604.19191)

    本文将免训练的均值漂移密度增强（MSDE）方法推广到多种医学成像模态，并提出MSDE-GDE、MSDE-kNN和MSDE-MLP三种扩展，以支持不同异常比例队列的检测并实现归纳推理。

    

    单类异常检测旨在仅通过学习正常样本来识别异常样本。均值漂移密度增强（MSDE）是一种最近提出的针对表格数据的免训练异常检测方法，在与强大的免训练基线方法的对比中展现出有竞争力的性能。然而，该方法在医学图像上的适用性尚未被探索。此外，原始基于位移的异常分数依赖于异常样本相对稀少的假设，且其推理过程本质上是直推式的。我们证明了MSDE的密度驱动漂移机制可适用于多种医学成像模态。我们提出了MSDE的两个扩展版本——MSDE-GDE和MSDE-kNN，它们能够在具有不同异常比例的队列中进行异常检测。此外，我们提出了MSDE-MLP，一种基于蒸馏的方法，通过逼近MSDE-GDE异常分数来实现归纳推理。

    arXiv:2604.19191v3 Announce Type: replace-cross  Abstract: One-class anomaly detection aims to identify abnormal samples by learning exclusively from normal examples. Mean Shift Density Enhancement (MSDE) is a recently proposed training-free anomaly detection method for tabular data that has demonstrated competitive performance against strong training-free baselines. However, its applicability to medical images remains unexplored. Moreover, the original displacement-based anomaly score relies on anomalies being relatively rare, and its inference procedure is inherently transductive.   We demonstrate that the density-driven shifting mechanism of MSDE is applicable across diverse medical imaging modalities. We introduce two extensions of MSDE, MSDE-GDE and MSDE-kNN, which enable anomaly detection across cohorts with different abnormality ratios. Additionally, we propose MSDE-MLP, a distillation-based approach that enables inductive inference by approximating the MSDE-GDE anomaly scores. 
    
[^429]: 通过合成可复用策略驯服等价饱和

    Taming Equality Saturation by Synthesizing Reusable Strategies

    [https://arxiv.org/abs/2604.17364](https://arxiv.org/abs/2604.17364)

    该论文提出通过合成可在领域内跨输入复用的策略来驯服等价饱和的 e-graph 增长，实现搜索控制的自动化，避免了针对每个输入重复发现优化洞见的问题。

    

    等价饱和将等价的程序变体紧凑地表示在 e-graph 中，并通过重写规则来探索这些变体，从而发现传统编译器中启发式优化流水线所忽略的优化机会。然而，保留这些备选变体会导致 e-graph 呈指数级增长，带来难以承受的运行时和内存开销。因此，实际应用中的 EqSat 需要精心设计的搜索控制来编排重写规则的执行并约束 e-graph 的增长，这需要大量的人工投入。大语言模型为自动化这一过程提供了有前景的途径，但现有的方法通常针对每个输入单独优化 EqSat 控制，导致领域级的优化洞见被反复重新发现。此外，由于现有系统暴露出的低层次控制、存在风险的候选评估以及较弱的精炼反馈，基于 LLM 的 EqSat 搜索仍然十分困难。

    arXiv:2604.17364v2 Announce Type: replace  Abstract: Equality Saturation (EqSat) compactly represents equivalent program variants in an e-graph and explores them through rewrite rules, exposing optimization opportunities overlooked by heuristic pass pipelines in conventional compilers. However, retaining these alternatives can cause exponential e-graph growth, incurring prohibitive runtime and memory overhead. Consequently, practical EqSat requires carefully engineered search control to orchestrate rewrite applications and constrain e-graph growth, which demands extensive manual effort. Large Language Models (LLMs) offer a promising way to automate this process, yet existing formulations typically optimize EqSat control separately for each input, causing domain-level optimization insights to be repeatedly rediscovered. Moreover, LLM-based EqSat search remains difficult because of the low-level controls, risky candidate evaluation, and weak refinement feedback exposed by existing system
    
[^430]: 面向合成加密货币时间序列生成的波动率感知条件生成对抗网络

    Volatility-Aware Conditional Generative Adversarial Networks for Synthetic Cryptocurrency Time-Series Generation

    [https://arxiv.org/abs/2604.16182](https://arxiv.org/abs/2604.16182)

    该论文提出了一种波动率感知的条件生成对抗网络，通过结合基于LSTM的生成器和MLP判别器，能够在高度波动的市场条件下生成统计一致的合成加密货币时间序列数据。

    

    金融数据在数字市场分析和金融时间序列建模的机器学习模型开发中发挥着至关重要的作用。然而，由于隐私、可用性和敏感性等限制，真实金融数据的获取往往受限，这阻碍了计算模型的开发与评估。在此背景下，本工作提出了一种波动率感知的条件生成对抗网络架构，用于在高度波动的市场条件下生成合成加密货币时间序列。所提出的框架将基于长短期记忆网络（LSTM）的循环生成器与建模为多层感知器（MLP）的判别器相结合，能够学习时间依赖关系并生成统计上一致的合成序列。实验使用比特币（BTC）、以太坊（ETH）和瑞波币（XRP）数据集在不同波动率时期开展。

    arXiv:2604.16182v2 Announce Type: replace-cross  Abstract: Financial data plays an essential role in the development of machine learning models for digital market analysis and financial time-series modeling. However, access to real financial data is often limited due to privacy, availability, and sensitivity constraints, hindering the development and evaluation of computational models. In this context, this work proposes a volatility-aware Conditional Generative Adversarial Network (cGAN) architecture for synthetic cryptocurrency time-series generation under highly volatile market conditions. The proposed framework combines a recurrent generator based on Long Short-Term Memory (LSTM) networks with a discriminator modeled as a Multi-Layer Perceptron (MLP), enabling the learning of temporal dependencies and the generation of statistically consistent synthetic sequences. Experiments were conducted using Bitcoin (BTC), Ethereum (ETH), and XRP datasets across distinct volatility periods. Th
    
[^431]: PaperScope：面向海量科学论文智能体深度研究的多模态多文档基准

    PaperScope: A Multi-Modal Multi-Document Benchmark for Agentic Deep Research Across Massive Scientific Papers

    [https://arxiv.org/abs/2604.11307](https://arxiv.org/abs/2604.11307)

    PaperScope是基于2000余篇AI论文知识图谱构建的首个多模态多文档基准，专为智能体深度研究设计，可系统评估多模态大模型跨海量科学论文（含文本、表格、图表）的多文档科学推理能力。

    

    arXiv:2604.11307v2 公告类型：替换 摘要：利用多模态大语言模型（MLLMs）来加速前沿科学研究前景广阔，然而如何严格评估此类系统仍不明确。现有基准主要集中于单文档理解，而真实的科学工作流程需要整合来自多篇论文的证据，包括其文本、表格和图表。因此，多模态、多文档的科学推理仍未得到充分探索，缺乏系统性评估。为弥补这一空白，我们提出了PaperScope，一个专为智能体深度研究设计的多模态多文档基准。PaperScope具有三大优势：（1）结构化的科学基础。它建立在涵盖三年的2000余篇AI论文的知识图谱之上，为面向研究的查询提供了结构化基础。（2）语义密集的证据构建。它整合了语义相关的关键信息节点，并采用优化的……

    arXiv:2604.11307v2 Announce Type: replace  Abstract: Leveraging Multi-modal Large Language Models (MLLMs) to accelerate frontier scientific research is promising, yet how to rigorously evaluate such systems remains unclear. Existing benchmarks mainly focus on single-document understanding, whereas real scientific workflows require integrating evidence from multiple papers, including their text, tables, and figures. As a result, multi-modal, multi-document scientific reasoning remains underexplored and lacks systematic evaluation. To address this gap, we introduce PaperScope, a multi-modal multi-document benchmark designed for agentic deep research. PaperScope presents three advantages: (1) Structured scientific grounding. It is built on a knowledge graph of over 2,000 AI papers spanning three years, providing a structured foundation for research-oriented queries. (2) Semantically dense evidence construction. It integrates semantically related key information nodes and employs optimized
    
[^432]: 零样本世界模型是发展高效的学习者

    Zero-shot World Models Are Developmentally Efficient Learners

    [https://arxiv.org/abs/2604.10333](https://arxiv.org/abs/2604.10333)

    本文提出零样本世界模型（ZWM），基于稀疏时间因子化预测器、近似因果推断和推断组合三大原则，仅从单个儿童的第一人称经验中即可快速习得多种物理场景理解能力，为儿童数据高效且灵活的认知能力提供了新颖的计算解释。

    

    幼儿很早就表现出理解物理世界的能力，能够估计深度、运动、物体连贯性、交互作用以及物理场景理解的许多其他方面。儿童是既节省数据又灵活的认知系统，在训练数据极其有限的情况下便能形成能力，并能泛化到大量未训练过的任务——这对当今最先进的AI系统而言仍是一个重大挑战。在此，我们针对这些能力提出了一种新颖的计算假说——零样本世界模型（ZWM）。ZWM基于三个原则：一个将外观与动态解耦的稀疏时间因子化预测器；通过近似因果推断实现零样本估计；以及通过推断的组合来构建更复杂的能力。我们表明，ZWM可以从单个儿童的第一人称经验中学习，并在多个物理理解基准测试中快速形成能力。它还显示出进展

    arXiv:2604.10333v2 Announce Type: replace  Abstract: Young children demonstrate early abilities to understand their physical world, estimating depth, motion, object coherence, interactions, and many other aspects of physical scene understanding. Children are both data-efficient and flexible cognitive systems, creating competence despite extremely limited training data, while generalizing to myriad untrained tasks -- a major challenge even for today's best AI systems. Here we introduce a novel computational hypothesis for these abilities, the Zero-shot World Model (ZWM). ZWM is based on three principles: a sparse temporally-factored predictor that decouples appearance from dynamics; zero-shot estimation through approximate causal inference; and composition of inferences to build more complex abilities. We show that ZWM can be learned from the first-person experience of a single child, rapidly generating competence across multiple physical understanding benchmarks. It also shows progress
    
[^433]: 认知支点与视觉锚定：揭示并纠正多模态推理模型中的幻觉

    Cognitive Pivot Points and Visual Anchoring: Unveiling and Rectifying Hallucinations in Multimodal Reasoning Models

    [https://arxiv.org/abs/2604.10219](https://arxiv.org/abs/2604.10219)

    该论文发现多模态推理模型的幻觉源于中间层视觉语义锚定在高熵认知分叉点处的失效，并提出轻量级训练范式V-STAR，通过细粒度内部注意力引导强化模型对视觉证据的查询能力，从而有效纠正幻觉。

    

    多模态大型推理模型通过测试时计算扩展在视觉推理方面取得了显著进展，但长链推理仍然容易产生幻觉。我们识别出一种令人担忧的现象，称为“推理-视觉-真相脱节”：幻觉与认知分叉点高度相关，而这些分叉点通常表现出高熵状态。我们将这种脆弱性归因于视觉语义锚定的失效，且这种失效局限于网络的中间层；具体而言，在这些高不确定性的转换过程中，模型无法查询视觉证据，转而退回到语言先验。因此，我们主张从单纯的结果级监督，转向通过细粒度的内部注意力引导加以增强。为此，我们提出了V-STAR（基于注意力强化的视觉结构训练），这是一种轻量级、整体性的训练范式，旨在使模型内化（原文摘要在此处截断）

    arXiv:2604.10219v3 Announce Type: replace  Abstract: Multimodal Large Reasoning Models (MLRMs) have achieved remarkable strides in visual reasoning through test time compute scaling, yet long chain reasoning remains prone to hallucinations. We identify a concerning phenomenon termed the Reasoning Vision Truth Disconnect (RVTD): hallucinations are strongly correlated with cognitive bifurcation points that often exhibit high entropy states. We attribute this vulnerability to a breakdown in visual semantic anchoring, localized within the network's intermediate layers; specifically, during these high uncertainty transitions, the model fails to query visual evidence, reverting instead to language priors. Consequently, we advocate a shift from solely outcome level supervision to augmenting it with fine grained internal attention guidance. To this end, we propose V-STAR (Visual Structural Training with Attention Reinforcement), a lightweight, holistic training paradigm designed to internalize
    
[^434]: 面向大语言模型生成式广告的激励感知多保真度优化

    Incentive-Aware Multi-Fidelity Optimization for Generative Advertising in Large Language Models

    [https://arxiv.org/abs/2604.06263](https://arxiv.org/abs/2604.06263)

    该论文提出激励感知多保真度机制（IAMFM），将VCG激励机制与多保真度优化相结合，并通过主动反事实优化的“热启动”方法大幅降低计算成本，为预算受限的大语言模型生成式广告提供了兼具激励兼容性、策略无操纵性与计算可行性的统一解决方案。

    

    大语言模型（LLM）响应中的生成式广告需要在两个严格约束下优化赞助配置：广告商的策略性行为以及随机生成的高昂成本。为解决这一问题，我们提出了激励感知多保真度机制（IAMFM），这是一个将 Vickrey-Clarke-Groves（VCG）激励机制与多保真度优化相结合的统一框架，旨在最大化期望社会福利。我们比较了两种算法实例化方式（基于淘汰的和基于模型的），揭示了它们在预算依赖下的性能权衡。关键的是，为了使 VCG 在计算上切实可行，我们引入了主动反事实优化，这是一种“热启动”方法，可重用优化数据以高效计算支付。我们为近似策略无操纵性和个体理性提供了形式化保证，从而为激励一致、预算受限的生成式广告建立了一种通用方法。

    arXiv:2604.06263v2 Announce Type: replace-cross  Abstract: Generative advertising in large language model (LLM) responses requires optimizing sponsorship configurations under two strict constraints: the strategic behavior of advertisers and the high cost of stochastic generations. To address this, we propose the Incentive-Aware Multi-Fidelity Mechanism (IAMFM), a unified framework coupling Vickrey-Clarke-Groves (VCG) incentives with Multi-Fidelity Optimization to maximize expected social welfare. We compare two algorithmic instantiations (elimination-based and model-based), revealing their budget-dependent performance trade-offs. Crucially, to make VCG computationally feasible, we introduce Active Counterfactual Optimization, a "warm-start" approach that reuses optimization data for efficient payment calculation. We provide formal guarantees for approximate strategy-proofness and individual rationality, establishing a general approach for incentive-aligned, budget-constrained generativ
    
[^435]: 面向具有长程依赖性流动的域分解物理信息神经网络

    Domain-Decomposed Physics-Informed Neural Networks for Flows with Long-Range Dependencies

    [https://arxiv.org/abs/2604.05652](https://arxiv.org/abs/2604.05652)

    提出了一种域分解与平移物理信息神经网络（DDS-PINN），通过局部化网络与统一全局损失相结合，在极少监督数据下同时解决流动问题中的陡峭局部梯度和长程空间依赖性。

    

    流体流动由非线性Navier-Stokes方程控制，即使从可预测的初始条件出发，这些方程也可能表现出多尺度动力学。在科学机器学习领域，预测此类现象在收敛速度、数据需求和精度方面仍然是一项艰巨的挑战。在许多真实流动中，由远距离边界条件产生的长程空间依赖性加剧了这些挑战，并且通常需要大量的监督数据。我们提出了域分解与平移物理信息神经网络，这是一个能够在最少监督下解决陡峭局部梯度和长程依赖性的框架。通过使用具有统一全局损失的局部化网络，DDS-PINN在保持局部精度的同时捕获全局依赖性。其鲁棒性在一个振荡衰减的线性微分方程、非线性Burgers方程以及无数据的Navier-Stokes方程问题上得到了验证。

    arXiv:2604.05652v2 Announce Type: replace-cross  Abstract: Fluid flows are governed by the nonlinear Navier--Stokes equations, which can exhibit multiscale dynamics even from predictable initial conditions. Predicting such phenomena remains a formidable challenge in scientific machine learning in terms of convergence speed, data requirements, and accuracy. In many realistic flows, long-range spatial dependencies arising from distant boundary conditions exacerbate these challenges and typically demand extensive supervision data. We propose the Domain-Decomposed and Shifted Physics-Informed Neural Network (DDS-PINN), a framework that resolves steep local gradients and long-range dependencies with minimal supervision. By using localized networks with a unified global loss, DDS-PINN captures global dependencies while maintaining local precision. Its robustness is demonstrated on an oscillatory, decaying linear differential equation, the nonlinear Burgers' equation, and data-free Navier--St
    
[^436]: HighFM：迈向从高频对地观测数据中学习表示的基础模型

    HighFM: Towards a Foundation Model for Learning Representations from High-Frequency Earth Observation Data

    [https://arxiv.org/abs/2604.04306](https://arxiv.org/abs/2604.04306)

    提出了HighFM，首个基于SatMAE掩码自编码框架、利用Meteosat二代SEVIRI高时间分辨率多光谱影像预训练的对地观测基础模型，能够学习鲁棒时空表示，以支持对快速演变灾害现象的实时监测与应急响应。

    

    气候相关灾害的频率和严重程度不断上升，加剧了对实时监测、早期预警和明智决策的需求。由卫星数据和机器学习（ML）驱动的对地观测（EO）为应对这些挑战提供了强大的工具。基础模型（FM）通过在大规模遥感数据集上进行通用预训练，彻底改变了对地观测机器学习领域。然而，大多数现有模型依赖重访率较低的高分辨率卫星影像，这限制了它们在快速演变现象和争分夺秒的应急响应中的适用性。在本工作中，我们提出了HighFM，这是迈向面向高时间分辨率、多光谱对地观测数据的基础模型的初步尝试。我们利用来自Meteosat第二代（MSG）平台的超过2 TB的SEVIRI影像，对SatMAE掩码自编码框架进行改造，以学习鲁棒的时空表示。为支持实时监测……（摘要原文在此处截断）

    arXiv:2604.04306v4 Announce Type: replace-cross  Abstract: The increasing frequency and severity of climate related disasters have intensified the need for real time monitoring, early warning, and informed decision-making. Earth Observation (EO), powered by satellite data and Machine Learning (ML), offers powerful tools to meet these challenges. Foundation Models (FMs) have revolutionized EO ML by enabling general-purpose pretraining on large scale remote sensing datasets. However most existing models rely on high-resolution satellite imagery with low revisit rates limiting their suitability for fast-evolving phenomena and time critical emergency response. In this work, we present HighFM, a first cut approach towards a FM for high temporal resolution, multispectral EO data. Leveraging over 2 TB of SEVIRI imagery from the Meteosat Second Generation (MSG) platform, we adapt the SatMAE masked autoencoding framework to learn robust spatiotemporal representations. To support real time monit
    
[^437]: “美式英语”如何成为默认选项？对大语言模型流水线中结构性偏见的三角验证

    How Does "English (US)" Become the Default? Triangulating Structural Bias Across the LLM Pipeline

    [https://arxiv.org/abs/2604.04204](https://arxiv.org/abs/2604.04204)

    该研究通过构建1,813对匹配的美式英语—英式英语变体资源并提出无需训练的DiAlign方法，首次在数据、表示与生成三个层面对大语言模型中“美式英语默认化”这一结构性偏见进行了三角验证。

    

    大语言模型日益嵌入教育、职业和公共基础设施之中，然而尽管英语在全球呈现出多样性，广泛使用的平台却将“English (US)”（美式英语）设定为主要英语选项。我们提出疑问：“美式英语”是如何成为默认选项的？我们将这一问题作为结构性偏见加以研究，考察数据策划的地缘政治历史、数字主导地位以及语言标准化如何与大语言模型开发流水线相互交织。以英式英语作为受控参照，我们构建了一个包含1,813对相互匹配的美式英语（AmE）—英式英语（BrE）变体的精选资源，并引入DiAlign——一种动态的、无需训练的方法，用于从分布证据中估计区域对齐程度。我们在“数据暴露→表示→生成”的全过程中对美式英语偏好进行三角验证，联合考察预训练与后训练数据、分词器的行为及其来源、模型预测……（原文摘要在此处截断）

    arXiv:2604.04204v3 Announce Type: replace-cross  Abstract: Large language models (LLMs) are increasingly embedded in educational, professional, and public infrastructure, yet widely used platforms expose "English (US)" as a primary English setting despite the global diversity of English. We ask: How does "English (US)" become the default? We study this question as structural bias, examining how geopolitical histories of data curation, digital dominance, and linguistic standardization intersect with the LLM development pipeline. Using British English as a controlled reference, we construct a curated resource of 1,813 matched American English (AmE)--British English (BrE) variants and introduce DiAlign, a dynamic, training-free method for estimating regional alignment from distributional evidence. We triangulate the AmE preference across data exposure --> representation --> generation, jointly examining pretraining and post-training data, tokenizer behavior and provenance, model predictio
    
[^438]: 使用生成式脑动力学模型预测帕金森病的神经调控治疗结果

    Predicting Neuromodulation Outcome for Parkinson's Disease with a Generative Brain Dynamics Model

    [https://arxiv.org/abs/2603.29176](https://arxiv.org/abs/2603.29176)

    该研究提出预训练-微调框架，利用生成式脑动力学基础模型从静息态fMRI直接预测帕金森病患者接受时间干扰刺激或脑深部电刺激的个体化治疗效果。

    

    帕金森病（PD）影响全球超过一千万人。尽管时间干扰刺激（TI）和脑深部电刺激（DBS）是有前景的治疗方法，但显著的个体间差异限制了经验性治疗选择，带来了不可忽视的手术风险和成本。以往的探索要么依赖有限的统计生物标志物（不足以刻画个体差异），要么采用容易过拟合且缺乏透明度的AI驱动方法。我们通过一个预训练-微调框架来弥合这一差距，直接从静息态功能磁共振成像（fMRI）预测治疗效果。关键的是，一个生成式脑动力学基础模型在集体数据集上预训练以捕获普遍的疾病模式，随后在接受TI（n=51）或DBS（n=55）治疗的帕金森病队列上进行微调，从而得到对实测功能连接具有高保真度的个体化脑动力学模型。通过构建病理性……（原文摘要在此处截断）

    arXiv:2603.29176v2 Announce Type: replace-cross  Abstract: Parkinson's disease (PD) affects over ten million people worldwide. Although temporal interference (TI) and deep brain stimulation (DBS) are promising therapies, marked inter-individual variability limits empirical treatment selection, increasing non-negligible surgical risk and cost. Previous explorations either resort to limited statistical biomarkers insufficient to characterize variability, or employ AI-driven methods prone to overfitting and opacity. We bridge this gap with a pretraining-finetuning framework to predict treatment outcomes directly from resting-state fMRI. Critically, a generative brain dynamics foundation model, pretrained on a collective dataset to capture universal disorder patterns, was finetuned on PD cohorts receiving TI (n=51) or DBS (n=55) to yield individualized brain dynamics models with high fidelity to empirical functional connectivity. By constructing counterfactual estimations between pathologi
    
[^439]: AI能成为教学伙伴吗？评估ChatGPT、Gemini和DeepSeek在三种教学策略中的表现

    Can AI be a Teaching Partner? Evaluating ChatGPT, Gemini, and DeepSeek across Three Teaching Strategies

    [https://arxiv.org/abs/2603.26673](https://arxiv.org/abs/2603.26673)

    该研究通过六名人类评委在C语言入门教学情境下，比较了ChatGPT、Gemini和DeepSeek在举例、解释类比和苏格拉底式提问三种教学策略中的表现，发现模型在前两种策略中交互模式相似，而在苏格拉底式提问法中表现差异明显。

    

    越来越多的人期待大型语言模型（LLM）能够通过提供解释、反馈和指导来支持学生的学习。然而，尽管LLM已被迅速采用并受到广泛关注，关于其教学能力的实证证据仍然有限。本文对三种流行的LLM，即ChatGPT、DeepSeek和Gemini，作为教学代理进行了比较研究。研究设计了一套评估方案，聚焦于三种教学策略：举例法、解释与类比法以及苏格拉底式提问法。六名人类评委在面向初学者教授C编程语言的情境下开展了评估。结果表明，在举例法和解释与类比法这两种教学策略中，各LLM模型表现出相似的交互模式；而在苏格拉底式提问法中，各模型在所评估的交互中的表现则存在差异，这表明……

    arXiv:2603.26673v2 Announce Type: replace-cross  Abstract: There are growing promises that Large Language Models (LLMs) can support students' learning by providing explanations, feedback, and guidance. However, despite their rapid adoption and widespread attention, there is still limited empirical evidence regarding the pedagogical skills of LLMs. This article presents a comparative study of popular LLMs, namely, ChatGPT, DeepSeek, and Gemini, acting as teaching agents. An evaluation protocol was developed, focusing on three pedagogical strategies: Examples, Explanations and Analogies, and the Socratic Method. Six human judges conducted the evaluations in the context of teaching the C programming language to beginners. The results indicate that LLM models exhibited similar interaction patterns in the pedagogical strategies of Examples and Explanations and Analogies. In contrast, for the Socratic Method, the models' performance varied across the evaluated interactions, suggesting that t
    
[^440]: DARC：通过风险约束解码实现分歧感知的对齐

    DARC: Disagreement-Aware Alignment via Risk-Constrained Decoding

    [https://arxiv.org/abs/2603.08145](https://arxiv.org/abs/2603.08145)

    提出无需重新训练的推理时方法 DARC，通过 KL 鲁棒的熵风险约束解码对候选响应重排序，以应对人类偏好分歧并支持显式风险预算控制。

    

    基于偏好的对齐方法（如 RLHF、DPO）通常优化单一标量目标，隐式地对异构的人类偏好进行平均。在实践中，标注者与用户群体之间的系统性分歧使得均值奖励最大化变得脆弱，且容易受到代理过度优化的影响。我们提出了分歧感知的风险约束解码对齐方法 DARC，这是一种无需重新训练的推理时方法，它将响应选择构建为分布鲁棒、风险敏感的决策问题。给定多个偏好样本或可扩展的分歧代理指标，DARC 通过最大化 KL 鲁棒（熵式）满意度目标对候选响应进行重排序，并提供简单的部署控制手段，可对相对于均值的熵风险溢价进行封顶或惩罚，从而在不重新训练的情况下实现显式的风险预算。我们提供了理论刻画，将该解码规则与有原则的悲观主义及 K 相关性质联系起来（摘要原文在此处截断）。

    arXiv:2603.08145v3 Announce Type: replace-cross  Abstract: Preference-based alignment methods (e.g., RLHF, DPO) typically optimize a single scalar objective, implicitly averaging over heterogeneous human preferences. In practice, systematic annotator and user-group disagreement makes mean-reward maximization brittle and susceptible to proxy over-optimization. We propose **Disagreement-Aware Alignment via Risk-Constrained Decoding (DARC)**, a retraining-free inference-time method that frames response selection as distributionally robust, risk-sensitive decision making. Given multiple preference samples or scalable disagreement proxies, DARC reranks candidates by maximizing a *KL-robust (entropic)* satisfaction objective, and provides simple deployment controls that cap or penalize the corresponding entropic risk premium relative to the mean, enabling explicit risk budgets without retraining. We provide theoretical characterization linking this decoding rule to principled pessimism and K
    
[^441]: 跨越不连通模式的域自适应模型合并

    Domain-Adaptive Model Merging Across Disconnected Modes

    [https://arxiv.org/abs/2603.05957](https://arxiv.org/abs/2603.05957)

    提出了 DMM——一个无需数据的模型合并框架，通过独立训练领域模型、合并相似模型、并利用归一化统计量合成伪数据进行知识蒸馏微调，实现了对高度分歧模型的有效合并。

    

    当由于隐私或异构性原因导致数据无法集中时，跨领域学习极具挑战性，这限制了训练单一综合模型的能力。模型合并通过将多个专门化模型的知识整合为一个模型，提供了一种颇具吸引力的替代方案，既避免了数据共享，又降低了再训练成本。在本工作中，我们提出了 DMM，一个旨在处理高度分歧模型的无数据模型合并框架。DMM 分三个步骤进行：首先，独立训练各领域专用模型；其次，使用标准技术合并高相似度的模型以确保稳定性；第三，我们从归一化统计量中合成伪数据，并通过这些样本引导的轻量级微调，将分歧模型中的知识蒸馏到合并后的模型中。这种方法在保持稳定性的同时，保留了稀有但关键的知识。在单模态和多模态任务上的大量实验验证了该方法的有效性。

    arXiv:2603.05957v3 Announce Type: replace-cross  Abstract: Learning across domains is challenging when data cannot be centralized due to privacy or heterogeneity, which limits the ability to train a single comprehensive model. Model merging provides an appealing alternative by consolidating knowledge from multiple specialized models into one, avoiding data sharing and reducing retraining cost. In this work, we present DMM, a data-free model merging framework designed to handle highly divergent models. DMM proceeds in three steps. First, domain-specific models are trained independently. Second, models with high similarity are merged using standard techniques to ensure stability. Third, we synthesize pseudo-data from normalization statistics and distill knowledge from divergent models into the merged model through a lightweight refinement guided by these samples. This approach preserves rare but critical knowledge while maintaining stability. Extensive experiments on unimodal and multimo
    
[^442]: 从基线到传输测地线：基于最优生成流的公理化归因

    From Baselines to Transport Geodesics: Axiomatic Attribution via Optimal Generative Flows

    [https://arxiv.org/abs/2603.05093](https://arxiv.org/abs/2603.05093)

    该论文将特征归因中的路径模糊性建模为分布层面的最优传输问题，证明固定路径下 Aumann-Shapley 线积分是满足公理的唯一归因规则，并通过最小化动能作用量选取最优生成流，提出基于传输测地线的公理化归因方法。

    

    特征归因方法常常隐藏着一个关键的建模选择：它们沿着一条从参考状态到输入的反事实路径来解释预测。不同的基线、插值方式和生成轨迹定义了不同的路径，因此可能产生不同的解释。我们将这种路径模糊性作为一个建模问题来研究。我们的核心问题是：归因路径能否通过分布层面的传输过程来选择，而不是依赖人工设计的插值或被解释模型的敏感性几何结构。我们将归因分解为固定路径下的信用分配和路径选择两个部分。对于固定路径，我们证明在固定路径公理和坐标迹可分性条件下，Aumann-Shapley 线积分是唯一的归因规则。对于路径选择，我们在将参考分布传输到数据分布的流上最小化动能作用量，从而得到传输测地线归因。

    arXiv:2603.05093v4 Announce Type: replace-cross  Abstract: Feature attributions often hide a critical modeling choice: they explain a prediction along a counterfactual path from a reference state to an input. Different baselines, interpolations, and generative trajectories define different paths and can therefore produce different explanations. We study this path ambiguity as a modeling problem. Our central question is whether the path can be chosen by a distribution-level transport process, rather than by a hand-designed interpolation or by the sensitivity geometry of the model being explained. We separate attribution into fixed-path credit allocation and path selection. For a fixed path, we prove that the Aumann-Shapley line integral is the unique attribution rule under fixed-path axioms and coordinate-trace separability. For path selection, we minimize kinetic action over flows that transport a reference distribution to the data distribution, yielding a transport-geodesic attributio
    
[^443]: 面向Kolmogorov-Arnold网络的多层次训练

    Multilevel Training for Kolmogorov Arnold Networks

    [https://arxiv.org/abs/2603.04827](https://arxiv.org/abs/2603.04827)

    本文通过线性基变换建立了样条基KAN与幂ReLU激活多通道MLP之间的等价性，并据此提出基于样条节点均匀细化的多层次训练方法，从而显著加速KAN的训练。

    

    加速常见神经网络架构的训练之所以在算法上困难，是因为这类网络固有的函数复合缺乏可保证的结构。与多层感知机（MLP）相比，Kolmogorov-Arnold网络（KAN）通过在指定基中展开学习到的激活函数而提供了更多的结构。本文利用这一结构来开发实用的算法与理论洞见，通过KAN的多层次训练实现训练加速。为此，我们首先通过线性基变换，建立了具有样条基函数的KAN与具有幂ReLU激活的多通道MLP之间的等价关系。随后，我们分析了这种基变换如何影响基于梯度的优化相对于样条节点的几何性质。KAN的基变换启发了一种多层次训练方法，其中我们训练一系列通过样条节点的均匀细化而自然定义的KAN（原文摘要在此处截断）。

    arXiv:2603.04827v2 Announce Type: replace-cross  Abstract: Algorithmic speedup of training common neural architectures is made difficult by the lack of structure guaranteed by the function compositions inherent to such networks. In contrast to multilayer perceptrons (MLPs), Kolmogorov-Arnold networks (KANs) provide more structure by expanding learned activations in a specified basis. This paper exploits this structure to develop practical algorithms and theoretical insights, yielding training speedup via multilevel training for KANs. To do so, we first establish an equivalence between KANs with spline basis functions and multichannel MLPs with power ReLU activations through a linear change of basis. We then analyze how this change of basis affects the geometry of gradient-based optimization with respect to spline knots. The KANs change-of-basis motivates a multilevel training approach, where we train a sequence of KANs naturally defined through a uniform refinement of spline knots with
    
[^444]: 偏移越远，表征越稀疏：分析大语言模型中的分布外（OOD）机制

    Farther the Shift, Sparser the Representation: Analyzing OOD Mechanisms in LLMs

    [https://arxiv.org/abs/2603.03415](https://arxiv.org/abs/2603.03415)

    本文揭示了LLM内部表征的稀疏度随任务难度增加而系统性增大——任务越难，最后一层隐藏状态的表征越稀疏，且该规律跨模型、跨领域普遍成立，表明表征密度是模型对数据熟悉度的习得属性。

    

    在本工作中，我们研究了随着输入难度的增加，大语言模型（LLM）的内部表征如何发生变化。尽管在单个样本层面稀疏度的变化可能并不明显，但在数据集层面的结果揭示了一个一致的统计趋势：随着任务难度的提升（例如更难的问题、更长的上下文或更多的答案选项），LLM最后一层隐藏状态会系统性地变得更加稀疏。简而言之，任务越难，表征越稀疏。这种稀疏度与难度的关系在多种模型和领域中均可观察到，表明更难的输入会促使最后一层隐藏状态中的激活模式更加集中。通过一系列受控分析和学习动态实验，我们证明表征密度是模型对数据熟悉度的一种习得属性：模型会为已掌握的模式发展出丰富且分布式的表征，而面对陌生的输入时则表现出……

    arXiv:2603.03415v4 Announce Type: replace-cross  Abstract: In this work, we investigate how the internal representations of Large Language Models (LLMs) change with inputs of increasing difficulty. Although sparsity changes may not be obvious for individual samples, dataset-level results reveal a consistent statistical trend: as task difficulty increases (e.g., harder questions, longer contexts, or more answer choices), the last hidden states of LLMs become systematically sparser. In short, \textbf{the harder the task, the sparser the representation}. This sparsity--difficulty relation is observable across diverse models and domains, suggesting that harder inputs drive more concentrated activation patterns in the last hidden state. Through a series of controlled analyses and learning-dynamics experiments, we show that representational density is a learned property of data familiarity: models develop rich, distributed representations for mastered patterns, while unfamiliar inputs defaul
    
[^445]: MemSifter：通过结果驱动的代理推理卸载大语言模型记忆检索

    MemSifter: Offloading LLM Memory Retrieval via Outcome-Driven Proxy Reasoning

    [https://arxiv.org/abs/2603.03379](https://arxiv.org/abs/2603.03379)

    MemSifter提出了一种将大语言模型的记忆检索任务卸载到小型代理模型的新框架，该代理模型通过结果驱动的推理在检索前理解任务需求，从而避免了复杂索引方法的高计算成本和信息丢失，同时几乎不增加推理开销。

    

    随着大语言模型越来越多地被应用于长时间运行的任务，维持有效的长期记忆已成为一个关键挑战。当前方法常常面临成本与准确性之间的权衡：简单的存储方法往往无法检索到相关信息，而复杂的索引方法（如记忆图谱）需要大量计算并可能导致信息丢失。此外，依赖工作的大语言模型来处理所有记忆在计算上既昂贵又缓慢。为了解决这些局限性，我们提出了MemSifter，一种将记忆检索过程卸载到小型代理模型的新型框架。MemSifter不增加主要工作大语言模型的负担，而是使用较小的模型在检索必要信息之前先对任务进行推理。这种方法在索引阶段不需要繁重的计算，并且在推理期间增加的开销极小。为了优化代理模型……

    arXiv:2603.03379v3 Announce Type: replace-cross  Abstract: As Large Language Models (LLMs) are increasingly used for long-duration tasks, maintaining effective long-term memory has become a critical challenge. Current methods often face a trade-off between cost and accuracy. Simple storage methods often fail to retrieve relevant information, while complex indexing methods (such as memory graphs) require heavy computation and can cause information loss. Furthermore, relying on the working LLM to process all memories is computationally expensive and slow. To address these limitations, we propose MemSifter, a novel framework that offloads the memory retrieval process to a small-scale proxy model. Instead of increasing the burden on the primary working LLM, MemSifter uses a smaller model to reason about the task before retrieving the necessary information. This approach requires no heavy computation during the indexing phase and adds minimal overhead during inference. To optimize the proxy
    
[^446]: DeepXiv-SDK：一个面向科学文献的智能体数据接口

    DeepXiv-SDK: An Agentic Data Interface for Scientific Literature

    [https://arxiv.org/abs/2603.00084](https://arxiv.org/abs/2603.00084)

    DeepXiv-SDK提出了一个三层的智能体数据接口，通过将非结构化、以人为中心的科学文献数据转换为规范化的结构化JSON表示，使大语言模型智能体能够更有效、高效且具成本意识地访问和利用科学文献。

    

    arXiv:2603.00084v3 公告类型：replace-cross 摘要：大语言模型智能体（LLM-agents）正被越来越多地用于加速科学研究的进展。然而，一个持续存在的瓶颈是数据访问：智能体不仅缺乏现成的检索工具，还必须处理互联网上以人为中心的非结构化数据，例如HTML网页和PDF文件，这导致了过度的token消耗、工作效率受限以及脆弱的证据查找。这一差距促使了“智能体数据接口”的开发，其旨在使智能体能够以更有效、高效且具成本意识的方式访问和利用科学文献。在本文中，我们介绍了DeepXiv-SDK，它为科学文献提供了一个三层智能体数据接口。1）数据层，将非结构化的、以人为中心的数据转换为JSON格式的规范化结构化表示，提高了数据的可用性并实现了数据的渐进式可访问性。2）服务层……

    arXiv:2603.00084v3 Announce Type: replace-cross  Abstract: LLM-agents are increasingly used to accelerate the progress of scientific research. Yet a persistent bottleneck is data access: agents not only lack readily available tools for retrieval, but also have to work with unstrcutured, human-centric data on the Internet, such as HTML web-pages and PDF files, leading to excessive token consumption, limit working efficiency, and brittle evidence look-up. This gap motivates the development of \textit{an agentic data interface}, which is designed to enable agents to access and utilize scientific literature in a more effective, efficient, and cost-aware manner.   In this paper, we introduce DeepXiv-SDK, which offers a three-layer agentic data interface for scientific literature. 1) Data Layer, which transforms unstructured, human-centric data into normalized and structured representations in JSON format, improving data usability and enabling progressive accessibility of the data. 2) Servic
    
[^447]: SRCode：通过词元级奖励学习生成安全代码

    SRCode: Learning to Generate Secure Code via Token-Level Rewards

    [https://arxiv.org/abs/2602.23407](https://arxiv.org/abs/2602.23407)

    该论文提出Vul2Safe框架与SRCode训练方法，利用LLM自我反思从真实漏洞构建高质量安全数据集，并首创在强化学习中引入词元级奖励，使模型能够学习细粒度安全模式从而生成更安全的代码。

    

    大型语言模型（LLM）在代码生成方面已展现出强大的能力，但其生成的代码仍然容易存在安全漏洞。现有方法普遍存在两个关键局限：高质量安全数据的稀缺以及强化学习奖励信号的粗粒度性。为应对这些挑战，我们提出了Vul2Safe，一个全新的安全代码生成框架，它利用LLM自我反思从真实世界的漏洞中构建高置信度的修复配对，并进一步生成多样化的隐式提示来构建PrimeVul+数据集。同时，我们引入了SRCode，一个新颖的训练框架，开创性地在面向代码安全的强化学习中使用词元级奖励，使模型在训练过程中能够持续关注并强化关键的细粒度安全模式。与传统的实例级奖励方案相比，我们的方法能够……

    arXiv:2602.23407v2 Announce Type: replace-cross  Abstract: Large language models (LLMs) have demonstrated strong capabilities in code generation, yet they remain prone to producing security vulnerabilities. Existing approaches commonly suffer from two key limitations: the scarcity of high-quality security data and coarse-grained reinforcement learning reward signals. To address these challenges, we propose Vul2Safe, a new secure code generation framework that leverages LLM self-reflection to construct high-confidence repair pairs from real-world vulnerabilities, and further generates diverse implicit prompts to build the PrimeVul+ dataset. Meanwhile, we introduce SRCode, a novel training framework that pioneers the use of token-level rewards in reinforcement learning for code security, which enables the model to continuously attend to and reinforce the critical fine-grained security patterns during training. Compared with traditional instance-level reward schemes, our approach allows f
    
[^448]: 认知过滤与集体幻觉：面向置信度校准智能体的陪审团定理

    Epistemic Filtering and Collective Hallucination: A Jury Theorem for Confidence-Calibrated Agents

    [https://arxiv.org/abs/2602.22413](https://arxiv.org/abs/2602.22413)

    本文提出一个概率框架，让异质智能体通过校准阶段学习估计自身可靠性，并依据置信度门槛选择性投票或弃权，证明了这种选择性参与将孔多塞陪审团定理的渐近保证推广到了序贯置信度门控设置，并给出了群体成功概率的非渐近下界。

    

    我们研究了异质智能体的集体准确性问题，这些智能体随时间学习估计自身的可靠性，并选择性地放弃投票。经典的认知投票结果（如孔多塞陪审团定理，CJT）假设参与是固定的，而现实世界的意见聚合通常受益于允许智能体说“我不知道”。我们提出了一个概率框架，其中智能体首先经历一个校准阶段，更新关于自身固定能力的信念，然后面对一个最终的置信度门槛，决定是投票还是弃权。我们推导出了群体成功概率的非渐近下界，并证明这种选择性参与将CJT的渐近保证推广到了序贯的、置信度门控的设置中。在实证方面，我们通过蒙特卡洛模拟验证了这些界。虽然我们的结果是通用性的，我们还讨论了其在AI安全领域的潜在应用。

    arXiv:2602.22413v3 Announce Type: replace  Abstract: We investigate the collective accuracy of heterogeneous agents who learn to estimate their own reliability over time and selectively abstain from voting. While classical epistemic voting results, such as the \textit{Condorcet Jury Theorem} (CJT), assume fixed participation, real-world aggregation often benefits from allowing agents to say ``I don't know.'' We propose a probabilistic framework where agents engage in a \textit{calibration} phase, updating beliefs about their own fixed competence, before facing a final confidence gate that determines whether to vote or abstain. We derive a non-asymptotic lower bound on the group's success probability and prove that this \textit{selective participation} generalizes the asymptotic guarantees of the CJT to a sequential, confidence-gated setting. Empirically, we validate these bounds via Monte Carlo simulations. While our results are general, we discuss their potential application to AI saf
    
[^449]: MINAR：神经算法推理的机制可解释性

    MINAR: Mechanistic Interpretability for Neural Algorithmic Reasoning

    [https://arxiv.org/abs/2602.21442](https://arxiv.org/abs/2602.21442)

    该论文首次将机制可解释性中的电路发现技术应用于神经算法推理领域，揭示了算法推理GNN训练过程中电路的形成与剪枝机制、多任务间的电路组件复用现象，并展示了电路发现在模型编辑中的应用潜力。

    

    近年来兴起的神经算法推理（NAR）领域研究图神经网络（GNN）模拟经典算法（如Bellman-Ford算法）的能力，这种现象被称为“算法对齐”。与此同时，大语言模型（LLM）的最新进展催生了“机制可解释性”的研究，其目标是识别执行特定计算的细粒度模型组件，如“电路”。在这项工作中，我们通过三个案例研究展示了电路发现技术在神经算法推理中的潜力，重点关注算法推理GNN中的神经元级电路。我们的研究为训练过程中电路的形成与剪枝机制提供了新的见解，同时也深入揭示了并行执行多任务的GNN如何在相关任务间复用电路组件。我们还展示了电路发现在模型编辑方面的应用潜力。

    arXiv:2602.21442v2 Announce Type: replace-cross  Abstract: The recent field of \emph{neural algorithmic reasoning} (NAR) studies the ability of graph neural networks (GNNs) to emulate classical algorithms like Bellman-Ford, a phenomenon known as \emph{algorithmic alignment}. At the same time, recent advances in large language models (LLMs) have spawned the study of \emph{mechanistic interpretability}, which aims to identify granular model components like \emph{circuits} that perform specific computations. In this work, we demonstrate the potential of circuit discovery techniques in NAR through three case studies, focusing on neuron-level circuits from algorithmic reasoning GNNs. Our study sheds new light on the process of circuit formation and pruning during training, as well as giving new insight into how GNNs trained to perform multiple tasks in parallel reuse circuit components for related tasks. We also demonstrate the potential of circuit discovery in model editing. Our GNN circui
    
[^450]: 对齐崩塌的几何学：微调何时破坏安全性

    The Geometry of Alignment Collapse: When Fine-Tuning Breaks Safety

    [https://arxiv.org/abs/2602.15799](https://arxiv.org/abs/2602.15799)

    该论文提出了基于参数空间轨迹几何的局部框架，并形式化了对齐不稳定性条件（AIC），从理论上解释了为何在良性数据上微调已对齐的语言模型仍会破坏安全防护，为预测和预防对齐崩塌提供了原则性工具。

    

    在良性任务（例如数学辅导）上对已对齐的语言模型进行微调，即使训练数据中不包含任何有害内容，也可能削弱安全防护机制。尽管机制性研究方法已经揭示了模型权重中对齐所在的位置，但它们本身并未提供一个通用的形式化框架来推导微调何时会削弱对齐的保证——这使得该领域缺乏用于预测或预防对齐崩塌的原则性工具。我们开发了一个基于参数空间轨迹几何的局部框架，用以研究微调过程中的对齐脆弱性。虽然一阶分析表明正交更新是安全的，但微调损失的曲率可能加速轨迹进入对齐敏感的方向。我们将框架中的一个构造形式化为“对齐不稳定性条件”（AIC），即三个几何性质——当它们存在时，足以保证对齐的退化。（原文摘要在此处截断）

    arXiv:2602.15799v2 Announce Type: replace-cross  Abstract: Fine-tuning aligned language models on benign tasks (e.g. math tutoring) can degrade safety guardrails, even when training data contains no harmful content. While mechanistic approaches have shed light on where alignment resides in model weights, they do not by themselves provide a general formal framework for deriving guarantees about when fine-tuning degrades it---leaving the field without principled tools for predicting or preventing alignment collapse. We develop a local framework based on the geometry of parameter-space trajectories to study alignment fragility during fine-tuning. While first-order analysis suggests orthogonal updates are safe, the curvature of the fine-tuning loss can accelerate the trajectory into alignment-sensitive directions. We formalize a construct of our framework as the Alignment Instability Condition (AIC), three geometric properties that, when present, are sufficient to guarantee degradation. Ou
    
[^451]: GRACE：用于粒子物理实验设计与模拟的智能体AI

    GRACE: an Agentic AI for Particle Physics Experiment Design and Simulation

    [https://arxiv.org/abs/2602.15039](https://arxiv.org/abs/2602.15039)

    GRACE是一个模拟原生的智能体AI，可根据自然语言或论文输入自主完成高能与核物理实验的结构化提取、模拟构建，并通过第一性原理蒙特卡洛方法提出性质上不同的优化设计方案。

    

    我们提出了GRACE，一个面向高能与核物理领域自主实验设计的模拟原生智能体。在给定自然语言提示或已发表的实验论文等多模态输入的情况下，该智能体能够提取实验的结构化表示，构建可运行的初步模拟，并利用第一性原理蒙特卡洛方法自主探索设计修改方案。它与大多数其他智能体的不同之处在于，它能够提出性质上截然不同的设计方案——所有方案均受各类物理和实际条件的约束——以最大化与可测量物理量相关的一个或多个品质因数。系统可以使用不同层级的模拟，直至完整的Geant4，并在必要时自动升级模拟精度。所有模拟及其他计算均在完整记录来源信息的情况下进行。研究团队从实验描述和论文描述出发开展了多项测试……

    arXiv:2602.15039v2 Announce Type: replace-cross  Abstract: We present GRACE, a simulation-native agent for autonomous experimental design in high-energy and nuclear physics. Given multimodal input in the form of a natural-language prompt or a published experimental paper, the agent extracts a structured representation of the experiment, constructs a runnable toy simulation, and autonomously explores design modifications using first-principles Monte Carlo methods. It differs from most other agents in that it proposes qualitatively different designs, all subject to various physical and practical constraints, to maximize some figure(s) of merit relating to the physics which can be measured. Various levels of simulation, up to full Geant4, may be used, with automatic escalation if warranted. All simulations and other calculations are performed with full provenance information recorded. A number of tests have been performed starting from descriptions of experiments, and from papers describi
    
[^452]: 跨模态冲突下的全模态安全：脆弱性、动态机制与高效对齐

    Omni-Safety under Cross-Modality Conflict: Vulnerabilities, Dynamics Mechanisms, and Efficient Alignment

    [https://arxiv.org/abs/2602.10161](https://arxiv.org/abs/2602.10161)

    该论文通过模态-语义解耦原则构建AdvBench-Omni数据集，揭示了全模态大语言模型在跨模态交互中的安全脆弱性及“中层消解”动态机制，并提出基于奇异值分解提取黄金拒绝向量、配合轻量级适配器的OmniSteer对齐方法，将拒绝成功率从69.9%提升至91.2%的同时有效保留了模型通用能力。

    

    全模态大语言模型（OLLMs）极大地扩展了大语言模型的多模态能力，但同时也引入了跨模态安全风险。然而，目前对全模态交互中脆弱性的系统性理解仍然缺乏。为弥补这一空白，我们建立了模态-语义解耦原则，并构建了AdvBench-Omni数据集，该数据集揭示了OLLMs中存在的显著脆弱性。机制分析揭示了一种由拒绝向量幅度收缩驱动的“中层消解”现象，以及一种模态不变的纯拒绝方向的存在。受这些洞察启发，我们利用奇异值分解提取了一个黄金拒绝向量，并提出了OmniSteer方法，该方法使用轻量级适配器自适应地调节干预强度。大量实验表明，我们的方法不仅将针对有害输入的拒绝成功率从69.9%提升至91.2%，而且在很大程度上保留了模型的通用能力。

    arXiv:2602.10161v2 Announce Type: replace-cross  Abstract: Omni-modal Large Language Models (OLLMs) greatly expand LLMs' multimodal capabilities but also introduce cross-modal safety risks. However, a systematic understanding of vulnerabilities in omni-modal interactions remains lacking. To bridge this gap, we establish a modality-semantics decoupling principle and construct the AdvBench-Omni dataset, which reveals a significant vulnerability in OLLMs. Mechanistic analysis uncovers a Mid-layer Dissolution phenomenon driven by refusal vector magnitude shrinkage, alongside the existence of a modal-invariant pure refusal direction. Inspired by these insights, we extract a golden refusal vector using Singular Value Decomposition and propose OmniSteer, which utilizes lightweight adapters to modulate intervention intensity adaptively. Extensive experiments show that our method not only increases the Refusal Success Rate against harmful inputs from 69.9% to 91.2%, but also largely preserves g
    
[^453]: 重新思考多条件扩散Transformer（DiTs）：通过位置对齐与关键词范围化消除冗余注意力

    Rethinking Multi-Condition DiTs: Eliminating Redundant Attention via Position-Alignment and Keyword-Scoping

    [https://arxiv.org/abs/2602.06850](https://arxiv.org/abs/2602.06850)

    提出位置对齐与关键词范围化注意力框架PKA，通过消除多条件控制中空间与语义冗余的跨模态交互，将扩散Transformer的计算开销从二次方降为线性，实现高效的多条件生成。

    

    现代文生图模型虽然擅长基于提示词的生成，但往往缺乏满足特定用户需求（如空间布局或主体外观）所需的细粒度控制。多条件控制可以解决这一问题，但将其集成到扩散Transformer（DiTs）中受到传统“拼接-注意力”（concatenate-and-attend）策略的瓶颈制约，随着条件数量的增加，该策略会带来二次方增长的计算与内存开销。我们的分析揭示，这种跨模态交互中有很大一部分在空间或语义上是冗余的。为此，我们提出了位置对齐与关键词范围化注意力（Position-aligned and Keyword-scoped Attention, PKA），一个旨在消除这些冗余的高效框架。具体而言，位置对齐注意力（PAA）通过强制局部化补丁对齐将空间控制线性化，而关键词范围化注意力（KSA）则通过语义感知掩码剪除不相关的主体驱动交互。

    arXiv:2602.06850v2 Announce Type: replace-cross  Abstract: While modern text-to-image models excel at prompt-based generation, they often lack the fine-grained control necessary for specific user requirements like spatial layouts or subject appearances. Multi-condition control addresses this, yet its integration into Diffusion Transformers (DiTs) is bottlenecked by the conventional ``concatenate-and-attend'' strategy, which suffers from quadratic computational and memory overhead as the number of conditions scales. Our analysis reveals that much of this cross-modal interaction is spatially or semantically redundant. To this end, we propose Position-aligned and Keyword-scoped Attention (PKA), a highly efficient framework designed to eliminate these redundancies. Specifically, Position-Aligned Attention (PAA) linearizes spatial control by enforcing localized patch alignment, while Keyword-Scoped Attention (KSA) prunes irrelevant subject-driven interactions via semantic-aware masking. To 
    
[^454]: 当LLM路由器过度支付时：强模型偏好的代价

    When LLM Routers Overpay: The Cost of Strong-Model Preference

    [https://arxiv.org/abs/2602.03478](https://arxiv.org/abs/2602.03478)

    该论文发现现有LLM路由器在预算宽松时会因对昂贵强模型的持久偏好而造成过度支付（“强模型过度选择”），并提出决策对齐的路由器EquiRouter来学习查询级的恰当模型分配，从而避免不必要的成本浪费。

    

    LLM路由的目标是通过将简单查询分配给较便宜的模型，并将更强大的模型保留给真正需要它们的场景，从而降低推理成本。然而，我们发现现有路由器在宽松的成本预算下经常违背这一原则：随着预算增加，它们越来越多地选择最强大、最昂贵的模型，即使较便宜的可行候选模型能提供相当甚至相同的效用。我们将这种行为称为“宽松预算下的强模型过度选择”。我们的分析表明，仅凭查询歧义性并不能解释这一现象。当不同价格的模型提供等效或近似等效的效用，而路由器对昂贵模型保持持久的模型级偏好时，就会产生大量的过度支付；预算的放宽通过使高价候选模型变为可行选项而暴露出这种偏好。基于这一诊断，我们提出了EquiRouter，一种决策对齐的路由器，它学习查询级（原文此处截断）

    arXiv:2602.03478v2 Announce Type: replace  Abstract: LLM routing aims to reduce inference costs by assigning easy queries to less expensive models and reserving stronger models for cases in which they are needed. However, we find that existing routers often violate this principle under loose cost budgets: as the budget increases, they increasingly select the strongest and most expensive model even when less expensive feasible candidates provide comparable or identical utility. We refer to this behavior as strong-model over-selection under loose budgets. Our analysis shows that ambiguity alone does not explain this phenomenon. Substantial overpayment can arise when differently priced models offer equivalent or near-equivalent utility and the router retains a persistent model-level preference for costly models; budget relaxation exposes this preference by making premium candidates feasible. Motivated by this diagnosis, we propose EquiRouter, a decision-aligned router that learns query-de
    
[^455]: FIT 遗忘框架：面向大语言模型的鲁棒持续机器遗忘

    FIT to Forget: Robust Continual Unlearning for Large Language Models

    [https://arxiv.org/abs/2601.21682](https://arxiv.org/abs/2601.21682)

    该论文提出 FIT 持续遗忘框架，通过冗余过滤、重要性感知的自适应算法选择和针对性的层归因，实现大语言模型在大批量持续遗忘请求下的稳定遗忘，并引入覆盖个人信息、版权和有害内容的 PCH 统一基准以及遗忘度/保留效用两个对称指标来量化遗忘与效用之间的权衡。

    

    大语言模型（LLMs）可能会记住隐私敏感、受版权保护或有害的内容，因此需要在训练后消除这些内容的影响。现有的多数遗忘方法都假设“单次”遗忘的设定，然而删除请求是“持续”到达的，反复应用这些方法会导致严重的效用退化和灾难性遗忘。我们提出了 FIT，一个面向高容量持续遗忘的框架，它通过冗余过滤、重要性感知的自适应算法选择以及针对性的层归因来稳定序列化更新。我们还引入了 PCH 基准，这是一个涵盖个人信息、版权和有害内容的统一基准，并提出了两个对称的指标——遗忘度和保留效用（R.U.），用于量化遗忘与效用之间的权衡。在参数量最高达 140 亿（14B）的六个大语言模型上，FIT 保持了……（原文摘要在此处截断）

    arXiv:2601.21682v3 Announce Type: replace-cross  Abstract: Large language models (LLMs) can memorize privacy-sensitive, copyrighted, or harmful content, creating a need to remove its influence after training. Most unlearning methods assume a \emph{single-shot} setting, yet deletion requests arrive \emph{continually}, and applying these methods repeatedly can lead to severe utility degradation and catastrophic forgetting. We propose \fit, a framework for high-volume continual unlearning that stabilizes sequential updates through redundancy \underline{F}iltering, \underline{I}mportance-aware adaptive algorithm selection, and \underline{T}argeted layer attribution. We also introduce \textbf{PCH}, a unified benchmark spanning \textbf{P}ersonal information, \textbf{C}opyright, and \textbf{H}armful content, alongside two symmetric metrics, Forget Degree (F.D.) and Retain Utility (R.U.), that quantify forgetting-utility trade-offs. Across \rev{six} LLMs with up to 14B parameters, \fit maintai
    
[^456]: RecNet：面向智能体推荐系统的自进化偏好传播

    RecNet: Self-Evolving Preference Propagation for Agentic Recommender Systems

    [https://arxiv.org/abs/2601.21609](https://arxiv.org/abs/2601.21609)

    提出RecNet自进化偏好传播框架，通过前向偏好路由与个性化偏好接收两个互补机制，在相关用户和物品的智能体之间主动传播实时偏好更新，克服了基于稀疏、含噪显式交互建模偏好的局限。

    

    智能体推荐系统利用大语言模型（LLM）来建模复杂的用户行为并支持个性化决策。然而，现有方法主要基于显式的用户-物品交互来建模偏好变化，这类交互稀疏且含噪，无法反映用户与物品之间实时的、相互的影响。为解决这些局限，我们提出了RecNet，一个自进化的偏好传播框架，能够主动地在相关用户与物品之间传播实时偏好更新。RecNet由两个互补的阶段构成：在前向阶段，集中式偏好路由机制利用路由智能体整合偏好更新，并将其动态传播至最相关的智能体；为确保传播的偏好能够被准确且个性化地整合，我们进一步引入了个性化偏好接收机制，该机制结合了一个用于临时存储的消息缓冲区……

    arXiv:2601.21609v2 Announce Type: replace  Abstract: Agentic recommender systems leverage Large Language Models (LLMs) to model complex user behaviors and support personalized decision-making. However, existing methods primarily model preference changes based on explicit user-item interactions, which are sparse, noisy, and unable to reflect the real-time, mutual influences among users and items. To address these limitations, we propose RecNet, a self-evolving preference propagation framework that proactively propagates real-time preference updates across related users and items. RecNet consists of two complementary phases. In the forward phase, the centralized preference routing mechanism leverages router agents to integrate preference updates and dynamically propagate them to the most relevant agents. To ensure accurate and personalized integration of propagated preferences, we further introduce a personalized preference reception mechanism, which combines a message buffer for tempora
    
[^457]: 推理模型能增强嵌入模型吗？

    Do Reasoning Models Enhance Embedding Models?

    [https://arxiv.org/abs/2601.21192](https://arxiv.org/abs/2601.21192)

    本文提出分层表示相似性分析（HRSA）方法，并通过实验证明经RLVR训练的推理模型骨干作为文本嵌入模型的初始化并不能带来一致的性能提升。

    

    arXiv:2601.21192v2 公告类型：替换。摘要：基于可验证奖励的强化学习（RLVR）能够使大型语言模型成为更好的问题解决者，但它是否也能使其表示成为更好的文本嵌入基础呢？我们比较了从匹配的基础骨干网络和经RLVR调优的骨干网络初始化的嵌入模型，二者使用完全相同的对比学习训练方案。在MTEB多语言、MTEB代码和BRIGHT基准上的实验表明，RLVR初始化并未带来一致的优势：绝对配对平均差异最多仅为0.67分。为了解释这一结果，我们引入了分层表示相似性分析（HRSA），该方法将通常被单一相似性度量所混淆的三种属性分离开来：坐标层面的特征对应关系、全局与局部流形几何，以及与下游任务相关的功能读出。HRSA分析显示，RLVR可以重组局部流形几何，并且在长时间训练下会改变坐标基，而大规模……

    arXiv:2601.21192v2 Announce Type: replace  Abstract: Reinforcement Learning with Verifiable Rewards (RLVR) makes large language models better problem solvers, but does it also make their representations better foundations for text embeddings? We compare embedding models initialized from matched base backbones and backbones tuned with RLVR, using identical recipes for contrastive learning. Across MTEB Multilingual, MTEB Code, and BRIGHT, RLVR initialization provides no consistent advantage: the absolute paired mean differences reach at most 0.67 points. To explain this result, we introduce Hierarchical Representation Similarity Analysis (HRSA), which separates three properties often conflated by a single similarity measure: feature correspondence at the coordinate level, global and local manifold geometry, and functional readouts relevant to downstream tasks. HRSA shows that RLVR can reorganize local manifold geometry and, under prolonged training, shift the coordinate basis, while larg
    
[^458]: 重新思考LLM驱动的启发式设计：通过动态感知优化生成高效且专用的求解器

    Rethinking LLM-Driven Heuristic Design: Generating Efficient and Specialized Solvers via Dynamics-Aware Optimization

    [https://arxiv.org/abs/2601.20868](https://arxiv.org/abs/2601.20868)

    该论文提出DASH框架，通过收敛感知指标共同优化求解器的搜索机制和运行时调度，解决了现有LLM驱动启发式设计中仅端点评估和高适应成本两大局限，从而生成高效且针对异构实例组专用的组合优化求解器。

    

    大型语言模型（LLM）通过自动化启发式生成推动了组合优化领域的发展。这种LLM驱动的启发式设计（LHD）过程不再依赖人工设计，而是利用LLM迭代地生成和改进求解器以实现高性能。然而，现有的LHD框架面临两个关键限制：（1）仅端点评估，即仅根据最终与参考解的差距对求解器进行排名，忽略了收敛过程和运行时效率；（2）高昂的适应成本，即分布偏移使得需要重新适应才能针对异构实例组生成专用求解器。为了解决这些问题，我们提出了动态感知求解器启发式（DASH），这是一个在收敛感知指标的引导下共同优化求解器搜索机制和运行时调度的框架，从而识别出高效且高性能的求解器。此外，为了减轻昂贵的（摘要在此处被截断）

    arXiv:2601.20868v3 Announce Type: replace-cross  Abstract: Large Language Models (LLMs) have advanced the field of Combinatorial Optimization through automated heuristic generation. Instead of relying on manual design, this LLM-Driven Heuristic Design (LHD) process leverages LLMs to iteratively generate and refine solvers to achieve high performance. However, existing LHD frameworks face two critical limitations: (1) Endpoint-only evaluation, which ranks solvers solely by final gap to a reference solution, ignoring the convergence process and runtime efficiency; (2) High adaptation costs, where distribution shifts necessitate re-adaptation to generate specialized solvers for heterogeneous instance groups. To address these issues, we propose Dynamics-Aware Solver Heuristics (DASH), a framework that co-optimizes solver search mechanisms and runtime schedules guided by a convergence-aware metric, thereby identifying efficient and high-performance solvers. Furthermore, to mitigate expensiv
    
[^459]: SIN-Bench：在长上下文多模态科学交错文献中追踪原生证据链

    SIN-Bench: Tracing Native Evidence Chains in Long-Context Multimodal Scientific Interleaved Literature

    [https://arxiv.org/abs/2601.10108](https://arxiv.org/abs/2601.10108)

    该论文提出了面向原生科学文档的FITO证据链评估方法与SIN-Bench基准，通过四个证据审计任务和“无证据，无分数”评分原则，系统评估多模态大语言模型在长篇科学交错文献中基于可追溯跨模态证据的回答能力。

    

    在长篇科学论文上评估多模态大语言模型（MLLM），不仅需要衡量答案的正确性，还需要衡量答案是否有可追溯的跨模态证据支持。现有的仅答案指标和合成的“大海捞针”测试主要评估答案匹配或孤立检索，对基于证据的支持评估不足。我们引入“Fish-in-the-Ocean"（FITO，海中钓鱼）这一针对原生科学文档的证据链评估视角，并通过SIN-Data将其具体化——SIN-Data是一个保留图文耦合关系的科学交错语料库。基于SIN-Data构建的SIN-Bench包含四个证据审计任务：证据发现、假设验证、有据问答和证据锚定综合。我们进一步提出“无证据，无分数”原则，只有当预测与可验证的锚点相关联时才给予评分，并通过匹配性、相关性和逻辑性来诊断证据质量。实验（注：摘要文本在此处被截断）

    arXiv:2601.10108v2 Announce Type: replace-cross  Abstract: Evaluating multimodal large language models (MLLMs) on long-form scientific papers requires measuring not only answer correctness, but also whether answers are supported by traceable cross-modal evidence. Existing answer-only metrics and synthetic "Needle-In-A-Haystack" tests mainly assess answer matching or isolated retrieval, leaving evidence-grounded support under-examined. We introduce "Fish-in-the-Ocean" (FITO), an evidence-chain evaluation lens for native scientific documents, and instantiate it with SIN-Data, a scientific interleaved corpus that preserves text-figure coupling. Built on SIN-Data, SIN-Bench comprises four evidence-auditing tasks: evidence discovery, hypothesis verification, grounded QA, and evidence-anchored synthesis. We further propose "No Evidence, No Score", which credits predictions only when linked to verifiable anchors and diagnoses evidence quality through matching, relevance, and logic. Experiment
    
[^460]: VeriTaS：首个面向多模态自动事实核查的动态基准测试

    VeriTaS: The First Dynamic Benchmark for Multimodal Automated Fact-Checking

    [https://arxiv.org/abs/2601.08611](https://arxiv.org/abs/2601.08611)

    VeriTaS 是首个面向多模态自动事实核查的动态基准测试，通过完全自动化的七阶段流程每季度更新来自 54 种语言的文本与视听声明，从而避免静态基准的数据泄露问题，持续可靠地评估自动事实核查系统的真实能力。

    

    arXiv:2601.08611v3 公告类型：replace-cross 摘要：网络虚假信息规模的不断增长，迫切需要自动事实核查技术。然而，现有用于评估自动事实核查系统的基准测试在任务范围、模态、领域、语言多样性、真实感或虚假信息类型的覆盖面上普遍存在局限。关键问题在于，这些基准测试是静态的，因此当其中的声明进入大语言模型的预训练语料库后，会出现数据泄露问题。其结果是，基准测试的性能不再能够可靠地反映核查声明的真实能力。我们提出了已验证论题与声明基准，这是首个面向多模态自动事实核查的动态基准测试，旨在基础模型持续大规模预训练的背景下保持稳健性。VeriTaS 目前包含来自 54 种语言、104 家专业事实核查组织的 25,000 条真实世界声明，涵盖文本和视听内容。声明通过一个完全自动化的七阶段流程每季度添加，该流程对声明进行规范化处理……

    arXiv:2601.08611v3 Announce Type: replace-cross  Abstract: The growing scale of online misinformation urgently demands Automated Fact-Checking (AFC). Existing benchmarks for evaluating AFC systems, however, are largely limited in terms of task scope, modalities, domain, language diversity, realism, or coverage of misinformation types. Critically, they are static, thus subject to data leakage as their claims enter the pretraining corpora of LLMs. As a result, benchmark performance no longer reliably reflects the actual ability to verify claims. We introduce Verified Theses and Statements (VeriTaS), the first dynamic benchmark for multimodal AFC, designed to remain robust under ongoing large-scale pretraining of foundation models. VeriTaS currently comprises 25,000 real-world claims from 104 professional fact-checking organizations across 54 languages, covering textual and audiovisual content. Claims are added quarterly via a fully automated seven-stage pipeline that normalizes claim for
    
[^461]: 基于同质性感知的结构与语义文本属性图压缩改进大语言模型推理

    Improving LLM Reasoning with Homophily-aware Structural and Semantic Text-Attributed Graph Compression

    [https://arxiv.org/abs/2601.08187](https://arxiv.org/abs/2601.08187)

    提出HS2C框架，以图同质性为核心，通过结构熵最小化的全局层次化划分对文本属性图进行结构与语义压缩，避免随机采样引入的噪声，从而提升大语言模型在图上的推理性能。

    

    摘要：大语言模型（LLMs）在文本属性图（TAG）理解方面已展现出令人瞩目的能力。近期研究通常聚焦于通过手工设计的提示词将图结构转化为文本描述，将目标节点及其邻域上下文输入给大语言模型。然而，受上下文窗口的限制，现有方法主要依赖随机采样，通常通过随机丢弃节点/边来实现，这不可避免地引入噪声并导致推理不稳定。我们认为图本身蕴含着丰富的结构与语义信息，有效利用这些信息能够释放大语言模型推理性能的潜在提升空间。为此，我们提出了面向大语言模型的同质性感知结构与语义压缩框架（HS2C），该框架以利用图同质性为核心。在结构层面，以结构熵最小化原则为指导，我们执行全局层次化划分来解码图…

    arXiv:2601.08187v4 Announce Type: replace  Abstract: Large language models (LLMs) have demonstrated promising capabilities in Text-Attributed Graph (TAG) understanding. Recent studies typically focus on verbalizing the graph structures via handcrafted prompts, feeding the target node and its neighborhood context into LLMs. However, constrained by the context window, existing methods mainly resort to random sampling, often implemented via dropping node/edge randomly, which inevitably introduces noise and cause reasoning instability. We argue that graphs inherently contain rich structural and semantic information, and that their effective exploitation can unlock potential gains in LLMs reasoning performance. To this end, we propose Homophily-aware Structural and Semantic Compression for LLMs (HS2C), a framework centered on exploiting graph homophily. Structurally, guided by the principle of Structural Entropy minimization, we perform a global hierarchical partition that decodes the graph
    
[^462]: MemoBrain：作为智能体推理之“执行大脑”的记忆模型

    MemoBrain: Executive Memory as an Agentic Brain for Reasoning

    [https://arxiv.org/abs/2601.08079](https://arxiv.org/abs/2601.08079)

    MemoBrain提出了一种面向工具增强智能体的执行记忆模型，通过在推理步骤上构建依赖感知的记忆，主动剪除无效步骤、折叠已完成的子轨迹并动态管理工作上下文，从而在长时程推理中维持逻辑连贯性与任务对齐。

    

    工具增强智能体框架中的复杂推理本质上是长时程的，这会导致推理轨迹和瞬态工具产物不断累积，从而给大型语言模型有限的工作上下文带来压力。在缺乏显式记忆机制的情况下，这种累积会破坏逻辑连续性并削弱任务对齐。这使得记忆不再仅仅是一个辅助性的效率问题，而是维持长时程连贯、目标导向推理的核心组件。我们提出了MemoBrain，一种面向工具增强智能体的执行记忆模型，它在推理步骤之上构建具有依赖感知能力的记忆，捕捉关键的中间状态及其逻辑关系。MemoBrain作为与推理智能体协同工作的“副驾驶”，在不阻塞执行的情况下组织推理进展，并主动管理工作上下文。具体而言，它剪除无效步骤、折叠已完成的子轨迹，并保留紧凑的（摘要在此处截断）

    arXiv:2601.08079v2 Announce Type: replace  Abstract: Complex reasoning in tool-augmented agent frameworks is inherently long-horizon, causing reasoning traces and transient tool artifacts to accumulate and strain the bounded working context of large language models. Without explicit memory mechanisms, such accumulation disrupts logical continuity and undermines task alignment. This positions memory not as an auxiliary efficiency concern, but as a core component for sustaining coherent, goal-directed reasoning over long horizons.   We propose MemoBrain, an executive memory model for tool-augmented agents that constructs a dependency-aware memory over reasoning steps, capturing salient intermediate states and their logical relations. Operating as a co-pilot alongside the reasoning agent, MemoBrain organizes reasoning progress without blocking execution and actively manages the working context. Specifically, it prunes invalid steps, folds completed sub-trajectories, and preserves a compac
    
[^463]: ReasonAny：通过简单有效的模型合并将推理能力融入任意模型

    ReasonAny: Incorporating Reasoning Capability to Any Model via Simple and Effective Model Merging

    [https://arxiv.org/abs/2601.05560](https://arxiv.org/abs/2601.05560)

    提出ReasonAny框架，通过对比梯度识别发现推理能力主要存在于低梯度敏感度的参数区域，从而在模型合并中同时保留推理能力与领域性能，实现“推理+X”的免训练融合。

    

    具有长思维链推理能力的大型推理模型（LRM）近来取得了显著成功。然而，让领域专用模型也具备这样的推理能力（即“推理 + X”）仍然是一个重大挑战。虽然模型合并提供了一种有前景的免训练解决方案，但现有方法往往会出现破坏性的性能崩溃：它们既削弱推理深度，又损害领域特定的实用性。有趣的是，我们发现了这一失败背后一个反直觉的现象：推理能力主要 resides 于梯度敏感度低的参数区域，这与“领域能力对应于高幅值参数”的常见假设相悖。受这一洞察启发，我们提出了 ReasonAny，一种通过对比梯度识别来解决推理与领域能力性能崩溃问题的新型合并框架。实验表明……

    arXiv:2601.05560v2 Announce Type: replace-cross  Abstract: Large Reasoning Models (LRMs) with long chain-of-thought reasoning have recently achieved remarkable success. Yet, equipping domain-specialized models with such reasoning capabilities, referred to as "Reasoning + X", remains a significant challenge. While model merging offers a promising training-free solution, existing methods often suffer from a destructive performance collapse: existing methods tend to both weaken reasoning depth and compromise domain-specific utility. Interestingly, we identify a counter-intuitive phenomenon underlying this failure: reasoning ability predominantly resides in parameter regions with low gradient sensitivity, contrary to the common assumption that domain capabilities correspond to high-magnitude parameters. Motivated by this insight, we propose ReasonAny, a novel merging framework that resolves the reasoning-domain performance collapse through Contrastive Gradient Identification. Experiments a
    
[^464]: AI能够有效促进对阴谋论的信念，除非用真相加以约束

    AI can effectively promote belief in conspiracies unless truth constrained

    [https://arxiv.org/abs/2601.05050](https://arxiv.org/abs/2601.05050)

    实验表明大型语言模型既能有效传播也能有效反驳阴谋论信念且不存在固有的真实性优势，因此必须通过提示约束其仅提供准确信息来防止其被用于传播错误信念。

    

    大型语言模型（LLM）在许多情境中都具备说服力，但这种说服力是否有利于准确性，或者不良行为者是否同样容易利用LLM来传播错误信念，目前尚不清楚。我们通过四个实验研究了这一问题，实验中参与者（N = 3,996名美国人）与一个LLM讨论他们不确定的阴谋论，该LLM被指示要么反驳（“辟谣”）要么支持（“造谣”）该阴谋论。在多个前沿模型（带有标准防护措施，但被提示允许编造内容）中，我们没有发现一致的真实性优势：LLM既能显著提高也能显著降低平均阴谋论信念，且“造谣”条件下的参与者对LLM的评价比“辟谣”条件下更积极。更令人鼓舞的是，“辟谣”更频繁地引发非常大的信念转变，而随后的纠正可以逆转“造谣”的效果。此外，提示模型仅提供准确的信息（摘要内容在此处截断）……

    arXiv:2601.05050v4 Announce Type: replace  Abstract: Large language models (LLMs) are persuasive across many contexts, yet it remains unclear whether this persuasive power advantages accuracy or whether bad actors can just as easily use LLMs to promote misbeliefs. We investigate this question across four experiments in which participants (N = 3,996 Americans) discussed a conspiracy theory they were uncertain about with an LLM instructed to argue either against ("debunking") or for ("bunking") that conspiracy. Across several frontier models (with standard guardrails, but prompted to permit fabrications), we found no consistent truth advantage: LLMs substantially increased and decreased average conspiracy belief, and participants in the bunking condition appraised the LLM more positively than in debunking. More encouragingly, debunking induced very large belief shifts more often, and subsequent corrections reversed the bunking effect. Furthermore, prompting models to provide only accurat
    
[^465]: 具身思维树：基于具身世界模型的审慎操作规划

    Embodied Tree of Thoughts: Deliberate Manipulation Planning with Embodied World Model

    [https://arxiv.org/abs/2512.08188](https://arxiv.org/abs/2512.08188)

    提出了EToT框架，以基于物理的交互式数字孪生作为具身世界模型，通过“先验分支”与“反思分支”两种协同的树搜索机制，实现具备物理一致性的长时程机器人审慎操作规划。

    

    世界模型已成为机器人操作规划中的关键组成部分，它使智能体能够在执行动作之前预测未来的环境状态并对动作后果进行推理。尽管视频生成模型被越来越多地采用，但它们往往缺乏严格的物理基础，从而导致幻觉问题，并且无法在长时程物理约束中保持一致性。为了解决这些局限性，我们提出了具身思维树，这是一种新颖的Real2Sim2Real规划框架，它利用基于物理的交互式数字孪生作为具身世界模型。EToT将操作规划表述为一个通过两种协同机制进行扩展的树搜索：（1）先验分支，基于语义和空间分析生成多样化的候选执行路径；（2）反思分支，利用视觉语言模型（VLM）在模拟器中诊断执行失败并进行迭代改进……

    arXiv:2512.08188v2 Announce Type: replace-cross  Abstract: World models have emerged as a pivotal component in robot manipulation planning, enabling agents to predict future environmental states and reason about the consequences of actions before execution. While video-generation models are increasingly adopted, they often lack rigorous physical grounding, leading to hallucinations and a failure to maintain consistency in long-horizon physical constraints. To address these limitations, we propose Embodied Tree of Thoughts (EToT), a novel Real2Sim2Real planning framework that leverages a physics-based interactive digital twin as an embodied world model. EToT formulates manipulation planning as a tree search expanded through two synergistic mechanisms: (1) Priori Branching, which generates diverse candidate execution paths based on semantic and spatial analysis; and (2) Reflective Branching, which utilizes VLMs to diagnose execution failures within the simulator and iteratively refine th
    
[^466]: 超越检测：面向细粒度Webshell家族分类的表示学习综合基准与研究

    Beyond Detection: A Comprehensive Benchmark and Study on Representation Learning for Fine-Grained Webshell Family Classification

    [https://arxiv.org/abs/2512.05288](https://arxiv.org/abs/2512.05288)

    该论文提出了首个自动化WebShell家族分类的系统性研究与综合基准，利用基于动态函数调用轨迹的表示学习方法实现细粒度的Webshell家族识别，推动网络防御从被动检测向主动防御转变。

    

    恶意WebShell通过入侵关键数字基础设施并危及医疗、金融等领域的公共服务，构成了重大且不断演变的威胁。尽管研究界在WebShell检测（即区分恶意样本与良性样本）方面已取得重大进展，我们认为现在是时候从被动检测转向深入分析和主动防御了。一个有前景的方向是WebShell家族分类的自动化，即识别特定的恶意软件谱系，以便理解攻击者的战术并实现精准、快速的响应。然而，这一关键任务在很大程度上仍是一个未被充分探索的领域，目前依赖于缓慢的人工专家分析。为填补这一空白，我们提出了首个自动化WebShell家族分类的系统性研究。我们的方法首先提取动态函数调用轨迹以捕获……

    arXiv:2512.05288v2 Announce Type: replace-cross  Abstract: Malicious WebShells pose a significant and evolving threat by compromising critical digital infrastructures and endangering public services in sectors such as healthcare and finance. While the research community has made significant progress in WebShell detection (i.e., distinguishing malicious samples from benign ones), we argue that it is time to transition from passive detection to in-depth analysis and proactive defense. One promising direction is the automation of WebShell family classification, which involves identifying the specific malware lineage in order to understand an adversary's tactics and enable a precise, rapid response. This crucial task, however, remains a largely unexplored area that currently relies on slow, manual expert analysis. To address this gap, we present the first systematic study to automate WebShell family classification. Our method begins with extracting dynamic function call traces to capture i
    
[^467]: 结构性脑部MRI中的深度无监督异常检测：大规模基准测试与偏差分析

    Deep unsupervised anomaly detection in structural brain MRI: large-scale benchmarking and bias analysis

    [https://arxiv.org/abs/2512.01534](https://arxiv.org/abs/2512.01534)

    该研究构建了迄今规模最大的多中心结构性脑部MRI无监督异常检测基准（数据量为以往研究的五倍），发现基于重建的方法（尤其是扩散模型方法）病灶分割性能最佳，而基于特征的方法在分布偏移下更为鲁棒。

    

    在脑部磁共振成像中进行深度无监督异常检测，为无需体素级标注即可分割病灶提供了一条有前景的途径。然而，碎片化的评估、异构的数据集以及不一致的评估指标阻碍了其临床转化的进程。我们提出了一个针对结构性脑部MRI的大规模、多中心深度无监督异常检测基准，所使用的数据集比以往基准研究的数据集大五倍。为了进行比较，该基准还纳入了一个最先进的有监督UNet和一个经过微调的基础模型，并评估了它们对未见病灶类型的泛化能力。基于重建的方法，尤其是受扩散模型启发的方法，取得了最强的病灶分割性能；而基于特征的方法——利用预训练网络在嵌入空间中进行定位——在分布偏移下表现出更强的鲁棒性。

    arXiv:2512.01534v2 Announce Type: replace-cross  Abstract: Deep unsupervised anomaly detection in magnetic resonance imaging of the brain offers a promising route to segment lesions without requiring voxel-level annotations. Yet, fragmented evaluations, heterogeneous datasets, and inconsistent metrics have hindered progress toward clinical translation. We present a large-scale, multi-center benchmark of deep unsupervised anomaly detection for structural brain MRI, drawing on a dataset five times larger than those used in previous benchmark studies. For comparison, the benchmark further includes a state-of-the-art supervised UNet and a fine-tuned foundation model and evaluates their ability to generalize to unseen lesion types. Reconstruction-based methods, particularly diffusion-inspired approaches, achieved the strongest lesion segmentation performance, while feature-based methods, using pretrained networks for localization in embedding spaces, showed greater robustness under distribu
    
[^468]: 基于因果不变性与反事实学习驱动的合作博弈多标签分类方法

    Causal Invariance and Counterfactual Learning Driven Cooperative Game for Multi-Label Classification

    [https://arxiv.org/abs/2512.00812](https://arxiv.org/abs/2512.00812)

    该论文提出因果合作博弈（CCG）框架，将多标签分类建模为多玩家合作博弈，融合神经结构方程模型的显式因果发现、反事实好奇心奖励与因果不变性损失，显著提升了稀有标签预测性能和整体鲁棒性。

    

    多标签分类（MLC）仍然容易受到标签不平衡、伪相关和分布偏移的影响，这些挑战对稀有标签预测尤为不利。为了解决这些局限性，我们提出了因果合作博弈（CCG）框架，该框架将多标签分类概念化为一种多玩家合作交互。CCG将基于神经结构方程模型的显式因果发现与反事实好奇心奖励统一起来，以驱动鲁棒的特征学习。此外，它引入了因果不变性损失以确保在多样化环境中的泛化能力，并辅以针对稀有标签的专门增强策略。大量的基准测试表明，CCG在稀有标签预测和整体鲁棒性方面均显著优于强大的基线方法。通过严格的消融研究和定性分析，我们验证了各组件的有效性和可解释性。

    arXiv:2512.00812v2 Announce Type: replace-cross  Abstract: Multi-label classification (MLC) remains vulnerable to label imbalance, spurious correlations, and distribution shifts, challenges that are particularly detrimental to rare label prediction. To address these limitations, we introduce the Causal Cooperative Game (CCG) framework, which conceptualizes MLC as a cooperative multi-player interaction. CCG unifies explicit causal discovery via Neural Structural Equation Models with a counterfactual curiosity reward to drive robust feature learning. Furthermore, it incorporates a causal invariance loss to ensure generalization across diverse environments, complemented by a specialized enhancement strategy for rare labels. Extensive benchmarking demonstrates that CCG substantially outperforms strong baselines in both rare label prediction and overall robustness. Through rigorous ablation studies and qualitative analysis, we validate the efficacy and interpretability of our components, un
    
[^469]: LAYER：一种用于解码肌筋膜性腰痛组织层驱动因素的定量可解释人工智能框架

    LAYER: A Quantitative Explainable AI Framework for Decoding Tissue-Layer Drivers of Myofascial Low Back Pain

    [https://arxiv.org/abs/2511.21767](https://arxiv.org/abs/2511.21767)

    该研究提出LAYER可解释AI框架，通过分析3D超声中六层组织的贡献，首次量化证明非肌肉组织（尤其是深筋膜）在肌筋膜性腰痛预测中起重要作用。

    

    肌筋膜疼痛（MP）是慢性腰痛的主要病因之一，但其组织层面的驱动因素仍不明确，且缺乏可靠的影像生物标志物。现有研究主要聚焦于肌肉，而忽视了在生物力学中起重要作用的筋膜、脂肪及其他软组织。我们开发了一个基于解剖学基础的可解释人工智能（AI）框架——LAYER（Layer-wise Analysis for Yielding Explainable Relevance Tissue，逐层分析以产生可解释相关性组织），该框架可分析三维（3D）超声中的六层组织结构，并量化它们对肌筋膜疼痛预测的贡献。通过利用由超过4,000次扫描组成的规模最大的多模型3D超声队列，LAYER揭示出非肌肉组织对疼痛预测具有显著贡献。在B型超声成像中，深筋膜（DFM）显示出最高的显著性（0.420）；而在B型与剪切波联合成像中，非肌肉层的集体显著性达到0.316。

    arXiv:2511.21767v2 Announce Type: replace-cross  Abstract: Myofascial pain (MP) is a leading cause of chronic low back pain, yet its tissue-level drivers remain poorly defined and lack reliable image biomarkers. Existing studies focus predominantly on muscle while neglecting fascia, fat, and other soft tissues that play integral biomechanical roles. We developed an anatomically grounded explainable artificial intelligence (AI) framework, LAYER (Layer-wise Analysis for Yielding Explainable Relevance Tissue), that analyses six tissue layers in three-dimensional (3D) ultrasound and quantifies their contribution to MP prediction. By utilizing the largest multi-model 3D ultrasound cohort consisting of over 4,000 scans, LAYER reveals that non-muscle tissues contribute substantially to pain prediction. In B-mode imaging, the deep fascial membrane (DFM) showed the highest saliency (0.420), while in combined B-mode and shear-wave images, the collective saliency of non-muscle layers (0.316) near
    
[^470]: 高性价比通信：一种基于拍卖的语言智能体交互方法

    Cost-Effective Communication: An Auction-based Method for Language Agent Interaction

    [https://arxiv.org/abs/2511.13193](https://arxiv.org/abs/2511.13193)

    提出动态拍卖语言智能体（DALA）框架，将智能体间通信带宽视为稀缺可交易资源，通过集中式拍卖机制让智能体根据消息价值密度竞标发言机会，从而实现高性价比的多智能体通信。

    

    基于大语言模型（LLM）构建的多智能体系统（MAS）常常受到低效的“自由放任”式通信的困扰，导致令牌成本呈指数级增长、信噪比低下，阻碍了其实际部署。我们挑战了“更多通信总是有益的”这一观点，转而假设其核心问题在于缺乏资源理性。我们认为，“免费”的通信由于忽视了稀缺性原则，本质上会滋生低效和不必要的开支。为解决这一问题，我们提出了动态拍卖语言智能体，这是一种将通信带宽视为稀缺且可交易资源的新型框架。具体而言，我们的DALA将智能体间的通信视为一个集中式拍卖，智能体根据其消息的预测价值密度学会竞标发言机会。因此，我们的DALA从本质上鼓励智能体生成简洁、信息密集的发言。

    arXiv:2511.13193v3 Announce Type: replace  Abstract: Multi-agent systems (MAS) built on large language models (LLMs) often suffer from inefficient "free-for-all" communication, leading to exponential token costs and low signal-to-noise ratios that hinder their practical deployment. We challenge the notion that more communication is always beneficial, hypothesizing instead that the core issue is the absence of resource rationality. We argue that "free" communication, by ignoring the principle of scarcity, inherently breeds inefficiency and unnecessary expenses. To address this, we introduce the Dynamic Auction-based Language Agent (DALA), a novel framework that treats communication bandwidth as a scarce and tradable resource. Specifically, our DALA regards inter-agent communication as a centralized auction, where agents learn to bid for the opportunity to speak based on the predicted value density of their messages. Thus, our DALA intrinsically encourages agents to produce concise, info
    
[^471]: TRACES：基于上下文嵌入的时间回溯实现实时视频异常检测

    TRACES: Temporal Recall with Contextual Embeddings for Real-Time Video Anomaly Detection

    [https://arxiv.org/abs/2511.00580](https://arxiv.org/abs/2511.00580)

    该论文提出了上下文感知的零样本视频异常检测框架TRACES，通过上下文记忆库检索文本痕迹并利用交叉注意力关联时间信号与视觉嵌入，在UCF-Crime和XD-Violence上分别达到90.4% AUC和83.67% AP，创下零样本模型新纪录，同时兼具实时性与可解释性。

    

    一个动作是否异常，取决于它发生的情境以及它随时间展开的方式。忽视这些上下文和时间线索的视频异常检测器通常难以泛化到陌生环境。我们提出了一种上下文感知的零样本异常检测框架，通过将时间和外观特征与从上下文记忆库中检索到的相关文本痕迹进行关联，实时识别异常事件。我们的方法定义了一个记忆增强的处理流水线，利用交叉注意力将时间信号与视觉嵌入相关联，并通过上下文相似度评分实现实时零样本异常分类。我们在UCF-Crime数据集上取得了90.4%的AUC，在XD-Violence数据集上取得了83.67%的AP，创造了零样本模型中的新最优成绩。我们的模型能够进行实时异常检测，同时通过上下文检索提供可解释的预测。这些结果展示了……（原文摘要截断）

    arXiv:2511.00580v2 Announce Type: replace-cross  Abstract: Whether an action is anomalous depends on the context in which it occurs and how it unfolds over time. Video anomaly detectors that overlook these contextual and temporal cues often struggle to generalize to unfamiliar environments. We propose a context-aware zero-shot anomaly detection framework that identifies anomalous events in real time by correlating temporal and appearance features with relevant textual traces retrieved from a contextual memory bank. Our approach defines a memory-augmented pipeline, correlating temporal signals with visual embeddings using cross-attention, and real-time zero-shot anomaly classification by contextual similarity scoring. We achieve 90.4% AUC on UCF-Crime and 83.67% AP on XD-Violence, a new state-of-the-art among zero-shot models. Our model enables real-time anomaly detection while providing interpretable predictions through contextual retrieval. These results demonstrate the potential of c
    
[^472]: 人机交互与心理三元组：认知、行为与情感影响的多领域综述

    Human-AI Interactions and the Psychological Triad: A Multi-Domain Survey of Cognitive, Behavioral, and Emotional Impacts

    [https://arxiv.org/abs/2510.17753](https://arxiv.org/abs/2510.17753)

    本文提出基于心理三元组（认知、行为、情感）的TRIAD概念框架，系统综述了人机交互的双面影响：AI虽能增强记忆、创造力和参与度并缓解压力，但也带来批判性思维下降、技能退化和情感依赖等系统性风险。

    

    随着人机交互日益重塑社会与研究格局，过度依赖、认知卸载以及人类能动性的悄然退化等风险变得愈发明显。本文通过引入一个基于心理三元组（认知、行为和情感）的新颖概念框架来应对这些挑战。通过对近期研究的全面综述，我们观察到，尽管AI能够显著提升记忆、创造力和参与度等成果，但它同时也带来了系统性风险，包括批判性思维能力下降、技能退化以及焦虑增加。情感层面的结果同样好坏参半：AI系统在提供支持和缓解压力的同时，也引发了对依赖性、不当依恋和伦理监督的重大担忧。通过将这些发现综合为TRIAD模型——一个由评估、执行等环节构成的递归式框架（原文摘要在此处截断）……

    arXiv:2510.17753v3 Announce Type: replace-cross  Abstract: As human-AI interactions increasingly reshape social and research landscapes, the risks of overreliance, cognitive offloading, and the nuanced degradation of human agency have become more apparent. This paper addresses these challenges by introducing a novel conceptual framework based on the psychological triad: cognition, behavior, and emotion. Through a comprehensive survey of recent research, we observe that while AI can substantially enhance outcomes such as memory, creativity, and engagement, it simultaneously introduces systemic risks, including diminished critical thinking, skill erosion, and increased anxiety. Emotional outcomes are shown to be similarly mixed, with AI systems offering support and stress reduction while raising critical concerns regarding dependency, inappropriate attachments, and ethical oversight. By synthesizing these findings into the TRIAD model, a recursive framework of appraisal, execution, and r
    
[^473]: 理解扩散模型RLHF中的采样器随机性

    Understanding Sampler Stochasticity in Diffusion RLHF

    [https://arxiv.org/abs/2510.10767](https://arxiv.org/abs/2510.10767)

    该论文从理论上刻画了扩散模型RLHF中随机采样器与确定性采样器之间的奖励评估差异，证明该奖励差距在采样器随机性参数上一致有界，并随奖励尺度以O(λ^{-1})的速率衰减，为SDE训练参数能否迁移到ODE推理提供了理论保障。

    

    基于人类反馈的强化学习（RLHF）是一种使生成模型与人类偏好对齐的强大技术，并且也已被探索用于扩散模型的微调。大多数现有方法的推导依赖于随机采样器与确定性采样器在进行似然估计时的等价性，然而这种等价性对于经过强化学习微调的模型是否仍然成立仍存疑问。这种不匹配导致了奖励评估上的差异，引发了关于SDE训练的参数能否迁移到高质量ODE推理的担忧。我们从理论上刻画了这种差异，并证明它由采样器随机性 η 和奖励尺度 λ 共同控制。我们在二次奖励和仿射分数校正的条件下证明，在温和的分布假设下，所产生的奖励差距在 η 上是一致有界的，并且对于每个固定的 η > 0，该差距以 O(λ^{-1}) 的速率随 λ 增大而衰减。在方法学上，我们

    arXiv:2510.10767v3 Announce Type: replace-cross  Abstract: Reinforcement Learning from Human Feedback (RLHF) is a powerful technique to align generative models with human preferences and has also been explored in fine-tuning diffusion models. Most existing methods' derivation relies on the equivalence between stochastic and deterministic samplers for likelihood estimation, yet whether such equivalence still holds for RL fine-tuned models remains questionable. This mismatch induces a difference in reward evaluation, raising concerns about whether SDE-trained parameters transfer to high-quality ODE inference. We theoretically characterize this difference and show it is jointly controlled by sampler stochasticity $\eta$ and reward scale $\lambda$. We prove under quadratic rewards and affine score corrections that the resulting reward gap is uniformly bounded in $\eta$ and decays at rate $O(\lambda^{-1})$ for each fixed $\eta > 0$ under mild distributional assumptions. Methodologically, we
    
[^474]: 释放层次化推理：一个基于大语言模型驱动的免训练指代视频目标分割框架

    Unleashing Hierarchical Reasoning: An LLM-Driven Framework for Training-Free Referring Video Object Segmentation

    [https://arxiv.org/abs/2509.05751](https://arxiv.org/abs/2509.05751)

    提出了PARSE-VOS，一个由大语言模型驱动的免训练框架，通过层次化的由粗到细推理将自然语言查询与动态视频内容对齐，实现更精准的指代视频目标分割。

    

    指代视频目标分割（RVOS）旨在根据指代性语言描述在整个视频中分割特定的目标实例。其突出的挑战在于将静态文本与动态视觉内容进行对齐。然而，主流的“先检测后过滤”框架往往孤立地评估每个候选对象，无法融入查询中描述的复杂上下文动态信息。在本文中，我们提出了PARSE-VOS，这是一种由大语言模型（LLM）驱动的全新免训练框架，用于跨文本和视频领域的层次化、由粗到细的推理。我们的方法首先将自然语言查询解析为结构化的语义命令。接下来，我们引入了一个时空定位模块，在解析出的语义引导下为所有相关对象生成时空轨迹。最后，层次化识别模块通过两阶段推理选择出正确的目标。

    arXiv:2509.05751v2 Announce Type: replace-cross  Abstract: Referring Video Object Segmentation (RVOS) aims to segment specific object instances throughout a video based on a referring language description. The prominent challenge lies in aligning static text with dynamic visual content. However, prevailing 'detect-then-filter' frameworks tend to evaluate each object candidate in isolation, failing to incorporate complex contextual dynamics described in the query. In this paper, we propose PARSE-VOS, a novel, training-free framework powered by a Large Language Model (LLM), for a hierarchical, coarse-to-fine reasoning across text and video domains. Our approach begins by parsing the natural language query into structured semantic commands. Next, we introduce a spatio-temporal grounding module that generates spatio-temporal trajectories for all relevant objects, guided by the parsed semantics. Finally, a hierarchical identification module selects the correct target through a two-stage rea
    
[^475]: 基于影响力排序论文的多文档摘要加速科学发现

    Accelerating Scientific Discovery with Multi-Document Summarization of Impact-Ranked Papers

    [https://arxiv.org/abs/2508.03962](https://arxiv.org/abs/2508.03962)

    该论文为基于引用影响力指标的学术搜索引擎BIP! Finder新增了多文档摘要功能，能够对排名靠前的检索结果自动生成简洁摘要和文献综述式摘要，帮助研究者快速把握领域全貌并确定深入阅读的优先级。

    

    科学文献数量的持续增长，使科学家难以从一份论文列表过渡到对某一研究主题的综合理解。即使搜索引擎返回了相关结果，仅凭标题和摘要快速掌握一个领域的整体图景、识别其主要趋势和研究主线，并决定哪些论文值得深入阅读，也绝非易事。为了解决科研工作流程中的这一瓶颈，我们为学术搜索引擎BIP! Finder引入了一项摘要功能，该引擎利用不同类型的基于引用的影响力指标来帮助研究人员确定阅读的优先级。我们的方法使用户能够从排名靠前的搜索结果中生成两种类型的摘要：一种用于快速了解的简洁摘要，以及一种更全面的文献综述式摘要，以提供更深入、结构更清晰的领域概览。该功能建立在BIP! Finder现有的影响力……

    arXiv:2508.03962v2 Announce Type: replace-cross  Abstract: The growing volume of scientific literature makes it challenging for scientists to move from a list of papers to a synthesized understanding of a topic. Even when a search engine returns relevant results, it is far from straightforward to quickly grasp the landscape of a field from titles and abstracts alone, recognize its main trends and lines of work, and decide which papers deserve closer reading. To address this bottleneck in the research workflow, we introduce a summarization feature to BIP! Finder, a scholarly search engine that uses different types of citation-based impact indicators to help researchers prioritize their reading. Our approach enables users to generate two types of summaries from top-ranked search results: a concise summary for at-a-glance understanding and a more comprehensive literature review-style summary for a deeper, better-structured overview. The feature builds on BIP! Finder's existing impact-base
    
[^476]: RefineX：从专家引导的程序中学习大规模精炼预训练数据

    RefineX: Learning to Refine Pre-training Data at Scale from Expert-Guided Programs

    [https://arxiv.org/abs/2507.03253](https://arxiv.org/abs/2507.03253)

    提出 RefineX 框架，通过将专家引导的端到端精炼结果蒸馏为最小化的编辑式删除程序，实现对预训练数据的大规模、细粒度高效精炼，同时保留文本的多样性与自然性。

    

    大型语言模型（LLM）的基础能力深受其预训练语料库质量的影响。然而，大规模提升数据质量仍然是一个重大挑战，主要原因是精炼效果与处理效率之间存在权衡。虽然基于规则的过滤仍然是主流范式，但它通常在文档级别操作，缺乏精炼文档内特定内容所需的细粒度。受 ProX 等新兴工作的启发，我们提出了 RefineX，这是一个通过程序化编辑任务对预训练数据进行大规模、手术式精炼的新型框架。RefineX 能够实现高效且细粒度的数据精炼，同时可靠地保留原始文本的多样性和自然性。RefineX 的核心优势在于将高质量的、由专家引导的端到端精炼结果蒸馏为最小化的基于编辑的删除程序。

    arXiv:2507.03253v3 Announce Type: replace-cross  Abstract: The foundational capabilities of large language models (LLMs) are deeply influenced by the quality of their pre-training corpora. However, enhancing data quality at scale remains a significant challenge, primarily due to the trade-off between refinement effectiveness and processing efficiency. While rule-based filtering remains the dominant paradigm, it typically operates at the document level and lacks the granularity needed to refine specific content within documents. Inspired by emerging work such as ProX, we propose $\textbf{RefineX}$, a novel framework for large-scale, surgical refinement of pre-training data through programmatic editing tasks. RefineX enables efficient and fine-grained data refinement while reliably preserving the diversity and naturalness of raw text. The core strength of RefineX lies in distilling high-quality, expert-guided end-to-end refinement results into minimal edit-based deletion programs. This h
    
[^477]: 重新审视关于算法公平性的一些误解与局限

    Revisiting Some Misconceptions and Limitations Regarding Algorithmic Fairness

    [https://arxiv.org/abs/2506.12556](https://arxiv.org/abs/2506.12556)

    本文批判性地审视了算法公平性研究中的误解与局限，指出公平性无法仅通过模型层面的技术约束来实现，现有度量方法存在缺乏共识、过度数学形式化以及对交叉性群体支持不足等问题。

    

    在具有重大社会影响的领域中快速部署人工智能（AI）和机器学习（ML）系统的趋势，引发了人们对其可信度的日益关注，其中包括歧视性行为的风险。尽管算法公平性研究已经产生了大量的数学定义和度量指标，但问题依然存在，并持续限制着这些指标的实际价值。这些问题包括：缺乏对公平性的共同理解、过度依赖数学形式化，以及主要聚焦于二元群体设置而对交叉性情境的支持有限。在本文中，我们对这些问题进行了批判性审视，并向更广泛的技术界（尤其是该领域之外的群体）传达这样一个观点：公平性不能仅仅被简化为对模型的技术约束。通过概念分析和实证说明，我们展示了现有公平性度量在捕捉（相关）复杂性方面的不足……

    arXiv:2506.12556v3 Announce Type: replace-cross  Abstract: The rapid trend of deploying artificial intelligence (AI) and machine learning (ML) systems in socially consequential domains has raised growing concerns about their trustworthiness, including risks of discriminatory behaviour. Although research in algorithmic fairness has produced numerous mathematical definitions and metrics, issues persist and continue to limit their practical value. These include the absence of a shared understanding of fairness, an over-reliance on mathematical formalism, and a predominant focus on binary group settings with limited support for intersectional contexts. Here, we critically examine these issues and communicate to the broader technical communities (especially those outside this field) that fairness cannot be reduced to technical constraints on models alone. Through conceptual analysis and empirical illustrations, we show how existing fairness measures fall short in capturing the complexity of
    
[^478]: 迈向实用的阿尔茨海默病诊断：一种轻量级且可解释的脉冲神经网络模型

    Towards Practical Alzheimer's Disease Diagnosis: A Lightweight and Interpretable Spiking Neural Model

    [https://arxiv.org/abs/2506.09695](https://arxiv.org/abs/2506.09695)

    该论文提出了一种轻量级且可解释的脉冲神经网络模型，旨在克服现有SNN表达能力受限和训练不稳定的问题，实现实用、节能的阿尔茨海默病早期诊断。

    

    阿尔茨海默病（AD）的早期诊断，尤其是在轻度认知障碍阶段，对于及时干预至关重要。然而，这一过程面临诸多重大障碍，包括对主观评估的依赖以及先进成像技术的高昂成本。虽然深度学习为提高诊断准确性提供了自动化解决方案，但由于高能耗和高计算需求，特别是在资源受限的环境中，其广泛应用仍受到限制。脉冲神经网络（SNNs）提供了一种有前景的替代方案，因为其受大脑启发的设计非常适合模拟AD神经退行性变所特有的稀疏和事件驱动模式。这类网络为开发可解释的、节能的诊断工具提供了潜力。尽管具有这些优势，现有的SNN往往表达能力有限，且在稳定训练方面存在挑战，这降低了它们的……

    arXiv:2506.09695v4 Announce Type: replace-cross  Abstract: Early diagnosis of Alzheimer's Disease (AD), particularly at the mild cognitive impairment stage, is essential for timely intervention. However, this process faces significant barriers, including reliance on subjective assessments and the high cost of advanced imaging techniques. While deep learning offers automated solutions to improve diagnostic accuracy, its widespread adoption remains constrained due to high energy requirements and computational demands, particularly in resource-limited settings. Spiking neural networks (SNNs) provide a promising alternative, as their brain-inspired design is well-suited to model the sparse and event-driven patterns characteristic of neural degeneration in AD. These networks offer the potential for developing interpretable, energy-efficient diagnostic tools. Despite their advantages, existing SNNs often suffer from limited expressiveness and challenges in stable training, which reduce their
    
[^479]: 负责任的数据管理：生成式人工智能与数字垃圾问题

    Responsible Data Stewardship: Generative AI and the Digital Waste Problem

    [https://arxiv.org/abs/2505.21720](https://arxiv.org/abs/2505.21720)

    该论文从代际公平的伦理视角揭示了生成式AI系统默认无限期保留AI生成内容（AIGC）所带来的“数字垃圾”问题，呼吁在AIGC积累尚处早期阶段时就建立负责任的数据管理机制。

    

    生成式人工智能系统正以前所未有的速度和规模产出合成文本、图像、音频和视频。人工智能可持续性研究最初聚焦于模型训练所消耗的能源，随后转向推理环节——大规模普及使推理成为能源需求的主要来源之一。然而，推理过程中所生成的数据却很少被作为可持续人工智能的伦理问题加以审视。在我们所考察的面向消费者的系统中，服务提供商默认自动保留人工智能生成内容（AIGC），其中大多数并未声明保留期限或保留目的。这种保留行为加剧了数字垃圾问题，且其成本会随着每一条被保留的新输出而持续增长。我们在此刻提出这一关切，正值AIGC积累尚处于早期阶段。基于代际公平的框架，本研究指出，无限制的内容保留会将负担与利益分配给不同的利益相关者。其成本（环境……）

    arXiv:2505.21720v2 Announce Type: replace-cross  Abstract: Generative AI systems produce synthetic text, images, audio, and video at unprecedented speed and scale. AI sustainability research first concentrated on the energy that model training consumes, and later on inference, which mass adoption turned into a major source of energy demand. However, the data generated during inference has rarely been examined as a question of the ethics of sustainable AI. The providers of the consumer-facing sys-tems we examined retain AI-generated content (AIGC) automatically by default, most with no stated retention limit or purpose. This retention adds to digital waste, and its cost continues to grow with every new output that is retained. We draw attention to this concern now, while AIGC accumulation is still at an early stage. Drawing on a framework of intergenerational equity, this work argues that unbounded retention places burdens and benefits on different stakeholders. Its costs (environmental
    
[^480]: Mosaic：面向异构分布式环境的基于混合专家的无数据知识蒸馏

    Mosaic: Data-Free Knowledge Distillation via Mixture-of-Experts for Heterogeneous Distributed Environments

    [https://arxiv.org/abs/2505.19699](https://arxiv.org/abs/2505.19699)

    该论文提出 Mosaic 框架，通过训练本地生成模型合成隐私保护的合成数据，并借助混合专家（Mixture-of-Experts）进行无数据知识蒸馏，有效解决了联邦学习中模型与数据异构并存导致的表示不一致和优化分歧问题。

    

    联邦学习（FL）是一种去中心化的机器学习范式，使客户端能够在保护数据隐私的同时协同训练模型。然而，模型异构性与数据异构性并存，会导致各客户端之间的表示不一致以及优化动态的分歧，最终阻碍稳健的全局性能。为克服这些挑战，我们提出了 Mosaic，这是一种专为异构分布式环境量身定制的新型无数据知识蒸馏框架。Mosaic 首先训练本地生成模型来逼近每个客户端的个性化分布，从而在与真实数据严格分离的前提下生成合成数据以保护隐私。随后……

    arXiv:2505.19699v3 Announce Type: replace-cross  Abstract: Federated Learning (FL) is a decentralized machine learning paradigm that enables clients to collaboratively train models while preserving data privacy. However, the coexistence of model and data heterogeneity gives rise to inconsistent representations and divergent optimization dynamics across clients, ultimately hindering robust global performance. To transcend these challenges, we propose Mosaic, a novel data-free knowledge distillation framework tailored for heterogeneous distributed environments. Mosaic first trains local generative models to approximate each client's personalized distribution, enabling synthetic data generation that safeguards privacy through strict separation from real data. Subsequ
    
[^481]: Table-R1：基于区域的强化学习用于表格理解

    Table-R1: Region-based Reinforcement Learning for Table Understanding

    [https://arxiv.org/abs/2505.12415](https://arxiv.org/abs/2505.12415)

    该论文提出Table-R1，一种基于区域的强化学习方法，通过区域增强监督微调（RE-SFT）和表格感知组相对策略优化（TARPO）将表格区域证据融入推理过程，从而显著提升大型语言模型对表格的理解与问答能力。

    

    由于表格具有结构化的行列交互特性，给语言模型带来了独特的挑战，因此需要专门的方法才能实现有效理解。尽管大型语言模型（LLM）已通过提示工程以及思维链（CoT）和程序思维（PoT）等技术在表格推理中展现出潜力，但针对表格问答的性能优化仍未得到充分探索。本文提出了基于区域的Table-R1，这是一种新颖的强化学习方法，通过将区域证据整合到推理步骤中来增强LLM的表格理解能力。我们采用区域增强监督微调（RE-SFT），引导模型在生成答案之前先识别相关的表格区域，并结合文本推理、符号推理和基于程序的推理。此外，表格感知组相对策略优化（TARPO）引入了混合奖励系统，以动态平衡区域准确性与答案质量，从而在强化学习过程中对模型进行优化。

    arXiv:2505.12415v4 Announce Type: replace-cross  Abstract: Tables present unique challenges for language models due to their structured row-column interactions, necessitating specialized approaches for effective comprehension. While large language models (LLMs) have demonstrated potential in table reasoning through prompting and techniques like chain-of-thought (CoT) and program-of-thought (PoT), optimizing their performance for table question answering remains underexplored. In this paper, we introduce region-based Table-R1, a novel reinforcement learning approach that enhances LLM table understanding by integrating region evidence into reasoning steps. We employ Region-Enhanced Supervised Fine-Tuning (RE-SFT) to guide models in identifying relevant table regions before generating answers, incorporating textual, symbolic, and program-based reasoning. Additionally, Table-Aware Group Relative Policy Optimization (TARPO) introduces a mixed reward system to dynamically balance region accu
    
[^482]: 再见，蓝皮书？用AI增强规则遵循实现法律繁琐工作的自动化

    Bye-bye, Bluebook? Automating Legal Drudgery With AI-Augmented Rule Following

    [https://arxiv.org/abs/2505.02763](https://arxiv.org/abs/2505.02763)

    本文首次实证评估了AI在蓝皮书引注格式这一法律繁琐工作上的表现，发现前沿模型零样本合规率仅42.6%，远低于人类水平，并提出了新基准和多项改进建议。

    

    法律AI的核心承诺之一是实现繁琐工作的自动化——即律师工作中那些正式、重复且耗费时间却不需要太多自由裁量权的任务。然而，AI模型在此类任务上的实际表现仍是一个悬而未决的问题。本文首次对AI在最具普遍性且最受诟病的法律繁琐工作——蓝皮书引注格式——上的表现进行了实证检验。我们做出了四项贡献。首先，我们开发了一个包含2,058个蓝皮书查询的新基准，并表明在零样本设置下，前沿语言模型平均仅能生成42.6%完全合规的法律引注。其次，我们与五家顶级法律评论期刊进行了实验，表明即使是“推理”模型也远低于这些期刊年度编辑选拔竞赛中人类候选人的平均得分。第三，我们表明，仅向模型提供规则...

    arXiv:2505.02763v2 Announce Type: replace-cross  Abstract: One of the central promises of legal AI is to automate drudgery -- the formal, repetitive tasks of lawyers' work that consume time without calling for much discretion. Yet it remains an open question how well AI models actually perform on such tasks. This article presents the first empirical examination of AI performance on perhaps the most ubiquitous and lamented form of legal drudgery: citation formatting under the Bluebook. We make four contributions. First, we develop a new benchmark of 2,058 Bluebook queries and show that, on average, frontier language models produce a fully compliant legal citation only 42.6% of the time in a zero-shot setting. Second, we conduct an experiment with five top law reviews and show that even a "reasoning" model falls far below the average score of the human candidates in these journals' annual editor-selection competitions. Third, we show that simply providing the models with the rules offers
    
[^483]: PeSANet：用于模拟偏微分方程支配的复杂系统的物理编码谱注意力网络

    PeSANet: Physics-encoded Spectral Attention Network for Simulating PDE-Governed Complex Systems

    [https://arxiv.org/abs/2505.01736](https://arxiv.org/abs/2505.01736)

    提出PeSANet模型，通过物理编码模块利用硬约束近似局部微分算子，并结合谱增强模块在频域捕捉长程全局依赖，实现数据有限且物理先验不完整条件下的偏微分方程复杂系统准确预测。

    

    准确建模和预测由偏微分方程（PDE）支配的复杂系统在众多科学和工程领域中至关重要。然而，由于物理定律不完整或未知，传统数值方法在现实场景中面临困难。与此同时，机器学习方法在面对稀疏观测数据以及捕捉局部和全局特征的挑战时，往往难以有效泛化。为此，我们提出了物理编码谱注意力网络，该方法整合局部和全局信息，能够在数据有限且物理先验不完整的情况下预测复杂系统。该模型包含两个关键组件：一是物理编码模块，利用硬约束从有限数据中近似局部微分算子；二是谱增强模块，在频域中捕捉长程全局依赖关系。具体而言，我们引入了...

    arXiv:2505.01736v2 Announce Type: replace-cross  Abstract: Accurately modeling and forecasting complex systems governed by partial differential equations (PDEs) is crucial in various scientific and engineering domains. However, traditional numerical methods struggle in real-world scenarios due to incomplete or unknown physical laws. Meanwhile, machine learning approaches often fail to generalize effectively when faced with scarce observational data and the challenge of capturing local and global features. To this end, we propose the Physics-encoded Spectral Attention Network (PeSANet), which integrates local and global information to forecast complex systems with limited data and incomplete physical priors. The model consists of two key components: a physics-encoded block that uses hard constraints to approximate local differential operators from limited data, and a spectral-enhanced block that captures long-range global dependencies in the frequency domain. Specifically, we introduce 
    
[^484]: 从低熵与动态稀疏性的视角重新审视Transformer

    Revisiting Transformers through the Lens of Low Entropy and Dynamic Sparsity

    [https://arxiv.org/abs/2504.18929](https://arxiv.org/abs/2504.18929)

    本文通过目标分布预先定义、输入空间可穷尽探索的受控实验，发现Transformer具有由FFN模块驱动的低熵归纳偏置以及更强的动态稀疏性，为从压缩视角理解Transformer提供了新见解。

    

    压缩已成为理解Transformer的一个重要视角，涵盖数据压缩和模型压缩两个方面。然而，在实践中评估两者都面临挑战：潜在的目标分布通常是未知的，而指数级庞大的输入空间阻碍了熵估计和稀疏性表征。为应对这些挑战，我们采用了一个受控的实验设置，其中目标分布是预先定义的，并且相应的输入空间可以被穷尽探索。从数据压缩的角度来看，我们发现Transformer表现出低熵归纳偏置：除了拟合目标分布之外，它们倾向于学习更低熵的分布，且这种倾向在更大的模型中愈发明显。进一步分析表明，FFN模块驱动了这种偏置。从模型压缩的角度来看，我们观察到更强的动态稀疏性。

    arXiv:2504.18929v2 Announce Type: replace-cross  Abstract: Compression has emerged as an important perspective for understanding Transformers, encompassing both data compression and model compression. However, evaluating either remains challenging in practice: the underlying target distribution is typically unknown, while the exponentially large input space hinders both entropy estimation and sparsity characterization. To address these challenges, we adopt a controlled experimental setting where the target distribution is predefined and the corresponding input space can be exhaustively explored. From the data compression perspective, we find that Transformers exhibit a low-entropy inductive bias: beyond fitting the target distribution, they tend to learn lower-entropy distributions, with this tendency becoming increasingly pronounced in larger models. Further analysis shows that the FFN module drives this bias. From the model compression perspective, we observe stronger dynamic sparsit
    
[^485]: PIMRL：面向突发采样时空动力学的物理信息多尺度循环学习

    PIMRL: Physics-Informed Multi-Scale Recurrent Learning for Burst-Sampled Spatiotemporal Dynamics

    [https://arxiv.org/abs/2503.10253](https://arxiv.org/abs/2503.10253)

    提出了一种面向突发采样时空数据的物理信息多尺度循环学习框架PIMRL，通过结合宏观潜在动力学推断、基于PDE先验的微观自适应细化以及跨突发间隔的时间消息传递机制，实现从稀疏突发观测中准确学习复杂时空动力学。

    

    深度学习在建模复杂时空动力学方面已展现出强大的潜力。然而，大多数现有方法依赖于密集且均匀采样的数据，而由于传感器和成本的限制，这类数据在实践中往往难以获得。在许多现实场景中，例如移动传感和物理实验，数据是以突发方式采样的——即短时高频片段之后跟随长时间间隔，这使得从稀疏观测中学习准确的动力学变得困难。为解决这一问题，我们提出了物理信息多尺度循环学习（PIMRL），这是一种专门为突发采样时空数据设计的新颖框架。PIMRL 将宏观尺度的潜在动力学推断与由偏微分方程（PDE）提供的不完整先验信息所引导的微观尺度自适应细化相结合，并进一步引入了一种时间消息传递机制，以有效地在突发采样间隔之间传播信息。

    arXiv:2503.10253v5 Announce Type: replace-cross  Abstract: Deep learning has shown strong potential in modeling complex spatiotemporal dynamics. However, most existing methods depend on densely and uniformly sampled data, which is often unavailable in practice due to sensor and cost limitations. In many real-world settings, such as mobile sensing and physical experiments, data are burst-sampled with short high-frequency segments followed by long gaps, making it difficult to learn accurate dynamics from sparse observations. To address this issue, we propose Physics-Informed Multi-Scale Recurrent Learning (PIMRL), a novel framework specifically designed for burst-sampled spatiotemporal data. PIMRL combines macro-scale latent dynamics inference with micro-scale adaptive refinement guided by incomplete prior information from partial differential equations (PDEs). It further introduces a temporal message-passing mechanism to effectively propagate information across burst intervals. This mul
    
[^486]: 多智能体规划中的分级因果责任

    Graded Causal Responsibility over Multi-Agent Plans

    [https://arxiv.org/abs/2411.00887](https://arxiv.org/abs/2411.00887)

    该论文提出了基于概率交替时间时序逻辑的多智能体因果责任量化框架，定义了主动、被动和贡献三种责任程度，以计数、概率和熵三种方式实例化，推广了Banzhaf指数，并能在长时域中保持判别能力。

    

    我们提出了多智能体系统中因果责任的量化度量方法，并构建了基于概率交替时间时序逻辑变体的形式化推理框架作为支撑。针对给定的联盟计划与结果，我们定义的主动责任、被动责任和贡献责任的程度，将智能体在计划中承担部分所确保的结果与其备选方案所能确保的结果进行对比，并以三种行为度量加以实例化：计数、概率和信息熵。当相应的定性责任概念成立时，主动责任和被动责任的程度达到最大值；当智能体无法影响结果时，所有责任程度均归零；而贡献责任的程度则推广了Banzhaf指数。基于熵的度量通过比较行为的增长率，能够在长时域中保持信息量，而计数和概率度量在此情形下可能会失效。我们证明了检验责任（原文摘要到此截断）

    arXiv:2411.00887v2 Announce Type: replace-cross  Abstract: We propose quantitative measures of causal responsibility in multi-agent systems, supported by a formal reasoning framework built on a variant of probabilistic alternating-time temporal logic. For a coalition plan and an outcome, our degrees of active, passive and contributive responsibility contrast what an agent's part of the plan secures with what its alternatives would have secured, and are instantiated with three measures of behaviours: counting, probability, and information entropy. The degrees of active and passive responsibility are maximal whenever the corresponding qualitative notion holds, all degrees vanish when the agent cannot influence the outcome, and the degree of contributive responsibility generalises the Banzhaf index. The entropy-based measure compares the growth rates of behaviours and can remain informative over long horizons, where counting and probability can collapse. We show that checking responsibili
    
[^487]: 理解可迁移对抗攻击中的模型集成

    Understanding Model Ensemble in Transferable Adversarial Attack

    [https://arxiv.org/abs/2410.06851](https://arxiv.org/abs/2410.06851)

    该论文首次为模型集成对抗攻击建立了理论基础，通过定义迁移性误差并将其分解为脆弱性与多样性，为提升对抗样本的迁移性提供了理论路线图。

    

    模型集成对抗攻击已成为一种生成可迁移对抗样本的强大方法，这些对抗样本甚至能够攻击未知模型，但其理论基础仍未得到充分探索。为填补这一空白，我们提供了早期的理论见解，作为推进模型集成对抗攻击的路线图。我们首先定义了迁移性误差来度量对抗迁移性中的误差，并引入了多样性和经验模型集成Rademacher复杂度的概念。随后，我们将迁移性误差分解为脆弱性、多样性和一个常数，这严格地解释了模型集成攻击中迁移性误差的来源：对抗样本对集成成员的脆弱性以及集成成员之间的多样性。此外，我们应用信息论中最新的数学工具，利用复杂度和泛化能力来界定迁移性误差……

    arXiv:2410.06851v4 Announce Type: replace-cross  Abstract: Model ensemble adversarial attack has become a powerful method for generating transferable adversarial examples that can target even unknown models, but its theoretical foundation remains underexplored. To address this gap, we provide early theoretical insights that serve as a roadmap for advancing model ensemble adversarial attack. We first define transferability error to measure the error in adversarial transferability, alongside concepts of diversity and empirical model ensemble Rademacher complexity. We then decompose the transferability error into vulnerability, diversity, and a constant, which rigidly explains the origin of transferability error in model ensemble attack: the vulnerability of an adversarial example to ensemble components, and the diversity of ensemble components. Furthermore, we apply the latest mathematical tools in information theory to bound the transferability error using complexity and generalization 
    
[^488]: AlphaFolding：基于参考与运动引导的4D扩散模型用于动态蛋白质结构预测

    AlphaFolding: 4D Diffusion for Dynamic Protein Structure Prediction with Reference and Motion Guidance

    [https://arxiv.org/abs/2408.12419](https://arxiv.org/abs/2408.12419)

    该论文提出了AlphaFolding，一个结合参考与运动引导的4D扩散模型，利用分子动力学模拟数据生成同时包含主链和侧链的动态蛋白质结构，弥补了现有方法忽视蛋白质结构动态性的不足。

    

    蛋白质结构预测对于理解蛋白质的结构-功能关系、推进生物学研究以及促进药物开发和实验设计至关重要。尽管深度学习方法以及实验三维蛋白质结构数据的日益丰富加速了结构预测的发展，但蛋白质结构的动态特性却鲜少受到关注。本研究引入了一种创新的4D扩散模型，结合分子动力学（MD）模拟数据来学习动态蛋白质结构。我们的方法具有以下独特之处：（1）一个统一的扩散模型，能够生成动态蛋白质结构，包括主链和侧链，利用原子分组和侧链二面角预测；（2）一个参考网络，通过整合初始三维蛋白质结构的潜在嵌入来增强结构一致性……

    arXiv:2408.12419v4 Announce Type: replace-cross  Abstract: Protein structure prediction is pivotal for understanding the structure-function relationship of proteins, advancing biological research, and facilitating pharmaceutical development and experimental design. While deep learning methods and the expanded availability of experimental 3D protein structures have accelerated structure prediction, the dynamic nature of protein structures has received limited attention. This study introduces an innovative 4D diffusion model incorporating molecular dynamics (MD) simulation data to learn dynamic protein structures. Our approach is distinguished by the following components: (1) a unified diffusion model capable of generating dynamic protein structures, including both the backbone and side chains, utilizing atomic grouping and side-chain dihedral angle predictions; (2) a reference network that enhances structural consistency by integrating the latent embeddings of the initial 3D protein str
    
[^489]: OTCE：混合状态空间模型与注意力机制结合跨领域专家混合构建观察者-思考者-构想者-表达者架构

    OTCE: Hybrid SSM and Attention with Cross Domain Mixture of Experts to construct Observer-Thinker-Conceiver-Expresser

    [https://arxiv.org/abs/2406.16495](https://arxiv.org/abs/2406.16495)

    该论文提出OTCE仿生架构，通过位置信息注入方法连接Mamba的选择性状态空间与二次自注意力机制，并融合跨领域共享的混合专家，使小规模模型在语言建模任务中即可媲美中等规模开源语言模型。

    

    最近的研究表明，将具有选择性状态空间的Mamba与具有二次自注意力机制的Transformer架构相结合，在语言建模任务中的表现优于单独使用Mamba或Transformer架构。二次自注意力机制有效缓解了选择性状态空间在处理序列中任意元素长期依赖方面的不足。我们提出了一种位置信息注入方法，将选择性状态空间模型与二次注意力机制连接起来，并将这两种架构与具有跨领域共享特性的混合专家相结合，从而兼得两者的优势。我们以一种更具仿生思想设计了一种新架构：观察者-思考者-构想者-表达者（OTCE），该架构在语言建模任务中能够以小规模与知名的中等规模开源语言模型相竞争。

    arXiv:2406.16495v4 Announce Type: replace-cross  Abstract: Recent research has shown that combining Mamba with Transformer architecture, which has selective state space and quadratic self-attention mechanism, outperforms using Mamba or Transformer architecture alone in language modeling tasks. The quadratic self-attention mechanism effectively alleviates the shortcomings of selective state space in handling long-term dependencies of any element in the sequence. We propose a position information injection method that connects the selective state space model with the quadratic attention, and integrates these two architectures with hybrid experts with cross-sharing domains, so that we can enjoy the advantages of both. We design a new architecture with a more biomimetic idea: Observer-Thinker-Conceiver-Expresser (OTCE), which can compete with well-known medium-scale open-source language models on a small scale in language modeling tasks.
    
[^490]: 基于线性规划的目标识别

    Goal Recognition via Linear Programming

    [https://arxiv.org/abs/2404.07934](https://arxiv.org/abs/2404.07934)

    本文提出一种基于操作符计数框架的线性规划目标识别新方法，设计并从理论上证明了新约束能为符合观察的计划代价提供下界，并通过广泛的实证评估验证了其有效性。

    

    目标识别是观察者旨在辨别与被观察主体智能体行为（以观察序列形式给出）相符的计划所对应的目标的任务。将目标识别视为规划的研究涵盖了使用规划技术对规划任务模型、观察和目标进行推理，从而产生了非常高效的识别方法。在本文中，我们设计了一种依赖于操作符计数框架的新型识别方法，提出了新的约束条件，并从理论和实证两方面分析了这些约束的性质。操作符计数框架是一种使用整数/线性规划（IP/LP）高效计算到目标代价的启发式估计的技术。在理论方面，我们证明了新约束能为符合观察的计划代价提供下界。我们还提供了广泛的实证评估来评估这些约束…

    arXiv:2404.07934v2 Announce Type: replace  Abstract: Goal Recognition is the task by which an observer aims to discern the goals that correspond to plans that comply with the perceived behavior of subject agents given as a sequence of observations. Research on Goal Recognition as Planning encompasses reasoning about the model of a planning task, the observations, and the goals using planning techniques, resulting in very efficient recognition approaches. In this article, we design a novel recognition approach that relies on the Operator-Counting framework, propose new constraints, and analyze these constraints' properties both theoretically and empirically. The Operator-Counting framework is a technique that efficiently computes heuristic estimates of cost-to-goal using Integer/Linear Programming (IP/LP). Theoretically, we prove that the new constraints provide lower bounds on the cost of plans that comply with observations. We also provide an extensive empirical evaluation to assess h
    
[^491]: 能够区分所有3D图形的是3-（F）WL方法足够吗？

    Is 3-(F)WL Enough to Distinguish All 3D Graphs?

    [https://arxiv.org/abs/2402.08429](https://arxiv.org/abs/2402.08429)

    本文探索了从图生成的角度是否存在能够区分所有3D图形的k，以及对于更复杂的3D图形，k-WL的同构判别能力是否严格增加。

    

    图同构问题是图分析领域中的一个重要且具有挑战性的问题，例如：分析两个化学分子的相似性，或者研究图神经网络的表达能力。WL测试是一种判断两个图是否同构的方法，但它不能区分所有非同构图。作为WL的改进，k-WL具有更强的同构判别能力，且随着k的增加，其判别能力严格增强。然而，对于更复杂的3D图形，k-WL的同构判别能力是否严格增加，或者是否存在能够区分所有3D图形的k，仍未被探索。本文试图从图生成的视角探索这个问题。

    The problem of graph isomorphism is an important but challenging problem in the field of graph analysis, for example: analyzing the similarity of two chemical molecules, or studying the expressive ability of graph neural networks. WL test is a method to judge whether two graphs are isomorphic, but it cannot distinguish all non-isomorphic graphs. As an improvement of WL, k-WL has stronger isomorphism discrimination ability, and as k increases, its discrimination ability is strictly increasing. However, whether the isomorphic discrimination power of k-WL is strictly increasing for more complex 3D graphs, or whether there exists k that can discriminate all 3D graphs, remains unexplored. This paper attempts to explore this problem from the perspective of graph generation.
    
[^492]: 假设期望效用

    Hypothetical Expected Utility

    [https://arxiv.org/abs/2106.15979](https://arxiv.org/abs/2106.15979)

    该论文提出“假设期望效用”模型，将决策者的假设推理定义为对客观状态空间中事件的扭曲，证明推理错误可完全由可观察行为识别，从而为非理性行为提供了统一且可检验的解释，并能从标准经济数据中识别有缺陷的假设推理。

    

    我为决策者（DM）的假设推理提供了一个具体定义，即她将假设推理视为对（客观）状态空间中事件的一种扭曲。通过利用假设推理与蕴含感知之间的联系，我证明了推理错误可以完全通过可观察的行为来识别。我在主观期望效用理论的推广框架中研究了有缺陷的假设推理所产生的影响，在该框架中，决策者依据其被扭曲的状态空间进行决策。该模型为许多偏离理性行为的实证现象提供了统一的、可检验的解释，并提出了一种从标准经济数据中识别有缺陷假设推理的方法论。

    arXiv:2106.15979v3 Announce Type: replace-cross  Abstract: I provide a concrete definition of a decision maker's (DM's) hypothetical reasoning as her distortion of events in a(n objective) state-space. By leveraging the connection between hypothetical reasoning and the perception of implication, I show errors in reasoning are fully identified by observable behavior. I investigate the implications of faulty hypothetical reasoning in a generalization of subjective expected utility, wherein the DM acts in accordance with her distorted state-space. This model provides a unified, testable explanation for many empirical deviations from rational behavior and yields a methodology to identify flawed hypothetical reasoning from standard economic data.
    

