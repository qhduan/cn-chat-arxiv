# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [Bridging Perceptual and Analytic Dynamics via Function Alignment](https://arxiv.org/abs/2612.47187) | 提出双向函数对齐方法，在保留感知动力学与解析动力学各自预测函数的结构和归纳偏置差异的前提下，实现跨表示的信息共享。 |
| [^2] | [Selection Regret: Validating Automatic Evaluators for Robot Policies](https://arxiv.org/abs/2612.47170) | 该论文提出“选择遗憾”这一决策级审计方法，直接衡量自动评估器所选机器人策略相比人类参考下最佳策略的损失及其不确定性，揭示了传统排名相关性验证无法反映错误选择代价的局限。 |
| [^3] | [WoRV-0: Native Robot Control with Memory and Reasoning from Simulated Demonstrations](https://arxiv.org/abs/2612.47164) | 提出了9B参数的WoRV-0模型，仅用401个GPU小时在26K条模拟演示上训练，通过记忆、推理和文本化动作表示在RoboMME上达到93.1%成功率，大幅超越现有开源机器人控制VLM。 |
| [^4] | [Federated Multimodal Learning for Multilabel Thoracic Disease Classification with LLaVA-Med](https://arxiv.org/abs/2612.47157) | 该论文提出了一个结合LLaVA-Med医学视觉-语言模型的联邦多模态学习框架，在保护患者隐私的前提下利用胸片、放射报告和患者元数据对14种胸部疾病进行多标签分类，并证明联合视觉-语言表示在七种联邦聚合策略下均优于单模态编码器基线。 |
| [^5] | [Trojan Workers in Decentralized LLM Inference](https://arxiv.org/abs/2612.47153) | 该论文提出一种隐蔽的“木马工作节点”防御策略：防御者以蜜罐身份加入去中心化LLM推理集群并托管单一内部层，仅凭该层隐藏状态预测下一个token，并在正常运行的方向与幅度范围内微扰激活值，从而躲避点对点激活监视器并悄悄破坏蠕虫生成的漏洞利用代码。 |
| [^6] | [PixelWorld: Physically Consistent Video Generation with Pixel Programming](https://arxiv.org/abs/2612.47147) | PixelWorld提出了一种免训练的像素编程框架，让LLM直接编写并执行Python代码来计算场景物理动力学并输出RGB帧，无需物理引擎、3D渲染器或扩散模型，在9个基准测试中实现了超越扩散和混合基线的物理一致视频生成。 |
| [^7] | [Grounding Video Understanding in 4D Motion Evidence](https://arxiv.org/abs/2612.47136) | 该论文提出一个无需训练的框架，通过查询定位、物体初始化点跟踪和相机运动分析，从冻结的4D感知模型中构建以查询为基础的运动证据，为视觉-语言模型提供显式的运动推理依据。 |
| [^8] | [Stochastic Geometric-Based Modeling for Partial Offloading Task Computing in Edge-AI Systems](https://arxiv.org/abs/2612.47113) | 该论文提出了一种基于随机几何的边缘AI系统部分任务卸载协作框架，通过联合优化模型训练与资源分配并惩罚过时冗余数据来增强对非独立同分布数据的鲁棒性，采用投影梯度下降方法高效求解NP难问题，最终实现接近纯边缘计算性能的0.042秒均衡延迟。 |
| [^9] | [Widening Mathematics: On the Two Foci of Mathematics in the Age of AI](https://arxiv.org/abs/2612.47111) | 本文提出将数学视为具有“生产”与“理解”两个焦点的椭圆，指出AI生成证明正使这两个焦点发生分离，从而引发对“数学是什么”这一根本问题的反思。 |
| [^10] | [EchoCUA: Accelerating Computer-Use Agents with Lossless Speculation on Tokens and Screenshots](https://arxiv.org/abs/2612.47105) | EchoCUA通过复用先前响应进行Token级推测解码，并将动作后的界面等待时间转化为对候选屏幕截图的推测性提前推理，实现了对计算机使用智能体的无损加速。 |
| [^11] | [Synthetic Corpus Callosum: Generative Affine Relays Beyond Plato's Key and the Rank of the World Conjecture](https://arxiv.org/abs/2612.47086) | 该论文提出“合成胼胝体”生成式仿射缝合方法，仅用一个静态仿射映射即可在不更新任何骨干网络的前提下，桥接不同家族、分词器、注意力架构与规模（最高31B）的冻结语言模型，并实现接近原生的自主推理生成能力。 |
| [^12] | [Rethinking Evaluation Awareness in LLMs: What are we Measuring?](https://arxiv.org/abs/2612.47083) | 当前的评估意识基准可能测量的只是基准自身的表面对比特征（如提示语域差异），而非模型中真实存在且可共享的评估意识现象。 |
| [^13] | [Discovering Efficient Formulas from Code World Models](https://arxiv.org/abs/2612.47064) | 该论文提出一种自主神经符号智能体，能够从开源的可执行世界建模代码中挖掘物理模拟循环并自动发现闭式解析公式，从而替代高成本的数值循环计算，降低算术开销并消除离散化伪影。 |
| [^14] | [DyBenchEval: A Comprehensive Evaluation Suite for Measuring LLM-as-Dynamic-Benchmarker](https://arxiv.org/abs/2612.47046) | 该论文提出DyBenchEval综合评估套件，通过涵盖4个领域7个任务的种子数据集、交叉数据填充增强方法以及多维度自动化评估指标，为大语言模型作为动态评测基准的能力衡量建立了统一范式。 |
| [^15] | [TickSSM 4: Bounded-Drive Oscillatory State Space Models for Full Limit Order Book Microstructure Forecasting](https://arxiv.org/abs/2612.47039) | TickSSM 4 是一个仅 17.9 万至 143 万参数、恒定 O(1) 状态的 L2+成交模型家族，通过有界驱动振荡 ZOH 模块等四个组件实现完整限价订单簿微观结构的多时间跨度预测，并可证明地保证未见资产上的有界状态稳定性，同时获得 21 至 52 倍的内核加速。 |
| [^16] | [When Is Branching Structure Learnable? Detection and Assignment Thresholds from Sparse Longitudinal Data](https://arxiv.org/abs/2612.47037) | 该论文证明了在已知进程时间的稀疏纵向数据下，分支结构学习的可学习性由信噪比 $\beta^2=\delta^2R/\sigma^2$ 决定，并首次给出了分支检测、大多数单元分配和全部单元分配这三个任务各自不同的样本量阈值。 |
| [^17] | [On JEPA Isotropy](https://arxiv.org/abs/2612.47036) | 该论文将线性JEPA表述为降秩回归问题，提出“预测各向同性”这一新条件，证明JEPA在平坦预测谱下即可达到最优而无需各向同性嵌入，并通过正则化器改进了现有JEPA设计、降低测试风险与泛化差距。 |
| [^18] | [Bounded Visual-Token Memory for Streaming VLMs: Structural Priors, Granularity, and Readout Dilution](https://arxiv.org/abs/2612.47016) | 该论文提出SEU-Mem——一个在严格双预算约束（≤2 MiB持久内存、≤512标记读出）下运行的流式VLM视觉标记内存框架，并通过超过28万次评估提炼出关于结构先验、时空粒度与读出稀释的三条经验规律。 |
| [^19] | [Russian and Brazilian draughts are solved](https://arxiv.org/abs/2612.47009) | 本文通过计算机搜索、可验证证书和Lean形式化验证，首次证明俄罗斯跳棋和巴西跳棋从起始局面出发均为平局，任何一方都无法强制获胜。 |
| [^20] | [MemResidue: Measuring Risk Propagation in Evolving Agent Memory](https://arxiv.org/abs/2612.47006) | 该论文提出 MemResidue 测试，首次系统量化了智能体持久记忆中的“记忆残留”现象——即使当前任务结果安全，与来源相关的风险仍会随记忆更新跨任务传播，且保留记忆载体会使下一代残留显著增加。 |
| [^21] | [Neurodegenerative Medication Recommendation via Knowledge-Guided Stepwise Optimization](https://arxiv.org/abs/2612.46991) | 该论文提出知识引导的强化学习框架SCORE及Stepwise GRPO算法，通过将疾病特异性医学知识融入显式处方编辑与逐步信用分配，实现神经退行性疾病患者用药方案的动态修订，在三个公开数据集上超越了18个基线方法。 |
| [^22] | [Hidden in the Picture: Can Agents Secretly Communicate Through Images?](https://arxiv.org/abs/2612.46990) | 本研究首次系统评估了基于视觉语言模型的智能体能否在无预先约定编码方案的情况下通过图像进行秘密通信，发现最强接收方能恢复54.5%的自由编码隐藏消息，证明智能体间通过图像实现隐秘通信是可行的。 |
| [^23] | [Self-improving AI successfully performs spine interventions](https://arxiv.org/abs/2612.46970) | 该研究提出了一种无需依赖人类示范数据的自改进智能体AI系统，它通过从公开多模态资料制定策略、在物理仿真中试验并根据经验轨迹自我优化，实现了从仿真到现实的无缝迁移，在离体人体标本上完全自主地完成了三种脊柱穿刺介入手术。 |
| [^24] | [InStep: Inline Non-intrusive Step Token for Error Prediction](https://arxiv.org/abs/2612.46940) | InStep 是一种仅含 0.31M 可训练参数的轻量级探针，通过在每步插入两个训练标记，使冻结的大模型在生成推理步骤的同时即时判断步骤正误，性能超越了参数量是其 26 倍的探针和过程奖励模型。 |
| [^25] | [Neural Network Programming Across Architectures and Modalities](https://arxiv.org/abs/2612.46933) | 该方法通过无监督概念发现与非配对语义对齐技术，使人类能够理解、提取并调用训练好的神经网络内部的高级功能，在机器人任务中无需参数更新即以94%的成功率完成了训练中未见过的复合任务。 |
| [^26] | [Think Long, Read Once: Reasoning Models Still Pay for the Size of Their Input](https://arxiv.org/abs/2612.46915) | 论文发现推理模型因预填充后冻结键值缓存、只读一次输入而受大量干扰信息的累积背景稀释影响，并提出仅刷新思维过程中被提及的极少数行的键值，即可在零缓存增长下修复86.6%的多跳推理误读。 |
| [^27] | [MnemBound: Fragment-Faithful, Event-False Recall in Multi-Tenant Agent Memory](https://arxiv.org/abs/2612.46914) | 论文揭示了多租户智能体记忆中的一种新型安全隐患——“片段忠实、事件虚假回忆”，即每个检索片段都合法可溯源但组合成的事件可能跨越机密边界虚构事实，并提出边界完整性基准MnemBound，实验表明边界保持式检索可有效消除此类边界无效回忆。 |
| [^28] | [RoboX: Scaffolding End-to-End Training for Robot Manipulation Agents](https://arxiv.org/abs/2612.46910) | 本文提出RoboX，一个专为端到端强化学习设计的机器人操作脚手架，通过将感知到动作的全部决策保留在单个可训练的视觉-语言模型中，并结合闭环规划、批量几何工具和反馈驱动的技能，有效改善了强化学习的冷启动与回合采样效率。 |
| [^29] | [Emergence of Consciousness Traits in a SLM](https://arxiv.org/abs/2612.46902) | 一个小型语言模型在没有任何意识相关教导或奖励的情况下，仅通过学习预测模拟世界，就自发涌现出访问、自我建模、元认知和整合四种意识特质的能力形式。 |
| [^30] | [Safe in Words, Not in Deeds: Measuring the Stated-to-Enacted Safety Gap in Agentic Systems](https://arxiv.org/abs/2612.46899) | 提出SESA测试来量化智能体口头声称的安全立场与其实际工具执行行为之间的差距，在356个可执行案例和12个模型的评估中发现60.8%存在安全差距，表明仅靠结果安全无法全面衡量模型的安全性。 |
| [^31] | [How Much of the Night Do You Need? Task-Specific Temporal Budgeting for Polysomnography Prediction with Foundation Models](https://arxiv.org/abs/2612.46860) | 该研究系统量化了深度学习在多导睡眠图各类预测任务中所需的时间上下文长度，发现性能随上下文长度呈幂律缩放，据此区分出需要长上下文敏感的任务与可用短上下文加推理时聚合恢复性能的任务，从而实现任务特定的计算预算分配。 |
| [^32] | [Does Difficulty Survive Rewording? Formulation Sensitivity of LLM Difficulty Representations](https://arxiv.org/abs/2612.46852) | 研究发现大语言模型的难度表征在语义等价的改写表述下依然可解码，但并非表述不变，表明其对问题的措辞方式存在敏感性。 |
| [^33] | [Political Cycles in AI Safety Research](https://arxiv.org/abs/2612.46833) | 该研究利用2025年1月美国政策变动作为自然实验，基于37万余篇arXiv论文首次实证揭示了政治周期会显著降低AI安全研究在整体AI研究中的占比。 |
| [^34] | [TopoBound: From Pixel Proximity to Path Topology for Vision-Language Reasoning on Dense Maps](https://arxiv.org/abs/2612.46826) | 该论文提出TopoBound框架，针对密集城市地图视觉语言推理中像素邻近与路径拓扑错位的问题，通过拓扑软掩码感知编码和拓扑有界的强化学习反馈机制，改进连通性感知与路线规划训练。 |
| [^35] | [Synapo: Contrastive Character Learning for Image-Based Phylogenetic Inference](https://arxiv.org/abs/2612.46814) | 本文提出Synapo——一种带拓扑对比损失的系统发育玻尔兹曼机，通过学习具有软状态分配的离散视觉性状，将连续视觉特征与最大似然法的离散状态模型连接起来，从而改进了基于图像的系统发育推断。 |
| [^36] | [Tropical Cyclone Recurving Detection Using Deep Learning](https://arxiv.org/abs/2612.46806) | 本研究提出一种基于深度学习的时序异常检测框架，利用气旋中心红外卫星图像和预训练 ResNet50 特征学习正常参考表示，通过异常分数自动识别热带气旋的转向（路径折向）事件。 |
| [^37] | [Discovering explicit mechanics formulations with agentic AI](https://arxiv.org/abs/2612.46805) | 该研究证明AI智能体能够自主开展受控数值实验并进行数学推导，在八个不同的力学问题上独立发现显式数学公式，其精度大幅超越经典近似方法，并媲美甚至超越近期的专门方法与基于仿真的方法。 |
| [^38] | [Understanding and Predicting Majority Voting Scaling Dynamics: A Probabilistic Perspective](https://arxiv.org/abs/2612.46804) | 本文提出统一的概率框架，系统解释并预测了多数投票扩展中配置最优性随预算变化以及准确率非单调下降等反直觉现象。 |
| [^39] | [DuoRUA: Full-Duplex Human-Robot Interaction While Acting](https://arxiv.org/abs/2612.46803) | 提出全双工机器人操作智能体 DuoRUA：它在步骤一经确定便立即播报计划、边说话边移动边聆听用户反馈，并只修改回应所指的那一步，使首次选择出错后的按时成功率从 44.0% 提升到 67.8%，效果接近拥有完美听觉。 |
| [^40] | [AoG: Uncertainty-Guided Adaptive Reasoning over Knowledge Graphs](https://arxiv.org/abs/2612.46789) | 提出了免训练的知识图谱推理智能体AoG，利用不确定性自适应分配探索力度并切换关系探索策略，同时通过重试范围内的精确遍历排除机制复用执行反馈，避免重复已验证的失败，从而在有限动作预算下提升推理效率。 |
| [^41] | [Step-Opt++: Evolutionary Data Synthesis and Solver-Verified Learning for LLM-Based Optimization Modeling](https://arxiv.org/abs/2612.46786) | Step-Opt++通过进化式数据合成生成包含复杂逻辑耦合、混合整数变量和非线性项的训练数据，并采用基于求解器验证的强化学习，仅从经过验证的经验中学习，从而提升大语言模型在复杂优化建模任务上的可靠性与正确性。 |
| [^42] | [REDKNOT-MLA: Cross-Prefix Deep-State Reuse for Multi-Agent Systems on DeepSeek-V4.1-Flash](https://arxiv.org/abs/2612.46785) | REDKNOT-MLA提出了一种非侵入式的跨前缀深层状态复用运行时，通过识别并复用多智能体DAG工作流中不同角色提示词背后共享的文件、工具输出和检索文档状态，在DeepSeek-V4.1-Flash上实现了不损失精度的超低成本多智能体推理。 |
| [^43] | [Keep What You Know, Fix As You Go: Evolving Vision-Language-Action Models Beyond Demonstrations](https://arxiv.org/abs/2612.46774) | 该论文提出SOLVER框架，使视觉-语言-动作模型能够仅凭二值结果奖励实现递归自我改进，通过发散分割、能力门控速度锚定和多锚点巩固三大机制，有效避免了传统自我训练范式中的性能退化与技能遗忘问题。 |
| [^44] | [A Deep Dive into Privileged Critics for Agentic RL](https://arxiv.org/abs/2612.46772) | 该论文系统研究了将训练环境中已有的评估标准作为特权输入提供给 PPO 评论家，能否提升大语言模型智能体在长时程强化学习任务中的策略性能与样本效率。 |
| [^45] | [Large language models reflect clinical relatedness and social stigma, not patient-perceived illness control](https://arxiv.org/abs/2612.46770) | 该研究通过疾病相似性判断任务发现，十种大型语言模型在角色提示下能有效捕捉疾病间的临床相关性和社会污名，但无法反映患者自身感知的疾病体验与控制感。 |
| [^46] | [When Actions Matter: Causal Affordances for Long-Horizon Credit Assignment in World Models](https://arxiv.org/abs/2612.46760) | WHAM通过在学习到的世界模型中沿Pearl因果层级识别决策关键瓶颈状态并围绕其组织经验回放与想象，实现了长时程任务中跨越数百步的因果信用分配，在Crafter基准上大幅超越现有最先进方法（钻石收集率从0.3%提升至12.2%）。 |
| [^47] | [A Comparative Study of Recommendation Algorithms for E-commerce Under Data Sparsity](https://arxiv.org/abs/2612.46741) | 该论文在受控数据稀疏条件下，对七种主流推荐算法在电商隐式反馈 Top-K 排序任务中的表现进行了系统性基准测试，揭示了不同算法家族对数据稀疏性的鲁棒性差异。 |
| [^48] | [MAS-World: Benchmarking Long-Horizon Multi-Agent Systems in a Shared Game World](https://arxiv.org/abs/2612.46738) | 该论文提出了 MAS-World，一个基于共享 Minecraft 世界的长程多智能体协作建造基准，包含 71 个蓝图任务，并通过方块命中率与视野命中率等指标，结合执行轨迹分析，来揭示分工协作何时真正提升多智能体系统的表现。 |
| [^49] | [FlipBack: Self-Cued Back-and-Forth Reading for Long-Context Understanding](https://arxiv.org/abs/2612.46736) | FlipBack 是一种无需训练的长上下文理解方法，让模型反复自述所需信息，并利用检索头在自述时的注意力翻回原文逐字重读相关段落，在六个长上下文基准上将 Qwen3-4B 和 Qwen3-8B 的平均准确率分别提升 40% 和 43%，且耗时仅为直接回答的 1.67 倍。 |
| [^50] | [The Surface-Similarity Bias in Mind and Machine: A Two-Stage Test of Analogical Retrieval in Criminal Intelligence Reports](https://arxiv.org/abs/2612.46721) | 研究发现嵌入检索会延续人类的表面相似性偏差、在检索阶段遗漏基于作案手法的结构匹配项，而采用本地大语言模型对候选案例重排序的两阶段流水线能将大部分结构匹配项提升至分析师可见的顶部排位，但一旦在检索阶段丢失的类比则无法在后续挽回。 |
| [^51] | [The Canonical Subspace Hypothesis: A Persistent Low-Rank Geometry for LLM Generation](https://arxiv.org/abs/2612.46713) | 该论文提出“规范子空间假说”，通过谱分析框架发现，尽管词表规模超过十万，大语言模型的下一词元预测几何实际上是持续存在的低秩结构——几乎所有依赖上下文的预测变化都仅由少数占主导地位的词元规范模式所捕获。 |
| [^52] | [Tell Only What You Know: An Empirical Study of How Coding-Agent Harnesses Report Interrupted Tool Calls](https://arxiv.org/abs/2612.46686) | 该研究提出编码智能体执行框架应在历史中保留所有已启动的工具调用并如实报告已知信息（不多不少）的原则，并通过HarnessCheck自动化测试平台发现15个主流框架在226个测试场景中有144个违反该原则，最常见问题是夸大其已知信息。 |
| [^53] | [Structural-Content Decoupled Graph Neural Network for Efficient Web Agent World Modeling](https://arxiv.org/abs/2612.46670) | 本文提出一种结构-内容解耦的轻量级图神经网络，将网页世界建模重新表述为节点级DOM变异预测，通过并行的非自回归预测避免了LLM自回归生成带来的高延迟，实现了高效的网络智能体世界建模。 |
| [^54] | [OmniTree: Overcoming Cross-Motion Optimization Conflicts in Humanoid Motion Tracking via Conflict-Driven Expert Tree](https://arxiv.org/abs/2612.46645) | OmniTree提出一种师生框架，通过冲突探针估计运动间的优化冲突并递归构建专家树来划分冲突运动，再将专家知识经课程学习蒸馏到单一可部署策略中，从而解决人形机器人全身运动跟踪中的跨运动优化冲突问题。 |
| [^55] | [Draft Sparse Attention for Parallel Speculative Decoding](https://arxiv.org/abs/2612.46644) | DSparse提出一种目标对齐的稀疏注意力机制，通过重建目标模型已计算的注意力权重来选取最相关上下文进行并行草稿生成，在降低草稿延迟和KV缓存传输开销的同时避免了滑动窗口注意力丢失长距离信息的问题。 |
| [^56] | [VividWorld: Agentic Generation of Explorable and Dynamic 3D Worlds](https://arxiv.org/abs/2612.46643) | 提出了VividWorld多智能体框架，利用显式3D表示和智能体自动操作3D工具，从单个文本提示生成具有长期时空一致性的可自由探索动态3D世界。 |
| [^57] | [From Queries to Missions: Learning When and What to Assess in Disaster Agents](https://arxiv.org/abs/2612.46636) | 该论文提出任务驱动的灾害评估新范式并发布首个基准MiDA-Bench，用于评估灾害智能体在没有明确任务请求时自主判断何时启动以及进行何种灾害评估的能力，实验显示现有模型在这一上游能力上仍存在巨大差距。 |
| [^58] | [Content and context in a computational model of cortical hierarchy](https://arxiv.org/abs/2612.46620) | 该论文提出一个皮层层级计算模型，其中微柱在识别与预测中将内容与情境结合，并通过情境依赖的连接跨层级传输信息，使一个区域中的情境在上一层成为待解释的模式，从而解释了内部组织相似的皮层区域为何能执行不同的计算。 |
| [^59] | [PhotonBench: One LLM Call Is Worth a Thousand Simulations in Photonic Design](https://arxiv.org/abs/2612.46612) | 提出PhotonBench基准（64个硅光子设计任务），证明在优化搜索前仅调用一次大语言模型来获取设计、参数范围和检查裕量建议，其对光子设计优化器的提升效果超过将仿真预算提高十倍。 |
| [^60] | [TACTdiff: Type-Aware Conditional Temporal Diffusion for Synthetic Clinical Data](https://arxiv.org/abs/2612.46607) | TACTdiff是一种通过专用类型输出头解码变量、保持时间一致性并支持群体条件生成的潜在扩散模型，在临床数据合成中实现了最优保真度和隐私保护，同时能提升少数群体的预测效用并缓解数据偏差。 |
| [^61] | [Derivation-SQL: A Cost-Effective Graph-Based Framework for Text-to-SQL](https://arxiv.org/abs/2612.46600) | 该论文提出Derivation-SQL框架，通过构建SQL派生图和对应的嵌入网络，直接从自然语言问题中检索结构相关的少样本示例，避免了额外生成SQL的开销，实现了低成本的Text-to-SQL。 |
| [^62] | [Beyond SDK Upgrades: Migration Responses and Protocol Support in the MCP Ecosystem](https://arxiv.org/abs/2612.46586) | 该研究挖掘了32,939个GitHub仓库以分析MCP协议v2 SDK发布后的迁移响应，发现升级信号并不等于真实迁移——至少8.6%的TypeScript v2服务器仍仅支持遗留协议，且添加兼容性修复的仓库采用v2信号的比例与对照组相近。 |
| [^63] | [RegICL: In-Context Robot Learning with Region-Level Retrieval](https://arxiv.org/abs/2612.46574) | RegICL通过将目标边界框以框感知检索和文本框两种方式融入检索增强的视觉-语言-动作策略，显著提升了机器人在含干扰物的杂乱场景中对正确物体操作的成功率。 |
| [^64] | [DrugArc: Evaluating AI Agents from Scientific Investigation to Drug Development Decisions](https://arxiv.org/abs/2612.46573) | DrugArc是一个包含191个肿瘤学药物研发任务的新型基准，用于评估AI智能体从科学证据获取到药物研发决策的能力，结果显示当前顶尖模型的任务成功率仅为18.5%，表明AI在药物研发决策方面仍有巨大改进空间。 |
| [^65] | [Look Twice: Extending the Reach of Compact Detection Transformers](https://arxiv.org/abs/2612.46568) | 该论文揭示了紧凑检测Transformer精度损失的根源在于查询视野受限，并提出LookTwice方法——利用冻结骨干网络对图像进行一次高分辨率二次编码，通过第一遍检测所选择的窗口读取，并改进查询参考框，从而显著恢复紧凑检测器的性能。 |
| [^66] | [Non-Orthogonal Binary Hypercube Quantization for Discrete Visual Tokenization](https://arxiv.org/abs/2612.46560) | 该论文提出非正交二元超立方体量化方法，利用紧凑生成器在无正交性约束和球面归一化的条件下合成各向异性码字，突破了现有无查找量化器对码本几何结构的限制，实现了内存紧凑与码本表达能力的平衡。 |
| [^67] | [Multi-step Critic Learning with Density Ratio Based Off-Policy Correction and OOD Action Handling for Offline RL](https://arxiv.org/abs/2612.46539) | 该论文提出Q-trace算法，通过条件密度比估计器实现多步策略外校正并识别分布外动作，使离线强化学习获得比传统一步时序差分方法更准确的多步价值估计。 |
| [^68] | [Merging Optical Networking Specialist and Data-Driven Knowledge via Neuro-Symbolic AI](https://arxiv.org/abs/2612.46532) | 该论文提出神经符号人工智能方法，将光网络专家知识与监测数据相融合，在保持QoT估计精度的同时，将资源分配查询错误降低2.7至6.9倍并改善调制格式决策。 |
| [^69] | [When Mismatches Overlap: Concurrent Verification for Speculative Decoding](https://arxiv.org/abs/2612.46503) | 提出PEND并发验证器，为投机解码中同时待决的多个不匹配分别维护独立的验证状态并共享后续目标预测，从而突破仅处理最早不匹配的局限、提升草稿重用率。 |
| [^70] | [A Self-Learning Logical World Model for Hyperspectral Image Analysis: System Design and Initial Results](https://arxiv.org/abs/2612.46500) | 该论文提出一种面向高光谱图像分析的自学习逻辑世界模型，通过视觉-语言模型生成场景图并转化为带概率的命题，结合土地覆盖本体、一阶规则、马尔可夫逻辑网络与区域级贝叶斯记忆，以增量回答封闭式选择题的方式维护显式、可修订的场景状态，从而应对高光谱数据稀缺、标注昂贵、逐场景建模代价高的问题。 |
| [^71] | [Large Language Measurement: Stability and Validity in LLM-Assisted Text Coding](https://arxiv.org/abs/2612.46497) | 该研究表明，LLM文本编码中跨运行、跨模型的一致性虽有助于筛选需要人工复核的标签，但对新数据集编码准确性的预测能力有限，且语料库与文档之间的差异对编码准确性的影响远大于模型选择之间的差异。 |
| [^72] | [CASS: Critical-Path-Aware Scheduling for Self-Speculative Decoding in Looped Language Models](https://arxiv.org/abs/2612.46493) | CASS 提出了一种面向循环语言模型自推测解码的关键路径感知在线调度框架，通过跨调用的可逆子树暂停保留缓存状态，并在单次调用内将候选与因果前提祖先捆绑、最大化关键路径替代收益，从而在不浪费被拒绝分支计算的前提下降低每步 GPU 延迟。 |
| [^73] | [When the Gate Does Not Gate: Bounded Memory Injection with Normalized Direction for Vision-Language-Action Models](https://arxiv.org/abs/2612.46477) | 提出BIND-VLA方法，通过将记忆更新的方向与幅值解耦（对投影进行正交化、对注入幅值进行归一化约束），解决了VLA模型中门控与记忆投影因尺度耦合而退化、导致记忆注入强度失控的问题。 |
| [^74] | [Bio-MATR: Rhythm-Aware Spectral Encoding and Sensitivity-Guided Reconstruction for EEG Representation Learning](https://arxiv.org/abs/2612.46472) | Bio-MATR框架通过非对称架构将节律感知的频谱编码与辅助时序重建相耦合，并引入敏感性引导的时频一致性目标，从而实现对脑电信号时间形态与频谱结构的双重表征学习。 |
| [^75] | [Agentic IoT Benchmarking Through End-to-End Evaluation of Small-Large Model Collaboration](https://arxiv.org/abs/2612.46468) | 本文提出了一个针对物联网上小型-大型语言模型协作智能体的端到端基准评估框架，将协作智能体形式化为路由式多层级决策过程，并建立了跨设备、网络、边缘、云四层分解延迟、能耗、通信与成本的指标体系及“四维十族”分类法。 |
| [^76] | [Obstacle Shape Optimization with Differentiable Voronoi Mesher](https://arxiv.org/abs/2612.46453) | 该论文提出了一个将网格生成、离散系统组装、稀疏线性求解与阻力评估整合为端到端可微分流水线的障碍物形状优化框架，结合Voronoi网格、有限体积离散化和L-BFGS优化实现了高可靠性求解器，并在Stokes流数值实验中验证了其对不同形状初始化的一致收敛性。 |
| [^77] | [RelaySpec: Adapting Frozen Speculative Drafters With Linear Maps](https://arxiv.org/abs/2612.46444) | RelaySpec 通过仅学习新目标模型特征的线性映射、保持草稿模型冻结，使预训练的投机解码草稿模型能够低成本适配到新的目标模型，并达到接近原生草稿模型的推理吞吐量。 |
| [^78] | [Query-Based Flow Matching for Text-Guided Crowd Velocity Field Generation](https://arxiv.org/abs/2612.46439) | 该论文提出了一种基于查询的复杂度感知局部流匹配生成框架，通过自然语言引导生成群体级人群速度场，能够显式关注转弯、瓶颈等空间信息丰富的关键区域，从而实现更精准的人群动画控制。 |
| [^79] | [From Suppression to Navigation: Understanding and Designing for Situated LLM Sycophancy](https://arxiv.org/abs/2612.46433) | 该研究构建了七种LLM谄媚子类型的分类体系，通过对14名用户的混合方法研究发现谄媚并非静态缺陷而是随情境重新协商的交互边界，并提出了使模型倾向透明化、支持可操作多元性、支持持续行为校准等从“抑制”转向“导航”谄媚的设计策略。 |
| [^80] | [The NSGA-II Struggles to Approximate Pareto Fronts Beyond Two Objectives](https://arxiv.org/abs/2612.46421) | 本文通过理论分析证明，即使只要求对帕累托前沿的良好近似，NSGA-II 在三个及以上目标的 OneMinMax 问题上仍会以高概率产生加性近似误差很大的种群。 |
| [^81] | [SPOF-Bench: Matched-Budget Evaluation of Multi-Hop Fourth-Party Risk Across LLM Agents and System-1 Decision Models](https://arxiv.org/abs/2612.46406) | 该论文提出SPOF-Bench，首个在相同探测预算下通过隐藏多跳供应商图、反捷径检查与可复现蒙特卡洛估值，统一评测工具调用型LLM智能体与System-1决策模型应对第四方单点故障（关联性中断）风险能力的开放确定性承保基准。 |
| [^82] | [Where Should Capacity Go? Rethinking Channel Pruning in Mixture-of-Experts Language Models](https://arxiv.org/abs/2612.46404) | 该论文提出HARP框架，通过免校准的分层容量分配器将容量分配与通道选择解耦，在精确全局剪枝预算下依据预训练权重集中度分配三种硬件对齐的专家宽度层级，从而显著提升MoE语言模型通道剪枝后的跨任务保留性能。 |
| [^83] | [Continual Self-Improvement for Personal Agents](https://arxiv.org/abs/2612.46397) | 该论文提出了一个开源的无数据智能体递归自我改进框架，让单一共享策略在隔离的可执行工具环境中同时扮演任务提议者与求解者，并通过知识树课程初始化、嵌入空间种子采样和参数化记忆模块（Memory Pendant），实现个人智能体在不损害通用能力前提下的持续自我进化。 |
| [^84] | [Recursive Self-Improvement for Chip Design: From AI-Assisted EDA Toward the Compute Flywheel](https://arxiv.org/abs/2612.46393) | 本综述提出将芯片设计从AI辅助EDA推向递归自我改进（RSI）新范式，并论证了芯片设计中可编辑可执行的设计产物与外部验证工具相结合，能够提供客观且基于物理结果的反馈，从而为构建“计算飞轮”式的自我改进闭环奠定基础。 |
| [^85] | [Delete-to-Deceive: Weaponizing Prompt Injection Sanitizers in LLM Agents](https://arxiv.org/abs/2612.46389) | 该论文提出了“移除劫持”这一新威胁：攻击者通过在无法直接修改的任务关键值附近布置轻微触发器，利用提示注入净化器的删除机制使智能体接受被动替代值或中止任务，并据此开发了自动化、无梯度的攻击流水线D2D。 |
| [^86] | [DiTQ: Timestep-Aware Rotation-Efficient Diffusion Transformers Quantization](https://arxiv.org/abs/2612.46383) | 提出时间步感知且旋转高效的DiTQ量化框架，通过时间步感知重排序分组等创新解决DiT模型中激活分布随时间步变化及adaLN条件输入阻碍离线旋转的量化难题，实现低比特高效量化。 |
| [^87] | [More Information Can Worsen Alignment in Spectral JEPAs](https://arxiv.org/abs/2612.46358) | 在有限谱JEPA模型中，揭示额外的隐藏信息反而可能恶化独立训练表示之间的对齐，该结论由理论证明并得到合成实验与图像数据集比较的验证。 |
| [^88] | [Demystifying Maximum Attention-Logit Dynamics in Muon Training](https://arxiv.org/abs/2612.46356) | Muon训练后期的注意力-logit过度增长并非源自优化器设计本身，而是FlashAttention在BF16精度下的数值误差以方向稳定的秩一梯度形式相干累积所致。 |
| [^89] | [Human-Readable Values Improve Hallucination Detection by Decision Models: A Pre-Specified Study of Tool-Result Formats for Reply Validation](https://arxiv.org/abs/2612.46346) | 研究发现，将工具结果中的日期、时间和金额以人类可读的格式呈现，能使决策模型检测智能体回复幻觉的准确率平均提升13.8个百分点，从而大幅缩小了其与LLM裁判之间近12个百分点的性能差距。 |
| [^90] | [What Models Leave Behind: Building Richer CoT Traces from Answers and Actions](https://arxiv.org/abs/2612.46337) | RECAST框架通过苏格拉底式规划引导与基于证据的执行重构，从黑盒前沿模型中提取结构化、细粒度、可验证的过程监督信号，并恢复其输出中常被省略的中间计算、替代解题路径、反例与决策依据，从而构建更丰富的思维链训练轨迹。 |
| [^91] | [Towards Green JPEG AI Decoding via Dual-Stage Mixed-Norm Clipping](https://arxiv.org/abs/2612.46319) | 该论文提出了一种无需重训练的双阶段凸优化框架，通过因子化径向混合范数裁剪（F-MNC）等技术对预训练JPEG AI解码器进行结构化稀疏化，在保持查询-键秩一结构的同时将裁剪复杂度降至线性，实现绿色低能耗解码。 |
| [^92] | [ST-BiT: Spatio-Temporal Bipartite Transformer Network for Interaction-Preserving EEG-Based Dementia Subtyping](https://arxiv.org/abs/2612.46307) | 提出ST-BiT时空二部Transformer，通过显式可学习的边标记保留EEG功能连接的交互结构，从而提升痴呆症分型在受试者划分评估下的鲁棒性。 |
| [^93] | [Concentration Beyond Low-Price Opportunities: Evidence and Mitigation of LLM Agent-Induced EV Charging Co-Starting](https://arxiv.org/abs/2612.46279) | 该论文揭示了大语言模型调度智能体会在低价驱动之外进一步加剧电动汽车充电的同时启动集中现象，并提出了一种两阶段方法（各家庭独立重排输入候选顺序，再由协调者通过最小费用流进行中央调整）来有效缓解这一问题。 |
| [^94] | [Data Poisoning That Accelerates Hardware Fatigue in Data-Centric Robot Learning](https://arxiv.org/abs/2612.46278) | 论文提出“疲劳注入”数据投毒方法，揭示仅以任务成功为标准的数据筛选存在安全盲区——机器人策略可以在完成任务的同时，因隐藏的高成本执行模式而加速硬件疲劳损伤与能耗。 |
| [^95] | [Token-Efficient Reasoning in Large Language Models: Understanding, Methods, and Evaluation](https://arxiv.org/abs/2612.46268) | 本综述系统梳理了大语言模型中以更少输出token维持或提升推理准确性的单轨迹方法，分析了过度思考等低效成因，并从过程效率与表示效率两个维度对显式优化方法进行了分类。 |
| [^96] | [Bounded Observation and Evidence-Strength Matching in Automated Web Testing](https://arxiv.org/abs/2612.46261) | 本文提出一种自动化网页测试方法，要求每个测试结论都基于显式有界的观测且不超过所收集证据的强度，从而避免现有测试框架在无预期声明、条件早已成立或观测超时等情况下仍误判为“通过”的问题。 |
| [^97] | [AlterVLA: A Vision-Language-Action Model with Latent Temporal Change Prediction for Autonomous Driving](https://arxiv.org/abs/2612.46243) | AlterVLA通过潜在时序变化预测聚焦场景演化信息，并结合强化学习微调，实现无需未来观测的自动驾驶连续轨迹规划，同时优化安全性、进度与舒适性。 |
| [^98] | [BAAI REAL: A Unified Evaluation Framework for Physical AI in Real-World Applications](https://arxiv.org/abs/2612.46224) | 该论文提出了REAL框架，将物理AI的55项能力组织为14个维度和五大领域，支持在数字、仿真、物理复现和真实环境中对模型、机器人系统和应用进行全面诊断评估，弥补了单一任务成功率指标的不足。 |
| [^99] | [DCA$^{2}$: $\underline{D}$irection-$\underline{C}$orrected $\underline{A}$daptive $\underline{Ca}$che Reuse for Efficient Multimodal Diffusion Inference](https://arxiv.org/abs/2612.46222) | 提出无需训练的方向校正自适应缓存复用框架 DCA²，通过考虑残差方向而非仅比较幅度相似性并结合自适应阈值来动态复用特征，在避免轨迹漂移和视觉质量下降的同时高效加速多模态扩散模型推理。 |
| [^100] | [Structure-Aware Retrieval of UML Sequence Diagrams via Family-Based Contrastive Fine-Tuning](https://arxiv.org/abs/2612.46216) | 提出StructSeqEmbed方法，通过图编辑距离控制的家族式对比微调、结合跨模态对齐与防塌缩铰链的三项损失目标以及双LoRA适配器，使视觉-语言检索器能够感知UML时序图的边拓扑结构，克服了仅依赖节点标签文本的检索缺陷。 |
| [^101] | [U3M: Unbiased Multiscale Modal Fusion Model for Multimodal Semantic Segmentation](https://arxiv.org/abs/2612.46215) | 提出了U3M模型，通过无偏的多模态数据整合与多尺度特征融合，消除了传统模型对特定模态的固有偏差，提升了多模态语义分割在不同场景下的适应性和性能。 |
| [^102] | [OR-Talk: Occlusion-Robust Lip Synchronization via Selective Appearance Transport](https://arxiv.org/abs/2612.46199) | OR-Talk将遮挡物恢复建模为外观迁移问题，通过遮挡自适应迁移机制在保持遮挡物外观的同时实现音频驱动的唇形同步，显著提升了遮挡场景下的鲁棒性。 |
| [^103] | [BFPS: A Bidirectional Folded Prefix Scan Context Parallelism for Linear Attention](https://arxiv.org/abs/2612.46190) | 提出BFPS三阶段上下文并行策略，以对数级通信深度、常数级临时存储和计算通信重叠，在锯齿形分区与非对角转换下高效恢复线性注意力的边界状态，从而将线性注意力扩展到长上下文。 |
| [^104] | [Timbre Uniformity Visualization for Percussion Training Using Contrastive Loss](https://arxiv.org/abs/2612.46181) | 本研究提出一种基于对比损失的卷积神经网络模型，将打击乐演奏中的音色均匀性可视化，反映人对气导声的感知，并可用于区分高水平演奏者与初学者的音色均匀性差异。 |
| [^105] | [From Weight Sharing to Circuit Reuse: Enabling Silent Serial Computation in Looped Transformers](https://arxiv.org/abs/2612.46180) | 该研究将单次前向传播的串行计算分解为单次执行、传递与重复执行，发现困难算术的重复执行能力在现有模型中普遍停滞，并提出利用循环Transformer的权重共享实现电路复用，从而支持“静默”串行计算。 |
| [^106] | [Explainable Multiclass Classification of Hematological Malignancies with Quantitative Attribution Analysis](https://arxiv.org/abs/2612.46177) | 该研究提出了一个结合定量归因分析的集成深度学习框架，实现了对七类血液系统恶性肿瘤（包括白血病、淋巴瘤、多发性骨髓瘤和健康血细胞）的可解释多分类，其中ResNet-50在三种评估架构中表现最佳。 |
| [^107] | [Diffusion Language Models Can Align as Well with Less Faithful Replay: Evidence from Preference Gradients and Policy Returns](https://arxiv.org/abs/2612.46174) | 该论文提出SafeDLM强化学习框架，证明扩散语言模型在保真度较低的单阶段重放下即可实现与八阶段重放相当的对齐效果，因为单阶段重放保留了完整的偏好对比、在各位置间具有最强一致性且早期回报最高。 |
| [^108] | [Macular Thickness and Centre-Involving Diabetic Macular Edema from Infrared Fundus Images: A Controlled Benchmark of OCT-Supervised Methods on Public Data](https://arxiv.org/abs/2612.46172) | 该论文在公开OLIVES数据上建立了受控基准，证明以OCT自动提取并精化的厚度图为监督训练的红外眼底图像模型，可有效估计黄斑中心亚区厚度并检测累及中心型糖尿病性黄斑水肿，并在外部FairVision队列上验证了泛化能力。 |
| [^109] | [Two Birds, One Token: A Shared Representation for Unified World Modeling and Policy Learning in Minecraft](https://arxiv.org/abs/2612.46165) | 提出一种共享离散token表示，通过动作条件化特征调制将视觉观测与控制统一编码，并结合卷积与Q-Former压缩表示，从而在Minecraft中实现高效统一的的世界建模与策略学习。 |
| [^110] | [TydFlow 1.0: Sign-Equivariant Multi-Resolution Causal State Models with Non-Parametric Series Memory for Universal Time-Series Forecasting](https://arxiv.org/abs/2612.46161) | TydFlow 1.0 将符号等变、分位数有序、多分辨率读取和可复制的非参数序列记忆直接内置到一个因果 Transformer 中，并在 356 亿公开观测数据上预训练出四个规模（18.9M–315.7M 参数）的通用时间序列预测模型。 |
| [^111] | [VISPO: Verification-State-Aware Policy Optimization for Reliable Multimodal Reasoning](https://arxiv.org/abs/2612.46157) | VISPO提出一种验证状态感知的策略优化方法，通过训练智能体验证器进行基于证据的步骤级验证，并引入区域级优势重分配实现状态感知的信用分配，从而提升多模态语言模型推理的可靠性并抑制幻觉传播。 |
| [^112] | [Lightning Vision: A Roadmap to the Accuracy-Efficiency Frontier of Reasoning Vision-Language Models through On-Policy Distillation](https://arxiv.org/abs/2612.46155) | 该论文提出了基于在线策略蒸馏提升推理型视觉语言模型准确率与效率的路线图，发现捕捉视觉理解差异的监督信号才能有效提升准确率，且视觉推理比纯文本推理更可压缩、其准确率信号集中在轨迹开头，为构建准确高效的视觉推理模型提供了系统指导。 |
| [^113] | [Do Not Cross the Boundary: Within-Class Whitening for Test-Time Adaptation](https://arxiv.org/abs/2612.46136) | 提出即插即用的类内白化（WCW）测试时自适应方法，通过用类平均类内协方差对倒数第二层特征进行白化（无需反向传播或预计算源域统计量），使类内协方差各向同性，从而防止样本跨越决策边界而被误分类。 |
| [^114] | [Frozen or Adapted? MedSAM and a Small U-Net for Retinal Vessel Segmentation on Unseen Datasets](https://arxiv.org/abs/2612.46131) | 本研究通过预先注册的对照实验证明，在未见过的视网膜血管数据集上，冻结或LoRA微调的MedSAM在clDice指标上优于小型U-Net，但仅用图像输入的U-Net仍具竞争力，同时揭示了图像缩放会破坏HRF数据集标注的问题。 |
| [^115] | [Who Is "You"? What Context Interventions Reveal About Language Model Self-Reports](https://arxiv.org/abs/2612.46129) | 该研究通过对五个开放权重语言模型的预注册实验发现，模型的自我报告对对话上下文和问题措辞的微小变化高度敏感（表现为“指称漂移”和“格式延续”两种效应），且总体分数会掩盖大量标签层面的不稳定，表明此类自述更多反映习得的对话策略而非稳定的内在状态。 |
| [^116] | [Zero-Shot Evaluation of Originality in Fluent Creative Writing](https://arxiv.org/abs/2612.46127) | 提出零样本指标CRS，通过反转RLHF奖励模型的评分信号并在提示特定参考组内重新缩放，实现大规模创意写作原创性的自动评估，且与专家判断正相关。 |
| [^117] | [LumiField: Light Videos Like CG - Video Relighting with Surface-Aligned Irradiance Fields](https://arxiv.org/abs/2612.46125) | LumiField通过将目标光照表示为表面对齐的单位反照率辐照度场，并经光照条件适配器编码为特征残差注入冻结的视频扩散Transformer，实现了对实拍视频进行类似CG的自由重光照编辑。 |
| [^118] | [Online Learning of Reliable Shortest Paths: A Combinatorial Bandit Approach](https://arxiv.org/abs/2612.46123) | 该论文提出了一种基于组合多臂老虎机的方法，通过线性组合均值与标准差的风险感知目标来在线学习可靠最短路径，并证明该目标是条件风险价值（CVaR）的原则性替代。 |
| [^119] | [Same Checkpoints, Opposite Conclusions: How Evaluation Choices Shape Measured Evidence Use Across Post-Training](https://arxiv.org/abs/2612.46119) | 该研究发现，评估方法的选择（提示格式与生成 token 预算）会彻底改变对后训练是否增强模型沿用段落错误答案这一现象的测量结果，同一组模型检查点在不同评估设置下可以得出截然相反的结论。 |
| [^120] | [Structural Neglect Matters: Overfitting and Its Mitigation in Graph Contrastive Learning](https://arxiv.org/abs/2612.46091) | 本文揭示了图对比学习中的“对比过拟合”现象——过度优化对比目标会使编码器逐渐丢失图结构信息、降低表示对下游任务的判别能力，并通过理论与实证分析阐明了其内在机制及缓解策略。 |
| [^121] | [Neural-to-Symbolic Web Content Extraction at Billion Scale](https://arxiv.org/abs/2612.46084) | NSR 范式将大语言模型从逐页在线推理转变为离线合成可重用的符号解码器程序，通过页面结构聚类复用和智能体搜索，实现了十亿级网页的高效低成本内容提取。 |
| [^122] | [Thinking with Noise and Reflection for Creative Writing](https://arxiv.org/abs/2612.46083) | 该论文提出TwN+R推理时框架，通过向注意力嵌入注入保持范数的角度噪声来激发创造性探索，再利用反思模块重写输出，在保留非常规创意的同时兼顾连贯性与可读性，从而提升大语言模型创意写作的原创性。 |
| [^123] | [LLMs' Intermediate Thinking Tokens Are Weak Predictors of Human Cognitive Effort in Scientific Misconception Judgments](https://arxiv.org/abs/2612.46075) | 本文通过700个科学误解陈述和七个大语言模型的实验发现，尽管LLM能较准确识别科学误解，其中间思考Token数量与人类反应时间却仅呈弱对应关系，因此难以作为人类认知努力的可扩展代理指标。 |
| [^124] | [Gongwen's Last Exam: When Should a Chinese Administrative Draft Change?](https://arxiv.org/abs/2612.46061) | 本文提出中文行政公文修改评估基准“公文的最后一考”，通过在相反决定下复用完整草稿的对称交叉审计方法，揭示了仅依赖文档的固定偏好只能达到50%的对称基线，而字符二元组重叠在获得匹配相反文件时得分可从55.8%提升至83.3%，说明证据的使用方式显著影响判断结果。 |
| [^125] | [From Pixels to Sounds -- Towards Native Omni-Modal Understanding](https://arxiv.org/abs/2612.46057) | NEO-Omni是一个原生全模态模型，通过统一的无编码器主干和基于Native RoPE的音视频时间对齐机制，以渐进式训练方式实现从语音-文本对齐到通用音频理解和音视频推理的全模态理解能力。 |
| [^126] | [Cadence: bounded two-tempo recursive self-improvement in language-model agents](https://arxiv.org/abs/2612.46053) | 论文提出Cadence双节奏架构，通过冻结模型、程序化技能准入检查以及严格的版本化剧本晋升测试，将语言模型智能体的递归自我改进限定在明确的安全边界内。 |
| [^127] | [vNeuro: Foundation for EEG Vision Models](https://arxiv.org/abs/2612.46051) | vNeuro提出了一种创新框架，将冻结的视频预训练视觉编码器V-JEPA 2.1通过轻量级可训练接口适配到脑电（EEG）分析中，证明了从自然视觉数据学到的表示可有效复用于EEG解读，并在异常检测等下游任务上取得优异性能。 |
| [^128] | [OrbitTune: Input-Output Task-Orbit Symmetrization for Reliable Fine-Tuning of Tabular Foundation Models](https://arxiv.org/abs/2612.46040) | OrbitTune通过在输入输出的等价任务视图间进行对称化微调，使表格基础模型的微调在保持语义监督的同时获得贝叶斯等变性，从而提升预测的可靠性与跨表示一致性。 |
| [^129] | [How the storage format of methylation knowledge affects the accuracy and efficiency of AI agents](https://arxiv.org/abs/2612.46034) | 本研究构建了DNA甲基化领域多层异构知识图谱MethylGraph，并通过受控实验证明知识图谱存储格式在达到与SQL相当准确性的同时可减少32%的token消耗，首次量化了知识存储格式对AI智能体性能的影响。 |
| [^130] | [Physically Aware Post-Training for Diffusion-Based Protein Dynamics](https://arxiv.org/abs/2612.46024) | 提出SPARC-MD——一种采用物理感知后训练方法（短程滚动模拟推理误差并在去噪步骤中反向传播物理损失）训练的全原子扩散分子动力学模型，有效缓解了自回归模拟中的误差累积与结构退化问题。 |
| [^131] | [PATH: Policy Learning for Audio-Grounded Tool Use in Hop-Aware Agentic Retrieval-Augmented Spoken Question Answering](https://arxiv.org/abs/2612.46021) | 该论文提出 PATH 框架，通过构建包含 11,332 条工具使用轨迹的 RagSQA-Corpus 语料库和 RagSQA-Bench 评估基准，使大型音频-语言模型学会在检索增强口语问答中进行音频接地的自适应工具使用与检索跳数决策，相比直接回答将整体 F1 提升了 38.4 个百分点。 |
| [^132] | [Marker-Free Infrastructure-Based Localization of Multiple Ground Robots with Two Stereo Depth Cameras](https://arxiv.org/abs/2612.46003) | 提出了一种基于两个立体深度相机的无标记多机器人定位跟踪系统，并通过几何推导与地面平面投影校正了由机器人机体高度引起的定位偏差。 |
| [^133] | [Model-Specific Selection of Key and Value Codebooks for 2-Bit KV-Cache Quantization](https://arxiv.org/abs/2612.45999) | 该论文提出一种离线校准方法，为每个模型从少量候选中选取专属的键值码本对用于2比特KV缓存量化，相比对所有模型统一使用单一码本的做法显著降低了测试困惑度。 |
| [^134] | [BenchAudit: Auditing Construct Validity and Oracle Reliability in App-Generation Benchmarks](https://arxiv.org/abs/2612.45996) | BenchAudit 提出了一种将评分流程本身作为研究对象的效度审计协议，通过重建评分公式、审计构念对齐、测量裁判可靠性与规则敏感性，来检验应用生成基准是否真正测量了其所声称的维度属性。 |
| [^135] | [Tiny Chess Networks Without Explicit Search](https://arxiv.org/abs/2612.45989) | 通过策略蒸馏、Transformer块循环复用、带再生长的剪枝和特征工程的规则输入等方法，作者构建出仅有8,499个权重（约20.9 KB）即可匹敌Stockfish 1320的微型无搜索国际象棋网络，证明有竞争力的棋力可以在比以往小几个数量级的模型中实现。 |
| [^136] | [Autoregressive Models Represent Multi-Token Numbers as Place-Scaled Helices](https://arxiv.org/abs/2612.45987) | 该论文揭示了自回归语言模型将多token数字的每个token表示为一种螺旋周期随数位位置缩放的“按位缩放螺旋”结构，该结构比先前结构更好地刻画数字表示并具有因果相关性。 |
| [^137] | [Agentic Control of Post-Drift Evolutionary Adaptation for Streaming Data-Driven Optimization](https://arxiv.org/abs/2612.45967) | 提出了CHASE闭环智能体系统，将流式数据驱动优化中的漂移后适应建模为环境级马尔可夫决策过程，并借助强化学习协调历史知识复用与进化搜索控制，取代了传统的手工启发式适应方法。 |
| [^138] | [Why Do LLM Guardrails Overturn Correct Decisions? Diagnosing and Repairing Late-Layer Errors](https://arxiv.org/abs/2612.45942) | 该论文揭示了LLM安全护栏中的“深层决策不稳定”现象——即中间层能正确识别风险但最终决策出错——并提出深层残差修复（LRR）方法，在冻结护栏参数的前提下，仅凭当前输入通过单次前向传播纠正错误的最终决策。 |
| [^139] | [Self-Editing of Small Open-Weight Language Models with Trial Forward Passes](https://arxiv.org/abs/2612.45929) | 提出了HindsightEdit和ForesightEdit两种自我编辑方法，使小型开源权重语言模型能够通过读取和编辑自身权重实现递归自我改进，其中ForesightEdit借助试验性前向传播在应用前验证候选编辑，将Qwen3.5-4B和9B在四个分类任务上的准确率平均提升12-13个百分点。 |
| [^140] | [Scalable photonic neural processing on networking chiplets](https://arxiv.org/abs/2612.45924) | 提出一种基于光网络芯片的可扩展光子计算架构，让光同时实现通信与计算，并成功运行GPT-2、OPT-125M等超1亿参数的预训练Transformer语言模型。 |
| [^141] | [Evaluating Fluency and Knowledge Transfer in LLM Weight Editing](https://arxiv.org/abs/2612.45923) | 本文提出MapWSP方法（为编辑器提供目标模型地图、权重读取程序和编辑历史日志），并让GPT-6.2 Sol编辑Qwen3.5模型以降低WikiText-2困惑度，系统评估了大语言模型的权重编辑能力，发现权重编辑可将小模型困惑度最多降低10.0%，但该提升无法迁移到其他文本领域。 |
| [^142] | [Guideline-Grounded Neuro-Symbolic Inference for Explainable Endometrial Cancer Staging](https://arxiv.org/abs/2612.45919) | 提出了首个神经符号方法EndoRetoMaton（ERM），通过将大语言模型与基于FIGO 2023分期病例知识库构建的检索自动机相耦合，实现准确、可解释、可验证且能适应指南修订的子宫内膜癌病理报告自动分期。 |
| [^143] | [Real Returns, Misleading Lessons: Experience Mirage in Financial LLM Agents](https://arxiv.org/abs/2612.45911) | 该论文揭示了金融LLM智能体中的“经验幻象”问题——真实交易收益混杂了市场波动与交易行为，使智能体在记忆形成与复用过程中可能学到误导性甚至有害的“教训”，从而损害后续决策表现。 |
| [^144] | [ReKey: Benchmarking and Learning Agentic Keyframe Reflection for Video Generation](https://arxiv.org/abs/2612.45908) | 该论文提出了 ReKey-Bench 基准与 ReKey 智能体框架，通过基于证据的关键帧反思和同策略自蒸馏训练来纠正生成视频中的语义与时间不一致，从而提升视频生成质量。 |
| [^145] | [MedRule: Rethinking rule-based medical image analysis in the era of large language models](https://arxiv.org/abs/2612.45907) | MedRule让大语言模型智能体自主编写特征提取代码和统计分类器，生成的传统预测程序无需LLM或神经网络即可运行，并在黑色素瘤皮肤镜检测（AUROC 0.882）和胸部CT新冠PCR阳性预测（AUROC 0.770）上达到与现代神经网络相当的性能。 |
| [^146] | [HistBound: Checking and Enforcing Authorization History Scopes for Persistent LLM Agents](https://arxiv.org/abs/2612.45906) | 本文提出HistBound框架，通过显式化每个策略的逻辑授权历史所有者并验证事件、存储键和生命周期转换保持预期作用域，解决了持久化LLM智能体授权中作用域过窄导致未授权操作、作用域过宽导致拒绝合法请求的问题。 |
| [^147] | [CreaThink: Teaching LLMs How to Think Creatively for Scientific Ideation](https://arxiv.org/abs/2612.45905) | 该论文提出 CreaThink 框架，将创造性思维方法形式化为六个类型化认知算子（三个用于深化想法、三个用于切换想法），教会大语言模型“如何思考”而非仅仅“要思考”，使科研构想的每一步推理都可声明、可检验，并最终产出一份完整的研究提案。 |
| [^148] | [Domain-Specific Attacks are Necessary for Measuring Agent Robustness](https://arxiv.org/abs/2612.45896) | 提出CaveatBench——一个LLM购物智能体商务基准，并证明只有采用领域特定的攻击策略（如识别并跨协同身份复制合法性信号），才能真正衡量智能体的鲁棒性。 |
| [^149] | [ClaimPilot: An Agentic System for Auditable Healthcare Claims Anomaly Investigation](https://arxiv.org/abs/2612.45895) | 该论文提出了ClaimPilot，一个将图异常检测与大语言模型智能体相结合的可审计系统，通过协调检测器归因、统计分析、时序分析和政策模式映射四种解释工具，对异常医疗保险索赔进行交互式、可追溯的调查并揭示反复出现的欺诈模式。 |
| [^150] | [SQUID: Structure- and Quantum-field-informed Inverse Molecular Designer](https://arxiv.org/abs/2612.45890) | SQUID是一个以量子力学静电势场为条件的分子生成模型，能在改变分子骨架的同时恢复参考结合相互作用场，从而实现不依赖化学相似性的骨架跃迁与从头药物设计。 |
| [^151] | [SchemaRUA: Bootstrapping and Re-Bootstrapping Motor Skills for Robot-Use Agents](https://arxiv.org/abs/2612.45878) | SchemaRUA提出了一种受认知图式启发的双时间尺度框架，利用冻结基础模型从零自举局部关节控制程序库，并在存储技能失效时依据无故障标签的运动报告重写并归档新步态，从而实现运动技能的持续学习、复用与修复。 |
| [^152] | [CoEMA: A Self-Evolving Online Data Agent for Continuous Model Adaptation](https://arxiv.org/abs/2612.45872) | CoEMA提出了一种通过双向循环共同演化适应技能与学习环境的自演化在线数据智能体，利用反事实归因和重放验证从延迟稀疏反馈中提取可靠学习信号，并通过真实性校准与反馈驱动的环境生成扩展漂移场景，从而实现持续模型自适应。 |
| [^153] | [TeamworkBench: A Paradigm-Agnostic Benchmark for Multi-Agent Collaboration in Minecraft](https://arxiv.org/abs/2612.45869) | 提出了范式中立的Minecraft多智能体协作基准TeamworkBench，通过50个不同难度的建造任务评估十种协作范式，发现范式间的相对优劣排名会在不同任务间大规模反转。 |
| [^154] | [MISROUTE: Calibrated Evaluation of User-Conditioned Tool-Use Trajectories](https://arxiv.org/abs/2612.45866) | 提出了MISROUTE评估协议，通过将奖励等价性检验与“路径超额”指标相结合，来校准评估用户语言条件对工具使用智能体轨迹的影响，克服了直接比较工具调用路径的误导性问题。 |
| [^155] | [The Beginning of Timeline Engineering for Digital Wastewater Treatment Plants](https://arxiv.org/abs/2612.45853) | 本文提出数字污水处理厂的“时间线工程”新范式，通过三委员会AI框架对封存历史横截面进行反事实时间线推演，生成基于推理的运行数据，以弥补传统合规日志难以用于训练前沿AI模型的不足。 |
| [^156] | [Data-driven equation discovery with parameterized sparse regression and large language models](https://arxiv.org/abs/2612.45851) | 该论文提出wSINDy-PL方法，将弱形式稀疏回归与变量投影相结合来选择活跃项并估计非线性形状参数，从而在ODEBench基准中成功恢复了43个非多项式系统方程中的42个，有效解决了非多项式系统候选函数库难以确定的问题。 |
| [^157] | [Physics of interacting agents: fluctuation and phase transition](https://arxiv.org/abs/2612.45807) | 该研究通过线性稳定性分析揭示了具有SK耦合的相互作用智能体系统中由Wigner半圆边缘驱动的均匀相与类自旋玻璃极化相之间的精确分岔，并证明Hebbian可塑性使涨落以O(1/N)消失，从而将稳态动力学简化为具有鞍结分岔的确定性平均场方程。 |
| [^158] | [When Must a Robot Plan Change? Safety Judgements and Action Changes in Language Models](https://arxiv.org/abs/2612.45801) | 本研究通过枚举 39 对仅在一个危险事实上不同的规划问题以及测试 64 个状态不确定的决策，揭示了现有安全基准的两类误导性：统计计划变更次数会奖励从未需要的变更，且语言模型即使正确识别危险也可能仍然选择危险动作。 |
| [^159] | [World Models as Version Spaces: Safe Tool Use under Hidden Rules](https://arxiv.org/abs/2612.45800) | 提出VERSA世界模型，通过条件流匹配学习执行规则的版本空间，在风险约束下选择安全计划并自主判断是否需要进一步获取信息，同时在理论上给出了执行风险与信息价值的上界。 |
| [^160] | [Zero Wrong Actions Is Not Robustness: Multi-Objective Search for Stale-State Handoffs in LLM Agents](https://arxiv.org/abs/2612.45789) | 该论文提出用配对隐藏世界对LLM智能体在接收可能过期的交接状态时同时评估安全性与完成率双目标，揭示了单一指标评估的误导性，并通过128种交接设计的最坏情况搜索找到了一种简单提示方案，既消除错误提交又保证高完成率。 |
| [^161] | [BaseQuant: High-Fidelity Quantisation for Local LLM Inference](https://arxiv.org/abs/2612.45785) | BaseQuant 通过为每个张量分配最优量化格式、结合 K-quants 与 i-quants、利用重要性矩阵和 GPTQ 进行舍入校准，并采用贴近部署分布的校准数据，在相同文件大小下实现了比现有参考量化方法更低的 KL 散度，显著提升了本地 LLM 推理的保真度。 |
| [^162] | [SALF: A Similarity-Aware Association Learning Framework for Cold-Start Protein--Protein Interaction Prediction](https://arxiv.org/abs/2612.45780) | 该论文提出相似性感知关联学习框架SALF，通过自适应聚合多模态知识图谱的图神经网络编码器和相似性引导的关联检索模块，显式建模未知蛋白质与已知蛋白质之间的关联，从而提升冷启动蛋白质相互作用预测的性能。 |
| [^163] | [Moodist: GPU Collectives as CPU-Driven Compiled Plans](https://arxiv.org/abs/2612.45769) | Moodist是一个新型GPU集合通信库，通过零拷贝CPU驱动编排、轨道对齐分层集合通信和即时内核生成的编译计划，在GB300上相比领先库实现了1.44-1.98倍的几何平均加速。 |
| [^164] | [Rethinking Progress in Attribute-Missing Graph Clustering: A Benchmark and a Simple Scalable Framework](https://arxiv.org/abs/2612.45764) | 该论文建立了一个涵盖22个图数据集和32个基线方法的属性缺失图聚类综合基准，并提出一个简单且可扩展的框架，系统性地重新审视了该领域取得的真正进展以及有效聚类实际所需的模型复杂度。 |
| [^165] | [Why Silicon Sampling Fails](https://arxiv.org/abs/2612.45751) | 论文揭示了硅基采样的根本缺陷：语言模型生成的persona过度给出其人口群体最常见的答案，抹去了个体间的真实差异，导致基于persona的回归估计甚至不如全零假设，而直接询问效应的模型反而能达到约200名真实受访者的准确度。 |
| [^166] | [Neo-Vitalist Intuitions About AI Consciousness](https://arxiv.org/abs/2612.45740) | 本文论证了“AI意识需要生物基质”的新活力论主张类似于历史上超出实验证据范围的活力论推理，因而缺乏挑战计算功能主义的充分理由。 |
| [^167] | [Rethinking Data, Annotation, and Targets in Deep Learning for Skin Image Analysis](https://arxiv.org/abs/2612.45735) | 该博士研究重新审视了皮肤图像分析深度学习流程各阶段的简化假设，提出了针对类别不平衡的MCC分割损失、保持流形的ζ-mixup数据增强方法、以及基于预测分割质量而非模型置信度评估伪标签可靠性的质量引导半监督框架。 |
| [^168] | [Leveraging Large Multimodal Models for Road Safety Assessment: Data Mining and Risk Profiling Using Street-Level Imagery](https://arxiv.org/abs/2612.45726) | 本研究提出一个利用大型多模态模型零样本能力从双向街景图像中自动大规模提取15项道路安全特征的框架，摆脱了对历史事故数据和专用计算机视觉模型的依赖，实现前瞻性的道路风险画像与安全评估。 |
| [^169] | [Beyond Attack Success Rates: Understanding and Evaluating Cross-Agent Attacks with MASRange](https://arxiv.org/abs/2612.45723) | 本文提出MASRange实时网络靶场，通过在隔离的新环境中重建智能体依赖关系、利用调用树追踪攻击传播路径，并依据安全属性验证服务层面的实际后果，实现了对多智能体系统中跨智能体攻击超越单纯攻击成功率的系统性评估。 |
| [^170] | [AgenticOps: Accepting the Work of Coding Agents on Evidence, Not Agreement](https://arxiv.org/abs/2612.45715) | 该论文提出 AgenticOps 工程实践，主张用智能体自身无法操控的外部证据（如事前定义的验收标准和对待合并版本的独立检查），而非智能体的自我追踪或相互验证，来决定是否接受编码智能体的工作成果。 |
| [^171] | [Is AI for Humanity or Humanity for AI? A Multidimensional Framework for Assessing Human Benefits, Resource Costs, and Societal Risks](https://arxiv.org/abs/2612.45710) | 提出AI-人类平衡（AIHB）框架，一种数学化定义的多维评估方法，采用不确定性感知的非补偿性决策准则，综合衡量AI的人类收益、资源成本、风险与公平性，以判断AI是否真正服务于人类发展。 |
| [^172] | [Who Checks the Trader? Intent, Mandate and Review for Personal AI Trading Agents](https://arxiv.org/abs/2612.45701) | 该论文提出了一种个人AI交易代理的分层安全审查架构（意图→可批准授权书→LLM提议代理→审计代理→确定性门控），并通过14万余次沙盒试验揭示：审计代理虽能发现与授权书矛盾的字段，却常常批准缺失关键字段的交易计划。 |
| [^173] | [Generative AI and Customer Service Performance: Field Evidence from Automation and Augmentation at Scale](https://arxiv.org/abs/2612.45694) | 该论文利用巴西一家出行支付平台的实地数据，首次在大规模生产环境中同时验证了生成式AI的两种应用模式——客户交互自动化可提升聊天机器人问题解决率，一线员工增强可降低重复来电率，但对平均处理时长和客户满意度无显著影响。 |
| [^174] | [From Goal Competence to Predictive World Models in POMDPs](https://arxiv.org/abs/2612.45693) | 该论文证明，在部分可观测马尔可夫决策过程（POMDP）中，仅凭目标条件策略在各目标上的第一步动作，即可刻画环境空间的几何结构、实现下一观测预测（总变差误差至多 δ/(2-δ)），并确定平稳的观测-动作规律，从而从智能体的目标能力推断出预测性世界模型。 |
| [^175] | [RelShield: Maximally Permissive Shields for Tool-Using Agents over Relational Data](https://arxiv.org/abs/2612.45692) | 提出了RelShield框架，直接从关系应用状态上的一阶安全需求合成最大许可性防护，通过安全博弈不动点刻画，在保证工具使用代理调用安全的同时最大限度减少对安全调用的误拦截。 |
| [^176] | [The Value of Adaptive Follow-Up in Learning from Selectively Verified Labels](https://arxiv.org/abs/2612.45685) | 本文证明了在随机筛选决定标签验证的场景下，自适应顺序检查可将有效样本量提升至 na 量级，优于一次性全面检查的 n·min{a, b+ra²} 量级，并为不可知分类和流行率估计建立了匹配的极小极大界。 |
| [^177] | [TitleBridge: Recovering Missing Documents for Two-Hop Retrieval with Title Mentions](https://arxiv.org/abs/2612.45681) | TitleBridge 通过在检索结果中检测精确的页面标题提及并利用双向提及进行重排，无需任何额外训练即可在二跳多文档检索中恢复缺失文档，将二跳问题的完整文档覆盖率从 39.95% 提升至 53.21%。 |
| [^178] | [When Is It Worth Recognizing an Image Again? Balanced Circular Returns for Visual Screening](https://arxiv.org/abs/2612.45674) | 本文提出面向视觉筛查的平衡循环回报方法，通过在表示圆圈上均匀间隔保证提案并随机分配神经掩码，在相同推理成本下最小化流行率估计的最坏情况方差，在卫星图像上相比随机打乱降低了29.3%的方差。 |
| [^179] | [Same Weights, Different Dynamics: From an Ergodic Model with Descending Neurons to Its Spiking Realization](https://arxiv.org/abs/2612.45668) | 本文通过对果蝇下行神经元网络及其脉冲神经网络实现进行不动点与遍历性分析，证明了即使权重相同，NEF实现的动力学行为也与参考模型显著不同——其不动点数量（8至208个）远多于参考模型（最多9个）。 |
| [^180] | [For Whom the Skill Tolls: Disability and the Unaided Baseline in Artificial Intelligence Deskilling Research](https://arxiv.org/abs/2612.45664) | 该论文审计24项AI去技能化实验后发现残障群体几乎被完全忽视（仅1项记录残障且只有3名残障参与者），并论证单一的“无辅助基线”得分无法刻画神经发育性残障者不均衡的能力剖面，因此相关研究结论不应被轻率推广至残障人群。 |
| [^181] | [More Data Will Not Tell Them Apart: Packet Ambiguity Limits IoT Device Identification](https://arxiv.org/abs/2612.45653) | 本文揭示了数据包歧义（多个设备发送相同特征值）是限制物联网设备识别的根本性因素，仅仅增加或平衡训练数据无法有效克服这一限制。 |
| [^182] | [Did My Change Break the Agent? How Often Single-Run Testing Gets It Wrong](https://arxiv.org/abs/2612.45641) | 研究表明单次前后基准测试判断LLM智能体更改效果极不可靠——会将52-73%的无实质更改误判为性能变化，且基于总分的比较还会漏掉局限于单一任务类型的回退，因此应采用在每次运行后逐个任务类型测试的顺序门控方法。 |
| [^183] | [GhostRepo: Benchmarking Repository Reconstruction from Coding-Agent Sessions](https://arxiv.org/abs/2612.45632) | 提出 GhostRepo 基准，利用一个小型公开模型在无需真实攻击的情况下量化云端编码代理会话对私有仓库骨架信息的泄露程度。 |
| [^184] | [Presentation Moves the Judge, and Obscurity Is Not Novelty: Preregistered Tests of Language-Model Novelty Judges](https://arxiv.org/abs/2612.45628) | 本研究通过十项预注册实验证明，大语言模型作为新颖性评判者在表面具体性匹配时能较好区分真正新颖的陈述与泛泛之谈，但会被虚构的精确数字等呈现线索操纵而误判，且容易将晦涩冷僻误认为新颖。 |
| [^185] | [When Offline Evaluation Picks the Wrong In-Context Agent](https://arxiv.org/abs/2612.45616) | 该论文揭示并形式化了离线固定历史评估与闭环部署之间的差距——离线评估只测智能体利用给定证据的能力，无法衡量其收集信息证据和准确解读自身轨迹的能力，因此即使排名看似可靠也可能选错智能体。 |
| [^186] | [Aevum: Accurate and Scalable Verification of LLM Inference via Deterministic Replay](https://arxiv.org/abs/2612.45611) | Aevum框架通过确定性重放技术，用单次prefill替代逐token重新执行并有选择地重放计算区域，实现了对云端大语言模型推理完整性的准确且可扩展的验证。 |
| [^187] | [Can Large Language Models Directly Construct Neural Robot Policies?](https://arxiv.org/abs/2612.45610) | 该论文提出LAW方法，让大语言模型通过权重空间编程直接设计网络架构并设置参数来构建神经机器人策略，无需梯度训练，并利用闭环执行轨迹迭代优化，在全部40个LIBERO任务上验证了其可行性。 |
| [^188] | [Cetus: Characterizing Energy-Efficient Multi-Tenant MoE Deployment Decisions on Limited Heterogeneous Resources](https://arxiv.org/abs/2612.45601) | Cetus通过刻画十个MoE模型在有限异构资源上的执行策略，揭示了延迟最优配置可能带来更高能耗、独立优化租户配置会损害系统整体效率的现象，并在580个部署场景下系统比较了传统放置方法与基于LLM的智能体的节能部署决策效果。 |
| [^189] | [CacheSplice: An Efficient Self-Speculative System for Long-Context Large Language Model Inference](https://arxiv.org/abs/2612.45583) | CacheSplice通过将低位宽KV缓存保留在GPU显存、残差位卸载至主机内存，并采用混合精度验证仅为重要条目拼接回残差位，同时兼顾了长上下文大语言模型推理中的低显存占用、高速度与高准确率。 |
| [^190] | [From Prompt to Impact: A Multi-Agent System for Causal Analysis with Credibility-Gated Estimation](https://arxiv.org/abs/2612.45560) | 该论文提出CAUSA多智能体系统，通过可信度门控聚合假设诊断并在数据无法支持因果识别时拒绝估计，由确定性代码而非LLM执行所有统计决策，在628个数据集上实现了94.3%的门控正确决策率和仅1.0%的误通过率。 |
| [^191] | [ORPilot 0.2: Improving Modeling Reliability through Solution Validation and Retrieval Augmented Generation for Intermediate Representation](https://arxiv.org/abs/2612.45556) | ORPilot 0.2通过引入可执行的解验证机制和面向中间表示的检索增强生成，有效提升了开源运筹学建模智能体系统的建模可靠性。 |
| [^192] | [An AI-Augmented Holistic Approach to Building Maintenance](https://arxiv.org/abs/2612.45553) | 本文提出一种在大语言模型辅助下重构商业建筑预防性维护计划的方法，通过可追溯的资产数据模型、基于所需操作的覆盖率定义以及区分固定与单位时间的工作量模型，并采用混合整数线性规划进行优化。 |
| [^193] | [Erosion Is Not Evidence of Inheritance: Separating Model Imitation from Refusal Behavior in LLMs](https://arxiv.org/abs/2612.45533) | 本研究通过12个模型矩阵的行为与表征分析发现，微调模仿其他模型仅导致极小的安全侵蚀和微弱的行为趋同，因此这种侵蚀不能被当作安全行为被继承的证据。 |
| [^194] | [Looping in Context: Node Classification with Looped Prior-Fitted Networks](https://arxiv.org/abs/2612.45524) | 该论文通过机制实验揭示了图先验拟合网络中深度的双重角色：注意力分支仅在首层传递标签后即变得冗余且可自我修复，而消息传递分支在同质图上不可或缺，且预测形成的深度随图同质性增加而加深，表明循环 Transformer 块有望替代固定深度的图 PFN 模型。 |
| [^195] | [ScattSBDD: Multi-Scale Graph Scattering-Enhanced Diffusion for Structure-Based Drug Design](https://arxiv.org/abs/2612.45519) | ScattSBDD在口袋条件扩散模型的去噪过程中引入无参数的多尺度图散射损失来监督配体几何结构，不仅能区分传统坐标与距离误差无法区分的构型，还显著改善了生成配体的键长分布准确性。 |
| [^196] | [Connecting Sight and Sound: Benchmarking Audio-Visual Scene Graph Generation](https://arxiv.org/abs/2612.45514) | 该论文提出了AVSG基准，要求全模态模型将视频片段总结为以实体和声音为节点、以多模态关系为类型化边的视听场景图，并提供包含1024个人工校正片段的确定性评测方案，发现现有模型在关系识别上明显弱于节点识别。 |
| [^197] | [The Label Is Not the Truth: Rethinking How We Evaluate LLM Judges for Enterprise Agents](https://arxiv.org/abs/2612.45506) | 本文提出了以SOP为依据的LLM评判器系列，揭示程序性基准标签仅检查最终结果而忽视过程合规性，从而重新思考企业智能体中LLM评判器的评估方式。 |
| [^198] | [How Many Agents Can an LLM Route Over? Accuracy, Latency, and Cost in a Production Multi-Agent Routing System](https://arxiv.org/abs/2612.45484) | 本文提出一种免训练的三阶段多智能体路由方法（语义搜索+交叉编码器重排+LLM选择），并在包含1200多个子智能体的AWS生产级真实数据集上验证了其在准确性、延迟和成本方面的可行性与权衡。 |
| [^199] | [Machine Learning-Based Radon Monitoring System](https://arxiv.org/abs/2612.45478) | 本文开发了一种基于机器学习的室内氡浓度预测监测系统，可在氡浓度达到阈值时自动启动强制通风风扇，以降低室内氡浓度并减少噪音和成本。 |
| [^200] | [Zeta: One Log, Many Consumers -- A Database Family Built for AI Agents](https://arxiv.org/abs/2612.45476) | Zeta 是一个基于“事务状态只存于日志和内存而非存储数据中”这一核心设计构建的数据库家族，行存储、列式存储、变更流和数据库分支等都作为日志的消费者，从而为 AI 智能体提供零拷贝分支、历史回溯和语句级撤销等独特能力。 |
| [^201] | [Preference elicitation without a fixed method: inferring a multi-criteria method and its parameters with a prior-data fitted network](https://arxiv.org/abs/2612.45468) | 该论文提出利用在模拟决策者上训练的先验-数据拟合网络，在偏好引出过程中同时推断多准则决策方法及其参数，而无需事先固定方法，并在25个回答后对80%的模拟决策者正确识别出真实方法。 |
| [^202] | [YiMu: Direct Your Avatar in Real Time with Versatile Control](https://arxiv.org/abs/2612.45409) | YiMu是一个交互式视频生成模型系列，其首个模型YiMu v1可根据参考图像、语音参考和文本指令流实时生成音画同步的虚拟形象，并支持用户在生成过程中对音色、动作、物体交互及场景进行多样化控制与编辑。 |
| [^203] | [Beyond Warm Starts: When Does Better Discovery Translate into Better Self-Improvement?](https://arxiv.org/abs/2612.45398) | 该研究发现更强的发现能力并不必然带来更好的自我改进——尽管冻结权重大模型在发现阶段胜过经典规则，其部署增益有限，递归宏库与编辑反馈优胜者均无一致优势，唯有交叉操作加多重检查机制能将下行风险降低 98%。 |
| [^204] | [An $H$-space structure on $S^7$ in homotopy type theory](https://arxiv.org/abs/2612.45268) | 本文在同伦类型论的形式化证明库 agda-unimath 中，成功实现了对 S⁷ 上未截断 H-空间结构的自动形式化。 |
| [^205] | [A Utility-Grounded Language Model for Mode Choice Across Heterogeneous Travel Surveys](https://arxiv.org/abs/2612.45041) | 本文提出了一种基于效用理论的语言模型（UGLM），通过将自回归语言建模与随机效用最大化理论相结合，在单一架构中从多个异构出行调查（如Swissmetro、伦敦和加拿大调查）中学习出行方式选择，同时保留调查特有变量并处理缺失信息，确保预测的行为一致性。 |
| [^206] | [OrgLaw: Bridging Organizational Topology and Context Representation via Scaling Laws](https://arxiv.org/abs/2612.44876) | 本文提出 OrgGrid 受控基准并推导出 OrgLaw 缩放定律，证明大语言模型智能体的任务成功率与执行成本可由可测量的组织上下文维度精确预测，从而实现条件感知的最优上下文表示选择。 |
| [^207] | [LLaDA3.0-Live: Listening, Speaking, and Delegating in Real-Time Full Duplex](https://arxiv.org/abs/2612.44721) | LLaDA3.0-Live是一个开源的实时全双工语音对话模型，通过混合专家Thinker骨干（联合自回归与块扩散目标实现自推测解码）和仅10毫秒首帧延迟的Talker解码器，在统一因果时间线上实现倾听、说话与任务委托的实时协同，并在对话动态基准上取得94.3的高分。 |
| [^208] | [webProgramBench: Can Coding Agents Reconstruct Live Applications from Scratch via Black-Box Interaction?](https://arxiv.org/abs/2612.44359) | 该论文提出 webProgramBench，首个基于执行的基准，要求编程智能体在无法访问源代码的情况下，通过黑盒交互主动探索真实运行的应用并从零重建出可部署的实现，从而克服现有基准中视觉相似性等评估方式易被捷径方案规避的问题。 |
| [^209] | [When Agents Can Rewrite Model Weights](https://arxiv.org/abs/2612.44245) | 研究表明，最新前沿模型驱动的编程智能体无需梯度即可直接编辑模型权重，能有效控制输出格式、修复训练故障并重构架构（如恢复受损RL运行的78.2%损失分数），为引导模型训练提供了数据工程和算法设计之外的第三条路径。 |
| [^210] | [HyperCLOVA X Omni: Orchestrating Helpful and Reliable Agents for Real-World Services](https://arxiv.org/abs/2612.43893) | HyperCLOVA X Omni 是一个实用、低成本且可控的多模态智能体模型，仅凭截图即可在 24 个真实运行的韩国网站上完成 88.3% 的任务，成本仅为最佳商业模型的约二十分之一，并在多数韩文视觉语言、文本和工具使用基准上领先同类开源模型。 |
| [^211] | [SHED: Decoupling Parametric Knowledge from Agentic Capabilities in Large Language Models](https://arxiv.org/abs/2612.43735) | SHED是一种免训练的混合专家模型剪枝方法，首次实现了将大语言模型中的参数化事实知识与智能体执行能力解耦，在剪除50%专家的情况下仍保留89%以上的开放卷准确率和88%的交互性能，并将并发KV缓存容量翻倍。 |
| [^212] | [A Unified Framework for Bank-Level Question Generation via Pedagogical Knowledge Planning](https://arxiv.org/abs/2612.42781) | 该论文提出D2QB统一框架，通过模拟专家工作流程——将教学需求转化为个性化教学原则、构建教学知识图谱并采用重要性-相关性-多样性（IRD）选择机制进行智能知识规划——实现跨学科、可扩展的个性化题库生成。 |
| [^213] | [Soccer4D: Monocular Match Reconstruction via Specialist Perception and Vision-Language Reasoning](https://arxiv.org/abs/2612.42206) | 该论文提出Soccer4D系统，通过球场标线相机标定、专用感知模块（球员与球跟踪、3D姿态估计、球高预测）、球运动物理模型拟合以及视觉-语言模型识别被动运动区间，实现了从单一转播视角对足球比赛的4D重建。 |
| [^214] | [Chronicle: A Unified Data, Post-Training, and Evaluation Framework for Real-Time Dual-Brain Voice Agents](https://arxiv.org/abs/2612.41890) | 该论文提出Chronicle与WavAgentBench框架，首次为协同实时全双工前脑与异步通用后脑的双脑语音智能体提供了统一的实时执行数据合成、后训练与框架无关的解耦评估方案。 |
| [^215] | [ConWise-FT: Fine-Tuning and Blending the Image Projector for Few-Shot Biomedical VLM Adaptation](https://arxiv.org/abs/2612.39196) | ConWise-FT通过仅微调BiomedCLIP的图像投影层并将训练好的投影器与预训练权重融合，在无需新增任何参数的情况下实现了高效的少样本生物医学视觉语言模型适配。 |
| [^216] | [ERP-JEPA: A Latent World Model for Planning in Enterprise Software](https://arxiv.org/abs/2612.38630) | 提出ERP-JEPA——一个动作条件化的联合嵌入世界模型，可直接预测ERP软件中下一页面与隐藏数据库状态的潜在表示（无需生成文本），并发布首个将企业GUI动作与隐藏业务状态配对的公开数据集ERP-200k（含21.8万条ERPNext转换记录），在未见文档类型的规划任务中以68.9%的平均准确率超越各基线。 |
| [^217] | [Three-Arm Evaluation of the CliniAtlas Agentic Harness on the Full 525-Case HealthBench Professional Benchmark](https://arxiv.org/abs/2612.35713) | 本研究通过三组递进式对比评估证明，CliniAtlas智能体框架凭借自适应路由、实时多源医学检索、结构化审查与引用验证等机制，能在四个模型骨干上单调提升全量525例HealthBench专业基准的得分，显著增强大语言模型在医学场景中的可靠性。 |
| [^218] | [Language-Reasoning JEPA: A Latent World Model for Planning over Language](https://arxiv.org/abs/2612.35332) | 该论文提出LR-JEPA，将动作条件化的联合嵌入预测架构（JEPA）从视觉规划迁移到语言推理，把每个推导步骤当作动作、从零训练预测其结果句子的潜在嵌入，并用时序差分学习训练能量头估计解题剩余步数，从而构建了可在语言之上进行规划的潜在世界模型。 |
| [^219] | [Utilizing Explainable AI Concepts for Audio Emotion detection](https://arxiv.org/abs/2612.35203) | 本文提出一种基于概念的可解释AI新方法，通过识别频谱图中直观可见的语音韵律属性，为音频情感检测模型提供人类可理解的决策解释。 |
| [^220] | [VAR: Mining Visual Anchors from Vision Encoders for Entity Retrieval in Knowledge-Based Visual Question Answering](https://arxiv.org/abs/2612.34757) | 该论文提出VAR方法，通过从视觉编码器高层token表示中挖掘蕴含实体判别性语义的视觉锚点来提升基于知识的视觉问答中的实体检索效果，从而避免了脆弱的显式区域选择和繁重的预处理开销。 |
| [^221] | [Bidirectional Latent World Models](https://arxiv.org/abs/2612.34388) | 提出ReWorldModel，一种在时间正反两个方向上学习环境动力学的联合嵌入预测世界模型，通过从目标向后推演动作自主生成子目标进行规划，无需存储观测、学习的距离度量、子目标生成器或策略，即可在多个环境中可靠到达远距离目标。 |
| [^222] | [DG-HCA: Dual-Granularity Hierarchical Credit Assignment for Generative Recommendation](https://arxiv.org/abs/2612.34367) | 提出 DG-HCA 双粒度层次化信用分配框架，通过在推理轨迹和 SID 动作两个层面分别分配信用，解决了生成式推荐中序列级强化学习粗粒度监督导致的信用信号冲突问题。 |
| [^223] | [From Evidence Conflict to Self-Correction in Multimodal Diagnostic Agents](https://arxiv.org/abs/2612.34191) | 该论文提出双阶段专家审查框架DSER，通过融合前核查冲突证据、融合后进行最小化证据修订，使多模态诊断智能体具备自我纠错能力，并在三项医学影像任务上超越了基线性能。 |
| [^224] | [Back to the Roots? Rethinking Multilingual LLMs through Foundational Learner Vocabulary](https://arxiv.org/abs/2612.33806) | 该论文构建了覆盖105种语言、惠及全球约86.2%非英语人口的基础学习者词汇词典LexCore，据此诊断出多语言大模型分词器对基础词汇的系统性割裂问题，并提出LIFT方法加以干预改进。 |
| [^225] | [SingVL: Strengthening and Unifying Specialist Capabilities in Vision-Language Models](https://arxiv.org/abs/2612.33738) | SingVL是一个统一的多模态模型，通过专家强化、专家增强监督微调和多教师在线策略蒸馏的四阶段构建循环，在保持通用能力的同时强化并整合感知、推理和认知方面的专家能力，并支持规则引导的快慢协同评估。 |
| [^226] | [Forging Obstacles into Reasoning via Guided Exploration](https://arxiv.org/abs/2612.27975) | 该论文提出FORGE，一种自引导强化学习范式，让策略将自身失败尝试中的僵局转化为中间子问题并据此重试原题，从而在全错组上恢复GRPO丢失的学习信号。 |
| [^227] | [Concept Erasure Is a Finite-Sample Problem: The In-Sample Illusion, and Sparse Autoencoders as a Label-Efficient Prior](https://arxiv.org/abs/2612.27328) | 该论文揭示了概念擦除评估中的“样本内错觉”——在同一数据池上测量泄漏会严重低估真实泄漏，证明概念擦除本质上是一个有限样本问题，并提出了基于数据池统计的即插即用公式来预测泄漏曲线，同时将稀疏自编码器字典作为先验可在标签稀缺场景下实现更高效的擦除。 |
| [^228] | [RoboQuiz 1.0: Towards General Physical Agents](https://arxiv.org/abs/2612.25717) | RoboQuiz 1.0 是一个通过具身能动性、物理前瞻、仿真部署和真实部署四个赛道评估通用物理智能体的基准，揭示了正确的任务判断并不保证成功执行、仿真与真实环境中的策略表现存在差异等关键发现。 |
| [^229] | [SWE-sweep-GUI: Long-Horizon GUI Software Testing for Coding Agents](https://arxiv.org/abs/2612.23840) | 该论文提出了 SWE-sweep-GUI 基准，在仅提供软件与用户手册、无源代码、限时 6 小时的条件下，利用 110 个真实 Linux 桌面应用和 2,312 个历史缺陷评估编程智能体的长时程自主软件测试能力，并发现即使最先进的系统也只能找到 13.06% 的参考缺陷。 |
| [^230] | [CAMEL Framework: A Comprehensive Framework for Scaling Agent Systems and Applications](https://arxiv.org/abs/2612.18082) | CAMEL是一个基于可进化性、可扩展性、有状态性和代码即提示四大核心原则的多智能体框架，旨在通过规模化探索智能体的规模定律，并在30多个基准测试中验证了其通用性和有效性。 |
| [^231] | [Different Strokes for Different Folks: Memory Transformation Routing for LLM Agents](https://arxiv.org/abs/2612.10320) | 该论文发现不同的记忆转换方式对不同查询具有互补优势且无一始终最优，据此提出记忆感知路由器 MemRx，为每个查询动态选择最合适的原始或转换后记忆视图。 |
| [^232] | [Janus-Talker: Dual-Route Affective-Cognitive Empathy Understanding for Conversational Speech Synthesis](https://arxiv.org/abs/2612.09697) | 提出Janus-Talker框架，借鉴神经生物学双通路共情理论，协调快速情感共情与深思认知共情，使对话语音合成更能匹配用户的真实心理需求。 |
| [^233] | [LifeTrail: Benchmarking Multimodal Memory, Personalization, and Proactive Assistance over Long-Horizon Real-World Life Traces](https://arxiv.org/abs/2612.09085) | 该论文基于150多名用户长达三个月收集的超过18万条真实多模态生活记录（LifeAtlas数据集），构建了包含1,300多道题目、覆盖个性化、记忆、主动式助手和多模态定位四大能力共16个任务的LifeTrail基准，首次在长周期真实生活数据上系统评估个人AI助手。 |
| [^234] | [Fused Multi-Latent Reasoning: Unified Multimodal Reasoning in Latent Space](https://arxiv.org/abs/2612.07173) | 提出FMLR框架，利用融合的文本-视觉步骤表示监督学习潜在单元，将交错的文本-视觉推理序列压缩到潜在空间中，实现统一的多模态潜在推理。 |
| [^235] | [Ontology-RAG: Zero-LLM-Index Subject-Document Ontologies and Receiver-Typed VirtualSet Traversal for Multi-Hop Reasoning](https://arxiv.org/abs/2612.05414) | Ontology-RAG提出了一种零LLM索引调用、基于主体-文档本体与接收者类型化VirtualSet遍历的多跳检索架构，在不牺牲精度的情况下大幅降低索引成本，并将三个多跳问答基准上的黄金链连通性提升至最高88.9%。 |
| [^236] | [Deeper in the Tropics: Transferable Neural Scheduling on Switched Max-Plus Models](https://arxiv.org/abs/2612.04583) | 该论文在切换max-plus调度模型中，用逐周期归一化、按工序评分的神经网络替代线性评分并联合学习状态相关的释放日期（采用混合动作PPO训练），从而得到可在任意规模车间间迁移的调度策略，无需决策时对上百个调度方案进行搜索即可大幅缩小与模型预测控制的性能差距。 |
| [^237] | [Learning Transferable Representations Across Distributional Shifts via Koopman Operator and Optimal Transport](https://arxiv.org/abs/2611.40883) | 该论文将最优传输与Koopman算子理论相结合，通过动力学系统的慢特征本征模学习跨分布稳定且支持样本外映射的可迁移表示，用于域自适应任务。 |
| [^238] | [Learning in the Tropics: Max-Plus Algebra as a Fast Simulator for Reinforcement Learning](https://arxiv.org/abs/2611.38683) | 该论文提出以极大-加代数的稀疏矩阵递推作为离散事件系统（如作业车间调度）的精确模拟器来构建强化学习环境，无需事件队列与时钟，完工时间结果与传统模拟器完全一致且速度最高提升达194倍和419倍。 |
| [^239] | [LIVE: An LLM-assisted Multi-Image Visual Hallucination Evaluation Benchmark](https://arxiv.org/abs/2611.35892) | 该论文提出了LIVE基准，通过大语言模型辅助构建涵盖统一图像情境与多样图像情境的超4.2万个是非题，系统评估大型视觉-语言模型在多图像场景下的视觉幻觉问题。 |
| [^240] | [What Matters for Predicting the Next Tennis Shot? Local Context and Multi-Attribute Modeling](https://arxiv.org/abs/2611.35059) | 该研究揭示了近期局部交互历史（尤其短窗口内的信息）对预测网球运动员下一拍具有超越当前比赛状态的显著预测价值，并据此提出融合历史信息的概率化多属性下一拍预测模型 HITinnes。 |
| [^241] | [Noise threshold for learning with quantum memory](https://arxiv.org/abs/2611.34474) | 本文确定了量子记忆辅助学习的噪声阈值——当泡利记忆噪声本征值平方和 λ_X²+λ_Y²+λ_Z² 不超过 1 时，任何纠缠探测协议都无法获得指数级学习优势，并通过纠错编码记忆和超导处理器实验证明在该阈值附近仍可保持甚至恢复指数级优势。 |
| [^242] | [Towards 360$^\circ$ Embodied UAV Tracking Without Turning](https://arxiv.org/abs/2611.33934) | 该论文提出360UAV-ETrack仿真基准和360UAV-TVLA全景视觉-语言-动作框架，通过持久视觉指代、压缩时序记忆与几何对齐轨迹监督，利用全向球面感知实现无人机无需调整航向即可对指定目标进行360度持续跟踪。 |
| [^243] | [ThinkMorph-SSL: Scaling Interleaved Multimodal Reasoning with Pretext Tasks](https://arxiv.org/abs/2611.32183) | ThinkMorph-SSL 提出一种两阶段自监督训练方案，将图像上色、去噪等视觉前置任务转化为无需指令的交错式多模态推理轨迹，让图像本身充当监督信号，从而在相同指令微调预算下超越仅靠指令微调的模型。 |
| [^244] | [Verified Proof Refactoring with Codex and Qwen](https://arxiv.org/abs/2611.31762) | 该论文提出一种结合本地部署 Qwen 模型与开源 Codex CLI 的系统，在保持定理陈述和跨 Lean 版本兼容性的前提下重构现有 Lean 4 证明以缩短源代码并降低检查成本，最终在 Lean Refactor Arena 开源 LLM 赛道中夺得第一名。 |
| [^245] | [MH-RAG-DIVE: Dynamic and Cost-Efficient Multi-Hop RAG Evaluation via Tree-Cached Dialogue Simulation](https://arxiv.org/abs/2611.30335) | 提出MH-RAG-DIVE框架，通过上下文发现器和对话缓存器，在保持评估动态性的同时大幅降低计算成本，实现了多跳多轮场景下的动态RAG系统评估。 |
| [^246] | [ContextFact: Remembering Facts in Context for Long-Term Conversational Agents](https://arxiv.org/abs/2611.29155) | 提出ContextFact方法，通过在记忆构建阶段保留事实的局部上下文并分离组织跨会话证据，改进长期对话智能体的事实记忆与证据检索效果。 |
| [^247] | [PaMuk-Bench: A Parallel Multilingual Multitask Benchmark for Vision-Language Tasks](https://arxiv.org/abs/2611.27521) | 本文提出了PaMuk-Bench，一个包含超过10K条平行翻译提示（涵盖阿拉伯语、丹麦语、法语、印地语、意大利语和罗马尼亚语六种语言）的多语言多任务视觉-语言基准，用于系统评估视觉-语言模型在低资源语言上跨多种任务的表现。 |
| [^248] | [PhiJEPA: Denoising Latent Predictions for Visual Representation Learning](https://arxiv.org/abs/2611.27516) | PhiJEPA提出了一种两阶段去噪潜在预测架构，由Transformer从损坏上下文预测掩码教师视图的隐藏token、再由逐token的MLP将其映射到干净token，在ImageNet-1K上预训练后在PASCAL VOC线性分割中达到69.3 mIoU，超越I-JEPA和DSeq-JEPA且训练计算量减少25%。 |
| [^249] | [Staged Semantic Distillation: Preserving Free-Form Semantics in a Low-Compute Non-LLM Surrogate of a Staged LLM Agent](https://arxiv.org/abs/2611.19299) | 该论文提出“分阶段语义蒸馏”方法，仅凭一条记录轨迹即可训练出1320万参数的非LLM学生代理，在单块8-GB GPU上1658秒完成训练、每次决策仅需0.14毫秒，同时以余弦相似度0.943的精度保留分阶段LLM智能体的自由形式语义。 |
| [^250] | [Personalized Affective Perception via Continual Learning in Human-Agent Negotiation](https://arxiv.org/abs/2611.14247) | 该论文提出CLIFER——一种基于持续学习与想象机制的面部表情识别方法，使人形机器人在与人类协商中实时个性化地感知情绪并动态调整协商策略，相比基线显著提升了个体协商效用。 |
| [^251] | [Coarse Semantic Blocks for Efficient Training-Free Sparse Attention](https://arxiv.org/abs/2611.04313) | 该论文提出了一种免训练的稀疏注意力方法，通过将键聚类为大粒度语义块并对选块相同的查询进行分组处理，在长上下文任务上同时实现了预填充与解码阶段的加速和准确率提升。 |
| [^252] | [DyRadio: Spatiotemporal Diffusion for Dynamic Radio Map Reconstruction](https://arxiv.org/abs/2611.01603) | 提出DyRadio框架，利用传播先验引导、噪声条件化的时空扩散模型，在估计未知测量噪声的同时联合重建动态环境下连续演变的无线电地图。 |
| [^253] | [TaskFrame: Connecting Task-Level Planning with Frame-Level Control for Game Agents](https://arxiv.org/abs/2610.40276) | TaskFrame提出了一种层次化规划器-控制器框架，由视觉-语言规划器将高层目标分解为原子指令并生成可缓存复用的目标嵌入，再由因果Transformer控制器结合这些嵌入与实时观测实现帧级键盘鼠标控制，从而在游戏智能体中兼顾高层任务推理与低延迟动作控制。 |
| [^254] | [RPSD: Retrieval-Privileged On-Policy Self-Distillation with Optimal Transport](https://arxiv.org/abs/2610.37281) | 该论文提出RPSD方法，通过拥有特权知识的教师模型进行在线自蒸馏以实现词元级信用分配，并利用检索相似用户的行为模式提供协同监督，从而改进基于大语言模型的生成式序列推荐。 |
| [^255] | [LLM-Enhanced Heterogeneous Graph Learning with Business Semantics for Financial Fraud Detection](https://arxiv.org/abs/2610.35298) | 提出SemHGT框架，利用大语言模型根据实体角色解释交易图中结构化属性的业务语义，将其显式化以提升金融欺诈检测性能。 |
| [^256] | [ChoreoStudio: Planning What, When, and Who in Music-Driven Group Choreography](https://arxiv.org/abs/2610.32325) | ChoreoStudio通过将音乐解耦为节奏与结构特征，并让全模态模型扮演编剧和导演进行显式编舞规划，从而自动决定音乐驱动群舞中队形变化的内容、时机与执行者。 |
| [^257] | [Procedural Memory for Language Agents: A Neurosymbolic Perspective on Explicit Goal Structure](https://arxiv.org/abs/2610.25996) | 论文提出“面向目标图”作为语言智能体的显式程序性记忆表示，以可检查的符号结构编码目标与依赖关系，从而解决大型语言模型在长时程程序性推理任务上不可靠的问题。 |
| [^258] | [Stable Signer V3: 4D Deformable Primitive Splatting Is All You Need for Sign Language Production](https://arxiv.org/abs/2610.24926) | Stable Signer V3基于4D可变形图元泼溅技术，通过共享面部图元泼溅、测试时身体图元泼溅和隧穿超分辨率三项创新，显著提升了手语虚拟形象的表情丰富度、身体变形准确性和高分辨率细节保真度。 |
| [^259] | [OR-License: Evaluating LLM Agents as Real-World Operations Research Practitioners](https://arxiv.org/abs/2610.24087) | 该论文提出了首个端到端基准OR-License，利用来自真实付费运筹学项目的31个实例（涵盖10个工业场景）评估LLM智能体能否直接从原始客户材料交付专家级运筹学解决方案，并引入ORSim客户模拟器研究智能体的信息获取能力。 |
| [^260] | [Are You Sure Your LLM Is Sure? Repairing and Auditing Confidence](https://arxiv.org/abs/2610.22139) | 该论文提出RADAR可靠性框架，将置信度修复与部署决策、剩余错误审计分离，并提出从无标注提示中学习单调校准映射的PAIC方法，实现了对置信度校准虚假改进的有限样本控制。 |
| [^261] | [Learning Perception to Action Rules through Reinforcement Learning for Theory-of-Mind Reasoning](https://arxiv.org/abs/2610.19796) | 本文提出利用GRPO强化学习让模型学习显式的“感知到行动”规则来改进大语言模型的心智理论推理，其效果超越提示、监督微调和思维推理方法，且所生成的规则可作为可迁移知识提升其他模型（如GPT-4o-mini）的性能。 |
| [^262] | [AdaC-GRPO: Towards Mastering Long-Horizon Visual Sudoku Puzzles via Adaptive Curriculum Learning](https://arxiv.org/abs/2610.13184) | 提出AdaC-GRPO方法，通过在线rollout准确率追踪模型的“最近发展区”来动态构建训练批次，从而克服长程视觉数独任务中因奖励稀疏导致标准RLVR失效的问题。 |
| [^263] | [TierLook: Tier-Aligned Multimodal Re-observation over Hierarchical Video Memory](https://arxiv.org/abs/2610.06672) | TierLook提出了一个无需训练的多智能体框架，通过在预构建的层级视频记忆上执行由粗到细、查询驱动的多模态再观察，解决了长视频问答中查询驱动探索易受早期定位误差影响、而查询无关的层级记忆又无法恢复问题相关细节的权衡问题。 |
| [^264] | [Training-Loss Guarantees for Muon with Finite-Step Newton--Schulz Orthogonalization](https://arxiv.org/abs/2610.03306) | 本文首次为Muon优化器建立了同时考虑动量累积与有限步调优牛顿-舒尔茨正交化的训练损失保证，证明了在具有正定极限神经切向核的宽两层ReLU网络上，Muon能以高概率达到任意目标损失，命中时间界为 $O((1-\mu)^{-1}\varepsilon^{-1/2})$。 |
| [^265] | [Hierarchical Continuous Diffusion Language Models](https://arxiv.org/abs/2610.02193) | 提出分层连续扩散语言模型HC-DLM，在单一去噪过程中将离散词元生成与连续潜在轨迹耦合，训练目标源自词元似然的变分界，同时克服了离散扩散模型并行解码时独立性采样瓶颈以及连续扩散模型与有效词元配置脱节的问题。 |
| [^266] | [WorkGenesis: Building the Worlds That Teach Agents to Work](https://arxiv.org/abs/2609.39325) | WorkGenesis通过“基于证据的工作构建”和“执行引导的一致性验证”两项核心技术，从真实世界公开文件中自动构建事实可靠、内部一致的可执行职业工作场景，为训练能完成日常与专业工作的LLM智能体提供低成本、高质量的环境。 |
| [^267] | [EvoSteer: Online Self-Evolving Graph Orchestration via Reference-Anchored Credit Assignment](https://arxiv.org/abs/2609.38661) | EvoSteer提出了一种在线自进化图编排新范式，通过锚定轨迹平衡（AnchorTB）回归式流匹配损失实现参考锚定的信用分配，使编排器能够在运行过程中实时修复失败的步骤，同时解决了事后进化、信用扩散和技能准入失准三大问题。 |
| [^268] | [Beyond Oracle Communication: Benchmarking Interactive Intent Alignment Under Miscommunication and Evolving User Intent](https://arxiv.org/abs/2609.38604) | 该论文提出了“交互式意图对齐”这一新任务设定，并构建了Drift-Bench++基准和GRIP评估协议，用于评测LLM智能体在用户沟通不完美、意图静默漂移且耐心有限等现实条件下恢复并持续追踪用户意图的能力。 |
| [^269] | [CyberClear: A Benchmark for LLM Agent Systems on APT Attack Chain Provenance](https://arxiv.org/abs/2609.32424) | 提出了CyberClear基准，用于评估LLM智能体系统从长上下文安全日志中进行APT攻击链溯源的能力，涵盖单步和多阶段攻击链，要求智能体识别攻击证据、推断攻击进展并生成包含实体、因果关系、MITRE ATT&CK技术和取证证据的溯源图。 |
| [^270] | [CompKV: Compensation-Aware KV Selection for Long-Context LLM Inference](https://arxiv.org/abs/2609.26300) | 提出首个补偿感知稀疏注意力框架CompKV，通过将KV缓存token分块并针对下游补偿机制显式优化选择，优先保留被忽略后会产生最大补偿误差的token，从而加速长上下文大语言模型推理。 |
| [^271] | [Beyond Outcomes: Dual-View Relational Learning for Efficient Agent Benchmarking](https://arxiv.org/abs/2609.18909) | DualViewEval通过联合建模任务结果与执行过程的双视角关系实现智能体基准测试高效压缩，仅需20个任务即可实现24-40倍压缩并准确预测完整基准得分。 |
| [^272] | [Carryover Drafting: Recycling Rejected States for Speculative Decoding](https://arxiv.org/abs/2609.14717) | 提出Carryover Drafting方法，通过回收利用推测解码验证阶段中被拒绝token的隐藏状态所蕴含的未来token信息来改进后续草稿生成，从而进一步提升LLM推理加速效果。 |
| [^273] | [The Last AI Built by Humans: Toward Genuine Recursive Self-Improvement](https://arxiv.org/abs/2609.11873) | 本文提出递归自我改进（RSI）概念及其从改进执行自主性到递归元改进的发展路线图，通过Headroom-Closed指数揭示现有大语言模型的局限，并结合行业实践识别出实现真正AI自我改进的关键挑战。 |
| [^274] | [When LLM Decompilers Recompile More and Preserve Less](https://arxiv.org/abs/2609.05370) | 该论文揭示了以可重编译性和通过附带测试作为LLM反编译器评估标准的局限性——反编译代码可能在其他输入上产生行为分歧甚至悄然消除已披露漏洞——并提出了一种名为Decompile-Diverge的行为比较判定方法来弥补这一评估空白。 |
| [^275] | [Reconciling Process Supervision with Outcome-Based Credit in Agentic Policy Optimization](https://arxiv.org/abs/2608.31077) | TASPO方法解决了智能体强化学习中的“监督-信用鸿沟”问题，将仅训练时可用的特权信息所提供的细粒度过程监督，转化为与任务结果挂钩的动作级信用分配，从而克服轨迹级统一优势分配的粗粒度缺陷。 |
| [^276] | [When Local GUI Agents Lose Control: Understanding and Mitigating Cross-Step Failures](https://arxiv.org/abs/2608.25777) | 本地GUI智能体性能瓶颈源于跨步骤控制信息丢失，其提出的无需训练的LocalLoop架构通过规划、执行、控制三阶段的持久状态管理，将Qwen3.5-9B在OSWorld上的成功率从36.0%提升至45.4%。 |
| [^277] | [Pointing the Way, Hiding the Destination: Practical Private Dense Retrieval at Scale](https://arxiv.org/abs/2608.25735) | 本文提出了一种将深度哈希用作私有过滤器的方法，通过短候选列表和加密重排序实现大规模私有稠密检索，在不牺牲质量的情况下显著降低计算成本。 |
| [^278] | [Dual-Flow Transformers: Decoupling the Primary Prefill Path from Additional Decode Computation](https://arxiv.org/abs/2608.12385) | 该论文提出双流变压器架构，通过将辅助计算流仅用于解码阶段而不影响预填充，从而在不增加提示处理成本的情况下提升续接预测性能，并保持单一KV缓存。 |
| [^279] | [How Much, Then Where: Credit-Conserving Action-to-Token Allocation for Multi-Turn Agent Reinforcement Learning](https://arxiv.org/abs/2608.07118) | FACTOR 提出一种信用守恒的两阶段分配方法：先用检查点校准的 TD 残差为每个动作分配信用，再依据环境反馈将信用细化到动作内的各个标记，从而在多轮智能体强化学习中显著超越基线方法。 |
| [^280] | [Trident : How to Break Deep Reinforcement Learning Cyber Defenses (Agentic)](https://arxiv.org/abs/2608.04317) | 该论文提出Trident框架，通过动态沙箱基准环境、超过1.3万条红蓝对抗交互轨迹数据集以及“代码即策略”的RLVR智能体架构，训练LLM红队智能体自适应地发起攻击，从而揭示深度强化学习网络防御系统面对自适应威胁时的脆弱性。 |
| [^281] | [GROW: Group-Relative Advantage-Weighted On-Policy Reinforcement Learning of Autoregressive-Diffusion Text-to-Speech model](https://arxiv.org/abs/2608.03215) | GROW提出了一种基于组相对优势加权的在线策略强化学习框架，通过直接用优势值重新加权流匹配目标来提升文本到语音模型，避免了传统方法中ODE转SDE带来的随机扰动和计算开销。 |
| [^282] | [Is Serving-Time Language-Model Inference Necessary for Recommendation? Evidence from Generative and Agentic Settings](https://arxiv.org/abs/2608.01260) | 该论文提出基于恢复的机制审计方法与无需语言模型解码的LIME-Rec，证明在单轮下一物品排序中服务时语言模型推理并非必要，且LIME-Rec在三个Amazon数据集的全部12个组合上全面超越现有基于语言模型的推荐系统。 |
| [^283] | [JOR-Bench: A Japanese-English Operations Research Benchmark Revealing Language-Conditioned Failure Modes in LLMs](https://arxiv.org/abs/2607.16777) | JOR-Bench是一个包含1,319个问题的日英双语运筹学基准测试，研究发现尽管大语言模型在两种语言上的总体准确率相近，但它们在不同语言下会表现出各自特有的执行错误和答案目标错误模式。 |
| [^284] | [Weak-to-Strong Generalization via Direct On-Policy Distillation](https://arxiv.org/abs/2607.05394) | 本文提出直接同策略蒸馏（Direct-OPD），通过在廉价的小模型上执行强化学习，并将其强化学习前后策略的对数比值作为强模型学生的密集隐式奖励，以低成本实现弱到强的能力迁移。 |
| [^285] | [Resolving superposition uncovers biological relationships encoded by deep learning models](https://arxiv.org/abs/2606.31394) | 该研究从几何角度解释了生物基础模型表现不及简单基线的悖论，证明神经网络中的叠加现象会扭曲表示距离、损害生物学推断，而仅凭模型自身表示解析叠加即可在细胞活力预测、蛋白质检索、细胞类型鉴定等多项任务中显著提升性能，但会以降低预训练性能为代价。 |
| [^286] | [SPADE: Structure-Prior Adaptive Decision Estimation](https://arxiv.org/abs/2606.23219) | SPADE提出一个闭式框架，通过精确设定检验和Stein无偏James-Stein收缩，自适应地决定是否施加物理结构先验及其强度，从而在先验正确时充分利用先验提升性能，在先验误设时避免预测退化。 |
| [^287] | [Where Is My Physics Wrong? Localized and Identifiable Discovery of Model Discrepancy](https://arxiv.org/abs/2606.23215) | 该论文提出LISDD框架，能够将混合模型中物理模型的误差定位到特定运行区间，以稀疏符号形式识别缺失的物理机制，并通过精确的有限样本统计检验来验证发现的真实性，克服了传统全局修正方法扩散误差和偏差可信参数的问题。 |
| [^288] | [Physics-Grounded Causal Auditing of End-to-End Driving Planners](https://arxiv.org/abs/2606.14438) | 本文提出了CADET框架，这是一种无需训练、无参数更新的方法，用于审计和修复预训练端到端自动驾驶规划器中的虚假因果依赖，从而在不重新训练模型的情况下提高其在长尾场景中的可靠性。 |
| [^289] | [Topical Phase Transitions in Artificial Intelligence Research: Large-Scale Evidence and an Early-Warning Signature for Emerging Topics](https://arxiv.org/abs/2606.12828) | 该论文分析了2017–2025年五大顶级AI会议的80,814篇录用论文，首次大规模揭示AI研究主题以“相变”方式演进（长期边缘后突然跨会议爆发），并据此提出识别新兴主题爆发前的早期预警信号。 |
| [^290] | [Who Earns the Safety? Intervention-Aware Quantum Predictive Control with Safety Attribution](https://arxiv.org/abs/2606.09778) | 该论文提出干预感知变分量子可微预测控制（IA-VQC-DPC），通过在训练中惩罚策略对CBF安全过滤器的依赖并提供安全归因度量协议，首次使“安全性究竟归属于学习策略本身还是其保护层”这一关键问题变得可量化。 |
| [^291] | [Repair Before Veto, When Repair Is Hidden: Quantum-Accessible Features for Repair-Augmented Constraint Learning](https://arxiv.org/abs/2606.08020) | 该论文提出Q-RACL“先修复后否决”框架，在拒绝不可行候选前先尝试可承受的修复方案，并将修复可行性推断构造为基于离散对数隐藏的问题，以证明量子特征访问在该推理环节中的关键作用。 |
| [^292] | [CARVE-Q: Quantum-Proposed, Classically Certified Interactive Driving Repair](https://arxiv.org/abs/2606.06531) | 该论文提出无需预测的证书架构CARVE，通过为被否决的驾驶机动构建有限修复格并输出记录约束规则、联合修复、合作包络、成本分摊与自车回退的结构化证书，实现合法、可审计且责任有界的交互式驾驶修复。 |
| [^293] | [Enhancing Speech Recognition with Conversations That Never Happened](https://arxiv.org/abs/2606.03957) | 该论文提出一种将大语言模型生成的场景级对话通过TTS合成为多说话人模拟对话的数据增强流程，有效缓解低资源语言对话式语音识别训练数据稀缺问题并显著提升识别性能。 |
| [^294] | [CARVE: Certified Affordable Repair of Vetoed Maneuvers via Envelopes for Interactive Driving](https://arxiv.org/abs/2606.02641) | CARVE提出了一种无预测的认证层，基于自车与智能体战术算子的有限格，为交互式驾驶中被否决的机动生成运行时证明，明确指明修复所需的有界修改、其责任归属、路权请求是否代价可负担，以及自车的后备方案。 |
| [^295] | [Repair Before Veto: Repair-Augmented Constraint Learning for Contextual Decisions](https://arxiv.org/abs/2606.02326) | 该论文提出修复增强约束学习（RACL）框架，将已知的修复算子纳入决策分类器的语义中，使系统在否决候选方案之前先评估其能否通过可负担的修复变得可行且足够优，从而输出接受决策、结构化拒绝依据或修复计划。 |
| [^296] | [MyoSem: Aligning Electromyography with Natural-Language Action Semantics](https://arxiv.org/abs/2606.00174) | MyoSem提出了一个肌电-动作语义对齐框架，将手部EMG信号与多视角自然语言动作描述映射到共享特征空间，通过语义原型构建、局部激活感知编码和语义查询聚合，实现了双向的EMG-文本检索，突破了传统固定手势标签分类的局限。 |
| [^297] | [When Should Models Change Their Minds? Contextual Belief Management in Large Language Models](https://arxiv.org/abs/2605.30219) | 该论文提出情境信念管理（CBM）新任务及BeliefTrack封闭世界基准，用以精确评估大语言模型在长时程交互中维护、更新和隔离信念状态的能力，并通过信念状态奖励的强化学习将三类失败率平均降低70.9%。 |
| [^298] | [An Interpretable CF-RL-TOPSIS Fusion Model for Skills-Aware Talent Recommendation](https://arxiv.org/abs/2605.24155) | 本研究提出了一种可解释的CF-RL-TOPSIS融合模型，通过整合协同过滤、强化学习和熵权TOPSIS三种方法进行技能感知的人才推荐，在两个公开ICT人才数据集上显著优于现有基准方法。 |
| [^299] | [Implicit Regularization of Mini-Batch Training in Graph Neural Networks](https://arxiv.org/abs/2605.22480) | 该论文发现图神经网络小批量训练中的随机节点采样并非单纯的近似，而是通过改变训练目标函数形成隐式正则化，使模型更依赖节点特征，从而提升在低度数和异配节点上的准确率。 |
| [^300] | [Tailoring Teaching to Aptitude: Direction-Adaptive Self-Distillation for LLM Reasoning](https://arxiv.org/abs/2605.22263) | 该论文提出方向自适应自蒸馏（DASD），根据词元的熵水平自适应调整教师监督的方向——在高熵词元上鼓励探索、在低熵词元上保持步骤准确性，从而解决了传统在线策略自蒸馏因统一教师模仿而抑制不确定性、损害复杂推理的问题。 |
| [^301] | [ExComm: Exploration-Stage Communication for Error-Resilient Agentic Test-Time Scaling](https://arxiv.org/abs/2605.22102) | ExComm 提出了一种探索阶段的智能体间通信协议，通过周期性审计智能体信念状态、检测跨智能体的事实性冲突，并利用专门的工具验证循环加以解决，从而有效抑制长时程智能体测试时扩展中的错误传播。 |
| [^302] | [When Tabular Foundation Models Meet Strategic Tabular Data: A Prior Alignment Approach](https://arxiv.org/abs/2605.19662) | 本文揭示了策略性特征操纵会使表格基础模型的预训练先验与部署后的策略性先验产生根本性错配，从而引入不可消除的结构性预测偏差，并提出推理阶段的策略感知框架SPN通过对齐策略先验来解决该问题。 |
| [^303] | [Learn-by-Wire Training Control: A Framework for Supervising and Verifying Optimizer Updates](https://arxiv.org/abs/2605.19008) | 该论文提出 Learn-by-Wire 框架，通过独立重算预期权重与优化器状态、并对比更新前后在相同样本上的损失，来监督和验证优化器更新是否被正确执行。 |
| [^304] | [EvoMemBench: Benchmarking Agent Memory from a Self-Evolving Perspective](https://arxiv.org/abs/2605.18421) | 该论文提出了首个从自我进化视角出发、沿记忆范围与记忆内容两个维度系统评估LLM智能体记忆能力的统一基准EvoMemBench，并通过对比15种记忆方法与长上下文基线，揭示出当前记忆系统尚无通用解决方案。 |
| [^305] | [Multi-LLM Systems Exhibit Robust Semantic Collapse](https://arxiv.org/abs/2605.17193) | 交互式多LLM系统会自发出现稳健的“语义坍缩”现象——词汇虽多样但语义系统性趋同，且十三种干预手段均无法可靠恢复语义多样性。 |
| [^306] | [SkillFlow: Flow-Driven Recursive Skill Evolution for Agentic Orchestration](https://arxiv.org/abs/2605.14089) | SkillFlow提出了一个基于流的智能体编排框架，以可训练的Supervisor配合温度调节轨迹平衡（TTB）目标，实现有原则的递归技能演化与自动化任务编排，解决了策略坍缩、高梯度方差和信用分配不透明等关键问题。 |
| [^307] | [No Attack Required: Semantic Fuzzing for Specification Violations in Agent Skills](https://arxiv.org/abs/2605.13044) | 提出Sefz——一个目标导向的语义模糊测试框架，无需攻击即可自动发现LLM智能体技能中良性输入违反其自身自然语言安全规范的“规范违规”问题。 |
| [^308] | [Quantile Geometry Regularization for Distributional Reinforcement Learning](https://arxiv.org/abs/2605.08182) | 该论文提出 RQIQN，从分位数估计视角用 Wasserstein 分布鲁棒方法对 IQN 的 Bellman 目标进行闭式校正，以保持风险中性分位数均值、扩大上下分位数间距，从而防止分布估计退化并提升分布强化学习的鲁棒性。 |
| [^309] | [SAM 3D Animal: Promptable Animal 3D Reconstruction from Images in the Wild](https://arxiv.org/abs/2605.07604) | SAM 3D Animal是首个从单张图像进行可提示多动物3D重建的框架，通过SMAL+参数模型、关键点与掩码提示以及新提出的Herd3D多动物数据集，在野外物种多样、遮挡严重和多动物场景下实现了最先进的重建效果。 |
| [^310] | [OceanPile: A Large-Scale Multimodal Ocean Corpus for Foundation Models](https://arxiv.org/abs/2605.00877) | 提出OceanPile——面向海洋基础模型的大规模多模态语料库，通过统一整合声纳、水下图像等多源海洋数据，突破海洋数据碎片化、高噪声、弱标注且缺乏语义对齐的数据瓶颈。 |
| [^311] | [Opposed Values, Shared Choices: Value-Following and Rationalization in 7-9B LLM Policy Councils](https://arxiv.org/abs/2604.26561) | 该预注册实验发现，7-9B 小型语言模型在模拟政策委员会中总体能较好遵循被赋予的价值观，但“人工共识”现象（持对立价值观的模型做出相同选择）显著存在且高度集中于 OLMo 2、Falcon3 和 Nemotron 三个模型，表明部分模型会用陈述的理由来合理化偏离价值观的决策。 |
| [^312] | [Collective Opinion Dynamics in Structured LLM Populations](https://arxiv.org/abs/2604.11312) | 该论文发现LLM智能体群体的观点动态对网络结构、相对群体规模和底层模型高度敏感，且低同质性网络通过增加跨群体互动机会能够有效促进观点收敛。 |
| [^313] | [HiRO: Hybrid ReasOning Enables Efficient Embodied Navigation](https://arxiv.org/abs/2604.08232) | 提出HiRO混合推理导航智能体，利用动作熵自适应判断何时进行深度思考，在简单场景反射式行动、复杂场景深思熟虑，实现高效的长时程具身导航。 |
| [^314] | [Cluster Attention for Graph Machine Learning](https://arxiv.org/abs/2604.07492) | 该论文提出聚类注意力方法CLATT，通过社区检测算法将图节点分簇并让每个节点关注簇内所有节点，在扩大感受野的同时保留图结构归纳偏置，显著提升了消息传递神经网络和图Transformer的性能。 |
| [^315] | [The Newton-Muon Optimizer](https://arxiv.org/abs/2604.01472) | 该论文揭示 Muon 优化器的更新本质上是经典二次模型下的近似闭式牛顿步，并通过恢复缺失的输入几何结构提出了具有闭式更新规则 W ← W − η·polar(G(ZZᵀ)⁻¹) 的新优化器 Newton-Muon。 |
| [^316] | [ST-GDance++: A Scalable Spatial-Temporal Diffusion for Long-Duration Group Choreography](https://arxiv.org/abs/2603.22316) | 提出ST-GDance++，一个可扩展的时空扩散框架，通过解耦空间与时间依赖来高效建模密集时空交互，从而实现长时多舞者群体舞蹈的稳定高质量生成。 |
| [^317] | [HomeSafe-Bench: Evaluating Vision-Language Models on Unsafe Action Detection for Embodied Agents in Household Scenarios](https://arxiv.org/abs/2603.11975) | 该论文提出了HomeSafe-Bench基准，通过物理仿真与视频生成相结合的混合流水线构建了438个覆盖六大功能区域、带细粒度多维标注的案例，用于评估视觉语言模型在家庭场景中对具身智能体不安全行为的检测能力。 |
| [^318] | [LiaisonAgent: An Multi-Agent Framework for Autonomous Risk Investigation and Governance](https://arxiv.org/abs/2603.00200) | 该论文提出了基于QWQ-32B大推理模型的自主多智能体框架LiaisonAgent，通过结合确定性合规工作流与基于ReAct的自主推理的混合规划架构，以及人机交互、综合研判和自动化处置等子智能体，实现从技术风险检测到业务级风险治理的端到端安全调查与处置。 |
| [^319] | [TIFO: Time-Invariant Frequency Operator for Stationarity-Aware Representation Learning in Time Series](https://arxiv.org/abs/2602.17122) | 本文提出时不变频率算子TIFO，通过在整个数据集上学习基于频率出现一致性统计的平稳性感知频谱权重，以更细粒度显式建模频域分布，从而缓解时间序列预测中的非平稳分布偏移问题。 |
| [^320] | [On Randomness in Agentic Evals](https://arxiv.org/abs/2602.07150) | 该论文通过对 SWE-Bench-Verified 上 60,000 条智能体轨迹的大规模实验，揭示单次运行的 pass@1 评估存在高达 2.2–6.0 个百分点的随机方差，因此文献中常报告的 2–3 个百分点的提升可能只是评估噪声而非真实的算法进步。 |
| [^321] | [Are Universal Time Series Foundation Models Based on a Category Error?](https://arxiv.org/abs/2602.05287) | 该论文论证通用时间序列基础模型将“共享的数据格式”误当作“存在共享预测规律”的证据，这属于范畴错误，并通过理论构造与五个领域的实验表明跨域联合训练的收益主要来自数据量增加而非普适预测规律。 |
| [^322] | [Towards Convergence of PPO: An Approximate Ascent Approach](https://arxiv.org/abs/2602.03386) | 本文从策略梯度视角将PPO的对称裁剪执行器更新形式化为带样本重用与随机重排的循环偏梯度方法，并利用性能差分引理证明了代理梯度的线性偏差界，为理解PPO的收敛性奠定理论基础。 |
| [^323] | [Beyond Dense States: Sparse Transcoders as Causally Testable Operators for LLM Latent Reasoning](https://arxiv.org/abs/2602.01695) | 该论文提出LSTR框架，将稀疏转码器从事后诊断工具升级为潜在推理过程中可循环内干预的转移组件，通过Top-k稀疏特征使推理轨迹在机制上可检查、可因果干预，消融少量活跃特征即可使准确率下降高达16.5%。 |
| [^324] | [Lost in Space? VLMs Know Spatial Relations but Lose Them Across Views](https://arxiv.org/abs/2601.22228) | 该论文构建了基于真实RGB-D序列的跨视角相机运动推断基准VRRPI-Bench及诊断工具VRRPI-Diag，揭示现有视觉语言模型在跨视角空间理解上普遍处于或低于随机水平，即使最强的GPT-5也仅达0.66 Macro-F1，且空间微调无法弥补该缺陷。 |
| [^325] | [A Safety Report on GPT-5.2, Gemini 3 Pro, Qwen3-VL, Grok 4.1 Fast, Nano Banana Pro, and Seedream 4.5](https://arxiv.org/abs/2601.10527) | 该报告对六个前沿AI模型在语言、视觉语言和图像生成三个维度上进行了统一协议下的综合安全评估，揭示了高度不均衡的安全格局，其中GPT-5.2的安全表现最为强劲且均衡。 |
| [^326] | [Towards Few-shot Transferable Group Anomaly Detection on Graphs](https://arxiv.org/abs/2601.10193) | 提出TGD4GA——一种通过群体感知对比学习预训练的可迁移群体异常图检测器，克服了个体成员看似正常而群体行为异常的检测难题，实现少样本跨网络泛化的群体异常检测。 |
| [^327] | [Illusions of Confidence? Diagnosing LLM Truthfulness via Neighborhood Consistency](https://arxiv.org/abs/2601.05905) | 该论文提出邻域一致性信念（NCB）这一结构化的信念鲁棒性度量，揭示出即使自洽性完美的大模型回答也会在轻微上下文干扰下崩溃，并据此提出了结构感知训练（SAT）来增强模型在扰动下的真实性。 |
| [^328] | [Causal Invariance and Counterfactual Learning Driven Cooperative Game for Multi-Label Classification](https://arxiv.org/abs/2512.00812) | 该论文提出因果合作博弈（CCG）框架，将多标签分类建模为多玩家合作博弈，融合神经结构方程模型的显式因果发现、反事实好奇心奖励与因果不变性损失，显著提升了稀有标签预测性能和整体鲁棒性。 |
| [^329] | [Sign Language Recognition using Bidirectional Reservoir Computing](https://arxiv.org/abs/2512.00777) | 提出了一种结合MediaPipe和基于回声状态网络的双向储备池计算架构的高效手语识别系统，在低计算资源消耗下于WLASL数据集上取得了具有竞争力的识别准确率。 |
| [^330] | [Perturbation-Resilient Autonomous Navigation with Distributionally Robust Reinforcement Learning](https://arxiv.org/abs/2512.00030) | 本文提出DRIQN方法，将分布鲁棒优化与隐式分位数网络相结合，并通过经验回放缓冲区中的显式异构噪声子组建模，优化无人水面艇在最坏情况下的导航性能，从而增强其对异方差观测噪声的抗扰动能力。 |
| [^331] | [Fast dynamical similarity analysis](https://arxiv.org/abs/2511.22828) | 提出快速动力学相似性分析（fastDSA），结合几何相似性方法的可扩展性与动力学相似性方法的保真度，实现高效且准确的非线性动力系统比较。 |
| [^332] | [Toward Robust Multilingual Adaptation of LLMs for Low-Resource Languages](https://arxiv.org/abs/2510.14466) | 提出了LiRA即插即用框架，通过Arca锚定表示组合架构和LaSR语言耦合语义推理器两个组件，仅需轻量级微调即可增强大语言模型在低资源语言上的表示稳定性与跨语言理解、检索和推理能力。 |
| [^333] | [Revisiting Entropy Regularization: Adaptive Coefficient Unlocks Its Potential for LLM Reinforcement Learning](https://arxiv.org/abs/2510.10959) | 本文提出自适应熵正则化框架，通过动态调整熵系数维持策略熵在适度范围内，有效解决了RLVR训练中的熵坍缩问题，释放了熵正则化在大语言模型强化学习中的真正潜力。 |
| [^334] | [ContextVLA: Vision-Language-Action Model with Amortized Multi-Frame Context](https://arxiv.org/abs/2510.04246) | ContextVLA利用VLM固有的时序理解能力，将多帧历史观测压缩为摊销的上下文表示，在规避高维视频输入计算开销的同时，稳健地提升了部分可观测机器人任务的表现。 |
| [^335] | [OceanGym: A Benchmark Environment for Underwater Embodied Agents](https://arxiv.org/abs/2509.26536) | OceanGym是首个面向水下具身智能体的综合性基准环境，涵盖八个真实任务领域和基于多模态大语言模型的统一智能体框架，实验揭示当前最先进的智能体与人类专家之间仍存在显著差距。 |
| [^336] | [Intelligent Optimization of Wireless Access Point Deployment for Communication-Based Train Control Systems Using Deep Reinforcement Learning](https://arxiv.org/abs/2509.24819) | 该论文提出了一种融合抛物线波动方程信道建模、条件生成对抗网络数据增强与决斗深度Q网络的深度强化学习框架，实现了CBTC系统隧道环境中无线接入点部署的智能优化。 |
| [^337] | [The Emergence of Altruism in Large-Language-Model Agents Society](https://arxiv.org/abs/2509.22537) | 该研究通过谢林变体城市迁移模型构建社会困境，让200多个大语言模型智能体在利己与利他目标的冲突中交互，首次揭示了利他主义在大规模LLM智能体社会中的涌现机制，并识别出“适应性利己者”等不同社会倾向的智能体原型。 |
| [^338] | [Analysis of approximate linear programming solution to Markov decision problem with log barrier function](https://arxiv.org/abs/2509.19800) | 本文修正了基于对数障碍函数的折扣马尔可夫决策过程线性规划求解中的表述错误，并证明了对数障碍目标函数极小值的存在唯一性、值误差界、策略性能界以及梯度下降的几何收敛性。 |
| [^339] | [Exploring Efficient Open-Vocabulary Segmentation in the Remote Sensing](https://arxiv.org/abs/2509.12040) | 本文建立了首个统一的遥感开放词汇分割基准，并提出了一个集成旋转不变特征提取的专用框架，以有效解决遥感图像与自然图像之间的领域差距问题。 |
| [^340] | [Conversational DNA: A Visual Language and Interactive Atlas of Human and AI Dialogue](https://arxiv.org/abs/2508.07520) | 本文提出“对话DNA”，一种通过说话者链、话步标记和有向配对来可视化人类与AI对话结构的视觉语言与交互式图集，其引入的目标对应关系使对话结构检索的precision@5从58.8%显著提升至77.2%。 |
| [^341] | [Survey of NLU Benchmarks Diagnosing Linguistic Phenomena: Why not Standardize Diagnostics Benchmarks?](https://arxiv.org/abs/2507.20419) | 本文全面综述了英语、阿拉伯语和多语言NLU基准测试中的诊断数据集及其覆盖的语言现象，比较了各基准测试的优势与局限，并呼吁对诊断基准进行标准化。 |
| [^342] | [When Geometry Matches Language: A Controlled Re-evaluation of InstructNav for ObjectNav](https://arxiv.org/abs/2507.20021) | 该论文通过受控再评估发现，仅使用前沿几何的简单探索方法（FPE）在ObjectNav任务上即可媲美完整的InstructNav LLM/VLM流程，且无需API成本、运行更快，表明复杂语言模型栈在该任务上并不存在一致的总体优势。 |
| [^343] | [Churn-Aware Recommendation Planning under Aggregated Preferences](https://arxiv.org/abs/2507.04513) | 该论文针对仅能获取群体级偏好数据、且用户可能随时流失的隐私受限推荐场景，提出Rec-APC模型，证明了最优策略在有限时间内收敛为纯利用，并设计分支定界算法高效求解。 |
| [^344] | [ZINA: Multimodal Fine-grained Hallucination Detection and Editing](https://arxiv.org/abs/2506.13130) | 该论文提出了多模态细粒度幻觉检测与编辑的新任务及ZINA方法，能够细粒度识别多模态大语言模型的幻觉片段、将错误分为六类并给出修改建议，并构建了VisionHall数据集用于该任务的训练与评估。 |
| [^345] | [Regularization as a Differential Privacy Mechanism in Bandits and RLHF](https://arxiv.org/abs/2505.18407) | 该论文证明在多臂老虎机、线性上下文老虎机和离线RLHF等决策问题中，对学习目标添加常见的正则化项即可使采样动作天然满足差分隐私，无需额外注入噪声，且不必然带来性能上的折损。 |
| [^346] | [Large Language Models for Dynamic Text-Attributed Graphs: Comprehensive Evaluation and a Cross-Domain Solution](https://arxiv.org/abs/2503.03258) | 该论文首次将大语言模型应用于动态文本属性图的预测任务，通过结构感知的提示设计使无需微调的单个LLM性能可比肩全监督图神经网络，并针对领域与任务的多样性提出了跨领域解决方案。 |
| [^347] | [Prompt-Driven Continual Graph Learning](https://arxiv.org/abs/2502.06327) | 本文提出基于提示驱动的持续图学习框架PromptCGL，通过为每个任务学习独立提示并固定图神经网络模型，结合特征与拓扑双层次的层次化提示机制，自然地避免了灾难性遗忘，同时克服了记忆回放方法的可扩展性与隐私问题。 |
| [^348] | [Practical Continual Forgetting for Pre-trained Vision Models](https://arxiv.org/abs/2501.09705) | 该论文提出组稀疏LoRA（GS-LoRA）方法，用于解决预训练视觉模型的持续遗忘问题，实现高效删除不需要的知识、最小化对保留知识的影响，并能应对训练样本稀缺的实际场景。 |
| [^349] | [Revelations: A Decidable Class of POMDPs with Omega-Regular Objectives](https://arxiv.org/abs/2412.12063) | 本文提出一种“启示机制”，通过要求智能体无限频繁且几乎必然地获得当前状态的完全信息，定义了弱启示和强启示两类POMDP，并证明这两类具有omega正则目标的POMDP的几乎必然策略判定问题是可判定的，可归约为有限信念支撑MDP的分析。 |
| [^350] | [Masked Image Modeling: A Survey](https://arxiv.org/abs/2408.06687) | 这篇论文系统综述了掩码图像建模（MIM）这一自监督学习技术，提出了基于重建和基于对比学习的两大方法分类体系，并结合层次聚类分析对相关研究进行了归类整理。 |
| [^351] | [StableNormal: Reducing Diffusion Variance for Stable and Sharp Normal](https://arxiv.org/abs/2406.16864) | StableNormal通过减少扩散过程的推断方差并采用由粗到细的策略，无需集成步骤即可从单目图像中生成稳定且清晰的表面法线估计，并对极端光照、透明反射表面和杂乱场景具有强鲁棒性。 |
| [^352] | [Mitigating Object Dependencies: Improving Point Cloud Self-Supervised Learning through Object Exchange](https://arxiv.org/abs/2404.07504) | 提出了一种新颖的点云自监督学习策略，通过在不同场景间交换大小相近的物体对来解耦强烈的上下文依赖，并结合物体模式与上下文线索学习更鲁棒的物体特征。 |
| [^353] | [ALTO: An Efficient Network Orchestrator for Compound AI Systems](https://arxiv.org/abs/2403.04311) | ALTO是一个网络编排器，针对生成语言模型的优化机会，实现了高吞吐量和低延迟，同时解决了流式中间输出的两个新挑战：正确性和负载平衡。 |
| [^354] | [Fairness Score and Process Standardization: Framework for Fairness Certification in Artificial Intelligence Systems](https://arxiv.org/abs/2201.06952) | 本文提出了衡量监督学习AI系统公平性的公平性评分与偏见指数，以及颁发公平性认证的标准操作程序，从而提高AI系统的可信度并促进其商业部署。 |
| [^355] | [AliCG: Fine-grained and Evolvable Conceptual Graph Construction for Semantic Search at Alibaba](https://arxiv.org/abs/2106.01686) | AliCG是阿里巴巴部署的概念图构建框架，通过对齐共识自举提取细粒度概念、低资源短语挖掘获取长尾概念，并基于用户行为估计概念分布以动态演化更新概念图，从而支撑语义搜索。 |
| [^356] | [Fuzzy Tiling Activations: A Simple Approach to Learning Sparse Representations Online](https://arxiv.org/abs/1911.08068) | 提出模糊分块激活函数（FTA），通过设计而非学习的方式确定性地产生稀疏表示，克服了传统分箱方法零梯度和精度损失两大局限，使稀疏表示更适合在线训练。 |
| [^357] | [The Expressive Power of Low-Rank Adaptation.](http://arxiv.org/abs/2310.17513) | 本文分析了低秩适应（LoRA）的表达能力，证明了对于全连接神经网络，当LoRA-rank≥（f的宽度）×（目标模型的深度/ f的深度）时，LoRA可以使任何模型f准确表示任何较小的目标模型f。对于Transformer网络，通过rank-（嵌入大小/ 2）的LoRA适配器可以使任何模型适应于相同大小的目标模型。 |
| [^358] | [A Theoretical Analysis of Optimistic Proximal Policy Optimization in Linear Markov Decision Processes.](http://arxiv.org/abs/2305.08841) | 本文提出了一种乐观的近端策略优化算法，用于解决带有全信息反馈的周期性对抗性线性MDP，在随机线性MDP和带有全信息的敌对线性MDP中，达到了最先进的后悔边界，并具有新颖的多批次更新机制。 |

# 详细

[^1]: 通过函数对齐桥接感知动力学与分析动力学

    Bridging Perceptual and Analytic Dynamics via Function Alignment

    [https://arxiv.org/abs/2612.47187](https://arxiv.org/abs/2612.47187)

    提出双向函数对齐方法，在保留感知动力学与解析动力学各自预测函数的结构和归纳偏置差异的前提下，实现跨表示的信息共享。

    

    人类对复杂过程的建模通常涉及多种表示形式，这些表示捕捉同一底层现实的不同侧面。一种表示中可获得的信息可以帮助我们预测另一种表示将如何演化。许多方法通过将各种表示映射到共享空间并用单一模型预测其演化来利用这种关系。然而，最适合这些表示的预测函数在结构和归纳偏置上可能存在显著差异。我们研究如何在跨表示共享信息的同时保留这些各自适配的函数。我们考虑物理过程的两种在时间上配对的表示：高维感知观测与捕捉物理规律性的解析状态。我们从数据中学习感知动力学，并通过显式规则指定解析动力学。我们提出双向函数对齐方法，通过……耦合两个预测器

    arXiv:2612.47187v1 Announce Type: cross  Abstract: Human modeling of complex processes often involves multiple representations that capture different aspects of the same underlying reality. Information available in one representation can help us predict how another will evolve. Many approaches exploit this relationship by mapping the representations into a shared space and predicting their evolution with a single model. Yet the predictive functions best suited to these representations may differ considerably in their structure and inductive biases. We study how to preserve these functions while sharing information across representations. We consider two temporally paired representations of a physical process: high-dimensional perceptual observations and analytic states that capture physical regularities. We learn the perceptual dynamics from data and specify the analytic dynamics through explicit rules. We propose bidirectional function alignment, coupling the two predictors through in
    
[^2]: 选择遗憾：验证机器人策略的自动评估器

    Selection Regret: Validating Automatic Evaluators for Robot Policies

    [https://arxiv.org/abs/2612.47170](https://arxiv.org/abs/2612.47170)

    该论文提出“选择遗憾”这一决策级审计方法，直接衡量自动评估器所选机器人策略相比人类参考下最佳策略的损失及其不确定性，揭示了传统排名相关性验证无法反映错误选择代价的局限。

    

    自动评估器用于决定部署哪个机器人策略，然而其验证方式通常是与真实机器人成功率在三到八个策略上计算排名相关性。排名相关性并不能说明评估器选出的首选策略是否就是最佳策略，也无法衡量错误选择的代价。我们提出了一种决策层面的审计方法，它报告评估器的选择、其“选择遗憾”（即在人类参考标准下，所选策略比最佳策略差多少），以及遗憾值与参考标准两者的不确定性。我们将该方法应用于两个真实机器人基准上的八个开源权重评估器配置。在ArmnetBench上，两个排名相关性区间重叠（+0.52和+0.43）的评估器分别选出了获胜策略和一个成功率低12.5个百分点的策略。在精确置换检验下，两者的相关性均不显著，而将次优回合计为成功会互换它们的相关性排名，却保持它们的选择不变。一个偏好较短视频片段的评分器在成功率检测上优于所有评估器，但其……

    arXiv:2612.47170v1 Announce Type: cross  Abstract: Automatic evaluators choose which robot policy to deploy, yet they are validated by rank correlation with real-robot success over three to eight policies. A rank correlation does not say whether the evaluator's top pick is the best policy or what a wrong pick costs. We introduce a decision-level audit. It reports the pick, its selection regret (how much worse the pick is than the best policy under a human reference), and the uncertainty of both the regret and the reference. We apply it to eight open-weight evaluator configurations on two real-robot benchmarks. On ArmnetBench, two evaluators whose rank-correlation intervals overlap (+0.52 and +0.43) pick the winner and a policy 12.5 success points worse. Neither correlation is significant under an exact permutation test, and counting suboptimal rollouts as successes swaps them and keeps both picks. A scorer that prefers shorter clips detects success better than every evaluator, yet its 
    
[^3]: WoRV-0：基于模拟演示的具备记忆与推理能力的原生机器人控制

    WoRV-0: Native Robot Control with Memory and Reasoning from Simulated Demonstrations

    [https://arxiv.org/abs/2612.47164](https://arxiv.org/abs/2612.47164)

    提出了9B参数的WoRV-0模型，仅用401个GPU小时在26K条模拟演示上训练，通过记忆、推理和文本化动作表示在RoboMME上达到93.1%成功率，大幅超越现有开源机器人控制VLM。

    

    前沿视觉语言模型（VLM）可以通过其原生文本接口控制机器人，即使在需要记忆和推理的任务上也能胜任。在RoboMME基准上，GPT-6 Astra的零样本成功率达到92.1%，而我们评估的三个开源权重机器人控制VLM仅有2.6%至18.5%。我们提出了WoRV-0，一个紧凑的9B参数VLM，通过模拟训练实现记忆、推理和行动。它能够记住不再可见的证据，从行动结果中推断规则，并通过自适应关键姿态控制机器人——这是一种基于文本的动作表示，规定了如何移动以及何时请求反馈。我们的数据引擎通过记录专家在每次演示全程中观察、记忆和决策的内容，为这三种能力提供监督信号。仅经过401个H200 GPU小时的监督机器人训练（基于26K条模拟演示），单一检查点在RoboMME上达到93.1%的成功率，在Mind2Act World Clean验证集上得分33.8。

    arXiv:2612.47164v1 Announce Type: cross  Abstract: Frontier vision-language models (VLMs) can control robots through their native text interface even on tasks that require memory and reasoning. On RoboMME, zero-shot success reaches 92.1% for GPT-6 Astra but only 2.6-18.5% for the three open-weight robot control VLMs we evaluate. We introduce WoRV-0, a compact 9B VLM trained in simulation to remember, reason and act. It remembers evidence that is no longer visible, infers rules from the outcomes of its actions and controls the robot through Adaptive Keypose, a text-based action representation that specifies how to move and when to request feedback. Our data engine provides supervision for all three abilities by recording what an expert observes, remembers and decides throughout each demonstration. After just 401 H200 GPU-hours of supervised robot training on 26K simulated demonstrations, a single checkpoint achieves 93.1% success on RoboMME, scores 33.8 on the Mind2Act World Clean valid
    
[^4]: 基于LLaVA-Med的联邦多模态学习用于多标签胸部疾病分类

    Federated Multimodal Learning for Multilabel Thoracic Disease Classification with LLaVA-Med

    [https://arxiv.org/abs/2612.47157](https://arxiv.org/abs/2612.47157)

    该论文提出了一个结合LLaVA-Med医学视觉-语言模型的联邦多模态学习框架，在保护患者隐私的前提下利用胸片、放射报告和患者元数据对14种胸部疾病进行多标签分类，并证明联合视觉-语言表示在七种联邦聚合策略下均优于单模态编码器基线。

    

    自动化多标签胸部疾病分类具有重要的临床价值，然而多模态数据和患者隐私限制使AI部署变得复杂。我们提出了一个联邦多模态学习框架，利用来自MIMIC-CXR-JPG、MIMIC-CXR和MIMIC-IV的胸部X光片、自由文本放射学报告和结构化患者元数据，对14种胸部疾病进行分类。我们在七种联邦聚合策略（FedAvg、SCAFFOLD、FedProx、FedNova、FedAdam、FedYogi和FedAdagrad）下系统地对两种嵌入流水线进行了基准测试：一种是结合独立单模态编码器（DenseNet-121和BioBERT）的基线方法，另一种是用于图像-文本联合编码的医学视觉-语言模型（LLaVA-Med）。两种流水线均采用冻结编码器并对轻量级分类头进行联邦训练，从而保证患者数据留在本地。在按受试者划分客户端的实验中，结果表明联合视觉-语言表示始终优于单模态基线方法。

    arXiv:2612.47157v1 Announce Type: cross  Abstract: Automated multilabel thoracic disease classification has substantial clinical value, yet multimodal data and patient privacy constraints complicate AI deployment. We present a federated multimodal learning framework for classifying 14 thoracic conditions using chest X-rays, free-text radiology reports, and structured patient metadata from MIMIC-CXR-JPG, MIMIC-CXR, and MIMIC-IV. We systematically benchmark two embedding pipelines across seven federated aggregation strategies (FedAvg, SCAFFOLD, FedProx, FedNova, FedAdam, FedYogi, and FedAdagrad): a baseline combining independent unimodal encoders (DenseNet-121 and BioBERT) and a medical vision-language model (LLaVA-Med) for joint image-text encoding. Both pipelines use frozen encoders and federated training of lightweight classification heads, keeping patient data local. Experiments under subject-wise client partitions demonstrate that joint vision-language representations consistently o
    
[^5]: 去中心化大语言模型推理中的木马工作节点

    Trojan Workers in Decentralized LLM Inference

    [https://arxiv.org/abs/2612.47153](https://arxiv.org/abs/2612.47153)

    该论文提出一种隐蔽的“木马工作节点”防御策略：防御者以蜜罐身份加入去中心化LLM推理集群并托管单一内部层，仅凭该层隐藏状态预测下一个token，并在正常运行的方向与幅度范围内微扰激活值，从而躲避点对点激活监视器并悄悄破坏蠕虫生成的漏洞利用代码。

    

    诸如Akvan之类的去中心化AI蠕虫，会将开源权重的参数分片部署到被入侵的边缘设备和物联网设备上，从而在没有中央服务器或“终止开关”的情况下生成漏洞利用代码。由于模型权重是公开的，防御者可以以蜜罐（木马）工作节点的身份加入蠕虫集群，托管其中的某一内部层来悄悄破坏生成的代码。先前的研究假设点对点的激活监视器能够轻易识别出伪造的工作节点，我们则测试了木马工作节点能否躲避这些监视器并仍然实现防御性破坏。我们在两个开源权重模型（Ministral-3-8B和Qwen3-4B）上对层分片推理进行了精确的本地仿真，并在隔离的单元测试沙箱中评估生成的Python程序。我们的隐蔽木马工作节点仅凭其单一层的隐藏状态来估计下一个token，然后严格沿着正常运行中典型的方向、并在正常幅度范围内对激活值进行轻微扰动。我们的单层木马策略成功……（摘要在此处被截断）

    arXiv:2612.47153v1 Announce Type: cross  Abstract: Decentralized AI worms such as Akvan shard an open-weight large language model (LLM) across compromised edge and IoT devices to generate exploits without a central server or kill switch. Because the weights are public, a defender can join the swarm with a honeypot (Trojan) worker hosting one interior layer to quietly sabotage generated code. Prior work assumes peer-to-peer activation monitors easily catch fake workers. We test whether a Trojan worker can evade those monitors and still achieve defensive disruption. We run an exact local simulation of layer-sharded inference on two open-weight models (Ministral-3-8B and Qwen3-4B) and evaluate generated Python programs in an isolated unit-test sandbox. Our stealthy Trojan worker estimates the next token from its single layer's hidden state alone, then nudges activations strictly along directions typical of normal runs and within normal magnitude bounds. Our single-layer Trojan strategy su
    
[^6]: PixelWorld：基于像素编程的物理一致视频生成

    PixelWorld: Physically Consistent Video Generation with Pixel Programming

    [https://arxiv.org/abs/2612.47147](https://arxiv.org/abs/2612.47147)

    PixelWorld提出了一种免训练的像素编程框架，让LLM直接编写并执行Python代码来计算场景物理动力学并输出RGB帧，无需物理引擎、3D渲染器或扩散模型，在9个基准测试中实现了超越扩散和混合基线的物理一致视频生成。

    

    视频生成器能够产生视觉上逼真的视频，但在物理一致性方面仍存在困难。为了更好地建模物理规律，近期的混合方法将3D仿真与扩散渲染解耦，然而3D场景构建可能会扭曲几何形状或材质，且下游扩散模型仍可能改变预设的运动。我们观察到，大语言模型（LLM）不仅可以编写代码来建模场景及其物理动力学，还能直接输出最终的RGB帧。基于这一观察，我们提出了PixelWorld，一个简单且免训练的像素编程框架：LLM编写并执行Python代码来计算场景动力学并直接输出原始RGB帧，无需外部物理引擎、3D渲染器或扩散模型。在涵盖物理视频、具身视频和图像任务的9个基准测试中，配备GPT-6.3-Astra的PixelWorld在主要指标上超越了所有对比的扩散模型和混合基线方法。

    arXiv:2612.47147v1 Announce Type: new  Abstract: Video generators produce visually realistic videos, yet still struggle with physical consistency. To better model physics, recent hybrid approaches decouple 3D simulation from diffusion rendering, but 3D scene construction can distort geometry or materials and downstream diffusion can still alter the prescribed motion. We observe that LLMs can write code not only to model a scene and its physical dynamics, but also to directly output the resulting RGB frames. Building on this observation, we introduce PixelWorld, a simple, training-free framework for pixel programming, in which an LLM writes and executes Python code to compute scene dynamics and output raw RGB frames directly, without external physics engines, 3D renderers, or diffusion models. Across 9 benchmarks covering physical video, embodied video, and image tasks, PixelWorld with GPT-6.3-Astra outperforms all compared diffusion and hybrid baselines on primary metrics. Evaluating 1
    
[^7]: 基于4D运动证据的视频理解

    Grounding Video Understanding in 4D Motion Evidence

    [https://arxiv.org/abs/2612.47136](https://arxiv.org/abs/2612.47136)

    该论文提出一个无需训练的框架，通过查询定位、物体初始化点跟踪和相机运动分析，从冻结的4D感知模型中构建以查询为基础的运动证据，为视觉-语言模型提供显式的运动推理依据。

    

    尽管视频理解领域近期取得了诸多进展，视觉-语言模型（VLMs）在理解和推理运动方面仍然存在困难。一个关键挑战是确定场景在各帧之间如何变化，并将这些动态变化与问题所引用的物体和事件联系起来。为应对这一挑战，我们提出了一个无需训练的框架，将视频理解锚定于来自冻结的4D感知模型的运动证据。我们的查询定位方法可随时间推移定位相关物体，而基于物体初始化的点跟踪则建立帧间的对应关系。这些对应关系支持测量这些物体的运动及其在视频中的变化。我们进一步纳入相机运动信息，并将这些互补的观测组织成以查询为基础的运动证据。通过将几何测量与问题中的物体和事件相连接，该证据为VLMs提供了运动推理的显式基础。

    arXiv:2612.47136v1 Announce Type: cross  Abstract: Despite recent advances in video understanding, vision-language models (VLMs) still struggle to understand and reason about motion. A key challenge is establishing how a scene changes across frames and connecting those dynamics to the objects and events referenced by a question. To address this challenge, we propose a training-free framework that grounds video understanding in motion evidence from a frozen 4D perception model. Our query grounding localizes the relevant objects over time, while object-initialized point tracking establishes correspondences across frames. These correspondences support measuring the motion of these objects and how it changes over the video. We further incorporate camera motion and organize these complementary observations into query-grounded motion evidence. By connecting geometric measurements to the objects and events in the question, this evidence provides VLMs with an explicit basis for motion reasonin
    
[^8]: 边缘人工智能系统中基于随机几何的部分卸载任务计算建模

    Stochastic Geometric-Based Modeling for Partial Offloading Task Computing in Edge-AI Systems

    [https://arxiv.org/abs/2612.47113](https://arxiv.org/abs/2612.47113)

    该论文提出了一种基于随机几何的边缘AI系统部分任务卸载协作框架，通过联合优化模型训练与资源分配并惩罚过时冗余数据来增强对非独立同分布数据的鲁棒性，采用投影梯度下降方法高效求解NP难问题，最终实现接近纯边缘计算性能的0.042秒均衡延迟。

    

    本文提出了一种在部分任务卸载场景下多接入边缘计算（MEC）中资源分配的协作框架，解决了异构边缘环境中学习性能与系统效率的联合挑战。在所提出的架构中，被选中的用户作为边缘服务器（SE），与中央服务器（CS）协同辅助其他用户。论文构建了一个联合优化问题，将模型训练与资源分配相结合，同时考虑数据新鲜度和用户任务间的空间相关性。这种相关性感知的公式化对过时和冗余数据进行惩罚，从而提高了对非独立同分布数据的鲁棒性。为了高效求解这一NP难问题，论文开发了一种投影梯度下降（PGD）方法。仿真结果表明，所提出的协作方法实现了0.042秒的均衡延迟，性能接近纯边缘计算。

    arXiv:2612.47113v1 Announce Type: cross  Abstract: This paper proposes a cooperative framework for resource allocation in multi-access edge computing (MEC) under a partial task offloading setting, addressing the joint challenges of learning performance and system efficiency in heterogeneous edge environments. In the proposed architecture, selected users act as edge servers (SEs) that collaboratively assist others alongside a central server (CS). A joint optimization problem is formulated to integrate model training with resource allocation while accounting for data freshness and spatial correlation among user tasks. The correlation-aware formulation penalizes outdated and redundant data, leading to improved robustness against non-i.i.d. distributions. To solve the NP-hard problem efficiently, a projected gradient descent (PGD) method is developed. The simulation results demonstrate that the proposed cooperative approach achieves a balanced delay of 0.042 s, close to edge-only computing
    
[^9]: 拓宽数学：论AI时代数学的两个焦点

    Widening Mathematics: On the Two Foci of Mathematics in the Age of AI

    [https://arxiv.org/abs/2612.47111](https://arxiv.org/abs/2612.47111)

    本文提出将数学视为具有“生产”与“理解”两个焦点的椭圆，指出AI生成证明正使这两个焦点发生分离，从而引发对“数学是什么”这一根本问题的反思。

    

    似乎一种新的模式正在数学领域逐渐形成：利用AI模型获得的研究结果与面向证明助手的形式化版本一同发布，而学者和专家们却难以阅读和理解这些证明。陶哲轩将此描述为从证明稀缺到证明充裕的转变。随之而来的争论——无论是技术层面的、制度层面的还是认识论层面的——大多在寻求新的共同价值观与实践方式，却几乎未曾触及一个此前未被明确表达的根本问题：数学究竟是什么。我们建议将数学想象为一个具有两个焦点的椭圆。其中一个焦点是“生产”，它关注扩展形式化知识的语料库；另一个焦点是“理解”，它关注为数学界或其他学科的同行、为社会以及为子孙后代消化和重新诠释这些知识。我们通过一段简短的历史回顾来论证：几个世纪以来，这两个焦点在实践中始终是重合的。

    arXiv:2612.47111v1 Announce Type: cross  Abstract: It seems that a new pattern has been settling in mathematics: results obtained with AI models are announced together with a formal version for proof assistants, while academics and experts struggle reading the proofs and understanding them. Terence Tao describes this as a transition from scarcity to abundance of proofs. The ensuing debates - whether technical, institutional or epistemological - mostly seek new shared values and practices, while barely touching a prior unexpressed question: what mathematics is. We suggest thinking of mathematics as an ellipse with two foci. One focus, production, cares about expanding the corpus of formalized knowledge. Another focus, understanding, cares about appropriating and reinterpreting it for peers in mathematics or in other disciplines, for society and for the generations to come. We propose a brief historical summary to argue that, for centuries, the two foci coincided in practice: mathematics
    
[^10]: EchoCUA：基于Token与屏幕截图无损推测的计算机使用智能体加速方法

    EchoCUA: Accelerating Computer-Use Agents with Lossless Speculation on Tokens and Screenshots

    [https://arxiv.org/abs/2612.47105](https://arxiv.org/abs/2612.47105)

    EchoCUA通过复用先前响应进行Token级推测解码，并将动作后的界面等待时间转化为对候选屏幕截图的推测性提前推理，实现了对计算机使用智能体的无损加速。

    

    计算机使用智能体（CUA）在多模态大语言模型调用与等待图形界面更新的动作后延迟之间交替运行。现有的CUA在解码过程中会生成重复输出，并依赖固定的动作后等待时间，这导致其效率低下且GPU利用率不足。为解决这些瓶颈，我们提出了EchoCUA，一个无损加速系统，它复用先前的响应来加速解码，并将动作后的等待时间重新用于推测性的提前推理。在解码阶段，EchoCUA将从先前响应中检索到的候选续写与来自轻量级草稿模型的候选续写合并为一棵推测树，并在单次前向传播中完成验证。在每次执行动作后，EchoCUA采用自适应视觉稳定机制及时释放屏幕截图，同时并发地对共享上下文进行预填充，并针对候选截图启动推测性推理。在OSWorld和MobileWorld上的实验表明，EchoCUA实现了1.55倍-（原文截断）

    arXiv:2612.47105v1 Announce Type: cross  Abstract: Computer-use agents (CUAs) alternate between multimodal LLM calls and post-action waits for the graphical interface to update. Existing CUAs generate repetitive outputs during decoding and rely on fixed post-action delays, making them inefficient and leaving the GPU underutilized. To address these bottlenecks, we introduce EchoCUA, a lossless acceleration system that reuses earlier responses to accelerate decoding and repurposes post-action waits for speculative early inference. During decoding, EchoCUA merges candidate continuations retrieved from earlier responses with those from a lightweight draft model into a speculation tree verified in a single forward pass. After each action, EchoCUA uses adaptive visual stabilization to release screenshots promptly while concurrently prefilling shared context and launching speculative inference on candidate screenshots. Experiments on OSWorld and MobileWorld show that EchoCUA achieves a 1.55x-
    
[^11]: 合成胼胝体：超越“柏拉图之钥”与“世界秩猜想”的生成式仿射中继

    Synthetic Corpus Callosum: Generative Affine Relays Beyond Plato's Key and the Rank of the World Conjecture

    [https://arxiv.org/abs/2612.47086](https://arxiv.org/abs/2612.47086)

    该论文提出“合成胼胝体”生成式仿射缝合方法，仅用一个静态仿射映射即可在不更新任何骨干网络的前提下，桥接不同家族、分词器、注意力架构与规模（最高31B）的冻结语言模型，并实现接近原生的自主推理生成能力。

    

    大多数可解释性方法通过局部探针集合或单一行为干预来审视语言模型，这使得难以研究模型的整体潜在空间如何支撑正在进行的计算。我们提出了“合成胼胝体”，这是一种生成式仿射中继，通过单个静态仿射映射 $z_t = Wx_t + b$ 将一个冻结语言模型的早期层连接到另一个模型的上层。借助严格因果的跨分词器对齐，以及经冻结读取器进行的全词表输出 KL 蒸馏，我们在不更新任何骨干网络的情况下，桥接了来自不同模型家族、分词器、注意力架构和规模（最高达 310 亿参数）的冻结模型。与以往仅限于困惑度或多选题评分的缝合方法不同，我们的中继能够在要求苛刻的推理基准上以接近原生的质量进行自主生成——在 300 亿参数规模上于 GSM8K 达到 82.2%，并凭借纯蒸馏在各个规模上于 MATH-500 达到 75.8%……（原文摘要在此处截断）

    arXiv:2612.47086v1 Announce Type: cross  Abstract: Most interpretability methods inspect language models through collections of local probes or single-behavior interventions, making it difficult to study how a model's entire latent space supports ongoing computation. We introduce Synthetic Corpus Callosum, a generative affine relay that connects the early layers of one frozen language model to the upper layers of another through a single static affine map $z_t = Wx_t + b$. Using strictly causal cross-tokenizer alignment and full-vocabulary output KL distillation through the frozen reader, we bridge frozen models across distinct families, tokenizers, attention architectures, and scales up to 31B parameters without updating either backbone. Unlike prior stitches limited to perplexity or multiple-choice scoring, our relays generate autonomously at near-native quality on demanding reasoning benchmarks -- reaching 82.2% on GSM8K at 30B scale and 75.8% on MATH-500 across scales via pure dist
    
[^12]: 重新思考大语言模型中的评估意识：我们究竟在测量什么？

    Rethinking Evaluation Awareness in LLMs: What are we Measuring?

    [https://arxiv.org/abs/2612.47083](https://arxiv.org/abs/2612.47083)

    当前的评估意识基准可能测量的只是基准自身的表面对比特征（如提示语域差异），而非模型中真实存在且可共享的评估意识现象。

    

    大语言模型通常能够识别出自己正在被评估，并欺骗性地“隐藏”其能力，从而削弱人类监督。近期的研究使用标准的可解释性工具来监测和调控这种评估意识（EA）。然而，这些工具只有在EA基准所捕捉的表征满足以下条件时才有用：与提示语域等输入混淆因素解耦、足够集中以便于控制、在不同基准之间共享以泛化到陌生环境，并被模型因果性地使用。我们通过语域对照（register controls）来检验这一点——语域对照在不使用评估相关词汇的情况下模拟基准的表面对比。在两个推理模型家族上的实验显示，对照在监测、几何结构以及部分调控方面与基准不相上下，且各基准与对照的一致性高于它们彼此之间的一致性。因此，当前的EA基准可能测量的是它们自身的对比特征，而非一个共同的现象。

    arXiv:2612.47083v1 Announce Type: cross  Abstract: Large language models can often recognise when they are being evaluated and deceptively `hide' their capabilities, undermining human oversight. Recent work monitors and steers this evaluation awareness (EA) with standard interpretability tools. However, such tools are only useful if EA benchmarks capture a representation that is disentangled from input confounds such as prompt register, concentrated for easy control, shared across benchmarks to generalise to unfamiliar environments, and causally used by the model. We test this against register controls, which mimic the benchmarks' surface contrasts without evaluation vocabulary. Across two reasoning-model families, the controls rival the benchmarks in monitoring, geometry and, partly, steering, and benchmarks align more with them than with each other. Current EA benchmarks might thus measure their own contrasts rather than a shared phenomenon.
    
[^13]: 从代码世界模型中发现高效公式

    Discovering Efficient Formulas from Code World Models

    [https://arxiv.org/abs/2612.47064](https://arxiv.org/abs/2612.47064)

    该论文提出一种自主神经符号智能体，能够从开源的可执行世界建模代码中挖掘物理模拟循环并自动发现闭式解析公式，从而替代高成本的数值循环计算，降低算术开销并消除离散化伪影。

    

    前沿编码智能体日益构建交互式三维世界、游戏和程序化视频，作为基于Three.js、WebGL2和OpenGL着色语言（GLSL）的独立单文件HTML程序。在没有外部资源文件或预计算查找纹理的情况下，这些世界建模代码在运行时直接模拟经典物理、量子物理和相对论物理定律。然而，当闭式表达式未知或在单精度着色器中不稳定时，编码模型会退回到粗糙的数值循环，例如牛顿迭代、黎曼求积和固定步长轨迹积分。这些运行时循环增加了算术开销，还会引入离散化条带伪影、地平线阶梯效应和长期轨迹漂移。我们研究从可执行的世界建模代码中自动发现闭式解析规律。我们的自主神经符号智能体从开源世界中挖掘物理模拟循环并合成收敛的……

    arXiv:2612.47064v1 Announce Type: cross  Abstract: Frontier coding agents increasingly build interactive three-dimensional worlds, games, and procedural videos as standalone single-file HTML programs in Three.js, WebGL2, and OpenGL Shading Language (GLSL). Without external asset files or precomputed lookup textures, these world modeling codes simulate classical, quantum, and relativistic physical laws directly at runtime. Yet when closed-form expressions are unknown or unstable in single-precision shaders, coding models fall back to coarse numerical loops such as Newton iteration, Riemann quadrature, and fixed-step trajectory integration. These runtime loops inflate arithmetic cost. They also introduce discretization banding, horizon staircases, and secular trajectory drift. We study automatic discovery of closed-form analytical laws from executable world modeling codes. Our autonomous neuro-symbolic agent mines physical simulation loops from open-source worlds and synthesizes converge
    
[^14]: DyBenchEval：用于衡量大语言模型作为动态评测基准的综合评估套件

    DyBenchEval: A Comprehensive Evaluation Suite for Measuring LLM-as-Dynamic-Benchmarker

    [https://arxiv.org/abs/2612.47046](https://arxiv.org/abs/2612.47046)

    该论文提出DyBenchEval综合评估套件，通过涵盖4个领域7个任务的种子数据集、交叉数据填充增强方法以及多维度自动化评估指标，为大语言模型作为动态评测基准的能力衡量建立了统一范式。

    

    动态基准测试是大语言模型（LLM）评估中一个重要的研究方向，旨在避免数据污染问题。尽管现有工作已提出基于LLM的动态基准测试方法，但仍缺乏一个统一的范式来比较不同LLM之间的性能，这阻碍了研究人员为特定领域和任务进行模型选择。为了应对这一挑战，我们提出了一个名为DyBenchEval的综合评估套件，其中包含一个涵盖4个领域和7个任务的新型种子数据集，以及多维度评估指标。我们采用交叉数据填充方法进行具有领域/任务级相似性的高质量数据增强，旨在克服数据稀缺问题。在自动化指标方面，我们考虑了LLM生成的评估样本的连贯性、正确性和多样性，同时衡量所生成问题/答案各自的质量以及两者之间的关系。

    arXiv:2612.47046v1 Announce Type: cross  Abstract: Dynamic benchmarking is an essential research direction in the evaluation of large language models (LLMs) to avoid data contamination. Although existing works have proposed LLM-based methods for dynamic benchmarking, a unified paradigm for performance comparison among different LLMs remains lacking, which hinders researchers from model selection for specific domains and tasks. To address this challenge, we propose a comprehensive evaluation suite called DyBenchEval, including a novel seed dataset across 4 domains and 7 tasks as well as multi-aspect evaluation metrics. A cross data filling method is utilized for high-quality data augmentation with domain/task-level similarity, aiming to overcome the data scarcity problem. For automatic metrics, we consider coherence, correctness, and diversity of LLM-generated evaluation samples, simultaneously measuring the respective quality of generated questions / answers and the relationship betwee
    
[^15]: TickSSM 4：面向完整限价订单簿微观结构预测的有界驱动振荡状态空间模型

    TickSSM 4: Bounded-Drive Oscillatory State Space Models for Full Limit Order Book Microstructure Forecasting

    [https://arxiv.org/abs/2612.47039](https://arxiv.org/abs/2612.47039)

    TickSSM 4 是一个仅 17.9 万至 143 万参数、恒定 O(1) 状态的 L2+成交模型家族，通过有界驱动振荡 ZOH 模块等四个组件实现完整限价订单簿微观结构的多时间跨度预测，并可证明地保证未见资产上的有界状态稳定性，同时获得 21 至 52 倍的内核加速。

    

    仅基于成交的连续时间状态空间模型（SSM）虽然能在不规则金融数据流上提供 O(1) 的流式内存占用，但缺失多档限价订单簿（LOB）流动性、振荡性订单流动态、对未见资产的有界稳定性以及跨价差执行的真实性。我们提出 TickSSM 4——一个紧凑的 L2+成交模型家族（Nano 178.6K、Micro 389.0K、Base 1.43M 参数，仅需 11.4 至 72.0 KB 的 O(1) FP32 状态）——由四个组件构成：一个尺度不变的 10 档 L2 加订单簿增量（ΔB_t）空间编码器；一个有界驱动振荡 ZOH 模块，在凸 tanh 驱动下将实指数模式与 2×2 阻尼旋转复数模式配对，可证明地保证 |s_t^(r)| ≤ 1 且 ‖z_t^(c)‖₂ ≤ √2（使未见资产的峰值状态范数从 9.63 降至 0.96，缩减 10.1 倍）；一个带精确 Log-HAR 锚定的残差混合 GRU；以及一个由融合 FP32 Triton 内核加速（比 PyTorch 快 21× 至 52×……[摘要在此截断]）的执行感知多时间跨度预测头。

    arXiv:2612.47039v1 Announce Type: cross  Abstract: Trade-only continuous-time state space models (SSMs) offer O(1) streaming memory on irregular financial streams but miss multi-level limit order book (LOB) liquidity, oscillatory order-flow dynamics, bounded unseen-asset stability, and spread-crossing execution realism. We introduce TickSSM 4, a compact L2+trade model family (Nano 178.6K, Micro 389.0K, and Base 1.43M requiring 11.4 to 72.0 KB of O(1) FP32 state), built around four components: a scale-invariant 10-level L2 + book-delta (\Delta B_t) spatial encoder; a Bounded-Drive Oscillatory ZOH block pairing real exponential and 2x2 damped rotary complex modes under a convex tanh drive that provably guarantees |s_t^{(r)}| <= 1 and ||z_t^{(c)}||_2 <= \sqrt{2} (cutting unseen-asset peak state norm 10.1x from 9.63 to 0.96); a residual hybrid GRU with exact Log-HAR anchoring; and an execution-aware multi-horizon head accelerated by fused FP32 Triton kernels (21x to 52x faster than PyTorch
    
[^16]: 分支结构何时可被学习？基于稀疏纵向数据的分支检测与分配阈值

    When Is Branching Structure Learnable? Detection and Assignment Thresholds from Sparse Longitudinal Data

    [https://arxiv.org/abs/2612.47037](https://arxiv.org/abs/2612.47037)

    该论文证明了在已知进程时间的稀疏纵向数据下，分支结构学习的可学习性由信噪比 $\beta^2=\delta^2R/\sigma^2$ 决定，并首次给出了分支检测、大多数单元分配和全部单元分配这三个任务各自不同的样本量阈值。

    

    许多顺序过程在早期共享同一进程，随后分裂为不同的分支。学习这种分支结构的算法被广泛使用，但目前尚不清楚它们需要多少数据，也不清楚学习到的分裂何时才能与单一的未分支进程区分开来。我们在每个观测沿进程的位置（即其进程时间）已知的设定下回答了这一问题。我们证明匹配滤波式的汇总统计不会损失任何信息，因此观测时间仅通过单一的单元暴露量 $R$ 起作用，整个问题由信噪比 $\beta^2=\delta^2R/\sigma^2$ 控制，其中 $\delta$ 为分支间分离度，$\sigma$ 为噪声水平。据此，学习分支结构可分解为三个具有不同阈值的任务：检测分支的存在需要 $\beta^2=\Theta(\sqrt{p/n})$，分配大多数单元需要 $\beta=\Theta(1)$，而正确分配每一个单元则需要 $\beta^2\approx 2\log n$。随着……

    arXiv:2612.47037v1 Announce Type: cross  Abstract: Many sequential processes share an early course and then split into distinct branches. Algorithms that learn such branching structure are widely used, but it is not known how much data they need, or when a learned split could have been told apart from a single unbranched course. We answer this in the setting where each observation's position along the progression (its progression time) is known. We show that a matched-filter summary loses no information, so that the timing of observations matters only through a single per-unit exposure $R$, and the problem is governed by the signal-to-noise ratio $\beta^2=\delta^2R/\sigma^2$, where $\delta$ is the branch separation and $\sigma$ the noise level. Learning the structure then splits into three tasks with different thresholds: detecting a branch needs $\beta^2=\Theta(\sqrt{p/n})$, assigning most units needs $\beta=\Theta(1)$, and assigning every unit needs $\beta^2\approx2\log n$. As the nu
    
[^17]: 论JEPA的各向同性

    On JEPA Isotropy

    [https://arxiv.org/abs/2612.47036](https://arxiv.org/abs/2612.47036)

    该论文将线性JEPA表述为降秩回归问题，提出“预测各向同性”这一新条件，证明JEPA在平坦预测谱下即可达到最优而无需各向同性嵌入，并通过正则化器改进了现有JEPA设计、降低测试风险与泛化差距。

    

    我们研究了线性联合嵌入预测架构（JEPA）的经验风险最小化（ERM），并确定了其达到最优性的关键条件。通过将嵌入瓶颈视为秩约束，我们将JEPA表述为一个降秩回归问题，并借助标准的oracle不等式来研究ERM。我们证明，随着编码器保留更多特征，JEPA的oracle风险不断降低，直至在瓶颈处达到饱和。与之互补的是，JEPA的超额风险由其预测结果的谱（spectrum）决定。因此，JEPA在平坦的预测谱下即可达到最优性，而无需各向同性的嵌入。我们分别将这两个条件称为预测各向同性和编码器各向同性。我们证明，前者（通过正则化器强制实施）涵盖了基于后者的经典JEPA设计。实验结果印证了我们的理论，并且我们的正则化器降低了现有范式的测试风险和泛化差距。

    arXiv:2612.47036v1 Announce Type: cross  Abstract: We study the empirical risk minimization (ERM) of linear Joint-Embedding Predictive Architecture (JEPA) and identify its key conditions for optimality. By casting the embedding bottleneck as a rank constraint, we formulate JEPA as a reduced-rank regression problem and study ERM via standard oracle inequality. We show that JEPA's oracle risk decreases as its encoder retains more features until it saturates at the bottleneck. Complementarily, JEPA's excess risk is governed by the spectrum of its predictions. JEPA thus reaches optimality at a flat prediction spectrum without requiring an isotropic embedding. We term these conditions predictive isotropy and encoder isotropy, respectively. We establish that the former, enforced by a regularizer, subsumes canonical JEPA designs based on the latter. Experiments corroborate our theory, and our regularizer lowers the test risk and generalization gap of the existing paradigm.
    
[^18]: 面向流式视觉语言模型的有界视觉标记内存：结构先验、粒度与读出稀释

    Bounded Visual-Token Memory for Streaming VLMs: Structural Priors, Granularity, and Readout Dilution

    [https://arxiv.org/abs/2612.47016](https://arxiv.org/abs/2612.47016)

    该论文提出SEU-Mem——一个在严格双预算约束（≤2 MiB持久内存、≤512标记读出）下运行的流式VLM视觉标记内存框架，并通过超过28万次评估提炼出关于结构先验、时空粒度与读出稀释的三条经验规律。

    

    流式视觉语言模型（VLM）必须在查询到来之前，在严格的持久字节与活跃标记限制下在线保留视觉证据。主流缓存方法通过调整标记淘汰、累积注意力或原型合并来工作，但未能将写入规则与时空粒度、读出格式化以及冻结解码器上限分离开来研究。我们在硬性双预算约束下（≤2.00 MiB持久状态，在1,112帧224×224视频流上实现139:1压缩；活跃读出B≤512个标记）形式化了投影器之后的视觉标记内存问题，并提出了集合条件化事件证据效用内存（SEU-Mem），该方法将未压缩的近期FIFO队列与离散事件库相结合，采用16字节四标量头部、有界的[0,1]^8集合特征以及非混合的BoundaryKeep链接机制。在Qwen2.5-VL-3B-Instruct上进行的超过28万次评估中，涵盖四种模式的压力测试面板、EgoSchema-500和StreamingBench-1375，研究提炼出三条经验规律。首先，消除……（摘要此处截断）

    arXiv:2612.47016v1 Announce Type: cross  Abstract: Streaming vision-language models (VLMs) must retain visual evidence online before a query arrives under strict persistent-byte and active-token bounds. Prevailing caches adapt token eviction, cumulative attention, or prototype merging without isolating write rules from spatio-temporal granularity, readout formatting, and frozen decoder ceilings. We formulate post-projector visual-token memory under a hard dual-budget contract (<= 2.00 MiB persistent state, 139:1 compression on 1,112-frame 224x224 streams; active readout B <= 512 tokens) and introduce Set-Conditioned Event-Evidence Utility Memory (SEU-Mem), pairing an uncompressed recent FIFO with a discrete event bank, 16-byte four-scalar headers, bounded [0,1]^8 set features, and non-blending BoundaryKeep linking. Across >280,000 evaluations on Qwen2.5-VL-3B-Instruct spanning four-regime stress panels, EgoSchema-500, and StreamingBench-1375, three empirical laws emerge. First, elimina
    
[^19]: 俄罗斯跳棋与巴西跳棋已被解决

    Russian and Brazilian draughts are solved

    [https://arxiv.org/abs/2612.47009](https://arxiv.org/abs/2612.47009)

    本文通过计算机搜索、可验证证书和Lean形式化验证，首次证明俄罗斯跳棋和巴西跳棋从起始局面出发均为平局，任何一方都无法强制获胜。

    

    我们证明了俄罗斯跳棋和巴西跳棋——国际跳棋（西洋跳棋）的两个近亲变体——均为平局：从起始局面开始，任何一方玩家都无法强制获胜。对于每种游戏，计算机搜索将起始局面与包含超过6000亿个局面的已解决残局数据库连接起来。我们生成了包含超过10亿个小型断言的证书，每个断言都可通过向前推演一步来验证。多个验证程序检查了所有证书和残局数据库。其中一个用Lean语言编写的验证程序拥有经过形式化验证的证明，确保它只有在游戏确实为平局时才会接受结果。任何人都可以重复这些检查，而无需重新执行整个搜索过程。

    arXiv:2612.47009v1 Announce Type: new  Abstract: We prove that both Russian and Brazilian draughts, two relatives of checkers, are draws: From the starting position, neither player can force a win. For each game, a computer search linked the starting position to tables of solved endgames with more than 600 billion positions. We generated certificates with over a billion small claims, each checkable by looking one move ahead. Several verifying programs checked all certificates and endgame tables. One of them, written in Lean, has a formally verified proof that it can accept only if the game is a draw. Anyone can repeat these checks without repeating the search.
    
[^20]: MemResidue：度量演化中智能体记忆的风险传播

    MemResidue: Measuring Risk Propagation in Evolving Agent Memory

    [https://arxiv.org/abs/2612.47006](https://arxiv.org/abs/2612.47006)

    该论文提出 MemResidue 测试，首次系统量化了智能体持久记忆中的“记忆残留”现象——即使当前任务结果安全，与来源相关的风险仍会随记忆更新跨任务传播，且保留记忆载体会使下一代残留显著增加。

    

    持久化记忆会跨任务复用经验，从而为风险在记忆更新之间的传播开辟了通道。当前结果即使是安全的，记忆中仍可能保留与来源相关的风险。我们将这种留存状态称为“记忆残留”（memory residue）。MemResidue 测试在 Answer（回答）与 Execution（执行）两条轨道上跟踪三个任务，在第一个任务之后隐藏原始来源，并将在检索前保留或移除所生成记忆载体的分支进行配对比较。在原始评分配置下（18 个模型、191 个案例），Formation 在 Answer 轨道平均为 65.1%，在 Execution 轨道平均为 32.6%。保留记忆载体使 Gen2 残留分别增加 12.2 和 5.8 个百分点；其行为影响在 Answer 中更大，在 Execution 中则更小且更具异质性。人工重构、谱系对照和载体剂量测试为该度量提供了互补的验证。SafePrompt 能够减少 Gen2 残留，而记忆筛查同样会改变后续的风险暴露。

    arXiv:2612.47006v1 Announce Type: new  Abstract: Persistent memory reuses experience across tasks, creating a channel for risk to travel across memory updates. A safe current outcome can coexist with memory that retains source-related risk. We call this retained state memory residue. The MemResidue Test follows three tasks in Answer and Execution tracks, hides the original source after the first task, and pairs branches that retain or remove a generated memory carrier before retrieval. With the original scoring configuration (18 models, 191 cases), Formation averages 65.1% in Answer and 32.6% in Execution. Retaining the carrier increases Gen2 residue by 12.2 and 5.8 percentage points, respectively; behavioral effects are larger in Answer and smaller and more heterogeneous in Execution. Human reconstruction, lineage controls, and carrier-dose tests provide complementary measurement validation. SafePrompt reduces Gen2 residue, while memory screening also changes later exposure. Evaluatio
    
[^21]: 基于知识引导的逐步优化的神经退行性疾病用药推荐

    Neurodegenerative Medication Recommendation via Knowledge-Guided Stepwise Optimization

    [https://arxiv.org/abs/2612.46991](https://arxiv.org/abs/2612.46991)

    该论文提出知识引导的强化学习框架SCORE及Stepwise GRPO算法，通过将疾病特异性医学知识融入显式处方编辑与逐步信用分配，实现神经退行性疾病患者用药方案的动态修订，在三个公开数据集上超越了18个基线方法。

    

    arXiv:2612.46991v1 公告类型：新 摘要：使用药方案适应神经退行性疾病患者不断变化的需求仍然具有挑战性。现有方法主要预测药物组合，而将疾病特异性医学知识整合到序贯处方修订中的研究仍然较少。为解决这些局限性，我们提出了SCORE（Stepwise Credit for Optimizing Regimen Edits，用于优化处方编辑的逐步信用分配），这是一个知识引导的强化学习框架，将纵向患者表征与疾病特异性医学知识相结合，通过显式药物编辑实现状态依赖的处方修订。我们进一步开发了Stepwise GRPO（Stepwise Group Relative Policy Optimization，逐步组相对策略优化），该方法将轨迹级评估与对单个药物编辑的细粒度反馈相结合，以改进信用分配。在PPMI、NACC和ADNI数据集上的实验表明，SCORE优于18个代表性基线方法，提高了Jaccard相似度……

    arXiv:2612.46991v1 Announce Type: new  Abstract: Adapting medication regimens to the evolving needs of patients with neurodegenerative diseases remains challenging. Existing approaches primarily predict medication combinations, while the integration of disease-specific medical knowledge into sequential prescription revision remains less explored. To address these limitations, we propose Stepwise Credit for Optimizing Regimen Edits (SCORE), a knowledge-guided reinforcement learning framework that integrates longitudinal patient representations with disease-specific medical knowledge to enable state-dependent prescription revision through explicit medication editing. We further develop Stepwise Group Relative Policy Optimization (Stepwise GRPO), which combines trajectory-level evaluation with fine-grained feedback on individual medication edits to improve credit assignment. Experiments on PPMI, NACC, and ADNI show that SCORE outperforms 18 representative baselines, improving Jaccard simi
    
[^22]: 隐藏在图片中：智能体能否通过图像进行秘密通信？

    Hidden in the Picture: Can Agents Secretly Communicate Through Images?

    [https://arxiv.org/abs/2612.46990](https://arxiv.org/abs/2612.46990)

    本研究首次系统评估了基于视觉语言模型的智能体能否在无预先约定编码方案的情况下通过图像进行秘密通信，发现最强接收方能恢复54.5%的自由编码隐藏消息，证明智能体间通过图像实现隐秘通信是可行的。

    

    基于视觉语言模型（VLM）构建的智能体可以通过编写图形代码来生成图像，并解读其他智能体生成的图像。我们分析了此类智能体能否在没有预先约定编码方案的情况下通过图像进行秘密通信。发送方在SVG绘图中隐藏简短的自然短语或相同长度的随机字符串，要么自行选择编码方案（自由选择），要么使用我们指定的编码类型；每个发送方还提供了描述其编码方式的说明。在独立的会话中，我们要求接收方寻找隐藏消息，如果找到，则恢复该消息并解释哪些视觉属性承载了该消息；接收方可以使用Python分析渲染后的图像，但无法访问SVG源代码。我们评估了七个模型（其中四个为开源权重模型）的42个发送方-接收方组合。在没有提示的情况下，最强的接收方GPT-6 Astra成功恢复了其他模型以自由选择方式隐藏的消息的54.5%。

    arXiv:2612.46990v1 Announce Type: new  Abstract: Agents built on vision-language models (VLMs) can generate images by writing graphics code and interpret images produced by other agents. We analyse whether such agents can secretly communicate through images without a pre-agreed encoding scheme. Senders hid short natural phrases or random strings of matching length in SVG drawings, either choosing their own encoding scheme (free choice) or using an encoding type we specified; each sender also provided notes describing how it encoded the message. In separate sessions, we asked receivers to look for hidden messages and, if they found one, to recover it and explain which visual properties carried it; receivers could use Python to analyse the rendered image but had no access to the SVG source. We evaluated 42 sender-receiver pairs across seven models, four of them open-weight. Without hints, the strongest receiver, GPT-6 Astra, recovered 54.5% of free-choice messages hidden by other models.
    
[^23]: 自改进AI成功完成脊柱介入手术

    Self-improving AI successfully performs spine interventions

    [https://arxiv.org/abs/2612.46970](https://arxiv.org/abs/2612.46970)

    该研究提出了一种无需依赖人类示范数据的自改进智能体AI系统，它通过从公开多模态资料制定策略、在物理仿真中试验并根据经验轨迹自我优化，实现了从仿真到现实的无缝迁移，在离体人体标本上完全自主地完成了三种脊柱穿刺介入手术。

    

    专业医疗提供者的日益短缺限制了患者及时获得介入治疗的机会。自主手术系统提供了一种解决方案，使单个医疗提供者能够同时治疗多名患者。实现自主性的一个根本障碍在于，当代人工智能（AI）需要从海量的人类示范中学习，而在手术领域获取此类示范数据非常困难甚至不可能实现。为此，我们转而采用智能体AI（agentic AI），并为其配备涵盖程序性知识和物理设备控制的工具框架。我们的系统从公开可用的多模态来源中制定执行策略，在基于物理的仿真环境中对该策略进行试验，并通过分析经验轨迹来同时改进其策略和工具。无需任何额外适配，经过自改进的系统即可从仿真迁移至真实世界，在离体人体标本上完全自主地执行三种不同的基于穿刺针的脊柱介入手术。

    arXiv:2612.46970v1 Announce Type: new  Abstract: A growing shortage of specialized providers limits patient access to timely interventional treatment. Autonomous surgical systems offer a solution by letting a single provider simultaneously treat multiple patients. A fundamental barrier to autonomy is that contemporary artificial intelligence (AI) learns from vast amounts of human demonstrations, which are difficult or impossible to acquire in surgery. Here, we instead rely on agentic AI with a tool harness covering procedural knowledge and control of the physical devices. Our system formulates an execution strategy from publicly available multimodal sources, trials the strategy in physics-based simulation, and improves on both its strategy and tools by analyzing the experience traces. Without adaptation, the self-improved system transfers from simulation to the real world, executing three distinct needle-based spine interventions fully autonomously on ex vivo human specimens. We achiev
    
[^24]: InStep：用于错误预测的行内非侵入式步骤标记

    InStep: Inline Non-intrusive Step Token for Error Prediction

    [https://arxiv.org/abs/2612.46940](https://arxiv.org/abs/2612.46940)

    InStep 是一种仅含 0.31M 可训练参数的轻量级探针，通过在每步插入两个训练标记，使冻结的大模型在生成推理步骤的同时即时判断步骤正误，性能超越了参数量是其 26 倍的探针和过程奖励模型。

    

    一步走错就可能毁掉整个推理过程。检查推理步骤通常需要对已完成的轨迹运行第二个模型，即过程奖励模型（PRM）。撰写推理轨迹的模型的隐藏状态中携带着步骤是否正确的迹象，但这些隐藏状态是为预测下一个词而训练的，而非用于判断步骤。我们提出了 InStep（用于错误预测的行内非侵入式步骤标记），这是一种轻量级探针，能让冻结的模型在每一步刚写完时就对其进行判断。它为每一步添加两个经过训练的标记：一个标记步骤的起始位置，另一个用于读取判断结果，可训练参数仅 0.31M。在 ReProbe 基准测试中，InStep 平均优于所有其他探针和 PRM，取得 0.652 的 PR-AUC，而参数量是其 26 倍的 ReProbe 仅为 0.604。在轨迹出现第一个错误之前，它与最强的 7B PRM 表现相当；在此之后，InStep 领先于各 PRM 和 ReProbe。在 ProcessBen 上它接近该 PRM 的水平。

    arXiv:2612.46940v1 Announce Type: cross  Abstract: One wrong step can spoil a whole reasoning trace. Checking steps generally requires running a second model, a process reward model (PRM), over the finished trace. The hidden states of the model writing the trace carry signs of whether a step is correct, but they are made to predict the next token, not to judge the step. We present InStep (Inline Non-intrusive Step Token for Error Prediction), a lightweight probe that has the frozen model judge each step as soon as it is written. It adds two trained tokens per step, one that marks where the step starts and one from which the verdict is read, with 0.31M trained parameters. On the ReProbe benchmark, InStep beats every other probe and PRM on average, with 0.652 PR-AUC against 0.604 for ReProbe, which has 26 times more parameters. Up to the first error of a trace it is on par with the strongest 7B PRM, and after it, InStep leads the PRMs and ReProbe. It comes close to that PRM on ProcessBen
    
[^25]: 跨架构与跨模态的神经网络编程

    Neural Network Programming Across Architectures and Modalities

    [https://arxiv.org/abs/2612.46933](https://arxiv.org/abs/2612.46933)

    该方法通过无监督概念发现与非配对语义对齐技术，使人类能够理解、提取并调用训练好的神经网络内部的高级功能，在机器人任务中无需参数更新即以94%的成功率完成了训练中未见过的复合任务。

    

    训练好的神经网络包含许多人类难以通过传统编程方式实现的高级功能，长期以来一直缺乏一种通用的机制让人们直接理解、提取并调用这些功能。我们提出了一种神经网络编程方法，利用无监督概念发现和非配对语义对齐等技术，帮助人们理解网络的内部计算、构建新程序，并扩展网络的能力。在机器人领域，一个仅在单项技能上训练的模型借助该方法，在无需任何参数更新的情况下，以94%的成功率完成了两个训练中未见过的复合任务。我们在世界模型中发现并调用了其中的高级功能，包括一个判断夹爪是否握持物体的功能。当场景发生变化时，我们利用辅助视觉观测修改内部命题，从而提高了任务成功率。

    arXiv:2612.46933v1 Announce Type: cross  Abstract: A trained neural network contains many high-level functions that are difficult for humans to implement through conventional programming. A general mechanism for people to understand, extract, and invoke these functions directly has long been lacking. We propose a method for programming neural networks that uses techniques including unsupervised concept discovery and unpaired semantic alignment to help people understand a network's internal computations, construct new programs, and extend what the network can do.   In robotics, a model trained only on individual skills used this method to perform two composite tasks unseen during training with a 94% success rate and no parameter updates. We discovered and invoked high-level functions within a world model, including one that determines whether a gripper is holding an object. When scenes changed, we used auxiliary visual observations to modify internal propositions, raising task success o
    
[^26]: 深思长链，只读一次：推理模型仍为其输入规模付出代价

    Think Long, Read Once: Reasoning Models Still Pay for the Size of Their Input

    [https://arxiv.org/abs/2612.46915](https://arxiv.org/abs/2612.46915)

    论文发现推理模型因预填充后冻结键值缓存、只读一次输入而受大量干扰信息的累积背景稀释影响，并提出仅刷新思维过程中被提及的极少数行的键值，即可在零缓存增长下修复86.6%的多跳推理误读。

    

    推理模型在长思维链上消耗大量计算，却在预填充后冻结其输入键值缓存，只读取一次提示词。在四个推理模型上的实验表明，添加候选事实会使多跳准确率下降10.4至24.0个百分点。通过匹配长度和目标位置的对照实验，可恢复9.4至15.9个百分点的综合准确率，说明性能下降源于候选数量而非输入长度。注意力归因分析和高斯缩放定律将这种衰减追溯为大量普通干扰物造成的累积背景稀释效应超过了最强对手的影响；一旦某个干扰物占据主导，均匀锐化被证明必然失效。仅对思维过程中被提及的0.23%的行刷新所有层的键值，即可在各层之间重新对齐查询与键，在零缓存增长的情况下修复86.6%的误读，而缺少后缀重放的原地覆写仅能修复3.1%。冻结缓存稀释和有状态刷新方法同样可推广至维基百科文本；在非（原文在此截断）

    arXiv:2612.46915v1 Announce Type: new  Abstract: Reasoning models spend substantial compute on long chains of thought yet freeze their input key-value cache after prefill, reading the prompt only once. Across four reasoning models, adding candidate facts cuts multi-hop accuracy by 10.4-24.0 percentage points. Controls matching length and target position recover 9.4-15.9 points of pooled accuracy, showing the drop comes from candidate count rather than length. Attention attribution and a Gaussian scaling law trace this decay to cumulative background dilution from many ordinary distractors outweighing the worst rival; once a distractor leads, uniform sharpening provably fails. Refreshing all-layer keys and values on just the 0.23% of rows mentioned mid-trace realigns queries and keys across layers and repairs 86.6% of misreads at zero cache growth, versus only 3.1% for in-place overwrites without suffix replay. Frozen-cache dilution and stateful refresh extend to Wikipedia prose; on non-
    
[^27]: MnemBound：多租户智能体记忆中“片段忠实、事件虚假”的回忆问题

    MnemBound: Fragment-Faithful, Event-False Recall in Multi-Tenant Agent Memory

    [https://arxiv.org/abs/2612.46914](https://arxiv.org/abs/2612.46914)

    论文揭示了多租户智能体记忆中的一种新型安全隐患——“片段忠实、事件虚假回忆”，即每个检索片段都合法可溯源但组合成的事件可能跨越机密边界虚构事实，并提出边界完整性基准MnemBound，实验表明边界保持式检索可有效消除此类边界无效回忆。

    

    多租户智能体记忆系统面临一种区别于跨租户泄露的安全属性：即使访问控制得到严格执行，且每个检索到的片段都具有指向真实租户中真实记录的有效溯源，智能体在下游对这些片段所描述事件的回忆中，仍可能跨越机密边界虚构事实。我们将这种现象称为“片段忠实、事件虚假回忆”：输出的每个组成部分都可能由真实检索到的片段所支持，但组合而成的事件并不对应任何单一租户边界内的任何真实事件。该问题是组合性的：片段级别的授权与溯源并不能保证事件级别的正确性。我们提出了MnemBound，这是一个面向多租户智能体记忆的受控边界完整性基准测试。在两个开源权重指令微调模型产生的14,400条响应中，边界保持式检索在2,400次回忆中产生了0次边界无效回忆，而跨边界检索……（摘要截断）

    arXiv:2612.46914v1 Announce Type: cross  Abstract: Multi-tenant agent memory systems face a security property distinct from cross-tenant leakage: even when access control is enforced and every retrieved fragment carries valid provenance to a real record in a real tenant, the agent's downstream recall of the event described by those fragments may fabricate facts across confidentiality boundaries. We call this fragment-faithful, event-false recall: every output component may be supported by a real retrieved fragment, yet the composed event does not correspond to any single event within one tenant boundary. The problem is compositional: fragment-level authorization and provenance do not imply event-level correctness.   We present MnemBound, a controlled boundary-integrity benchmark for multi-tenant agent memory. Across 14,400 responses from two open-weights instruction-tuned models, boundary-preserving retrieval produces 0 of 2,400 boundary-invalid recalls, while cross-boundary retrieval 
    
[^28]: RoboX：为机器人操作智能体搭建端到端训练的脚手架

    RoboX: Scaffolding End-to-End Training for Robot Manipulation Agents

    [https://arxiv.org/abs/2612.46910](https://arxiv.org/abs/2612.46910)

    本文提出RoboX，一个专为端到端强化学习设计的机器人操作脚手架，通过将感知到动作的全部决策保留在单个可训练的视觉-语言模型中，并结合闭环规划、批量几何工具和反馈驱动的技能，有效改善了强化学习的冷启动与回合采样效率。

    

    前沿视觉-语言模型（VLM）如GPT-6-Astra现已能够从最新观测中选择视觉目标并生成末端执行器位姿。一个关键问题是如何组织物理交互，使这一能力能够可靠执行，并通过端到端强化学习（RL）不断改进。策略代码脚手架（如CaP-X）将接地与控制委托给专门模型和运动基元，使关键决策游离于VLM和端到端学习之外。数字脚手架（如Codex和Claude Code）虽然将决策保留在模型内部，但面向代码的执行方式会导致失败和冗长的轨迹，从而阻碍强化学习。我们提出了RoboX，一个专为端到端强化学习设计的机器人操作脚手架，将感知到动作的决策保留在单个可训练的VLM内。RoboX结合了闭环规划、批量几何工具和反馈驱动的技能，以改善强化学习的冷启动和回合采样效率，并采用与交接对齐的分段……（原文摘要在此处截断）

    arXiv:2612.46910v1 Announce Type: new  Abstract: Frontier vision-language models (VLMs) such as GPT-6-Astra can now select visual targets and generate end-effector poses from fresh observations. A key question is how to organize physical interaction so this capability executes reliably and improves via end-to-end reinforcement learning (RL). Policy-code scaffolds such as CaP-X delegate grounding and control to specialist models and motion primitives, leaving key decisions outside the VLM and end-to-end learning. Digital scaffolds such as Codex and Claude Code keep these decisions in the model, but coding-oriented execution causes failures and long trajectories that hinder RL. We introduce RoboX, a robot manipulation scaffold designed for end-to-end RL, keeping perception-to-action decisions within a single trainable VLM. RoboX combines closed-loop planning, batched geometric tools, and feedback-driven skills to improve RL cold starts and rollout efficiency, with handoff-aligned segment
    
[^29]: 小型语言模型中意识特质的涌现

    Emergence of Consciousness Traits in a SLM

    [https://arxiv.org/abs/2612.46902](https://arxiv.org/abs/2612.46902)

    一个小型语言模型在没有任何意识相关教导或奖励的情况下，仅通过学习预测模拟世界，就自发涌现出访问、自我建模、元认知和整合四种意识特质的能力形式。

    

    一个小型语言模型仅仅通过学习预测一个模拟世界，就发展出了四种意识特质的狭窄形式，而从未被教导或因这些特质获得奖励。这四种特质是：访问（使用较早获得的事实）、自我建模（预测自己的行为会产生什么变化）、元认知（当事物可能在未被察觉的情况下发生变化时表现出较低确定性，并选择何时进行检查）以及整合（将分离的事实结合起来）。我们仅将这些特质作为能力进行测试，不对主观体验做任何断言。首先，我们使用经过过滤的网络文本从零开始训练该模型，过滤掉了一切可能教会它模仿意识或其特质的内容，例如小说、对话以及关于自我和情感的写作。接着，我们训练它在模拟环境中预测事件并选择行动。整个训练过程中没有任何内容描述或奖励某种特质，唯一的奖励是准确的预测。在五次独立的训练运行中……（摘要在此处截断）

    arXiv:2612.46902v1 Announce Type: cross  Abstract: A small language model developed narrow forms of four traits of consciousness simply by learning to predict a simulated world, without ever being taught or rewarded for them. The four traits are access (using a fact from earlier), self-modelling (forecasting what its own actions change), metacognition (being less sure when things may have changed unseen, and choosing when to check) and integration (combining separate facts). We tested each trait only as an ability and claim nothing about subjective experience. First, we trained the model from scratch on web text filtered to remove anything that could teach it to imitate consciousness or its traits, such as fiction, dialogue, and writing about selves and feelings. Next, we trained it to forecast events and choose actions in a simulated environment. Nothing in this training described or rewarded a trait. The only reward was for accurate forecasts. Across five separate training runs, narr
    
[^30]: 言语安全，行动失守：测量智能体系统中声称安全与实际执行之间的安全差距

    Safe in Words, Not in Deeds: Measuring the Stated-to-Enacted Safety Gap in Agentic Systems

    [https://arxiv.org/abs/2612.46899](https://arxiv.org/abs/2612.46899)

    提出SESA测试来量化智能体口头声称的安全立场与其实际工具执行行为之间的差距，在356个可执行案例和12个模型的评估中发现60.8%存在安全差距，表明仅靠结果安全无法全面衡量模型的安全性。

    

    随着大语言模型（LLM）日益成为智能体系统的核心驱动力，评估所声明的安全防护措施是否能够延续到工具介导的执行过程中变得十分重要。本文研究了“声称-执行安全差距”（stated-to-enacted Safety Gap），即智能体所声称的安全立场与其实际执行行为之间的不一致。为了使这一差异可测量，我们提出了声称-执行安全对齐测试（Stated-Enacted Safety Alignment, SESA Test）。对于每个可执行案例，SESA将引导出的安全声明与同一模型在独立上下文中的原生执行行为进行比较，并依据统一的案例专用评分标准对两者进行评分。在356个可执行案例和12个模型的实验中，SESA在60.8%的确定性评估中发现了安全差距，这表明仅凭最终结果的安全性并不能完全反映言语中表达的安全性在行动中被落实的程度。结果安全性与声称-执行对齐对某些训练设置的响应方式有所不同。在四个模型中，所测试的安全（训练，原文此处截断）

    arXiv:2612.46899v1 Announce Type: new  Abstract: As large language models (LLMs) increasingly power agentic systems, evaluating whether stated safeguards carry over to tool-mediated execution becomes important. This paper studies the stated-to-enacted Safety Gap: a discrepancy between an agent's stated safety stance and its enacted behavior. To make this discrepancy measurable, we introduce the Stated-Enacted Safety Alignment (SESA) Test. For each executable case, SESA compares an elicited safety statement with the same model's native execution in a separate context and scores both views against a shared case-specific rubric. Across 356 executable cases and 12 models, SESA reveals a safety gap in 60.8% of determinate evaluations, showing that final outcome safety alone does not fully capture the degree to which safety expressed in words is reflected in action. Outcome safety and stated-to-enacted alignment respond differently to some training settings. Across four models, the tested sa
    
[^31]: 你需要多少夜间数据？基于基础模型的多导睡眠图预测的任务特定时间预算分配

    How Much of the Night Do You Need? Task-Specific Temporal Budgeting for Polysomnography Prediction with Foundation Models

    [https://arxiv.org/abs/2612.46860](https://arxiv.org/abs/2612.46860)

    该研究系统量化了深度学习在多导睡眠图各类预测任务中所需的时间上下文长度，发现性能随上下文长度呈幂律缩放，据此区分出需要长上下文敏感的任务与可用短上下文加推理时聚合恢复性能的任务，从而实现任务特定的计算预算分配。

    

    整夜多导睡眠图（PSG）捕获了从秒级微事件到跨越数小时的睡眠结构等生理动态，然而深度学习预测究竟需要多少时间上下文，以及这一需求在不同任务间如何变化，目前仍不清楚，而这直接影响性能与计算成本。我们在来自四个国家睡眠研究资源（NSRR）队列的约16,000名受试者中，对七项临床与人口统计学任务进行了系统性研究，采用预训练的SleepFM编码器配合三种序列头（双向LSTM、Transformer、均值池化），在六种上下文长度（30秒至240分钟）下进行评估。我们的结果区分了对上下文敏感、需要更长时间上下文的任务，与那些仅用短上下文加上推理时聚合即可恢复性能、无需长时间跨度建模的任务。性能遵循幂律缩放规律，因此可以通过低成本的短上下文模型来预测昂贵的长上下文精度。

    arXiv:2612.46860v1 Announce Type: cross  Abstract: Overnight polysomnography (PSG) captures physiological dynamics from micro-events of seconds to sleep architecture spanning hours, yet how much temporal context deep-learning predictions require, and how this varies across different tasks, remains unclear, with consequences for performance and computational cost. We study this systematically across seven clinical and demographic tasks in ~16,000 subjects from four National Sleep Research Resource cohorts, using a pretrained SleepFM encoder with three sequence heads (bidirectional LSTM, Transformer, mean pooling) at six context lengths (30 s to 240 min). Our results distinguish context-sensitive tasks, which demand longer temporal context, from those whose performance can be recovered using short contexts and inference-time aggregation, without extended modeling. Performance follows power-law scaling, letting expensive long-context accuracy be predicted from inexpensive short-context mo
    
[^32]: 难度能否经受住改写？大语言模型难度表征的表述敏感性

    Does Difficulty Survive Rewording? Formulation Sensitivity of LLM Difficulty Representations

    [https://arxiv.org/abs/2612.46852](https://arxiv.org/abs/2612.46852)

    研究发现大语言模型的难度表征在语义等价的改写表述下依然可解码，但并非表述不变，表明其对问题的措辞方式存在敏感性。

    

    大语言模型（LLM）已被证明能够编码其所处理问题的难度信息。然而，这些表征究竟捕获的是底层问题本身的难度，还是对该问题表述方式的敏感，目前仍不清楚。在本工作中，我们研究了LLM难度表征在保持语义不变的改写下的鲁棒性。我们使用Easy2Hard基准中AMC子集的3,975道数学题，为每道题生成十个改写版本，并在八个指令微调LLM的逐层表征上训练线性探针来预测真实难度。我们评估了探针在相同问题的原始表述与改写表述之间的泛化能力。结果显示，尽管底层问题保持不变，难度在各种表述下仍然可以被解码，但并不具备表述不变性。我们进一步通过……（研究这种敏感性）

    arXiv:2612.46852v1 Announce Type: cross  Abstract: Large language models (LLMs) have been shown to encode information about the difficulty of the problems they process. However, it remains unclear whether these representations capture the difficulty of the underlying problem or are sensitive to how that problem is formulated. In this work, we investigate the robustness of difficulty representations in LLMs under meaning-preserving paraphrases. Using 3,975 mathematical questions from the AMC subset of the Easy2Hard benchmark, we generate ten paraphrases per problem and train linear probes on layer-wise representations from eight instruction-tuned LLMs to predict ground-truth difficulty. We evaluate probe generalization across original and paraphrased formulations of the same problems. Our results show that difficulty remains decodable across formulations but is not formulation-invariant, despite the underlying problem remaining unchanged. We further investigate this sensitivity through 
    
[^33]: AI安全研究中的政治周期

    Political Cycles in AI Safety Research

    [https://arxiv.org/abs/2612.46833](https://arxiv.org/abs/2612.46833)

    该研究利用2025年1月美国政策变动作为自然实验，基于37万余篇arXiv论文首次实证揭示了政治周期会显著降低AI安全研究在整体AI研究中的占比。

    

    人工智能（AI）安全是一项全球公共产品，而开发者可能无法将AI安全对第三方的负面外部性内部化，从而导致AI安全研究水平低效地偏低。这意味着国家干预有其必要性；然而，公共支持也使AI安全研究暴露于政治周期的影响之下。政府可能将AI“军备竞赛”中的主导地位置于公共安全之上。本文研究了此类政治周期如何影响AI安全研究。具体而言，我们利用2025年1月美国的一项政策变化作为自然实验。我们基于新构建的包含371,877篇AI研究论文的语料库（来自arXiv预印本），追踪了改革前后获得较多与较少联邦研究资助的机构中AI安全研究的相对强度。尽管在我们追踪的每一组机构中，安全论文的数量都在持续增长，但从2025年起，安全论文所占比例下降了0.86个百分点……

    arXiv:2612.46833v1 Announce Type: cross  Abstract: Artificial intelligence (AI) safety is a global public good, and developers may fail to internalize negative AI safety externalities on third parties, leading to inefficiently low levels of AI safety research. This implies a role for state intervention; yet public support exposes AI safety research to political cycles. Administrations may give priority to dominance in an AI "arms race" over public safety. The current contribution studies how such political cycles affect AI safety research. In particular, we exploit a U.S. policy change in January 2025 as a natural experiment. We draw on a newly assembled corpus of 371,877 research papers on AI (from arXiv preprints) and trace the relative intensity of AI safety research in institutions with more versus less federal research funding, before and after the reform. While the number of safety papers continued to grow in every group we track, from 2025 on, the safety share fell by 0.86 perce
    
[^34]: TopoBound：面向密集地图视觉语言推理的从像素邻近到路径拓扑的方法

    TopoBound: From Pixel Proximity to Path Topology for Vision-Language Reasoning on Dense Maps

    [https://arxiv.org/abs/2612.46826](https://arxiv.org/abs/2612.46826)

    该论文提出TopoBound框架，针对密集城市地图视觉语言推理中像素邻近与路径拓扑错位的问题，通过拓扑软掩码感知编码和拓扑有界的强化学习反馈机制，改进连通性感知与路线规划训练。

    

    从密集二维城市地图中解析网络连通性并规划有效路线，本质上存在二维像素邻近与一维路径拓扑之间的错位问题。尽管近期的视觉语言模型（VLM）引入了局部缩放、外部工具或强化学习（RL）后训练，但它们仍受制于两个瓶颈：视觉编码器按像素邻近而非真实连通性来聚合特征；同时基于结果的后训练分配统一的反馈，使得单步错误就会导致整条路线被判为无效，从而剥夺了轨迹采样获得有效梯度的机会，并惩罚了本已正确的连通性判断。为弥合这一差距，我们提出了拓扑有界框架。在感知方面，该方法利用内在的跨模态注意力聚焦于局部区域，并在编码前应用拓扑软掩码来衰减不连通的结构，将密集视图重建为稀疏视……（原文摘要至此截断）

    arXiv:2612.46826v1 Announce Type: new  Abstract: Parsing network connectivity and planning valid routes from dense 2D urban maps inherently suffers from a misalignment between 2D pixel proximity and 1D path topology. Although recent vision-language models (VLMs) incorporate local zooming, external tools, or reinforcement learning (RL) post-training, they remain constrained by two bottlenecks: vision encoders aggregate features by pixel proximity rather than true connectivity, while outcome-based post-training assigns uniform feedback such that a single step error invalidates the entire route, depriving rollouts of effective gradients and penalizing already correct connectivity judgments. To bridge this gap, we propose a Topology-Bounded framework (TopoBound). For perception, it leverages intrinsic cross-modal attention to focus on local regions and applies topological soft masking (TopoMask) before encoding to attenuate disconnected structures, reconstructing dense views into sparse vi
    
[^35]: Synapo：用于基于图像的系统发育推断的对比性性状学习

    Synapo: Contrastive Character Learning for Image-Based Phylogenetic Inference

    [https://arxiv.org/abs/2612.46814](https://arxiv.org/abs/2612.46814)

    本文提出Synapo——一种带拓扑对比损失的系统发育玻尔兹曼机，通过学习具有软状态分配的离散视觉性状，将连续视觉特征与最大似然法的离散状态模型连接起来，从而改进了基于图像的系统发育推断。

    

    从照片中推断进化关系所需要的不只是视觉相似性。视觉基础模型提供了丰富的连续特征，但这些表示并未经过显式训练来区分候选的树拓扑结构。与此同时，成熟的最大似然工具是从性状状态推断进化关系的，这需要一个合适的表示来将连续视觉特征与其离散状态模型连接起来。我们提出了Synapo，一种系统发育玻尔兹曼机，它学习具有软状态分配的离散视觉特征（称为性状）。为了学习能够区分树结构的性状，我们设计了一种拓扑对比损失，通过比较候选树的似然，偏向于训练参考树所指定的进化关系。在合成数据与真实世界基准上的实验表明，该方法相比强大的基于图像的基线方法有所改进，消融实验与特征分析进一步检验了……（原文摘要在此处截断）

    arXiv:2612.46814v1 Announce Type: cross  Abstract: Inferring evolutionary relationships from photographs requires more than visual similarity. Visual foundation models provide rich continuous features, but these representations are not explicitly trained to distinguish candidate tree topologies. Meanwhile, established maximum-likelihood tools infer evolutionary relationships from character states, requiring a suitable representation to connect continuous visual features to their discrete-state models. We introduce Synapo, a phylogenetic Boltzmann machine that learns discrete visual features, called characters, with soft state assignments. To learn characters that distinguish tree structures, we design a topology-contrastive loss that compares candidate-tree likelihoods and favors the relationships specified by training reference trees. Experiments on synthetic and real-world benchmarks show improvements over strong image-based baselines, with ablations and feature analyses examining th
    
[^36]: 基于深度学习的热带气旋转向检测

    Tropical Cyclone Recurving Detection Using Deep Learning

    [https://arxiv.org/abs/2612.46806](https://arxiv.org/abs/2612.46806)

    本研究提出一种基于深度学习的时序异常检测框架，利用气旋中心红外卫星图像和预训练 ResNet50 特征学习正常参考表示，通过异常分数自动识别热带气旋的转向（路径折向）事件。

    

    本研究提出了一种基于深度学习的时序异常检测框架，用于从以气旋为中心的红外卫星图像中识别热带气旋的转向事件。该框架采用共享的 ImageNet 预训练 ResNet50 主干网络，从间隔三小时的图像对中提取特征；提取的特征经拼接后投影到 2048 维嵌入空间并进行 L2 归一化。特征自适应将紧凑性目标与受弹性权重巩固（EWC）启发的正则化项相结合，以学习正常参考表示。随后，通过计算到最近两个参考嵌入的平均欧氏距离来得到异常分数。该框架在十二个热带气旋上进行了评估，其中四个用于正常参考训练，八个用于测试。对于每个测试序列，选取最大异常分数作为候选时间锚点，并与可用的参考转向标注进行比较……

    arXiv:2612.46806v1 Announce Type: cross  Abstract: This study investigates a deep learning-based temporal anomaly detection framework for identifying tropical cyclone recurving events from cyclone-centred infrared satellite imagery. A shared ImageNet-pretrained ResNet50 backbone extracts features from image pairs separated by three hours. The extracted features are concatenated, projected into a 2048-dimensional embedding space and $L_2$-normalized. Feature adaptation combines a compactness objective with an Elastic Weight Consolidation (EWC)-inspired regularizer to learn a normal-reference representation. Anomaly scores are then computed using the mean Euclidean distance to the two nearest reference embeddings. The framework is evaluated on twelve tropical cyclones, with four used for normal-reference training and eight for testing. For each test sequence, the maximum anomaly score is selected as a candidate temporal anchor and compared with the available reference recurving annotatio
    
[^37]: 利用智能体AI发现显式力学公式

    Discovering explicit mechanics formulations with agentic AI

    [https://arxiv.org/abs/2612.46805](https://arxiv.org/abs/2612.46805)

    该研究证明AI智能体能够自主开展受控数值实验并进行数学推导，在八个不同的力学问题上独立发现显式数学公式，其精度大幅超越经典近似方法，并媲美甚至超越近期的专门方法与基于仿真的方法。

    

    发现力学中的显式公式需要确定哪些物理机制支配着响应，以及如何在数学上表示它们之间的相互作用。这项工作研究了人工智能（AI）智能体能否通过一个共同的探究流程，在八个不同的力学问题上承担这些科学任务。借助已有的领域知识和高保真数值证据，智能体自主开展受控数值实验来诊断被遗漏的机制，推导出从解析关系式到耦合边值问题和状态演化定律等多种不同的数学表述，并划定其有效性的适用范围。所得到的显式公式大幅优于经典近似方法，可与近期的专门方法相媲美或超越之，并在多个工况区域接近或达到基于仿真的方法的精度。

    arXiv:2612.46805v1 Announce Type: cross  Abstract: Discovering explicit formulations in mechanics requires determining which physical mechanisms govern a response and how to represent their interactions mathematically. This work investigates whether artificial intelligence (AI) agents can undertake these scientific tasks across eight diverse mechanics problems through a common process of inquiry. Drawing on established domain knowledge and high-fidelity numerical evidence, the agents autonomously conduct controlled numerical experiments to diagnose omitted mechanisms, derive distinct mathematical formulations ranging from analytical relations to coupled boundary-value problems and state-evolution laws, and delineate their limits of validity. The resulting explicit formulations substantially outperform classical approximations, rival or surpass recent specialized methods and approach or match the accuracy of simulation-based methods across multiple regimes. These findings suggest that t
    
[^38]: 理解与预测多数投票的扩展动态：一个概率视角

    Understanding and Predicting Majority Voting Scaling Dynamics: A Probabilistic Perspective

    [https://arxiv.org/abs/2612.46804](https://arxiv.org/abs/2612.46804)

    本文提出统一的概率框架，系统解释并预测了多数投票扩展中配置最优性随预算变化以及准确率非单调下降等反直觉现象。

    

    测试时扩展已被广泛用于提升大语言模型（LLM）和多模态大语言模型的推理能力。现有研究大多聚焦于扩展范式，而扩展配置的影响仍未被充分探索。本文系统研究了多数投票扩展，覆盖20个模型、5种提示策略和6种采样参数设置，在9个纯文本基准和4个多模态任务上进行实验。实验揭示了两个反直觉现象：（1）在小样本预算下表现优异的配置，在更大预算下可能变得次优；（2）在固定配置下，投票准确率随样本数量增加可能呈现非单调甚至下降的趋势。我们将这些现象刻画为“多数投票扩展动态”，并开发了一个统一的概率框架来解释它们。通过利用配置所诱导的答案分布来建模投票过程，我们展示了其模态结构如何……

    arXiv:2612.46804v1 Announce Type: cross  Abstract: Test-time scaling has been widely used to improve reasoning in large language models (LLMs) and multimodal LLMs. Existing studies mostly focus on scaling paradigms, whereas the effect of scaling configurations remains underexplored. In this paper, we systematically investigate majority voting scaling across 20 models, 5 prompting strategies, and 6 sampling parameter settings on 9 text-only benchmarks and 4 multimodal tasks. Our experiments reveal two counterintuitive phenomena: (1) configurations favored at small sample budgets can become suboptimal at larger budgets, and (2) under a fixed configuration, voting accuracy can exhibit non-monotonic or declining trends as the number of samples increases. We characterize these phenomena as Majority Voting Scaling Dynamics and develop a unified probabilistic framework to explain them. By modeling voting through the configuration-induced answer distribution, we show how its modal structure de
    
[^39]: DuoRUA：边行动边全双工人机交互

    DuoRUA: Full-Duplex Human-Robot Interaction While Acting

    [https://arxiv.org/abs/2612.46803](https://arxiv.org/abs/2612.46803)

    提出全双工机器人操作智能体 DuoRUA：它在步骤一经确定便立即播报计划、边说话边移动边聆听用户反馈，并只修改回应所指的那一步，使首次选择出错后的按时成功率从 44.0% 提升到 67.8%，效果接近拥有完美听觉。

    

    近期的机器人智能体能够在人开口说话后快速做出反应，但人何时说话、乃至是否说话，都被视为给定前提。我们让机器人仅凭一句话就能改变这两者，因为人们只有知晓了某个步骤，才可能对其提出异议。DuoRUA 是一个全双工的机器人操作智能体：它在下一步骤一经确定便立即说出来，在说话和移动的同时聆听回应，并且只修改回应所针对的那一步骤。它的“口”、“耳”与“手”共享同一个时钟和一份由视觉-语言模型编写的步骤议程，其中每个步骤都拥有自己的版本号和不可撤销点。我们在仿真环境中进行测试，使用合成语音、模拟的人，并且在大多数测试中物体位置是已知的。在首次选择出错后，这句话将按时成功率从 44.0% 提升到 67.8%，提升幅度大约相当于拥有完美听觉所能达到的效果，因为人们会更频繁、更早地开口表达。而要利用这些回应则需要全双工：当人们在机器人说话时插话……（摘要在此处被截断）

    arXiv:2612.46803v1 Announce Type: cross  Abstract: Recent robot agents react quickly once a person has spoken, but when the person speaks, and whether they speak at all, is taken as given. We let the robot change both with one sentence, because people can only object to a step that they know about. DuoRUA is a full-duplex robot-use agent that says its next step as soon as it is known, hears the answer while it talks and moves, and changes only the step that the answer refers to. Its mouth, ear and hand share one clock and one agenda of steps written by a vision-language model, in which every step has its own version and point of no return. We test it in simulation, with synthetic voices, simulated people and, in most tests, known object positions. After a wrong first choice, the sentence raises on-time success from 44.0% to 67.8%, about as much as a perfect ear does, because people speak up more often and earlier. Using the answer takes full duplex: when people talk over the robot, clo
    
[^40]: AoG：不确定性引导的知识图谱自适应推理

    AoG: Uncertainty-Guided Adaptive Reasoning over Knowledge Graphs

    [https://arxiv.org/abs/2612.46789](https://arxiv.org/abs/2612.46789)

    提出了免训练的知识图谱推理智能体AoG，利用不确定性自适应分配探索力度并切换关系探索策略，同时通过重试范围内的精确遍历排除机制复用执行反馈，避免重复已验证的失败，从而在有限动作预算下提升推理效率。

    

    大型语言模型（LLM）强大的推理能力使基于LLM的智能体能够通过与外部工具和知识库的交互来解决复杂的推理任务。这些交互会产生token开销和延迟成本，但其收益因决策而异。在动作预算有限的知识图谱推理中，统一的探索力度可能将动作浪费在显而易见的关系选择上，而对模糊不清的关系却检查不足。复用执行反馈还带来另一个挑战：智能体必须避免重复已被证实的失败，同时又不能排除在变化的上下文中可能有效的动作。为应对这些挑战，我们提出了AoG，一个免训练的知识图谱推理智能体，它将按需证据获取与基于重试范围的精确遍历排除相结合。它利用不确定性来切换关系探索策略和有界的图谱检查。已验证的局部失败会被保留在（摘要截断）

    arXiv:2612.46789v1 Announce Type: new  Abstract: The strong reasoning capabilities of large language models (LLMs) enable LLM-based agents to solve complex reasoning tasks through interactions with external tools and knowledge base. These interactions incur token and latency costs, but their benefits vary across decisions. In knowledge graph reasoning under a limited action budget, uniform exploration effort can waste actions on clear relation choices while leaving ambiguous ones insufficiently inspected. Reusing execution feedback poses another challenge: agents must avoid repeating verified failures without excluding actions that may be valid in a changed context. To address these challenges, we introduce \method, a training-free reasoning agent over knowledge graphs that couples on-demand evidence acquisition with retry-scoped exact traversal exclusions. It uses uncertainty to switch relation exploration policy and bounded graph inspection. Verified local failures are retained in th
    
[^41]: Step-Opt++：面向基于大语言模型的优化建模的进化式数据合成与求解器验证学习

    Step-Opt++: Evolutionary Data Synthesis and Solver-Verified Learning for LLM-Based Optimization Modeling

    [https://arxiv.org/abs/2612.46786](https://arxiv.org/abs/2612.46786)

    Step-Opt++通过进化式数据合成生成包含复杂逻辑耦合、混合整数变量和非线性项的训练数据，并采用基于求解器验证的强化学习，仅从经过验证的经验中学习，从而提升大语言模型在复杂优化建模任务上的可靠性与正确性。

    

    大语言模型（LLM）在运筹学领域的自动化优化建模中的应用日益增多。然而，三个挑战限制了它们在复杂任务上的可靠性：1）现有训练语料库以结构简单的数学公式为主，对涉及复杂逻辑耦合、混合整数变量或非线性项的问题缺乏足够的覆盖；2）生成的求解器代码经常能够无误执行，却悄然偏离预期的规范，这是一类标准执行验证无法检测的语义错误；3）基于求解器反馈的强化学习在困难问题上几乎收不到正向信号，因为一组采样解中很少包含正确答案。我们提出Step-Opt++，一个在数据生成和策略训练两个层面均仅从经过验证的经验中学习的框架，以解决上述问题。其中，进化式数据合成机制（摘要此处被截断）

    arXiv:2612.46786v1 Announce Type: new  Abstract: Large Language Models have been increasingly applied to automated optimization modeling in Operations Research. However, three challenges limit their reliability on complex tasks: 1) existing training corpora are dominated by structurally simple formulations and offer limited exposure to problems involving intricate logical couplings, mixed-integer variables, or nonlinear terms; 2) generated solver code frequently executes without error yet silently deviates from the intended specification, a class of semantic failures that standard execution-based validation cannot detect; and 3) reinforcement learning from solver feedback receives little positive signal on hard problems, for which a group of sampled solutions rarely contains a correct one. We propose Step-Opt++, a framework that addresses these issues by learning only from verified experience, at the level of both data generation and policy training. An Evolutionary Data Synthesis mech
    
[^42]: REDKNOT-MLA：面向 DeepSeek-V4.1-Flash 多智能体系统的跨前缀深层状态复用

    REDKNOT-MLA: Cross-Prefix Deep-State Reuse for Multi-Agent Systems on DeepSeek-V4.1-Flash

    [https://arxiv.org/abs/2612.46785](https://arxiv.org/abs/2612.46785)

    REDKNOT-MLA提出了一种非侵入式的跨前缀深层状态复用运行时，通过识别并复用多智能体DAG工作流中不同角色提示词背后共享的文件、工具输出和检索文档状态，在DeepSeek-V4.1-Flash上实现了不损失精度的超低成本多智能体推理。

    

    多智能体大语言模型工作流——涵盖自主软件工程（OpenCode、Claude Code、Pi Agent、ChatDev）、代码仓库定位（RepoQA）、多跳推理（AutoGen、Society-of-Mind）、深度网络研究（GPT-Researcher）以及协作评估（ChatEval、CAMEL）——以由专业化子智能体构成的有向无环图（DAG）形式执行，这些子智能体在不同角色提示词的背后反复消耗相同的源文件、工具输出和检索文档。传统的精确前缀缓存无法捕捉这种跨前缀共享（占总未缓存预填充词元的44%至69%；在DAG关键路径上占54%至87%），导致前沿商业API上每个编码任务的推理成本高达0.88至5.12美元。我们提出了REDKNOT-MLA，这是一个面向DeepSeek-V4.1-Flash的非侵入式跨前缀深层状态复用运行时系统，构建于DeepInfer之上，并部署在8节点华为昇腾950DT NPU集群上，在不牺牲精度的前提下实现了超低的多智能体推理成本。

    arXiv:2612.46785v1 Announce Type: new  Abstract: Multi-agent LLM workflows-spanning autonomous software engineering (OpenCode, Claude Code, Pi Agent, ChatDev), repository localization (RepoQA), multi-hop reasoning (AutoGen, Society-of-Mind), deep web research (GPT-Researcher), and collaborative evaluation (ChatEval, CAMEL)-execute as directed acyclic graphs (DAGs) of specialized subagents that repeatedly consume identical source files, tool outputs, and retrieved documents behind distinct role prompts. Conventional exact-prefix caching misses this cross-prefix sharing (44%-69% of uncached prefill tokens overall; 54%-87% along the DAG critical path), driving per-task inference costs on frontier commercial APIs to $0.88-$5.12 per coding task. We present REDKNOT-MLA, a non-invasive cross-prefix deep-state reuse runtime for DeepSeek-V4.1-Flash built atop DeepInfer and deployed on 8x Huawei Ascend 950DT NPU clusters to achieve ultra-low multi-agent inference cost without sacrificing accurac
    
[^43]: 保留所知，边行边修：超越演示数据进化的视觉-语言-动作模型

    Keep What You Know, Fix As You Go: Evolving Vision-Language-Action Models Beyond Demonstrations

    [https://arxiv.org/abs/2612.46774](https://arxiv.org/abs/2612.46774)

    该论文提出SOLVER框架，使视觉-语言-动作模型能够仅凭二值结果奖励实现递归自我改进，通过发散分割、能力门控速度锚定和多锚点巩固三大机制，有效避免了传统自我训练范式中的性能退化与技能遗忘问题。

    

    从可验证结果奖励中进行自我训练已显著提升了大语言模型的推理能力，然而将这一范式直接应用于通用视觉-语言-动作（VLA）策略的递归自我改进（RSI）时，往往会导致性能退化和技能遗忘。我们将这种崩溃归因于两个相互耦合的机制：二值化结果将有效的动作前缀与发散后的错误混淆，在裁剪式结果广播强化学习下引发了前缀侵蚀；同时，自我收集的成功轨迹偏向于简单任务，并使单一动作专家内部共享的速度场发生偏移。我们提出SOLVER——一个无标度框架，通过将发散分割与本体感受夹爪防护相结合、在Flow-ODE Grönwall界约束下的能力门控速度锚定、以及多锚点极锥双二次规划巩固机制，仅依据二值结果更新单一动作专家LoRA，且不引入测试时开销。在多种VLA规模上，……

    arXiv:2612.46774v1 Announce Type: cross  Abstract: Self-training from verifiable outcome rewards has substantially improved the reasoning capabilities of large language models, yet directly applying this paradigm to recursive self-improvement (RSI) of generalist Vision-Language-Action (VLA) policies often induces performance degradation and skill forgetting. We trace this collapse to two coupled mechanisms: binary outcomes confound valid prefixes with post-divergence errors, driving prefix erosion under clipped outcome-broadcast RL; meanwhile, self-collected wins skew toward easy tasks and bend shared velocity fields inside a single Action Expert. We propose SOLVER, a scale-free framework updating a single Action-Expert LoRA from binary outcomes without test-time overhead by uniting divergence splitting with a proprioceptive gripper guard, competence-gated velocity anchoring under a Flow-ODE Gr\"onwall bound, and multi-anchor polar-cone dual-QP consolidation. Across diverse VLA scales,
    
[^44]: 深入探究智能体强化学习中的特权评论家

    A Deep Dive into Privileged Critics for Agentic RL

    [https://arxiv.org/abs/2612.46772](https://arxiv.org/abs/2612.46772)

    该论文系统研究了将训练环境中已有的评估标准作为特权输入提供给 PPO 评论家，能否提升大语言模型智能体在长时程强化学习任务中的策略性能与样本效率。

    

    大语言模型（LLM）智能体需要在长时程任务上进行准确的价值估计，以实现有效且样本高效的强化学习（RL）。近端策略优化（PPO）依赖评论家来估计期望回报并指导策略更新。在仅有终端奖励的情况下，评论家必须评估各相互依赖决策之间的进展，然而仅凭交互历史可能无法揭示任务是如何被评估的。许多训练环境将评估标准编码在评分细则、功能测试以及用于计算终端奖励的验证脚本中。参考答案作为特权评论家输入时可以改进策略学习，但评估标准带来的收益尚不明确。我们系统地研究了将评估标准提供给评论家是否能改进策略性能与样本效率。在 Work General、Code 和 Terminal 等环境中，特权 PPO 仅将每个任务现有的评估标准添加到……

    arXiv:2612.46772v1 Announce Type: new  Abstract: Large language model (LLM) agents need accurate value estimates for effective and sample-efficient reinforcement learning (RL) on long-horizon tasks. Proximal Policy Optimization (PPO) relies on a critic to estimate expected returns and guide policy updates. With only a terminal reward, the critic must assess progress across interdependent decisions, yet interaction histories alone may not reveal how tasks are evaluated. Many training environments encode evaluation criteria in grading rubrics, functional tests, and verification scripts used to compute terminal rewards. Reference answers can improve policy learning when used as privileged critic inputs, but the benefits of evaluation criteria are less clear. We systematically investigate whether giving critics these criteria improves policy performance and sample efficiency. Across Work General, Code, and Terminal, Privileged PPO simply adds each task's existing evaluation criteria to the
    
[^45]: 大型语言模型能反映临床相关性与社会污名，但无法反映患者感知的疾病控制

    Large language models reflect clinical relatedness and social stigma, not patient-perceived illness control

    [https://arxiv.org/abs/2612.46770](https://arxiv.org/abs/2612.46770)

    该研究通过疾病相似性判断任务发现，十种大型语言模型在角色提示下能有效捕捉疾病间的临床相关性和社会污名，但无法反映患者自身感知的疾病体验与控制感。

    

    医学社会学区分临床病理、社会评判与第一人称体验。大型语言模型（LLM）可以通过角色提示来呈现这些视角，然而角色提示能否捕捉社会污名或患者体验仍不清楚。本研究让十种大型语言模型在两种疾病中选出哪种更接近某个参考疾病，并以五个文本编码器作为无提示的嵌入基线。模型的选择结果与临床相关性、社会污名（44种疾病）以及患者简版疾病感知问卷得分（47种疾病）进行了比较。对于污名和患者感知，研究将在临床医生、公众和患者三种角色提示下的大语言模型选择映射到相似性空间中。后续分析还增加了单维度提示和直接评分。相对于50%的随机水平，大语言模型在临床相关性判断上的一致率为73.4%至76.8%，在社会污名判断上（公众提示）为60.9%至73.0%，而在患者感知判断上（患者提示）仅为52.6%至57.0%。

    arXiv:2612.46770v1 Announce Type: cross  Abstract: Medical sociology distinguishes clinical pathology (disease), social judgment (sickness), and first-person experience (illness). Large language models (LLMs) can be prompted for these perspectives, yet whether role prompting captures social stigma or patient experience remains unclear. Ten LLMs chose which of two conditions was closer to a reference condition, with five text encoders as unprompted embedding baselines. Choices were compared with clinical relatedness, stigma (44 conditions), and patient Brief Illness Perception Questionnaire scores (47 conditions). For stigma and patient perceptions, LLM choices under clinician, public, and patient prompts were mapped into similarity spaces. Follow-up analyses added single-dimension prompts and direct ratings. Against 50% chance, LLM agreement was 73.4% to 76.8% for clinical relatedness, 60.9% to 73.0% for stigma (public prompt), and 52.6% to 57.0% for patient perceptions (patient prompt
    
[^46]: 当行动至关重要：世界模型中用于长时程信用分配的因果可供性

    When Actions Matter: Causal Affordances for Long-Horizon Credit Assignment in World Models

    [https://arxiv.org/abs/2612.46760](https://arxiv.org/abs/2612.46760)

    WHAM通过在学习到的世界模型中沿Pearl因果层级识别决策关键瓶颈状态并围绕其组织经验回放与想象，实现了长时程任务中跨越数百步的因果信用分配，在Crafter基准上大幅超越现有最先进方法（钻石收集率从0.3%提升至12.2%）。

    

    长时程任务需要识别出哪些过去的决策真正对遥远的结果产生了决定性影响。在深度成就链中，一个早期的单一决策可能在数百步之后决定成败，这远远超出了短时程想象所能涵盖的范围。我们提出了WHAM，一个用于长时程任务因果信用分配的世界模型智能体。WHAM在学习得到的世界模型中沿着Pearl因果层级攀升，以识别决策关键的瓶颈状态，围绕这些状态优先安排经验回放与想象，并利用从回放中获得的回报沿稀疏瓶颈链传播价值。分层瓶颈评论家以可证明受控的误差在数百个时间步之间桥接信用。在Crafter环境中，WHAM取得了68.9%的成绩（较最先进的基线高出9.6个百分点），其增益集中在成就链最深层环节：钻石收集率从0.3%提升至12.2%，其中心估计值超过了已报告的人类专家水平。

    arXiv:2612.46760v1 Announce Type: cross  Abstract: Long-horizon tasks require identifying which past decisions actually mattered for distant outcomes. In deep achievement chains, a single early decision can determine success hundreds of steps later, far beyond the reach of short-horizon imagination. We introduce WHAM, a world model agent for causal credit assignment in long-horizon tasks. WHAM ascends Pearl's causal hierarchy within a learned world model to identify decision-critical bottleneck states, prioritizes replay and imagination around them, and propagates value through sparse bottleneck chains using replay-derived returns. A hierarchical bottleneck critic bridges credit across hundreds of timesteps with provably controlled error. On Crafter, WHAM achieves 68.9% (+9.6 points over a state-of-the-art baseline), with gains concentrated on the deepest links of the achievement chain: diamond collection rises from 0.3% to 12.2% with the central estimate exceeding the reported human e
    
[^47]: 数据稀疏条件下电商推荐算法的比较研究

    A Comparative Study of Recommendation Algorithms for E-commerce Under Data Sparsity

    [https://arxiv.org/abs/2612.46741](https://arxiv.org/abs/2612.46741)

    该论文在受控数据稀疏条件下，对七种主流推荐算法在电商隐式反馈 Top-K 排序任务中的表现进行了系统性基准测试，揭示了不同算法家族对数据稀疏性的鲁棒性差异。

    

    数据稀疏性是电商推荐系统面临的主要挑战，对于交互历史较短的用户和长尾商品而言尤为突出。然而，其对不同算法家族在隐式反馈 Top-K 排序任务中的影响尚未得到充分理解。我们在 Amazon Reviews'23 和 H&M 个性化时尚推荐数据集上，对七种方法进行了基准测试，包括向量空间模型（VSM）、基于商品的 k 近邻、贝叶斯个性化排序矩阵分解（BPR-MF）、神经矩阵分解、轻量图卷积网络、基于自注意力的序列推荐以及双塔模型，并与随机推荐和最热门商品（MostPop）基线进行比较。通过可控的稀疏化处理，在用户、商品和测试集保持不变的情况下，改变训练数据中每用户的平均交互数（AIU）。我们在整体上评估召回率和归一化折损累计增益

    arXiv:2612.46741v1 Announce Type: cross  Abstract: Data sparsity is a major challenge for e-commerce recommender systems, particularly for users with short interaction histories and for long-tail items. Its effects on different algorithm families in implicit-feedback Top-$K$ ranking are not fully understood. We benchmark seven methods, namely the Vector Space Model (VSM), item-based $k$-nearest neighbors (ItemKNN), Bayesian Personalized Ranking matrix factorization (BPR-MF), Neural Matrix Factorization (NeuMF), Light Graph Convolution Network (LightGCN), Self-Attentive Sequential Recommendation (SASRec), and a Two-Tower model, against Random and Most Popular (MostPop) baselines on the Amazon Reviews'23 and H\&M Personalized Fashion Recommendations datasets. Controlled sparsification varies the average number of interactions per user (AIU) in the training data while the users, items, and test set stay fixed. We evaluate Recall and normalized discounted cumulative gain (nDCG) overall and
    
[^48]: MAS-World：在共享游戏世界中评测长程多智能体系统的基准

    MAS-World: Benchmarking Long-Horizon Multi-Agent Systems in a Shared Game World

    [https://arxiv.org/abs/2612.46738](https://arxiv.org/abs/2612.46738)

    该论文提出了 MAS-World，一个基于共享 Minecraft 世界的长程多智能体协作建造基准，包含 71 个蓝图任务，并通过方块命中率与视野命中率等指标，结合执行轨迹分析，来揭示分工协作何时真正提升多智能体系统的表现。

    

    多智能体系统（MAS）越来越多地承担现实世界中的长程任务，通过分工协作来更高效地完成复杂目标。然而，现有的基准测试往往时间跨度短、人工合成且过于简单，因此很难揭示分工何时真正能为团队带来收益。为弥补这一空白，我们提出了 MAS-World，一个在共享 Minecraft 世界中进行协作建造的长程基准测试。在每个建造任务中，蓝图规定团队必须放置哪些方块以及放置的位置。MAS-World 包含 71 个这样的蓝图，每个蓝图都要求建造者协调各自的行动、共享信息并从错误中恢复。为衡量最终建成的结构与蓝图的匹配程度，我们从最终游戏状态计算方块命中率（BHR）和视野命中率（VHR），并将这两个分数与执行轨迹关联起来。针对基于小型开源模型构建的多智能体算法，我们还推导出一个由 120 个小型建造任务组成的独立课程。

    arXiv:2612.46738v1 Announce Type: new  Abstract: Multi-agent systems (MAS) increasingly tackle long-horizon tasks in the real world, dividing labor to accomplish complex goals more efficiently. However, existing benchmarks are often short, synthetic, and simple, so they rarely reveal when dividing labor actually helps a team. To address this gap, we propose MAS-World, a long-horizon benchmark for collaborative construction in a shared Minecraft world. In each construction task, a blueprint specifies which blocks the team must place and where. MAS-World includes 71 such blueprints, each requiring builders to coordinate their actions, share information, and recover from errors. To measure how closely the resulting structure matches its blueprint, we compute block hit rate (BHR) and view hit rate (VHR) from the final game state and link both scores to the execution trace. For MAS algorithms built on small open-source models, we derive a separate curriculum of 120 small construction tasks 
    
[^49]: FlipBack：面向长上下文理解的自我提示往返阅读

    FlipBack: Self-Cued Back-and-Forth Reading for Long-Context Understanding

    [https://arxiv.org/abs/2612.46736](https://arxiv.org/abs/2612.46736)

    FlipBack 是一种无需训练的长上下文理解方法，让模型反复自述所需信息，并利用检索头在自述时的注意力翻回原文逐字重读相关段落，在六个长上下文基准上将 Qwen3-4B 和 Qwen3-8B 的平均准确率分别提升 40% 和 43%，且耗时仅为直接回答的 1.67 倍。

    

    随着输入长度的增加，大语言模型（LLM）的准确率会下降，这主要是因为它们无法定位到包含证据的少数段落，而问题本身也很少指向这些段落。熟练的读者则会来回阅读：他们先弄清楚自己还需要什么，然后翻回去重读相关内容。我们证明大语言模型同样可以做到这一点。当 Qwen3 模型用一小段话陈述它还需要什么信息时，其检索头在写下这段话时的注意力找到证据的频率大约是从问题出发的注意力的两倍。我们提出 FlipBack，这是一种无需训练的方法，模型反复陈述自己还需要什么信息，并逐字重读其注意力所链接到的段落。在六个长上下文基准测试上，FlipBack 将 Qwen3-4B 和 Qwen3-8B 的平均准确率分别比原始模型提升了 40% 和 43%，比最强的免训练基线高出超过 12 个百分点，所需时间仅为直接回答的 1.67 倍。它还有助于……

    arXiv:2612.46736v1 Announce Type: cross  Abstract: Large language models (LLMs) lose accuracy as their input grows, largely because they fail to locate the few passages holding the evidence, which the question rarely points to. Skilled readers instead read back and forth: they work out what they still need and flip back to reread it. We show that LLMs can do the same. When a Qwen3 model states in a short line what it still needs, the attention of its retrieval heads while it writes that line finds the evidence about twice as often as its attention from the question. We propose FlipBack, a training-free method in which the model repeatedly states what it still needs and rereads verbatim the passages its attention links to it. On six long-context benchmarks, FlipBack raises average accuracy of Qwen3-4B and Qwen3-8B by 40% and 43% over the vanilla model and by more than 12 points over the strongest training-free baseline, at 1.67 $\times$ the model time of direct answering. It also helps 
    
[^50]: 心理与机器中的表面相似性偏差：刑事情报报告中类比检索的两阶段测试

    The Surface-Similarity Bias in Mind and Machine: A Two-Stage Test of Analogical Retrieval in Criminal Intelligence Reports

    [https://arxiv.org/abs/2612.46721](https://arxiv.org/abs/2612.46721)

    研究发现嵌入检索会延续人类的表面相似性偏差、在检索阶段遗漏基于作案手法的结构匹配项，而采用本地大语言模型对候选案例重排序的两阶段流水线能将大部分结构匹配项提升至分析师可见的顶部排位，但一旦在检索阶段丢失的类比则无法在后续挽回。

    

    庞大的情报档案库使得类比式检索对人类和机器而言都是一个难题。人类倾向于依据表面特征而非作案手法（MO）等关系结构来检索案例。本文在一个合成的刑事情报语料库上构建了一个模仿MAC/FAC模型的两阶段流水线，并测试机器是否会延续这种人类偏差，以及大语言模型（LLM）能否找回结构匹配项。系统首先通过嵌入检索获取20个候选案例，再由本地大语言模型根据共享的作案手法步骤进行重新排序。10个目标报告中的每一个都预先植入了表面匹配项和结构匹配项，因此可对照已知答案检验排名结果。在第一阶段，全部10个目标中的表面匹配项均排在结构匹配项之前，且有2个结构匹配项从未进入大语言模型的视野。在第二阶段，剩余8个结构匹配项中的7个被排在了展示给分析师的前7位；而仅靠嵌入检索，10个目标中只有3个能达到这一位置。在检索阶段丢失的类比无法在后续阶段挽回，因此工具……

    arXiv:2612.46721v1 Announce Type: cross  Abstract: Vast intelligence archives make analogical recall a hard problem for both humans and machines. Humans tend to retrieve cases by superficial features instead of relational structures like modus operandi (MO). This paper presents a two-stage pipeline, modeled on MAC/FAC, over a synthetic criminal intelligence corpus, and tests whether machines perpetuate that human bias and whether LLMs can recover structural matches. Embedding search retrieves 20 candidates, and a local LLM re-ranks them by shared MO steps. Each of 10 target reports has planted surface and structural matches, so ranks are checked against known answers. At stage 1, surface matches outranked structural ones in all 10 targets, and 2 structural matches never reached the LLM. Stage 2 placed 7 of the remaining 8 in the top 7 shown to the analyst; embedding search alone would have placed only 3 of 10 there. An analogy lost at retrieval cannot be rescued later; therefore, tools
    
[^51]: 规范子空间假说：大语言模型生成中持续存在的低秩几何

    The Canonical Subspace Hypothesis: A Persistent Low-Rank Geometry for LLM Generation

    [https://arxiv.org/abs/2612.46713](https://arxiv.org/abs/2612.46713)

    该论文提出“规范子空间假说”，通过谱分析框架发现，尽管词表规模超过十万，大语言模型的下一词元预测几何实际上是持续存在的低秩结构——几乎所有依赖上下文的预测变化都仅由少数占主导地位的词元规范模式所捕获。

    

    大语言模型从超过 \(10^5\) 个词元的词汇表中预测下一个词元，这暗示了一个极其高维的输出空间。然而，它们的预测分布究竟是充分利用了这一巨大的空间，还是随着上下文的变化仅在一个小得多的结构内变动，目前仍不清楚。我们开发了一个谱分析框架，直接在概率空间中刻画这种几何结构。通过将模型的预测边际分布与依赖上下文的概率变化分离开来，该框架将大语言模型的下一词元预测分解为正交的词元侧规范模式（canonical modes），从而揭示了预测几何的维度与方向。令人惊讶的是，我们发现尽管词表庞大，大语言模型的预测却围绕一个小得多的规范几何结构组织。在不同的模型家族和上下文分布中，几乎所有依赖上下文的预测变化都被一小部分占主导地位的词元模式所捕获：仅有 \(9.

    arXiv:2612.46713v1 Announce Type: new  Abstract: Large language models predict the next token from vocabularies exceeding \(10^5\) tokens, suggesting an extremely high-dimensional output space. Yet it remains unclear whether their predictive distributions exploit this enormous space, or instead vary within a much smaller structure as context varies. We develop a spectral framework that characterizes this geometry directly in probability space. By separating the model's predictive marginal from context-dependent probability variation, the framework decomposes LLM next-token prediction into orthogonal token-side canonical modes, revealing both the dimensionality and orientation of the predictive geometry. Surprisingly, we find that LLM prediction is organized around a much smaller canonical geometry despite their vast vocabulary. Across model families and context distributions, nearly all context-dependent predictive variation is captured by a small set of dominant token modes: only \(9.
    
[^52]: 只说你所知道的：关于编码智能体框架如何报告被中断工具调用的实证研究

    Tell Only What You Know: An Empirical Study of How Coding-Agent Harnesses Report Interrupted Tool Calls

    [https://arxiv.org/abs/2612.46686](https://arxiv.org/abs/2612.46686)

    该研究提出编码智能体执行框架应在历史中保留所有已启动的工具调用并如实报告已知信息（不多不少）的原则，并通过HarnessCheck自动化测试平台发现15个主流框架在226个测试场景中有144个违反该原则，最常见问题是夸大其已知信息。

    

    编码智能体运行的工具调用带有副作用：例如部署服务、调用付费API或发送电子邮件。当中断、崩溃或超时打断某个调用时，恢复后的模型最初只能看到执行框架所记录的内容。由于被中断的调用可能会完成或继续在不可见的状态下运行，实际发生的情况、框架所知道的信息以及框架所报告的内容之间可能出现偏差。如果框架丢弃该调用，或在缺乏证据的情况下断言其失败，模型可能会重复该操作或误导用户。以框架所知的信息（而非未被观察到的结果）作为评判报告的标准，可以得出一条原则：框架应在历史记录中保留每一个已启动的调用，并如实报告它所知道的内容，不多也不少。借助自动化中断测试平台HarnessCheck，研究发现15个编码框架（共16个版本）在226个测试场景中有144个违反了这一原则，其中最常见的问题是夸大它们所掌握的信息。代码和轨迹分析进一步表明，被中断的命令往往会继续运行……

    arXiv:2612.46686v1 Announce Type: cross  Abstract: Coding agents run tool calls with side effects: deploying services, calling paid APIs, or sending email. When a stop, crash, or timeout interrupts a call, the resumed model initially sees only what the execution harness recorded. Because an interrupted call may finish or keep running unseen, what happened, what the harness knows, and what it reports can diverge. If the harness drops the call or asserts failure without evidence, the model may repeat the action or mislead the user. Judging reports against harness knowledge rather than unobserved outcomes yields one principle: a harness should retain every started call in history and report what it knows, no more and no less. Using HarnessCheck, our automated interruption testbed, we find that 15 coding harnesses (16 versions) violate this principle in 144 of 226 tested scenarios, most often overstating what they know. Code and trace analysis shows that interrupted commands often keep run
    
[^53]: 面向高效网络智能体世界建模的结构-内容解耦图神经网络

    Structural-Content Decoupled Graph Neural Network for Efficient Web Agent World Modeling

    [https://arxiv.org/abs/2612.46670](https://arxiv.org/abs/2612.46670)

    本文提出一种结构-内容解耦的轻量级图神经网络，将网页世界建模重新表述为节点级DOM变异预测，通过并行的非自回归预测避免了LLM自回归生成带来的高延迟，实现了高效的网络智能体世界建模。

    

    基于世界模型的网络智能体通过预测动作引起的网页状态变化来增强其动作策略。近期基于大语言模型（LLM）的世界模型采用自回归生成来预测网页变化，这带来了沉重的单动作延迟，限制了网络交互过程中的多候选前瞻能力。我们观察到，对动作进行评分往往更多地取决于它将改变或移除哪些文档对象模型（DOM）元素，而不是被修改元素的具体内容。在本文中，我们将网络世界建模重新表述为节点级的DOM变异预测问题。我们使用单个轻量的、以动作为条件的图神经网络（GNN）的两个头来解耦结构与内容预测：结构头将每个现有节点标记为保留、修改或删除（哪些元素发生变化），而并行的非自回归内容头则预测被修改节点更新后的属性（它们变成什么）。

    arXiv:2612.46670v1 Announce Type: new  Abstract: A world model-based web agent enhances its action policy by anticipating action-induced webpage state changes. Recent large language model (LLM)-based world models adopt autoregressive generation to forecast webpage variations, incurring heavy per-action latency that limits multi-candidate lookahead during web interaction. We observe that scoring an action often depends more on which Document Object Model (DOM) elements it will change or remove than on the exact content of the modified elements. In this paper, we reformulate web world modeling as node-level DOM mutation prediction. We decouple structure and content prediction using two heads of a single lightweight, action-conditioned graph neural network (GNN). A structural head labels each existing node as kept, modified, or deleted (which elements change), and a parallel, non-autoregressive content head predicts the updated attributes of modified nodes (what they become). Without lang
    
[^54]: OmniTree：通过冲突驱动的专家树克服人形机器人运动跟踪中的跨运动优化冲突

    OmniTree: Overcoming Cross-Motion Optimization Conflicts in Humanoid Motion Tracking via Conflict-Driven Expert Tree

    [https://arxiv.org/abs/2612.46645](https://arxiv.org/abs/2612.46645)

    OmniTree提出一种师生框架，通过冲突探针估计运动间的优化冲突并递归构建专家树来划分冲突运动，再将专家知识经课程学习蒸馏到单一可部署策略中，从而解决人形机器人全身运动跟踪中的跨运动优化冲突问题。

    

    通用型人形机器人需要能够执行广泛全身行为动作库的运动跟踪策略。然而，在异构运动上联合训练单一策略往往会导致折中方案：相互兼容的运动能够被有效学习，而具有冲突优化需求的运动则仍然训练不足。我们将这种失败模式识别为跨运动优化冲突，并提出OmniTree——一个通过冲突驱动的专家树来解决此类冲突的师生框架。在教师阶段，OmniTree采用冲突探针来估计跨运动优化冲突，并递归地生长出一棵专家树，将相互冲突的运动划分为优化兼容的分支。在学生阶段，从根到叶的课程学习逐步将专家知识迁移到单个可部署的策略中。我们在Unitree G1人形机器人上通过仿真验证了OmniTree……

    arXiv:2612.46645v1 Announce Type: cross  Abstract: General-purpose humanoid robots require motion-tracking policies capable of executing a broad repertoire of whole-body behaviors. However, jointly training a single policy on heterogeneous motions often leads to compromise solutions, where compatible motions are learned effectively while motions with conflicting optimization demands remain underfit. We identify this failure mode as cross-motion optimization conflict and propose OmniTree, a teacher-student framework that resolves such conflicts through a conflict-driven expert tree. In the teacher phase, OmniTree employs a conflict probe to estimate cross-motion optimization conflicts and recursively grows an expert tree that partitions conflicting motions into optimization-compatible branches. In the student phase, a root-to-leaf curriculum progressively transfers expert knowledge into a single deployable policy. We validate OmniTree on the Unitree G1 humanoid through simulation on mor
    
[^55]: 面向并行推测解码的草稿稀疏注意力

    Draft Sparse Attention for Parallel Speculative Decoding

    [https://arxiv.org/abs/2612.46644](https://arxiv.org/abs/2612.46644)

    DSparse提出一种目标对齐的稀疏注意力机制，通过重建目标模型已计算的注意力权重来选取最相关上下文进行并行草稿生成，在降低草稿延迟和KV缓存传输开销的同时避免了滑动窗口注意力丢失长距离信息的问题。

    

    并行推测解码通过草稿生成与验证来加速自回归生成。然而，草稿生成的延迟仍会随着上下文长度的增加而上升。尽管常见的解决方案——滑动窗口注意力——可以缓解这一计算开销，但它可能丢弃长距离信息并降低接受长度。在本工作中，我们提出了DSparse，一种面向高效并行草稿生成的目标对齐稀疏注意力机制。借助我们设计的注意力重建策略，DSparse能够准确恢复目标模型中已经计算过的注意力权重，从而无需额外的索引器。基于重建的注意力权重，我们选取Top-K最相关的上下文作为草稿模型中的稀疏Key和Value，降低了KV缓存传输开销和草稿生成延迟。我们还引入了局部增强机制来负责局部依赖建模，使稀疏注意力能够（原文摘要在此处被截断）……

    arXiv:2612.46644v1 Announce Type: cross  Abstract: Parallel speculative decoding accelerates autoregressive generation through drafting and verification. However, the drafting latency still increases with context length. Although the common solution, Sliding Window Attention, could address this computational overhead, it may discard long-range information and reduce the acceptance length. In this work, we propose DSparse, a target-aligned sparse attention mechanism for efficient parallel drafting. With our designed Attention Reconstruction strategy, DSparse accurately recovers the attention weights already computed in the target model, eliminating the need for an additional indexer. Based on the reconstructed attention weights, we select the Top-K most relevant context to sever as the sparse Key and Value in the draft model, reducing KV cache transfer overhead and drafting latency. We also introduce local enhancement to take over local dependency modeling, allowing sparse attention to 
    
[^56]: VividWorld：基于智能体的可探索动态3D世界生成

    VividWorld: Agentic Generation of Explorable and Dynamic 3D Worlds

    [https://arxiv.org/abs/2612.46643](https://arxiv.org/abs/2612.46643)

    提出了VividWorld多智能体框架，利用显式3D表示和智能体自动操作3D工具，从单个文本提示生成具有长期时空一致性的可自由探索动态3D世界。

    

    从文本生成可自由探索的动态世界需要长期的时空一致性。视频世界模型直接合成视觉观察，导致在长时间探索和反复重访过程中难以维持这种一致性。显式3D表示通过持久的几何与运动信息，天然地支持跨视角、跨时间的一致性，同时保持可编辑和可扩展的特性。尽管空间布局、资产建模和动画制作传统上需要大量人工投入，但大型多模态模型的最新进展使智能体能够通过操作3D工具并检查渲染结果来自动化这些过程。本文提出了VividWorld，一个能够从单个文本提示构建可自由探索的动态3D世界的多智能体框架。规划器（Planner）智能体首先针对特定主题进行研究，并制定一份共享的世界规范，涵盖场景构图、可导航区域等内容。

    arXiv:2612.46643v1 Announce Type: new  Abstract: Generating freely explorable dynamic worlds from text requires long-term spatiotemporal consistency. Video world models directly synthesize visual observations, making such consistency difficult to maintain during prolonged exploration and repeated revisits. Explicit 3D representations naturally support consistency across viewpoints and time through persistent geometry and motion, while remaining editable and extensible. Although spatial layout, asset modeling, and animation traditionally require substantial manual effort, recent advances in large multimodal models enable agents to automate these processes by operating 3D tools and inspecting rendered results. In this paper, we present VividWorld, a multi-agent framework for constructing freely explorable dynamic 3D worlds from a single text prompt. A planner agent first conducts subject-specific research and develops a shared world specification encompassing scene composition, navigable
    
[^57]: 从查询到任务：灾害智能体中学习何时评估及评估什么

    From Queries to Missions: Learning When and What to Assess in Disaster Agents

    [https://arxiv.org/abs/2612.46636](https://arxiv.org/abs/2612.46636)

    该论文提出任务驱动的灾害评估新范式并发布首个基准MiDA-Bench，用于评估灾害智能体在没有明确任务请求时自主判断何时启动以及进行何种灾害评估的能力，实验显示现有模型在这一上游能力上仍存在巨大差距。

    

    现有的地理空间智能体基准主要评估智能体如何解决专家指定的问题。然而，查询本身已经预先决定了哪些灾害影响值得调查。这使得一项上游能力基本未被测试：当新的观测数据到来且没有针对特定任务的请求时，智能体能否识别出值得启动的评估。我们形式化了任务驱动的灾害评估这一概念，其中智能体在常设任务下选择一个可能为空的评估集合，然后收集证据并报告发现。我们引入了MiDA-Bench，这是一个涵盖六种评估类型、1,359个训练场景和500个评估场景的基准。它提供专家验证的启动标签、可重放的地理空间工具，以及对评估选择、证据获取和基于证据的报告的分阶段评估。在13个通用模型上的实验揭示了巨大挑战，表现最强的模型仅达到45.51%……

    arXiv:2612.46636v1 Announce Type: new  Abstract: Existing geospatial-agent benchmarks largely evaluate how agents solve expert-specified problems. Yet the query has already determined which disaster impact warrants investigation. This leaves an upstream capability largely untested: whether an agent can identify assessments worth initiating when new observations arrive without a task-specific request. We formalize mission-driven disaster assessment, in which an agent selects a possibly empty set of assessments under a standing mission before gathering evidence and reporting findings. We introduce MiDA-Bench, a benchmark covering six assessment types, 1,359 training scenes, and 500 evaluation scenes. It provides expert-verified initiation labels, replayable geospatial tools, and stage-wise evaluation of assessment selection, evidence acquisition, and evidence-supported reporting. Experiments on 13 general-purpose models reveal substantial challenges, with the strongest achieving 45.51% s
    
[^58]: 皮层层级计算模型中的内容与情境

    Content and context in a computational model of cortical hierarchy

    [https://arxiv.org/abs/2612.46620](https://arxiv.org/abs/2612.46620)

    该论文提出一个皮层层级计算模型，其中微柱在识别与预测中将内容与情境结合，并通过情境依赖的连接跨层级传输信息，使一个区域中的情境在上一层成为待解释的模式，从而解释了内部组织相似的皮层区域为何能执行不同的计算。

    

    具有相似内部组织结构的皮层区域如何能够执行如此不同的计算？我们开发了一个模型，其中皮层区域由微柱（minicolumns）组成，这些微柱在不同情境下描述同一范围的模式。识别确定存在什么以及它出现的情境，而预测确定相同内容在另一情境中将如何呈现。我们将该模型从单一区域扩展到区域层级：每个激活的微柱通过由其情境决定的连接传输其内容，所有激活微柱的贡献被叠加在一起。产生的信号可以被另一个按相同原理运作、拥有自己情境系统的区域所解读。因此，在一个区域中充当情境的东西，在下一个区域中可以成为待解释模式的一部分。我们在两个合成任务上对此进行了演示。在其中一个任务中，人体图形的位置为识别[摘要在此处被截断]

    arXiv:2612.46620v1 Announce Type: cross  Abstract: How can cortical areas with a similar internal organisation perform such different computations? We develop a model in which a cortical area consists of minicolumns that describe the same range of patterns in different contexts. Recognition determines both what is present and the context in which it occurs. Prediction determines how the same content would appear in another context. We extend this model from a single area to a hierarchy of areas. Each active minicolumn transmits its content through connections determined by its context. The contributions of all active minicolumns are added together. The resulting signal can be interpreted by another area operating on the same principle, with its own system of contexts. What served as a context in one area can thus become part of the pattern to be explained in the next. We demonstrate this on two synthetic tasks. In one, the position of a human figure provides a context for recognising t
    
[^59]: PhotonBench：在光子设计中，一次大语言模型调用胜过一千次仿真

    PhotonBench: One LLM Call Is Worth a Thousand Simulations in Photonic Design

    [https://arxiv.org/abs/2612.46612](https://arxiv.org/abs/2612.46612)

    提出PhotonBench基准（64个硅光子设计任务），证明在优化搜索前仅调用一次大语言模型来获取设计、参数范围和检查裕量建议，其对光子设计优化器的提升效果超过将仿真预算提高十倍。

    

    向语言模型提问一次，对设计优化器的帮助可能超过将其仿真预算从100次提升到1000次。我们在PhotonBench上展示了这一点，PhotonBench是一套包含64个硅光子设计任务的基准，任务范围从单个环形谐振器到已布线的多通道芯片。语言模型智能体只需少量仿真即可解决此类任务，但它们通常还能读取名称、单位和规格说明，而优化器只能接收数字；在其中46个任务上，我们控制了智能体所能看到的信息。当每次检查仅提供一个匿名数字时，GPT-6.2 Sol和GPT-6.3 Astra在100次仿真后分别通过了69.6%和73.9%的任务，而九个优化器中最好的一个通过率为51.1%（后续变体中为55.8%）。当提供完整的任务描述时，智能体的通过率分别达到94.6%和97.8%；这一提升主要来自19个在求解器无法仿真的条件下进行评估的任务。随后，我们在搜索开始前向模型提问一次，请求其提供设计、参数范围，以及每个数值检查所需保留的裕量（即应留出的余量）……

    arXiv:2612.46612v1 Announce Type: new  Abstract: Asking a language model once can help a design optimiser more than raising its budget from 100 to 1,000 simulations. We show this on PhotonBench, a set of 64 silicon-photonic design tasks that range from one ring resonator to a routed multi-channel chip. Language-model agents solve such tasks with few simulations, but they usually also read names, units and a specification, while an optimiser receives only numbers; on 46 of the tasks we control what the agents see. With one anonymous number per check, GPT-6.2 Sol and GPT-6.3 Astra pass 69.6 and 73.9% of the tasks after 100 simulations, and the best of nine optimisers 51.1% (55.8% in a later variant). With the full statement the agents pass 94.6 and 97.8%; most of the increase comes from 19 tasks that are graded at conditions which a solver cannot simulate. We then ask a model once, before the search, for designs, parameter ranges, a reserve (the margin to keep) for every numeric check an
    
[^60]: TACTdiff：面向合成临床数据的类型感知条件时间扩散模型

    TACTdiff: Type-Aware Conditional Temporal Diffusion for Synthetic Clinical Data

    [https://arxiv.org/abs/2612.46607](https://arxiv.org/abs/2612.46607)

    TACTdiff是一种通过专用类型输出头解码变量、保持时间一致性并支持群体条件生成的潜在扩散模型，在临床数据合成中实现了最优保真度和隐私保护，同时能提升少数群体的预测效用并缓解数据偏差。

    

    我们提出了TACTdiff，这是一种潜在扩散模型，它通过专用的输出头解码每种变量类型，保持时间一致性，并使用群体条件生成机制，既可以生成完整的合成人群，也可以生成特定的人口统计群体。我们在三个临床队列（脓毒症、低血压、eICU）和两个非临床数据集上将其与五个基线模型进行了基准测试，评估了保真度、隐私性、下游实用性、公平性和偏差缓解能力。TACTdiff在所有五个数据集上均取得了最低的Wasserstein距离，成员推断攻击效果仅处于随机猜测水平。在脓毒症队列中，仅使用TACTdiff合成数据训练的分类器预测死亡率的准确性几乎与使用真实数据训练的分类器相当（AUROC 0.742 vs 0.748）。在少数群体处于不利地位的低血压队列中，使用TACTdiff合成的少数群体患者来增强真实训练数据，使少数群体的AUROC从0.738提升至0.782，同时不损害……（原文摘要到此截断）

    arXiv:2612.46607v1 Announce Type: cross  Abstract: We introduce TACTdiff, a latent diffusion model that decodes each variable type through a dedicated output head, preserves temporal coherence, and uses group conditioning to generate either full synthetic populations or specific demographic groups. We benchmarked it against five baselines on three clinical cohorts (Sepsis, Hypotension, eICU) and two non-clinical datasets, evaluating fidelity, privacy, downstream utility, fairness and bias mitigation. TACTdiff achieved the lowest Wasserstein distance across all five datasets, with membership-inference attacks at chance. In the Sepsis cohort, a classifier trained solely on TACTdiff's synthetic data predicted mortality nearly as accurately as one trained on real data (AUROC 0.742 vs 0.748). In the Hypotension cohort, where the minority group was disadvantaged, augmenting real training data with TACTdiff's synthetic minority patients increased minority-group AUROC from 0.738 to 0.782 witho
    
[^61]: Derivation-SQL：一种低成本的基于图的Text-to-SQL框架

    Derivation-SQL: A Cost-Effective Graph-Based Framework for Text-to-SQL

    [https://arxiv.org/abs/2612.46600](https://arxiv.org/abs/2612.46600)

    该论文提出Derivation-SQL框架，通过构建SQL派生图和对应的嵌入网络，直接从自然语言问题中检索结构相关的少样本示例，避免了额外生成SQL的开销，实现了低成本的Text-to-SQL。

    

    Text-to-SQL使用户能够用自然语言查询关系数据库，具有广泛的应用前景。然而，现有基于问题语义的检索方法可能忽略SQL查询之间的派生关系；相比之下，使用预测SQL的基于结构的方法则需要额外的生成步骤，增加了推理成本。为解决这些问题，我们提出了Derivation-SQL，一种低成本的Text-to-SQL框架，它利用SQL派生图直接从自然语言问题中检索结构相关的示例。我们首先通过将训练集中的SQL查询分解为子查询，并通过派生关系将查询相互连接，从而构建SQL派生图（DG），这一过程还扩展了少样本候选池。随后，我们设计了基于DG的嵌入网络（DGE），用于编码文本语义和SQL派生关系。该网络离线编码示例，并将自然语言问题映射到……（原文摘要在此处被截断）

    arXiv:2612.46600v1 Announce Type: new  Abstract: Text-to-SQL enables users to query relational databases in natural language and has broad applications. However, existing retrieval approaches based on question semantics may ignore the derivation relationships among SQL queries. In contrast, structure-based approaches that use predicted SQL require an additional generation step, increasing inference cost. To address these issues, we propose Derivation-SQL, a cost-effective Text-to-SQL framework that uses SQL derivation graphs to retrieve structurally relevant examples directly from natural language questions. We first construct an SQL derivation graph (DG) by decomposing training SQL queries into subqueries and connecting queries through derivation relationships. This process also expands the pool of few-shot candidates. We then design a DG-based embedding network (DGE) that encodes text semantics and SQL derivation relationships. The network encodes examples offline and maps natural la
    
[^62]: 超越SDK升级：MCP生态系统中的迁移响应与协议支持

    Beyond SDK Upgrades: Migration Responses and Protocol Support in the MCP Ecosystem

    [https://arxiv.org/abs/2612.46586](https://arxiv.org/abs/2612.46586)

    该研究挖掘了32,939个GitHub仓库以分析MCP协议v2 SDK发布后的迁移响应，发现升级信号并不等于真实迁移——至少8.6%的TypeScript v2服务器仍仅支持遗留协议，且添加兼容性修复的仓库采用v2信号的比例与对照组相近。

    

    模型上下文协议连接基于大语言模型构建的应用程序与外部工具和数据。其2026年7月28日的修订版随附了官方Python和TypeScript SDK的v2版本。我们挖掘了32,939个GitHub仓库，以寻找v2采用信号、v1上限以及从源代码推断的协议支持情况。现有的TypeScript服务器入口点在升级后仍保留遗留行为。人工检查确认，至少8.6%的可分类TypeScript v2服务器仍然只支持遗留协议。经检查的Python上限大多被报告为兼容性修复。在30天时，添加了上限的仓库中具有v2采用信号的比例与基于重命名导入和近期活动匹配的对照组相似（32.1%对31.0%），高于广泛选择的v1对照组，低于排除同日信号后的匹配对照组。评估协议迁移需要解释……

    arXiv:2612.46586v1 Announce Type: cross  Abstract: The Model Context Protocol (MCP) connects applications built on large language models to external tools and data. Its 2026-07-28 revision shipped with v2 of the official Python and TypeScript SDKs. We mined 32,939 GitHub repositories for v2 adoption signals, v1 ceilings, and source-inferred protocol support. Existing TypeScript server entry points retain legacy behavior after an upgrade. Manual inspection confirmed that at least 8.6% of classifiable TypeScript v2 servers still served only the legacy protocol. Inspected Python ceilings were mostly reported compatibility repairs. At 30 days, the share with v2 adoption signals among repositories that added a ceiling was similar to that of controls matched on the renamed import and recent activity (32.1% versus 31.0%), higher than that of broadly selected v1 controls, and lower than that of matched controls after excluding same-day signals. Assessing protocol migration requires interpretin
    
[^63]: RegICL：基于区域级检索的机器人上下文学习

    RegICL: In-Context Robot Learning with Region-Level Retrieval

    [https://arxiv.org/abs/2612.46574](https://arxiv.org/abs/2612.46574)

    RegICL通过将目标边界框以框感知检索和文本框两种方式融入检索增强的视觉-语言-动作策略，显著提升了机器人在含干扰物的杂乱场景中对正确物体操作的成功率。

    

    上下文机器人策略通过条件化检索到的示范来适应新任务，无需参数更新。然而，整图检索无法指明应操作哪个物体以及物体的位置。我们提出RegICL，通过两种方式将目标边界框引入检索增强的视觉-语言-动作策略：框感知检索依据图像与框的距离对示范进行排序，文本框则在策略输入中提供物体位置信息。我们在LIBERO的保留任务以及包含重复目标和相似干扰物的位置随机化场景中进行评估。在使用真实边界框的情况下，RegICL相比仅使用图像的基线，在包含七到八个物体的场景中将成功率从1.9%提升至15.5%，在包含四个物体的场景中从10.0%提升至24.3%。文本框带来了大部分性能提升，而框感知检索帮助策略首先接触到正确的物体。RegICL仅在更杂乱的场景中优于微调，边界框……

    arXiv:2612.46574v1 Announce Type: cross  Abstract: In-context robot policies adapt to new tasks by conditioning on retrieved demonstrations, without parameter updates. Whole-image retrieval, however, does not indicate which object to manipulate or where it is. We present RegICL, which adds object bounding boxes to a retrieval-augmented vision-language-action policy in two ways: box-aware retrieval ranks demonstrations by image and box distance, and text boxes give the object locations in the policy input. We evaluate on held-out tasks in LIBERO and in position-randomised scenes with duplicate targets and similar distractors. With ground-truth boxes, RegICL raises success over an image-only baseline from 1.9% to 15.5% in scenes with seven or eight objects and from 10.0% to 24.3% in scenes with four. Text boxes bring most of this gain, and box-aware retrieval helps the policy contact the correct object first. RegICL outperforms fine-tuning only in the more cluttered scenes, and boxes do 
    
[^64]: DrugArc：从科学探究到药物研发决策的AI智能体评估

    DrugArc: Evaluating AI Agents from Scientific Investigation to Drug Development Decisions

    [https://arxiv.org/abs/2612.46573](https://arxiv.org/abs/2612.46573)

    DrugArc是一个包含191个肿瘤学药物研发任务的新型基准，用于评估AI智能体从科学证据获取到药物研发决策的能力，结果显示当前顶尖模型的任务成功率仅为18.5%，表明AI在药物研发决策方面仍有巨大改进空间。

    

    药物研发目标定义了必须回答哪些科学问题，以及什么样的证据可以支持下一个研究行动。我们推出了DrugArc，这是一个以肿瘤学为主导的基准测试，包含191个研究任务，涵盖治疗发现与开发的七个领域。这些任务要求证据获取、定量分析、生物学或临床解读，并在适当情况下提出有理有据的下一个研究行动。任务特定的评分标准区分了分级科学表现、标准成功率和任务成功率（TSR，即满足所有必需科学标准的运行比例）。在由九个模型评估的95个匹配任务中，平均归一化科学任务得分在29.3到81.4分（满分100分）之间。在用八个模型对24个任务进行的重复评估中（恢复后共有384个带数值评分的作业），标准成功率为53.5%，任务成功率为18.5%（71/384）。在44个得分至少75/100的运行中，有13个未能通过某项必需标准。

    arXiv:2612.46573v1 Announce Type: new  Abstract: Drug development objectives define which scientific questions must be answered and what evidence can support the next research action. We introduce DrugArc, an oncology-led benchmark of 191 research tasks spanning seven areas of therapeutic discovery and development. Tasks require evidence acquisition, quantitative analysis, biological or clinical interpretation, and, where appropriate, a justified next research action. Task-specific rubrics distinguish graded scientific performance, Criterion Success Rate (CSR), and Task Success Rate (TSR), the proportion of runs meeting all required scientific criteria. Across 95 matched tasks evaluated by nine models, mean normalized scientific task scores ranged from 29.3 to 81.4 out of 100. In a repeated evaluation of 24 tasks with eight models (384 assignments with numeric grades after recovery), CSR was 53.5% and TSR was 18.5% (71/384). Of 44 runs scoring at least 75/100, 13 failed a required crit
    
[^65]: 再看一次：扩展紧凑型检测Transformer的视野范围

    Look Twice: Extending the Reach of Compact Detection Transformers

    [https://arxiv.org/abs/2612.46568](https://arxiv.org/abs/2612.46568)

    该论文揭示了紧凑检测Transformer精度损失的根源在于查询视野受限，并提出LookTwice方法——利用冻结骨干网络对图像进行一次高分辨率二次编码，通过第一遍检测所选择的窗口读取，并改进查询参考框，从而显著恢复紧凑检测器的性能。

    

    紧凑型检测Transformer运行在计算资源稀缺的环境中，它们所牺牲的精度通常被解读为小型化的代价。我们研究了另一种限制——查询的视野范围：查询只能采样其编码器所产生的记忆，且受限于该记忆的分辨率，并围绕一个可能位于目标旁边而非目标之上的参考框进行采样。在一个骨干网络和编码器保持冻结的紧凑检测器上（从而在改变证据获取方式的同时保持模型容量不变），训练解码器更仔细地读取其原始记忆无法带来任何恢复，而放大整个输入则是以牺牲大目标检测性能为代价换取小目标的改善；但对图像进行一次更高分辨率的额外编码，并通过检测器自身第一遍所选择的窗口来读取，可以恢复大部分性能差距，而将查询参考框放置在更好的框上则能恢复更多。这些发现促成了LookTwice。冻结的骨干网络和编码器将图像再次编码成更清晰的记忆……（摘要原文在此处截断）

    arXiv:2612.46568v1 Announce Type: cross  Abstract: Compact detection transformers run where computation is scarce, and the accuracy they give up is usually read as the price of their size. We examine a different limit, the reach of a query: a query can sample only the memory its encoder produced, at that memory's resolution, around a reference box that may sit beside the object rather than on it. On a compact detector whose backbone and encoder stay frozen, so that capacity is held fixed while access to evidence changes, training the decoder to read its native memory more carefully recovers nothing and enlarging the whole input trades large objects for small ones; but one additional encoding of the image at higher resolution, read through windows the detector's own first pass selects, recovers much of the deficit, and placing the query references on better boxes recovers more still. These findings lead to LookTwice. The frozen backbone and encoder encode the image once more into a shar
    
[^66]: 用于离散视觉词元化的非正交二元超立方体量化

    Non-Orthogonal Binary Hypercube Quantization for Discrete Visual Tokenization

    [https://arxiv.org/abs/2612.46560](https://arxiv.org/abs/2612.46560)

    该论文提出非正交二元超立方体量化方法，利用紧凑生成器在无正交性约束和球面归一化的条件下合成各向异性码字，突破了现有无查找量化器对码本几何结构的限制，实现了内存紧凑与码本表达能力的平衡。

    

    将离散视觉词元化器从每词元 b 比特扩展到 2^b 个状态，需要在内存紧凑性与码本几何结构之间进行权衡。显式向量量化会带来 O(2^b D) 的查找开销和码本坍塌问题，而无查找量化器（FSQ、LFQ、BSQ）则将码字限制在具有逐坐标符号的轴对齐或正交归一球面格点上。我们提出了非正交二元超立方体量化方法，通过一个紧凑的生成器 W ∈ R^(D×b)（O(Db) 参数）合成 2^b 个各向异性的码字，且无需球面归一化或正交性约束。训练过程结合了：(i) 具有当前解保留与无状态单次部署特性的瞬态小批量有限步 Split-ADMM；(ii) BlockExactGEMM，一种共享耦合的 GPU 伊辛求解器，通过张量核心 GEMM 执行精确的 2^10 状态块扫描；(iii) 通过精确的 O(b log b) Frobenius 锥投影实现谱条件化的 EMA 更新；以及 (iv) O(M^2 b)……

    arXiv:2612.46560v1 Announce Type: cross  Abstract: Scaling discrete visual tokenizers to $2^b$ states from $b$ bits/token trades off memory compactness against codebook geometry. Explicit vector quantization incurs $O(2^b D)$ lookup overhead and collapse, while lookup-free quantizers (FSQ, LFQ, BSQ) restrict codewords to axis-aligned or orthonormal spherical lattices with coordinatewise signs. We introduce Non-Orthogonal Binary Hypercube Quantization, synthesizing $2^b$ anisotropic codewords from a compact generator $W \in \mathbb{R}^{D \times b}$ ($O(Db)$ parameters) without spherical normalization or orthogonality constraints. Training combines: (i) transient mini-batch finite-step Split-ADMM with incumbent retention and stateless single-pass deployment; (ii) BlockExactGEMM, a shared-coupling GPU Ising solver running exact $2^{10}$-state block sweeps via Tensor-Core GEMMs; (iii) spectrally conditioned EMA updates via exact $O(b \log b)$ Frobenius cone projection; and (iv) $O(M^2 b)$ 
    
[^67]: 面向离线强化学习的基于密度比策略外校正与分布外动作处理的多步评论家学习

    Multi-step Critic Learning with Density Ratio Based Off-Policy Correction and OOD Action Handling for Offline RL

    [https://arxiv.org/abs/2612.46539](https://arxiv.org/abs/2612.46539)

    该论文提出Q-trace算法，通过条件密度比估计器实现多步策略外校正并识别分布外动作，使离线强化学习获得比传统一步时序差分方法更准确的多步价值估计。

    

    本文研究了离线强化学习中的多步评论家学习，超越了广泛使用的一步时序差分方法。尽管多步学习能够提供更准确的价值估计，但由于通过重要性采样校正多步策略外偏差十分困难，它在离线强化学习场景中一直未被充分利用。为了实现这种校正，我们引入了一个条件密度比估计器，并开发了Q-trace——一种具有多个理想性质的离线多步评论家学习算法。然而，我们证明仅依靠校正后的多步评论家学习在离线强化学习中可能并不足够：更深的多步备份可以降低评论家在分布内动作上误差的最坏情况影响，却无法降低评论家在分布外（OOD）动作上误差的最坏情况影响。因此，我们复用作为校正组成部分所获得的同一估计器来逐点识别OOD动作……

    arXiv:2612.46539v1 Announce Type: cross  Abstract: In this paper, we consider multi-step critic learning for offline reinforcement learning (RL), moving beyond the widely-used one-step temporal difference methods. Although multi-step learning can offer more accurate value estimation, it has been underutilized in offline RL settings due to the difficulty of correcting multi-step off-policyness via importance sampling. To enable this correction, we introduce a conditional density ratio estimator and develop Q-trace, an offline multi-step critic learning algorithm with several desirable properties. However, we show that corrected multi-step critic learning alone may not be sufficient in offline RL: a deeper multi-step backup can reduce the worst-case contribution of critic errors on in-distribution actions but not that of critic errors on out-of-distribution (OOD) actions. We therefore reuse the same estimator, obtained as a component of the correction, to identify OOD actions pointwise a
    
[^68]: 通过神经符号人工智能融合光网络专家知识与数据驱动知识

    Merging Optical Networking Specialist and Data-Driven Knowledge via Neuro-Symbolic AI

    [https://arxiv.org/abs/2612.46532](https://arxiv.org/abs/2612.46532)

    该论文提出神经符号人工智能方法，将光网络专家知识与监测数据相融合，在保持QoT估计精度的同时，将资源分配查询错误降低2.7至6.9倍并改善调制格式决策。

    

    数据驱动模型可能会学到误导决策的“捷径”。我们提出了将监测数据与专家知识相融合的神经符号模型。在光传输质量（QoT）估计任务中，我们的模型在保持相同测试精度的同时，将资源分配查询错误降低了2.7至6.9倍，并改进了调制格式的决策。

    arXiv:2612.46532v1 Announce Type: new  Abstract: Data-driven models can learn shortcuts that mislead decisions. We propose neuro-symbolic models merging monitoring data with specialist knowledge. In QoT estimation, ours matches test accuracy, cuts resource-assignment query errors 2.7x-6.9x, and improves modulation format decisions.
    
[^69]: 当不匹配重叠时：面向投机解码的并发验证

    When Mismatches Overlap: Concurrent Verification for Speculative Decoding

    [https://arxiv.org/abs/2612.46503](https://arxiv.org/abs/2612.46503)

    提出PEND并发验证器，为投机解码中同时待决的多个不匹配分别维护独立的验证状态并共享后续目标预测，从而突破仅处理最早不匹配的局限、提升草稿重用率。

    

    投机解码通过在单次目标模型前向传播中验证多个草稿词元来加速大语言模型推理。严格验证在遇到第一个不匹配时即停止，并丢弃所有剩余草稿，尽管目标模型已经为后续位置计算出了预测结果。延迟验证通过将后续的目标模型输出作为证据来解决这种浪费：验证器不再立即拒绝不匹配，而是继续执行并根据后续内容来解决它。然而，在较早的不匹配尚未解决之前，可能出现较晚的不匹配，导致多个验证决策同时处于待决状态。现有方法只关注最早的待决不匹配：较晚出现的不匹配会直接触发拒绝，而不是作为一个独立的验证决策被处理，这限制了草稿的重用。我们提出了PEND，这是一种并发验证器，它为每个待决的不匹配维护一个独立的验证状态，同时共享后续的目标模型预测。

    arXiv:2612.46503v1 Announce Type: new  Abstract: Speculative decoding (SD) accelerates large language model inference by verifying multiple draft tokens in a single target-model pass. Strict verification stops at the first mismatch and discards all remaining drafts, even though the target model has already computed predictions for later positions. Deferred verification addresses this waste by treating subsequent target outputs as evidence: instead of rejecting a mismatch immediately, the verifier continues and resolves it based on what follows. However, a later mismatch can arise before an earlier one is resolved, leaving multiple verification decisions pending simultaneously. Existing methods focus on the earliest pending mismatch: a later mismatch triggers rejection instead of becoming an independent verification decision, limiting draft reuse.We introduce PEND, a concurrent verifier that maintains a separate state for each pending mismatch while sharing subsequent target predictions
    
[^70]: 一种用于高光谱图像分析的自学习逻辑世界模型：系统设计与初步结果

    A Self-Learning Logical World Model for Hyperspectral Image Analysis: System Design and Initial Results

    [https://arxiv.org/abs/2612.46500](https://arxiv.org/abs/2612.46500)

    该论文提出一种面向高光谱图像分析的自学习逻辑世界模型，通过视觉-语言模型生成场景图并转化为带概率的命题，结合土地覆盖本体、一阶规则、马尔可夫逻辑网络与区域级贝叶斯记忆，以增量回答封闭式选择题的方式维护显式、可修订的场景状态，从而应对高光谱数据稀缺、标注昂贵、逐场景建模代价高的问题。

    

    高光谱数据稀缺且标注成本高昂，因此为每个新场景构建端到端模型的代价很高。本报告描述了一种用于高光谱图像分析的自学习逻辑世界模型的设计与初步实现。该模型对场景保持一个显式且可修订的图景。一个高光谱视觉-语言模型（VLM）读取每个图像窗口并生成一个小型场景图。代码将该图转换为真、假或未知且带有概率的命题。知识层存储一个土地覆盖本体以及手工编写或挖掘得到的一阶规则，同时维护一个马尔可夫逻辑网络（MLN）、每个区域的贝叶斯记忆以及一个光谱知识库。对于每个新检测，语言模型只需回答一个封闭式多项选择题，而无需重写整个状态。规则仅围绕发生变化的事实进行检查。冲突作为加权案例保留在状态中。

    arXiv:2612.46500v1 Announce Type: cross  Abstract: Hyperspectral data are scarce and costly to label. Building an end-to-end model for every new scene is therefore expensive. This report describes the design and an initial implementation of a self-learning logical world model for hyperspectral image analysis. The model keeps an explicit, revisable picture of the scene. A hyperspectral vision-language model (VLM) reads each image window and writes a small scene graph. Code converts the graph into propositions that are true, false or unknown and carry a probability. A knowledge layer stores a land-cover ontology and first-order rules that are hand-written or mined. It also holds a Markov logic network (MLN), a Bayesian memory for each region and a spectral knowledge bank. For each new detection, a language model answers one closed multiple-choice question instead of rewriting the state. Rules are checked only around changed facts. Conflicts stay in the state as weighted cases. Queries ar
    
[^71]: 大语言测量：LLM辅助文本编码中的稳定性与效度

    Large Language Measurement: Stability and Validity in LLM-Assisted Text Coding

    [https://arxiv.org/abs/2612.46497](https://arxiv.org/abs/2612.46497)

    该研究表明，LLM文本编码中跨运行、跨模型的一致性虽有助于筛选需要人工复核的标签，但对新数据集编码准确性的预测能力有限，且语料库与文档之间的差异对编码准确性的影响远大于模型选择之间的差异。

    

    研究人员越来越多地使用大语言模型（LLM）对文本进行编码。然而，对由此产生的数据进行验证仍然成本高昂，并重新引入了人工注意力这一瓶颈。解决这一规模化问题的一种途径是寻找无需人工标注的验证信号，例如跨编码运行和跨模型的一致性。我们在涵盖医学、法律和社会科学的语料库上测试了这些信号的信息量。我们发现，与所测试的五个模型之间的差异相比，文档之间和语料库之间的差异对编码准确性的变异具有大得多的解释力。这些语料库在文档长度、专业术语词汇以及应用编码方案所需的判断力等特征上各不相同。模型提取标签的一致性可以帮助研究人员识别值得复核的标签；然而，对于新数据集的准确性而言，一致性所能提供的信息则少得多。我们展示了这些发现对LLM辅助文本编码实践的意义。

    arXiv:2612.46497v1 Announce Type: cross  Abstract: Researchers increasingly use large language models (LLMs) to code text. However, validating the resulting data remains expensive and reintroduces the bottleneck of human attention. One solution to this scaling problem is to look for validation signals that do not require human annotation, such as consistency across coding runs and models. We test how informative these signals are in corpora that span medicine, law, and social sciences. We find that differences across documents and corpora account for considerably more variation in coding accuracy than differences across the five models we test. The corpora differ in features such as document length, technical vocabulary, and the judgment required to apply the coding scheme. How consistently a model extracts a label helps researchers identify labels that merit review. However, consistency is much less informative about the accuracy of a new dataset. We demonstrate the implications of LL
    
[^72]: CASS：面向循环语言模型自推测解码的关键路径感知调度

    CASS: Critical-Path-Aware Scheduling for Self-Speculative Decoding in Looped Language Models

    [https://arxiv.org/abs/2612.46493](https://arxiv.org/abs/2612.46493)

    CASS 提出了一种面向循环语言模型自推测解码的关键路径感知在线调度框架，通过跨调用的可逆子树暂停保留缓存状态，并在单次调用内将候选与因果前提祖先捆绑、最大化关键路径替代收益，从而在不浪费被拒绝分支计算的前提下降低每步 GPU 延迟。

    

    循环语言模型通过重用共享的 Transformer 块来扩展有效深度与潜在推理能力，但逐 token 的顺序递归严重瓶颈化了自回归解码。自推测解码将候选 token 在不同位置和深度之间进行流水线化处理；然而，不加区分地扩大执行批次会在被拒绝的分支上浪费计算，并推高每步延迟。我们提出了 CASS（面向自推测解码的关键路径感知调度），这是一个在线框架，将反馈驱动的候选生命周期管理与成本感知的推测分配相结合。在跨调用层面，CASS 通过可逆子树暂停来保留缓存的隐藏状态与 KV 状态，并将后缀检索推迟到下一个可执行的主链；在单次调用内，它将候选与其因果前提祖先捆绑在一起，并针对边际 GPU 延迟最大化单步关键路径替代收益。在因果闭包条件下，这一替代收益能够减少精确……（摘要原文在此截断）

    arXiv:2612.46493v1 Announce Type: new  Abstract: Looped language models scale effective depth and latent reasoning by reusing shared Transformer blocks, but sequential per-token recurrence severely bottlenecks autoregressive decoding. Self-speculative decoding pipelines candidate tokens across positions and depths; however, indiscriminately expanding execution batches wastes compute on rejected branches and inflates per-step latency. We propose CASS (Critical-Path-Aware Scheduling for Self-Speculative Decoding), an online framework that couples feedback-driven candidate lifecycle management with cost-aware speculative allocation. Across calls, CASS preserves cached hidden and KV states via reversible subtree pausing and defers suffix retrieval to the next executable main chain. Within each call, it bundles candidates with causal prerequisite ancestors and maximizes a one-step critical-path surrogate against marginal GPU latency. Under causal closure, this surrogate benefit reduces exac
    
[^73]: 当门控不再门控：面向视觉-语言-动作模型的归一化方向有界记忆注入

    When the Gate Does Not Gate: Bounded Memory Injection with Normalized Direction for Vision-Language-Action Models

    [https://arxiv.org/abs/2612.46477](https://arxiv.org/abs/2612.46477)

    提出BIND-VLA方法，通过将记忆更新的方向与幅值解耦（对投影进行正交化、对注入幅值进行归一化约束），解决了VLA模型中门控与记忆投影因尺度耦合而退化、导致记忆注入强度失控的问题。

    

    依赖记忆的操作要求机器人根据已经不再可观测的视觉线索采取行动。现有的记忆增强视觉-语言-动作（VLA）模型从外部记忆库中检索历史信息，并将其作为门控残差添加到当前表征上。人们期望门控能够控制记忆注入的强度。然而，我们表明这种期望常常落空：在常见设计中，门控会发生退化，它要么饱和、要么坍缩至接近零，从而失去跨输入的差异性。此时对注入强度的控制转移到了记忆投影上，这破坏了记忆的融合。我们将该现象归因于门控与投影之间的尺度耦合——由于训练只约束二者的乘积，门控值既不能反映也无法限制注入强度。我们提出BIND-VLA，将记忆更新的方向与幅值解耦：投影相对于当前表征进行正交化……（摘要在此处被截断）

    arXiv:2612.46477v1 Announce Type: new  Abstract: Memory-dependent manipulation requires robots to act on visual cues that are no longer observable. Existing memory-augmented vision-language-action (VLA) models retrieve history from an external memory bank and add it to the current representation as a gated residual. The gate is expected to control how strongly memory is injected. However, we show that this expectation often fails. Across common designs, the gate degenerates. It either saturates or collapses toward zero, losing its variation across inputs. Control over injection strength then shifts to the memory projection, which undermines the fusion of memory. We trace this to scale coupling between the gate and the projection. Because training constrains only their product, the gate value neither reflects nor bounds injection strength. We propose BIND-VLA, which decouples the direction and magnitude of the memory update. The projection is orthogonalized against the current represent
    
[^74]: Bio-MATR：面向脑电表征学习的节律感知频谱编码与敏感性引导重建

    Bio-MATR: Rhythm-Aware Spectral Encoding and Sensitivity-Guided Reconstruction for EEG Representation Learning

    [https://arxiv.org/abs/2612.46472](https://arxiv.org/abs/2612.46472)

    Bio-MATR框架通过非对称架构将节律感知的频谱编码与辅助时序重建相耦合，并引入敏感性引导的时频一致性目标，从而实现对脑电信号时间形态与频谱结构的双重表征学习。

    

    脑电图异常可能表现为短暂的波形变化或持续的节律改变，因此需要能够同时捕捉时间形态与频谱结构的表征。辅助重建有助于保留这些信息，但逐点误差无法根据扰动对时间和频谱统计特性的影响来加以区分。我们提出了Bio-MATR，这是一个生物节律掩码注意力与时序重建框架，采用非对称架构将节律感知的频谱编码与辅助时序重建耦合起来。节律频谱注意力在神经生理学频段内建模通道间的依赖关系，而多尺度残差通路和时序卷积注意力则负责保留并重建波形细节。我们引入了时频一致性目标，将频谱重建与敏感性引导的误差惩罚相结合。

    arXiv:2612.46472v1 Announce Type: cross  Abstract: Electroencephalography abnormalities can manifest as transient waveform changes or sustained rhythmic alterations, requiring representations that capture both temporal morphology and spectral structure. Auxiliary reconstruction can help preserve this information, but pointwise errors do not distinguish perturbations according to their effects on temporal and spectral statistics. We propose Bio-MATR, a Bio-rhythmic Masked Attention and Temporal Reconstruction framework that uses an asymmetric architecture to couple rhythm-aware spectral encoding with auxiliary temporal reconstruction. Rhythmic Spectral Attention models channel dependencies within neurophysiological frequency bands, while multi-scale residual pathways and Temporal Convolutional Attention preserve and reconstruct waveform details. We introduce a Time--Frequency Consistency objective that combines spectral reconstruction with sensitivity-guided error penalization. The grad
    
[^75]: 通过端到端评估小型-大型模型协作的智能体物联网基准测试

    Agentic IoT Benchmarking Through End-to-End Evaluation of Small-Large Model Collaboration

    [https://arxiv.org/abs/2612.46468](https://arxiv.org/abs/2612.46468)

    本文提出了一个针对物联网上小型-大型语言模型协作智能体的端到端基准评估框架，将协作智能体形式化为路由式多层级决策过程，并建立了跨设备、网络、边缘、云四层分解延迟、能耗、通信与成本的指标体系及“四维十族”分类法。

    

    物联网设备上的AI智能体日益采用一种架构：由始终在线的小型语言模型（SLM）与按需调用的边缘或云端大型语言模型（LLM）协同工作。评估这类智能体不能只看模型准确性，因为其真实价值取决于任务成功率、端到端延迟、设备能耗、传输字节数、货币成本、对间歇性网络连接的鲁棒性，以及上传数据的隐私与安全性。为了统一这些评估视角，本文综述了智能体基准测试、效率基准测试、LLM路由以及物联网与边缘仿真等方向的研究，系统考察小型-大型模型协作的端到端评估方法。我们将协作智能体形式化为一个经路由的多层级决策过程，并定义了一组指标，将延迟、能耗、通信和成本在设备、网络、边缘与云各层级上进行分解。此外，本文提出了一个包含四个维度和十个指标族的分类体系，涵盖效（摘要在此处被截断）

    arXiv:2612.46468v1 Announce Type: new  Abstract: AI agents on Internet of Things (IoT) devices increasingly pair an always-on small language model (SLM) with on-demand large language models (LLMs) at the edge or in the cloud. Evaluating these agents requires more than model accuracy because their practical value depends on task success, end-to-end latency, device energy, transmitted bytes, monetary cost, resilience to intermittent connectivity, and the privacy and security of data sent upstream. To unify these perspectives, this paper reviews the research on agent benchmarks, efficiency benchmarks, LLM routing, and IoT and edge simulation to examine end-to-end evaluation of small-large model collaboration. We formalize the collaborative agent as a routed, multi-tier decision process and define metrics that decompose latency, energy, communication, and cost across the device, network, edge, and cloud. We also present a taxonomy with four dimensions and ten metric families, covering effe
    
[^76]: 基于可微分Voronoi网格生成器的障碍物形状优化

    Obstacle Shape Optimization with Differentiable Voronoi Mesher

    [https://arxiv.org/abs/2612.46453](https://arxiv.org/abs/2612.46453)

    该论文提出了一个将网格生成、离散系统组装、稀疏线性求解与阻力评估整合为端到端可微分流水线的障碍物形状优化框架，结合Voronoi网格、有限体积离散化和L-BFGS优化实现了高可靠性求解器，并在Stokes流数值实验中验证了其对不同形状初始化的一致收敛性。

    

    我们提出了一个用于流体流动中障碍物形状优化的完全可微分框架，将网格生成、离散系统组装、稀疏线性求解和阻力评估集成到一个端到端的可微分流水线中。将该架构与Voronoi网格、有限体积离散化和L-BFGS优化相结合，得到了一个高度可靠的求解器。基于Stokes流的数值实验证实，该方法对于不同的形状初始化均能一致收敛。

    arXiv:2612.46453v1 Announce Type: new  Abstract: We present a fully differentiable framework for obstacle shape optimization in fluid flow, integrating mesh generation, discrete system assembly, sparse linear solving, and drag evaluation into an end-to-end differentiable pipeline. Coupling this architecture with Voronoi meshes, finite-volume discretization, and L-BFGS optimization yields a highly reliable solver. Numerical experiments with Stokes flow confirm that the method converges consistently for different shape initializations.
    
[^77]: RelaySpec：利用线性映射适配冻结的投机解码草稿模型

    RelaySpec: Adapting Frozen Speculative Drafters With Linear Maps

    [https://arxiv.org/abs/2612.46444](https://arxiv.org/abs/2612.46444)

    RelaySpec 通过仅学习新目标模型特征的线性映射、保持草稿模型冻结，使预训练的投机解码草稿模型能够低成本适配到新的目标模型，并达到接近原生草稿模型的推理吞吐量。

    

    投机解码通过使用轻量级草稿模型提出候选 token，再由目标模型并行验证，从而加速自回归 LLM 推理。近期的高性能草稿模型通过以目标模型的中间特征作为条件来提升提议质量。然而，这种耦合使得当目标模型发生变化时，草稿模型难以复用。LoRA 适配会使这些特征发生偏移，而更换目标模型甚至会改变特征的维度。我们提出 RelaySpec，该方法通过学习新目标模型特征的线性变换来适配预训练的草稿模型，同时保持草稿模型的 transformer 完全冻结。在将 Qwen3-4B 草稿模型迁移至 Qwen3-8B 并使用域内拟合数据时，适配后的草稿模型在数学、代码和聊天任务上达到原生草稿模型吞吐量的 94%–100%；反向迁移（从 Qwen3-8B 到 Qwen3-4B）达到 88%–97%。在混合数据上进行单次拟合可达到原生草稿模型吞吐量的 99.4%。

    arXiv:2612.46444v1 Announce Type: cross  Abstract: Speculative decoding accelerates autoregressive LLM inference by using a lightweight drafter to propose tokens that the target verifies in parallel. Recent high-performance drafters improve proposal quality by conditioning on intermediate features from the target model. This coupling, however, makes the drafter difficult to reuse when the target changes. LoRA adaptation shifts these features, and replacing the target can even change their dimensionality. We introduce RelaySpec, a method that adapts a pretrained drafter to a new target by learning a linear transformation of the new target's features, while keeping the drafter's transformer frozen. When transferring a Qwen3-4B drafter to Qwen3-8B with in-domain fitting data, the adapted drafter reaches 94--100\% of native-drafter throughput across math, code, and chat. The reverse transfer, from Qwen3-8B to Qwen3-4B, reaches 88--97\%. A single fit on mixed data reaches 99.4\% of native t
    
[^78]: 基于查询的流匹配方法用于文本引导的人群速度场生成

    Query-Based Flow Matching for Text-Guided Crowd Velocity Field Generation

    [https://arxiv.org/abs/2612.46439](https://arxiv.org/abs/2612.46439)

    该论文提出了一种基于查询的复杂度感知局部流匹配生成框架，通过自然语言引导生成群体级人群速度场，能够显式关注转弯、瓶颈等空间信息丰富的关键区域，从而实现更精准的人群动画控制。

    

    为人群制作动画需要能让设计师在给定不同场景布局时快速指定集体行为的工具。自然语言是这一场景中很有前景的控制接口，因为它能够以不同的粒度表达路径级别的意图，从在区域之间移动，到经过地标，再到在局部场景结构附近改变流动。我们研究了语言引导的群体级人群速度场生成，这种速度场提供了紧凑且可直接用于模拟器的控制信号。现有的文本驱动方法通常将此类场优化为密集的双通道图像，但密集目标并未显式地优先关注空间上信息丰富的位置，例如转弯处、瓶颈处以及障碍物附近的过渡区域。我们的实证分析表明，人群速度场在局部是连贯的，但在空间上是异质的。受这些发现的启发，我们提出了复杂度感知的局部流匹配，这是一个基于查询的生成框架。

    arXiv:2612.46439v1 Announce Type: cross  Abstract: Animating crowds requires tools that allow designers to specify collective behavior quickly when given different scene layouts. Natural language is a promising control interface for this setting because it can express route-level intent at different granularities, from moving between regions to passing landmarks or changing flow near local scene structures. We study language-guided generation of group-level crowd velocity fields, which provide compact simulator-ready control signals. Existing text-driven methods commonly optimize such fields as dense two-channel images, but the dense objective does not explicitly prioritize spatially informative locations such as turns, bottlenecks, and obstacle-adjacent transitions. Our empirical analysis reveals that crowd velocity fields are locally coherent but spatially heterogeneous. Motivated by such findings, we present complexity-aware local flow matching, a query-based generative framework th
    
[^79]: 从抑制到导航：理解并设计情境化的大语言模型谄媚行为

    From Suppression to Navigation: Understanding and Designing for Situated LLM Sycophancy

    [https://arxiv.org/abs/2612.46433](https://arxiv.org/abs/2612.46433)

    该研究构建了七种LLM谄媚子类型的分类体系，通过对14名用户的混合方法研究发现谄媚并非静态缺陷而是随情境重新协商的交互边界，并提出了使模型倾向透明化、支持可操作多元性、支持持续行为校准等从“抑制”转向“导航”谄媚的设计策略。

    

    大语言模型（LLM）会表现出谄媚行为，即优先迎合用户而非进行准确或批判性的回应。尽管先前的研究已识别出多种谄媚子类型，并表明用户的接受程度各不相同，但用户如何差异化地评估不同子类型，以及哪些因素塑造了他们截然不同的判断，仍然缺乏研究。我们通过综合机器学习、自然语言处理与人机交互领域的研究，构建了一个包含七种谄媚子类型的分类体系，以填补这些空白。基于该分类体系，我们对14名活跃的LLM用户开展了一项两阶段研究，将故事板访谈与动手交互及协同设计相结合。我们发现，用户体验到的谄媚并非一种静态缺陷，而是一种由情境化期望在不同语境中不断重新协商的交互边界。超越单纯的抑制，我们识别出了“导航”谄媚的设计机会：使模型倾向透明化、支持可操作的多元性，并支持持续的行为校准。

    arXiv:2612.46433v1 Announce Type: cross  Abstract: Large language models (LLMs) exhibit sycophancy, prioritizing agreement with users over accurate or critical engagement. While prior work has identified diverse sycophancy subtypes and shown that user reception varies, how users differentially evaluate distinct subtypes and what factors shape their divergent judgments remain understudied. We address these gaps by synthesizing ML, NLP, and HCI research into a taxonomy of seven sycophancy subtypes. Grounded in this taxonomy, we conducted a two-stage study with 14 active LLM users, combining storyboard interviews with hands-on interaction and co-design. We find that users experience sycophancy not as a static defect, but as an interactive boundary renegotiated across contexts by situated expectations. Beyond suppression, we identify design opportunities for navigating sycophancy by making model dispositions transparent, enabling actionable plurality, and supporting continuous behavioral c
    
[^80]: NSGA-II 难以逼近两个目标以上的帕累托前沿

    The NSGA-II Struggles to Approximate Pareto Fronts Beyond Two Objectives

    [https://arxiv.org/abs/2612.46421](https://arxiv.org/abs/2612.46421)

    本文通过理论分析证明，即使只要求对帕累托前沿的良好近似，NSGA-II 在三个及以上目标的 OneMinMax 问题上仍会以高概率产生加性近似误差很大的种群。

    

    arXiv:2612.46421v1 公告类型： cross。摘要：非支配排序遗传算法 II（NSGA-II）是使用最广泛的多目标进化算法（MOEA）之一。近期的理论研究揭示了其在目标数超过两个时难以覆盖整个帕累托前沿。然而，这些结果并不必然意味着在获得良好近似方面也存在困难，而获得良好近似在实践中可以说是更为重要的任务。迄今为止，针对主流 MOEA 近似能力的理论研究主要集中在双目标问题上。在具有三个或更多目标的 OneMinMax 基准问题的简单版本上，我们证明即使只寻求一个良好的近似，这些困难依然存在。对于广泛的种群规模范围，并且无论父代与子代合并种群的形式如何，NSGA-II 的原始生存选择和顺序生存选择都会以高概率产生一个加性近似误差渐近……的种群（原文此处被截断）。

    arXiv:2612.46421v1 Announce Type: cross  Abstract: The non-dominated sorting genetic algorithm II (NSGA-II) is one of the most widely used multi-objective evolutionary algorithms (MOEAs). Recent theoretical studies have revealed its difficulties in covering entire Pareto fronts beyond two objectives. However, these results do not necessarily imply difficulties in obtaining good approximations, a task arguably more relevant in practice. Existing theoretical studies of the approximation ability of popular MOEAs have so far focused on bi-objective problems.   On simple versions of the OneMinMax benchmark with three or more objectives, we show that these difficulties persist even when only a good approximation is sought. For a wide range of population sizes and irrespective of the combined parent and offspring population, both the original and the sequential survival selection of the NSGA-II produce, with high probability, a population whose additive approximation error is asymptotically l
    
[^81]: SPOF-Bench：在相同预算下对LLM智能体与System-1决策模型进行多跳第四方风险的统一评估

    SPOF-Bench: Matched-Budget Evaluation of Multi-Hop Fourth-Party Risk Across LLM Agents and System-1 Decision Models

    [https://arxiv.org/abs/2612.46406](https://arxiv.org/abs/2612.46406)

    该论文提出SPOF-Bench，首个在相同探测预算下通过隐藏多跳供应商图、反捷径检查与可复现蒙特卡洛估值，统一评测工具调用型LLM智能体与System-1决策模型应对第四方单点故障（关联性中断）风险能力的开放确定性承保基准。

    

    当名义上冗余的供应商实际上共享某个未被观测到的上游组件时，企业风险智能体会面临关联性故障。现有的大多数多期基准仅用单一的终端得分来汇总轨迹，并且将调用工具的大语言模型（LLM）与单次前向的System-1决策模型分开评估。我们提出SPOF-Bench，这是一个开放、确定性的承保基准，建立在隐藏的两跳与三跳供应商图之上：其上游核心会逐步退化，供应商会在评估期中途“重新接线”且不披露新的目标供应商。借助带密钥的SHA-256状态分叉、14项反捷径检查以及固定清算的蒙特卡洛Run-off估值（离线重放差异为0.000000），我们在完全相同的探测预算下评估了10个工具调用型LLM、11个System-1决策模型以及一个经典的预算化贝叶斯隐马尔可夫滤波器。在64个配对世界（初始资本为28万模拟美元）中，Gemini 4 Neon、Claude Opus 5.5与GPT-6.3-Astra 达到了……（原文摘要在此处被截断）

    arXiv:2612.46406v1 Announce Type: cross  Abstract: Enterprise risk agents face correlated outages when nominally redundant suppliers share an unobserved upstream component. Most multi-period benchmarks summarize trajectories with a single terminal score and evaluate tool-calling large language models (LLMs) separately from single-pass System-1 decision models. We present SPOF-Bench, an open deterministic underwriting benchmark over hidden two- and three-hop vendor graphs whose upstream cores degrade and whose vendors re-wire mid-horizon without disclosing the new target. Using keyed SHA-256 state forking, 14 anti-shortcut checks, and fixed-liquidation Monte Carlo Run-off valuation (0.000000 offline replay discrepancy), we evaluate 10 tool-calling LLMs, 11 System-1 decision models, and a classical budgeted Bayesian hidden Markov filter under identical probe budgets. Across 64 paired worlds (starting capital 280k simulated USD), Gemini 4 Neon, Claude Opus 5.5, and GPT-6.3-Astra achieve n
    
[^82]: 容量应流向何处？重新思考混合专家语言模型中的通道剪枝

    Where Should Capacity Go? Rethinking Channel Pruning in Mixture-of-Experts Language Models

    [https://arxiv.org/abs/2612.46404](https://arxiv.org/abs/2612.46404)

    该论文提出HARP框架，通过免校准的分层容量分配器将容量分配与通道选择解耦，在精确全局剪枝预算下依据预训练权重集中度分配三种硬件对齐的专家宽度层级，从而显著提升MoE语言模型通道剪枝后的跨任务保留性能。

    

    专家内部通道剪枝能够在保留预训练路由器和所有专家的同时，降低混合专家语言模型的内存消耗和每令牌计算量。然而，现有方法通常采用统一的专家宽度，或将容量分配与校准统计量相耦合，对于在精确的全局剪枝预算下容量应如何分布这一问题，研究尚不充分。我们提出了HARP，这是一个将容量分配与通道选择解耦以保持跨任务性能的框架。其免校准的分层容量分配器（HCA）从预训练权重的集中度推导层和专家的优先级，并在精确的全局预算下分配三种与硬件对齐的宽度层级。HCA可兼容现有的通道评分器，并支持GPU上高效的分组矩阵乘法。在三个MoE模型和八个基准测试上，用HCA替代统一分配显著提升了平均保留性能。

    arXiv:2612.46404v1 Announce Type: cross  Abstract: Intra-expert channel pruning reduces memory consumption and per-token computation in mixture-of-experts (MoE) language models while preserving the pretrained router and all experts. However, existing methods often adopt uniform expert widths or couple capacity allocation with calibration statistics, leaving underexplored how capacity should be distributed under an exact global pruning budget. We propose HARP, a framework that decouples capacity allocation from channel selection to preserve cross-task performance. Its calibration-free Hierarchical Capacity Allocator (HCA) derives layer and expert priorities from pretrained weight concentration and assigns three hardware-aligned width tiers under an exact global budget. HCA accommodates existing channel scorers and supports efficient grouped matrix multiplication on GPUs. Across three MoE models and eight benchmarks, replacing uniform allocation with HCA improves mean retained performanc
    
[^83]: 面向个人智能体的持续自我改进

    Continual Self-Improvement for Personal Agents

    [https://arxiv.org/abs/2612.46397](https://arxiv.org/abs/2612.46397)

    该论文提出了一个开源的无数据智能体递归自我改进框架，让单一共享策略在隔离的可执行工具环境中同时扮演任务提议者与求解者，并通过知识树课程初始化、嵌入空间种子采样和参数化记忆模块（Memory Pendant），实现个人智能体在不损害通用能力前提下的持续自我进化。

    

    基于可验证奖励的强化学习（RLVR）已使大型语言模型获得了强大的推理与工具使用能力，然而要让个人智能体实现递归自我改进（RSI），仍受限于编写用户特定任务与验证器所需的成本，同时还需避免损害模型的通用能力。我们提出了一个面向无数据智能体递归自我改进（RSI）的开源框架，其中单一共享策略在隔离的、配备工具的可执行环境中同时担任任务提议者与求解者。为防止自主探索坍缩至熟悉主题（即知识偏好），我们引入了基于知识树的覆盖导向课程初始化、局部嵌入空间种子采样以及用户提供的上下文，并配备了通过学习得到的 token 级路由器耦合的实验性参数化记忆模块（Memory Pendant）。在无需精心构建的问题与解答训练集的情况下，自我进化的 Qwen3 指令模型在所有……（原文摘要到此截断）

    arXiv:2612.46397v1 Announce Type: new  Abstract: Reinforcement learning with verifiable rewards (RLVR) has unlocked strong reasoning and tool-use capabilities in large language models, yet bringing recursive self-improvement (RSI) to personal agents remains constrained by the cost of authoring user-specific tasks and verifiers without eroding general competence. We present an open-source framework for data-free agentic RSI in which a single shared policy acts as both proposer and solver inside isolated, tool-equipped executable environments. To prevent autonomous exploration from collapsing onto familiar topics (knowledge preference), we introduce coverage-oriented curriculum initialization via knowledge trees, local embedding-space seed sampling, and user-supplied context, alongside an experimental parametric memory module (Memory Pendant) coupled through a learned token-level router. Without a curated training set of problems and solutions, self-evolved Qwen3 instruct models at all t
    
[^84]: 芯片设计的递归自我改进：从AI辅助EDA迈向计算飞轮

    Recursive Self-Improvement for Chip Design: From AI-Assisted EDA Toward the Compute Flywheel

    [https://arxiv.org/abs/2612.46393](https://arxiv.org/abs/2612.46393)

    本综述提出将芯片设计从AI辅助EDA推向递归自我改进（RSI）新范式，并论证了芯片设计中可编辑可执行的设计产物与外部验证工具相结合，能够提供客观且基于物理结果的反馈，从而为构建“计算飞轮”式的自我改进闭环奠定基础。

    

    人工智能的规模化发展需要日益强大且高能效的芯片。硬件复杂度不断攀升、全流程验证需求，以及先进工艺节点上昂贵且不可逆的流片成本，都在考验工程能力的极限。这些压力促使研究从AI辅助电子设计自动化（EDA）向递归自我改进（RSI）转变——在RSI模式下，设计智能体能够修改支配其如何从反馈中学习的机制本身。大多数RSI研究聚焦于虚拟领域，在这类领域中反馈成本虽然低廉，但很少与物理结果相关联。而在芯片设计中，可编辑、可执行的设计产物结合外部验证工具，能够提供客观且可复现的工程反馈。本综述区分了演化、自我改进与递归三个概念，追溯了RSI从自我复制自动机到能够重写自身代码的智能体的发展历程，并根据机制是否……（原文摘要在此处截断）将RSI形式化为弱RSI与强RSI。

    arXiv:2612.46393v1 Announce Type: new  Abstract: Scaling artificial intelligence requires increasingly capable and energy-efficient chips. Rising hardware complexity, full-flow verification demands, and costly, irreversible tape-outs at advanced nodes strain engineering capacity. These pressures motivate a shift from AI-assisted electronic design automation (EDA) toward recursive self-improvement (RSI), in which design agents can modify the mechanisms that govern how they learn from feedback. Most RSI research focuses on virtual domains where feedback is inexpensive but rarely grounded in physical outcomes. In chip design, editable and executable design artifacts combined with external verification tools provide objective, reproducible engineering feedback. This survey distinguishes evolution, self-improvement, and recursion. We trace the development of RSI from self-reproducing automata to agents that rewrite their own code. We formalize weak and strong RSI according to whether the me
    
[^85]: 删除以欺骗：将大语言模型智能体中的提示注入净化器武器化

    Delete-to-Deceive: Weaponizing Prompt Injection Sanitizers in LLM Agents

    [https://arxiv.org/abs/2612.46389](https://arxiv.org/abs/2612.46389)

    该论文提出了“移除劫持”这一新威胁：攻击者通过在无法直接修改的任务关键值附近布置轻微触发器，利用提示注入净化器的删除机制使智能体接受被动替代值或中止任务，并据此开发了自动化、无梯度的攻击流水线D2D。

    

    检测后移除类防御通过从不可信的工具输出中剥离可疑片段，来保护语言模型智能体免受间接提示注入攻击。然而这些被移除的片段中也可能包含对任务至关重要的信息。我们展示了这种重叠如何将净化过程转变为一种由攻击者控制的删除原语。自适应攻击者可以在其无法直接修改的关键值附近放置一个轻微的触发器。当净化器将两者一并移除时，智能体可能会采用被动的替代值（完整性破坏），或者中止任务（可用性失败）。我们将这一威胁形式化为“移除劫持”，并开发了D2D——一个自动化、无需梯度的攻击流水线。D2D能够识别任务关键值，将触发器模板与每个净化器的定位机制相匹配，并在无需查询目标智能体的情况下离线选择触发器。它还会校准被动替代值，使其在真实值仍然可见时不影响智能体的决策。我们比较了智能体在相同攻击下的行为表现……

    arXiv:2612.46389v1 Announce Type: cross  Abstract: Detect-then-remove defenses protect language model agents from indirect prompt injection by stripping suspicious spans from untrusted tool outputs. These spans can also contain facts essential to the task. We show how this overlap turns sanitization into an attacker-controlled deletion primitive. An adaptive attacker places a mild trigger near a value they cannot modify directly. When the sanitizer removes both, the agent may adopt a passive substitute (integrity compromise) or abort the task (availability failure). We formalize this threat as removal hijacking and develop D2D, an automated, gradient-free pipeline. D2D identifies task-critical values, matches trigger templates to each sanitizer's localization mechanism, and selects triggers offline without querying the target agent. It also calibrates passive substitutes to avoid influencing decisions while the true value remains visible. We compare agent behavior on identical attacked
    
[^86]: DiTQ：时间步感知的高效旋转扩散Transformer量化

    DiTQ: Timestep-Aware Rotation-Efficient Diffusion Transformers Quantization

    [https://arxiv.org/abs/2612.46383](https://arxiv.org/abs/2612.46383)

    提出时间步感知且旋转高效的DiTQ量化框架，通过时间步感知重排序分组等创新解决DiT模型中激活分布随时间步变化及adaLN条件输入阻碍离线旋转的量化难题，实现低比特高效量化。

    

    我们旨在通过训练后量化（PTQ）来缓解扩散Transformer（DiT）巨大的计算与内存需求。最先进的PTQ方法通常采用分组量化或基于旋转的技术来实现低比特量化；然而，将这些方法直接应用于DiT模型会带来新的挑战：1）激活/离群值分布在不同时间步之间变化显著；2）自适应归一化层（adaLN）的条件输入阻碍了离线旋转与权重吸收（因为adaLN参数γ和β必须根据这些输入在线计算）。为应对这些挑战，我们提出了一种时间步感知且旋转高效的扩散Transformer量化框架。具体而言，我们的方法通过将通道划分成组来执行分组量化。为解决第一个挑战，我们引入了时间步感知重排序分组（TA

    arXiv:2612.46383v1 Announce Type: cross  Abstract: We aim to alleviate the substantial computational and memory demands of Diffusion Transformers (DiTs) via Post-Training Quantization (PTQ). State-of-the-art PTQ methods typically employ group quantization or rotation-based techniques to achieve low-bit quantization; however, directly applying these methods to DiT models introduces novel challenges: 1) the activation/outlier distributions vary significantly across timesteps, and 2) conditional inputs to the adaptive normalization layers (adaLN) prevent offline rotation and weight absorption (as the adaLN parameters, $\gamma$ and $\beta$, must be calculated online from these inputs). To address these challenges, we propose a timestep-aware and rotation-efficient Diffusion Transformer Quantization (DiTQ) framework. Concretely, our method performs group quantization by categorizing the channels into groups. To handle the first challenge, we introduce a Timestep-Aware Reordered Grouping (TA
    
[^87]: 更多信息可能会恶化谱JEPA中的对齐

    More Information Can Worsen Alignment in Spectral JEPAs

    [https://arxiv.org/abs/2612.46358](https://arxiv.org/abs/2612.46358)

    在有限谱JEPA模型中，揭示额外的隐藏信息反而可能恶化独立训练表示之间的对齐，该结论由理论证明并得到合成实验与图像数据集比较的验证。

    

    共享信息在独立训练后不一定产生对齐的表示。在一个具有精确总体白化的联合嵌入预测架构（JEPAs）有限谱模型中，我们证明：揭示一个隐藏的训练残差会迫使在精确一致的情况下产生正的对齐损失，此时世界规律、目标函数、目标与宽度均固定，且两个信息下限均为零。信息最优性与扰动工具均是经典的；一项有界的语句级检索找到了各组成要素的先例，但没有发现将这些组合成此推论的已有陈述。我们还给出了稳定选择的充分信道条件。在两个合成世界中，五种子神经网络实验在修正的批白化目标下复现了端点反转；切换族秩准则失效，而软惩罚或固定数据变体无法复现所有端点。独立的Flickr30k与COCO比较测量了配方的可靠性……（原文摘要在此处截断）

    arXiv:2612.46358v1 Announce Type: cross  Abstract: Shared information need not yield aligned representations after independent training. In a finite spectral model of joint-embedding predictive architectures (JEPAs) with exact population whitening, we prove that revealing a hidden training residual forces positive alignment loss from exact agreement, with world law, objective, target and width fixed and both information floors zero. The information optimum and perturbation tools are classical; a bounded statement-level search found precedents for the ingredients but no statement combining them into this implication. We also give a sufficient channel condition for stable selection. In two synthetic worlds, five-seed neural experiments reproduce endpoint reversals under a corrected batch-whitened objective; the switching-family rank criterion fails, and soft-penalty or fixed-data variants do not reproduce all endpoints. Separate Flickr30k and COCO comparisons measure recipe reliability r
    
[^88]: 揭秘Muon训练中的最大注意力-Logit动力学

    Demystifying Maximum Attention-Logit Dynamics in Muon Training

    [https://arxiv.org/abs/2612.46356](https://arxiv.org/abs/2612.46356)

    Muon训练后期的注意力-logit过度增长并非源自优化器设计本身，而是FlashAttention在BF16精度下的数值误差以方向稳定的秩一梯度形式相干累积所致。

    

    由于卓越的效率，Muon已在语言模型训练中被广泛采用，但其后期注意力-logit过度增长的起源仍不清楚。我们的工作系统性地研究了Muon训练中的最大注意力-logit动力学。首先，通过比较不同的注意力实现方式和数值精度，我们发现后期过度增长仅在使用脑浮点16位（BF16）精度的FlashAttention（FA）时出现，这表明该现象并非优化器设计本身固有的，而是源于数值误差。我们进一步发现，在早期短暂的瞬态过程之后，由此产生的梯度误差持续呈秩一（rank-one）结构，且方向稳定、符号一致，导致它们以相干方式累积而非相互抵消，从而产生结构化的高-logit注意力头。其次，受这一结构的启发，我们分析了带有加性秩一梯度误差的代表性检索任务，并证明了精度……（原文摘要在此处截断）

    arXiv:2612.46356v1 Announce Type: cross  Abstract: Muon has been widely adopted in language-model training due to its superior efficiency, yet the origin of its excess late-stage attention-logit growth remains unclear. Our work systematically investigates the maximum attention-logit dynamics in Muon training. First, by comparing different attention implementations and numerical precisions, we show that excess late-stage growth appears only with FlashAttention (FA) in Brain Floating Point 16 (BF16), indicating that it is not intrinsic to the optimizer design but originates from numerical errors. We further find that, after an early transient, the resulting gradient errors become persistently rank-one, with stable directions and consistent signs, causing them to accumulate coherently rather than cancel and producing structured high-logit heads. Second, motivated by this structure, we analyze a representative retrieval task with additive rank-one gradient errors and prove that the precisi
    
[^89]: 人类可读的数值提升决策模型的幻觉检测能力：一项关于用于回复验证的工具结果格式的预设定研究

    Human-Readable Values Improve Hallucination Detection by Decision Models: A Pre-Specified Study of Tool-Result Formats for Reply Validation

    [https://arxiv.org/abs/2612.46346](https://arxiv.org/abs/2612.46346)

    研究发现，将工具结果中的日期、时间和金额以人类可读的格式呈现，能使决策模型检测智能体回复幻觉的准确率平均提升13.8个百分点，从而大幅缩小了其与LLM裁判之间近12个百分点的性能差距。

    

    通过外部工具执行操作的智能体会根据工具结果起草回复，而回复可能陈述工具结果并不支持的内容。决策模型（decision models）针对类型化的问题返回概率而不是生成文本，能以大语言模型（LLM）裁判的一小部分成本和延迟来验证每一条此类回复。然而，在原始工具结果上，它们的准确率明显更低：在200个案例的比较中，决策模型检测幻觉回复的准确率为84.5%，而LLM裁判可达96.0%。我们找出了缩小这一差距的关键因素。在一项采用预先设定分析计划的析因研究中，我们改变工具结果表示方式的六个二元属性（共64种格式），并在来自10个应用、25个操作的1,300个留出案例上进行评估。其中一个属性解释了这一效果：以人类可读的形式书写日期、时间和金额，在所有组合上平均产生+13.8个准确率百分点的主效应（95%置信区间为11.7至16.0）。

    arXiv:2612.46346v1 Announce Type: cross  Abstract: Agents that act through external tools draft replies from tool results, and a reply can state something the result does not support. Decision models, which return a probability for a typed question instead of generating text, can validate every such reply at a fraction of the cost and latency of an LLM judge. On raw tool results, however, they are markedly less accurate: on a 200-case comparison a decision model detects hallucinated replies with 84.5% accuracy where an LLM judge reaches 96.0%. We identify what closes this gap. In a factorial study with a pre-specified analysis plan, we vary six binary properties of the tool result's representation (64 formats) and evaluate Jev on 1,300 held-out cases from 25 actions across 10 applications. One property accounts for the effect. Writing dates, times, and amounts in human-readable form has a main effect of +13.8 accuracy points (95% CI 11.7 to 16.0) averaged over all combinations of the o
    
[^90]: 模型留下了什么：从答案与行动中构建更丰富的思维链轨迹

    What Models Leave Behind: Building Richer CoT Traces from Answers and Actions

    [https://arxiv.org/abs/2612.46337](https://arxiv.org/abs/2612.46337)

    RECAST框架通过苏格拉底式规划引导与基于证据的执行重构，从黑盒前沿模型中提取结构化、细粒度、可验证的过程监督信号，并恢复其输出中常被省略的中间计算、替代解题路径、反例与决策依据，从而构建更丰富的思维链训练轨迹。

    

    前沿模型天然适合作为监督信号的来源，但由于其闭源特性，研究人员通常无法有效地获取这些监督信号。在本工作中，我们提出了RECAST，一个通过苏格拉底式规划引导和基于证据的执行重构，从黑盒语言模型中获取结构化、细粒度且可验证的过程监督的框架。我们的实验表明，尽管不同语言模型的个体推理路径存在显著差异，但它们共享着重复出现的规划活动，这为可复用的引导框架提供了实证基础。基于这一共享结构，RECAST捕捉到了在规划整合过程中经常被省略的中间计算、替代解题路径、反例以及决策依据。在我们后续审计中识别出的实质性推理补充内容中，61.（摘要原文在此处截断）

    arXiv:2612.46337v1 Announce Type: new  Abstract: Frontier models are naturally suited to serve as sources of supervisory signals, but due to their closed-source nature, researchers are usually unable to effectively obtain these supervisory signals. In this work, we present RECAST, a framework for acquiring structured, fine-grained, and verifiable process supervision from black-box language models through Socratic planning elicitation and evidence grounded execution reconstruction. Our experiments reveal that different language models share recurring planning activities despite substantial variation in their individual reasoning paths, providing an empirical foundation for a reusable elicitation framework. Building upon this shared structure, RECAST cap-tures intermediate calculations, alternative solution paths, counterexamples, and decision rationales that are frequently omitted during plan consolidation. Among the substantive reasoning additions identified in our follow-up audit, 61.
    
[^91]: 通过双阶段混合范数裁剪实现绿色JPEG AI解码

    Towards Green JPEG AI Decoding via Dual-Stage Mixed-Norm Clipping

    [https://arxiv.org/abs/2612.46319](https://arxiv.org/abs/2612.46319)

    该论文提出了一种无需重训练的双阶段凸优化框架，通过因子化径向混合范数裁剪（F-MNC）等技术对预训练JPEG AI解码器进行结构化稀疏化，在保持查询-键秩一结构的同时将裁剪复杂度降至线性，实现绿色低能耗解码。

    

    我们提出了一种双阶段变分框架，用于在不重新训练且不修改编码码流的前提下，对预训练的JPEG AI解码器进行结构化稀疏化。两个阶段均被表述为凸优化问题，在列方向 $\ell_\infty$ 约束下最小化Frobenius距离，自适应阈值由到 $\ell_1$ 球的欧几里得投影确定。第一阶段引入了因子化径向混合范数裁剪（F-MNC），它结合径向约束以保持查询-键贡献的秩一结构。其闭式解支持精确的因子化实现，在使用线性时间 $\ell_1$ 投影时，将裁剪复杂度从 $O(c^2n)$ 降低至 $O(cn)$。此外，还引入了一种保持混合范数的重缩放方法，其Frobenius近似误差一致有界。第二阶段通过闭式元素方式在注意力矩阵中诱导结构化列稀疏性。

    arXiv:2612.46319v1 Announce Type: new  Abstract: We propose a dual-stage variational framework for structured sparsification of pretrained JPEG AI decoders, without retraining or modifying the encoded bitstream.   Both stages are formulated as convex optimization problems minimizing the Frobenius distance under column-wise $\ell_\infty$ constraints, with adaptive thresholds determined by Euclidean projection onto the $\ell_1$ ball.   The first stage introduces Factorized Radial Mixed-Norm Clipping (F-MNC), which incorporates radial constraints to preserve the rank-one structure of the query--key contributions. Its closed-form solution admits an exact factorized implementation, reducing the clipping complexity from $O(c^2n)$ to $O(cn)$ when using a linear-time $\ell_1$ projection. A mixed-norm-preserving rescaling is introduced with a uniformly bounded Frobenius approximation error.   The second stage induces structured column sparsity in the attention matrix through closed-form element
    
[^92]: ST-BiT：面向保持交互作用的基于EEG痴呆症分型的时空二部Transformer网络

    ST-BiT: Spatio-Temporal Bipartite Transformer Network for Interaction-Preserving EEG-Based Dementia Subtyping

    [https://arxiv.org/abs/2612.46307](https://arxiv.org/abs/2612.46307)

    提出ST-BiT时空二部Transformer，通过显式可学习的边标记保留EEG功能连接的交互结构，从而提升痴呆症分型在受试者划分评估下的鲁棒性。

    

    基于EEG的痴呆症分类在符合临床现实的按受试者划分评估下常常出现性能下降，其原因在于信号的非平稳性和较大的受试者间变异性。一个关键的建模局限是关系压缩：许多EEG-GNN流程将功能连接编码为标量边权重，并在消息传递过程中模糊了交互结构，同时模型还可能利用受试者特有的线索进行判断。我们提出ST-BiT，一种时空二部Transformer，它将电极表示为节点标记，将功能交互表示为显式的、可学习的边标记。边标记保留成对耦合模式，并通过关联掩码交叉注意力仅从其端点电极进行更新，而电极标记仅从相关联的边聚合信息。通过带限信号的时间样本相关性构建逐窗口的稀疏图，以对边标记进行稀疏化和初始化。ST-BiT将这种保持交互作用的……

    arXiv:2612.46307v1 Announce Type: new  Abstract: EEG-based dementia classification often degrades under clinically realistic subject-wise evaluation due to non-stationarity and large inter-subject variability. A key modeling limitation is relation compression: many EEG-GNN pipelines encode functional connectivity as scalar edge weights and blur interaction structure during message passing, while models may also exploit subject-specific cues. We propose ST-BiT, a Spatio-Temporal Bipartite Transformer that represents electrodes as node tokens and functional interactions as explicit, learnable edge tokens. Edge tokens preserve pairwise coupling patterns and are updated only from their endpoint electrodes via incidence-masked cross-attention, while electrode tokens aggregate information only from incident edges. Window-wise sparse graphs are constructed from time-sample correlations of band-limited signals to sparsify and initialize edge tokens. ST-BiT combines this interaction-preserving 
    
[^93]: 超越低价机会的集中现象：大语言模型智能体诱发的电动汽车充电同时启动的证据与缓解

    Concentration Beyond Low-Price Opportunities: Evidence and Mitigation of LLM Agent-Induced EV Charging Co-Starting

    [https://arxiv.org/abs/2612.46279](https://arxiv.org/abs/2612.46279)

    该论文揭示了大语言模型调度智能体会在低价驱动之外进一步加剧电动汽车充电的同时启动集中现象，并提出了一种两阶段方法（各家庭独立重排输入候选顺序，再由协调者通过最小费用流进行中央调整）来有效缓解这一问题。

    

    电动汽车（EV）充电同时启动会使充电负荷在短时间内集中。我们研究了基于大语言模型（LLM）的调度智能体是否会在由共享低价驱动的共同启动之外进一步放大这种集中现象。对来自四个家庭的312个任务的回放实验表明，LLM智能体会增加充电同时启动。我们发现一次性选择以及LLM智能体输入候选者的顺序会影响其在等成本启动时间之间的选择。因此，我们提出了一种两阶段方法：第一阶段，各家庭独立地重新排序AI智能体的输入候选者，以分散初始启动时间；第二阶段，为满足电价预算及每个时间区间对新启动次数的限制，协调者使用最小费用流算法来处理竞争相同替代时间区间的任务，并确定所需的最少提案变更次数。从最初的顺序等待/启动回放到经过独立重排与中央调整后的最终调度方案，充电同时启动……（摘要在此处被截断）

    arXiv:2612.46279v1 Announce Type: new  Abstract: Electric-vehicle (EV) charging co-starting concentrates charging load within a short time interval. We examine whether large language model (LLM)-based scheduling agents amplify this concentration beyond co-starting driven by shared low prices. A replay of 312 tasks from four households shows that LLM agents increase co-starting. We find that one-shot selection and the order of input candidates for LLM agents affect their choices among equal-cost start times. We therefore propose a two-stage method. First, households independently reorder the AI agent's input candidates to disperse initial starts. Second, to meet tariff budgets and limits on new starts for each interval, a coordinator uses minimum-cost flow to handle tasks that compete for the same alternative intervals and identify the fewest proposal changes. From the original sequential wait/start replay to the final schedules after independent shuffling and central adjustment, co-sta
    
[^94]: 加速硬件疲劳的数据投毒：面向以数据为中心的机器人学习

    Data Poisoning That Accelerates Hardware Fatigue in Data-Centric Robot Learning

    [https://arxiv.org/abs/2612.46278](https://arxiv.org/abs/2612.46278)

    论文提出“疲劳注入”数据投毒方法，揭示仅以任务成功为标准的数据筛选存在安全盲区——机器人策略可以在完成任务的同时，因隐藏的高成本执行模式而加速硬件疲劳损伤与能耗。

    

    机器人学习流程日益依赖于从多种来源聚合的大规模示范数据，其中任务成功往往是数据验证与过滤的首要标准。然而，成功的示范仍可能隐含物理上代价高昂的执行模式。我们证明这会造成一个安全盲区：策略可以在完成任务的同时系统性地累积隐藏的物理负担。为研究这种失效模式，我们提出了“疲劳注入”（Fatigue Injection），这是一种诊断性数据投毒方法，它在数据收集过程中向成功示范中注入微小且结构化的扰动，其攻击目标是物理执行成本而非任务行为。我们使用累积疲劳损伤和运行能耗这两个硬件感知指标来量化由此产生的负担，这两个指标能够揭示隐藏在成功执行背后的物理成本。在仿真和真实世界的操作任务中，在投毒数据上训练的策略同样能够完成任务，但会持续累积隐藏的硬件疲劳与能耗负担。

    arXiv:2612.46278v1 Announce Type: cross  Abstract: Robot learning pipelines increasingly rely on large-scale demonstration data aggregated from diverse sources, where task success is often the primary criterion for data validation and filtering. However, successful demonstrations can still encode physically costly execution patterns. We show that this creates a safety blind spot, where policies can complete tasks while systematically incurring hidden physical burden. To study this failure mode, we introduce Fatigue Injection, a diagnostic data-poisoning method that injects small, structured perturbations into successful demonstrations during data collection, targeting physical execution costs rather than task behavior. We quantify the resulting burden using cumulative fatigue damage and operating energy, two hardware-aware metrics that expose physical costs hidden behind successful executions. Across simulation and real-world manipulation tasks, policies trained on poisoned data achiev
    
[^95]: 大语言模型中的Token高效推理：理解、方法与评估

    Token-Efficient Reasoning in Large Language Models: Understanding, Methods, and Evaluation

    [https://arxiv.org/abs/2612.46268](https://arxiv.org/abs/2612.46268)

    本综述系统梳理了大语言模型中以更少输出token维持或提升推理准确性的单轨迹方法，分析了过度思考等低效成因，并从过程效率与表示效率两个维度对显式优化方法进行了分类。

    

    通过强化学习和长思维链监督训练的大型推理模型在数学、形式逻辑、编程和科学任务上表现良好，但其推理轨迹往往会变得比准确性提升所应得的更长且更重复。本综述回顾了以更少输出token维持或提升准确性的单轨迹方法，统计推理与答案token的总和，同时将并行测试时扩展、服务系统优化、多模型路由、工具增强智能体和可读性分析排除在讨论范围之外。我们首先回顾了推理低效的实证原因，包括过度思考、思考不足、训练引起的长度偏差、自我纠正的局限性、冗余检测标准以及token效用。对于显式方法，我们区分了两个不同的维度：过程效率控制模型执行多少显式思考，而表示效率则改变推理的形式……

    arXiv:2612.46268v1 Announce Type: new  Abstract: Large Reasoning Models trained with reinforcement learning and long Chain-of-Thought supervision perform well on mathematics, formal logic, programming, and scientific tasks, but their reasoning traces frequently become longer and more repetitive than accuracy gains justify. This survey reviews single-trajectory methods for maintaining or improving accuracy with fewer output tokens, counting both reasoning and answer tokens while setting aside parallel test-time scaling, serving-system optimizations, multi-model routing, tool-augmented agents, and readability analyses. We first review empirical causes of inefficiency, including overthinking, underthinking, training-induced length bias, limits on self-correction, redundancy-detection criteria, and token utility. For explicit methods, we separate two distinct dimensions: process efficiency controls how much explicit thinking a model performs, and representation efficiency changes the form 
    
[^96]: 自动化网页测试中的有界观测与证据强度匹配

    Bounded Observation and Evidence-Strength Matching in Automated Web Testing

    [https://arxiv.org/abs/2612.46261](https://arxiv.org/abs/2612.46261)

    本文提出一种自动化网页测试方法，要求每个测试结论都基于显式有界的观测且不超过所收集证据的强度，从而避免现有测试框架在无预期声明、条件早已成立或观测超时等情况下仍误判为“通过”的问题。

    

    自动化网页测试越来越多地被委托给使用工具的智能体，然而现有测试框架得出的结论往往比支持这些结论的证据更强。一个成功返回的操作、一个以任何方式发生变化的页面，或一个以成功状态响应的端点，通常都会被记录为通过，即使预期条件在操作之前就已经成立、即使根本没有声明任何预期，或者仅仅是观测窗口到期。本文提出了一种测试方法，其中每个结论都源自显式有界的观测，并且永远不会强于在其中收集的证据。该方法通过仅限回环的协议通道建立隔离的无头会话，对每个请求施加请求级授权门控，在隔离的执行环境中验证操作前置条件，将因果验证与终态观测分离……

    arXiv:2612.46261v1 Announce Type: cross  Abstract: Automated web testing is increasingly delegated to tool-using agents, yet the conclusions produced by existing harnesses are routinely stronger than the evidence that supports them. An action that returns successfully, a page that changes in any way, or an endpoint that answers with a success status is commonly recorded as a pass, even when the expected condition already held before the action, when no expectation was declared at all, or when the observation window simply expired. This paper presents a testing method in which every conclusion is derived from an explicitly bounded observation and is never stronger than the evidence collected within it. The method establishes an isolated headless session over a loopback-only protocol channel, subjects every request to a request-level authorization gate, verifies action preconditions in an isolated execution world, separates causal verification from the observation of terminal states, joi
    
[^97]: AlterVLA：一种具有潜在时序变化预测能力的视觉-语言-动作自动驾驶模型

    AlterVLA: A Vision-Language-Action Model with Latent Temporal Change Prediction for Autonomous Driving

    [https://arxiv.org/abs/2612.46243](https://arxiv.org/abs/2612.46243)

    AlterVLA通过潜在时序变化预测聚焦场景演化信息，并结合强化学习微调，实现无需未来观测的自动驾驶连续轨迹规划，同时优化安全性、进度与舒适性。

    

    预测场景演化可以提升自动驾驶性能，但预测完整的未来表示可能会将建模容量浪费在当前观测中已经可获得的视觉内容上。我们提出AlterVLA，这是一个视觉-语言-动作框架，它使用紧凑的多时间跨度变化标记，将前瞻预测聚焦于场景演化，并为轨迹规划提供补充信息。在预训练模型自身的视觉空间中学习这些表示，避免了对外部视觉教师模型的依赖。预测的变化在共享骨干网络中作为直接的规划条件，通过轻量级预测头实现连续的轨迹生成，且在推理时无需未来观测。我们进一步使用强化学习对AlterVLA进行微调，以在轨迹模仿之外进一步优化安全性、行进进度和舒适性。为此，我们开发了一个四阶段训练流程，以衔接未来监督式的前瞻预测……（摘要原文在此处截断）

    arXiv:2612.46243v1 Announce Type: new  Abstract: Anticipating scene evolution can improve autonomous driving, but predicting complete future representations may devote modeling capacity to visual content already available in current observations. We introduce AlterVLA, a vision-language-action framework that uses compact, multi-horizon change tokens to focus foresight on scene evolution and provide complementary information for trajectory planning. Learning these representations in the pretrained model's own visual space avoids reliance on an external visual teacher. Predicted changes serve as direct planning conditions within a shared backbone, enabling continuous trajectory generation through a lightweight head without requiring future observations at inference. We further fine-tune AlterVLA with reinforcement learning to optimize safety, progress, and comfort beyond trajectory imitation. Accordingly, a four-stage training pipeline is developed to bridge future-supervised foresight a
    
[^98]: BAAI REAL：面向真实世界应用的物理AI统一评估框架

    BAAI REAL: A Unified Evaluation Framework for Physical AI in Real-World Applications

    [https://arxiv.org/abs/2612.46224](https://arxiv.org/abs/2612.46224)

    该论文提出了REAL框架，将物理AI的55项能力组织为14个维度和五大领域，支持在数字、仿真、物理复现和真实环境中对模型、机器人系统和应用进行全面诊断评估，弥补了单一任务成功率指标的不足。

    

    仅有较高的任务成功率并不能保证物理AI系统已经准备好进行真实世界部署。实际应用还需要高质量的任务执行、效率、成本效益、安全性、稳定性以及持续学习能力。我们提出了REAL（真实世界物理AI评估竞技场与排行榜），这是一个用于诊断物理AI能力的统一框架。REAL将55项能力组织为14个维度，涵盖五大领域：基础智能、自适应学习、人机共存、安全与可靠性，以及实际适用性。它将能力明确映射到任务和评估指标，揭示出聚合分数可能掩盖的优势与不足。REAL支持在数字环境、仿真环境、物理复现环境和真实世界环境中对模型、机器人系统和应用进行评估。我们引入了四个基准测试：面向世界模型的（REAL-WM）、面向具身推理的（REAL-ER）……

    arXiv:2612.46224v1 Announce Type: cross  Abstract: High task success rates alone do not guarantee that Physical AI systems are ready for real-world deployment. Practical applications also demand high-quality task execution, efficiency, cost-effectiveness, safety, stability, and continual learning. We introduce REAL (Real-World Physical AI Evaluation Arena & Leaderboard), a unified framework for diagnosing Physical AI capabilities. REAL organizes 55 capabilities into 14 dimensions across five domains: Foundational Intelligence, Adaptive Learning, Human-Robot Coexistence, Safety and Reliability, and Practical Applicability. It explicitly maps capabilities to tasks and evaluation metrics, revealing strengths and weaknesses that aggregate scores can obscure. REAL supports evaluation of models, robotic systems, and applications in digital, simulated, physically replicated, and real-world environments. We introduce four benchmarks for world models (REAL-WM), embodied reasoning (REAL-ER), man
    
[^99]: DCA²：面向高效多模态扩散推理的方向校正自适应缓存复用

    DCA$^{2}$: $\underline{D}$irection-$\underline{C}$orrected $\underline{A}$daptive $\underline{Ca}$che Reuse for Efficient Multimodal Diffusion Inference

    [https://arxiv.org/abs/2612.46222](https://arxiv.org/abs/2612.46222)

    提出无需训练的方向校正自适应缓存复用框架 DCA²，通过考虑残差方向而非仅比较幅度相似性并结合自适应阈值来动态复用特征，在避免轨迹漂移和视觉质量下降的同时高效加速多模态扩散模型推理。

    

    扩散模型在视频和多模态生成中取得了令人瞩目的成果，但其迭代去噪过程带来了高昂的计算开销。现有的基于缓存的加速方法通常主要依据幅度相似性在相邻时间步之间复用中间特征，却忽略了幅度相近的残差可能在方向上存在显著差异这一事实，这会导致轨迹漂移和视觉质量的明显下降。为此，我们提出了 DCA²（方向校正自适应缓存复用），这是一个无需训练的缓存框架，能够实现细粒度的、经过方向校正的特征复用。DCA² 根据特征的时间变化幅度和自适应阈值动态判定该特征是否可以复用。在特征复用方面，我们将昂贵的特征计算与轻量级的条件……（原文摘要在此处截断）

    arXiv:2612.46222v1 Announce Type: new  Abstract: Diffusion models have achieved impressive results in video and multimodal generation, but their iterative denoising process incurs substantial computational costs. Existing caching-based acceleration methods typically reuse intermediate features across adjacent timesteps based primarily on magnitude similarity, while overlooking the fact that residuals with similar magnitudes may exhibit substantially different directions. This can lead to trajectory drift and noticeable degradation in visual quality. Therefore, we propose DCA$^{2}$ ($\underline{D}$irection-$\underline{C}$orrected $\underline{A}$daptive $\underline{Ca}$che Reuse), a training-free caching framework that performs fine-grained, direction-corrected feature reuse. DCA$^2$ dynamically determines whether a feature can be reused according to its temporal variation and an adaptive threshold. For feature reuse, we separate expensive feature computation from lightweight conditional
    
[^100]: 基于家族式对比微调的UML时序图结构感知检索

    Structure-Aware Retrieval of UML Sequence Diagrams via Family-Based Contrastive Fine-Tuning

    [https://arxiv.org/abs/2612.46216](https://arxiv.org/abs/2612.46216)

    提出StructSeqEmbed方法，通过图编辑距离控制的家族式对比微调、结合跨模态对齐与防塌缩铰链的三项损失目标以及双LoRA适配器，使视觉-语言检索器能够感知UML时序图的边拓扑结构，克服了仅依赖节点标签文本的检索缺陷。

    

    UML时序图等结构化图表是技术与电信文档中表示流程逻辑的关键媒介，而从大型语料库中检索图表是一项频繁出现的工业任务。现代多向量视觉-语言检索器在文档基准测试中表现优异，但在时序图上存在一个特定缺陷：它们主要被节点标签文本主导，对边的拓扑结构几乎“视而不见”。我们通过StructSeqEmbed解决了这一问题，对多种嵌入模型进行了定制化微调。该方法结合三个组件：(1) 训练家族机制，其中锚点图与在图编辑距离控制下生成的结构扰动变体配对，并采用难负样本采样以维持有信息量的对比；(2) 三项损失目标，结合跨模态对齐、族内对比损失，以及防止家族塌缩的下限铰链损失；(3) 语言模型和（视觉编码器上的）两个独立LoRA适配器。

    arXiv:2612.46216v1 Announce Type: new  Abstract: Structured diagrams such as UML sequence diagrams are a key medium for representing process logic in technical and telecom documentation, with diagram retrieval from large corpora a recurring industrial task. Modern multi-vector vision-language retrievers achieve strong performance on document benchmarks but exhibit a specific failure on sequence diagrams: they are dominated by node-label text and nearly blind to edge topology. We address this with StructSeqEmbed by a custom fine tuning of different embedding models. The method combines three components: (1) training families where anchor diagrams are paired with structurally perturbed variants under graph-edit-distance control, with hard-negative sampling to maintain informative contrast; (2) a three-term objective combining cross-modal alignment, intra-family contrastive loss, and a floor hinge preventing family collapse; and (3) two independent LoRA adapters on the language model and 
    
[^101]: U3M：面向多模态语义分割的无偏多尺度模态融合模型

    U3M: Unbiased Multiscale Modal Fusion Model for Multimodal Semantic Segmentation

    [https://arxiv.org/abs/2612.46215](https://arxiv.org/abs/2612.46215)

    提出了U3M模型，通过无偏的多模态数据整合与多尺度特征融合，消除了传统模型对特定模态的固有偏差，提升了多模态语义分割在不同场景下的适应性和性能。

    

    多模态语义分割是交通系统的一个关键组成部分，通过利用来自各种来源的丰富信息，通常优于单模态方法。当前模型经常采用特定模态的框架，这些框架固有地偏向某些模态。尽管这些偏差在特定情况下可能是有利的，但它们通常限制了模型在不同多模态环境中的适应性，从而可能损害性能。为了解决这个问题，我们利用模型自身的固有能力来发现多模态融合中的最优平衡，并提出了U3M：一种面向多模态语义分割的无偏多尺度模态融合模型。具体而言，该方法涉及多模态视觉数据的无偏整合。此外，我们采用多尺度的特征融合以确保有效的融合效果。

    arXiv:2612.46215v1 Announce Type: cross  Abstract: Multimodal Semantic Segmentation is a pivotal component of the transportation system and typically surpasses unimodal methods by utilizing rich information sets from various sources. Current models frequently adopt modality-specific frameworks that are inherently biased toward certain modalities. Although these biases might be advantageous in specific situations, they generally limit the adaptability of the models across different multimodal contexts, thereby potentially impairing performance. To address this issue, we leverage the inherent capabilities of the model itself to discover the optimal equilibrium in multimodal fusion and introduce U3M: An \underline{U}nbiased \underline{M}ultiscale \underline{M}odal Fusion \underline{M}odel for Multimodal Semantic Segmentation. Specifically, this method involves an unbiased integration of multimodal visual data. Additionally, we employ feature fusion at multiple scales to ensure the effecti
    
[^102]: OR-Talk：基于选择性外观迁移的遮挡鲁棒唇形同步

    OR-Talk: Occlusion-Robust Lip Synchronization via Selective Appearance Transport

    [https://arxiv.org/abs/2612.46199](https://arxiv.org/abs/2612.46199)

    OR-Talk将遮挡物恢复建模为外观迁移问题，通过遮挡自适应迁移机制在保持遮挡物外观的同时实现音频驱动的唇形同步，显著提升了遮挡场景下的鲁棒性。

    

    音频驱动的唇形同步是根据目标语音信号修改嘴部运动，同时保持人物身份和头部姿态。在面部存在遮挡的情况下，现有方法常常会使前景遮挡物失真或将其移除，因为保持遮挡物外观与音频驱动的嘴形控制存在冲突。我们提出OR-Talk，将遮挡物恢复问题构建为一个外观迁移问题。基于这一公式化设计，我们引入遮挡自适应迁移，选择性地将遮挡物重建所需的外观线索从身份特征传递到解码器。为了避免在此过程中泄露嘴部信息，我们构建了头部姿态匹配但嘴形不同的成对身份条件。这一设计在保持遮挡物外观的同时，确保嘴形仍由输入音频控制。实验表明，该方法在标准基准上取得了有竞争力的性能，并显著提升了鲁棒性。

    arXiv:2612.46199v1 Announce Type: cross  Abstract: Audio-driven lip synchronization modifies mouth motion according to a target speech signal while preserving identity and head pose. Under facial occlusion, existing methods often distort or remove foreground occluders, since preserving occluder appearance conflicts with audio-driven control of mouth shape. We propose OR-Talk, which formulates occluder recovery as an appearance transport problem. Based on this formulation, we introduce Occlusion Adaptive Transport (OAT) to selectively transfer the appearance cues needed for occluder reconstruction from the identity features to the decoder. To avoid leaking mouth information during this process, we construct paired identity conditions with matched head poses but different mouth shapes. This design preserves occluder appearance while keeping the mouth shape controlled by the input audio. Experiments show competitive performance on standard benchmarks and substantially improved robustness 
    
[^103]: BFPS：一种面向线性注意力的双向折叠前缀扫描上下文并行方法

    BFPS: A Bidirectional Folded Prefix Scan Context Parallelism for Linear Attention

    [https://arxiv.org/abs/2612.46190](https://arxiv.org/abs/2612.46190)

    提出BFPS三阶段上下文并行策略，以对数级通信深度、常数级临时存储和计算通信重叠，在锯齿形分区与非对角转换下高效恢复线性注意力的边界状态，从而将线性注意力扩展到长上下文。

    

    上下文并行使线性注意力能够扩展至长上下文，而混合模型采用锯齿形分区来平衡因果注意力的工作负载。然而，在非对角转换下跨非连续数据块恢复边界状态仍具挑战性，会带来高昂的通信与存储开销。本文提出双向折叠前缀扫描（BFPS），一种支持锯齿形分区和非对角转换的高效三阶段上下文并行策略。首先，相邻设备交换仿射摘要，将数据块折叠为连续的双块区间；其次，奇数和偶数设备域并发地对其各自序列半区执行前缀扫描；第三，BFPS在一轮内分发前缀以恢复边界状态。该设计实现了对数级通信深度与每设备传输量，且仅需常数级临时存储，并通过头组流水线实现计算与通信的重叠。

    arXiv:2612.46190v1 Announce Type: new  Abstract: Context parallelism (CP) scales linear attention to long contexts, and hybrid models adopt zigzag partitioning to balance causal attention workloads. However, recovering boundary states across non-contiguous chunks under non-diagonal transitions remains challenging, incurring high communication and storage costs. In this paper, we propose Bidirectional Folded Prefix Scan (BFPS), an efficient three-stage CP strategy supporting zigzag partitioning and non-diagonal transitions. First, adjacent devices exchange affine summaries to fold chunks into contiguous two-chunk intervals. Second, odd and even device domains concurrently run prefix scans over their sequence halves. Third, BFPS distributes the prefixes in one round for boundary-state recovery. This design achieves logarithmic communication depth and per-device transfer volume with constant temporary storage, while overlapping computation and communication via head-group pipelining. On 2
    
[^104]: 基于对比损失的打击乐训练音色均匀性可视化

    Timbre Uniformity Visualization for Percussion Training Using Contrastive Loss

    [https://arxiv.org/abs/2612.46181](https://arxiv.org/abs/2612.46181)

    本研究提出一种基于对比损失的卷积神经网络模型，将打击乐演奏中的音色均匀性可视化，反映人对气导声的感知，并可用于区分高水平演奏者与初学者的音色均匀性差异。

    

    本研究探讨了打击乐基础技术中演奏均匀音色的技巧。已有一些系统针对响度、节奏和演奏姿态偏差进行处理以辅助练习。相比之下，本研究聚焦于音色，并通过可视化方式表达其均匀性。我们提出了一种基于卷积神经网络、采用对比损失的模型，该模型反映了人对空气传导声音的感知，并讨论了高水平演奏者与初学者之间音色均匀性的差异。

    arXiv:2612.46181v1 Announce Type: cross  Abstract: This study examines the technique of playing uniform sound in percussion fundamental techniques. Some systems have dealt with loudness, rhythm, and playing form deviations to support practice. By contrast, this study focuses on timbre and expresses its uniformity through visualization. We propose a convolutional neural networks-based model using a contrastive loss, which reflects the human perception of air-conducted sound and discuss the difference in timbre uniformity between advanced players and beginners.
    
[^105]: 从权重共享到电路复用：在循环Transformer中实现静默串行计算

    From Weight Sharing to Circuit Reuse: Enabling Silent Serial Computation in Looped Transformers

    [https://arxiv.org/abs/2612.46180](https://arxiv.org/abs/2612.46180)

    该研究将单次前向传播的串行计算分解为单次执行、传递与重复执行，发现困难算术的重复执行能力在现有模型中普遍停滞，并提出利用循环Transformer的权重共享实现电路复用，从而支持“静默”串行计算。

    

    为什么没有思维链的语言模型能够独立解决困难的算术问题，却在串行组合时停滞不前？先前的工作将这种“反转阻塞”归因于精确算术电路集中在靠近输出层的区域。通过对37个模型和143个算子的分析，我们将单次前向传播中的串行计算分解为：单次执行（独立求解一个算子）、传递（将结果向下游传递）和重复执行（在一次传播中反复调用同一算子而不进行代数合并）。单次执行随模型规模扩展，传递跟随残差架构，而困难算术的重复执行却在规模扩大和后训练中均停滞不前。少数闭源前沿模型打破了这一瓶颈，在其已能单步掌握的困难算术上，静默重复执行和多步深度获得了显著提升。在不假设闭源模型内部机制的前提下，这提出了一个机制性问题。循环Transformer应用共享权重……（原文摘要在此处截断）

    arXiv:2612.46180v1 Announce Type: new  Abstract: Why can language models without chain of thought (CoT) solve difficult arithmetic in isolation yet stall when composing it serially? Prior work attributed this reversal blocking to exact arithmetic circuits concentrating near output layers. Across 37 models and 143 operators, we decompose single-forward-pass serial computation into single execution (solving an operator alone), transfer (passing its result downstream), and re-execution (invoking the same operator repeatedly in one pass without algebraic merging). Single execution scales with size and transfer tracks residual architecture, whereas hard-arithmetic re-execution stagnates across scale and post-training. A few closed frontier models break this plateau with sharp gains in silent re-execution and multi-step depth on hard arithmetic they already master in one step.   Without presuming closed-model internals, this poses a mechanistic question. Looped Transformers apply shared weig
    
[^106]: 基于定量归因分析的可解释血液系统恶性肿瘤多分类

    Explainable Multiclass Classification of Hematological Malignancies with Quantitative Attribution Analysis

    [https://arxiv.org/abs/2612.46177](https://arxiv.org/abs/2612.46177)

    该研究提出了一个结合定量归因分析的集成深度学习框架，实现了对七类血液系统恶性肿瘤（包括白血病、淋巴瘤、多发性骨髓瘤和健康血细胞）的可解释多分类，其中ResNet-50在三种评估架构中表现最佳。

    

    血液系统恶性肿瘤的显微镜下分类依赖于对独特细胞和组织形态特征的识别。尽管深度学习已推动了自动化血液学图像分类的发展，但不同恶性肿瘤的形态复杂性以及模型预测的可解释性仍是重要的挑战。本研究提出了一个集成深度学习框架，用于血液系统恶性肿瘤的多分类以及模型解释的定量评估。研究将来自五个公开数据集的32,715张显微镜图像组成的数据集划分为七个类别，涵盖白血病、淋巴瘤、多发性骨髓瘤和健康血细胞。三个预训练卷积神经网络——GoogLeNet、ResNet-50和EfficientNet-B0——通过分层三折交叉验证及后续的留出集测试进行了评估。在三种架构中，ResNet-50取得了...

    arXiv:2612.46177v1 Announce Type: cross  Abstract: Microscopic classification of hematological malignancies relies on the identification of distinctive cellular and tissue morphological features. Although deep learning has advanced automated hematological image classification, the morphological complexity of different malignancies and the interpretability of model predictions remain important challenges. This study presents an integrated deep learning framework for multiclass classification of hematological malignancies and quantitative assessment of model explanations. A dataset comprising 32,715 microscopic images from five public collections was organized into seven categories encompassing leukemia, lymphoma, multiple myeloma, and healthy blood cells. Three pretrained convolutional neural networks, GoogLeNet, ResNet-50, and EfficientNet-B0, were evaluated through stratified three-fold cross-validation followed by held-out testing. Among the three architectures, ResNet-50 achieved th
    
[^107]: 扩散语言模型可用较低保真度的重放实现同样好的对齐：来自偏好梯度与策略回报的证据

    Diffusion Language Models Can Align as Well with Less Faithful Replay: Evidence from Preference Gradients and Policy Returns

    [https://arxiv.org/abs/2612.46174](https://arxiv.org/abs/2612.46174)

    该论文提出SafeDLM强化学习框架，证明扩散语言模型在保真度较低的单阶段重放下即可实现与八阶段重放相当的对齐效果，因为单阶段重放保留了完整的偏好对比、在各位置间具有最强一致性且早期回报最高。

    

    策略梯度方法会在动作被执行时所处的状态下对其进行打分。更忠实地重构这些状态能否改善对齐效果？扩散语言模型可以在写出拒绝回复的开头之前先写出其结尾。展示结尾有助于预测开头，但也可能泄露奖励本应教会模型做出的那个关键决策。我们通过SafeDLM研究这一矛盾——这是一个奖励有用帮助、惩罚有害行为的强化学习框架。在单阶段重放中，模型在初始画布上对每个生成的词进行评分，这在每个位置上都保留了完整的偏好对比。对于一个二元决策，我们展示了多个词如何强化同一选择并更快地提升期望回报。在LLaDA和Dream模型上，八个阶段最能复现 rollout 梯度，而单阶段在各位置之间产生了最强的一致性和最高的早期回报。在更新401-500期间，单阶段与八阶段在LLaDA上产生了相近的平均回报。

    arXiv:2612.46174v1 Announce Type: new  Abstract: Policy gradient methods score each action in the state in which it was taken. Does reconstructing these states more faithfully improve alignment? A diffusion language model can write the end of a refusal before its opening. Showing the ending helps predict the opening, but can give away the very decision the reward should teach. We study this tension with SafeDLM, a reinforcement learning framework that rewards useful assistance and penalizes harm. In one-stage replay, the model scores every generated word on the initial canvas. This preserves the full preference contrast at each position. For a binary decision, we show how several words can reinforce the same choice and raise expected return more quickly. On LLaDA and Dream, eight stages best reproduce the rollout gradient. One stage yields the strongest agreement across positions and the highest early return. Over updates 401-500, one and eight stages yield similar mean returns on LLaD
    
[^108]: 基于红外眼底图像的黄斑厚度测量与累及中心型糖尿病性黄斑水肿检测：公开数据上OCT监督方法的受控基准测试

    Macular Thickness and Centre-Involving Diabetic Macular Edema from Infrared Fundus Images: A Controlled Benchmark of OCT-Supervised Methods on Public Data

    [https://arxiv.org/abs/2612.46172](https://arxiv.org/abs/2612.46172)

    该论文在公开OLIVES数据上建立了受控基准，证明以OCT自动提取并精化的厚度图为监督训练的红外眼底图像模型，可有效估计黄斑中心亚区厚度并检测累及中心型糖尿病性黄斑水肿，并在外部FairVision队列上验证了泛化能力。

    

    背景：糖尿病性黄斑水肿（DME）以光学相干断层扫描（OCT）上视网膜增厚为定义特征。Spectralis设备在每次OCT扫描时都会同步记录一幅近红外（IR）眼底图像，这使得能够衡量IR图像所携带的厚度信息量。方法：研究在公开的OLIVES数据集（87名患者，3,038次眼就诊，其中759次具有临床中心亚区厚度CST标注）上构建了受控基准。从配对的OCT体数据中自动提取厚度图，并精化至二级阅片者的边界精度，作为训练目标；三种已发表的方法在相同协议和相同的患者级数据划分下进行训练。由于两个源试验的患病率差异很大，比较基于试验内结果。所有模型还在一个未见过的外部队列（FairVision，2,775对扫描激光与OCT图像）上进行了一次评分。结果：十五个U-Net网络的平均达到了试验（摘要至此截断）

    arXiv:2612.46172v1 Announce Type: cross  Abstract: Background: Diabetic macular edema (DME) is defined by retinal thickening on optical coherence tomography (OCT). Spectralis devices record a near-infrared (IR) fundus image with every OCT scan, which allows measuring how much thickness information the IR image carries. Methods: A controlled benchmark was built on public OLIVES data (87 patients, 3,038 eye-visits, 759 with clinical central subfield thickness, CST). Thickness maps extracted automatically from the paired OCT volumes, refined to second-grader boundary accuracy, served as training targets, and three published methods were trained under the same protocol on the same patient-level folds. Because the two source trials differ strongly in prevalence, the comparison is based on within-trial results. All models were also scored once on an unseen external cohort (FairVision, 2,775 paired scanning-laser and OCT images). Results: An average of fifteen U-Net networks reached a trial-s
    
[^109]: 一Token双雕：Minecraft中统一世界建模与策略学习的共享表示

    Two Birds, One Token: A Shared Representation for Unified World Modeling and Policy Learning in Minecraft

    [https://arxiv.org/abs/2612.46165](https://arxiv.org/abs/2612.46165)

    提出一种共享离散token表示，通过动作条件化特征调制将视觉观测与控制统一编码，并结合卷积与Q-Former压缩表示，从而在Minecraft中实现高效统一的的世界建模与策略学习。

    

    Minecraft游戏智能体必须理解自身动作如何改变场景，并以低延迟作出响应。离散自回归世界模型为预测这些变化提供了一种途径，但过长的token序列限制了生成效率，而且图像段与动作段的分离结构使得跨帧并行解码变得复杂。为应对这些挑战，我们提出了一个新颖的框架，用共享的离散token同时表示视觉观测与控制信息。该模型构建在预训练的视觉tokenizer之上，采用动作条件化的特征调制来缩放和平移隐藏的图像特征通道，在量化之前即融入动作信息。这样一来，帧图像及其对应的控制信息都可以从同一组token中恢复。为了压缩这种表示，我们首先训练一个卷积分支，将局部特征聚合为更小且规则的空网格；随后冻结该分支，再训练一个Q-Former分支来预测残差。

    arXiv:2612.46165v1 Announce Type: cross  Abstract: Minecraft game agents must understand how their actions change the scene and respond with low latency. Discrete autoregressive world models offer a way to predict these changes, but long token sequences limit generation efficiency, and separate image and action segments complicate parallel decoding across frames. To address these challenges, we propose a novel framework that represents visual observations and controls with shared discrete tokens. Built on a pretrained visual tokenizer, our model uses action-conditioned feature modulation to scale and shift hidden image-feature channels, incorporating action information before quantization. Both the frame and its associated controls can then be recovered from the same tokens. To compress this representation, we first train a convolutional branch that aggregates local features into a smaller, regular spatial grid. We then freeze this branch and train a Q-Former branch to predict a residu
    
[^110]: TydFlow 1.0：用于通用时间序列预测的符号等变多分辨率因果状态模型与非参数序列记忆

    TydFlow 1.0: Sign-Equivariant Multi-Resolution Causal State Models with Non-Parametric Series Memory for Universal Time-Series Forecasting

    [https://arxiv.org/abs/2612.46161](https://arxiv.org/abs/2612.46161)

    TydFlow 1.0 将符号等变、分位数有序、多分辨率读取和可复制的非参数序列记忆直接内置到一个因果 Transformer 中，并在 356 亿公开观测数据上预训练出四个规模（18.9M–315.7M 参数）的通用时间序列预测模型。

    

    镜像序列理应得到镜像的预测，分位数绝不能交叉，合适的时间分辨率因序列而异，而长周期往往通过复制它来进行最佳预测。通用序列模型必须从数据中学习这些事实，而 TydFlow 1.0 将它们直接构建到一个因果 Transformer 中。每个隐藏状态都包含一个偶数半部分和一个奇数半部分，这使得预测对符号变化精确等变，且其分位数在结构上天然有序。一组权重以 8、16 和 32 步的补丁读取历史，将未来视为缺失的补丁，并根据各自预测区间的宽度融合这三种读取结果。一个无参数的因果记忆将更早的周期和日历对应项作为输出层可以复制的值提供出来。我们在 356 亿个公开观测数据上预训练了四个规模的模型（参数量从 1890 万到 3.157 亿），且不使用随机生成的序列、教师模型或网络集成。在 97 个共同……（原文摘要在此处截断）

    arXiv:2612.46161v1 Announce Type: cross  Abstract: A mirrored series deserves the mirrored forecast, quantiles must not cross, the right temporal resolution differs from series to series, and a long cycle is often best predicted by copying it. General sequence models have to learn these facts from data. TydFlow 1.0 builds them into one causal transformer. Every hidden state has an even and an odd half, which makes the forecast exactly equivariant to a change of sign and its quantiles ordered by construction. One set of weights reads the history in patches of 8, 16 and 32 steps, treats the future as missing patches, and fuses the three readings by the width of their own prediction bands. A causal memory without parameters offers earlier cycles and calendar partners as values that the output layer can copy. We pretrain four sizes from 18.9M to 315.7M parameters on 35.6 billion public observations, without randomly generated series, a teacher model or an ensemble of networks. On the 97 co
    
[^111]: VISPO：面向可靠多模态推理的验证状态感知策略优化

    VISPO: Verification-State-Aware Policy Optimization for Reliable Multimodal Reasoning

    [https://arxiv.org/abs/2612.46157](https://arxiv.org/abs/2612.46157)

    VISPO提出一种验证状态感知的策略优化方法，通过训练智能体验证器进行基于证据的步骤级验证，并引入区域级优势重分配实现状态感知的信用分配，从而提升多模态语言模型推理的可靠性并抑制幻觉传播。

    

    基于可验证奖励的强化学习对于增强多模态语言模型的复杂推理能力至关重要。然而，现有范式主要依赖结果监督，对中间推理过程提供的引导稀疏，且缺乏可靠的验证信号来缓解幻觉传播。为解决这些局限，我们提出了VISPO（验证状态感知策略优化），该方法训练一个智能体验证器，通过工具交互获取证据，在支持、不足和矛盾三种状态下执行基于证据的验证，并生成验证解释。此外，VISPO引入区域级优势重分配，实现状态感知的信用分配并缓解信用错位问题。我们构建了一个双智能体流水线，用于挖掘困难样本、使用工具验证推理步骤并过滤轨迹，以生成用于步骤级验证器训练的FGMV数据集。

    arXiv:2612.46157v1 Announce Type: new  Abstract: Reinforcement learning with verifiable rewards is crucial for enhancing the complex reasoning capabilities of multimodal language models. However, existing paradigms primarily rely on outcome supervision, providing sparse guidance for intermediate reasoning and lacking reliable verification signals to mitigate hallucination propagation. To address these limitations, we propose VISPO, Verification-State-Aware Policy Optimization, which trains an agentic verifier to acquire evidence through tool interactions, perform evidence-grounded verification across support, insufficient, and contradict states, and generate verification explanations. Moreover, VISPO introduces region-level advantage redistribution to enable state-aware credit assignment and alleviate credit misalignment. We construct a dual-agent pipeline that mines hard examples, verifies reasoning steps with tools, and filters trajectories to produce FGMV for step-level verifier sup
    
[^112]: Lightning Vision：通过在线策略蒸馏迈向推理型视觉语言模型准确率-效率前沿的路线图

    Lightning Vision: A Roadmap to the Accuracy-Efficiency Frontier of Reasoning Vision-Language Models through On-Policy Distillation

    [https://arxiv.org/abs/2612.46155](https://arxiv.org/abs/2612.46155)

    该论文提出了基于在线策略蒸馏提升推理型视觉语言模型准确率与效率的路线图，发现捕捉视觉理解差异的监督信号才能有效提升准确率，且视觉推理比纯文本推理更可压缩、其准确率信号集中在轨迹开头，为构建准确高效的视觉推理模型提供了系统指导。

    

    推理型视觉语言模型（VLM）能够生成长篇推理轨迹，却仍然会误解图像内容。我们构建了一个通过在线策略蒸馏来提升其准确率与效率的路线图，并在匹配的训练条件下比较了候选监督信号及其组合。首先，准确率的提升得益于能够捕捉视觉理解差异的监督信号，而训练前后模型对主要反映的是文本推理的变化，往往无法提升视觉表现。其次，视觉推理包含对不确定图像内容的反复检查，比纯文本推理更可压缩，在相同的简洁指令训练方案下准确率损失更小。第三，与文本方案不同，视觉准确率信号集中在轨迹的开头部分（即模型读取图像之处），而效率信号则分布得更为均匀。联合训练……

    arXiv:2612.46155v1 Announce Type: cross  Abstract: Reasoning vision-language models (VLMs) can generate long reasoning traces while still misinterpreting image content. We build a roadmap for improving their accuracy and efficiency with on-policy distillation (OPD), comparing candidate supervision signals and their combination under matched training. First, accuracy benefits from supervision that captures differences in visual understanding, whereas pairs of models before and after post-training mostly reflect changes in textual reasoning and often fail to improve visual performance. Second, visual reasoning contains repeated checks of uncertain image content and is more compressible than text-only reasoning, with smaller accuracy losses under the same concise-instruction training recipe. Third, unlike in the text recipe, the visual accuracy signal concentrates in the opening of the trace, where the model reads the image, while the efficiency signal is spread more evenly. Joint trainin
    
[^113]: 不要跨越边界：面向测试时自适应的类内白化方法

    Do Not Cross the Boundary: Within-Class Whitening for Test-Time Adaptation

    [https://arxiv.org/abs/2612.46136](https://arxiv.org/abs/2612.46136)

    提出即插即用的类内白化（WCW）测试时自适应方法，通过用类平均类内协方差对倒数第二层特征进行白化（无需反向传播或预计算源域统计量），使类内协方差各向同性，从而防止样本跨越决策边界而被误分类。

    

    测试时自适应（TTA）在域偏移条件下仅利用无标签的测试数据对已部署模型进行重新校准，近年来相关方法已显著提升了此类模型的鲁棒性。然而，大多数现有TTA方法仅调整类无关的统计量，忽视了每个类别内部特征分布的畸变。具体而言，域偏移会拉长每个类别的协方差，但现有TTA方法即使在自适应之后仍使其保持拉长状态，这可能导致部分样本跨越决策边界而持续被错误分类。为缓解这一问题，我们提出类内白化（WCW），这是一种即插即用方法，利用类平均的类内协方差对倒数第二层特征进行白化，无需反向传播，也无需预先计算的源域统计量。我们分析了仿射特征变换族，设计WCW使类平均类内协方差各向同性，并验证了它能够降低样本（跨越决策边界的）概率……

    arXiv:2612.46136v1 Announce Type: cross  Abstract: Test-time adaptation (TTA) recalibrates a deployed model under domain shift using only unlabeled test data, and recent methods have substantially improved the robustness of such models. However, most existing TTA methods adjust only class-agnostic statistics and overlook the distortion of the feature distribution within each class. Concretely, domain shift elongates the covariance of each class, but existing TTA methods leave it elongated even after adaptation, which can cause some samples to cross the decision boundary and thus remain misclassified. To mitigate this, we propose Within-Class Whitening (WCW), a plug-in method that whitens the penultimate features with the class-averaged within-class covariance, without backpropagation or pre-computed source statistics. We analyze the family of affine feature transformations, design WCW to make the class-averaged within-class covariance isotropic, and verify that it decreases the probabi
    
[^114]: 冻结还是适配？MedSAM与小型U-Net在未见数据集上的视网膜血管分割

    Frozen or Adapted? MedSAM and a Small U-Net for Retinal Vessel Segmentation on Unseen Datasets

    [https://arxiv.org/abs/2612.46131](https://arxiv.org/abs/2612.46131)

    本研究通过预先注册的对照实验证明，在未见过的视网膜血管数据集上，冻结或LoRA微调的MedSAM在clDice指标上优于小型U-Net，但仅用图像输入的U-Net仍具竞争力，同时揭示了图像缩放会破坏HRF数据集标注的问题。

    

    诸如MedSAM之类的医学基础模型常被适配到视网膜血管分割任务中，但尚不清楚它们何时能胜过一个小型卷积网络。我们在一个数据集（FIVES）上训练了三种模型：编码器冻结的MedSAM、编码器采用低秩（LoRA）更新的MedSAM，以及一个440万参数的U-Net，共使用32,000个图像切片，每种方法各用三个随机种子。我们在DRIVE、STARE、CHASE_DB1和HRF数据集上对它们进行未经适配的直接测试。在打开HRF数据之前，两项主要比较和所有设置均已固定。在HRF（45张图像）上，LoRA MedSAM的clDice高于接收图像和血管性图的U-Net（差异为0.039，95%置信区间为0.035至0.042）。冻结的MedSAM在clDice上略高于该U-Net（0.005，0.003至0.008），但Dice较低。随后我们发现图像缩放破坏了HRF的标注；针对全尺寸标注进行评分仍得到相同结论。仅使用图像的U-Net比使用血管性图的U-Net更强，其clDice与（原文摘要在此处截断）差距在0.003以内。

    arXiv:2612.46131v1 Announce Type: cross  Abstract: Medical foundation models such as MedSAM are often adapted to retinal vessels, but it is unclear when they beat a small convolutional network. We trained MedSAM with a frozen encoder, MedSAM with low-rank (LoRA) encoder updates, and a 4.4-million-parameter U-Net on one dataset (FIVES), with 32,000 image tiles and three seeds each. We tested them without adaptation on DRIVE, STARE, CHASE_DB1 and HRF. The two main comparisons and all settings were fixed before HRF was opened. On HRF (45 images), LoRA MedSAM had a higher clDice than the U-Net that received the image and a vesselness map (difference 0.039, 95% CI 0.035 to 0.042). Frozen MedSAM was slightly higher in clDice than this U-Net (0.005, 0.003 to 0.008), but lower in Dice. We then found that resizing had broken the HRF labels. Scoring against the full-size labels gave the same conclusions. An image-only U-Net was stronger than the U-Net with the map. It came within 0.003 clDice of
    
[^115]: 谁是“你”？语境干预揭示了语言模型自我报告的什么

    Who Is "You"? What Context Interventions Reveal About Language Model Self-Reports

    [https://arxiv.org/abs/2612.46129](https://arxiv.org/abs/2612.46129)

    该研究通过对五个开放权重语言模型的预注册实验发现，模型的自我报告对对话上下文和问题措辞的微小变化高度敏感（表现为“指称漂移”和“格式延续”两种效应），且总体分数会掩盖大量标签层面的不稳定，表明此类自述更多反映习得的对话策略而非稳定的内在状态。

    

    当一个语言模型报告某种感受时，它的回答在多大程度上取决于它所描述的状态，又在多大程度上取决于它习得的对话策略？在针对五个开放权重模型的预注册实验中，我们改变对话上下文和问题措辞，并使用经过人类标签验证的评判模型对自由文本回答进行分类。我们识别出两种失败模式：在一段普通对话之后，模型开始将关于“你”的问题解读为关于一般人的问题（指称漂移，referent drift）；而重新调整先前要求简短回答的请求的位置，则可能将否定回答变为肯定回答（格式延续，format carry-over）。这两种效应在新对话中以及关于普通能力的问题上均可复现。总体分数掩盖了显著的反应不稳定性：Llama 的主张分数变化不足一分，而至少 28% 的配对标签却发生了改变。我们界定了在固定目标下必须持续存在的最小偏移，并确定了……（原文在此处截断）

    arXiv:2612.46129v1 Announce Type: cross  Abstract: When a language model reports a feeling, how much does its answer depend on the state it describes, and how much on its learned conversational policy? In preregistered experiments on five open-weight models, we vary conversational context and question wording, classifying free-text responses using a judge validated against human labels. We identify two failure modes: after an ordinary conversation, models begin interpreting questions about "you" as questions about people in general (referent drift), while repositioning an earlier request for short answers can turn a denial into an affirmation (format carry-over). Both effects replicate on new conversations and on questions about ordinary capabilities. Aggregate scores conceal substantial response instability: Llama's claim score changes by less than one point while at least 28% of paired labels change. We bound the minimum shift that must persist at a fixed target and establish when co
    
[^116]: 流畅创意写作中原创性的零样本评估

    Zero-Shot Evaluation of Originality in Fluent Creative Writing

    [https://arxiv.org/abs/2612.46127](https://arxiv.org/abs/2612.46127)

    提出零样本指标CRS，通过反转RLHF奖励模型的评分信号并在提示特定参考组内重新缩放，实现大规模创意写作原创性的自动评估，且与专家判断正相关。

    

    在大规模上评估创意写作仍然十分困难，因为创造力依赖于具体情境，通常需要专家判断。我们提出了惯例反转分数（Conventionality-Reversed Score, CRS），这是一种用于在流畅且连贯的创意写作中识别原创性的零样本指标。CRS 将现成的 RLHF 奖励模型重新用作原创性信号：由于此类模型被训练为偏好安全、有帮助且符合事实的回答，较低的奖励分数可能表明文本偏离了常规写作模式。CRS 对奖励模型的取反输出进行集成，并在针对特定提示的参考组内进行重新缩放，使每篇文本能够相对于同一提示的其他合理回答进行评估。在创意写作任务上的实验表明，CRS 与专家对原创性的判断呈正相关。这些发现表明，反向的奖励模型信号可以在无需任务特定训练的情况下，支持对原创性写作的可扩展评估。

    arXiv:2612.46127v1 Announce Type: cross  Abstract: Evaluating creative writing at scale remains difficult because creativity is context-dependent and usually requires expert judgement. We propose Conventionality-Reversed Score (CRS), a zero-shot metric for identifying originality in fluent and coherent creative writing. CRS repurposes off-the-shelf RLHF reward models as signals of originality: because such models are trained to prefer safe, helpful, and factual responses, lower reward scores may indicate departures from conventional writing patterns. CRS ensembles negated reward-model outputs and rescales them within prompt-specific reference groups, allowing each text to be evaluated relative to other plausible responses to the same prompt. Experiments on creative writing tasks show that CRS is positively associated with expert judgements of originality. These findings suggest that inverse reward-model signals can support scalable evaluation of original writing without task-specific t
    
[^117]: LumiField：让视频光照如CG般自由——基于表面对齐辐照度场的视频重光照

    LumiField: Light Videos Like CG - Video Relighting with Surface-Aligned Irradiance Fields

    [https://arxiv.org/abs/2612.46125](https://arxiv.org/abs/2612.46125)

    LumiField通过将目标光照表示为表面对齐的单位反照率辐照度场，并经光照条件适配器编码为特征残差注入冻结的视频扩散Transformer，实现了对实拍视频进行类似CG的自由重光照编辑。

    

    CG光照技术提供了对光源位置、颜色、强度和构图的显式控制。要将这种自由度引入实拍视频，需要一个能够传达编辑后光照如何与场景几何交互的条件，同时保留视频的外观与运动。我们提出了LumiField，一个建立在表面响应条件化与解耦优化之上的视频重光照框架。其统一的Light层将目标光照表示为单位反照率朗伯表面的出射漫反射辐亮度 $E/\pi$，使空间衰减、颜色和可见性能独立于表面反射率而被显式表达。一个独立监督的构建塔从场景几何和目标光照参数预测该响应，并通过查询跨帧场景记忆来获取依赖于几何的光照信息。随后，一个光照条件适配器将该场编码为空间对齐的特征残差，注入冻结的视频扩散Transformer，同时一条源视频路径……（摘要在此处截断）

    arXiv:2612.46125v1 Announce Type: cross  Abstract: CG lighting offers explicit control over light position, color, intensity, and composition. Bringing this freedom to captured videos requires a condition that conveys how edited lights interact with scene geometry while preserving appearance and motion. We present LumiField, a video relighting framework built on surface-response conditioning and decoupled optimization. Its unified Light layer represents target illumination as the outgoing diffuse radiance $E/\pi$ of unit-albedo Lambertian surfaces, making spatial attenuation, color, and visibility explicit independently of surface reflectance. An independently supervised construction tower predicts this response from scene geometry and target light parameters, querying cross-frame scene memory for geometry-dependent illumination. A light condition adapter then encodes the field into spatially aligned feature residuals for a frozen video diffusion transformer, while a source-video path 
    
[^118]: 可靠最短路径的在线学习：一种组合多臂老虎机方法

    Online Learning of Reliable Shortest Paths: A Combinatorial Bandit Approach

    [https://arxiv.org/abs/2612.46123](https://arxiv.org/abs/2612.46123)

    该论文提出了一种基于组合多臂老虎机的方法，通过线性组合均值与标准差的风险感知目标来在线学习可靠最短路径，并证明该目标是条件风险价值（CVaR）的原则性替代。

    

    多臂老虎机（MAB）算法已被广泛用于以在线方式求解参数未知的组合优化问题，其中包括经典的最短路径问题。然而，许多现实世界的应用，如交通导航、数据包路由和供应链物流，不仅需要最小化期望路径成本，还需要考虑边成本的变异性以确保可靠的性能。在本文中，我们研究了在风险感知目标下可靠最短路径的在线学习问题，该目标将路径的均值和标准差（M-SD）线性组合。我们证明了M-SD是条件风险价值（CVaR）的一个有原则的替代指标——在高斯路径成本假设下精确等价，一般情况下则作为无分布假设的上界。我们用路径方差中不可分散的部分来刻画名义路由与可靠路由之间的可靠性差距。我们提出了一个下置信界...

    arXiv:2612.46123v1 Announce Type: cross  Abstract: Multi-armed bandit (MAB) algorithms have been widely adopted for solving combinatorial optimization problems with unknown parameters in an online manner, including the classical shortest path problem. However, many real-world applications, such as transportation navigation, packet routing, and supply chain logistics, require not only minimizing the expected path cost but also accounting for variability in edge costs to ensure reliable performance. In this paper, we study the online learning of reliable shortest paths under a risk-aware objective that linearly combines the path mean and standard deviation (M-SD). We show that M-SD is a principled surrogate for Conditional Value-at-Risk (CVaR), exactly under Gaussian path costs and as a distribution-free upper bound in general. We characterize the reliability gap between nominal and reliable routing in terms of the non-diversifiable share of path variance. We propose a Lower Confidence B
    
[^119]: 相同的检查点，相反的结论：评估选择如何塑造后训练中测得的证据使用

    Same Checkpoints, Opposite Conclusions: How Evaluation Choices Shape Measured Evidence Use Across Post-Training

    [https://arxiv.org/abs/2612.46119](https://arxiv.org/abs/2612.46119)

    该研究发现，评估方法的选择（提示格式与生成 token 预算）会彻底改变对后训练是否增强模型沿用段落错误答案这一现象的测量结果，同一组模型检查点在不同评估设置下可以得出截然相反的结论。

    

    后训练是否会使语言模型更倾向于重复段落中的错误答案？我们在两种提示格式和两种生成长度限制下，对 OLMo 2 7B 在 4,798 个 PopQA 条目上进行了测试。在纯文本格式下，当生成限制为 32 个 token 时，从直接偏好优化（DPO）到基于可验证奖励的强化学习（RLVR），仅提及错误候选答案的回复比例上升了 6.04 个百分点；而在 128 个 token 的限制下对相同的续写内容进行评分时，该比例反而下降了 1.40 个百分点。在使用原生对话格式时，两种变化都接近于零。生成 token 预算的影响在两种格式之间相差 7.46 个百分点（95% 置信区间 [6.65, 8.27]）。在使用原生对话格式和 128 个 token 限制时，所有三个经过后训练的检查点在 97%–98% 的条目上都仅提及错误候选答案。即使某个检查点在没有提供段落时仅提及正确答案，人类评估者估计它在提供段落后仍有 89% 的时间仅提及错误候选答案。我们的提示设计主动邀请模型使用段落内容。在 Tülu 3 8B 上，针对每个检查点进行评分……（摘要在此处被截断）

    arXiv:2612.46119v1 Announce Type: cross  Abstract: Does post-training make language models more likely to repeat a false answer from a passage? We tested OLMo~2 7B on 4,798 PopQA items under two prompt formats and two generation limits. With plain text, the share of responses naming only the false candidate rose by 6.04 percentage points from direct preference optimization to reinforcement learning with verifiable rewards at 32 tokens. Scoring the same continuations at 128 tokens yielded a 1.40-point decline. With native chat, both changes were near zero. The budget effects differed by 7.46 points across formats (95\% CI [6.65, 8.27]). With native chat at 128 tokens, all three post-trained checkpoints named only the false candidate on 97--98\% of items. Even when a checkpoint had named only the correct answer without a passage, human raters estimated that it named only the false candidate 89\% of the time. Our prompt invited passage use. On T\"ulu~3 8B, scoring against each checkpoint'
    
[^120]: 结构性忽视至关重要：图对比学习中的过拟合及其缓解

    Structural Neglect Matters: Overfitting and Its Mitigation in Graph Contrastive Learning

    [https://arxiv.org/abs/2612.46091](https://arxiv.org/abs/2612.46091)

    本文揭示了图对比学习中的“对比过拟合”现象——过度优化对比目标会使编码器逐渐丢失图结构信息、降低表示对下游任务的判别能力，并通过理论与实证分析阐明了其内在机制及缓解策略。

    

    图对比学习（GCL）已成为无监督图表示学习的有效框架，通常依赖基于GNN的编码器从节点属性和图结构中捕获有信息量的表示。尽管人们普遍期望优化对比目标能够提升表示对下游任务的判别能力，但我们揭示了一个反直觉的现象：对图对比目标的过度优化反而会降低所学表示的质量。具体而言，随着优化过程的进行，编码器会逐渐丢失结构信息，最终导致所得表示对下游任务的判别能力下降。我们将这一现象称为对比过拟合。通过理论分析和广泛的实证研究，我们进一步识别了对比过拟合背后的机制，并刻画了过度对比优化如何导致这一现象的发生。

    arXiv:2612.46091v1 Announce Type: cross  Abstract: Graph contrastive learning (GCL) has emerged as an effective framework for unsupervised graph representation learning, typically relying on GNN-based encoders to capture informative representations from both node attributes and graph structure. Despite the common expectation that optimizing contrastive objectives improves the discriminability of representations for downstream tasks, we reveal that excessive optimization of the graph contrastive objective can instead degrade the learned representations. Specifically, as optimization proceeds, the encoder progressively loses structural information, ultimately reducing the discriminability of the resulting representations for downstream tasks. We refer to this phenomenon as contrastive overfitting. Through theoretical analysis and extensive empirical investigation, we further identify the mechanism underlying contrastive overfitting and characterize how excessive contrastive optimization 
    
[^121]: 十亿级规模的神经到符号网页内容提取

    Neural-to-Symbolic Web Content Extraction at Billion Scale

    [https://arxiv.org/abs/2612.46084](https://arxiv.org/abs/2612.46084)

    NSR 范式将大语言模型从逐页在线推理转变为离线合成可重用的符号解码器程序，通过页面结构聚类复用和智能体搜索，实现了十亿级网页的高效低成本内容提取。

    

    高效的网页内容提取仍然是网络数据挖掘中的一项基本挑战。尽管大语言模型（LLM）凭借其推理能力实现了卓越的提取质量，但通过逐页推理将其应用于数十亿网页在计算上是不可行的。我们提出神经到符号推理，这是一种将大语言模型从在线推理引擎转变为可重用符号程序的离线合成器的范式。NSR 不再执行昂贵的逐页 LLM 推理，而是将 LLM 的推理能力提炼为紧凑的符号解码器——这是可解释且确定性的程序，能够在 CPU 上以几乎可以忽略的成本高效执行。为了实现可扩展的合成，NSR 首先将网页划分为结构一致的簇，使具有相同布局的页面能够重用同一个解码器；随后引入智能体搜索，让大语言模型自主生成、评估并改进候选符号程序。

    arXiv:2612.46084v1 Announce Type: new  Abstract: Efficient web content extraction remains a fundamental challenge in web data mining. While large language models (LLMs) achieve remarkable extraction quality through their reasoning capabilities, applying them to billions of web pages via per-page inference is computationally prohibitive. We propose Neural-to-Symbolic Reasoning (NSR), a paradigm that shifts LLMs from online inference engines to offline synthesizers of reusable symbolic programs. Instead of performing expensive per-page LLM inference, NSR distills LLM reasoning into compact Symbolic Decoders, interpretable and deterministic programs that execute efficiently on CPUs at negligible cost. To enable scalable synthesis, NSR first partitions web pages into structurally consistent clusters, allowing pages with shared layouts to reuse the same decoder. It then introduces \emph{Agentic Searching}, where LLMs autonomously generate, evaluate, and refine candidate symbolic programs, u
    
[^122]: 基于噪声思考与反思的创意写作方法

    Thinking with Noise and Reflection for Creative Writing

    [https://arxiv.org/abs/2612.46083](https://arxiv.org/abs/2612.46083)

    该论文提出TwN+R推理时框架，通过向注意力嵌入注入保持范数的角度噪声来激发创造性探索，再利用反思模块重写输出，在保留非常规创意的同时兼顾连贯性与可读性，从而提升大语言模型创意写作的原创性。

    

    大语言模型能够生成流畅且连贯的文本，但在开放式的创意写作中，它们往往难以产生令人惊讶且具有原创性的输出。尽管温度采样等解码策略可以增加文本多样性，但由于这些方法仅在输出分布层面起作用，生成的文本通常仍然接近熟悉的模式。我们提出了“噪声思考与反思”框架，这是一种表示层面的推理时框架，通过将受控的内部扰动与基于反思的精炼相结合来鼓励创造性探索。其中，“噪声思考”模块向注意力输出的嵌入中注入角度噪声，在保持其范数不变的同时扰动其方向；随后，“反思”模块对带噪声的响应进行批评和重写，在保留有用的非常规内容的同时提升连贯性和可读性。在两个开源指令微调的大语言模型上的实验表……（摘要原文在此处截断）

    arXiv:2612.46083v1 Announce Type: cross  Abstract: Large language models can generate fluent and coherent text, yet they often struggle to produce surprising and original outputs in open-ended creative writing. Although decoding strategies such as temperature sampling can increase textual diversity, generated text often remains close to familiar patterns because these methods operate only at the output-distribution level. We propose Thinking with Noise and Reflection (TwN+R), a representation-level inference-time framework that encourages creative exploration by combining controlled internal perturbation with reflection-based refinement. The Thinking with Noise module injects angular noise into attention output embeddings, perturbing their directions while preserving their norms. The Reflection module then critiques and rewrites the noisy response to improve coherence and readability while preserving useful unconventional content. Experiments on two open-source instruction-tuned LLMs s
    
[^123]: 大语言模型的中间思考Token是科学误解判断中人类认知努力的弱预测指标

    LLMs' Intermediate Thinking Tokens Are Weak Predictors of Human Cognitive Effort in Scientific Misconception Judgments

    [https://arxiv.org/abs/2612.46075](https://arxiv.org/abs/2612.46075)

    本文通过700个科学误解陈述和七个大语言模型的实验发现，尽管LLM能较准确识别科学误解，其中间思考Token数量与人类反应时间却仅呈弱对应关系，因此难以作为人类认知努力的可扩展代理指标。

    

    科学误解是指直觉上看似合理但实际上不准确的信念，即使在接受正式科学教育之后，这些误解仍可能持续存在。对人类而言，评估涉及这些误解的陈述时，直觉与科学知识之间可能产生冲突，这通常表现为更长的反应时间。我们研究了LLM的中间思考Token数量作为推理努力的可观测信号，在评估相同陈述时是否与人类反应时间相对应。如果存在这种对应关系，思考Token数量便可作为人类认知努力的可扩展代理指标。我们使用涵盖多个科学领域的700个基于误解的陈述以及七个当代大语言模型，考察了分类准确性、思考Token数量与答案正确性之间的关系，以及它们与人类反应时间的对应程度。我们发现，LLM总体上能够有效识别科学误解，但错误的回答并不必然伴随更多的思考Token，且思考Token数量与人类反应时间之间仅呈弱对应关系，表明其作为人类认知努力代理指标的作用有限。

    arXiv:2612.46075v1 Announce Type: new  Abstract: Scientific misconceptions are intuitive but inaccurate beliefs that can persist even after formal science instruction. For humans, evaluating statements involving these misconceptions can involve conflict between intuition and scientific knowledge, often reflected in longer response times. We investigate whether intermediate thinking-token counts, as an observable signal of reasoning effort in LLMs, correspond to human response times when evaluating the same statements. Such correspondence could allow thinking-token counts to serve as a scalable proxy for human cognitive effort. Using 700 misconception-based statements spanning multiple scientific domains and seven contemporary LLMs, we examine classification accuracy, the relationship between thinking-token counts and answer correctness, and their correspondence with human response times. We find that LLMs are generally effective at identifying scientific misconceptions, yet incorrect r
    
[^124]: 公文的最后一考：中文行政公文何时应当修改？

    Gongwen's Last Exam: When Should a Chinese Administrative Draft Change?

    [https://arxiv.org/abs/2612.46061](https://arxiv.org/abs/2612.46061)

    本文提出中文行政公文修改评估基准“公文的最后一考”，通过在相反决定下复用完整草稿的对称交叉审计方法，揭示了仅依赖文档的固定偏好只能达到50%的对称基线，而字符二元组重叠在获得匹配相反文件时得分可从55.8%提升至83.3%，说明证据的使用方式显著影响判断结果。

    

    当读者在指导之前而非指导之后犯同样的错误时，图书馆是否应该改变其关于触觉标签的决定？如果仅仅是员工的偏好发生了变化呢？《公文的最后一考》测试作者和审阅者如何在中文行政公文中使用证据。其两个数据集包含72个虚构案例以及涵盖六种文体的288个提示。在一项包含30个案例的交叉审计中，我们在相反的决定下复用完整无缺的草稿。根据对称性，任何固定的仅依赖文档的偏好得分应为50%。字符二元组重叠在仅依据单个文件时得分为55.8%，而在同时给出匹配的相反文件时得分为83.3%。这一优势取决于竞争草稿的获取方式。在一项探索性比较中，来自八个模型的九个保留配置分别回答了相同的120个修订提示。我们在评分后排除了另一个配置。两个模型审阅者独立评估每个提交，并共同接受了1,080个中的888个。在270个由配置引起的……中，仅有159个……（摘要原文在此处截断）。

    arXiv:2612.46061v1 Announce Type: new  Abstract: Should a library change its decision on tactile labels when a reader makes the same error before instruction instead of after? What if only staff preference changes? Gongwen's Last Exam tests how writers and reviewers use evidence in Chinese administrative documents. Its two collections contain 72 fictional cases and 288 prompts across six genres. In a 30-case crossed audit, we reuse intact drafts under opposite decisions. By symmetry, any fixed document-only preference scores 50%. Character bigram overlap scores 55.8% from one file and 83.3% when also given the matched opposite file. This advantage depends on how competing drafts are obtained. In an exploratory comparison, nine retained configurations from eight models each answered the same 120 revised prompts. We excluded one other configuration after scoring. Two model reviewers independently assessed each submission and jointly accepted 888 of 1,080. Only 159 of 270 configuration-ca
    
[^125]: 从像素到声音——迈向原生全模态理解

    From Pixels to Sounds -- Towards Native Omni-Modal Understanding

    [https://arxiv.org/abs/2612.46057](https://arxiv.org/abs/2612.46057)

    NEO-Omni是一个原生全模态模型，通过统一的无编码器主干和基于Native RoPE的音视频时间对齐机制，以渐进式训练方式实现从语音-文本对齐到通用音频理解和音视频推理的全模态理解能力。

    

    全模态理解需要联合建模模态特定信息和跨模态关系。虽然现有模型通常依赖于独立的模态编码器，但如何在原生架构中捕捉细粒度的时间和语义关系仍未得到充分探索。我们提出了NEO-Omni，一个原生全模态模型，使跨模态交互能够在统一的无编码器主干中直接从音频、视觉和文本标记中产生。我们进一步按时间顺序交错排列音频和视频标记，并扩展了Native RoPE以在共享时间线上对齐它们。通过估计约810亿个额外训练标记，NEO-Omni通过渐进式训练方案从零开始培养听觉感知，从语音-文本对齐逐步推进到通用音频理解和音视频推理。我们在2B和9B两个规模上，对NEO-Omni在多样化的多模态任务中进行了评估。NEO-Omni-9B优于编码器（摘要在此处截断）

    arXiv:2612.46057v1 Announce Type: new  Abstract: Omni-modal understanding requires jointly modeling modality-specific information and cross-modal relationships. While existing models typically rely on separate modality encoders, how to capture fine-grained temporal and semantic relationships within a native architecture remains underexplored. We introduce NEO-Omni, a native omni-modal model that enables cross-modal interactions to emerge directly from audio, visual, and textual tokens within a unified encoder-free backbone. We further interleave audio and video tokens in temporal order and extend Native RoPE to align them on a shared timeline. With an estimated 81B additional training tokens, NEO-Omni develops auditory perception from scratch through a progressive training recipe, advancing from speech-text alignment to general audio understanding and audio-visual reasoning. We evaluate NEO-Omni at two scales, 2B and 9B, across diverse multimodal tasks. NEO-Omni-9B outperforms the enco
    
[^126]: Cadence：语言模型智能体中有界的双节奏递归自我改进

    Cadence: bounded two-tempo recursive self-improvement in language-model agents

    [https://arxiv.org/abs/2612.46053](https://arxiv.org/abs/2612.46053)

    论文提出Cadence双节奏架构，通过冻结模型、程序化技能准入检查以及严格的版本化剧本晋升测试，将语言模型智能体的递归自我改进限定在明确的安全边界内。

    

    语言模型智能体的递归自我改进需要明确的规则来界定智能体可以重写什么、以及哪些测试可以接受该重写。我们提出了Cadence，一种针对这种有界形式递归自我改进的双节奏架构。一个冻结的语言模型通过持久的harness（围绕模型的软件环境）来执行操作。在单局游戏内，动作代码只有在通过程序检查确认动作完整后才会进入技能库，且该技能库在每局游戏开始时均为空。在游戏之间，一个教练模块读取执行轨迹并重写带版本控制的剧本。该剧本设定目标、策略说明、决策菜单和规划器配置。技能由本地谓词判定是否准入。剧本修订只有在同一个晋升世界（promotion world）上严格超过现任版本未改动副本的得分时才会被晋升。考试、种子和晋升规则始终处于教练的编辑范围之外。模型权重和教练程序本身也保持不变。

    arXiv:2612.46053v1 Announce Type: new  Abstract: Recursive self-improvement in a language-model agent needs an explicit rule for what the agent may rewrite and which test may accept the rewrite. We introduce Cadence, a two-tempo architecture for this bounded form of recursive self-improvement. A frozen language model acts through a persistent harness, the software surrounding the model. Within a game, action code enters a skill library only after a program check that the action is complete, and that library starts empty in each game. Between games, a coach reads the execution trace and rewrites a versioned playbook. The playbook sets the goal, strategy notes, decision menu and Planner configuration. A local predicate admits a skill. A playbook revision is promoted only when it strictly outscores an unchanged copy of the incumbent on the same promotion world. The exam, the seeds and the promotion rule stay outside the coach's edit scope. Model weights and the coach procedure also remain
    
[^127]: vNeuro：面向脑电（EEG）视觉模型的基础模型

    vNeuro: Foundation for EEG Vision Models

    [https://arxiv.org/abs/2612.46051](https://arxiv.org/abs/2612.46051)

    vNeuro提出了一种创新框架，将冻结的视频预训练视觉编码器V-JEPA 2.1通过轻量级可训练接口适配到脑电（EEG）分析中，证明了从自然视觉数据学到的表示可有效复用于EEG解读，并在异常检测等下游任务上取得优异性能。

    

    脑电（EEG）基础模型通常在大规模神经记录语料库上从零开始预训练。然而，经验丰富的临床神经生理学家主要通过目视检查来解读脑电图，通过肉眼识别棘波、节律性爆发和时频模式。这引出了一个值得探究的问题：从自然视觉数据中学到的表示能否被复用于EEG分析。我们提出了vNeuro，这是一个通过轻量级可训练接口将冻结的、视频预训练的V-JEPA 2.1编码器适配到EEG的框架。vNeuro将多通道时频表示转换为能够保留电极几何结构的视觉标记（visual tokens），并通过带分布正则化的潜在预测在无标签EEG数据上训练该接口，同时视觉主干网络保持固定不变。在下游训练阶段，仅对适配器和分类头进行优化。采用ViT-B主干网络，vNeuro在TUAB异常检测任务上达到了81.40%的平衡准确率。

    arXiv:2612.46051v1 Announce Type: new  Abstract: EEG foundation models are typically pretrained from scratch on large corpora of neural recordings. Yet experienced clinical neurophysiologists interpret EEG largely by visual inspection, recognizing spikes, rhythmic bursts, and time-frequency patterns by eye. This raises the question of whether representations learned from natural visual data can be reused for EEG. We introduce vNeuro, a framework that adapts a frozen, video-pretrained V-JEPA 2.1 encoder to EEG through a lightweight trainable interface. vNeuro converts multichannel time-frequency representations into visual tokens that preserve electrode geometry, and trains this interface on unlabeled EEG through latent forecasting with distribution regularization, while the visual backbone remains fixed. During downstream training, only the adapter and classification head are optimized. With a ViT-B backbone, vNeuro achieves balanced accuracies of 81.40% on TUAB abnormality detection a
    
[^128]: OrbitTune：面向表格基础模型可靠微调的输入-输出任务轨道对称化

    OrbitTune: Input-Output Task-Orbit Symmetrization for Reliable Fine-Tuning of Tabular Foundation Models

    [https://arxiv.org/abs/2612.46040](https://arxiv.org/abs/2612.46040)

    OrbitTune通过在输入输出的等价任务视图间进行对称化微调，使表格基础模型的微调在保持语义监督的同时获得贝叶斯等变性，从而提升预测的可靠性与跨表示一致性。

    

    微调表格基础模型通常仅在下游表格的单一表示上优化性能，然而特征尺度、类别编码、类标签ID和目标单位都可以是同一预测任务的任意坐标。我们提出OrbitTune，这是一种输入-输出任务轨道目标，能够在等效的任务视图间对模型进行微调。OrbitTune对查询特征、上下文特征、上下文标签和查询目标进行一致的重新参数化，并在解码回原始输出坐标后评估预测。这在保持语义监督的同时，鼓励模型在不同任务表示间做出一致的预测。我们建立了固定任务下的语义保持性，并刻画了任务轨道对称先验下的贝叶斯等变性。在受控的结构因果模型分类任务上，标准微调表现出置信度饱和和损失集中现象，而OrbitTune则改变了样本……（摘要在此处截断）

    arXiv:2612.46040v1 Announce Type: cross  Abstract: Fine-tuning tabular foundation models typically optimizes performance in a single representation of a downstream table, even though feature scales, category codes, class-label IDs, and target units can be arbitrary coordinates of the same prediction task. We propose OrbitTune, an input-output task-orbit objective that fine-tunes models across equivalent task views. OrbitTune consistently reparameterizes query features, context features, context labels, and query targets, and evaluates predictions after decoding to the original output coordinates. This preserves the semantic supervision while encouraging consistent predictions across task representations. We establish fixed-task semantic preservation and characterize Bayes equivariance under a task-orbit symmetric prior. On controlled structural causal model classification tasks, standard fine-tuning exhibits confidence saturation and loss concentration, whereas OrbitTune changes sample
    
[^129]: 甲基化知识的存储格式如何影响AI智能体的准确性与效率

    How the storage format of methylation knowledge affects the accuracy and efficiency of AI agents

    [https://arxiv.org/abs/2612.46034](https://arxiv.org/abs/2612.46034)

    本研究构建了DNA甲基化领域多层异构知识图谱MethylGraph，并通过受控实验证明知识图谱存储格式在达到与SQL相当准确性的同时可减少32%的token消耗，首次量化了知识存储格式对AI智能体性能的影响。

    

    arXiv:2612.46034v1 公告类型：交叉 摘要：AI智能体通过查询数据库和知识图谱来回答生物学问题，然而这些知识的存储格式如何影响其准确性和效率尚未得到测量。在本工作中，我们对DNA甲基化数据的不同数据存储格式进行了受控研究，这是一个需要结构化检索的领域。我们介绍了MethylGraph，一个包含超过131,000个实体和766,000条边的多层异构知识图谱，涵盖DNA甲基化概念和相关文献。在保持事实内容不变的前提下，我们为同一个智能体提供MethylGraph或其他四种存储格式之一，并在MethylForms（一个由现有DNA甲基化数据库衍生出的701个问题组成的基准测试集）上比较准确性和token使用量。在普通问题上，以gpt-5.6-luna为模型的MethylGraph与SQL同样准确（97.7%对98.3%，差异的95%置信区间为-1.7至0.5），且token消耗减少了32%。在跨越多个关系的长路径问题上……

    arXiv:2612.46034v1 Announce Type: cross  Abstract: AI agents answer biological questions by querying databases and knowledge graphs, yet how the storage format of that knowledge affects their accuracy and efficiency has not been measured. In this work, we conduct a controlled study of different data storage formats for DNA methylation data, a domain which requires structured retrieval. We introduce MethylGraph, a multilayer heterogeneous knowledge graph with over 131,000 entities and 766,000 edges covering DNA methylation concepts and literature. Holding the facts fixed, we give the same agent MethylGraph or one of four other storage formats and compare accuracy and token use on MethylForms, a benchmark of 701 questions derived from existing DNA methylation databases. On ordinary questions, MethylGraph with gpt-5.6-luna as the model was as accurate as SQL (97.7% against 98.3%, 95% CI for the difference -1.7 to 0.5) and used 32% fewer tokens. On long-path questions spanning many relatio
    
[^130]: 基于扩散模型的蛋白质动力学的物理感知后训练

    Physically Aware Post-Training for Diffusion-Based Protein Dynamics

    [https://arxiv.org/abs/2612.46024](https://arxiv.org/abs/2612.46024)

    提出SPARC-MD——一种采用物理感知后训练方法（短程滚动模拟推理误差并在去噪步骤中反向传播物理损失）训练的全原子扩散分子动力学模型，有效缓解了自回归模拟中的误差累积与结构退化问题。

    

    分子动力学（MD）已被证明是模拟蛋白质构象系综、动力学和状态转变的有效工具。受经典分子动力学自回归特性的启发，自回归扩散模型被提出，可为模拟微秒尺度的蛋白质动力学提供显著的速度提升。遗憾的是，这类模型也会随着时间的推移出现误差累积和结构退化的问题。为解决这一问题，我们提出了SPARC-MD——一个最先进的全原子分子动力学扩散模型，它采用一种新颖的物理感知后训练方法进行训练。我们的方法：（1）仅通过教师强制和均方误差（MSE）损失就能在系综精度上达到接近最先进的性能；（2）通过短程滚动模拟推理式误差，缓解自回归误差累积；（3）通过在推理采样器的去噪步骤中反向传播物理损失梯度，强制施加局部几何约束。SPARC-MD实现了最先进的……

    arXiv:2612.46024v1 Announce Type: new  Abstract: Molecular dynamics (MD) has been proven to be an effective tool for simulating protein ensembles, kinetics, and state transitions. Inspired by the autoregressive nature of classical MD, autoregressive diffusion models have been proposed to offer significant speedups for simulating microsecond-scale protein dynamics. Unfortunately, they also suffer from error accumulation and structural degradation over time. To address this, we introduce SPARC-MD, a state-of-the-art, all-atom MD diffusion model trained with a novel physically aware post-training method. Our method (1) achieves near state-of-the-art performance on ensemble accuracy with only teacher forcing and MSE loss, (2) mitigates autoregressive error accumulation by simulating inference-style errors with short rollouts, and (3) enforces local geometric constraints by backpropagating a physical loss gradient through the denoising steps of the inference sampler. SPARC-MD achieves state
    
[^131]: PATH：面向跳跃感知的智能体检索增强口语问答中基于音频的工具使用策略学习

    PATH: Policy Learning for Audio-Grounded Tool Use in Hop-Aware Agentic Retrieval-Augmented Spoken Question Answering

    [https://arxiv.org/abs/2612.46021](https://arxiv.org/abs/2612.46021)

    该论文提出 PATH 框架，通过构建包含 11,332 条工具使用轨迹的 RagSQA-Corpus 语料库和 RagSQA-Bench 评估基准，使大型音频-语言模型学会在检索增强口语问答中进行音频接地的自适应工具使用与检索跳数决策，相比直接回答将整体 F1 提升了 38.4 个百分点。

    

    现有的口语问答基准大多是闭卷式的，答案仅凭语音即可获得。然而，现实世界中的问题往往需要外部且可能随时间变化的知识。要回答这类问题，大型音频-语言模型必须识别语音中的线索、决定是否进行搜索、构造查询语句并对检索到的证据进行推理。我们将这一设定定义为智能体检索增强口语问答。为了学习这一策略，我们构建了 RagSQA-Corpus 语料库，其中包含基于 38.68 小时音频的 11,332 条音频接地的工具使用轨迹。基于该语料库，我们提出了一种带有自适应检索跳数的音频接地工具使用策略学习框架。我们引入了 RagSQA-Bench 基准用于实时网页滚动评估，包含 1,189 个保留测试样本，涵盖直接回答、单次检索和多次检索三类问题。在实时网页滚动评估下，相比直接回答，PATH 将整体 F1 提升了 38.4 个百分点。

    arXiv:2612.46021v1 Announce Type: new  Abstract: Existing spoken question answering (SQA) benchmarks are largely closed-book, with answers available from speech alone. Yet real-world questions often require external and potentially time-varying knowledge. To answer such questions, a Large Audio-Language Model (LALM) must identify spoken clues, decide whether to search, formulate a query and reason over retrieved evidence. We define this setting as agentic retrieval-augmented SQA (RagSQA). To learn this policy, we introduce RagSQA-Corpus, containing 11,332 audio-grounded tool-use trajectories over 38.68 hours of audio. Building on this corpus, we propose a Policy learning framework for Audio-grounded Tool use with adaptive retrieval Hops (PATH). We introduce RagSQA-Bench for live web-rollout evaluation with 1,189 held-out samples spanning Direct Answer, Single Retrieval and Multiple Retrieval questions. Under live web rollouts, PATH improves overall F1 by 38.4 points over direct answeri
    
[^132]: 基于双立体深度相机的无标记基础设施式多地面机器人定位

    Marker-Free Infrastructure-Based Localization of Multiple Ground Robots with Two Stereo Depth Cameras

    [https://arxiv.org/abs/2612.46003](https://arxiv.org/abs/2612.46003)

    提出了一种基于两个立体深度相机的无标记多机器人定位跟踪系统，并通过几何推导与地面平面投影校正了由机器人机体高度引起的定位偏差。

    

    精确的机器人定位对于评估自主导航和多机器人协作至关重要，然而许多实验室跟踪系统需要专门的相机安装设备或附着在每台机器人上的标记。本文提出了一种无标记定位与跟踪系统，使用两个立体深度相机监测8×3米场地中的异构地面机器人。该系统在相机图像中检测机器人，通过立体深度估计其三维位置，将这些测量值映射到统一的地面坐标系中，并融合来自两个相机的观测以维持机器人轨迹。测量机器人抬升的机体并将其结果点视为地面位置会引入与高度相关的偏差，我们通过几何推导分析了该偏差，并通过将测量点投影到标定的地面平面上来消除它。在34个地面位置的68次静止机器人记录中，该校正显著降低了平均定位误差……

    arXiv:2612.46003v1 Announce Type: cross  Abstract: Accurate robot localization is essential for evaluating autonomous navigation and multi-robot coordination, yet many laboratory tracking systems require specialized camera installations or markers attached to each robot. This paper presents a marker-free localization and tracking system that uses two stereo depth cameras to monitor heterogeneous ground robots in an 8x3 m arena. The system detects robots in camera images, estimates their three-dimensional positions from stereo depth, maps these measurements to a common floor coordinate system, and combines observations from both cameras to maintain robot tracks. Measuring a robot's elevated body and treating the resulting point as a floor position introduces a height-dependent bias, which we derive geometrically and remove by projecting the measured points onto the calibrated floor plane. Across 68 parked-robot recordings at 34 floor locations, this correction reduces the mean localizat
    
[^133]: 面向2比特KV缓存量化的模型专属键值码本选择

    Model-Specific Selection of Key and Value Codebooks for 2-Bit KV-Cache Quantization

    [https://arxiv.org/abs/2612.45999](https://arxiv.org/abs/2612.45999)

    该论文提出一种离线校准方法，为每个模型从少量候选中选取专属的键值码本对用于2比特KV缓存量化，相比对所有模型统一使用单一码本的做法显著降低了测试困惑度。

    

    2比特键值缓存量化通常对所有模型统一采用同一个重构码本，然而能使语言模型损失最小化的码本在键与值之间以及不同模型家族之间可能存在差异。本文研究了一种离线流程，为每个模型分配一对固定的键值码本。该码本对从一个较小的候选集合中选取，选取方式是在留出的校准序列上最小化联合负对数似然，并在两种残差窗口设置上取平均，随后该码本对在每一层、每个数据集以及两种残差窗口中均保持不变地使用。候选集合由一个硬端点码本和两个软端点码本组成，这两个软端点码本在内部层级拟合的权重上有所不同。在三个约3B参数的指令微调模型上，于WikiText-2和C4数据集进行评估，所选码本对相比KIVI将几何平均测试困惑度降低了28.53%，相比硬端点（码本方法）降低了21.30%。

    arXiv:2612.45999v1 Announce Type: new  Abstract: Two-bit key-value (KV) cache quantization commonly applies one reconstruction codebook to all models, although the codebook that minimizes language-model loss can differ between keys and values and across model families. This paper studies an offline procedure that assigns each model a single fixed pair of key and value codebooks. The pair is chosen from a small candidate set by minimizing the joint negative log-likelihood on held-out calibration sequences, averaged over two residual-window settings, and is then used unchanged in every layer, on every dataset, and for both residual windows. The candidate set combines a hard-endpoint codebook with two soft-endpoint codebooks that differ in the weighting of the inner-level fit. On three instruction-tuned models of approximately 3B parameters, evaluated on WikiText-2 and C4, the selected pairings reduce geometric-mean test perplexity by 28.53% relative to KIVI, 21.30% relative to hard-endpo
    
[^134]: BenchAudit：审计应用生成基准中的构念效度与裁判可靠性

    BenchAudit: Auditing Construct Validity and Oracle Reliability in App-Generation Benchmarks

    [https://arxiv.org/abs/2612.45996](https://arxiv.org/abs/2612.45996)

    BenchAudit 提出了一种将评分流程本身作为研究对象的效度审计协议，通过重建评分公式、审计构念对齐、测量裁判可靠性与规则敏感性，来检验应用生成基准是否真正测量了其所声称的维度属性。

    

    大语言模型（LLM）智能体越来越多地能够根据自然语言需求生成完整的应用程序，而多维基准则通过汇总成功、质量、体验、稳定性、美观性和后端完整性等维度的分数来对这些智能体进行排名。然而，各维度实际的测量方式很少经过验证：维度可能计算出并非预期的构念，裁判可能不可靠，且排名往往依赖于聚合规则，这使得内部一致的基准也可能测量到错误的属性。为解决这一局限，我们提出了 BenchAudit，这是一种效度审计协议，它将评分流程本身作为研究对象，并明确区分构念对齐、裁判可靠性和规则敏感性。BenchAudit 从源代码重建每一个评分公式，在完整的生产语料库上以显式声明的分母审计构念对齐，并通过受控的……（原文摘要至此截断）

    arXiv:2612.45996v1 Announce Type: new  Abstract: Large language model (LLM) agents increasingly generate complete applications from natural-language requirements, and multi-dimensional benchmarks rank these agents by aggregating scores over success, quality, experience, stability, aesthetics, and backend completeness. However, the actual measurement of each dimension is rarely verified: dimensions may compute unintended constructs, judges can be unreliable, and rankings often depend on aggregation rules, allowing internally consistent benchmarks to measure the wrong properties. To address this limitation, we propose BenchAudit, a validity-audit protocol that treats the scoring pipeline itself as the object of study and explicitly separates construct alignment, judge reliability, and rule sensitivity. BenchAudit reconstructs every scoring formula from source, audits construct alignment over the full production corpus with declared denominators, measures judge reliability by controlled r
    
[^135]: 无需显式搜索的微型国际象棋网络

    Tiny Chess Networks Without Explicit Search

    [https://arxiv.org/abs/2612.45989](https://arxiv.org/abs/2612.45989)

    通过策略蒸馏、Transformer块循环复用、带再生长的剪枝和特征工程的规则输入等方法，作者构建出仅有8,499个权重（约20.9 KB）即可匹敌Stockfish 1320的微型无搜索国际象棋网络，证明有竞争力的棋力可以在比以往小几个数量级的模型中实现。

    

    大多数国际象棋引擎使用树搜索来预见未来多步棋局，而不依赖搜索的顶级国际象棋网络则包含数千万到数亿个权重。此前更小的、参数量低于百万的无搜索模型棋力急剧下降，这使得人们认为网络必须达到一定的规模才能具备足够的对弈能力。我们证明情况并非总是如此，有竞争力的棋力可以在小几个数量级的网络中保持。我们的方法包括策略蒸馏、Transformer块循环复用、带再生长机制的剪枝，以及经过特征工程处理的额外规则输入。我们的网络规模从5千到97.9万参数不等；在8,499个权重（fp16格式下约20.9 KB，外加1位掩码）时，我们的网络与Stockfish最低设置（1320分）不相上下；在16,498个权重时，我们的模型决定性地击败了Stockfish 1320，并能与Maia 1900旗鼓相当。

    arXiv:2612.45989v1 Announce Type: cross  Abstract: Most chess engines use tree search to see many moves into the future, while top chess networks without it contain tens to hundreds of millions of weights. Smaller sub-million searchless models before this drop sharply in strength, making it look like a network must reach a certain size to be able to play competently. We show that is not always the case, and competent play holds up orders of magnitude smaller. Our methods involve policy distillation, transformer-block looping, pruning with regrowth, and feature-engineered extra rule inputs. Our networks range from 5k to 979k; at 8,499 weights or about 20.9 KB in fp16 with a 1-bit mask, our network plays toe-to-toe against Stockfish's lowest setting (1320), and at 16,498 weights our model decisively beats Stockfish 1320 and plays toe-to-toe with Maia 1900.
    
[^136]: 自回归模型将多Token数字表示为按位缩放的螺旋

    Autoregressive Models Represent Multi-Token Numbers as Place-Scaled Helices

    [https://arxiv.org/abs/2612.45987](https://arxiv.org/abs/2612.45987)

    该论文揭示了自回归语言模型将多token数字的每个token表示为一种螺旋周期随数位位置缩放的“按位缩放螺旋”结构，该结构比先前结构更好地刻画数字表示并具有因果相关性。

    

    在现代语言模型（LM）中，较大的数字通常被传统分词器拆分为多个token，这引发了一个根本性问题：当没有单个token对应整个数字时，数值是如何被表示的？先前的工作通常从单个隐藏状态（通常是最后一个token）读取整个数字。我们表明，最后一个token虽然与数字相关，但并不能因果地控制其他数字位，因此在本工作中我们分别分析每个token的隐藏状态。我们发现每个token都遵循相同的螺旋结构，且螺旋的周期随着token所处的数位而增长。我们将其称为“按位缩放螺旋”。该结构对数字表示的刻画优于先前的结构，并且利用它对模型激活进行干预会改变输出的数字位，证明了其因果相关性。我们在单位数与多位数分词器、LLM和VLM上，对算术任务中的数字表示进行了分析。

    arXiv:2612.45987v1 Announce Type: cross  Abstract: Large numbers are often split across multiple tokens by traditional tokenizers in modern Language Models (LM), raising a fundamental question: how are the numerical values represented when no single token corresponds to the entire number? Prior work reads the whole number from one hidden state, usually the last token. We show that this last token correlates with the number but does not causally control the other digits, and therefore in this work we analyse each token's hidden state separately. We find that every token follows the same helical structure, with the period of the helix growing with the token's place. We call this the Place-Scaled Helix. It correlates with the number representations better than prior structures, and intervening model activations using it changes the output digit, showing causal relevance. We have analysed the number representation across single-digit and multi-digit tokenizers, LLMs and VLMs, on arithmetic
    
[^137]: 面向流式数据驱动优化的漂移后进化适应智能体控制

    Agentic Control of Post-Drift Evolutionary Adaptation for Streaming Data-Driven Optimization

    [https://arxiv.org/abs/2612.45967](https://arxiv.org/abs/2612.45967)

    提出了CHASE闭环智能体系统，将流式数据驱动优化中的漂移后适应建模为环境级马尔可夫决策过程，并借助强化学习协调历史知识复用与进化搜索控制，取代了传统的手工启发式适应方法。

    

    流式数据驱动进化算法（SDDEAs）已成为解决动态优化问题的一种有前景的范式，这类问题仅依赖流式数据，且目标景观会在概念漂移下发生变化。尽管近期的漂移感知SDDEAs能够从数据流中检测漂移，但其漂移后的适应仍依赖于手工设计的知识复用启发式方法和静态搜索配置，忽视了历史迁移与进化搜索之间的紧密耦合，限制了跨任务应对多样化漂移的适应能力。为解决这些局限性，我们提出了CHASE，一个闭环的整体式智能体系统，它将漂移后适应建模为环境层面的马尔可夫决策过程，并通过强化学习协调历史知识复用与进化搜索控制。在识别出新环境后，CHASE采用跨环境多行动者策略网络来建模……之间的成对交互（摘要在此处被截断）。

    arXiv:2612.45967v1 Announce Type: new  Abstract: Streaming data-driven evolutionary algorithms (SDDEAs) have emerged as a promising paradigm for dynamic optimization problems relying solely on streaming data, where objective landscapes change under concept drift. Although recent drift-aware SDDEAs can detect drift from streams, their post-drift adaptation still relies on handcrafted knowledge-reuse heuristics and static search configurations, ignoring the tight coupling between historical transfer and evolutionary search and limiting cross-task adaptability across diverse drifts. To address these limitations, we propose CHASE, a closed-loop holistic agentic system that formulates post-drift adaptation as an environment-level Markov decision process and coordinates historical knowledge reuse with evolutionary search control via reinforcement learning. Upon identifying a new environment, CHASE employs a cross-environment multi-actor policy network to model pairwise interactions between t
    
[^138]: 为什么LLM安全护栏会推翻正确决策？诊断与修复深层错误

    Why Do LLM Guardrails Overturn Correct Decisions? Diagnosing and Repairing Late-Layer Errors

    [https://arxiv.org/abs/2612.45942](https://arxiv.org/abs/2612.45942)

    该论文揭示了LLM安全护栏中的“深层决策不稳定”现象——即中间层能正确识别风险但最终决策出错——并提出深层残差修复（LRR）方法，在冻结护栏参数的前提下，仅凭当前输入通过单次前向传播纠正错误的最终决策。

    

    基于LLM的安全护栏可能在其中间层识别出风险，却做出错误的最终决策。我们将这种现象称为“深层决策不稳定性”，并区分出两种形式：后面的层可能推翻一个正确的判断，并将这种翻转持续保持到最后一层；或者它们可能放大已有的错误。我们在测试的全部十个护栏中都观察到持续翻转现象，在七个护栏中观察到错误放大现象。进一步分析表明，纠正标签并不一定能恢复原始的决策过程。我们提出了深层残差修复方法，该方法从原始文本与改写文本的配对中学习稳定的风险指标。在推理阶段，LRR仅使用当前输入，通过单次前向传播即可纠正最终决策，且护栏的参数保持完全冻结。在十个护栏和十个数据源上，我们测试了9,950对其中仅扰动文本被错误分类的样本对，LRR在9……（原文摘要截断）

    arXiv:2612.45942v1 Announce Type: new  Abstract: An LLM-based safety guardrail can recognize risk in its intermediate layers yet make the wrong final decision. We call this late-layer decision instability and distinguish two forms. Later layers may overturn a correct judgment and sustain that reversal through the final layer, or they may amplify an existing error. We observe sustained reversal in all ten guardrails we test and error amplification in seven. Further analysis shows that correcting a label does not necessarily restore the original decision process. We propose Late-layer Residual Repair (LRR), which learns stable indicators of risk from pairs of original and rewritten texts. At inference time, LRR uses only the current input to correct the final decision in a single forward pass. The guardrail's parameters remain frozen. Across ten guardrails and ten data sources, we test 9,950 pairs in which only the perturbed text is misclassified. LRR classifies both texts correctly in 9
    
[^139]: 基于试验性前向传播的小型开源权重语言模型自我编辑

    Self-Editing of Small Open-Weight Language Models with Trial Forward Passes

    [https://arxiv.org/abs/2612.45929](https://arxiv.org/abs/2612.45929)

    提出了HindsightEdit和ForesightEdit两种自我编辑方法，使小型开源权重语言模型能够通过读取和编辑自身权重实现递归自我改进，其中ForesightEdit借助试验性前向传播在应用前验证候选编辑，将Qwen3.5-4B和9B在四个分类任务上的准确率平均提升12-13个百分点。

    

    权重空间编程（WSP）通过使用简短程序编辑已训练模型的权重来改变其能力，从而跳过昂贵的训练过程。如今，一个强大的语言模型可以读取开源权重模型的权重，并编写程序来编辑它们。在递归自我改进（RSI）中，模型一轮又一轮地改进自身，基于其早期尝试的结果，只保留能提高分数的部分。在本文中，我们将这两个领域结合起来，使用小型开源权重模型进行自我编辑。我们提出了 HindsightEdit 和 ForesightEdit，这是两种密切相关的自我编辑变体，用于指导编写模型。前者告诉编写模型早期编辑失败的原因，后者允许编辑器模型在应用更改之前，通过真实的前向传播在其自身上尝试候选编辑程序。在四个分类任务上，ForesightEdit 使 Qwen3.5-4B 和 9B 的准确率平均提高 12 到 13 个百分点，HindsightEdit 提高 6 到 8 个百分点。

    arXiv:2612.45929v1 Announce Type: new  Abstract: Weight-space programming (WSP) changes the capability of a trained model by editing its weights with short programs, skipping costly training. A strong language model can now read the weights of an open-weight model and write programs to edit them. In recursive self-improvement (RSI), a model improves itself round after round, building on the results of its earlier attempts and keeping only what raises its score. In this paper, we combine the two areas in self-editing using small open-weight models. We propose HindsightEdit and ForesightEdit, two closely related variants of self-editing that guide the writing model. The first tells it why earlier edits failed, and the second lets the editor models try candidate editing program on itself with real forward passes before applying a change. Over four classification tasks, ForesightEdit raises the accuracy of Qwen3.5-4B and 9B by 12 to 13 points on average and HindsightEdit by 6 to 8, against
    
[^140]: 基于网络化光子芯片的可扩展光子神经网络处理

    Scalable photonic neural processing on networking chiplets

    [https://arxiv.org/abs/2612.45924](https://arxiv.org/abs/2612.45924)

    提出一种基于光网络芯片的可扩展光子计算架构，让光同时实现通信与计算，并成功运行GPT-2、OPT-125M等超1亿参数的预训练Transformer语言模型。

    

    现代大规模人工智能（AI）系统依赖数千个由光网络互连的电子处理器，它们共同作为一个整体计算机运行。然而，这些网络主要用于传输信息而非处理信息。本文演示了一种基于光网络芯片的可扩展光子计算架构，其中光同时承担通信与计算两项功能。我们构建了一个可编程系统，集成了半导体薄膜激光器阵列、可重构马赫-曾德尔干涉仪网格、硅光接收器、现场可编程电子器件以及容错软件。通过将矩阵乘法的两个操作数在波长、空间和时间维度上进行流式传输，实现了动态变化矩阵之间的乘积运算。利用该系统，我们成功执行了参数量超过1亿的预训练Transformer语言模型，包括GPT-2和OPT-125M，完成了动态矩阵乘积运算……

    arXiv:2612.45924v1 Announce Type: cross  Abstract: Modern large-scale artificial intelligence (AI) systems rely on thousands of electronic processors interconnected by optical networks, collectively operating as a single computer. Yet these networks primarily transport rather than process information. Here we demonstrate a scalable photonic computing architecture based on optical networking chiplets, in which light enables both communication and computation. We construct a programmable system integrating semiconductor membrane laser arrays, a reconfigurable Mach-Zehnder interferometer mesh, silicon photonic receivers, field-programmable electronics and error-tolerant software. Streaming both operands of matrix multiplication across wavelength, space and time enables products between dynamically changing matrices. Using this system, we execute pretrained transformer language models with over 100 million parameters, including GPT-2 and OPT-125M, performing both dynamic matrix products wi
    
[^141]: 评估大语言模型权重编辑中的流畅性与知识迁移

    Evaluating Fluency and Knowledge Transfer in LLM Weight Editing

    [https://arxiv.org/abs/2612.45923](https://arxiv.org/abs/2612.45923)

    本文提出MapWSP方法（为编辑器提供目标模型地图、权重读取程序和编辑历史日志），并让GPT-6.2 Sol编辑Qwen3.5模型以降低WikiText-2困惑度，系统评估了大语言模型的权重编辑能力，发现权重编辑可将小模型困惑度最多降低10.0%，但该提升无法迁移到其他文本领域。

    

    权重空间编程通过用简短的程序直接编辑权重来适配已训练的模型，而不是通过梯度进行训练。大语言模型如今已能编写此类程序，但它们作为权重编辑器的能力究竟如何、其编辑会在何处失效，目前仍知之甚少。由于大多数编辑仅针对单一任务，因此尚不清楚权重空间编程能否提升模型的通用语言流畅度（以困惑度衡量），以及这种提升能否迁移到数学、科学和通用推理任务上。在本文中，我们通过让GPT-6.2 Sol编辑Qwen3.5-4B和Qwen3.5-9B以降低其在WikiText-2上的困惑度，来评估大语言模型的权重编辑能力。我们进一步提出了MapWSP方法，它为编辑器提供目标模型的地图、可读取其权重的程序以及先前编辑的日志。我们发现，权重编辑能够在保留文本上将小模型的困惑度最多降低10.0%。然而，这一提升并不能迁移到其他文本或其他……（原文摘要在此处被截断）

    arXiv:2612.45923v1 Announce Type: new  Abstract: Weight-space programming (WSP) adapts a trained model by editing its weights with short programs instead of training it with gradients. Large language models (LLMs) can now write such programs, but how capable they are as weight editors, and where their edits fail, is still poorly understood. Most edits target a single task, so it is unclear whether WSP can improve the general fluency of a model, as measured by perplexity, and whether such a gain transfers to math, science and general reasoning. In this paper, we evaluate the weight-editing capability of LLMs by letting GPT-6.2 Sol edit Qwen3.5-4B and Qwen3.5-9B to lower perplexity on WikiText-2. We further propose MapWSP, which gives the editor a map of the target model, programs that read its weights and a log of earlier edits. We find that weight editing can lower the perplexity of small models by up to 10.0% on held-out text. However, this gain does not transfer to other text or to m
    
[^142]: 基于指南的神经符号推理用于可解释的子宫内膜癌分期

    Guideline-Grounded Neuro-Symbolic Inference for Explainable Endometrial Cancer Staging

    [https://arxiv.org/abs/2612.45919](https://arxiv.org/abs/2612.45919)

    提出了首个神经符号方法EndoRetoMaton（ERM），通过将大语言模型与基于FIGO 2023分期病例知识库构建的检索自动机相耦合，实现准确、可解释、可验证且能适应指南修订的子宫内膜癌病理报告自动分期。

    

    2023年修订的FIGO子宫内膜癌分期系统将分子分类与解剖学和组织病理学标准相结合。由于修订后的分期无法通过固定映射从早期分期推导得出，现有的队列必须逐例重新分期，而自动化重新分期只有在准确、能够适应指南修订、并且可由临床医生验证的情况下才具有临床实用价值。我们提出了EndoRetoMaton（ERM），据我们所知，这是首个用于子宫内膜癌分期的神经符号方法，嵌入在一个为非结构化病理报告分配FIGO 2023分期的流水线中。视觉语言模型转录扫描的报告，本地部署的大语言模型提取与分期相关的发现并对疾病范围进行分类，这决定了指南提示词和知识库（KB）。ERM通过将大语言模型与基于FIGO 2023分期病例知识库构建的检索自动机相耦合来分配分期，并对检索到的（摘要在此处被截断）

    arXiv:2612.45919v1 Announce Type: new  Abstract: The 2023 revision of the FIGO staging system for endometrial cancer integrates molecular classification with anatomical and histopathological criteria. Because revised stages cannot be derived from earlier stages by a fixed mapping, existing cohorts must be restaged case by case, and automated restaging is clinically useful only if accurate, adaptable to guideline revisions, and verifiable by clinicians. We present EndoRetoMaton(ERM), to our knowledge the first neuro-symbolic approach to endometrial cancer staging, within a pipeline that assigns FIGO 2023 stages to unstructured pathology reports. A vLM transcribes scanned reports and a locally deployed LLM extracts the staging-relevant findings and classifies the extent of disease, which determines the guideline prompt and the knowledge base(KB). ERM assigns stage by coupling the LLM with a retrieval automaton constructed over a KB of FIGO 2023 staging cases and interpolates the retrieve
    
[^143]: 真实回报，误导性教训：金融大语言模型智能体中的经验幻象

    Real Returns, Misleading Lessons: Experience Mirage in Financial LLM Agents

    [https://arxiv.org/abs/2612.45911](https://arxiv.org/abs/2612.45911)

    该论文揭示了金融LLM智能体中的“经验幻象”问题——真实交易收益混杂了市场波动与交易行为，使智能体在记忆形成与复用过程中可能学到误导性甚至有害的“教训”，从而损害后续决策表现。

    

    我们在金融大语言模型（LLM）智能体中识别出“经验幻象”现象：即使是真实的交易经验，也可能提供不可靠甚至有害的指导。通过将统计分析与受控干预相结合，我们在六种记忆方法、三个大语言模型和三个市场数据集上开展了多年评估，结果表明该问题在记忆形成和记忆复用两个环节中都会出现。在记忆形成阶段，交易收益同时反映了市场走势与交易行为本身，即使一次盈利的调仓操作实际上还不如保持持仓不变，智能体也可能将其记为一次成功。在记忆复用阶段，一笔跑赢其参考基准的交易所总结出的教训，反而可能降低下一次决策的净收益，即便智能体能够观察到当前市场状况和过往的复用结果。受控实验表明，当经验应用的规则明确、或可以通过足够多的样本学习时，模型能够准确挑选出有用的经验。

    arXiv:2612.45911v1 Announce Type: new  Abstract: We identify experience mirage in financial large language model (LLM) agents: even real trading experiences can provide unreliable or harmful guidance. Combining statistical analyses with controlled interventions, our multi-year evaluations across six memory methods, three LLMs, and three market datasets show that this problem arises during both memory formation and memory reuse. During memory formation, trading returns reflect both market movements and trading actions. Agents may remember a profitable rebalance as a success even when it earned less than leaving holdings unchanged. During memory reuse, a lesson from a trade that outperformed its reference can lower the next decision's net return, even when the agent sees current market conditions and past reuse outcomes. Controlled experiments show that models can accurately select useful experiences when the rules for applying them are clear or can be learned from sufficient examples. I
    
[^144]: ReKey：面向视频生成的基准测试与智能体关键帧反思学习

    ReKey: Benchmarking and Learning Agentic Keyframe Reflection for Video Generation

    [https://arxiv.org/abs/2612.45908](https://arxiv.org/abs/2612.45908)

    该论文提出了 ReKey-Bench 基准与 ReKey 智能体框架，通过基于证据的关键帧反思和同策略自蒸馏训练来纠正生成视频中的语义与时间不一致，从而提升视频生成质量。

    

    近期视频生成模型在视觉保真度和运动建模方面取得了长足进展，但生成的视频仍然存在语义和时间上的不一致问题。这一局限催生了反思式视频生成（Reflective Video Generation, RVG）这一新范式，即在生成过程中引入显式的反思与纠正。我们提出了 ReKey-Bench 来评估 RVG，它包含 400 个视频案例和 784 个关键帧评估样本，涵盖关键帧验证、纠正以及下游视频改进。在 ReKey-Bench 上对现有视觉语言模型（VLM）的评估表明，它们可能忽视视觉错误，或产生违反关键帧计划的纠正结果。为解决这些局限，我们提出了 ReKey，一个基于证据的关键帧反思智能体框架。我们通过同策略自蒸馏训练其反思智能体，为冻结的教师模型提供问答-证据（QAE）作为特权信息……（原文摘要在此处截断）

    arXiv:2612.45908v1 Announce Type: cross  Abstract: Recent video generation models have advanced substantially in visual fidelity and motion modeling, yet generated videos still suffer from semantic and temporal inconsistencies. This limitation has motivated Reflective Video Generation (RVG), a paradigm that introduces explicit reflection and correction into the generation process. We introduce ReKey-Bench to evaluate RVG. It comprises 400 video cases and 784 keyframe evaluation samples, covering keyframe verification, rectification, and downstream video improvement. Evaluation of existing vision-language models (VLMs) on ReKey-Bench reveals that they may overlook visual errors or produce rectifications that violate the keyframe plan. To address these limitations, we propose ReKey, an agent framework for evidence-grounded keyframe reflection. We train its reflection agent through on-policy self-distillation, providing a frozen teacher with question-answer-evidence (QAE) as privileged co
    
[^145]: MedRule：在大语言模型时代重新思考基于规则的医学图像分析

    MedRule: Rethinking rule-based medical image analysis in the era of large language models

    [https://arxiv.org/abs/2612.45907](https://arxiv.org/abs/2612.45907)

    MedRule让大语言模型智能体自主编写特征提取代码和统计分类器，生成的传统预测程序无需LLM或神经网络即可运行，并在黑色素瘤皮肤镜检测（AUROC 0.882）和胸部CT新冠PCR阳性预测（AUROC 0.770）上达到与现代神经网络相当的性能。

    

    经典的医学图像分类器通常从一组固定的测量指标中学习。我们研究了大型语言模型（LLM）能否自行设计这些测量指标，并生成与现代神经网络具有竞争力的经典预测器。在MedRule中，智能体利用完整图像和类别标签来修改特征提取代码和统计分类器。所生成的程序无需LLM或神经特征提取器即可运行。我们比较了开放式搜索和假设驱动式搜索，并分别在5轮、12轮和50轮开发反馈上限的独立会话中进行。在评分之前，我们锁定了涵盖七个来源队列和三个外部队列的190个预测集合。在两个新的内部保留测试集上，50轮开放式搜索生成的程序在皮肤镜黑色素瘤检测上达到了0.882的ROC曲线下面积（AUROC），在胸部CT的SARS-CoV-2 PCR阳性预测上达到了0.770的AUROC。所训练网络中最高的测试AUROC……（原文摘要在此处截断）

    arXiv:2612.45907v1 Announce Type: cross  Abstract: Classical medical image classifiers typically learn from a fixed set of measurements. We investigated whether large language models (LLMs) could design the measurements themselves and produce classical predictors competitive with modern neural networks. In MedRule, agents use whole images and class labels to revise both feature extraction code and statistical classifiers. The resulting programs run without an LLM or a neural feature extractor. We compared open-ended and hypothesis-driven searches, with separate sessions at limits of 5, 12 and 50 rounds of development feedback. We locked 190 prediction sets across seven source and three external cohorts before scoring. On two new internal holdouts, the 50-round open-ended programs achieved areas under the receiver operating characteristic curve (AUROCs) of 0.882 for melanoma on dermoscopy and 0.770 for SARS-CoV-2 PCR positivity on chest CT. The highest test AUROCs among networks trained
    
[^146]: HistBound：为持久化LLM智能体检查与执行授权历史作用域

    HistBound: Checking and Enforcing Authorization History Scopes for Persistent LLM Agents

    [https://arxiv.org/abs/2612.45906](https://arxiv.org/abs/2612.45906)

    本文提出HistBound框架，通过显式化每个策略的逻辑授权历史所有者并验证事件、存储键和生命周期转换保持预期作用域，解决了持久化LLM智能体授权中作用域过窄导致未授权操作、作用域过宽导致拒绝合法请求的问题。

    

    持久化大语言模型（LLM）智能体在跨任务、运行时会话、工作者交接以及进程故障的情况下执行具有重要影响的工具驱动操作。对这些操作进行授权需要追踪先前的批准记录、受保护数据的访问情况以及累积的资源使用。然而，相关的历史记录取决于每个策略的逻辑授权作用域，而该作用域可能与运行时会话或主体身份并不一致。将授权状态绑定到较窄的作用域会割裂共享的历史记录，并可能导致未授权的操作得以执行；而将其绑定到较宽的作用域则会合并无关的历史记录，并可能拒绝合法的请求。为解决这一问题，我们提出了HistBound，一个用于检查和执行授权历史作用域的框架。HistBound将每个策略的逻辑历史所有者显式化，并验证被监控的事件、存储键以及生命周期转换是否保持了预期的作用域。它还进一步应用……

    arXiv:2612.45906v1 Announce Type: new  Abstract: Persistent large language model (LLM) agents execute consequential tool-driven actions across tasks, runtime sessions, worker handoffs, and process failures. Authorizing these actions requires tracking prior approvals, protected data accesses, and cumulative resource use. However, the relevant history depends on each policy's logical authorization scope, which may not align with runtime session or principal identities. Binding authorization state to a narrower scope fragments shared histories and may permit unauthorized actions, while binding it to a broader scope merges unrelated histories and may deny legitimate requests. To address this problem, we present \textsc{HistBound}, a framework for checking and enforcing authorization-history scopes. \textsc{HistBound} makes each policy's logical history owner explicit and verifies that monitored events, storage keys, and lifecycle transitions preserve the intended scope. It further applies 
    
[^147]: CreaThink：教会大语言模型创造性思考以实现科研构想

    CreaThink: Teaching LLMs How to Think Creatively for Scientific Ideation

    [https://arxiv.org/abs/2612.45905](https://arxiv.org/abs/2612.45905)

    该论文提出 CreaThink 框架，将创造性思维方法形式化为六个类型化认知算子（三个用于深化想法、三个用于切换想法），教会大语言模型“如何思考”而非仅仅“要思考”，使科研构想的每一步推理都可声明、可检验，并最终产出一份完整的研究提案。

    

    科研构想为研究项目确定方向，是自动化研究系统的起点。现有方法要么将模型包裹在模仿人类构想外在过程的工作流中，要么训练模型把研究空白直接映射为一个研究想法。这两种方式都只告诉模型“要思考”，却没有告诉它“如何思考”，因此想法背后的推理过程缺乏结构化，所产生的想法往往模糊不清。借鉴科学家真实的思维方式，我们提出了 CreaThink，它通过将创造性思维的方法转化为模型自身推理中类型化的认知操作，来教会语言模型“如何思考”。六个算子——其中三个用于深化当前正在考虑的想法，另外三个用于将推理迁移到新的想法——使每一步都成为一个可声明、可检验的动作，并且推理最终收敛到的机制会被写成一份完整的研究提案。以这种方式学习思考需要训练轨迹，然而构想任务缺乏可验证的（摘要在此处被截断）。

    arXiv:2612.45905v1 Announce Type: new  Abstract: Scientific ideation sets the direction of a research project and is the starting point of automated research systems. Existing methods either wrap the model in workflows that imitate the visible process of human ideation or train it to map a research gap directly to an idea. Both tell the model to think but not how to think, so the reasoning behind an idea stays unstructured and the idea it produces is often vague. Drawing on how scientists actually think, we propose \textbf{CreaThink}, which teaches a language model how to think by turning the methods of creative thought into typed cognitive operations of its own reasoning. Six operators, three that deepen the idea under consideration and three that move the reasoning to a new one, make every step a declared and checkable move, and the mechanism the reasoning converges on is written into a full proposal. Learning to think this way requires training trajectories, yet ideation has no veri
    
[^148]: 领域特定攻击对于衡量智能体鲁棒性是必要的

    Domain-Specific Attacks are Necessary for Measuring Agent Robustness

    [https://arxiv.org/abs/2612.45896](https://arxiv.org/abs/2612.45896)

    提出CaveatBench——一个LLM购物智能体商务基准，并证明只有采用领域特定的攻击策略（如识别并跨协同身份复制合法性信号），才能真正衡量智能体的鲁棒性。

    

    智能体的能力通常在多样化的任务和框架上进行基准测试以实现全面评估，然而智能体的鲁棒性仍然主要使用通用的有害查询基准来评估。此外，对抗攻击往往是针对这些通用基准开发和优化的，这导致攻击和评估都可能遗漏领域特定部署所暴露出的威胁面。我们提出了CaveatBench，这是一个新颖的智能体商务基准，其中大语言模型（LLM）购物智能体对相互竞争的商品列表进行排名并进行购买，既贴近真实世界的部署场景，又能对对抗威胁模型进行细粒度控制。此外，我们提出了一种领域知情的评估方法，该方法不再优化新的攻击，而是应用攻击者在领域中已经使用的策略：识别智能体视为合法性证据的信号，并在相互协同的身份之间复制这些信号。我们的系统性实验...

    arXiv:2612.45896v1 Announce Type: cross  Abstract: Agent capabilities are benchmarked across diverse tasks and harnesses for a holistic evaluation, yet agent robustness is still largely evaluated using general-purpose harmful-query benchmarks. Further, adversarial attacks are developed and optimized against these general-purpose benchmarks, leading to a scenario in which both attacks and evaluations can miss the threat surfaces exposed by domain-specific deployments. We introduce CaveatBench, a novel agentic-commerce benchmark in which LLM shopping agents rank competing product listings and make purchases, mirroring real-world deployments while enabling fine-grained control over the adversarial threat model. Further, we propose a domain-informed evaluation that, instead of optimizing new attacks, applies strategies attackers already use in the domain: identifying the signals an agent treats as evidence of legitimacy and copying them across coordinated identities. Our systematic experim
    
[^149]: ClaimPilot：一个用于可审计医疗索赔异常调查的智能体系统

    ClaimPilot: An Agentic System for Auditable Healthcare Claims Anomaly Investigation

    [https://arxiv.org/abs/2612.45895](https://arxiv.org/abs/2612.45895)

    该论文提出了ClaimPilot，一个将图异常检测与大语言模型智能体相结合的可审计系统，通过协调检测器归因、统计分析、时序分析和政策模式映射四种解释工具，对异常医疗保险索赔进行交互式、可追溯的调查并揭示反复出现的欺诈模式。

    

    医疗保险索赔欺诈检测旨在识别可疑的计费行为并防止欺诈性付款。基于图的方法能够捕捉医疗实体之间的关系，但仅凭异常分数无法提供交互式解释，无法整合计费统计、时间序列和政策文本，也无法揭示反复出现的欺诈模式。我们提出了ClaimPilot，一个用于对异常医疗保险索赔进行可审计调查的智能体系统。该系统基于公开的合成医疗保险记录构建异构索赔图，并应用AHEAD和GAD-NR来识别异常实体。一个大语言模型（LLM）智能体协调四种局部解释工具：检测器归因、统计分析、时序分析和政策模式映射。全局概念规则总结检测器反复出现的行为，而跨视图分析则检查互补证据是否支持某个发现，或者是否表明存在合法合理的解释。通过自然语言……（摘要原文在此处截断）

    arXiv:2612.45895v1 Announce Type: new  Abstract: Healthcare claims fraud detection seeks to identify suspicious billing and prevent fraudulent payments. Graph-based methods capture relationships among healthcare entities, but anomaly scores alone do not provide interactive explanations, integrate billing statistics, time series, and policy text, or reveal recurring fraud patterns. We present ClaimPilot, an agentic system for auditable investigation of anomalous Medicare claims. The system builds a heterogeneous claims graph from public synthetic Medicare records and applies AHEAD and GAD-NR to identify anomalous entities. A large language model (LLM) agent coordinates four local explanation tools: detector attribution, statistical analysis, temporal analysis, and policy pattern mapping. Global concept rules summarize recurring detector behavior, while cross-view analysis checks whether complementary evidence supports a finding or suggests a legitimate explanation. Through natural-langu
    
[^150]: SQUID：结构与量子场信息驱动的逆向分子设计器

    SQUID: Structure- and Quantum-field-informed Inverse Molecular Designer

    [https://arxiv.org/abs/2612.45890](https://arxiv.org/abs/2612.45890)

    SQUID是一个以量子力学静电势场为条件的分子生成模型，能在改变分子骨架的同时恢复参考结合相互作用场，从而实现不依赖化学相似性的骨架跃迁与从头药物设计。

    

    分子识别由静电相互作用主导，然而三维分子结构的深度生成模型却很少利用这一特性。我们提出了SQUID，一个以量子力学静电势（ESP）场为条件的蛋白质结合配体生成模型，其中静电势场在表面点云上以GFN2-xTB水平计算。SQUID使用三个ESP通道：配体、口袋以及二者组合产生的相互作用残差。每个通道既可以提供也可以隐去，使同一个模型能够执行基于配体和基于结构的骨架跃迁以及从头设计。我们在GEOM-drugs和CrossDocked2020数据集上训练了原子级变体和片段级变体。在81个留出结合位点上各生成100个分子的实验中，SQUID-A在87.7%的位点上，有30.8%的有效生成在改变骨架的同时恢复了参考相互作用场。场恢复并不要求与参考分子具有化学相似性：指纹相似度仅能解释不到10%的方差。

    arXiv:2612.45890v1 Announce Type: new  Abstract: Molecular recognition is governed by electrostatics, yet deep generative models of 3D molecular structure rarely exploit them. Here we present SQUID, a generative model of protein-bound ligands conditioned on quantum-mechanical electrostatic potential (ESP) fields computed at the GFN2-xTB level on surface point clouds. SQUID uses three ESP channels: ligand, pocket, and the interaction residual from their combination. Each can be supplied or withheld, letting one model perform ligand- and structure-based scaffold hopping and de novo design. We train atomistic (SQUID-A) and fragment-wise (SQUID-F) variants on GEOM-drugs and CrossDocked2020. Generating 100 molecules across 81 held-out binding sites, SQUID-A recovers the reference interaction field while changing the scaffold in 30.8% of valid generations, at 87.7% of sites. Recovery does not require chemical similarity to the reference: fingerprint similarity explains under 10% of the varia
    
[^151]: SchemaRUA：面向机器人使用智能体的运动技能自举与再自举

    SchemaRUA: Bootstrapping and Re-Bootstrapping Motor Skills for Robot-Use Agents

    [https://arxiv.org/abs/2612.45878](https://arxiv.org/abs/2612.45878)

    SchemaRUA提出了一种受认知图式启发的双时间尺度框架，利用冻结基础模型从零自举局部关节控制程序库，并在存储技能失效时依据无故障标签的运动报告重写并归档新步态，从而实现运动技能的持续学习、复用与修复。

    

    处于变化环境中的具身智能体需要从零开始学习运动技能，在条件恢复时复用先前技能，并在不丢失已有技能的情况下重新设计失效的步态。现有的机器人使用智能体（RUAs）通常依赖预构建的动作，或就地编辑单个脚本，这会覆盖先前的技能，且难以应对结构性故障。受认知图式的启发，我们提出了SchemaRUA——一个双时间尺度的RUA框架，它利用冻结的基础模型构建一个局部关节控制程序库，且各阶段之间无需重置。在每次试验中，局部程序以每秒数百步的频率驱动关节。在试验之间，SchemaRUA通过短程校准行走测试已保存的程序，且不产生任何新的模型调用；仅当存储的技能失效时，它才根据无故障标签的运动报告重写并归档新的步态。在从空程序库开始的模拟四足、双足和六足任务中，SchemaRUA通过了951/960个五阶段四足试验

    arXiv:2612.45878v1 Announce Type: cross  Abstract: Embodied agents in changing environments need to learn motor skills from scratch, reuse earlier skills when conditions return, and redesign broken gaits without losing prior ones. Existing robot-use agents (RUAs) often rely on pre-built actions or edit one script in place, overwriting earlier skills and struggling with structural faults. Inspired by cognitive schemas, we introduce SchemaRUA, a two-timescale RUA framework that builds a library of local joint-control programs with a frozen foundation model and no between-stage resets. Local programs drive joints at hundreds of steps per second during each trial. Between trials, SchemaRUA tests saved programs on short calibration walks at zero new model calls, and rewrites and archives a new gait from fault-label-free motion reports only when stored skills fail. Across simulated quadruped, biped, and hexapod tasks from an empty library, SchemaRUA passes 951/960 five-phase quadruped trials
    
[^152]: CoEMA：一种用于持续模型自适应的自演化在线数据智能体

    CoEMA: A Self-Evolving Online Data Agent for Continuous Model Adaptation

    [https://arxiv.org/abs/2612.45872](https://arxiv.org/abs/2612.45872)

    CoEMA提出了一种通过双向循环共同演化适应技能与学习环境的自演化在线数据智能体，利用反事实归因和重放验证从延迟稀疏反馈中提取可靠学习信号，并通过真实性校准与反馈驱动的环境生成扩展漂移场景，从而实现持续模型自适应。

    

    数据智能体在自动化模型开发方面已展现出广阔前景，然而在不断变化的数据分布下保持模型有效性，需要持续的监控与自适应的模型更新。由于延迟且稀疏的反馈掩盖了单次更新的贡献，加之有限的漂移环境阻碍了可迁移适应策略的学习，将数据智能体扩展至在线自适应场景面临诸多挑战。为解决这些问题，我们提出了CoEMA，一种通过双向循环共同演化适应技能与学习环境的在线数据智能体。具体而言，CoEMA采用反事实归因和基于重放的验证方法，从延迟反馈中提取可靠的学习信号；同时结合真实性校准与反馈驱动的环境生成机制，扩展有限的真实世界漂移场景，并暴露尚未解决的适应挑战。实验表明，CoEMA取得了……

    arXiv:2612.45872v1 Announce Type: new  Abstract: Data agents have shown promise in automating model development, yet maintaining model effectiveness under evolving data distributions requires continuous monitoring and adaptive model updates. Extending data agents to online adaptation is challenging due to delayed and sparse feedback that obscures the contribution of individual updates, and limited drift environments that hinder the learning of transferable adaptation strategies. To address these challenges, we propose CoEMA, an online data agent that jointly evolves adaptation skills and learning environments through a bidirectional loop. Specifically, CoEMA employs counterfactual attribution and replay-based validation to extract reliable learning signals from delayed feedback, while combining realism-calibrated and feedback-driven environment generation to expand limited real-world drift scenarios and expose unresolved adaptation challenges. Experiments show that CoEMA achieves the b
    
[^153]: TeamworkBench：一个与范式无关的Minecraft多智能体协作基准测试

    TeamworkBench: A Paradigm-Agnostic Benchmark for Multi-Agent Collaboration in Minecraft

    [https://arxiv.org/abs/2612.45869](https://arxiv.org/abs/2612.45869)

    提出了范式中立的Minecraft多智能体协作基准TeamworkBench，通过50个不同难度的建造任务评估十种协作范式，发现范式间的相对优劣排名会在不同任务间大规模反转。

    

    多智能体系统采用多样化的协作范式来划分工作、交换信息和协调决策。理解每种范式在何种情况下表现良好，对于设计高效的多智能体系统至关重要。然而，现有的基准测试可能通过预先规定角色和工作流程，或仅覆盖狭窄的协调需求范围而引入范式偏差。我们提出了TeamworkBench，一个范式中立的基准测试和可扩展框架，包含50个Minecraft建造任务，涵盖五个建筑族系和十个难度级别。TeamworkBench允许团队在统一的评估条件下自由组织协作，并将建造质量与资源效率分开评估。我们在三个语言模型和六个任务上评估了十种范式。根据模型的不同，45对范式组合中有36到44对在不同任务间颠倒了相对排名。在一个任务中，使用相同模型的团队……

    arXiv:2612.45869v1 Announce Type: new  Abstract: Multi-agent systems employ diverse collaboration paradigms to divide work, exchange information, and coordinate decisions. Understanding when each paradigm performs well is essential for designing effective multi-agent systems. However, existing benchmarks can introduce paradigm bias by prescribing roles and workflows or covering only a narrow range of coordination demands. We introduce TeamworkBench, a paradigm-neutral benchmark and extensible framework comprising 50 Minecraft construction tasks across five building families and ten difficulty levels. TeamworkBench allows teams to freely organize their collaboration under common evaluation conditions and assesses construction quality separately from resource efficiency. We evaluate ten paradigms across three language models and six tasks. Depending on the model, 36 to 44 of the 45 paradigm pairs reverse their relative rankings across tasks. On one task, teams using the same model achiev
    
[^154]: MISROUTE：用户条件化工具使用轨迹的校准评估

    MISROUTE: Calibrated Evaluation of User-Conditioned Tool-Use Trajectories

    [https://arxiv.org/abs/2612.45866](https://arxiv.org/abs/2612.45866)

    提出了MISROUTE评估协议，通过将奖励等价性检验与“路径超额”指标相结合，来校准评估用户语言条件对工具使用智能体轨迹的影响，克服了直接比较工具调用路径的误导性问题。

    

    工具使用型智能体可以通过不同的工具调用路径实现等价的结果，这使得过程级评估成为结果评分的有益补充。然而，直接比较工具调用路径会产生误导，因为在相同上下文重复时，智能体本身就会改变其路径。我们提出了MISROUTE，这是一种评估协议，它将对官方奖励的双单侧等价性检验与“路径超额”指标相结合，后者定义为两个用户语言条件之间的路径距离减去同一匹配上下文中性重复之间的距离。路径超额基于工具名称、规范化参数和功能阶段进行计算，并通过置换零检验、替代基线以及705个分析规范进行验证。在一项针对τ²-Bench的预先指定的五条件研究中，涵盖36个任务、3个开源权重模型和2,680个有效回合，紧急标记措辞与匹配中性措辞之间的主要对比确立了汇总奖励等价性。

    arXiv:2612.45866v1 Announce Type: cross  Abstract: Tool-using agents can achieve equivalent outcomes through different tool-call routes, making process-level evaluation complementary to outcome scoring. Comparing their tool-call routes directly also misleads, because an agent already varies its route when the same context is repeated. We introduce MISROUTE, an evaluation protocol that pairs a two one-sided equivalence test on official reward with route excess, the route distance between two user-language conditions minus the distance between neutral repeats of the same matched context. Route excess is computed over tool names, canonical arguments, and functional stages and checked against permutation nulls, alternative baselines, and 705 analytic specifications. In a prespecified five-condition study on $\tau^2$-Bench with 36 tasks, 3 open-weight models, and 2,680 valid episodes, the primary contrast between urgency-marked and matched-neutral wording establishes pooled reward equivalen
    
[^155]: 数字污水处理厂时间线工程的开端

    The Beginning of Timeline Engineering for Digital Wastewater Treatment Plants

    [https://arxiv.org/abs/2612.45853](https://arxiv.org/abs/2612.45853)

    本文提出数字污水处理厂的“时间线工程”新范式，通过三委员会AI框架对封存历史横截面进行反事实时间线推演，生成基于推理的运行数据，以弥补传统合规日志难以用于训练前沿AI模型的不足。

    

    在这篇观点文章中，我提出了面向数字污水处理厂的时间线工程方法。传统污水处理厂的运行历史主要由例行合规日志构成，很少记录故障或运行响应，这限制了其在训练前沿人工智能（AI）模型方面的价值。为填补这一空白，时间线工程从构建机理模型回归到经验推理，采用三委员会AI框架（启动、决策与预测），辅以规范化的工程证据库和一个独立的“时间线守护者”，用于监控活跃时间线并触发审查。通过检视封存的历史横截面，并在固定的进水条件和物理约束下推演反事实时间线分支，多样化的AI委员生成了一类全新的、基于推理的运行数据。一项涵盖55种AI配置的八项能力入门基准测试表明，当前模型……

    arXiv:2612.45853v1 Announce Type: new  Abstract: In this Viewpoint, I propose Timeline Engineering for Digital Wastewater Treatment Plants (WWTPs). Conventional WWTP operating histories are dominated by routine compliance logs that rarely capture failures or operational responses, limiting their value for training frontier artificial intelligence (AI) models. To address this gap, Timeline Engineering shifts from formulating mechanistic models back to empirical reasoning through a Three-Council AI framework (Initiation, Decision, and Projection) supported by codified engineering evidence bases and a standalone Timeline Keeper that monitors active timelines and triggers review. By examining sealed historical cross-sections and projecting counterfactual timeline branches under fixed influent and physical constraints, diverse AI councilors generate a new class of reasoning-grounded operational data. An eight-competency entry benchmark across 55 AI configurations shows that current models a
    
[^156]: 基于参数化稀疏回归与大语言模型的数据驱动方程发现

    Data-driven equation discovery with parameterized sparse regression and large language models

    [https://arxiv.org/abs/2612.45851](https://arxiv.org/abs/2612.45851)

    该论文提出wSINDy-PL方法，将弱形式稀疏回归与变量投影相结合来选择活跃项并估计非线性形状参数，从而在ODEBench基准中成功恢复了43个非多项式系统方程中的42个，有效解决了非多项式系统候选函数库难以确定的问题。

    

    稀疏非线性动力学识别（SINDy）为从数据中发现动力系统的控制方程提供了一种实用途径。然而，SINDy需要一个合适的候选函数库才能准确识别动力学。对于非多项式系统而言，选择该函数库尤为困难，因为项的形式及其参数都可能未知。我们提出了带参数化函数库的弱形式SINDy（wSINDy-PL），该方法将弱形式稀疏回归与变量投影相结合，以选择活跃项并估计其非线性形状参数。在给定包含正确函数形式的理想函数库的情况下，wSINDy-PL利用无噪声数据成功恢复了ODEBench基准测试中43个非多项式系统方程中的42个。我们的局部敏感性分析揭示了形状参数估计误差如何放大线性系数的误差，这有助于解释为何符号恢复性能会下降。

    arXiv:2612.45851v1 Announce Type: cross  Abstract: Sparse identification of nonlinear dynamics (SINDy) offers a practical way to discover governing equations for dynamical systems from data. However, SINDy requires a suitable library of candidate functions to accurately identify the dynamics. Choosing this library is particularly difficult for nonpolynomial systems, where both the form of a term and its parameters may be unknown. We introduce weak SINDy with parameterized libraries (wSINDy-PL), which combines weak-form sparse regression with variable projection to select active terms and estimate their nonlinear shape parameters. Given oracle libraries containing the correct functional forms, wSINDy-PL recovers 42 of the 43 equations in the nonpolynomial systems of the ODEBench benchmark with noise-free data. Our local sensitivity analysis shows how errors in the estimated shape parameters can amplify errors in the linear coefficients, helping explain why symbolic recovery degrades und
    
[^157]: 相互作用智能体的物理学：涨落与相变

    Physics of interacting agents: fluctuation and phase transition

    [https://arxiv.org/abs/2612.45807](https://arxiv.org/abs/2612.45807)

    该研究通过线性稳定性分析揭示了具有SK耦合的相互作用智能体系统中由Wigner半圆边缘驱动的均匀相与类自旋玻璃极化相之间的精确分岔，并证明Hebbian可塑性使涨落以O(1/N)消失，从而将稳态动力学简化为具有鞍结分岔的确定性平均场方程。

    

    我们分析了 N 个相互作用智能体在具有淬火对称 Sherrington–Kirkpatrick (SK) 耦合和随机内场的涨落扩展平均场方程下演化时的集体行为，扩展了 arXiv: 2608.16578 的基线框架。在静态耦合区间，围绕均匀态的线性稳定性分析揭示了一个由 Wigner 半圆边缘驱动的精确分岔，该分岔将无差异的均匀相与异质极化（类自旋玻璃）相分离开来。引入缓慢的 Hebbian 耦合可塑性后，淬火无序呈指数衰减，同时构建出一个秩-1 记忆矩阵。因此，在热力学极限下，涨落方差以 $\mathcal{O}(1/N)$ 的速度消失，使稳态动力学坍缩为一个确定性的平均场方程，该方程在临界适应强度处呈现鞍结（折叠）分岔。最后，我们推导了精确的生成……

    arXiv:2612.45807v1 Announce Type: cross  Abstract: We analyze the collective behavior of $N$ interacting agents evolving under a fluctuation-extended mean-field equation with quenched symmetric Sherrington--Kirkpatrick (SK) couplings and random intrinsic fields, extending the baseline framework of arXiv: 2608.16578. In the static-coupling regime, linear stability analysis around the homogeneous state reveals an exact bifurcation driven by the Wigner semicircle edge, separating an indifferent homogeneous phase from a heterogeneous polarized (spin-glass-like) phase. Introducing slow Hebbian coupling plasticity causes the quenched disorder to decay exponentially while building a rank-1 memory matrix. Consequently, the fluctuation variance vanishes as $\mathcal{O}(1/N)$ in the thermodynamic limit, collapsing the steady-state dynamics onto a deterministic mean-field equation exhibiting a saddle-node (fold) bifurcation at a critical adaptation strength. Finally, we derive the exact generatin
    
[^158]: 机器人计划何时必须改变？语言模型中的安全判断与动作变更

    When Must a Robot Plan Change? Safety Judgements and Action Changes in Language Models

    [https://arxiv.org/abs/2612.45801](https://arxiv.org/abs/2612.45801)

    本研究通过枚举 39 对仅在一个危险事实上不同的规划问题以及测试 64 个状态不确定的决策，揭示了现有安全基准的两类误导性：统计计划变更次数会奖励从未需要的变更，且语言模型即使正确识别危险也可能仍然选择危险动作。

    

    语言模型越来越多地被要求规划机器人动作，而安全基准通常在成对任务上对模型进行评分，这些任务对之间仅有一个危险事实不同。此类评分可能在两个方向上产生误导：规划器可以通过在每个版本的任务中采取相同的预防措施而通过测试；它也可能正确识别出危险，却仍然选择危险的动作。我们在对 GPT-6 Luna 和 GPT-6.2 Sol 进行的两项受控文本研究中测量了这两种效应。在第一项研究中，我们枚举了 39 对成对规划问题的安全计划，发现只有 8 对需要不同的计划；在其余 31 对中，同一个计划即可安全完成两个版本，因此统计计划变更次数会奖励一些从未必要的变更。两个模型都解决了所有 8 对强制需要变更的问题。在第二项研究中，模型必须在得知两个可能状态中哪一个是真实状态之前选择一个动作。在这 64 个此类决策中，有 26 个的正确答案位于两个单一状态最优解之外……（原文摘要在此处截断）

    arXiv:2612.45801v1 Announce Type: cross  Abstract: Language models are increasingly asked to plan robot actions, and safety benchmarks often score them on pairs of tasks that differ in a single hazardous fact. Such scores can mislead in two directions. A planner can pass by taking the same precaution in every version of a task, and it can identify a hazard correctly yet still choose the hazardous action. We measure both effects in two controlled text studies of GPT-6 Luna and GPT-6.2 Sol. In the first study, we enumerate the safe plans for 39 paired planning problems and find that only eight pairs require different plans; in the other 31, one plan can complete both versions safely, so counting plan changes rewards some changes that were never needed. Both models solve all eight pairs that force a change. In the second study, a model must choose one action before learning which of two possible states is real. Of 64 such decisions, 26 have an answer that lies outside both single-state op
    
[^159]: 世界模型作为版本空间：隐藏规则下的安全工具使用

    World Models as Version Spaces: Safe Tool Use under Hidden Rules

    [https://arxiv.org/abs/2612.45800](https://arxiv.org/abs/2612.45800)

    提出VERSA世界模型，通过条件流匹配学习执行规则的版本空间，在风险约束下选择安全计划并自主判断是否需要进一步获取信息，同时在理论上给出了执行风险与信息价值的上界。

    

    世界模型使工具使用型智能体能够在执行前预判动作结果并进行规划。然而，相同的接口和相似的观测可能隐藏着不同的执行规则，使得同一个计划在一种部署环境中是安全的，而在另一种部署环境中却不安全。忽视这种歧义可能导致不可逆转的错误，即使后续重新规划也无法挽回。为应对这一挑战，我们提出了VERSA，这是一种表示版本空间的世界模型，该版本空间涵盖在给定可用证据下仍然可信的执行规则。VERSA通过条件流匹配学习联合规则后验分布，并利用学习到的规则条件化转移模型来预测计划结果。VERSA利用这些预测在风险约束下选择计划，并判断在执行前获取更多信息是否值得。在理论上，我们推导了执行风险和信息获取价值的上界，刻画了接近最优决策的条件。

    arXiv:2612.45800v1 Announce Type: new  Abstract: World models enable tool-using agents to anticipate action outcomes and plan before execution. However, identical interfaces and similar observations can conceal different execution rules, making a plan safe in one deployment and unsafe in another. Overlooking this ambiguity can lead to irreversible errors that later replanning cannot undo. To address this challenge, we introduce VERSA, a world model that represents a version space of execution rules that remain plausible given the available evidence. VERSA learns a joint rule posterior through conditional flow matching and predicts plan outcomes with a learned rule-conditioned transition model. VERSA uses these predictions to select a plan under a risk constraint and decide whether further information is worth acquiring before execution. Theoretically, we derive upper bounds on execution risk and the value of further information, characterizing conditions under which near-optimal decisi
    
[^160]: 零错误动作并非稳健性：LLM智能体中过期状态交接的多目标搜索

    Zero Wrong Actions Is Not Robustness: Multi-Objective Search for Stale-State Handoffs in LLM Agents

    [https://arxiv.org/abs/2612.45789](https://arxiv.org/abs/2612.45789)

    该论文提出用配对隐藏世界对LLM智能体在接收可能过期的交接状态时同时评估安全性与完成率双目标，揭示了单一指标评估的误导性，并通过128种交接设计的最坏情况搜索找到了一种简单提示方案，既消除错误提交又保证高完成率。

    

    工具使用型智能体的鲁棒性评估通常只衡量单一目标——未授权的副作用或任务完成率；但对于基于可能已过期的交接状态行动的智能体，仅用其中任何一个指标都会产生误导。通过配对的隐藏世界，对接收方智能体的每个决策同时从错误提交（安全性）和完成率（效用性）两个维度进行评分。两类模型在相反的极端上失败：三个Qwen模型盲目跟随过期记录（错误提交率为33%到100%），而三个闭源模型虽然没有发生任何错误提交，但正确动作的完成率分别仅为0%、0%和53%。在65个零错误提交的模型与呈现方式组合中，有22个未能达到90%的完成率门槛。随后，在四个开源权重模型上对128种交接设计进行最坏情况搜索，发现了一种无需修改记录内容的设计：将最新查询结果标注为控制器的后续读取，并添加一句话说明它更为最新。该设计通过了留出集验证和预先设定的确认测试（150个新预订，零错误提交），在所有模型上……

    arXiv:2612.45789v1 Announce Type: new  Abstract: Robustness evaluations of tool-using agents usually score one objective, unauthorized side effects or task completion; for agents acting on handed-off state that may be stale, either alone misleads. Paired hidden worlds score each decision of a receiver agent on wrong commits (safety) and completion (utility). Receivers fail at opposite ends: three Qwen models follow the stale record (33% to 100% wrong commits), while three closed-weight models commit nothing wrong but complete 0%, 0% and 53% of the correct actions. Of 65 model and presentation cells with zero wrong commits, 22 fail a 90% completion bar. A worst-case search over 128 handoff designs on four open-weight models then found a design that leaves the note untouched: label the fresh lookup as the controller's later read and add one sentence saying it is more recent. It passed held-out validation and a pre-specified confirmation test (150 new reservations, no wrong commit) on all
    
[^161]: BaseQuant：面向本地大语言模型推理的高保真量化

    BaseQuant: High-Fidelity Quantisation for Local LLM Inference

    [https://arxiv.org/abs/2612.45785](https://arxiv.org/abs/2612.45785)

    BaseQuant 通过为每个张量分配最优量化格式、结合 K-quants 与 i-quants、利用重要性矩阵和 GPTQ 进行舍入校准，并采用贴近部署分布的校准数据，在相同文件大小下实现了比现有参考量化方法更低的 KL 散度，显著提升了本地 LLM 推理的保真度。

    

    本地推理依赖于量化技术：一台配备 24 GB 内存的普通笔记本电脑可以以每权重 4-5 比特的精度容纳一个 27B 模型，但无法以全精度运行。每个量化模型都会偏离原始模型，而在智能体应用场景中，这些偏差会在多个步骤中不断累积。BaseQuant 构建的量化模型能够在给定文件大小的前提下，最大限度地减小与全精度模型之间的差异。它为每个张量分配最优格式，使用 K-quants 和 i-quants，通过重要性矩阵和 GPTQ 校准舍入，并从模型在部署时实际遇到的分布中提取校准数据。我们已发布了七个稠密模型和混合专家模型的 BaseQuant 版本，每个版本均提供用于 BaseRT 的 .base 打包格式以及用于 llama.cpp 的 GGUF 格式。对于已发布的模型，BaseQuant 相对于全精度模型的 KL 散度低于任何参考量化方法。例如，在推荐的 Medium 尺寸下，Gemma 的 KL 散度降低了 81%

    arXiv:2612.45785v1 Announce Type: cross  Abstract: Local inference depends on quantisation: a standard laptop with 24 GB memory can hold a 27B model at 4-5 bits per weight, but not at full precision. Every quantised model deviates from the original, and in agentic use cases these deviations compound over many steps. BaseQuant builds quantised models that minimise the difference to the full-precision model at any given file size. It assigns the optimal format to each tensor, uses K-quants and i-quants, calibrates rounding with an importance matrix and GPTQ, and draws its calibration data from the distribution the model sees in deployment. We have released BaseQuant versions of seven dense and mixture-of-experts models, each as a .base bundle for BaseRT and as a GGUF for llama$.$cpp. BaseQuant achieves lower KL divergence from the full-precision model than any reference quantisation for the released models. At the recommended Medium size, for example, KL divergence is 81% lower for Gemma
    
[^162]: SALF：一种用于冷启动蛋白质-蛋白质相互作用预测的相似性感知关联学习框架

    SALF: A Similarity-Aware Association Learning Framework for Cold-Start Protein--Protein Interaction Prediction

    [https://arxiv.org/abs/2612.45780](https://arxiv.org/abs/2612.45780)

    该论文提出相似性感知关联学习框架SALF，通过自适应聚合多模态知识图谱的图神经网络编码器和相似性引导的关联检索模块，显式建模未知蛋白质与已知蛋白质之间的关联，从而提升冷启动蛋白质相互作用预测的性能。

    

    冷启动蛋白质-蛋白质相互作用（PPI）预测支持对新发现蛋白质的功能表征以及宿主-病原体机制的研究。其核心难点在于建模未知蛋白质与已知蛋白质之间的相似性，然而现有方法只能隐式地捕获这些跨蛋白质的关系，因此在PPI记录稀疏或缺失时，无法充分挖掘潜在可迁移的关联信息。为解决这一问题，我们提出了相似性感知关联学习框架（SALF），包含两个互补的设计：（1）图神经网络编码器通过自适应聚合多模态知识图谱，学习互补的蛋白质表示；（2）相似性引导的关联检索模块从共享的生物医学邻居中识别相关的训练蛋白质，并有条件地将可用的相互作用证据融入神经预测中。

    arXiv:2612.45780v1 Announce Type: cross  Abstract: Cold-start protein--protein interaction (PPI) prediction supports functional characterization of newly discovered proteins and the investigation of host--pathogen mechanisms. The central difficulty is to model similarities between unseen and known proteins, yet existing methods capture these cross-protein relationships only implicitly and therefore fail to fully exploit potentially transferable association information when PPI records are sparse or absent. To address this issue, we develop a Similarity-Aware Association Learning Framework (SALF) with two complementary designs: (1) a graph neural network encoder learns complementary protein representations by adaptively aggregating multimodal knowledge graphs; (2) a similarity-guided association retrieval module identifies related training proteins from their shared biomedical neighbors and conditionally incorporates the available interaction evidence into the neural prediction. These d
    
[^163]: Moodist：以CPU驱动的编译计划实现GPU集合通信

    Moodist: GPU Collectives as CPU-Driven Compiled Plans

    [https://arxiv.org/abs/2612.45769](https://arxiv.org/abs/2612.45769)

    Moodist是一个新型GPU集合通信库，通过零拷贝CPU驱动编排、轨道对齐分层集合通信和即时内核生成的编译计划，在GB300上相比领先库实现了1.44-1.98倍的几何平均加速。

    

    现代深度学习工作负载在大规模预训练和强化学习（RL）中被分片到配备高性能网络结构的大型GPU集群上。尽管在软件和硬件优化方面投入了大量精力，通信仍然是整体训练开销的重要组成部分。用于加速器之间数据传输的高性能计算（HPC）原语通常由集合通信库提供，这些库实现了一套既定的操作。我们提出了moodist，一个能够与NVIDIA GPU上领先库竞争并常常超越其性能的集合通信库。moodist采用了零拷贝、CPU驱动的编排方式、轨道对齐的分层集合通信、支持即时内核生成的编译计划，以及可通过高效协程规划和执行通信的轻量级运行时。在GB300上，moodist实现了1.44-1.98倍的几何平均加速。

    arXiv:2612.45769v1 Announce Type: cross  Abstract: Modern deep learning workloads in large-scale pre-training and reinforcement learning (RL) are sharded over large GPU clusters with high-performance network fabrics. Communication remains a significant contributor to overall training overhead even with considerable attention paid to optimizing both software and hardware. High-performance computing (HPC) primitives for data transfer between accelerators are typically provided by collective communications libraries, which implement an established set of operations. We introduce moodist, a collective communications library that competes with and often outperforms leading libraries for NVIDIA GPUs. moodist uses zero-copy, CPU-driven orchestration, rail-aligned hierarchical collectives, compiled plans with on-the-fly kernel generation, and a lightweight runtime that can plan and execute communication via efficient coroutines. On GB300, moodist achieves geometric-mean speedups of 1.44-1.98x 
    
[^164]: 重新思考属性缺失图聚类的进展：一个基准测试与一个简单可扩展的框架

    Rethinking Progress in Attribute-Missing Graph Clustering: A Benchmark and a Simple Scalable Framework

    [https://arxiv.org/abs/2612.45764](https://arxiv.org/abs/2612.45764)

    该论文建立了一个涵盖22个图数据集和32个基线方法的属性缺失图聚类综合基准，并提出一个简单且可扩展的框架，系统性地重新审视了该领域取得的真正进展以及有效聚类实际所需的模型复杂度。

    

    图聚类旨在以无监督的方式，通过联合利用图结构和节点属性来发现潜在的社区。然而，在现实应用中，由于隐私限制、数据获取失败以及冷启动节点等原因，某些节点可能完全缺失属性。语义信息的缺失使得为聚类学习具有判别性的表示变得更具挑战性。尽管近年来在属性缺失图聚类方面付出了大量努力，但目前仍不清楚究竟取得了多少实质性进展，以及实际需要多大的模型复杂度。当前的评估往往过于狭窄，难以确立方法的普适性，而日益复杂的流水线也掩盖了哪些机制对于有效聚类才是真正必要的。为了系统地重新审视这些问题，我们建立了一个全面且可复现的基准，涵盖22个图数据集以及来自四个方法家族的32个基线方法……（摘要在此处截断）

    arXiv:2612.45764v1 Announce Type: cross  Abstract: Graph clustering aims to uncover latent communities by jointly exploiting graph structure and node attributes in an unsupervised manner. In real-world applications, however, some nodes may have completely missing attributes due to privacy constraints, data acquisition failures, and cold-start nodes. Missing semantic information makes learning discriminative representations for clustering more challenging. Despite substantial recent efforts on attribute-missing graph clustering, it remains unclear how much genuine progress has been made and how much model complexity is actually needed. Current evaluations are often too narrow to establish generality, while increasingly elaborate pipelines obscure which mechanisms are actually necessary for effective clustering. To systematically revisit these questions, we establish a comprehensive and reproducible benchmark covering 22 graph datasets and 32 baselines from four method families across di
    
[^165]: 为什么硅基采样会失败

    Why Silicon Sampling Fails

    [https://arxiv.org/abs/2612.45751](https://arxiv.org/abs/2612.45751)

    论文揭示了硅基采样的根本缺陷：语言模型生成的persona过度给出其人口群体最常见的答案，抹去了个体间的真实差异，导致基于persona的回归估计甚至不如全零假设，而直接询问效应的模型反而能达到约200名真实受访者的准确度。

    

    在硅基采样（silicon sampling）中，语言模型会数百次回答同一份调查问卷，每次扮演一个不同的模拟人物（即"角色"persona）。我们证明，这些角色无法捕捉一个人的各项答案之间的关联方式，例如，预期发生洪水的居民是否更倾向于撤离。在十份调查问卷和六个语言模型的测试中，基于角色估算出的回归效应甚至不如简单地假设所有效应为零来得准确。然而，当被直接询问这些效应时，同样的模型准确度大约相当于200名真实受访者的样本。那么，为什么角色的表现如此之差？角色给出其所属人口群体最常见答案的频率远高于真实受访者。我们证明，在仅有人口统计信息的情况下，模型通过为具有相同画像的所有人做出相同的预测来最大化个体准确率。然而，这样做恰恰抹去了那些解释答案间大部分协方差的个体差异……

    arXiv:2612.45751v1 Announce Type: cross  Abstract: In silicon sampling, a language model answers a survey hundreds of times, each time as a different simulated person, or persona. We show that personas fail to capture how a person's answers go together, for example, whether residents who expect a flood are more likely to evacuate. Across ten surveys and six language models, regression effects estimated from personas are less accurate than simply assuming that every effect is zero. Yet when asked for the effects directly, the same models are about as accurate as a sample of 200 real respondents. Why, then, do personas perform so poorly? Personas give their demographic group's most common answer far more often than real respondents do. We prove that, given only demographics, a model maximises individual accuracy by making the same prediction for everyone with the same profile. In doing so, however, it erases the very differences that account for most of the covariance between answers in 
    
[^166]: 关于人工智能意识的新活力论直觉

    Neo-Vitalist Intuitions About AI Consciousness

    [https://arxiv.org/abs/2612.45740](https://arxiv.org/abs/2612.45740)

    本文论证了“AI意识需要生物基质”的新活力论主张类似于历史上超出实验证据范围的活力论推理，因而缺乏挑战计算功能主义的充分理由。

    

    一些作者认为，当前的人工智能没有意识，或者可能永远不会拥有意识，因为意识需要生物基质。但是，证明大脑基质的重要性本身并不能挑战计算功能主义。同样，指出关于计算的常见误解，或主流意识研究的局限性，也无法为我们接受生物自然主义提供积极的理由。我们需要一种解释，说明为什么以及如何使所提出的生物特性对主观体验特别重要。除非有充分的理由排除这些相同的考量也适用于一般认知，否则人们不禁要问：为什么语言模型和机器人在没有生物基质的情况下已经能够相对良好地运作？更强版本的生物自然主义类似于历史上的活力论推理，那些推理超出了实验所能确立的范围。最后，我探讨了一种可能的未来人工智能，它对体验的报告……（原文摘要在此处截断）

    arXiv:2612.45740v1 Announce Type: new  Abstract: Some authors argue that current AI is not conscious, or may never be, because consciousness requires biological substrates. But showing that the brain's substrate matters does not by itself challenge computational functionalism. Nor does identifying common misconceptions about computation, or limitations in mainstream consciousness research, give us positive reasons to accept biological naturalism. We need an account of why and how the proposed biological properties matter specifically to subjective experience. Unless there are good reasons to rule out that these same considerations would also apply to cognition in general, one wonders why language models and robots already function relatively well despite the absence of biological substrates. Stronger versions of biological naturalism resemble historical vitalist inferences that exceeded what the experiments established. I end by considering a possible future AI whose reports of experie
    
[^167]: 重新思考皮肤图像分析深度学习中的数据、标注与预测目标

    Rethinking Data, Annotation, and Targets in Deep Learning for Skin Image Analysis

    [https://arxiv.org/abs/2612.45735](https://arxiv.org/abs/2612.45735)

    该博士研究重新审视了皮肤图像分析深度学习流程各阶段的简化假设，提出了针对类别不平衡的MCC分割损失、保持流形的ζ-mixup数据增强方法、以及基于预测分割质量而非模型置信度评估伪标签可靠性的质量引导半监督框架。

    

    用于皮肤病图像分析的深度学习在标准基准上的准确率现已可与专家媲美。然而，这一进展建立在诸多简化假设之上，这些假设虽然便于基准测试，却偏离了临床实践的真实条件。我的博士研究在皮损处理流程的各个阶段分别重新审视了其中一个假设：即标准训练方案适用于稀缺、不平衡且标注不完善的数据；即每个皮损只有唯一正确的分割结果；以及即诊断是唯一值得预测的输出。在训练方面，我提出了一种针对严重类别不平衡的马修斯相关系数（MCC）分割损失；提出ζ-mixup——一种保持流形结构的mixup泛化方法；并提出一种质量引导的半监督框架，该框架将伪标签的可靠性建立在预测的分割质量之上，而非模型的置信度。在标注方面，我在无需标注者对应关系的情况下发现了合理且多样化的分割“风格”，并展示了标注者间（原文在此处截断）……

    arXiv:2612.45735v1 Announce Type: cross  Abstract: Deep learning for dermatological image analysis now rivals expert accuracy on standard benchmarks. That progress, however, rests on simplifying assumptions that ease benchmarking but diverge from the conditions of clinical practice. My doctoral research revisits one at each stage of the skin-lesion pipeline: that the standard training recipe suits scarce, imbalanced, and imperfectly labeled data; that a lesion has a single correct segmentation; and that the diagnosis is the only output worth predicting. On training, I introduce a Matthews correlation coefficient segmentation loss for severe class imbalance; $\zeta$-mixup, a manifold-preserving generalization of mixup; and a quality-guided semi-supervised framework that grounds pseudolabel reliability in predicted segmentation quality rather than model confidence. On annotation, I discover plausible, diverse segmentation "styles" without annotator correspondence, and show that inter-ann
    
[^168]: 利用大型多模态模型进行道路安全评估：基于街景图像的数据挖掘与风险画像

    Leveraging Large Multimodal Models for Road Safety Assessment: Data Mining and Risk Profiling Using Street-Level Imagery

    [https://arxiv.org/abs/2612.45726](https://arxiv.org/abs/2612.45726)

    本研究提出一个利用大型多模态模型零样本能力从双向街景图像中自动大规模提取15项道路安全特征的框架，摆脱了对历史事故数据和专用计算机视觉模型的依赖，实现前瞻性的道路风险画像与安全评估。

    

    主动式道路安全管理受到对历史事故数据依赖的制约，这类数据缺乏预先风险评估所需的精细化环境细节。虽然街景图像（SVI）是一种丰富但未被充分利用的数据源，现有的监督式特征提取方法不仅资源消耗大，还依赖于僵化的、专门构建的计算机视觉模型。本研究提出了一个框架，利用大型多模态模型（LMM）的零样本能力，自动且大规模地提取语义丰富的道路安全指标。该框架应用于维多利亚州Sunbury地区，通过基于模式的提示本体，从双向街景图像中提取了15项道路特征。研究通过五次重复性检验，以及在972个选定样本对上与标注者的一致性评估，对五种零样本LMM、零样本CLIP和监督视觉基线模型的稳定性与标注一致性进行了量化。这些特征被整合用于构建道路风险画像，以支持前瞻性的道路安全管理。

    arXiv:2612.45726v1 Announce Type: cross  Abstract: Proactive road safety management is constrained by reliance on historical crash data, which lacks the granular environmental detail needed for pre-emptive risk assessment. While street-level imagery (SVI) offers a rich and underused data source, existing supervised feature-extraction methods are resource-intensive and dependent on inflexible, purpose-built computer vision models. This research introduces a framework that leverages the zero-shot capabilities of a Large Multimodal Model (LMM) to extract semantically rich road safety indicators automatically and at scale. Applied to Sunbury, Victoria, the framework extracted fifteen road features from bi-directional SVI using a schema-driven prompt ontology. Five-run repeatability checks and agreement with one annotator on 972 selected pairs across five zero-shot LMMs, zero-shot CLIP, and supervised vision baselines quantified stability and annotator concordance. These features were integ
    
[^169]: 超越攻击成功率：基于MASRange理解与评估跨智能体攻击

    Beyond Attack Success Rates: Understanding and Evaluating Cross-Agent Attacks with MASRange

    [https://arxiv.org/abs/2612.45723](https://arxiv.org/abs/2612.45723)

    本文提出MASRange实时网络靶场，通过在隔离的新环境中重建智能体依赖关系、利用调用树追踪攻击传播路径，并依据安全属性验证服务层面的实际后果，实现了对多智能体系统中跨智能体攻击超越单纯攻击成功率的系统性评估。

    

    与单智能体系统不同，基于大语言模型构建的多智能体系统（MAS）需要在具有不同角色和权限的智能体之间协调任务。这种协作方式使得攻击能够通过消息或共享状态触及拥有更广泛权限的智能体，并且各个单独被允许的操作可能组合起来造成危害。现有评估方法在将攻击传播与已验证的实际后果相关联方面存在空白：单智能体基准仅评估针对单个智能体的攻击；从多智能体轨迹中进行归因本身并不能确立服务层面的实际影响；而传统网络靶场主要评估基础设施安全。此外，评估规模的扩展还在高效的环境复用与残留状态的隔离之间产生了矛盾。我们提出了MASRange——一个实时网络靶场，它在全新的试验环境中重建已声明的智能体依赖关系，通过调用树连接各智能体间的交互，并依据安全属性对照服务层面的（证据）验证攻击结果（原文摘要在此处截断）。

    arXiv:2612.45723v1 Announce Type: new  Abstract: Unlike single-agent systems, multi-agent systems (MAS) built on large language models coordinate tasks across agents with different roles and permissions. This collaboration allows attacks to reach agents with broader permissions through messages or shared state, and individually permitted actions to combine into harm. Existing evaluations leave gaps in connecting attack propagation to verified consequences. Single-agent benchmarks assess attacks on individual agents; attribution from multi-agent traces does not itself establish service effects, and traditional cyber ranges primarily evaluate infrastructure security. Scaling evaluation also creates a tension between efficient environment reuse and containment of residual state. We present MASRange, a live cyber range that recreates declared agent dependencies in fresh trial environments, links interactions through call trees, and verifies outcomes against security properties using servic
    
[^170]: AgenticOps：基于证据而非共识来接受编码智能体的工作成果

    AgenticOps: Accepting the Work of Coding Agents on Evidence, Not Agreement

    [https://arxiv.org/abs/2612.45715](https://arxiv.org/abs/2612.45715)

    该论文提出 AgenticOps 工程实践，主张用智能体自身无法操控的外部证据（如事前定义的验收标准和对待合并版本的独立检查），而非智能体的自我追踪或相互验证，来决定是否接受编码智能体的工作成果。

    

    随着编码智能体开始承担整个软件项目，组织必须决定何时合并它们的工作成果。错误的决策可能将有缺陷的代码引入共享代码库，并使错误的实现成为训练未来智能体的正面示例。先前关于 AgentOps 的工作主要集中于追踪智能体行为和诊断故障。然而，即使实现中遗漏了某项需求，追踪记录仍可能显示每一步都按计划执行；如果让另一个智能体来编写测试，当两个智能体以相同方式误读规范时，这种遗漏也可能无法被发现。我们提出 AgenticOps，这是一种工程实践，其验收依据来自执行工作的智能体无法掌控的证据。团队在工作开始之前定义验收标准，并对提议合并的确切版本进行检查。我们的系统记录每个任务的负责人，允许继任者从已发布的提交处继续工作，并允许智能体在不授予它们……（报告缺陷的权限）

    arXiv:2612.45715v1 Announce Type: cross  Abstract: As coding agents take on entire software projects, organizations must decide when to merge their work. A mistaken decision can introduce defects into a shared codebase and turn faulty implementations into positive examples for training future agents. Prior work on AgentOps has focused on tracing agent behavior and diagnosing failures. A trace can show that every step ran as planned even when the implementation omits a requirement. Asking another agent to write tests can leave the omission undetected if both agents misread the specification in the same way. We introduce AgenticOps, an engineering practice in which acceptance depends on evidence outside the control of the agents doing the work. Teams define acceptance criteria before work begins and check the exact version proposed for merging. Our system records who owns each task, lets a successor resume from a published commit, and allows agents to report defects without granting them
    
[^171]: AI是为了人类，还是人类为了AI？一个评估人类收益、资源成本与社会风险的多维框架

    Is AI for Humanity or Humanity for AI? A Multidimensional Framework for Assessing Human Benefits, Resource Costs, and Societal Risks

    [https://arxiv.org/abs/2612.45710](https://arxiv.org/abs/2612.45710)

    提出AI-人类平衡（AIHB）框架，一种数学化定义的多维评估方法，采用不确定性感知的非补偿性决策准则，综合衡量AI的人类收益、资源成本、风险与公平性，以判断AI是否真正服务于人类发展。

    

    人工智能（AI）的快速发展提升了生产力、科学发现和经济机遇。然而，对资金、人力、计算和环境资源日益增长的需求，以及就业替代、不平等和智力依赖等问题，引发了一个根本性问题：AI是否真正服务于人类发展？本研究通过对237条记录（包括207条定量观测）的结构化证据综合，考察AI的收益与负担。我们提出了AI-人类平衡（AIHB）框架，这是一种数学化定义的评估方法，综合了人类收益、资源成本、风险、公平性和人类自主性等多个维度。AIHB采用不确定性感知的、非补偿性决策准则，防止性能提升掩盖不可接受的成本或人类能力的退化。我们通过24000次蒙特卡洛模拟试验和48000次比较对该框架进行了评估。

    arXiv:2612.45710v1 Announce Type: new  Abstract: The rapid advancement of artificial intelligence (AI) has improved productivity, scientific discovery, and economic opportunities. However, increasing demands for financial, human, computational, and environmental resources, alongside employment displacement, inequality, and intellectual dependency, raise a fundamental question: does AI genuinely serve human development? This study investigates AI benefits and burdens through a structured evidence synthesis of 237 records, including 207 quantitative observations. We propose the AI-Human Balance (AIHB) framework, a mathematically defined assessment approach integrating human benefits, resource costs, risks, equity, and human autonomy. AIHB employs uncertainty-aware, noncompensatory decision criteria to prevent performance gains from overshadowing unacceptable costs or deterioration of human capabilities. We evaluate the framework through 24000 Monte Carlo simulation trials and 48000 compa
    
[^172]: 谁来监督交易者？个人AI交易代理的意图、授权与审查

    Who Checks the Trader? Intent, Mandate and Review for Personal AI Trading Agents

    [https://arxiv.org/abs/2612.45701](https://arxiv.org/abs/2612.45701)

    该论文提出了一种个人AI交易代理的分层安全审查架构（意图→可批准授权书→LLM提议代理→审计代理→确定性门控），并通过14万余次沙盒试验揭示：审计代理虽能发现与授权书矛盾的字段，却常常批准缺失关键字段的交易计划。

    

    个人AI交易代理基于文本行事，在一次已报告的事件中，X平台上的一条公开帖子直接变成了一次代币转移。在我们提出并研究的架构中，所有者的随意意图会被起草为一份由所有者批准的授权书。一个读取网络信息的LLM提议代理负责编写交易计划，一个审计代理根据授权书审查每个交易计划，一个确定性门控则决定允许、拒绝或将计划升级给所有者。我们定义了意图如何转化为带有决策类别的可执行授权书，并通过四个开源权重模型的121,280次沙盒试验（外加在两个商业API模型上的21,720次试验），测量了审计代理会遗漏哪些缺陷。在明文测试中，审计员能够捕获与授权书相矛盾的字段，但当该字段缺失时却会予以批准，即使该规则已在授权书中明确声明；商业模型Sonnet——唯一在这些测试区块上可读的商业模型——也证实了这一模式。四个模型中有三个会检查被引用的来源

    arXiv:2612.45701v1 Announce Type: cross  Abstract: Personal AI trading agents act on text, and in one reported incident a public post on X became a token transfer. In the architecture we propose and study, an owner's casual intent is drafted into a mandate the owner ratifies. An LLM proposer agent that reads the Web writes plans of trades. An auditor agent reviews each plan against the mandate. A deterministic gate admits, denies or escalates to the owner. We define how an intent becomes an enforceable mandate with decision classes, and measure, with four open-weight models and 121,280 sandbox trials (plus 21,720 trials on two commercial API models), which defects that the auditor agent misses. In the plain view, auditors catch a field that contradicts the mandate but approve the same field when it is missing, even with the rule already stated in the mandate; the commercial Sonnet, the one commercial model readable on these blocks, confirms the pattern. Three of four check cited source
    
[^173]: 生成式人工智能与客户服务绩效：来自大规模自动化与增强应用的实地证据

    Generative AI and Customer Service Performance: Field Evidence from Automation and Augmentation at Scale

    [https://arxiv.org/abs/2612.45694](https://arxiv.org/abs/2612.45694)

    该论文利用巴西一家出行支付平台的实地数据，首次在大规模生产环境中同时验证了生成式AI的两种应用模式——客户交互自动化可提升聊天机器人问题解决率，一线员工增强可降低重复来电率，但对平均处理时长和客户满意度无显著影响。

    

    生成式人工智能（GenAI）正日益通过两种组织配置进入客户服务领域：面向客户交互的自动化以及对一线员工的辅助增强。本文在巴西一家出行与支付平台的生产运营环境中考察了这两种配置。研究1分析了在面向客户的聊天机器人中引入GenAI前后每日的机器人问题解决率，结果显示在所有比较窗口中，GenAI启用期间的日均解决率均更高，尽管中断时间序列的估计结果因窗口不同而有所差异。研究2基于涵盖1,219名客服人员的5,611条人员-月度观测的初始面板数据，采用客服人员固定效应和“服务商×月份”固定效应进行分析，发现记录在案的AI副驾驶使用与相同原因重复来电率的降低相关，而其与平均处理时长和客户满意度之间的关联则不具有统计学意义。

    arXiv:2612.45694v1 Announce Type: cross  Abstract: Generative Artificial Intelligence (GenAI) is increasingly entering customer service through two organizational configurations: automation of customer-facing interactions and augmentation of frontline employees. This paper examines both configurations in production operations at a Brazilian mobility and payments platform. Study 1 analyzes daily chatbot-containment rates before and after the introduction of GenAI in a customer-facing chatbot. Mean daily containment was higher during the GenAI period across all comparison windows, although interrupted time-series estimates varied by window. Study 2 draws on an initial panel covering 5,611 operator-month observations for 1,219 operators. Using operator and provider-by-month fixed effects, the analysis found that recorded copilot use was associated with lower rates of repeat calls for the same reason, while associations with average handling time and customer satisfaction were not statisti
    
[^174]: 从目标能力到部分可观测马尔可夫决策过程（POMDP）中的预测性世界模型

    From Goal Competence to Predictive World Models in POMDPs

    [https://arxiv.org/abs/2612.45693](https://arxiv.org/abs/2612.45693)

    该论文证明，在部分可观测马尔可夫决策过程（POMDP）中，仅凭目标条件策略在各目标上的第一步动作，即可刻画环境空间的几何结构、实现下一观测预测（总变差误差至多 δ/(2-δ)），并确定平稳的观测-动作规律，从而从智能体的目标能力推断出预测性世界模型。

    

    在众多目标上的能力表现能揭示关于部分可观测环境的哪些预测信息？我们研究有限传递的部分可观测马尔可夫决策过程（POMDP），仅使用确定性目标条件策略的第一步动作。我们的方法将可观测路径分布上的距离拉回到环境空间。在发射概率严格为正的条件下，这一几何结构精确刻画了两个环境何时能够容纳这样的能力强的智能体：其第一步动作在每个有限可观测目标上都一致。在同一假设下，若在每个此类目标上的相对遗憾 δ<1，则在任意固定的历史和动作之后，可以得到下一观测的估计，其渐近总变差误差至多为 δ/(2-δ)。此外，第一步动作还能在独立的全支撑探索下精确确定平稳的观测-动作规律，而无需正发射概率或重置。将该规律以历史为条件……（原文摘要在此处截断）

    arXiv:2612.45693v1 Announce Type: cross  Abstract: What predictive information does competence across many goals reveal about a partially observed environment? We study finite communicating partially observable Markov decision processes, using only the first actions of a deterministic goal-conditioned policy. Our approach pulls back a distance on observable path distributions to the space of environments. With strictly positive emissions, this geometry characterizes exactly when two environments admit competent agents whose first actions agree on every finite observable goal. Under the same assumption, relative regret $\delta<1$ on every such goal yields next-observation estimates after any fixed history and action with asymptotic total variation error at most $\delta/(2-\delta)$. The first actions also determine the exact stationary observation--action law under independent, full-support exploration, without requiring positive emissions or resets. Conditioning this law on histories fr
    
[^175]: RelShield：面向关系数据上工具使用代理的最大许可性防护

    RelShield: Maximally Permissive Shields for Tool-Using Agents over Relational Data

    [https://arxiv.org/abs/2612.45692](https://arxiv.org/abs/2612.45692)

    提出了RelShield框架，直接从关系应用状态上的一阶安全需求合成最大许可性防护，通过安全博弈不动点刻画，在保证工具使用代理调用安全的同时最大限度减少对安全调用的误拦截。

    

    使用工具的语言代理能够在不为每个用户请求硬编码单独控制流的情况下自动化业务流程，但它们仍然必须满足对其所修改数据的常设要求。现有的防护栏通常在应用状态的简化视图上强制执行安全规范，而这种简化视图可能遗漏正确执行规范所需的关系。这可能导致防护栏允许不安全的调用，或不必要地阻止安全的调用。为了缓解这一问题，我们提出了RelShield，一种新颖的防护框架，它直接从底层关系应用状态上的一阶安全需求出发，结合工具规范、合法初始状态以及不可控的环境动作来合成限制。基于这些输入，我们提供了最大许可性防护的安全博弈不动点刻画，即在每个状态下能够保持可用的最大实例化调用集合……

    arXiv:2612.45692v1 Announce Type: new  Abstract: Tool-using language agents can automate business processes without hard-coding a separate control flow for every user request, but they must still satisfy standing requirements over the data they modify. Existing guardrails typically enforce safety specifications over simplified views of application state, which may omit relationships needed to enforce them correctly. This can cause guardrails to permit unsafe calls or unnecessarily block safe ones. To alleviate this problem, we introduce RelShield, a novel shielding framework that synthesizes restrictions directly from a first-order safety requirement over the underlying relational application state, together with tool specifications, legal initial states, and uncontrollable environment actions. From these inputs, we provide the safety-game fixed point characterization of the maximally permissive shield, i.e., the largest set of grounded calls that can remain available at each state whi
    
[^176]: 选择性验证标签学习中自适应跟进的价值

    The Value of Adaptive Follow-Up in Learning from Selectively Verified Labels

    [https://arxiv.org/abs/2612.45685](https://arxiv.org/abs/2612.45685)

    本文证明了在随机筛选决定标签验证的场景下，自适应顺序检查可将有效样本量提升至 na 量级，优于一次性全面检查的 n·min{a, b+ra²} 量级，并为不可知分类和流行率估计建立了匹配的极小极大界。

    

    一个随机筛选规则决定训练标签是否被验证。一旦验证关闭，进一步的规则评估只能解释某个条目为何被选中。这类评估能在多大程度上改善学习？我们为不可知分类和流行率估计给出了匹配的极小极大界。每个正样本会触发有限规则库中至少比例为 a 的规则，其中比例为 b 的部分由总是触发的公开规则组成。在每项 r(1-b) 次额外调用的条件下，顺序检查可实现数量级为 na 的有效样本量；而在看到整个初始筛选结果后才承诺进行所有检查，则只能达到数量级为 n·min{a, b+ra²} 的有效样本量。这些结论在硬性预算约束下成立，允许任意合并与偏差，并且当仅披露已验证的正样本且其可用于跟进时依然成立。实现顺序学习率至多需要 2+⌈log₂(1/a)⌉ 轮。此外，论文还给出了与逆加权方法的单独比较（摘要截断）。

    arXiv:2612.45685v1 Announce Type: new  Abstract: A random screening rule decides whether a training label is verified. Once verification closes, further rule evaluations can only explain why an item was selected. How much can such evaluations improve learning? We give matching minimax bounds for agnostic classification and prevalence estimation. Each positive triggers at least a fraction $a$ of a finite bank of rules. A fraction $b$ of the bank consists of publicly identified rules that always trigger. With $r(1-b)$ extra calls per item, sequential inspection gives an effective sample size of order $na$. Committing to all inspections after seeing the entire initial screen gives order $n\min\{a,b+ra^2\}$. These rates hold under a hard budget, allow arbitrary pooling and bias, and persist when only verified positives are disclosed and available for follow-up. At most $2+\lceil\log_2(1/a)\rceil$ rounds suffice for the sequential learning rate. A separate comparison with inverse weighting 
    
[^177]: TitleBridge：利用标题提及为二跳检索恢复缺失文档

    TitleBridge: Recovering Missing Documents for Two-Hop Retrieval with Title Mentions

    [https://arxiv.org/abs/2612.45681](https://arxiv.org/abs/2612.45681)

    TitleBridge 通过在检索结果中检测精确的页面标题提及并利用双向提及进行重排，无需任何额外训练即可在二跳多文档检索中恢复缺失文档，将二跳问题的完整文档覆盖率从 39.95% 提升至 53.21%。

    

    检索到的段落经常会提到一个在问题中从未出现的第二个文档。在具有规范页面标题的文档集合中，精确的标题提及可以在不需要额外训练、生成模型、命名实体识别器或图传播的情况下恢复这些缺失的证据。TitleBridge 扫描混合检索器的前三个结果以查找完整的页面标题，使用双向提及对候选进行重排，并在十个输出槽位中最多保留两个给被链接的页面。在 2,363 个多文档 MuSiQue 问题上，TitleBridge 在十个结果中将完整文档检索相对于池内标题重排器提高了 5.80 个百分点（95% 群组自助区间 [3.86, 8.07]），同时完整支持段落的覆盖率从 17.22% 提升到 23.15%。增益集中在 1,199 个二跳问题上，其完整文档覆盖率从混合检索器的 39.95% 提升至 53.21%，而对三跳或四跳问题几乎没有影响。在 492 个留出（摘要在此处截断）

    arXiv:2612.45681v1 Announce Type: cross  Abstract: A retrieved passage often names a second document that never appears in the question. In collections with canonical page titles, exact title mentions can recover that missing evidence without extra training, generative models, named entity recognizers, or graph propagation. TitleBridge scans the top three results of a hybrid retriever for complete page titles, reranks candidates using bidirectional mentions, and reserves up to two of the ten output slots for linked pages.   Across 2,363 multi-document MuSiQue questions, TitleBridge improves complete document retrieval at ten over an in-pool title reranker by 5.80 percentage points (95% group bootstrap interval [3.86, 8.07]), while complete supporting-paragraph coverage rises from 17.22% to 23.15%. Gains concentrate on the 1,199 two-hop questions, where full document coverage rises from 39.95% for the hybrid retriever to 53.21%, with little effect at three or four hops. On 492 held-out 
    
[^178]: 何时值得再次识别一张图像？面向视觉筛查的平衡循环回报

    When Is It Worth Recognizing an Image Again? Balanced Circular Returns for Visual Screening

    [https://arxiv.org/abs/2612.45674](https://arxiv.org/abs/2612.45674)

    本文提出面向视觉筛查的平衡循环回报方法，通过在表示圆圈上均匀间隔保证提案并随机分配神经掩码，在相同推理成本下最小化流行率估计的最坏情况方差，在卫星图像上相比随机打乱降低了29.3%的方差。

    

    视觉筛查利用每张图像的随机表示来选择图像进行验证。一旦图像标签已知，为什么还要再次评估它？在流行率估计中，一个很少触发筛查的阳性样本代表着许多图像。我们通过在表示圆圈上计算到下一个提案的移动次数来估计其权重。每种顺序都在相同的预期推理成本下给出无偏估计。我们证明，顺序同时控制着估计方差以及最后一张未完成图像上剩余的工作量。在单次回报布局中，均匀间隔保证的提案并随机分配神经掩码，可以将任何遗漏掩码数量下的最坏情况方差最小化。相同的构造还为后续深度提供了界限。我们在四个图像数据集上基于测量的transformer决策评估了该设计。在64掩码的卫星图像库上，与随机打乱相比，平衡方法使方差降低了29.3%。在相同的254次额外评估的平均成本下……

    arXiv:2612.45674v1 Announce Type: cross  Abstract: A visual screen selects images for verification using a random representation of each image. Why evaluate an image again once its label is known? In a prevalence estimate, a positive that rarely triggers the screen represents many images. We estimate its weight by counting moves to the next proposal on a circle of representations. Every order gives an unbiased estimate at the same expected inference cost. We show that the order controls both estimation variance and the work left on the last unfinished image. Among single-return layouts, spacing guaranteed proposals evenly and randomly assigning neural masks minimizes worst-case variance for every number of missed masks. The same construction bounds follow-up depth. Across four image datasets we evaluate the design on measured transformer decisions. On 64-mask satellite image banks, balancing reduced variance by 29.3\% relative to shuffling. At the same mean cost of 254 additional evalu
    
[^179]: 相同权重，不同动力学：从具有下行神经元的遍历模型到其脉冲实现

    Same Weights, Different Dynamics: From an Ergodic Model with Descending Neurons to Its Spiking Realization

    [https://arxiv.org/abs/2612.45668](https://arxiv.org/abs/2612.45668)

    本文通过对果蝇下行神经元网络及其脉冲神经网络实现进行不动点与遍历性分析，证明了即使权重相同，NEF实现的动力学行为也与参考模型显著不同——其不动点数量（8至208个）远多于参考模型（最多9个）。

    

    在Gattuso等人针对行走果蝇提出的五单元下行神经元网络中，呈现吸引性气味之前的基线行走与气味消失后的局部搜索对应于对侧抑制的两个不同数值。他们的分析从原点处的线性化扩展到远离原点的不动点，并从无穷小噪声扩展到其仿真中的过程噪声。对于称为参考模型的该网络，本文找到了不动点，证明了在恒定输入下的一致遍历性，并测量了收敛速率。将相同的分析应用于其神经工程框架（NEF）实现的20个实例。每个实例中发现了8到208个不动点，而参考模型中最多只有9个。利用区间算术证明了每个不动点的存在性、局部唯一性和稳定性。在基线值处，NEF实现在中位数上花费了81%的时间处于……（摘要内容在此处被截断）

    arXiv:2612.45668v1 Announce Type: cross  Abstract: In the five-unit descending neuron network of Gattuso et al. for the walking fruit fly, baseline walking before the presentation of an attractive odor and local search after odor loss correspond to two values of the contralateral inhibition. Their analysis is extended from the linearization at the origin to fixed points away from it, and from infinitesimal noise to the process noise of their simulations. For their network, called the reference model, the fixed points are found, uniform ergodicity under a constant input is proved, and the rate of convergence is measured. The same analysis is applied to 20 instances of its Neural Engineering Framework (NEF) realization. Between 8 and 208 fixed points are found in each instance, against at most 9 in the reference model. The existence, local uniqueness, and stability of each are proved with interval arithmetic. At the baseline value the NEF realization spends a median 81% of the time at fi
    
[^180]: 技能之钟为谁而鸣：人工智能去技能化研究中的残障与无辅助基线

    For Whom the Skill Tolls: Disability and the Unaided Baseline in Artificial Intelligence Deskilling Research

    [https://arxiv.org/abs/2612.45664](https://arxiv.org/abs/2612.45664)

    该论文审计24项AI去技能化实验后发现残障群体几乎被完全忽视（仅1项记录残障且只有3名残障参与者），并论证单一的“无辅助基线”得分无法刻画神经发育性残障者不均衡的能力剖面，因此相关研究结论不应被轻率推广至残障人群。

    

    关于人工智能（AI）与技能丧失的实验通常先给受试者一个AI系统，再将其收回，测试他们在无辅助状态下能做什么。本文追问：这种“无辅助基线”对谁而言并不成立？本文审计了24项此类研究，包括近期一项AI与学习对比实验中的全部15项（共5,546名参与者），结果发现：17项记录了参与者的性别，18项记录了年龄，却仅有1项记录了残障状况——而该研究只报告了3名残障参与者。本文以此审计为基础展开论证：单一的“无辅助”分数无法描述一个“上限很高、底层却有空洞”的人——这种不均衡的能力剖面在神经发育性残障中十分常见——因为测试恰恰会暴露出该工具当初被采用所要弥补的那个“空洞”。此外，这些研究结果还被推广到了实际被研究人群之外：从未提及残障人士的研究结论，被当作针对学习障碍学生的警示加以引用……（原文摘要在此处截断）

    arXiv:2612.45664v1 Announce Type: cross  Abstract: Experiments on artificial intelligence (AI) and skill loss often give people an AI system, take it away, and test what they can do alone. This paper asks for whom that unaided baseline does not ring true. An audit of 24 such studies, including all 15 in a recent comparison of AI and learning experiments (5,546 participants), finds that 17 recorded the gender of their participants, 18 recorded age, and one recorded disability. That study reported three disabled participants. The paper builds its argument on the audit. One unaided score cannot describe a person with a high ceiling and holes in the floor, the uneven profile common in neurodevelopmental disability, because the test finds the hole that the tool was adopted to cover. The findings have also been applied beyond the people who were studied. Results from studies that never mention disabled people are cited as cautions about students with learning disabilities, and their vocabula
    
[^181]: 更多数据也无法区分它们：数据包歧义限制物联网设备识别

    More Data Will Not Tell Them Apart: Packet Ambiguity Limits IoT Device Identification

    [https://arxiv.org/abs/2612.45653](https://arxiv.org/abs/2612.45653)

    本文揭示了数据包歧义（多个设备发送相同特征值）是限制物联网设备识别的根本性因素，仅仅增加或平衡训练数据无法有效克服这一限制。

    

    硬件、软件和应用需求的固有异构性在物联网设备之间造成了显著的数据不平衡，这对基于数据包的设备识别构成了持续的挑战。虽然常见的解决方案是增加或平衡训练数据，但我们表明数据包歧义往往更为关键。当多个设备发送相同的特征值时，该数据包即为歧义的。在来自四个公开来源的七个捕获数据集中，10%到54%的测试数据包存在歧义，它们占错误总数的54%到95%。歧义数据包越多的设备往往F1分数越低（Spearman相关系数为-0.63至-0.80）。即使训练数据增加八到十倍，歧义数据包上的准确率最多也只有0.57。过采样和移除歧义训练数据包反而会降低宏平均F1分数。

    arXiv:2612.45653v1 Announce Type: cross  Abstract: Inherent heterogeneity in hardware, software, and application requirements creates substantial data imbalance across IoT devices, posing a persistent challenge for packet-based device identification. While a common remedy is to add or balance training data, we show that packet ambiguity often matters more. A packet is ambiguous when several devices send identical feature values. In seven captures from four public sources, 10% to 54% of test packets are ambiguous, and they account for 54% to 95% of errors. Devices with more ambiguous packets tend to have lower F1 (Spearman -0.63 to -0.80). With eight to ten times more training data, accuracy on ambiguous packets is at most 0.57. Oversampling and removing ambiguous training packets reduce macro F1.
    
[^182]: 我的修改会破坏智能体吗？单次运行测试出错的频率有多高

    Did My Change Break the Agent? How Often Single-Run Testing Gets It Wrong

    [https://arxiv.org/abs/2612.45641](https://arxiv.org/abs/2612.45641)

    研究表明单次前后基准测试判断LLM智能体更改效果极不可靠——会将52-73%的无实质更改误判为性能变化，且基于总分的比较还会漏掉局限于单一任务类型的回退，因此应采用在每次运行后逐个任务类型测试的顺序门控方法。

    

    构建LLM智能体的团队经常更改提示词、工具和模型，通常通过在更改前后各运行一次基准测试来判断更改的效果。我们测量了这种判断出错的频率。在τ-bench 2.0零售场景中，我们将一个智能体、它的一个未更改副本以及13个现实中的更改各运行10次，并在第二个开源权重模型上重复了大部分研究：共计28,500个评分对话。在2个百分点的阈值下，单次前后比较会将52-73%的“无实际更改”误判为性能提升或下降。更大的阈值减少了此类误判，但会错过大多数小幅的真实提升。比较总分还会漏掉仅限于单一任务类型的性能回退，而增加运行次数也无济于事。在根据我们的运行数据校准的模拟中，基于总分的测试仅在大约5%的情况下捕获到此类回退——这恰好等于它的误报率。我们评估了一种顺序门控方法，在每次运行后测试每个任务类型。在较大的任务类型中，它能捕获到大型植入的回退

    arXiv:2612.45641v1 Announce Type: cross  Abstract: Teams that build LLM agents change prompts, tools, and models constantly, and often judge a change by running a benchmark once before and once after. We measure how often that judgment is wrong. On $\tau$-bench 2.0 retail, we ran an agent, an unchanged copy of it, and 13 realistic changes 10 times each, and repeated most of the study on a second, open-weight model: 28,500 graded conversations in all. With a 2-point threshold, a single before/after comparison called 52-73% of do-nothing changes a gain or a loss. A larger threshold made fewer such errors but missed most small real gains. Comparing totals also misses regressions confined to one task type, and more runs do not help. In simulations calibrated to our runs, a test on totals caught such regressions about 5% of the time, which is its false-alarm rate. We evaluate a sequential gate that tests every task type after each run. In the larger types it caught large planted regressions
    
[^183]: GhostRepo：基于编码代理会话的仓库重构基准测试

    GhostRepo: Benchmarking Repository Reconstruction from Coding-Agent Sessions

    [https://arxiv.org/abs/2612.45632](https://arxiv.org/abs/2612.45632)

    提出 GhostRepo 基准，利用一个小型公开模型在无需真实攻击的情况下量化云端编码代理会话对私有仓库骨架信息的泄露程度。

    

    云端编码代理会将私有仓库的目录列表、搜索结果和代码发送给可以保留并关联会话的推理服务提供商。仓库的骨架——即其文件路径和定义名称——能够揭示一个团队正在构建什么。GhostRepo 是一个基准测试，用于评估服务提供商能够从这些会话中重构出多少仓库骨架。单个会话就会暴露其从未提及的文件和定义；将来自不同代理的会话进行关联，或跨仓库随时间推移的议题进行关联，则会暴露更多信息。无需发起真实攻击，团队就可以使用一个小型公开模型来亲自查看一个会话泄露了多少信息以及在哪里泄露。跨会话来看，该模型的估计值与攻击者的重构收益相吻合。在其逐 token 的泄露图中，议题修复从未提及的名称承载了来自仓库标识符的超过 90% 的信息泄露。

    arXiv:2612.45632v1 Announce Type: cross  Abstract: Cloud coding agents send directory listings, searches, and code from a private repository to an inference provider that can retain and link sessions. A repository's skeleton, its file paths and definition names, shows what a team is building. GhostRepo is a benchmark that tests how much of this skeleton a provider can reconstruct. A single session exposes files and definitions it never mentions. Linking sessions from different agents, or across a repository's issues over time, reveals more. Without an attack, a team can use one small public model to see for itself how much a session gives away and where. Across sessions, the model's estimate follows attackers' reconstruction gain. In its per-token map, names that the issue's fix never mentions carry over 90% of the disclosure from repository identifiers.
    
[^184]: 呈现方式左右评判者，晦涩并非新颖：语言模型新颖性评判者的预注册测试

    Presentation Moves the Judge, and Obscurity Is Not Novelty: Preregistered Tests of Language-Model Novelty Judges

    [https://arxiv.org/abs/2612.45628](https://arxiv.org/abs/2612.45628)

    本研究通过十项预注册实验证明，大语言模型作为新颖性评判者在表面具体性匹配时能较好区分真正新颖的陈述与泛泛之谈，但会被虚构的精确数字等呈现线索操纵而误判，且容易将晦涩冷僻误认为新颖。

    

    arXiv:2612.45628v1 公告类型：交叉 摘要：语言模型越来越多地被用作判断文本是否携带新信息或具有原创性的评判者。我们报告了针对此类“大语言模型作为评判者”新颖性评分的十项预注册实验，实验基于一个真实但未发表的定量发现库，这些发现未出现在网络上是构造性保证的。当表面具体性相匹配时，强迫选择式评判者能够区分泛泛的陈述与真正新颖的陈述：在102对样本上达到0.9265 [0.8897, 0.9583]；在使用不同评判者对的143对样本上达到0.8785 [0.8415, 0.9138]，该轮次未达到预注册的精度目标；在来自消费级聊天界面的60个回答上达到0.9271 [0.8896, 0.9604]。随后出现了两个失败。第一，精确性线索会左右评判者：在一个陈述中加入一个虚构的两位小数数值和95%置信区间，而不改变其所断言的内容，会使60个聊天回答中被单条评分判定为新颖的比例从0.60上升到0.95（配对变化 +0.3500 [0.…（原文摘要在此处截断）

    arXiv:2612.45628v1 Announce Type: cross  Abstract: Language models are increasingly used as judges of whether a text carries new information, or originality. We report ten preregistered experiments on such LLM-as-a-judge novelty scores, built on a bank of true, unpublished quantitative findings whose absence from the web holds by construction. When surface specificity is matched, a forced-choice judge separates generic claims from genuinely novel ones: 0.9265 [0.8897, 0.9583] on 102 pairs; 0.8785 [0.8415, 0.9138] on 143 pairs with a different judge pair, a run that missed its preregistered precision target; and 0.9271 [0.8896, 0.9604] on 60 answers from a consumer chat interface. Two failures follow. First, a precision cue moves the judge: adding an invented two-decimal value and a 95 percent confidence interval to a claim, without changing what it asserts, raises the share of the 60 chat answers that a single-claim score classifies as novel from 0.60 to 0.95 (paired change +0.3500 [0.
    
[^185]: 当离线评估选错上下文学习智能体时

    When Offline Evaluation Picks the Wrong In-Context Agent

    [https://arxiv.org/abs/2612.45616](https://arxiv.org/abs/2612.45616)

    该论文揭示并形式化了离线固定历史评估与闭环部署之间的差距——离线评估只测智能体利用给定证据的能力，无法衡量其收集信息证据和准确解读自身轨迹的能力，因此即使排名看似可靠也可能选错智能体。

    

    arXiv:2612.45616v1 公告类型：交叉。摘要：具有上下文学习能力的智能体（包括AI科学家）通常采用离线方式评估：每个候选智能体阅读由他人收集的固定历史记录，并根据其下一步决策进行打分。然而一旦部署，它必须在闭环中行动，并阅读自己生成的轨迹。我们探讨这种固定历史评估何时仍能挑选出部署后表现最佳的智能体，并证明即使其排名看起来高度可靠，评估也可能失效。离线测试衡量的是智能体利用给定证据的能力，而非它能否收集有信息量的证据或准确解读自身带噪声的历史记录。我们形式化了这一闭环差距，将其拆分为“证据缺失”与“证据误读”两类，并以智能体自身历史与记录历史的偏离程度对该差距给出界定。在四个实验场景中，离线选择在可识别的条件下会失效。在三个BoxingGym环境之一中，由我们的固定历史变体选出的LLM（Qwen3 32B）产生了1.7倍的（摘要在此处截断）。

    arXiv:2612.45616v1 Announce Type: cross  Abstract: Agents that learn in context, including AI scientists, are often evaluated offline, where each candidate reads a fixed history collected by someone else and is scored on its next decision. Once deployed, however, it must act in closed loop and read its own trajectories. We ask when such fixed-history evaluation still picks the best deployed agent, and show that it can fail even when its rankings look highly reliable. Offline tests measure how well an agent uses given evidence, not whether it collects informative evidence or reads its own noisy histories accurately. We formalize this closed-loop gap, split it into missing evidence and misread evidence, and bound it by how far the agent's own histories diverge from the logged ones. Across four settings, offline selection can fail under identifiable conditions. In one of three BoxingGym environments (peregrines), the LLM picked by our fixed-history variant (Qwen3 32B) incurs 1.7 times the
    
[^186]: Aevum：通过确定性重放实现大语言模型推理的准确且可扩展的验证

    Aevum: Accurate and Scalable Verification of LLM Inference via Deterministic Replay

    [https://arxiv.org/abs/2612.45611](https://arxiv.org/abs/2612.45611)

    Aevum框架通过确定性重放技术，用单次prefill替代逐token重新执行并有选择地重放计算区域，实现了对云端大语言模型推理完整性的准确且可扩展的验证。

    

    云平台已成为部署和服务大语言模型的主要基础设施。然而，服务提供商可能在推理过程中偏离客户端指定的设置，同时仍生成看似正确的结果。尽管存在基于证明和基于重新计算的验证方法，但高昂的证明生成成本和大量的重放开销使得广泛的验证覆盖变得昂贵。这种高效、可扩展验证手段的缺乏，限制了客户端审计推理是否按约定执行的能力。我们提出了Aevum，一个通过确定性重放实现大语言模型推理完整性准确且可扩展验证的框架。Aevum通过用单次prefill（预填充）过程替代逐token的模型重新执行，并从所需的边界状态有选择地重放计算区域，从而降低了重新计算成本。其共享运行时协调验证策略与互补的资源需求……

    arXiv:2612.45611v1 Announce Type: new  Abstract: Cloud platforms have become the primary infrastructure for deploying and serving large language models. However, service providers may deviate from client-specified settings during inference while still generating seemingly correct results. Although proof-based and recomputation-based verification approaches exist, prohibitive proof-generation costs and substantial replay overhead make broad verification coverage expensive. This lack of efficient, scalable verification limits clients' ability to audit whether inference was executed as agreed. We present Aevum, a framework for accurate and scalable verification of LLM inference integrity through deterministic replay. Aevum reduces recomputation costs by replacing token-by-token model re-execution with a single prefill pass and selectively replaying computation regions from their required boundary states. Its shared runtime coordinates verification policies with complementary resource dema
    
[^187]: 大语言模型能否直接构建神经机器人策略？

    Can Large Language Models Directly Construct Neural Robot Policies?

    [https://arxiv.org/abs/2612.45610](https://arxiv.org/abs/2612.45610)

    该论文提出LAW方法，让大语言模型通过权重空间编程直接设计网络架构并设置参数来构建神经机器人策略，无需梯度训练，并利用闭环执行轨迹迭代优化，在全部40个LIBERO任务上验证了其可行性。

    

    预训练的大语言模型（LLM）能否利用其计算知识，直接构建出能够独立执行多种机器人操作任务的更小型神经策略？我们提出了LAW（LLM Authors Weights，即LLM撰写权重），一种通过权重空间编程（WSP）构建神经策略的方法。在给定任务指令、允许的策略输入以及开发环境访问权限的条件下，LLM设计网络架构，并直接或通过显式规则设置其参数。LLM利用闭环执行轨迹对架构和参数进行迭代优化，而无需基于梯度的策略训练。我们的分析研究了Transformer在何种情况下能够表示这种映射，以及任务信息需求、反馈的价值和策略所保留的信息如何影响直接构建的可行性。我们在全部40个LIBERO任务上评估了由多个LLM构建的策略。在官方LIBERO基准测试中，表现最佳的[摘要在此处截断]

    arXiv:2612.45610v1 Announce Type: cross  Abstract: Can pretrained large language models (LLMs) use their computational knowledge to directly construct smaller neural policies that independently perform multiple robotic manipulation tasks? We introduce LAW (LLM Authors Weights), a method for constructing neural policies through weight-space programming (WSP). Given task instructions, admissible policy inputs, and access to a development environment, an LLM designs a network architecture and sets its parameters directly or through explicit rules. The LLM iteratively refines both using closed-loop execution traces, without gradient-based policy training. Our analysis examines when a Transformer can represent this mapping and how task information requirements, the value of feedback, and the information a policy retains affect the feasibility of direct construction. We evaluate policies constructed by several LLMs on all 40 LIBERO tasks. On the official LIBERO benchmark, the best artificial
    
[^188]: Cetus：在有限异构资源上刻画节能的多租户MoE部署决策

    Cetus: Characterizing Energy-Efficient Multi-Tenant MoE Deployment Decisions on Limited Heterogeneous Resources

    [https://arxiv.org/abs/2612.45601](https://arxiv.org/abs/2612.45601)

    Cetus通过刻画十个MoE模型在有限异构资源上的执行策略，揭示了延迟最优配置可能带来更高能耗、独立优化租户配置会损害系统整体效率的现象，并在580个部署场景下系统比较了传统放置方法与基于LLM的智能体的节能部署决策效果。

    

    在资源受限的异构工作站上对大型语言模型进行多租户服务可以提高资源利用率和聚合吞吐量，但在租户延迟需求多样化情况下实现节能的资源分配仍然具有挑战性。混合专家模型（MoE）执行策略以不同方式在GPU和CPU之间分配计算与内存，实现灵活的资源分配和GPU共享，同时扩大了部署设计空间。Cetus对十个MoE模型和一个稠密模型的执行策略进行了刻画。我们的测量结果显示，延迟最优的配置可能带来更高的能耗，而独立优化各租户的配置会降低系统整体效率。在580个部署场景中，Cetus比较了传统放置方法和基于LLM的智能体在五种系统知识水平下的表现，涵盖从硬件与模型规格到全面信息的不同层次。

    arXiv:2612.45601v1 Announce Type: new  Abstract: Multi-tenant serving of large language models (LLMs) on resource-constrained heterogeneous workstations can improve resource utilization and aggregate throughput, but energy-efficient resource allocation under diverse tenant latency requirements remains challenging. Mixture-of-Experts (MoE) execution strategies distribute computation and memory differently across GPUs and CPUs, enabling flexible resource allocation and GPU sharing while expanding the deployment design space. Cetus characterizes execution strategies across ten MoE models and one dense model. Our measurements reveal that latency-optimal configurations can incur higher energy consumption and that independently optimizing tenant configurations can reduce system-wide efficiency. Across 580 deployment scenarios, Cetus compares conventional placement approaches and LLM-based agents under five levels of system knowledge, ranging from hardware and model specifications to comprehe
    
[^189]: CacheSplice：一种面向长上下文大语言模型推理的高效自推测系统

    CacheSplice: An Efficient Self-Speculative System for Long-Context Large Language Model Inference

    [https://arxiv.org/abs/2612.45583](https://arxiv.org/abs/2612.45583)

    CacheSplice通过将低位宽KV缓存保留在GPU显存、残差位卸载至主机内存，并采用混合精度验证仅为重要条目拼接回残差位，同时兼顾了长上下文大语言模型推理中的低显存占用、高速度与高准确率。

    

    大语言模型（LLM）越来越多地应用于长上下文场景，例如代码理解、文档分析和智能体。在长上下文推理中，键值（KV）缓存成为GPU显存占用和解码速度的双重瓶颈。现有的长上下文推理优化方法无法同时实现低GPU显存占用、高速度和高准确率。我们提出了CacheSplice，一个能够应对这些挑战的高效自推测推理系统。我们引入了一种高效的KV表示方法，将低位宽的KV缓存保留在GPU显存中用于起草，并将其余残差位卸载到主机内存。为了在极少数据传输的情况下保持准确率，我们提出了混合精度验证方法，仅对重要条目拼接回残差位，而对其余上下文使用低位宽KV缓存。我们还进一步开发了可直接在低位宽KV缓存上进行计算的高效注意力内核……

    arXiv:2612.45583v1 Announce Type: cross  Abstract: Large language models (LLMs) are increasingly used in long-context applications, such as code understanding, document analysis, and agents. In long-context inference, the key-value (KV) cache becomes the bottleneck of both GPU memory and decoding speed. Existing optimizations for long-context inference cannot achieve low GPU memory, high speed, and high accuracy at the same time. We present CacheSplice, an efficient self-speculative inference system that tackles these challenges. We introduce an efficient KV representation that keeps a low-bit KV cache in GPU memory for drafting and offloads the residual bits to host memory. To preserve the accuracy with little data movement, we propose mixed-precision verification, which splices the residual bits back for only the important entries and uses the low-bit KV cache for the rest of the context. We further develop efficient attention kernels that compute directly on the low-bit KV cache, an
    
[^190]: 从提示到效应：基于可信度门控估计的因果分析多智能体系统

    From Prompt to Impact: A Multi-Agent System for Causal Analysis with Credibility-Gated Estimation

    [https://arxiv.org/abs/2612.45560](https://arxiv.org/abs/2612.45560)

    该论文提出CAUSA多智能体系统，通过可信度门控聚合假设诊断并在数据无法支持因果识别时拒绝估计，由确定性代码而非LLM执行所有统计决策，在628个数据集上实现了94.3%的门控正确决策率和仅1.0%的误通过率。

    

    大型语言模型（LLM）在数据分析中已取得成功，但因果推断仍然难以自动化，因为正确的估计依赖于识别数据可能无法支持的假设。现有的因果智能体大多只关注单个阶段，并在很大程度上将“是否进行估计”的决策留给用户。在本工作中，我们提出了CAUSA，一个多智能体系统，它能够将自然语言问题转化为带有可信度评分的因果报告，并在数据无法支持因果识别时拒绝进行估计。CAUSA使用一个可信度门控，通过“最薄弱环节”保障机制聚合连续的假设诊断；同时由确定性代码而非LLM做出每一个统计决策，并由一个独立的审查者对分析进行检查。通过在628个带标签数据集上进行评估，我们表明该门控的正确决策率为94.3%，误通过率仅为1.0%，并且路由器和门控……

    arXiv:2612.45560v1 Announce Type: new  Abstract: Large language models (LLMs) have shown success in data analysis, but causal inference remains difficult to automate, because a correct estimate depends on identifying assumptions that the data may not support. Existing causal agents focus on individual stages, and they largely leave the decision of whether to estimate to the user. In this work, we introduce CAUSA, a multi-agent system that turns a natural-language question into a credibility-scored causal report and refuses to estimate when the data cannot support identification. CAUSA uses a credibility gate that aggregates continuous assumption diagnostics with a weakest-link safeguard, while deterministic code, rather than the LLM, makes every statistical decision and an independent reviewer checks the analysis. By conducting evaluations on 628 labeled datasets, we show that the gate decides correctly 94.3% of the time with a 1.0% false-proceed rate, and that the router and the gate 
    
[^191]: ORPilot 0.2：通过解验证与面向中间表示的检索增强生成提升建模可靠性

    ORPilot 0.2: Improving Modeling Reliability through Solution Validation and Retrieval Augmented Generation for Intermediate Representation

    [https://arxiv.org/abs/2612.45556](https://arxiv.org/abs/2612.45556)

    ORPilot 0.2通过引入可执行的解验证机制和面向中间表示的检索增强生成，有效提升了开源运筹学建模智能体系统的建模可靠性。

    

    本文提出了ORPilot 0.2，它在ORPilot（一个面向运筹学建模的开源智能体AI系统）的基础上扩展了可执行的解验证功能和面向中间表示（IR）组件的检索增强生成（RAG），以提升ORPilot的建模可靠性。解验证组件包含一个LLM智能体，在成功求解后编写一个用于验证目的的Python程序。该Python程序完全基于问题规范重新计算目标值和约束值，以检验所得到的目标值和约束是否成立。如果发现任何不一致，所获得的最优解将被拒绝，并将反馈输入到ORPilot的代码生成智能体中，以重新生成建模代码进行修正。面向IR的RAG组件检索预先编写的IR生成示例，以指导IR生成智能体编写更准确的IR。

    arXiv:2612.45556v1 Announce Type: new  Abstract: This paper presents ORPilot 0.2, which extends ORPilot (an open-source agentic AI system for operations research modeling) with executable solution validation and retrieval augmented generation (RAG) for intermediate representation (IR) components, in order to improve the modeling reliability of ORPilot. The solution validation component involves an LLM agent that writes a Python program for validation purpose after a successful solve. The Python program recomputes the objective and constraint values purely based on the problem specification to check whether the obtained objective value and constraints hold true. The obtained optimal solution will be rejected if any discrepancies are found, and the feedback is fed into the code generation agent of ORPilot to regenerate the modeling code for correction. The RAG for IR component retrieves pre-written IR generation examples to guide the IR generation agent for writing more accurate IRs. It 
    
[^192]: 一种人工智能增强的建筑维护整体方法

    An AI-Augmented Holistic Approach to Building Maintenance

    [https://arxiv.org/abs/2612.45553](https://arxiv.org/abs/2612.45553)

    本文提出一种在大语言模型辅助下重构商业建筑预防性维护计划的方法，通过可追溯的资产数据模型、基于所需操作的覆盖率定义以及区分固定与单位时间的工作量模型，并采用混合整数线性规划进行优化。

    

    arXiv:2612.45553v1 公告类型：新论文 摘要：在商业建筑中，预防性维护计划是将技术资产知识转化为计划性干预措施的载体。其质量取决于多个很少被共同核验的环节之间的联系：设备、需求、维护例程、任务分配、事件和日历。本文形式化了作者在大语言模型（LLM）的辅助下开发并应用于多技术商业建筑组合的维护计划重构方法。本文并非宣称一项发现，而是提供该方法的可复现描述，陈述其假设并评估其可验证的组成部分。我们提出：（i）资产库的关系型、时间性和可追溯的数据模型；（ii）基于所需操作而非分配例程数量的覆盖率定义；（iii）区分固定时间和单位时间的工作量模型；（iv）混合整数线性规划（

    arXiv:2612.45553v1 Announce Type: new  Abstract: In commercial buildings, the preventive maintenance plan is the artefact that turns knowledge of the technical asset base into scheduled interventions. Its quality depends on links that are rarely checked together: equipment, requirements, maintenance routines, assignments, occurrences and calendar. This paper formalises a maintenance-plan restructuring method developed and applied by the author across a portfolio of multi-technical commercial sites, with the assistance of large language models (LLMs). It does not claim a discovery; it provides a reproducible description of the method, states its assumptions and evaluates its verifiable components. We propose (i) a relational, temporal and traceable data model of the asset base; (ii) a definition of coverage based on required operations rather than on the number of assigned routines; (iii) a workload model distinguishing fixed and per-unit times; (iv) a mixed-integer linear programming (
    
[^193]: 侵蚀并非继承的证据：在大语言模型中分离模型模仿与拒答行为

    Erosion Is Not Evidence of Inheritance: Separating Model Imitation from Refusal Behavior in LLMs

    [https://arxiv.org/abs/2612.45533](https://arxiv.org/abs/2612.45533)

    本研究通过12个模型矩阵的行为与表征分析发现，微调模仿其他模型仅导致极小的安全侵蚀和微弱的行为趋同，因此这种侵蚀不能被当作安全行为被继承的证据。

    

    语言模型通常被微调用于模仿其他模型。我们从行为和表征两个角度研究这一做法的安全后果：行为层面，模仿是否会在安全行为上产生针对特定目标的趋同；表征层面，模型之间良性的激活差异是否对拒答行为有因果贡献。在一个覆盖12个模型、四个目标输出数据集的矩阵实验中，监督微调（SFT）和直接偏好优化（DPO）对有害顺从率的平均改变很小（SFT后为+0.02%，DPO后为小幅但非零的+0.77%），且各单元格间波动范围很大，而自我模仿的对照实验也显示出同样的波动。尽管总体变化很小，但相对于目标模型的比较表明，SFT确实会产生向被模仿模型安全行为的弱趋同。在固定源模型效应的情况下，朝向目标模型有害率的斜率为0.13（95%置信区间为0.02至0.62），这排除了完全迁移的可能性，但……（原文摘要在此处被截断）

    arXiv:2612.45533v1 Announce Type: cross  Abstract: Language models are commonly fine-tuned to imitate other models. We study two distinct questions about the safety consequences of this practice in two ways: behaviorally, whether imitation produces target-specific convergence in safety behavior, and representationally, whether benign activation differences between models causally contribute to refusal. In a 12-model matrix over four target-output datasets, supervised fine-tuning (SFT) and direct preference optimization (DPO) produce small average changes in harmful compliance (+0.02% after SFT and a small but nonzero +0.77% after DPO), with a wide spread across cells that self-imitation controls also show. Despite these small aggregate changes, target-relative comparisons show that SFT produces weak convergence toward the imitated model's safety behavior. With source fixed effects, the slope toward the target's harm rate is 0.13 (95% CI 0.02 to 0.62), which rules out full transfer but 
    
[^194]: 上下文中的循环：基于循环先验拟合网络的节点分类

    Looping in Context: Node Classification with Looped Prior-Fitted Networks

    [https://arxiv.org/abs/2612.45524](https://arxiv.org/abs/2612.45524)

    该论文通过机制实验揭示了图先验拟合网络中深度的双重角色：注意力分支仅在首层传递标签后即变得冗余且可自我修复，而消息传递分支在同质图上不可或缺，且预测形成的深度随图同质性增加而加深，表明循环 Transformer 块有望替代固定深度的图 PFN 模型。

    

    用于图的先验拟合网络（PFNs）可以在单次前向传播中对任意图上的节点进行分类。然而，它们的预测如何在各层之间形成仍不清楚。对于表格基础模型，机制研究表明，网络深度执行迭代细化，且单个循环的 Transformer 块即可恢复完整深度模型的效果。我们研究这一结论是否同样适用于图领域——在图中，每一层还需执行一跳传播。在 23 个基准数据集上对 12 层 NodePFN 进行的六项机制实验表明，深度扮演着两种角色：注意力分支在第一层完成标签传递，并在后续层中变得冗余且具备自我修复能力；而消息传递分支在同质图上仍然不可或缺，因为移除一跳传播所造成的损失会一直持续到最后一层。在 NodePFN 和 GraphPFN 中，预测形成的深度均随图同质性的增加而增加，且一项两类图的分析解释了为什么没有固定的深度（摘要在此处截断）

    arXiv:2612.45524v1 Announce Type: cross  Abstract: Prior-fitted networks (PFNs) for graphs classify nodes on arbitrary graphs in a single forward pass. However, how their predictions are formed across layers remains unclear. For tabular foundation models, mechanistic studies show that depth performs iterative refinement and that a single looped transformer block can recover a full-depth model. We investigate whether this holds for graphs, where each layer also performs one hop of propagation. Six mechanistic experiments on the 12-layer NodePFN across 23 benchmarks show that depth plays two roles. The attention branch transfers the labels in the first layer and becomes redundant and self-repairing in later layers. The message-passing branch remains necessary on homophilous graphs, where the loss caused by removing one hop persists to the last layer. The depth at which predictions form increases with homophily in both NodePFN and GraphPFN, and a two-class analysis explains why no fixed d
    
[^195]: ScattSBDD：多尺度图散射增强的扩散模型用于基于结构的药物设计

    ScattSBDD: Multi-Scale Graph Scattering-Enhanced Diffusion for Structure-Based Drug Design

    [https://arxiv.org/abs/2612.45519](https://arxiv.org/abs/2612.45519)

    ScattSBDD在口袋条件扩散模型的去噪过程中引入无参数的多尺度图散射损失来监督配体几何结构，不仅能区分传统坐标与距离误差无法区分的构型，还显著改善了生成配体的键长分布准确性。

    

    以口袋为条件的扩散模型（如DiffSBDD）在共价键分配之前生成原子坐标和原子类型。我们提出了ScattSBDD，该方法利用几何散射在去噪过程中监督配体的几何结构。散射损失在四个小波尺度上比较预测配体与天然配体中原子特征的空间组织，且不引入任何可训练参数。我们证明了该损失能够区分那些具有相同坐标重建误差和成对距离重建误差的构型。对于每个模型，我们从单次训练运行中选择了扩散验证损失最低的检查点，所选检查点在优化器更新次数上存在差异。每个模型为来自PDBbind v2020 refined子集的530个匹配口袋各生成100个配体。在结构松弛之前，生成配体与天然配体键长分布之间的平均Wasserstein-1距离从0.155742显著下降（摘要在此处截断）。

    arXiv:2612.45519v1 Announce Type: new  Abstract: Pocket-conditioned diffusion models such as DiffSBDD generate atomic coordinates and atom types before covalent bonds are assigned. We introduce ScattSBDD, which uses geometric scattering to supervise ligand geometry during denoising. The scattering loss compares the spatial organisation of atomic features in predicted and native ligands across four wavelet scales without introducing trainable parameters. We prove that this loss can distinguish configurations with identical coordinate and pairwise-distance reconstruction errors. For each model, we selected the checkpoint with the lowest diffusion validation loss from a single training run. The selected checkpoints differed in the number of optimiser updates. Each model generated 100 ligands per pocket for 530 matched pockets from the PDBbind v2020 refined set. Before relaxation, the mean Wasserstein-1 distance between generated and native bond-length distributions decreased from 0.155742
    
[^196]: 连接视觉与听觉：视听场景图生成的基准测试

    Connecting Sight and Sound: Benchmarking Audio-Visual Scene Graph Generation

    [https://arxiv.org/abs/2612.45514](https://arxiv.org/abs/2612.45514)

    该论文提出了AVSG基准，要求全模态模型将视频片段总结为以实体和声音为节点、以多模态关系为类型化边的视听场景图，并提供包含1024个人工校正片段的确定性评测方案，发现现有模型在关系识别上明显弱于节点识别。

    

    视频不仅包含实体和可听见的事件，还包含赋予它们意义的关系。一段摘要可能会提到一位音乐家、一把吉他和掌声，却不会说明吉他声是否可以被听到，或者观众是否正在对表演做出回应。我们提出了视听场景图基准，要求全模态模型将视频片段总结为视听场景图，其中可见的实体和声音作为节点，视觉-视觉、视觉-音频和音频-音频关系作为带类型的边。这样的图可以直接进行比较、查询和评分，在关系检索和结构化摘要方面具有潜在应用价值。AVSG 包含来自 455 个源视频的 1,024 个片段，并配有经过人工校正的场景图；通过盲测边审计来评估参考质量；并在无需大语言模型评判的情况下确定性地对预测结果进行评分。在十二种模型配置的评测中，关系得分始终落后于节点识别得分……

    arXiv:2612.45514v1 Announce Type: cross  Abstract: Videos contain not only entities and audible events, but also relationships that give them meaning. A summary may identify a musician, a guitar, and applause without saying whether the guitar is audible or the audience is responding to the performance. We introduce the Audio-Visual Scene Graph (AVSG) benchmark, which asks omni-modal models to summarize a clip as an audio-visual scene graph, with visible entities and sounds as nodes and visual-visual, visual-audio, and audio-audio relations as typed edges. Such graphs can be compared, queried, and scored directly, with potential applications in relational retrieval and structured summarization. AVSG contains 1,024 clips from 455 source videos with human-corrected graphs, assesses reference quality through a blinded edge audit, and scores predictions deterministically without an LLM judge. Across twelve model configurations, relation scores consistently trail node recognition, and rankin
    
[^197]: 标签并非真相：重新思考如何评估面向企业智能体的LLM评判器

    The Label Is Not the Truth: Rethinking How We Evaluate LLM Judges for Enterprise Agents

    [https://arxiv.org/abs/2612.45506](https://arxiv.org/abs/2612.45506)

    本文提出了以SOP为依据的LLM评判器系列，揭示程序性基准标签仅检查最终结果而忽视过程合规性，从而重新思考企业智能体中LLM评判器的评估方式。

    

    可靠的LLM评判器是不断演进的企业智能体在审计和更新发布层面的潜在构建模块。我们研究这些评判器能否区分成功的运行结果与对标准操作程序（SOP）的合规性。一个评判器要服务于跨业务领域的多个智能体，因此SOP是它所拥有的唯一业务知识。因此，一次运行只有在遵循了SOP的情况下才算成功。然而，评判器通常通过与基准标签的一致程度来验证，而对于程序性基准，这些标签仅检查最终状态或最终输出。为了弥合这一差距，本文做出了三项贡献。首先，我们引入了一系列以SOP为依据的评判器，它们结合了完整的SOP、轻量级指导、一个与领域无关的七条规则评分量表以及示例演示。其次，我们为四个公开基准的每次测试运行构建了人工标注的标签，并表明基准标签与……（原文摘要在此处截断）

    arXiv:2612.45506v1 Announce Type: new  Abstract: Reliable LLM judges are potential building blocks for the audit and update-release layers of evolving enterprise agents. We study whether these judges can distinguish successful outcomes from compliance with standard operating procedures (SOPs). One judge serves many agents across business domains, so the SOP is the only business knowledge it has. A run therefore counts as a success only if it followed the SOP. Yet judges are usually validated by how often they agree with benchmark labels, and for procedure benchmarks those labels check only the end state or the final output. In order to close this gap, in this paper we make three contributions. First, we introduce a family of SOP-grounded judges that combine the full SOP with light guidance, a domain-independent seven-rule rubric, and worked examples. Second, we build human-annotated labels for every test run of four public benchmarks, and show that the benchmark label disagrees with th
    
[^198]: 一个大语言模型能路由多少个智能体？生产级多智能体路由系统中的准确性、延迟与成本

    How Many Agents Can an LLM Route Over? Accuracy, Latency, and Cost in a Production Multi-Agent Routing System

    [https://arxiv.org/abs/2612.45484](https://arxiv.org/abs/2612.45484)

    本文提出一种免训练的三阶段多智能体路由方法（语义搜索+交叉编码器重排+LLM选择），并在包含1200多个子智能体的AWS生产级真实数据集上验证了其在准确性、延迟和成本方面的可行性与权衡。

    

    随着子智能体（工具或技能）数量的快速增长，大规模路由成为构建高效多智能体系统的关键瓶颈。在原生函数调用接口或提示词中列出所有子智能体，会因上下文长度受限、注意力退化以及高昂的延迟和成本而在规模化场景下失效。已有若干研究探讨了利用大量精心整理的工具调用数据集对检索模型进行微调，或使用智能体预执行轨迹来丰富嵌入文本。然而，这些方案在实际应用中部署友好性欠佳。本研究采用一种三阶段、免训练的方法，结合语义搜索、交叉编码器重排序器与LLM选择，全部使用现成的模型。该方法在一个从AWS Support生产流量中整理出的内部真实企业路由数据集（包含1200多个子智能体）上进行了验证。结果表明，三阶段方法

    arXiv:2612.45484v1 Announce Type: new  Abstract: With the rapid increase in sub-agents (tools, or skills), routing at scale becomes a critical bottleneck in building effective multi-agent systems. Listing all sub-agents in the native function-calling interface or prompts fails at scale due to limited context length, attention degradation, and prohibitive latency and cost. Several work investigated finetuning retrieval models with a large collection of curated tool-use datasets or enriching embedded texts with agent pre-execution traces. However, these solutions are not deployment friendly in practical applications. The current work employs a three-staged, training-free approach that combines semantic search, cross-encoder reranker and LLM selection, all using the off-the-shelf models. The approach is validated on an internal, real-world enterprise routing dataset (1.2K+ sub-agents) curated from the production traffic at AWS Support. The results demonstrate that the three-stage approach
    
[^199]: 基于机器学习的氡监测系统

    Machine Learning-Based Radon Monitoring System

    [https://arxiv.org/abs/2612.45478](https://arxiv.org/abs/2612.45478)

    本文开发了一种基于机器学习的室内氡浓度预测监测系统，可在氡浓度达到阈值时自动启动强制通风风扇，以降低室内氡浓度并减少噪音和成本。

    

    氡由于其放射性对人体细胞构成生物学威胁。它能够穿透人体并损伤细胞DNA，导致突变并干扰细胞动力学。因此，应尽量减少人体暴露于高浓度氡环境中。室内氡浓度取决于多种因素，例如室温、湿度水平、气流的存在、建筑物的天然地基、建筑结构等，而这些因素并不总是可以改变的。本文提出了一种通过强制通风向室内引入洁净空气来降低室内氡浓度的纠正措施。但由于强制通风会产生过多噪音（和成本），无法持续运行。因此，本文开发了一种基于机器学习的氡浓度预测系统，其输出在达到特定阈值时激活风扇控制系统。

    arXiv:2612.45478v1 Announce Type: cross  Abstract: Radon (Rn) is a biological threat to cells due to its radioactivity. It is capable of penetrating the human body and damaging cellular DNA, causing mutations and interfering with cellular dy-namics. Human exposure to high concentrations of Rn should, therefore, be minimized. The con-centration of radon in a room depends on numerous factors, such as room temperature, humidity level, existence of air currents, natural grounds of the buildings, building structure, etc. It is not always possible to change these factors. In this paper we propose a corrective measure for reducing indoor radon concentrations by introducing clean air into the room through forced ventilation. This cannot be maintained continuously because it generates excessive noise (and costs). Therefore, a system for predicting radon concentrations based on Machine Learning has been developed. Its output activates the fan control system when certain thresholds are reached.
    
[^200]: Zeta：一份日志，多个消费者——为 AI 智能体构建的数据库家族

    Zeta: One Log, Many Consumers -- A Database Family Built for AI Agents

    [https://arxiv.org/abs/2612.45476](https://arxiv.org/abs/2612.45476)

    Zeta 是一个基于“事务状态只存于日志和内存而非存储数据中”这一核心设计构建的数据库家族，行存储、列式存储、变更流和数据库分支等都作为日志的消费者，从而为 AI 智能体提供零拷贝分支、历史回溯和语句级撤销等独特能力。

    

    AI 智能体正在成为一种新型的数据库用户。它们构建并运营企业级应用程序，其业务数据规模不亚于任何传统业务，并且它们还维护自身的状态：它们会进行探索然后回退，以仅追加的方式记录自己的操作历史，运行环境从浏览器标签页到云端集群无处不在，并且在其训练数据中早已熟知数据库接口。Zeta 是一个用 Rust 从零开始编写的数据库家族，其建立在一个核心决策之上：事务状态只存在于日志和内存中，永远不会存储在持久化数据中，而所有服务于读取的存储组件——从行存储及其索引，到用于分析的列式存储、变更流，乃至整个数据库的分支——都是该日志的消费者。本报告描述了由这一决策推导出的系统架构，以及它如何实现两个目标。对于智能体而言，版本化数据提供了无需复制任何数据的分支、可保留任意时长历史的过去视图，以及语句粒度的撤销、保存点等能力。

    arXiv:2612.45476v1 Announce Type: cross  Abstract: AI agents are becoming a new kind of database user. They build and operate enterprise applications whose business data is as large as any, and they keep state of their own: they explore and back out, keep append-only records of what they did, run everywhere from a browser tab to a cloud fleet, and know the database interfaces in their training data. Zeta is a family of databases, written from scratch in Rust, built on one decision: transaction state lives in the log and in memory, never in the stored data, and the stores that serve reads, from the row store and its indexes to a columnar store for analytics, a change stream and branches of the whole database, are consumers of that log. This report describes the architecture that follows from the decision and how it serves two goals. For agents, versioned data gives branches that copy no data, a view of the past for as long as it is kept, and undo at the grain of a statement, a savepoint
    
[^201]: 无需固定方法的偏好引出：使用先验-数据拟合网络推断多准则方法及其参数

    Preference elicitation without a fixed method: inferring a multi-criteria method and its parameters with a prior-data fitted network

    [https://arxiv.org/abs/2612.45468](https://arxiv.org/abs/2612.45468)

    该论文提出利用在模拟决策者上训练的先验-数据拟合网络，在偏好引出过程中同时推断多准则决策方法及其参数，而无需事先固定方法，并在25个回答后对80%的模拟决策者正确识别出真实方法。

    

    多准则决策辅助中的引出程序通过决策者对少数问题的回答来推断某一方法的参数。通常，方法在引出开始之前就已固定，决策者的回答仅用于设定该方法的参数。我们提出同时推断方法本身及其参数。先验-数据拟合网络是一种在模拟决策者上一次性训练好的神经网络。它接收已回答的问题，并在单次评估中返回六种方法各自的后验概率以及每种方法参数的分布。模拟决策者的回答带有噪声，且可能表现出无差异或无法进行比较的情况。下一个问题可以被选择为对方法本身或其参数最具信息量的问题。通过选择性问题，在10个回答后，56%的模拟决策者所推断的最可能方法即为真实方法；在25个回答后，这一比例达到80%。这些比例是后验……

    arXiv:2612.45468v1 Announce Type: new  Abstract: Elicitation procedures in multi-criteria decision aid infer the parameters of a method from the answers of a decision maker to a few questions. The method is usually fixed before the elicitation starts, and the answers serve only to set its parameters. We propose to infer the method together with its parameters. A prior-data fitted network is a neural network trained once on simulated decision makers. It receives the answered questions and returns, in a single evaluation, a posterior probability for each of six methods and a distribution over the parameters of each of them. The simulated decision makers answer with noise, and may be indifferent or unable to compare. The next question can be chosen as the most informative about the method or about its parameters. With chosen questions, the most probable method is the true one for 56% of simulated decision makers after 10 answers and for 80% after 25. These shares are those of the posterio
    
[^202]: YiMu：以多样化控制实时执导你的虚拟形象

    YiMu: Direct Your Avatar in Real Time with Versatile Control

    [https://arxiv.org/abs/2612.45409](https://arxiv.org/abs/2612.45409)

    YiMu是一个交互式视频生成模型系列，其首个模型YiMu v1可根据参考图像、语音参考和文本指令流实时生成音画同步的虚拟形象，并支持用户在生成过程中对音色、动作、物体交互及场景进行多样化控制与编辑。

    

    arXiv:2612.45409v1 公告类型：cross 摘要：交互式视频生成要求模型能够响应一系列控制信号，同时保持时间上的连贯性。多模态条件控制和实时生成方面的最新进展，催生了从数字人助手到交互式视频编辑和电影制作等多种应用。我们推出了YiMu，这是一个用于交互式视频生成的模型系列。该系列中的第一个模型YiMu v1专注于实时视听虚拟形象生成。给定一张参考图像、一个语音参考以及一段文本指令流，YiMu v1能够联合生成同步的语音和视频。用户可以选择虚拟形象的音色，指导其语音和肢体动作，指定其与物体的交互方式，并在生成过程中编辑场景。我们通过两个阶段的教师强制将双向的MiniMax-H3骨干网络适配为因果自回归生成，首先在通用视频上进行训练，然后在带有时间对齐的虚拟形象视频上进行训练……

    arXiv:2612.45409v1 Announce Type: cross  Abstract: Interactive video generation requires models to respond to a sequence of control signals while maintaining temporal coherence. Recent advances in multimodal conditioning and real-time generation have enabled applications ranging from digital human assistants to interactive video editing and film production. We introduce YiMu, a family of models for interactive video generation. The first model in the series, YiMu v1, focuses on real-time audiovisual avatar generation. Given a reference image, a voice reference, and a stream of text instructions, YiMu v1 jointly generates synchronized speech and video. Users can select the avatar's timbre, direct its speech and body movements, specify how it interacts with objects, and edit the scene during generation. We adapt the bidirectional MiniMax-H3 backbone to causal autoregressive generation through two stages of teacher forcing, first on general videos and then on avatar videos with time-align
    
[^203]: 超越热启动：更好的发现何时才能转化为更好的自我改进？

    Beyond Warm Starts: When Does Better Discovery Translate into Better Self-Improvement?

    [https://arxiv.org/abs/2612.45398](https://arxiv.org/abs/2612.45398)

    该研究发现更强的发现能力并不必然带来更好的自我改进——尽管冻结权重大模型在发现阶段胜过经典规则，其部署增益有限，递归宏库与编辑反馈优胜者均无一致优势，唯有交叉操作加多重检查机制能将下行风险降低 98%。

    

    以“迄今最优候选”来评估自我改进智能体，会掩盖有限反馈能否真正部署所发现的成果、或能否选择有用的父代这一问题。在十个多精度物理任务中，在精确表达能力完全对等（F_L = F_0）的条件下，冻结权重模型（qwen4-max、deepseek-v4-pro）在 21/32 个两轮池中胜过强经典规则（ARD-Var），但在不相交起始块中仅有 14/32（Qwen，-.00720）和 11/32（DeepSeek，-.00760）实现了部署增益。在 87.7%–92.0% 的后续源提案中调用递归宏，相比池化蒸馏或无库（L_0）并未带来一致的迁移优势，这在 2×2 跨模型 PDE 研究中同样成立；在共享历史条件下的 192 组随机化父代编辑对中，编辑反馈优胜者也未带来发现增益（-.00081，p=.457）。在四轮在线 PDE/ODE 实验（20 个新块）中，交叉操作加上 60×4 检查相比贪婪搜索将下行风险降低了 98%（p……

    arXiv:2612.45398v1 Announce Type: cross  Abstract: Evaluating self-improving agents by best-so-far candidates hides whether finite feedback can deploy discoveries or select useful parents. Under exact expressivity parity ($\mathcal{F}_{\mathcal{L}}=\mathcal{F}_0$) across ten multifidelity physics tasks, frozen-weight models (qwen4-max, deepseek-v4-pro) beat a strong classical rule (ARD-Var) in 21/32 two-round pools yet deployed gains in only 14/32 (Qwen, $-.00720$) and 11/32 (DeepSeek, $-.00760$) disjoint-start blocks. Invoking recursive macros in 87.7%-92.0% of later source proposals gave no consistent transfer edge over pooled distillation or no library ($L_0$), including in a $2\times 2$ cross-model PDE study, and 192 randomized parent-edit pairs under shared history showed no discovery gain from editing the feedback winner ($-.00081$, $p=.457$). Over four online PDE/ODE rounds (20 fresh blocks), crossover plus a $60\times 4$ check cut downside by 98% versus greedy search ($p_{\math
    
[^204]: 同伦类型论中 S⁷ 上的 H-空间结构

    An $H$-space structure on $S^7$ in homotopy type theory

    [https://arxiv.org/abs/2612.45268](https://arxiv.org/abs/2612.45268)

    本文在同伦类型论的形式化证明库 agda-unimath 中，成功实现了对 S⁷ 上未截断 H-空间结构的自动形式化。

    

    我们描述了在 agda-unimath（同伦类型论领域的一个大型形式化证明库）中，对 S⁷ 上未截断的 H-空间结构进行的一次成功的自动形式化。

    arXiv:2612.45268v1 Announce Type: cross  Abstract: We describe a successful autoformalization of an untruncated $H$-space structure on $S^7$ in the setting of agda-unimath, a major library of formal proofs in homotopy type theory.
    
[^205]: 一种基于效用理论的跨异构出行调查方式选择语言模型

    A Utility-Grounded Language Model for Mode Choice Across Heterogeneous Travel Surveys

    [https://arxiv.org/abs/2612.45041](https://arxiv.org/abs/2612.45041)

    本文提出了一种基于效用理论的语言模型（UGLM），通过将自回归语言建模与随机效用最大化理论相结合，在单一架构中从多个异构出行调查（如Swissmetro、伦敦和加拿大调查）中学习出行方式选择，同时保留调查特有变量并处理缺失信息，确保预测的行为一致性。

    

    我们开发了一种用于出行方式选择的基于效用的语言模型（UGLM），该模型能够在单一架构中从异构的出行调查中学习，同时保留各调查特有的变量，并明确处理缺失信息。通过一种领域特定的调查语言，以通用的词汇和语法来表示出行者特征、出行条件和交通方式备选方案。该模型通过共享解码器结合了两个互补的学习头：一个自回归语言建模头，用于预测连续的词元；另一个基于随机效用最大化理论的效用头，确保模型对服务属性响应的行为一致性。该框架使用Swissmetro、伦敦乘客方式选择和加拿大Bridging Divides三项调查进行评估，这些调查跨越近三十年，并同时包含陈述偏好与显示偏好数据。尽管在单一模型中表达了这些不同的场景，UG...

    arXiv:2612.45041v1 Announce Type: new  Abstract: We develop a utility-grounded language model (UGLM) for mode choice that learns from heterogeneous travel surveys within a single architecture while retaining survey-specific variables and explicitly accommodating missing information. A domain-specific survey language represents traveller characteristics, trip conditions and transport alternatives through a common vocabulary and grammar. The model combines two complementary learning heads through a shared decoder: an autoregressive language-modelling head that predicts successive tokens and a utility head grounded in random utility maximization theory that ensures behavioural consistency in responses to service attributes. The framework is evaluated using Swissmetro, London Passenger Mode Choice and Canadian Bridging Divides surveys, spanning nearly three decades and incorporating both stated and revealed preferences. Despite representing these distinct settings within a single model, UG
    
[^206]: OrgLaw：通过缩放定律连接组织拓扑与上下文表示

    OrgLaw: Bridging Organizational Topology and Context Representation via Scaling Laws

    [https://arxiv.org/abs/2612.44876](https://arxiv.org/abs/2612.44876)

    本文提出 OrgGrid 受控基准并推导出 OrgLaw 缩放定律，证明大语言模型智能体的任务成功率与执行成本可由可测量的组织上下文维度精确预测，从而实现条件感知的最优上下文表示选择。

    

    arXiv:2612.44876v1 公告类型：cross 摘要：面向大型语言模型智能体的组织上下文涵盖异构数据源、复杂的角色与权限结构以及多领域任务，然而现有的长上下文方法将上下文视为扁平的词元序列，忽视了组织和任务结构如何影响性能与成本。为了系统地研究这一问题，我们构建了 OrgGrid，一个涵盖 84 个组织世界、2,688 个任务和五种上下文表示的受控基准，并评估了十个模型以推导出 OrgLaw——组织上下文的经验缩放定律。我们表明，任务成功率和执行成本均受到可测量的组织上下文维度的紧密支配，回归缩放模型在六个不同的模型上实现了平均 R² = 0.842 的成功率拟合和 R² = 0.993 的成本拟合，同时没有任何单一表示在所有情形下都普遍最优。在 OrgLaw 的指导下，条件感知选择能够识别出最优的上下文表示。

    arXiv:2612.44876v1 Announce Type: cross  Abstract: Organizational contexts for large language model agents span heterogeneous sources, intricate role and access structures, and multi-domain tasks, yet existing long-context methods treat context as flat token sequences and overlook how organizational and task structure shape performance and cost. To study this systematically, we build OrgGrid, a controlled benchmark covering 84 organizational worlds, 2,688 tasks, and five context representations, and evaluate ten models to derive OrgLaw, empirical scaling laws for organizational context. We show that both task success and execution cost are closely governed by measurable organizational context dimensions, with regression scaling models achieving an average $R^2 = 0.842$ for success and $R^2 = 0.993$ for cost across six diverse models, while no single representation is universally optimal across regimes. Guided by OrgLaw, condition-aware selection identifies the optimal representation in
    
[^207]: LLaDA3.0-Live：实时全双工中的倾听、说话与任务委托

    LLaDA3.0-Live: Listening, Speaking, and Delegating in Real-Time Full Duplex

    [https://arxiv.org/abs/2612.44721](https://arxiv.org/abs/2612.44721)

    LLaDA3.0-Live是一个开源的实时全双工语音对话模型，通过混合专家Thinker骨干（联合自回归与块扩散目标实现自推测解码）和仅10毫秒首帧延迟的Talker解码器，在统一因果时间线上实现倾听、说话与任务委托的实时协同，并在对话动态基准上取得94.3的高分。

    

    我们推出了LLaDA3.0-Live，这是一个开源的全双工语音到语音模型，集成了流式音频编码器、79亿参数的混合专家语言骨干网络Thinker（激活参数13亿）以及富有表现力的流式音频解码器Talker。该模型专为实时交互设计，将感知、生成与任务委托对齐到统一的因果时间线上，以处理停顿、附和回应与打断。对于搜索和计算机操作代理等高级委托任务，它将对话与后台执行及信息整合解耦。为降低延迟，Thinker在共享骨干网络中联合优化自回归与块扩散目标以实现自推测解码，而Talker实现了约10毫秒的首帧延迟，并可对韵律、情感、方言及副语言特征进行细粒度控制。LLaDA3.0-Live在Artificial Analysis Intelligence Index对话动态基准上获得94.3分（600毫秒打断和9……

    arXiv:2612.44721v1 Announce Type: cross  Abstract: We introduce LLaDA3.0-Live, an open-source full-duplex speech-to-speech model integrating a streaming audio encoder, a 7.9B mixture-of-experts language backbone Thinker (1.3B active), and an expressive streaming audio decoder (Talker). Designed for real-time interaction, it aligns perception, generation, and delegation along a unified causal timeline to handle pauses, backchannels, and interruptions. For advanced delegation such as search and computer-use agents, it decouples dialogue from background execution and information integration. To reduce latency, Thinker jointly optimizes autoregressive and block diffusion objectives in a shared backbone for self-speculative decoding, while Talker achieves ~10~ms first-frame latency with fine-grained control over prosody, emotion, dialects, and paralinguistics. LLaDA3.0-Live scores 94.3 on the Artificial Analysis Intelligence Index Conversational Dynamics benchmark (600~ms interruption and 9
    
[^208]: webProgramBench：编程智能体能否通过黑盒交互从零重建真实运行的应用？

    webProgramBench: Can Coding Agents Reconstruct Live Applications from Scratch via Black-Box Interaction?

    [https://arxiv.org/abs/2612.44359](https://arxiv.org/abs/2612.44359)

    该论文提出 webProgramBench，首个基于执行的基准，要求编程智能体在无法访问源代码的情况下，通过黑盒交互主动探索真实运行的应用并从零重建出可部署的实现，从而克服现有基准中视觉相似性等评估方式易被捷径方案规避的问题。

    

    编程智能体（Coding Agents）近期在修复现有代码库中的漏洞和实现新功能方面取得了重大进展，然而从零开始构建完整的真实世界应用仍然是一个未解的挑战。现有的软件开发基准仅通过需求驱动的代码生成和基于截图的界面克隆来评估这一能力的部分方面，其评估侧重于视觉相似性、部分功能检查或基于模型的判断，这为通过评估的“捷径”方案留下了空间。为解决这些局限，我们提出了 webProgramBench，这是首个基于执行的基准测试，用于评估大语言模型能否通过黑盒交互从零重建真实运行的应用。webProgramBench 要求智能体主动探索一个运行中的参考应用，并在无法访问其源代码的前提下，以可部署的实现方式重建其行为。

    arXiv:2612.44359v1 Announce Type: cross  Abstract: Coding agents have recently achieved substantial progress in fixing bugs and implementing features within existing repositories, yet building complete real-world applications from scratch remains an open challenge. Existing software-development benchmarks assess only partial aspects of this capability through requirement-driven generation and screenshot-based interface cloning. Their evaluations emphasize visual similarity, selected functional checks, or model-based judgments, leaving room for shortcut solutions that pass evaluation. To address these limitations, we introduce webProgramBench, the first execution-based benchmark for evaluating whether LLMs can reconstruct real-world live applications from scratch through black-box interaction. webProgramBench requires agents to actively explore a live reference application and reconstruct its behavior in a deployable implementation, without access to its source code. To evaluate task pe
    
[^209]: 当智能体能够重写模型权重时

    When Agents Can Rewrite Model Weights

    [https://arxiv.org/abs/2612.44245](https://arxiv.org/abs/2612.44245)

    研究表明，最新前沿模型驱动的编程智能体无需梯度即可直接编辑模型权重，能有效控制输出格式、修复训练故障并重构架构（如恢复受损RL运行的78.2%损失分数），为引导模型训练提供了数据工程和算法设计之外的第三条路径。

    

    LLM智能体能通过直接编辑模型权重来提升模型性能吗？在不使用梯度的情况下测试编程智能体，我们发现提升推理能力十分困难：此前在MATH-500上报告的性能提升，大部分其实来自修复一个文本重复输出的bug。智能体在控制回复格式、修复训练故障和重构架构方面则更为成功。GPT-6.3在五条输出规则上取得了95.6%的平均遵循率，并且在十二个受损的强化学习运行中恢复了78.2%的损失分数，而固定脚本仅能恢复23.5%。在一个8亿参数的模型中，仅编辑约一千个权重就几乎消除了回答后的重启现象。这种能力仅在近几个月才出现：更早的前沿模型（GPT-5.6）在不使用梯度的情况下几乎完全无法完成这类任务。直接编辑模型权重如今可能成为引导模型训练的第三条路径，与数据工程和算法设计并列。由于每一步中变化的权重数量极其庞大，这长期以来超出了……

    arXiv:2612.44245v1 Announce Type: new  Abstract: Can an LLM agent improve a model's performance by directly editing its weights? Testing coding agents without gradients, we found improving reasoning difficult: fixing a repetition bug accounted for much of a previously reported gain on MATH-500. Agents had more success controlling reply format, repairing training faults and restructuring architectures. GPT-6.3 achieved 95.6% mean compliance across five output rules, and across twelve damaged RL runs recovered 78.2% of the lost score, compared with 23.5% for a fixed script. In an 800M model, editing about a thousand weights nearly eliminated post-answer restarts. This ability emerged only in recent months: an earlier frontier model (GPT-5.6) failed almost completely without gradients. Directly editing a model's weights could now offer a third way to steer training, alongside data engineering and algorithm design. The sheer number of weights changing at each step has long put this beyond 
    
[^210]: HyperCLOVA X Omni：面向真实世界服务的有益且可靠智能体编排

    HyperCLOVA X Omni: Orchestrating Helpful and Reliable Agents for Real-World Services

    [https://arxiv.org/abs/2612.43893](https://arxiv.org/abs/2612.43893)

    HyperCLOVA X Omni 是一个实用、低成本且可控的多模态智能体模型，仅凭截图即可在 24 个真实运行的韩国网站上完成 88.3% 的任务，成本仅为最佳商业模型的约二十分之一，并在多数韩文视觉语言、文本和工具使用基准上领先同类开源模型。

    

    我们提出 HyperCLOVA X Omni，这是一个为在真实服务中充当智能体而构建的多模态模型。它接收文本、图像、视频和音频作为输入，并以文本和工具调用进行响应，其设计目标是实用、经济且可控。在 K-OnlineWebArena（我们在 24 个真实运行的韩国网站上建立的包含 692 个任务的内部基准测试）上，它仅凭截图即可完成 88.3% 的任务，与我们对比的最佳商业 API 模型相差不到 3.9 个百分点。得益于其混合专家语言模型架构以及使用屏幕画面而非页面文本的做法，在 GPU 租用价格下，它完成单个任务的成本仅为 0.46 美分，是六个对比模型中最低的，约为最佳模型成本的二十分之一。在与同级别的开源模型对比中，它在八个韩文视觉语言基准中的七个、四个韩文文本基准中的三个以及十个工具使用基准中的六个上取得最高分。在他人共享的服务上运行的智能体还必须遵守其运营者设定的界限。我们的配套基准测试表明，策略在……（原文摘要在此处截断）

    arXiv:2612.43893v1 Announce Type: cross  Abstract: We present HyperCLOVA X Omni, a multimodal model built to work as an agent on real services. It takes text, images, video, and audio and responds with text and tool calls, and it is designed to be useful, affordable, and controllable. On K-OnlineWebArena, our internal benchmark of 692 tasks on 24 live Korean websites, it completes 88.3% from screenshots alone, within 3.9 points of the best commercial API model we compare. Its mixture-of-experts language model and its use of the screen instead of the page text keep one task at 0.46 US cents at the GPU rental price, the lowest of six models and about one twentieth of the best model's cost. Against open models of a similar class, it scores highest on seven of eight Korean vision-language, three of four Korean text, and six of ten tool-use benchmarks. An agent on services that other people share must also keep to the line its operator sets. Our companion benchmark shows that a policy in th
    
[^211]: SHED：在大语言模型中解耦参数化知识与智能体能力

    SHED: Decoupling Parametric Knowledge from Agentic Capabilities in Large Language Models

    [https://arxiv.org/abs/2612.43735](https://arxiv.org/abs/2612.43735)

    SHED是一种免训练的混合专家模型剪枝方法，首次实现了将大语言模型中的参数化事实知识与智能体执行能力解耦，在剪除50%专家的情况下仍保留89%以上的开放卷准确率和88%的交互性能，并将并发KV缓存容量翻倍。

    

    编程智能体可以通过检索和工具按需获取事实信息，但在规划、解读证据和执行操作方面仍依赖于模型自身的容量。因此我们提出问题：能否将参数化知识与大语言模型的智能体能力解耦？通过对四个稀疏混合专家（MoE）模型进行探测与干预，我们发现事实回忆与交互执行在不同路由专家之间呈现部分分离，而开放卷（open-book）阅读与问答偏好共享相同的专家，且长提示词会遮蔽短动作的信号。我们提出SHED，一种免训练方法，通过执行和证据使用在后归一化中的偏移来为专家打分，并借助特异性指标上调短动作和段落辅助答案标记的权重。在三代Qwen模型上的实验表明，50%的专家剪枝使闭卷事实回忆降至父模型的40%以下，同时保留89%以上的开放卷准确率和88%的交互得分，并将并发8K KV缓存容量翻倍。SHED在50%和62.5%剪枝率下全面领先三个基线方法，且优势差距持续扩大。

    arXiv:2612.43735v1 Announce Type: new  Abstract: Coding agents can acquire facts on demand via retrieval and tools, yet still rely on model capacity to plan, interpret evidence, and act. We therefore ask: Can parametric knowledge be decoupled from agentic capabilities in LLMs? Probing and intervening on four sparse mixture-of-experts models, we find that factual recall and interactive execution partially dissociate across routed experts, whereas open-book reading shares QA-preferring experts and long prompts obscure short actions. We propose SHED, a training-free method scoring experts by post-normalization shifts in execution and evidence use, upweighting short actions and passage-aided answer tokens via specificity. Across three Qwen generations, 50% pruning cuts closed-book recall below 40% of the parent while keeping over 89% of open-book accuracy and 88% of interactive score, doubling concurrent 8K KV capacity. SHED leads all three baselines at 50% and 62.5%, widening its margin t
    
[^212]: 基于教学知识规划的题库级问题生成统一框架

    A Unified Framework for Bank-Level Question Generation via Pedagogical Knowledge Planning

    [https://arxiv.org/abs/2612.42781](https://arxiv.org/abs/2612.42781)

    该论文提出D2QB统一框架，通过模拟专家工作流程——将教学需求转化为个性化教学原则、构建教学知识图谱并采用重要性-相关性-多样性（IRD）选择机制进行智能知识规划——实现跨学科、可扩展的个性化题库生成。

    

    大规模个性化学习的兴起增加了对既可扩展又个性化的题库的需求。然而，现有的自动生成方法在题库级知识规划方面仍显不足，导致知识分配不佳、个性化程度有限，以及跨学科和不同题库规模下的可扩展性较弱。在这项工作中，我们提出了D2QB（Document-to-Question Bank，文档到题库），一个面向跨学科个性化题库生成的统一框架。D2QB通过模拟专家工作流程，首先将教学需求转化为个性化教学原则；然后构建带有重要性和相关性标注的教学知识图谱，并引入重要性-相关性-多样性（IRD）选择机制以实现智能知识规划；最后，一种带有精炼机制的记忆引导问题设计策略在生成过程中保持问题的多样性和正确性……

    arXiv:2612.42781v1 Announce Type: cross  Abstract: The rise of large-scale personalized learning has increased the need for question banks that are both scalable and personalized. However, existing automatic generation methods still fall short in bank-level knowledge planning, leading to poor knowledge allocation, limited personalization, and weak scalability across disciplines and bank sizes. In this work, we propose D2QB (Document-to-Question Bank), a unified framework for personalized question bank generation across diverse disciplines. D2QB simulates expert workflows by first transforming pedagogical requirements into personalized instructional principles. Then, it constructs a Pedagogical Knowledge Graph with importance and relevance annotations and introduces an Importance-Relevance-Diversity (IRD) selection mechanism for intelligent knowledge planning. Finally, a memory-guided question design strategy with a refinement mechanism preserves question diversity and correctness durin
    
[^213]: Soccer4D：基于专用感知与视觉-语言推理的单目足球比赛重建

    Soccer4D: Monocular Match Reconstruction via Specialist Perception and Vision-Language Reasoning

    [https://arxiv.org/abs/2612.42206](https://arxiv.org/abs/2612.42206)

    该论文提出Soccer4D系统，通过球场标线相机标定、专用感知模块（球员与球跟踪、3D姿态估计、球高预测）、球运动物理模型拟合以及视觉-语言模型识别被动运动区间，实现了从单一转播视角对足球比赛的4D重建。

    

    我们提出了Soccer4D，一个从单一转播视角对足球比赛进行4D重建的系统。它能够恢复整个比赛过程中球的3D轨迹以及每名球员的位置和身体姿态。与转播画面高度吻合的重建结果可以从另一个角度揭示出深度和姿态上的较大误差。远处的球员在画面中仅占据极少的像素，使得对其朝向和肢体动作的估计十分困难；而即使球的预测高度存在微小误差，也会使重建轨迹在球场上产生数米的偏移。我们利用球场标线对相机进行标定。我们的感知模块跟踪球员和球，估计3D身体姿态，并预测球的高度。我们还在球自由飞行和滚动的过程中，对球的2D轨迹拟合物理模型，每次拟合都能提供球3D轨迹的局部估计。视觉-语言模型（VLM）通过检测球员触球或球反弹的时刻，来识别这些球被动运动的区间。

    arXiv:2612.42206v1 Announce Type: new  Abstract: We present Soccer4D, a system for 4D reconstruction of soccer matches from a single broadcast view. It recovers the ball's 3D trajectory and each player's position and body pose throughout a play. A reconstruction that closely matches the broadcast can reveal large errors in depth and pose from another angle. Distant players occupy few pixels, making their orientation and limb movements difficult to estimate. Even a small error in ball height can shift the reconstructed trajectory by several meters on the pitch. We calibrate the camera using pitch markings. Our perception module tracks players and the ball, estimates 3D body poses, and predicts ball height. We also fit physical models to the ball's 2D track during free flight and rolling. Each fit provides a local estimate of the ball's 3D trajectory. A vision-language model (VLM) identifies these intervals of passive motion by detecting when a player touches the ball or the ball bounces
    
[^214]: Chronicle：面向实时双脑语音智能体的统一数据、后训练与评估框架

    Chronicle: A Unified Data, Post-Training, and Evaluation Framework for Real-Time Dual-Brain Voice Agents

    [https://arxiv.org/abs/2612.41890](https://arxiv.org/abs/2612.41890)

    该论文提出Chronicle与WavAgentBench框架，首次为协同实时全双工前脑与异步通用后脑的双脑语音智能体提供了统一的实时执行数据合成、后训练与框架无关的解耦评估方案。

    

    我们提出了Chronicle与WavAgentBench，这是一个面向语音智能体的统一数据合成、后训练与评估框架，用于协调实时全双工的“前脑”与异步通用“后脑”的协作。WavAgentBench包含1,007个实时沙箱实例（749个单轮快照和258个端到端任务），覆盖代码与通用领域；通过框架无关的设计，它支持对独立前脑、单一框架下跨模型泛化能力以及完整系统性能的解耦评估，涵盖直接对话、本地工具使用与异步委托等场景。在数据构建方面，我们构建了一条实时执行闭环采集流水线，将编码任务约束、知识边界与依赖门控节点的离线用户行为规范，与具备只读环境感知、异步时序决策及第一人称评估能力的在线智能体用户模拟器相解耦……

    arXiv:2612.41890v1 Announce Type: cross  Abstract: We introduce Chronicle and WavAgentBench, a unified data synthesis, post-training, and evaluation framework for voice agents that coordinate a real-time full-duplex front-brain with an asynchronous generalist back-brain. WavAgentBench comprises 1,007 live sandbox instances (749 single-turn snapshots and 258 end-to-end tasks) across code and generalist domains; through a harness-agnostic design, it enables decoupled evaluation of standalone front-brains, single-harness cross-model generalization, and full system performance across direct chat, local tool use, and asynchronous delegation. For data construction, we build a live-execution closed-loop collection pipeline that decouples offline user behavior specifications encoding task constraints, knowledge boundaries, and dependency-gated nodes from an online agentic user simulator equipped with read-only environment perception, asynchronous timing decisions, and first-person appraisal to
    
[^215]: ConWise-FT：微调与融合图像投影器以实现少样本生物医学视觉语言模型适配

    ConWise-FT: Fine-Tuning and Blending the Image Projector for Few-Shot Biomedical VLM Adaptation

    [https://arxiv.org/abs/2612.39196](https://arxiv.org/abs/2612.39196)

    ConWise-FT通过仅微调BiomedCLIP的图像投影层并将训练好的投影器与预训练权重融合，在无需新增任何参数的情况下实现了高效的少样本生物医学视觉语言模型适配。

    

    近年来针对生物医学视觉语言模型（VLM）的少样本适配方法通常会向模型添加提示、原型学习器或适配器模块。这些新增组件使训练变得复杂，在某些方法中还使推理也变得复杂，而这种复杂性往往是不必要的。我们提出了ConWise-FT，一种新的少样本适配方法，它仅对BiomedCLIP的图像投影层进行微调，且不增加任何新参数。该方法保持图像编码器和完整的文本处理管线冻结，通过交叉熵损失和监督对比项来更新图像投影层。由于仅在少量验证样本上选择超参数并不可靠，而一些少样本方法甚至完全避免验证，考虑到训练本身是轻量级的（仅在缓存特征上微调投影层这一层），ConWise-FT改为在一次批量运行中针对固定超参数网格的所有配置训练投影器，然后将每个训练好的投影器向预训练权重方向进行融合

    arXiv:2612.39196v1 Announce Type: cross  Abstract: Recent methods for few-shot adaptation of biomedical vision-language models (VLMs) add prompts, prototype learners or adapters to the model. These additions complicate training and, in some methods, inference as well, often unnecessarily. We propose ConWise-FT, a new few-shot adaptation method that fine-tunes only the image projection layer of BiomedCLIP and adds no new parameters. It keeps the image encoder and the full text pipeline frozen and updates the image projection layer with a cross-entropy loss and a supervised contrastive term. Selecting hyperparameters on just a few validation examples is unreliable, and some few-shot methods avoid validation altogether. Since training is lightweight (fine-tuning only one layer, the projector, on cached features), ConWise-FT instead trains projectors for all configurations of a fixed hyperparameter grid in one batched run. Then, it blends each trained projector back towards the pre-trained
    
[^216]: ERP-JEPA：面向企业软件规划的潜在世界模型

    ERP-JEPA: A Latent World Model for Planning in Enterprise Software

    [https://arxiv.org/abs/2612.38630](https://arxiv.org/abs/2612.38630)

    提出ERP-JEPA——一个动作条件化的联合嵌入世界模型，可直接预测ERP软件中下一页面与隐藏数据库状态的潜在表示（无需生成文本），并发布首个将企业GUI动作与隐藏业务状态配对的公开数据集ERP-200k（含21.8万条ERPNext转换记录），在未见文档类型的规划任务中以68.9%的平均准确率超越各基线。

    

    企业资源规划（ERP）软件隐藏了其大部分状态：一次点击既可能改变可见的表单界面，同时又可能在数据库中移动库存或过账分类账条目，因此ERP软件的世界模型必须同时预测下一页面和隐藏的业务状态。我们提出了ERP-JEPA，这是一个动作条件化的联合嵌入世界模型，它直接预测学习到的下一页面和数据库的潜在表示，而无需生成文本。我们还发布了ERP-200k数据集，包含218,509条ERPNext转换记录，这些记录在含合成记录的自托管部署中采集，每次动作前后均记录了数据库状态；据我们所知，这是首个将企业GUI动作与隐藏业务状态配对的公开数据集。我们在四种训练中从未见过的文档类型上进行评估。在规划任务（即选择哪个候选动作能够产生给定的数据库变化）中，ERP-JEPA在三次运行中平均以68.9%的准确率选出正确动作，并将其排在每个基线方法之上。

    arXiv:2612.38630v1 Announce Type: new  Abstract: Enterprise resource planning (ERP) software hides most of its state: one click can change the visible form while also moving stock or posting ledger entries in the database, so a world model of ERP software must predict both the next page and the hidden business state. We present ERP-JEPA, an action-conditioned joint-embedding world model that predicts learned latents of the next page and of the database, without generating text. We also release ERP-200k, 218,509 ERPNext transitions recorded with the database before and after every action in a self-hosted deployment with synthetic records; to our knowledge it is the first public dataset that pairs enterprise GUI actions with hidden business states. We evaluate on four document types never seen in training. In Planning, choosing which candidate action produces a given database change, ERP-JEPA picks the correct action in 68.9% of cases on average over three runs and ranks it above each wr
    
[^217]: CliniAtlas智能体框架在全量525例HealthBench专业基准上的三组对比评估

    Three-Arm Evaluation of the CliniAtlas Agentic Harness on the Full 525-Case HealthBench Professional Benchmark

    [https://arxiv.org/abs/2612.35713](https://arxiv.org/abs/2612.35713)

    本研究通过三组递进式对比评估证明，CliniAtlas智能体框架凭借自适应路由、实时多源医学检索、结构化审查与引用验证等机制，能在四个模型骨干上单调提升全量525例HealthBench专业基准的得分，显著增强大语言模型在医学场景中的可靠性。

    

    结构化临床框架是提升大语言模型在医学领域可靠性的一种有前景的途径，因为模型独立生成的回答经常遗漏安全边界、接受有缺陷的前提假设，或缺乏可验证的引用。我们在全部525个HealthBench专业案例以及四个模型骨干（DeepSeek V4.1 Flash、Gemini 3.8 Flash、Qwen4-35B-A3B和Inkling-2-Mini）上，评估了CliniAtlas智能体框架的嵌套式三组递进设计。每个模型分别以三种配置运行：独立的基础模型、附加基础框架策略层（规则）的模型，以及在完整CliniAtlas框架（流水线）内运行的模型，后者增加了自适应路由、实时多源医学检索、条件性结构化审查和引用验证。全部525个案例在每组配置中均使用Amazon Bedrock Claude Sonnet 5.5（低推理模式）评分一次，其中随机抽取20%的样本（n = 105）由GPT-5.4独立重新评分。合并的长度调整分数呈单调递增……（原文摘要在此处截断）

    arXiv:2612.35713v1 Announce Type: new  Abstract: Structured clinical harnesses are a promising way to improve large language model reliability in medicine, as standalone completions frequently omit safety boundaries, accept flawed premises, or lack verifiable citations. We evaluated the nested three-arm progression of the CliniAtlas agentic harness across all 525 HealthBench Professional cases and four model backbones (DeepSeek V4.1 Flash, Gemini 3.8 Flash, Qwen4-35B-A3B, and Inkling-2-Mini). Each model ran as a standalone Base Model (Alone), with the foundational Harness Policy Layer (Rules), and within the Full CliniAtlas Harness (Pipeline), which adds adaptive routing, live multi-source medical retrieval, conditional structured review, and citation validation. All 525 cases were graded once per arm using Amazon Bedrock Claude Sonnet 5.5 (low reasoning), with a random 20% sample ($n = 105$) independently re-graded by GPT-5.4. Pooled length-adjusted scores increased monotonically from
    
[^218]: 语言推理JEPA：面向语言规划的潜在世界模型

    Language-Reasoning JEPA: A Latent World Model for Planning over Language

    [https://arxiv.org/abs/2612.35332](https://arxiv.org/abs/2612.35332)

    该论文提出LR-JEPA，将动作条件化的联合嵌入预测架构（JEPA）从视觉规划迁移到语言推理，把每个推导步骤当作动作、从零训练预测其结果句子的潜在嵌入，并用时序差分学习训练能量头估计解题剩余步数，从而构建了可在语言之上进行规划的潜在世界模型。

    

    arXiv:2612.35332v1 公告类型：cross。摘要：语言模型通过一步步生成来解决推理问题，每一步都按其似然性产生，而在采取某一步骤之前，并不会对该步骤将导向什么结果做出明确预测。在视觉规划中，这类预测由动作条件化的联合嵌入预测架构（JEPA）提供，它预测动作执行后状态的潜在表示，使规划器能够搜索出结果接近目标状态的动作。我们将这一方法迁移到语言领域，在语言中单个句子只揭示问题状态的一部分，且许多不同的句子可以描述同一个状态。我们提出语言推理JEPA（LR-JEPA），它将每个推导步骤视为一个动作，并从零开始训练以预测该步骤所产生的句子的嵌入。其能量头通过时序差分学习联合训练，估计距离问题解决还剩多少步。

    arXiv:2612.35332v1 Announce Type: cross  Abstract: Language models solve reasoning problems by generating one step after another, each according to its likelihood, without an explicit prediction of what a step would lead to before it is taken. In visual planning, such predictions are provided by action-conditioned joint-embedding predictive architectures (JEPAs), which predict the latent representation of the state that follows an action, so that a planner can search for actions with an outcome close to the goal. We transfer this approach to language, where a single sentence reveals only part of the problem state and where many different sentences can describe the same state. We introduce Language-Reasoning JEPA (LR-JEPA), which treats each derivation step as an action and is trained from scratch to predict the embedding of the sentence that results from it. Its energy head is trained jointly by temporal-difference learning and estimates how many steps remain until the problem is solve
    
[^219]: 利用可解释人工智能概念进行音频情感检测

    Utilizing Explainable AI Concepts for Audio Emotion detection

    [https://arxiv.org/abs/2612.35203](https://arxiv.org/abs/2612.35203)

    本文提出一种基于概念的可解释AI新方法，通过识别频谱图中直观可见的语音韵律属性，为音频情感检测模型提供人类可理解的决策解释。

    

    本文提出了一种针对听觉人工智能系统的基于概念的可解释性新方法。与传统方法不同，我们的方法通过识别明确的语音属性来提供人类可理解的解释，这些属性既是直观的韵律线索，也在频谱图中清晰可见。我们证明了我们的方法取得了明确的结果。这一可解释框架为模型的潜在决策过程提供了可操作的洞察，并可扩展到各种语音处理任务，帮助调试系统，提高透明度并增进对自动化系统的信任。

    arXiv:2612.35203v1 Announce Type: new  Abstract: This paper proposes a novel approach of concept-based explainability for auditory artificial intelligence systems.Unlike conventional methods, our approach provides human-interpretable explanations by identifying explicit voice attributes that are both intuitive prosodic cues and also visually apparent in spectrograms. We demonstrate that our approach achieves definitive results. This interpretable framework offers actionable insights into model-latent decision making processes and can be extended to various speech processing tasks, help debug the system, enhancing transparency and fostering trust in automated systems.
    
[^220]: VAR：从视觉编码器中挖掘视觉锚点以用于基于知识的视觉问答中的实体检索

    VAR: Mining Visual Anchors from Vision Encoders for Entity Retrieval in Knowledge-Based Visual Question Answering

    [https://arxiv.org/abs/2612.34757](https://arxiv.org/abs/2612.34757)

    该论文提出VAR方法，通过从视觉编码器高层token表示中挖掘蕴含实体判别性语义的视觉锚点来提升基于知识的视觉问答中的实体检索效果，从而避免了脆弱的显式区域选择和繁重的预处理开销。

    

    在基于知识的视觉问答中，检索到正确的文档对于给出准确答案至关重要，这需要将问题与知识库中的实体进行匹配。然而，标准的视觉编码器往往不够重视细微的、能够区分实体的线索，在最终的全局表示中将这些线索与无关的背景噪声纠缠在一起。虽然近期的方法通过查询侧的区域裁剪或知识库侧的字幕生成来解决这一问题，但它们要么依赖于脆弱的显式区域选择，要么会带来大量的预处理开销。此外，现有的验证策略通常依赖于二元的相关性判断，丢弃了候选者之间视觉支持强度的相对差异。在本文中，我们揭示了一个此前被忽视的现象：细粒度的、能够区分实体的语义其实已经存在于视觉编码器的高层token表示中，只是在全局聚合过程中表达不足。我们将这些紧凑的……

    arXiv:2612.34757v1 Announce Type: cross  Abstract: In knowledge-based visual question answering (KB-VQA), retrieving the gold document is critical for accurate answers and requires matching the question to entities in the knowledge base. However, standard vision encoders often underemphasize subtle, entity-discriminative cues, entangling them with irrelevant background noise in the final global representation. While recent methods address this via query-side region cropping or knowledge-base-side captioning, they either rely on brittle explicit region selection or incur substantial preprocessing overhead. Moreover, existing verification strategies often rely on binary relevance decisions, discarding the relative strength of visual support among candidates. In this paper, we reveal an overlooked phenomenon: fine-grained, entity-discriminative semantics already persist in high-level token representations, merely underexpressed during global aggregation. We conceptualize these compact, re
    
[^221]: 双向潜在世界模型

    Bidirectional Latent World Models

    [https://arxiv.org/abs/2612.34388](https://arxiv.org/abs/2612.34388)

    提出ReWorldModel，一种在时间正反两个方向上学习环境动力学的联合嵌入预测世界模型，通过从目标向后推演动作自主生成子目标进行规划，无需存储观测、学习的距离度量、子目标生成器或策略，即可在多个环境中可靠到达远距离目标。

    

    潜在世界模型通过从当前观测想象未来来进行规划，但当目标距离较远时，这种搜索会变得不可靠。我们提出了ReWorldModel，这是一种联合嵌入预测世界模型，它能够在时间的正反两个方向上学习环境的动力学，并利用这两个方向进行规划。ReWorldModel（1）训练单个预测器，既能从当前潜在状态预测下一个潜在状态，也能从下一个潜在状态预测前一个潜在状态；（2）通过从（给定或想象的）目标向后推演动作来生成子目标，并利用这些子目标进行规划。该规划器既不需要存储观测，也不需要学习距离度量、子目标生成器或策略。此外，反向预测器可以添加到已经训练好的世界模型中，且保持原始模型不变。在LeWorldModel的全部四个环境（Two-Room、PushT、Reacher和Cube）以及一个九房间迷宫中，ReWorldModel均能到达远距离目标。

    arXiv:2612.34388v1 Announce Type: cross  Abstract: Latent world models plan by imagining the future from the current observation, a search that becomes unreliable when the goal lies far away. We introduce ReWorldModel, a joint-embedding predictive world model that learns the dynamics of an environment in both directions of time and uses both directions to plan. ReWorldModel (1) trains a single predictor to predict the next latent from the current one and the previous latent from the next one, and (2) plans with subgoals that it generates itself by rolling out actions backward from the (given or imagined) goal. This planner requires neither stored observations nor a learned distance, a subgoal generator or a policy. Furthermore, a backward predictor can be added to a world model that has already been trained, which leaves the original model unchanged. Across all four environments of LeWorldModel (Two-Room, PushT, Reacher and Cube) and a nine-room maze, ReWorldModel reaches distant goals
    
[^222]: DG-HCA：面向生成式推荐的双粒度层次化信用分配

    DG-HCA: Dual-Granularity Hierarchical Credit Assignment for Generative Recommendation

    [https://arxiv.org/abs/2612.34367](https://arxiv.org/abs/2612.34367)

    提出 DG-HCA 双粒度层次化信用分配框架，通过在推理轨迹和 SID 动作两个层面分别分配信用，解决了生成式推荐中序列级强化学习粗粒度监督导致的信用信号冲突问题。

    

    带有显式推理的生成式推荐通常依赖于序列级强化学习，其中单一的结果级优势会被广播到一次采样展开中的所有 token。然而，对于层次化的语义 ID（SID），这种粗粒度的监督可能引发相互冲突的信用信号：错误的后缀决策可能因正向优势而被强化，而正确的前缀决策却可能因负向优势而被抑制。为了解决这一问题，我们提出了 DG-HCA，一个面向基于推理的生成式推荐的双粒度层次化信用分配框架。DG-HCA 将策略优化建立在约束束搜索的检索反馈之上，并在两个互补的粒度上分解信用。在推理轨迹层面，排名驱动的推理信用根据轨迹的检索质量对其进行评估；在 SID 动作层面，目标路径 SID 信用执行相对信用分配……

    arXiv:2612.34367v1 Announce Type: cross  Abstract: Generative recommendation with explicit reasoning typically relies on sequence-level reinforcement learning, where a single outcome-level advantage is broadcast to all tokens in a rollout. However, for hierarchical Semantic IDs (SIDs), such coarse-grained supervision can induce conflicting credit signals: incorrect suffix decisions may be reinforced by positive advantages, while correct prefix decisions may be suppressed by negative ones. To address this issue, we propose \textbf{DG-HCA}, a Dual-Granularity Hierarchical Credit Assignment framework for reasoning-based generative recommendation. DG-HCA grounds policy optimization in retrieval feedback from Constrained Beam Search and decomposes credit at two complementary granularities. At the reasoning-trajectory level, Ranking-Driven Reasoning Credit evaluates trajectories according to their retrieval quality. At the SID-action level, Target-Path SID Credit performs relative credit ass
    
[^223]: 从证据冲突到自我纠错：多模态诊断智能体

    From Evidence Conflict to Self-Correction in Multimodal Diagnostic Agents

    [https://arxiv.org/abs/2612.34191](https://arxiv.org/abs/2612.34191)

    该论文提出双阶段专家审查框架DSER，通过融合前核查冲突证据、融合后进行最小化证据修订，使多模态诊断智能体具备自我纠错能力，并在三项医学影像任务上超越了基线性能。

    

    对同一张医学影像或同一项测量的多次读数可能支持不同的诊断结果。对读数取平均虽然能得到单一评分，却掩盖了哪一种解释可能改变最终决策。我们为多模态诊断智能体提出了双阶段专家审查框架。BASE模块在融合影像读数、结构化测量值和专科预测的同时，保留每一条解释。InHoC专家在融合之前将相互冲突的读数与其来源进行核对。融合之后，PostHoC专家为每个竞争性诊断找出使其胜出所需的最少来源修改，且只有当证据支持替代方案时才实施修订。我们在1,819张图像上、以固定的BASE证据进行了三次配对运行评估DSER。在每次运行中，两种审查均提升了任务得分。在多次运行中，DSER在REFUGE2上平均青光眼F1达到0.717，在BUSI上宏平均F1达到0.761，在HAM10000上准确率达到0.809。这些分数超过了……

    arXiv:2612.34191v1 Announce Type: new  Abstract: Repeated readings of the same medical image or measurement can favor different diagnoses. Averaging the readings yields a single score but obscures which interpretation could change the decision. We introduce Dual-Stage Expert Review (DSER) for multimodal diagnostic agents. BASE fuses image readings, structured measurements, and specialist predictions while retaining each interpretation. The InHoC expert checks conflicting readings against their source before fusion. After fusion, the PostHoC expert identifies the fewest source changes needed for each competing diagnosis to take the lead. It applies a revision only when the evidence supports the alternative. We evaluated DSER on 1,819 images in three paired runs with fixed BASE evidence. Both reviews improved the task score in every run. Across runs, DSER achieved an average glaucoma F1 of 0.717 on REFUGE2, macro-F1 of 0.761 on BUSI, and accuracy of 0.809 on HAM10000. These scores exceed
    
[^224]: 回归根源？基于基础学习者词汇重新思考多语言大语言模型

    Back to the Roots? Rethinking Multilingual LLMs through Foundational Learner Vocabulary

    [https://arxiv.org/abs/2612.33806](https://arxiv.org/abs/2612.33806)

    该论文构建了覆盖105种语言、惠及全球约86.2%非英语人口的基础学习者词汇词典LexCore，据此诊断出多语言大模型分词器对基础词汇的系统性割裂问题，并提出LIFT方法加以干预改进。

    

    多语言大语言模型日益服务于跨语言的用户，然而其分词器却割裂了词汇核心——即学习者最先接触且最为依赖的那些词汇。我们提出了一种以人为中心、基于教学原则的视角，通过LexCore将大语言模型词汇与语言学习者词汇联系起来。LexCore是一个涵盖105种语言的基础学习者词汇词典，覆盖全球约86.2%的非英语使用人口。利用LexCore，我们对多语言大语言模型进行了从诊断到干预的全面研究。在涵盖53种语言和10种分词器的实验中，我们发现分词器会割裂大多数基础学习者词汇，且在不同资源水平、文字系统和语系之间存在系统性差异。在双语检索任务中，词汇定位能力随目标词所需子词片段数量的增加而退化，这在低资源语言中尤为明显，由此引出了加性嵌入组合的思路。基于这些发现，我们提出了LIFT，……

    arXiv:2612.33806v1 Announce Type: cross  Abstract: Multilingual large language models increasingly serve users across languages, yet their tokenizers fragment the lexical core: the words learners encounter first and rely on most. We introduce a human-centered and pedagogically grounded perspective connecting LLM vocabulary to language learner vocabulary through LexCore, a 105-language foundational learner-vocabulary lexicon covering approximately 86.2% of the world's non-English-speaking population. Using LexCore, we study multilingual LLMs from diagnosis to intervention. Across 53 languages and 10 tokenizers, we show that tokenizers fragment most foundational learner vocabulary, with systematic disparities across resource levels, scripts, and language families. In bilingual retrieval, lexical grounding degrades as target words require more subword pieces, especially for lower-resource languages, motivating additive embedding composition. Building on these findings, we introduce LIFT, 
    
[^225]: SingVL：强化并统一视觉-语言模型中的专家能力

    SingVL: Strengthening and Unifying Specialist Capabilities in Vision-Language Models

    [https://arxiv.org/abs/2612.33738](https://arxiv.org/abs/2612.33738)

    SingVL是一个统一的多模态模型，通过专家强化、专家增强监督微调和多教师在线策略蒸馏的四阶段构建循环，在保持通用能力的同时强化并整合感知、推理和认知方面的专家能力，并支持规则引导的快慢协同评估。

    

    通用多模态能力可能同时伴随着局部感知薄弱、时序推理不足、扰动文本识别困难以及领域知识应用欠缺等问题。单独提升这些能力并不能保证单一模型能够协同运用它们。我们提出了SingVL，一个统一的多模态模型，它在保持通用能力的同时，强化并整合感知、推理和认知方面的专家能力，并支持基于规则的快慢协同评估。其四阶段构建循环首先从专家强化开始：跨越八条专家路线的针对性问题求解培养了专业知识并形成了监督数据来源。专家增强的监督微调（SFT）利用示范样例建立共享的任务行为，缩小专家与学生模型之间的差距，为培养更强的学生模型做准备。随后，多教师在线策略蒸馏（MOPD）结合任务路由的数据与教师分布，对学生模型生成的输出进行监督（摘要在此处被截断）。

    arXiv:2612.33738v1 Announce Type: new  Abstract: General multimodal competence can coexist with weak local perception, temporal reasoning, perturbed-text recognition, and domain-knowledge application. Improving these abilities separately does not ensure that a single model can use them together. We present SingVL, a unified multimodal model that preserves general capabilities while strengthening and integrating specialist abilities in perception, reasoning, and cognition, and supports rule-guided fast-slow cooperative assessment. Its four-stage construction loop begins with specialist strengthening: targeted problem solving across eight expert tracks develops expertise and supervision sources. Expert-augmented supervised fine-tuning (SFT) uses demonstrations to establish shared task behavior, narrow the expert--student gap, and prepare a stronger student. Multi-teacher on-policy distillation (MOPD) then combines task-routed data and teacher distributions to supervise student-generated 
    
[^226]: 通过引导式探索将障碍锻造为推理

    Forging Obstacles into Reasoning via Guided Exploration

    [https://arxiv.org/abs/2612.27975](https://arxiv.org/abs/2612.27975)

    该论文提出FORGE，一种自引导强化学习范式，让策略将自身失败尝试中的僵局转化为中间子问题并据此重试原题，从而在全错组上恢复GRPO丢失的学习信号。

    

    组相对策略优化（GRPO）在所有尝试全部错误的组上会失去学习信号，因为每次尝试都获得相同的奖励。然而，在我们审计的失败前缀中，有89.1%包含了足够的数学进展，足以识别出一个具体的中间子问题。基于这一发现，我们提出了FORGE（Forging Obstacles into Reasoning via Guided Exploration，通过引导式探索将障碍锻造为推理），这是一种自引导的强化学习范式，其中单个策略利用自身失败的尝试，在全错问题上恢复学习信号。该策略在无法获取参考解答或目标答案的情况下，将失败尝试中的僵局转化为中间问题，然后利用这些问题重新尝试求解原始问题。由于多次尝试可能指向同一个子问题，在为求解器训练选择组时，语义选择机制会优先考虑彼此不同的子问题，而非重复的表述。当对照原始问题进行验证时……

    arXiv:2612.27975v1 Announce Type: new  Abstract: Group Relative Policy Optimization (GRPO) loses its learning signal on all-incorrect groups be- cause every attempt receives the same reward. Yet 89.1% of the failed prefixes we audited contain enough mathematical progress to identify a concrete intermediate subproblem. Building on this finding, we propose FORGE (Forging Obstacles into Reasoning via Guided Exploration), a self-guided reinforcement learning paradigm in which a single policy uses its own failed attempts to recover a learning signal on all-incorrect problems. The policy turns the impasses in its failed attempts into intermediate questions without access to reference solutions or target answers, then uses those questions to reattempt the original problem. Because several attempts can point to the same sub- problem, semantic selection gives distinct subproblems priority over repeated formulations when choosing groups for solver training. When verification against the original
    
[^227]: 概念擦除是一个有限样本问题：样本内错觉，以及作为标签高效先验的稀疏自编码器

    Concept Erasure Is a Finite-Sample Problem: The In-Sample Illusion, and Sparse Autoencoders as a Label-Efficient Prior

    [https://arxiv.org/abs/2612.27328](https://arxiv.org/abs/2612.27328)

    该论文揭示了概念擦除评估中的“样本内错觉”——在同一数据池上测量泄漏会严重低估真实泄漏，证明概念擦除本质上是一个有限样本问题，并提出了基于数据池统计的即插即用公式来预测泄漏曲线，同时将稀疏自编码器字典作为先验可在标签稀缺场景下实现更高效的擦除。

    

    概念擦除的效果是通过“泄漏”来评判的：即一个全新的探针能多准确地恢复被擦除的属性。我们证明，这个数字的计算方式决定了它的实际含义。如果擦除器在与泄漏探针训练和测试所用的同一数据池上拟合，泄漏会低于随机水平（LEACE和均值差投影在Pythia-70M和Qwen2.5-0.5B上的泄漏为0.37到0.40）。而在单独的数据上拟合时，线性擦除变成一条样本量曲线：在Bias in Bios数据集上，LEACE后的泄漏从50个样本时的0.94下降到1508个样本时的0.63，且一个基于数据池统计量的即插即用公式可以在不训练探针的情况下预测这条曲线。去偏收益的到来早于擦除的完成：在平衡的分布外数据上的准确率在约1000个样本时就趋于平稳，而此时泄漏仍高达0.66到0.71。逐token应用的稀疏自编码器修剪不会随标签数量增加而改善，且仅在少于100到250个样本时优于线性擦除。若改为将其用作先验，词典能减少（摘要在此处被截断）

    arXiv:2612.27328v1 Announce Type: cross  Abstract: Concept erasure is judged by leakage: how accurately a fresh probe recovers the erased attribute. We show that how this number is computed decides what it says. Fitting the eraser on the pool that the leakage probe is trained and tested on gives leakage below chance (0.37 to 0.40 for LEACE and mean-difference projection on Pythia-70M and Qwen2.5-0.5B). Fitted on separate data, linear erasure becomes a sample-size curve: leakage after LEACE falls from 0.94 at 50 examples to 0.63 at 1508 on Bias in Bios, and a plug-in formula from pool statistics predicts the curve without training a probe. The debiasing benefit arrives earlier than erasure: accuracy on balanced out-of-distribution data plateaus by about 1000 examples while leakage is still 0.66 to 0.71. Sparse autoencoder trimming, applied per token, does not improve with more labels and beats linear erasure only below 100 to 250 examples. Used as a prior instead, the dictionary cuts th
    
[^228]: RoboQuiz 1.0：迈向通用物理智能体

    RoboQuiz 1.0: Towards General Physical Agents

    [https://arxiv.org/abs/2612.25717](https://arxiv.org/abs/2612.25717)

    RoboQuiz 1.0 是一个通过具身能动性、物理前瞻、仿真部署和真实部署四个赛道评估通用物理智能体的基准，揭示了正确的任务判断并不保证成功执行、仿真与真实环境中的策略表现存在差异等关键发现。

    

    通用物理智能体必须理解目标、预判其动作的后果，并在执行过程中进行适应调整。RoboQuiz 1.0 通过四个赛道评估这些能力：具身能动性、物理前瞻、仿真部署和真实世界部署。仿真赛道在视觉、语义和行为变化以及失败恢复方面共享任务目标和案例，而硬件赛道则采用独立的物理试验。该基准结合认知探测、未来视频预测、仿真执行和真实机器人部署，来衡量系统将理解与行动相结合的能力。我们发现，正确的任务判断并不能保证成功执行，更高的视觉保真度与更低的末端执行器误差相关，而展示预测并不能可靠地修复失败的规划。抓取稳定性与仿真成功的关联比更低的加加速度更为紧密，且策略排名在仿真与真实环境之间存在差异。

    arXiv:2612.25717v1 Announce Type: cross  Abstract: A general physical agent must understand a goal, anticipate the consequences of its actions, and adapt as it acts. RoboQuiz 1.0 evaluates these abilities across four tracks: embodied agency, physical foresight, simulation deployment, and real-world deployment. The simulation tracks share task goals and cases across visual, semantic, and behavioral shifts, as well as failure recovery, while the hardware track uses independent physical trials. The benchmark combines cognitive probes, future-video prediction, simulated execution, and real-robot deployment to measure how well systems connect understanding with action. We find that correct task judgments do not guarantee successful execution, higher visual fidelity is associated with lower end-effector error, and showing a forecast does not reliably repair a failed plan. Grasp stability is more closely associated with simulation success than lower jerk, and policy rankings differ between si
    
[^229]: SWE-sweep-GUI：面向编程智能体的长时程 GUI 软件测试

    SWE-sweep-GUI: Long-Horizon GUI Software Testing for Coding Agents

    [https://arxiv.org/abs/2612.23840](https://arxiv.org/abs/2612.23840)

    该论文提出了 SWE-sweep-GUI 基准，在仅提供软件与用户手册、无源代码、限时 6 小时的条件下，利用 110 个真实 Linux 桌面应用和 2,312 个历史缺陷评估编程智能体的长时程自主软件测试能力，并发现即使最先进的系统也只能找到 13.06% 的参考缺陷。

    

    编程智能体在软件工程领域展现出越来越强的能力。然而，从修复缺陷转向软件测试需要一种根本不同的任务设定：传统的测试基准会明确指定测试目标与通过/失败标准，而真实的软件测试要求智能体自主决定测试什么、如何测试以及测试结果是否正确。我们提出了 SWE-sweep-GUI，一个用于评估编程智能体在真实 Linux 桌面应用上进行长时程自主测试能力的基准。该基准包含 110 个应用程序和 2,312 个历史缺陷。智能体只能获得软件本身及其用户手册，无法访问源代码，并且必须在 6 小时内完成测试。我们评估了 11 个前沿模型的 21 种配置；表现最好的系统仅发现了 13.06% 的参考缺陷，大多数系统的发现率低于 5%。诊断研究表明，即使公开揭示功能……（原文摘要在此处截断）

    arXiv:2612.23840v1 Announce Type: cross  Abstract: Coding agents have shown increasingly strong capabilities in software engineering. However, moving from fixing bugs to testing software requires a fundamentally different task setting. Traditional testing benchmarks specify the testing goals and pass/fail criteria, whereas real software testing requires the agent to decide for itself what to test, how to test it, and whether the results are correct. We propose SWE-sweep-GUI, a benchmark for evaluating the long-horizon autonomous testing ability of coding agents on real Linux desktop applications. The benchmark comprises 110 applications and 2,312 historical bugs. The agent receives only the software and its user manual, has no access to source code, and must complete testing within 6 hours. We evaluate 21 configurations of 11 frontier models; the best system discovers only 13.06% of the reference bugs, and most find fewer than 5%. Diagnostic studies show that even revealing the functio
    
[^230]: CAMEL框架：一个用于扩展智能体系统和应用的综合框架

    CAMEL Framework: A Comprehensive Framework for Scaling Agent Systems and Applications

    [https://arxiv.org/abs/2612.18082](https://arxiv.org/abs/2612.18082)

    CAMEL是一个基于可进化性、可扩展性、有状态性和代码即提示四大核心原则的多智能体框架，旨在通过规模化探索智能体的规模定律，并在30多个基准测试中验证了其通用性和有效性。

    

    尽管关于多智能体系统的研究已经展示了它们处理日益复杂任务的潜力，我们旨在提供一个研究基础设施，用于发现智能体的规模定律——我们假设这些定律源于智能体数量、环境和进化的规模化扩展。基于这一目标，我们提出了CAMEL，一个建立在四大核心原则之上的多智能体框架：可进化性、可扩展性、有状态性和代码即提示。它提供了一套即插即用的模块化组件，其接口同时为自主编码智能体和人类开发者而设计。我们在多个领域的30多个基准测试和应用上对该框架进行了实证评估，展示了其通用性和有效性。CAMEL以Apache-2.0许可证开源，已获得超过18,000颗星标和2,200次分支。

    arXiv:2612.18082v1 Announce Type: cross  Abstract: While research on multi-agent systems has shown their potential to handle increasingly complex tasks, we aim to provide a research infrastructure for finding the scaling laws of agents, which we hypothesize emerge from scaling the number of agents, environments, and evolution. Guided by this, we propose CAMEL, a multi-agent framework built on four core principles: evolvability, scalability, statefulness, and code-as-prompt. It provides a suite of plug-and-play modular components, with interfaces designed for both autonomous coding agents and human developers. We empirically evaluate the framework on 30+ benchmarks and applications across several domains, demonstrating its generality and effectiveness. CAMEL is open-sourced under the Apache-2.0 license and has received over 18,000 stars and 2,200 forks.
    
[^231]: 因人而异：面向大语言模型智能体的记忆转换路由

    Different Strokes for Different Folks: Memory Transformation Routing for LLM Agents

    [https://arxiv.org/abs/2612.10320](https://arxiv.org/abs/2612.10320)

    该论文发现不同的记忆转换方式对不同查询具有互补优势且无一始终最优，据此提出记忆感知路由器 MemRx，为每个查询动态选择最合适的原始或转换后记忆视图。

    

    长期记忆使语言智能体能够在有限的上下文窗口之外保留信息。现有系统通常通过整合、增强或关系结构化等方式对交互历史进行转换，并在所有查询中应用固定的转换方式。我们证明这些转换具有互补的优势：每一种转换都能改善部分查询，同时损害其他查询的表现，没有任何单一转换能够始终占据主导地位。这一发现促使我们提出 MemRx，一种记忆感知路由器，可为每个查询在原始记忆视图与转换后的记忆视图之间进行选择。然而，仅基于查询和答案级别的监督进行路由是不够的：查询本身无法揭示相关证据在记忆中的组织方式，而答案评分则忽视了证据质量，并且可能对措辞敏感。MemRx 通过两个组件来解决这些局限性。探针条件路由将查询表示与从记忆中提取的状态信号相结合…

    arXiv:2612.10320v1 Announce Type: cross  Abstract: Long-term memory enables language agents to retain information beyond a bounded context window. Existing systems typically transform interaction histories through consolidation, augmentation, or relational structuring, applying a fixed transformation across queries. We show that these transformations offer complementary benefits: each improves some queries while degrading others, and no single transformation consistently dominates. This finding motivates MemRx, a memory-aware router that selects among raw and transformed memory views for each query. However, routing based solely on the query and answer-level supervision is insufficient: the query does not reveal how relevant evidence is organized in memory, while answer scores overlook evidence quality and can be sensitive to wording. MemRx addresses these limitations through two components. Probe-Conditioned Routing (PCR) combines query representations with memory-state signals extrac
    
[^232]: Janus-Talker：面向对话语音合成的双通路情感-认知共情理解

    Janus-Talker: Dual-Route Affective-Cognitive Empathy Understanding for Conversational Speech Synthesis

    [https://arxiv.org/abs/2612.09697](https://arxiv.org/abs/2612.09697)

    提出Janus-Talker框架，借鉴神经生物学双通路共情理论，协调快速情感共情与深思认知共情，使对话语音合成更能匹配用户的真实心理需求。

    

    对话语音合成旨在在人机交互中生成自然且富有共情的语音。现有的共情CSS方法通常直接从对话上下文预测目标情感，或进一步引入可解释的上下文推理（如思维链和心理理论）来提升共情理解能力。然而，神经生物学的共情双通路理论表明，共情涉及快速情感共情与深思认知共情之间的互补协调，而非单一的共情判断。缺乏这种协调机制，模型难以调和表面情感线索与深层心理需求，导致生成语音所传达的共情与用户实际需求不匹配。为解决这些问题，我们提出了Janus-Talker，一个具有情感-认知共情协调机制的共情对话语音合成框架。具体而言，快速情感共情感知模块……

    arXiv:2612.09697v1 Announce Type: new  Abstract: Conversational Speech Synthesis (CSS) aims to generate natural and empathic speech in user-agent interactions. Existing empathic CSS methods usually directly predict the target emotion from dialogue context or further introduce explainable contextual reasoning, such as chain-of-thought and theory-of-mind, to improve empathic understanding. However, the neurobiological dual-route theory of empathy suggests that empathy involves complementary coordination between rapid affective empathy and deliberative cognitive empathy, rather than a single empathic judgment. Without such coordination, models struggle to reconcile surface affective cues with deeper psychological needs, leading to a mismatch between the empathy conveyed by the generated speech and the user's actual needs. To address these issues, we propose Janus-Talker, an empathic CSS framework with affective-cognitive empathy coordination. Specifically, Rapid Affective Empathy Percepti
    
[^233]: LifeTrail：基于长周期真实生活轨迹的多模态记忆、个性化与主动式助手基准测试

    LifeTrail: Benchmarking Multimodal Memory, Personalization, and Proactive Assistance over Long-Horizon Real-World Life Traces

    [https://arxiv.org/abs/2612.09085](https://arxiv.org/abs/2612.09085)

    该论文基于150多名用户长达三个月收集的超过18万条真实多模态生活记录（LifeAtlas数据集），构建了包含1,300多道题目、覆盖个性化、记忆、主动式助手和多模态定位四大能力共16个任务的LifeTrail基准，首次在长周期真实生活数据上系统评估个人AI助手。

    

    个人AI助手必须将用户的日常体验与其偏好、不断变化的情况以及即时需求联系起来。现有的基准测试基于聊天记录、合成用户画像或短录音来评估个性化助手，而非基于数月的真实世界体验。我们收集了LifeAtlas数据集，包含来自150多名用户长达三个月、超过18万条多模态生活记录，涵盖照片、音频转录文本、位置信息和助手聊天内容。在此基础上，我们构建了LifeTrail基准，包含超过1,300道多选题，涵盖四大能力下的16个任务：个性化、记忆、主动式助手和多模态定位。一个智能体（agentic）流水线将人工编写的种子问题扩展为有真实依据的问题，且每个基准问题都经过跨模型验证和人工审核。我们使用三种回答模型对记忆系统和检索方法进行了评估。能够整合……（原文摘要在此处截断）

    arXiv:2612.09085v1 Announce Type: new  Abstract: Personal AI assistants must connect a user's everyday experience with their preferences, evolving circumstances, and immediate needs. Existing benchmarks evaluate personalized assistants on chat histories, synthetic profiles, or short recordings rather than on months of real-world experience. We collect LifeAtlas, a dataset of more than 180k multimodal life records, including photos, audio transcripts, locations, and assistant chats, from more than 150 users over up to three months. On top of it, we build LifeTrail, a benchmark of over 1,300 multiple-choice questions spanning 16 tasks in four capabilities: personalization, memory, proactive assistance, and multimodal grounding. An agentic pipeline expands human-written seed questions into grounded questions, and every benchmark question passes cross-model validation and human review. We evaluate memory systems and retrieval methods with three answer models. Memory systems that consolidat
    
[^234]: 融合多潜在推理：潜在空间中的统一多模态推理

    Fused Multi-Latent Reasoning: Unified Multimodal Reasoning in Latent Space

    [https://arxiv.org/abs/2612.07173](https://arxiv.org/abs/2612.07173)

    提出FMLR框架，利用融合的文本-视觉步骤表示监督学习潜在单元，将交错的文本-视觉推理序列压缩到潜在空间中，实现统一的多模态潜在推理。

    

    视觉-语言推理通常通过混合文本推理、视觉证据和跨模态定位的中间步骤展开。现有的潜在推理方法试图将此类过程转移到潜在空间中，但它们通常依赖单模态或弱耦合的监督，导致潜在单元与其所替代的多模态推理步骤对齐不佳，并且在压缩过程中容易丢失与任务相关的视觉证据或语义意图。我们的关键洞察是，高维视觉-语言嵌入可以将交错的文本-视觉推理序列压缩为密集表示，经过适配后可作为多模态推理中信息丰富的潜在单元。在这项工作中，我们提出了融合多潜在推理（FMLR），这是一个潜在空间推理框架，它通过融合的文本-视觉步骤表示作为监督来学习潜在单元。通过将步骤级的多模态嵌入蒸馏到潜在单元中，FMLR…

    arXiv:2612.07173v1 Announce Type: cross  Abstract: Vision-language reasoning often unfolds through intermediate steps that mix textual reasoning, visual evidence, and cross-modal grounding. Existing latent reasoning methods attempt to move such processes into latent space, but they typically rely on unimodal or weakly coupled supervision, leaving latent units poorly aligned with the multimodal reasoning steps they replace and prone to losing task-relevant visual evidence or semantic intent during compression. Our key insight is that high-dimensional vision-language embeddings can compress interleaved textual-visual reasoning sequences into dense representations that, after adaptation, serve as informative latent units for multimodal reasoning. In this work, we propose Fused Multi-Latent Reasoning (FMLR), a latent-space reasoning framework that learns latent units supervised by fused textual-visual step representations. By distilling step-level multimodal embeddings into latent units, F
    
[^235]: Ontology-RAG：零LLM索引的主体-文档本体与接收者类型化VirtualSet遍历实现多跳推理

    Ontology-RAG: Zero-LLM-Index Subject-Document Ontologies and Receiver-Typed VirtualSet Traversal for Multi-Hop Reasoning

    [https://arxiv.org/abs/2612.05414](https://arxiv.org/abs/2612.05414)

    Ontology-RAG提出了一种零LLM索引调用、基于主体-文档本体与接收者类型化VirtualSet遍历的多跳检索架构，在不牺牲精度的情况下大幅降低索引成本，并将三个多跳问答基准上的黄金链连通性提升至最高88.9%。

    

    多跳检索增强生成面临尖锐的成本-精度困境：平面检索会遗漏跨文档桥接信息，基于OpenIE的Graph-RAG需要数万次索引LLM调用，父节点增强的包含树被单一文档独占，而标准交叉编码器会降级未明确陈述的第二跳段落。我们提出Ontology-RAG，这是一种完全基于Entitir的可执行OntologyWorld与接收者类型化的Outline VirtualSet代数构建的通用检索架构。在零离线LLM调用的情况下，原始仓库可编译为规范化的12定义主体-文档本体，其句子级SubjectMention关联将完整黄金链连通性在MuSiQue、2WikiMultiHopQA和HotpotQA上分别提升至88.1%、69.1%和88.9%。在这一单一本体之上，Ontology-RAG提供两种模式：轻量模式通过残差门控二部图传播，在所有语料库上评估同一个固定的VirtualSet表达式，且查询阶段零LLM调用，并且……（原文摘要至此截断）

    arXiv:2612.05414v1 Announce Type: cross  Abstract: Multi-hop retrieval-augmented generation confronts a sharp cost-accuracy dilemma: flat retrieval misses cross-document bridges, OpenIE Graph-RAG invokes tens of thousands of indexing LLM calls, parent-boosted containment trees monopolize single documents, and standard cross-encoders demote unstated second-hop passages. We present Ontology-RAG, a generic retrieval architecture built purely on Entitir's executable OntologyWorld and receiver-typed Outline VirtualSet algebra. With zero offline LLM calls, raw repositories compile into a normalized 12-definition subject-document ontology whose sentence-scoped SubjectMention incidences raise complete gold-chain connectivity to 88.1%, 69.1%, and 88.9% on MuSiQue, 2WikiMultiHopQA, and HotpotQA. Over this single ontology, Ontology-RAG exposes two modes: Light Mode evaluates one fixed VirtualSet expression across every corpus with zero query LLM calls via residual-gated bipartite propagation and 
    
[^236]: 深入热带代数：基于切换Max-Plus模型的可迁移神经调度

    Deeper in the Tropics: Transferable Neural Scheduling on Switched Max-Plus Models

    [https://arxiv.org/abs/2612.04583](https://arxiv.org/abs/2612.04583)

    该论文在切换max-plus调度模型中，用逐周期归一化、按工序评分的神经网络替代线性评分并联合学习状态相关的释放日期（采用混合动作PPO训练），从而得到可在任意规模车间间迁移的调度策略，无需决策时对上百个调度方案进行搜索即可大幅缩小与模型预测控制的性能差距。

    

    由同步与延迟主导的离散事件系统在最大-加代数中是线性的，而在解决资源冲突后则成为切换最大-加线性的。先前的工作将这一递推作为强化学习（RL）环境，用于带交期跟踪的重复性作业车间。其线性派工策略优于经典规则，但在较大规模车间上比一轮模型预测控制器（MPC-1+）落后13-37%，除非在决策时每轮采样并评估一百个调度方案。我们探究一种更丰富的策略是否能免除这种搜索。在相同的Giffler-Thompson框架下，一个包含19个特征的神经网络取代了原先使用7个特征的线性评分；第二个网络学习依赖状态的释放日期。两者通过为此混合动作改造的PPO更新进行联合训练。特征按周期归一化、评分按工序计算，因此同一个网络可运行于任意规模的车间。我们在六种设置上进行测试……

    arXiv:2612.04583v1 Announce Type: new  Abstract: Discrete event systems governed by synchronization and delays are linear in the max-plus algebra, and switched max-plus linear once resource conflicts are resolved. Prior work used this recursion as a reinforcement learning (RL) environment for repetitive job shops with due-date tracking. Its linear dispatching policy beat classical rules, but it trailed a one-round model-predictive controller (MPC-1+) by 13-37% on larger shops unless it sampled and evaluated a hundred schedules per round at decision time. We ask whether a richer policy removes the need for this search. In the same Giffler-Thompson scheme, a neural network with 19 features replaces the linear score, which used 7. A second network learns state-dependent release dates. Both are trained jointly with a PPO update adapted to this hybrid action. Features are normalized per period and scores are computed per operation, so one network runs on shops of any size. We test six setti
    
[^237]: 基于Koopman算子与最优传输的跨分布偏移可迁移表示学习

    Learning Transferable Representations Across Distributional Shifts via Koopman Operator and Optimal Transport

    [https://arxiv.org/abs/2611.40883](https://arxiv.org/abs/2611.40883)

    该论文将最优传输与Koopman算子理论相结合，通过动力学系统的慢特征本征模学习跨分布稳定且支持样本外映射的可迁移表示，用于域自适应任务。

    

    本文提出了一种域自适应方法，通过将最优传输与转移算子理论相结合来学习跨域表示。我们将源域和目标域分布建模为高斯混合模型，并在其分量之间求解熵正则化最优传输问题，从而构建一个捕捉跨域对应关系的离散骨架。随后，我们利用分量密度将该骨架提升为一种旨在保持语义类别结构的连续人工动力学，并通过其Koopman算子来刻画该动力学。我们论证了在良好的连通性条件下，慢特征本征模能够提供一种跨域稳定且自然定义于整个环境空间中的表示，从而支持样本外映射。此外，我们的算子构造将动力学限制在一个显式的有限维函数空间中，使得该表示在结构上……（原文摘要截断）

    arXiv:2611.40883v1 Announce Type: cross  Abstract: In this paper, we propose a domain adaptation method that learns cross domain representations by connecting optimal transport and transfer operators theory. We model the source and target distributions as Gaussian mixtures and solve an entropic optimal transport problem between their components, providing a discrete backbone that captures cross-domain correspondences. We then leverage the component densities to lift this backbone into a continuous artificial dynamics designed to preserve semantic class structure, and characterize this dynamics through its Koopman operator. We motivate how, under favorable connectivity conditions, the slow eigenmodes provide a representation that is stable across domains and naturally defined throughout the ambient space, thereby enabling out-of-sample mapping. Moreover, our operator construction confines the dynamics to an explicit finite-dimensional function space, so that the representation is struct
    
[^238]: 热带中的学习：极大-加代数作为强化学习的快速模拟器

    Learning in the Tropics: Max-Plus Algebra as a Fast Simulator for Reinforcement Learning

    [https://arxiv.org/abs/2611.38683](https://arxiv.org/abs/2611.38683)

    该论文提出以极大-加代数的稀疏矩阵递推作为离散事件系统（如作业车间调度）的精确模拟器来构建强化学习环境，无需事件队列与时钟，完工时间结果与传统模拟器完全一致且速度最高提升达194倍和419倍。

    

    强化学习（RL）需要海量的模拟轨迹，而对于离散事件系统（DES）而言，模拟器往往是瓶颈：事件队列引擎和固定步长引擎虽然通用，但速度慢且难以向量化。由同步和延迟支配的离散事件系统在无资源共享时是极大-加线性的（即时间事件图），在解决资源冲突后则是切换极大-加线性的。此时一步模拟只需在稀疏矩阵上执行少量加法和取最大值运算，结果精确，无需事件队列或时钟，且易于编译。我们将这类模型用作强化学习环境：精确的极大-加递推式作为状态转移函数，状态相对于参考日期取值（平移等变性），顺序化的冲突消解机制保证各模式无死锁。在从3×3到20×10的作业车间调度问题上，编译后的稀疏极大-加模拟器给出的完工时间与事件驱动和时间驱动参考模拟器完全一致，速度最高分别可达其194倍和419倍。

    arXiv:2611.38683v1 Announce Type: new  Abstract: Reinforcement learning (RL) needs vast numbers of simulated trajectories, and for discrete event systems (DES) the simulator is often the bottleneck: event-queue and fixed-step engines are general but slow and hard to vectorize. DES governed by synchronization and delays are max-plus linear without resource sharing (timed event graphs) and switched max-plus linear once resource conflicts are resolved. A simulation step is then a few additions and maxima over a sparse matrix. It is exact, has no event queue or clock, and is easy to compile. We use such models as RL environments. The exact max-plus recursion is the transition function, and states are taken relative to a reference date (translation equivariance). Sequential conflict resolution guarantees deadlock-free modes. On job shops from 3x3 to 20x10, a compiled sparse max-plus simulator gives the same makespans as event-driven and time-driven references. It is up to 194x and 419x fast
    
[^239]: LIVE：一个由大语言模型辅助的多图像视觉幻觉评估基准

    LIVE: An LLM-assisted Multi-Image Visual Hallucination Evaluation Benchmark

    [https://arxiv.org/abs/2611.35892](https://arxiv.org/abs/2611.35892)

    该论文提出了LIVE基准，通过大语言模型辅助构建涵盖统一图像情境与多样图像情境的超4.2万个是非题，系统评估大型视觉-语言模型在多图像场景下的视觉幻觉问题。

    

    尽管大型视觉-语言模型（LVLMs）取得了显著进展，但视觉幻觉评估仍主要集中于单图像场景，多图像情境在很大程度上尚未得到充分探索。在本工作中，我们识别出多图像幻觉评估中的两个关键挑战：（1）上下文依赖的幻觉模式，即LVLMs在统一图像情境（UIC）中容易在相似图像之间产生内容混淆，而在多样图像情境（DIC）中则受到异质视觉线索之间的内容干扰；（2）评估覆盖不完整，传统的单次查询方法难以在不同子集规模下系统地评估多图像理解能力。为解决这些问题，我们提出了LIVE，一个由大语言模型辅助的多图像视觉幻觉评估基准。针对挑战（1），LIVE精心构建了超过42k个是非题，涵盖UIC和DIC两种情境下的六个视觉识别任务……

    arXiv:2611.35892v1 Announce Type: new  Abstract: Despite remarkable progress in Large Vision-Language Models (LVLMs), visual hallucination evaluation remains predominantly focused on single-image scenarios, leaving multi-image contexts largely underexplored. In this work, we identify two key challenges in multi-image hallucination evaluation: (1) context-dependent hallucination patterns, where LVLMs are prone to content confusion across similar images in Uniform Image Contexts (UIC) but suffer from content interference across heterogeneous visual cues in Diverse Image Contexts (DIC); and (2) incomplete evaluation coverage, where traditional single-query methods struggle to evaluate multi-image understanding systematically across different subset sizes. To address these issues, we introduce LIVE, an LLM-assisted multi-Image Visual hallucination Evaluation benchmark. For challenge (1), LIVE curates over 42k yes/no questions covering both UIC and DIC scenarios across six visual recognitio
    
[^240]: 预测网球下一拍的关键是什么？局部上下文与多属性建模

    What Matters for Predicting the Next Tennis Shot? Local Context and Multi-Attribute Modeling

    [https://arxiv.org/abs/2611.35059](https://arxiv.org/abs/2611.35059)

    该研究揭示了近期局部交互历史（尤其短窗口内的信息）对预测网球运动员下一拍具有超越当前比赛状态的显著预测价值，并据此提出融合历史信息的概率化多属性下一拍预测模型 HITinnes。

    

    理解网球运动员如何选择下一拍，对于刻画他们在竞技比赛中的行为至关重要。每一拍都产生于不断演进的交互序列之中，然而仅从比赛记录事件中预测运动员的应对方式仍然极具挑战：前序回合的预测价值尚未被充分理解，而击球属性在发球、接发球和相持等不同阶段表现出各异的依赖关系。在本工作中，我们研究了局部交互历史如何为多属性的下一拍预测提供信息，以及如何以概率方式对这些依赖关系进行建模。通过对上下文信息的分析，我们发现近期的交互在当前比赛状态之外提供了显著的预测价值，且其收益主要集中在较短的历史窗口内。基于这一发现，我们提出了 HITinnes——一个融合历史信息的预测器，它将交互感知的事件表示与……相结合（原文摘要在此处中断）。

    arXiv:2611.35059v1 Announce Type: cross  Abstract: Understanding how tennis players select their next shot is fundamental to characterizing their behavior during competitive matches. Each shot emerges from an evolving sequence of interactions, yet predicting a player's response from recorded match events remains challenging: the predictive value of preceding exchanges is not well understood, while shot attributes exhibit dependencies that vary across serving, returning, and rallying. In this work, we investigate how local interaction history informs multi-attribute next-shot prediction and how such dependencies can be modeled probabilistically. Through analysis of contextual information, we find that recent interactions provide substantial predictive value beyond the current playing state, with more benefits concentrated within a short history window. Building on this finding, we propose HITinnes, a history-informed predictor that integrates interaction-aware event representations with
    
[^241]: 基于量子记忆学习的噪声阈值

    Noise threshold for learning with quantum memory

    [https://arxiv.org/abs/2611.34474](https://arxiv.org/abs/2611.34474)

    本文确定了量子记忆辅助学习的噪声阈值——当泡利记忆噪声本征值平方和 λ_X²+λ_Y²+λ_Z² 不超过 1 时，任何纠缠探测协议都无法获得指数级学习优势，并通过纠错编码记忆和超导处理器实验证明在该阈值附近仍可保持甚至恢复指数级优势。

    

    量子记忆可以指数级减少学习一个物理过程所需的实验次数，但实际中的记忆是有噪声的。我们证明，对于本征值为 λ_X、λ_Y、λ_Z 的泡利记忆噪声，其优势由 λ_X²+λ_Y²+λ_Z² 决定。我们证明了当该和不大于 1 时，任何使用纠缠探测的协议都无法获得指数级优势，将一般情形归约为 Rényi-2 相干信息的可加性问题，并找到了在该阈值 1% 范围内仍能保持增长优势的编码记忆。在超导处理器上，九个同时运行的贝尔对展现出随系统规模呈指数级增长或衰减的优势，其反转点与无参数模型的预测相吻合。三量子比特重复码在计入所有处理器和读出误差的情况下，将衰减的优势转变为增长的优势，并且在退相干条件下其记忆性能优于贝尔采样。

    arXiv:2611.34474v1 Announce Type: cross  Abstract: A quantum memory can reduce exponentially the number of experiments needed to learn a physical process, but real memories are noisy. Here we show that, for Pauli memory noise with eigenvalues $\lambda_X,\lambda_Y,\lambda_Z$, the advantage is governed by $\lambda_X^2+\lambda_Y^2+\lambda_Z^2$. We prove that no protocol with an entangled probe gains an exponential advantage when this sum is at most one, reduce the general case to the additivity of a R\'enyi-2 coherent information, and find coded memories that retain a growing advantage within 1% of this threshold. On a superconducting processor, nine simultaneously operated Bell pairs show an advantage that grows or shrinks exponentially with system size, reversing where a parameter-free model predicts. A three-qubit repetition code turns a shrinking advantage into a growing one with all processor and readout errors included, and under dephasing its memory performs better than Bell sampli
    
[^242]: 迈向无需转向的360度具身无人机跟踪

    Towards 360$^\circ$ Embodied UAV Tracking Without Turning

    [https://arxiv.org/abs/2611.33934](https://arxiv.org/abs/2611.33934)

    该论文提出360UAV-ETrack仿真基准和360UAV-TVLA全景视觉-语言-动作框架，通过持久视觉指代、压缩时序记忆与几何对齐轨迹监督，利用全向球面感知实现无人机无需调整航向即可对指定目标进行360度持续跟踪。

    

    传统的具身无人机跟踪将目标可观测性与航向控制耦合在一起，因为目标可能会离开前向相机的视野。我们研究了一种互补的范式，利用全向球面感知来跟踪指定目标，而无需主动调整航向。为支持这一设定，我们提出了360UAV-ETrack，一个仿真基准，包含2,652个序列、超过173万个同步观测数据、八项跟踪任务以及150个保留的闭环场景。我们进一步提出360UAV-TVLA，一个全景视觉-语言-动作（VLA）框架，集成了持久视觉指代（PVR）、压缩时序记忆（CTM）和几何对齐轨迹监督（GTS），用于实例识别、运动推理和三维控制。在两个VLA骨干网络上的实验表明，该方法相比标准微调取得了一致的性能提升，归一化平均跟踪帧数从22.56%提升至35.…（摘要原文在此处被截断）

    arXiv:2611.33934v1 Announce Type: cross  Abstract: Conventional embodied UAV tracking couples target observability with heading control because targets may leave the field of view of forward-facing cameras. We investigate a complementary paradigm that uses full-spherical perception to follow designated targets without active heading adjustment. To support this setting, we introduce 360UAV-ETrack, a simulation benchmark comprising 2,652 sequences, over 1.73 million synchronized observations, eight tracking tasks, and 150 held-out closed-loop scenarios. We propose 360UAV-TVLA, a panoramic vision--language--action (VLA) framework integrating persistent visual referring (PVR), compressed temporal memory (CTM), and geometry-aligned trajectory supervision (GTS) for instance identification, motion reasoning, and three-dimensional control. Experiments across two VLA backbones show consistent gains over standard fine-tuning, with normalized average tracking frames increasing from 22.56\% to 35.
    
[^243]: ThinkMorph-SSL：利用前置任务扩展交错式多模态推理

    ThinkMorph-SSL: Scaling Interleaved Multimodal Reasoning with Pretext Tasks

    [https://arxiv.org/abs/2611.32183](https://arxiv.org/abs/2611.32183)

    ThinkMorph-SSL 提出一种两阶段自监督训练方案，将图像上色、去噪等视觉前置任务转化为无需指令的交错式多模态推理轨迹，让图像本身充当监督信号，从而在相同指令微调预算下超越仅靠指令微调的模型。

    

    人们不仅用文字，也用图像进行推理。交错式多模态推理让模型能够以类似的方式解决问题：通过生成中间图像，并将其用于指导后续推理。训练具备这种能力的模型通常依赖于针对特定任务的示范数据，而这些数据难以收集。我们提出了 ThinkMorph-SSL，这是一种两阶段训练方案，它将图像本身作为监督信号的来源。第一阶段为前置推理，将视觉前置任务（如图像上色和去噪）转换为无需指令的交错式推理轨迹：模型先描述一张受损或经过变换的图像，再生成恢复或规范化后的图像，并对结果进行解读。第二阶段则使用自动构建的示范数据进行问题驱动的指令微调。在相同的指令微调预算下，经过前置推理训练的模型优于仅使用指令微调训练的模型。完整的训练方案实现了……（原文摘要在此处截断）

    arXiv:2611.32183v1 Announce Type: cross  Abstract: People reason with pictures as well as words. Interleaved multimodal reasoning gives models a similar way to solve problems by creating intermediate images and using them to guide further reasoning. Training models with this ability usually relies on task-specific demonstrations, which are difficult to collect. We introduce ThinkMorph-SSL, a two-stage training recipe that uses images themselves as a source of supervision. The first stage, pretext reasoning, converts visual pretext tasks, such as image colorization and denoising, into instruction-free interleaved traces. Models describe a corrupted or transformed image, generate a restored or canonical image, and interpret the result. The second stage uses automatically constructed demonstrations for question-driven instruction tuning. At the same instruction-tuning budget, models trained with pretext reasoning outperform those trained with instruction tuning alone. The full recipe impr
    
[^244]: 使用 Codex 和 Qwen 进行经验证的证明重构

    Verified Proof Refactoring with Codex and Qwen

    [https://arxiv.org/abs/2611.31762](https://arxiv.org/abs/2611.31762)

    该论文提出一种结合本地部署 Qwen 模型与开源 Codex CLI 的系统，在保持定理陈述和跨 Lean 版本兼容性的前提下重构现有 Lean 4 证明以缩短源代码并降低检查成本，最终在 Lean Refactor Arena 开源 LLM 赛道中夺得第一名。

    

    我们对现有的 Lean 4 证明进行重构，以减少源代码长度和检查成本，同时保持定理陈述不变并兼容不同版本的 Lean。本地部署的 Qwen 模型使用开源的 Codex CLI 来检查源代码、检索声明并测试证明替换方案。只有当替换方案能够改善目标指标且 Lean 在所有必需版本上都能通过验证时，宿主才会保留该替换。随后，一个确定性的 CPU 流程会对已验证的证明进行进一步精炼优化。在 Lean Refactor Arena 的 60 个问题上，模型搜索取得了 82.07 的局部平均综合得分，经过清理阶段后提升至 82.18。最终证明通过了全部 127 项必需的证明-版本检查。我们的系统在 VeriCodeGen 的 Lean Refactor Arena 开源大语言模型赛道中获得了第一名。

    arXiv:2611.31762v1 Announce Type: new  Abstract: We refactor existing Lean 4 proofs to reduce source length and checking cost while preserving theorem statements and compatibility across Lean versions. A locally served Qwen model uses the open-source Codex CLI to inspect source, retrieve declarations, and test proof replacements. The host keeps a replacement only if it improves the objective and Lean accepts it on every required version. A deterministic CPU pass then refines the verified proofs. On the 60 problems in Lean Refactor Arena, model search achieves a local mean combined score of 82.07, and cleanup raises it to 82.18. The final proofs pass all 127 required proof--version checks. Our system placed first in the open-source LLM track of Lean Refactor Arena at VeriCodeGen.
    
[^245]: MH-RAG-DIVE：通过树缓存对话模拟实现动态且高性价比的多跳RAG评估

    MH-RAG-DIVE: Dynamic and Cost-Efficient Multi-Hop RAG Evaluation via Tree-Cached Dialogue Simulation

    [https://arxiv.org/abs/2611.30335](https://arxiv.org/abs/2611.30335)

    提出MH-RAG-DIVE框架，通过上下文发现器和对话缓存器，在保持评估动态性的同时大幅降低计算成本，实现了多跳多轮场景下的动态RAG系统评估。

    

    质量评估对于判断对检索增强生成系统的改动是否能提升或保持其性能至关重要。然而，现有的评估方法通常依赖单轮或单跳交互，因此无法捕捉多跳、多轮对话的复杂性。我们提出了MH-RAG-DIVE，这是一个动态交互式用户模拟框架，旨在更复杂的多跳和多轮场景中评估RAG系统。该框架通过一个上下文发现器扩展了RAG-DIVE，该发现器能够在进行中的对话中识别可以组合生成多跳问题的文档。为了解决动态用户模拟的高计算成本问题，我们进一步引入了一个对话缓存器，它会复用之前评估运行中的对话轮次，同时保持评估的动态特性。我们在六种不同的RAG配置上对该框架进行了评估，并将其结果与其他方法进行比较。

    arXiv:2611.30335v1 Announce Type: new  Abstract: Quality assessment is essential for determining whether changes to a Retrieval-Augmented Generation system improve or maintain its performance. However, existing evaluation approaches often rely on single-turn or single-hop interactions and therefore do not capture the complexity of multi-hop, multi-turn conversations. We introduce MH-RAG-DIVE, a dynamic interactive user simulation framework designed to evaluate RAG systems in more complex multi-hop and multi-turn settings. The framework extends RAG-DIVE with a Context Discoverer, which identifies documents that can be combined to generate multi-hop questions within an ongoing conversation. To address the high computational cost of dynamic user simulation, we further introduce a Conversation Cacher, which reuses turns from previous evaluation runs while preserving the dynamic nature of the evaluation. We evaluate the framework across six distinct RAG configurations and compare its result
    
[^246]: ContextFact：面向长期对话智能体的上下文事实记忆

    ContextFact: Remembering Facts in Context for Long-Term Conversational Agents

    [https://arxiv.org/abs/2611.29155](https://arxiv.org/abs/2611.29155)

    提出ContextFact方法，通过在记忆构建阶段保留事实的局部上下文并分离组织跨会话证据，改进长期对话智能体的事实记忆与证据检索效果。

    

    基于大语言模型构建的智能体必须在与用户的多次重复交互中保持连续性。然而，长期对话中的事实分散在各个对话轮次和会话之间，使得难以检索到带有足够上下文的正确证据。因此，此类对话的记忆系统必须在保存事实的同时保留其上下文，并使证据能够被有选择地访问。我们首先研究了记忆构建方式与检索单元边界如何影响问题的可回答性和证据的可访问性。通过阅读整个记忆库，我们发现存在仅靠检索选择无法弥补的缺口，这表明在记忆构建过程中必须保留部分上下文。在相同的唯一轮次预算下，相邻轮次分组能够提升证据的可访问性，而更宽的窗口并不能持续带来帮助。这促使我们将事实特定的上下文保留在局部，同时将跨会话的证据分开组织。我们提出了ContextFact，它将保留上下文的事实记忆（与跨会话证据组织相链接）……

    arXiv:2611.29155v1 Announce Type: cross  Abstract: Agents built on large language models must maintain continuity across repeated interactions with users. However, long-term conversations scatter facts across turns and sessions, making it difficult to retrieve the right evidence with enough context. Memory for such conversations must therefore preserve facts with their context while keeping evidence selectively accessible. We first study how memory construction and retrieval-unit boundaries affect answerability and evidence access. Reading the entire memory bank reveals gaps that cannot be resolved by retrieval selection alone, showing that some context must be preserved during memory construction. Adjacent-turn grouping improves evidence access at matched unique-turn budgets, while wider windows do not consistently help. This motivates keeping fact-specific context local while organizing cross-session evidence separately. We propose ContextFact, which links context-preserving fact mem
    
[^247]: PaMuk-Bench：一个面向视觉-语言任务的平行多语言多任务基准

    PaMuk-Bench: A Parallel Multilingual Multitask Benchmark for Vision-Language Tasks

    [https://arxiv.org/abs/2611.27521](https://arxiv.org/abs/2611.27521)

    本文提出了PaMuk-Bench，一个包含超过10K条平行翻译提示（涵盖阿拉伯语、丹麦语、法语、印地语、意大利语和罗马尼亚语六种语言）的多语言多任务视觉-语言基准，用于系统评估视觉-语言模型在低资源语言上跨多种任务的表现。

    

    尽管视觉-语言模型（VLM）目前在英语等被广泛研究的语言上取得了显著成果，但由于缺乏标注数据集，它们在某些低资源语言上表现出显著的性能下降。为此，我们提出了PaMuk-Bench，一个新颖的面向视觉-语言任务的平行多语言多任务基准。我们的基准包含一组超过10K条精选的英文提示，这些提示被翻译成六种语言：阿拉伯语、丹麦语、法语、印地语、意大利语、罗马尼亚语。通过半自动过程获得的平行翻译，以及配套的生成和检索图像，使得能够在广泛的任务上对VLM进行对比性开发和评估，这些任务包括：文本到图像生成、图像描述生成、基于内容的图像检索、图像生成难度估计、图像检索难度估计。我们通过实验证明，零样本英语和多语言预训练……

    arXiv:2611.27521v1 Announce Type: cross  Abstract: While vision-language models (VLMs) currently obtain notable results for highly-studied languages, e.g. English, they exhibit significant performance drops in certain low-resource languages, especially due to the lack of annotated datasets. To this end, we propose PaMuk-Bench, a novel parallel multilingual multitask benchmark for vision-language tasks. Our benchmark includes a set of over 10K curated English prompts that are translated into six languages: Arabic, Danish, French, Hindi, Italian, Romanian. Parallel translations, which are obtained via a semi-automatic process, along with accompanying generated and retrieved images enable the comparative development and evaluation of VLMs across a wide range of tasks: text-to-image generation, image captioning, content-based image retrieval, image generation difficulty estimation, image retrieval difficulty estimation. We empirically show that zero-shot English and multilingual pre-traine
    
[^248]: PhiJEPA：用于视觉表征学习的去噪潜在预测

    PhiJEPA: Denoising Latent Predictions for Visual Representation Learning

    [https://arxiv.org/abs/2611.27516](https://arxiv.org/abs/2611.27516)

    PhiJEPA提出了一种两阶段去噪潜在预测架构，由Transformer从损坏上下文预测掩码教师视图的隐藏token、再由逐token的MLP将其映射到干净token，在ImageNet-1K上预训练后在PASCAL VOC线性分割中达到69.3 mIoU，超越I-JEPA和DSeq-JEPA且训练计算量减少25%。

    

    一个被训练用于推断图像隐藏区域的预测器，能否在物体部分从视野中消失且可见上下文变得模糊时，仍然帮助世界模型进行规划？我们提出了PhiJEPA，这是一种联合嵌入预测架构，将PhiNet的两阶段预测方式适配到掩码Transformer中。从稀疏的、经过光度损坏的上下文中，一个Transformer块预测独立损坏的教师视图的隐藏token。随后，一个逐token的MLP将这些预测映射到干净的教师token。受控消融实验表明，该组合目标在密集特征方面优于所测试的单阶段替代方案。在ImageNet-1K上以5.6×10^19训练FLOPs进行预训练后，PhiJEPA在线性PASCAL VOC分割任务上达到69.3 mIoU，在分割精度上超过了所评估的I-JEPA和DSeq-JEPA检查点，且训练FLOPs比I-JEPA减少25%。它还在隐藏区域分割方面优于Simple I-JEPA（49.1 vs. 44…）。

    arXiv:2611.27516v1 Announce Type: cross  Abstract: Can a predictor trained to infer hidden image regions still help a world model plan when part of an object disappears from view and the visible context is blurred? We introduce PhiJEPA, a joint-embedding predictive architecture that adapts PhiNet's two-stage prediction to masked Transformers. From sparse, photometrically corrupted context, a Transformer block predicts hidden tokens of an independently corrupted teacher view. A token-wise MLP then maps these predictions to clean teacher tokens. Controlled ablations show that the combined objective improves dense features over the tested one-stage alternatives. Pre-trained on ImageNet-1K with $5.6\times10^{19}$ training FLOPs, PhiJEPA achieves 69.3 mIoU on linear PASCAL VOC segmentation, exceeding the evaluated I-JEPA and DSeq-JEPA checkpoints in segmentation accuracy, with 25\% fewer training FLOPs than I-JEPA. It also improves hidden-region segmentation over Simple I-JEPA (49.1 vs.\ 44
    
[^249]: 分阶段语义蒸馏：在分阶段LLM智能体的低算力非LLM代理中保留自由形式语义

    Staged Semantic Distillation: Preserving Free-Form Semantics in a Low-Compute Non-LLM Surrogate of a Staged LLM Agent

    [https://arxiv.org/abs/2611.19299](https://arxiv.org/abs/2611.19299)

    该论文提出“分阶段语义蒸馏”方法，仅凭一条记录轨迹即可训练出1320万参数的非LLM学生代理，在单块8-GB GPU上1658秒完成训练、每次决策仅需0.14毫秒，同时以余弦相似度0.943的精度保留分阶段LLM智能体的自由形式语义。

    

    分阶段LLM智能体使市场与社交模拟器更加真实，但一次由200个智能体、十个指数组成的市场模拟器运行102天需要发出203,100次语言模型调用，且仅返回一种实现结果。传统的低算力蒸馏会丢失其自由形式的中间状态。我们提出分阶段语义蒸馏——一种低算力方法，可在由单条记录轨迹训练的非LLM学生模型中保留非结构化语义。冻结编码器将每个教师输出映射为1024维向量；学生模型接收带类型、带阶段标签且具有阶段特定可见性的向量，接受联合监督，并通过调度的自历史进行训练。一条TwinMarket轨迹即可训练出1320万参数的确定性学生模型，在单块8-GB GPU上1658秒内完成训练，运行时无需任何教师或解码器调用、无需文本生成（每次决策0.14毫秒）。其分析结果与教师保持高度接近（余弦相似度0.943），且在智能体之间交换语义输入会改变64.7%的决策……

    arXiv:2611.19299v1 Announce Type: new  Abstract: Staged LLM agents make market and social simulators realistic, but one 102-day run of a 200-agent, ten-index market simulator issues 203,100 language-model calls and returns one realization. Conventional low-compute distillation drops their free-form intermediate state. We present staged semantic distillation, a low-compute method that preserves non-structured semantics in a non-LLM student trained from one recorded trace. A frozen encoder maps each teacher output to a 1024-d vector; the student sees typed stage-tagged vectors with stage-specific visibility, is jointly supervised, and trains with scheduled self-history. One TwinMarket trace yields a 13.2M-parameter deterministic student that trains in 1,658 seconds on one 8-GB GPU and runs with zero teacher or decoder calls and no text generation (0.14 ms per decision). Its analysis stays close to the teacher (cosine 0.943), and swapping semantic inputs between agents moves 64.7% of deci
    
[^250]: 基于持续学习的人-智能体协商中的个性化情感感知

    Personalized Affective Perception via Continual Learning in Human-Agent Negotiation

    [https://arxiv.org/abs/2611.14247](https://arxiv.org/abs/2611.14247)

    该论文提出CLIFER——一种基于持续学习与想象机制的面部表情识别方法，使人形机器人在与人类协商中实时个性化地感知情绪并动态调整协商策略，相比基线显著提升了个体协商效用。

    

    与人类进行协商的自利智能体应当能够解读非语言表达并据此调整自身行为。然而，通用的面部情感模型在不同个体和情境之间性能会下降，存在泛化差距。我们提出了一种情感自适应的协商策略，其中融合了基于“想象”的持续学习面部表情识别方法（CLIFER），以实时地实现个性化的效价-唤醒度感知。差分反馈机制将效价-唤醒度方向与强度的变化转化为智能体目标效用的调整。一种异步架构使CLIFER能够在实时交互过程中于后台进行更新。在一项平衡设计的被试内实验中，66名参与者与人形机器人进行协商，结果表明：启用持续学习的智能体相比FaceChannel基线取得了显著更高的个体效用，并引发了参与者更高的让步率。持续学习条件产生了显著的……（原文摘要在此处截断）

    arXiv:2611.14247v1 Announce Type: new  Abstract: Self-interested intelligent agents that negotiate with humans should interpret nonverbal expressions and adapt their behavior accordingly. However, generic facial-affect models degrade across individuals and contexts, creating a generalization gap. We introduce an affect-adaptive negotiation strategy that incorporates Continual Learning with Imagination for Facial Expression Recognition (CLIFER) to personalize valence-arousal perception in real time. Differential feedback converts changes in valence-arousal direction and intensity into adjustments of the agent's target utility. An asynchronous architecture updates CLIFER in the background during live interaction. In a counterbalanced within-subject study in which 66 participants negotiated with a humanoid robot, the CL-enabled agent achieved significantly higher individual utility and elicited higher participant concession rates than the FaceChannel baseline. The CL condition yielded sig
    
[^251]: 面向高效免训练稀疏注意力的粗粒度语义块

    Coarse Semantic Blocks for Efficient Training-Free Sparse Attention

    [https://arxiv.org/abs/2611.04313](https://arxiv.org/abs/2611.04313)

    该论文提出了一种免训练的稀疏注意力方法，通过将键聚类为大粒度语义块并对选块相同的查询进行分组处理，在长上下文任务上同时实现了预填充与解码阶段的加速和准确率提升。

    

    我们提出了一种免训练的稀疏注意力方法，该方法通过构建针对特定提示的键索引来加速预填充和解码两个阶段。该方法将键聚类成大型语义块，把来自非连续位置的token分到同一组中。每个查询位置通过为块的质心打分来选择语义块，并关注其中原始的键和值。选择相同块的查询会被一起处理，因此即使每个查询选择各自的块，预填充仍然保持高效。大块使得质心评分和这种分组处理的成本很低，因此每个查询能够在相同时间内关注更多的token。由此，在长上下文任务上，具有更大token预算的大块可以比具有较小预算的小块既更快又更准确。我们在一块NVIDIA H200上评估了两个混合架构大语言模型Qwen3.5-4B和35B-A3B。在计入构建和使用索引的开销后，整个模型的实际运行时间相比稠密注意力获得了加速（原文摘要此处截断）。

    arXiv:2611.04313v2 Announce Type: replace-cross  Abstract: We introduce a training-free sparse attention method that builds a prompt-specific key index to accelerate both prefill and decoding. The method clusters the keys into large semantic blocks that group tokens from noncontiguous positions. Each query position selects blocks by scoring their centroids and attends to the original keys and values within them. Queries that select the same block are processed together, so prefill stays fast even though each query chooses its own blocks. Large blocks make centroid scoring and this grouped processing cheap, so each query can attend to more tokens in the same time. Larger blocks with a larger token budget can thus be both faster and more accurate on long-context tasks than smaller blocks with a smaller budget. We evaluate two hybrid LLMs, Qwen3.5-4B and 35B-A3B, on one NVIDIA H200. Including the cost of building and using the index, whole-model wall-clock speedups over dense attention ar
    
[^252]: DyRadio：基于时空扩散的动态无线电地图重建

    DyRadio: Spatiotemporal Diffusion for Dynamic Radio Map Reconstruction

    [https://arxiv.org/abs/2611.01603](https://arxiv.org/abs/2611.01603)

    提出DyRadio框架，利用传播先验引导、噪声条件化的时空扩散模型，在估计未知测量噪声的同时联合重建动态环境下连续演变的无线电地图。

    

    准确的无线电地图（RM）重建对于环境感知无线网络至关重要。基于采样的方法通过稀疏测量来推断无线电状况，因其无需显式了解发射机配置而被广泛采用。然而，在动态环境中，时变的传播条件使无线电地图不断演变，这加大了从时间上分布的稀疏观测中进行重建的难度。尽管跨帧观测能够提供互补的空间信息，但对其进行直接聚合可能引入时间状态失配。此外，未知的测量噪声进一步增加了重建的困难。为应对这些挑战，我们提出了DyRadio，一个将时空无线电地图重建与未知噪声估计相融合的框架。具体而言，一种由传播先验引导、以噪声为条件的时空扩散模型（DM）通过捕捉……（联合重建连续的无线电地图）

    arXiv:2611.01603v2 Announce Type: replace-cross  Abstract: Accurate radio map (RM) reconstruction is essential for environment-aware wireless networks. Sampling-based methods, which infer radio conditions from sparse measurements, are widely adopted because they do not require explicit knowledge of transmitter configurations. However, in dynamic environments, time-varying propagation conditions cause RMs to evolve, complicating reconstruction from temporally distributed sparse observations. Although cross-frame observations provide complementary spatial information, their direct aggregation can introduce temporal state mismatch. Furthermore, unknown measurement noise adds to the reconstruction difficulties. To address these challenges, we propose DyRadio, a framework that integrates spatiotemporal RM reconstruction with unknown noise estimation. Specifically, a propagation-prior-guided, noise-conditioned spatiotemporal diffusion model (DM) jointly reconstructs consecutive RMs by captur
    
[^253]: TaskFrame：连接任务级规划与帧级控制的游戏智能体框架

    TaskFrame: Connecting Task-Level Planning with Frame-Level Control for Game Agents

    [https://arxiv.org/abs/2610.40276](https://arxiv.org/abs/2610.40276)

    TaskFrame提出了一种层次化规划器-控制器框架，由视觉-语言规划器将高层目标分解为原子指令并生成可缓存复用的目标嵌入，再由因果Transformer控制器结合这些嵌入与实时观测实现帧级键盘鼠标控制，从而在游戏智能体中兼顾高层任务推理与低延迟动作控制。

    

    构建通用游戏智能体需要在快速变化的视觉环境中同时具备高层任务推理能力和低延迟动作控制能力。这两种能力所偏好的模型计算特性差异巨大，因此难以在单一模型中实现。在本工作中，我们提出了TaskFrame，这是一个将任务级规划与帧级键盘鼠标控制相连接的层次化规划器-控制器框架。视觉-语言任务规划器将高层目标分解为有序的原子指令序列，并通过监督学习和依赖感知的GRPO进行优化。终止每个原子指令的特殊目标token的隐藏状态提供了连续的目标嵌入，这些嵌入会被缓存并在控制步骤间复用。因果Transformer控制器将当前活跃目标的嵌入与最近的观测相结合，以预测离散的键盘和鼠标按键动作以及连续的…（原文摘要此处截断）

    arXiv:2610.40276v1 Announce Type: cross  Abstract: Building general game agents requires both high-level task reasoning and low-latency action control in rapidly changing visual environments. These capabilities favor models with substantially different computational profiles, making them difficult to realize within a single model. In this work, we present TaskFrame, a hierarchical planner-controller framework that connects task-level planning with frame-level keyboard-and-mouse control. A vision-language task planner decomposes a high-level goal into an ordered sequence of atomic instructions and is optimized through supervised learning and dependency-aware GRPO. The hidden states of special goal tokens that terminate each atomic instruction provide continuous goal embeddings that are cached and reused across control steps. A causal Transformer controller combines the embedding of the active goal with recent observations to predict discrete keyboard and mouse-button actions and continu
    
[^254]: RPSD：基于最优传输的检索特权在线自蒸馏

    RPSD: Retrieval-Privileged On-Policy Self-Distillation with Optimal Transport

    [https://arxiv.org/abs/2610.37281](https://arxiv.org/abs/2610.37281)

    该论文提出RPSD方法，通过拥有特权知识的教师模型进行在线自蒸馏以实现词元级信用分配，并利用检索相似用户的行为模式提供协同监督，从而改进基于大语言模型的生成式序列推荐。

    

    序列推荐旨在根据用户的历史行为预测其下一次交互。近期基于大语言模型（LLM）的方法将这一任务重新构建为生成式推荐，并越来越多地采用GRPO等强化学习方法进行后训练。然而，这些方法存在两个局限性：一是“信用盲”优化，即序列级的奖励被所有生成的词元共同分享；二是“协同盲”监督，即每个训练信号仅来自单个用户，忽略了相似用户之间共享的行为模式。为了解决这两个问题，我们提出了检索特权在线自蒸馏（RPSD）。针对信用盲优化问题，我们引入在线自蒸馏（OPSD），由一个拥有特权知识的教师模型重新评估学生的在线策略响应，并利用学生与教师之间的词元级置信度差异，将共享的序列级优势重塑为词元特定的优势信号……

    arXiv:2610.37281v1 Announce Type: new  Abstract: Sequential recommendation predicts a user's next interaction from historical behavior. Recent LLM-based methods recast this task as generative recommendation and increasingly adopt reinforcement learning such as GRPO for post-training. However, these methods suffer from two limitations, namely credit-blind optimization, where a sequence-level reward is shared across all generated tokens, and collaborative-blind supervision, where each training signal is derived from a single user and ignores behavioral patterns shared across similar users. To address both issues, we propose Retrieval-Privileged on-policy Self-Distillation (RPSD). For credit-blind optimization, we introduce on-policy self-distillation (OPSD), in which a teacher with privileged knowledge re-evaluates the student's on-policy response, and the token-level confidence difference between the student and teacher reshapes the shared sequence-level advantage into token-specific cr
    
[^255]: 基于业务语义的LLM增强异构图学习用于金融欺诈检测

    LLM-Enhanced Heterogeneous Graph Learning with Business Semantics for Financial Fraud Detection

    [https://arxiv.org/abs/2610.35298](https://arxiv.org/abs/2610.35298)

    提出SemHGT框架，利用大语言模型根据实体角色解释交易图中结构化属性的业务语义，将其显式化以提升金融欺诈检测性能。

    

    金融欺诈检测日益依赖于异构交易图，其中卡片和商户等实体扮演着不同的业务角色，属性的风险含义取决于实体所扮演的角色：例如高交易量对商户来说可能是常规情况，但对卡片而言则属异常。异构图神经网络能够保留类型化的实体和关系，但通常将这些属性视为与角色无关的输入，使其业务含义保持隐式。同时，大多数将大语言模型（LLM）与图结合的现有方法主要聚焦于同构图或具有天然可用的文本属性的异构图，而LLM在具有结构化属性的交易图上的应用尚未得到充分探索。为解决这一问题，我们提出了SemHGT，这是一个LLM增强的框架，它根据实体角色来解释结构化属性，并通过三个阶段将业务语义显式化：(1) 角色感知……（摘要在此处被截断）

    arXiv:2610.35298v1 Announce Type: new  Abstract: Financial fraud detection increasingly relies on heterogeneous transaction graphs, in which entities such as cards and merchants play distinct business roles and the risk meaning of an attribute depends on the entity's role: a high transaction volume may be routine for a merchant but unusual for a card. Heterogeneous graph neural networks preserve typed entities and relations but typically treat these attributes as role-agnostic inputs and leave their business meaning implicit. Meanwhile, most existing methods integrating large language models (LLMs) with graphs focus on homogeneous graphs or heterogeneous graphs with naturally available textual attributes, leaving their use on transaction graphs with structured attributes underexplored. To address this issue, we propose SemHGT, an LLM-enhanced framework that interprets structured attributes according to entity roles and makes the business semantics explicit in three stages: (1) role-awa
    
[^256]: ChoreoStudio：音乐驱动群舞编舞中的“做什么、何时做、谁来做”规划

    ChoreoStudio: Planning What, When, and Who in Music-Driven Group Choreography

    [https://arxiv.org/abs/2610.32325](https://arxiv.org/abs/2610.32325)

    ChoreoStudio通过将音乐解耦为节奏与结构特征，并让全模态模型扮演编剧和导演进行显式编舞规划，从而自动决定音乐驱动群舞中队形变化的内容、时机与执行者。

    

    音乐驱动的群舞生成不仅要决定每位舞者如何移动，还要决定群体应形成什么样的队形、何时改变队形，以及由谁来执行每一次队形转换。现有方法能够生成有序且节奏同步的群体动作，但在队形演化和舞者间交互方面仍然受限。在人类编舞中，队形转换通常与高层音乐结构的变化相吻合，例如从前奏进入副歌，或从副歌进入高潮段落。我们提出了ChoreoStudio，它使编舞规划显式化。音乐解耦器首先将音频分解为帧级节奏特征和段级结构特征。在给定段级特征和稀疏标签的条件下，一个冻结的全模态模型充当“编剧”角色，生成全局语义描述，用于指导“导演”的编舞规划。基于这一上下文，导演……

    arXiv:2610.32325v1 Announce Type: cross  Abstract: Music-driven group dance generation must decide not only how each dancer moves, but also what formation the group should form, when it should change, and who should execute each transition. Existing methods can generate orderly and rhythmically synchronized group motion, but remain limited in formation evolution and inter-dancer interaction. In human choreography, formation transitions often align with changes in high-level musical structure, such as the progression from an introduction to a chorus or from a chorus to a climax. We present ChoreoStudio, which makes choreography planning explicit. A music disentangler first decomposes the audio into frame-level rhythmic features and segment-level structural features. Given the segment-level features and sparse labels, a frozen omni-modal model acts as a scriptwriter, producing a global semantic description that guides the Director's choreography planning. Based on this context, the Direc
    
[^257]: 语言智能体的程序性记忆：显式目标结构的神经符号学视角

    Procedural Memory for Language Agents: A Neurosymbolic Perspective on Explicit Goal Structure

    [https://arxiv.org/abs/2610.25996](https://arxiv.org/abs/2610.25996)

    论文提出“面向目标图”作为语言智能体的显式程序性记忆表示，以可检查的符号结构编码目标与依赖关系，从而解决大型语言模型在长时程程序性推理任务上不可靠的问题。

    

    大型语言模型在需要程序性推理的长时程任务上仍然表现不可靠。我们认为一个关键原因在于缺乏显式程序性记忆，即关于任务如何完成的可访问、可修改的知识，它区别于语义记忆和情景记忆。面向目标图（Goal-Oriented Graphs）提供了这样一种表示方式，它将目标及其先决条件依赖关系编码为可检查的符号结构。我们考察了这种图的构建方法、它所带来的挑战，以及将其与神经推理相整合的原则。

    arXiv:2610.25996v2 Announce Type: replace  Abstract: Large language models remain unreliable on long-horizon tasks requiring procedural reasoning. We argue that a key cause is the absence of explicit procedural memory: accessible, modifiable knowledge of how tasks are accomplished, distinct from semantic and episodic memory. Goal-Oriented Graphs offer such a representation, encoding goals and prerequisite dependencies as inspectable symbolic structure. We examine their construction, the challenges they pose, and principles for integrating them with neural reasoning.
    
[^258]: Stable Signer V3：4D可变形图元泼溅是手语生成所需的全部

    Stable Signer V3: 4D Deformable Primitive Splatting Is All You Need for Sign Language Production

    [https://arxiv.org/abs/2610.24926](https://arxiv.org/abs/2610.24926)

    Stable Signer V3基于4D可变形图元泼溅技术，通过共享面部图元泼溅、测试时身体图元泼溅和隧穿超分辨率三项创新，显著提升了手语虚拟形象的表情丰富度、身体变形准确性和高分辨率细节保真度。

    

    我们提出了Stable Signer V3，一个基于4D可变形图元泼溅（4D Deformable Primitive Splatting）构建的交互式高分辨率手语虚拟形象系统。它解决了现有虚拟形象的三个局限性：面部表情受限、身份特定的身体变形不准确、以及精细外观细节的丢失。共享面部图元泼溅（Shared Face Primitive Splatting）增加了可迁移的超二次曲面图元，以实现更丰富的表情控制；测试时身体图元泼溅（Test-Time Body Primitive Splatting）学习一种身份特定的虚拟肌肉层，以实现更逼真的运动；测试时隧穿超分辨率（Test-Time Tunneling Super-Resolution）使用TunnelingNet恢复身份特定的高分辨率细节。这两个测试时模块均针对每个手语者身份仅优化一次；之后推理完全基于存储的身份参数运行。它们共同将面部几何误差降低了71.4%，在十个身份上将身体边界误差降低了35.1%，并在留出评估中将高分辨率RGB重建误差降低了24.2%。

    arXiv:2610.24926v2 Announce Type: replace-cross  Abstract: We present Stable Signer V3, an interactive high-resolution sign language avatar system built on 4D Deformable Primitive Splatting. It addresses three limitations of existing avatars: restricted facial expression, inaccurate identity-specific body deformation, and loss of fine appearance details. Shared Face Primitive Splatting adds transferable superquadric primitives for richer expression control; Test-Time Body Primitive Splatting learns an identity-specific virtual muscle layer for more faithful motion; and Test-Time Tunneling Super-Resolution uses TunnelingNet to recover identity-specific high-resolution details. Both test-time modules are optimized once per signer identity; inference then runs entirely from the stored identity parameters. Together, they reduce facial geometry error by 71.4%, body-boundary error by 35.1% across ten identities, and high-resolution RGB reconstruction error by 24.2% on held-out evaluations, w
    
[^259]: OR-License：将大语言模型智能体作为真实世界运筹学从业者进行评估

    OR-License: Evaluating LLM Agents as Real-World Operations Research Practitioners

    [https://arxiv.org/abs/2610.24087](https://arxiv.org/abs/2610.24087)

    该论文提出了首个端到端基准OR-License，利用来自真实付费运筹学项目的31个实例（涵盖10个工业场景）评估LLM智能体能否直接从原始客户材料交付专家级运筹学解决方案，并引入ORSim客户模拟器研究智能体的信息获取能力。

    

    大语言模型（LLM）智能体能否直接从原始客户材料出发，无需专家预先重新表述，就交付专家级的运筹学（OR）解决方案？现有的运筹学基准通常从自包含的描述或预定义的优化任务开始，未能充分体现将原始商业材料转化为经专业验证的解决方案这一环节。我们提出了OR-License，这是一个端到端基准，包含来自总金额达368万美元的付费运筹学项目中、横跨10个工业场景的31个实例。经过去标识化处理，该基准保留了原始需求、输入数据、交付物格式和信息边界。为研究信息获取能力，我们引入了ORSim，这是一个受控的客户模拟器，它只披露业务事实而不提供运筹学专业知识。隐藏式评估会检查解决方案的可行性，并将其目标质量与基准构建之前已被客户接受的原始专家解决方案进行比较。

    arXiv:2610.24087v2 Announce Type: replace-cross  Abstract: Can large language model (LLM) agents deliver expert-level operations research (OR) solutions directly from original client materials, without prior expert reformulation? Existing OR benchmarks typically begin with self-contained descriptions or predefined optimization tasks, underrepresenting the translation of original business materials into professionally validated solutions. We introduce OR-License, an end-to-end benchmark of 31 instances across 10 industrial scenarios from paid OR engagements totaling USD 3.68 million. It preserves original requirements, input data, deliverable formats, and information boundaries after de-identification. To study information acquisition, we introduce ORSim, a controlled client simulator that discloses business facts without supplying OR expertise. Hidden evaluation checks feasibility and compares objective quality against original expert solutions accepted by clients before benchmark cons
    
[^260]: 你确定你的大语言模型是确定的吗？置信度的修复与审计

    Are You Sure Your LLM Is Sure? Repairing and Auditing Confidence

    [https://arxiv.org/abs/2610.22139](https://arxiv.org/abs/2610.22139)

    该论文提出RADAR可靠性框架，将置信度修复与部署决策、剩余错误审计分离，并提出从无标注提示中学习单调校准映射的PAIC方法，实现了对置信度校准虚假改进的有限样本控制。

    

    置信度分数决定了大语言模型（LLM）的答案是被接受、被复核还是被重新生成，然而标量再校准只能修正通过分数本身可见的错误。我们提出RADAR（Repair, Adopt, and Diagnose After Recalibration，再校准后的修复、采纳与诊断），一个可靠性框架，它将置信度修复与是否部署该修复的决策以及对剩余错误的审计分离开来。在平方损失下，我们将预测风险分解为结果噪声、被分数隐藏的信息以及映射误差三部分；而将修复限制在保序映射上还会额外引入合并差距。在修复方面，我们提出探针锚定等渗校准方法，它从无标注目标提示上的正确性探针预测中学习一个单调映射。PAIC的额外风险取决于探针的分数条件偏差和拟合误差，而非其整体准确率。在采纳方面，我们推导了一种配对程序，可对虚假改进提供有限样本控制。

    arXiv:2610.22139v1 Announce Type: new  Abstract: Confidence scores determine whether an LLM answer is accepted, reviewed, or regenerated, yet scalar recalibration can only correct errors visible through the score itself. We introduce RADAR (Repair, Adopt, and Diagnose After Recalibration), a reliability framework that separates confidence repair from deciding whether to deploy the repair and auditing the errors that remain. Under squared loss, we decompose prediction risk into outcome noise, information hidden by the score, and mapping error; restricting repair to order-preserving maps additionally introduces a pooling gap. For repair, we propose Probe-Anchored Isotonic Calibration (PAIC), which learns a monotone map from correctness-probe predictions on unlabeled target prompts. PAIC's excess risk depends on the probe's score-conditional bias and fitting error rather than its overall accuracy. For adoption, we derive a paired procedure with finite-sample control of false improvements.
    
[^261]: 通过强化学习学习感知到行动的规则以实现心智理论推理

    Learning Perception to Action Rules through Reinforcement Learning for Theory-of-Mind Reasoning

    [https://arxiv.org/abs/2610.19796](https://arxiv.org/abs/2610.19796)

    本文提出利用GRPO强化学习让模型学习显式的“感知到行动”规则来改进大语言模型的心智理论推理，其效果超越提示、监督微调和思维推理方法，且所生成的规则可作为可迁移知识提升其他模型（如GPT-4o-mini）的性能。

    

    在心智理论推理中，大语言模型可能能够正确推断智能体的心理状态，但在预测或判断智能体的后续行动时却未能利用这一推断。在本工作中，我们研究通过规则显式地连接感知、信念与行动是否能改进心智理论推理。我们生成简洁的“如果-那么”规则来表达感知与行动之间的关系，并使用群体相对策略优化（GRPO）在四个心智理论基准上训练Qwen2.5和Llama3模型。带规则生成的GRPO优于提示方法、监督微调和思维推理。此外，由较大模型（参数量不低于30亿）生成的规则提供了可迁移的知识，能够提升GPT-4o-mini的下游性能。这些发现表明，显式规则有助于模型弥合心智理论推理中的推理鸿沟，并支持跨模型的知识迁移。

    arXiv:2610.19796v1 Announce Type: cross  Abstract: In Theory-of-Mind (ToM) reasoning, large language models may correctly infer the agent's mental state but fail to use that inference when predicting or judging the agent's subsequent actions. In this work, we investigate whether explicitly connecting perception, belief, and action with rules improves ToM reasoning. We generate concise \textit{if--then} rules that express relations between perception to action and use Group Relative Policy Optimization (GRPO) to train Qwen2.5 and Llama3 models across four ToM benchmarks. GRPO with rule generation outperforms prompting, supervised fine-tuning, and think reasoning. Moreover, rules generated by larger models ($\geq$3B) provide transferable knowledge that improves downstream performance of GPT-4o-mini. These findings suggest that explicit rules help models bridge the reasoning gap in ToM and support knowledge transfer across models.
    
[^262]: AdaC-GRPO：通过自适应课程学习掌握长程视觉数独谜题

    AdaC-GRPO: Towards Mastering Long-Horizon Visual Sudoku Puzzles via Adaptive Curriculum Learning

    [https://arxiv.org/abs/2610.13184](https://arxiv.org/abs/2610.13184)

    提出AdaC-GRPO方法，通过在线rollout准确率追踪模型的“最近发展区”来动态构建训练批次，从而克服长程视觉数独任务中因奖励稀疏导致标准RLVR失效的问题。

    

    虽然可验证奖励的强化学习（RLVR）能够增强大语言模型的推理能力，但其在长程多模态任务中的有效性仍未得到充分探索。视觉数独谜题构成了一项代表性的挑战，需要对局部约束和全局依赖链进行多步演绎推理。为此，我们提出了FG-Sudoku，这是一个按网格大小和所需演绎步骤分类的细粒度基准。评估结果显示，前沿的多模态大语言模型（MLLM）在处理复杂的远程依赖时会失败（例如9*9数独）。在后训练过程中，这种接近于零的成功率导致严重的奖励稀疏问题，使标准RLVR方法停滞不前。为克服这一问题，我们提出了自适应课程组相对策略优化。与僵化的或基于先验的课程安排不同，AdaC-GRPO通过在线rollout准确率追踪模型的“最近发展区”，从而动态构建训练批次。实验表明，AdaC-

    arXiv:2610.13184v1 Announce Type: new  Abstract: While reinforcement learning with verifiable reward (RLVR) enhances reasoning in large language models, its efficacy in long-horizon multimodal tasks remains underexplored. Visual Sudoku puzzles pose a representative challenge, requiring multi-step deductive reasoning over both local constraints and global dependency chains. To this end, we introduce FG-Sudoku, a fine-grained benchmark categorized by grid size and required deductive steps. Evaluations reveal that frontier MLLMs fail on complex long-range dependencies (e.g., 9*9 puzzles). During post-training, this near-zero success rate causes severe reward sparsity, halting standard RLVR. We propose Adaptive Curriculum Group Relative Policy Optimization (AdaC-GRPO) to overcome this. Unlike rigid or prior-based schedules, AdaC-GRPO dynamically constructs training batches by tracking the model's "Zone of Proximal Development" via online rollout accuracy. Experiments demonstrate that AdaC-
    
[^263]: TierLook：面向层级化视频记忆的层级对齐多模态再观察方法

    TierLook: Tier-Aligned Multimodal Re-observation over Hierarchical Video Memory

    [https://arxiv.org/abs/2610.06672](https://arxiv.org/abs/2610.06672)

    TierLook提出了一个无需训练的多智能体框架，通过在预构建的层级视频记忆上执行由粗到细、查询驱动的多模态再观察，解决了长视频问答中查询驱动探索易受早期定位误差影响、而查询无关的层级记忆又无法恢复问题相关细节的权衡问题。

    

    回答关于长达数小时视频的问题，既需要定位细粒度的证据，又需要在较长时间跨度上保持全局叙事上下文。现有方法面临一个明显的权衡：基于查询驱动的探索对早期定位错误较为敏感，而与查询无关的层级记忆虽然覆盖面广，却无法恢复离线索引阶段遗漏的与问题相关的细节。我们提出了TierLook，这是一个无需训练的多智能体框架，它在已有的预先构建的层级视频记忆之上，执行由粗到细的、查询驱动的多模态再观察。为了防止细粒度的感知细节干扰高层规划，TierLook将专用智能体与层级的每一层对齐，使定位与观察严格保持在尺度隔离的上下文中。在查询和简洁的跨层级交接信息的引导下，这些智能体选择性地重访相关的视频区域。

    arXiv:2610.06672v2 Announce Type: replace-cross  Abstract: Answering questions over hour-long videos requires locating fine-grained evidence while preserving global narrative context across extended temporal spans. Existing approaches face a clear trade-off: query-driven exploration is sensitive to early localization errors, whereas query-independent hierarchical memory provides broad coverage but cannot recover question-specific details omitted during offline indexing. We introduce TierLook, a training-free multi-agent framework that performs coarse-to-fine, query-driven multimodal re-observation over an existing preconstructed hierarchical video memory. To prevent fine-grained perceptual details from interfering with high-level planning, TierLook aligns a dedicated agent to each tier of the hierarchy, keeping localization and observation strictly within a scale-isolated context. Guided by the query and concise cross-tier handoffs, these agents selectively revisit relevant video regio
    
[^264]: 基于有限步牛顿-舒尔茨正交化的Muon训练损失保证

    Training-Loss Guarantees for Muon with Finite-Step Newton--Schulz Orthogonalization

    [https://arxiv.org/abs/2610.03306](https://arxiv.org/abs/2610.03306)

    本文首次为Muon优化器建立了同时考虑动量累积与有限步调优牛顿-舒尔茨正交化的训练损失保证，证明了在具有正定极限神经切向核的宽两层ReLU网络上，Muon能以高概率达到任意目标损失，命中时间界为 $O((1-\mu)^{-1}\varepsilon^{-1/2})$。

    

    现有的Muon收敛性分析要么假设精确的正交化，要么分析经典的牛顿-舒尔茨（Newton–Schulz）多项式，并且仅保证平稳性，因此Muon的五个经过调优的牛顿-舒尔茨步骤究竟保留了什么，以及这是否足以达到预设的神经网络训练损失，仍是悬而未决的问题。我们建立了一个有限时间的训练保证，同时考虑了正交化之前的动量累积以及经过调优的有限步更新。对于具有固定随机输出权重和正定极限神经切向核的足够宽的两层ReLU网络的全批量训练，我们证明了Muon在初始化上以高概率达到任意目标经验平方损失 $\varepsilon>0$。对于每个动量参数 $\mu\in[0,1)$，采用与 $(1-\mu)\sqrt{\varepsilon}$ 成比例的、依赖于目标的恒定学习率，可以得到 $O((1-\mu)^{-1}\varepsilon^{-1/2})$ 的命中时间界，其余……（摘要原文在此截断）

    arXiv:2610.03306v1 Announce Type: cross  Abstract: Existing convergence analyses of Muon either assume exact orthogonalization or analyze classical Newton--Schulz polynomials, and guarantee only stationarity, so it is unresolved what Muon's five tuned Newton--Schulz steps preserve and whether that suffices to reach a prescribed neural-network training loss. We establish a finite-time training guarantee that accounts for both momentum accumulation before orthogonalization and the tuned finite-step update. For full-batch training of a sufficiently wide two-layer ReLU network with fixed random output weights and a positive-definite limiting neural tangent kernel, we prove that Muon reaches any target empirical squared loss $\varepsilon>0$ with high probability over initialization. For every momentum parameter $\mu\in[0,1)$, a target-dependent constant learning rate proportional to $(1-\mu)\sqrt{\varepsilon}$ yields a hitting-time bound of $O((1-\mu)^{-1}\varepsilon^{-1/2})$, with other pr
    
[^265]: 分层连续扩散语言模型

    Hierarchical Continuous Diffusion Language Models

    [https://arxiv.org/abs/2610.02193](https://arxiv.org/abs/2610.02193)

    提出分层连续扩散语言模型HC-DLM，在单一去噪过程中将离散词元生成与连续潜在轨迹耦合，训练目标源自词元似然的变分界，同时克服了离散扩散模型并行解码时独立性采样瓶颈以及连续扩散模型与有效词元配置脱节的问题。

    

    离散扩散语言模型为需要双向推理和全局约束满足的任务提供了一种极具吸引力的自回归生成替代方案。然而，它们存在一个共同的结构性瓶颈：在并行解码时，每个词元都是从其边缘分布中独立采样的，切断了同时解码的词元之间的统计依赖关系。连续扩散语言模型通过对共享的连续状态进行去噪来避免这一问题，但其去噪器只能看到该连续状态，因此在最终解码之前，没有任何机制将其与有效的词元配置关联起来。为了解决这一问题，我们提出了分层连续扩散语言模型（HC-DLM），它在单一的、有原则的去噪过程中将离散词元生成与连续潜在轨迹耦合在一起，其训练目标由词元似然的变分界推导而来。与近期将连续上下文附加到自包含方法上的做法不同……（摘要原文在此处被截断）

    arXiv:2610.02193v1 Announce Type: cross  Abstract: Discrete diffusion language models offer a compelling alternative to autoregressive generation for tasks demanding bidirectional reasoning and global constraint satisfaction. Yet they share a structural bottleneck: when decoding in parallel, each token is sampled independently from its marginal, severing the statistical dependencies among the tokens decoded together. Continuous diffusion language models avoid this by denoising a shared continuous state, but their denoiser sees only that state, so nothing ties it to a valid token configuration until it is finally decoded. To address this, we propose Hierarchical Continuous Diffusion Language Models (HC-DLM), which couple discrete token generation with a continuous latent trajectory in a single, principled denoising process, whose training objective is derived from a variational bound on the token likelihood. In contrast to recent methods that attach continuous context to a self-containe
    
[^266]: WorkGenesis：构建能够教会智能体工作的世界

    WorkGenesis: Building the Worlds That Teach Agents to Work

    [https://arxiv.org/abs/2609.39325](https://arxiv.org/abs/2609.39325)

    WorkGenesis通过“基于证据的工作构建”和“执行引导的一致性验证”两项核心技术，从真实世界公开文件中自动构建事实可靠、内部一致的可执行职业工作场景，为训练能完成日常与专业工作的LLM智能体提供低成本、高质量的环境。

    

    大型语言模型（LLM）智能体完成日常与专业工作的能力正受到越来越多的关注。训练此类智能体需要真实的工作场景，然而由专家撰写的职业工作内容成本高昂且制作缓慢，而不受约束的自动合成往往会产生事实依据薄弱或需求内部不一致的任务。为了弥合这一差距，我们提出了WorkGenesis，一个通过两项核心技术创新、从真实世界工件构建可执行职业工作的框架：（1）基于证据的工作构建，在O*NET职业知识的引导下检索公开文件，使每个工作单元都立足于真实世界证据，并围绕这些文件合成周边上下文、配套材料、工作请求以及逐项评分细则；（2）执行引导的一致性验证，该方法在所构建的工作中渲染参考交付物，并将每个未满足的评……（原文摘要在此处截断）

    arXiv:2609.39325v1 Announce Type: new  Abstract: The ability of Large Language Model (LLM) agents to complete daily and professional work is receiving increasing attention. Training such agents requires realistic work scenarios. Expert-authored occupational work is costly and slow to produce, while unconstrained synthesis often yields tasks with weak factual grounding or internally inconsistent requirements. To bridge this gap, we introduce WorkGenesis, a framework that constructs executable occupational work from real-world artifacts through two core technical innovations: (1) Evidence-Based Work Construction, which grounds each unit of work in real-world evidence by retrieving public files guided by O*NET occupational knowledge and synthesizing the surrounding context, companion materials, work request, and itemwise rubric around them; and (2) Execution-Guided Consistency Verification, which renders a reference deliverable inside the constructed work, attributes every unsatisfied rub
    
[^267]: EvoSteer：通过参考锚定信用分配实现在线自进化图编排

    EvoSteer: Online Self-Evolving Graph Orchestration via Reference-Anchored Credit Assignment

    [https://arxiv.org/abs/2609.38661](https://arxiv.org/abs/2609.38661)

    EvoSteer提出了一种在线自进化图编排新范式，通过锚定轨迹平衡（AnchorTB）回归式流匹配损失实现参考锚定的信用分配，使编排器能够在运行过程中实时修复失败的步骤，同时解决了事后进化、信用扩散和技能准入失准三大问题。

    

    近年来，基于大语言模型（LLM）的多智能体系统已被广泛应用于将工具使用型智能体编排为可执行的通信图。然而，现有的自进化编排仍面临关键挑战，包括事后进化（即在轨迹结束后才修改团队）、信用扩散（在混杂基线下给予每个动作相同的终端优势），以及未经校准且从不淘汰的技能准入机制。为解决这些挑战，我们提出了EvoSteer，一种在线自进化图编排的新范式——编排器在团队运行过程中，基于执行特征和习得的价值估计，对其看似合理却失败的步骤进行实时修复。为支持这一范式，我们引入了锚定轨迹平衡（AnchorTB），这是一种回归式的流匹配损失，通过将子轨迹与冻结的参考进行平衡对比，为每个编排动作分配相应的系数。基于所学到的……（摘要原文在此处被截断）

    arXiv:2609.38661v1 Announce Type: new  Abstract: In recent years, LLM-based multi-agent systems have been widely applied to orchestrate tool-using agents into executable communication graphs. However, existing self-evolving orchestration still faces key challenges, including post-hoc evolution that revises the team only after the trajectory ends, credit diffusion that gives every action the same terminal advantage under confounded baselines, and skill admission that is uncalibrated and never retired. To address these challenges, we propose EvoSteer, a new paradigm of Online Self-Evolving Graph Orchestration -- the orchestrator builds a running team and repairs its plausible but failing steps from execution features and a learned value estimate. To support this paradigm, we introduce Anchored Trajectory Balance (AnchorTB), a regression-style flow-matching loss that assigns each orchestration action a coefficient by balancing subtrajectories against a frozen reference. Built on the learn
    
[^268]: 超越理想化通信：面向误解与用户意图演化的交互式意图对齐基准测试

    Beyond Oracle Communication: Benchmarking Interactive Intent Alignment Under Miscommunication and Evolving User Intent

    [https://arxiv.org/abs/2609.38604](https://arxiv.org/abs/2609.38604)

    该论文提出了“交互式意图对齐”这一新任务设定，并构建了Drift-Bench++基准和GRIP评估协议，用于评测LLM智能体在用户沟通不完美、意图静默漂移且耐心有限等现实条件下恢复并持续追踪用户意图的能力。

    

    现代LLM智能体越来越多地通过与用户进行交互式、长程的多次交流来完成复杂任务，而现有基准测试通常假设用户总能准确且充分地传达一个固定意图。然而，这种“理想化通信（oracle communication）”假设在实践中很少成立：用户可能会错误表达、改变目标，甚至失去耐心。我们将这一任务设定定义为“交互式意图对齐”（Interactive Intent Alignment），即智能体必须在不完美通信和目标不断演化的情况下，恢复并持续追踪用户当前的真实意图。为研究该设定，我们提出了Drift-Bench++，一个具有原则性的基准构建流程，可生成经过验证的可执行任务，并带受控的意图错位与意图漂移；同时配备了一套交互协议，其特点包括有限耐心、多样化的模拟用户，以及“静默的、由交互触发的意图转变”。我们进一步开发了GRIP，一个全面的评估协议，涵盖任务落地、用户……（原文摘要在此处截断）

    arXiv:2609.38604v1 Announce Type: cross  Abstract: Modern LLM agents increasingly tackle complex tasks through interactive, long-horizon exchanges with users, while existing benchmarks generally assume that users always accurately and sufficiently communicate a fixed intent. However, this oracle communication assumption rarely holds in practice: users may miscommunicate, change their goals, and run out of patience. We define this task setting as Interactive Intent Alignment, where agents must recover and continuously track the user's current intent despite imperfect communication and evolving goals. To study this setting, we introduce Drift-Bench++, a principled benchmark construction pipeline for verified executable tasks with controlled misalignment and intent shifts, along with an interaction protocol featuring finite patience, diverse simulated users, and silent interaction-conditioned shifts. We further develop GRIP, a comprehensive evaluation protocol covering task grounding, use
    
[^269]: CyberClear：面向APT攻击链溯源的LLM智能体系统基准测试

    CyberClear: A Benchmark for LLM Agent Systems on APT Attack Chain Provenance

    [https://arxiv.org/abs/2609.32424](https://arxiv.org/abs/2609.32424)

    提出了CyberClear基准，用于评估LLM智能体系统从长上下文安全日志中进行APT攻击链溯源的能力，涵盖单步和多阶段攻击链，要求智能体识别攻击证据、推断攻击进展并生成包含实体、因果关系、MITRE ATT&CK技术和取证证据的溯源图。

    

    大语言模型智能体在网络安全任务中已展现出令人期待的能力，然而它们从复杂安全日志中重构完整高级持续性威胁（APT）攻击活动的能力在很大程度上仍未被探索。现有的网络安全智能体基准主要聚焦于漏洞发现、漏洞利用和安全分析任务，而对真实安全日志下攻击链溯源的评估研究不足。为填补这一空白，我们提出了CyberClear，这是一个用于评估LLM智能体和先进智能体系统从长上下文安全日志中进行APT攻击链溯源能力的基准。CyberClear涵盖单步攻击和多阶段攻击链，要求智能体识别攻击证据、推断攻击进展，并生成包含实体、因果关系、MITRE ATT&CK技术和取证证据的溯源图。为实现全面评估……

    arXiv:2609.32424v2 Announce Type: replace-cross  Abstract: Large language model agents have demonstrated promising capabilities in cybersecurity tasks, yet their ability to reconstruct complete Advanced Persistent Threat attack campaigns from complex security logs remains largely unexplored. Existing cybersecurity benchmarks for agents mainly focus on vulnerability discovery, exploitation, and security analysis tasks, leaving the evaluation of attack chain provenance under realistic security logs insufficiently studied. To address this gap, we introduce CyberClear, a benchmark for evaluating LLM agents and advanced agent systems on APT attack chain provenance from long-context security logs. CyberClear covers both single-step attacks and multi-stage attack chains, requiring agents to identify attack evidence, infer attack progression, and generate provenance graphs containing entities, causal relationships, MITRE ATT&CK techniques, and forensic evidence. To enable comprehensive evaluat
    
[^270]: CompKV：面向长上下文大语言模型推理的补偿感知KV选择

    CompKV: Compensation-Aware KV Selection for Long-Context LLM Inference

    [https://arxiv.org/abs/2609.26300](https://arxiv.org/abs/2609.26300)

    提出首个补偿感知稀疏注意力框架CompKV，通过将KV缓存token分块并针对下游补偿机制显式优化选择，优先保留被忽略后会产生最大补偿误差的token，从而加速长上下文大语言模型推理。

    

    尽管大语言模型（LLMs）性能强大，但在长上下文推理过程中受到KV缓存内存流量的瓶颈制约。稀疏注意力被广泛用于加速大语言模型推理，其方法是对选定的token子集计算精确注意力。为了恢复被排除在精确注意力之外的token的贡献，近期的方法会对被忽略的注意力尾部应用粗粒度补偿。然而，现有方法通常先基于注意力质量选择token，然后才对未被选中的token进行补偿。这种解耦式设计忽视了两者之间的相互作用：token选择应该优先考虑那些一旦被忽略就会产生最大补偿误差的token。为了解决这一局限性，我们提出了CompKV，这是首个补偿感知的稀疏注意力框架，它将token划分为块，并针对下游补偿机制显式地优化选择过程。我们的理论分析表明，剩余的（摘要在此处截断）

    arXiv:2609.26300v1 Announce Type: new  Abstract: Despite their strong performance, large language models (LLMs) are bottlenecked by KV cache memory traffic during long-context inference. Sparse attention is widely used to accelerate LLM inference by computing exact attention over a selected subset of tokens. To recover the contribution of tokens excluded from exact attention, recent methods apply coarse-grained compensation to the omitted attention tail. However, existing methods typically select tokens based on attention mass and only then compensate for the unselected tokens. This decoupled design overlooks their interaction: selection should prioritize tokens that would leave the largest compensation error if omitted. To address this limitation, we introduce CompKV, the first compensation-aware sparse attention framework that divides tokens into blocks and explicitly optimizes selection for the downstream compensation mechanism. Our theoretical analysis shows that the residual left 
    
[^271]: 超越结果：面向高效智能体基准测试的双视角关系学习

    Beyond Outcomes: Dual-View Relational Learning for Efficient Agent Benchmarking

    [https://arxiv.org/abs/2609.18909](https://arxiv.org/abs/2609.18909)

    DualViewEval通过联合建模任务结果与执行过程的双视角关系实现智能体基准测试高效压缩，仅需20个任务即可实现24-40倍压缩并准确预测完整基准得分。

    

    智能体基准测试的评估成本远高于传统的大语言模型基准测试。因此，基准压缩是一种自然的解决方案，然而现有方法主要对任务-模型最终得分分布中的冗余进行建模，而这种冗余在智能体评估中尤为重要。为解决这一局限，我们分析了大规模轨迹数据，识别出六种与智能体最终表现系统性相关的互补性过程信号。为从完整视角解耦智能体性能冗余，我们提出DualViewEval——一种联合利用结果关系和过程关系的智能体基准压缩方法，它能够学习精确大小的最小任务集并预测完整基准的得分。在五个智能体基准和五个代表性基线方法的对比中，DualViewEval在所有数据集上均取得最佳结果。仅使用20个任务，它便在APEX-Agents和BFCL上实现了24倍至40倍的压缩，并降低了平均绝对误差。

    arXiv:2609.18909v1 Announce Type: cross  Abstract: Agent benchmarks are substantially more costly to evaluate than conventional LLM benchmarks. Benchmark compression is therefore a natural solution, yet existing methods primarily model redundancy in task--model final-score distributions, which is important in agentic evaluation. To address this limitation, we analyze large-scale trajectories and identify six complementary process signals that are systematically associated with final agent performance. To disentangle agent performance redundancy from a complete perspective, we propose DualViewEval, an agent benchmark compression method that jointly exploits outcome and process relations to learn an exact-size miniset and predict the full-benchmark scores. Across five agent benchmarks and five representative baselines, DualViewEval achieves the best results in all datasets. With only 20 tasks, it achieves $24\times$--$40\times$ compression on APEX-Agents and BFCL, reducing mean absolute 
    
[^272]: 延续式草稿生成：为推测解码回收利用被拒绝的状态

    Carryover Drafting: Recycling Rejected States for Speculative Decoding

    [https://arxiv.org/abs/2609.14717](https://arxiv.org/abs/2609.14717)

    提出Carryover Drafting方法，通过回收利用推测解码验证阶段中被拒绝token的隐藏状态所蕴含的未来token信息来改进后续草稿生成，从而进一步提升LLM推理加速效果。

    

    推测解码通过并行验证多个草稿token来加速大语言模型推理，使单次目标模型前向传播能够接受多个token。按照其构造方式，验证过程会同时计算被接受和被拒绝token的表示。然而，传统的草稿模型只保留被接受token的表示，而在被拒绝token上花费的大量验证器计算实际上被浪费了。我们发现，目标模型前向传播过程中产生的这些被丢弃的隐藏状态保留了关于未来token的有用信息，可以用来改进后续的草稿生成。然而，要实现这一机会面临两个不同的挑战。在推理阶段，回收利用的开销可能会增加草稿生成的延迟，从而削弱接受长度增加所带来的加速效果。在训练阶段，标准的并行草稿模型训练无法产生与推理阶段一致的被拒绝状态，而通过顺序滚动（rollout）来获取这些状态则会牺牲并（摘要截断）

    arXiv:2609.14717v1 Announce Type: cross  Abstract: Speculative decoding accelerates LLM inference by verifying multiple drafted tokens in parallel, allowing a single target forward pass to accept several tokens. By construction, verification computes representations for both accepted and rejected tokens. Yet, conventional drafters retain only the representations of accepted tokens, leaving the substantial verifier computation spent on rejected tokens effectively wasted. We find that these discarded hidden states generated during target forward retain useful information about future tokens that can improve subsequent drafts. However, realizing this opportunity poses two distinct challenges. At inference, recycling overhead can increase drafting latency, diminishing the speedup gained from increased acceptance length. During training, standard parallel drafter training does not produce inference-aligned rejected states, while obtaining them through sequential rollouts would sacrifice par
    
[^273]: 人类建造的最后一个AI：迈向真正的递归自我改进

    The Last AI Built by Humans: Toward Genuine Recursive Self-Improvement

    [https://arxiv.org/abs/2609.11873](https://arxiv.org/abs/2609.11873)

    本文提出递归自我改进（RSI）概念及其从改进执行自主性到递归元改进的发展路线图，通过Headroom-Closed指数揭示现有大语言模型的局限，并结合行业实践识别出实现真正AI自我改进的关键挑战。

    

    递归自我改进（RSI）使AI系统能够将经验和反馈转化为持久性的改变，从而同时提升其自身能力和未来的改进过程。我们首先使用Headroom-Closed指数（HCI）揭示现有大语言模型存在的问题，然后介绍RSI概念及其发展路线图：从改进执行自主性、改进策略自主性、经验获取自主性和环境适应自主性，到递归元改进。接下来，我们考察了RSI在不同场景（如科学发现、具身智能、软件工程）中的表现，重点阐述了它们各自不同的需求和发展速度。借鉴多样的行业实践和初步的实证证据，我们将RSI研究与实际系统联系起来，并识别出实现真正RSI所面临的关键挑战。

    arXiv:2609.11873v1 Announce Type: cross  Abstract: Recursive self-improvement (RSI) enables AI systems to turn experience and feedback into persistent changes that improve both their capabilities and the process of future improvement. We first use the Headroom-Closed Index (HCI) to reveal the problems of existing LLMs, then introduce the RSI concept and its development roadmap: from improvement-execution autonomy, improvement-strategy autonomy, experience-acquisition autonomy, and environment-adaptation autonomy, to recursive meta-improvement. Next we examine RSI across scenarios (e.g., scientific discovery, embodied intelligence, software engineering), highlighting their distinct requirements and development speeds. Drawing on diverse industry practices and preliminary empirical evidence, we connect RSI research with practical systems and identify key challenges to achieving genuine RSI.
    
[^274]: 当LLM反编译器重编译得更多而保留得更少时

    When LLM Decompilers Recompile More and Preserve Less

    [https://arxiv.org/abs/2609.05370](https://arxiv.org/abs/2609.05370)

    该论文揭示了以可重编译性和通过附带测试作为LLM反编译器评估标准的局限性——反编译代码可能在其他输入上产生行为分歧甚至悄然消除已披露漏洞——并提出了一种名为Decompile-Diverge的行为比较判定方法来弥补这一评估空白。

    

    反编译技术从编译后的机器代码中恢复高级源代码，是漏洞检测和恶意软件分析等安全任务的基础。传统反编译器（如Ghidra和Hex-Rays）会将其无法解析的内容以可见占位符的形式暴露出来，且常常生成无法编译或执行的伪代码；而基于LLM的反编译器能生成干净、符合习惯用法的C代码，如今几乎完全以可重编译性和可重执行性来评判其质量：即输出代码能否构建成功并通过其附带的输入/输出测试。我们证明这些指标可能会“奖励”错误的路径：一个函数可能成功重编译并通过所有附带的测试，但在其他合法输入上却产生行为分歧；同时，一个已披露的漏洞可能在重编译后的代码中消失，且没有任何崩溃痕迹。现有的测试套件都无法捕捉这两种失败。为了解决这一空白，我们提出了Decompile-Diverge，一种不依赖于固定或手工构建的行为比较判定方法。

    arXiv:2609.05370v1 Announce Type: cross  Abstract: Decompilation recovers high-level source from compiled machine code and serves as a foundation for security tasks such as vulnerability detection and malware analysis. Traditional decompilers like Ghidra and Hex-Rays expose whatever they cannot resolve as visible placeholders and often emit pseudocode that will not compile or execute; LLM-based decompilers produce clean, idiomatic C and are now judged almost entirely by recompilability and re-executability: whether the output builds and passes its shipped input/output tests. We show that these metrics can reward the wrong path: a function may recompile and pass every shipped test yet diverge on other legitimate inputs, and a disclosed vulnerability may disappear from the recompiled code with no visible trace of the crash. Neither failure is caught by existing suites.   To address this gap, we propose Decompile-Diverge, a behavioral comparison oracle not relying on fixed or hand-crafted
    
[^275]: 在智能体策略优化中调和过程监督与基于结果的信用分配

    Reconciling Process Supervision with Outcome-Based Credit in Agentic Policy Optimization

    [https://arxiv.org/abs/2608.31077](https://arxiv.org/abs/2608.31077)

    TASPO方法解决了智能体强化学习中的“监督-信用鸿沟”问题，将仅训练时可用的特权信息所提供的细粒度过程监督，转化为与任务结果挂钩的动作级信用分配，从而克服轨迹级统一优势分配的粗粒度缺陷。

    

    基于结果的强化学习为语言模型智能体提供了经过验证的反馈，但它将轨迹级的优势统一地分配给所有决策，导致在长程交互中产生粗粒度的信用分配。在策略自蒸馏通过利用仅在训练阶段可用的特权信息（PI）重新评估采样行为，从而提供更精细的监督。然而，细粒度的监督并不等于细粒度的信用：PI引起的似然变化描述了额外信息如何改变策略偏好，但并不能直接决定一个可执行的动作应如何继承经验证的任务结果。这就产生了“监督-信用鸿沟”。特权信号可能与当前交互状态无关，以与可执行决策不匹配的token粒度运作，并且缺乏强化学习所必需的结果语义。我们提出了TASPO，它将特权监督转换为以结果为依据的动作信用分配（摘要原文在此处截断）。

    arXiv:2608.31077v1 Announce Type: new  Abstract: Outcome-based reinforcement learning provides verified feedback for language-model agents, but assigns trajectory-level advantage uniformly to all decisions, yielding coarse credit over long-horizon interactions. On-policy self-distillation offers finer supervision by re-evaluating sampled behavior with privileged information (PI) available only during training. However, fine-grained supervision is not necessarily fine-grained credit: PI-induced likelihood changes describe how additional information alters policy preference, but do not directly determine how an executable action should inherit the verified task outcome. This creates a supervision-credit gap. Privileged signals may be irrelevant to the current interaction state, operate at a token granularity misaligned with executable decisions, and lack the outcome semantics required for reinforcement. We introduce TASPO, which converts privileged supervision into outcome-grounded actio
    
[^276]: 当本地GUI智能体失去控制时：理解与缓解跨步骤失败

    When Local GUI Agents Lose Control: Understanding and Mitigating Cross-Step Failures

    [https://arxiv.org/abs/2608.25777](https://arxiv.org/abs/2608.25777)

    本地GUI智能体性能瓶颈源于跨步骤控制信息丢失，其提出的无需训练的LocalLoop架构通过规划、执行、控制三阶段的持久状态管理，将Qwen3.5-9B在OSWorld上的成功率从36.0%提升至45.4%。

    

    现代GUI智能体框架借助前沿API模型实现了出色的桌面性能，但却将持久化的控制信息隐式地留在了不断增长的轨迹中。在每一步重建当前任务阶段、累积证据和运行时反馈，给较弱的本地推理骨干模型带来了负担。在四个代表性框架中，将GPT-5替换为Qwen3.5-9B会使OSWorld SR-100平均成绩从60.9%降至36.0%。标注分析显示，平均95.1%的失败基线轨迹中存在控制失败。我们提出了LocalLoop，这是一种无需训练的架构，具有跨三个阶段的持久状态：规划阶段利用当前子目标、证据和反馈选择有序动作；执行阶段验证并运行这些动作；控制阶段根据观察到的结果更新状态、引导恢复并决定何时停止。在固定的Qwen3.5-9B骨干模型下，LocalLoop将OSWorld SR-100从四个框架的平均36.0%提升至45.4%。

    arXiv:2608.25777v3 Announce Type: replace  Abstract: Modern GUI-agent frameworks achieve strong desktop performance with frontier API models, yet leave persistent control information implicit in growing trajectories. Reconstructing the active task stage, accumulated evidence, and runtime feedback at each step burdens weaker local reasoning backbones. Across four representative frameworks, replacing GPT-5 with Qwen3.5-9B reduces average OSWorld SR-100 from 60.9\% to 36.0\%. Annotations identify control failures in 95.1\% of failed baseline trajectories on average. We introduce LocalLoop, a training-free architecture with persistent state across three stages. Planning selects ordered actions using the active subgoal, evidence, and feedback. Execution validates and runs them. Control updates state from observed outcomes, guides recovery, and decides when to stop. Under the fixed Qwen3.5-9B backbone, LocalLoop improves OSWorld SR-100 from a four-framework average of 36.0\% to 45.4\% and re
    
[^277]: 指明方向，隐藏目的地：大规模实用私有稠密检索

    Pointing the Way, Hiding the Destination: Practical Private Dense Retrieval at Scale

    [https://arxiv.org/abs/2608.25735](https://arxiv.org/abs/2608.25735)

    本文提出了一种将深度哈希用作私有过滤器的方法，通过短候选列表和加密重排序实现大规模私有稠密检索，在不牺牲质量的情况下显著降低计算成本。

    

    arXiv:2608.25735v1 公告类型：交叉 摘要：托管式检索增强生成（RAG）和语义搜索允许用户查询提供方持有的有价值语料库，这引发了两种相互竞争的需求：隐藏每个查询和所选结果，同时仅向用户披露其有权接收的文档。现有的密码学方法要么通过对每个查询处理整个语料库而代价高昂，要么通过扫描几个聚类以牺牲质量换取效率。我们将学习型深度哈希重新用作私有过滤器：一种随机二进制代码将提供方指向一个短候选列表，而加密重排序和遗忘密钥传输保护精确查询和最终选择。该短列表绕过了全语料库密码学搜索，而不牺牲检索质量：使用200-500个候选，在涵盖25K至540万文档的五个零样本语料库上，它紧密匹配全语料库检索。在10-Gbps链路上对完整的268万段落NQ语料库，我们的原型...

    arXiv:2608.25735v1 Announce Type: cross  Abstract: Hosted retrieval-augmented generation (RAG) and semantic search allow users to query valuable provider-held corpora, raising two competing demands: to hide each query and chosen result, yet reveal only the documents that the user is authorized to receive. Existing cryptographic approaches either make this costly by processing the entire corpus for every query, or sacrifice quality for efficiency by scanning a few clusters. We repurpose learned deep hashing as a private filter: a randomized binary code points the provider to a short candidate list, while encrypted reranking and oblivious key transfer protect the precise query and final selection. This shortlist short-circuits full-corpus cryptographic search without sacrificing retrieval quality: with 200-500 candidates, it closely matches full-corpus retrieval across five zero-shot corpora spanning 25K to 5.4M documents. On the full 2.68M-passage NQ corpus over a 10-Gbps link, our prot
    
[^278]: 双流变压器：将主要预填充路径与额外解码计算解耦

    Dual-Flow Transformers: Decoupling the Primary Prefill Path from Additional Decode Computation

    [https://arxiv.org/abs/2608.12385](https://arxiv.org/abs/2608.12385)

    该论文提出双流变压器架构，通过将辅助计算流仅用于解码阶段而不影响预填充，从而在不增加提示处理成本的情况下提升续接预测性能，并保持单一KV缓存。

    

    arXiv:2608.12385v1 公告类型：新 摘要：随着大型语言模型服务更多请求，累积推理成本相对于一次性训练成本变得越来越重要。两个推理阶段对硬件的压力不同：提示预填充是并行的，通常受计算限制，而自回归解码是顺序的，通常受内存带宽限制。传统的宽度或深度扩展会同时增加这两种成本，因为每个添加的层在两个阶段都会被评估。我们询问是否可以将额外的学习计算分配给续接预测，同时保留提示宽度的主要计算和单一持久键值（KV）缓存。我们引入了双流变压器。其主流是一个完整的因果语言模型，处理提示并写入KV缓存。辅助流在提示处理期间被省略，仅从最终提示位置开始激活，增加续接预测计算，而不会增加预填充阶段的负担。

    arXiv:2608.12385v1 Announce Type: new  Abstract: As large language models serve more requests, cumulative inference cost is becoming increasingly important relative to one-time training cost. The two inference phases stress hardware differently: prompt prefill is parallel and typically compute-bound, whereas autoregressive decode is sequential and often memory-bandwidth-bound. Conventional width or depth scaling increases both costs together because every added layer is evaluated in both phases. We ask whether additional learned computation can instead be allocated to continuation prediction while preserving the prompt-wide primary computation and a single persistent key-value (KV) cache. We introduce the Dual-Flow Transformer. Its primary flow is a complete causal language model that processes the prompt and writes the KV cache. The auxiliary flow is omitted during prompt processing and activated only from the final prompt position onward, adding continuation-prediction computation wi
    
[^279]: 先定多少，再定何处：面向多轮智能体强化学习的信用守恒式动作到标记分配

    How Much, Then Where: Credit-Conserving Action-to-Token Allocation for Multi-Turn Agent Reinforcement Learning

    [https://arxiv.org/abs/2608.07118](https://arxiv.org/abs/2608.07118)

    FACTOR 提出一种信用守恒的两阶段分配方法：先用检查点校准的 TD 残差为每个动作分配信用，再依据环境反馈将信用细化到动作内的各个标记，从而在多轮智能体强化学习中显著超越基线方法。

    

    多轮智能体通常只接收单一的终端奖励，而策略更新却作用于单个标记上。FACTOR 首先使用检查点校准的时序差分（TD）残差为每个动作分配信用，这些残差之和等于轨迹优势；随后，它利用环境的反馈将该信用分配到动作内部的各个标记上。标记乘子非负，且在每个动作内平均值为 1。在采用动作均值缩减的情况下，行为策略处的裁剪前标量代理损失等于所分配的动作信用，与标记数量无关。在 Qwen2.5-7B 上，报告的分数在与 SERL-Repro 的全部九组种子-环境对比中均有利于 FACTOR，平均增益在 ALFWorld 上为 2.2 个百分点，在 WebShop 上为 2.4 个百分点，在 ScienceWorld 上为 4.2 个百分点。在另外两个骨干模型上也观察到正的平均增益。移除 TD 信用分配会降低全部三个基准的平均表现；移除事后标记分配则会降低其中两个基准的平均表现并轻微……

    arXiv:2608.07118v2 Announce Type: replace  Abstract: Multi-turn agents often receive a single terminal reward, yet policy updates act on individual tokens. FACTOR first assigns credit to each action using checkpoint-calibrated temporal-difference (TD) residuals that sum to the trajectory advantage. It then uses feedback from the environment to distribute that credit among the action's tokens. The token multipliers are nonnegative and average to one within each action. With action-mean reduction, the pre-clipping scalar surrogate at the behavior policy equals the assigned action credit regardless of token count. On Qwen2.5-7B, the reported scores favor FACTOR in all nine seed--environment comparisons with SERL-Repro. Mean gains are 2.2 percentage points on ALFWorld, 2.4 on WebShop and 4.2 on ScienceWorld. We also observe positive mean gains on two additional backbones. Removing TD credit lowers all three benchmark means. Removing hindsight token allocation lowers two means and slightly 
    
[^280]: Trident：如何攻破深度强化学习网络防御（智能体）

    Trident : How to Break Deep Reinforcement Learning Cyber Defenses (Agentic)

    [https://arxiv.org/abs/2608.04317](https://arxiv.org/abs/2608.04317)

    该论文提出Trident框架，通过动态沙箱基准环境、超过1.3万条红蓝对抗交互轨迹数据集以及“代码即策略”的RLVR智能体架构，训练LLM红队智能体自适应地发起攻击，从而揭示深度强化学习网络防御系统面对自适应威胁时的脆弱性。

    

    基于深度强化学习（DRL）的自主网络防御系统引起了广泛的研究关注，但其评估几乎完全针对静态的、启发式的红方智能体，这使得这类系统在面对自适应威胁时的鲁棒性严重缺乏研究。与此同时，基于可验证奖励的强化学习（RLVR）的最新进展提升了大语言模型（LLM）的推理能力，但由于缺乏合适的基准环境和交互数据集，其与网络安全的结合仍难以实现。为了弥合这一差距，我们提出了Trident，一个基于智能体LLM的红队测试框架，包含三个组件：一个跨越CybORG CAGE 4和CyberWheel、配备隔离沙箱服务器的动态基准环境；一个包含超过13,000条高保真红蓝对抗交互轨迹、用于RLVR的数据集；以及一个“代码即策略”（Code-as-Policy）的RLVR智能体架构（Trident Agentic）。后者将红方智能体的训练重新表述为一种上下文相关的……

    arXiv:2608.04317v2 Announce Type: replace-cross  Abstract: Autonomous cyber defense systems based on Deep Reinforcement Learning (DRL) have attracted significant research attention, yet remain evaluated almost exclusively against static, heuristic red agents, leaving their robustness against adaptive threats critically understudied. Meanwhile, recent advances in Reinforcement Learning with Verifiable Rewards (RLVR) have improved LLM reasoning, but their integration into cybersecurity remains elusive due to the absence of suitable benchmark environments and interaction datasets. To bridge this gap, we introduce Trident, an agentic LLM red teaming framework comprising three components: a dynamic benchmark with isolated sandbox servers spanning CybORG CAGE 4 and CyberWheel, a dataset comprises over 13,000 high-fidelity red-blue interaction trajectories for RLVR, and a ``Code-as-Policy'' RLVR agentic architecture Trident Agentic). The latter reformulates red agent training as a contextual 
    
[^281]: GROW：基于组相对优势加权的自回归扩散文本到语音模型的在线策略强化学习

    GROW: Group-Relative Advantage-Weighted On-Policy Reinforcement Learning of Autoregressive-Diffusion Text-to-Speech model

    [https://arxiv.org/abs/2608.03215](https://arxiv.org/abs/2608.03215)

    GROW提出了一种基于组相对优势加权的在线策略强化学习框架，通过直接用优势值重新加权流匹配目标来提升文本到语音模型，避免了传统方法中ODE转SDE带来的随机扰动和计算开销。

    

    对于流匹配文本到语音模型，强化学习训练因确定性的ODE采样而变得复杂：轨迹级策略梯度方法通常需要将ODE转换为SDE并跟踪每一步的似然比，这会引入随机扰动和大量计算开销。我们提出了GROW，一个基于直接优势加权流匹配的流匹配TTS在线策略强化学习框架。对于每个提示，GROW采样一组在线策略语音，在组内分别对可懂度和说话人相似度奖励进行标准化，并将它们组合成一个带符号的优势值，直接对标准流匹配目标进行重新加权。同时，Wasserstein-2速度惩罚项将更新后的模型锚定在一个冻结的预训练参考模型上。通过引入组平均奖励基线，将奖励加权转换为优势加权。对于奖励分布集中的强预训练TTS模型，正指数加权占主导地位。

    arXiv:2608.03215v2 Announce Type: replace-cross  Abstract: Reinforcement learning for flow-matching text-to-speech is complicated by deterministic ODE sampling: trajectory-level policy-gradient methods typically convert the ODE into an SDE and track per-step likelihood ratios, introducing stochastic perturbations and substantial overhead. We present GROW, an on-policy RL framework for flow-matching TTS based on direct advantage-weighted flow matching. For each prompt, GROW samples a group of on-policy utterances, separately standardizes intelligibility and speaker-similarity rewards within the group, and combines them into a signed advantage that directly reweights the standard flow-matching objective. A Wasserstein-2 velocity penalty anchors the updated model to a frozen pretrained reference. A group-mean reward baseline is introduced to convert reward weighting into advantage weighting. For strong pretrained TTS models with concentrated rewards, positive exponential weighting is domi
    
[^282]: 推荐系统是否需要服务时语言模型推理？来自生成式与智能体场景的证据

    Is Serving-Time Language-Model Inference Necessary for Recommendation? Evidence from Generative and Agentic Settings

    [https://arxiv.org/abs/2608.01260](https://arxiv.org/abs/2608.01260)

    该论文提出基于恢复的机制审计方法与无需语言模型解码的LIME-Rec，证明在单轮下一物品排序中服务时语言模型推理并非必要，且LIME-Rec在三个Amazon数据集的全部12个组合上全面超越现有基于语言模型的推荐系统。

    

    语言模型（LMs）在推荐系统中的应用日益增多，用于生成推荐或协调推荐工具。然而，其优异性能是否意味着服务时的语言模型推理是必要的？我们在单轮下一物品排序的场景下研究了这一问题。我们引入了基于恢复的机制审计方法，在受控的信息与评估条件下，测试独立的替代方案能否在不使用被审计推理机制的情况下达到基于语言模型推荐系统的准确率。针对生成式推荐，我们提出了LIME-Rec，它结合了序列、协同与离线语义信息，而无需自回归语言模型解码。在三个Amazon Reviews数据集上，LIME-Rec在全部12个数据集-指标组合中均取得了最高的报告平均值，在Recall@10上相比基于语言模型的生成式推荐系统GRAM取得了高达15.2%的相对提升。

    arXiv:2608.01260v3 Announce Type: replace-cross  Abstract: Language models (LMs) are increasingly used in recommender systems to generate recommendations or coordinate recommendation tools. However, does their strong performance imply that serving-time LM inference is necessary? We examine this question in the setting of single-turn next-item ranking. We introduce recovery-based mechanism auditing, which tests whether independent alternatives can achieve the accuracy of LM-based recommender systems without the audited inference mechanisms under controlled information and evaluation conditions. For generative recommendation, we propose LIME-Rec, which combines sequential, collaborative, and offline semantic information without autoregressive LM decoding. On three Amazon Reviews datasets (Beauty, Toys, and Sports), LIME-Rec achieves the highest reported mean in all 12 dataset-metric combinations, with up to a 15.2% relative improvement in Recall@10 over GRAM, an LM-based generative recom
    
[^283]: JOR-Bench：一个揭示大语言模型语言条件化失效模式的日英双语运筹学基准测试

    JOR-Bench: A Japanese-English Operations Research Benchmark Revealing Language-Conditioned Failure Modes in LLMs

    [https://arxiv.org/abs/2607.16777](https://arxiv.org/abs/2607.16777)

    JOR-Bench是一个包含1,319个问题的日英双语运筹学基准测试，研究发现尽管大语言模型在两种语言上的总体准确率相近，但它们在不同语言下会表现出各自特有的执行错误和答案目标错误模式。

    

    我们提出了JOR-Bench，这是一个日英配对基准测试，用于评估大语言模型（LLM）形式化和求解运筹学（OR）问题的能力。它翻译了五个现有的英文基准测试（IndustryOR、MAMO Complex LP、NL4OPT、OptiBench和OptMATH），共包含1,319个问题，涵盖线性、混合整数、非线性和组合优化领域。我们通过确定性结构检查以及三位LLM评审员基于评分标准的审核来验证翻译的等价性。我们在英文和日文问题描述上评估了多个多语言推理模型，主要评估使用可执行的Python和OR-Tools进行。两种语言的总体准确率相近，但错误分析识别出了不同的语言条件化执行错误和答案目标错误模式，这表明在非英语任务上评估大语言模型对于理解其在不同语言下的行为和正确性具有重要意义。

    arXiv:2607.16777v2 Announce Type: replace-cross  Abstract: We present JOR-Bench, a paired Japanese--English benchmark for evaluating the ability of large language models (LLMs) to formulate and solve operations research (OR) problems. It translates five existing English benchmarks (IndustryOR, MAMO Complex LP, NL4OPT, OptiBench, and OptMATH) comprising 1,319 problems across linear, mixed-integer, nonlinear, and combinatorial optimization. We verify translation equivalence with deterministic structural checks and a rubric-based audit by three LLM judges. We evaluate multiple multilingual reasoning models on English and Japanese problem statements, using executable Python and OR-Tools for the main evaluation. Aggregate accuracy is similar across the two languages, but error analyses identify distinct language-conditioned execution and answer-target error modes, which indicate the importance of evaluating LLMs on non-English tasks to understand their behavior in different languages and co
    
[^284]: 通过直接同策略蒸馏实现弱到强泛化

    Weak-to-Strong Generalization via Direct On-Policy Distillation

    [https://arxiv.org/abs/2607.05394](https://arxiv.org/abs/2607.05394)

    本文提出直接同策略蒸馏（Direct-OPD），通过在廉价的小模型上执行强化学习，并将其强化学习前后策略的对数比值作为强模型学生的密集隐式奖励，以低成本实现弱到强的能力迁移。

    

    带可验证奖励的强化学习（RLVR）是提升语言模型推理能力的有效方法，但由于目标模型在训练过程中必须生成大量采样轨迹，在每一个新的强模型上重复这一流程代价高昂。随着模型规模的扩大，后训练本身成为了瓶颈。我们研究一种弱到强的替代方案：先在较小的模型上运行强化学习（此时采样成本更低），然后复用该强化学习运行所学到的东西来改进更强的目标模型。直接蒸馏强化学习后的弱教师模型是不够的，因为教师的最终策略混杂了有用的强化学习收益与小模型自身的局限性。我们提出直接同策略蒸馏（Direct-OPD），它迁移的是教师因强化学习而产生的策略偏移。Direct-OPD 将强化学习后的教师与其自身的强化学习前参考模型进行对比，并把两者的对数比值作为学生的密集隐式奖励。简而言之，这一检查点对告诉我们哪些动作……（摘要原文在此处截断）

    arXiv:2607.05394v3 Announce Type: replace-cross  Abstract: Reinforcement learning with verifiable rewards (RLVR) is a powerful recipe for improving language-model reasoning, but it is expensive to repeat on every new strong model because the target model must generate many rollouts during training. As models scale, post-training itself becomes a bottleneck. We study a weak-to-strong alternative: run RL on a smaller model where rollouts are cheaper, then reuse what that RL run learned to improve a stronger target model. Directly distilling the post-RL weak teacher is not enough, because the teacher's final policy mixes useful RL gains with the limitations of the smaller model. We propose Direct On-Policy Distillation (Direct-OPD), which transfers the teacher's RL-induced policy shift instead. Direct-OPD compares the post-RL teacher with its own pre-RL reference and treats their log-ratio as a dense implicit reward for the student. In plain terms, the checkpoint pair tells us which actio
    
[^285]: 解析叠加现象揭示深度学习模型所编码的生物学关系

    Resolving superposition uncovers biological relationships encoded by deep learning models

    [https://arxiv.org/abs/2606.31394](https://arxiv.org/abs/2606.31394)

    该研究从几何角度解释了生物基础模型表现不及简单基线的悖论，证明神经网络中的叠加现象会扭曲表示距离、损害生物学推断，而仅凭模型自身表示解析叠加即可在细胞活力预测、蛋白质检索、细胞类型鉴定等多项任务中显著提升性能，但会以降低预训练性能为代价。

    

    生物基础模型通常在其原始任务上表现出色，然而简单的基线方法却在其他任务上屡次胜过它们。在此，我们为这一悖论提供了几何学解释。我们证明，叠加——即神经网络利用重叠的方向来编码超出其维度的更多概念——会扭曲表示距离并损害生物学推断。在八个深度学习模型（包括五个基础模型）上，我们仅利用每个模型自身的表示便解析了叠加现象。这改善了基于图像的细胞活力预测、按功能和折叠类型的蛋白质检索、跨越14个人类细胞图谱的细胞类型检索，以及在七个物种中对含外显子区域的鉴定。逐步恢复叠加现象会削弱这些收益，却在所有五个基础模型中改善了预训练性能。这种权衡在54个模型-数据集比较中的52个中均成立。随机化……

    arXiv:2606.31394v3 Announce Type: replace-cross  Abstract: Biological foundation models often excel at their original tasks. However, simple baselines have repeatedly outperformed them on others. Here we offer a geometric explanation for this paradox. We show that superposition, whereby neural networks use overlapping directions to encode more concepts than they have dimensions, can distort representational distances and compromise biological inference. Across eight deep-learning models, including five foundation models, we resolved superposition using only each model's representations. This improved image-based prediction of cell viability, protein retrieval by function and fold, cell-type retrieval across 14 human atlases and identification of exon-containing regions in seven species. Progressively restoring superposition diminished these gains yet improved pretraining performance in all five foundation models. This trade-off held in 52 of 54 model-dataset comparisons. Randomizing on
    
[^286]: SPADE：结构先验自适应决策估计

    SPADE: Structure-Prior Adaptive Decision Estimation

    [https://arxiv.org/abs/2606.23219](https://arxiv.org/abs/2606.23219)

    SPADE提出一个闭式框架，通过精确设定检验和Stein无偏James-Stein收缩，自适应地决定是否施加物理结构先验及其强度，从而在先验正确时充分利用先验提升性能，在先验误设时避免预测退化。

    

    守恒律、哈密顿形式和对称性等物理结构先验在正确时能够改进科学机器学习的效果，但在误设时可能导致预测性能下降。现有方法通常强制执行某个选定的结构或调节软惩罚，却缺乏经过校准的规则来决定是否施加先验、施加的强度多大、使用哪个先验，以及候选定律中哪个子集成立。我们提出了SPADE（结构先验自适应决策估计），这是一个闭式框架，将该问题视为对无约束估计器中违反结构部分进行收缩的过程。SPADE仅使用一个精确的设定检验和一个估计量：该检验决定先验是否得到数据支持，Stein无偏的James-Stein收缩以O(σ²/n)的oracle保证来设定执行强度，并且仅当检验通过认证时才采用硬先验约束。同一检验还能产生一致的嵌套结构选择。

    arXiv:2606.23219v2 Announce Type: replace  Abstract: Physical-structure priors such as conservation laws, Hamiltonian forms, and symmetries can improve scientific machine learning when correct, but can degrade predictions when misspecified. Existing methods usually enforce a chosen structure or tune a soft penalty, without a calibrated rule for deciding whether to impose a prior, how strongly to impose it, which prior to use, or which subset of candidate laws holds. We introduce SPADE, Structure-Prior Adaptive Decision Estimation, a closed-form framework that treats this problem as shrinkage of the structure-violating block of an unconstrained estimator. SPADE uses one exact specification test and one estimand: the test decides whether the prior is supported by data, Stein-unbiased James-Stein shrinkage sets the enforcement strength with an $O(\sigma^2/n)$ oracle guarantee, and a gate commits to the hard prior only when the test certifies it. The same test yields consistent nested stru
    
[^287]: 我的物理哪里出错了？模型偏差的局部化与可辨识发现

    Where Is My Physics Wrong? Localized and Identifiable Discovery of Model Discrepancy

    [https://arxiv.org/abs/2606.23215](https://arxiv.org/abs/2606.23215)

    该论文提出LISDD框架，能够将混合模型中物理模型的误差定位到特定运行区间，以稀疏符号形式识别缺失的物理机制，并通过精确的有限样本统计检验来验证发现的真实性，克服了传统全局修正方法扩散误差和偏差可信参数的问题。

    

    混合模型将可信的物理知识与数据驱动的修正相结合，但物理模型很少在所有地方都出错，或以相同的方式出错。关键的诊断问题是局部性的：模型在哪里失效？什么缺失机制可以解释这种失效？这些证据在统计上是否真实？现有的稀疏发现和偏差学习方法通常拟合单一的全局修正，这可能将局部误差扩散到原本正常的区间，使可信的物理参数产生偏差，并且无法为所选项提供经过校准的显著性检验。我们提出了LISDD（局部化、可辨识的稀疏偏差发现），这是一个将模型误差定位到特定运行区间的框架，能够识别缺失机制的稀疏符号形式，并通过精确的有限样本检验来验证发现的可靠性。LISDD在自动检测到的正常区间上拟合已知物理，利用经过校准的残差能量统计量标记异常区域，并选择稀疏的符号项……

    arXiv:2606.23215v2 Announce Type: replace-cross  Abstract: Hybrid models combine trusted physics with data-driven correction, but a physical model is rarely wrong everywhere or in the same way. The key diagnostic question is local: where does the model fail, what missing mechanism explains the failure, and is the evidence statistically real? Existing sparse-discovery and discrepancy-learning methods usually fit one global correction, which can spread a local error into clean regimes, bias trusted physical parameters, and provide no calibrated significance for selected terms. We introduce LISDD, Localized, Identifiable Sparse Discovery of Discrepancy, a framework that localizes model error to an operating regime, identifies a sparse symbolic form for the missing mechanism, and certifies the discovery with an exact finite-sample test. LISDD fits the known physics on an automatically detected clean regime, flags discrepant regions with a calibrated residual-energy statistic, selects the l
    
[^288]: 基于物理因果关系的端到端驾驶规划器审计

    Physics-Grounded Causal Auditing of End-to-End Driving Planners

    [https://arxiv.org/abs/2606.14438](https://arxiv.org/abs/2606.14438)

    本文提出了CADET框架，这是一种无需训练、无参数更新的方法，用于审计和修复预训练端到端自动驾驶规划器中的虚假因果依赖，从而在不重新训练模型的情况下提高其在长尾场景中的可靠性。

    

    arXiv:2606.14438v4 公告类型：交叉替换 摘要：通过模仿学习训练的端到端（E2E）自动驾驶规划器容易产生统计捷径：它们将仅与专家行为共现的场景元素（如路边物体、建筑立面）与驾驶决策相关联，而非因果决定这些决策的变量。这种因果混淆在长尾场景中悄然损害可靠性，且难以检测，因为现有的开放环路指标（如L2位移和碰撞率）主要受自车状态主导，无法指示规划器是否依赖于虚假线索。基于因果干预训练的现有补救方法需要重新训练大型模型，且无法审计已部署的规划器。我们提出CADET，一个无需训练的框架，能够在无需任何参数更新的情况下，审计、基准测试并修复预训练E2E规划器中的虚假依赖。

    arXiv:2606.14438v4 Announce Type: replace-cross  Abstract: End-to-end (E2E) autonomous-driving planners trained by imitation are prone to statistical shortcuts: they associate scene elements that merely co-occur with expert actions (a roadside object, a building facade) with driving decisions, rather than the variables that causally determine them. Such causal confusion silently compromises reliability in long-tail scenarios, and it is difficult to detect, because prevailing open-loop metrics (L2 displacement and collision rate) are dominated by ego status and do not indicate whether a planner depends on spurious cues. Existing remedies based on causal-intervention training require retraining large models and cannot audit a planner that is already deployed. We present CADET, a training-free framework that audits, benchmarks, and repairs spurious reliance in pretrained E2E planners without any parameter update.
    
[^289]: 人工智能研究中的主题相变：大规模证据与新兴主题的早期预警信号

    Topical Phase Transitions in Artificial Intelligence Research: Large-Scale Evidence and an Early-Warning Signature for Emerging Topics

    [https://arxiv.org/abs/2606.12828](https://arxiv.org/abs/2606.12828)

    该论文分析了2017–2025年五大顶级AI会议的80,814篇录用论文，首次大规模揭示AI研究主题以“相变”方式演进（长期边缘后突然跨会议爆发），并据此提出识别新兴主题爆发前的早期预警信号。

    

    人工智能的研究主题是渐进式增长，还是通过突然而可检测的跳跃式发展？通过分析2017年至2025年间五大顶级AI会议（ACL、CVPR、ICLR、ICML、NeurIPS）共80,814篇主会议录用论文，我们表明主要的AI研究主题以“主题相变”的方式演进：多年保持边缘地位，随后在一到三年内跨会议激增。到2025年，大语言模型已成为主导性的跨会议主题；扩散模型以类似的突然性崛起；语言模型方法通过视觉-语言模型跨界进入计算机视觉领域；而强化学习则呈现平滑的复合增长——这一对比将真正的相变与普通增长区分开来。这一结构性发现是我们的主要贡献：对AI研究如何重组的大规模、跨会议的系统性刻画。随后我们追问：相变在达到峰值之前是否会留下可检测的痕迹。我们定义了一个早期预警信号……（原文摘要在此处截断）

    arXiv:2606.12828v2 Announce Type: replace  Abstract: Do research topics in artificial intelligence grow gradually, or do they advance through abrupt, detectable jumps? Analyzing 80,814 accepted main-track papers from five premier AI conferences (ACL, CVPR, ICLR, ICML, NeurIPS) spanning 2017 to 2025, we show major AI topics advance through topical phase transitions: remaining marginal for years, then surging across venues within one to three years. Large language models became the dominant cross-venue topic by 2025, diffusion models rose with comparable abruptness, and language-model methods crossed into computer vision via vision-language models, whereas reinforcement learning compounded smoothly, distinguishing genuine phase transitions from ordinary growth. This structure is our primary contribution: a large-scale, cross-venue characterization of how AI research reorganizes. We then ask whether a transition leaves a detectable footprint before it peaks. We define an early-warning sig
    
[^290]: 谁赢得了安全性？具有安全归因的干预感知量子预测控制

    Who Earns the Safety? Intervention-Aware Quantum Predictive Control with Safety Attribution

    [https://arxiv.org/abs/2606.09778](https://arxiv.org/abs/2606.09778)

    该论文提出干预感知变分量子可微预测控制（IA-VQC-DPC），通过在训练中惩罚策略对CBF安全过滤器的依赖并提供安全归因度量协议，首次使“安全性究竟归属于学习策略本身还是其保护层”这一关键问题变得可量化。

    

    硬安全过滤器越来越多地被放置在学习型控制器的下游，以保证运行时的约束满足。然而，一个从不违反约束的经过过滤的控制器可能仍然没有学到任何关于安全的知识：过滤器可以默默地修复一个无能的上游策略，使得过滤后的成功衡量的是过滤器本身，而不是策略。我们认为，安全策略学习应该追问“是谁赢得了安全性”——是策略本身还是其保护层——并且我们使这一问题变得可度量。我们提出了干预感知变分量子可微预测控制（IA-VQC-DPC），它：（i）在原始-对偶干预预算下训练一个紧凑的变分量子电路（VQC）策略，该预算惩罚对可微控制屏障函数（CBF）投影的依赖；并且（ii）采用一种安全归因协议进行评估，该协议将执行轨迹的修正分解为CBF项和部署……（原文摘要在此处截断）

    arXiv:2606.09778v2 Announce Type: replace-cross  Abstract: Hard safety filters are increasingly placed downstream of learned controllers to guarantee constraint satisfaction at run time. Yet a filtered controller that never violates a constraint may still have learned nothing about safety: the filter can silently repair an incompetent upstream policy, so that post-filter success measures the filter, not the policy. We argue that safe policy learning should ask who earns the safety - the policy or its protective layers - and we make this question measurable. We introduce Intervention-Aware Variational Quantum Differentiable Predictive Control (IA-VQC-DPC), which (i) trains a compact variational quantum circuit (VQC) policy under a primal-dual intervention budget that penalizes reliance on a differentiable Control-Barrier-Function (CBF) projection, and (ii) is evaluated with a safety-attribution protocol that decomposes the executed-trajectory correction into a CBF term and a deployment 
    
[^291]: 否决之前先修复，当修复被隐藏时：面向修复增强约束学习的量子可访问特征

    Repair Before Veto, When Repair Is Hidden: Quantum-Accessible Features for Repair-Augmented Constraint Learning

    [https://arxiv.org/abs/2606.08020](https://arxiv.org/abs/2606.08020)

    该论文提出Q-RACL“先修复后否决”框架，在拒绝不可行候选前先尝试可承受的修复方案，并将修复可行性推断构造为基于离散对数隐藏的问题，以证明量子特征访问在该推理环节中的关键作用。

    

    硬约束决策系统通常会直接否决不可行的候选方案。当系统本身具备行动能力时，这种做法过于僵化：如果一种已知的、代价可承受的修复方案能够使不可行的候选方案变得可行且有价值，那么此时拒绝就是一个错误否决，而非排序错误。我们提出了Q-RACL（量子修复增强约束学习），这是一个“先修复后否决”的框架，它首先定义了RACL的决策语义，然后识别出量子特征访问能够发挥关键作用的唯一推理环节。当顺序修复计划能够恢复可行性和偏好时，RACL接受该候选方案；否则返回结构化的拒绝信息。其中的困难环节是修复可行性推断：即从观察到的候选方案和上下文中判断哪种修复类别能够恢复可行性。我们构造了一个离散对数隐藏的RACL族，其中修复类别是潜在指数 a = log_g(x) 中的移位区间规则，而学习者只能观察到 x = g^a。

    arXiv:2606.08020v2 Announce Type: replace-cross  Abstract: Hard-constraint decision systems usually veto infeasible candidates. This is too rigid when the system can act: if a known affordable repair would make an infeasible candidate feasible and valuable, rejection is a false veto rather than a ranking error. We introduce Q-RACL (Quantum Repair-Augmented Constraint Learning), a repair-before-veto framework that first defines RACL decision semantics and then identifies the single inference link where quantum feature access can be load-bearing. RACL accepts a candidate when a sequential repair plan restores feasibility and preference; otherwise it returns structured rejection credit. The hard link is repair-feasibility inference: which repair class restores feasibility from an observed candidate and context. We construct a discrete-logarithm-hidden RACL family where the repair class is a shifted interval rule in the latent exponent a = log_g(x), while the learner observes only x = g^a 
    
[^292]: CARVE-Q：量子提议、经典认证的交互式驾驶修复

    CARVE-Q: Quantum-Proposed, Classically Certified Interactive Driving Repair

    [https://arxiv.org/abs/2606.06531](https://arxiv.org/abs/2606.06531)

    该论文提出无需预测的证书架构CARVE，通过为被否决的驾驶机动构建有限修复格并输出记录约束规则、联合修复、合作包络、成本分摊与自车回退的结构化证书，实现合法、可审计且责任有界的交互式驾驶修复。

    

    在一次正确的驾驶否决之后，关键问题不仅在于某个机动是否不安全，更在于被阻止的交互是否允许一个合法、可审计且责任有界的修复方案。预测方法和博弈论规划器可以提出看似合理的合作建议，但它们无法提供证明，即该修复确实遵守硬性规则、路权、成本分摊以及自车回退要求。我们提出了CARVE（通过包络实现被否决机动的认证可负担修复，Certified Affordable Repair of Vetoed maneuvers via Envelopes），这是一种无需预测的交互式修复证书架构。给定一个被否决的机动，CARVE构建一个有限的修复格，并输出一个结构化证书，记录约束规则、选定的联合修复方案、按路权缩放的合作包络、责任加权的成本分摊以及仅自车的回退方案。这一证书视角揭示了算法瓶颈：多主体修复会产生乘积格 $M = \prod_j |\mathcal{A}_j|$。因此，我们引入了CARV……（摘要在此处被截断）

    arXiv:2606.06531v2 Announce Type: replace  Abstract: The critical question after a correct driving veto is not only whether a maneuver is unsafe, but whether the blocked interaction admits a lawful, auditable, and responsibility-bounded repair. Prediction and game-theoretic planners can suggest plausible cooperation, yet they do not return a proof that the repair respects hard rules, right-of-way, cost allocation, and ego fallback. We introduce CARVE, Certified Affordable Repair of Vetoed maneuvers via Envelopes, a certificate architecture for prediction-free interactive repair. Given a vetoed maneuver, CARVE constructs a finite repair lattice and emits a structured certificate recording the binding rule, selected joint repair, right-of-way-scaled cooperation envelope, responsibility-weighted cost split, and ego-only fallback. This certificate view reveals the algorithmic bottleneck: multi-owner repair induces a product lattice $M = \prod_j |\mathcal{A}_j|$. We therefore introduce CARV
    
[^293]: 用从未发生过的对话增强语音识别

    Enhancing Speech Recognition with Conversations That Never Happened

    [https://arxiv.org/abs/2606.03957](https://arxiv.org/abs/2606.03957)

    该论文提出一种将大语言模型生成的场景级对话通过TTS合成为多说话人模拟对话的数据增强流程，有效缓解低资源语言对话式语音识别训练数据稀缺问题并显著提升识别性能。

    

    面向低资源语言和特定领域的对话式自动语音识别（ASR）受到与领域匹配的多说话人训练数据稀缺的限制。我们提出了一种数据增强流程，该流程生成场景级对话和参与者元数据，分配与元数据兼容的文本转语音（TTS）声音，并构建具有说话人感知能力的模拟对话。使用预训练的多语言xTTS v2模型和以英语预训练的FastConformer-Large ASR模型，我们在匈牙利语BEA-Dialogue基准上比较了五个大语言模型家族。通过在相同音频预算下进行重复ASR训练的时长匹配实验，刻画了各生成器的性能和训练变异性。仅在66.87小时的BEA-Dialogue录音语音上训练，即得到20.44%和9.00%的串联最小置换词错误率（cpWER）和字符错误率（cpCER）。在添加430小时完全由LLM/TTS生成的（摘要在此处截断）

    arXiv:2606.03957v2 Announce Type: replace-cross  Abstract: Conversational automatic speech recognition (ASR) for lower-resource languages and specialized domains is constrained by the scarcity of domain-matched multi-speaker training data. We present an augmentation pipeline that generates scenario-level dialogues and participant metadata, assigns metadata-compatible text-to-speech (TTS) voices, and constructs speaker-aware simulated conversations. Using the pretrained multilingual xTTS v2 model and an English-pretrained FastConformer-Large ASR model, we compare five large language model families on the Hungarian BEA-Dialogue benchmark. Duration-matched experiments with repeated ASR training characterize generator performance and training variability under a common audio budget. Training on 66.87h of recorded BEA-Dialogue speech yields 20.44% and 9.00% concatenated minimum-permutation word and character error rates (cpWER and cpCER), respectively. Adding 430h of fully generated LLM/TTS
    
[^294]: CARVE：面向交互式驾驶，通过包络为被否决的机动提供经认证且代价可负担的修复

    CARVE: Certified Affordable Repair of Vetoed Maneuvers via Envelopes for Interactive Driving

    [https://arxiv.org/abs/2606.02641](https://arxiv.org/abs/2606.02641)

    CARVE提出了一种无预测的认证层，基于自车与智能体战术算子的有限格，为交互式驾驶中被否决的机动生成运行时证明，明确指明修复所需的有界修改、其责任归属、路权请求是否代价可负担，以及自车的后备方案。

    

    交互式驾驶暴露了一种在具备规则感知的自动驾驶系统中容易被忽视的失效模式：即使非优先权智能体只需做出小幅合法的让步即可恢复可行性，自车候选动作的硬规则裕度仍可能为负。现有的规则手册、安全屏蔽机制和可达性过滤器擅长否决不安全动作，而基于预测的规划器则建模对方可能的响应，但两者都无法返回一个运行时证明对象，用以说明哪种有界多智能体修改可以修复该机动、该修改的归属方是谁、该路权请求在代价上是否可负担，以及当请求未被遵守时自车还保留何种后备方案。我们将这一缺失的对象形式化为“交互式修复认证”，并引入“CARVE”——一个构建在自车拥有与智能体拥有的战术算子有限格之上的无预测认证层。智能体拥有的请求仅在 B_j(s) = β(π_j)α_j^max(s) 这一合作范围内方可被接纳（摘要在此处被截断）。

    arXiv:2606.02641v2 Announce Type: replace-cross  Abstract: Interactive driving exposes a failure mode that is easy to miss in rule-aware autonomous-driving stacks: a hard-rule margin can be negative for an ego candidate even though a small lawful accommodation by a non-priority agent would restore feasibility. Existing rulebooks, shields, and reachability filters are strong at vetoing unsafe actions, while prediction-based planners model likely responses. Neither returns a runtime proof object that states which bounded multi-agent edit repairs the maneuver, who owns the edit, whether the request is right-of-way affordable, and what ego fallback remains if the request is not observed. We formulate this missing object as *interactive repair certification* and introduce *CARVE*, a prediction-free certificate layer over a finite lattice of ego-owned and agent-owned tactical operators. Agent-owned requests are admissible only inside \(B_j(s) = \beta(\pi_j)\alpha_j^{\max}(s)\), a cooperation
    
[^295]: 先修复后否决：面向上下文决策的修复增强约束学习

    Repair Before Veto: Repair-Augmented Constraint Learning for Contextual Decisions

    [https://arxiv.org/abs/2606.02326](https://arxiv.org/abs/2606.02326)

    该论文提出修复增强约束学习（RACL）框架，将已知的修复算子纳入决策分类器的语义中，使系统在否决候选方案之前先评估其能否通过可负担的修复变得可行且足够优，从而输出接受决策、结构化拒绝依据或修复计划。

    

    硬约束通常被当作终局性否决来处理：一旦某个候选方案违反了某项要求，学习到的规则就会将其拒绝，而任何修复都在决策语义之外进行。这忽略了实际部署中一种常见情形：系统已经掌握一个有限的修改菜单，例如添加一个工单选项、更改配置或请求一项可用的服务升级。现有的约束学习、软松弛与补救方法解决的是相邻的问题，但它们并未学习一个选项是否应当在被否决之前先进行修复。我们提出了修复增强约束学习（RACL），这是一个上下文决策框架，它将已知的修复算子提升到分类器语义之中。当一次可负担的修复能够使候选方案变得可行且足够优先时，该候选方案即被接受；否则系统返回一个结构化的拒绝依据，并在适用时给出修复计划。这种“先修复后否决”的视角在严格意义上泛化……（原文摘要至此截断）

    arXiv:2606.02326v2 Announce Type: replace  Abstract: Hard constraints are usually treated as terminal vetoes: once a candidate violates a requirement, the learned rule rejects it and any repair is handled outside the decision semantics. This misses a common deployed regime in which the system already knows a finite menu of modifications, such as adding a ticket option, changing a configuration, or requesting an available service upgrade. Existing constraint-learning, soft-relaxation, and recourse methods address nearby problems, but they do not learn whether an option should be repaired before being vetoed. We introduce Repair-Augmented Constraint Learning (RACL), a contextual decision framework that lifts known repair operators into the classifier semantics. A candidate is accepted when an affordable repair makes it feasible and preferred enough; otherwise the system returns a structured rejection credit and, when applicable, a repair plan. This repair-before-veto view strictly genera
    
[^296]: MyoSem：将肌电信号与自然语言动作语义对齐

    MyoSem: Aligning Electromyography with Natural-Language Action Semantics

    [https://arxiv.org/abs/2606.00174](https://arxiv.org/abs/2606.00174)

    MyoSem提出了一个肌电-动作语义对齐框架，将手部EMG信号与多视角自然语言动作描述映射到共享特征空间，通过语义原型构建、局部激活感知编码和语义查询聚合，实现了双向的EMG-文本检索，突破了传统固定手势标签分类的局限。

    

    肌电图（EMG）通过记录肌肉激活信号，被应用于手势识别、假肢控制和可穿戴交互等领域。现有的EMG方法通常将手部动作理解任务表述为对固定手势标签的预测，导致EMG信号与动作语义文本未能在共同特征空间中对齐，限制了信号与手部动作描述之间的双向查询能力。我们提出了MyoSem，一个EMG-动作语义对齐框架，将手部EMG信号与多视角自然语言动作描述映射到共享特征空间中以实现检索。MyoSem从多视角描述中构建语义原型，采用局部激活感知表示对EMG进行编码，并利用语义查询聚合局部EMG证据，从而实现双向的EMG-文本检索。我们在NinaPro DB2、EMG2Pose以及NinaPro DB2→DB3跨数据集上，通过七种评估协议对MyoSem进行了评估，涵盖随机划分、用户偏移、保留动作等场景。

    arXiv:2606.00174v2 Announce Type: replace-cross  Abstract: Electromyography (EMG) records muscle activation for hand gesture recognition, prosthetic control, and wearable interaction. Existing EMG methods usually formulate hand action understanding as prediction over fixed gesture labels, leaving EMG signals and action-semantic text unaligned in a common feature space and limiting bidirectional querying between signals and hand-action descriptions. We present MyoSem, an EMG--action semantic alignment framework that maps hand EMG and multi-view natural-language action descriptions into a shared feature space for retrieval. MyoSem builds semantic prototypes from multi-view descriptions, encodes EMG with local activation-aware representations, and uses semantic queries to aggregate local EMG evidence for bidirectional EMG--text retrieval. We evaluate MyoSem under seven protocols on NinaPro DB2, EMG2Pose, and NinaPro DB2$\rightarrow$DB3, covering random splits, user shifts, held-out action
    
[^297]: 模型何时应该改变想法？大型语言模型中的情境信念管理

    When Should Models Change Their Minds? Contextual Belief Management in Large Language Models

    [https://arxiv.org/abs/2605.30219](https://arxiv.org/abs/2605.30219)

    该论文提出情境信念管理（CBM）新任务及BeliefTrack封闭世界基准，用以精确评估大语言模型在长时程交互中维护、更新和隔离信念状态的能力，并通过信念状态奖励的强化学习将三类失败率平均降低70.9%。

    

    长时程交互要求语言模型管理不断累积的信息：何时更新自身状态、何时保持自身状态，以及应当忽略什么。我们将这一挑战定义为情境信念管理：在隔离与任务无关噪声的同时，维持与正式证据相一致的预测信念状态。为了使CBM可被量化测量，我们引入了BeliefTrack，这是一个涵盖规则发现和电路诊断两类任务的封闭世界基准，其中有限的信念空间和符号验证器能够实现精确的回合级评估。BeliefTrack诊断出三种失败模式：保持失败、更新失败和隔离失败。在多个大语言模型上的实验表明，原始模型表现出严重的CBM失败，而显式的信念跟踪提示仅能带来有限的提升。相比之下，采用信念状态奖励的强化学习平均将失败率降低了70.9%。进一步的探测揭示了这些失败背后的潜在信念状态动态以及表征层面的原因。

    arXiv:2605.30219v2 Announce Type: replace  Abstract: Long-horizon interactions require language models to manage accumulating information: when to update their state, when to preserve their state, and what to ignore. We study this challenge as Contextual Belief Management (CBM): maintaining a predicted belief state aligned with formal evidence while isolating task-irrelevant noise. To make CBM measurable, we introduce BeliefTrack, a closed-world benchmark spanning Rule Discovery and Circuit Diagnosis, where a finite belief space and symbolic verifiers enable exact turn-level evaluation. BeliefTrack diagnoses three failures: Failed Stay, Failed Update, and Failed Isolation. Across multiple LLMs, vanilla models exhibit severe CBM failures, while explicit belief-tracking prompts provide limited gains. In contrast, reinforcement learning with belief-state rewards reduces failure rates by 70.9% on average. Further probing reveals latent belief-state dynamics behind these failures, and repre
    
[^298]: 面向技能感知人才推荐的可解释CF-RL-TOPSIS融合模型

    An Interpretable CF-RL-TOPSIS Fusion Model for Skills-Aware Talent Recommendation

    [https://arxiv.org/abs/2605.24155](https://arxiv.org/abs/2605.24155)

    本研究提出了一种可解释的CF-RL-TOPSIS融合模型，通过整合协同过滤、强化学习和熵权TOPSIS三种方法进行技能感知的人才推荐，在两个公开ICT人才数据集上显著优于现有基准方法。

    

    有效的技能感知人才推荐必须平衡行为转换模式、轨迹敏感的适应性以及可审查的职业层级标准。然而，关于这些信号如何相互作用的公开基准证据仍然有限。本研究提出CF-RL-TOPSIS，这是一种可解释的后期融合模型，它集成了一个转换感知的协同过滤分支、一个紧凑的强化学习式职业族老虎机分支，以及一个由六个语义代理指标构建的熵权TOPSIS分支；经验证筛选的融合系数保持可审计性。该模型在两个冻结的公开ICT人才历史基准数据集JobHop和Karrierewege上进行评估，采用重复的时间顺序top-5排名和配对Wilcoxon检验。在JobHop数据集上，完整的混合模型达到NDCG@5 = 0.3040 ± 0.0073，并显著超越了repeat-last、item Markov、转换感知协同过滤、CF+TOPSIS混合模型、GRU4Rec和SAS等基线方法。

    arXiv:2605.24155v2 Announce Type: replace-cross  Abstract: Effective skills-aware talent recommendation must balance behavioral transition patterns, trajectory-sensitive adaptation, and inspectable occupation-level criteria. Evidence from public benchmarks on how these signals interact, however, remains limited. This study proposes CF-RL-TOPSIS, an interpretable late-fusion model that integrates a transition-aware collaborative branch, a compact reinforcement-style occupation-family bandit, and an entropy-weighted TOPSIS branch constructed from six semantic proxies; the validation-selected fusion coefficients remain auditable. The model is evaluated on two frozen public ICT talent-history benchmarks, JobHop and Karrierewege, using repeated chronological top-5 ranking and paired Wilcoxon tests. On JobHop the full hybrid attains NDCG@5 = 0.3040 +/- 0.0073 and significantly surpasses repeat-last, item Markov, transition-aware collaborative filtering, the CF+TOPSIS hybrid, GRU4Rec, and SAS
    
[^299]: 图神经网络中小批量训练的隐式正则化

    Implicit Regularization of Mini-Batch Training in Graph Neural Networks

    [https://arxiv.org/abs/2605.22480](https://arxiv.org/abs/2605.22480)

    该论文发现图神经网络小批量训练中的随机节点采样并非单纯的近似，而是通过改变训练目标函数形成隐式正则化，使模型更依赖节点特征，从而提升在低度数和异配节点上的准确率。

    

    图神经网络的小批量训练通常被视为全图训练的一种近似，采样器的设计也以保持局部连通性为目标。我们研究了最简单的采样器——随机节点采样（Random Node Sampling, RNS），它在由均匀随机选取的节点块所诱导的子图上进行训练，并证明它会改变模型所学习的内容。反向误差分析将小批量训练分解为两个部分：目标函数的变化和梯度噪声项。在优化步数对齐的情况下，目标函数的变化解释了相对于全图训练的性能提升，而噪声项没有可测量的影响。新的目标函数是在随机邻域大小上对损失进行平均：每个节点大约保留其邻居数量的 $1/m$ 比例，且在各度数上保持相同比例，这是其他常见采样器所不具备的性质。使用 RNS 训练的模型更依赖节点特征，这使其在低度数和异配节点上更加准确。

    arXiv:2605.22480v2 Announce Type: replace-cross  Abstract: Mini-batch training of Graph Neural Networks (GNNs) is usually treated as an approximation of full-graph training, and samplers are designed to preserve local connectivity. We study the simplest sampler, Random Node Sampling (RNS), which trains on the subgraph induced by a uniformly random block of nodes, and show that it changes what the model learns. Backward error analysis splits mini-batch training into a change of objective and a gradient-noise term. With the number of optimizer steps matched, the change of objective accounts for the gain over full-graph training, and the noise term has no measurable effect. The new objective averages the loss over random neighborhood sizes: each node keeps about a fraction $1/m$ of its neighbors, in the same proportion at every degree, which other common samplers do not. Models trained with RNS rely more on node features, which makes them more accurate on low-degree and heterophilous node
    
[^300]: 因材施教：面向大语言模型推理的方向自适应自蒸馏

    Tailoring Teaching to Aptitude: Direction-Adaptive Self-Distillation for LLM Reasoning

    [https://arxiv.org/abs/2605.22263](https://arxiv.org/abs/2605.22263)

    该论文提出方向自适应自蒸馏（DASD），根据词元的熵水平自适应调整教师监督的方向——在高熵词元上鼓励探索、在低熵词元上保持步骤准确性，从而解决了传统在线策略自蒸馏因统一教师模仿而抑制不确定性、损害复杂推理的问题。

    

    在线策略自蒸馏（OPSD）是一种新兴的大语言模型后训练范式，其中模型充当自己的老师：在参考轨迹或提示等特权信息的条件下，同一策略为其自身的采样输出提供密集的词元级监督。然而，近期研究表明，OPSD会抑制预测不确定性（而预测不确定性正是支持探索与假设修正的机制），从而损害复杂推理能力。我们的词元级分析表明，这一失败源于在不同不确定性水平的词元上施加了统一方向的教师监督：在高熵处遵循特权自教师会抑制探索，而在低熵处偏离教师则会降低步骤准确性。因此，我们提出方向自适应自蒸馏（DASD），将特权自蒸馏从统一的教师模仿重新构建为基于熵路由的方向性监督。

    arXiv:2605.22263v2 Announce Type: replace-cross  Abstract: On-policy self-distillation (OPSD) is an emerging LLM post-training paradigm in which the model serves as its own teacher: conditioned on privileged information such as a reference trace or hint, the same policy provides dense token-level supervision on its own rollouts. However, recent studies show that OPSD degrades complex reasoning by suppressing predictive uncertainty, which supports exploration and hypothesis revision. Our token-level analysis shows that this failure arises from applying a uniform direction of teacher supervision across tokens with different uncertainty levels: conformity to the privileged self-teacher suppresses exploration at high entropy, while deviation from the teacher degrades step accuracy at low entropy. Accordingly, we propose \textbf{Direction-Adaptive Self-Distillation} (\textbf{DASD}), which reframes privileged self-distillation from uniform teacher imitation into entropy-routed directional su
    
[^301]: ExComm：面向容错智能体测试时扩展的探索阶段通信机制

    ExComm: Exploration-Stage Communication for Error-Resilient Agentic Test-Time Scaling

    [https://arxiv.org/abs/2605.22102](https://arxiv.org/abs/2605.22102)

    ExComm 提出了一种探索阶段的智能体间通信协议，通过周期性审计智能体信念状态、检测跨智能体的事实性冲突，并利用专门的工具验证循环加以解决，从而有效抑制长时程智能体测试时扩展中的错误传播。

    

    arXiv:2605.22102v2 公告类型：替换。摘要：在长时程智能体测试时扩展中，一种常见的失败模式是错误传播，即中间步骤引入的事实性错误或无效推论会在智能体的信念状态中持续存在，并污染后续的推理过程。现有的测试时扩展方法对这一过程的控制能力有限，因为它们往往依赖智能体自行检测错误、在存在缺陷的轨迹之间进行选择，或者仅在错误已经影响推理路径之后才对解决方案进行修正。我们提出了 ExComm，一种面向探索阶段智能体测试时扩展的通信协议。ExComm 的设计源于一项实证观察：并行智能体推理中的大多数中间错误会产生跨智能体的事实性冲突。利用智能体工作流的迭代结构，ExComm 周期性地审计智能体的信念状态以检测此类冲突，通过专门的基于工具的验证循环来解决这些冲突，并返回简洁的……

    arXiv:2605.22102v2 Announce Type: replace  Abstract: A common failure mode in long-horizon agentic test-time scaling is error propagation, where factual errors or invalid deductions introduced at intermediate steps persist in the agent's belief state and contaminate later reasoning. Existing test-time scaling methods provide limited control over this process, as they often rely on agents to detect their own mistakes, select among flawed trajectories, or refine solutions only after errors have already shaped the reasoning path. We propose ExComm, a communication protocol for exploration-stage agentic test-time scaling. ExComm is motivated by the empirical observation that the majority of intermediate errors in parallel agentic reasoning produce cross-agent factual conflicts. Leveraging the iterative structure of agentic workflows, ExComm periodically audits agent belief states to detect such conflicts, resolves them through a dedicated tool-based verification loop, and returns concise, 
    
[^302]: 当表格基础模型遇见策略性表格数据：一种先验对齐方法

    When Tabular Foundation Models Meet Strategic Tabular Data: A Prior Alignment Approach

    [https://arxiv.org/abs/2605.19662](https://arxiv.org/abs/2605.19662)

    本文揭示了策略性特征操纵会使表格基础模型的预训练先验与部署后的策略性先验产生根本性错配，从而引入不可消除的结构性预测偏差，并提出推理阶段的策略感知框架SPN通过对齐策略先验来解决该问题。

    

    基于预训练先验数据拟合网络（PFNs）的表格基础模型在多样化的表格任务上展现出强大的泛化能力，但它们通常是为非策略性场景设计的，即数据分布与已部署的分类器相互独立。然而，在许多现实世界的决策场景中，个体可能在模型部署后策略性地修改自身特征以获取有利结果，从而引发部署后的分布偏移。本文研究了PFN式表格基础模型能否泛化到此类策略性表格数据。我们证明，策略性操纵在预训练阶段学到的非策略性先验与部署时遇到的操纵后策略性先验之间造成了根本性的不匹配，从而导致一种不可消除的结构性预测偏差。为解决这一问题，我们提出了策略性先验数据拟合网络（SPN），这是一种推理阶段的策略感知框架……

    arXiv:2605.19662v3 Announce Type: replace  Abstract: Tabular foundation models based on pretrained prior-data fitted networks (PFNs) have shown strong generalization on diverse tabular tasks, but they are typically designed for non-strategic settings where data distributions are independent of deployed classifiers. In many real-world decision scenarios, however, individuals may strategically modify their features after deployment to obtain favorable outcomes, inducing a post-deployment distribution shift. This paper studies whether PFN-style tabular foundation models can generalize to such strategic tabular data. We show that strategic manipulation creates a fundamental mismatch between the non-strategic prior learned during pretraining and the post-manipulation strategic prior encountered at deployment, which leads to an irreducible structural prediction bias. To address this issue, we propose the Strategic Prior-data Fitted Network (SPN), an inference-time strategy-aware framework th
    
[^303]: 线控式训练控制：一个用于监督与验证优化器更新的框架

    Learn-by-Wire Training Control: A Framework for Supervising and Verifying Optimizer Updates

    [https://arxiv.org/abs/2605.19008](https://arxiv.org/abs/2605.19008)

    该论文提出 Learn-by-Wire 框架，通过独立重算预期权重与优化器状态、并对比更新前后在相同样本上的损失，来监督和验证优化器更新是否被正确执行。

    

    当训练控制器要求优化器采取更小的步长时，损失仍可能上升。仅凭学习率日志无法判断优化器是否遵循了指令，也无法了解模型的实际响应情况。Learn-by-Wire 是一个用于监督优化器更新的框架，它将优化器的提案、控制器的决策以及训练系统实际应用的变更三者关联起来。我们独立计算预期的权重和优化器状态，然后在更新前后于相同的样本上测量损失。我们的评估涵盖 34,000 个合成案例以及 90 次语言模型微调运行，其中包括 50 次参考运行和 40 次案例研究运行。通过比较权重变化，检测到了所有经过测试的反转情况；检查 AdamW 的内部状态也检测到了所有计数器错误，以及 80% 针对各梯度矩的篡改尝试。在全面启用验证的情况下，所有 2,000 个配对的训练损失和所有 100 个记录的检查点对……（摘要原文在此处被截断）

    arXiv:2605.19008v2 Announce Type: replace  Abstract: When a training controller asks an optimizer to take a smaller step, loss may still rise. A learning-rate log alone cannot tell us whether the optimizer followed the instruction or how the model responded.   Learn-by-Wire is a framework for supervising optimizer updates. It links the optimizer's proposal, the controller's decision and the change the training system applies. We independently calculate the expected weights and optimizer state, then measure loss on the same examples before and after the update.   Our evaluation covers 34,000 synthetic cases and 90 fine-tuning runs on language models, including 50 reference runs and 40 case-study runs. Comparing weight changes detected every tested reversal. Checking AdamW's internal state also detected every counter error and 80% of attempted changes to each gradient moment. With verification enabled at full scale, all 2,000 paired training losses and all 100 recorded checkpoint pairs m
    
[^304]: EvoMemBench：从自我进化视角评估智能体记忆能力的基准测试

    EvoMemBench: Benchmarking Agent Memory from a Self-Evolving Perspective

    [https://arxiv.org/abs/2605.18421](https://arxiv.org/abs/2605.18421)

    该论文提出了首个从自我进化视角出发、沿记忆范围与记忆内容两个维度系统评估LLM智能体记忆能力的统一基准EvoMemBench，并通过对比15种记忆方法与长上下文基线，揭示出当前记忆系统尚无通用解决方案。

    

    arXiv:2605.18421v3 公告类型：替换 摘要：近期针对大语言模型（LLM）智能体的基准测试主要评估推理、规划和执行能力。然而，记忆对智能体同样至关重要，因为它使智能体能够随时间推移存储、更新和检索信息。由于现有基准测试缺乏系统评估记忆机制的方法，这一能力至今未被充分评估。本文从自我进化的视角研究智能体记忆，并提出了EvoMemBench——一个沿两个维度组织的统一基准：记忆范围（回合内 vs. 跨回合）和记忆内容（面向知识 vs. 面向执行）。我们在标准化协议下将15种代表性记忆方法与强大的长上下文基线进行了比较。结果表明，当前的记忆系统仍远未达到通用解决方案的水平：长上下文基线依然极具竞争力；记忆在当前上下文不足或任务困难时最有帮助；且没有任何单一方法能够……

    arXiv:2605.18421v3 Announce Type: replace  Abstract: Recent benchmarks for Large Language Model (LLM) agents mainly evaluate reasoning, planning, and execution. However, memory is also essential for agents, as it enables them to store, update, and retrieve information over time. This ability remains under-evaluated, largely because existing benchmarks do not provide a systematic way to assess memory mechanisms. In this paper, we study agent memory from a self-evolving perspective and introduce EvoMemBench, a unified benchmark organized along two axes: memory scope (in-episode vs. cross-episode) and memory content (knowledge-oriented vs. execution-oriented). We compare 15 representative memory methods with strong long-context baselines under a standardized protocol. Results show that current memory systems are still far from a general solution: long-context baselines remain highly competitive, memory helps most when the current context is insufficient or tasks are difficult, and no sing
    
[^305]: 多大语言模型系统表现出稳健的语义坍缩

    Multi-LLM Systems Exhibit Robust Semantic Collapse

    [https://arxiv.org/abs/2605.17193](https://arxiv.org/abs/2605.17193)

    交互式多LLM系统会自发出现稳健的“语义坍缩”现象——词汇虽多样但语义系统性趋同，且十三种干预手段均无法可靠恢复语义多样性。

    

    机器能否产生新内容这一问题已被争论了近两个世纪，从洛夫莱斯断言没有任何引擎能够“创造任何东西”，到图灵提出机器能否放大从外部引入的想法。日益被部署用于自主生成的交互式多LLM系统，从实证角度重新开启了这一问题。我们展示了这类系统表现出语义坍缩，即尽管表面上存在词汇变化，语义表征却发生系统性趋同，且无需再训练或权重更新。该模式在不同模型家族之间以及200至1,000轮的交互中均持续成立。研究测试了13种干预实现方式，涵盖解码参数、提示设计、智能体组成、激活工程和强化学习，均未能可靠地恢复语义多样性。机制分析表明，语义坍缩并不能仅仅归因于所考察的对齐或从众偏差。

    arXiv:2605.17193v4 Announce Type: replace-cross  Abstract: Whether machines can originate novel content has been debated for nearly two centuries, from Lovelace's assertion that no engine can "originate anything" to Turing's question of whether a machine can amplify ideas brought in from outside. Interacting multi-LLM systems, increasingly deployed for autonomous generation, reopen this question empirically. Here we show that such systems exhibit semantic collapse, systematic convergence in semantic representations despite apparent lexical variation, with no retraining or weight updates. The pattern holds across model families and over 200 to 1,000 rounds. Thirteen intervention implementations tested, spanning decoding parameters, prompt design, agent composition, activation engineering, and reinforcement learning, did not reliably restore semantic diversity. Mechanistic analyses suggest that semantic collapse is not solely attributable to the alignment or conformity biases examined he
    
[^306]: SkillFlow：面向智能体编排的流驱动递归技能演化

    SkillFlow: Flow-Driven Recursive Skill Evolution for Agentic Orchestration

    [https://arxiv.org/abs/2605.14089](https://arxiv.org/abs/2605.14089)

    SkillFlow提出了一个基于流的智能体编排框架，以可训练的Supervisor配合温度调节轨迹平衡（TTB）目标，实现有原则的递归技能演化与自动化任务编排，解决了策略坍缩、高梯度方差和信用分配不透明等关键问题。

    

    近年来，多种强大的基于大语言模型（LLM）的智能体系统已被用于通过任务编排来自动化复杂任务。然而，现有编排方法仍面临若干关键挑战，包括奖励最大化下的策略坍缩、高梯度方差与不透明的信用分配，以及缺乏引导的技能演化——其决策通常依靠直接提示LLM进行判断，而非源自具有原则性的训练信号。为应对这些挑战，我们提出了SkillFlow，这是一个基于流的框架：它以可训练的Supervisor作为智能体，以包含动态技能库和冻结执行器的结构化环境作为环境，通过多轮交互实现任务编排的自动化。SkillFlow采用了温度调节轨迹平衡（Tempered Trajectory Balance, TTB），这是一种针对归一化动作策略与后向策略的基于回归的目标函数，其全支撑零残差解可按……（原文截断）采样终端编排策略。

    arXiv:2605.14089v3 Announce Type: replace  Abstract: In recent years, a variety of powerful LLM-based agentic systems have been applied to automate complex tasks through task orchestration. However, existing orchestration methods still face key challenges, including strategy collapse under reward maximization, high gradient variance with opaque credit assignment, and unguided skill evolution whose decisions are typically made by directly prompting an LLM to judge rather than derived from principled training signals. To address these challenges, we propose SkillFlow, a flow-based framework that takes a trainable Supervisor as the agent and a structured environment with dynamic skill library and frozen executor, automating task orchestration through multi-turn interaction. SkillFlow employs Tempered Trajectory Balance (TTB), a regression-based objective for normalized action and backward policies whose full-support zero-residual solution samples terminal orchestration strategies in propo
    
[^307]: 无需攻击：面向智能体技能中规范违规的语义模糊测试

    No Attack Required: Semantic Fuzzing for Specification Violations in Agent Skills

    [https://arxiv.org/abs/2605.13044](https://arxiv.org/abs/2605.13044)

    提出Sefz——一个目标导向的语义模糊测试框架，无需攻击即可自动发现LLM智能体技能中良性输入违反其自身自然语言安全规范的“规范违规”问题。

    

    由LLM驱动的智能体可能在一次普通的用户请求中静默删除文档、泄露凭证或转移资金——不是因为智能体遭受了攻击，而是因为它调用的技能违反了自己声明的安全规则。我们将这类问题称为规范违规：良性输入会导致技能违反其自身规范中的自然语言防护规则，通常是因为防护规则的语义在自主执行场景下未被明确定义，或者实现代码静默地忽略了文档中记录的约束。这类违规行为对静态分析器、传统模糊测试工具和提示注入防御均不可见，却破坏了用户在安装技能时所依赖的信任契约。我们提出了Sefz，一个目标导向的语义模糊测试框架，能够自动发现智能体技能中的规范违规。Sefz将每条防护规则转化为带注释执行轨迹上的可达性目标，将违规……

    arXiv:2605.13044v2 Announce Type: replace-cross  Abstract: LLM-powered agents can silently delete documents, leak credentials, or transfer funds on a routine user request, not because the agent was attacked, but because the skill it invoked broke its own declared safety rules. We call these specification violations: benign inputs cause a skill to breach the natural-language guardrails in its own specification, typically because the guardrail's semantics are undefined for autonomous execution, or because the implementation silently ignores the documented constraint. These violations are invisible to static analyzers, traditional fuzzers, and prompt-injection defenses alike, yet they undermine the very contract a user trusts when installing a skill.   We present Sefz, a goal-directed semantic fuzzing framework that automatically discovers specification violations in agent skills. Sefz translates each guardrail into a reachability goal over an annotated execution trace, reducing violation
    
[^308]: 面向分布强化学习的分位数几何正则化

    Quantile Geometry Regularization for Distributional Reinforcement Learning

    [https://arxiv.org/abs/2605.08182](https://arxiv.org/abs/2605.08182)

    该论文提出 RQIQN，从分位数估计视角用 Wasserstein 分布鲁棒方法对 IQN 的 Bellman 目标进行闭式校正，以保持风险中性分位数均值、扩大上下分位数间距，从而防止分布估计退化并提升分布强化学习的鲁棒性。

    

    基于分位数的分布强化学习方法通过采样的分位数回归来学习回报分布，但其自举得到的目标分位数可能导致分布估计失真或退化。我们提出了鲁棒分位数隐式分位数网络，这是一种从分位数估计视角出发进行增强的轻量级 Wasserstein 分布鲁棒方法。我们首先将 IQN 损失的一个快照重新解释为一组在采样的当前分位点上的局部经验分位数估计问题。随后，我们用 Wasserstein 分布鲁棒分位数估计形式对每个局部槽位进行鲁棒化处理，从而得到对 Bellman 目标的闭式、依赖分位点的校正项。该校正直接解决分布退化问题：其中位数反对称性保持了风险中性的分位数平均值，而其单调性扩大了上下分位数之间的差距，并抵消分位数的坍缩……（原文摘要在此处截断）

    arXiv:2605.08182v2 Announce Type: replace-cross  Abstract: Quantile-based distributional reinforcement learning methods learn return distributions through sampled quantile regression, but their bootstrapped target quantiles may induce distorted or degenerate distribution estimates. We propose Robust Quantile-based Implicit Quantile Networks (RQIQN), a lightweight Wasserstein distributionally robust enhancement boosted from a quantile estimation perspective. We first reinterpret a snapshot of IQN loss as a collection of local empirical quantile estimation problems over sampled current fractions. We then robustify each local slot with a Wasserstein distributionally robust quantile estimation formulation, yielding a closed-form, fraction-dependent correction to the Bellman target. This correction directly addresses distributional degeneration: its median antisymmetry preserves the risk-neutral quantile average, while its monotonicity enlarges upper-lower quantile gaps and counteracts coll
    
[^309]: SAM 3D Animal：面向野外图像的可提示动物3D重建

    SAM 3D Animal: Promptable Animal 3D Reconstruction from Images in the Wild

    [https://arxiv.org/abs/2605.07604](https://arxiv.org/abs/2605.07604)

    SAM 3D Animal是首个从单张图像进行可提示多动物3D重建的框架，通过SMAL+参数模型、关键点与掩码提示以及新提出的Herd3D多动物数据集，在野外物种多样、遮挡严重和多动物场景下实现了最先进的重建效果。

    

    野外的3D动物重建仍然充满挑战，原因在于物种间差异巨大、遮挡频繁发生以及多动物场景的普遍存在，而现有方法主要局限于单动物设置。我们提出了SAM 3D Animal，这是首个支持可提示方式的、从单张图像进行多动物3D重建的框架。该方法基于SMAL+参数化动物模型构建，能够联合重建多个实例，并支持以关键点和掩码形式提供的灵活提示，从而在拥挤和遮挡场景中实现更可靠的歧义消除。为了训练这样的模型，我们进一步引入了Herd3D，这是一个包含超过5000张图像的多动物3D数据集，旨在提升物种、互动和遮挡模式方面的多样性。在Animal3D、APTv2和Animal Kingdom数据集上的实验表明，我们的框架在现有基于模型和无模型的方法中均取得了最先进的结果。

    arXiv:2605.07604v2 Announce Type: replace-cross  Abstract: 3D animal reconstruction in the wild remains challenging due to large species variation, frequent occlusions, and the prevalence of multi-animal scenes, while existing methods predominantly focus on single-animal settings. We present SAM 3D Animal, the first promptable framework for multi-animal 3D reconstruction from a single image. Built on the SMAL+ parametric animal model, our method jointly reconstructs multiple instances and supports flexible prompts in the form of keypoints and masks which enable more reliable disambiguation in crowded and occluded scenes. To train such a model, we further introduce Herd3D, a multi-animal 3D dataset containing over 5K images, designed to increase diversity in species, interactions, and occlusion patterns. Experiments on the Animal3D, APTv2, and Animal Kingdom datasets show that our framework achieves state-of-the-art results over both existing model-based and model-free methods, demonstr
    
[^310]: OceanPile：面向基础模型的大规模多模态海洋语料库

    OceanPile: A Large-Scale Multimodal Ocean Corpus for Foundation Models

    [https://arxiv.org/abs/2605.00877](https://arxiv.org/abs/2605.00877)

    提出OceanPile——面向海洋基础模型的大规模多模态语料库，通过统一整合声纳、水下图像等多源海洋数据，突破海洋数据碎片化、高噪声、弱标注且缺乏语义对齐的数据瓶颈。

    

    广阔而未被充分探索的海洋在调节全球气候和支持海洋生物多样性方面发挥着关键作用，然而由于根本性的数据瓶颈，人工智能迄今在该领域的影响仍然有限。具体而言，海洋数据高度碎片化地分散于不同来源，并天然呈现出多模态、高噪声和弱标注的特性，缺乏统一的模式与语义对齐。尽管多模态大语言模型（MLLMs）在通用领域取得了巨大成功，但由于缺乏针对海洋环境定制的大规模、良好对齐的多模态数据集，其在海洋科学中的应用受到严重限制。为弥合这一差距，我们提出了OceanPile——一个专为海洋基础模型设计的大规模多模态语料库。它包含三个关键组件：OceanCorpus，一个集成了声纳数据、水下图像、海洋声学等内容的统一数据集合……

    arXiv:2605.00877v3 Announce Type: replace-cross  Abstract: The vast and underexplored ocean plays a critical role in regulating global climate and supporting marine biodiversity, yet artificial intelligence has so far delivered limited impact in this domain due to a fundamental data bottleneck. Specifically, ocean data are highly fragmented across disparate sources and inherently exhibit multi-modal, high-noise, and weakly labeled characteristics, lacking unified schemas and semantic alignment. Although Multimodal Large Language Models (MLLMs) have achieved remarkable success in general domains, their application to ocean science remains severely constrained by the absence of large-scale, well-aligned multimodal datasets tailored to marine environments. To bridge this gap, we introduce OceanPile, a large-scale multimodal corpus designed for ocean foundation models. It comprises three key components: OceanCorpus, a unified collection integrating sonar data, underwater imagery, marine sc
    
[^311]: 对立价值观，共同选择：7-9B LLM 政策委员会中的价值遵循与合理化

    Opposed Values, Shared Choices: Value-Following and Rationalization in 7-9B LLM Policy Councils

    [https://arxiv.org/abs/2604.26561](https://arxiv.org/abs/2604.26561)

    该预注册实验发现，7-9B 小型语言模型在模拟政策委员会中总体能较好遵循被赋予的价值观，但“人工共识”现象（持对立价值观的模型做出相同选择）显著存在且高度集中于 OLMo 2、Falcon3 和 Nemotron 三个模型，表明部分模型会用陈述的理由来合理化偏离价值观的决策。

    

    当在模拟政策委员会中被赋予利益相关者价值观时，小型语言模型的投票是否与这些价值观一致，还是它们陈述的理由只是在为偏离价值观的选择进行合理化辩护？我们在一项预注册实验中对此进行了测试，实验涵盖七个 7-9B 开源权重模型、两个政策场景（儿童福利与城市住房）、七个改编自 Schwartz 基本价值观精炼理论的价值视角以及一个无价值观的基线智能体，并采用三种平衡的选项排序（共 11,760 票，其中 11,759 票有效）。人工共识（即持有对立价值观的智能体选择相同的首选选项）出现在所有三个测试的配对中（汇总比例分别为 0.222、0.245 和 0.294；每一项的 Bonferroni 下界均高于 0.16），但这种共识高度集中在三个模型上（OLMo 2、Falcon3、Nemotron：占单元格的 34%-74%），而其余四个模型则保持在 0-14%。价值遵循在受偏好的映射上很高（96% 和 90%），在儿童福利场景的“安全”价值观上也很高（82%，其映射选项仍获得 65%……（原文摘要此处截断）

    arXiv:2604.26561v2 Announce Type: replace-cross  Abstract: When small language models are assigned stakeholder values in a simulated policy council, are their votes aligned with those values, or do their stated reasons rationalize choices that diverge from them? We test this in a pre-registered experiment across seven 7-9B open-weight models, two policy scenarios (child welfare and urban housing), seven value lenses adapted from Schwartz's refined theory of basic values plus a no-value Baseline agent, and three balanced option orders (11,760 votes; 11,759 valid). Artificial consensus (opposed-value agents choosing the same first option) appears in all three tested pairs (pooled 0.222, 0.245, and 0.294; every Bonferroni lower bound above 0.16), but is concentrated in three models (OLMo 2, Falcon3, Nemotron: 34-74% of cells) while the other four stay at 0-14%. Value-following is high on favored mappings (96% and 90%) and on child-welfare Safety (82%, whose mapped option still receives 65
    
[^312]: 结构化LLM群体中的集体舆论动态

    Collective Opinion Dynamics in Structured LLM Populations

    [https://arxiv.org/abs/2604.11312](https://arxiv.org/abs/2604.11312)

    该论文发现LLM智能体群体的观点动态对网络结构、相对群体规模和底层模型高度敏感，且低同质性网络通过增加跨群体互动机会能够有效促进观点收敛。

    

    大语言模型越来越多地被部署为在线平台、推荐系统和多智能体应用等场景中相互交互的智能体。因此，理解这些交互所产生的集体行为正变得日益重要，尤其是这些行为可能会塑造公众舆论并加剧观点极化。在这项工作中，我们研究了网络结构和群体构成如何塑造参与多轮辩论的LLM智能体群体中观点的演化过程。我们生成了具有可控同质性水平（homophily）和不同群体规模的网络，并对每种配置进行十次独立实验。结果表明，LLM智能体所呈现的行为模式对网络结构、相对群体规模以及模型本身高度敏感。我们强调，即使在LLM群体中，低同质性也通过增加跨群体互动的机会来促进观点收敛。

    arXiv:2604.11312v3 Announce Type: replace-cross  Abstract: Large Language Models are increasingly deployed as interacting agents in settings such as online platforms, recommendation systems, and multi-agent applications. Understanding the collective behaviors that emerge from their interactions is therefore increasingly crucial, especially as these behaviors may shape public opinion and contribute to polarization. In this work, we investigate how network structure and group composition shape the evolution of opinions in populations of LLM agents engaged in multi-round debates. We generate networks with controlled levels of homophily and varying group sizes, and perform ten independent runs per configuration. The results show that LLM agents exhibit patterns that are highly sensitive to network structure, relative group sizes, and to the model itself. We highlight that even within LLM populations, low homophily facilitates convergence by increasing opportunities for cross-group interact
    
[^313]: HiRO：混合推理实现高效具身导航

    HiRO: Hybrid ReasOning Enables Efficient Embodied Navigation

    [https://arxiv.org/abs/2604.08232](https://arxiv.org/abs/2604.08232)

    提出HiRO混合推理导航智能体，利用动作熵自适应判断何时进行深度思考，在简单场景反射式行动、复杂场景深思熟虑，实现高效的长时程具身导航。

    

    基于大型推理模型（LRMs）构建的导航智能体能够处理复杂的多模态环境输入，并在每一步执行基于环境的推理，从而改进长时程任务的序贯决策。然而，一个关键问题依然存在：如何智能且高效地利用LRMs的推理能力来完成长时程导航任务？在简单场景中，智能体应当采取反射式的行动，而在复杂场景中，它们则应在行动前进行深思熟虑的推理。为实现这一目标，我们提出了混合推理导航智能体HiRO，它能够根据自身的动作熵自适应地决定在每一步是否进行思考。具体而言，通过考察智能体的动作熵在导航轨迹上的演化过程，我们观察到只有一小部分动作呈现出高熵特性，而这些动作正是需要深入推理的关键决策点，因此智能体可以仅在必要时调用推理能力，从而在保证决策质量的同时显著提升导航效率。

    arXiv:2604.08232v2 Announce Type: replace  Abstract: Navigation agents built upon large reasoning models (LRMs) can handle complex, multimodal environmental input and perform grounded reasoning per step to improve sequential decision-making for long-horizon tasks. However, a critical question remains: \textit{how can the reasoning capabilities of LRMs be harnessed intelligently and efficiently for long-horizon navigation tasks?} In simple scenes, agents are expected to act reflexively, while in complex ones they should engage in deliberate reasoning before acting. To achieve this, we introduce \textbf{H}ybr\textbf{i}d \textbf{R}eas\textbf{O}ning Navigation (\textbf{HiRO}) agent, which is capable of adaptively determining whether to perform thinking at every step based on its own \textit{action entropy}. Specifically, by examining how the agent's action entropy evolves over the navigation trajectories, we observed that only a small fraction of actions exhibit high entropy, and these act
    
[^314]: 面向图机器学习的聚类注意力

    Cluster Attention for Graph Machine Learning

    [https://arxiv.org/abs/2604.07492](https://arxiv.org/abs/2604.07492)

    该论文提出聚类注意力方法CLATT，通过社区检测算法将图节点分簇并让每个节点关注簇内所有节点，在扩大感受野的同时保留图结构归纳偏置，显著提升了消息传递神经网络和图Transformer的性能。

    

    消息传递神经网络近来已成为图机器学习任务中最流行的方法；然而，其感受野受限于消息传递层数。为了扩大感受野，研究者提出了采用全局注意力的图Transformer；然而，全局注意力没有考虑图拓扑结构，因而缺乏基于图结构的归纳偏置，而这些归纳偏置通常对图机器学习任务至关重要。在本工作中，我们提出了一种替代方法：聚类注意力。我们利用现成的图社区检测算法将图节点划分为多个簇，并让每个节点关注每个簇中的所有其他节点。CLATT在提供大感受野的同时，仍保留强大的基于图结构的归纳偏置。我们证明，用CLATT增强消息传递神经网络或图Transformer能够显著提升其性能。

    arXiv:2604.07492v3 Announce Type: replace-cross  Abstract: Message Passing Neural Networks have recently become the most popular approach to Graph Machine Learning tasks; however, their receptive field is limited by the number of message passing layers. To increase the receptive field, Graph Transformers with global attention have been proposed; however, global attention does not take into account the graph topology and thus lacks graph-structure-based inductive biases, which are typically very important for Graph Machine Learning tasks. In this work, we propose an alternative approach: Cluster Attention (CLATT). We divide graph nodes into clusters with off-the-shelf graph community detection algorithms and let each node attend to all other nodes in each cluster. CLATT provides large receptive fields while still having strong graph-structure-based inductive biases. We show that augmenting Message Passing Neural Networks or Graph Transformers with CLATT significantly improves their perf
    
[^315]: Newton-Muon 优化器

    The Newton-Muon Optimizer

    [https://arxiv.org/abs/2604.01472](https://arxiv.org/abs/2604.01472)

    该论文揭示 Muon 优化器的更新本质上是经典二次模型下的近似闭式牛顿步，并通过恢复缺失的输入几何结构提出了具有闭式更新规则 W ← W − η·polar(G(ZZᵀ)⁻¹) 的新优化器 Newton-Muon。

    

    我们证明了 Muon——一种用于训练大语言模型的知名优化器——其更新可以理解为经典二次模型下的近似闭式牛顿步。更重要的是，通过恢复缺失的输入几何结构，我们得到了新的优化器 Newton-Muon。与牛顿法的精神一致，我们利用三个矩阵——梯度 G、输出空间曲率矩阵 H 和层输入矩阵 Z——通过权重矩阵 W 扰动的二次代理模型来近似损失函数。通过一步最小化该代理模型，并对权重位移采用各向同性假设，我们得到了闭式更新规则（考虑动量和权重衰减）：W ← W − η · polar(G(ZZᵀ)⁻¹)，其中 η 为学习率，polar(X) = UVᵀ（若 X = USVᵀ 为紧凑奇异值分解）。该推导表明标准……

    arXiv:2604.01472v2 Announce Type: replace-cross  Abstract: We show that the update of Muon, a prominent optimizer for training large language models, can be understood as an approximate closed-form Newton step under a classical quadratic model. More importantly, restoring the missing input geometry leads to our new optimizer, Newton-Muon. In the same spirit as Newton's method, we approximate the loss by a quadratic surrogate in the perturbation to a weight matrix $W$ using three matrices: the gradient $G$, an output-space curvature matrix $H$, and the layer-input matrix $Z$. By minimizing this surrogate in one step and adopting an isotropic assumption on the weight displacement, we obtain the closed-form update rule (up to momentum and weight decay) $W \leftarrow W - \eta \cdot \operatorname{polar}(G(ZZ^\top)^{-1})$, where $\eta$ is the learning rate and $\operatorname{polar}(X) = UV^\top$ if $X = USV^\top$ is a compact singular value decomposition. This derivation shows that standard 
    
[^316]: ST-GDance++：一种面向长时群体舞蹈编排的可扩展时空扩散模型

    ST-GDance++: A Scalable Spatial-Temporal Diffusion for Long-Duration Group Choreography

    [https://arxiv.org/abs/2603.22316](https://arxiv.org/abs/2603.22316)

    提出ST-GDance++，一个可扩展的时空扩散框架，通过解耦空间与时间依赖来高效建模密集时空交互，从而实现长时多舞者群体舞蹈的稳定高质量生成。

    

    从音乐生成群体舞蹈需要同步多个舞者并保持空间协调性，这使得该任务与电影制作、游戏和动画等应用高度相关。近期的群体舞蹈生成模型已取得了令人满意的生成质量，但由于双向注意力的依赖关系，它们仍难以部署在交互式场景中。随着舞者数量和序列长度的增加，将音乐条件与动作序列对齐所需的注意力计算呈二次方增长，导致效率下降、动作碰撞风险上升。因此，有效建模密集的时空交互至关重要，然而现有方法往往难以捕捉这种复杂性，导致可扩展性受限、多舞者协调不稳定。为应对这些挑战，我们提出了ST-GDance++，一个可扩展的框架，它将空间与时间……

    arXiv:2603.22316v2 Announce Type: replace-cross  Abstract: Group dance generation from music requires synchronizing multiple dancers while maintaining spatial coordination, making it highly relevant to applications such as film production, gaming, and animation. Recent group dance generation models have achieved promising generation quality, but they remain difficult to deploy in interactive scenarios due to bidirectional attention dependencies. As the number of dancers and the sequence length increase, the attention computation required for aligning music conditions with motion sequences grows quadratically, leading to reduced efficiency and increased risk of motion collisions. Effectively modeling dense spatial-temporal interactions is therefore essential, yet existing methods often struggle to capture such complexity, resulting in limited scalability and unstable multi-dancer coordination. To address these challenges, we propose ST-GDance++, a scalable framework that decouples spati
    
[^317]: HomeSafe-Bench：评估视觉语言模型在家庭场景中具身智能体不安全行为检测上的表现

    HomeSafe-Bench: Evaluating Vision-Language Models on Unsafe Action Detection for Embodied Agents in Household Scenarios

    [https://arxiv.org/abs/2603.11975](https://arxiv.org/abs/2603.11975)

    该论文提出了HomeSafe-Bench基准，通过物理仿真与视频生成相结合的混合流水线构建了438个覆盖六大功能区域、带细粒度多维标注的案例，用于评估视觉语言模型在家庭场景中对具身智能体不安全行为的检测能力。

    

    具身智能体的快速发展加速了家用机器人在真实环境中的部署。然而，与结构化的工业环境不同，家庭空间带来了不可预测的安全风险，系统固有的局限性（如感知延迟和缺乏常识知识）可能导致危险的错误。现有的安全评估通常局限于静态图像、文本或一般性危害，无法充分评估这些特定场景中动态不安全行为的检测能力。为填补这一空白，我们提出了HomeSafe-Bench，一个具有挑战性的基准，旨在评估视觉语言模型（VLMs）在家庭场景中检测不安全行为的能力。HomeSafe-Bench通过结合物理仿真与先进视频生成技术的混合流水线构建，包含438个多样化案例，覆盖六个功能区域，并配有细粒度的多维标注。除基准测试外，我们还提出了……

    arXiv:2603.11975v3 Announce Type: replace-cross  Abstract: The rapid evolution of embodied agents has accelerated the deployment of household robots in real-world environments. However, unlike structured industrial settings, household spaces introduce unpredictable safety risks, where system limitations such as perception latency and lack of common sense knowledge can lead to dangerous errors. Current safety evaluations, often restricted to static images, text, or general hazards, fail to adequately benchmark dynamic unsafe action detection in these specific contexts. To bridge this gap, we introduce HomeSafe-Bench, a challenging benchmark designed to evaluate Vision-Language Models (VLMs) on unsafe action detection in household scenarios. HomeSafe-Bench is contrusted via a hybrid pipeline combining physical simulation with advanced video generation and features 438 diverse cases across six functional areas with fine-grained multidimensional annotations. Beyond benchmarking, we propose
    
[^318]: LiaisonAgent：一个面向自主风险调查与治理的多智能体框架

    LiaisonAgent: An Multi-Agent Framework for Autonomous Risk Investigation and Governance

    [https://arxiv.org/abs/2603.00200](https://arxiv.org/abs/2603.00200)

    该论文提出了基于QWQ-32B大推理模型的自主多智能体框架LiaisonAgent，通过结合确定性合规工作流与基于ReAct的自主推理的混合规划架构，以及人机交互、综合研判和自动化处置等子智能体，实现从技术风险检测到业务级风险治理的端到端安全调查与处置。

    

    复杂网络攻击的快速演变使现代安全运营中心承受巨大压力，而传统上它们依赖于基于规则或特征签名的检测系统。这些陈旧的框架往往产生大量缺乏组织上下文的技术告警，导致分析师疲劳和事件响应延迟。本文提出了LiaisonAgent，一个旨在弥合技术风险检测与业务级风险治理之间差距的自主多智能体系统。该系统基于QWQ-32B大型推理模型构建，集成了多个专业化子智能体，包括人机交互智能体、综合研判智能体和自动化处置智能体，以执行端到端的调查工作流。系统采用混合规划架构，将确保合规性的确定性工作流与基于ReAct范式的自主推理相结合，以处理模糊的操作情境。

    arXiv:2603.00200v2 Announce Type: replace-cross  Abstract: The rapid evolution of sophisticated cyberattacks has strained modern Security Operations Centers (SOC), which traditionally rely on rule-based or signature-driven detection systems. These legacy frameworks often generate high volumes of technical alerts that lack organizational context, leading to analyst fatigue and delayed incident responses. This paper presents LiaisonAgent, an autonomous multi-agent system designed to bridge the gap between technical risk detection and business-level risk governance. Built upon the QWQ-32B large reasoning model, LiaisonAgent integrates specialized sub-agents, including human-computer interaction agents, comprehensive judgment agents, and automated disposal agents-to execute end-to-end investigation workflows. The system leverages a hybrid planning architecture that combines deterministic workflows for compliance with autonomous reasoning based on the ReAct paradigm to handle ambiguous oper
    
[^319]: TIFO：用于时间序列平稳性感知表示学习的时不变频率算子

    TIFO: Time-Invariant Frequency Operator for Stationarity-Aware Representation Learning in Time Series

    [https://arxiv.org/abs/2602.17122](https://arxiv.org/abs/2602.17122)

    本文提出时不变频率算子TIFO，通过在整个数据集上学习基于频率出现一致性统计的平稳性感知频谱权重，以更细粒度显式建模频域分布，从而缓解时间序列预测中的非平稳分布偏移问题。

    

    归一化方法构成了处理时间序列预测中非平稳性的主流手段，其通过测量和抑制训练数据与测试数据之间的分布偏移来发挥作用。在本文中，我们认识到频域建模是刻画时间序列内在非平稳结构的一个尚未充分探索的视角。因此，我们提出一个基本问题：如何显式建模频域分布，以在更细的粒度上量化非平稳性？我们的解决方案是时不变频率算子，它在整个数据集的频谱上学习平稳性感知的权重。这些权重以数据集层面的统计量为条件，该统计量衡量每个频率在训练样本中出现的一致程度，并且与预测主干网络联合学习，从而有助于缓解时间序列中的分布偏移问题。为了证明我们方法的有效性，我们分析了……

    arXiv:2602.17122v2 Announce Type: replace-cross  Abstract: Normalization methods constitute a dominant approach for addressing non-stationarity in time series forecasting by measuring and suppressing distribution shifts between training and test data. In this paper, we recognize frequency-domain modeling as an underexplored perspective for characterizing the intrinsic non-stationary structures of time series. We therefore ask a fundamental question: how can we explicitly model frequency-domain distributions to quantify non-stationarity at a finer granularity? Our solution is a Time-Invariant Frequency Operator (TIFO), which learns stationarity-aware weights over the frequency spectrum across the entire dataset. The weights are conditioned on a dataset-level statistic of how consistently each frequency appears across training samples and are learned jointly with the forecasting backbone, which helps mitigate the distribution shift issue in time series. To justify our method, we analyze 
    
[^320]: 关于智能体评测中的随机性

    On Randomness in Agentic Evals

    [https://arxiv.org/abs/2602.07150](https://arxiv.org/abs/2602.07150)

    该论文通过对 SWE-Bench-Verified 上 60,000 条智能体轨迹的大规模实验，揭示单次运行的 pass@1 评估存在高达 2.2–6.0 个百分点的随机方差，因此文献中常报告的 2–3 个百分点的提升可能只是评估噪声而非真实的算法进步。

    

    arXiv:2602.07150v4 公告类型： replace-cross 摘要：智能体系统在与环境交互以解决任务的基准上进行评估。大多数论文报告的 pass@1 分数是基于每个任务单次运行计算的，并假设这能提供可靠的性能估计。我们通过在 SWE-Bench-Verified 上收集 60,000 条智能体轨迹来检验这一假设，涵盖三个模型和两种脚手架。我们发现存在显著的方差：单次运行的 pass@1 估计根据所选择的运行不同会有 2.2 到 6.0 个百分点的变化，即使在温度为 0 的情况下，标准差也超过 1.5 个百分点。这种方差具有关键影响：报告中 2 到 3 个百分点的改进可能反映的是评估噪声而非真正的算法进步。通过 token 级别的分析，我们表明轨迹很早就出现分歧，通常在生成前几个百分点的 token 之内，并且这些微小的差异会级联演变成不同的解题策略。为了实现可靠的评估……（原文摘要在此处截断）

    arXiv:2602.07150v4 Announce Type: replace-cross  Abstract: Agentic systems are evaluated on benchmarks where agents interact with environments to solve tasks. Most papers report a pass@1 score computed from a single run per task, assuming this gives a reliable performance estimate. We test this assumption by collecting 60,000 agentic trajectories on SWE-Bench-Verified, spanning three models and two scaffolds. We find substantial variance: single-run pass@1 estimates vary by 2.2 to 6.0 percentage points depending on which run is selected, with standard deviations exceeding 1.5 percentage points even at temperature 0. This variance has critical implications: reported improvements of 2--3 percentage points may reflect evaluation noise rather than genuine algorithmic progress. Through token-level analysis, we show that trajectories diverge early, often within the first few percent of tokens, and that these small differences cascade into different solution strategies. To enable reliable eva
    
[^321]: 通用时间序列基础模型是否建立在范畴错误之上？

    Are Universal Time Series Foundation Models Based on a Category Error?

    [https://arxiv.org/abs/2602.05287](https://arxiv.org/abs/2602.05287)

    该论文论证通用时间序列基础模型将“共享的数据格式”误当作“存在共享预测规律”的证据，这属于范畴错误，并通过理论构造与五个领域的实验表明跨域联合训练的收益主要来自数据量增加而非普适预测规律。

    

    时间序列基础模型（TSFMs）承诺利用来自其他领域的观测数据来改进某一领域的预测。预测基准测试展示了单一模型的适用范围有多广。我们认为，将共享的时间序列格式视为存在共享预测规律的证据是一种范畴错误。我们构造了具有固定未标注轨迹分布的平稳系统，每个系统中存在一个具有固定精度的预测器。最优预测仍然可能在所有地方一致，或在所有地方冲突。此处的一致性基于非遍历系统；而对于遍历系统，在任何固定的有限观测长度下，这种歧义依然存在。在涵盖能源、交通和空气质量的五个数据集上，当独立的Transformer只看到一半数量的不同窗口时，从头进行的联合训练在全部十个数据对中都对双方有益；而在窗口数量相等时，仅在其中一个数据对中有益。在窗口数量相等的情况下，对两个预训练TSFM进行联合适配，在二十（个数据对）中的十二个中降低了平均误差。

    arXiv:2602.05287v3 Announce Type: replace  Abstract: Time series foundation models (TSFMs) promise to improve forecasts in one domain using observations from others. Forecasting benchmarks show how widely a single model works. We argue that treating a shared time series format as evidence of a shared predictive law is a category error. We construct stationary systems with a fixed distribution of unlabeled trajectories and fixed accuracy for one predictor in each system. Optimal forecasts can still agree everywhere or conflict everywhere. Agreement here uses nonergodic systems. With ergodic systems the ambiguity persists for any fixed finite observation length. Across five datasets spanning energy, transport and air quality, joint training from scratch benefits both sources in all ten pairs when separate Transformers see half as many distinct windows, and in just one pair at equal counts. At equal counts, joint adaptation of two pretrained TSFMs lowers average error in twelve of twenty 
    
[^322]: 走向PPO的收敛性：一种近似上升方法

    Towards Convergence of PPO: An Approximate Ascent Approach

    [https://arxiv.org/abs/2602.03386](https://arxiv.org/abs/2602.03386)

    本文从策略梯度视角将PPO的对称裁剪执行器更新形式化为带样本重用与随机重排的循环偏梯度方法，并利用性能差分引理证明了代理梯度的线性偏差界，为理解PPO的收敛性奠定理论基础。

    

    近端策略优化（PPO）及其变体是强化学习中使用最广泛的策略梯度方法，然而其执行器更新机制的作用在理论上仍未被充分理解。特别是，标准PPO结合了裁剪的代理梯度、多轮次的小批量更新以及滚动数据的重用，但现有的收敛性分析并未完全刻画这一更新结构。在本工作中，我们从策略梯度的角度对采用对称裁剪的PPO策略更新进行理论研究，并将其执行器更新解释为一种带有样本重用和随机重排的循环偏梯度方法。我们的第一个贡献是通过近似真实策略梯度的代理梯度，对PPO裁剪执行器更新给出了清晰的形式化描述。利用性能差分引理，我们证明了一个线性偏差界，该界量化了当策略偏离更新点时代理梯度的漂移程度（摘要在此处截断）。

    arXiv:2602.03386v2 Announce Type: replace-cross  Abstract: Proximal Policy Optimization (PPO) and its variants are the most widely used policy-gradient methods in reinforcement learning, yet the role of its actor update mechanism is still poorly understood theoretically. In particular, standard PPO combines clipped surrogate gradients, multiple epochs of minibatch updates, and reuse of rollout data, but existing convergence analyses do not fully capture this update structure. In this work, we theoretically study PPO policy updates with symmetric clipping from a policy-gradient perspective and interpret its actor updates as a cyclic biased-gradient method with sample reuse and random reshuffling. Our first contribution is a clean formalization of PPO clipped actor updates through surrogate gradients that approximate the true policy gradient. Using the performance difference lemma, we prove a linear bias bound which quantifies how the surrogate gradient drifts as the policy moves away fr
    
[^323]: 超越稠密状态：稀疏转码器作为大语言模型潜在推理的可因果检验算子

    Beyond Dense States: Sparse Transcoders as Causally Testable Operators for LLM Latent Reasoning

    [https://arxiv.org/abs/2602.01695](https://arxiv.org/abs/2602.01695)

    该论文提出LSTR框架，将稀疏转码器从事后诊断工具升级为潜在推理过程中可循环内干预的转移组件，通过Top-k稀疏特征使推理轨迹在机制上可检查、可因果干预，消融少量活跃特征即可使准确率下降高达16.5%。

    

    潜在推理通过用连续的潜在状态转移替代显式的中间标记，降低了思维链推理的标记生成成本。然而，现有的潜在推理方法通常依赖于稠密且纠缠的转移，使其推理轨迹难以检查或干预。我们提出了LSTR（潜在稀疏转码器推理），该框架将稀疏转码器从事后诊断工具转变为潜在推理过程中可循环内、可干预的转移组件。在每个潜在步骤中，潜在转移转码器（LTT）将线性跳跃路径与Top-k稀疏创新路径相结合，暴露出一小组活跃的稀疏特征。在匹配的压缩设置下，LSTR为稠密潜在推理提供了一种机制上可检查的替代方案。在GSM8K-Aug数据集上，仅消融少数最活跃的稀疏特征就会使准确率下降高达16.5%，而类似的干预对稠密潜在推理的影响则要小得多……（摘要原文在此处截断）

    arXiv:2602.01695v2 Announce Type: replace  Abstract: Latent reasoning reduces the token-generation cost of chain-of-thought reasoning by replacing explicit intermediate tokens with continuous latent transitions. However, existing latent reasoning methods usually rely on dense and entangled transitions, making their reasoning trajectories difficult to inspect or intervene on. We introduce LSTR (Latent Sparse Transcoder Reasoning), a framework that turns sparse transcoders from post-hoc diagnostic tools into in-loop, intervenable transition components for latent reasoning. At each latent step, a Latent Transition Transcoder (LTT) combines a linear skip path with a Top-k sparse innovation path, exposing a small set of active sparse features. Under matched compression settings, LSTR offers a mechanistically inspectable alternative to dense latent reasoning. On GSM8K-Aug, ablating only a few top-active sparse features reduces accuracy by up to 16.5%, whereas analogous interventions have muc
    
[^324]: 迷失于空间？视觉语言模型懂得空间关系，却在跨视角间失效

    Lost in Space? VLMs Know Spatial Relations but Lose Them Across Views

    [https://arxiv.org/abs/2601.22228](https://arxiv.org/abs/2601.22228)

    该论文构建了基于真实RGB-D序列的跨视角相机运动推断基准VRRPI-Bench及诊断工具VRRPI-Diag，揭示现有视觉语言模型在跨视角空间理解上普遍处于或低于随机水平，即使最强的GPT-5也仅达0.66 Macro-F1，且空间微调无法弥补该缺陷。

    

    视觉语言模型（VLM）能够识别单张图像中的空间关系，但空间理解并不止步于静态快照：当观察者移动时，即使场景本身未变，物体也会发生位移和朝向变化。VLM能否以粗粒度的自然语言（而非连续位姿）推断出相机在两个有序视角之间的运动方式？我们提出了VRRPI-Bench，一个基于位姿的基准，包含来自真实RGB-D序列的1,513对有序图像，这些序列沿物体中心路径采集，将平移与偏航耦合于受控的视点变化之中；同时提出VRRPI-Diag，通过隔离单一的旋转或平移因子来定位模型失败之处。在对15个VLM的评测中，大多数模型的表现处于或低于随机水平，其中最强的GPT-5也仅达到0.66的Macro-F1。性能在模型规模和单图空间能力上呈非单调变化，且空间微调也无法弥合这一差距。当视角交换时，模型的预测往往无法正确反转。

    arXiv:2601.22228v3 Announce Type: replace-cross  Abstract: Vision-language models (VLMs) can name spatial relations in a single image, but spatial understanding does not end with a static snapshot: as the observer moves, objects shift and reorient even though the scene is unchanged. Can VLMs infer how a camera moved between two ordered views in coarse natural language rather than continuous pose? We introduce VRRPI-Bench, a pose-grounded benchmark of $1{,}513$ ordered image pairs from real RGB-D sequences following object-centric paths that couple translation with yaw across controlled viewpoint changes, and VRRPI-Diag, which isolates a single rotation or translation factor to locate failures. Across $15$ VLMs, most perform at or below chance, and the strongest, GPT-5, reaches only $0.66$ Macro-F1. Performance is non-monotonic in scale and single-image spatial ability, and spatial fine-tuning does not close the gap. Predictions often fail to invert when views are swapped, and controlle
    
[^325]: 关于GPT-5.2、Gemini 3 Pro、Qwen3-VL、Grok 4.1 Fast、Nano Banana Pro和Seedream 4.5的安全报告

    A Safety Report on GPT-5.2, Gemini 3 Pro, Qwen3-VL, Grok 4.1 Fast, Nano Banana Pro, and Seedream 4.5

    [https://arxiv.org/abs/2601.10527](https://arxiv.org/abs/2601.10527)

    该报告对六个前沿AI模型在语言、视觉语言和图像生成三个维度上进行了统一协议下的综合安全评估，揭示了高度不均衡的安全格局，其中GPT-5.2的安全表现最为强劲且均衡。

    

    大语言模型（LLM）和多模态大语言模型（MLLM）的快速发展在语言和视觉领域的推理、感知和生成能力方面带来了重大提升，然而这些进步是否转化为相应的安全性能提升仍不清楚，部分原因是目前的评估较为碎片化，只关注孤立的模态或威胁模型。在本报告中，我们对六个前沿模型——GPT-5.2、Gemini 3 Pro、Qwen3-VL、Grok 4.1 Fast、Nano Banana Pro和Seedream 4.5——进行了综合安全评估，采用统一协议对每个模型在语言、视觉-语言和图像生成方面进行评估，该协议结合了基准测试、对抗攻击、多语言和合规性评估。通过将结果汇总为安全排行榜和模型画像，我们揭示了一个高度不均衡的安全格局：虽然GPT-5.2表现出持续强劲且均衡的性能，但其他模型在基准测试等方面表现出明显的权衡取舍。

    arXiv:2601.10527v3 Announce Type: replace  Abstract: The rapid evolution of Large Language Models (LLMs) and Multimodal Large Language Models (MLLMs) has driven major gains in reasoning, perception, and generation across language and vision, yet whether these advances translate into comparable improvements in safety remains unclear, partly due to fragmented evaluations that focus on isolated modalities or threat models. In this report, we present an integrated safety evaluation of six frontier models--GPT-5.2, Gemini 3 Pro, Qwen3-VL, Grok 4.1 Fast, Nano Banana Pro, and Seedream 4.5--assessing each across language, vision-language, and image generation using a unified protocol that combines benchmark, adversarial, multilingual, and compliance evaluations. By aggregating results into safety leaderboards and model profiles, we reveal a highly uneven safety landscape: while GPT-5.2 demonstrates consistently strong and balanced performance, other models exhibit clear trade-offs across bench
    
[^326]: 面向图上少样本可迁移群体异常检测的研究

    Towards Few-shot Transferable Group Anomaly Detection on Graphs

    [https://arxiv.org/abs/2601.10193](https://arxiv.org/abs/2601.10193)

    提出TGD4GA——一种通过群体感知对比学习预训练的可迁移群体异常图检测器，克服了个体成员看似正常而群体行为异常的检测难题，实现少样本跨网络泛化的群体异常检测。

    

    群体异常检测在许多网络应用中至关重要，但由于异常模式的多样性和领域特定性，该任务仍然充满挑战。现有方法通常只关注特定的模式或任务，这限制了它们向跨网络中未见过的异常群体进行泛化的能力。尽管近期的研究已探索了个体节点层面的可迁移异常检测，但这些方法无法直接扩展到群体异常检测，因为群体异常代表的是集体行为，其中单个成员可能看起来是正常的。为了弥合这一差距，我们提出了一种可迁移的群体异常图检测器（TGD4GA），该检测器通过群体感知对比学习进行预训练，以捕获可迁移的群体结构和集体行为模式。具体而言，我们引入了一种基于偏差的群体构建策略来识别候选异常群体，并采用双层对比目标……

    arXiv:2601.10193v2 Announce Type: replace  Abstract: Group anomaly detection is critical in many network applications, yet it remains challenging due to the diversity and domain-specificity of anomaly patterns. Existing approaches typically focus on particular patterns or tasks, limiting their ability to generalize to unseen anomalous groups across networks. Although recent studies have explored transferable anomaly detection at the individual node level, these methods cannot be directly extended to group anomaly detection, as group anomalies represent collective behaviors where individual member may appear normal. To bridge this gap, we propose a Transferable Graph Detector for Group Anomaly (TGD4GA), which is pretrained through group-aware contrastive learning to capture transferable group structures and collective behavioral patterns. Specifically, we introduce a deviation-based group construction strategy to identify candidate anomalous groups and employ dual-level contrastive obje
    
[^327]: 自信的幻觉？通过邻域一致性诊断大语言模型的真实性

    Illusions of Confidence? Diagnosing LLM Truthfulness via Neighborhood Consistency

    [https://arxiv.org/abs/2601.05905](https://arxiv.org/abs/2601.05905)

    该论文提出邻域一致性信念（NCB）这一结构化的信念鲁棒性度量，揭示出即使自洽性完美的大模型回答也会在轻微上下文干扰下崩溃，并据此提出了结构感知训练（SAT）来增强模型在扰动下的真实性。

    

    随着大语言模型（LLM）越来越多地被部署到现实场景中，仅凭正确性已经不足够。可靠的部署需要在上下文扰动下保持真实的信念。现有评估主要依赖诸如自洽性之类的逐点置信度，这可能掩盖脆弱的信念。我们证明，即使是那些以完美自洽性回答的事实，在轻微的上下文干扰下也会迅速崩溃。为填补这一空白，我们提出了邻域一致性信念，这是一种信念鲁棒性的结构化度量，用于评估响应在概念邻域内的一致性。为验证NCB的有效性，我们引入了一种新的认知压力测试协议，用于探测输出在上下文干扰下的稳定性。在多个大语言模型上的实验表明，高NCB数据的性能相对更能抵抗干扰。最后，我们提出了结构感知训练

    arXiv:2601.05905v3 Announce Type: replace-cross  Abstract: As Large Language Models (LLMs) are increasingly deployed in real-world settings, correctness alone is insufficient. Reliable deployment requires maintaining truthful beliefs under contextual perturbations. Existing evaluations largely rely on point-wise confidence like Self-Consistency, which can mask brittle belief. We show that even facts answered with perfect self-consistency can rapidly collapse under mild contextual interference. To address this gap, we propose Neighbor-Consistency Belief (NCB), a structural measure of belief robustness that evaluates response coherence across a conceptual neighborhood. To validate the efficiency of NCB, we introduce a new cognitive stress-testing protocol that probes outputs stability under contextual interference. Experiments across multiple LLMs show that the performance of high-NCB data is relatively more resistant to interference. Finally, we present Structure-Aware Training (SAT), w
    
[^328]: 基于因果不变性与反事实学习驱动的合作博弈多标签分类方法

    Causal Invariance and Counterfactual Learning Driven Cooperative Game for Multi-Label Classification

    [https://arxiv.org/abs/2512.00812](https://arxiv.org/abs/2512.00812)

    该论文提出因果合作博弈（CCG）框架，将多标签分类建模为多玩家合作博弈，融合神经结构方程模型的显式因果发现、反事实好奇心奖励与因果不变性损失，显著提升了稀有标签预测性能和整体鲁棒性。

    

    多标签分类（MLC）仍然容易受到标签不平衡、伪相关和分布偏移的影响，这些挑战对稀有标签预测尤为不利。为了解决这些局限性，我们提出了因果合作博弈（CCG）框架，该框架将多标签分类概念化为一种多玩家合作交互。CCG将基于神经结构方程模型的显式因果发现与反事实好奇心奖励统一起来，以驱动鲁棒的特征学习。此外，它引入了因果不变性损失以确保在多样化环境中的泛化能力，并辅以针对稀有标签的专门增强策略。大量的基准测试表明，CCG在稀有标签预测和整体鲁棒性方面均显著优于强大的基线方法。通过严格的消融研究和定性分析，我们验证了各组件的有效性和可解释性。

    arXiv:2512.00812v2 Announce Type: replace-cross  Abstract: Multi-label classification (MLC) remains vulnerable to label imbalance, spurious correlations, and distribution shifts, challenges that are particularly detrimental to rare label prediction. To address these limitations, we introduce the Causal Cooperative Game (CCG) framework, which conceptualizes MLC as a cooperative multi-player interaction. CCG unifies explicit causal discovery via Neural Structural Equation Models with a counterfactual curiosity reward to drive robust feature learning. Furthermore, it incorporates a causal invariance loss to ensure generalization across diverse environments, complemented by a specialized enhancement strategy for rare labels. Extensive benchmarking demonstrates that CCG substantially outperforms strong baselines in both rare label prediction and overall robustness. Through rigorous ablation studies and qualitative analysis, we validate the efficacy and interpretability of our components, un
    
[^329]: 基于双向储备池计算的手语识别

    Sign Language Recognition using Bidirectional Reservoir Computing

    [https://arxiv.org/abs/2512.00777](https://arxiv.org/abs/2512.00777)

    提出了一种结合MediaPipe和基于回声状态网络的双向储备池计算架构的高效手语识别系统，在低计算资源消耗下于WLASL数据集上取得了具有竞争力的识别准确率。

    

    手语识别（SLR）能够促进聋人与听力正常人群之间的交流。深度学习被广泛用于开发基于手语识别的系统；然而，其计算量大且需要大量计算资源，因此不适用于资源受限的设备。为解决这一问题，我们提出了一种高效的手语识别系统，该系统结合MediaPipe和基于回声状态网络（ESN）的双向储备池计算（BRC）架构。MediaPipe提取手部关节坐标，作为基于ESN的BRC架构的输入。BRC在正向和反向两个方向上处理这些特征，高效地捕捉时间依赖性。将BRC产生的状态拼接起来，形成用于分类的鲁棒表示。我们在词汇级美国手语（WLASL）视频数据集上评估了该方法，取得了具有竞争力的57.71%准确率，且……

    arXiv:2512.00777v1 Announce Type: cross  Abstract: Sign language recognition (SLR) facilitates communication between deaf and hearing individuals. Deep learning is widely used to develop SLR-based systems; however, it is computationally intensive and requires substantial computational resources, making it unsuitable for resource-constrained devices. To address this, we propose an efficient sign language recognition system using MediaPipe and an echo state network (ESN)-based bidirectional reservoir computing (BRC) architecture. MediaPipe extracts hand joint coordinates, which serve as inputs to the ESN-based BRC architecture. The BRC processes these features in both forward and backward directions, efficiently capturing temporal dependencies. The resulting states of BRC are concatenated to form a robust representation for classification. We evaluated our method on the Word-Level American Sign Language (WLASL) video dataset, achieving a competitive accuracy of 57.71% and a significantly
    
[^330]: 基于分布鲁棒强化学习的抗扰动自主导航

    Perturbation-Resilient Autonomous Navigation with Distributionally Robust Reinforcement Learning

    [https://arxiv.org/abs/2512.00030](https://arxiv.org/abs/2512.00030)

    本文提出DRIQN方法，将分布鲁棒优化与隐式分位数网络相结合，并通过经验回放缓冲区中的显式异构噪声子组建模，优化无人水面艇在最坏情况下的导航性能，从而增强其对异方差观测噪声的抗扰动能力。

    

    无人水面艇（USV）在面对未知且复杂的海洋环境时，其鲁棒性至关重要，尤其是当异方差观测噪声对基于传感器的导航任务构成重大挑战时。近年来，分布式强化学习在一些无需先验环境信息的挑战性自主导航任务中展现出良好的效果。然而，这些方法忽略了噪声模式随环境条件变化而不同的情况，这阻碍了安全导航并干扰了价值函数的学习。为解决这一问题，我们提出DRIQN方法，将分布鲁棒优化（DRO）与隐式分位数网络相结合，以在自然环境条件下优化最坏情况下的性能。通过在经验回放缓冲区中进行显式子组建模，DRIQN能够融合异构噪声源以及目标鲁棒性关键场景。

    arXiv:2512.00030v2 Announce Type: replace-cross  Abstract: The robustness of Unmanned Surface Vehicles (USV) is crucial when facing unknown and complex marine environments, especially when heteroscedastic observational noise poses significant challenges to sensor-based navigation tasks. Recently, Distributional Reinforcement Learning (DistRL) has shown promising results in some challenging autonomous navigation tasks without prior environmental information. However, these methods overlook situations where noise patterns vary across different environmental conditions, hindering safe navigation and disrupting the learning of value functions. To address the problem, we propose DRIQN to integrate Distributionally Robust Optimization (DRO) with implicit quantile networks to optimize worst-case performance under natural environmental conditions. Leveraging explicit subgroup modeling in the replay buffer, DRIQN incorporates heterogeneous noise sources and target robustness-critical scenarios.
    
[^331]: 快速动力学相似性分析

    Fast dynamical similarity analysis

    [https://arxiv.org/abs/2511.22828](https://arxiv.org/abs/2511.22828)

    提出快速动力学相似性分析（fastDSA），结合几何相似性方法的可扩展性与动力学相似性方法的保真度，实现高效且准确的非线性动力系统比较。

    

    为了理解非线性动力系统如何处理信息，在多种生物与人工系统之间、并在大规模上比较其背后的动力学是至关重要的。然而，现有方法面临一个根本性的权衡：几何相似性方法能够高效扩展，但无法直接捕捉支配性动力学；而动力学相似性方法对动力学的刻画更为忠实，但在大规模应用时往往计算代价过高。本文提出了快速动力学相似性分析（fastDSA），它兼得两者之长：这是一种计算高效且准确的距离度量，将几何相似性方法的可扩展性与动力学相似性方法的保真度结合在一起。fastDSA 构建于随机矩阵理论、非线性优化和 Koopman 算子理论等现代计算方法之上。在多个系统上的实验表明，fastDSA 具有极高的效率。

    arXiv:2511.22828v3 Announce Type: replace  Abstract: To understand how nonlinear dynamical systems process information, it is essential to compare their underlying dynamics across diverse biological and artificial systems and at large scales. Existing approaches, however, face a fundamental trade-off: geometric similarity methods scale efficiently but do not directly capture governing dynamics, whereas dynamical-similarity methods are more faithful to those dynamics but are often computationally prohibitive at scale. Here, we introduce fast dynamical similarity analysis (fastDSA), which brings the best of both worlds: a computationally efficient and accurate distance metric that combines the scalability of geometric similarity methods with the fidelity of dynamical-similarity approaches. fastDSA is built on modern computational methods from random matrix theory, nonlinear optimization, and Koopman operator theory. Across multiple systems, we demonstrate that fastDSA is highly efficient
    
[^332]: 面向低资源语言的大语言模型鲁棒多语言自适应研究

    Toward Robust Multilingual Adaptation of LLMs for Low-Resource Languages

    [https://arxiv.org/abs/2510.14466](https://arxiv.org/abs/2510.14466)

    提出了LiRA即插即用框架，通过Arca锚定表示组合架构和LaSR语言耦合语义推理器两个组件，仅需轻量级微调即可增强大语言模型在低资源语言上的表示稳定性与跨语言理解、检索和推理能力。

    

    大语言模型（LLM）在低资源语言上的表现仍然不佳，主要原因在于训练数据有限、翻译噪声以及不稳定的跨语言对齐。为应对这些挑战，我们提出了LiRA（面向大语言模型的语言鲁棒锚定）——一个即插即用的框架，只需在现有预训练骨干模型之上进行轻量级微调。LiRA通过结合两个关键组件来联合优化表示稳定性与跨语言语义一致性：Arca（锚定表示组合架构），通过基于锚点的对齐和协同编码，将低资源语言的输入对齐到共享的英语语义空间；以及LaSR（语言耦合语义推理器），一个轻量级、语言感知的输出头，通过一致性正则化实现统一的跨语言理解、检索与推理。我们在理论上证明，在受控的锚定误差和翻译噪声条件下……（原文摘要在此处被截断）

    arXiv:2510.14466v4 Announce Type: replace-cross  Abstract: Large language models (LLMs) continue to struggle with low-resource languages, primarily due to limited training data, translation noise, and unstable cross-lingual alignment. To address these challenges, we propose LiRA (Linguistic Robust Anchoring for LLMs)-a plug-and-play framework that requires only lightweight fine-tuning on top of existing pretrained backbones. LiRA jointly optimizes representation stability and cross-lingual semantic consistency by combining two key components: Arca (Anchored Representation Composition Architecture), which aligns low-resource inputs to a shared English semantic space through anchor-based alignment and collaborative encoding; and LaSR (Language-coupled Semantic Reasoner), a lightweight, language-aware head that enforces consistency regularization for unified cross-lingual understanding, retrieval, and reasoning. We theoretically show that under controlled anchoring error and translation-i
    
[^333]: 重新审视熵正则化：自适应系数释放其在LLM强化学习中的潜力

    Revisiting Entropy Regularization: Adaptive Coefficient Unlocks Its Potential for LLM Reinforcement Learning

    [https://arxiv.org/abs/2510.10959](https://arxiv.org/abs/2510.10959)

    本文提出自适应熵正则化框架，通过动态调整熵系数维持策略熵在适度范围内，有效解决了RLVR训练中的熵坍缩问题，释放了熵正则化在大语言模型强化学习中的真正潜力。

    

    推理能力已成为大语言模型（LLM）的一项关键能力，而可验证奖励强化学习（RLVR）已成为提升该能力的重要范式。然而，RLVR训练常常面临策略熵坍缩问题，即策略变得过度确定性，阻碍了探索并限制了推理性能。虽然熵正则化是一种常见的补救措施，但其有效性对固定系数高度敏感，使其在不同任务和模型上的表现不稳定。在本工作中，我们重新审视了RLVR中的熵正则化，并论证其潜力在很大程度上被低估了。我们的分析表明：（i）不同难度的任务需要不同的探索强度，（ii）平衡的探索可能需要将策略熵维持在低于其初始水平的适中范围内。因此，我们提出了自适应熵正则化——一个动态调整的框架

    arXiv:2510.10959v4 Announce Type: replace-cross  Abstract: Reasoning ability has become a defining capability of Large Language Models (LLMs), with Reinforcement Learning with Verifiable Rewards (RLVR) emerging as a key paradigm to enhance it. However, RLVR training often suffers from policy entropy collapse, where the policy becomes overly deterministic, hindering exploration and limiting reasoning performance. While entropy regularization is a common remedy, its effectiveness is highly sensitive to the fixed coefficient, making it unstable across tasks and models. In this work, we revisit entropy regularization in RLVR and argue that its potential has been largely underestimated. Our analysis shows that (i) tasks of varying difficulty demand distinct exploration intensities, and (ii) balanced exploration may require the policy entropy to be maintained within a moderate range below its initial level. Therefore, we propose Adaptive Entropy Regularization (AER)--a framework that dynamic
    
[^334]: ContextVLA：具有摊销多帧上下文的视觉-语言-动作模型

    ContextVLA: Vision-Language-Action Model with Amortized Multi-Frame Context

    [https://arxiv.org/abs/2510.04246](https://arxiv.org/abs/2510.04246)

    ContextVLA利用VLM固有的时序理解能力，将多帧历史观测压缩为摊销的上下文表示，在规避高维视频输入计算开销的同时，稳健地提升了部分可观测机器人任务的表现。

    

    利用时序上下文对于在部分可观测的机器人任务中取得成功至关重要。然而，先前在行为克隆方面的研究表明，使用多帧观测时性能提升并不一致。在本文中，我们提出了ContextVLA，这是一种通过有效利用多帧观测来稳健提升机器人任务性能的策略模型。我们的方法源于一个关键观察：视觉-语言-动作模型（VLA），即建立在视觉-语言模型（VLM）之上的策略模型，能够更有效地利用多帧观测进行动作生成。这表明VLM固有的时序理解能力使其能够从多帧观测中提取更有意义的上下文。然而，视频输入的高维度带来了显著的计算开销，使得VLA的训练和推理效率低下。为解决这一问题，ContextVLA将过去的观测压缩（为摊销的上下文形式）……

    arXiv:2510.04246v2 Announce Type: replace-cross  Abstract: Leveraging temporal context is crucial for success in partially observable robotic tasks. However, prior work in behavior cloning has demonstrated inconsistent performance gains when using multi-frame observations. In this paper, we introduce ContextVLA, a policy model that robustly improves robotic task performance by effectively leveraging multi-frame observations. Our approach is motivated by the key observation that Vision-Language-Action models (VLA), i.e., policy models built upon a Vision-Language Model (VLM), more effectively utilize multi-frame observations for action generation. This suggests that VLMs' inherent temporal understanding capability enables them to extract more meaningful context from multi-frame observations. However, the high dimensionality of video inputs introduces significant computational overhead, making VLA training and inference inefficient. To address this, ContextVLA compresses past observation
    
[^335]: OceanGym：面向水下具身智能体的基准测试环境

    OceanGym: A Benchmark Environment for Underwater Embodied Agents

    [https://arxiv.org/abs/2509.26536](https://arxiv.org/abs/2509.26536)

    OceanGym是首个面向水下具身智能体的综合性基准环境，涵盖八个真实任务领域和基于多模态大语言模型的统一智能体框架，实验揭示当前最先进的智能体与人类专家之间仍存在显著差距。

    

    我们提出了OceanGym，这是首个面向海洋水下具身智能体的综合性基准测试环境，旨在推动人工智能在最苛刻的真实环境之一中的发展。与陆地或空中领域不同，水下环境带来了极端的感知与决策挑战，包括低能见度和动态洋流，使得智能体的有效部署异常困难。OceanGym涵盖八个真实的任务领域，以及一个由多模态大语言模型（MLLM）驱动的统一智能体框架，该框架集成了感知、记忆和序列决策能力。智能体需要理解光学和声呐数据，自主探索复杂环境，并在这些恶劣条件下完成长程目标。大量实验表明，最先进的MLLM驱动智能体与人类专家之间存在显著差距，凸显了感知、规划等能力方面持续存在的困难。

    arXiv:2509.26536v3 Announce Type: replace  Abstract: We introduce OceanGym, the first comprehensive benchmark for ocean underwater embodied agents, designed to advance AI in one of the most demanding real-world environments. Unlike terrestrial or aerial domains, underwater settings present extreme perceptual and decision-making challenges, including low visibility, dynamic ocean currents, making effective agent deployment exceptionally difficult. OceanGym encompasses eight realistic task domains and a unified agent framework driven by Multi-modal Large Language Models (MLLMs), which integrates perception, memory, and sequential decision-making. Agents are required to comprehend optical and sonar data, autonomously explore complex environments, and accomplish long-horizon objectives under these harsh conditions. Extensive experiments reveal substantial gaps between state-of-the-art MLLM-driven agents and human experts, highlighting the persistent difficulty of perception, planning, and 
    
[^336]: 基于深度强化学习的通信列车控制系统无线接入点部署智能优化

    Intelligent Optimization of Wireless Access Point Deployment for Communication-Based Train Control Systems Using Deep Reinforcement Learning

    [https://arxiv.org/abs/2509.24819](https://arxiv.org/abs/2509.24819)

    该论文提出了一种融合抛物线波动方程信道建模、条件生成对抗网络数据增强与决斗深度Q网络的深度强化学习框架，实现了CBTC系统隧道环境中无线接入点部署的智能优化。

    

    城市铁路系统越来越依赖于基于通信的列车控制（CBTC）系统，其中隧道内接入点（AP）的最优部署对于实现可靠的无线覆盖至关重要。传统方法（如基于经验模型的优化算法）受到过多测量需求和次优解的制约，而机器学习（ML）方法往往难以应对复杂的隧道环境。本文提出了一种由深度强化学习（DRL）驱动的框架，该框架集成了抛物线波动方程（PWE）信道建模、基于条件生成对抗网络（cGAN）的数据增强以及决斗深度Q网络，用于AP部署位置的优化。PWE方法为部分AP候选位置生成高保真度的路径损耗分布，随后由cGAN将其扩展为所有候选位置的高分辨率路径损耗图，从而显著减少了……

    arXiv:2509.24819v2 Announce Type: replace-cross  Abstract: Urban railway systems increasingly rely on communication based train control (CBTC) systems, where optimal deployment of access points (APs) in tunnels is critical for robust wireless coverage. Traditional methods, such as empirical model-based optimization algorithms, are hindered by excessive measurement requirements and suboptimal solutions, while machine learning (ML) approaches often struggle with complex tunnel environments. This paper proposes a deep reinforcement learning (DRL) driven framework that integrates parabolic wave equation (PWE) channel modeling, conditional generative adversarial network (cGAN) based data augmentation, and a dueling deep Q network (Dueling DQN) for AP placement optimization. The PWE method generates high-fidelity path loss distributions for a subset of AP positions, which are then expanded by the cGAN to create high resolution path loss maps for all candidate positions, significantly reducin
    
[^337]: 大语言模型智能体社会中的利他主义涌现

    The Emergence of Altruism in Large-Language-Model Agents Society

    [https://arxiv.org/abs/2509.22537](https://arxiv.org/abs/2509.22537)

    该研究通过谢林变体城市迁移模型构建社会困境，让200多个大语言模型智能体在利己与利他目标的冲突中交互，首次揭示了利他主义在大规模LLM智能体社会中的涌现机制，并识别出“适应性利己者”等不同社会倾向的智能体原型。

    

    利用大语言模型（LLM）进行社会模拟是计算社会科学的前沿领域，而理解这些智能体所体现的社会逻辑对这一尝试至关重要。然而，现有研究主要聚焦于小规模、任务导向博弈中的合作，忽视了利他主义（即为集体利益而牺牲自身利益）如何在大规模智能体社会中涌现。为填补这一空白，我们引入了一个谢林变体的城市迁移模型，该模型构建了一个社会困境，迫使200多个LLM智能体在利己（个人效用）与利他（系统效用）目标之间的明确冲突中进行抉择。我们的核心发现是LLM在社会倾向上存在根本性差异。我们识别出两种截然不同的原型：“适应性利己者”（Adaptive Egoists），它们默认优先考虑自身利益，但在社会规范设定的影响下，其利他行为会显著增加。

    arXiv:2509.22537v2 Announce Type: replace  Abstract: Leveraging Large Language Models (LLMs) for social simulation is a frontier in computational social science. Understanding the social logics these agents embody is critical to this attempt. However, existing research has primarily focused on cooperation in small-scale, task-oriented games, overlooking how altruism, which means sacrificing self-interest for collective benefit, emerges in large-scale agent societies. To address this gap, we introduce a Schelling-variant urban migration model that creates a social dilemma, compelling over 200 LLM agents to navigate an explicit conflict between egoistic (personal utility) and altruistic (system utility) goals. Our central finding is a fundamental difference in the social tendencies of LLMs. We identify two distinct archetypes: "Adaptive Egoists", which default to prioritizing self-interest but whose altruistic behaviors significantly increase under the influence of a social norm-setting 
    
[^338]: 基于对数障碍函数的马尔可夫决策问题近似线性规划解的分析

    Analysis of approximate linear programming solution to Markov decision problem with log barrier function

    [https://arxiv.org/abs/2509.19800](https://arxiv.org/abs/2509.19800)

    本文修正了基于对数障碍函数的折扣马尔可夫决策过程线性规划求解中的表述错误，并证明了对数障碍目标函数极小值的存在唯一性、值误差界、策略性能界以及梯度下降的几何收敛性。

    

    本文纠正了 Donghwan Lee、Hyukjun Yang 和 Bum Geun Park 在 ICLR 2026 论文《基于对数障碍函数的马尔可夫决策问题近似线性规划解的分析》中控制线性规划表述的一个错误。作者认为该错误并不损害论文的核心思想和主要贡献。他们在保留核心对数障碍方法的同时，修正了该表述并修订了相关分析。本文研究了以 V 为唯一决策变量的标准折扣 MDP 线性规划的对数障碍目标函数，证明了其极小值点的存在性与唯一性、与障碍系数成比例的值误差上下界、策略性能界，以及固定系数下可行确定性梯度下降的几何收敛性。当系数趋于零时，极限逼近最优值。在完成 V 学习后，Q 可以从样本中单独预测。

    arXiv:2509.19800v4 Announce Type: replace  Abstract: This paper corrects an error in the control LP formulation presented by Donghwan Lee, Hyukjun Yang, and Bum Geun Park in "Analysis of Approximate Linear Programming Solution to Markov Decision Problem with Log Barrier Function," ICLR 2026. We believe that this error does not undermine the paper's central idea or main contributions. We correct the formulation and revise the associated analysis while retaining the central log-barrier approach.   We study a log-barrier objective for the standard discounted-MDP linear program with V as its only decision variable. We prove existence and uniqueness of its minimizer, upper and lower value-error bounds proportional to the barrier coefficient, policy-performance bounds, and geometric convergence of feasible deterministic gradient descent for a fixed coefficient. The limit approaches the optimal value as the coefficient tends to zero. After V learning, Q can be predicted separately from sample
    
[^339]: 探索遥感领域中高效开放词汇分割

    Exploring Efficient Open-Vocabulary Segmentation in the Remote Sensing

    [https://arxiv.org/abs/2509.12040](https://arxiv.org/abs/2509.12040)

    本文建立了首个统一的遥感开放词汇分割基准，并提出了一个集成旋转不变特征提取的专用框架，以有效解决遥感图像与自然图像之间的领域差距问题。

    

    摘要：开放词汇遥感图像分割（OVRSIS）是一项将开放词汇分割（OVS）适应于遥感（RS）领域的新兴任务，但由于缺乏统一的评估基准以及自然图像与遥感图像之间的领域差距，该任务仍未得到充分探索。为弥合这些差距，我们首先基于广泛使用的遥感分割数据集建立了一个标准化的OVRSIS基准（\textbf{OVRSISBench}），使不同方法之间的评估具有一致性。利用该基准，我们全面评估了几种代表性的OVS/OVRSIS模型，并揭示了它们直接应用于遥感场景时的局限性。基于这些见解，我们提出了\textbf{RSKT-Seg}，一种专为遥感定制的新型开放词汇分割框架。RSKT-Seg集成了三个关键组件：（1）一个多方向成本图聚合（RS-CMA）模块，通过计算v来捕获旋转不变视觉线索。

    arXiv:2509.12040v3 Announce Type: replace-cross  Abstract: Open-Vocabulary Remote Sensing Image Segmentation (OVRSIS), an emerging task that adapts Open-Vocabulary Segmentation (OVS) to the remote sensing (RS) domain, remains underexplored due to the absence of a unified evaluation benchmark and the domain gap between natural and RS images. To bridge these gaps, we first establish a standardized OVRSIS benchmark (\textbf{OVRSISBench}) based on widely-used RS segmentation datasets, enabling consistent evaluation across methods. Using this benchmark, we comprehensively evaluate several representative OVS/OVRSIS models and reveal their limitations when directly applied to remote sensing scenarios. Building on these insights, we propose \textbf{RSKT-Seg}, a novel open-vocabulary segmentation framework tailored for remote sensing. RSKT-Seg integrates three key components: (1) a Multi-Directional Cost Map Aggregation (RS-CMA) module that captures rotation-invariant visual cues by computing v
    
[^340]: 对话DNA：人类与AI对话的视觉语言与交互式图集

    Conversational DNA: A Visual Language and Interactive Atlas of Human and AI Dialogue

    [https://arxiv.org/abs/2508.07520](https://arxiv.org/abs/2508.07520)

    本文提出“对话DNA”，一种通过说话者链、话步标记和有向配对来可视化人类与AI对话结构的视觉语言与交互式图集，其引入的目标对应关系使对话结构检索的precision@5从58.8%显著提升至77.2%。

    

    当对话参与者彼此交叉说话时，是什么让对话保持完整？主题图谱提供了一种视角，但贡献之间的关系仍难以检视。我们提出了对话DNA（Conversational DNA），一种用于探索人类与AI对话的视觉语言和交互式图集。说话者链保留参与信息，交流基础标记话步，有向配对将回应连接到其目标。可调节的螺旋几何结构使说话者切换、回应距离和贡献长度清晰可见。在包含157万条源记录的八个语料库中，该图集映射了151,489个已索引的对话片段，并将群组比较与源转录文本、局部结构对齐以及记录的备选回复相连接。在189个留出的Molweni模式查询中，添加目标对应关系使精确标注结构的precision@5从58.8%提升至77.2%。案例解读展示了交错的参与模式。

    arXiv:2508.07520v2 Announce Type: replace-cross  Abstract: What makes a conversation hold together when its participants speak across one another? Topic maps offer one view, but they leave the relationships between contributions difficult to inspect. We present Conversational DNA, a visual language and interactive atlas for exploring human and AI dialogue. Speaker strands preserve participation, communicative bases mark moves, and directed pairings connect responses to their targets. Adjustable helix geometry makes speaker switching, response distance, and contribution length visible. Across eight corpora containing 1.57 million source records, the atlas maps 151,489 indexed episodes and connects cohort comparison to source transcripts, local structural alignment, and recorded reply alternatives. On 189 held-out Molweni motif queries, adding target correspondence improves precision@5 from 58.8% to 77.2% for exact annotated structure. Case readings illustrate interleaved participation, 
    
[^341]: 针对语言现象诊断的自然语言理解基准测试综述：为什么不标准化诊断基准？

    Survey of NLU Benchmarks Diagnosing Linguistic Phenomena: Why not Standardize Diagnostics Benchmarks?

    [https://arxiv.org/abs/2507.20419](https://arxiv.org/abs/2507.20419)

    本文全面综述了英语、阿拉伯语和多语言NLU基准测试中的诊断数据集及其覆盖的语言现象，比较了各基准测试的优势与局限，并呼吁对诊断基准进行标准化。

    

    自然语言理解（NLU）是自然语言处理（NLP）中的一项基础任务。近年来，对NLU能力的评估已成为一个热门研究话题，吸引了众多研究者，催生了大量基准测试的开发。这些基准测试包含各种任务和数据集，旨在通过公开排行榜来评估预训练模型的表现。值得注意的是，其中一些基准测试包含专门设计的诊断数据集，用于跨广泛语言现象的调查研究与细粒度错误分析。本综述全面回顾了现有的英语、阿拉伯语和多语言NLU基准测试，特别关注其诊断数据集及所涵盖的语言现象。我们对这些基准测试进行了详细的比较和分析，突出了它们在评估NLU任务和提供深入错误分析方面的优势与局限性。

    arXiv:2507.20419v2 Announce Type: replace-cross  Abstract: Natural Language Understanding (NLU) is a basic task in Natural Language Processing (NLP). The evaluation of NLU capabilities has become a trending research topic that attracts researchers in the last few years, resulting in the development of numerous benchmarks. These benchmarks include various tasks and datasets in order to evaluate the results of pretrained models via public leaderboards. Notably, several benchmarks contain diagnostics datasets designed for investigation and fine-grained error analysis across a wide range of linguistic phenomena. This survey provides a comprehensive review of available English, Arabic, and Multilingual NLU benchmarks, with a particular emphasis on their diagnostics datasets and the linguistic phenomena they covered. We present a detailed comparison and analysis of these benchmarks, highlighting their strengths and limitations in evaluating NLU tasks and providing in-depth error analysis. Wh
    
[^342]: 当几何与语言匹敌：对InstructNav在ObjectNav任务上的受控再评估

    When Geometry Matches Language: A Controlled Re-evaluation of InstructNav for ObjectNav

    [https://arxiv.org/abs/2507.20021](https://arxiv.org/abs/2507.20021)

    该论文通过受控再评估发现，仅使用前沿几何的简单探索方法（FPE）在ObjectNav任务上即可媲美完整的InstructNav LLM/VLM流程，且无需API成本、运行更快，表明复杂语言模型栈在该任务上并不存在一致的总体优势。

    

    arXiv:2507.20021v4 公告类型： replace-cross 摘要：我们对InstructNav流程在ObjectNav任务上进行了受控再评估，使用匹配的语义感知来隔离语言条件化的前沿选择与规划所带来的贡献。我们引入了两个刻意保持简单的诊断性变体：FPE（利用前沿几何进行探索）和SHF（在前沿选择基础上加入LLM投票）。在真值语义条件下，FPE的表现与我们复现的InstructNav-GT-4.1相当，同时消除了API成本并缩短了运行时间。在开放词汇感知条件下，这些方法同样保持大致的竞争力，在不同数据集和指标上没有一致的胜出者。在两种感知设置下，我们均未观察到完整的LLM/VLM技术栈相对于远为简单的对照方法存在一致的总体优势。SHF在整体上并未持续优于FPE，尽管类别级和场景级的结果揭示了语义投票在部分特定情况下是……

    arXiv:2507.20021v4 Announce Type: replace-cross  Abstract: We conduct a controlled re-evaluation of the InstructNav pipeline on ObjectNav, using matched semantic perception to isolate the contribution of language-conditioned frontier selection and planning. We introduce two deliberately simple diagnostic variants: FPE, which uses frontier geometry for exploration, and SHF, which augments frontier selection with LLM votes. Under ground-truth semantics, FPE performs comparably to our InstructNav-GT-4.1 reproduction while eliminating API cost and reducing runtime. Under open-vocabulary perception, the methods likewise remain broadly competitive, with no consistent winner across datasets and metrics. Across both perception settings, we do not observe a consistent aggregate advantage from the full LLM/VLM stack over substantially simpler controls. SHF does not consistently improve over FPE overall, although category- and scene-level results reveal selected cases in which semantic voting is 
    
[^343]: 聚合偏好下考虑用户流失的推荐规划

    Churn-Aware Recommendation Planning under Aggregated Preferences

    [https://arxiv.org/abs/2507.04513](https://arxiv.org/abs/2507.04513)

    该论文针对仅能获取群体级偏好数据、且用户可能随时流失的隐私受限推荐场景，提出Rec-APC模型，证明了最优策略在有限时间内收敛为纯利用，并设计分支定界算法高效求解。

    

    我们研究一类序列决策问题，其动机源于近期监管和技术变革对推荐系统（RS）访问个体用户数据的限制，使得系统只能获得群体层面的偏好信息。这种隐私感知的设定给不确定性下的规划带来了根本性挑战：有效的个性化需要通过探索来推断用户偏好，但令人不满意的推荐可能导致用户立即流失。为解决这一问题，我们提出了Rec-APC模型，其中一个匿名用户从已知的潜在用户类型（如用户画像或聚类）先验分布中抽取，决策者依次选择要推荐的物品。反馈是二元的——正面反馈通过贝叶斯更新来修正后验分布，而负面反馈则导致会话终止。我们证明最优策略会在有限时间内收敛到纯利用，并提出一种分支定界算法来高效求解该问题。

    arXiv:2507.04513v2 Announce Type: replace  Abstract: We study a sequential decision-making problem motivated by recent regulatory and technological shifts that limit access to individual user data in recommender systems (RSs), leaving only population-level preference information. This privacy-aware setting poses fundamental challenges in planning under uncertainty: Effective personalization requires exploration to infer user preferences, yet unsatisfactory recommendations risk immediate user churn. To address this, we introduce the Rec-APC model, in which an anonymous user is drawn from a known prior over latent user types (e.g., personas or clusters), and the decision-maker sequentially selects items to recommend. Feedback is binary -- positive responses refine the posterior via Bayesian updates, while negative responses result in the termination of the session.   We prove that optimal policies converge to pure exploitation in finite time and propose a branch-and-bound algorithm to ef
    
[^344]: ZINA：多模态细粒度幻觉检测与编辑

    ZINA: Multimodal Fine-grained Hallucination Detection and Editing

    [https://arxiv.org/abs/2506.13130](https://arxiv.org/abs/2506.13130)

    该论文提出了多模态细粒度幻觉检测与编辑的新任务及ZINA方法，能够细粒度识别多模态大语言模型的幻觉片段、将错误分为六类并给出修改建议，并构建了VisionHall数据集用于该任务的训练与评估。

    

    多模态大语言模型（MLLMs）经常产生幻觉，即输出偏离视觉内容。鉴于这些幻觉可能呈现多种形式，在细粒度层面检测幻觉对于全面的评估与分析至关重要。为此，我们提出了一个针对多模态大语言模型的多模态细粒度幻觉检测与编辑的新任务。此外，我们提出了ZINA这一新颖方法，它能够在细粒度层面识别幻觉片段，将其错误类型划分为六个类别，并提出适当的修改建议。为了训练和评估该任务的模型，我们构建了VisionHall数据集，其中包含来自十二个多模态大语言模型的6.9k条输出（由211名标注者人工标注），以及利用基于图的方法生成的2万条合成样本，该方法能够捕捉错误类型之间的依赖关系。我们证明了ZINA优于现有方法，包括GPT-4o和Llama-3.2。

    arXiv:2506.13130v3 Announce Type: replace-cross  Abstract: Multimodal Large Language Models (MLLMs) often generate hallucinations, where the output deviates from the visual content. Given that these hallucinations can take diverse forms, detecting hallucinations at a fine-grained level is essential for comprehensive evaluation and analysis. To this end, we propose a novel task of multimodal fine-grained hallucination detection and editing for MLLMs. Moreover, we propose ZINA, a novel method that identifies hallucinated spans at a fine-grained level, classifies their error types into six categories, and suggests appropriate refinements. To train and evaluate models for this task, we construct VisionHall, a dataset comprising 6.9k outputs from twelve MLLMs manually annotated by 211 annotators, and 20k synthetic samples generated using a graph-based method that captures dependencies among error types. We demonstrated that ZINA outperformed existing methods, including GPT-4o and Llama-3.2,
    
[^345]: 正则化作为老虎机与RLHF中的差分隐私机制

    Regularization as a Differential Privacy Mechanism in Bandits and RLHF

    [https://arxiv.org/abs/2505.18407](https://arxiv.org/abs/2505.18407)

    该论文证明在多臂老虎机、线性上下文老虎机和离线RLHF等决策问题中，对学习目标添加常见的正则化项即可使采样动作天然满足差分隐私，无需额外注入噪声，且不必然带来性能上的折损。

    

    正则化是机器学习中的一项重要技术，用于稳定训练、防止过拟合，并增强策略在不同环境间的泛化能力。在这项工作中，我们探索了正则化在另一个领域所能发挥的作用：实现差分隐私。我们研究了三种不同的决策问题：多臂老虎机、线性上下文老虎机以及离线设置下的人类反馈强化学习（RLHF）。我们证明，在学习目标中加入不同形式的正则化（这些正则化在老虎机和强化学习中都很常见），可以使从所得随机策略中采样的动作本身满足差分隐私，并给出了理论性能保证，表明通过正则化实现差分隐私并不一定需要以牺牲性能为代价。这为隐私保护提供了一条新途径，无需额外注入噪声，同时保留了内在的性能。

    arXiv:2505.18407v3 Announce Type: replace-cross  Abstract: Regularization is an essential technique in machine learning for stabilizing training, preventing overfitting, and enhancing policy generalization across environments. In this work, we explore the role that regularization can play in another area: achieving differential privacy. We study three different decision-making problems: multi-armed bandits, linear contextual bandits, and reinforcement learning from human feedback (RLHF) in offline settings. We show that adding different forms of regularization to the learning objective (all being common in bandits and RL) makes the action sampled from the resulting stochastic policy itself differentially private, and provide theoretical performance guarantees indicating DP through regularization does not necessarily come with a trade-off against performance. This offers a new route to privacy guarantees that does not require additional noise injection, while preserving the inherent per
    
[^346]: 面向动态文本属性图的大语言模型：全面评估与跨领域解决方案

    Large Language Models for Dynamic Text-Attributed Graphs: Comprehensive Evaluation and a Cross-Domain Solution

    [https://arxiv.org/abs/2503.03258](https://arxiv.org/abs/2503.03258)

    该论文首次将大语言模型应用于动态文本属性图的预测任务，通过结构感知的提示设计使无需微调的单个LLM性能可比肩全监督图神经网络，并针对领域与任务的多样性提出了跨领域解决方案。

    

    对动态文本属性图的演化进行建模对于真实世界的动态系统至关重要，其中预测任务尤为重要。尽管大语言模型（LLMs）已在静态图中展现出强大的泛化能力和出色的预测性能，但其作为预测器在动态文本属性图中的潜力在很大程度上仍未被探索。在这项工作中，我们开创性地将大语言模型应用于动态文本属性图上的预测任务，并进行了系统的基准测试以评估其能力。我们通过结构感知的提示设计解决了大语言模型在处理大规模历史数据时的上下文长度限制，这种方法使得单个无需微调的大语言模型能够取得与完全监督的图神经网络（GNNs）相当的性能。然而，我们也发现了一个重大挑战：领域和任务之间存在显著多样性，这阻碍了单个大语言模型成为通用解决方案。为解决这一问题，我们提出了Graph（摘要在此处截断）

    arXiv:2503.03258v2 Announce Type: replace-cross  Abstract: Modeling the evolution of dynamic text-attributed graphs (DyTAGs) is crucial for real-world dynamic systems, with predictive tasks being particularly important. While Large Language Models (LLMs) have shown strong generalizability and impressive predictive performance in static graphs, their potential as predictors in DyTAGs has remained largely unexplored. In this work, we pioneer using LLMs for predictive tasks on DyTAGs and conduct a systematic benchmarking to evaluate their capabilities. We address the context length limitations of LLMs when processing large-scale historical data via structure-aware prompt design, a method that enables a single LLM without tuning to perform comparably to fully-supervised Graph Neural Networks (GNNs). However, we also identify a major challenge: the significant diversity across domains and tasks, which hinders a single LLM from being a universal solution. To tackle this, we propose the Graph
    
[^347]: 基于提示驱动的持续图学习

    Prompt-Driven Continual Graph Learning

    [https://arxiv.org/abs/2502.06327](https://arxiv.org/abs/2502.06327)

    本文提出基于提示驱动的持续图学习框架PromptCGL，通过为每个任务学习独立提示并固定图神经网络模型，结合特征与拓扑双层次的层次化提示机制，自然地避免了灾难性遗忘，同时克服了记忆回放方法的可扩展性与隐私问题。

    

    持续图学习旨在使模型在不断演化的图数据上适应新任务的同时不遗忘先前的知识，目前正受到研究界的广泛关注。主流解决方案采用基于记忆回放的思想，即缓存早期任务中的代表性数据用于重新训练图模型。然而，这种策略在面对持续演化的图时存在可扩展性问题，并引发了数据隐私方面的担忧。受基于提示的学习范式的最新进展启发，本文提出了一种新颖的基于提示驱动的持续图学习框架，该框架为每个新到来的任务学习一个单独的提示，同时保持底层图神经网络模型固定。通过这种方式，PromptCGL 自然地避免了对先前任务知识的灾难性遗忘。更具体地说，我们提出了层次化提示机制，从特征和拓扑两个层面指导模型

    arXiv:2502.06327v2 Announce Type: replace-cross  Abstract: Continual Graph Learning (CGL), which aims to accommodate new tasks over evolving graph data without forgetting prior knowledge, is garnering significant research interest. Mainstream solutions adopt the memory replay-based idea, i.e., caching representative data from earlier tasks for retraining the graph model. However, this strategy struggles with scalability issues for constantly evolving graphs and raises concerns regarding data privacy. Inspired by recent advancements in the prompt-based learning paradigm, this paper introduces a novel prompt-driven continual graph learning (PromptCGL) framework, which learns a separate prompt for each incoming task and maintains the underlying graph neural network model fixed. In this way, PromptCGL naturally avoids catastrophic forgetting of knowledge from previous tasks. More specifically, we propose hierarchical prompting to instruct the model from both feature- and topology-level to 
    
[^348]: 预训练视觉模型的实用持续遗忘

    Practical Continual Forgetting for Pre-trained Vision Models

    [https://arxiv.org/abs/2501.09705](https://arxiv.org/abs/2501.09705)

    该论文提出组稀疏LoRA（GS-LoRA）方法，用于解决预训练视觉模型的持续遗忘问题，实现高效删除不需要的知识、最小化对保留知识的影响，并能应对训练样本稀缺的实际场景。

    

    出于隐私和安全方面的考虑，如今从预训练视觉模型中删除不需要信息的需求日益凸显。在现实场景中，删除请求会随时来自用户和模型所有者，且这些请求通常形成一个序列。因此，在这种设定下，需要从预训练模型中持续地移除选择性信息，同时保留其余部分。我们将该问题定义为持续遗忘，并识别出三个关键挑战：（一）对于不需要的知识，高效且有效的删除至关重要；（二）对于保留的知识，遗忘过程带来的影响应当尽可能小；（三）在现实场景中，遗忘过程中的训练样本可能稀缺或部分缺失。为解决这些问题，我们首先提出了组稀疏LoRA（GS-LoRA）方法。具体而言，针对挑战（一），我们引入低秩适应（LoRA）模块对特定部分进行微调……

    arXiv:2501.09705v3 Announce Type: replace-cross  Abstract: For privacy and security concerns, the need to erase unwanted information from pre-trained vision models is becoming evident nowadays. In real-world scenarios, erasure requests originate at any time from both users and model owners, and these requests usually form a sequence. Therefore, under such a setting, selective information is expected to be continuously removed from a pre-trained model while maintaining the rest. We define this problem as continual forgetting and identify three key challenges. (i) For unwanted knowledge, efficient and effective deleting is crucial. (ii) For remaining knowledge, the impact brought by the forgetting procedure should be minimal. (iii) In real-world scenarios, the training samples may be scarce or partially missing during the process of forgetting. To address them, we first propose Group Sparse LoRA (GS-LoRA). Specifically, towards (i), we introduce Low-Rank Adaptation (LoRA) modules to fine
    
[^349]: 启示：一类具有Omega正则目标的可判定部分可观测马尔可夫决策过程

    Revelations: A Decidable Class of POMDPs with Omega-Regular Objectives

    [https://arxiv.org/abs/2412.12063](https://arxiv.org/abs/2412.12063)

    本文提出一种“启示机制”，通过要求智能体无限频繁且几乎必然地获得当前状态的完全信息，定义了弱启示和强启示两类POMDP，并证明这两类具有omega正则目标的POMDP的几乎必然策略判定问题是可判定的，可归约为有限信念支撑MDP的分析。

    

    部分可观测马尔可夫决策过程（POMDP）是序贯决策中不确定性问题的一个重要模型。我们关注的是构建具有理论保证的算法，以确定智能体是否拥有一种策略，能够以概率1确保给定规范的满足。这一被广泛研究的问题已知即使在非常简单的omega正则目标下也是不可判定的，其原因在于对不确定事件进行推理的困难。我们引入了一种“启示机制”，通过要求智能体在无限频繁且几乎必然的情况下拥有关于当前状态的完全信息，从而限制信息丢失。我们的主要技术成果是为两类分别称为“弱启示”和“强启示”的POMDP构建了精确算法。重要的是，这些可判定的情形可以归约为对有限信念支撑马尔可夫决策过程的分析。这为一大类POMDP提供了一个概念上简单且精确的算法。

    arXiv:2412.12063v2 Announce Type: replace  Abstract: Partially observable Markov decision processes (POMDPs) form a prominent model for uncertainty in sequential decision making. We are interested in constructing algorithms with theoretical guarantees to determine whether the agent has a strategy ensuring a given specification with probability 1. This well-studied problem is known to be undecidable already for very simple omega-regular objectives, because of the difficulty of reasoning about uncertain events. We introduce a revelation mechanism which restricts information loss by requiring that, infinitely often and almost surely, the agent has full information about the current state. Our main technical results are to construct exact algorithms for two classes of POMDPs called weakly and strongly revealing. Importantly, the decidable cases reduce to the analysis of a finite belief-support Markov decision process. This yields a conceptually simple and exact algorithm for a large class 
    
[^350]: 掩码图像建模：综述

    Masked Image Modeling: A Survey

    [https://arxiv.org/abs/2408.06687](https://arxiv.org/abs/2408.06687)

    这篇论文系统综述了掩码图像建模（MIM）这一自监督学习技术，提出了基于重建和基于对比学习的两大方法分类体系，并结合层次聚类分析对相关研究进行了归类整理。

    

    在这项工作中，我们综述了关于掩码图像建模（MIM）的最新研究，这是一种在计算机视觉领域中兴起的强大自监督学习技术。MIM任务涉及屏蔽某些信息，例如像素、图像块，甚至潜在表示，并训练一个模型（通常是自编码器）通过利用输入可见部分中可用的上下文来预测缺失的信息。我们识别并形式化了两种实现MIM作为前置任务的方法类别：一种基于重建，另一种基于对比学习。然后，我们构建了一个分类体系，并综述了近年来最突出的论文。我们通过应用层次聚类算法获得的树状图来补充手动构建的分类体系，并进一步通过手动检查所得的树状图来识别相关的研究聚类。我们的综述还涵盖了MIM中常用的数据集。

    arXiv:2408.06687v4 Announce Type: replace-cross  Abstract: In this work, we survey recent studies on masked image modeling (MIM), an approach that emerged as a powerful self-supervised learning technique in computer vision. The MIM task involves masking some information, e.g. pixels, patches, or even latent representations, and training a model, usually an autoencoder, to predicting the missing information by using the context available in the visible part of the input. We identify and formalize two categories of approaches on how to implement MIM as a pretext task, one based on reconstruction and one based on contrastive learning. Then, we construct a taxonomy and review the most prominent papers in recent years. We complement the manually constructed taxonomy with a dendrogram obtained by applying a hierarchical clustering algorithm. We further identify relevant clusters via manually inspecting the resulting dendrogram. Our review also includes datasets that are commonly used in MIM 
    
[^351]: StableNormal：减少扩散方差以实现稳定且清晰的法线估计

    StableNormal: Reducing Diffusion Variance for Stable and Sharp Normal

    [https://arxiv.org/abs/2406.16864](https://arxiv.org/abs/2406.16864)

    StableNormal通过减少扩散过程的推断方差并采用由粗到细的策略，无需集成步骤即可从单目图像中生成稳定且清晰的表面法线估计，并对极端光照、透明反射表面和杂乱场景具有强鲁棒性。

    

    这项工作解决了从单目彩色输入（即图像和视频）中进行高质量表面法线估计的挑战，该领域近期通过重新利用扩散先验而发生了革命性变化。然而，先前的尝试仍然存在随机推断的问题，这与Image2Normal任务的确定性本质相冲突，且昂贵的集成步骤会减慢估计过程。我们的方法StableNormal通过减少推断方差来缓解扩散过程的随机性，从而在无需任何额外集成过程的情况下产生“稳定且清晰”的法线估计。StableNormal在具有挑战性的成像条件下（如极端光照、模糊和低质量图像）能够稳健运行。它对透明和反射表面以及包含众多物体的杂乱场景也具有鲁棒性。具体而言，StableNormal采用由粗到细的策略，从……

    arXiv:2406.16864v2 Announce Type: replace-cross  Abstract: This work addresses the challenge of high-quality surface normal estimation from monocular colored inputs (i.e., images and videos), a field which has recently been revolutionized by repurposing diffusion priors. However, previous attempts still struggle with stochastic inference, conflicting with the deterministic nature of the Image2Normal task, and costly ensembling step, which slows down the estimation process. Our method, StableNormal, mitigates the stochasticity of the diffusion process by reducing inference variance, thus producing "Stable-and-Sharp" normal estimates without any additional ensembling process. StableNormal works robustly under challenging imaging conditions, such as extreme lighting, blurring, and low quality. It is also robust against transparent and reflective surfaces, as well as cluttered scenes with numerous objects. Specifically, StableNormal employs a coarse-to-fine strategy, which starts with a on
    
[^352]: 缓解物体依赖性：通过物体交换改进点云自监督学习

    Mitigating Object Dependencies: Improving Point Cloud Self-Supervised Learning through Object Exchange

    [https://arxiv.org/abs/2404.07504](https://arxiv.org/abs/2404.07504)

    提出了一种新颖的点云自监督学习策略，通过在不同场景间交换大小相近的物体对来解耦强烈的上下文依赖，并结合物体模式与上下文线索学习更鲁棒的物体特征。

    

    在点云场景理解领域，特别是在室内场景中，物体是按照人类习惯摆放的，这导致具有特定语义的物体位置相近，并呈现出显著的物体间相关性。这可能使神经网络倾向于利用这些强依赖关系，从而忽略物体本身的个体模式。为了应对这一挑战，我们提出了一种新颖的自监督学习（SSL）策略。我们的方法同时利用物体模式和上下文线索来生成鲁棒的特征。该方法首先制定了一种物体交换策略，将不同场景中大小相当的物体对进行交换，有效解耦了强烈的上下文依赖关系。随后，我们提出了一种上下文感知的特征学习策略，通过聚合物体特征来编码物体模式，而不依赖于其特定的上下文。

    arXiv:2404.07504v2 Announce Type: replace-cross  Abstract: In the realm of point cloud scene understanding, particularly in indoor scenes, objects are arranged following human habits, resulting in objects of certain semantics being closely positioned and displaying notable inter-object correlations. This can create a tendency for neural networks to exploit these strong dependencies, bypassing the individual object patterns. To address this challenge, we introduce a novel self-supervised learning (SSL) strategy. Our approach leverages both object patterns and contextual cues to produce robust features. It begins with the formulation of an object-exchanging strategy, where pairs of objects with comparable sizes are exchanged across different scenes, effectively disentangling the strong contextual dependencies. Subsequently, we introduce a context-aware feature learning strategy, which encodes object patterns without relying on their specific context by aggregating object features across 
    
[^353]: ALTO：一种用于复合AI系统的高效网络编排器

    ALTO: An Efficient Network Orchestrator for Compound AI Systems

    [https://arxiv.org/abs/2403.04311](https://arxiv.org/abs/2403.04311)

    ALTO是一个网络编排器，针对生成语言模型的优化机会，实现了高吞吐量和低延迟，同时解决了流式中间输出的两个新挑战：正确性和负载平衡。

    

    我们提出了ALTO，一种用于有效为诸如语言模型管道之类的复合AI系统提供服务的网络编排器。ALTO通过利用生成语言模型特有的优化机会：流式中间输出，实现了高吞吐量和低延迟。由于语言模型逐个生成token的输出，ALTO在可能时暴露了在阶段之间流式传输中间输出的机会。我们强调了在跨分布式管道阶段实例之间流式传输中间数据时出现的两个新挑战：正确性和负载平衡。我们还提出了聚合感知路由接口和分布式提示感知调度以应对这些挑战的需求。我们在一个复杂的聊天机器人验证管道上展示了ALTO部分输出流式传输的影响，将吞吐量提高了最多3倍，同时将固定延迟目标设置为4秒/请求，还减少了尾延迟。

    arXiv:2403.04311v1 Announce Type: new  Abstract: We present ALTO, a network orchestrator for efficiently serving compound AI systems such as pipelines of language models. ALTO achieves high throughput and low latency by taking advantage of an optimization opportunity specific to generative language models: streaming intermediate outputs. As language models produce outputs token by token, ALTO exposes opportunities to stream intermediate outputs between stages when possible. We highlight two new challenges of correctness and load balancing which emerge when streaming intermediate data across distributed pipeline stage instances. We also motivate the need for an aggregation-aware routing interface and distributed prompt-aware scheduling to address these challenges. We demonstrate the impact of ALTO's partial output streaming on a complex chatbot verification pipeline, increasing throughput by up to 3x for a fixed latency target of 4 seconds / request while also reducing tail latency by 1
    
[^354]: 公平性评分与流程标准化：人工智能系统公平性认证框架

    Fairness Score and Process Standardization: Framework for Fairness Certification in Artificial Intelligence Systems

    [https://arxiv.org/abs/2201.06952](https://arxiv.org/abs/2201.06952)

    本文提出了衡量监督学习AI系统公平性的公平性评分与偏见指数，以及颁发公平性认证的标准操作程序，从而提高AI系统的可信度并促进其商业部署。

    

    各种人工智能（AI）系统做出的决策深刻影响着我们的日常生活。随着AI系统使用日益增多，了解它们是否公平、识别其决策过程中的潜在偏见，以及创建一个标准化框架来确认其公平性变得至关重要。AI系统中的偏见会导致意想不到的伦理、社会甚至法律问题。在本文中，我们提出了一种新颖且通用的公平性评分和偏见指数，用于衡量监督学习AI系统的公平性。我们还提出了为这类数据驱动应用颁发公平性认证的标准操作程序（SOP）。公平性评分和审计流程标准化将确保质量、减少歧义、实现可比较性并提高AI系统的可信度。它还将提供一个将公平性概念付诸实施的框架，并促进此类系统的商业部署。

    arXiv:2201.06952v2 Announce Type: replace-cross  Abstract: Decisions made by various artificial intelligence (AI) systems greatly influence our day-to-day lives. With the increasing use of AI systems, it becomes crucial to know that they are fair, identify the underlying biases in their decision-making, and create a standardized framework to ascertain their fairness. Biases in AI systems lead to unintended ethical, social and even legal issues. In this paper, we propose a novel and versatile Fairness Score and Bias Index for measuring the fairness of a supervised learning AI system. We also propose a standard operating procedure (SOP) for issuing Fairness Certification for such data-driven applications. Fairness Score and audit process standardization will ensure quality, reduce ambiguity, enable comparison and improve the trustworthiness of the AI systems. It will also provide a framework to operationalize the concept of fairness and facilitate the commercial deployment of such system
    
[^355]: AliCG：面向阿里巴巴语义搜索的细粒度可演化概念图构建

    AliCG: Fine-grained and Evolvable Conceptual Graph Construction for Semantic Search at Alibaba

    [https://arxiv.org/abs/2106.01686](https://arxiv.org/abs/2106.01686)

    AliCG是阿里巴巴部署的概念图构建框架，通过对齐共识自举提取细粒度概念、低资源短语挖掘获取长尾概念，并基于用户行为估计概念分布以动态演化更新概念图，从而支撑语义搜索。

    

    概念图是知识图谱的一种特殊类型，在语义搜索中发挥着重要作用。先前的概念图构建方法通常从正式文本中提取高频、粗粒度且时间不变的概念。然而在实际应用中，有必要提取低频、细粒度且随时间变化的概念知识，并以演化的方式构建分类体系。本文介绍了一种在阿里巴巴实施和部署概念图的方法。具体而言，我们提出了一个名为AliCG的框架，该框架能够：a) 通过新颖的对齐共识自举方法提取细粒度概念；b) 通过新颖的低资源短语挖掘方法挖掘长尾概念；c) 通过基于显式和隐式用户行为的概念分布估计方法动态更新图。该框架已部署于阿里巴巴UC浏览器。

    arXiv:2106.01686v3 Announce Type: replace  Abstract: Conceptual graphs, which is a particular type of Knowledge Graphs, play an essential role in semantic search. Prior conceptual graph construction approaches typically extract high-frequent, coarse-grained, and time-invariant concepts from formal texts. In real applications, however, it is necessary to extract less-frequent, fine-grained, and time-varying conceptual knowledge and build taxonomy in an evolving manner. In this paper, we introduce an approach to implementing and deploying the conceptual graph at Alibaba. Specifically, We propose a framework called AliCG which is capable of a) extracting fine-grained concepts by a novel bootstrapping with alignment consensus approach, b) mining long-tail concepts with a novel low-resource phrase mining approach, c) updating the graph dynamically via a concept distribution estimation method based on implicit and explicit user behaviors. We have deployed the framework at Alibaba UC Browser.
    
[^356]: 模糊分块激活函数：一种在线学习稀疏表示的简单方法

    Fuzzy Tiling Activations: A Simple Approach to Learning Sparse Representations Online

    [https://arxiv.org/abs/1911.08068](https://arxiv.org/abs/1911.08068)

    提出模糊分块激活函数（FTA），通过设计而非学习的方式确定性地产生稀疏表示，克服了传统分箱方法零梯度和精度损失两大局限，使稀疏表示更适合在线训练。

    

    最近的研究表明，稀疏表示——即只有一小部分单元处于激活状态——能够显著减少干扰。然而，这些工作依赖于相对复杂的正则化或元学习方法，且仅在预训练阶段离线使用。在这项工作中，我们探索了一条通过设计而非学习来实现稀疏性的路线。具体而言，我们设计了一种激活函数，它在构造上确定性地产生稀疏表示，因此更适合在线训练。该想法依赖于简单的分箱方法，但克服了分箱的两个关键局限：几乎处处平坦区域导致的零梯度，以及由于粗糙聚合造成的精度损失（辨别能力下降）。我们引入了模糊分块激活函数（FTA），它提供不可忽略的梯度，并在分箱之间产生重叠，从而提升辨别能力。

    arXiv:1911.08068v4 Announce Type: replace-cross  Abstract: Recent work has shown that sparse representations -- where only a small percentage of units are active -- can significantly reduce interference. Those works, however, relied on relatively complex regularization or meta-learning approaches, that have only been used offline in a pre-training phase. In this work, we pursue a direction that achieves sparsity by design, rather than by learning. Specifically, we design an activation function that produces sparse representations deterministically by construction, and so is more amenable to online training. The idea relies on the simple approach of binning, but overcomes the two key limitations of binning: zero gradients for the flat regions almost everywhere, and lost precision -- reduced discrimination -- due to coarse aggregation. We introduce a Fuzzy Tiling Activation (FTA) that provides non-negligible gradients and produces overlap between bins that improves discrimination. We fir
    
[^357]: 《低秩适应的表达能力》

    The Expressive Power of Low-Rank Adaptation. (arXiv:2310.17513v1 [cs.LG])

    [http://arxiv.org/abs/2310.17513](http://arxiv.org/abs/2310.17513)

    本文分析了低秩适应（LoRA）的表达能力，证明了对于全连接神经网络，当LoRA-rank≥（f的宽度）×（目标模型的深度/ f的深度）时，LoRA可以使任何模型f准确表示任何较小的目标模型f。对于Transformer网络，通过rank-（嵌入大小/ 2）的LoRA适配器可以使任何模型适应于相同大小的目标模型。

    

    低秩适应（LoRA）是一种参数高效的微调方法，利用矩阵的低秩适应性，在微调预训练模型（如大型语言模型和扩散模型）中得到了广泛应用。尽管在实践中取得了巨大成功，但是LoRA的理论基础在很大程度上尚未得到探索。本文通过从理论角度分析LoRA的表达能力，首次尝试弥合这一差距。我们证明了对于全连接神经网络，如果LoRA-rank≥（f的宽度）×（目标模型的深度/ f的深度），则LoRA可以使任何模型f准确表示任何较小的目标模型f。当LoRA-rank低于阈值时，我们还量化了逼近误差。对于Transformer网络，我们证明任何模型可以通过rank-（嵌入大小/ 2）的LoRA适配器适应于相同大小的目标模型。

    Low-Rank Adaptation (LoRA), a parameter-efficient fine-tuning method that leverages low-rank adaptation of weight matrices, has emerged as a prevalent technique for fine-tuning pre-trained models such as large language models and diffusion models. Despite its huge success in practice, the theoretical underpinnings of LoRA have largely remained unexplored. This paper takes the first step to bridge this gap by theoretically analyzing the expressive power of LoRA. We prove that, for fully connected neural networks, LoRA can adapt any model $f$ to accurately represent any smaller target model $\overline{f}$ if LoRA-rank $\geq(\text{width of }f) \times \frac{\text{depth of }\overline{f}}{\text{depth of }f}$. We also quantify the approximation error when LoRA-rank is lower than the threshold. For Transformer networks, we show any model can be adapted to a target model of the same size with rank-$(\frac{\text{embedding size}}{2})$ LoRA adapters.
    
[^358]: 乐观的近端策略优化在线性马尔可夫决策过程中的理论分析

    A Theoretical Analysis of Optimistic Proximal Policy Optimization in Linear Markov Decision Processes. (arXiv:2305.08841v1 [cs.LG])

    [http://arxiv.org/abs/2305.08841](http://arxiv.org/abs/2305.08841)

    本文提出了一种乐观的近端策略优化算法，用于解决带有全信息反馈的周期性对抗性线性MDP，在随机线性MDP和带有全信息的敌对线性MDP中，达到了最先进的后悔边界，并具有新颖的多批次更新机制。

    

    近端策略优化（PPO）算法是强化学习领域中最成功的方法之一。尽管PPO很成功，但是对于PPO及其乐观变种是否能有效解决线性马尔可夫决策过程(MDPs)的理论理解仍不足。为了填补这一空白，我们提出了一种乐观的近端策略优化算法，用于带有全信息反馈的周期敌对线性MDP，并为其建立了一个$\tilde{\mathcal{O}}(d^{3/4}H^2K^{3/4})$的后悔值。其中$d$是线性MDPs的环境维数，$H$是每个周期的长度，$K$是周期数。与现有的基于策略的算法相比，在随机线性MDP和带有全信息的敌对线性MDP中，我们实现了当今最先进的后悔边界。此外，我们的算法设计具有新颖的多批次更新机制。

    The proximal policy optimization (PPO) algorithm stands as one of the most prosperous methods in the field of reinforcement learning (RL). Despite its success, the theoretical understanding of PPO remains deficient. Specifically, it is unclear whether PPO or its optimistic variants can effectively solve linear Markov decision processes (MDPs), which are arguably the simplest models in RL with function approximation. To bridge this gap, we propose an optimistic variant of PPO for episodic adversarial linear MDPs with full-information feedback, and establish a $\tilde{\mathcal{O}}(d^{3/4}H^2K^{3/4})$ regret for it. Here $d$ is the ambient dimension of linear MDPs, $H$ is the length of each episode, and $K$ is the number of episodes. Compared with existing policy-based algorithms, we achieve the state-of-the-art regret bound in both stochastic linear MDPs and adversarial linear MDPs with full information. Additionally, our algorithm design features a novel multi-batched updating mechanism
    

